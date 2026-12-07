"""
The MIT License

Copyright (c) 2020 Yeong-Dae Kwon
Copyright (c) 2026 Department of Computer Science, ETH Zurich

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.



THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import colorsys
from typing import List, Optional
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csgraph 
from geopandas import GeoDataFrame
import osmnx as ox
import networkx as nx
import folium
from folium import plugins
from pyproj import Transformer
import shapely.geometry as sg
from shapely.ops import substring
import html
import branca
import matplotlib.pyplot as plt
from IPython.display import display, HTML

from .cvrp_generator import CVRPGenerator
from .parameters import ALPHA, BETA, VEHICLE_CAPACITY, MAP_TILES

# The OSM tile usage policy (https://operations.osmfoundation.org/policies/tiles/) requires browsers to send a
# valid HTTP Referer and forbids a restrictive Referrer-Policy; requests without one get "Access blocked" tiles.
# Our maps are shown inside <iframe srcdoc=...> elements, which inherit the referrer policy of the page that
# hosts them (e.g. the notebook output frame of Colab / Jupyter / VS Code). If that host strips the Referer,
# every tile request is blocked. Setting Leaflet's referrerPolicy on the tile layer (as recommended in
# https://wiki.openstreetmap.org/wiki/Blocked_tiles) overrides the inherited policy for the tile requests.
TILE_REFERRER_POLICY = "strict-origin-when-cross-origin"

def generate_diverse_colors(n: int) -> List[str]:
    """
    Generates a list of n visually distinct hex colors by distributing 
    hues evenly across the color wheel.
    """
    if n <= 0:
        return []
    
    colors = []
    for i in range(n):
        # Evenly divide the hue circle (0.0 to 1.0)
        hue = i / n
        
        # Keep Saturation and Value high for bright, vivid map lines
        # 0.85 saturation avoids faded colors; 0.90 value keeps them sharp
        saturation = 0.85
        value = 0.90
        
        # Convert HSV coordinates to RGB floating fractions
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        
        # Convert the RGB fractions to standard hex codes (#RRGGBB)
        hex_color = f"#{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}"
        colors.append(hex_color)
        
    return colors


def convert_node_info_to_dataframe(edge_indices, t, demands):
    num_locations = demands.shape[-1]
    df = pd.DataFrame({
        'location_id': np.arange(num_locations),
        'edge_index': edge_indices,
        'frac': t,
        'demand': demands
    })
    return df

def prepare_zurich_environment(alpha=ALPHA, beta=BETA):
    '''Prepares the road network environment for Zürich, Switzerland by downloading the graph and processing it.
    The all-pairs shortest path matrix is computed separately by `compute_apsp`.
    Args:
        alpha (float): Weight for distance in fuel calculation.
        beta (float): Weight for travel time in fuel calculation.
    Returns:
        G_utm (nx.MultiDiGraph): The processed road network graph in UTM coordinates.
        node_map (dict): A mapping from OSM node IDs to integer indices.
    '''
    print("===== Preparing the road network for Zürich, Switzerland =====")
    
    # 1. Download Zurich drive network
    print("Downloading Zürich driving network from OSM...")
    G = ox.graph_from_place("Zurich, Switzerland", network_type="drive")

    # 2. Restrict to largest strongly connected component to avoid 'inf' routing costs
    print("Restricting to largest strongly connected component...")
    G = ox.truncate.largest_component(G, strongly=True)

    # 3. Project to local UTM CRS for accurate planar coordinates (meters)
    print("Projecting graph to local UTM CRS (planar coordinates)...")
    G = ox.projection.project_graph(G)

    # 4. Compute edge speeds and impute missing values
    print("Adding road speed limits...")
    G = ox.routing.add_edge_speeds(G)

    # 5. Define congestion factors to simulate realistic traffic conditions
    print("Applying congestion factors to estimate travel time...")
    congestion_factors = {
        'motorway': 1.45, 'trunk': 1.60, 'primary': 1.90,    
        'secondary': 1.70, 'tertiary': 1.40, 'residential': 1.10 
    }

    for u, v, k, data in G.edges(data=True, keys=True):
        road_type = data.get('highway', 'residential')
        if isinstance(road_type, list): # Handle cases where 'highway' is a list
            road_type = [t for t in road_type if t!='unclassified'] # Remove 'unclassified' if present
            road_type = road_type[0]
        factor = congestion_factors.get(road_type, 1.3)
        if 'speed_kph' in data: # Reduce the speed based on the congestion factor
            data['speed_kph'] = data['speed_kph'] / factor
    
    # 6. Calculate edge travel times  
    print("Calculating edge travel times (in seconds) for all edges...")     
    G = ox.routing.add_edge_travel_times(G)
    
    # 7. Define custom cost weight
    print("Calculating fuel consumption (in liters) for all edges...")
    for u, v, k, data in G.edges(data=True, keys=True):
        distance = data['length']          # meters
        total_time = data['travel_time']   # penalized seconds
        data['fuel'] = alpha * distance + beta * total_time # add fuel attribute to each edge


    # 8. Eliminate parallel edges (keep only the one with the lowest fuel cost)
    print("Removing parallel edges (keeping only the lowest fuel cost edge for each (u, v) pair)...")
    edges_to_remove = []
    for u, v in set(G.edges()):
        # If there's more than one edge between node u and node v
        if len(G[u][v]) > 1:
            # Find the key (k) that has the absolute lowest fuel cost
            best_key = min(G[u][v].keys(), key=lambda k: G[u][v][k].get('fuel', float('inf')))
            # Add all other keys for this specific (u, v) pair to the removal list
            for k in G[u][v].keys():
                if k != best_key:
                    edges_to_remove.append((u, v, k))

    # Safely batch-delete the sub-optimal parallel edges
    G.remove_edges_from(edges_to_remove)

    # 9. Map nodes to integers (used as row/column indices of the APSP matrix)
    node_to_idx = {n: i for i, n in enumerate(G.nodes())}

    print("Environment ready.")

    return G, node_to_idx

def compute_apsp(G: nx.MultiDiGraph, node_to_idx: dict, weight: str = 'fuel') -> np.ndarray:
    '''Computes the all-pairs shortest path (APSP) matrix of a road network graph.
    Args:
        G (nx.MultiDiGraph): The road network graph (as returned by `prepare_zurich_environment`).
        node_to_idx (dict): A mapping from OSM node IDs to integer indices.
        weight (str): The edge attribute used as cost.
    Returns:
        apsp (np.ndarray): apsp[i][j] is the cheapest cost from node i to node j.
    '''
    print("Computing All-Pairs Shortest Path (APSP) Matrix...")
    num_nodes = len(node_to_idx)

    # 1. Build sparse adjacency matrix from the edge list
    row, col, data_list = [], [], []
    for u, v, k, d in G.edges(keys=True, data=True):
        row.append(node_to_idx[u])
        col.append(node_to_idx[v])
        data_list.append(d[weight])

    adj_matrix = coo_matrix((data_list, (row, col)), shape=(num_nodes, num_nodes)).tocsr()
    # coo_matrix: create a sparse matrix in coordinate (COO) format from the edge list
    # .tocsr(): convert to compressed sparse row format for efficient computation
    # (any remaining duplicate (u, v) entries would be summed, hence parallel edges are removed beforehand)

    # 2. Compute All-Pairs Shortest Path (APSP) using Dijkstra's algorithm
    # We do the computation only once and reuse the resulting matrix for all routing queries
    apsp_matrix = csgraph.shortest_path(adj_matrix, directed=True, method='D')

    print("APSP matrix ready.")

    return apsp_matrix

def augment_instance_with_solution(cvrp_instance: pd.DataFrame, cvrp_solution: List[List[int]]) -> pd.DataFrame:
    '''Given a CVRP instance and its solution, this function maps each stop to its assigned vehicle in the solution.
    
    Args:
        - cvrp_instance: DataFrame containing the CVRP locations with 'lon' and 'lat' columns.
        - cvrp_solution: A list of lists, where each inner list represents a vehicle route.
    Returns:
        - cvrp_instance_aug: The input DataFrame augmented with an 'assigned_vehicle' column indicating the vehicle assigned to each stop.
    '''

    # Target Stops featuring hoverable demand variables
    stop_to_vehicle = {stop: vid for vid, stops in enumerate(cvrp_solution) for stop in stops if stop != 0}
    stop_to_vehicle[0] = "depot"
    cvrp_instance_aug = cvrp_instance.copy(deep=True)
    cvrp_instance_aug['assigned_vehicle'] = cvrp_instance_aug.index.map(stop_to_vehicle)
    return cvrp_instance_aug

def visualize_cvrp_solution(G_utm: nx.MultiDiGraph,
                            generator: CVRPGenerator,
                            cvrp_instance: pd.DataFrame, 
                            cost_matrix: np.ndarray,
                            cvrp_solution: Optional[List[List[int]]], 
                            panel_title: str = "CVRP Optimization Solution",
                            fname: str = None) -> folium.Map:
    '''Generates an interactive map visualization of the CVRP instance and its solution.
        - Draws the base road network, original VRP nodes and the vehicle routes in the CVRP solution.
        - Computes route cost metrics (fuel consumption) and displays them in a floating
            information panel on the map.
    Args:
        - G_utm: The road network graph from OSMnx in utm
        - generator: The CVRP generator used to create the instance
        - cvrp_instance: DataFrame containing the CVRP locations with 'edge_index', 'frac', and 'demand' columns.
        - cost_matrix: A 2D numpy array containing the pre-computed costs between each pair of locations.
        - cvrp_solution: A list of lists, where each inner list represents a vehicle route. 
                         If None, only the base map and stops will be visualized.
        - panel_title: Title for the floating information panel on the map.
        - fname: Filename to save the generated interactive map HTML (skip if None)
    Returns:
        - folium.Map: The generated interactive map.
    '''
    if fname is not None:
        assert fname.endswith(".html"), "Output filename must end with '.html'."
    assert 'demand' in cvrp_instance.columns, "cvrp_instance must have a 'demand' column."
    assert 'edge_index' in cvrp_instance.columns, "cvrp_instance must have an 'edge_index' column."
    assert 'frac' in cvrp_instance.columns, "cvrp_instance must have a 'frac' column."

    edge_indices = cvrp_instance['edge_index'].values
    t = cvrp_instance['frac'].values

    # Add vehicle assignment to the instance for visualization
    if cvrp_solution is not None:
        instance = augment_instance_with_solution(cvrp_instance, cvrp_solution)
        # Assign colors to routes (black for depot, unique colors for each vehicle route)
        route_colors = generate_diverse_colors(len(cvrp_solution))
    else:
        instance = cvrp_instance.copy(deep=True)

    # Extract graph information for visualization
    _, edges_gdf = ox.graph_to_gdfs(G_utm, nodes=True, edges=True)
    all_edges = list(G_utm.edges(keys=True))

    # Initialize transformer from UTM to WGS84 for mapping
    transformer = Transformer.from_crs(G_utm.graph['crs'], "epsg:4326", always_xy=True)

    # Convert UTM coordinates of CVRP locations to lat/lon for mapping
    x_utm, y_utm = generator.compute_interpolated_coordinates(edge_indices, t)
    lons, lats = transformer.transform(x_utm, y_utm)
    wgs_points = [sg.Point(lon, lat) for lon, lat in zip(lons, lats)]
    points_gdf = GeoDataFrame(instance, geometry=wgs_points, crs="EPSG:4326")

    # 1. Initialize Canvas and draw background driving network
    m = edges_gdf.to_crs("EPSG:4326").explore(
        color="#555555",
        tiles=None, # background tiles are added below with an explicit referrer policy
        style_kwds={"weight": 1.0, "opacity": 0.2},
        zoom_start=12,
        name="Base Street Network",
        show=True
    )
    # Added as an overlay (not a base layer) so that it gets a checkbox in the layer control and the
    # background map can be switched on/off; Leaflet always keeps exactly one base layer selected.
    folium.TileLayer(MAP_TILES, referrer_policy=TILE_REFERRER_POLICY,
                     name="OpenStreetMap Background", overlay=True, show=False).add_to(m)
    # White canvas when the OSM background is switched off (Leaflet's default is grey). The map's id
    # selector is used because leaflet.css is loaded after this rule and would otherwise override it.
    m.get_root().header.add_child(folium.Element(f"<style>#{m.get_name()} {{ background: #ffffff; }}</style>"))
    
    # 2. Route Tracing and Visualization
    if cvrp_solution is not None:
        route_summaries_html = ""
        total_cvrp_cost = 0
        
        for vehicle_id, stop_sequence in enumerate(cvrp_solution):
            vehicle_color = route_colors[vehicle_id]
            route_cost = 0
            route_demand = sum(instance.loc[stop_sequence, 'demand'])
            geom_points = []
            
            # Initialize a unique Layer Group for this individual vehicle setup
            vehicle_layer = folium.FeatureGroup(name=f"Vehicle {vehicle_id} Stops").add_to(m)

            for idx in range(len(stop_sequence) - 1):
                # Extract the current and next VRP stops in the sequence
                loc_from = stop_sequence[idx]
                loc_to = stop_sequence[idx + 1]
                
                # Extract the pre-computed cost from the cost matrix for this leg of the route
                leg_cost = cost_matrix[loc_from, loc_to]
                route_cost += leg_cost

                # Extract the source and target nodes for the edges sampled to produce the two stops
                u_from, v_from, k_from = all_edges[edge_indices[loc_from]]
                u_to, v_to, k_to = all_edges[edge_indices[loc_to]]
                d_from = G_utm.edges[u_from, v_from, k_from]
                d_to = G_utm.edges[u_to, v_to, k_to]

                # --- GET TRUE GEOMETRY OR CREATE ONE IF STRAIGHT ---
                # If OSM stored a shortcut straight line, it lacks a geometry attribute. 
                # We create a fallback LineString using the bounding intersections.
                if 'geometry' in d_from:
                    geom_from = d_from['geometry']
                else:
                    geom_from = sg.LineString([(G_utm.nodes[u_from]['x'], G_utm.nodes[u_from]['y']), 
                                            (G_utm.nodes[v_from]['x'], G_utm.nodes[v_from]['y'])])
                    
                if 'geometry' in d_to:
                    geom_to = d_to['geometry']
                else:
                    geom_to = sg.LineString([(G_utm.nodes[u_to]['x'], G_utm.nodes[u_to]['y']), 
                                            (G_utm.nodes[v_to]['x'], G_utm.nodes[v_to]['y'])])

                # --- CASE A: Same-Edge Shortcut ---
                if edge_indices[loc_from] == edge_indices[loc_to] and t[loc_from] <= t[loc_to]:
                    # Cut the exact segment curve out of the main edge line using normalized fractions
                    sub_curve = substring(geom_from, t[loc_from], t[loc_to], normalized=True)
                    
                    # Transform coordinates to lat/lon and add to path
                    lons_c, lats_c = transformer.transform(*sub_curve.xy)
                    geom_points.extend(zip(lats_c, lons_c))
                    
                # --- CASE B: Macro Routing across Intersections ---
                else:
                    # Part 1: True curved exit segment (from current fraction t_from to end of street 1.0)
                    exit_curve = substring(geom_from, t[loc_from], 1.0, normalized=True)
                    lons_c, lats_c = transformer.transform(*exit_curve.xy)
                    geom_points.extend(zip(lats_c, lons_c))
                    
                    # Part 2: Macro Network Path Execution
                    # If v_from and u_to are the same node, we are already at the correct intersection and can skip routing
                    if v_from == u_to:
                        continue
                    try:
                        osm_path = nx.shortest_path(G_utm, source=v_from, target=u_to, weight="fuel")                    
                        path_geom = ox.routing.route_to_gdf(G_utm, osm_path)
                        for _, row in path_geom.iterrows():
                            if 'geometry' in row and row['geometry'] is not None:
                                # Convert network road geometries cleanly back to WGS84 degrees
                                geom_wgs84 = ox.projection.project_geometry(row['geometry'], crs=G_utm.graph['crs'], to_latlong=True)[0]
                                geom_points.extend([(c[1], c[0]) for c in list(geom_wgs84.coords)])
                    except nx.NetworkXNoPath:
                        raise ValueError(f"No path found in the road network from node {v_from} to node {u_to}. This should not happen in a strongly connected graph. Please check the graph connectivity and edge weights.")
                    
                    # Part 3: True curved entry segment (from start of target street 0.0 to destination fraction t_to)
                    entry_curve = substring(geom_to, 0.0, t[loc_to], normalized=True)
                    lons_c, lats_c = transformer.transform(*entry_curve.xy)
                    geom_points.extend(zip(lats_c, lons_c))
                    

            if geom_points:
                route_line = folium.PolyLine(geom_points, color=vehicle_color, weight=6, opacity=0.85, 
                                            name=f"Vehicle Route {vehicle_id}").add_to(vehicle_layer)
                # 2. Bind directional arrows along the path
                plugins.PolyLineTextPath(
                    route_line,
                    '      >      ',       # > as arrow symbol
                    repeat=True,    # Repeat the arrow along the entire route
                    attributes={
                        'fill': vehicle_color, 
                        'font-weight': 'bold', 
                        'font-size': '18px'
                    }
                ).add_to(vehicle_layer)

            # Render stops directly into the layer instance
            points_gdf.loc[list(set(stop_sequence).difference({0}))].explore(
                m=vehicle_layer,               
                color=vehicle_color, 
                marker_kwds={"radius": 8}, 
                tooltip=["location_id", "demand", "assigned_vehicle"],
                highlight=True
            )
            
            total_cvrp_cost += route_cost
            route_summaries_html += f"""
            <div style="margin-bottom: 8px; border-left: 4px solid {vehicle_color}; padding-left: 8px;">
                <b style="color: {vehicle_color};">Vehicle {vehicle_id}</b><br/>
                <b>Path:</b> {' → '.join(map(str, stop_sequence))}<br/>
                <b>Total Loaded Demand:</b> {route_demand} units<br/>
                <b>Route Cost:</b> {round(route_cost, 4)} (L)
            </div>
            """
    else:
        # Render all customer stops cleanly on the map base layer (excluding the depot at index 0)
        points_gdf.iloc[1:].explore(
            m=m,               
            color="crimson", 
            marker_kwds={"radius": 8}, 
            tooltip=["location_id", "demand"] ,
            highlight=True,
            name="Unassigned Customer Stops"
        )
    
    # 3. Draw depot
    folium.Marker(
        location=[lats[0], lons[0]],
        popup="Depot",
        icon=folium.Icon(color="black", icon="home")
    ).add_to(m)

    # 4. Collapsible Floating Information Panel
    if cvrp_solution is not None:
        floating_panel_html = f"""
        <div id="cvrp-floating-card" style="position: fixed; bottom: 30px; left: 30px; width: 320px;
            background-color: rgba(255, 255, 255, 0.95); box-shadow: 0 0 15px rgba(0,0,0,0.2); border-radius: 8px;
            padding: 15px; font-family: sans-serif; font-size: 13px; color: #333333; z-index: 9999; line-height: 1.4;
            display: flex; flex-direction: column;">
            
            <h4 style="margin: 0; font-size: 15px; border-bottom: 2px solid #ddd; padding-bottom: 6px; cursor: pointer; user-select: none; display: flex; justify-content: space-between; align-items: center;" 
                onclick="togglePanel(this)">
                <span>{panel_title} ({len(cvrp_instance)} nodes)</span>
                <span id="panel-chevron" style="font-size: 11px; color: #666; transition: transform 0.2s;">▼</span>
            </h4>
            
            <div id="panel-main-content" style="max-height: 350px; overflow-y: auto; margin-top: 10px; display: block;">
                <div style="margin-bottom: 15px; font-weight: bold; background: #f0f0f0; padding: 6px; border-radius: 4px;">
                    Overall Solution Cost: <span style="color: #2b2b2b;">{round(total_cvrp_cost, 4)} (L)</span>
                </div>
                {route_summaries_html}
            </div>
        </div>
        
        <script>
            function togglePanel(headerElement) {{
                var content = document.getElementById('panel-main-content');
                var chevron = document.getElementById('panel-chevron');
                if (content.style.display === 'none') {{
                    content.style.display = 'block';
                    chevron.style.transform = 'rotate(0deg)';
                }} else {{
                    content.style.display = 'none';
                    chevron.style.transform = 'rotate(-90deg)';
                }}
            }}
        </script>
        """
        
        m.get_root().html.add_child(folium.Element(floating_panel_html))
    
    folium.LayerControl(collapsed=True).add_to(m)

    # 5. Injection Mechanism for Inter-Map Sync Engine
    sync_macro = folium.MacroElement()
    sync_macro._template = branca.element.Template("""
        {% macro script(this, kwargs) %}
        var leafletMap = {{this._parent.get_name()}};
        
        function broadCastMovement() {
            window.parent.postMessage({
                type: 'LEAFLET_SYNC_EVENT',
                center: leafletMap.getCenter(),
                zoom: leafletMap.getZoom()
            }, '*');
        }
        
        // Listen to map events and forward parameters up to parent wrapper
        leafletMap.on('move', broadCastMovement);
        
        // Recieve sync commands coming downward from parent wrapper
        window.addEventListener('message', function(event) {
            if (event.data.type === 'LEAFLET_SYNC_EVENT') {
                leafletMap.off('move', broadCastMovement); // Temporarily detach listener to break loop
                leafletMap.setView(event.data.center, event.data.zoom, {animate: false});
                leafletMap.on('move', broadCastMovement);  // Reattach listener
            }
        });
        {% endmacro %}
    """)
    m.add_child(sync_macro)


    if fname is not None:
        m.save('visualizations/' + fname)
        print(f"Map visualization saved to visualizations/{fname}.\nOpen this file in a web browser to interact with the map.")

    return m

def visualize_two_cvrp_solutions(G_utm: nx.Graph,
                                 generator: CVRPGenerator,
                                 cvrp_instance: pd.DataFrame, 
                                 cost_matrix: np.ndarray,
                                 cvrp_solution_1: List[List[int]], 
                                 cvrp_solution_2: List[List[int]], 
                                 panel_title_1: str = "CVRP Solution 1",
                                 panel_title_2: str = "CVRP Solution 2",
                                 fname: Optional[str] = None,
                                 height: int = 620):
    """
    Generates a split-screen HTML visualization to compare two CVRP solutions side-by-side
    and renders it directly in the notebook output (live map, no file needed).

    Args:
        - fname: Optional file name; if given, the comparison is also saved to visualizations/{fname}.
          Note: when such a file is opened directly from disk, OpenStreetMap may refuse to serve
          the background tiles ("Access blocked"), so prefer viewing the map inside the notebook.
        - height: Height of the embedded map in pixels.
    """
    # 1. Generate both maps using copies of the dataframe to prevent column collisions
    m1 = visualize_cvrp_solution(
        G_utm, generator, cvrp_instance, cost_matrix, cvrp_solution_1,
        fname=None, panel_title=panel_title_1
    )
    
    m2 = visualize_cvrp_solution(
        G_utm, generator, cvrp_instance, cost_matrix, cvrp_solution_2,
        fname=None, panel_title=panel_title_2
    )
    
    # 2. Extract and protect source strings
    srcdoc1 = html.escape(m1.get_root().render())
    srcdoc2 = html.escape(m2.get_root().render())
    
    # 3. Construct master DOM wrapper with cross-iframe cross-talk script
    split_screen_html = f"""<!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>CVRP Dual-View Optimization Comparison Panel</title>
        <style>
            body, html {{
                margin: 0; padding: 0; height: 100%; width: 100%; 
                display: flex; font-family: sans-serif; overflow: hidden;
                background-color: #222;
            }}
            .map-wrapper {{
                flex: 1; height: 100%; position: relative;
            }}
            .center-axis-divider {{
                width: 5px; background-color: #1a1a1a; z-index: 10000;
                box-shadow: 0 0 10px rgba(0,0,0,0.7);
            }}
            iframe {{
                width: 100%; height: 100%; border: none; display: block;
            }}
            
            /* Floating Control Widget Container */
            .control-hub {{
                position: fixed;
                top: 20px;
                left: 12.5%;
                transform: translateX(-50%);
                z-index: 20000;
                background: rgba(255, 255, 255, 0.95);
                padding: 10px 20px;
                border-radius: 30px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.3);
                display: flex;
                align-items: center;
                gap: 12px;
                user-select: none;
            }}
            .control-label {{
                font-size: 13px;
                font-weight: bold;
                color: #333;
            }}
            
            /* Sleek CSS Toggle Switch Styling */
            .switch {{
                position: relative;
                display: inline-block;
                width: 46px;
                height: 24px;
            }}
            .switch input {{
                opacity: 0; width: 0; height: 0;
            }}
            .slider {{
                position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0;
                background-color: #ccc; transition: .3s; border-radius: 24px;
            }}
            .slider:before {{
                position: absolute; content: ""; height: 18px; width: 18px; left: 3px; bottom: 3px;
                background-color: white; transition: .3s; border-radius: 50%;
            }}
            input:checked + .slider {{
                background-color: #2196F3;
            }}
            input:checked + .slider:before {{
                transform: translateX(22px);
            }}
        </style>
    </head>
    <body>

        <div class="control-hub">
            <span class="control-label" id="statusLabel">Synchronize Views</span>
            <label class="switch">
                <input type="checkbox" id="syncToggle" checked onchange="updateToggleUI()">
                <span class="slider"></span>
            </label>
        </div>

        <div class="map-wrapper">
            <iframe id="mapFrameLeft" srcdoc="{srcdoc1}"></iframe>
        </div>
        
        <div class="center-axis-divider"></div>
        
        <div class="map-wrapper">
            <iframe id="mapFrameRight" srcdoc="{srcdoc2}"></iframe>
        </div>

        <script>
            var leftIframe = document.getElementById('mapFrameLeft');
            var rightIframe = document.getElementById('mapFrameRight');
            var syncToggle = document.getElementById('syncToggle');
            var statusLabel = document.getElementById('statusLabel');
            
            // Simple UI feedback update
            function updateToggleUI() {{
                if (syncToggle.checked) {{
                    statusLabel.style.color = '#2196F3';
                    statusLabel.innerText = "Views Synchronized";
                }} else {{
                    statusLabel.style.color = '#666';
                    statusLabel.innerText = "Views Independent";
                }}
            }}
            
            // Initialize UI Text Color on load
            updateToggleUI();
            
            // Central hub capturing synchronization flags and conditionally routing them
            window.addEventListener('message', function(event) {{
                // CRITICAL STEP: Only pass data if the checkbox is actively selected!
                if (syncToggle.checked && event.data && event.data.type === 'LEAFLET_SYNC_EVENT') {{
                    if (event.source === leftIframe.contentWindow) {{
                        rightIframe.contentWindow.postMessage(event.data, '*');
                    }} else if (event.source === rightIframe.contentWindow) {{
                        leftIframe.contentWindow.postMessage(event.data, '*');
                    }}
                }}
            }});
        </script>
    </body>
    </html>
    """
        
    # 4. Render the live map directly in the notebook output
    display(_embed_html(split_screen_html, height))

    # 5. Optionally also save it to a file
    if fname is not None:
        with open(f'visualizations/{fname}', "w", encoding="utf-8") as f:
            f.write(split_screen_html)
        print(f"Dual-view comparison map also saved to visualizations/{fname}.")

    compare_solutions([panel_title_1, panel_title_2], [cvrp_solution_1, cvrp_solution_2], cost_matrix, cvrp_instance.demand.values)

def _embed_html(page: str, height: int = 620) -> HTML:
    """Wraps a full HTML page in an iframe so that it can be shown in a notebook (Jupyter / Colab) with display(...)."""
    srcdoc = html.escape(page)
    return HTML(f'<div><iframe srcdoc="{srcdoc}" width="100%" height="{height}" '
                f'style="border:1px solid #ddd;border-radius:8px"></iframe></div>')

def show_saved_map(fname: str, height: int = 620):
    """
    Returns a map saved in the visualizations folder (e.g. by visualize_two_cvrp_solutions with fname=...)
    as an HTML object, so that it can be shown inside the notebook with display(...).
    """
    with open(f'visualizations/{fname}', encoding="utf-8") as f:
        return _embed_html(f.read(), height)

# ================================================================

# TOY EXAMPLE
def visualize_toy_example():
    names   = ["Depot", "A", "B", "C"]
    osm_ids = [267814522, 305112987, 412338401, 533920774]   # fake OSM IDs (step 5: remapped to 0..3)

    # Real geographic coordinates (lat, lon) of 4 toy intersections in Zurich
    latlon = np.array([
        [47.3745, 8.5340],   # Depot
        [47.3727, 8.5500],   # A
        [47.3835, 8.5526],   # B
        [47.3853, 8.5367],   # C
    ])

    # step 1 (projection): lat/lon -> UTM zone 32N (EPSG:32632), planar coordinates in meters
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
    easting, northing = to_utm.transform(latlon[:, 1], latlon[:, 0])
    utm = np.column_stack([easting, northing])
    pos = (utm - utm.min(axis=0)) / (utm.max(axis=0) - utm.min(axis=0))

    display(pd.DataFrame({
        "node": names, "OSM id (step 5)": [f"{o} -> {i}" for i, o in enumerate(osm_ids)],
        "lat": latlon[:, 0], "lon": latlon[:, 1],
        "UTM easting [m]": utm[:, 0].round(0).astype(int),
        "UTM northing [m]": utm[:, 1].round(0).astype(int),
        # "norm x": pos[:, 0].round(3), "norm y": pos[:, 1].round(3),
    }))

    # directed road segments: (from, to, length [m], avg speed [km/h] after congestion factor - step 2)
    edges = [
        (0, 1, 900, 50), (1, 0, 900, 50),   # Depot <-> A
        (1, 2, 600, 30),                    # A -> B : ONE-WAY street
        (2, 3, 700, 30), (3, 2, 700, 30),   # B <-> C
        (3, 0, 800, 50), (0, 3, 800, 50),   # C <-> Depot
    ]
    pairs = {(u, v) for u, v, *_ in edges}

    # step 3: edge cost = travel time in seconds
    cost = lambda L, s: L / (s / 3.6)

    # step 4: all-pairs shortest paths (Floyd-Warshall is fine for a tiny graph)
    n = len(names)
    apsp_toy = np.full((n, n), np.inf); np.fill_diagonal(apsp_toy, 0)
    for u, v, L, s in edges:
        apsp_toy[u, v] = cost(L, s)
    for k in range(n):
        apsp_toy = np.minimum(apsp_toy, apsp_toy[:, [k]] + apsp_toy[[k], :])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # ---- left panel: the toy road network --------------------------------------
    for u, v, L, s in edges:
        p, q = pos[u], pos[v]
        d = (q - p) / np.linalg.norm(q - p)
        off = np.array([-d[1], d[0]]) * 0.018          # offset so both directions stay visible
        one_way = (v, u) not in pairs
        color = "crimson" if one_way else "steelblue"
        ax1.annotate("", xy=q - d * 0.09 + off, xytext=p + d * 0.09 + off,
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                    lw=2.4 if one_way else 1.6, mutation_scale=18))

    labeled = set()
    for u, v, L, s in edges:
        if (v, u) in labeled:
            continue
        labeled.add((u, v))
        mid = (pos[u] + pos[v]) / 2
        one_way = (v, u) not in pairs
        txt = f"{L} m @ {s} km/h" + "\n" + f"= {cost(L, s):.0f} s" + ("\nONE-WAY" if one_way else "")
        ax1.text(*mid, txt, ha="center", va="center", fontsize=8.5,
                color="crimson" if one_way else "black",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.95))

    ax1.scatter(*pos.T, s=1100, c=["gold"] + ["lightsteelblue"] * 3,
                edgecolors="black", zorder=3)
    for i, name in enumerate(names):
        ax1.text(*pos[i], name + "\n" + str(i), ha="center", va="center",
                fontsize=9, fontweight="bold", zorder=4)
        dy = 32 if pos[i, 1] < 0.5 else -44
        coord_txt = f"({latlon[i, 0]:.4f}N, {latlon[i, 1]:.4f}E)" + "\n" + f"UTM ({utm[i, 0]:.0f}, {utm[i, 1]:.0f})"
        ax1.annotate(coord_txt, pos[i], textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=7, color="0.4")

    ax1.set_xlim(-0.18, 1.18); ax1.set_ylim(-0.18, 1.18)
    ax1.set_xlabel("normalized x in [0, 1]"); ax1.set_ylabel("normalized y in [0, 1]")
    ax1.set_title(r"Toy road network: 4 intersections, A$\rightarrow$B is one-way")

    # ---- right panel: the resulting apsp matrix --------------------------------
    im = ax2.imshow(apsp_toy, cmap="YlOrRd")
    ticks = [f"{nm} ({i})" for i, nm in enumerate(names)]
    ax2.set_xticks(range(n), ticks); ax2.set_yticks(range(n), ticks)
    ax2.set_xlabel("to j"); ax2.set_ylabel("from i")
    for i in range(n):
        for j in range(n):
            ax2.text(j, i, f"{apsp_toy[i, j]:.0f}", ha="center", va="center", fontsize=11,
                    color="white" if apsp_toy[i, j] > apsp_toy.max() * 0.6 else "black")
    for (i, j) in [(1, 2), (2, 1)]:   # highlight the asymmetric pair
        ax2.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="crimson", lw=3))
    ax2.set_title(rf"apsp[i][j] (seconds): A$\rightarrow$B = {apsp_toy[1, 2]:.0f} s,  B$\rightarrow$A = {apsp_toy[2, 1]:.0f} s")
    fig.colorbar(im, ax=ax2, shrink=0.85, label="seconds")

    plt.tight_layout()
    plt.show()



def route_cost(route, cost_matrix):
    return sum(cost_matrix[a, b] for a, b in zip(route[:-1], route[1:]))

def solution_summary(name, routes, cost_matrix, demands):
    print(f"{name}:")
    total = 0.0
    for r in routes:
        c = route_cost(r, cost_matrix)
        load = sum(demands[i] for i in r)
        feasible = "OK" if load <= VEHICLE_CAPACITY else "OVER CAPACITY!"
        print(f"  route {r}: cost = {c:.2f}, load = {load}/{VEHICLE_CAPACITY} {feasible}")
        total += c
    print(f"  -> {len(routes)} routes, total cost = {total:.2f}\n")
    return total

def compare_solutions(names, sols, cost_matrix, demands):
    costs = []
    for name, routes in zip(names, sols):
        s = solution_summary(name, routes, cost_matrix, demands)
        costs.append(s)
    if costs[0] < costs[1]:
        gap = (costs[1] - costs[0])/costs[0] * 100
        print(f"{names[0]} is better than {names[1]} by {gap:.2f}%.")
    elif costs[1] < costs[0]:
        gap = (costs[0] - costs[1])/costs[1] * 100
        print(f"{names[1]} is better than {names[0]} by {gap:.2f}%.")
    else:
        print("The two solutions have exactly the same cost.")
