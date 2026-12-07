"""
Explanatory figures for the Project 3 notebook.

Each function draws one figure that replaces a longer text explanation in the notebook.
The notebook only calls these functions; all plotting code lives here.

Concept figures (Sections 1.2, 2.1, 3.1, 3.2/3.3) use a fixed toy instance and a fixed
seed. They need neither the Zurich road network nor a trained model:
    plot_cvrp_overview        Section 1.2      instance -> solution -> cost per route
    plot_preprocessing_toy    Section 2.1      toy road graph, customers on edges, cheapest path
    plot_node_features        Section 3.1      the 13 node features as a heatmap + map
    plot_actor_dataflow       Sections 3.2/3.3 data flow from instance to action
    plot_masking_step         Section 3.3      action probabilities at one step, with masking

Result figures only change how existing results are shown:
    plot_baseline_scaling     Section 2.3      OR-Tools cost and solving time vs. problem size
    plot_learning_curve       Section 5.4      evaluation cost per epoch vs. OR-Tools reference
    plot_solver_comparison    Section 6.5      gap to OR-Tools and solving time vs. problem size
"""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from .parameters import MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS, MAX_DEMAND
from .cvrp import compute_batched_features

# --------------------------------------------------------------------------- #
# Shared style
# --------------------------------------------------------------------------- #
# Text and chrome
INK = "#0b0b0b"         # primary text
INK_2 = "#52514e"       # secondary text
MUTED = "#8a8984"       # tertiary text, recessive marks
GRID = "#e6e5e1"        # hairline grid
NODE_FILL = "#eeedea"   # neutral node fill
MASKED = "#c9c8c3"      # masked / inactive marks

# Series colours: the same entity keeps the same colour in every figure
BLUE = "#2a78d6"        # POMO actor, primary series
ORANGE = "#eb6834"      # OR-Tools baseline
AQUA = "#1baf7a"        # third route
ROUTE_COLORS = [BLUE, ORANGE, AQUA]
BLUE_DARK = "#1c5cab"   # text on top of the blue ramp

# Sequential ramp (one hue, light -> dark) for heatmaps
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"])


@contextmanager
def _style():
    """Apply the figure style locally, without changing the notebook's global matplotlib settings."""
    rc = {
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "legend.fontsize": 9,
        "font.size": 10, "text.color": INK,
    }
    with plt.rc_context(rc):
        yield


def _finish(fig, save_path=None):
    """Save (optional) and show a figure."""
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def _percent_tick(value, _position=None):
    """Tick label for a signed percentage: '+2 %', '0 %', '-2 %'."""
    return "0 %" if abs(value) < 0.05 else f"{value:+.0f} %"


def _default_p_sizes(n_rows):
    """Problem sizes for the rows of a result array: MIN_NUM_CUSTOMERS, MIN_NUM_CUSTOMERS+1, ..."""
    p_sizes = np.arange(MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS + 1)
    assert len(p_sizes) == n_rows, \
        f"Got results for {n_rows} problem sizes, expected {len(p_sizes)}. Pass p_sizes explicitly."
    return p_sizes


# --------------------------------------------------------------------------- #
# Toy instance used by the concept figures (fixed data, no road network needed)
# --------------------------------------------------------------------------- #
TOY_XY = np.array([[50, 44], [18, 68], [40, 74], [66, 71], [85, 56],
                   [80, 24], [55, 12], [28, 20], [12, 42]], dtype=float)  # node 0 is the depot
TOY_DEMAND = np.array([0, 4, 9, 3, 8, 2, 10, 5, 6])
TOY_CAPACITY = 20
TOY_ROUTES = [[0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 7, 8, 0]]


def _toy_distance():
    """Straight-line distance between all pairs of toy nodes."""
    diff = TOY_XY[:, None, :] - TOY_XY[None, :, :]
    return np.hypot(diff[..., 0], diff[..., 1])


def _toy_cost_matrix(seed=0):
    """Asymmetric toy cost matrix: straight-line distance times a random detour factor per direction."""
    rng = np.random.default_rng(seed)
    cost = _toy_distance() * (1 + 0.35 * rng.random((len(TOY_XY), len(TOY_XY))))
    np.fill_diagonal(cost, 0.0)
    return cost


def _draw_toy_nodes(ax, face=None, edge=None, text_color=None, label_demand=True):
    """Draw depot (square) and customers (circles, area grows with demand) of the toy instance."""
    n = len(TOY_XY)
    face = [NODE_FILL] * n if face is None else face
    edge = [INK_2] * n if edge is None else edge
    text_color = [INK] * n if text_color is None else text_color
    for i, (x, y) in enumerate(TOY_XY):
        if i == 0:
            depot_face = INK if face[0] == NODE_FILL else face[0]
            ax.scatter(x, y, s=330, marker="s", c=[depot_face], edgecolors="white" if depot_face == INK else INK_2,
                       linewidths=2 if depot_face == INK else 1.2, zorder=4)
            ax.text(x, y, "0", ha="center", va="center", color="white" if depot_face == INK else text_color[0],
                    fontsize=10, fontweight="bold", zorder=5)
            continue
        size = 150 + 62 * TOY_DEMAND[i]
        ax.scatter(x, y, s=size, c=[face[i]], edgecolors=[edge[i]], linewidths=1.2, zorder=4)
        ax.text(x, y, str(i), ha="center", va="center", color=text_color[i], fontsize=10,
                fontweight="bold", zorder=5)
        if label_demand:
            ax.annotate(f"d={TOY_DEMAND[i]}", (x, y), textcoords="offset points",
                        xytext=(0, -(np.sqrt(size) / 2 + 9)), ha="center", va="center",
                        fontsize=8, color=INK_2, zorder=5)
    ax.set_xlim(0, 100), ax.set_ylim(-2, 90)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def _draw_leg(ax, a, b, color, lw=2.0, shrink=11, zorder=3):
    """Arrow from toy node a to toy node b."""
    ax.annotate("", xy=TOY_XY[b], xytext=TOY_XY[a], zorder=zorder,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=13,
                                shrinkA=shrink, shrinkB=shrink))


# --------------------------------------------------------------------------- #
# Section 1.2: instance -> solution -> cost
# --------------------------------------------------------------------------- #
def plot_cvrp_overview():
    """One toy CVRP instance in three panels: the instance, a solution, and the cost of each route."""
    dist = _toy_distance()
    route_cost = [sum(dist[a, b] for a, b in zip(r[:-1], r[1:])) for r in TOY_ROUTES]
    route_load = [int(TOY_DEMAND[r].sum()) for r in TOY_ROUTES]
    tour = [0] + [node for r in TOY_ROUTES for node in r[1:]]

    with _style():
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), gridspec_kw={"width_ratios": [1, 1, 0.72]})

        # Panel 1: instance
        ax = axes[0]
        _draw_toy_nodes(ax)
        ax.set_title("1 · Instance: depot and customers")
        ax.text(0.0, -0.04, f"square = depot (node 0) · circle = customer, area grows with demand d\n"
                            f"vehicle capacity = {TOY_CAPACITY} (toy value)",
                transform=ax.transAxes, fontsize=9, color=INK_2, va="top")

        # Panel 2: solution
        ax = axes[1]
        _draw_toy_nodes(ax, label_demand=False)
        for k, route in enumerate(TOY_ROUTES):
            for a, b in zip(route[:-1], route[1:]):
                _draw_leg(ax, a, b, ROUTE_COLORS[k])
            # label the route next to its middle customer, pushed away from the depot
            mid = TOY_XY[route[len(route) // 2]]
            away = (mid - TOY_XY[0]) / np.linalg.norm(mid - TOY_XY[0])
            ax.annotate(f"route {k + 1}\nload {route_load[k]}/{TOY_CAPACITY}", mid, textcoords="offset points",
                        xytext=tuple(away * 34), ha="center", va="center", fontsize=8.5, color=INK_2, zorder=6)
        ax.set_title(f"2 · Solution: {len(TOY_ROUTES)} routes, every customer served once")
        ax.text(0.0, -0.04, "the same solution written as one tour:\n" + r"$\tau$ = " + str(tour),
                transform=ax.transAxes, fontsize=9, color=INK_2, va="top")

        # Panel 3: cost per route
        ax = axes[2]
        xs = np.arange(len(TOY_ROUTES))
        ax.bar(xs, route_cost, width=0.5, color=ROUTE_COLORS)
        for x, c in zip(xs, route_cost):
            ax.text(x, c + max(route_cost) * 0.02, f"{c:.0f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(xs, [f"route {k + 1}" for k in xs])
        ax.set_ylabel("cost of the route (toy units)")
        ax.set_ylim(0, max(route_cost) * 1.15)
        ax.yaxis.grid(True)
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"3 · Cost: {' + '.join(f'{c:.0f}' for c in route_cost)} = {sum(route_cost):.0f}")

        fig.tight_layout(w_pad=3.0)
        fig.subplots_adjust(bottom=0.2)
        _finish(fig)


# --------------------------------------------------------------------------- #
# Section 2.1: preprocessing on a toy road network
# --------------------------------------------------------------------------- #
def plot_preprocessing_toy():
    """Toy road network with 4 intersections: edges with costs, two locations on edges, and the
    cheapest path between them in both directions. Right panel: the resulting apsp matrix."""
    names = ["D", "A", "B", "C"]
    pos = np.array([[0.00, 0.10], [0.92, 0.00], [1.00, 0.86], [0.10, 1.00]])
    # directed road segments: (from, to, length [m], average speed [km/h])
    edges = [(0, 1, 900, 50), (1, 0, 900, 50),   # D <-> A
             (1, 2, 600, 30),                    # A -> B, one-way
             (2, 3, 700, 30), (3, 2, 700, 30),   # B <-> C
             (3, 0, 800, 50), (0, 3, 800, 50)]   # C <-> D
    pairs = {(u, v) for u, v, *_ in edges}
    seconds = lambda length, speed: length / (speed / 3.6)

    # all-pairs cheapest cost between intersections (Floyd-Warshall)
    n = len(names)
    apsp = np.full((n, n), np.inf)
    np.fill_diagonal(apsp, 0.0)
    for u, v, length, speed in edges:
        apsp[u, v] = seconds(length, speed)
    for k in range(n):
        apsp = np.minimum(apsp, apsp[:, [k]] + apsp[[k], :])

    # two locations on edges: p on D->A, q on the one-way street A->B
    (pu, pv, pt), (qu, qv, qt) = (0, 1, 0.5), (1, 2, 0.5)
    cost_p = seconds(900, 50)   # full cost of edge D->A
    cost_q = seconds(600, 30)   # full cost of edge A->B
    forward = (1 - pt) * cost_p + apsp[pv, qu] + qt * cost_q       # p -> A -> q
    backward = (1 - qt) * cost_q + apsp[qv, pu] + pt * cost_p      # q -> B -> C -> D -> p

    def offset(u, v, scale=0.022):
        """Sideways shift so that both directions of a two-way road stay visible."""
        d = (pos[v] - pos[u]) / np.linalg.norm(pos[v] - pos[u])
        return np.array([d[1], -d[0]]) * scale

    def on_edge(u, v, t):
        return pos[u] + t * (pos[v] - pos[u]) + offset(u, v)

    with _style():
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})

        # ---- left: the road network ------------------------------------------------
        for u, v, length, speed in edges:
            off = offset(u, v)
            d = (pos[v] - pos[u]) / np.linalg.norm(pos[v] - pos[u])
            ax.annotate("", xy=pos[v] - d * 0.075 + off, xytext=pos[u] + d * 0.075 + off, zorder=1,
                        arrowprops=dict(arrowstyle="-|>", color=MASKED, lw=1.6, mutation_scale=14))
        # one label per road, placed on the outer side of the square
        label_side = {(0, 1): ((0, -0.085), "center", "top"), (1, 2): ((0.075, 0), "left", "center"),
                      (2, 3): ((0, 0.075), "center", "bottom"), (3, 0): ((-0.075, 0), "right", "center")}
        for u, v, length, speed in edges:
            if (u, v) not in label_side:
                continue
            one_way = (v, u) not in pairs
            shift, ha, va = label_side[(u, v)]
            text = f"{length} m at {speed} km/h\n= {seconds(length, speed):.0f} s" + ("\none-way" if one_way else "")
            ax.text(*((pos[u] + pos[v]) / 2 + shift), text, ha=ha, va=va, fontsize=8.5, color=INK_2)

        def path(points, color):
            """Highlighted path through a list of points, with an arrow head on the last segment."""
            pts = np.array(points)
            ax.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=3.2, solid_capstyle="round", zorder=2)
            ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=3.2, mutation_scale=16,
                                        shrinkA=0, shrinkB=5))

        p, q = on_edge(pu, pv, pt), on_edge(qu, qv, qt)
        # p -> q: rest of edge D->A, then first part of edge A->B
        path([p, pos[1] + offset(0, 1), pos[1] + offset(1, 2), q], BLUE)
        # q -> p: rest of A->B, then B->C, C->D, then first part of D->A
        path([q, pos[2] + offset(1, 2), pos[2] + offset(2, 3), pos[3] + offset(2, 3),
              pos[3] + offset(3, 0), pos[0] + offset(3, 0), pos[0] + offset(0, 1), p], ORANGE)

        ax.scatter(*pos.T, s=1000, c=NODE_FILL, edgecolors=INK_2, linewidths=1.2, zorder=3)
        for i, name in enumerate(names):
            ax.text(*pos[i], f"{name}\n{i}", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=4)
        for point, label, dxy in [(p, "p", (0, 15)), (q, "q", (-15, 0))]:
            ax.scatter(*point, s=130, c=INK, edgecolors="white", linewidths=1.5, zorder=5)
            ax.annotate(label, point, textcoords="offset points", xytext=dxy, ha="center", va="center",
                        fontsize=11, fontweight="bold", zorder=6)

        ax.set_xlim(-0.42, 1.5), ax.set_ylim(-0.66, 1.2)
        ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title("Toy road network: 4 intersections, the street A→B is one-way")
        steps = [
            (INK, "① Intersections are the nodes of the graph. Each gets an index 0, 1, 2, …"),
            (INK, "② Roads are directed edges. Edge cost = length / speed (here: seconds)."),
            (INK, "③ apsp[i][j] = cheapest cost between every pair of intersections (right panel)."),
            (INK, "④ Depot and customers lie on an edge u→v at a fraction t:  p = u + t·(v − u)."),
            (BLUE, f"⑤ cost(p→q) = rest of p's edge + apsp[A][A] + first part of q's edge "
                   f"= {(1 - pt) * cost_p:.0f} + {apsp[pv, qu]:.0f} + {qt * cost_q:.0f} = {forward:.0f} s"),
            (ORANGE, f"    cost(q→p) = {(1 - qt) * cost_q:.0f} + apsp[B][D] + {pt * cost_p:.0f} "
                     f"= {(1 - qt) * cost_q:.0f} + {apsp[qv, pu]:.0f} + {pt * cost_p:.0f} = {backward:.0f} s"
                     f"   (around the block, because A→B is one-way)"),
        ]
        for k, (color, text) in enumerate(steps):
            ax.text(-0.38, -0.3 - 0.066 * k, text, fontsize=9.3, va="center")
            if color != INK:
                ax.plot([-0.405, -0.405], [-0.3 - 0.066 * k - 0.024, -0.3 - 0.066 * k + 0.024],
                        color=color, lw=4, solid_capstyle="butt", clip_on=False)

        # ---- right: the apsp matrix ------------------------------------------------
        im = ax2.imshow(apsp, cmap=SEQ_CMAP, vmin=0, vmax=apsp.max() * 1.05)
        ticks = [f"{name} ({i})" for i, name in enumerate(names)]
        ax2.set_xticks(range(n), ticks), ax2.set_yticks(range(n), ticks)
        ax2.set_xlabel("to j"), ax2.set_ylabel("from i")
        ax2.tick_params(length=0)
        for side in ("left", "bottom"):
            ax2.spines[side].set_visible(False)
        for i in range(n):
            for j in range(n):
                ax2.text(j, i, f"{apsp[i, j]:.0f}", ha="center", va="center", fontsize=11,
                         color="white" if apsp[i, j] > apsp.max() * 0.55 else INK)
        for (i, j), color in [((pv, qu), BLUE), ((qv, pu), ORANGE)]:
            ax2.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=color, lw=3, zorder=3))
        ax2.set_title("③ apsp[i][j] in seconds")
        ax2.text(0.0, -0.2, f"Not symmetric: A→B = {apsp[1, 2]:.0f} s, but B→A = {apsp[2, 1]:.0f} s.\n"
                            "Outlined cells are the two lookups used in step ⑤.",
                 transform=ax2.transAxes, fontsize=9.3, color=INK_2, va="top")
        fig.colorbar(im, ax=ax2, shrink=0.7, label="seconds", pad=0.03).outline.set_visible(False)

        fig.tight_layout(w_pad=2.0)
        _finish(fig)


# --------------------------------------------------------------------------- #
# Section 2.3: OR-Tools cost and solving time vs. problem size
# --------------------------------------------------------------------------- #
def plot_baseline_scaling(cost_baseline, time_baseline, n_instances_per_size, eval_seed=None, p_sizes=None):
    """Cost and solving time of the baseline solver against the number of customers, in one figure.
    Parameters:
        cost_baseline: array of shape (len(p_sizes), n_instances_per_size) with solution costs
        time_baseline: array of shape (len(p_sizes),) with the total solving time per problem size
        n_instances_per_size: number of instances solved per problem size
        eval_seed: seed used to generate the instances (only shown in the title)
        p_sizes: problem sizes; default MIN_NUM_CUSTOMERS..MAX_NUM_CUSTOMERS
    Returns:
        fig: the matplotlib figure
    """
    cost_baseline, time_baseline = np.asarray(cost_baseline), np.asarray(time_baseline)
    p_sizes = _default_p_sizes(len(cost_baseline)) if p_sizes is None else np.asarray(p_sizes)
    mean = cost_baseline.mean(axis=1)
    q1, q3 = np.percentile(cost_baseline, [25, 75], axis=1)

    with _style():
        fig, (ax_cost, ax_time) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)

        ax_cost.fill_between(p_sizes, q1, q3, color=ORANGE, alpha=0.18, linewidth=0,
                             label="middle 50 % of instances (Q1–Q3)")
        ax_cost.plot(p_sizes, mean, color=ORANGE, lw=2, marker="o", ms=4, label="mean")
        ax_cost.set_ylabel("solution cost (L of fuel)")
        ax_cost.set_title("Solution cost")
        ax_cost.legend(loc="upper left")
        ax_cost.grid(True)

        ax_time.plot(p_sizes, time_baseline, color=ORANGE, lw=2, marker="o", ms=4)
        ax_time.set_ylabel(f"seconds for {n_instances_per_size} instances")
        ax_time.set_xlabel("number of customers")
        ax_time.set_title("Solving time")
        ax_time.set_ylim(bottom=0)
        ax_time.grid(True)
        ax_time.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=16))
        ax_time.set_xlim(p_sizes[0] - 0.5, p_sizes[-1] + 0.5)

        for ax, values in ((ax_cost, mean), (ax_time, time_baseline)):
            growth = values[-1] / values[0]
            ax.text(0.99, 0.06, f"×{growth:.1f} from {p_sizes[0]} to {p_sizes[-1]} customers",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK_2)

        seed_text = "" if eval_seed is None else f", seed={eval_seed}"
        fig.suptitle(f"OR-Tools on {n_instances_per_size} random instances per problem size{seed_text}",
                     x=0.01, ha="left", fontsize=13, fontweight="bold")
        fig.tight_layout()
        _finish(fig)
    return fig


# --------------------------------------------------------------------------- #
# Section 3.1: node features
# --------------------------------------------------------------------------- #
FEATURE_NAMES = ["demand", "min_in", "min_out", "mean_in", "mean_out", "std_in", "std_out",
                 "p10_in", "p10_out", "p50_in", "p50_out", "p90_in", "p90_out"]


def plot_node_features(color_by="mean_out", seed=0):
    """The node features of the toy instance as a heatmap (one row per node), next to a map on which
    each node is coloured by one of the features.
    Parameters:
        color_by: name of the feature shown on the map, one of FEATURE_NAMES
        seed: seed for the asymmetric toy cost matrix
    """
    assert color_by in FEATURE_NAMES, f"color_by must be one of {FEATURE_NAMES}"
    cost = _toy_cost_matrix(seed)
    toy_generator = SimpleNamespace(max_demand=MAX_DEMAND, global_max_cost=cost.max())
    features = compute_batched_features(
        toy_generator,
        torch.tensor(cost, dtype=torch.float32)[None],
        torch.tensor(TOY_DEMAND, dtype=torch.long)[None, :, None],
    )[0].numpy()                                            # shape = (num_nodes, NODE_FEATURE_DIM)
    assert features.shape[1] == len(FEATURE_NAMES), "FEATURE_NAMES is out of sync with compute_batched_features"
    n_nodes, n_feat = features.shape
    col = FEATURE_NAMES.index(color_by)
    vmax = max(1.0, features.max())
    text_color = lambda value: "white" if value > 0.55 * vmax else INK

    with _style():
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.75, 1]})

        # ---- left: heatmap, one row per node ----------------------------------------
        ax.imshow(features, cmap=SEQ_CMAP, vmin=0, vmax=vmax, aspect="auto")
        for i in range(n_nodes):
            for j in range(n_feat):
                ax.text(j, i, f"{features[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color=text_color(features[i, j]))
        ax.set_xticks(range(n_feat), FEATURE_NAMES, rotation=40, ha="right")
        ax.set_yticks(range(n_nodes), ["0 (depot)"] + [str(i) for i in range(1, n_nodes)])
        ax.set_ylabel("node")
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks(np.arange(-0.5, n_feat), minor=True), ax.set_yticks(np.arange(-0.5, n_nodes), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.add_patch(Rectangle((col - 0.5, -0.5), 1, n_nodes, fill=False, ec=INK, lw=2, zorder=3, clip_on=False))
        ax.set_title(f"{n_feat} features per node (all scaled to roughly 0–1)")
        ax.text(0.0, -0.27, "in = cost of driving to this node, out = cost of driving away from it.  "
                            "min / mean / std / p10 / p50 / p90 are taken over all other nodes.",
                transform=ax.transAxes, fontsize=9, color=INK_2, va="top")

        # ---- right: toy map coloured by one feature ---------------------------------
        # the colour scale is stretched to the range of this one column, so that differences are visible
        values = features[:, col]
        norm = plt.Normalize(values.min(), values.max())
        face = [SEQ_CMAP(norm(v)) for v in values]
        _draw_toy_nodes(ax2, face=face, text_color=["white" if norm(v) > 0.55 else INK for v in values])
        ax2.set_title(f"Map coloured by {color_by} (outlined column)")
        ax2.text(0.0, -0.04, "colour scale stretched to the range of this column · circle area = demand",
                 transform=ax2.transAxes, fontsize=9, color=INK_2, va="top")
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ_CMAP), ax=ax2, shrink=0.75, pad=0.02,
                     label=color_by).outline.set_visible(False)

        fig.tight_layout(w_pad=2.5)
        _finish(fig)


# --------------------------------------------------------------------------- #
# Sections 3.2 / 3.3: data flow through the actor
# --------------------------------------------------------------------------- #
def plot_actor_dataflow():
    """Data-flow diagram of the actor: instance -> features -> encoder -> embeddings -> decoder
    -> mask -> probabilities -> action, with the loop back to the next decoding step."""
    with _style():
        fig, ax = plt.subplots(figsize=(15, 6.0))
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.axis("off")

        def band(y, height, label):
            ax.add_patch(FancyBboxPatch((0.005, y), 0.99, height, boxstyle="round,pad=0,rounding_size=0.015",
                                        fc="#f7f6f3", ec="none", zorder=0))
            ax.text(0.008, y + height + 0.022, label, fontsize=10, color=INK_2, fontweight="bold", va="center")

        def box(x, y, w, h, title, body, color=None):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                        fc="white", ec=color or MUTED, lw=2.0 if color else 1.0, zorder=2))
            ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="center", fontsize=10.5,
                    fontweight="bold", zorder=3)
            ax.text(x + w / 2, y + (h - 0.07) / 2, body, ha="center", va="center", fontsize=9,
                    color=INK_2, zorder=3, linespacing=1.35)
            return dict(left=(x, y + h / 2), right=(x + w, y + h / 2), top=(x + w / 2, y + h),
                        bottom=(x + w / 2, y))

        def arrow(start, end, label=None, rad=0.0, label_xy=None, color=INK_2):
            ax.annotate("", xy=end, xytext=start, zorder=1,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=14,
                                        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
            if label:
                lx, ly = label_xy or ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.03)
                ax.text(lx, ly, label, ha="center", va="center", fontsize=8.5, color=INK_2, zorder=3,
                        bbox=dict(fc="#f7f6f3", ec="none", pad=1.5))

        band(0.56, 0.385, "ENCODER · runs once per instance (Section 3.2)")
        band(0.03, 0.455, "DECODER · runs once per step of the tour (Section 3.3)")

        # top row
        y, h = 0.59, 0.25
        instance = box(0.03, y, 0.18, h, "CVRP instance", "demands: N+1 numbers\ncost matrix: (N+1) × (N+1)")
        feats = box(0.28, y, 0.17, h, "Node features", "13 numbers per node\n(Section 3.1)")
        encoder = box(0.52, y, 0.19, h, "Transformer encoder", "every node looks at\nall other nodes (attention)", BLUE)
        embed = box(0.78, y, 0.19, h, "Embeddings",
                    "one vector $\\mathbf{h}_i$ per node\n+ graph embedding $\\bar{\\mathbf{h}}$ (their mean)")
        arrow(instance["right"], feats["left"])
        arrow(feats["right"], encoder["left"])
        arrow(encoder["right"], embed["left"])
        arrow((instance["top"][0] + 0.03, instance["top"][1]), (encoder["top"][0] - 0.03, encoder["top"][1]),
              label="cost matrix goes into the attention scores", rad=-0.13, label_xy=(0.37, 0.905))

        # bottom row
        y, h = 0.14, 0.25
        state = box(0.03, y, 0.18, h, "Current state", "current node\nremaining capacity\nvisited customers")
        decoder = box(0.28, y, 0.20, h, "Decoder",
                      "query = [$\\bar{\\mathbf{h}}$, $\\mathbf{h}_{\\mathrm{current}}$, remaining capacity]\n"
                      "→ one score per node", BLUE)
        mask = box(0.545, y, 0.15, h, "Mask", "score = −∞ if visited\nor demand too large")
        probs = box(0.755, y, 0.10, h, "Softmax", "probability\nper node")
        action = box(0.905, y, 0.075, h, "Action", "next\nnode")
        arrow(state["right"], decoder["left"])
        arrow(decoder["right"], mask["left"])
        arrow(mask["right"], probs["left"])
        arrow(probs["right"], action["left"])
        arrow((embed["bottom"][0] - 0.05, embed["bottom"][1]), (decoder["top"][0] + 0.04, decoder["top"][1]),
              label="embeddings are reused at every step", label_xy=(0.70, 0.525))
        arrow((state["bottom"][0] + 0.05, state["bottom"][1]), (mask["bottom"][0] - 0.03, mask["bottom"][1]),
              rad=0.14, label="which nodes are infeasible", label_xy=(0.37, 0.085))
        # loop: action -> state
        ax.annotate("", xy=(state["bottom"][0] - 0.05, state["bottom"][1]),
                    xytext=(action["bottom"][0], action["bottom"][1]), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8, mutation_scale=14,
                                    connectionstyle="bar,fraction=-0.085", shrinkA=2, shrinkB=2))
        ax.text(0.74, 0.062, "environment updates the state · repeat until all customers are served",
                ha="center", va="center", fontsize=8.5, color=INK_2, bbox=dict(fc="#f7f6f3", ec="none", pad=1.5))
        ax.text(action["top"][0], action["top"][1] + 0.035, "training: sample\ninference: argmax",
                ha="center", va="center", fontsize=8.5, color=INK_2)

        fig.tight_layout()
        _finish(fig)


# --------------------------------------------------------------------------- #
# Section 3.3: masking at one decoding step
# --------------------------------------------------------------------------- #
def plot_masking_step(seed=0):
    """Action probabilities at one decoding step of the toy instance. Masked nodes (already visited,
    or demand larger than the remaining capacity) are grey and get probability 0.
    The scores are toy values (closer nodes score higher), not the output of a trained model."""
    tour_so_far = [0, 1, 2]
    current = tour_so_far[-1]
    remaining = TOY_CAPACITY - int(TOY_DEMAND[tour_so_far].sum())
    n = len(TOY_XY)
    nodes = np.arange(n)

    visited = np.isin(nodes, tour_so_far[1:])                 # the depot may be visited again
    too_large = (TOY_DEMAND > remaining) & ~visited
    masked = visited | too_large

    rng = np.random.default_rng(seed)
    scores = -_toy_distance()[current] / 22 + 0.25 * rng.standard_normal(n)
    softmax = lambda s: np.exp(s - s.max()) / np.exp(s - s.max()).sum()
    prob_unmasked = softmax(scores)                           # what the decoder would output without a mask
    prob = softmax(np.where(masked, -np.inf, scores))         # with the mask: infeasible nodes get 0

    with _style():
        fig, (ax_map, ax) = plt.subplots(1, 2, figsize=(14.5, 4.9), gridspec_kw={"width_ratios": [1, 1.55]})

        # ---- left: the state on the map ----------------------------------------------
        face = [MASKED if masked[i] else "#cde2fb" for i in nodes]
        edge = [MUTED if masked[i] else BLUE for i in nodes]
        _draw_toy_nodes(ax_map, face=face, edge=edge)
        for a, b in zip(tour_so_far[:-1], tour_so_far[1:]):
            _draw_leg(ax_map, a, b, INK_2)
        ax_map.scatter(*TOY_XY[current], s=150 + 62 * TOY_DEMAND[current] + 260, facecolors="none",
                       edgecolors=INK, linewidths=2, zorder=3)
        ax_map.annotate("vehicle is here", TOY_XY[current], textcoords="offset points", xytext=(0, 26),
                        ha="center", fontsize=9, fontweight="bold")
        ax_map.set_title(f"State: tour so far {tour_so_far}")
        ax_map.text(0.0, -0.04, f"remaining capacity = {TOY_CAPACITY} − {TOY_DEMAND[1]} − {TOY_DEMAND[2]} = {remaining}\n"
                                "blue = feasible next node · grey = masked",
                    transform=ax_map.transAxes, fontsize=9, color=INK_2, va="top")

        # ---- right: probabilities ------------------------------------------------------
        width = 0.55
        ax.bar(nodes[~masked], prob[~masked], width=width, color=BLUE,
               label="feasible: probability of being chosen next")
        ax.bar(nodes[masked], prob_unmasked[masked], width=width, color=MASKED, hatch="///", edgecolor="white",
               linewidth=0, label="masked: what the score alone would give, set to 0 by the mask")
        for i in nodes:
            if masked[i]:
                reason = "already visited" if visited[i] else f"demand {TOY_DEMAND[i]} > {remaining}"
                ax.text(i, prob_unmasked[i] + 0.008, f"→ 0\n{reason}", ha="center", va="bottom",
                        fontsize=8.5, color=INK_2)
            else:
                ax.text(i, prob[i] + 0.008, f"{prob[i]:.2f}", ha="center", va="bottom", fontsize=9)
        labels = ["0\n(depot)"] + [f"{i}\nd={TOY_DEMAND[i]}" for i in nodes[1:]]
        ax.set_xticks(nodes, labels)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel("next node")
        ax.set_ylabel("probability")
        ax.set_ylim(0, max(prob.max(), prob_unmasked[masked].max()) * 1.32)
        ax.yaxis.grid(True)
        ax.legend(loc="upper right")
        ax.set_title("Action probabilities at this step")

        fig.tight_layout(w_pad=3.0)
        fig.subplots_adjust(bottom=0.2)
        _finish(fig)


# --------------------------------------------------------------------------- #
# Section 5.4: learning curve
# --------------------------------------------------------------------------- #
def plot_learning_curve(eval_result, or_reference_cost=None, save_path=None):
    """Evaluation cost after each training epoch, with the OR-Tools average as a reference line and
    the relative gap to OR-Tools in % on the right axis.
    Parameters:
        eval_result: list with the average evaluation cost after each epoch
        or_reference_cost: average OR-Tools cost on instances of the same sizes (e.g. or_cost.mean()
                           from Section 2.3); None draws the curve without reference
        save_path: where to save the figure as png; None does not save
    Returns:
        fig: the matplotlib figure
    """
    eval_result = np.asarray(eval_result, dtype=float)
    epochs = np.arange(1, len(eval_result) + 1)

    with _style():
        fig, ax = plt.subplots(figsize=(10, 4.8))
        line, = ax.plot(epochs, eval_result, color=BLUE, lw=2, marker="o", ms=4)
        ax.set_xlabel("epoch")
        ax.set_ylabel("average tour cost (L of fuel)")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.grid(True)
        ax.margins(x=0.03)

        last_text = f"POMO actor, epoch {epochs[-1]}: {eval_result[-1]:.2f}"
        if or_reference_cost is not None:
            ref = float(or_reference_cost)
            gap = lambda cost: (cost / ref - 1) * 100
            ax.axhline(ref, color=ORANGE, lw=2, label=f"OR-Tools average: {ref:.2f}")
            lo, hi = min(eval_result.min(), ref), max(eval_result.max(), ref)
            pad = 0.08 * (hi - lo if hi > lo else 1.0)
            ax.set_ylim(lo - pad, hi + pad)
            gap_axis = ax.secondary_yaxis("right", functions=(gap, lambda g: ref * (1 + g / 100)))
            gap_axis.set_ylabel("gap to OR-Tools (%)")
            gap_axis.yaxis.set_major_formatter(ticker.FuncFormatter(_percent_tick))
            gap_axis.spines["right"].set_visible(False)
            last_text += f" ({gap(eval_result[-1]):+.1f} % vs. OR-Tools)"
            ax.set_title("Evaluation cost after each epoch, compared with OR-Tools")
        else:
            ax.set_title("Evaluation cost after each epoch")
        line.set_label(last_text)
        ax.legend(loc="upper right")

        fig.tight_layout()
        _finish(fig, save_path)
    return fig


# --------------------------------------------------------------------------- #
# Section 6.5: POMO actor vs. OR-Tools
# --------------------------------------------------------------------------- #
def plot_solver_comparison(cost_baseline, time_baseline, cost_actor, time_actor,
                           n_instances_per_size, eval_seed=None, p_sizes=None, save_path=None):
    """Gap of the actor to OR-Tools and solving time of both solvers against the problem size.
    Parameters:
        cost_baseline, cost_actor: arrays of shape (len(p_sizes), n_instances_per_size) with solution
                                   costs of OR-Tools and of the actor on the same instances
        time_baseline, time_actor: arrays of shape (len(p_sizes),) with total solving times
        n_instances_per_size: number of instances per problem size
        eval_seed: seed used to generate the instances (only shown in the title)
        p_sizes: problem sizes; default MIN_NUM_CUSTOMERS..MAX_NUM_CUSTOMERS
        save_path: where to save the figure as png; None does not save
    Returns:
        fig: the matplotlib figure
    """
    cost_baseline, cost_actor = np.asarray(cost_baseline, dtype=float), np.asarray(cost_actor, dtype=float)
    time_baseline, time_actor = np.asarray(time_baseline, dtype=float), np.asarray(time_actor, dtype=float)
    p_sizes = _default_p_sizes(len(cost_baseline)) if p_sizes is None else np.asarray(p_sizes)

    gap = (cost_actor / cost_baseline - 1) * 100            # per instance, shape = (len(p_sizes), n)
    gap_mean = gap.mean(axis=1)
    gap_q1, gap_q3 = np.percentile(gap, [25, 75], axis=1)

    with _style():
        fig, (ax_gap, ax_time) = plt.subplots(1, 2, figsize=(15, 5.2))

        # ---- left: gap to OR-Tools ---------------------------------------------------
        ax_gap.axhline(0, color=ORANGE, lw=2, label="OR-Tools (reference, gap = 0 %)")
        ax_gap.fill_between(p_sizes, gap_q1, gap_q3, color=BLUE, alpha=0.18, linewidth=0,
                            label="POMO: middle 50 % of instances (Q1–Q3)")
        ax_gap.plot(p_sizes, gap_mean, color=BLUE, lw=2, marker="o", ms=4, label="POMO: mean gap")
        ax_gap.set_xlabel("number of customers")
        ax_gap.set_ylabel("cost gap to OR-Tools (%)")
        ax_gap.yaxis.set_major_formatter(ticker.FuncFormatter(_percent_tick))
        ax_gap.grid(True)
        ax_gap.legend(loc="best")
        ax_gap.set_title(f"Solution cost: mean gap {gap.mean():+.1f} % (below 0 % = POMO is cheaper)")

        # ---- right: solving time -------------------------------------------------------
        ax_time.plot(p_sizes, time_baseline, color=ORANGE, lw=2, marker="o", ms=4, label="OR-Tools")
        ax_time.plot(p_sizes, time_actor, color=BLUE, lw=2, marker="o", ms=4, label="POMO")
        ax_time.set_yscale("log")
        ax_time.set_xlabel("number of customers")
        ax_time.set_ylabel(f"seconds for {n_instances_per_size} instances (log scale)")
        ax_time.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax_time.yaxis.set_minor_locator(ticker.LogLocator(subs=[2, 5]))
        ax_time.yaxis.set_minor_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax_time.grid(True, which="both")
        ax_time.legend(loc="best")
        speedup = time_baseline.sum() / time_actor.sum()
        ax_time.set_title(f"Solving time: POMO is {speedup:.1f}× {'faster' if speedup >= 1 else 'as fast'} in total")

        for ax in (ax_gap, ax_time):
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=16))
            ax.set_xlim(p_sizes[0] - 0.5, p_sizes[-1] + 0.5)

        seed_text = "" if eval_seed is None else f", seed={eval_seed}"
        fig.suptitle(f"POMO actor vs. OR-Tools on {n_instances_per_size} random instances per problem size{seed_text}",
                     x=0.01, ha="left", fontsize=13, fontweight="bold")
        fig.tight_layout()
        _finish(fig, save_path)
    return fig
