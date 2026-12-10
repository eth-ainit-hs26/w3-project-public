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

import numpy as np
from numpy.random._generator import Generator
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Union
from IPython.core.debugger import set_trace

from .parameters import MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS
from .cvrp_generator import CVRPGenerator
NumberType = np.generic | int | float

def CVRP_DATA_LOADER(
    generator: CVRPGenerator,
    num_sample: int, 
    batch_size: int, 
    problem_sizes_mean: Optional[Union[List[NumberType], NumberType]] = None, 
    problem_sizes_std: Optional[Union[List[NumberType], NumberType]] = None, 
    return_edges: bool = False,
    rng: Optional[np.random.Generator] = None,
    device: Optional[Union[str, torch.device]] = None
):
    '''
    Dataloader that generates random CVRP instances on-the-fly.
    The problem sizes (number of customers) are fixed per batch and sampled 
    from a gaussian with specified mean and std before rounding
    Parameters:
        generator: an instance of CVRPGenerator that provides the logic for sampling CVRP instances
        num_sample: total number of instances to generate
        batch_size: batch size for the data loader
        problem_sizes_mean: the means of problem size per batch; if None, set to 50
            (sizes are clipped to [MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS] from source/parameters.py)
        problem_sizes_std: the stds of problem size per batch; if None, set to 0
        return_edges: whether to return the raw edge indices and interpolation factors
        rng: an optional numpy random generator for reproducibility; if None, use the generator from CVRPGenerator
        device: if given (e.g. 'cuda'), the instances are generated batch by batch directly on this device
            (see CVRP_Device_Loader) instead of all up front with numpy on the CPU; the batches are then
            already on the device. If None, the CPU data loader below is used.
     '''
    n_batches = int(np.ceil(num_sample / batch_size))
    
    # Input sanity checks matching your template
    if isinstance(problem_sizes_mean, list):
        assert len(problem_sizes_mean) == n_batches, \
            "Length of problem_sizes_mean must match the number of batches"
        if isinstance(problem_sizes_std, list):
            assert len(problem_sizes_mean) == len(problem_sizes_std), \
                "problem_sizes_mean and problem_sizes_std must have the same length"
                
    problem_sizes_mean = 50 if problem_sizes_mean is None else problem_sizes_mean
    problem_sizes_mean = [problem_sizes_mean] * n_batches if not isinstance(problem_sizes_mean, list) else problem_sizes_mean
    
    problem_sizes_std = 0 if problem_sizes_std is None else problem_sizes_std
    problem_sizes_std = [problem_sizes_std] * n_batches if not isinstance(problem_sizes_std, list) else problem_sizes_std
    
    assert np.all(np.array(problem_sizes_std) >= 0), "problem_sizes_std must be nonnegative"

    if device is not None:
        return CVRP_Device_Loader(
            generator=generator,
            num_sample=num_sample,
            batch_size=batch_size,
            problem_sizes_mean=problem_sizes_mean,
            problem_sizes_std=problem_sizes_std,
            return_edges=return_edges,
            rng=rng,
            device=device
        )
    
    dataset = CVRP_Dataset(
        generator=generator,
        num_sample=num_sample, 
        batch_size=batch_size, 
        problem_sizes_mean=problem_sizes_mean,
        problem_sizes_std=problem_sizes_std,
        return_edges=return_edges,
        rng=generator.rng if rng is None else rng
    )
    
    collate_fn = CVRP_collate_fn_with_edges if return_edges else CVRP_collate_fn
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    return data_loader



class CVRP_Device_Loader:
    '''Generates random CVRP instances batch by batch directly on `device` (e.g. the GPU).

    Compared to CVRP_Dataset + DataLoader, this
      - builds the cost matrices on the device (CVRPGenerator.sample_batch_on_device), which is much
        faster than numpy on the CPU and runs asynchronously while the GPU is still training on the
        previous batch,
      - generates each batch only when it is needed, so the whole epoch never has to be held in memory,
      - skips the per-sample __getitem__ and collate_fn round trip.
    It draws the same random numbers in the same order as CVRP_Dataset, so the same rng seed gives
    the same instances (up to float rounding on MPS).

    Yields (demands, cost_matrix) or (demands, cost_matrix, edge_idx, t) like the CPU data loader:
        demands: LongTensor (batch, problem+1, 1); cost_matrix: FloatTensor (batch, problem+1, problem+1)
    The data is generated while iterating, so the loader can be iterated only once.
    '''
    def __init__(self,
                 generator: CVRPGenerator,
                 num_sample: int,
                 batch_size: int,
                 problem_sizes_mean: List[NumberType],
                 problem_sizes_std: List[NumberType],
                 return_edges: bool = False,
                 rng: Optional[np.random.Generator] = None,
                 device: Union[str, torch.device] = 'cuda'):
        self.generator = generator
        self.num_sample = num_sample
        self.batch_size = batch_size
        self.num_batches = int(np.ceil(num_sample / batch_size))
        self.return_edges = return_edges
        self.device = torch.device(device)
        self.rng = generator.rng if rng is None else rng
        self.generator.rng = self.rng # Set the generator's random number generator to ensure reproducibility
        self._used = False

        # Problem sizes per batch are drawn up front, as in CVRP_Dataset
        self.problem_size_list = np.round(self.rng.normal(problem_sizes_mean, problem_sizes_std))
        self.problem_size_list = np.clip(self.problem_size_list, MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS).astype(int)

    def __len__(self):
        return self.num_batches # number of batches, as len() of a torch DataLoader

    def __iter__(self):
        if self._used:
            raise RuntimeError("CVRP_Device_Loader generates its data while iterating and can be iterated only once; "
                               "create a new data loader instead.")
        self._used = True
        for batch_idx in range(self.num_batches):
            # The last batch is smaller if num_sample is not a multiple of batch_size (as with DataLoader)
            n = min(self.batch_size, self.num_sample - batch_idx * self.batch_size)
            num_locations = self.problem_size_list[batch_idx] + 1 # 1 depot + customers
            # CVRP_Dataset always samples a full batch; do the same to keep the rng stream identical
            edge_idx, ts, demands, cost_matrices = self.generator.sample_batch_on_device(
                batch_size=self.batch_size, num_locations=num_locations, device=self.device)
            edge_idx, ts, demands, cost_matrices = edge_idx[:n], ts[:n], demands[:n], cost_matrices[:n]
            if self.return_edges:
                yield demands[:, :, None], cost_matrices, edge_idx, ts
            else:
                yield demands[:, :, None], cost_matrices


class CVRP_Dataset(Dataset):
    def __init__(self, 
                 generator: CVRPGenerator,
                 num_sample: int, 
                 batch_size: int, 
                 problem_sizes_mean: List[NumberType], 
                 problem_sizes_std: List[NumberType],
                 normalize: bool = True,
                 return_edges: bool = False,
                 rng: Optional[np.random.Generator] = None):
        '''Constructs a dataset of CVRP instances by pre-generating all the data in batches.
        Parameters:
            generator: an instance of CVRPGenerator that provides the logic for sampling CVRP instances
            num_sample: total number of instances to generate
            batch_size: batch size for the dataset
            problem_sizes_mean: the means of problem size per batch
            problem_sizes_std: the stds of problem size per batch
            normalize: whether to normalize the cost matrix by the global max cost across the map
            return_edges: whether to return the raw edge indices and interpolation factors
        '''
        self.generator = generator
        self.num_sample = num_sample
        self.batch_size = batch_size
        self.num_batches = int(np.ceil(num_sample / batch_size))
        self.normalize = normalize
        self.return_edges = return_edges
        if rng is None:
            self.rng = generator.rng
        else:
            self.rng = rng
            self.generator.rng = rng # Set the generator's random number generator to ensure reproducibility

        # 1. Generate dynamic problem sizes per batch
        self.problem_size_list = np.round(self.rng.normal(problem_sizes_mean, problem_sizes_std))
        self.problem_size_list = np.clip(self.problem_size_list, MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS).astype(int)
        
        # 2. Pre-allocate storage lists for the batched data
        self.batches_demands = []
        self.batches_cost_matrix = []
        if self.return_edges:
            self.batches_edge_idx = []
            self.batches_t = []

        # 3. Use sample_batch to generate all data up front
        for batch_idx in range(self.num_batches):
            prob_size = self.problem_size_list[batch_idx]
            num_locations = prob_size + 1  # 1 depot + customers

            # Batch-generated random instances
            edge_idx, ts, demands, cost_matrices = self.generator.sample_batch(
                batch_size=self.batch_size, 
                num_locations=num_locations
            )

            # Append the arrays to our dataset storage
            self.batches_demands.append(demands)
            self.batches_cost_matrix.append(cost_matrices)
            if self.return_edges:
                self.batches_edge_idx.append(edge_idx)
                self.batches_t.append(ts)
                
    def __len__(self):
        return self.num_sample

    def __getitem__(self, index):
        # Determine which batch the index belongs to, and its local position inside that batch
        batch_number = index // self.batch_size
        item_number = index % self.batch_size

        # Extract the single item from our pre-allocated batch tensors
        demands = self.batches_demands[batch_number][item_number]
        cost_matrix = self.batches_cost_matrix[batch_number][item_number] # Shape: (num_locations, num_locations)        
        if self.return_edges:
            edge_idx = self.batches_edge_idx[batch_number][item_number]
            t = self.batches_t[batch_number][item_number]
            return demands, cost_matrix, edge_idx, t
        return demands, cost_matrix

def CVRP_collate_fn(batch):
    demands_tuples, cost_matrix_tuples = zip(*batch)
    
    demands = torch.LongTensor(np.array(demands_tuples))[:,:,None]
    cost_matrix = torch.FloatTensor(np.array(cost_matrix_tuples))

    return demands, cost_matrix

def CVRP_collate_fn_with_edges(batch):
    demands_tuples, cost_matrix_tuples, edge_idx_tuples, t_tuples = zip(*batch)
    
    demands = torch.LongTensor(np.array(demands_tuples))[:,:,None]
    cost_matrix = torch.FloatTensor(np.array(cost_matrix_tuples))
    edge_idx = torch.LongTensor(np.array(edge_idx_tuples))
    t = torch.FloatTensor(np.array(t_tuples))

    return demands, cost_matrix, edge_idx, t

DATALOADER = CVRP_DATA_LOADER # short name

# =========== FEATURE EXTRACTION ===========
def strip_diagonal(matrix):
    """Takes a tensor of shape (B, N, N) and returns a tensor of shape (B, N, N-1)
    containing only the off-diagonal elements.
    """
    B, N, _ = matrix.shape
    device = matrix.device

    # 1. Flatten the last two dimensions to (B, N*N)
    flattened = matrix.reshape(B, N * N)
    # 2. Create a mask for all elements EXCEPT the diagonal indices (0, N+1, 2N+2, ...)
    # There are N*N total elements per sample, and diagonals occur every (N+1) elements.
    diag_indices = torch.arange(0, N * N, N + 1, device=device)
    off_diag_mask = torch.ones(N * N, dtype=torch.bool, device=device)
    off_diag_mask[diag_indices] = False

    # 3. Filter using the mask and reshape to (B, N, N-1)
    # Since the mask is the same for every batch, we can expand it
    return flattened[:, off_diag_mask].reshape(B, N, N - 1)

def compute_batched_features(generator: CVRPGenerator, 
                             cost_matrices: torch.Tensor, 
                             demands: torch.Tensor) -> torch.Tensor:
    '''
    Node feature extraction
    Parameters:
        generator: CVRPGenerator instance containing problem parameters
        cost_matrices: FloatTensor of shape (batch, num_locations, num_locations) with pairwise travel costs
        demands: LongTensor of shape (batch, num_locations, 1) with node demands
    Returns:
        features: FloatTensor of shape (batch, num_locations, NODE_FEATURE_DIM) with extracted node features
    '''
    B, N, _ = cost_matrices.size() # batch size, number of locations (including depot)
    device = cost_matrices.device
    
    # 1. Normalize inputs
    normalized_demands = demands.squeeze(-1) / generator.max_demand
    normalized_costs = cost_matrices / generator.global_max_cost

    # 2. Strip the diagonals out completely
    outbound = strip_diagonal(normalized_costs) # shape: (B, N, N-1)
    inbound = strip_diagonal(normalized_costs.transpose(1,2)) # shape: (B, N, N-1) 

    # 3. Compute Outbound Stats 
    min_out = torch.min(outbound, axis=2).values
    mean_out = torch.mean(outbound, axis=2)
    std_out = torch.std(outbound, axis=2)
    p10_out = torch.quantile(outbound, 0.1, dim=2)
    p50_out = torch.quantile(outbound, 0.5, dim=2)
    p90_out = torch.quantile(outbound, 0.9, dim=2)

    # 4. Compute Inbound Stats (Column-wise: axis=2)
    min_in = torch.min(inbound, axis=2).values
    mean_in = torch.mean(inbound, axis=2)
    std_in = torch.std(inbound, axis=2)
    p10_in = torch.quantile(inbound, 0.1, dim=2)
    p50_in = torch.quantile(inbound, 0.5, dim=2)
    p90_in = torch.quantile(inbound, 0.9, dim=2)

    # 5. Stack into the final Node Feature Tensor
    # Shape before stack: All are (batch_size, num_locations)
    # Shape after stack: (batch_size, num_locations, NODE_FEATURE_DIM)
    features = torch.stack([
        normalized_demands, min_in, min_out, 
        mean_in, mean_out, std_in, std_out, 
        p10_in, p10_out, p50_in, p50_out, p90_in, p90_out
    ], axis=-1)

    return features

####################################
# STATE
####################################

class GROUP_STATE:
    def __init__(self, group_size, data):
        raise NotImplementedError("Implement the GROUP_STATE class in the notebook before using it.")

    def move_to(self, selected_idx_mat):
        raise NotImplementedError("Implement the 'move_to' method in the notebook before using it.")


####################################
# ENVIRONMENT
####################################

class GROUP_ENVIRONMENT:
    def __init__(self, depot_features, node_features, node_demand, cost_matrix):
        raise NotImplementedError("Implement the GROUP_ENVIRONMENT class in the notebook before using it.")

    def reset(self, group_size):
        raise NotImplementedError("Implement the 'reset' method in the notebook before using it.")

    def step(self, selected_idx_mat):
        raise NotImplementedError("Implement the 'step' method in the notebook before using it.")

    def _get_travel_distance(self):
        raise NotImplementedError("Implement the '_get_travel_distance' method in the notebook before using it.")

