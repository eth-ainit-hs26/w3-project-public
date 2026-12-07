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


from asyncio.log import logger
import logging
import os
import datetime
import sys
import pytz
import re

import numpy as np
import torch
from typing import List, Literal
import matplotlib.pyplot as plt
from matplotlib import ticker

########################################
# Get_Logger
########################################
tz = pytz.timezone("Europe/Zurich")

def timetz(*args):
    return datetime.datetime.now(tz).timetuple()

def Get_Logger(SAVE_FOLDER_NAME):
    # make_dir
    #######################################################
    prefix = datetime.datetime.now(tz).strftime("%Y%m%d_%H%M__")
    result_folder_no_postfix = f"./result/{prefix + SAVE_FOLDER_NAME}"

    result_folder_path = result_folder_no_postfix
    folder_idx = 0
    while os.path.exists(result_folder_path):
        folder_idx += 1
        result_folder_path = f"{result_folder_no_postfix}({folder_idx})"

    os.makedirs(result_folder_path)

    # Logger
    #######################################################
    logger = logging.getLogger(result_folder_path) 
    # For Colab: prevent log messages from being propagated to the root logger 
    # and printed multiple times
    logger.propagate = False 

    streamHandler = logging.StreamHandler(sys.stdout)
    fileHandler = logging.FileHandler(f'{result_folder_path}/log.txt')

    formatter = logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    formatter.converter = timetz

    streamHandler.setFormatter(formatter)
    fileHandler.setFormatter(formatter)

    # Force StreamHandler to instantly flush logs to the Colab UI in real-time
    original_emit = streamHandler.emit
    def flushed_emit(record):
        original_emit(record)
        streamHandler.flush()
    streamHandler.emit = flushed_emit

    logger.addHandler(streamHandler)
    logger.addHandler(fileHandler)

    logger.setLevel(level=logging.INFO)

    return logger, result_folder_path

def Extract_from_LogFile(result_folder_path, variable_name):
    logfile_path = f'{result_folder_path}/log.txt'
    with open(logfile_path) as f:
        datafile = f.readlines()
    found = False  # This isn't really necessary
    for line in reversed(datafile):
        if variable_name in line:
            found = True
            m = re.search(variable_name + '[^\n]+', line)
            break
    exec_command = "print('No such variable found!')"
    if found:
        return m.group(0)
    else:
        return exec_command

########################################
# Average_Meter
########################################
class Average_Meter:
 
    def __init__(self, device):
        self.device = device
        self.sum = None
        self.count = None
        self.reset()

    def reset(self):
        self.sum = torch.tensor(0.).to(self.device)
        self.count = 0

    def push(self, some_tensor, n_for_rank_0_tensor=None):
        assert not some_tensor.requires_grad # You get Memory error, if you keep tensors with grad history
        
        rank = len(some_tensor.shape)

        if rank == 0: # assuming "already averaged" Tensor was pushed
            self.sum += some_tensor * n_for_rank_0_tensor
            self.count += n_for_rank_0_tensor
            
        else:
            self.sum += some_tensor.sum()
            self.count += some_tensor.numel()

    def peek(self):
        average = (self.sum / self.count).tolist()
        return average

    def result(self):
        average = (self.sum / self.count).tolist()
        self.reset()
        return average

########################################
# View NN Parameters
########################################

def get_n_params1(model):
    pp = 0
    for p in list(model.parameters()):
        nn_count = 1
        for s in list(p.size()):
            nn_count = nn_count * s
        pp += nn_count
        print(nn_count)
        print(p.shape)
    print("Total: {:d}".format(pp))


def get_n_params2(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print(params)


def get_n_params3(model):
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))


def get_structure(model):
    print(model)



#########################################
# Visualizations
##########################################
from .parameters import MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS
P_SIZES = list(range(MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS + 1))
def visualize_solver_performance(cost_baseline, time_baseline, 
                                 cost_actor=None, time_actor=None,
                                 n_instances_per_size: int=20, eval_seed: int=42, figsize=(20,4),
                                 p_sizes=P_SIZES, baseline_only=False):
    ''' Visualize the performance of multiple solvers on CVRP instances.
        Parameters:
            cost_baseline: Array of shape (len(p_sizes), batch_size) containing costs for the baseline solver
            time_baseline: Array of shape (len(p_sizes),) containing solving times for the baseline solver
            cost_actor: Array of shape (len(p_sizes), batch_size) containing costs for the actor solver
            time_actor: Array of shape (len(p_sizes),) containing solving times for the actor solver
            n_instances_per_size (int): Number of instances evaluated per problem size
            p_sizes: List of problem sizes (number of customers, int)
            eval_seed: Int, Seed used for dataset generation
            baseline_only: Bool, If True, only the baseline solver is plotted
    '''
    if baseline_only:
        fig, ax = plt.subplots(1,2, figsize=figsize)
        # Plot baseline costs
        mu = cost_baseline.mean(axis=1)
        p25 = np.percentile(cost_baseline, 25, axis=1)
        p75 = np.percentile(cost_baseline, 75, axis=1)
        ax[0].plot(p_sizes, mu, marker='o', color='r', label=f"Mean")
        ax[0].fill_between(p_sizes, p25, p75, color='y', alpha=0.2, label=f"Q1-Q3 range")
        ax[0].set_xlabel('Number of Customers'), ax[0].set_ylabel(f'Average Solution Cost')
        ax[0].set_xticks(p_sizes), ax[0].xaxis.set_major_locator(ticker.MultipleLocator(2))
        ax[0].set_title('Baseline Solver Cost', fontsize=16)
        ax[0].legend(), ax[0].grid(True)
        # Plot baseline solving times
        ax[1].plot(p_sizes, time_baseline, marker='o', color='r')
        ax[1].set_xlabel('Number of Customers'), ax[1].set_ylabel(f'Total Solving Time (seconds)')
        ax[1].set_xticks(p_sizes), ax[1].xaxis.set_major_locator(ticker.MultipleLocator(2))
        ax[1].set_title('Total Solving Time', fontsize=16)
        ax[1].grid(True)

        plt.suptitle(f'OR-Tools Performance on {n_instances_per_size} random CVRP instances (seed={eval_seed})', fontsize=22)
        fig.tight_layout()
        return fig
    

    solver_names = ['OR-Tools', 'POMO']
    times = np.stack((time_baseline, time_actor), axis=0) # shape: (2, len(p_sizes))
    costs = np.stack((cost_baseline, cost_actor), axis=0) # shape: (2, len(p_sizes), batch_size)
    # absolute stats
    mu = np.mean(costs, axis=2) # shape: (2, len(p_sizes))
    p25 = np.percentile(costs, 25, axis=2) # shape: (2, len(p_sizes))
    p75 = np.percentile(costs, 75, axis=2) # shape: (2, len(p_sizes))
    # normalized stats
    costs_normalized = cost_actor/cost_baseline # shape: (len(p_sizes), batch_size)
    mu_normalized = np.mean(costs_normalized, axis=1) # shape: (len(p_sizes),)
    p25_normalized = np.percentile(costs_normalized, 25, axis=1) # shape: (len(p_sizes),)
    p75_normalized = np.percentile(costs_normalized, 75, axis=1) # shape: (len(p_sizes),)

    colors = ['y','r']
    def plot_absolute_costs(ax: plt.Axes):
        ''' Plot average costs for multiple solvers '''
        for i, solver_name in enumerate(solver_names):
            ax.plot(p_sizes, mu[i], marker='o', label=f"{solver_name} (mean)", color=colors[i])
            ax.fill_between(p_sizes, p25[i], p75[i], color=colors[i], alpha=0.2, label=f"{solver_name} (Q1-Q3 range)")
        ax.set_xlabel('Number of Customers'), ax.set_ylabel(f'Average Solution Cost')
        ax.set_xticks(range(MIN_NUM_CUSTOMERS, MAX_NUM_CUSTOMERS + 1))
        ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
        ax.set_title('Average Solution Cost', fontsize=16)
        ax.legend(), ax.grid(True)

    def plot_absolute_times(ax: plt.Axes):
        for i, solver_name in enumerate(solver_names):
            ax.plot(p_sizes, times[i], marker='o', label=solver_name, color=colors[i])
        ax.set_xlabel('Number of Customers'), ax.set_ylabel(f'Total Solving Time (seconds)')
        ax.set_xticks(p_sizes), ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
        ax.set_title('Total Solving Time', fontsize=16)
        ax.legend(), ax.grid(True)

    def plot_relative_metrics(ax: plt.Axes, kind=Literal['time', 'cost']):
        ''' Plot relative solution cost or solving times compared to a baseline solver, assumed to be the first solver '''
        if kind == 'time':
            ax.plot(p_sizes, time_actor/time_baseline, marker='o', label=f'{kind.capitalize()}: {solver_names[-1]}', color=colors[-1])
        elif kind == 'cost':
            ax.plot(p_sizes, mu_normalized, marker='o', label=f'{kind.capitalize()}: {solver_names[-1]}', color=colors[-1])
            ax.fill_between(p_sizes, p25_normalized, p75_normalized, color=colors[-1], alpha=0.2, label=f"{solver_names[-1]} (Q1-Q3 range)")
        ax.plot(p_sizes, np.ones(len(p_sizes)), '--', color='b', label='Baseline = 1', alpha=0.7) 
        ax.set_xticks(p_sizes), ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
        ax.set_xlabel('Number of Customers'), ax.set_ylabel(f'Relative {kind.capitalize()} Performance (Baseline = 1)')
        ax.legend()
        ax.set_title(f'{kind.capitalize()} Ratio against Baseline', fontsize=16)
        ax.grid(True)


    fig, ax = plt.subplots(2,2, figsize=figsize)
    plot_absolute_costs(ax[0][0]) # plot average costs
    plot_absolute_times(ax[0][1]) # plot average solving times
    plot_relative_metrics(ax[1][0], kind='cost') # plot relative costs
    plot_relative_metrics(ax[1][1], kind='time') # plot relative times  
    plt.suptitle(f'Solver Performance on {n_instances_per_size} random CVRP instances (seed={eval_seed})', fontsize=22)
    fig.tight_layout()
    
    return fig

#########################################
# Solution format conversion
#########################################
def convert_tour_to_routes(nodes: torch.LongTensor) -> List[List[int]]:
    """
    Convert a sequence of visited nodes (including depots) into a list of routes.
    Each route is a list of nodes starting and ending with the depot (0).
    Consecutive zeros indicate the end of one route and the start of another.
    Trailing zeros that do not indicate additional routes are removed.
    Parameters:
    nodes: list of node indices representing the sequence of visited nodes in the solution, e.g. [0, 3, 2, 0, 1, 0, 0]
    Returns:
    routes: list of routes, where each route is a list of node indices starting and ending with 0, e.g. [[0, 3, 2, 0], [0, 1, 0]]
    """
    nodes = nodes.tolist()
    while len(nodes) > 1 and nodes[-1] == 0 and nodes[-2] == 0:
        nodes.pop()
    routes = []
    current_route = []

    for node in nodes:
        current_route.append(node)
        if node == 0:
            # If we hit a depot and the current route has more than just the starting 0, close it
            if len(current_route) > 1:
                routes.append(current_route)
            current_route = [0] # Start the next route with the depot

    return routes

# ================================================================
# Mixed precision (AMP) settings
# ================================================================
from dataclasses import dataclass


@dataclass(frozen=True)
class AmpConfig:
    '''Automatic mixed precision (AMP) settings for one device (see get_amp_config).'''
    device_type: str        # 'cuda', 'mps' or 'cpu'
    dtype: torch.dtype      # low-precision dtype used inside autocast
    enabled: bool           # whether autocast is used at all
    use_grad_scaler: bool   # float16 needs loss scaling to avoid underflowing gradients; bfloat16 does not

    def autocast(self):
        '''Context manager that runs the enclosed forward computation in mixed precision.'''
        return torch.amp.autocast(device_type=self.device_type, dtype=self.dtype, enabled=self.enabled)


def get_amp_config(device) -> AmpConfig:
    '''Chooses the mixed precision settings for `device` based on what the hardware supports natively.

    Supported Colab GPUs (compute capability = torch.cuda.get_device_capability()):
        - T4  (7.5, Turing):                  float16 Tensor Cores, no native bfloat16 -> float16 + GradScaler
        - A100 (8.0, Ampere), L4 (8.9, Ada):  native bfloat16 -> bfloat16, no GradScaler needed (same range as float32)
    The GPU is detected by its compute capability instead of its name.
    Note: the Colab G4 GPU (RTX PRO 6000, Blackwell) is not supported by the pinned PyTorch version.
    '''
    device_type = torch.device(device).type
    if device_type == 'cuda':
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8: # Ampere or newer
            return AmpConfig('cuda', torch.bfloat16, enabled=True, use_grad_scaler=False)
        return AmpConfig('cuda', torch.float16, enabled=True, use_grad_scaler=True)
    if device_type == 'mps':
        return AmpConfig('mps', torch.float16, enabled=True, use_grad_scaler=False)
    return AmpConfig(device_type, torch.float32, enabled=False, use_grad_scaler=False) # CPU: plain float32


def setup_mixed_precision(device) -> AmpConfig:
    '''Call once after choosing the device. Enables TensorFloat-32 for the remaining float32 matrix
    multiplications on Ampere or newer GPUs and prints the chosen mixed precision settings.'''
    amp = get_amp_config(device)
    if amp.device_type == 'cuda':
        major, minor = torch.cuda.get_device_capability(device)
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        arch_list = torch.cuda.get_arch_list()
        if f"sm_{major}{minor}" not in arch_list and f"sm_{major}0" not in arch_list:
            print(f"⚠️ This GPU (sm_{major}{minor}) is not supported by the installed PyTorch {torch.__version__} "
                  f"(supported: {arch_list}). Please switch to a T4, L4 or A100 runtime.")
        print(f"⚡ GPU: {torch.cuda.get_device_name(device)} (compute capability {major}.{minor}) | "
              f"AMP dtype: {str(amp.dtype).replace('torch.', '')} | GradScaler: {amp.use_grad_scaler} | "
              f"TF32: {major >= 8}")
    else:
        print(f"⚡ Device: {amp.device_type} | AMP enabled: {amp.enabled} | AMP dtype: {str(amp.dtype).replace('torch.', '')}")
    return amp
