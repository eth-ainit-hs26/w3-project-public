"""
Helper functions for training in the Project 3 notebook (Parts 5 and 6).

These used to be long cells in the notebook. The notebook now only calls them:
    setup_logging          Section 5.2   create the result folder and the logger, save the hyperparameters
    load_from_checkpoint   Sections 5.3 and 6.3   rebuild an actor from a saved checkpoint
    save_checkpoint        Section 5.4   save actor, optimizer and learning rate scheduler during training
    read_eval_history      Section 5.4   read the evaluation costs per epoch from a log file
    plot_eval_history      Section 5.4   plot these costs as a learning curve

Nothing here depends on notebook globals. Values such as PROJECT_DIR, DRIVE_DIR or DEVICE are
passed in as arguments.
"""

import ast
import json
import os
import shutil
from dataclasses import asdict, is_dataclass

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from .grouped_actor import ACTOR
from .utilities import Get_Logger, Extract_from_LogFile
from . import explain_plots

# Hyperparameters that define the model architecture (must be the same when a checkpoint is loaded)
MODEL_HYPERPARAMS = ['EMBEDDING_DIM', 'ENCODER_LAYER_NUM', 'HEAD_NUM', 'KEY_DIM', 'FF_HIDDEN_DIM', 'LOGIT_CLIPPING']


def setup_logging(params, PROJECT_DIR, DRIVE_DIR, save_folder_name="TRAIN"):
    '''
    Create a new result folder with a logger and save the hyperparameters of this run.
    WARNING: Every call creates a new folder named after the current timestamp,
    e.g. result/20260619_2130__TRAIN. Call this once per training run.
    Parameters:
        params: the hyperparameters of this run (HyperParams dataclass instance or dict)
        PROJECT_DIR: project folder (on Colab: the folder in the virtual machine)
        DRIVE_DIR: folder where results are persisted (on Colab: Google Drive; locally: same as PROJECT_DIR)
        save_folder_name: suffix of the result folder name
    Returns:
        logger: logger which writes to the notebook output and to <result folder>/log.txt
        result_folder_path: path of the result folder relative to PROJECT_DIR, e.g. ./result/20260619_2130__TRAIN
    '''
    logger, result_folder_path = Get_Logger(save_folder_name)

    # Save the hyperparameters used for this run
    hyper_param_save_path = '{}/used_HYPER_PARAMS.json'.format(result_folder_path)
    with open(hyper_param_save_path, 'w') as f:
        json.dump(asdict(params) if is_dataclass(params) else dict(params), f, indent=4)

    # Copy the folder to drive to persist
    vm_folder = PROJECT_DIR + result_folder_path[1:] # remove '.' prefix from result_folder_path
    drive_folder = DRIVE_DIR + result_folder_path[1:]
    if DRIVE_DIR != PROJECT_DIR: # locally both are the same folder, nothing to copy
        shutil.copytree(vm_folder, drive_folder, dirs_exist_ok=True)
        print("💾 Logging has been set up in folder:", vm_folder, "and copied to:", drive_folder)
    else:
        print("💾 Logging has been set up in folder:", vm_folder)
    return logger, result_folder_path


def save_checkpoint(actor, epoch, result_folder_path, PROJECT_DIR, DRIVE_DIR):
    '''
    Save a checkpoint (snapshot) of the actor, its optimizer and its learning rate scheduler.
    The checkpoint folder and the current log file are also copied to DRIVE_DIR to persist.
    Parameters:
        actor: ACTOR instance with the attributes optimizer and lr_stepper
        epoch: current epoch number, used in the folder name CheckPoint_ep<epoch>
        result_folder_path: result folder of this run as returned by setup_logging (starts with './')
        PROJECT_DIR: project folder (on Colab: the folder in the virtual machine)
        DRIVE_DIR: folder where results are persisted (on Colab: Google Drive; locally: same as PROJECT_DIR)
    Returns:
        checkpoint_folder_path: path of the new checkpoint folder
    '''
    print(f"💾 Saving model checkpoint for epoch #{epoch} ...")
    checkpoint_folder_path = '{}/CheckPoint_ep{:05d}'.format(result_folder_path, epoch)
    os.mkdir(checkpoint_folder_path)

    model_save_path = '{}/ACTOR_state_dic.pt'.format(checkpoint_folder_path)
    torch.save(actor.state_dict(), model_save_path)
    optimizer_save_path = '{}/OPTIM_state_dic.pt'.format(checkpoint_folder_path)
    torch.save(actor.optimizer.state_dict(), optimizer_save_path)
    lr_stepper_save_path = '{}/LRSTEP_state_dic.pt'.format(checkpoint_folder_path)
    torch.save(actor.lr_stepper.state_dict(), lr_stepper_save_path)

    # Copy the checkpoint folder and the current log file to drive to persist
    vm_checkpoint_folder = PROJECT_DIR + checkpoint_folder_path[1:] # remove '.' prefix from checkpoint_folder_path
    drive_checkpoint_folder = DRIVE_DIR + checkpoint_folder_path[1:]
    log_file_path = result_folder_path[1:] + '/log.txt'
    if DRIVE_DIR != PROJECT_DIR: # locally both are the same folder, nothing to copy
        shutil.copytree(vm_checkpoint_folder, drive_checkpoint_folder, dirs_exist_ok=True)
        shutil.copy2(PROJECT_DIR + log_file_path, DRIVE_DIR + log_file_path)
        print("💾 Model checkpoint saved successfully in folder: ", vm_checkpoint_folder, "and copied to: ", drive_checkpoint_folder)
    else:
        print("💾 Model checkpoint saved successfully in folder: ", vm_checkpoint_folder)
    return checkpoint_folder_path


def load_from_checkpoint(training_round, checkpoint_epoch, root_dir, device):
    '''
    Load model, optimizer, and lr_stepper state dicts from a specific checkpoint.
    Parameters:
        training_round: name of the training round, e.g. "20260615_1845__TRAIN"
        checkpoint_epoch: name of the checkpoint folder, e.g. "CheckPoint_ep00020"
        root_dir: where the result folder is saved; should be PROJECT_DIR or DRIVE_DIR
        device: device to load the model on (DEVICE in the notebook)
    Returns:
        actor: ACTOR instance with loaded state dict, optimizer and lr_stepper
    '''
    # Locate saved files
    actor_model_folder = f'{root_dir}/result/{training_round}/{checkpoint_epoch}'
    actor_model_path = f'{actor_model_folder}/ACTOR_state_dic.pt'
    optimizer_save_path = f'{actor_model_folder}/OPTIM_state_dic.pt'
    lr_stepper_save_path = f'{actor_model_folder}/LRSTEP_state_dic.pt'
    actor_config_path = f'{root_dir}/result/{training_round}/used_HYPER_PARAMS.json'
    assert os.path.isdir(actor_model_folder), \
        f"Checkpoint folder not found: {actor_model_folder}. Check training_round, checkpoint_epoch and root_dir."
    with open(actor_config_path, 'r') as f:
        used_hyperparams = json.load(f)

    # Reconstruct the actor with the same architecture as in training
    actor_hyperparams = {k: v for k, v in used_hyperparams.items() if k in MODEL_HYPERPARAMS}
    actor = ACTOR(device=device, **actor_hyperparams).to(device)

    # Initialize optimizer and learning rate scheduler for the actor
    actor.optimizer = optim.Adam(actor.parameters(), lr=used_hyperparams['ACTOR_LEARNING_RATE'],
                                 weight_decay=used_hyperparams['ACTOR_WEIGHT_DECAY'])
    actor.lr_stepper = lr_scheduler.MultiStepLR(actor.optimizer, milestones=used_hyperparams['LR_DECAY_EPOCH'],
                                                gamma=used_hyperparams['LR_DECAY_GAMMA'])

    # Load the saved states
    actor.load_state_dict(torch.load(actor_model_path, map_location=device))
    actor.optimizer.load_state_dict(torch.load(optimizer_save_path, map_location=device))
    actor.lr_stepper.load_state_dict(torch.load(lr_stepper_save_path, map_location=device))

    print(f"✅ Successfully loaded actor model, optimizer, and lr_stepper from checkpoint: {actor_model_folder}")
    return actor


def read_eval_history(result_folder_path):
    '''
    Read the evaluation cost after each epoch from the log file of a training run.
    This also works if training was interrupted, as long as at least one epoch was evaluated.
    Parameters:
        result_folder_path: folder of the training run, which contains log.txt
    Returns:
        eval_result: list with the average evaluation cost after each epoch ([] if nothing was logged yet)
    '''
    line = Extract_from_LogFile(result_folder_path, 'eval_result') # e.g. "eval_result = [26.4, 25.5]"
    if not line.startswith('eval_result'):
        return []
    return list(ast.literal_eval(line.split('=', 1)[1].strip()))


def plot_eval_history(result_folder_path, or_reference_cost=None):
    '''
    Plot the evaluation costs logged during training and save the plot as <result folder>/eval_result.png.
    Parameters:
        result_folder_path: folder of the training run, which contains log.txt
        or_reference_cost: average OR-Tools cost used as reference line (e.g. or_cost.mean() from
                           Section 2.3); None draws the curve without reference
    Returns:
        eval_result: list with the average evaluation cost after each epoch
    '''
    eval_result = read_eval_history(result_folder_path)
    if len(eval_result) == 0:
        print(f"No evaluation results found in {result_folder_path}/log.txt. Train for at least one epoch first.")
        return eval_result
    save_path = f'{result_folder_path}/eval_result.png'
    explain_plots.plot_learning_curve(eval_result, or_reference_cost=or_reference_cost, save_path=save_path)
    print(f"\n📈 Evaluation results plotted and saved to: {save_path}")
    return eval_result
