import glob
import os
import random

import numpy as np
import pytorch_lightning as pl
import torch


def find_latest_checkpoint(base_path):
    # Pattern to match all .ckpt files in the base_path recursively
    search_pattern = os.path.join(base_path, 'epoch*', '*.ckpt')
    # List all files matching the pattern
    list_of_files = glob.glob(search_pattern, recursive=True)
    # Find the file with the latest modification time
    if not list_of_files:
        return None
    latest_file = max(list_of_files, key=os.path.getmtime)
    return latest_file


def set_seed(seed_value=42):
    """
    Set seed for reproducibility in PyTorch Lightning based training.

    Args:
    seed_value (int): The seed value to be set for random number generators.
    """
    # Set the random seed for PyTorch
    torch.manual_seed(seed_value)

    # If using CUDA (PyTorch with GPU)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)  # if using multi-GPU

    # Set the random seed for numpy (if using numpy in the project)
    np.random.seed(seed_value)

    # Set the random seed for Python's `random`
    random.seed(seed_value)

    # Set the seed for PyTorch Lightning's internal operations
    pl.seed_everything(seed_value, workers=True)


def mkdirs(path):
    """
    Ensure the path contains the directory.
    
    Args:
    path (str): Path of the directory.
    """
    if not os.path.exists(path):
        os.makedirs(path)


def kaiming_init(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.ConvTranspose2d):
        torch.nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.fill_(0)
            
def mse_loss(x, x_recon):
    return torch.nn.functional.mse_loss(x_recon, x, reduction='sum')/x.size(0)


def bce_loss(x, x_recon):
    x_recon = (x_recon + 1)/2.0
    x = (x + 1)/2.0
    return torch.nn.functional.binary_cross_entropy(x_recon.contiguous().view(-1, 50*4), x.view(-1, 50*4), reduction='sum')/x.size(0)


def kld_loss(z):
    mu = z[0]
    logvar = z[1]
    return -0.5*torch.sum(1+logvar-mu.pow(2)-logvar.exp())/mu.size(0)


def CUDA(val):
    return val.cuda() if torch.cuda.is_available() else val