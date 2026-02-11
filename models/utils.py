import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def reparameterize(mu, std):
    eps = torch.randn_like(std)
    return mu + eps * std

def compute_kl(mu1, mu2, logvar1, logvar2):
    batch_size = mu1.size(0)
    assert batch_size != 0
    
    if mu1.data.ndimension() >= 2: # [B, 11520, 120]
        # mu1 = mu1.view(mu1.size(0), mu1.size(-1))
        mu1 = mu1.reshape((mu1.size(0), -1))
        mu2 = mu2.reshape((mu2.size(0), -1))
        logvar1 = logvar1.reshape((logvar1.size(0), -1))
        logvar2 = logvar2.reshape((logvar2.size(0), -1))
        # print(mu1.shape)

    var1 = logvar1.exp()
    var2 = logvar2.exp()
    klds = -0.5 * (1 + logvar1 - logvar2 - var1/var2 - torch.square(mu1 - mu2)/var2)
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)
    return mean_kld

def random_mask(traj, k, mask_value=0):
    """
    Random mask k percent trajs at third dimension (time).
    """
    
    assert 0 <= k <= 1, "k must be float in [0, 1]"
    
    # Input: obj_trajs [B, N, T, D]
    B, num_objects, num_timestamps, box_dim = traj.shape
    num_mask = int(num_timestamps * k)
    
    if isinstance(traj, torch.Tensor):
        masked_traj = traj.clone()
    else:
        masked_traj = traj.copy()
    
    for i in range(B):
        for j in range(num_objects):
            mask_indices = np.random.choice(num_timestamps, num_mask, replace=False)
            
            # mask all values in selected timestamps
            masked_traj[i, j, mask_indices, :] = mask_value
    
    return masked_traj


def mse_loss(x, x_hat):
    return torch.nn.functional.mse_loss(x_hat, x, reduction='sum') / x.size(0)


def kld_loss(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)


def CUDA(val):
    return val.cuda() if torch.cuda.is_available() else val