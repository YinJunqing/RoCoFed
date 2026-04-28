import torch

def avg(updates):
    return torch.mean(updates, dim=0)
