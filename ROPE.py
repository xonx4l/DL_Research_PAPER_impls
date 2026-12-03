# An implementation of rotatary positional embedding [ROPE]
import torch
from torch import nn

class ROPE(nn.module):

def __init__(self , d:int , base:int = 10_000):
    super().__init__()

    self.base = base
    self.d = d
    self.cos_cached = None
    self.sin_cached = None

def _build_cache(self , x: torch.Tensor):
    if self.cos_cached is not None and x.shape[0] <= self.cos_cached.shape[0]:
        return 
    seq_len = x.shape[0]
    
