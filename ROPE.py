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
