# Implementation of multi-headed attention (MHA) .
import torch
from torch import nn

class PrepareForMultiHeadAttention(nn.module):
  def __init__(self , d_model: int , heads: int ,d_k: int , bias: bool):
     super().__init__()
     self.linear = nn.Linear(d_model , heads * d_K, bias=bias)
     self.heads = heads
     self.d_k = d_k
  def forward(self , x: torch.Tensor):
     head_shape = x.shape[:-1]
     x = self.linear(x)
     x = x.view(*head_shape , self.heads , self.d_k)
