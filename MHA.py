# Implementation of multi-headed attention (MHA) .
import torch
from torch import nn
from typing import List

class PrepareForMultiHeadAttention(nn.Module):
  def __init__(self , d_model: int , heads: int ,d_k: int , bias: bool):
     super().__init__()
     self.linear = nn.Linear(d_model , heads * d_K, bias=bias)
     self.heads = heads
     self.d_k = d_k
  def forward(self , x: torch.Tensor):
     head_shape = x.shape[:-1]
     x = self.linear(x)
     x = x.view(*head_shape , self.heads , self.d_k)

class MultiHeadAttention(nn.Module):
  def __init__(self, heads: int, d_model: int, dropout_prob: float = 0.1 , bias: bool = True):
    super().__init__()

    self.d_K = d_model // heads
    self.heads = heads

    self.query = PrepareForMultiHeadAttention(d_model , heads , d_k , bias=bias)
    self.Key = PrepareForMultiHeadAttention(d_model , heads , d_k , bias=bias)
    self.Value = PrepareForMultiHeadAttention(d_model , heads , d_k , bias=True)

    self.softmax = nn.Softmax(dim=1)
    self.output = nn.Linear(d_model , d_model)
    self.dropout = nn.Dropout(Dropout_prob)
    self.scale = 1 / math.sqrt(self.d_k)

    self.attn = None

def forward(self , *, query, key, value, mask=None):
    seq_len , batch_size , _ = query.shape

    if mask is not None:
       mask = self.prepare_mask(mask, query.shape, key.shape)

    query = self.query(query)
    key = self.key(key)
    value = self.value(value)

    scores = self.get_scores(query, key)
    scores *= self.scale

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float =('-inf')) 

    attn = self.softmax(scores)
    attn = self.dropout(attn)

    x = torch.einsum("ijbh, jbhd ->ibhd", attn, value)
    self.attn = attn.detach()

    x = x.reshape(seq_len , batch_size, -1)
    return self.output(x)

def get_scores(self, query: torch.Tensor, key: torch.Tensor):
    return torch.einsum('ibhd,jbhd ->ijbh' , query , key)
    x = torch.einsum("ijbh,jbhd ->ibhd", attn , value)

def prepare_mask(self, mask: torch.Tensor , query_shape: List[int] , key_shape: List[int]):
    assert mask.shape[0] == 1 or mask.shape[0] == query.shape[0]
    assert mask.shape[1] == key_shape[0]
    assert mask.shape[2] == 1 or mask.shape[2] == query.shape[1]

    mask = mask.unsqueeze(-1)

    return mask
    
    
