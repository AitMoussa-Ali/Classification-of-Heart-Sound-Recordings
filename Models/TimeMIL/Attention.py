import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from Models.TimeMIL.rope import RotaryEmbedding

class AttentionBlock(nn.Module):
    
    def __init__(self, n_embed=128, n_head=4):
        super().__init__()
        self.n_head = n_head
        self.size_attention = n_embed // n_head

        self.key = nn.Linear(n_embed, n_embed)
        self.query = nn.Linear(n_embed, n_embed)
        self.value = nn.Linear(n_embed, n_embed)
        self.wo = nn.Linear(n_embed, n_embed)
        self.rope = RotaryEmbedding(self.size_attention)

    
    def forward(self, x):
    
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
    
        k = k.reshape(
            x.shape[0], x.shape[1],
            self.n_head, self.size_attention
        ).transpose(1, 2)
    
        q = q.reshape(
            x.shape[0], x.shape[1],
            self.n_head, self.size_attention
        ).transpose(1, 2)
    
        v = v.reshape(
            x.shape[0], x.shape[1],
            self.n_head, self.size_attention
        ).transpose(1, 2)
    
        # Apply RoPE to Query and Key
        q, k = self.rope(q, k)
    
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / math.sqrt(self.size_attention)
    
        attention_weights = torch.softmax(scores, dim=-1)
    
        output = torch.matmul(attention_weights, v)
    
        output = (
            output.transpose(1, 2)
            .contiguous()
            .reshape(
                x.shape[0],
                x.shape[1],
                self.n_head * self.size_attention
            )
        )
    
        return self.wo(output)
    