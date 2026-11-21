
import torch
import torch.nn as nn
import math

class SinusoidalPositionalEncoding(nn.Module):

    def __init__(self, d_model=128):
        super().__init__()

        self.d_model = d_model

    def forward(self, x):

        # x: (B, N, D)

        B, N, D = x.shape

        positions = torch.arange(
            N,
            device=x.device
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0, D, 2,
                device=x.device
            ) * (-math.log(10000.0) / D)
        )

        pe = torch.zeros(
            N, D,
            device=x.device
        )

        pe[:, 0::2] = torch.sin(
            positions * div_term
        )

        pe[:, 1::2] = torch.cos(
            positions * div_term
        )

        return x + pe.unsqueeze(0)
