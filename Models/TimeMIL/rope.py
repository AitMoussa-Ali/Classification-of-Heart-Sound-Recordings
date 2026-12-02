
import torch
import torch.nn as nn
import math


class RotaryEmbedding(nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()

        assert dim % 2 == 0, "Head dimension must be even"

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, dim, 2).float() / dim
            )
        )

        self.register_buffer("inv_freq", inv_freq)

    def rotate_half(self, x):

        x = x.reshape(*x.shape[:-1], -1, 2)

        x1 = x[..., 0]
        x2 = x[..., 1]

        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def forward(self, q, k):

        # q, k: [B, H, T, head_dim]

        T = q.shape[-2]

        positions = torch.arange(
            T,
            device=q.device,
            dtype=self.inv_freq.dtype
        )

        freqs = torch.outer(positions, self.inv_freq)

        # [T, head_dim]
        angles = freqs.repeat_interleave(2, dim=-1)

        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin

        return q, k
