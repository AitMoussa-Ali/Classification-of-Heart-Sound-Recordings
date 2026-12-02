
import torch.nn as nn
from Models.TimeMIL.Attention import AttentionBlock


class TransformerBlock(nn.Module):

    def __init__(
        self,
        d_model=128,
        n_head=4,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attention = AttentionBlock(
            n_embed=d_model,
            n_head=n_head
        )

        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # Multi-head self-attention
        x = x + self.dropout(
            self.attention(self.norm1(x))
        )

        # Feed-forward network
        x = x + self.ffn(self.norm2(x))

        return x