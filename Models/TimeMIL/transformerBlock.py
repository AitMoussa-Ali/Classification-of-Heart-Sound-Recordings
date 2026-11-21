import torch.nn as nn
from Models.TimeMIL.Attention import AttentionBlock

class TransformerBlock(nn.Module):

    def __init__(self, d_model=128, n_head=4):
        super().__init__()

        self.attention = AttentionBlock(
            n_embed=d_model,
            n_head=n_head
        )

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):

        x = self.ln1(x + self.attention(x))

        x = self.ln2(x + self.ffn(x))

        return x