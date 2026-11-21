import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from Models.TimeMIL.rope import SinusoidalPositionalEncoding
from Models.TimeMIL.transformerBlock import TransformerBlock
from Models.TimeMIL.feature_extractor import FeatureExtractor

class TimeMIL(nn.Module):

    def __init__(
        self,
        d_model=128,
        n_head=4,
        num_block=2,
        num_classes=1
    ):
        super().__init__()

        self.extractor = FeatureExtractor()

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )

        self.rope = SinusoidalPositionalEncoding(d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_head)
            for _ in range(num_block)
        ])

        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):

        # Feature extraction
        x = self.extractor(x)

        # Positional encoding
        x = self.rope(x)

        # CLS token
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        print(x.shape)
        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Bag representation
        x = x[:, 0, :]

        # Classification
        return self.classifier(x)