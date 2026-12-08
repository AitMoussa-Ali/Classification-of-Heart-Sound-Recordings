import torch.nn as nn
import torch
from Models.Res1dNet31MIL import Res1dNet31Encoder, build_res1dnet31_encoder
from Models.TimeMIL.transformerBlock import TransformerBlock
from Models.TimeMIL.feature_extractor import FeatureExtractor

class TimeMIL(nn.Module):

    def __init__(
        self,
        d_model=128,
        n_head=4,
        num_block=2,
        num_classes=1,
        *,
        encoder_state=None,
        fine_tune_last_stage=False,
    ):
        super().__init__()

        if encoder_state is None:
            self.extractor = FeatureExtractor()
        else:
            self.extractor = build_res1dnet31_encoder(encoder_state, fine_tune_last_stage)
            self.input_projection = nn.Linear(self.extractor.embedding_size, d_model)

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )


        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_head)
            for _ in range(num_block)
        ])
 
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(d_model, num_classes)
        )

    def train(self, mode=True):
        super().train(mode)
        if isinstance(self.extractor, Res1dNet31Encoder):
            self.extractor.eval()
        return self

    def forward(self, x):
        if isinstance(self.extractor, Res1dNet31Encoder):
            x = self.input_projection(self.extractor.encode_bag(x))
        else:
            x = self.extractor(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Bag representation
        x = x[:, 0, :]
        x = self.norm(x)
        x = self.classifier(x)

        return x
