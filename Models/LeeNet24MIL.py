"""AudioSet LeeNet24 blocks 1–7 for multiple-instance PCG classification.

The convolution blocks follow the PANNs reference implementation (MIT).
https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py
"""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


PANN_CHECKPOINT = "LeeNet24_mAP=0.336.pth"
PANN_URL = "https://zenodo.org/records/3987831/files/LeeNet24_mAP%3D0.336.pth?download=1"
POOL_STRIDES = (None, 3, 3, 3, 3, 1, 1)


class LeeNetConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, *, stride, pool_stride):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.pool_stride = pool_stride

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        if self.pool_stride is not None:
            x = F.max_pool1d(x, kernel_size=3, stride=self.pool_stride, padding=1)
        return x


class LeeNet24Encoder(nn.Module):
    embedding_size = 512

    def __init__(self):
        super().__init__()
        channels = (1, 64, 96, 128, 128, 256, 256, self.embedding_size)
        self.blocks = nn.Sequential(OrderedDict(
            (f"conv_block{index}", LeeNetConvBlock(
                in_channels, out_channels, stride=3 if index == 1 else 1,
                pool_stride=pool_stride,
            ))
            for index, (in_channels, out_channels, pool_stride) in enumerate(
                zip(channels[:-1], channels[1:], POOL_STRIDES, strict=True), start=1,
            )
        ))

    def forward(self, segments):
        features = self.blocks(segments)
        return features.amax(dim=-1) + features.mean(dim=-1)

    def encode_bag(self, bags):
        batch, windows, samples = bags.shape
        features = self(bags.reshape(batch * windows, 1, samples))
        return features.reshape(batch, windows, self.embedding_size)


def load_pretrained_encoder():
    checkpoint = torch.hub.load_state_dict_from_url(
        PANN_URL, file_name=PANN_CHECKPOINT, map_location="cpu", weights_only=True,
    )
    weights = checkpoint["model"]
    return {
        key: weights[key.removeprefix("blocks.")]
        for key in LeeNet24Encoder().state_dict()
    }


class LeeNet24MIL(nn.Module):
    """Map PCG bags shaped [batch, windows, samples] to one logit per recording."""

    def __init__(self, *, encoder_state):
        super().__init__()
        self.encoder = LeeNet24Encoder()
        self.encoder.load_state_dict(encoder_state, strict=True)
        self.encoder.requires_grad_(False)
        self.encoder.blocks.conv_block7.requires_grad_(True)
        embedding_size = self.encoder.embedding_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(embedding_size),
            nn.Linear(embedding_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )
        self.train()

    def train(self, mode=True):
        super().train(mode)
        for block in list(self.encoder.blocks)[:-1]:
            block.eval()
        return self

    def forward(self, bags):
        embeddings = self.encoder.encode_bag(bags)
        pooled = embeddings.mean(dim=1) + embeddings.amax(dim=1)
        return self.classifier(pooled)
