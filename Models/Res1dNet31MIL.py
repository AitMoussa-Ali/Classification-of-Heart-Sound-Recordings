"""Truncated AudioSet Res1dNet31 for recording-level PCG classification.

The residual stages follow the PANNs reference implementation (MIT).
https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py
"""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


PANN_CHECKPOINT = "Res1dNet31_mAP=0.365.pth"
PANN_URL = "https://zenodo.org/records/3987831/files/Res1dNet31_mAP%3D0.365.pth?download=1"


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=2, dilation=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = nn.Identity()
        if stride != 1:
            self.downsample = nn.Sequential(
                nn.AvgPool1d(stride),
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        residual = self.downsample(x)
        main = F.max_pool1d(x, self.stride) if self.stride != 1 else x
        main = F.relu(self.bn1(self.conv1(main)))
        main = F.dropout(main, p=0.1, training=self.training)
        return F.relu(self.bn2(self.conv2(main)) + residual)


class Res1dNet31Encoder(nn.Module):
    embedding_size = 512

    def __init__(self):
        super().__init__()
        self.conv0 = nn.Conv1d(1, 64, 11, stride=5, padding=5, bias=False)
        self.bn0 = nn.BatchNorm1d(64)
        stages = {}
        in_channels = 64
        for index, out_channels in enumerate((64, 128, 256, 512), start=1):
            stride = 1 if index == 1 else 4
            stages[f"layer{index}"] = nn.Sequential(
                ResidualBlock(in_channels, out_channels, stride),
                ResidualBlock(out_channels, out_channels),
            )
            in_channels = out_channels
        # Match the AudioSet checkpoint names for strict loading of the retained tensors.
        self.resnet = nn.Sequential(OrderedDict(stages))

    def forward(self, x):
        features = self.resnet(self.bn0(self.conv0(x)))
        return features.amax(dim=-1) + features.mean(dim=-1)

    def encode_bag(self, bags):
        batch, windows, samples = bags.shape
        embeddings = self(bags.reshape(batch * windows, 1, samples))
        return embeddings.reshape(batch, windows, self.embedding_size)


def load_pretrained_encoder():
    checkpoint = torch.hub.load_state_dict_from_url(
        PANN_URL, file_name=PANN_CHECKPOINT, map_location="cpu", weights_only=True,
    )
    weights = checkpoint["model"]
    keys = Res1dNet31Encoder().state_dict()
    return {key: weights[key] for key in keys}


def build_res1dnet31_encoder(encoder_state, fine_tune_last_stage):
    encoder = Res1dNet31Encoder()
    encoder.load_state_dict(encoder_state, strict=True)
    encoder.requires_grad_(False)
    if fine_tune_last_stage:
        encoder.resnet.layer4.requires_grad_(True)
        for layer in encoder.resnet.layer4.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.requires_grad_(False)
    return encoder.eval()


class Res1dNet31MIL(nn.Module):
    def __init__(self, *, encoder_state, fine_tune_last_stage=True):
        super().__init__()
        self.encoder = build_res1dnet31_encoder(encoder_state, fine_tune_last_stage)
        self.classifier = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1),
        )
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, bags):
        return self.classifier(self.encoder.encode_bag(bags).mean(dim=1))
