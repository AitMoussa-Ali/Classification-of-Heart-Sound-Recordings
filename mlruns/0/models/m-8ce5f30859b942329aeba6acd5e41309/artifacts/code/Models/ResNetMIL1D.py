"""Transfer a TorchVision ResNet-18 to mono waveforms and pool window embeddings."""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchvision.models import ResNet18_Weights, resnet18


def _convert_to_1d(module):
    """Keep the horizontal filter axis as the temporal axis."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            channels = 1 if child.in_channels == 3 else child.in_channels
            layer = nn.Conv1d(
                channels, child.out_channels, child.kernel_size[-1],
                stride=child.stride[-1], padding=child.padding[-1],
                dilation=child.dilation[-1], groups=child.groups, bias=False,
            )
            weight = child.weight.detach().sum(dim=-2) / math.sqrt(child.kernel_size[0])
            if channels != child.in_channels:
                weight = weight.sum(dim=1, keepdim=True) / math.sqrt(child.in_channels)
            layer.load_state_dict({"weight": weight})
        elif isinstance(child, nn.BatchNorm2d):
            layer = nn.BatchNorm1d(child.num_features, eps=child.eps, momentum=child.momentum)
            layer.load_state_dict(child.state_dict())
        elif isinstance(child, nn.MaxPool2d):
            layer = nn.MaxPool1d(child.kernel_size, stride=child.stride, padding=child.padding)
        elif isinstance(child, nn.AdaptiveAvgPool2d):
            layer = nn.AdaptiveAvgPool1d(1)
        else:
            _convert_to_1d(child)
            continue
        setattr(module, name, layer)


class ResNetMIL1D(nn.Module):
    """Map packed mono windows to one binary logit per recording."""

    def __init__(
        self, *, weights=ResNet18_Weights.IMAGENET1K_V1, pooling="mean",
        fine_tune_last_stage=False,
    ):
        super().__init__()
        if pooling not in {"mean", "gated"}:
            raise ValueError(f"Unknown pooling method: {pooling}")

        self.encoder = resnet18(weights=weights)
        embedding_size = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        _convert_to_1d(self.encoder)
        self.encoder.requires_grad_(False)
        if fine_tune_last_stage:
            self.encoder.layer4.requires_grad_(True)
            for layer in self.encoder.layer4.modules():
                if isinstance(layer, nn.BatchNorm1d):
                    layer.requires_grad_(False)
        self.pooling = pooling
        if pooling == "gated":
            self.attention_value = nn.Linear(embedding_size, 64)
            self.attention_gate = nn.Linear(embedding_size, 64)
            self.attention_score = nn.Linear(64, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embedding_size), nn.Linear(embedding_size, 256),
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1),
        )
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Keep transferred batch-normalization statistics fixed during PCG training.
        self.encoder.eval()
        return self

    def encode_windows(self, windows):
        """Return one 512-dimensional vector per row of [windows, samples]."""
        return self.encoder(windows.unsqueeze(1))

    def classify_embeddings(self, embeddings, lengths, mask):
        bags = pad_sequence(embeddings.split(lengths), batch_first=True)
        if self.pooling == "gated":
            gated = self.attention_value(bags).tanh() * self.attention_gate(bags).sigmoid()
            scores = self.attention_score(gated).squeeze(-1)
            weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        else:
            weights = mask / mask.sum(dim=1, keepdim=True)
        return self.classifier((bags * weights.unsqueeze(-1)).sum(dim=1)).squeeze(-1)

    def forward(self, windows, lengths=None, mask=None):
        if lengths is not None:
            return self.classify_embeddings(self.encode_windows(windows), lengths, mask)

        # TrainModel supplies [batch, windows, samples] and expects [batch, 1].
        batch, count, samples = windows.shape
        mask = torch.ones((batch, count), dtype=torch.bool, device=windows.device)
        embeddings = self.encode_windows(windows.reshape(batch * count, samples))
        return self.classify_embeddings(embeddings, [count] * batch, mask).unsqueeze(1)
