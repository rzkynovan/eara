"""Small ConvNet shared by all three datasets, plus flat-parameter helpers."""
import torch
import torch.nn as nn
from torch.func import functional_call


class ConvNet(nn.Module):
    def __init__(self, in_ch, classes, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 16, 64), nn.ReLU(), nn.Linear(64, classes))

    def forward(self, x):
        return self.head(self.features((x - self.mean) / self.std))


def build(ds):
    x = ds["xtr"]
    mean = x.mean(dim=(0, 2, 3)).tolist()
    std = x.std(dim=(0, 2, 3)).tolist()
    return ConvNet(x.shape[1], ds["classes"], mean, std)


class Flat:
    """Map between a flat parameter vector and the model's named parameters."""

    def __init__(self, model):
        self.model = model
        self.names = [n for n, _ in model.named_parameters()]
        self.shapes = [p.shape for _, p in model.named_parameters()]
        self.sizes = [p.numel() for _, p in model.named_parameters()]
        self.buffers = dict(model.named_buffers())
        self.d = sum(self.sizes)

    def get(self):
        return torch.cat([p.detach().flatten() for p in self.model.parameters()]).clone()

    def unflat(self, w):
        out, i = {}, 0
        for n, s, k in zip(self.names, self.shapes, self.sizes):
            out[n] = w[i:i + k].view(s)
            i += k
        return out

    def forward(self, w, x):
        return functional_call(self.model, {**self.unflat(w), **self.buffers}, (x,))
