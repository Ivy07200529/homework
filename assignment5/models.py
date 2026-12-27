"""Small classifiers for DermaMNIST. All weights are initialized from scratch."""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, hidden=256, classes=7):
        super().__init__()
        layers = [nn.Flatten()]
        for width in (3 * 28 * 28, hidden):
            layers.extend([nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.ReLU()])
        self.net = nn.Sequential(*layers, nn.Linear(hidden, classes))

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, widths=(48, 96, 192), classes=7):
        super().__init__()
        layers, cin = [], 3
        for stage, width in enumerate(widths):
            for _ in range(2):
                layers.extend([nn.Conv2d(cin, width, 3, padding=1, bias=False),
                               nn.BatchNorm2d(width), nn.ReLU()])
                cin = width
            if stage < 2:
                layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)  # last ReLU, B x 192 x 7 x 7
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


class Encoder(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.before_attn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.before_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, tokens, collect):
        qkv = self.before_attn(tokens)
        update, weights = self.attn(qkv, qkv, qkv, need_weights=collect,
                                    average_attn_weights=False)
        tokens = tokens + update
        return tokens + self.ffn(self.before_ffn(tokens)), weights


class ViT(nn.Module):
    def __init__(self, patch=4, dim=128, depth=4, heads=4, classes=7, position=True):
        super().__init__()
        self.embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (28 // patch) ** 2 + 1, dim))
        self.encoder = nn.ModuleList(Encoder(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, classes)
        # Keep initialization order fixed, including in the no-position control.
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        if not position:
            self.pos_embed.requires_grad_(False).zero_()

    def forward(self, x, return_attention=False):
        patches = self.embed(x).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls.expand(len(x), -1, -1), patches), 1) + self.pos_embed
        maps = []
        for block in self.encoder:
            tokens, weights = block(tokens, return_attention)
            if return_attention:
                maps.append(weights)
        logits = self.fc(self.norm(tokens)[:, 0])
        return (logits, maps) if return_attention else logits


def build(name, config):
    return {"mlp": MLP, "cnn": CNN, "vit": ViT}[name](**config)
