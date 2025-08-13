import torch
import torch.nn as nn

class SharedMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, heads: dict = None):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict()
        for name, out_dim in (heads or {}).items():
            self.heads[name] = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, out_dim))
    def forward(self, x):
        h = self.backbone(x)
        return {name: head(h) for name, head in self.heads.items()}
