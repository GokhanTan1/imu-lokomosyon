from __future__ import annotations

import torch
import torch.nn as nn


class MultiTaskHead(nn.Module):
    def __init__(self, d: int, n_main: int = 5, n_trans: int = 11):
        super().__init__()
        self.main = nn.Linear(d, n_main)
        self.trans = nn.Linear(d, n_trans)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.main(z), self.trans(z)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
