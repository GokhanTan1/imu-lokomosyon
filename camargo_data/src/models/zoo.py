from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import MultiTaskHead


class LSTMMultiTask(nn.Module):
    def __init__(self, in_ch: int = 18, hidden: int = 27):
        super().__init__()
        self.lstm = nn.LSTM(in_ch, hidden, batch_first=True)
        self.head = MultiTaskHead(hidden)

    def forward(self, x: torch.Tensor):
        h, _ = self.lstm(x)
        z = h[:, -1, :]
        return self.head(z)


class CNNLSTMMultiTask(nn.Module):
    def __init__(self, in_ch: int = 18, conv: int = 15, hidden: int = 20):
        super().__init__()
        self.c1 = nn.Conv1d(in_ch, conv, 5, padding=4)  # causal: pad k-1=4 each side, chomp right
        self.b1 = nn.BatchNorm1d(conv)
        self.c2 = nn.Conv1d(conv, conv, 3, padding=2)   # causal: pad k-1=2 each side, chomp right
        self.b2 = nn.BatchNorm1d(conv)
        self.lstm = nn.LSTM(conv, hidden, batch_first=True)
        self.head = MultiTaskHead(hidden)

    def forward(self, x: torch.Tensor):
        y = x.transpose(1, 2)
        y = F.gelu(self.b1(self.c1(y)[:, :, :-4]))
        y = F.gelu(self.b2(self.c2(y)[:, :, :-2]))
        y = y.transpose(1, 2)
        h, _ = self.lstm(y)
        return self.head(h[:, -1, :])


class TCNBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        pad = dilation * 2
        self.c1 = nn.Conv1d(ch, ch, 3, dilation=dilation, padding=pad)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, 3, dilation=dilation, padding=pad)
        self.b2 = nn.BatchNorm1d(ch)
        self.pad = pad

    def _chomp(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.pad] if self.pad > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self._chomp(self.c1(x))))
        y = self.b2(self._chomp(self.c2(y)))
        return F.relu(y + x)


class TCNMultiTask(nn.Module):
    def __init__(self, in_ch: int = 18, ch: int = 13):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, ch, 1)
        self.blocks = nn.Sequential(TCNBlock(ch, 1), TCNBlock(ch, 2), TCNBlock(ch, 4), TCNBlock(ch, 8), TCNBlock(ch, 16))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = MultiTaskHead(ch)

    def forward(self, x: torch.Tensor):
        y = self.stem(x.transpose(1, 2))
        y = self.blocks(y)
        z = self.pool(y).squeeze(-1)
        return self.head(z)


class WaveNetLite(nn.Module):
    def __init__(self, in_ch: int = 18, ch: int = 12):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, ch, 1)
        self.convs = nn.ModuleList([nn.Conv1d(ch, 2 * ch, 3, padding=d * 2, dilation=d) for d in [1, 2, 4, 8, 16, 32]])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = MultiTaskHead(ch)

    def forward(self, x: torch.Tensor):
        y = self.stem(x.transpose(1, 2))
        for conv in self.convs:
            out = conv(y)
            cut = conv.padding[0]
            out = out[:, :, :-cut] if cut > 0 else out
            a, g = out.chunk(2, dim=1)
            y = y + torch.tanh(a) * torch.sigmoid(g)
        z = self.pool(y).squeeze(-1)
        return self.head(z)


def build_model(name: str, win_size: int, in_ch: int = 18) -> nn.Module:
    key = name.lower()
    if key == "lstm":
        return LSTMMultiTask(in_ch=in_ch)
    if key == "cnn_lstm":
        return CNNLSTMMultiTask(in_ch=in_ch)
    if key == "tcn":
        return TCNMultiTask(in_ch=in_ch)
    if key == "wavenet":
        return WaveNetLite(in_ch=in_ch)
    raise ValueError(f"Unknown model: {name}")
