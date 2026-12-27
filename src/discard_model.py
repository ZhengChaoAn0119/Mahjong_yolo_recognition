"""
discard_model.py
Small ResNet-over-tile-axis model for discard recommendation, in the style of
Mortal's state encoding (per-tile-type channels) but scaled down for a single
consumer GPU trained purely via supervised learning (no RL fine-tuning).

Input:
  channels: (B, N_CHAN, 34) - per-tile-type counts (own hand/melds/discards,
            each opponent's melds/discards, dora indicators)
  scalars : (B, N_SCALAR)   - round/seat wind, scores, riichi flags, shanten, etc.

Output:
  policy_logits: (B, 34) - which tile to discard (behavior-cloned from real players)
  value        : (B,)    - predicted score delta for the current kyoku
"""
import torch
import torch.nn as nn

N_CHAN, N_TILES, N_SCALAR = 10, 34, 26


class ResBlock1d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(c)
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(x + h)


class DiscardNet(nn.Module):
    def __init__(self, channels: int = 128, n_blocks: int = 8, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(N_CHAN, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock1d(channels) for _ in range(n_blocks)])
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.fuse = nn.Sequential(
            nn.Linear(channels + N_SCALAR, channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.policy_head = nn.Linear(channels, N_TILES)
        self.value_head  = nn.Linear(channels, 1)

    def forward(self, channels: torch.Tensor, scalars: torch.Tensor):
        h = self.stem(channels)          # (B, C, 34)
        h = self.blocks(h)               # (B, C, 34)
        h = self.pool(h).squeeze(-1)     # (B, C)
        h = self.fuse(torch.cat([h, scalars], dim=1))  # (B, C)
        policy_logits = self.policy_head(h)   # (B, 34)
        value = self.value_head(h).squeeze(-1)  # (B,)
        return policy_logits, value
