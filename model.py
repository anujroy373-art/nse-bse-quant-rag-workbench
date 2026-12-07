"""Transformer encoder with stationary feature selection and persistence residual head.

The final linear head is zero-initialized so epoch-0 predictions exactly equal the
naive last-close baseline while the encoder learns residual corrections from stationary
input channels without raw-price LayerNorm distribution shift.
"""
from __future__ import annotations

import math
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError("Input sequence exceeds configured positional encoding length")
        return x + self.pe[:, : x.size(1)]


class StockTransformer(nn.Module):
    def __init__(
        self,
        n_features: int,
        lookback: int = 60,
        horizon: int = 7,
        target_idx: int = 3,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.3,
        input_dropout: float = 0.1,
        noise_std: float = 0.02,
        encoder_indices: list[int] | None = None,
    ):
        super().__init__()
        if not (n_features >= 1 and lookback >= 1 and horizon >= 1 and 0 <= target_idx < n_features):
            raise ValueError("Invalid feature count, lookback, horizon, or target_idx")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")

        if encoder_indices is not None:
            if not encoder_indices or any(not (0 <= idx < n_features) for idx in encoder_indices):
                raise ValueError("Invalid encoder_indices")
            self.register_buffer("encoder_idx_tensor", torch.tensor(encoder_indices, dtype=torch.long))
            enc_dim = len(encoder_indices)
        else:
            self.encoder_idx_tensor = None
            enc_dim = n_features

        self.target_idx = target_idx
        self.lookback = lookback
        self.n_features = n_features
        self.horizon = horizon
        self.noise_std = noise_std

        self.input_norm = nn.LayerNorm(enc_dim)
        self.input_dropout = nn.Dropout(input_dropout)
        self.input_projection = nn.Linear(enc_dim, d_model)
        self.position = PositionalEncoding(d_model, max_len=lookback)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.attn_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, horizon))

        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.lookback, self.n_features):
            raise ValueError(
                f"Expected (batch, {self.lookback}, {self.n_features}), got {tuple(x.shape)}"
            )
        skip = x[:, -1, self.target_idx].unsqueeze(1).expand(-1, self.horizon)
        enc_in = x.index_select(2, self.encoder_idx_tensor) if self.encoder_idx_tensor is not None else x
        if self.training and self.noise_std > 0:
            enc_in = enc_in + torch.randn_like(enc_in) * self.noise_std
        h = self.input_dropout(self.input_norm(enc_in))
        h = self.position(self.input_projection(h))
        h = self.norm(self.encoder(h))
        weights = torch.softmax(self.attn_score(h), dim=1)
        pooled = (weights * h).sum(dim=1)
        return skip + self.head(pooled)
