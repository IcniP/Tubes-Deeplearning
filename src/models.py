"""Arsitektur PyTorch SolarFlareNet terbaru selaras Notebook 03 (SequenceBatchNorm1d, Conv1D + GELU,
residual LSTM, 4 x FlareTransformerBlock 4-head, concat [last, mean] temporal pooling, head 64->32->2),
beserta dukungan 4 varian Ablation Study (Table 6) dan SolarFlareNetPlus (tahap pendahuluan).

Penanggung Jawab Modul (Commit PIC): M Farisi Suyitno (123140152)
"""

from typing import Optional

import torch
import torch.nn as nn


class SequenceBatchNorm1d(nn.Module):
    """Wrapper BatchNorm1d untuk tensor sekuens berbentuk `(batch, seq_len, channels)`."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


# Alias kompatibilitas tahap pendahuluan
SequenceBatchNorm = SequenceBatchNorm1d


class FlareTransformerBlock(nn.Module):
    """
    Transformer Encoder Block (TEB) adaptasi Notebook 03 berbasis Figure 3 paper Abduallah et al. (2023):
    Dropout -> Multi-Head Attention (4 heads) + Residual -> BN1 -> Conv1D(k=3) + GELU -> LSTM + Dropout + Residual -> BN2.
    """

    def __init__(
        self,
        embed_dim: int = 32,
        num_heads: int = 4,
        dropout: float = 0.25,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.drop_attn = nn.Dropout(dropout)
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.bn1 = SequenceBatchNorm1d(embed_dim)
        self.conv = nn.Conv1d(
            embed_dim,
            embed_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.act = nn.GELU()
        self.lstm = nn.LSTM(embed_dim, embed_dim, num_layers=1, batch_first=True)
        self.drop_ffn = nn.Dropout(dropout)
        self.bn2 = SequenceBatchNorm1d(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop_attn(x)
        attn_out, _ = self.mha(h, h, h, need_weights=False)
        h = self.bn1(x + attn_out)
        c_out = self.act(self.conv(h.transpose(1, 2))).transpose(1, 2)
        l_out, _ = self.lstm(c_out)
        return self.bn2(h + self.drop_ffn(l_out))


class TransformerEncoderBlock(nn.Module):
    """Blok TEB versi tahap pendahuluan (ReLU, tanpa residual pasca-LSTM — kompatibilitas arsip Notebook 01)."""

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
        dropout: float = 0.2,
        kernel_size: int = 3,
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.dropout = nn.Dropout(dropout)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.bn = SequenceBatchNorm1d(d_model)
        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.act = nn.ReLU()
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(x)
        attn_out, _ = self.mha(h, h, h, need_weights=False)
        if self.use_residual:
            attn_out = attn_out + x
        h = self.bn(attn_out)
        h = self.act(self.conv1d(h.transpose(1, 2))).transpose(1, 2)
        h, _ = self.lstm(h)
        return h


class SolarFlareNet(nn.Module):
    """
    Arsitektur SolarFlareNet adaptasi Notebook 03 (berbasis Abduallah et al., 2023, Figure 3):
        Input `(B, m=10, F)`
        -> `SequenceBatchNorm1d(F)`
        -> `Conv1D(F -> embed_dim, k=3, pad=1)` + `GELU`   [diganti proyeksi linear bila `use_conv=False`]
        -> `LSTM(embed_dim -> embed_dim)` + `Dropout` + Residual -> `mid_bn`   [dilewati bila `use_lstm=False`]
        -> `4 x FlareTransformerBlock` (4 heads)           [dilewati bila `num_blocks=0`]
        -> Concat `[h[:, -1, :], h.mean(dim=1)]` `(B, 2*embed_dim)`
        -> `Dropout -> Linear(2*embed_dim, embed_dim) -> GELU -> Dropout -> Linear(embed_dim, 2)`

    Catatan kompatibilitas:
    - Pemanggilan default `SolarFlareNet(input_dim=..., embed_dim=32, num_heads=4, num_blocks=4, dropout=0.25)`
      menghasilkan struktur layer dan nama kunci `state_dict` yang 100% identik dengan Notebook 03.
    - Argumen opsional `num_features`, `d_model`, `num_tebs`, `use_conv`, `use_lstm`, `pooling_mode`,
      `residual_lstm`, dan `activation` memungkinkan pemakaian ulang untuk studi ablasi Table 6.
    """

    def __init__(
        self,
        input_dim: Optional[int] = None,
        embed_dim: int = 32,
        num_heads: int = 4,
        num_blocks: int = 4,
        dropout: float = 0.25,
        *,
        num_features: Optional[int] = None,
        d_model: Optional[int] = None,
        num_tebs: Optional[int] = None,
        use_conv: bool = True,
        use_lstm: bool = True,
        pooling_mode: str = "concat_last_mean",
        residual_lstm: bool = True,
        activation: str = "gelu",
        legacy_mode: bool = False,
    ):
        super().__init__()
        in_dim = input_dim if input_dim is not None else (num_features if num_features is not None else 9)
        dim = d_model if d_model is not None else embed_dim
        blocks = num_tebs if num_tebs is not None else num_blocks

        if legacy_mode:
            pooling_mode = "last"
            residual_lstm = False
            activation = "relu"

        self.input_dim = int(in_dim)
        self.embed_dim = int(dim)
        self.num_heads = int(num_heads)
        self.num_blocks = int(blocks)
        self.dropout = float(dropout)
        self.use_conv = bool(use_conv)
        self.use_lstm = bool(use_lstm)
        self.pooling_mode = str(pooling_mode)
        self.residual_lstm = bool(residual_lstm)
        self.activation = str(activation).lower()

        act_cls = nn.GELU if self.activation == "gelu" else nn.ReLU

        self.input_bn = SequenceBatchNorm1d(self.input_dim)
        if self.use_conv:
            self.conv1d = nn.Conv1d(self.input_dim, self.embed_dim, kernel_size=3, padding=1)
            self.conv_act = act_cls()
        else:
            self.input_proj = nn.Linear(self.input_dim, self.embed_dim)

        if self.use_lstm:
            self.lstm = nn.LSTM(self.embed_dim, self.embed_dim, num_layers=1, batch_first=True)
            self.lstm_drop = nn.Dropout(self.dropout)

        self.mid_bn = SequenceBatchNorm1d(self.embed_dim)
        if self.activation == "gelu":
            self.tebs = nn.ModuleList(
                [FlareTransformerBlock(self.embed_dim, self.num_heads, self.dropout) for _ in range(self.num_blocks)]
            )
        else:
            self.tebs = nn.ModuleList(
                [
                    TransformerEncoderBlock(self.embed_dim, self.num_heads, self.dropout)
                    for _ in range(self.num_blocks)
                ]
            )

        head_in_dim = self.embed_dim * 2 if self.pooling_mode == "concat_last_mean" else self.embed_dim
        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(head_in_dim, self.embed_dim),
            act_cls(),
            nn.Dropout(self.dropout),
            nn.Linear(self.embed_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_bn(x)
        if self.use_conv:
            h = self.conv_act(self.conv1d(h.transpose(1, 2))).transpose(1, 2)
        else:
            h = self.input_proj(h)

        if self.use_lstm:
            l_out, _ = self.lstm(h)
            if self.residual_lstm:
                h = self.mid_bn(h + self.lstm_drop(l_out))
            else:
                h = self.mid_bn(self.lstm_drop(l_out))
        else:
            h = self.mid_bn(h)

        for block in self.tebs:
            h = block(h)

        if self.pooling_mode == "concat_last_mean":
            pooled = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)
        else:
            pooled = h[:, -1, :]
        return self.head(pooled)


class SolarFlareNetPlus(nn.Module):
    """
    Varian Eksperimen Pendahuluan (SolarFlareNet+):
    Multi-scale Conv1D (k=3, 5) + BiLSTM + Pre-LN Transformer + Learned Attention Pooling.
    """

    def __init__(
        self,
        num_features: int = 9,
        d_model: int = 64,
        num_heads: int = 4,
        num_tebs: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_bn = SequenceBatchNorm1d(num_features)
        half_d = d_model // 2
        self.conv_k3 = nn.Conv1d(num_features, half_d, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(num_features, d_model - half_d, kernel_size=5, padding=2)
        self.act = nn.GELU()

        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_tebs)

        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_bn(x)
        ht = h.transpose(1, 2)
        c3 = self.act(self.conv_k3(ht))
        c5 = self.act(self.conv_k5(ht))
        h_conv = torch.cat([c3, c5], dim=1).transpose(1, 2)

        h_lstm, _ = self.bilstm(h_conv)
        h = self.norm1(h_conv + self.drop1(h_lstm))
        h = self.transformer(h)

        weights = torch.softmax(self.attn_pool(h), dim=1)
        pooled = torch.sum(h * weights, dim=1)
        return self.head(pooled)


def build_model(
    variant: str,
    num_features: int = 9,
    d_model: int = 32,
    num_heads: int = 4,
    num_tebs: int = 4,
    dropout: float = 0.25,
    legacy_mode: bool = False,
) -> nn.Module:
    """Factory function untuk SolarFlareNet (NB03 / legacy), 4 varian ablasi Table 6, dan SolarFlareNetPlus."""
    act = "relu" if legacy_mode else "gelu"
    pool = "last" if legacy_mode else "concat_last_mean"
    res_lstm = not legacy_mode

    if variant == "SolarFlareNet":
        return SolarFlareNet(
            input_dim=num_features,
            embed_dim=d_model,
            num_heads=num_heads,
            num_blocks=num_tebs,
            dropout=dropout,
            use_conv=True,
            use_lstm=True,
            pooling_mode=pool,
            residual_lstm=res_lstm,
            activation=act,
        )
    if variant == "SolarFlareNet-Conv":
        return SolarFlareNet(
            input_dim=num_features,
            embed_dim=d_model,
            num_heads=num_heads,
            num_blocks=num_tebs,
            dropout=dropout,
            use_conv=False,
            use_lstm=True,
            pooling_mode=pool,
            residual_lstm=res_lstm,
            activation=act,
        )
    if variant == "SolarFlareNet-L":
        return SolarFlareNet(
            input_dim=num_features,
            embed_dim=d_model,
            num_heads=num_heads,
            num_blocks=num_tebs,
            dropout=dropout,
            use_conv=True,
            use_lstm=False,
            pooling_mode=pool,
            residual_lstm=res_lstm,
            activation=act,
        )
    if variant == "SolarFlareNet-ConvL":
        return SolarFlareNet(
            input_dim=num_features,
            embed_dim=d_model,
            num_heads=num_heads,
            num_blocks=num_tebs,
            dropout=dropout,
            use_conv=False,
            use_lstm=False,
            pooling_mode=pool,
            residual_lstm=res_lstm,
            activation=act,
        )
    if variant == "SolarFlareNet-T":
        return SolarFlareNet(
            input_dim=num_features,
            embed_dim=d_model,
            num_heads=num_heads,
            num_blocks=0,
            dropout=dropout,
            use_conv=True,
            use_lstm=True,
            pooling_mode=pool,
            residual_lstm=res_lstm,
            activation=act,
        )
    if variant == "SolarFlareNetPlus":
        return SolarFlareNetPlus(
            num_features=num_features,
            d_model=d_model,
            num_heads=num_heads,
            num_tebs=num_tebs,
            dropout=max(dropout, 0.25),
        )
    raise ValueError(f"Varian model tidak dikenal: {variant}")
