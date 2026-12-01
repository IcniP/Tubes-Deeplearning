"""Arsitektur PyTorch SolarFlareNet (Fig. 3), 4 Varian Ablation Study (Table 6), dan SolarFlareNetPlus (Eksperimen 3)."""

import torch
import torch.nn as nn


class SequenceBatchNorm(nn.Module):
    """Wrapper BatchNorm1d untuk tensor sequence berbentuk (batch, seq_len, features)."""

    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, C) -> (B, C, L) -> BN -> (B, L, C)
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class TransformerEncoderBlock(nn.Module):
    """
    Satu blok Transformer Encoder Block (TEB) sesuai Figure 3 & halaman 8 Abduallah et al. (2023):
    Dropout -> Multi-Head Attention (4 heads) -> Batch Normalization -> Conv1D -> LSTM.
    """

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
        self.bn = SequenceBatchNorm(d_model)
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
        # Conv1D membutuhkan (B, C, L)
        h = self.act(self.conv1d(h.transpose(1, 2))).transpose(1, 2)
        h, _ = self.lstm(h)
        return h


class SolarFlareNet(nn.Module):
    """
    Reimplementasi SolarFlareNet (Abduallah et al., 2023, Scientific Reports, Fig. 3):
        Input (B, m, F)
        -> Batch Normalization
        -> Conv1D                  [dihapus pada SolarFlareNet-Conv & -ConvL]
        -> LSTM + Regularization   [dihapus pada SolarFlareNet-L & -ConvL]
        -> Batch Normalization
        -> 4 x Transformer Encoder Block (TEB)  [dihapus pada SolarFlareNet-T]
        -> Dropout -> Dense -> Dropout -> Dense (2 logits) -> Softmax (saat inferensi)
    """

    def __init__(
        self,
        num_features: int = 9,
        d_model: int = 64,
        num_heads: int = 4,
        num_tebs: int = 4,
        dropout: float = 0.2,
        use_conv: bool = True,
        use_lstm: bool = True,
    ):
        super().__init__()
        self.use_conv = use_conv
        self.use_lstm = use_lstm
        self.num_tebs = num_tebs

        # 1. Input Batch Normalization
        self.input_bn = SequenceBatchNorm(num_features)

        # 2. Conv1D atau proyeksi linear jika Conv1D dihilangkan (ablation -Conv / -ConvL)
        if use_conv:
            self.conv1d = nn.Conv1d(
                in_channels=num_features,
                out_channels=d_model,
                kernel_size=3,
                padding=1,
            )
            self.conv_act = nn.ReLU()
        else:
            self.input_proj = nn.Linear(num_features, d_model)

        # 3. LSTM + Regularization (Dropout + L2 weight decay pada optimizer)
        if use_lstm:
            self.lstm = nn.LSTM(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=1,
                batch_first=True,
            )
            self.lstm_dropout = nn.Dropout(dropout)

        # 4. Batch Normalization sebelum TEBs
        self.mid_bn = SequenceBatchNorm(d_model)

        # 5. Stack of Transformer Encoder Blocks (default: 4 TEBs)
        self.tebs = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_tebs)
            ]
        )

        # 6. Classifier Head (Dropout -> Dense -> Dropout -> Dense)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_bn(x)

        if self.use_conv:
            h = self.conv_act(self.conv1d(h.transpose(1, 2))).transpose(1, 2)
        else:
            h = self.input_proj(h)

        if self.use_lstm:
            h, _ = self.lstm(h)
            h = self.lstm_dropout(h)

        h = self.mid_bn(h)

        for teb in self.tebs:
            h = teb(h)

        # Ambil representasi langkah waktu terakhir x_t
        last_hidden = h[:, -1, :]
        logits = self.head(last_hidden)
        return logits


class SolarFlareNetPlus(nn.Module):
    """
    Eksperimen 3 (Peningkatan Arsitektur): SolarFlareNet+
    Modifikasi berbasis hipotesis untuk meningkatkan TSS & stabilitas gradien:
    1. Multi-scale Conv1D (kernel 3 & 5) untuk menangkap evolusi magnetik cepat dan lambat.
    2. Bidirectional LSTM untuk konteks temporal dua arah dalam jendela m=10.
    3. Residual LayerNorm + Transformer Encoder Blocks.
    4. Learned Attention Pooling atas seluruh m=10 langkah waktu (menggantikan hanya timestep terakhir).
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
        self.input_bn = SequenceBatchNorm(num_features)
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

        # Attention Pooling agar model dapat menimbang langkah waktu paling informatif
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

        # Weighted attention pooling over sequence length m
        weights = torch.softmax(self.attn_pool(h), dim=1)
        pooled = torch.sum(h * weights, dim=1)
        return self.head(pooled)


def build_model(
    variant: str,
    num_features: int = 9,
    d_model: int = 64,
    num_heads: int = 4,
    num_tebs: int = 4,
    dropout: float = 0.2,
) -> nn.Module:
    """Factory function untuk SolarFlareNet, 4 varian ablation (Table 6), dan SolarFlareNetPlus."""
    if variant == "SolarFlareNet":
        return SolarFlareNet(num_features, d_model, num_heads, num_tebs, dropout, use_conv=True, use_lstm=True)
    elif variant == "SolarFlareNet-Conv":
        return SolarFlareNet(num_features, d_model, num_heads, num_tebs, dropout, use_conv=False, use_lstm=True)
    elif variant == "SolarFlareNet-L":
        return SolarFlareNet(num_features, d_model, num_heads, num_tebs, dropout, use_conv=True, use_lstm=False)
    elif variant == "SolarFlareNet-ConvL":
        return SolarFlareNet(num_features, d_model, num_heads, num_tebs, dropout, use_conv=False, use_lstm=False)
    elif variant == "SolarFlareNet-T":
        return SolarFlareNet(num_features, d_model, num_heads, 0, dropout, use_conv=True, use_lstm=True)
    elif variant == "SolarFlareNetPlus":
        return SolarFlareNetPlus(num_features, d_model, num_heads, num_tebs, dropout=max(dropout, 0.25))
    else:
        raise ValueError(f"Varian model tidak dikenal: {variant}")
