"""10 Fair SOTA Baselines for idea004 (SwitchSSM-SOH).

Fairness Guarantees:
  1. Single-phase baselines (ActOnly-PatchTST, ActOnly-MSCNN, NatComm22-Relax-GBR, RstOnly-MSTCN)
     receive the FULL Equal-Total-Duration observation budget T_total = T_act + T_rst whenever available.
  2. Dual-phase baselines (Dual-LightGBM, Dual-CNN-BiGRU, Dual-PatchTST, Dual-iTransformer,
     Dual-TimeMixer, Dual-Vanilla-Mamba) receive the EXACT SAME dual-phase window (S^- U S^+)
     INCLUDING explicit step-interval channel log(1 + dt) and regime indicator!
  3. All neural baselines respect valid padding masks and run strictly under < 0.8 GB VRAM.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import scipy.stats as sstats
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.switch_ssm import associative_parallel_scan


# ==============================================================================
# UNIFIED DUAL / SINGLE SEQUENCE TENSOR BUILDERS (WITH EXPLICIT dt CHANNEL!)
# ==============================================================================
def build_dual_sequence_tensor(
    xa: torch.Tensor,
    len_a: torch.Tensor,
    xr: torch.Tensor,
    len_r: torch.Tensor,
    mask_abs_v: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build standardized 6-channel concatenated sequence [Active ; Rest] of shape (B, La+Lr, 6)
    and boolean valid_mask of shape (B, La+Lr).
    Channels: [V - V_off, V_abs, I / 5.0, dV / dt_safe * 20, log1p(dt), regime_flag].
    """
    B, La, _ = xa.shape
    Lr = xr.size(1)
    idx_a = torch.arange(La, device=xa.device).unsqueeze(0)
    idx_r = torch.arange(Lr, device=xa.device).unsqueeze(0)
    first_a_idx = La - len_a.long().clamp(min=2, max=La).unsqueeze(1)
    valid_a = idx_a >= first_a_idx
    valid_step_a = idx_a > first_a_idx
    valid_r = idx_r < len_r.long().clamp(min=1, max=Lr).unsqueeze(1)

    tau_a, V_a, I_a = xa[:, :, 0], xa[:, :, 1], xa[:, :, 2]
    tau_r, V_r = xr[:, :, 0], xr[:, :, 1]
    v_off = V_a[:, -1:]

    dt_a = torch.where(valid_step_a, torch.diff(tau_a, dim=1, prepend=tau_a[:, :1]).clamp(min=1e-2), torch.zeros_like(tau_a))
    dt_r = torch.where(valid_r, torch.diff(tau_r, dim=1, prepend=torch.zeros_like(tau_r[:, :1])).clamp(min=1e-2), torch.zeros_like(tau_r))

    dva = (torch.diff(V_a, dim=1, prepend=V_a[:, :1]) / (dt_a + 1e-1)) * 20.0 * valid_step_a.to(xa.dtype)
    dvr = (torch.diff(V_r, dim=1, prepend=v_off) / (dt_r + 1e-1)) * 20.0 * valid_r.to(xa.dtype)

    va_abs = (V_a - v_off) if mask_abs_v else (V_a - 3.0)
    vr_abs = (V_r - v_off) if mask_abs_v else (V_r - 3.0)

    seq_a = torch.stack([
        V_a - v_off,
        va_abs,
        I_a / 5.0,
        dva.clamp(-10.0, 10.0),
        torch.log1p(dt_a),
        torch.zeros_like(V_a),
    ], dim=-1) * valid_a.unsqueeze(-1).to(xa.dtype)

    seq_r = torch.stack([
        V_r - v_off,
        vr_abs,
        torch.zeros_like(V_r),
        dvr.clamp(-10.0, 10.0),
        torch.log1p(dt_r),
        torch.ones_like(V_r),
    ], dim=-1) * valid_r.unsqueeze(-1).to(xa.dtype)

    seq = torch.cat([seq_a, seq_r], dim=1)
    mask = torch.cat([valid_a, valid_r], dim=1)
    return seq, mask


def build_single_sequence_tensor(
    x_seg: torch.Tensor,
    len_seg: torch.Tensor,
    is_active: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 6-channel single-phase sequence tensor (B, L, 6) and valid_mask (B, L)."""
    B, L, C = x_seg.shape
    idx = torch.arange(L, device=x_seg.device).unsqueeze(0)
    if is_active:
        first_idx = L - len_seg.long().clamp(min=2, max=L).unsqueeze(1)
        valid = idx >= first_idx
        valid_step = idx > first_idx
        tau, V, I = x_seg[:, :, 0], x_seg[:, :, 1], x_seg[:, :, 2]
        v_ref = V[:, -1:]
        dt = torch.where(valid_step, torch.diff(tau, dim=1, prepend=tau[:, :1]).clamp(min=1e-2), torch.zeros_like(tau))
        dv = (torch.diff(V, dim=1, prepend=V[:, :1]) / (dt + 1e-1)) * 20.0 * valid_step.to(x_seg.dtype)
        flg = torch.zeros_like(V)
    else:
        valid = idx < len_seg.long().clamp(min=1, max=L).unsqueeze(1)
        valid_step = valid & (idx > 0)
        tau, V = x_seg[:, :, 0], x_seg[:, :, 1]
        I = torch.zeros_like(V)
        v_ref = V[:, :1]
        dt = torch.where(valid_step, torch.diff(tau, dim=1, prepend=tau[:, :1]).clamp(min=1e-2), torch.zeros_like(tau))
        dv = (torch.diff(V, dim=1, prepend=V[:, :1]) / (dt + 1e-1)) * 20.0 * valid_step.to(x_seg.dtype)
        flg = torch.ones_like(V)

    seq = torch.stack([
        V - v_ref,
        V - 3.0,
        I / 5.0,
        dv.clamp(-10.0, 10.0),
        torch.log1p(dt),
        flg,
    ], dim=-1) * valid.unsqueeze(-1).to(x_seg.dtype)
    return seq, valid


# ==============================================================================
# TABULAR FEATURE EXTRACTORS FOR TREE BASELINES (NatComm22 & Dual-LightGBM)
# ==============================================================================
def extract_natcomm22_relax_features(X_rst: np.ndarray, len_rst: np.ndarray) -> np.ndarray:
    """Reproduce Zhu et al. (Nature Communications 2022) statistical relaxation descriptors:
    [V_r0, V_rend, dV_tot, Mean, Var, Skewness, Kurtosis, EarlySlope, LogTimeSlope, Duration].
    """
    N = len(X_rst)
    feats = np.zeros((N, 10), dtype=np.float32)
    for i in range(N):
        lr = max(1, int(len_rst[i]))
        tr = X_rst[i, :lr, 0].astype(np.float64)
        vr = X_rst[i, :lr, 1].astype(np.float64)
        v0, vend = vr[0], vr[-1]
        dv = vend - v0
        mean_v = float(np.mean(vr))
        var_v = float(np.var(vr))
        skew_v = float(sstats.skew(vr)) if lr >= 3 and var_v > 1e-10 else 0.0
        kurt_v = float(sstats.kurtosis(vr)) if lr >= 4 and var_v > 1e-10 else 0.0
        dur = max(1.0, float(tr[-1] - tr[0]))
        early_dv = float(vr[min(2, lr - 1)] - v0)
        log_slope = float(dv / (np.log((tr[-1] + 1.0) / (tr[0] + 1.0)) + 1e-3))
        feats[i] = [v0, vend, dv, mean_v, var_v, skew_v, kurt_v, early_dv, log_slope, np.log1p(dur)]
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def extract_dual_tabular_features(
    X_act: np.ndarray,
    len_act: np.ndarray,
    X_rst: np.ndarray,
    len_rst: np.ndarray,
    mask_abs_v: bool = False,
) -> np.ndarray:
    """Comprehensive 24-dim Dual-Phase Statistical + Differential Descriptor Suite for Dual-LightGBM."""
    N, La, _ = X_act.shape
    feats = np.zeros((N, 24), dtype=np.float32)
    for i in range(N):
        la = max(2, int(len_act[i]))
        lr = max(1, int(len_rst[i]))
        ta = X_act[i, La - la:, 0].astype(np.float64)
        va = X_act[i, La - la:, 1].astype(np.float64)
        ia = X_act[i, La - la:, 2].astype(np.float64)
        tr = X_rst[i, :lr, 0].astype(np.float64)
        vr = X_rst[i, :lr, 1].astype(np.float64)

        v_off = float(va[-1])
        i_off = float(ia[-1])
        _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        dq = float(_trapz(ia, ta)) / 3600.0
        dur_a = max(1.0, float(ta[-1] - ta[0]))
        dur_r = max(1.0, float(tr[-1] - tr[0]))

        va_c = (va - v_off) if mask_abs_v else va
        vr_c = (vr - v_off) if mask_abs_v else vr
        v_off_f = 0.0 if mask_abs_v else v_off

        dv_jump1 = float(vr[0] - v_off)
        dv_end = float(vr[-1] - v_off)
        i_mean = float(np.mean(ia))
        feats[i] = [
            float(va_c[0]), v_off_f, float(va[-1] - va[0]), float(np.mean(va_c)), float(np.std(va)),
            float(np.percentile(va - v_off, 25)), float(np.percentile(va - v_off, 75)),
            i_mean, float(np.std(ia)), i_off, dq,
            float((va[-1] - va[0]) / (abs(dq) + 1e-4)),
            float(vr_c[0]), float(vr_c[-1]), float(vr[-1] - vr[0]), float(np.mean(vr_c)), float(np.std(vr)),
            float(np.percentile(vr - v_off, 25)), float(np.percentile(vr - v_off, 75)),
            dv_jump1, dv_end,
            float(dv_jump1 / (abs(i_off) + 0.05)),
            float(dv_end / (abs(i_mean) + 0.05)),
            float(np.log1p(tr[0]) + 0.1 * np.log1p(dur_a / dur_r)),
        ]
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


# ==============================================================================
# DEEP NEURAL BASELINES (100% PADDING-INVARIANT & MASK-SAFE, < 0.8 GB VRAM)
# ==============================================================================
def _masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.unsqueeze(-1).to(h.dtype)
    return (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def resample_contiguous_valid_span(x: torch.Tensor, mask: torch.Tensor, n_grid: int) -> torch.Tensor:
    """Vectorized 3D linear interpolation strictly over each sample's contiguous valid span
    [first_valid .. last_valid] onto `n_grid` tokens of shape (B, n_grid, C).
    Guarantees 0.0% zero-padding dilution and exact padding-length invariance!
    """
    B, L, C = x.shape
    first_idx = mask.int().argmax(dim=1)  # (B,)
    valid_cnt = mask.long().sum(dim=1).clamp(min=1)  # (B,)
    last_idx = (first_idx + valid_cnt - 1).clamp(min=0, max=L - 1)  # (B,)

    u = torch.linspace(0.0, 1.0, n_grid, device=x.device, dtype=x.dtype).unsqueeze(0)  # (1, G)
    pos = first_idx.unsqueeze(1).to(x.dtype) + u * (last_idx - first_idx).unsqueeze(1).to(x.dtype)  # (B, G)
    idx_lo = torch.minimum(pos.floor().long().clamp(min=0, max=L - 1), last_idx.unsqueeze(1))
    idx_hi = torch.minimum(idx_lo + 1, last_idx.unsqueeze(1))
    w_hi = (pos - idx_lo.to(x.dtype)).clamp(0.0, 1.0).unsqueeze(-1)  # (B, G, 1)

    x_lo = x.gather(1, idx_lo.unsqueeze(-1).expand(-1, -1, C))
    x_hi = x.gather(1, idx_hi.unsqueeze(-1).expand(-1, -1, C))
    return (1.0 - w_hi) * x_lo + w_hi * x_hi


class MultiScaleResCNN1D(nn.Module):
    """Baseline: Multi-Scale Residual 1D-CNN + Attention Pooling (used for ActOnly-MSCNN)."""
    def __init__(self, in_dim: int = 6, d_model: int = 64):
        super().__init__()
        self.b3 = nn.Conv1d(in_dim, d_model // 2, kernel_size=3, padding=1)
        self.b7 = nn.Conv1d(in_dim, d_model // 2, kernel_size=7, padding=3)
        self.c5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.c3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.unsqueeze(1).to(seq.dtype)  # (B, 1, L)
        xt = seq.transpose(1, 2) * mf
        h0 = torch.cat([self.b3(xt), self.b7(xt)], dim=1) * mf
        r1 = F.gelu(self.c5(F.gelu(h0) * mf)) * mf
        r2 = self.c3(r1) * mf
        h = self.norm((h0 + r2).transpose(1, 2)) * mask.unsqueeze(-1).to(seq.dtype)
        logits = self.attn(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1).unsqueeze(-1)
        return self.head(torch.sum(w * h, dim=1)).squeeze(-1)


class MultiScaleDilatedTCN(nn.Module):
    """Baseline: Multi-Scale Dilated TCN + Attention (used for RstOnly-MSTCN, 2025 SOTA)."""
    def __init__(self, in_dim: int = 6, d_model: int = 64):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, d_model, kernel_size=1)
        self.d1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
        self.d2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.d4 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.unsqueeze(1).to(seq.dtype)  # (B, 1, L)
        h = F.gelu(self.in_proj(seq.transpose(1, 2) * mf)) * mf
        h = (h + F.gelu(self.d1(h)) * mf) * mf
        h = (h + F.gelu(self.d2(h)) * mf) * mf
        h = (h + F.gelu(self.d4(h)) * mf) * mf
        h = self.norm(h.transpose(1, 2)) * mask.unsqueeze(-1).to(seq.dtype)
        logits = self.attn(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1).unsqueeze(-1)
        return self.head(torch.sum(w * h, dim=1)).squeeze(-1)


class DualCNNBiGRU(nn.Module):
    """Baseline: Multi-Scale 1D-CNN + 2-Layer BiGRU + Attention over exact valid span."""
    def __init__(self, in_dim: int = 6, d_model: int = 64, n_grid: int = 96):
        super().__init__()
        self.n_grid = n_grid
        self.c1 = nn.Conv1d(in_dim, d_model, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        seq_v = resample_contiguous_valid_span(seq, mask, self.n_grid)  # (B, n_grid, C)
        hc = F.gelu(self.c1(seq_v.transpose(1, 2)))
        hc = F.gelu(self.c2(hc)).transpose(1, 2)
        h, _ = self.gru(hc)
        h = self.norm(h)
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1).unsqueeze(-1)
        return self.head(torch.sum(w * h, dim=1)).squeeze(-1)


class MaskedPatchTST(nn.Module):
    """Baseline: PatchTST Transformer operating strictly on each sample's valid span."""
    def __init__(self, in_dim: int = 6, d_model: int = 64, n_patches: int = 24):
        super().__init__()
        self.n_patches = n_patches
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Resample contiguous valid span onto 4*n_patches steps, then average-pool into n_patches patches (0% padding dilution!)
        seq_valid = resample_contiguous_valid_span(seq, mask, self.n_patches * 4)
        h = F.gelu(self.in_proj(seq_valid))
        hp = F.avg_pool1d(h.transpose(1, 2), kernel_size=4, stride=4).transpose(1, 2)
        hp = self.encoder(hp + self.pos_emb)
        return self.head(hp.mean(dim=1)).squeeze(-1)


class DualiTransformer(nn.Module):
    """Baseline: iTransformer (Inverted Variate-Token Attention, Liu et al. ICLR 2024)
    with exact valid-span temporal resampling (zero padding dilution on sparse cells!).
    """
    def __init__(self, in_dim: int = 6, n_grid: int = 64, d_model: int = 64):
        super().__init__()
        self.n_grid = n_grid
        self.var_proj = nn.Linear(n_grid, d_model)
        self.var_emb = nn.Parameter(torch.randn(1, in_dim, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(in_dim * d_model), nn.Linear(in_dim * d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_grid = resample_contiguous_valid_span(seq, mask, self.n_grid).transpose(1, 2)  # (B, C, n_grid)
        tokens = self.var_proj(x_grid) + self.var_emb                                    # (B, C, D)
        out = self.encoder(tokens).flatten(1)
        return self.head(out).squeeze(-1)


class DualTimeMixer(nn.Module):
    """Baseline: TimeMixer (Multi-Scale Past-Decomposable Mixing, Wang et al. ICLR 2024)
    operating on exact valid-span resampled series (zero padding dilution!).
    """
    def __init__(self, in_dim: int = 6, d_model: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.scales = [64, 32, 16]
        self.season_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(s, s), nn.GELU(), nn.Linear(s, s // 2)) for s in self.scales[:-1]
        ])
        self.trend_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(s // 2, s), nn.GELU(), nn.Linear(s, s)) for s in self.scales[:-1]
        ])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * len(self.scales)),
            nn.Linear(d_model * len(self.scales), 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        seq_valid = resample_contiguous_valid_span(seq, mask, self.scales[0])  # (B, 64, C)
        ht0 = F.gelu(self.in_proj(seq_valid)).transpose(1, 2)                  # (B, D, 64)
        ms = [ht0 if s == self.scales[0] else F.adaptive_avg_pool1d(ht0, s) for s in self.scales]
        trends, seasons = [], []
        for x in ms:
            tr = F.avg_pool1d(F.pad(x, (1, 1), mode="replicate"), kernel_size=3, stride=1)
            trends.append(tr)
            seasons.append(x - tr)
        for i in range(len(self.scales) - 1):
            seasons[i + 1] = seasons[i + 1] + self.season_mlps[i](seasons[i])
        for i in range(len(self.scales) - 2, -1, -1):
            trends[i] = trends[i] + self.trend_mlps[i](trends[i + 1])
        pooled = torch.cat([(seasons[i] + trends[i]).mean(dim=-1) for i in range(len(self.scales))], dim=-1)
        return self.out_proj(pooled).squeeze(-1)


class DualVanillaMamba(nn.Module):
    """Baseline: Homogeneous Discrete Selective State-Space Model (Vanilla Mamba / S6)
    applied directly to concatenated [Active ; Rest] sequence without Singular-Jump Handoff
    or Pole-Coupled Laplace-Carson Resolvent.
    """
    def __init__(self, in_dim: int = 6, d_model: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model * 2)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.A_log = nn.Parameter(torch.linspace(-3.5, -0.3, d_model))
        self.B_proj = nn.Linear(d_model, d_model)
        self.C_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.unsqueeze(-1).to(seq.dtype)
        xz = self.in_proj(seq) * mf
        x, z = xz.chunk(2, dim=-1)
        x = F.silu(self.conv((x * mf).transpose(1, 2)).transpose(1, 2)) * mf
        delta = F.softplus(self.dt_proj(x))
        A_bar = torch.exp(-delta * torch.exp(self.A_log))
        U_in = (1.0 - A_bar) * self.B_proj(x) * mf
        A_bar = torch.where(mask.unsqueeze(-1), A_bar, torch.ones_like(A_bar))
        A_bar = torch.cat([torch.zeros_like(A_bar[:, :1]), A_bar[:, 1:]], dim=1)
        S = associative_parallel_scan(A_bar, U_in)
        y = self.norm(self.C_proj(S) * F.silu(z)) * mf
        return self.head(_masked_mean(y, mask)).squeeze(-1)
