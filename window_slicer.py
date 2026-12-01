"""Exact Equal-Budget Window Slicing & Sparse BMS Sleep-Mode Subsampler for idea004.

Ensures 100% fair time-budget parity across SwitchSSM-SOH and all single/dual baselines,
and preserves exact repeat-endpoint padding conventions.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def slice_active_window(
    X_act: np.ndarray,
    len_act: np.ndarray,
    t_act_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice right-aligned Active array X_act (N, LA, 3) to tau >= -t_act_sec (up to 0s).
    Returns compact right-aligned array (N, L_out, 3) and new len_out (N,).
    """
    N, LA, _ = X_act.shape
    rows = []
    lens = np.zeros(N, dtype=np.int32)
    max_len = 2
    for i in range(N):
        la = max(2, int(len_act[i]))
        seg = X_act[i, LA - la:]  # valid suffix [tau <= 0]
        m = seg[:, 0] >= -(t_act_sec + 1e-3)
        sub = seg[m]
        if len(sub) < 2:
            sub = seg[-2:]
        rows.append(sub)
        lens[i] = len(sub)
        if len(sub) > max_len:
            max_len = len(sub)

    out = np.zeros((N, max_len, 3), dtype=np.float32)
    for i, sub in enumerate(rows):
        L = len(sub)
        out[i, max_len - L:] = sub
        if L < max_len:
            out[i, :max_len - L] = sub[0]
    return out, lens


def slice_rest_window(
    X_rst: np.ndarray,
    len_rst: np.ndarray,
    t_rst_sec: float,
    stride_pts: int = 1,
    drop_prob: float = 0.0,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice left-aligned Rest array X_rst (N, LR, 2) to tau <= +t_rst_sec,
    optionally subsampling every `stride_pts` points (simulating BMS sleep logging 10s..120s)
    and randomly dropping interior points with `drop_prob` while guaranteeing >= 1 wake-up anchor!
    """
    N, LR, _ = X_rst.shape
    rng = np.random.RandomState(seed)
    rows = []
    lens = np.zeros(N, dtype=np.int32)
    max_len = 1

    for i in range(N):
        lr = max(1, int(len_rst[i]))
        seg = X_rst[i, :lr]
        m = seg[:, 0] <= (t_rst_sec + 1e-3)
        sub = seg[m]
        if len(sub) == 0:
            sub = seg[:1]

        if stride_pts > 1 and len(sub) > 1:
            # BMS enters periodic sleep logging: first sample after stride_pts-1 (or index stride_pts-1::stride_pts),
            # always keeping final wake-up point if distinct
            idx = np.arange(min(stride_pts - 1, len(sub) - 1), len(sub), stride_pts)
            if idx[-1] != len(sub) - 1 and (sub[-1, 0] - sub[idx[-1], 0]) >= max(1.0, 0.5 * stride_pts - 1.5):
                idx = np.append(idx, len(sub) - 1)
            sub = sub[idx]

        if drop_prob > 0.0 and len(sub) > 2:
            keep = rng.rand(len(sub)) >= drop_prob
            # Hardware wake-up latches at least final sleep-exit or first point so M_+ >= 1
            if not keep.any():
                keep[-1] = True
            sub = sub[keep]

        rows.append(sub)
        lens[i] = len(sub)
        if len(sub) > max_len:
            max_len = len(sub)

    out = np.zeros((N, max_len, 2), dtype=np.float32)
    for i, sub in enumerate(rows):
        L = len(sub)
        out[i, :L] = sub
        if L < max_len:
            out[i, L:] = sub[-1]
    return out, lens
