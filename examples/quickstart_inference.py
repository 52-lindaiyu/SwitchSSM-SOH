"""Standalone Synthetic Switching-Window Smoke Demo for SwitchSSM-SOH (No Raw Data Required)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from config import D_MODEL, K_POLES, SEED
from models.switch_ssm import SwitchSSMSOH


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = SwitchSSMSOH(d_model=D_MODEL, k_poles=K_POLES).eval()
    n_params = sum(p.numel() for p in model.parameters())

    B, La, Lr = 4, 150, 30
    xa = np.zeros((B, La, 3), dtype=np.float32)
    xr = np.zeros((B, Lr, 2), dtype=np.float32)
    len_a = np.array([150, 120, 95, 150], dtype=np.int64)
    len_r = np.array([30, 18, 8, 25], dtype=np.int64)

    for b in range(B):
        la_b, lr_b = int(len_a[b]), int(len_r[b])
        ta = np.linspace(-float(la_b - 1), 0.0, la_b, dtype=np.float32)
        ia = -2.4 - 0.6 * np.sin(np.linspace(0.0, 3.0, la_b, dtype=np.float32))
        va = 3.55 + 0.003 * ta + 0.04 * ia
        xa[b, La - la_b:, 0] = ta
        xa[b, La - la_b:, 1] = va
        xa[b, La - la_b:, 2] = ia
        if la_b < La:
            xa[b, :La - la_b] = xa[b, La - la_b]

        tr = np.cumsum(np.random.uniform(5.0, 20.0, size=lr_b)).astype(np.float32)
        vr = float(va[-1]) + 0.055 + 0.085 * np.log1p(np.sqrt(tr / 1.5))
        xr[b, :lr_b, 0] = tr
        xr[b, :lr_b, 1] = vr
        if lr_b < Lr:
            xr[b, lr_b:] = xr[b, lr_b - 1]

    with torch.no_grad():
        out = model(
            torch.from_numpy(xa),
            torch.from_numpy(len_a),
            torch.from_numpy(xr),
            torch.from_numpy(len_r),
            return_aux=True,
        )

    print(f"[SwitchSSM-SOH Quickstart] Parameters = {n_params:,}")
    print(f"  Standardized y_hat      : {np.round(out['y_hat'].numpy(), 4)}")
    print(f"  Decomposed var_alea     : {np.round(out['var_alea'].numpy(), 4)}")
    print(f"  Decomposed var_epis     : {np.round(out['var_epis'].numpy(), 4)}")
    print(f"  Precision-PoE gates (w) : {np.round(out['w_poe'].numpy()[0], 4)}")
    print(f"  Learned poles (s^-1)    : {np.round(out['poles'].numpy(), 5)}")


if __name__ == "__main__":
    main()
