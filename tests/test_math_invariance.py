"""Unit Verification of Proposition 1, Proposition 2 Associative Scan, and Padding Invariance."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.switch_ssm import SwitchSSMSOH, associative_parallel_scan


def verify_all() -> None:
    torch.manual_seed(2026)
    model = SwitchSSMSOH(d_model=64, k_poles=8).eval()

    # 1. Proposition 1: Exact constant-current invariance under irregular timestamps
    B, La, Lr = 2, 80, 20
    xa = torch.zeros(B, La, 3)
    xr = torch.zeros(B, Lr, 2)
    ta = torch.linspace(-180.0, 0.0, 60)
    xa[0, La - 60:, 0] = ta
    xa[0, La - 60:, 1] = 3.2
    xa[0, La - 60:, 2] = -6.0
    xa[0, :La - 60] = xa[0, La - 60]

    xa[1, :, 0] = torch.linspace(-240.0, 0.0, La)
    xa[1, :, 1] = 3.2
    xa[1, :, 2] = -2.0

    xr[:, :, 0] = torch.linspace(5.0, 150.0, Lr).unsqueeze(0)
    xr[:, :, 1] = 3.45

    with torch.no_grad():
        aux = model(xa, torch.tensor([60, La]), xr, torch.tensor([12, Lr]), return_aux=True)
    err_p1 = max(
        float((aux["j_exc"][0] - 6.0).abs().max()),
        float((aux["j_exc"][1] - 2.0).abs().max()),
    )
    assert err_p1 < 1e-5, f"Proposition 1 violation: {err_p1}"

    # 2. Proposition 2: Hillis-Steele associative scan vs sequential loop
    A_bar = torch.sigmoid(torch.randn(4, 37, 64))
    U_in = torch.randn(4, 37, 64)
    scan_out = associative_parallel_scan(A_bar, U_in)
    seq_out = torch.zeros_like(U_in)
    s = torch.zeros(4, 64)
    for t in range(37):
        s = A_bar[:, t] * s + U_in[:, t]
        seq_out[:, t] = s
    err_scan = float((scan_out - seq_out).abs().max())
    assert err_scan < 1e-5, f"Associative scan violation: {err_scan}"

    # 3. Exact batch/padding invariance
    with torch.no_grad():
        y_single, _, _, _ = model(xa[:1, La - 60:], torch.tensor([60]), xr[:1, :12], torch.tensor([12]))
        err_pad = float((aux["y_hat"][:1] - y_single).abs().max())
    assert err_pad < 1e-5, f"Padding invariance violation: {err_pad}"

    print(f"[PASS] Prop.1 err={err_p1:.2e} A | Prop.2 scan err={err_scan:.2e} | Pad err={err_pad:.2e}")


if __name__ == "__main__":
    verify_all()
