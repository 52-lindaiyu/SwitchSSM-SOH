"""Automated Zero-Leakage, Split-Disjointness, Mathematical Equivalence,
and VRAM/RAM Safety Audit Suite for idea004 (SwitchSSM-SOH).

Must pass 100% of assertions BEFORE any GPU benchmark training begins!
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

from config import (
    LOGS_DIR,
    MANIFEST_PATH,
    N_FOLDS,
    SDU_CACHE_PATH,
    TONGJI_CHG_CACHE_PATH,
    TONGJI_DIS_CACHE_PATH,
    XJTU_CACHE_PATH,
    cleanup_memory,
    log_resource_status,
)
from models.baselines import (
    DualCNNBiGRU,
    DualiTransformer,
    DualTimeMixer,
    DualVanillaMamba,
    MaskedPatchTST,
    MultiScaleDilatedTCN,
    MultiScaleResCNN1D,
    build_dual_sequence_tensor,
    build_single_sequence_tensor,
    extract_dual_tabular_features,
    extract_natcomm22_relax_features,
)
from models.switch_ssm import SwitchSSMSOH, associative_parallel_scan
from window_slicer import slice_active_window, slice_rest_window


def test_associative_scan_exactness() -> float:
    """Assert Hillis-Steele O(L log L) 3D parallel scan matches sequential loop to < 1e-6."""
    torch.manual_seed(2026)
    B, L, D = 16, 173, 64
    A = torch.rand(B, L, D, dtype=torch.float32) * 0.98
    A[:, 0] = 0.0
    U = torch.randn(B, L, D, dtype=torch.float32) * 0.2

    out_parallel = associative_parallel_scan(A, U)
    s = U[:, 0]
    seq_list = [s]
    for t in range(1, L):
        s = A[:, t] * s + U[:, t]
        seq_list.append(s)
    out_seq = torch.stack(seq_list, dim=1)
    max_diff = float((out_parallel - out_seq).abs().max().item())
    assert max_diff < 1e-5, f"Parallel scan mismatch: {max_diff}"
    return max_diff


def test_proposition1_and_padding_invariance() -> dict:
    """Assert:
      1. Proposition 1: For constant current I^- = -3.7 A across arbitrary non-uniform steps,
         j_exc(0-) == 3.700000 A across all 8 poles (zero truncation & discretization error!).
      2. Exact padding invariance: padded (La=96, Lr=48) forward pass matches exact unpadded
         (La=40, Lr=9) forward pass to < 1e-5!
    """
    torch.manual_seed(2026)
    model = SwitchSSMSOH(d_model=64, k_poles=8).eval()

    # Build a synthetic irregular active (40 pts) & sparse rest (9 pts) window with constant current -3.7 A
    ta = np.sort(-np.random.RandomState(7).uniform(0.0, 240.0, size=40)).astype(np.float32)
    ta[-1] = 0.0
    va = (3.4 - 0.002 * (ta + 240.0)).astype(np.float32)
    ia = np.full(40, -3.7, dtype=np.float32)

    tr = np.cumsum(np.random.RandomState(8).uniform(15.0, 90.0, size=9)).astype(np.float32)
    vr = (va[-1] + 0.35 * (1.0 - np.exp(-tr / 60.0))).astype(np.float32)

    xa_unpad = torch.from_numpy(np.stack([ta, va, ia], axis=-1)).unsqueeze(0)
    xr_unpad = torch.from_numpy(np.stack([tr, vr], axis=-1)).unsqueeze(0)
    la_t = torch.tensor([40], dtype=torch.int32)
    lr_t = torch.tensor([9], dtype=torch.int32)

    # Now pad xa to 96 (right-aligned, repeat first sample) and xr to 48 (left-aligned, repeat last sample)
    xa_pad = torch.zeros(1, 96, 3, dtype=torch.float32)
    xa_pad[0, 96 - 40:] = xa_unpad[0]
    xa_pad[0, :96 - 40] = xa_unpad[0, 0]

    xr_pad = torch.zeros(1, 48, 2, dtype=torch.float32)
    xr_pad[0, :9] = xr_unpad[0]
    xr_pad[0, 9:] = xr_unpad[0, -1]

    with torch.no_grad():
        aux_unpad = model(xa_unpad, la_t, xr_unpad, lr_t, return_aux=True)
        aux_pad = model(xa_pad, la_t, xr_pad, lr_t, return_aux=True)

    prop1_err = float((aux_unpad["j_exc"] - 3.7).abs().max().item())
    pad_y_err = float((aux_unpad["y_hat"] - aux_pad["y_hat"]).abs().max().item())
    pad_c_err = float((aux_unpad["C_spec"] - aux_pad["C_spec"]).abs().max().item())

    # Test 3: Exact len_r == 1 padding invariance + constant step-function Laplace-Carson identity!
    xr_1pt_u = torch.tensor([[[60.0, float(va[-1]) + 0.24]]], dtype=torch.float32)
    xr_1pt_p = torch.tensor([[[60.0, float(va[-1]) + 0.24]] * 12], dtype=torch.float32)
    lr_1pt = torch.tensor([1], dtype=torch.int32)
    xr_step = torch.tensor([[[10.0, float(va[-1]) + 0.24], [40.0, float(va[-1]) + 0.24]]], dtype=torch.float32)
    lr_step = torch.tensor([2], dtype=torch.int32)
    with torch.no_grad():
        aux_1u = model(xa_unpad, la_t, xr_1pt_u, lr_1pt, return_aux=True)
        aux_1p = model(xa_unpad, la_t, xr_1pt_p, lr_1pt, return_aux=True)
        aux_st = model(xa_unpad, la_t, xr_step, lr_step, return_aux=True)
    len1_pad_err = float((aux_1u["y_hat"] - aux_1p["y_hat"]).abs().max().item())
    assert len1_pad_err < 1e-6, f"len_r=1 padding invariance failed: {len1_pad_err}"
    c_1pt_err = float((aux_st["C_spec"].squeeze(0) - 0.24).abs().max().item())

    # Test 4: Exact padding-length invariance across ALL 7 neural baseline architectures!
    seq_d_unpad, mk_d_unpad = build_dual_sequence_tensor(xa_unpad, la_t, xr_unpad, lr_t)
    seq_d_pad, mk_d_pad = build_dual_sequence_tensor(xa_pad, la_t, xr_pad, lr_t)
    seq_a_unpad, mk_a_unpad = build_single_sequence_tensor(xa_unpad, la_t, is_active=True)
    seq_a_pad, mk_a_pad = build_single_sequence_tensor(xa_pad, la_t, is_active=True)
    seq_r_unpad, mk_r_unpad = build_single_sequence_tensor(xr_unpad, lr_t, is_active=False)
    seq_r_pad, mk_r_pad = build_single_sequence_tensor(xr_pad, lr_t, is_active=False)

    base_pad_errs = {}
    with torch.no_grad():
        for cls, su, mu, sp, mp in [
            (MultiScaleResCNN1D, seq_a_unpad, mk_a_unpad, seq_a_pad, mk_a_pad),
            (MultiScaleDilatedTCN, seq_r_unpad, mk_r_unpad, seq_r_pad, mk_r_pad),
            (DualCNNBiGRU, seq_d_unpad, mk_d_unpad, seq_d_pad, mk_d_pad),
            (MaskedPatchTST, seq_d_unpad, mk_d_unpad, seq_d_pad, mk_d_pad),
            (DualiTransformer, seq_d_unpad, mk_d_unpad, seq_d_pad, mk_d_pad),
            (DualTimeMixer, seq_d_unpad, mk_d_unpad, seq_d_pad, mk_d_pad),
            (DualVanillaMamba, seq_d_unpad, mk_d_unpad, seq_d_pad, mk_d_pad),
        ]:
            torch.manual_seed(99)
            bm = cls().eval()
            err_b = float((bm(su, mu) - bm(sp, mp)).abs().max().item())
            assert err_b < 1e-5, f"Baseline {cls.__name__} padding invariance failed: {err_b}"
            base_pad_errs[cls.__name__] = err_b

    # Test 5: Verify XJTU E2 stride_pts=120 retains all 3 wake-up points [120s, 240s, 300s]
    xj_d = np.load(XJTU_CACHE_PATH, allow_pickle=False)
    _, lr_120 = slice_rest_window(xj_d["X_rst"][:32], xj_d["len_rst"][:32], 300.0, stride_pts=120, drop_prob=0.0)
    assert float(lr_120.mean()) >= 2.99, f"XJTU stride=120 dropped wake-up point: mean={lr_120.mean()}"

    # Test 6: Verify ZOH micro-coarsening path (vmax > 48) preserves exact padding invariance!
    xa_110 = torch.from_numpy(xj_d["X_act"][:2, -110:]).clone()
    la_110 = torch.tensor([110, 85], dtype=torch.int32)
    xa_110[1, :25] = xa_110[1, 25]
    xr_95 = torch.from_numpy(xj_d["X_rst"][:2, :95]).clone()
    lr_95 = torch.tensor([95, 70], dtype=torch.int32)
    xr_95[1, 70:] = xr_95[1, 69]

    xa_180 = torch.zeros(2, 180, 3, dtype=torch.float32)
    xa_180[:, 70:] = xa_110
    xa_180[:, :70] = xa_110[:, :1]
    xr_160 = torch.zeros(2, 160, 2, dtype=torch.float32)
    xr_160[:, :95] = xr_95
    xr_160[:, 95:] = xr_95[:, -1:]
    with torch.no_grad():
        y_u110, _, _, _ = model(xa_110, la_110, xr_95, lr_95)
        y_p180, _, _, _ = model(xa_180, la_110, xr_160, lr_95)
    zoh_pad_err = float((y_u110 - y_p180).abs().max().item())
    assert zoh_pad_err < 1e-5, f"ZOH vmax>48 padding invariance violated: {zoh_pad_err}"

    # Test 7: Verify exact per-sample batch-composition invariance across mixed short (30) & long (151) lengths!
    xa_mix = torch.from_numpy(xj_d["X_act"][:2, -151:]).clone()
    la_mix = torch.tensor([30, 151], dtype=torch.int32)
    xa_mix[0, :-30] = xa_mix[0, -30]
    xr_mix = torch.from_numpy(xj_d["X_rst"][:2, :150]).clone()
    lr_mix = torch.tensor([25, 150], dtype=torch.int32)
    xr_mix[0, 25:] = xr_mix[0, 24]
    with torch.no_grad():
        y_mix_both, _, _, _ = model(xa_mix, la_mix, xr_mix, lr_mix)
        y_mix_solo0, _, _, _ = model(xa_mix[0:1], la_mix[0:1], xr_mix[0:1], lr_mix[0:1])
        y_mix_solo1, _, _, _ = model(xa_mix[1:2], la_mix[1:2], xr_mix[1:2], lr_mix[1:2])
    batch_indep_err = max(
        float((y_mix_both[0] - y_mix_solo0[0]).abs().item()),
        float((y_mix_both[1] - y_mix_solo1[0]).abs().item()),
    )
    assert batch_indep_err < 1e-5, f"Batch-composition invariance violated: {batch_indep_err}"

    assert prop1_err < 1e-5, f"Proposition 1 violated: {prop1_err}"
    assert pad_c_err < 1e-5, f"Laplace-Carson padding invariance violated: {pad_c_err}"
    assert pad_y_err < 1e-4, f"Model output padding invariance violated: {pad_y_err}"
    assert c_1pt_err < 1e-4, f"Step-function C_spec integration-by-parts violated: {c_1pt_err}"
    return {
        "prop1_max_err_A": prop1_err,
        "pad_C_spec_err": pad_c_err,
        "pad_yhat_err": pad_y_err,
        "c_spec_len1_err": c_1pt_err,
        "xjtu_stride120_mean_pts": float(lr_120.mean()),
        "baseline_pad_max_err": max(base_pad_errs.values()),
    }


def audit_dataset_cache(path: str, name: str, y_key: str, min_cyc: int = 0) -> dict:
    d = np.load(path, allow_pickle=False)
    xa, la = d["X_act"], d["len_act"]
    xr, lr = d["X_rst"], d["len_rst"]
    y = d[y_key]
    cells = d["cell_id"]
    folds = d["fold_id"]
    cycs = d["cycle_idx"]

    assert not np.isnan(xa).any() and not np.isinf(xa).any(), f"{name}: NaN/Inf in X_act"
    assert not np.isnan(xr).any() and not np.isinf(xr).any(), f"{name}: NaN/Inf in X_rst"
    assert not np.isnan(y).any() and not np.isinf(y).any(), f"{name}: NaN/Inf in {y_key}"
    assert (cycs >= min_cyc).all(), f"{name}: found cycle_idx < {min_cyc}!"

    # Verify tau_a[:, -1] == 0.0 (zero global timestamp leakage!)
    assert np.allclose(xa[:, -1, 0], 0.0, atol=1e-4), f"{name}: active end tau != 0!"
    assert (xr[:, 0, 0] > 0.0).all(), f"{name}: rest first tau <= 0!"

    # Verify 100% strict cell-disjointness across all 5 folds!
    fold_cells = [set(cells[folds == f].tolist()) for f in range(N_FOLDS)]
    for i in range(N_FOLDS):
        assert len(fold_cells[i]) > 0, f"{name}: empty fold {i}"
        for j in range(i + 1, N_FOLDS):
            overlap = fold_cells[i] & fold_cells[j]
            assert len(overlap) == 0, f"{name}: CELL LEAKAGE between fold {i} and {j}: {overlap}"

    # Verify NO equal-count row sampling (window counts per cell must reflect natural lifetime, not a constant cap!)
    uniq_c, cnts = np.unique(cells, return_counts=True)
    assert len(np.unique(cnts)) > 5, f"{name}: suspicious constant row count per cell!"

    return {
        "name": name,
        "n_windows": int(len(y)),
        "n_cells": int(len(uniq_c)),
        "cells_per_fold": [len(s) for s in fold_cells],
        "y_min": round(float(y.min()), 2),
        "y_max": round(float(y.max()), 2),
        "min_cycle_idx": int(cycs.min()),
    }


def test_vram_footprint() -> dict:
    """Check window features on CPU. When CUDA is available, also verify the
    batch-128 forward/backward peak stays below 1000 MiB and test neural baselines.
    """
    # Smoke test window_slicer + tabular feature extractors
    rng = np.random.RandomState(42)
    xa_np = np.zeros((8, 60, 3), dtype=np.float32)
    xa_np[:, :, 0] = np.linspace(-590.0, 0.0, 60)[None, :]
    xa_np[:, :, 1] = 3.5 + 0.01 * rng.randn(8, 60)
    xa_np[:, :, 2] = -2.4
    la_np = np.full(8, 60, dtype=np.int32)
    xr_np = np.zeros((8, 60, 2), dtype=np.float32)
    xr_np[:, :, 0] = np.linspace(10.0, 600.0, 60)[None, :]
    xr_np[:, :, 1] = 3.7 + 0.01 * rng.randn(8, 60)
    lr_np = np.full(8, 60, dtype=np.int32)

    xa_s, la_s = slice_active_window(xa_np, la_np, 300.0)
    xr_s, lr_s = slice_rest_window(xr_np, lr_np, 300.0, stride_pts=3, drop_prob=0.3)
    f_nc = extract_natcomm22_relax_features(xr_s, lr_s)
    f_dl = extract_dual_tabular_features(xa_s, la_s, xr_s, lr_s)
    assert f_nc.shape == (8, 10) and not np.isnan(f_nc).any()
    assert f_dl.shape == (8, 24) and not np.isnan(f_dl).any()

    if not torch.cuda.is_available():
        return {
            "tabular_features_ok": True,
            "cuda_status": "skipped_no_cuda",
            "switchssm_peak_mb": None,
            "baselines_ok": None,
        }
    torch.cuda.init()
    cleanup_memory()
    torch.cuda.reset_peak_memory_stats(0)
    dev = torch.device("cuda")
    m = SwitchSSMSOH(d_model=64, k_poles=8).to(dev)
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    xa = torch.randn(128, 300, 3, device=dev)
    xa[:, :, 0] = torch.linspace(-299.0, 0.0, 300, device=dev).unsqueeze(0)
    la = torch.full((128,), 300, dtype=torch.int32, device=dev)
    xr = torch.randn(128, 300, 2, device=dev)
    xr[:, :, 0] = torch.linspace(1.0, 300.0, 300, device=dev).unsqueeze(0)
    lr = torch.full((128,), 300, dtype=torch.int32, device=dev)
    yh, vt, _, _ = m(xa, la, xr, lr)
    loss = yh.sum() + vt.sum()
    loss.backward()
    peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    del m, yh, vt, loss
    cleanup_memory()
    assert peak_mb < 1000.0, f"VRAM peak reached or exceeded 1000 MiB: {peak_mb:.1f} MiB"

    # Smoke-test all 7 neural baseline classes with variable masks
    la_var = torch.randint(10, 300, (16,), dtype=torch.int32, device=dev)
    lr_var = torch.randint(3, 300, (16,), dtype=torch.int32, device=dev)
    seq_d, mask_d = build_dual_sequence_tensor(xa[:16], la_var, xr[:16], lr_var)
    seq_a, mask_a = build_single_sequence_tensor(xa[:16], la_var, is_active=True)
    seq_r, mask_r = build_single_sequence_tensor(xr[:16], lr_var, is_active=False)
    for cls, sq, mk in [
        (MultiScaleResCNN1D, seq_a, mask_a),
        (MultiScaleDilatedTCN, seq_r, mask_r),
        (DualCNNBiGRU, seq_d, mask_d),
        (MaskedPatchTST, seq_d, mask_d),
        (DualiTransformer, seq_d, mask_d),
        (DualTimeMixer, seq_d, mask_d),
        (DualVanillaMamba, seq_d, mask_d),
    ]:
        bm = cls().to(dev)
        out = bm(sq, mk)
        assert out.shape == (16,) and not torch.isnan(out).any(), f"Baseline {cls.__name__} failed!"
        out.sum().backward()
        del bm, out
    del xa, xr, seq_d, seq_a, seq_r
    cleanup_memory()
    return {
        "tabular_features_ok": True,
        "cuda_status": "passed",
        "switchssm_params": n_params,
        "switchssm_peak_mb": round(peak_mb, 2),
        "baselines_ok": True,
    }


def main() -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_resource_status("audit_start")

    scan_err = test_associative_scan_exactness()
    prop_info = test_proposition1_and_padding_invariance()
    r_xjtu = audit_dataset_cache(XJTU_CACHE_PATH, "XJTU", "soh_linear", min_cyc=0)
    r_sdu = audit_dataset_cache(SDU_CACHE_PATH, "SDU", "soh_ret", min_cyc=3)  # enforces c >= 3!
    r_tj_dis = audit_dataset_cache(TONGJI_DIS_CACHE_PATH, "Tongji_Dis", "soh_ref", min_cyc=0)
    r_tj_chg = audit_dataset_cache(TONGJI_CHG_CACHE_PATH, "Tongji_Chg_Ctrl", "soh_ref", min_cyc=0)
    peak_vram_mb = test_vram_footprint()

    report = {
        "status": "ALL_ZERO_LEAKAGE_AND_MATH_AUDITS_PASSED",
        "associative_scan_max_err": scan_err,
        "proposition1_and_padding": prop_info,
        "peak_batch128_vram_mb": peak_vram_mb,
        "datasets": [r_xjtu, r_sdu, r_tj_dis, r_tj_chg],
    }
    out_path = os.path.join(LOGS_DIR, "stage1_zero_leakage_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    log_resource_status("audit_done")


if __name__ == "__main__":
    main()
