"""Stage 3 Orthogonal Ablations (A1-A6) & Deep Mechanism/Robustness Suite (E1-E5)
for idea004 (SwitchSSM-SOH).

Executes with automatic per-experiment resume and strict RAM (<2.0 GB) / VRAM (<1.5 GB) guardrails:
  - A1-A6: 6 Orthogonal Architectural & Mathematical Ablations across XJTU, SDU, and Tongji
  - E1:    2D/3D Cross-Phase Time-Allocation Pareto Grid (T_act x T_rst) on XJTU
  - E2:    BMS Sleep-Mode Sparse & Asynchronous Drop Stress Test (1s -> 120s + 50% drop)
  - E3:    Zero-Shot OOD Extrapolation (SDU <=2C->3C LPO, Tongji Temp LOTO, XJTU CC->RW)
  - E4:    Mechanism Controls (Tongji Dis->Rst vs Chg->Rst CV Control, DeltaV-Only Masking, 3-Label Audit)
  - E5:    Exact Out-of-Fold 3D Jacobian Sensitivity & Latent Manifold Bundle Extraction
"""
from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from config import (
    CKPT_DIR,
    D_MODEL,
    EPOCHS_MAIN,
    K_POLES,
    LOGS_DIR,
    N_FOLDS,
    RESULTS_DIR,
    SDU_CACHE_PATH,
    SEED,
    TABLES_DIR,
    TONGJI_CHG_CACHE_PATH,
    TONGJI_DIS_CACHE_PATH,
    XJTU_CACHE_PATH,
    cleanup_memory,
    log_resource_status,
)
from metrics_and_trainer import (
    compute_comprehensive_metrics,
    fit_predict_baseline_split,
    fit_predict_switchssm_split,
    paired_cell_significance,
    run_baseline_5fold,
    run_switchssm_5fold,
)
from models.switch_ssm import SwitchSSMSOH
from window_slicer import slice_active_window, slice_rest_window


def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def load_npz_dict(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        return {}
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k].copy() for k in d.files}


# ==============================================================================
# PART 1: A1-A6 ORTHOGONAL ABLATIONS ACROSS ALL 3 DATASETS
# ==============================================================================
ABLATION_SPECS = [
    ("Full (SwitchSSM-SOH)", {}),
    ("A1: w/o DualClock-S6 (Static Active)", {"use_act_ssm": False}),
    ("A2: w/o Singular-Jump State Handoff", {"use_jump_map": False}),
    ("A3: w/o CarsonLaplace-8 Resolvent", {"use_laplace": False}),
    ("A4: w/o Pole-Coupled Deconfounding", {"use_deconf": False}),
    ("A5: w/o Continuous-Time Quadrature", {"use_ct": False}),
    ("A6: w/o Heteroscedastic Precision-PoE", {"use_poe": False}),
]


def run_ablations_a1_a6() -> None:
    print("=" * 100, flush=True)
    print("[STAGE 3 - PART 1] Running A1-A6 Orthogonal Ablations across XJTU, SDU, and Tongji...", flush=True)
    datasets = [
        ("XJTU_Main", XJTU_CACHE_PATH, "soh_linear", 150.0, 150.0),
        ("SDU_66_Main", SDU_CACHE_PATH, "soh_ret", 300.0, 300.0),
        ("Tongji_108_Main", TONGJI_DIS_CACHE_PATH, "soh_ref", 300.0, 600.0),
    ]
    all_rows: List[Dict] = []

    for suite, cpath, ykey, ta_s, tr_s in datasets:
        raw = np.load(cpath, allow_pickle=False)
        xa, la = slice_active_window(raw["X_act"], raw["len_act"], ta_s)
        xr, lr = slice_rest_window(raw["X_rst"], raw["len_rst"], tr_s)
        y = raw[ykey].astype(np.float32)
        folds = raw["fold_id"].astype(np.int32)
        cells = raw["cell_id"]
        del raw
        cleanup_memory()

        abl_oof_path = os.path.join(RESULTS_DIR, f"oof_ablations_{suite}.npz")
        store = load_npz_dict(abl_oof_path)
        main_oof = load_npz_dict(os.path.join(RESULTS_DIR, f"oof_{suite}.npz"))
        if "pred::SwitchSSM-SOH" in main_oof:
            store["Full (SwitchSSM-SOH)"] = main_oof["pred::SwitchSSM-SOH"]

        for v_name, kw in ABLATION_SPECS:
            if v_name in store and len(store[v_name]) == len(y):
                met = compute_comprehensive_metrics(y, store[v_name], cells)
                print(f"  [{suite} Cached] {v_name:38s} | Cell MAE={met['cell_mae']:.3f}% | Cell RMSE={met['cell_rmse']:.3f}%", flush=True)
                continue
            t0 = time.time()
            p_oof, _, _ = run_switchssm_5fold(xa, la, xr, lr, y, folds, cells, epochs=EPOCHS_MAIN, model_kwargs=kw)
            store[v_name] = p_oof
            np.savez_compressed(abl_oof_path, **store)
            met = compute_comprehensive_metrics(y, p_oof, cells)
            print(
                f"  [{suite} {time.time()-t0:5.1f}s] {v_name:38s} | Cell MAE={met['cell_mae']:.3f}% | Cell RMSE={met['cell_rmse']:.3f}%",
                flush=True,
            )
            cleanup_memory()

        p_full = store["Full (SwitchSSM-SOH)"]
        m_full = compute_comprehensive_metrics(y, p_full, cells)
        for v_name, _ in ABLATION_SPECS:
            pv = store[v_name]
            met = compute_comprehensive_metrics(y, pv, cells)
            sig = paired_cell_significance(y, p_full, pv, cells) if v_name != "Full (SwitchSSM-SOH)" else {
                "delta_cell_mae": 0.0, "ci95_mae_low": 0.0, "ci95_mae_high": 0.0,
                "delta_cell_rmse": 0.0, "wilcoxon_p_two_sided": 1.0,
            }
            all_rows.append({
                "suite": suite,
                "variant": v_name,
                "cell_mae": round(met["cell_mae"], 4),
                "cell_rmse": round(met["cell_rmse"], 4),
                "win_mae": round(met["win_mae"], 4),
                "win_rmse": round(met["win_rmse"], 4),
                "degradation_cell_mae": round(met["cell_mae"] - m_full["cell_mae"], 4),
                "degradation_cell_rmse": round(met["cell_rmse"] - m_full["cell_rmse"], 4),
                "ci95_deg_mae_low": round(sig["ci95_mae_low"], 4),
                "ci95_deg_mae_high": round(sig["ci95_mae_high"], 4),
                "wilcoxon_p": float(f"{sig['wilcoxon_p_two_sided']:.3e}"),
            })
        del xa, la, xr, lr, store, main_oof
        cleanup_memory()

    write_csv(os.path.join(TABLES_DIR, "table2_ablations_all_datasets.csv"), all_rows)
    log_resource_status("after_ablations")


# ==============================================================================
# PART 2: E1 CROSS-PHASE TIME-ALLOCATION PARETO GRID (XJTU)
# ==============================================================================
def run_e1_time_budget_pareto() -> None:
    out_csv = os.path.join(TABLES_DIR, "table3_e1_time_budget_grid.csv")
    cache_npz = os.path.join(RESULTS_DIR, "e1_pareto_cache.npz")
    print("=" * 100, flush=True)
    print("[STAGE 3 - E1] Running Cross-Phase Time-Allocation Pareto Grid on XJTU...", flush=True)

    raw = np.load(XJTU_CACHE_PATH, allow_pickle=False)
    xa_raw, la_raw = raw["X_act"], raw["len_act"]
    xr_raw, lr_raw = raw["X_rst"], raw["len_rst"]
    y = raw["soh_linear"].astype(np.float32)
    folds = raw["fold_id"].astype(np.int32)
    cells = raw["cell_id"]
    del raw

    store = load_npz_dict(cache_npz)
    main_xj = load_npz_dict(os.path.join(RESULTS_DIR, "oof_XJTU_Main.npz"))
    if "pred::SwitchSSM-SOH" in main_xj:
        store["SwitchSSM::150_150"] = main_xj["pred::SwitchSSM-SOH"]
    grid_vals = [60.0, 120.0, 150.0, 180.0, 300.0]
    rows: List[Dict] = []

    # Pre-slice once per duration to avoid repeated slicing
    act_slices = {t: slice_active_window(xa_raw, la_raw, t) for t in grid_vals}
    rst_slices = {t: slice_rest_window(xr_raw, lr_raw, t) for t in grid_vals}
    del xa_raw, la_raw, xr_raw, lr_raw
    cleanup_memory()

    # 1. Dual SwitchSSM-SOH 5x5 grid
    for ta in grid_vals:
        for tr in grid_vals:
            key = f"SwitchSSM::{int(ta)}_{int(tr)}"
            if key not in store:
                xa_s, la_s = act_slices[ta]
                xr_s, lr_s = rst_slices[tr]
                p_oof, _, _ = run_switchssm_5fold(xa_s, la_s, xr_s, lr_s, y, folds, cells, epochs=65)
                store[key] = p_oof
                np.savez_compressed(cache_npz, **store)
            met = compute_comprehensive_metrics(y, store[key], cells)
            rows.append({
                "regime": "Dual-SwitchSSM",
                "t_act_s": int(ta),
                "t_rst_s": int(tr),
                "t_total_s": int(ta + tr),
                "cell_mae": round(met["cell_mae"], 4),
                "cell_rmse": round(met["cell_rmse"], 4),
                "win_mae": round(met["win_mae"], 4),
            })
            print(f"  [E1 Dual] T_act={int(ta):3d}s, T_rst={int(tr):3d}s (Tot={int(ta+tr):3d}s) -> Cell MAE={met['cell_mae']:.3f}%", flush=True)

    # 2. Single-phase boundary curves (T_rst=0 ActOnly-PatchTST & T_act=0 RstOnly-MSTCN)
    dummy_xa, dummy_la = act_slices[60.0]
    dummy_xr, dummy_lr = rst_slices[60.0]
    for t_s in grid_vals:
        ka = f"ActOnly::{int(t_s)}_0"
        if ka not in store:
            xa_f, la_f = act_slices[t_s]
            store[ka] = run_baseline_5fold("ActOnly-PatchTST", dummy_xa, dummy_la, dummy_xr, dummy_lr, xa_f, la_f, dummy_xr, dummy_lr, y, folds, cells, epochs=65)
            np.savez_compressed(cache_npz, **store)
        ma = compute_comprehensive_metrics(y, store[ka], cells)
        rows.append({
            "regime": "Single-ActOnly-PatchTST",
            "t_act_s": int(t_s),
            "t_rst_s": 0,
            "t_total_s": int(t_s),
            "cell_mae": round(ma["cell_mae"], 4),
            "cell_rmse": round(ma["cell_rmse"], 4),
            "win_mae": round(ma["win_mae"], 4),
        })

        kr = f"RstOnly::0_{int(t_s)}"
        if kr not in store:
            xr_f, lr_f = rst_slices[t_s]
            store[kr] = run_baseline_5fold("RstOnly-MSTCN", dummy_xa, dummy_la, dummy_xr, dummy_lr, dummy_xa, dummy_la, xr_f, lr_f, y, folds, cells, epochs=65)
            np.savez_compressed(cache_npz, **store)
        mr = compute_comprehensive_metrics(y, store[kr], cells)
        rows.append({
            "regime": "Single-RstOnly-MSTCN",
            "t_act_s": 0,
            "t_rst_s": int(t_s),
            "t_total_s": int(t_s),
            "cell_mae": round(mr["cell_mae"], 4),
            "cell_rmse": round(mr["cell_rmse"], 4),
            "win_mae": round(mr["win_mae"], 4),
        })

    write_csv(out_csv, rows)
    del act_slices, rst_slices, store
    cleanup_memory()
    log_resource_status("after_e1")


# ==============================================================================
# PART 3: E2 BMS SLEEP-MODE ULTRA-SPARSE & IRREGULAR SAMPLING STRESS TEST
# ==============================================================================
def run_e2_bms_sparse_sleep() -> None:
    out_csv = os.path.join(TABLES_DIR, "table4_e2_bms_sparse_sleep.csv")
    cache_npz = os.path.join(RESULTS_DIR, "e2_sparse_sleep_cache.npz")
    print("=" * 100, flush=True)
    print("[STAGE 3 - E2] Running BMS Sleep-Mode Ultra-Sparse Sampling Stress Test on XJTU...", flush=True)

    raw = np.load(XJTU_CACHE_PATH, allow_pickle=False)
    xa_150, la_150 = slice_active_window(raw["X_act"], raw["len_act"], 150.0)
    xr_raw, lr_raw = raw["X_rst"], raw["len_rst"]
    y = raw["soh_linear"].astype(np.float32)
    folds = raw["fold_id"].astype(np.int32)
    cells = raw["cell_id"]
    del raw

    sleep_settings = [
        ("dt=1s (Dense, 300 pts)", 1, 0.0),
        ("dt=5s (60 pts)", 5, 0.0),
        ("dt=10s (30 pts)", 10, 0.0),
        ("dt=30s (10 pts)", 30, 0.0),
        ("dt=60s (5 pts)", 60, 0.0),
        ("dt=120s (3 pts)", 120, 0.0),
        ("dt=30s + 40% Async Drop", 30, 0.40),
        ("dt=60s + 50% Async Drop", 60, 0.50),
    ]
    e2_models = [
        "SwitchSSM-SOH",
        "SwitchSSM (w/o ContTime A5)",
        "Dual-LightGBM",
        "Dual-CNN-BiGRU",
        "Dual-PatchTST",
        "Dual-Vanilla-Mamba",
    ]
    store = load_npz_dict(cache_npz)
    rows: List[Dict] = []

    for label, stride_pts, drop_p in sleep_settings:
        xr_s, lr_s = slice_rest_window(xr_raw, lr_raw, 300.0, stride_pts=stride_pts, drop_prob=drop_p, seed=SEED + stride_pts)
        mean_pts = float(np.mean(lr_s))
        for m_name in e2_models:
            key = f"{label}::{m_name}"
            if key not in store:
                t0 = time.time()
                if m_name == "SwitchSSM-SOH":
                    p_oof, _, _ = run_switchssm_5fold(xa_150, la_150, xr_s, lr_s, y, folds, cells, epochs=EPOCHS_MAIN)
                elif m_name == "SwitchSSM (w/o ContTime A5)":
                    p_oof, _, _ = run_switchssm_5fold(
                        xa_150, la_150, xr_s, lr_s, y, folds, cells, epochs=EPOCHS_MAIN, model_kwargs={"use_ct": False}
                    )
                else:
                    p_oof = run_baseline_5fold(
                        m_name, xa_150, la_150, xr_s, lr_s, xa_150, la_150, xr_s, lr_s, y, folds, cells, epochs=EPOCHS_MAIN
                    )
                store[key] = p_oof
                np.savez_compressed(cache_npz, **store)
                dt_s = time.time() - t0
            else:
                dt_s = 0.0
            met = compute_comprehensive_metrics(y, store[key], cells)
            rows.append({
                "setting": label,
                "stride_s": stride_pts,
                "drop_prob": drop_p,
                "mean_rest_pts": round(mean_pts, 2),
                "model": m_name,
                "cell_mae": round(met["cell_mae"], 4),
                "cell_rmse": round(met["cell_rmse"], 4),
                "win_mae": round(met["win_mae"], 4),
            })
            print(f"  [E2 {dt_s:4.1f}s] {label:25s} | {m_name:28s} -> Cell MAE={met['cell_mae']:.3f}%", flush=True)
        cleanup_memory()

    write_csv(out_csv, rows)
    del xa_150, la_150, xr_raw, lr_raw, store
    cleanup_memory()
    log_resource_status("after_e2")


# ==============================================================================
# PART 4: E3 ZERO-SHOT OUT-OF-DISTRIBUTION EXTRAPOLATION (C-RATE, TEMP, CC->RW)
# ==============================================================================
def run_e3_zero_shot_ood() -> None:
    out_csv = os.path.join(TABLES_DIR, "table5_e3_ood_transfer.csv")
    cache_npz = os.path.join(RESULTS_DIR, "e3_ood_cache.npz")
    print("=" * 100, flush=True)
    print("[STAGE 3 - E3] Running Zero-Shot OOD Extrapolation (SDU 3C LPO, Tongji Temp LOTO, XJTU CC->RW)...", flush=True)

    store = load_npz_dict(cache_npz)
    rows: List[Dict] = []

    # --- E3a: SDU Zero-Shot High-Rate (Train <=2C [62 cells] -> Test Unseen 3C [4 cells]) ---
    sdu = np.load(SDU_CACHE_PATH, allow_pickle=False)
    xa_sdu, la_sdu = slice_active_window(sdu["X_act"], sdu["len_act"], 300.0)
    xr_sdu, lr_sdu = slice_rest_window(sdu["X_rst"], sdu["len_rst"], 300.0)
    y_sdu = sdu["soh_ret"].astype(np.float32)
    c_sdu = sdu["cell_id"]
    is_3c = sdu["is_3c_lpo"].astype(bool)
    tr_sdu, te_sdu = np.where(~is_3c)[0], np.where(is_3c)[0]
    del sdu

    e3a_models = [
        ("SwitchSSM-SOH", "ours", {}),
        ("SwitchSSM (w/o Deconfound A4)", "ours", {"use_deconf": False}),
        ("Dual-LightGBM", "base", {}),
        ("Dual-CNN-BiGRU", "base", {}),
        ("Dual-PatchTST", "base", {}),
        ("Dual-Vanilla-Mamba", "base", {}),
    ]
    for m_name, kind, kw in e3a_models:
        key = f"E3a_SDU_3C::{m_name}"
        if key not in store:
            if kind == "ours":
                p_te, _, _ = fit_predict_switchssm_split(
                    xa_sdu, la_sdu, xr_sdu, lr_sdu, y_sdu, tr_sdu, te_sdu, c_sdu, seed=SEED, epochs=EPOCHS_MAIN, model_kwargs=kw
                )
            else:
                p_te = fit_predict_baseline_split(
                    m_name, xa_sdu, la_sdu, xr_sdu, lr_sdu, xa_sdu, la_sdu, xr_sdu, lr_sdu, y_sdu, tr_sdu, te_sdu, c_sdu, seed=SEED, epochs=EPOCHS_MAIN
                )
            store[key] = p_te
            np.savez_compressed(cache_npz, **store)
        met = compute_comprehensive_metrics(y_sdu[te_sdu], store[key], c_sdu[te_sdu])
        rows.append({
            "task": "E3a: SDU Train<=2C -> Test 3C (-7.2A)",
            "heldout_domain": "3C High-Rate (4 cells)",
            "model": m_name,
            "n_test_cells": met["n_cells"],
            "n_test_windows": met["n_windows"],
            "cell_mae": round(met["cell_mae"], 4),
            "cell_rmse": round(met["cell_rmse"], 4),
            "win_mae": round(met["win_mae"], 4),
        })
        print(f"  [E3a SDU <=2C->3C] {m_name:30s} | Cell MAE={met['cell_mae']:.3f}% | Cell RMSE={met['cell_rmse']:.3f}%", flush=True)
    del xa_sdu, la_sdu, xr_sdu, lr_sdu
    cleanup_memory()

    # --- E3b: Tongji Leave-One-Temperature-Out (25C / 35C / 45C) ---
    tj = np.load(TONGJI_DIS_CACHE_PATH, allow_pickle=False)
    xa_tj, la_tj = slice_active_window(tj["X_act"], tj["len_act"], 300.0)
    xr_tj, lr_tj = slice_rest_window(tj["X_rst"], tj["len_rst"], 600.0)
    y_tj = tj["soh_ref"].astype(np.float32)
    c_tj = tj["cell_id"]
    temps_tj = tj["temperature"]
    del tj

    e3b_models = ["SwitchSSM-SOH", "Dual-LightGBM", "Dual-CNN-BiGRU", "Dual-PatchTST", "Dual-Vanilla-Mamba"]
    for held_t in ["25C", "35C", "45C"]:
        tr_t = np.where(temps_tj != held_t)[0]
        te_t = np.where(temps_tj == held_t)[0]
        for m_name in e3b_models:
            key = f"E3b_Tongji_{held_t}::{m_name}"
            if key not in store:
                if m_name == "SwitchSSM-SOH":
                    p_te, _, _ = fit_predict_switchssm_split(
                        xa_tj, la_tj, xr_tj, lr_tj, y_tj, tr_t, te_t, c_tj, seed=SEED, epochs=EPOCHS_MAIN
                    )
                else:
                    p_te = fit_predict_baseline_split(
                        m_name, xa_tj, la_tj, xr_tj, lr_tj, xa_tj, la_tj, xr_tj, lr_tj, y_tj, tr_t, te_t, c_tj, seed=SEED, epochs=EPOCHS_MAIN
                    )
                store[key] = p_te
                np.savez_compressed(cache_npz, **store)
            met = compute_comprehensive_metrics(y_tj[te_t], store[key], c_tj[te_t])
            rows.append({
                "task": f"E3b: Tongji LOTO -> {held_t}",
                "heldout_domain": held_t,
                "model": m_name,
                "n_test_cells": met["n_cells"],
                "n_test_windows": met["n_windows"],
                "cell_mae": round(met["cell_mae"], 4),
                "cell_rmse": round(met["cell_rmse"], 4),
                "win_mae": round(met["win_mae"], 4),
            })
            print(f"  [E3b Tongji->{held_t}] {m_name:30s} | Cell MAE={met['cell_mae']:.3f}% | Cell RMSE={met['cell_rmse']:.3f}%", flush=True)
    del xa_tj, la_tj, xr_tj, lr_tj
    cleanup_memory()

    # --- E3c: XJTU Zero-Shot Constant-Current (39 cells) -> Random-Walk Dynamic Load (8 cells) ---
    xj = np.load(XJTU_CACHE_PATH, allow_pickle=False)
    xa_xj, la_xj = slice_active_window(xj["X_act"], xj["len_act"], 150.0)
    xr_xj, lr_xj = slice_rest_window(xj["X_rst"], xj["len_rst"], 150.0)
    y_xj = xj["soh_linear"].astype(np.float32)
    c_xj = xj["cell_id"]
    is_rw = (xj["protocol"] == "XJTU_RW")
    tr_rw, te_rw = np.where(~is_rw)[0], np.where(is_rw)[0]
    del xj

    e3c_models = [
        ("SwitchSSM-SOH", "ours", {}),
        ("SwitchSSM (w/o Precision-PoE A6)", "ours", {"use_poe": False}),
        ("Dual-LightGBM", "base", {}),
        ("Dual-CNN-BiGRU", "base", {}),
        ("Dual-PatchTST", "base", {}),
        ("Dual-Vanilla-Mamba", "base", {}),
    ]
    gates_path = os.path.join(RESULTS_DIR, "e3c_cc_to_rw_gates.npz")
    for m_name, kind, kw in e3c_models:
        key = f"E3c_XJTU_RW::{m_name}"
        need_gates = (m_name == "SwitchSSM-SOH") and (not os.path.exists(gates_path))
        if (key not in store) or need_gates:
            if kind == "ours":
                p_te, s_te, aux_te = fit_predict_switchssm_split(
                    xa_xj, la_xj, xr_xj, lr_xj, y_xj, tr_rw, te_rw, c_xj,
                    seed=SEED, epochs=EPOCHS_MAIN, model_kwargs=kw, return_aux_te=(m_name == "SwitchSSM-SOH")
                )
                if m_name == "SwitchSSM-SOH" and aux_te is not None:
                    np.savez_compressed(
                        gates_path,
                        y_true=y_xj[te_rw],
                        y_pred=p_te,
                        y_std=s_te,
                        w_poe=aux_te["w_poe"],
                        cell_id=c_xj[te_rw],
                    )
            else:
                p_te = fit_predict_baseline_split(
                    m_name, xa_xj, la_xj, xr_xj, lr_xj, xa_xj, la_xj, xr_xj, lr_xj, y_xj, tr_rw, te_rw, c_xj, seed=SEED, epochs=EPOCHS_MAIN
                )
            store[key] = p_te
            np.savez_compressed(cache_npz, **store)
        met = compute_comprehensive_metrics(y_xj[te_rw], store[key], c_xj[te_rw])
        rows.append({
            "task": "E3c: XJTU Train CC -> Test Random-Walk (RW)",
            "heldout_domain": "Random-Walk Dynamic Load (8 cells)",
            "model": m_name,
            "n_test_cells": met["n_cells"],
            "n_test_windows": met["n_windows"],
            "cell_mae": round(met["cell_mae"], 4),
            "cell_rmse": round(met["cell_rmse"], 4),
            "win_mae": round(met["win_mae"], 4),
        })
        print(f"  [E3c XJTU CC->RW] {m_name:32s} | Cell MAE={met['cell_mae']:.3f}% | Cell RMSE={met['cell_rmse']:.3f}%", flush=True)

    write_csv(out_csv, rows)
    del xa_xj, la_xj, xr_xj, lr_xj, store
    cleanup_memory()
    log_resource_status("after_e3")


# ==============================================================================
# PART 5: E4 PHYSICAL MECHANISM & ANTI-CONFOUNDING CONTROLS
# ==============================================================================
def run_e4_mechanism_controls() -> None:
    out_csv = os.path.join(TABLES_DIR, "table6_e4_mechanism_controls.csv")
    cache_npz = os.path.join(RESULTS_DIR, "e4_mechanism_cache.npz")
    print("=" * 100, flush=True)
    print("[STAGE 3 - E4] Running Physical Mechanism & Anti-Confounding Controls...", flush=True)

    store = load_npz_dict(cache_npz)
    rows: List[Dict] = []

    # --- E4a: Tongji Chg->Rst CV-Equilibrated Negative Control vs Dis->Rst Non-Equilibrium ---
    chg = np.load(TONGJI_CHG_CACHE_PATH, allow_pickle=False)
    xa_c, la_c = slice_active_window(chg["X_act"], chg["len_act"], 300.0)
    xr_c, lr_c = slice_rest_window(chg["X_rst"], chg["len_rst"], 600.0)
    xa_cf, la_cf = slice_active_window(chg["X_act"], chg["len_act"], 900.0)
    xr_cf, lr_cf = slice_rest_window(chg["X_rst"], chg["len_rst"], 900.0)
    y_c = chg["soh_ref"].astype(np.float32)
    f_c = chg["fold_id"].astype(np.int32)
    c_c = chg["cell_id"]
    del chg

    tj_dis_oof = load_npz_dict(os.path.join(RESULTS_DIR, "oof_Tongji_108_Main.npz"))
    for m_name in ["SwitchSSM-SOH", "ActOnly-PatchTST", "RstOnly-MSTCN", "Dual-PatchTST", "Dual-LightGBM"]:
        # Record Dis->Rst from main OOF
        if f"pred::{m_name}" in tj_dis_oof:
            md = compute_comprehensive_metrics(tj_dis_oof["y_true"], tj_dis_oof[f"pred::{m_name}"], tj_dis_oof["cell_id"])
            rows.append({
                "control_experiment": "E4a: Tongji Dis->Rst (Non-Equilibrium Cutoff)",
                "dataset": "Tongji_Dis",
                "model": m_name,
                "cell_mae": round(md["cell_mae"], 4),
                "cell_rmse": round(md["cell_rmse"], 4),
                "win_mae": round(md["win_mae"], 4),
            })

        # Run Chg->Rst CV-Equilibrated Control
        kc = f"E4a_Tongji_Chg::{m_name}"
        if kc not in store:
            if m_name == "SwitchSSM-SOH":
                p_oof, _, _ = run_switchssm_5fold(xa_c, la_c, xr_c, lr_c, y_c, f_c, c_c, epochs=EPOCHS_MAIN)
            else:
                p_oof = run_baseline_5fold(m_name, xa_c, la_c, xr_c, lr_c, xa_cf, la_cf, xr_cf, lr_cf, y_c, f_c, c_c, epochs=EPOCHS_MAIN)
            store[kc] = p_oof
            np.savez_compressed(cache_npz, **store)
        mc = compute_comprehensive_metrics(y_c, store[kc], c_c)
        rows.append({
            "control_experiment": "E4a: Tongji Chg->Rst (CV-Equilibrated Negative Ctrl)",
            "dataset": "Tongji_Chg_Ctrl",
            "model": m_name,
            "cell_mae": round(mc["cell_mae"], 4),
            "cell_rmse": round(mc["cell_rmse"], 4),
            "win_mae": round(mc["win_mae"], 4),
        })
        print(f"  [E4a Chg->Rst Ctrl] {m_name:22s} | Cell MAE={mc['cell_mae']:.3f}% | Cell RMSE={mc['cell_rmse']:.3f}%", flush=True)
    del xa_c, la_c, xr_c, lr_c, xa_cf, la_cf, xr_cf, lr_cf, tj_dis_oof
    cleanup_memory()

    # --- E4b: Delta-V Only Control (mask_abs_v=True: strips absolute terminal voltage V_off!) ---
    for ds_lbl, cpath, yk, ta_s, tr_s in [
        ("XJTU_Main", XJTU_CACHE_PATH, "soh_linear", 150.0, 150.0),
        ("SDU_66_Main", SDU_CACHE_PATH, "soh_ret", 300.0, 300.0),
    ]:
        raw = np.load(cpath, allow_pickle=False)
        xa_m, la_m = slice_active_window(raw["X_act"], raw["len_act"], ta_s)
        xr_m, lr_m = slice_rest_window(raw["X_rst"], raw["len_rst"], tr_s)
        ym = raw[yk].astype(np.float32)
        fm = raw["fold_id"].astype(np.int32)
        cm = raw["cell_id"]
        del raw

        for m_name in ["SwitchSSM-SOH", "Dual-LightGBM", "Dual-CNN-BiGRU", "Dual-PatchTST"]:
            km = f"E4b_MaskAbsV_{ds_lbl}::{m_name}"
            if km not in store:
                if m_name == "SwitchSSM-SOH":
                    p_oof, _, _ = run_switchssm_5fold(
                        xa_m, la_m, xr_m, lr_m, ym, fm, cm, epochs=EPOCHS_MAIN, model_kwargs={"mask_abs_v": True}
                    )
                else:
                    p_oof = run_baseline_5fold(
                        m_name, xa_m, la_m, xr_m, lr_m, xa_m, la_m, xr_m, lr_m, ym, fm, cm, epochs=EPOCHS_MAIN, mask_abs_v=True
                    )
                store[km] = p_oof
                np.savez_compressed(cache_npz, **store)
            mm = compute_comprehensive_metrics(ym, store[km], cm)
            rows.append({
                "control_experiment": "E4b: Pure Trajectory DeltaV-Only (mask_abs_v=True)",
                "dataset": ds_lbl,
                "model": m_name,
                "cell_mae": round(mm["cell_mae"], 4),
                "cell_rmse": round(mm["cell_rmse"], 4),
                "win_mae": round(mm["win_mae"], 4),
            })
            print(f"  [E4b MaskAbsV {ds_lbl}] {m_name:22s} | Cell MAE={mm['cell_mae']:.3f}%", flush=True)
        del xa_m, la_m, xr_m, lr_m
        cleanup_memory()

    # --- E4c: XJTU 3-Label Reference Capacity Sensitivity Audit ---
    xj_oof = load_npz_dict(os.path.join(RESULTS_DIR, "oof_XJTU_Main.npz"))
    if xj_oof:
        y_lin = xj_oof["y_true"]
        adj_mask = xj_oof["is_adj_checkup"].astype(bool)
        cells_xj = xj_oof["cell_id"]
        for m_name in ["SwitchSSM-SOH", "Dual-LightGBM", "Dual-CNN-BiGRU", "Dual-PatchTST", "ActOnly-PatchTST", "RstOnly-MSTCN"]:
            pm = xj_oof[f"pred::{m_name}"]
            m_adj = compute_comprehensive_metrics(y_lin[adj_mask], pm[adj_mask], cells_xj[adj_mask])
            rows.append({
                "control_experiment": "E4c: XJTU Checkup-Adjacent Subset (|c-c_ref|<=1, Zero Interp)",
                "dataset": "XJTU_AdjCheckup",
                "model": m_name,
                "cell_mae": round(m_adj["cell_mae"], 4),
                "cell_rmse": round(m_adj["cell_rmse"], 4),
                "win_mae": round(m_adj["win_mae"], 4),
            })

    # Dedicated causal-hold training & evaluation on XJTU (zero future checkup lookup!)
    xj_raw = np.load(XJTU_CACHE_PATH, allow_pickle=False)
    xa_xd, la_xd = slice_active_window(xj_raw["X_act"], xj_raw["len_act"], 150.0)
    xr_xd, lr_xd = slice_rest_window(xj_raw["X_rst"], xj_raw["len_rst"], 150.0)
    xa_xf, la_xf = slice_active_window(xj_raw["X_act"], xj_raw["len_act"], 300.0)
    xr_xf, lr_xf = slice_rest_window(xj_raw["X_rst"], xj_raw["len_rst"], 300.0)
    y_caus = xj_raw["soh_causal"].astype(np.float32)
    f_xj = xj_raw["fold_id"].astype(np.int32)
    c_xj = xj_raw["cell_id"]
    del xj_raw

    for m_name in ["SwitchSSM-SOH", "Dual-LightGBM", "Dual-CNN-BiGRU", "Dual-PatchTST", "ActOnly-PatchTST", "RstOnly-MSTCN"]:
        kc = f"E4c_XJTU_Causal::{m_name}"
        if kc not in store:
            if m_name == "SwitchSSM-SOH":
                p_oof, _, _ = run_switchssm_5fold(xa_xd, la_xd, xr_xd, lr_xd, y_caus, f_xj, c_xj, epochs=EPOCHS_MAIN)
            else:
                p_oof = run_baseline_5fold(
                    m_name, xa_xd, la_xd, xr_xd, lr_xd, xa_xf, la_xf, xr_xf, lr_xf, y_caus, f_xj, c_xj, epochs=EPOCHS_MAIN
                )
            store[kc] = p_oof
            np.savez_compressed(cache_npz, **store)
        mc = compute_comprehensive_metrics(y_caus, store[kc], c_xj)
        rows.append({
            "control_experiment": "E4c: XJTU Strictly Causal Hold Label (soh_causal)",
            "dataset": "XJTU_CausalHold",
            "model": m_name,
            "cell_mae": round(mc["cell_mae"], 4),
            "cell_rmse": round(mc["cell_rmse"], 4),
            "win_mae": round(mc["win_mae"], 4),
        })
        print(f"  [E4c CausalHold] {m_name:22s} | Cell MAE={mc['cell_mae']:.3f}%", flush=True)

    write_csv(out_csv, rows)
    del xa_xd, la_xd, xr_xd, lr_xd, xa_xf, la_xf, xr_xf, lr_xf, store
    cleanup_memory()
    log_resource_status("after_e4")


# ==============================================================================
# PART 6: E5 EXACT OUT-OF-FOLD 3D SENSITIVITY LANDSCAPE & MANIFOLD BUNDLE
# ==============================================================================
def run_e5_3d_sensitivity_surface() -> None:
    out_npz = os.path.join(RESULTS_DIR, "e5_interpretability_3d_surfaces.npz")
    print("=" * 100, flush=True)
    print("[STAGE 3 - E5] Extracting Exact Out-of-Fold 3D Jacobian Sensitivity & PCA Manifold...", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compute exact out-of-fold |dy_hat / dV_r(tau)| across SDU (spanning 0.2C..3C & tau=10..300s)
    sdu = np.load(SDU_CACHE_PATH, allow_pickle=False)
    xa_s, la_s = slice_active_window(sdu["X_act"], sdu["len_act"], 300.0)
    xr_s, lr_s = slice_rest_window(sdu["X_rst"], sdu["len_rst"], 300.0)
    y_s = sdu["soh_ret"].astype(np.float32)
    f_s = sdu["fold_id"].astype(np.int32)
    prot_s = sdu["protocol"]
    del sdu

    N_s, Lr_s, _ = xr_s.shape
    grad_vr_sdu = np.zeros((N_s, Lr_s), dtype=np.float32)

    def _infer_zhealth_all(m_net: SwitchSSMSOH) -> np.ndarray:
        zs = []
        with torch.no_grad():
            for b0 in range(0, N_s, 256):
                xa_b = torch.from_numpy(xa_s[b0:b0 + 256]).to(dev)
                la_b = torch.from_numpy(la_s[b0:b0 + 256]).to(dev)
                xr_b = torch.from_numpy(xr_s[b0:b0 + 256]).to(dev)
                lr_b = torch.from_numpy(lr_s[b0:b0 + 256]).to(dev)
                aux = m_net(xa_b, la_b, xr_b, lr_b, return_aux=True)
                zs.append(aux["z_health"].cpu().numpy())
        return np.concatenate(zs, axis=0).astype(np.float64)

    zh_f0_std_all = None
    vt_zh0 = None
    pca3_zhealth = np.zeros((N_s, 3), dtype=np.float32)

    for f in range(N_FOLDS):
        ck_path = os.path.join(CKPT_DIR, f"SDU_66_Main_switchssm_fold{f}.pt")
        assert os.path.exists(ck_path), f"Missing checkpoint {ck_path}; run step3 first!"
        payload = torch.load(ck_path, map_location=dev)
        model = SwitchSSMSOH(**payload["model_kwargs"]).to(dev)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        model.requires_grad_(False)
        y_std = float(payload["y_std"])

        te_idx = np.where(f_s == f)[0]
        tr_idx = np.where(f_s != f)[0]
        for b0 in range(0, len(te_idx), 128):
            sl = te_idx[b0:b0 + 128]
            xa_b = torch.from_numpy(xa_s[sl]).to(dev)
            la_b = torch.from_numpy(la_s[sl]).to(dev)
            xr_b = torch.from_numpy(xr_s[sl]).to(dev).requires_grad_(True)
            lr_b = torch.from_numpy(lr_s[sl]).to(dev)
            yh, _, _, _ = model(xa_b, la_b, xr_b, lr_b)
            (yh.sum() * y_std).backward()
            # Gradient w.r.t. voltage channel V_r[:, :, 1] (% SOH per Volt)
            grad_vr_sdu[sl] = xr_b.grad[:, :, 1].detach().abs().cpu().numpy()

        # Train-only Orthogonal Procrustes alignment to Fold-0 latent basis (100% zero test leakage!)
        zh_all_f = _infer_zhealth_all(model)
        mu_f = zh_all_f[tr_idx].mean(axis=0, keepdims=True)
        sd_f = zh_all_f[tr_idx].std(axis=0, keepdims=True) + 1e-6
        zh_f_norm = (zh_all_f - mu_f) / sd_f
        if f == 0:
            zh_f0_std_all = zh_f_norm
            _, _, vt_zh0 = np.linalg.svd(zh_f_norm[tr_idx], full_matrices=False)
            pca3_zhealth[te_idx] = (zh_f_norm[te_idx] @ vt_zh0[:3].T).astype(np.float32)
        else:
            # Fit orthogonal rotation R_f strictly on shared training cells (f_s != 0) & (f_s != f)!
            sh_tr = np.where((f_s != 0) & (f_s != f))[0]
            u_p, _, vt_p = np.linalg.svd(zh_f_norm[sh_tr].T @ zh_f0_std_all[sh_tr], full_matrices=False)
            rot_f_to_0 = u_p @ vt_p
            zh_te_aligned = zh_f_norm[te_idx] @ rot_f_to_0
            pca3_zhealth[te_idx] = (zh_te_aligned @ vt_zh0[:3].T).astype(np.float32)

        del model
        cleanup_memory()

    # Bin into 2D grid (Pre-Cutoff Current |I_off| bins x Rest Time tau_r grid) for 3D surface plot
    i_abs_sdu = np.abs(xa_s[:, -1, 2])
    tau_grid_sdu = np.median(xr_s[:, :, 0], axis=0)  # 30 steps: 10s..300s
    c_bins = [(0.3, 0.8, "0.2C (0.48A)"), (1.0, 1.6, "0.5C (1.2A)"), (2.0, 2.8, "1.0C (2.4A)"), (4.2, 5.4, "2.0C (4.8A)"), (6.5, 8.0, "3.0C (7.2A)")]
    surf_currents, surf_labels, surf_sens = [], [], []
    for lo, hi, lbl in c_bins:
        m = (i_abs_sdu >= lo) & (i_abs_sdu <= hi)
        if m.sum() >= 10:
            surf_currents.append(float(np.median(i_abs_sdu[m])))
            surf_labels.append(lbl)
            surf_sens.append(np.mean(grad_vr_sdu[m], axis=0))

    # Train-only PCA basis for raw dual features (fit strictly on Fold-0 train cells, project all)
    from models.baselines import extract_dual_tabular_features
    raw_feat = extract_dual_tabular_features(xa_s, la_s, xr_s, lr_s).astype(np.float64)
    tr0 = np.where(f_s != 0)[0]
    mu_r = raw_feat[tr0].mean(axis=0, keepdims=True)
    sd_r = raw_feat[tr0].std(axis=0, keepdims=True) + 1e-6
    raw_norm = (raw_feat - mu_r) / sd_r
    _, _, vt_raw = np.linalg.svd(raw_norm[tr0], full_matrices=False)
    pca3_raw = (raw_norm @ vt_raw[:3].T).astype(np.float32)

    np.savez_compressed(
        out_npz,
        tau_grid_sdu=tau_grid_sdu.astype(np.float32),
        surf_currents=np.array(surf_currents, dtype=np.float32),
        surf_labels=np.array(surf_labels),
        surf_sensitivity=np.stack(surf_sens, axis=0).astype(np.float32),
        pca3_raw=pca3_raw,
        pca3_zhealth=pca3_zhealth,
        sdu_soh=y_s,
        sdu_i_abs=i_abs_sdu.astype(np.float32),
        sdu_protocol=prot_s,
    )
    print(f"  [E5 Saved] {out_npz} | surf_sensitivity shape={np.stack(surf_sens, axis=0).shape}", flush=True)
    del xa_s, la_s, xr_s, lr_s, grad_vr_sdu, zh_f0_std_all
    cleanup_memory()
    log_resource_status("after_e5")


def main() -> None:
    t0 = time.time()
    run_ablations_a1_a6()
    run_e1_time_budget_pareto()
    run_e2_bms_sparse_sleep()
    run_e3_zero_shot_ood()
    run_e4_mechanism_controls()
    run_e5_3d_sensitivity_surface()
    with open(os.path.join(LOGS_DIR, "stage3_ablations_supplements_done.json"), "w", encoding="utf-8") as f:
        json.dump({"status": "STAGE_3_COMPLETE", "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print("=" * 100, flush=True)
    print(f"[STAGE 3 COMPLETE] Total elapsed = {time.time() - t0:.1f}s", flush=True)
    log_resource_status("stage3_complete")


if __name__ == "__main__":
    main()
