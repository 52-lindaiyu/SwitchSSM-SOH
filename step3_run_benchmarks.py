"""Stage 2 Main Benchmark Runner for idea004 (SwitchSSM-SOH).

Evaluates SwitchSSM-SOH + 10 Fair SOTA Baselines under Strict Equal-Total-Duration Observation Budgets
across 4 Benchmark Suites (221 certified continuous-discharge cells, 30,891 windows total):
  1. XJTU_Main      (47 cells, 5,959 windows, 5.0 min total: 2.5m Act + 2.5m Rst vs 5.0m Single, soh_linear)
  2. SDU_66_Main    (66 cells, 10,767 windows, 10.0 min total: 5.0m Act + 5.0m Rst vs 10.0m Single, soh_ret, c>=3)
  3. SDU_Homo1C_Nom (22 cells, 3,072 windows, 10.0 min total: 5.0m Act + 5.0m Rst vs 10.0m Single, soh_nom, c>=3)
  4. Tongji_108_Main(108 cells, 11,093 windows, 15.0 min total: 5.0m Act + 10.0m Rst vs 15.0m Single, soh_ref)

Includes per-model checkpoint/OOF resume, paired cell-level bootstrap (2,000 resamples) 95% CIs,
two-sided Wilcoxon signed-rank p-values, and strict RAM/VRAM telemetry after every model.
"""
from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List

import numpy as np

from config import (
    CKPT_DIR,
    EPOCHS_MAIN,
    LOGS_DIR,
    RESULTS_DIR,
    SDU_CACHE_PATH,
    TABLES_DIR,
    TONGJI_DIS_CACHE_PATH,
    XJTU_CACHE_PATH,
    cleanup_memory,
    log_resource_status,
)
from metrics_and_trainer import (
    HAS_LIGHTGBM,
    compute_comprehensive_metrics,
    paired_cell_significance,
    run_baseline_5fold,
    run_switchssm_5fold,
)
from window_slicer import slice_active_window, slice_rest_window

ALL_MODELS: List[str] = [
    "SwitchSSM-SOH",
    "ActOnly-PatchTST",
    "ActOnly-MSCNN",
    "NatComm22-Relax-GBR",
    "RstOnly-MSTCN",
    "Dual-LightGBM",
    "Dual-CNN-BiGRU",
    "Dual-PatchTST",
    "Dual-iTransformer",
    "Dual-TimeMixer",
    "Dual-Vanilla-Mamba",
]

SUITE_SPECS = [
    {
        "suite": "XJTU_Main",
        "cache_path": XJTU_CACHE_PATH,
        "target_key": "soh_linear",
        "subset_key": None,
        "t_act_dual": 150.0,
        "t_rst_dual": 150.0,
        "t_act_single": 300.0,
        "t_rst_single": 300.0,
        "save_aux": True,
    },
    {
        "suite": "SDU_66_Main",
        "cache_path": SDU_CACHE_PATH,
        "target_key": "soh_ret",
        "subset_key": None,
        "t_act_dual": 300.0,
        "t_rst_dual": 300.0,
        "t_act_single": 600.0,
        "t_rst_single": 600.0,
        "save_aux": True,
    },
    {
        "suite": "SDU_Homo1C_Nom",
        "cache_path": SDU_CACHE_PATH,
        "target_key": "soh_nom",
        "subset_key": "is_homo_1c",
        "t_act_dual": 300.0,
        "t_rst_dual": 300.0,
        "t_act_single": 600.0,
        "t_rst_single": 600.0,
        "save_aux": False,
    },
    {
        "suite": "Tongji_108_Main",
        "cache_path": TONGJI_DIS_CACHE_PATH,
        "target_key": "soh_ref",
        "subset_key": None,
        "t_act_dual": 300.0,
        "t_rst_dual": 600.0,
        "t_act_single": 900.0,
        "t_rst_single": 900.0,
        "save_aux": True,
    },
]


def load_oof_dict(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        return {}
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k].copy() for k in d.files}


def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def run_suite(spec: Dict) -> List[Dict]:
    suite = spec["suite"]
    print("=" * 100, flush=True)
    print(
        f"[STAGE 2 SUITE: {suite}] Dual=({spec['t_act_dual']:.0f}s+{spec['t_rst_dual']:.0f}s) "
        f"vs Single=({spec['t_act_single']:.0f}s / {spec['t_rst_single']:.0f}s) | Target={spec['target_key']} "
        f"| TreeBackend={'LightGBM' if HAS_LIGHTGBM else 'HistGBR'}",
        flush=True,
    )
    log_resource_status(f"before_{suite}")

    raw = np.load(spec["cache_path"], allow_pickle=False)
    mask = np.ones(len(raw[spec["target_key"]]), dtype=bool)
    if spec["subset_key"] is not None:
        mask = raw[spec["subset_key"]].astype(bool)

    xa_raw = raw["X_act"][mask]
    la_raw = raw["len_act"][mask]
    xr_raw = raw["X_rst"][mask]
    lr_raw = raw["len_rst"][mask]
    y = raw[spec["target_key"]][mask].astype(np.float32)
    folds = raw["fold_id"][mask].astype(np.int32)
    cells = raw["cell_id"][mask]
    cycs = raw["cycle_idx"][mask]

    extra_meta = {}
    for mk in ("protocol", "chemistry", "temperature", "soh_causal", "is_adj_checkup"):
        if mk in raw.files:
            extra_meta[mk] = raw[mk][mask]
    del raw
    cleanup_memory()

    # Slice strict equal-total-duration windows once on CPU
    xa_dual, la_dual = slice_active_window(xa_raw, la_raw, spec["t_act_dual"])
    xr_dual, lr_dual = slice_rest_window(xr_raw, lr_raw, spec["t_rst_dual"])
    xa_full, la_full = slice_active_window(xa_raw, la_raw, spec["t_act_single"])
    xr_full, lr_full = slice_rest_window(xr_raw, lr_raw, spec["t_rst_single"])
    del xa_raw, la_raw, xr_raw, lr_raw
    cleanup_memory()

    oof_path = os.path.join(RESULTS_DIR, f"oof_{suite}.npz")
    aux_path = os.path.join(RESULTS_DIR, f"interpretability_{suite}.npz")
    oof_store = load_oof_dict(oof_path)
    oof_store["y_true"] = y
    oof_store["fold_id"] = folds
    oof_store["cell_id"] = cells
    oof_store["cycle_idx"] = cycs
    for mk, mv in extra_meta.items():
        oof_store[mk] = mv

    # Run all 11 models with automatic resume if already cached cleanly
    for m_name in ALL_MODELS:
        pred_key = f"pred::{m_name}"
        need_aux = (m_name == "SwitchSSM-SOH") and spec["save_aux"] and (not os.path.exists(aux_path))
        if (pred_key in oof_store) and (len(oof_store[pred_key]) == len(y)) and (not need_aux):
            m_res = compute_comprehensive_metrics(y, oof_store[pred_key], cells)
            print(
                f"  [Cached] {m_name:22s} | Cell MAE={m_res['cell_mae']:.3f}% | Cell RMSE={m_res['cell_rmse']:.3f}% "
                f"| Win MAE={m_res['win_mae']:.3f}% | R2={m_res['win_r2']:.4f}",
                flush=True,
            )
            continue

        t0 = time.time()
        if m_name == "SwitchSSM-SOH":
            ckpt_pref = os.path.join(CKPT_DIR, f"{suite}_switchssm")
            p_oof, s_oof, aux_oof = run_switchssm_5fold(
                xa_dual, la_dual, xr_dual, lr_dual, y, folds, cells,
                epochs=EPOCHS_MAIN,
                ckpt_prefix=ckpt_pref,
                collect_aux=spec["save_aux"],
            )
            oof_store[pred_key] = p_oof
            oof_store["std::SwitchSSM-SOH"] = s_oof
            if spec["save_aux"] and aux_oof is not None:
                # Save compact terminal summary features alongside aux tensors for E5 plotting
                i_off = xa_dual[:, -1, 2].astype(np.float32)
                v_off = xa_dual[:, -1, 1].astype(np.float32)
                dv_end = np.array([xr_dual[i, lr_dual[i] - 1, 1] - v_off[i] for i in range(len(y))], dtype=np.float32)
                np.savez_compressed(
                    aux_path,
                    y_true=y,
                    y_pred=p_oof,
                    y_std=s_oof,
                    cell_id=cells,
                    fold_id=folds,
                    cycle_idx=cycs,
                    i_off=i_off,
                    v_off=v_off,
                    dv_end=dv_end,
                    **extra_meta,
                    **aux_oof,
                )
        else:
            p_oof = run_baseline_5fold(
                m_name,
                xa_dual, la_dual, xr_dual, lr_dual,
                xa_full, la_full, xr_full, lr_full,
                y, folds, cells,
                epochs=EPOCHS_MAIN,
            )
            oof_store[pred_key] = p_oof

        np.savez_compressed(oof_path, **oof_store)
        dt_s = time.time() - t0
        m_res = compute_comprehensive_metrics(y, oof_store[pred_key], cells)
        print(
            f"  [Done {dt_s:5.1f}s] {m_name:22s} | Cell MAE={m_res['cell_mae']:.3f}% | Cell RMSE={m_res['cell_rmse']:.3f}% "
            f"| Win MAE={m_res['win_mae']:.3f}% | Win RMSE={m_res['win_rmse']:.3f}% | R2={m_res['win_r2']:.4f}",
            flush=True,
        )
        cleanup_memory()

    log_resource_status(f"after_{suite}")

    # Assemble metrics + paired cell-level statistical significance vs SwitchSSM-SOH
    p_ours = oof_store["pred::SwitchSSM-SOH"]
    suite_rows = []
    for m_name in ALL_MODELS:
        pm = oof_store[f"pred::{m_name}"]
        met = compute_comprehensive_metrics(y, pm, cells)
        if m_name == "SwitchSSM-SOH":
            sig = {
                "delta_cell_mae": 0.0,
                "ci95_mae_low": 0.0,
                "ci95_mae_high": 0.0,
                "delta_cell_rmse": 0.0,
                "ci95_rmse_low": 0.0,
                "ci95_rmse_high": 0.0,
                "wilcoxon_p_two_sided": 1.0,
                "cell_win_fraction": 0.0,
            }
        else:
            sig = paired_cell_significance(y, p_ours, pm, cells)

        budget_str = (
            f"{spec['t_act_dual']:.0f}s+{spec['t_rst_dual']:.0f}s"
            if ("Dual" in m_name or m_name == "SwitchSSM-SOH")
            else (f"{spec['t_act_single']:.0f}s Act" if "ActOnly" in m_name else f"{spec['t_rst_single']:.0f}s Rst")
        )
        row = {
            "suite": suite,
            "target": spec["target_key"],
            "model": m_name,
            "budget": budget_str,
            "n_cells": met["n_cells"],
            "n_windows": met["n_windows"],
            "cell_mae": round(met["cell_mae"], 4),
            "cell_rmse": round(met["cell_rmse"], 4),
            "cell_mape": round(met["cell_mape"], 4),
            "cell_mae_median": round(met["cell_mae_median"], 4),
            "cell_mae_iqr": round(met["cell_mae_iqr"], 4),
            "win_mae": round(met["win_mae"], 4),
            "win_rmse": round(met["win_rmse"], 4),
            "win_r2": round(met["win_r2"], 4),
            "delta_cell_mae_vs_ours": round(sig["delta_cell_mae"], 4),
            "ci95_mae_low": round(sig["ci95_mae_low"], 4),
            "ci95_mae_high": round(sig["ci95_mae_high"], 4),
            "wilcoxon_p": float(f"{sig['wilcoxon_p_two_sided']:.3e}"),
            "cell_win_frac": round(sig["cell_win_fraction"], 4),
        }
        suite_rows.append(row)

    # Save protocol / chemistry / temperature subgroup breakdowns for XJTU and Tongji
    if suite == "XJTU_Main" and "protocol" in extra_meta:
        prot_rows = []
        prots = extra_meta["protocol"]
        for pr in sorted(set(prots.tolist())):
            mp = prots == pr
            for m_name in ALL_MODELS:
                pm = oof_store[f"pred::{m_name}"][mp]
                met_p = compute_comprehensive_metrics(y[mp], pm, cells[mp])
                prot_rows.append({
                    "protocol": pr,
                    "model": m_name,
                    "n_cells": met_p["n_cells"],
                    "n_windows": met_p["n_windows"],
                    "cell_mae": round(met_p["cell_mae"], 4),
                    "cell_rmse": round(met_p["cell_rmse"], 4),
                    "win_mae": round(met_p["win_mae"], 4),
                })
        write_csv(os.path.join(TABLES_DIR, "table1_protocol_breakdown_xjtu.csv"), prot_rows)

    if suite == "Tongji_108_Main" and "chemistry" in extra_meta and "temperature" in extra_meta:
        sub_rows = []
        for grp_col, grp_vals in [("chemistry", extra_meta["chemistry"]), ("temperature", extra_meta["temperature"])]:
            for gv in sorted(set(grp_vals.tolist())):
                mg = grp_vals == gv
                for m_name in ALL_MODELS:
                    pm = oof_store[f"pred::{m_name}"][mg]
                    met_g = compute_comprehensive_metrics(y[mg], pm, cells[mg])
                    sub_rows.append({
                        "group_type": grp_col,
                        "group_value": gv,
                        "model": m_name,
                        "n_cells": met_g["n_cells"],
                        "n_windows": met_g["n_windows"],
                        "cell_mae": round(met_g["cell_mae"], 4),
                        "cell_rmse": round(met_g["cell_rmse"], 4),
                        "win_mae": round(met_g["win_mae"], 4),
                    })
        write_csv(os.path.join(TABLES_DIR, "table1_chemistry_temp_breakdown_tongji.csv"), sub_rows)

    del xa_dual, la_dual, xr_dual, lr_dual, xa_full, la_full, xr_full, lr_full, oof_store
    cleanup_memory()
    return suite_rows


def main() -> None:
    for d in (RESULTS_DIR, CKPT_DIR, TABLES_DIR, LOGS_DIR):
        os.makedirs(d, exist_ok=True)

    t_start = time.time()
    all_rows: List[Dict] = []
    for spec in SUITE_SPECS:
        rows = run_suite(spec)
        all_rows.extend(rows)
        # Incrementally flush main table after each suite completes
        write_csv(os.path.join(TABLES_DIR, "table1_main_benchmarks.csv"), all_rows)
        with open(os.path.join(LOGS_DIR, "stage2_benchmarks_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"elapsed_s": round(time.time() - t_start, 1), "rows": all_rows}, f, indent=2, ensure_ascii=False)

    print("=" * 100, flush=True)
    print(f"[STAGE 2 COMPLETE] Total elapsed = {time.time() - t_start:.1f}s -> {TABLES_DIR}", flush=True)
    log_resource_status("stage2_complete")


if __name__ == "__main__":
    main()
