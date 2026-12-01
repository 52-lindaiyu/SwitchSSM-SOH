"""Streaming Low-RAM Read-Only Data Ingestion for SwitchSSM-SOH.

Processes ONE cell .pkl at a time and immediately frees memory (ProcRSS < 1.2 GB).
Raw archives in BATTERYLIFE_RAW_DIR are opened strictly in read-only mode ('r').
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import time
import zipfile
from typing import Dict, List, Tuple

import numpy as np

from config import (
    CACHE_DIR,
    MANIFEST_PATH,
    N_FOLDS,
    RAW_LABELS_ZIP,
    RAW_SDU_ZIP,
    RAW_TONGJI_ZIP,
    RAW_XJTU_ZIP,
    SDU_CACHE_PATH,
    SEED,
    TONGJI_CHG_CACHE_PATH,
    TONGJI_DIS_CACHE_PATH,
    XJTU_CACHE_PATH,
    log_resource_status,
)


def make_stratified_cell_folds(cell_ids: List[str], strata: List[str], eol_soh: Dict[str, float], n_folds: int = N_FOLDS) -> Dict[str, int]:
    """Assign each unique cell_id deterministically to one of n_folds folds,
    stratified first by protocol/chemistry group and sorted by EOL SOH within each group.
    """
    by_stratum: Dict[str, List[str]] = {}
    for cid, st in zip(cell_ids, strata):
        by_stratum.setdefault(st, []).append(cid)

    rng = np.random.RandomState(SEED)
    fold_map: Dict[str, int] = {}
    offset = 0
    for st in sorted(by_stratum.keys()):
        c_list = sorted(by_stratum[st], key=lambda c: (round(eol_soh[c], 3), c))
        # Assign in snake/round-robin order with deterministic permutation per block of n_folds
        for b0 in range(0, len(c_list), n_folds):
            blk = c_list[b0:b0 + n_folds]
            perm = rng.permutation(n_folds)
            for j, cid in enumerate(blk):
                fold_map[cid] = int(perm[(j + offset) % n_folds])
        offset = (offset + 1) % n_folds
    return fold_map


def load_official_labels() -> Tuple[set, set, set]:
    with zipfile.ZipFile(RAW_LABELS_ZIP, "r") as z:
        xjtu_lbl = json.loads(z.read("Life labels/XJTU_labels.json").decode("utf-8"))
        sdu_lbl = json.loads(z.read("Life labels/SDU_labels.json").decode("utf-8"))
        tongji_lbl = json.loads(z.read("Life labels/Tongji_labels.json").decode("utf-8"))
    xjtu_set = set(xjtu_lbl.keys())
    sdu_set = set(sdu_lbl.keys())
    tongji_norm_set = {k.replace("#", "-") for k in tongji_lbl.keys()}
    return xjtu_set, sdu_set, tongji_norm_set


def ingest_xjtu(xjtu_official: set) -> Dict:
    """Extract 47 certified XJTU cells (excluding Sim_satellite which has 0 Dis->Rst).
    Stores right-aligned Active [-480s, 0s] (max 480 pts) and left-aligned Rest [0+, +300s] (max 300 pts).
    """
    t0 = time.time()
    LA_MAX, LR_MAX = 480, 300

    act_buf, len_a_buf = [], []
    rst_buf, len_r_buf = [], []
    soh_lin_buf, soh_caus_buf, adj_chk_buf = [], [], []
    cyc_buf, cell_buf, batch_buf = [], [], []
    cell_strata, cell_eol = {}, {}

    with zipfile.ZipFile(RAW_XJTU_ZIP, "r") as z:
        names = sorted([n for n in z.namelist() if n.endswith(".pkl")])
        for nm in names:
            bn = os.path.basename(nm)
            if bn not in xjtu_official:
                continue
            batch = "_".join(bn.split("_")[:-1])
            if batch == "XJTU_Sim_satellite":
                continue

            d = pickle.loads(z.read(nm))
            cd = d["cycle_data"]
            nom = float(d.get("nominal_capacity_in_Ah", 2.0))

            # Identify exact 1C (-2.0A) -> 2.5V reference capacity cycles
            ref_cycs, ref_caps = [], []
            for idx, c in enumerate(cd):
                I = np.asarray(c["current_in_A"], dtype=np.float64)
                V = np.asarray(c["voltage_in_V"], dtype=np.float64)
                qd = float(np.nanmax(c["discharge_capacity_in_Ah"]))
                dis = I < -0.05
                if dis.any():
                    i_med = float(np.median(I[dis]))
                    i_std = float(np.std(I[dis]))
                    vmin = float(np.nanmin(V[dis]))
                    if abs(i_med - (-2.0)) < 0.25 and i_std < 0.15 and vmin < 2.60 and 1.1 <= qd <= 2.2:
                        ref_cycs.append(idx)
                        ref_caps.append(qd)

            if len(ref_cycs) < 3:
                del d, cd
                gc.collect()
                continue

            rc_arr = np.array(ref_cycs, dtype=np.float64)
            rs_arr = (np.array(ref_caps, dtype=np.float64) / nom) * 100.0
            ref_set = set(ref_cycs)
            cell_strata[bn] = batch
            cell_eol[bn] = float(rs_arr[-1])

            # Fixed cycle stride = 3 (ZERO equal-count row-spacing leakage!)
            for idx in range(0, len(cd), 3):
                if batch in ("XJTU_R2.5", "XJTU_R3", "XJTU_RW") and idx in ref_set:
                    continue
                if idx < rc_arr[0] or idx > rc_arr[-1]:
                    continue

                soh_lin = float(np.interp(float(idx), rc_arr, rs_arr))
                prev_pos = int(np.searchsorted(rc_arr, idx, side="right") - 1)
                soh_caus = float(rs_arr[max(0, prev_pos)])
                min_dist = int(np.min(np.abs(rc_arr - idx)))
                is_adj = bool(min_dist <= 1)

                c = cd[idx]
                t = np.asarray(c["time_in_s"], dtype=np.float64)
                I = np.asarray(c["current_in_A"], dtype=np.float64)
                V = np.asarray(c["voltage_in_V"], dtype=np.float64)
                # Remove non-strictly-increasing timestamps
                keep = np.ones(len(t), dtype=bool)
                keep[1:] = np.diff(t) > 1e-4
                t, I, V = t[keep], I[keep], V[keep]

                state = np.where(I > 0.02, 1, np.where(I < -0.02, -1, 0))
                changes = np.where(np.diff(state) != 0)[0] + 1
                segs = np.split(np.arange(len(I)), changes)

                for k in range(len(segs) - 1):
                    sa, sr = segs[k], segs[k + 1]
                    if state[sa[0]] == -1 and state[sr[0]] == 0 and len(sa) >= 240 and len(sr) >= 240:
                        ta = t[sa] - t[sa[-1]]
                        tr = t[sr] - t[sa[-1]]
                        if ta[0] > -280.0 or tr[-1] < 275.0:
                            continue

                        # Active up to [-479, 0] right-aligned at tau=0
                        t_start_a = max(-float(LA_MAX - 1), float(ta[0]))
                        n_a = int(round(0.0 - t_start_a)) + 1
                        n_a = min(max(n_a, 240), LA_MAX)
                        grid_a = np.linspace(-float(n_a - 1), 0.0, n_a, dtype=np.float32)
                        va = np.interp(grid_a, ta, V[sa]).astype(np.float32)
                        ia = np.interp(grid_a, ta, I[sa]).astype(np.float32)

                        arr_a = np.zeros((LA_MAX, 3), dtype=np.float32)
                        arr_a[LA_MAX - n_a:, 0] = grid_a
                        arr_a[LA_MAX - n_a:, 1] = va
                        arr_a[LA_MAX - n_a:, 2] = ia
                        # Pad prefix with first valid sample if n_a < LA_MAX
                        if n_a < LA_MAX:
                            arr_a[:LA_MAX - n_a] = arr_a[LA_MAX - n_a]

                        # Rest [max(1.0, tr[0]), +300s] left-aligned
                        t_end_r = min(float(LR_MAX), float(tr[-1]))
                        t0_r = max(1.0, float(tr[0]))
                        n_r = min(LR_MAX, max(240, int(round(t_end_r - t0_r)) + 1))
                        grid_r = np.linspace(t0_r, t_end_r, n_r, dtype=np.float32)
                        vr = np.interp(grid_r, tr, V[sr]).astype(np.float32)

                        arr_r = np.zeros((LR_MAX, 2), dtype=np.float32)
                        arr_r[:n_r, 0] = grid_r
                        arr_r[:n_r, 1] = vr
                        if n_r < LR_MAX:
                            arr_r[n_r:] = arr_r[n_r - 1]

                        act_buf.append(arr_a)
                        len_a_buf.append(n_a)
                        rst_buf.append(arr_r)
                        len_r_buf.append(n_r)
                        soh_lin_buf.append(soh_lin)
                        soh_caus_buf.append(soh_caus)
                        adj_chk_buf.append(is_adj)
                        cyc_buf.append(idx)
                        cell_buf.append(bn)
                        batch_buf.append(batch)
                        break

            del d, cd
            gc.collect()

    uniq_cells = sorted(cell_strata.keys())
    fold_map = make_stratified_cell_folds(uniq_cells, [cell_strata[c] for c in uniq_cells], cell_eol)
    folds_arr = np.array([fold_map[c] for c in cell_buf], dtype=np.int32)

    np.savez_compressed(
        XJTU_CACHE_PATH,
        X_act=np.array(act_buf, dtype=np.float32),
        len_act=np.array(len_a_buf, dtype=np.int32),
        X_rst=np.array(rst_buf, dtype=np.float32),
        len_rst=np.array(len_r_buf, dtype=np.int32),
        soh_linear=np.array(soh_lin_buf, dtype=np.float32),
        soh_causal=np.array(soh_caus_buf, dtype=np.float32),
        is_adj_checkup=np.array(adj_chk_buf, dtype=bool),
        cycle_idx=np.array(cyc_buf, dtype=np.int32),
        cell_id=np.array(cell_buf),
        protocol=np.array(batch_buf),
        fold_id=folds_arr,
    )
    sz_mb = os.path.getsize(XJTU_CACHE_PATH) / (1024 ** 2)
    info = {
        "dataset": "XJTU",
        "n_cells": len(uniq_cells),
        "n_windows": len(soh_lin_buf),
        "size_mb": round(sz_mb, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[Ingest XJTU] {info}", flush=True)
    log_resource_status("after_xjtu")
    del act_buf, rst_buf
    gc.collect()
    return info


def ingest_sdu(sdu_official: set) -> Dict:
    """Extract 70 officially labeled SDU cells (strictly c >= 3, excluding BOL anchor cycles 0,1,2).
    Native dt = 10.0s; stores Active [-600s, 0s] (max 60 pts) & Rest [0+, +600s] (max 60 pts).
    """
    t0 = time.time()
    LA_MAX, LR_MAX = 60, 60

    act_buf, len_a_buf = [], []
    rst_buf, len_r_buf = [], []
    soh_ret_buf, soh_nom_buf, homo_1c_buf, is_3c_buf = [], [], [], []
    cyc_buf, cell_buf, prot_buf = [], [], []
    cell_strata, cell_eol = {}, {}

    with zipfile.ZipFile(RAW_SDU_ZIP, "r") as z:
        names = sorted([n for n in z.namelist() if n.endswith(".pkl")])
        for nm in names:
            bn = os.path.basename(nm)
            if bn not in sdu_official:
                continue

            d = pickle.loads(z.read(nm))
            cd = d["cycle_data"]
            nom = float(d.get("nominal_capacity_in_Ah", 2.4))
            if len(cd) < 10:
                del d, cd
                gc.collect()
                continue

            qds_init = [float(np.nanmax(c["discharge_capacity_in_Ah"])) for c in cd[:3]]
            q_bol = float(np.median(qds_init))
            if q_bol < 1.5:
                del d, cd
                gc.collect()
                continue

            # Empirical waveform protocol cluster from cycle 5
            c5 = cd[min(5, len(cd) - 1)]
            I5 = np.asarray(c5["current_in_A"], dtype=np.float64)
            V5 = np.asarray(c5["voltage_in_V"], dtype=np.float64)
            i_chg95 = round(float(np.percentile(I5[I5 > 0.05], 95)), 1) if (I5 > 0.05).any() else 0.0
            i_dis_med = round(float(np.median(I5[I5 < -0.05])), 1) if (I5 < -0.05).any() else 0.0
            vmax = round(float(np.nanmax(V5)), 1)
            vmin = round(float(np.nanmin(V5)), 1)
            prot_str = f"Chg{i_chg95}A_Dis{abs(i_dis_med)}A_V{vmin}-{vmax}"
            is_homo_1c = bool(abs(i_dis_med - (-2.4)) < 0.25 and abs(vmax - 4.2) < 0.06 and abs(vmin - 3.0) < 0.15)
            is_3c = bool(abs(i_dis_med - (-7.2)) < 0.4)

            cell_ret_last = None
            # Strictly start at idx = 3 (exclude BOL calibration cycles 0, 1, 2!) with fixed stride 4
            for idx in range(3, len(cd), 4):
                c = cd[idx]
                qd = float(np.nanmax(c["discharge_capacity_in_Ah"]))
                if qd < 0.8 or qd > 3.0:
                    continue
                soh_ret = (qd / q_bol) * 100.0
                soh_nom = (qd / nom) * 100.0
                if soh_ret > 106.0 or soh_ret < 50.0:
                    continue

                t = np.asarray(c["time_in_s"], dtype=np.float64)
                I = np.asarray(c["current_in_A"], dtype=np.float64)
                V = np.asarray(c["voltage_in_V"], dtype=np.float64)
                keep = np.ones(len(t), dtype=bool)
                keep[1:] = np.diff(t) > 1e-4
                t, I, V = t[keep], I[keep], V[keep]

                state = np.where(I > 0.05, 1, np.where(I < -0.05, -1, 0))
                changes = np.where(np.diff(state) != 0)[0] + 1
                segs = np.split(np.arange(len(I)), changes)

                for k in range(len(segs) - 1):
                    sa, sr = segs[k], segs[k + 1]
                    if state[sa[0]] == -1 and state[sr[0]] == 0 and len(sa) >= 35 and len(sr) >= 55:
                        ta = t[sa] - t[sa[-1]]
                        tr = t[sr] - t[sa[-1]]
                        if ta[0] > -350.0 or tr[-1] < 550.0:
                            continue

                        ma = ta >= -600.0
                        mr = tr <= 605.0
                        ta_w, va_w, ia_w = ta[ma][-LA_MAX:], V[sa][ma][-LA_MAX:], I[sa][ma][-LA_MAX:]
                        tr_w, vr_w = tr[mr][:LR_MAX], V[sr][mr][:LR_MAX]
                        n_a, n_r = len(ta_w), len(tr_w)
                        if n_a < 30 or n_r < 30:
                            continue

                        arr_a = np.zeros((LA_MAX, 3), dtype=np.float32)
                        arr_a[LA_MAX - n_a:, 0] = ta_w.astype(np.float32)
                        arr_a[LA_MAX - n_a:, 1] = va_w.astype(np.float32)
                        arr_a[LA_MAX - n_a:, 2] = ia_w.astype(np.float32)
                        if n_a < LA_MAX:
                            arr_a[:LA_MAX - n_a] = arr_a[LA_MAX - n_a]

                        arr_r = np.zeros((LR_MAX, 2), dtype=np.float32)
                        arr_r[:n_r, 0] = tr_w.astype(np.float32)
                        arr_r[:n_r, 1] = vr_w.astype(np.float32)
                        if n_r < LR_MAX:
                            arr_r[n_r:] = arr_r[n_r - 1]

                        act_buf.append(arr_a)
                        len_a_buf.append(n_a)
                        rst_buf.append(arr_r)
                        len_r_buf.append(n_r)
                        soh_ret_buf.append(soh_ret)
                        soh_nom_buf.append(soh_nom)
                        homo_1c_buf.append(is_homo_1c)
                        is_3c_buf.append(is_3c)
                        cyc_buf.append(idx)
                        cell_buf.append(bn)
                        prot_buf.append(prot_str)
                        cell_ret_last = soh_ret
                        break

            if cell_ret_last is not None:
                cell_strata[bn] = f"Dis{abs(i_dis_med)}A_V{vmin}-{vmax}"
                cell_eol[bn] = float(cell_ret_last)

            del d, cd
            gc.collect()

    uniq_cells = sorted(cell_strata.keys())
    fold_map = make_stratified_cell_folds(uniq_cells, [cell_strata[c] for c in uniq_cells], cell_eol)
    folds_arr = np.array([fold_map[c] for c in cell_buf], dtype=np.int32)

    np.savez_compressed(
        SDU_CACHE_PATH,
        X_act=np.array(act_buf, dtype=np.float32),
        len_act=np.array(len_a_buf, dtype=np.int32),
        X_rst=np.array(rst_buf, dtype=np.float32),
        len_rst=np.array(len_r_buf, dtype=np.int32),
        soh_ret=np.array(soh_ret_buf, dtype=np.float32),
        soh_nom=np.array(soh_nom_buf, dtype=np.float32),
        is_homo_1c=np.array(homo_1c_buf, dtype=bool),
        is_3c_lpo=np.array(is_3c_buf, dtype=bool),
        cycle_idx=np.array(cyc_buf, dtype=np.int32),
        cell_id=np.array(cell_buf),
        protocol=np.array(prot_buf),
        fold_id=folds_arr,
    )
    sz_mb = os.path.getsize(SDU_CACHE_PATH) / (1024 ** 2)
    info = {
        "dataset": "SDU",
        "n_cells": len(uniq_cells),
        "n_homo_1c_cells": int(len(set(np.array(cell_buf)[np.array(homo_1c_buf, dtype=bool)]))),
        "n_3c_lpo_cells": int(len(set(np.array(cell_buf)[np.array(is_3c_buf, dtype=bool)]))),
        "n_windows": len(soh_ret_buf),
        "size_mb": round(sz_mb, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[Ingest SDU] {info}", flush=True)
    log_resource_status("after_sdu")
    del act_buf, rst_buf
    gc.collect()
    return info


def ingest_tongji(tongji_norm_official: set) -> Dict:
    """Extract 108 officially labeled Tongji cells across NCA, NCM, NCA+NCM & 25/35/45C.
    Preserves native ultra-sparse BMS sleep timestamps (dt_rst = 30s..120s) without interpolation!
    Stores up to [-900s, 0s] Active (LA_MAX=96) and [0+, +960s] Rest (LR_MAX=48).
    Also extracts Chg->Rst negative control cache.
    """
    t0 = time.time()
    LA_MAX, LR_MAX = 96, 48

    dis_act, dis_la, dis_rst, dis_lr = [], [], [], []
    dis_soh, dis_cyc, dis_cell, dis_chem, dis_temp = [], [], [], [], []

    chg_act, chg_la, chg_rst, chg_lr = [], [], [], []
    chg_soh, chg_cyc, chg_cell, chg_chem, chg_temp = [], [], [], [], []

    cell_strata, cell_eol = {}, {}

    with zipfile.ZipFile(RAW_TONGJI_ZIP, "r") as z:
        names = sorted([n for n in z.namelist() if n.endswith(".pkl")])
        for nm in names:
            bn = os.path.basename(nm)
            bn_norm = bn.replace("--", "-")
            if (bn not in tongji_norm_official) and (bn_norm not in tongji_norm_official):
                continue

            chem = bn.split("_")[0]  # Tongji1 (NCA), Tongji2 (NCM), Tongji3 (Blend)
            temp = "25C" if "CY25" in bn else ("35C" if "CY35" in bn else "45C")
            d = pickle.loads(z.read(nm))
            cd = d["cycle_data"]
            nom = float(d.get("nominal_capacity_in_Ah", 3.5))
            if len(cd) < 10:
                del d, cd
                gc.collect()
                continue

            last_soh = None
            # Fixed cycle stride = 5
            for idx in range(0, len(cd), 5):
                c = cd[idx]
                qd = float(np.nanmax(c["discharge_capacity_in_Ah"]))
                if qd < 1.2 or qd > 4.0:
                    continue
                soh = (qd / nom) * 100.0
                if soh < 55.0 or soh > 105.0:
                    continue

                t = np.asarray(c["time_in_s"], dtype=np.float64)
                I = np.asarray(c["current_in_A"], dtype=np.float64)
                V = np.asarray(c["voltage_in_V"], dtype=np.float64)
                keep = np.ones(len(t), dtype=bool)
                keep[1:] = np.diff(t) > 1e-4
                t, I, V = t[keep], I[keep], V[keep]

                state = np.where(I > 0.05, 1, np.where(I < -0.05, -1, 0))
                changes = np.where(np.diff(state) != 0)[0] + 1
                segs = np.split(np.arange(len(I)), changes)

                got_dis, got_chg = False, False
                for k in range(len(segs) - 1):
                    sa, sr = segs[k], segs[k + 1]
                    if state[sr[0]] != 0 or len(sa) < 12 or len(sr) < 5:
                        continue
                    ta = t[sa] - t[sa[-1]]
                    tr = t[sr] - t[sa[-1]]
                    if ta[0] > -350.0 or tr[-1] < 500.0:
                        continue

                    ma = ta >= -905.0
                    mr = tr <= 965.0
                    ta_w, va_w, ia_w = ta[ma], V[sa][ma], I[sa][ma]
                    tr_w, vr_w = tr[mr], V[sr][mr]
                    # If an anomalous file has ultra-dense 2s points > MAX, subsample cleanly preserving endpoints
                    if len(ta_w) > LA_MAX:
                        sel = np.unique(np.linspace(0, len(ta_w) - 1, LA_MAX, dtype=int))
                        ta_w, va_w, ia_w = ta_w[sel], va_w[sel], ia_w[sel]
                    if len(tr_w) > LR_MAX:
                        sel = np.unique(np.linspace(0, len(tr_w) - 1, LR_MAX, dtype=int))
                        tr_w, vr_w = tr_w[sel], vr_w[sel]

                    n_a, n_r = len(ta_w), len(tr_w)
                    if n_a < 8 or n_r < 3:
                        continue

                    arr_a = np.zeros((LA_MAX, 3), dtype=np.float32)
                    arr_a[LA_MAX - n_a:, 0] = ta_w.astype(np.float32)
                    arr_a[LA_MAX - n_a:, 1] = va_w.astype(np.float32)
                    arr_a[LA_MAX - n_a:, 2] = ia_w.astype(np.float32)
                    if n_a < LA_MAX:
                        arr_a[:LA_MAX - n_a] = arr_a[LA_MAX - n_a]

                    arr_r = np.zeros((LR_MAX, 2), dtype=np.float32)
                    arr_r[:n_r, 0] = tr_w.astype(np.float32)
                    arr_r[:n_r, 1] = vr_w.astype(np.float32)
                    if n_r < LR_MAX:
                        arr_r[n_r:] = arr_r[n_r - 1]

                    if state[sa[0]] == -1 and not got_dis:
                        dis_act.append(arr_a)
                        dis_la.append(n_a)
                        dis_rst.append(arr_r)
                        dis_lr.append(n_r)
                        dis_soh.append(soh)
                        dis_cyc.append(idx)
                        dis_cell.append(bn)
                        dis_chem.append(chem)
                        dis_temp.append(temp)
                        last_soh = soh
                        got_dis = True
                    elif state[sa[0]] == 1 and not got_chg:
                        chg_act.append(arr_a)
                        chg_la.append(n_a)
                        chg_rst.append(arr_r)
                        chg_lr.append(n_r)
                        chg_soh.append(soh)
                        chg_cyc.append(idx)
                        chg_cell.append(bn)
                        chg_chem.append(chem)
                        chg_temp.append(temp)
                        got_chg = True

            if last_soh is not None:
                cell_strata[bn] = f"{chem}_{temp}"
                cell_eol[bn] = float(last_soh)

            del d, cd
            gc.collect()

    uniq_cells = sorted(cell_strata.keys())
    fold_map = make_stratified_cell_folds(uniq_cells, [cell_strata[c] for c in uniq_cells], cell_eol)

    np.savez_compressed(
        TONGJI_DIS_CACHE_PATH,
        X_act=np.array(dis_act, dtype=np.float32),
        len_act=np.array(dis_la, dtype=np.int32),
        X_rst=np.array(dis_rst, dtype=np.float32),
        len_rst=np.array(dis_lr, dtype=np.int32),
        soh_ref=np.array(dis_soh, dtype=np.float32),
        cycle_idx=np.array(dis_cyc, dtype=np.int32),
        cell_id=np.array(dis_cell),
        chemistry=np.array(dis_chem),
        temperature=np.array(dis_temp),
        fold_id=np.array([fold_map[c] for c in dis_cell], dtype=np.int32),
    )
    chg_keep = [i for i, c in enumerate(chg_cell) if c in fold_map]
    np.savez_compressed(
        TONGJI_CHG_CACHE_PATH,
        X_act=np.array([chg_act[i] for i in chg_keep], dtype=np.float32),
        len_act=np.array([chg_la[i] for i in chg_keep], dtype=np.int32),
        X_rst=np.array([chg_rst[i] for i in chg_keep], dtype=np.float32),
        len_rst=np.array([chg_lr[i] for i in chg_keep], dtype=np.int32),
        soh_ref=np.array([chg_soh[i] for i in chg_keep], dtype=np.float32),
        cycle_idx=np.array([chg_cyc[i] for i in chg_keep], dtype=np.int32),
        cell_id=np.array([chg_cell[i] for i in chg_keep]),
        chemistry=np.array([chg_chem[i] for i in chg_keep]),
        temperature=np.array([chg_temp[i] for i in chg_keep]),
        fold_id=np.array([fold_map[chg_cell[i]] for i in chg_keep], dtype=np.int32),
    )

    sz_dis = os.path.getsize(TONGJI_DIS_CACHE_PATH) / (1024 ** 2)
    sz_chg = os.path.getsize(TONGJI_CHG_CACHE_PATH) / (1024 ** 2)
    info = {
        "dataset": "Tongji",
        "n_cells": len(uniq_cells),
        "n_dis_windows": len(dis_soh),
        "n_chg_ctrl_windows": len(chg_keep),
        "size_dis_mb": round(sz_dis, 2),
        "size_chg_mb": round(sz_chg, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[Ingest Tongji] {info}", flush=True)
    log_resource_status("after_tongji")
    del dis_act, dis_rst, chg_act, chg_rst
    gc.collect()
    return info


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    log_resource_status("start_ingest")
    xjtu_set, sdu_set, tongji_set = load_official_labels()
    print(f"Loaded official label registries: XJTU={len(xjtu_set)}, SDU={len(sdu_set)}, Tongji={len(tongji_set)}", flush=True)

    m_xjtu = ingest_xjtu(xjtu_set)
    m_sdu = ingest_sdu(sdu_set)
    m_tongji = ingest_tongji(tongji_set)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "total_certified_cells": m_xjtu["n_cells"] + m_sdu["n_cells"] + m_tongji["n_cells"],
        "xjtu": {**m_xjtu, "sha256": sha256_file(XJTU_CACHE_PATH)},
        "sdu": {**m_sdu, "sha256": sha256_file(SDU_CACHE_PATH)},
        "tongji": {
            **m_tongji,
            "sha256_dis": sha256_file(TONGJI_DIS_CACHE_PATH),
            "sha256_chg": sha256_file(TONGJI_CHG_CACHE_PATH),
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved extraction manifest -> {MANIFEST_PATH}", flush=True)
    log_resource_status("done_ingest")


if __name__ == "__main__":
    main()
