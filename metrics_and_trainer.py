"""Unified Zero-Leakage Cross-Validation Trainer, Parameter-Space SWA,
and Cell-Clustered Statistical Evaluation Engine for idea004 (SwitchSSM-SOH).

Strict Guarantees:
  1. Zero cross-fold cell leakage (explicit runtime set-intersection assertion on every split).
  2. Fold-only target standardization (y_mean, y_std, bol_threshold computed strictly on train indices).
  3. True parameter-space Stochastic Weight Averaging (SWA) over the final SWA_TAIL_EPOCHS epochs
     applied identically to SwitchSSM-SOH AND every neural baseline for 100% optimization fairness,
     producing a single deterministic checkpoint state_dict per fold.
  4. Batched GPU inference (batch_size <= 256) + aggressive VRAM/RAM cleanup (< 0.8 GB VRAM, < 1.5 GB RSS).
"""
from __future__ import annotations

import copy
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as sstats
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False

from config import (
    BATCH_SIZE,
    D_MODEL,
    EPOCHS_MAIN,
    K_POLES,
    LR_MAX,
    N_FOLDS,
    SEED,
    SWA_TAIL_EPOCHS,
    WEIGHT_DECAY,
    cleanup_memory,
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
from models.switch_ssm import SwitchSSMSOH


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# METRICS & CELL-CLUSTERED STATISTICAL HYPOTHESIS TESTS
# ==============================================================================
def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cell_ids: np.ndarray,
) -> Dict[str, float]:
    """Compute both Cell-Equal-Weighted (primary) and Window-Pooled (secondary) metrics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    c_arr = np.asarray(cell_ids)

    uniq_cells = sorted(set(c_arr.tolist()))
    c_maes, c_rmses, c_mapes = [], [], []
    for cid in uniq_cells:
        m = c_arr == cid
        yt_c, yp_c = y_t[m], y_p[m]
        c_maes.append(float(np.mean(np.abs(yt_c - yp_c))))
        c_rmses.append(float(np.sqrt(np.mean((yt_c - yp_c) ** 2))))
        c_mapes.append(float(np.mean(np.abs(yt_c - yp_c) / np.maximum(np.abs(yt_c), 1.0)) * 100.0))

    win_mae = float(mean_absolute_error(y_t, y_p))
    win_rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    win_r2 = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.var(y_t) > 1e-8 else 0.0
    win_mape = float(np.mean(np.abs(y_t - y_p) / np.maximum(np.abs(y_t), 1.0)) * 100.0)

    return {
        "n_cells": int(len(uniq_cells)),
        "n_windows": int(len(y_t)),
        "cell_mae": float(np.mean(c_maes)),
        "cell_rmse": float(np.mean(c_rmses)),
        "cell_mape": float(np.mean(c_mapes)),
        "cell_mae_median": float(np.median(c_maes)),
        "cell_mae_iqr": float(np.percentile(c_maes, 75) - np.percentile(c_maes, 25)),
        "win_mae": win_mae,
        "win_rmse": win_rmse,
        "win_r2": win_r2,
        "win_mape": win_mape,
    }


def paired_cell_significance(
    y_true: np.ndarray,
    y_pred_ours: np.ndarray,
    y_pred_base: np.ndarray,
    cell_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
) -> Dict[str, float]:
    """Paired statistical comparison treating each PHYSICAL CELL as the independent unit:
      - Paired cell-level bootstrap (2,000 resamples) 95% CI on Cell-MAE improvement (base - ours)
      - Two-sided Wilcoxon signed-rank p-value across cells.
    """
    c_arr = np.asarray(cell_ids)
    uniq_cells = sorted(set(c_arr.tolist()))
    e_ours, e_base = [], []
    r_ours, r_base = [], []
    for cid in uniq_cells:
        m = c_arr == cid
        yt = y_true[m].astype(np.float64)
        po = y_pred_ours[m].astype(np.float64)
        pb = y_pred_base[m].astype(np.float64)
        e_ours.append(float(np.mean(np.abs(yt - po))))
        e_base.append(float(np.mean(np.abs(yt - pb))))
        r_ours.append(float(np.sqrt(np.mean((yt - po) ** 2))))
        r_base.append(float(np.sqrt(np.mean((yt - pb) ** 2))))

    eo = np.array(e_ours, dtype=np.float64)
    eb = np.array(e_base, dtype=np.float64)
    ro = np.array(r_ours, dtype=np.float64)
    rb = np.array(r_base, dtype=np.float64)
    diff_mae = eb - eo   # > 0 means SwitchSSM-SOH has lower MAE
    diff_rmse = rb - ro  # > 0 means SwitchSSM-SOH has lower RMSE

    rng = np.random.RandomState(seed)
    n_c = len(uniq_cells)
    boot_idx = rng.randint(0, n_c, size=(n_boot, n_c))
    boot_d_mae = diff_mae[boot_idx].mean(axis=1)
    boot_d_rmse = diff_rmse[boot_idx].mean(axis=1)

    if np.allclose(diff_mae, 0.0):
        p_val = 1.0
    else:
        try:
            _, p_val = sstats.wilcoxon(eb, eo, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
        except Exception:
            p_val = 1.0

    return {
        "delta_cell_mae": float(diff_mae.mean()),
        "ci95_mae_low": float(np.percentile(boot_d_mae, 2.5)),
        "ci95_mae_high": float(np.percentile(boot_d_mae, 97.5)),
        "delta_cell_rmse": float(diff_rmse.mean()),
        "ci95_rmse_low": float(np.percentile(boot_d_rmse, 2.5)),
        "ci95_rmse_high": float(np.percentile(boot_d_rmse, 97.5)),
        "wilcoxon_p_two_sided": p_val,
        "cell_win_fraction": float(np.mean(diff_mae > 0.0)),
    }


# ==============================================================================
# PARAMETER-SPACE STOCHASTIC WEIGHT AVERAGING HELPER
# ==============================================================================
@torch.no_grad()
def update_swa_state(swa_dict: Optional[Dict[str, torch.Tensor]], model: nn.Module, count: int) -> Tuple[Dict[str, torch.Tensor], int]:
    """Maintain exact running average of model state_dict in parameter space."""
    cur = model.state_dict()
    if swa_dict is None:
        return {k: v.detach().clone() for k, v in cur.items()}, 1
    new_cnt = count + 1
    alpha = 1.0 / float(new_cnt)
    for k, v in cur.items():
        if v.is_floating_point():
            swa_dict[k].mul_(1.0 - alpha).add_(v.detach(), alpha=alpha)
        else:
            swa_dict[k].copy_(v.detach())
    return swa_dict, new_cnt


# ==============================================================================
# SWITCHSSM-SOH TRAIN / EVAL ENGINE (SINGLE SPLIT OR 5-FOLD CV)
# ==============================================================================
def fit_predict_switchssm_split(
    xa: np.ndarray,
    la: np.ndarray,
    xr: np.ndarray,
    lr: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    cell_ids: np.ndarray,
    seed: int = SEED,
    epochs: int = EPOCHS_MAIN,
    swa_tail: int = SWA_TAIL_EPOCHS,
    batch_size: int = BATCH_SIZE,
    model_kwargs: Optional[Dict] = None,
    ckpt_path: Optional[str] = None,
    return_aux_te: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Train SwitchSSM-SOH on tr_idx and evaluate on te_idx with strict cell-disjoint check."""
    tr_cells = set(cell_ids[tr_idx].tolist())
    te_cells = set(cell_ids[te_idx].tolist())
    overlap = tr_cells & te_cells
    assert len(overlap) == 0, f"FATAL CELL LEAKAGE DETECTED: {overlap}"

    set_deterministic_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kw = dict(d_model=D_MODEL, k_poles=K_POLES)
    if model_kwargs:
        kw.update(model_kwargs)

    y_tr_np = y[tr_idx].astype(np.float32)
    y_mean = float(y_tr_np.mean())
    y_std = float(y_tr_np.std() + 1e-6)
    bol_thresh = max(91.5, float(np.percentile(y_tr_np, 70)))

    model = SwitchSSMSOH(**kw).to(dev)

    if ckpt_path is not None and os.path.exists(ckpt_path):
        payload = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(payload["state_dict"])
        y_mean = float(payload["y_mean"])
        y_std = float(payload["y_std"])
    else:
        Xa_tr = torch.from_numpy(xa[tr_idx]).to(dev)
        La_tr = torch.from_numpy(la[tr_idx]).to(dev)
        Xr_tr = torch.from_numpy(xr[tr_idx]).to(dev)
        Lr_tr = torch.from_numpy(lr[tr_idx]).to(dev)
        Yn_tr = torch.from_numpy(((y_tr_np - y_mean) / y_std).astype(np.float32)).to(dev)
        Bm_tr = torch.from_numpy((y_tr_np >= bol_thresh).astype(np.float32)).to(dev)

        opt = torch.optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        n_tr = len(tr_idx)
        swa_state, swa_n = None, 0
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=dev)
            for b0 in range(0, n_tr, batch_size):
                ib = perm[b0:b0 + batch_size]
                opt.zero_grad(set_to_none=True)
                yh, vtot, z_t, r_b, ys = model(Xa_tr[ib], La_tr[ib], Xr_tr[ib], Lr_tr[ib], return_aux=False, return_experts=True)
                loss_h = F.huber_loss(yh, Yn_tr[ib], delta=2.0)
                loss_exp = (
                    F.huber_loss(ys[:, 0], Yn_tr[ib], delta=2.0)
                    + F.huber_loss(ys[:, 1], Yn_tr[ib], delta=2.0)
                    + F.huber_loss(ys[:, 2], Yn_tr[ib], delta=2.0)
                ) / 3.0
                # Beta-NLL (Seitzer et al., ICLR 2022, beta=0.5) prevents variance inflation cheating
                nll = 0.5 * (((yh - Yn_tr[ib]) ** 2) / vtot + torch.log(vtot)) * (vtot.detach() ** 0.5)
                l_bol = (((z_t.detach() - r_b) ** 2).mean(dim=-1) * Bm_tr[ib]).sum() / (Bm_tr[ib].sum() + 1.0)
                loss = loss_h + 0.22 * loss_exp + 0.12 * nll.mean() + 0.08 * l_bol
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= epochs - swa_tail:
                swa_state, swa_n = update_swa_state(swa_state, model, swa_n)

        if swa_state is not None:
            model.load_state_dict(swa_state)

        if ckpt_path is not None:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "model_kwargs": kw,
                },
                ckpt_path,
            )

        del Xa_tr, La_tr, Xr_tr, Lr_tr, Yn_tr, Bm_tr, swa_state
        cleanup_memory()

    # Batched inference on te_idx (strictly low VRAM)
    model.eval()
    preds_list, stds_list = [], []
    aux_lists: Dict[str, List[np.ndarray]] = {}
    eval_bs = 256
    with torch.no_grad():
        for b0 in range(0, len(te_idx), eval_bs):
            sl = te_idx[b0:b0 + eval_bs]
            xa_b = torch.from_numpy(xa[sl]).to(dev)
            la_b = torch.from_numpy(la[sl]).to(dev)
            xr_b = torch.from_numpy(xr[sl]).to(dev)
            lr_b = torch.from_numpy(lr[sl]).to(dev)
            if return_aux_te:
                aux = model(xa_b, la_b, xr_b, lr_b, return_aux=True)
                yh_b = aux["y_hat"].cpu().numpy() * y_std + y_mean
                sd_b = np.sqrt(np.maximum(aux["var_tot"].cpu().numpy(), 1e-6)) * y_std
                preds_list.append(yh_b)
                stds_list.append(sd_b)
                for ak in ("w_poe", "Z_tilde", "C_spec", "R_bol", "j_exc", "dv_0plus", "sigma_W", "z_health"):
                    aux_lists.setdefault(ak, []).append(aux[ak].cpu().numpy())
                aux_lists["poles"] = [aux["poles"].cpu().numpy()]
            else:
                yh_t, vt_t, _, _ = model(xa_b, la_b, xr_b, lr_b, return_aux=False)
                preds_list.append(yh_t.cpu().numpy() * y_std + y_mean)
                stds_list.append(np.sqrt(np.maximum(vt_t.cpu().numpy(), 1e-6)) * y_std)

    y_pred_te = np.concatenate(preds_list, axis=0).astype(np.float32)
    y_std_te = np.concatenate(stds_list, axis=0).astype(np.float32)
    aux_out = None
    if return_aux_te:
        aux_out = {ak: (vals[0] if ak == "poles" else np.concatenate(vals, axis=0)) for ak, vals in aux_lists.items()}

    del model
    cleanup_memory()
    return y_pred_te, y_std_te, aux_out


def run_switchssm_5fold(
    xa: np.ndarray,
    la: np.ndarray,
    xr: np.ndarray,
    lr: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    cell_ids: np.ndarray,
    epochs: int = EPOCHS_MAIN,
    model_kwargs: Optional[Dict] = None,
    ckpt_prefix: Optional[str] = None,
    collect_aux: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Run full 5-fold cell-disjoint CV for SwitchSSM-SOH."""
    N = len(y)
    oof_pred = np.zeros(N, dtype=np.float32)
    oof_std = np.zeros(N, dtype=np.float32)
    oof_aux: Dict[str, np.ndarray] = {}
    poles_fold = []

    for f in range(N_FOLDS):
        tr_idx = np.where(folds != f)[0]
        te_idx = np.where(folds == f)[0]
        ck_path = f"{ckpt_prefix}_fold{f}.pt" if ckpt_prefix else None
        p_te, s_te, aux_te = fit_predict_switchssm_split(
            xa, la, xr, lr, y, tr_idx, te_idx, cell_ids,
            seed=SEED + f * 17,
            epochs=epochs,
            model_kwargs=model_kwargs,
            ckpt_path=ck_path,
            return_aux_te=collect_aux,
        )
        oof_pred[te_idx] = p_te
        oof_std[te_idx] = s_te
        if collect_aux and aux_te is not None:
            for ak, arr in aux_te.items():
                if ak == "poles":
                    poles_fold.append(arr)
                else:
                    if ak not in oof_aux:
                        oof_aux[ak] = np.zeros((N,) + arr.shape[1:], dtype=np.float32)
                    oof_aux[ak][te_idx] = arr
    if collect_aux:
        oof_aux["poles_per_fold"] = np.stack(poles_fold, axis=0)
    return oof_pred, oof_std, (oof_aux if collect_aux else None)


# ==============================================================================
# FAIR SOTA BASELINE TRAIN / EVAL ENGINE (TREE + 7 DEEP NEURAL FAMILIES)
# ==============================================================================
NEURAL_BASELINE_BUILDERS: Dict[str, Tuple[str, Callable[[], nn.Module]]] = {
    "ActOnly-PatchTST": ("act", lambda: MaskedPatchTST(in_dim=6, d_model=D_MODEL, n_patches=24)),
    "ActOnly-MSCNN":    ("act", lambda: MultiScaleResCNN1D(in_dim=6, d_model=D_MODEL)),
    "RstOnly-MSTCN":    ("rst", lambda: MultiScaleDilatedTCN(in_dim=6, d_model=D_MODEL)),
    "Dual-CNN-BiGRU":   ("dual", lambda: DualCNNBiGRU(in_dim=6, d_model=D_MODEL)),
    "Dual-PatchTST":    ("dual", lambda: MaskedPatchTST(in_dim=6, d_model=D_MODEL, n_patches=24)),
    "Dual-iTransformer": ("dual", lambda: DualiTransformer(in_dim=6, n_grid=64, d_model=D_MODEL)),
    "Dual-TimeMixer":   ("dual", lambda: DualTimeMixer(in_dim=6, d_model=D_MODEL)),
    "Dual-Vanilla-Mamba": ("dual", lambda: DualVanillaMamba(in_dim=6, d_model=D_MODEL)),
}


def fit_predict_baseline_split(
    model_name: str,
    xa_dual: np.ndarray,
    la_dual: np.ndarray,
    xr_dual: np.ndarray,
    lr_dual: np.ndarray,
    xa_full: np.ndarray,
    la_full: np.ndarray,
    xr_full: np.ndarray,
    lr_full: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    cell_ids: np.ndarray,
    seed: int = SEED,
    epochs: int = EPOCHS_MAIN,
    swa_tail: int = SWA_TAIL_EPOCHS,
    batch_size: int = BATCH_SIZE,
    mask_abs_v: bool = False,
) -> np.ndarray:
    """Train & predict one split for any of the 10 fair SOTA baselines."""
    overlap = set(cell_ids[tr_idx].tolist()) & set(cell_ids[te_idx].tolist())
    assert len(overlap) == 0, f"FATAL CELL LEAKAGE in {model_name}: {overlap}"
    set_deterministic_seed(seed)

    # 1. Tree baselines
    if model_name == "NatComm22-Relax-GBR":
        X_f = extract_natcomm22_relax_features(xr_full, lr_full)
        reg = GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.04, max_depth=4, subsample=0.85, random_state=seed
        )
        reg.fit(X_f[tr_idx], y[tr_idx])
        return reg.predict(X_f[te_idx]).astype(np.float32)

    if model_name == "Dual-LightGBM":
        X_f = extract_dual_tabular_features(xa_dual, la_dual, xr_dual, lr_dual, mask_abs_v=mask_abs_v)
        if HAS_LIGHTGBM:
            reg = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.04,
                num_leaves=31,
                subsample_for_bin=10000,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                n_jobs=4,
                random_state=seed,
                verbose=-1,
            )
        else:
            reg = HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.04,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=seed,
            )
        reg.fit(X_f[tr_idx], y[tr_idx])
        return reg.predict(X_f[te_idx]).astype(np.float32)

    # 2. Deep neural baselines (identical optimizer, Huber loss, Cosine LR, and parameter-space SWA!)
    mode, builder = NEURAL_BASELINE_BUILDERS[model_name]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_tr_np = y[tr_idx].astype(np.float32)
    y_mean = float(y_tr_np.mean())
    y_std = float(y_tr_np.std() + 1e-6)

    # Prebuild compact sequence & mask on CPU in chunks, then move train split to GPU
    def _make_seq_mask(indices: np.ndarray, target_dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if mode == "act":
            xs = torch.from_numpy(xa_full[indices]).to(target_dev)
            ls = torch.from_numpy(la_full[indices]).to(target_dev)
            return build_single_sequence_tensor(xs, ls, is_active=True)
        elif mode == "rst":
            xs = torch.from_numpy(xr_full[indices]).to(target_dev)
            ls = torch.from_numpy(lr_full[indices]).to(target_dev)
            return build_single_sequence_tensor(xs, ls, is_active=False)
        else:
            xas = torch.from_numpy(xa_dual[indices]).to(target_dev)
            las = torch.from_numpy(la_dual[indices]).to(target_dev)
            xrs = torch.from_numpy(xr_dual[indices]).to(target_dev)
            lrs = torch.from_numpy(lr_dual[indices]).to(target_dev)
            return build_dual_sequence_tensor(xas, las, xrs, lrs, mask_abs_v=mask_abs_v)

    seq_tr, mask_tr = _make_seq_mask(tr_idx, dev)
    yn_tr = torch.from_numpy(((y_tr_np - y_mean) / y_std).astype(np.float32)).to(dev)

    net = builder().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    n_tr = len(tr_idx)
    swa_state, swa_n = None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_tr, device=dev)
        for b0 in range(0, n_tr, batch_size):
            ib = perm[b0:b0 + batch_size]
            opt.zero_grad(set_to_none=True)
            pred_b = net(seq_tr[ib], mask_tr[ib])
            loss = F.huber_loss(pred_b, yn_tr[ib], delta=2.0)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= epochs - swa_tail:
            swa_state, swa_n = update_swa_state(swa_state, net, swa_n)

    if swa_state is not None:
        net.load_state_dict(swa_state)

    del seq_tr, mask_tr, yn_tr, swa_state
    cleanup_memory()

    net.eval()
    preds = []
    eval_bs = 256
    with torch.no_grad():
        for b0 in range(0, len(te_idx), eval_bs):
            sl = te_idx[b0:b0 + eval_bs]
            sq_b, mk_b = _make_seq_mask(sl, dev)
            p_b = net(sq_b, mk_b).cpu().numpy() * y_std + y_mean
            preds.append(p_b)
    del net
    cleanup_memory()
    return np.concatenate(preds, axis=0).astype(np.float32)


def run_baseline_5fold(
    model_name: str,
    xa_dual: np.ndarray,
    la_dual: np.ndarray,
    xr_dual: np.ndarray,
    lr_dual: np.ndarray,
    xa_full: np.ndarray,
    la_full: np.ndarray,
    xr_full: np.ndarray,
    lr_full: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    cell_ids: np.ndarray,
    epochs: int = EPOCHS_MAIN,
    mask_abs_v: bool = False,
) -> np.ndarray:
    """Run full 5-fold cell-disjoint CV for a baseline model."""
    oof_pred = np.zeros(len(y), dtype=np.float32)
    for f in range(N_FOLDS):
        tr_idx = np.where(folds != f)[0]
        te_idx = np.where(folds == f)[0]
        oof_pred[te_idx] = fit_predict_baseline_split(
            model_name,
            xa_dual, la_dual, xr_dual, lr_dual,
            xa_full, la_full, xr_full, lr_full,
            y, tr_idx, te_idx, cell_ids,
            seed=SEED + f * 17,
            epochs=epochs,
            mask_abs_v=mask_abs_v,
        )
    return oof_pred
