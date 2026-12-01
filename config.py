"""Portable Configuration & Hardware Guardrails for SwitchSSM-SOH Open-Source Release.

Set the `BATTERYLIFE_RAW_DIR` environment variable to point to the folder containing
the official public archives (`XJTU.zip`, `SDU.zip`, `Tongji.zip`, `Life labels.zip`),
or place them under `./raw_data/` next to this repository.
"""
from __future__ import annotations

import gc
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import psutil
import torch

torch.set_num_threads(4)

# ==============================================================================
# PORTABLE READ-ONLY RAW DATASET PATHS (OVERRIDE VIA BATTERYLIFE_RAW_DIR)
# ==============================================================================
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = CODE_DIR
PROJECT_ROOT = os.path.dirname(CODE_DIR)

RAW_BATTERYLIFE_DIR = os.environ.get(
    "BATTERYLIFE_RAW_DIR",
    os.path.join(CODE_DIR, "raw_data"),
)
RAW_XJTU_ZIP = os.path.join(RAW_BATTERYLIFE_DIR, "XJTU.zip")
RAW_SDU_ZIP = os.path.join(RAW_BATTERYLIFE_DIR, "SDU.zip")
RAW_TONGJI_ZIP = os.path.join(RAW_BATTERYLIFE_DIR, "Tongji.zip")
RAW_LABELS_ZIP = os.path.join(RAW_BATTERYLIFE_DIR, "Life labels.zip")

# ==============================================================================
# OUTPUT DIRECTORIES (LOCAL TO THIS PACKAGE)
# ==============================================================================
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache_004")
RESULTS_DIR = os.path.join(DATA_DIR, "results_004")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
FIGURES_DIR = os.path.join(WORKSPACE_DIR, "figures")

XJTU_CACHE_PATH = os.path.join(CACHE_DIR, "xjtu_47cells.npz")
SDU_CACHE_PATH = os.path.join(CACHE_DIR, "sdu_70cells.npz")
TONGJI_DIS_CACHE_PATH = os.path.join(CACHE_DIR, "tongji_108cells_dis.npz")
TONGJI_CHG_CACHE_PATH = os.path.join(CACHE_DIR, "tongji_108cells_chg_ctrl.npz")
MANIFEST_PATH = os.path.join(CACHE_DIR, "extraction_manifest_004.json")

# ==============================================================================
# FIXED BENCHMARK HYPERPARAMETERS (IDENTICAL TO PAPER SECTION 3.1.3)
# ==============================================================================
SEED = 2026
N_FOLDS = 5
BATCH_SIZE = 128
D_MODEL = 64
K_POLES = 8
LR_MAX = 2.0e-3
WEIGHT_DECAY = 3.0e-4
EPOCHS_MAIN = 75
SWA_TAIL_EPOCHS = 14


def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def log_resource_status(tag: str = "") -> str:
    proc = psutil.Process(os.getpid())
    rss_gb = proc.memory_info().rss / (1024 ** 3)
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024 ** 3)
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        res_mb = torch.cuda.memory_reserved(0) / (1024 ** 2)
        peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        vram_str = f"VRAM alloc={alloc_mb:.0f}MB res={res_mb:.0f}MB peak={peak_mb:.0f}MB"
    else:
        vram_str = "CPU-only"
    msg = f"[RES {tag}] ProcRSS={rss_gb:.2f}GB | SysAvailRAM={avail_gb:.2f}GB | {vram_str}"
    print(msg, flush=True)
    return msg
