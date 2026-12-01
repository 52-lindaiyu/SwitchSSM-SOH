<h1 align="center">SwitchSSM-SOH</h1>

<p align="center"><strong>Hybrid Switched State-Space Modeling Across Load-Cutoff Boundaries for Short-Window, Sensor-Lean Battery State-of-Health Estimation</strong></p>

<p align="center">Estimate capacity SOH by pairing the load just before current cutoff with the voltage recovery that follows it.</p>

<p align="center"><a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#quickstart">Quickstart</a> · <a href="#data">Data</a> · <a href="#reproduction">Reproduction</a> · <a href="LICENSE">MIT license</a></p>

[![SwitchSSM-SOH architecture: pre-cutoff current memory, boundary handoff, post-cutoff voltage recovery and uncertainty-aware SOH fusion](assets/framework.png)](assets/framework.png)

## Method

A voltage rebound depends on the load that preceded the cutoff. SwitchSSM-SOH uses eight shared timescales to pair pre-cutoff current excitation with post-cutoff voltage relaxation. A forward pass takes timestamped voltage and current during discharge, then timestamped voltage during rest. The complete observation budget in the primary benchmarks is 5–15 minutes.

1. **Encode discharge.** A switched state-space encoder tracks elapsed time and charge throughput before cutoff. A parallel branch integrates current history at eight poles.
2. **Cross the boundary.** A proxy for the cutoff voltage jump and an estimate of early recovery condition the state handed to the relaxation encoder.
3. **Match timescales.** A multi-knot Laplace–Carson projection summarizes voltage recovery at each pole and normalizes it using the corresponding load excitation.
4. **Estimate SOH and uncertainty.** Three branches use discharge information, relaxation information and their coupling. Their precision weights set the combined estimate, and disagreement contributes to its predictive variance.

## Results

The manuscript reports five-fold cross-validation with entire cells held out. Cell MAE is the mean of the per-cell mean absolute errors, in SOH percentage points. R² pools individual windows. The matched durations below are the active and rest portions of a window.

| Primary cohort | Active + rest | Cells | Test windows across folds | Cell MAE (pp) | Window R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| XJTU | 150 + 150 s | 47 | 5,959 | 0.9422 | 0.9052 |
| SDU | 300 + 300 s | 66 | 10,767 | 0.9439 | 0.9765 |
| Tongji | 300 + 600 s | 108 | 11,093 | 0.8507 | 0.9645 |
| **Pooled primary cohorts** | | **221** | **27,819** | **0.8980** | **0.9760** |

The fixed-rate SDU control reuses 22 cells from the primary SDU cohort. It is evaluated separately and contributes zero additional cells to the pooled row.

## Quickstart

Run from the repository root in a Python environment of your choice. For an isolated environment, run `python -m venv .venv`, then activate it with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. The commands below were smoke-tested on Windows with Python 3.13.3, PyTorch 2.13.0 (CPU) and NumPy 2.2.6.

```bash
python -m pip install -r requirements.txt
python examples/quickstart_inference.py
python tests/test_math_invariance.py
```

The example constructs four synthetic events and a freshly initialized model. It prints `Parameters = 108,122`, four standardized predictions, uncertainty components and eight pole values. These outputs demonstrate the forward pass. SOH estimates in physical units require a fitted model and its training-fold target scaling.

The invariance script checks constant-current excitation, the parallel scan against a sequential recurrence, and padding invariance. It prints `[PASS]` when all three errors are below `1e-5`.

## Data

Stage 1 opens four **BatteryLife processed** archives. Keep them zipped and set them up as shown, or set `BATTERYLIFE_RAW_DIR` to the directory containing all four. The loader reads standardized cell pickles and uses the keys in three JSON registries to select eligible cell files.

```text
raw_data/
├── XJTU.zip
├── SDU.zip
├── Tongji.zip
└── Life labels.zip
```

[BatteryLife v12 on Zenodo](https://zenodo.org/records/21149533) lists all four archives and their checksums. Inside `Life labels.zip`, the loader expects `Life labels/XJTU_labels.json`, `Life labels/SDU_labels.json` and `Life labels/Tongji_labels.json`. Download the processed archives from the data owners. Use the [official BatteryLife project](https://github.com/Ruifeng-Tan/BatteryLife) for upstream citations and version notes.

**Version provenance.** The archived study manifest records hashes for the extracted caches. The original four input ZIP hashes were unavailable for the release audit. The [v8 record cited for standardized SDU](https://zenodo.org/records/17756951) does not list a downloadable label ZIP. The v12 record provides a download route. Its equivalence to the original inputs should be checked against the extracted cohorts and cache references below.

| Original dataset records cited in the manuscript |
| --- |
| [XJTU · multi-protocol aging](https://doi.org/10.5281/zenodo.10963339) |
| [SDU · multi-rate aging](https://doi.org/10.5281/zenodo.14859405) |
| [Tongji · capacity estimation from voltage relaxation](https://doi.org/10.5281/zenodo.6405084) |

## Reproduction

Use a fresh checkout for a new dataset version or training configuration. The runners reuse existing predictions and checkpoints. Stage 2 audits the generated caches and the cell-disjoint splits before training.

```bash
python -u step1_ingest_readonly.py
python -u step2_audit_cache_and_splits.py
python -u step3_run_benchmarks.py
python -u step4_run_ablations_and_supplements.py
```

| Stage | What to inspect |
| --- | --- |
| 1 · Extract | `data/cache_004/extraction_manifest_004.json` summarizes 47 XJTU, 66 SDU and 108 Tongji cells. The historical filename `sdu_70cells.npz` contains the 66 selected cells. |
| 2 · Audit | `data/results_004/logs/stage1_zero_leakage_audit.json` reports per-cohort counts, fold separation and numerical checks. The Tongji charge control has 11,091 additional windows from the same cells. Compare the primary counts with the Results table before training. |
| 3 · Benchmark | `data/results_004/tables/table1_main_benchmarks.csv` contains the cohort comparisons. Out-of-fold predictions are stored under `data/results_004/`; fold checkpoints are in `checkpoints/` there. |
| 4 · Ablate and stress-test | Additional CSVs summarize component ablations, observation budgets, sparse sampling, transfer across conditions and mechanism controls. |

The main benchmark uses seed 2026, 5 folds, batch size 128 and 75 epochs for its neural models. PyTorch uses CUDA when available. The CPU quickstart runs independently of the data and the full training schedule. The release audit used SciPy 1.17.1, scikit-learn 1.9.0, LightGBM 4.6.0 and psutil 7.2.2 alongside the Python, NumPy and PyTorch versions above. In that environment the `Dual-LightGBM` refit on XJTU fold 0 matched all 983 archived predictions.

<details>
<summary>Recalculate the pooled row after Stage 3</summary>

Run the following Python snippet from the repository root. It uses only the out-of-fold outputs for the three primary cohorts. The dataset-prefixed cell identifiers are distinct across the three files.

```python
from pathlib import Path

import numpy as np

from metrics_and_trainer import compute_comprehensive_metrics

results = Path("data/results_004")
targets, predictions, cells = [], [], []
for cohort in ("XJTU_Main", "SDU_66_Main", "Tongji_108_Main"):
    with np.load(results / f"oof_{cohort}.npz", allow_pickle=False) as fold_outputs:
        targets.append(fold_outputs["y_true"])
        predictions.append(fold_outputs["pred::SwitchSSM-SOH"])
        cells.append(fold_outputs["cell_id"])

scores = compute_comprehensive_metrics(
    np.concatenate(targets), np.concatenate(predictions), np.concatenate(cells)
)
print(f"{scores['n_cells']} cells, {scores['n_windows']} windows")
print(f"Cell MAE = {scores['cell_mae']:.4f} pp, window R² = {scores['win_r2']:.4f}")
```

</details>

<details>
<summary>Reference SHA-256 values for the study's extracted cache files</summary>

Stage 1 writes these fields to the extraction manifest. A match verifies a byte-identical cache. Different archive or serialization versions can produce different bytes, so a mismatch needs further comparison of the arrays, labels and folds.

| Cache file | SHA-256 |
| --- | --- |
| `xjtu_47cells.npz` | `fce998e8eb2f1e35fb61bb6c6a4e8559c3727048e31be206da4d0bd0760791ce` |
| `sdu_70cells.npz` | `de7c0cb81160ce9d9f6a62ba5cb4ab67158bc32981745b8ae74bdf6236a48b0c` |
| `tongji_108cells_dis.npz` | `0ed57da17897cebcc17e6f10360be70f5c1de263b051d462fd7f9ff282e3183a` |
| `tongji_108cells_chg_ctrl.npz` | `cf6a46fa38ddbde09781635e3f98f5745e2ce03c4e46452ead030eafac7059ae` |

</details>

## Repository structure

| File or directory | Purpose |
| --- | --- |
| [models/switch_ssm.py](models/switch_ssm.py) | Switched state-space model, pole matching and prediction heads |
| [models/baselines.py](models/baselines.py) | Single-phase and dual-phase comparison models and features |
| [window_slicer.py](window_slicer.py) | Active/rest window construction and sparse logging simulation |
| [metrics_and_trainer.py](metrics_and_trainer.py) | Training, fold-specific scaling, evaluation and paired statistics |
| [config.py](config.py) | Data paths, seed and benchmark settings |
| [examples/](examples/) · [tests/](tests/) | Synthetic forward pass and numerical verification |
| [assets/framework.png](assets/framework.png) | Manuscript architecture figure |

The scope of this code release is the model, ten comparators, data ingestion, benchmark evaluation, ablations and the implemented robustness analyses. It ships as source code. Third-party datasets, trained weights and manuscript plotting scripts are outside the package.

## Citation and license

**Manuscript** · Feng Han, Shuhao Chen, Yiwen Huang, Hao Zheng and Chengyi Tu. *Hybrid Switched State-Space Modeling Across Load-Cutoff Boundaries for Short-Window, Sensor-Lean Battery State-of-Health Estimation.*

The code is distributed under the [MIT License](LICENSE). Consult the source records above for data attribution and terms.
