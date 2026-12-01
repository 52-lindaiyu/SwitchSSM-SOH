# SwitchSSM-SOH: Minimal Reproducibility Package

Official reference implementation of **SwitchSSM-SOH** (*Hybrid Switched State-Space Modeling Across Load-Cutoff Boundaries for Short-Window, Sensor-Lean Battery State-of-Health Estimation*).

## 1. Package Contents

- `models/switch_ssm.py`: Core `SwitchSSMSOH` (`108,122` parameters), exact 3D `O(L log L)` Hillis-Steele parallel associative scan, Proposition 1 voltage-blind boundary excitation functional, Warburg-Tafel singular jump map, 5-knot sub-quadrature Laplace-Carson resolvent, and volatility-aware 3-expert Precision-PoE head.
- `models/baselines.py`: 10 single-phase and dual-phase comparison baselines (`ActOnly-PatchTST`, `ActOnly-MSCNN`, `NatComm22-Relax-GBR`, `RstOnly-MSTCN`, `Dual-LightGBM`, `Dual-CNN-BiGRU`, `Dual-PatchTST`, `Dual-iTransformer`, `Dual-TimeMixer`, `Dual-Vanilla-Mamba`).
- `window_slicer.py`: Equal-total-budget `Discharge -> Relaxation` window slicer and BMS sleep-mode subsampling / asynchronous packet-drop simulator.
- `metrics_and_trainer.py`: Cell-disjoint 5-fold cross-validation trainer, parameter-space Stochastic Weight Averaging (SWA), paired cell-level bootstrap CIs, and two-sided Wilcoxon signed-rank statistical engine.
- `step1_ingest_readonly.py` - `step4_run_ablations_and_supplements.py`: End-to-end streaming ingestion, zero-leakage audit, main equal-budget benchmarks, orthogonal ablations (`A1-A6`), and robustness/mechanism suites (`E1-E5`).
- `examples/quickstart_inference.py` & `tests/test_math_invariance.py`: Instant smoke test and Proposition 1/2 invariance verification (zero external datasets required).

## 2. Quickstart Verification (No Raw Data Needed)

```bash
pip install -r requirements.txt
python examples/quickstart_inference.py
python tests/test_math_invariance.py
```

## 3. Full Experimental Reproduction

1. Download the official public archives (`XJTU.zip`, `SDU.zip`, `Tongji.zip`, and `Life labels.zip`) from the [BatteryLife benchmark repository](https://arxiv.org/abs/2502.18807) (or their original Zenodo sources: XJTU `10.5281/zenodo.10963339`, Tongji `10.5281/zenodo.6405084`).
2. Place those four `.zip` files inside `./raw_data/` or export `BATTERYLIFE_RAW_DIR=/path/to/raw_zips`.
3. Execute the four stages sequentially:

```bash
python -u step1_ingest_readonly.py
python -u step2_audit_cache_and_splits.py
python -u step3_run_benchmarks.py
python -u step4_run_ablations_and_supplements.py
```

Outputs (`cache_004/`, SWA `.pt` checkpoints, out-of-fold `.npz` predictions, and `table1`..`table6` CSVs) are written under `./data/`.

## 4. License

Released under the MIT License (see `LICENSE`).
