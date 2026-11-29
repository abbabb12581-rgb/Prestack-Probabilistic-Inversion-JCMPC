# Marmousi2 synthetic elastic inversion: main model

This independently runnable synthetic package includes Marmousi2 preparation, the main network, training, frozen evaluation and fixed-model noise testing. The main model combines spatial seismic features, a Bayesian prediction head, a multivariate Student-t predictive distribution with a Cholesky joint scale matrix, Aki–Richards modeling, low-frequency and lateral-continuity constraints. Scientific computations and the archived checkpoint are preserved.

## Environment and dependencies

Archived records report Python 3.10.11, PyTorch 2.0.1 with CUDA runtime 11.7, NumPy 1.26.4, SciPy 1.11.4 and pandas 2.2.3. Not all historical versions were recorded. Requirements give compatibility ranges, not a validated historical lockfile. Installation recipes below use Python 3.10 and have not been tested in a fresh environment:

```bash
conda create -n prestack python=3.10
conda activate prestack
# Choose ONE build:
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
# OR, with a compatible NVIDIA driver:
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
python check_environment.py
# Optional corner plots and legacy YAML export:
pip install -r requirements-optional.txt
```

PyTorch wheels include their CUDA runtime; this is distinct from the system CUDA Toolkit. A compatible NVIDIA driver is needed for GPU execution. Installing the Toolkit alone does not provide CUDA-enabled PyTorch. PyTorch remains separately managed. Record the actual installation using `pip freeze`.

`bayesian-torch` is required; public entries reject missing Bayesian support and do not permit deterministic replacement. NumPy, SciPy, Matplotlib, scikit-learn and tqdm support core execution. Existing pandas/openpyxl requirements are retained for Excel-related functionality. `corner` is used only for auxiliary corner plotting; PyYAML is used only by the legacy YAML-export helper. Neither is needed for the core synthetic workflow. The included SEG-Y reader requires no external SEG-Y library. Optional dependency versions were not comprehensively validated and are not invented here.

## Files and input format

| Path | Purpose |
|---|---|
| marmousi2_crop.py | Raw Marmousi2 preparation and angle-stack generation |
| marmousi_test.py | Main configuration training or frozen evaluation |
| marmousi_noise_test.py | Fixed-model noise evaluation; no training |
| src/model.py | Main network, losses and scientific computations |
| src/frozen.py | Strict checkpoint, operator and normalization restoration |
| configs/ | Main training and frozen noise configurations |
| checkpoints/ | Original trusted checkpoint |
| reference/ | Archived references, provenance and verification |
| prepare_reference_run.py | Create the required frozen-run directory structure |

Supply processed inputs in a user-selected directory:

* `marmousi2_crop_stack4d_35hz.mat`, variable `Stack`: [line, trace, angle, sample].
* `marmousi2_crop_mod4d.mat`, variable `Mod`: [line, trace, property, sample].
* `marmousi2_crop_aux.mat`: generation metadata, not required by training.

Archived synthetic tensor shape is [560, 1, 3, 1344]. Angles are 5/15/25 degrees; properties are Vp (m/s), Vs (m/s), density (g/cm³). Synthetic training pseudo-wells have zero-based indices 89,179,380,470; PW3 index 280 is held out. These are Marmousi2 indices, not field coordinates. Input hashes are recorded in `reference/data_manifest.json`. Large raw/processed inputs are not bundled.

## Raw data preparation

Obtain the elastic models from the Allied Geophysical Laboratories Marmousi2 distribution. Place `vp_marmousi-ii.segy`, `vs_marmousi-ii.segy`, `density_marmousi-ii.segy` (or corresponding `.gz` files) in a user-selected directory:

```bash
python marmousi2_crop.py --raw-dir raw_models --output data/generated
```

The preserved synthetic crop is x=11300–16900 m, z=500–2050 m, with effective dx=10 m, dz=2.5 m, dt=1 ms. Generation uses a 129-sample L2-normalized 35-Hz Ricker and common percentile amplitude scaling. The archived inversion operator uses an 81-sample peak-normalized Ricker with saved operator parameters. These original conventions remain distinct and unchanged; exact operator closure is not claimed.

## Training

Run from the package directory. Quote paths containing spaces; choose new output directories:

```bash
python marmousi_test.py --data-dir "model data/data_crop" --output outputs/run01 --check-only
python marmousi_test.py --data-dir "model data/data_crop" --output outputs/run01 --device cuda
```

CPU execution uses `--device cpu`. The main configuration preserves 60 epochs, seed42, batch128, window121/context11, time stride3, well weight1.5, parameter weights2/1.5/3, physics0.04 and prior0.04, including original training-only/spatial-guard settings. Effective arguments and versions are saved in the run directory. Training saves checkpoint/state/metadata; final figures use separate evaluation. Console output can be redirected to a log. Library/device differences can affect retraining reproducibility.

## Frozen evaluation

Load only trusted checkpoints: the bundled checkpoint includes NumPy metadata and requires `weights_only=False`.

```bash
python prepare_reference_run.py --output outputs/reference_run
python marmousi_test.py --evaluate --run-dir outputs/reference_run --data-dir "model data/data_crop" --output outputs/eval_smoke --expected-epoch 60 --smoke
python marmousi_test.py --evaluate --run-dir outputs/reference_run --data-dir "model data/data_crop" --output outputs/eval_full --expected-epoch 60 --mc 80 --t-samples 16
```

Outputs include `fullgrid_predictions.npz`, `section_metrics.json`, `evaluation_manifest.json`, joint samples and section/quantile/well-profile PNGs. Inherited figures retain original export settings; exported arrays support new publication plots. Reference full-section scores in `reference/paper_results.json` cover 560×1224 points (samples60–1283), including training traces: they are not held-out PW3 scores. R², MAE and RMSE measure parameter errors; correlation measures association. Bayesian sampling can introduce numerical variation.

## Fixed-model noise robustness

```bash
python marmousi_noise_test.py --run-dir outputs/reference_run --data-dir "model data/data_crop" --output outputs/noise_smoke --device cpu --smoke
python marmousi_noise_test.py --run-dir outputs/reference_run --data-dir "model data/data_crop" --output outputs/noise_full --device cuda
```

The same clean-trained checkpoint and preprocessing remain fixed for every SNR. **Do not retrain at different SNRs.** Full evaluation uses all1224 valid PW3 positions, Clean/20/15/10 dB, seeds2068/2069/2070, four Bayesian draws and batch32. Noise and weight sampling use each realization's seed. The seed/noise direction is reused across SNR levels within each realization. Original patchwise Gaussian noise is scaled by raw angle-window RMS; lateral-difference features are rebuilt before applying frozen normalization. This is patchwise testing, not a single coherent noisy volume; realized SNR fluctuates.

Outputs: `noise_metrics_all.csv`, `noise_metrics_summary.csv` (mean/sample standard deviation), per-case `curves.npz` (physical truth/prediction/indices), unchanged-state checks and `noise_robustness.png/.pdf` at300dpi. Smoke mode uses two PW3 positions per case and cannot establish paper accuracy. The declared protocol does not claim exact reproduction of every previously exported noise score.

## External coordinates and confidential field workflow

Synthetic operation needs no external coordinate mapping. The generic external Excel-well branch remains available. When used, supply all six `--wells_line_origin`, `--wells_trace_origin`, `--wells_line_scale`, `--wells_trace_scale`, `--wells_line_offset`, `--wells_trace_offset` explicitly through its configuration argument list or core CLI. Missing/non-finite values and zero scales produce a clear error. No field mapping defaults are distributed.

See `FIELD_WORKFLOW_OVERVIEW.md` for the general methodology. Confidential field data, specialized scripts and detailed configuration are not released. The overview is not executable field code or proof that every archived field artifact has independent upstream provenance.

## Verification and limitations

See `CODE_AUDIT_REPORT.md` and `reference/revision_validation.json`. Status is `PASS_WITH_LIMITED_SCOPE`. Full training, full noise evaluation and clean-environment installation were not performed for this revision. CPU smoke checks do not establish full experimental reproduction. `field_workflow_included=false` refers to executable field processing; a descriptive overview is included separately.

Original checkpoint bytes, archived results, scientific configuration, split and random seed are preserved. Original provenance hashes identify historical artifacts; current hashes identify the distributed revision. Public descriptions use main; technical A0 identifiers remain unchanged. Preserve existing repository copyright/license terms when integrating this package; no new license is assigned here.

## Repository data and archived figures

This repository retains processed inputs in `model data/data_crop/`. The commands above use this existing directory; when generating new inputs in `data/generated`, change `--data-dir` accordingly. File paths containing spaces must be quoted.

`figure/fig0.png` preserves the original repository figure. `figure/fig1` through `fig9` are the supplied manuscript figures in available original formats. Other old figures have been removed from the current tree. See `reference/figure_manifest.json` for exact hashes. Reference illustrations are separate from new execution outputs.

The repository MAT files differ from the archived reference files only in the 128-byte MATLAB header; numerical payloads are byte-identical. Current file hashes are in `reference/data_manifest.json`; original file identities remain in `reference/archived_data_manifest.json`.
