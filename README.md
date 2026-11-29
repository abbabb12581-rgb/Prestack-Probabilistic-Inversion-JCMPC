# Joint-Covariance-Guided Prestack Probabilistic Inversion of Elastic Parameters with Physics Constraints

**Bingbing Zhu, Peng Wang, Xiaoyang Wang, Qinghui Mao, and Ke Pan**

This repository contains the Python implementation and supporting synthetic data for the accompanying manuscript. The software performs joint probabilistic inversion of P-wave velocity ($V_p$), S-wave velocity ($V_s$), and density ($\rho$) from prestack seismic data. The public example is based on the Marmousi2 model and includes data preparation, training, pretrained-model evaluation, and fixed-model noise robustness testing.

## Computer Code Availability

| Item | Description |
|---|---|
| Name of code | Prestack-Probabilistic-Inversion-JCMPC |
| Code developer and repository maintainer | Bingbing Zhu |
| Corresponding author | Peng Wang; wangpengga163@163.com |
| Programming language | Python |
| Software requirements | Python 3.10; PyTorch; bayesian-torch; scientific Python dependencies listed in requirements.txt |
| Reference training environment | PyTorch 2.0.1 with CUDA runtime 11.7; complete available records are provided under reference/ |
| Hardware used in the study | Dual Intel Xeon Platinum 8173M CPUs and an NVIDIA GeForce RTX 3090 GPU with 24 GB VRAM |
| Execution requirements | A compatible NVIDIA GPU is recommended for full training; CPU execution is supported for limited inference checks |
| Program size | Approximately 0.58 MiB of Python source; 16.58 MiB for the supplied checkpoint, excluding data and figures |
| Source code | [Public GitHub repository](https://github.com/abbabb12581-rgb/Prestack-Probabilistic-Inversion-JCMPC) |
| Example data | Processed Marmousi2 models and synthetic seismic data in model data/data_crop/ |
| License | Not yet specified; see [Licensing](#licensing) |

## 1. Software description

The framework combines spatial seismic features with Bayesian prediction and a multivariate Student-t conditional predictive distribution. A Cholesky parameterization represents the joint scale matrix of the elastic parameters. Training incorporates seismic-response consistency through an Aki–Richards forward operator, together with low-frequency and lateral-continuity constraints.

The public implementation supports:

- Preparation of three-angle synthetic seismic data from Marmousi2 elastic models.
- Training with the supplied main configuration.
- Frozen-checkpoint evaluation of elastic parameters and predictive distributions.
- Noise robustness evaluation using a fixed clean-trained model.

## 2. Repository contents

```text
.
├── marmousi2_crop.py            # Marmousi2 preparation and seismic generation
├── marmousi_test.py             # Training and frozen evaluation
├── marmousi_noise_test.py       # Fixed-model noise robustness evaluation
├── prepare_reference_run.py     # Prepare the bundled checkpoint for evaluation
├── check_environment.py         # Dependency and device information
├── src/                        # Network, losses, forward modeling, and inference
├── configs/                    # Training and noise-test configurations
├── checkpoints/                # Pretrained model
├── model data/data_crop/        # Processed Marmousi2 inputs
├── figure/                     # Manuscript figures
├── reference/                  # Reference metrics and reproducibility records
├── tests/                      # Coordinate-mapping checks
└── docs/                       # Additional implementation notes
```

## 3. Installation and dependencies

Python 3.10 is the reference environment for the installation commands below. The recorded training environment used PyTorch 2.0.1 with CUDA runtime 11.7. A compatible NVIDIA GPU is recommended for training.

```bash
git clone https://github.com/abbabb12581-rgb/Prestack-Probabilistic-Inversion-JCMPC.git
cd Prestack-Probabilistic-Inversion-JCMPC

conda create -n jcmpc python=3.10
conda activate jcmpc
```

Install **one** PyTorch build:

```bash
# NVIDIA GPU
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117

# Alternatively, CPU only
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install the project dependencies and inspect the environment:

```bash
pip install -r requirements.txt
python check_environment.py
```

`bayesian-torch` is required for the main model. Optional corner plotting and YAML export dependencies can be installed with `pip install -r requirements-optional.txt`. PyTorch wheels provide their own CUDA runtime; a compatible NVIDIA driver is required, while the system CUDA Toolkit version is a separate setting.

## 4. Input data

### 4.1. Included synthetic dataset

The processed Marmousi2 data are available in `model data/data_crop/`:

| File | Contents |
|---|---|
| `marmousi2_crop_stack4d_35hz.mat` | `Stack`: synthetic angle-stack seismic data |
| `marmousi2_crop_mod4d.mat` | `Mod`: elastic-parameter reference model |
| `marmousi2_crop_aux.mat` | Auxiliary models and generation metadata |

The seismic and elastic tensors have shape `[560, 1, 3, 1344]`, with axes `[line, trace, channel, sample]`. Seismic channels correspond to 5°, 15°, and 25°; elastic channels correspond to $V_p$ (m/s), $V_s$ (m/s), and $\rho$ (g/cm³). The temporal sampling interval is 1 ms.

The synthetic experiment uses zero-based training pseudo-well indices 89, 179, 380, and 470, with PW3 at index 280 held out. These indices refer to the Marmousi2 section.

### 4.2. Preparing inputs from raw Marmousi2 models

The original SEG-Y models are not included. Obtain them from the Allied Geophysical Laboratories Marmousi2 distribution and place the following files, or their `.gz` versions, in a local directory:

```text
vp_marmousi-ii.segy
vs_marmousi-ii.segy
density_marmousi-ii.segy
```

Generate processed inputs with:

```bash
python marmousi2_crop.py --raw-dir raw_models --output data/generated
```

The supplied crop spans x = 11300–16900 m and z = 500–2050 m, with effective spatial sampling of 10 m horizontally and 2.5 m vertically. When using newly generated inputs, replace `"model data/data_crop"` in the commands below with `data/generated`.

## 5. Usage examples

Run all commands from the repository root. Quote paths containing spaces and use a new output directory for each run.

### 5.1. Model training

Check the configuration and input files before training:

```bash
python marmousi_test.py --data-dir "model data/data_crop" --output outputs/train --check-only
```

Train the main model:

```bash
python marmousi_test.py --data-dir "model data/data_crop" --output outputs/train --device cuda
```

Use `--device cpu` for CPU execution. The complete configuration is provided in [configs/train.json](configs/train.json); selected settings are summarized below.

| Setting | Value |
|---|---|
| Epochs / random seed | 60 / 42 |
| Batch size | 128 |
| Temporal window / lateral context | 121 / 11 |
| Temporal sampling stride | 3 |
| Hidden dimension / attention heads / layers | 256 / 8 / 12 |
| Learning rate | 2.5 × 10⁻⁴ |
| Overall physics weight / prior weight | 0.04 / 0.04 |
| Parameter weights: $V_p$, $V_s$, $\rho$ | 2.0, 1.5, 3.0 |

Training records the effective arguments and software versions and saves checkpoints and training metadata. Evaluation and figure generation use the separate entry below.

### 5.2. Pretrained-model evaluation

Prepare the bundled checkpoint:

```bash
python prepare_reference_run.py --output outputs/reference_run
```

Run full frozen-model evaluation:

```bash
python marmousi_test.py --evaluate --run-dir outputs/reference_run --data-dir "model data/data_crop" --output outputs/evaluation --expected-epoch 60 --mc 80 --t-samples 16
```

For a short execution check, add `--smoke` and choose a separate output directory. Smoke-test metrics should not be interpreted as full experimental results. Checkpoint loading restores the saved network, preprocessing statistics, and physical-operator settings. Load checkpoints only from trusted sources.

### 5.3. Fixed-model noise robustness

```bash
python marmousi_noise_test.py --run-dir outputs/reference_run --data-dir "model data/data_crop" --output outputs/noise --device cuda
```

The same clean-trained checkpoint and normalization are used for the clean, 20 dB, 15 dB, and 10 dB conditions. **The network is not retrained at different SNRs.** The supplied protocol uses seeds 2068, 2069, and 2070, with four Bayesian draws per realization. Configuration details are in [configs/noise.json](configs/noise.json).

For a CPU smoke test:

```bash
python marmousi_noise_test.py --run-dir outputs/reference_run --data-dir "model data/data_crop" --output outputs/noise_smoke --device cpu --smoke
```

Noise is added to raw input patches, followed by rebuilding lateral-difference features and applying frozen normalization. Realized finite-sample SNR may differ slightly from the nominal value.

## 6. Output files and interpretation

| Workflow | Principal outputs |
|---|---|
| Training | Checkpoints, effective configuration, and training metadata |
| Frozen evaluation | `fullgrid_predictions.npz`, `section_metrics.json`, predictive samples, and evaluation figures |
| Noise evaluation | Per-realization prediction arrays, `noise_metrics_all.csv`, `noise_metrics_summary.csv`, and summary PNG/PDF figures |

Evaluation reports correlation, $R^2$, MAE, and RMSE where applicable. Elastic-parameter arrays and errors retain physical units. Full-section reference metrics cover 560 × 1224 positions, including training traces, and should be distinguished from held-out PW3 evaluation. Archived reference results are provided in [reference/paper_results.json](reference/paper_results.json).

The [figure](figure/) directory contains the supplied manuscript figures. Their file identities are recorded in [reference/figure_manifest.json](reference/figure_manifest.json). These illustrations are separate from outputs generated by a new run.

## 7. Field-data availability

A general field-data processing workflow is described in [FIELD_WORKFLOW_OVERVIEW.md](FIELD_WORKFLOW_OVERVIEW.md). Field-specific seismic data, well logs, scripts, and detailed configurations are not publicly distributed because of project confidentiality requirements. The public executable workflow in this repository covers the Marmousi2 synthetic experiments.

## 8. Reproducibility and limitations

The release has passed syntax, command-line, dependency-availability, configuration-reading, integrity, and CPU smoke checks. Release preparation did not include a new full training run, a complete noise experiment, or installation in a fresh environment. Numerical differences may arise across software versions, devices, and stochastic prediction draws.

Additional operator conventions, input hashes, and verification details are documented in [docs/REPRODUCIBILITY_NOTES.md](docs/REPRODUCIBILITY_NOTES.md) and [CODE_AUDIT_REPORT.md](CODE_AUDIT_REPORT.md).

## 9. Citation and acknowledgements

When using this software, please cite the accompanying manuscript:

> Zhu, B., Wang, P., Wang, X., Mao, Q., and Pan, K. *Joint-Covariance-Guided Prestack Probabilistic Inversion of Elastic Parameters with Physics Constraints*.

Please use the final bibliographic details when the article becomes available. The Marmousi2 model is credited to its original developers and the Allied Geophysical Laboratories distribution. Third-party software retains its respective attribution and license terms.

## 10. Contact

For implementation questions and reproducibility issues, please use the repository [issue tracker](https://github.com/abbabb12581-rgb/Prestack-Probabilistic-Inversion-JCMPC/issues). Scientific correspondence may be addressed to Peng Wang at the email listed above. When reporting an issue, include the command, configuration, software versions, device, and relevant error messages.

## Licensing

A software license has not yet been specified for this repository. Please contact the maintainer regarding reuse terms. Marmousi2 data and third-party dependencies remain subject to their original distribution terms.
