# Implementation and reproducibility notes

## Environments

Archived records report Python 3.10.11, PyTorch 2.0.1 with CUDA runtime 11.7, NumPy 1.26.4, SciPy 1.11.4, and pandas 2.2.3. The complete historical environment was not recorded. requirements.txt retains compatibility ranges rather than claiming a verified historical lockfile. The current CPU validation environment is recorded separately in reference/revision_validation.json. Installation commands in the README have not been validated in a newly created environment.

bayesian-torch is mandatory for the public model entries. pandas/openpyxl support the optional Excel-well branch. corner is imported only for auxiliary corner plots; PyYAML is used by a legacy export helper. Their complete optional workflows were not validated. The SEG-Y reader is included in the data-preparation script.

## Seismic operator conventions

Synthetic generation uses a 129-sample L2-normalized 35-Hz Ricker and common percentile amplitude scaling. The archived inversion operator uses an 81-sample peak-normalized Ricker with its saved settings. These original conventions are retained; exact equality between the generation and inversion operators is not asserted.

## Data integrity

Current repository file hashes are recorded in reference/data_manifest.json and FILE_MANIFEST.json. The repository MAT files differ from the archived copies only in their 128-byte MATLAB header: their remaining byte payloads are identical. Original identities remain in reference/archived_data_manifest.json. Source and checkpoint identities are documented in reference/source_provenance.json. Historical source hashes refer to the corresponding archived artifacts, not necessarily the current distributed source file.

## Frozen evaluation

Full-section reference scores include training traces and are distinct from held-out PW3 scores. Noise evaluation uses 1224 valid PW3 positions in full mode and only two positions per condition in smoke mode. Noise and weight sampling use each realization's seed; the noise direction is reused across SNR levels within that realization. Noise is patchwise rather than a single coherent noisy volume. The declared protocol does not assert exact reproduction of every previously exported noise score. Original model state is checked before and after noise inference.

## Generic external coordinates

The synthetic workflow needs no external coordinate mapping. For the generic external-well branch, supply --wells_line_origin, --wells_trace_origin, --wells_line_scale, --wells_trace_scale, --wells_line_offset, and --wells_trace_offset explicitly through its argument configuration or core CLI. Missing or non-finite values and zero scales raise an error. No field-specific mapping defaults are released.

## Verification scope

The public release status is PASS_WITH_LIMITED_SCOPE. Syntax, CLI, dependency, configuration, privacy and integrity checks and limited CPU inference passed. Predictions and metrics from the original and revised package were identical across the two-position smoke comparisons. This does not establish full training replication, full noise-experiment replication, or fresh-environment installation. The field overview is descriptive, not executable field code or certification of every archived field artifact's upstream independence.

## Figures and usage terms

figure/fig0.png retains the original repository fig_1.png. fig1 through fig9 were supplied from the manuscript figure directory in available original formats. Figure files are unchanged and are not newly computed validation evidence. Preserve applicable repository, dependency and Marmousi2 data-source copyright and usage terms; this documentation does not assign a new license.
