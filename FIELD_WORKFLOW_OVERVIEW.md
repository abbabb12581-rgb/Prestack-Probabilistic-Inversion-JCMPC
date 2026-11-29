# Field-data workflow: methodological overview

This is a general methodological description, not executable field code. Field and synthetic experiments share the core network architecture, probabilistic prediction framework, principal losses and training/inference implementation. Field adaptations organize actual seismic inputs, spatial well constraints and low-frequency references.

**Seismic organization → training-well logs → low-frequency background → preprocessing and spatial isolation → probabilistic training → area-wide prediction → independent validation.**

Organize aligned angle-stack seismic inputs and document amplitude conventions. Prepare training-well compressional velocity, shear velocity and density with quality control and well-to-seismic registration. Construct the low-frequency reference using training wells only: the independent validation well must not participate in reference construction or parameter fitting. Fit preprocessing statistics from permitted training data. Form input windows and check spatial exclusion around the held-out region; distinguish training labels from unlabeled prediction inputs.

Train the probabilistic model with the declared data and physical constraints. Keep independent validation labels outside training and model-selection feedback. Freeze model and preprocessing settings before area-wide prediction and held-out evaluation. Compare elastic parameters with references, forward-model predicted responses against seismic observations, and retain residuals and limitations.

This describes the required training/holdout protocol; it does not certify upstream independence of every archived field artifact. Such certification requires confidential provenance and execution records.

Original field seismic data, well logs, field-specific scripts and detailed configurations remain unavailable because of project confidentiality. This overview discloses no field coordinates, grid dimensions, sampling intervals, well positions, spatial boundaries, private paths or numerical low-frequency backgrounds. It cannot independently reproduce the complete field experiment.
