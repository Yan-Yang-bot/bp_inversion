# Experiment 001: Gray–Scott

## Stage A — Ground-truth parameter screening
- Screen 15 candidate parameter groups plus the original group in the four-dimensional parameter space.
- Generate 512 targets per group with Task 1 of the existing `pattern_gen_outside_training.py`.
- Save only the target tensor as `set_NNN/targets.pt`. Per-sample convergence status is recorded separately in `set_NNN/stage_a_screening.csv`; aggregate counts and pattern classifications are recorded in `stage_a_summary.csv`. Convergence means the maximum one-step change in the state is below the simulation tolerance; samples that do not meet this criterion within the step limit may still be transient and should be flagged before using them as steady-state targets.
- Retain uniform steady states. Identify structured patterns, within-group pattern diversity, samples that have not converged, and numerical/range anomalies.

Run: `python run_stage_a_screening.py`

## Stage B — Inverse optimization
- Select representative ground-truth Sets based on Stage A.
- For each selected Set, use its 512 saved targets to train from 100 different initial parameter values, with the same training configuration.
- Analyze parameter recovery across the 100 runs: compare learned parameters with ground truth, quantify recovery errors and convergence/failure rates, and examine optimization trajectories to characterize initialization sensitivity and optimization difficulties. The history file is the data for this analysis, not the final result.

Generate initial values: `python generate_initial_parameters.py --set-id 1`

Run selected Sets: `python run_parameter_sweep.py --set-ids 1 16`

Run one Set independently: `python run_single_parameter_experiment.py --set-id 1`
