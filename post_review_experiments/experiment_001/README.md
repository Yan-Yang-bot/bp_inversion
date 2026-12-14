# Experiment 001: Gray–Scott

A two-stage experimental design.

## Stage A — Ground-truth parameter-space screening

- Screen 15 candidate parameter groups in the four-dimensional parameter space, plus the original parameter group (16 groups total).
- Use the same initial-condition generation mechanism for every group.
- Record uniform steady states, spatially structured patterns, within-group pattern diversity, cases that do not reach steady state, and numerical anomalies. Uniform outcomes are retained.
- Generate 512 targets per group with Task 1 of the existing `pattern_gen_outside_training.py`, saving them as `set_NNN/targets.pt`; analyze the saved outputs afterward.

Run:

```bash
python run_stage_a_screening.py
```

## Stage B — Inverse optimization

- Select representative parameter groups based on Stage A.
- Reuse each selected group's `targets.pt` and run 100 initial parameter values.
- Keep the training configuration identical across groups.
- Record optimization trajectories and anomalies.
