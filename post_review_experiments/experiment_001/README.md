# Experiment 001 — Gray–Scott parameter-space and inverse-optimization study

This experiment uses a two-stage design.

## Stage A: Ground-truth parameter-space screening

Screen 16 ground-truth parameter groups in the four-dimensional Gray–Scott parameter space: 15 space-filling candidate groups and the original parameter group (Set 016: Du=0.16, Dv=0.08, F=0.035, k=0.065).

All groups use the repository's existing initial-condition generator. For each group, record whether each trajectory reaches a steady state, whether the final state is uniform or spatially structured, and whether numerical or physical-range anomalies occur. Uniform outcomes are retained; they are not grounds for excluding a parameter group.

The screening outputs are written under the corresponding `set_NNN/` directory. The per-sample records and saved final patterns support inspection of within-group pattern diversity and selection of representative groups for Stage B.

The initial screening bounds are:
- Du: [0.04, 0.24]
- Dv: [0.02, 0.16]
- F: [0.005, 0.095]
- k: [0.005, 0.095]

The diffusion bounds keep the explicit two-dimensional diffusion coefficients within the empirical CFL range discussed in the paper; F and k remain inside the parameterization range (0, 0.1) used by `RDGenerator`. Du and Dv are sampled log-uniformly and F and k uniformly, using a deterministic midpoint Latin-hypercube design. The same initial-condition seeds are reused across parameter groups, so each sample index starts from the same random initial condition in every group. These bounds define the screening domain, not a claim that all points produce patterns.

Run a small screening batch, for example:

```bash
python run_stage_a_screening.py --n-initial-conditions 4 --height 64 --width 64 --max-steps 5000
```

For the full screening, use the default 128×128 grid, 16 initial conditions per group, target tolerance 1e-4, and maximum 50,000 simulation steps:

```bash
python run_stage_a_screening.py
```

## Stage B: Inverse optimization experiments

After reviewing Stage A, select representative ground-truth parameter groups. For each selected group:
- Generate 512 targets using the same initial-condition mechanism.
- Run 100 independent initial parameter values.
- Keep the training configuration identical across groups.
- Record the optimization trajectory and numerical/optimization anomalies.

Stage B is implemented by `run_single_parameter_experiment.py`, `run_parameter_sweep.py`, and `experiment_trainer.py`. Stage A does not launch inverse-optimization runs.

## Directory layout

```
post_review_experiments/
└── experiment_001/
    ├── README.md
    ├── run_stage_a_screening.py
    ├── run_parameter_sweep.py
    ├── run_single_parameter_experiment.py
    ├── experiment_trainer.py
    ├── generate_initial_parameters.py
    ├── parameter_sets.csv
    ├── experiment_config.json
    ├── set_001/
    ├── ...
    └── set_016/
```

Each Set directory receives its Stage A screening records and saved patterns when Stage A is run. Stage B artifacts (including `targets.pt`, `optimization_history.csv`, and `checkpoint.pt`) are created only when the corresponding Stage B run is executed; no placeholder files are used.
