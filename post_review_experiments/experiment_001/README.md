# Experiment 001 — Gray-Scott parameter-initialization study

This directory contains the complete first post-review experiment design and its shared code/configuration. It is **not** a single ground-truth parameter set.

## Project-level files

- `experiment_config.json`: shared training configuration for all Sets in this experiment.
- `parameter_sets.csv`: ground-truth PDE parameters, one row per Set.
- `generate_initial_parameters.py`: generates the initial PDE parameter values for a selected Set.
- `experiment_trainer.py`: experiment-specific Trainer implementation; repository-root training code remains unchanged.
- `run_single_parameter_experiment.py`: runs the repeated inverse optimizations for one Set.
- `run_parameter_sweep.py`: dispatches the configured Sets.

## Data subdirectories

- `set_001/` through `set_005/`: one directory per ground-truth parameter set listed in `parameter_sets.csv`.
- Each Set directory stores its generated initial parameter values, shared target batch, and that Set's optimization history/checkpoint artifacts.

The current five Sets are a proposed first design, not a claim that the overall research project is limited to five experiments. Further experiment designs can be added as sibling directories under `post_review_experiments/` (e.g. `experiment_002/`) without changing this layout.
