"""Run the 100 initial-parameter training runs for one ground-truth Set."""
from pathlib import Path
import argparse
import csv
import json
import traceback
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from trainer import Trainer
from tools import GSParams

CONFIG = json.loads((ROOT / "experiment_config.json").read_text())
FIELDS = ["record_type", "run_id", "details"]


def append_record(path, record_type, run_id, details):
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "record_type": record_type,
            "run_id": run_id,
            "details": details if isinstance(details, str) else json.dumps(details),
        })
        stream.flush()


def run_set(set_id, gt_params, resume=True):
    set_dir = ROOT / f"set_{set_id:03d}"
    inits_path = set_dir / "initial_parameters.csv"
    if not inits_path.exists():
        raise FileNotFoundError(f"Generate initial parameters first: {inits_path}")
    initializations = pd.read_csv(inits_path)

    target_path = set_dir / "targets.pt"
    if not target_path.exists():
        raise FileNotFoundError(
            f"Stage A targets not found: {target_path}. Run run_stage_a_screening.py first."
        )
    targets = torch.load(target_path, map_location="cpu")

    history = set_dir / "optimization_history.csv"
    completed = set()
    if resume and history.exists():
        old = pd.read_csv(history)
        if {"record_type", "run_id", "details"}.issubset(old.columns):
            steps = old[old.record_type == "optimization_step"].copy()
            if not steps.empty:
                steps["iteration"] = steps.details.map(
                    lambda value: json.loads(value).get("iteration", -1)
                )
                completed = set(
                    steps.loc[steps.iteration >= CONFIG["train_steps"], "run_id"]
                    .dropna().astype(int)
                )

    for row in initializations.itertuples(index=False):
        run_id = int(row.init_id)
        if run_id in completed:
            continue
        init_params = GSParams(Du=float(row.Du), Dv=float(row.Dv),
                               F=float(row.F), k=float(row.k))

        def record(event):
            record_type = event.pop("record_type")
            event.update({
                "initial_Du": float(init_params.Du),
                "initial_Dv": float(init_params.Dv),
                "initial_F": float(init_params.F),
                "initial_k": float(init_params.k),
            })
            append_record(history, record_type, run_id, event)

        try:
            trainer = Trainer(init_params=init_params, targets=targets,
                              config=CONFIG, event_callback=record)
            trainer.train()
        except KeyboardInterrupt:
            append_record(history, "run_end", run_id, {"detail": "interrupted"})
            raise
        except Exception:
            print(f"Run {run_id} failed:")
            traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-id", type=int, required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    parameter_sets = pd.read_csv(ROOT / "gt_param_sets.csv").set_index("set_id")
    row = parameter_sets.loc[args.set_id]
    gt_params = GSParams(Du=float(row.Du), Dv=float(row.Dv),
                         F=float(row.F), k=float(row.k))
    run_set(args.set_id, gt_params, resume=not args.no_resume)
