"""Run all initial-parameter starts for one Gray-Scott ground-truth Set."""
from pathlib import Path
import argparse
import csv
import json
import random
import traceback
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from trainer import Trainer
from tools import GSParams
CONFIG = json.loads((ROOT / "experiment_config.json").read_text())
FIELDS = [
    "record_type", "run_id", "iteration", "attempt", "trial_mode", "lr",
    "Du", "Dv", "F", "k", "forward_steps", "overflow", "finite_state",
    "in_range", "finite_spectrum", "finite_loss", "trial_accepted", "loss",
    "event", "detail",
]

def append_record(path, row):
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in FIELDS})
        stream.flush()

def run_set(set_id, resume=True):
    set_dir = ROOT / f"set_{set_id:03d}"
    set_dir.mkdir(parents=True, exist_ok=True)
    sets = pd.read_csv(ROOT / "parameter_sets.csv").set_index("set_id")
    gt = sets.loc[set_id]
    inits_path = set_dir / "initial_parameters.csv"
    if not inits_path.exists():
        raise FileNotFoundError(f"Generate initial parameters first: {inits_path}")
    initializations = pd.read_csv(inits_path)
    history = set_dir / "optimization_history.csv"
    completed = set()
    if resume and history.exists():
        old = pd.read_csv(history)
        if "record_type" in old and "run_id" in old:
            completed = set(old.loc[old.record_type == "run_end", "run_id"].dropna().astype(int))
    target_path = set_dir / "targets.pt"
    true_params = GSParams(Du=float(gt.Du), Dv=float(gt.Dv), F=float(gt.F), k=float(gt.k))
    # Generate the shared target batch once; never regenerate it on resume.
    if target_path.exists():
        targets = torch.load(target_path, map_location="cpu")
    else:
        target_trainer = Trainer(true_params=true_params, config=CONFIG)
        targets = target_trainer.v_targets.detach().cpu()
        torch.save(targets, target_path)

    for row in initializations.itertuples(index=False):
        run_id = int(row.init_id)
        if run_id in completed:
            continue
        seed = int(CONFIG.get("seed", 20261213)) + set_id * 100000 + run_id
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        init_params = GSParams(Du=float(row.Du), Dv=float(row.Dv),
                               F=float(row.F), k=float(row.k))
        def record(event):
            event.update({"run_id": run_id})
            append_record(history, event)
        append_record(history, {
            "record_type": "run_start", "run_id": run_id,
            "event": "started",
            "detail": json.dumps({"ground_truth": true_params.__dict__,
                                  "initial_parameters": init_params.__dict__,
                                  "seed": seed})
        })
        try:
            trainer = Trainer(true_params=true_params, init_params=init_params,
                              targets=targets, config=CONFIG, event_callback=record)
            trainer.train()
            p = trainer.gen.params_tensor()
            append_record(history, {
                "record_type": "run_end", "run_id": run_id,
                "Du": float(p.Du.detach().cpu()), "Dv": float(p.Dv.detach().cpu()),
                "F": float(p.F.detach().cpu()), "k": float(p.k.detach().cpu()),
                "event": "completed"
            })
        except KeyboardInterrupt:
            append_record(history, {"record_type": "run_end", "run_id": run_id,
                                    "event": "interrupted"})
            raise
        except Exception as exc:
            append_record(history, {"record_type": "run_end", "run_id": run_id,
                                    "event": "exception",
                                    "detail": traceback.format_exc()})
            print(f"Run {run_id} failed: {exc}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-id", type=int, required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_set(args.set_id, resume=not args.no_resume)
