"""Run the initial-parameter training runs for one ground-truth Set."""
from pathlib import Path
import argparse
import csv
import json
import os
from functools import partial
import sys
import traceback

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from trainer import Trainer
from tools import GSParams

CONFIG = json.loads((ROOT / "experiment_config.json").read_text())
FIELDS = ["record_type", "run_id", "details"]


def append_records(path, records):
    if not records:
        return
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        for record in records:
            writer.writerow({
                "record_type": record["record_type"],
                "run_id": record["run_id"],
                "details": json.dumps(record["details"]),
            })
        stream.flush()
        os.fsync(stream.fileno())


def read_last_csv_record(path):
    """Return the last complete CSV row, discarding only an incomplete trailing row."""
    if not path.exists():
        return None

    with path.open("r+b") as stream:
        while True:
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            if end == 0:
                return None

            stream.seek(end - 1)
            if stream.read(1) != b"\n":
                # The final row has no terminating newline, so discard that row.
                position = end - 1
                while position >= 0:
                    stream.seek(position)
                    if stream.read(1) == b"\n":
                        stream.truncate(position + 1)
                        stream.flush()
                        os.fsync(stream.fileno())
                        break
                    position -= 1
                else:
                    stream.truncate(0)
                    stream.flush()
                    os.fsync(stream.fileno())
                    return None
                continue

            # Locate and parse the final complete CSV row.
            position = end - 2
            while position >= 0:
                stream.seek(position)
                if stream.read(1) == b"\n":
                    break
                position -= 1
            row_start = position + 1
            stream.seek(row_start)
            raw_line = stream.read(end - row_start)

            try:
                values = next(csv.reader([raw_line.decode("utf-8").rstrip("\r\n")]))
            except (UnicodeDecodeError, csv.Error) as exc:
                raise RuntimeError("The last complete CSV row cannot be parsed.") from exc

            if len(values) != len(FIELDS):
                raise RuntimeError("The last complete CSV row has an invalid number of fields.")
            if values[0] == "record_type":
                return None

            return row_start, {
                "record_type": values[0],
                "run_id": int(values[1]),
                "details_json": values[2],
            }

def delete_last_csv_record(path, row_start):
    with path.open("r+b") as stream:
        stream.truncate(row_start)
        stream.flush()
        os.fsync(stream.fileno())


def recover_history(history):
    """Remove the last forward and its trials, then rerun that same iteration."""
    while True:
        result = read_last_csv_record(history)
        if result is None:
            return 0, 0, None

        row_start, record = result
        record_type = record["record_type"]
        run_id = record["run_id"]

        if record_type == "optimization_trial":
            delete_last_csv_record(history, row_start)
            continue
        if record_type == "run_end":
            return run_id + 1, 0, None
        if record_type == "run_start":
            delete_last_csv_record(history, row_start)
            return run_id, 0, None
        if record_type == "optimization_step":
            try:
                details = json.loads(record["details_json"])
                if not isinstance(details, dict):
                    raise ValueError("Optimization-step details must be a JSON object.")
                iteration = details["iteration"]
                if not isinstance(iteration, int) or isinstance(iteration, bool):
                    raise ValueError("Iteration must be an integer.")
                for name in ("Du", "Dv", "F", "k"):
                    float(details[name])
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                raise RuntimeError("The last optimization_step has invalid details.") from exc

            delete_last_csv_record(history, row_start)
            while True:
                previous = read_last_csv_record(history)
                if previous is None:
                    break
                previous_start, previous_record = previous
                if previous_record["record_type"] == "optimization_trial":
                    delete_last_csv_record(history, previous_start)
                    continue
                if previous_record["record_type"] == "run_start" and previous_record["run_id"] == run_id:
                    delete_last_csv_record(history, previous_start)
                break
            return run_id, iteration, details
        raise RuntimeError(f"Unexpected record_type in CSV history: {record_type!r}")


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
    if resume and history.exists():
        start_run, start_iteration, resume_details = recover_history(history)
    else:
        history.write_text(",".join(FIELDS) + "\n")
        start_run, start_iteration, resume_details = 0, 0, None

    for row in initializations.iloc[start_run:].itertuples(index=False):
        run_id = int(row.init_id)
        is_resuming_this_run = resume_details is not None and run_id == start_run
        if is_resuming_this_run:
            init_params = GSParams(
                Du=float(resume_details["Du"]), Dv=float(resume_details["Dv"]),
                F=float(resume_details["F"]), k=float(resume_details["k"]),
            )
            run_start_iteration = start_iteration
        else:
            init_params = GSParams(
                Du=float(row.Du), Dv=float(row.Dv), F=float(row.F), k=float(row.k),
            )
            run_start_iteration = 0

        records = []

        def record(event):
            event_data = dict(event)
            record_type = event_data.pop("record_type")
            if "details" in event_data:
                details = event_data.pop("details")
            else:
                details = event_data
                if isinstance(details, dict):
                    details.update({
                        "initial_Du": float(row.Du), "initial_Dv": float(row.Dv),
                        "initial_F": float(row.F), "initial_k": float(row.k),
                    })
            records.append({"record_type": record_type, "run_id": run_id, "details": details})

        trainer = Trainer(
            true_params=gt_params, init_params=init_params, targets=targets, config=CONFIG,
            event_callback=record, records=records,
            append_records_callback=partial(append_records, history),
        )
        try:
            trainer.train(start_iteration=run_start_iteration)
        except Exception:
            record({"record_type": "run_end", "details": traceback.format_exc()})
            append_records(history, records)
            records.clear()
            print(f"Run {run_id} failed:")
            traceback.print_exc()
            raise

        append_records(history, records)
        records.clear()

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
