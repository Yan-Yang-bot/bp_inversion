"""Run the initial-parameter training runs for one ground-truth Set."""
from pathlib import Path
import argparse
import csv
import json
import os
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


def save_checkpoint(path, state):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def append_records(path, records):
    if not records:
        return
    exists = path.exists()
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


def reconcile_history_with_checkpoint(history, checkpoint):
    """Discard trailing trials/run starts and align the last useful row with checkpoint."""
    checkpoint_run = int(checkpoint["run_id"])
    checkpoint_iteration = int(checkpoint["iteration"])
    initial = bool(checkpoint.get("initial", False))

    while True:
        result = read_last_csv_record(history)
        if result is None:
            if initial and checkpoint_run == 0:
                return None
            raise RuntimeError("CSV history is missing the record required by checkpoint.pt.")

        row_start, record = result
        record_type = record["record_type"]
        record_run = record["run_id"]

        if record_type in ("optimization_trial", "run_start"):
            delete_last_csv_record(history, row_start)
            continue

        if record_type == "run_end":
            # A run_end means this run is over; the next run starts fresh.
            # The exception is an initial checkpoint for the immediately following run:
            # that checkpoint is still the state to resume.
            if initial and checkpoint_run == record_run + 1:
                return record
            if checkpoint_run == record_run:
                return record
            if record_run > checkpoint_run:
                raise RuntimeError("CSV history is ahead of checkpoint.pt.")
            raise RuntimeError("CSV history is behind checkpoint.pt.")

        if record_type != "optimization_step":
            raise RuntimeError(f"Unexpected record_type in CSV history: {record_type!r}")

        try:
            details = json.loads(record.pop("details_json"))
            if not isinstance(details, dict):
                raise ValueError("Optimization-step details must be a JSON object.")
            iteration = details["iteration"]
            if not isinstance(iteration, int) or isinstance(iteration, bool):
                raise ValueError("Optimization-step iteration must be an integer.")
            for parameter_name in ("Du", "Dv", "F", "k"):
                float(details[parameter_name])
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError("The last complete optimization_step has invalid details.") from exc

        record["details"] = details

        if initial:
            expected_previous_run = checkpoint_run - 1
            if expected_previous_run < 0:
                delete_last_csv_record(history, row_start)
                continue
            if record_run == expected_previous_run:
                return record
            if record_run > expected_previous_run:
                delete_last_csv_record(history, row_start)
                continue
            raise RuntimeError("CSV history is missing the immediately preceding run.")

        record_iteration = details["iteration"]
        if record_run == checkpoint_run and record_iteration == checkpoint_iteration:
            return record

        if record_run > checkpoint_run or (
            record_run == checkpoint_run and record_iteration > checkpoint_iteration
        ):
            delete_last_csv_record(history, row_start)
            continue

        raise RuntimeError("CSV history is behind checkpoint.pt.")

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
    checkpoint_path = set_dir / "checkpoint.pt"

    # CSV and checkpoint are one persisted training state: restore both or neither.
    has_history = history.exists()
    has_checkpoint = checkpoint_path.exists()
    if resume and has_history and has_checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        last_record = reconcile_history_with_checkpoint(history, checkpoint)
        checkpoint_run = int(checkpoint["run_id"])
        if last_record is not None and last_record["record_type"] == "run_end":
            if checkpoint.get("initial", False) and checkpoint_run == last_record["run_id"] + 1:
                # The previous run ended; this initial checkpoint belongs to the next run.
                start_run = checkpoint_run
            else:
                # This run ended; do not restore its training state.
                start_run = last_record["run_id"] + 1
                checkpoint = None
                last_record = None
        else:
            start_run = checkpoint_run
            if checkpoint["completed"]:
                start_run += 1
    else:
        # Neither file exists, only one exists, or resume was disabled:
        # discard all old state and start a clean experiment.
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        history.write_text(",".join(FIELDS) + "\n")
        checkpoint = None
        last_record = None
        start_run = 0

    for row in initializations.iloc[start_run:].itertuples(index=False):
        run_id = int(row.init_id)
        is_resuming_this_run = (
            checkpoint is not None
            and not checkpoint["completed"]
            and int(checkpoint["run_id"]) == run_id
        )
        is_initial_checkpoint = (
            is_resuming_this_run and bool(checkpoint.get("initial", False))
        )

        if is_resuming_this_run and not is_initial_checkpoint:
            # Restore optimized parameters from the reconciled final forward row.
            details = last_record["details"]
            init_params = GSParams(
                Du=float(details["Du"]),
                Dv=float(details["Dv"]),
                F=float(details["F"]),
                k=float(details["k"]),
            )
            resume_state = checkpoint
        else:
            # New run or initial checkpoint: use this run's prescribed initial values.
            init_params = GSParams(
                Du=float(row.Du), Dv=float(row.Dv),
                F=float(row.F), k=float(row.k),
            )
            resume_state = checkpoint if is_initial_checkpoint else None

        records = []

        def record(event):
            event_data = dict(event)
            record_type = event_data.pop("record_type")
            event_data.update({
                "initial_Du": float(row.Du),
                "initial_Dv": float(row.Dv),
                "initial_F": float(row.F),
                "initial_k": float(row.k),
            })
            records.append({
                "record_type": record_type,
                "run_id": run_id,
                "details": event_data,
            })

        def persist_iteration(state):
            checkpoint_state = {
                "run_id": run_id,
                "iteration": int(state["iteration"]),
                "completed": bool(state["completed"]),
                "u": state["u"],
                "v": state["v"],
                "target_indices": state["target_indices"],
            }
            # CSV is durable first; checkpoint is atomically replaced second.
            append_records(history, records)
            save_checkpoint(checkpoint_path, checkpoint_state)
            records.clear()

        append_records(history, [{
            "record_type": "run_start",
            "run_id": run_id,
            "details": {
                "ground_truth": gt_params.__dict__,
                "initial_parameters": {
                    "Du": float(row.Du),
                    "Dv": float(row.Dv),
                    "F": float(row.F),
                    "k": float(row.k),
                },
            },
        }])

        try:
            trainer = Trainer(
                init_params=init_params,
                targets=targets,
                config=CONFIG,
                event_callback=record,
                iteration_end_callback=persist_iteration,
            )

            if not is_resuming_this_run:
                initial_checkpoint = {
                    "run_id": run_id,
                    "iteration": -1,
                    "completed": False,
                    "initial": True,
                }
                save_checkpoint(checkpoint_path, initial_checkpoint)

            trainer.train(resume_state=resume_state)
            if trainer.interrupted:
                append_records(history, [{
                    "record_type": "run_end",
                    "run_id": run_id,
                    "details": {"detail": "interrupted"},
                }])
                return

            final_params = trainer.gen.params_tensor()
            append_records(history, [{
                "record_type": "run_end",
                "run_id": run_id,
                "details": {
                    "Du": float(final_params.Du.detach().cpu()),
                    "Dv": float(final_params.Dv.detach().cpu()),
                    "F": float(final_params.F.detach().cpu()),
                    "k": float(final_params.k.detach().cpu()),
                },
            }])
        except KeyboardInterrupt:
            append_records(history, [{
                "record_type": "run_end",
                "run_id": run_id,
                "details": {"detail": "interrupted"},
            }])
            raise
        except Exception:
            append_records(history, [{
                "record_type": "run_end",
                "run_id": run_id,
                "details": {"detail": traceback.format_exc()},
            }])
            print(f"Run {run_id} failed:")
            traceback.print_exc()
            raise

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
