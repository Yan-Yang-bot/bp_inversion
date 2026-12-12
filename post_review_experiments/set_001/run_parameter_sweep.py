"""Run all configured ground-truth parameter Sets sequentially."""
from pathlib import Path
import argparse
import pandas as pd
from run_single_parameter_experiment import run_set, ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-ids", nargs="*", type=int)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    table = pd.read_csv(ROOT / "parameter_sets.csv")
    ids = args.set_ids if args.set_ids else table.set_id.astype(int).tolist()
    for set_id in ids:
        print(f"\n===== Ground-truth Set {set_id:03d} =====")
        run_set(set_id, resume=not args.no_resume)
