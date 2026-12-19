"""Run selected ground-truth Sets sequentially."""
from pathlib import Path
import argparse
import pandas as pd

from run_single_parameter_experiment import run_set, ROOT
from tools import GSParams


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-ids", nargs="+", type=int, required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    parameter_sets = pd.read_csv(ROOT / "gt_param_sets.csv").set_index("set_id")
    for set_id in args.set_ids:
        row = parameter_sets.loc[set_id]
        gt_params = GSParams(Du=float(row.Du), Dv=float(row.Dv),
                             F=float(row.F), k=float(row.k))
        print(f"\n===== Ground-truth Set {set_id:03d} =====")
        run_set(set_id, gt_params, resume=not args.no_resume)
