"""Run the existing Task 1 simulator for each Set, then analyze saved targets."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
SIMULATOR = REPO_ROOT / "pattern_gen_outside_training.py"
PARAMETER_CSV = ROOT / "parameter_sets.csv"
UNIFORM_STD_TOL = 1e-7
SPECTRAL_SIMILARITY_TOL = 0.98


def spectral_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    def feature(x):
        x = x - x.mean()
        power = torch.fft.fftshift(torch.fft.fft2(x)).abs().square()
        z = torch.log1p(power).flatten()
        z = z - z.mean()
        return z / (torch.linalg.vector_norm(z) + 1e-12)
    return float(torch.dot(feature(a), feature(b)).item())


def assign_spectral_groups(patterns):
    representatives, labels = [], []
    for pattern in patterns:
        group = next((i + 1 for i, rep in enumerate(representatives)
                      if spectral_similarity(pattern, rep) >= SPECTRAL_SIMILARITY_TOL), None)
        if group is None:
            representatives.append(pattern)
            group = len(representatives)
        labels.append(group)
    return labels


def analyze_set(set_id, params, result_path):
    saved = torch.load(result_path, map_location="cpu")
    targets = saved["targets"].squeeze(1)
    converged = saved["converged"].bool().flatten()
    steps = saved["steps"]
    records, structured_indices = [], []

    for i, pattern in enumerate(targets):
        finite = bool(torch.isfinite(pattern).all())
        in_range = finite and bool((pattern.min() >= 0).item() and (pattern.max() <= 1).item())
        spatial_std = float(pattern.std().item()) if finite else float("nan")
        if not finite or not in_range:
            outcome = "numerical_or_range_anomaly"
        elif not bool(converged[i]):
            outcome = "not_converged"
        elif spatial_std <= UNIFORM_STD_TOL:
            outcome = "uniform_steady_state"
        else:
            outcome = "spatially_structured"
            structured_indices.append(i)
        records.append({
            "set_id": set_id, "sample_id": i + 1, **params,
            "outcome": outcome, "converged": bool(converged[i]),
            "steps": steps, "finite": finite, "in_range": in_range,
            "v_std": spatial_std,
            "v_min": float(pattern.min()) if finite else float("nan"),
            "v_max": float(pattern.max()) if finite else float("nan"),
            "spectral_group": "",
        })

    groups = assign_spectral_groups([targets[i] for i in structured_indices])
    for idx, group in zip(structured_indices, groups):
        records[idx]["spectral_group"] = group

    set_dir = ROOT / f"set_{set_id:03d}"
    with (set_dir / "stage_a_screening.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    order = structured_indices + [i for i in range(len(targets)) if i not in structured_indices]
    ncols = min(4, len(order))
    nrows = (len(order) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3*ncols, 3*nrows), squeeze=False)
    for ax, idx in zip(axes.flat, order):
        ax.imshow(targets[idx].numpy(), cmap="viridis")
        ax.set_title(f"IC {idx+1}: {records[idx]['outcome']}\\nstd={records[idx]['v_std']:.2e}")
        ax.axis("off")
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    fig.suptitle(f"Set {set_id:03d}: " + ", ".join(f"{k}={v:g}" for k, v in params.items()))
    fig.tight_layout()
    fig.savefig(set_dir / "stage_a_patterns.png", dpi=140)
    plt.close(fig)

    counts = {name: sum(r["outcome"] == name for r in records) for name in (
        "uniform_steady_state", "spatially_structured", "not_converged",
        "numerical_or_range_anomaly")}
    return {
        "set_id": set_id, **params, "n_samples": len(records),
        "uniform_steady_states": counts["uniform_steady_state"],
        "spatially_structured_patterns": counts["spatially_structured"],
        "spectral_groups_within_structured": len(set(groups)),
        "not_reached_steady_state": counts["not_converged"],
        "numerical_or_range_anomalies": counts["numerical_or_range_anomaly"],
    }


def run(args):
    with PARAMETER_CSV.open(newline="") as f:
        parameter_sets = list(csv.DictReader(f))
    summaries = []
    for row in parameter_sets:
        set_id = int(row["set_id"])
        params = {key: float(row[key]) for key in ("Du", "Dv", "F", "k")}
        set_dir = ROOT / f"set_{set_id:03d}"
        set_dir.mkdir(parents=True, exist_ok=True)
        result_path = set_dir / "stage_a_targets.pt"

        command = [
            sys.executable, str(SIMULATOR), "1",
            "--Du", str(params["Du"]), "--Dv", str(params["Dv"]),
            "--F", str(params["F"]), "--k", str(params["k"]),
            "--batch-size", str(args.n_initial_conditions),
            "--height", str(args.height), "--width", str(args.width),
            "--dt", str(args.dt), "--tol", str(args.tol),
            "--max-steps", str(args.max_steps), "--seed", str(args.seed),
            "--save-targets", "--output", str(result_path),
        ]
        subprocess.run(command, cwd=REPO_ROOT, check=True)
        summary = analyze_set(set_id, params, result_path)
        summaries.append(summary)
        print(summary)

    with (ROOT / "stage_a_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved {ROOT / 'stage_a_summary.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-initial-conditions", type=int, default=16)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261213)
    run(parser.parse_args())
