"""Stage A: screen Gray–Scott ground-truth parameter groups.

Uses the repository's existing init_state_batch and RDGenerator steady-state
simulation; this file adds orchestration, classification, and persistence only.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import GSParams, init_state_batch
from rd_generator import RDGenerator

PARAMETER_CSV = ROOT / "parameter_sets.csv"
UNIFORM_STD_TOL = 1e-7
SPECTRAL_SIMILARITY_TOL = 0.98


def spectral_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between centered log power spectra (translation-robust)."""
    def feature(x):
        x = x - x.mean()
        power = torch.fft.fftshift(torch.fft.fft2(x)).abs().square()
        z = torch.log1p(power).flatten()
        z = z - z.mean()
        return z / (torch.linalg.vector_norm(z) + 1e-12)
    return float(torch.dot(feature(a), feature(b)).item())


def assign_spectral_groups(patterns):
    """Greedy similarity groups; labels are exploratory, not semantic pattern classes."""
    representatives = []
    labels = []
    for pattern in patterns:
        assigned = None
        for group_id, representative in enumerate(representatives, start=1):
            if spectral_similarity(pattern, representative) >= SPECTRAL_SIMILARITY_TOL:
                assigned = group_id
                break
        if assigned is None:
            representatives.append(pattern)
            assigned = len(representatives)
        labels.append(assigned)
    return labels


def classify(u, v, converged, early_overflow):
    finite = bool(torch.isfinite(u).all() and torch.isfinite(v).all())
    # Match the existing solver safeguard: the v field is checked against [0, 1].
    in_range = finite and bool((v.min() >= 0).item() and (v.max() <= 1).item())
    if not finite or not in_range or early_overflow:
        return "numerical_or_range_anomaly", finite, in_range, float("nan")
    if not converged:
        return "not_converged", finite, in_range, float(v.std().item())
    spatial_std = float(v.std().item())
    if spatial_std <= UNIFORM_STD_TOL:
        return "uniform_steady_state", finite, in_range, spatial_std
    return "spatially_structured", finite, in_range, spatial_std


def run(args):
    device = torch.device("cpu")
    table = list(csv.DictReader(PARAMETER_CSV.open()))
    summary_rows = []
    for row in table:
        set_id = int(row["set_id"])
        params = GSParams(Du=float(row["Du"]), Dv=float(row["Dv"]),
                          F=float(row["F"]), k=float(row["k"]))
        set_dir = ROOT / f"set_{set_id:03d}"
        set_dir.mkdir(parents=True, exist_ok=True)
        records = []
        final_patterns = []
        structured_indices = []

        for sample_id in range(1, args.n_initial_conditions + 1):
            seed = args.seed + sample_id
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            u0, v0 = init_state_batch(1, args.height, args.width, device=device)
            u, v, converged, steps = RDGenerator._simulate_until_converged(
                u=u0, v=v0, p=params, dt=args.dt, tol=args.tol,
                max_steps=args.max_steps, disable_progress_bar=True
            )
            converged_flag = bool(converged[0].item())
            u_final, v_final = u[0, 0].detach().cpu(), v[0, 0].detach().cpu()
            early_overflow = (not converged_flag) and (int(steps) < args.max_steps)
            outcome, finite, in_range, spatial_std = classify(
                u_final, v_final, converged_flag, early_overflow
            )
            records.append({
                "set_id": set_id, "sample_id": sample_id, "seed": seed,
                "Du": params.Du, "Dv": params.Dv, "F": params.F, "k": params.k,
                "outcome": outcome, "converged": converged_flag,
                "early_overflow": early_overflow, "steps": int(steps), "finite": finite, "in_range": in_range,
                "u_std": float(u_final.std().item()) if finite else float("nan"),
                "v_std": spatial_std,
                "u_min": float(u_final.min().item()) if finite else float("nan"),
                "u_max": float(u_final.max().item()) if finite else float("nan"),
                "v_min": float(v_final.min().item()) if finite else float("nan"),
                "v_max": float(v_final.max().item()) if finite else float("nan"),
                "spectral_group": ""
            })
            final_patterns.append(v_final)
            if outcome == "spatially_structured":
                structured_indices.append(sample_id - 1)

        structured_patterns = [final_patterns[i] for i in structured_indices]
        groups = assign_spectral_groups(structured_patterns)
        for idx, group in zip(structured_indices, groups):
            records[idx]["spectral_group"] = group

        result_path = set_dir / "stage_a_screening.csv"
        with result_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

        torch.save({
            "patterns_v": torch.stack(final_patterns),
            "parameter_set": params.__dict__,
            "records": records,
        }, set_dir / "stage_a_patterns.pt")

        n_uniform = sum(r["outcome"] == "uniform_steady_state" for r in records)
        n_structured = sum(r["outcome"] == "spatially_structured" for r in records)
        n_not_converged = sum(r["outcome"] == "not_converged" for r in records)
        n_anomaly = sum(r["outcome"] == "numerical_or_range_anomaly" for r in records)
        n_types = len(set(groups))
        summary_rows.append({
            "set_id": set_id, "Du": params.Du, "Dv": params.Dv, "F": params.F, "k": params.k,
            "n_samples": len(records), "uniform_steady_states": n_uniform,
            "spatially_structured_patterns": n_structured,
            "spectral_groups_within_structured": n_types,
            "not_reached_steady_state": n_not_converged,
            "numerical_or_range_anomalies": n_anomaly,
        })

        # Representative montage: all samples, with structured ones first.
        order = structured_indices + [i for i in range(len(final_patterns)) if i not in structured_indices]
        ncols = min(4, len(order))
        nrows = (len(order) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(3*ncols, 3*nrows), squeeze=False)
        for ax, idx in zip(axes.flat, order):
            ax.imshow(final_patterns[idx].numpy(), cmap="viridis")
            rec = records[idx]
            ax.set_title(f"IC {rec['sample_id']}: {rec['outcome']}\nstd={rec['v_std']:.2e}")
            ax.axis("off")
        for ax in list(axes.flat)[len(order):]:
            ax.axis("off")
        fig.suptitle(f"Set {set_id:03d} — Du={params.Du:.4g}, Dv={params.Dv:.4g}, F={params.F:.4g}, k={params.k:.4g}")
        fig.tight_layout()
        fig.savefig(set_dir / "stage_a_patterns.png", dpi=140)
        plt.close(fig)

        print(summary_rows[-1])

    summary_path = ROOT / "stage_a_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved screening summary: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-initial-conditions", type=int, default=16)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261213)
    run(parser.parse_args())
