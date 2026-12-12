"""Generate 100 space-filling initial PDE parameter values for each Set.

Diffusion coefficients are sampled log-uniformly; F and k are sampled
uniformly over the admissible interval of RDGenerator (0, 0.1).
A seeded Latin-hypercube design stratifies each marginal distribution.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BOUNDS = {
    "Du": (0.04, 0.32),
    "Dv": (0.02, 0.16),
    "F": (0.005, 0.095),
    "k": (0.005, 0.095),
}

def lhs(n, d, rng):
    x = np.empty((n, d), dtype=float)
    for j in range(d):
        x[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return x

def generate(n=100, seed=20261213):
    rng = np.random.default_rng(seed)
    unit = lhs(n, 4, rng)
    out = {}
    for j, name in enumerate(("Du", "Dv", "F", "k")):
        lo, hi = BOUNDS[name]
        if name in ("Du", "Dv"):
            out[name] = np.exp(np.log(lo) + unit[:, j] * (np.log(hi) - np.log(lo)))
        else:
            out[name] = lo + unit[:, j] * (hi - lo)
    return pd.DataFrame({"init_id": np.arange(1, n + 1), **out})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--set-id", type=int, required=True)
    args = parser.parse_args()
    frame = generate(args.n, args.seed + args.set_id)
    destination = ROOT / f"set_{args.set_id:03d}" / "initial_parameters.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    print(f"Saved {len(frame)} initializations to {destination}")
