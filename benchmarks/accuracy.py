"""Compare reductions of the household block, and the sequence space, with the
full (unreduced) solution, on grids where the full linear system fits on the
GPU.

    pixi run -e cuda13 python benchmarks/accuracy.py --size 100x7

The steady state and the full solution are computed once. Prints one JSON line:
a list with, per reduction, the size of the reduced and the full system and the
largest errors of the impulse responses of capital, the marginal value and the
distribution to a TFP innovation, relative to their peaks. The sequence space
gives the aggregates only.
"""

import argparse
import json

import jax
import numpy as np

import pymamo as pm
from linearization import PERIODS, full_paths, reduction
from models import SIZES, model, params

METHODS = [("bl", None), ("bpod", 1e-4), ("bpod", 1e-6), ("bpod", 1e-8)]

VARIABLES = {
    "K": "next_K",
    "Va": "households.Va",
    "distribution": "households.next_distribution",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["100x7", "200x7"], default="100x7")
    args = parser.parse_args()
    print(json.dumps(run(args.size)))


def run(size: str) -> list[dict]:
    economy = model("egm", size)
    calibration = params(size)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    full = economy.linearize(calibration, steady_state)
    expected = full_paths(
        full, pm.solve(full).impulse_response("Z", PERIODS), SIZES[size]
    )
    n_full = full.n
    del full

    system = economy.sequence_space(calibration, steady_state, periods=PERIODS)
    response = pm.solve_sequence_space(system).impulse_response("Z")
    K = np.asarray(response[:, system.var_names.index("next_K")])
    rows = [
        {
            "size": size,
            "method": "sequence-space",
            "tol": None,
            "device": jax.devices()[0].device_kind,
            "n": system.periods * system.n,
            "n_full": n_full,
            "solved": True,
            "error_K": float(
                np.abs(K - expected["next_K"]).max() / np.abs(expected["next_K"]).max()
            ),
            "error_Va": None,
            "error_distribution": None,
        }
    ]
    del system
    for method, tol in METHODS:
        basis = economy.reduce(calibration, steady_state, reduction(method, tol))
        system = economy.linearize(calibration, steady_state, basis=basis)
        solution = pm.solve(system)
        paths = basis.expand(solution.impulse_response("Z", PERIODS))
        row = {
            "size": size,
            "method": method,
            "tol": tol,
            "device": jax.devices()[0].device_kind,
            "n": system.n,
            "n_full": n_full,
            "solved": bool(solution.solved),
        }
        for label, name in VARIABLES.items():
            error = np.abs(np.asarray(paths[name]) - expected[name]).max()
            row[f"error_{label}"] = float(error / np.abs(expected[name]).max())
        rows.append(row)
    return rows


if __name__ == "__main__":
    main()
