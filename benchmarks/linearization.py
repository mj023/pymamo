"""Time the linearization of the Krusell-Smith benchmark economy, with or
without a reduction of the household block, and the solution of the linear
system.

    pixi run -e cuda13 python benchmarks/linearization.py --size hd --method bpod

Prints one JSON line: the size of the linear system; the first call of each
stage (which includes compiling) and the median of the following calls; and
the impulse response of capital to a TFP innovation.
"""

import argparse
import json
import statistics
import time

import jax
import numpy as np

import pymamo as pm
from models import SIZES, model, params
from pymamo.reduction import ReductionMethod

PERIODS = 300


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=list(SIZES), default="small")
    parser.add_argument("--method", choices=["full", "bl", "bpod"], default="bpod")
    parser.add_argument("--tol", type=float, default=None, help="BPOD tolerance")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args)))


def reduction(method: str, tol: float | None = None) -> ReductionMethod | None:
    return {
        "full": None,
        "bl": pm.BayerLuetticke(),
        "bpod": pm.BPOD() if tol is None else pm.BPOD(tol=tol),
    }[method]


def run(args: argparse.Namespace) -> dict:
    economy = model("egm", args.size)
    calibration = params(args.size)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    method = reduction(args.method, args.tol)

    times = {"reduce": [], "linearize": [], "solve": []}
    for repeat in range(1 + args.repeats):
        if repeat:  # free the device memory of the previous round
            del basis, system, solution  # noqa: F821
        start = time.perf_counter()
        basis = (
            None
            if method is None
            else economy.reduce(calibration, steady_state, method)
        )
        reduced = time.perf_counter()
        system = economy.linearize(
            calibration, steady_state, basis=basis, chunk_size=args.chunk_size
        )
        jax.block_until_ready(system.A)
        linearized = time.perf_counter()
        solution = pm.solve(system)
        jax.block_until_ready(solution.P)
        solved = time.perf_counter()
        times["reduce"].append(reduced - start)
        times["linearize"].append(linearized - reduced)
        times["solve"].append(solved - linearized)

    response = solution.impulse_response("Z", PERIODS)
    paths = (
        full_paths(system, response, SIZES[args.size])
        if basis is None
        else basis.expand(response)
    )
    return {
        "size": args.size,
        "method": args.method,
        "tol": args.tol,
        "device": jax.devices()[0].device_kind,
        "n": system.n,
        "solved": bool(solution.solved),
        **{f"{k}_first_s": round(v[0], 3) for k, v in times.items()},
        **{
            f"{k}_compiled_s": round(statistics.median(v[1:]), 3)
            for k, v in times.items()
            if len(v) > 1
        },
        "K": np.asarray(paths["next_K"]).tolist(),
    }


def full_paths(system: pm.LinearSystem, response: jax.Array, grid: tuple) -> dict:
    """The full system's response, arranged as `ReducedBasis.expand` does."""
    names = system.var_names
    response = np.asarray(response)
    first = names.index("households.Va[0,0]")
    size = grid[0] * grid[1]
    shape = (response.shape[0], *grid)
    cells = response[:, first + size :]
    cells = np.concatenate([cells, -cells.sum(axis=1, keepdims=True)], axis=1)
    return {
        "next_K": response[:, names.index("next_K")],
        "households.Va": response[:, first : first + size].reshape(shape),
        "households.next_distribution": cells.reshape(shape),
    }


if __name__ == "__main__":
    main()
