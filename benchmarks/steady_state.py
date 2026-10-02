"""Time the full steady-state solve of the Krusell-Smith benchmark economy.

    pixi run -e cuda13 python benchmarks/steady_state.py --solver egm --size hd

Prints one JSON line: the first call (which includes compiling), the times of
the following calls (compiled), the Newton steps on capital, and K.
"""

import argparse
import json
import statistics
import time

import jax

from models import SSJ_K, SSJ_SECONDS, model, params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", choices=["egm", "grid-search"], default="egm")
    parser.add_argument("--size", choices=["small", "hd"], default="small")
    parser.add_argument(
        "--inverse",
        choices=["closed-form", "numeric"],
        default="closed-form",
        help="EGM: inverse of marginal utility",
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.solver == "grid-search" and args.size == "hd":
        parser.error(
            "grid search on the hd model evaluates 5,000 choices at 250,000 states "
            "per Bellman step; it is not feasible on one GPU"
        )
    print(json.dumps(run(args.solver, args.size, args.inverse, args.repeats)))


def run(solver: str, size: str, inverse: str, repeats: int) -> dict:
    economy = model(solver, size, closed_form_inverse=inverse == "closed-form")
    calibration = params(size)
    times = []
    for _ in range(1 + repeats):
        start = time.perf_counter()
        steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
        jax.block_until_ready(steady_state.x)
        times.append(time.perf_counter() - start)
    K = float(steady_state.values["K"])
    return {
        "solver": solver,
        "size": size,
        "inverse": inverse if solver == "egm" else None,
        "device": jax.devices()[0].device_kind,
        "first_call_s": round(times[0], 3),
        "compiled_s": round(statistics.median(times[1:]), 3),
        "newton_steps": int(steady_state.n_iter),
        "K": K,
        "K_minus_ssj": K - SSJ_K,
        "ssj_paper_s": SSJ_SECONDS[size],
    }


if __name__ == "__main__":
    main()
