"""Time the nonlinear perfect-foresight response of the Krusell-Smith benchmark
economy to a 1% TFP shock, as in Table 1 of the SSJ paper (aggregate rows
below 1e-8, T = 300).

    pixi run -e cuda13 python benchmarks/perfect_foresight.py --size hd

The sequence-space Jacobian is computed first and not timed; the path is
timed on the first call (which includes compiling) and on later calls. Prints
one JSON line, with the quasi-Newton steps and the response of capital.
"""

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from models import model, params

SSJ_SECONDS = {"small": 0.32, "hd": 27.85}
"""SSJ's nonlinear impulse responses, Table 1 (i7-10750H laptop CPU)."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["small", "hd"], default="small")
    parser.add_argument("--periods", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args)))


def run(args: argparse.Namespace) -> dict:
    economy = model("egm", args.size)
    calibration = params(args.size)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    system = economy.sequence_space(calibration, steady_state, periods=args.periods)
    jax.block_until_ready(system.jacobian)

    times = []
    for _ in range(1 + args.repeats):
        start = time.perf_counter()
        path = economy.perfect_foresight(
            calibration,
            steady_state,
            innovations=jnp.ones((1, 1)),
            system=system,
            tol=1e-8,
        )
        jax.block_until_ready(path.values)
        times.append(time.perf_counter() - start)

    return {
        "size": args.size,
        "periods": args.periods,
        "device": jax.devices()[0].device_kind,
        "n_iter": int(path.n_iter),
        "residual": float(path.residual),
        "first_call_s": round(times[0], 3),
        "compiled_s": round(statistics.median(times[1:]), 3),
        "ssj_paper_s": SSJ_SECONDS[args.size],
        "K": np.asarray(path.deviations[:, path.var_names.index("next_K")]).tolist(),
    }


if __name__ == "__main__":
    main()
