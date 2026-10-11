"""Time likelihood evaluations of the Krusell-Smith benchmark economy over
draws of a model parameter (the discount factor), each with its own steady
state, sequence-space Jacobian and solution, batched with `vmap`.

    pixi run -e cuda13 python benchmarks/estimation.py --size small --batches 1 4 16

Each draw solves the steady state (from the calibrated one), computes the
Jacobians (T = 300), solves the stacked system and evaluates the likelihood
of 200 periods of capital and TFP (simulated noise; the timing does not depend
on the data). Prints one JSON line per batch size: the first call (with
compiling) and the median of later calls, per batch and per draw.
"""

import argparse
import copy
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from models import model, params
from pymamo.estimation import autocovariances, log_likelihood

OBSERVATIONS = 200


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["small", "hd"], default="small")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    economy = model("egm", args.size)
    calibration = params(args.size)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    function = economy.sequence_space_function(calibration, steady_state)
    beta = calibration["households"]["discount_factor"]
    data = jnp.asarray(
        np.random.default_rng(0).standard_normal((OBSERVATIONS, 2)) * 0.01
    )

    def likelihood(discount_factor: jax.Array) -> tuple:
        draw = copy.deepcopy(calibration)
        draw["households"]["discount_factor"] = discount_factor
        solution, info = function(draw)
        responses = solution.responses[:, :, 0]
        gamma = autocovariances(responses, OBSERVATIONS)
        return log_likelihood(data, gamma, jnp.full(2, 1e-3)), info["converged"]

    batched = jax.jit(jax.vmap(likelihood))
    for batch in args.batches:
        draws = beta * jnp.linspace(0.998, 1.002, batch)
        times = []
        for _ in range(1 + args.repeats):
            start = time.perf_counter()
            values, converged = batched(draws)
            jax.block_until_ready(values)
            times.append(time.perf_counter() - start)
        compiled = statistics.median(times[1:])
        print(
            json.dumps(
                {
                    "size": args.size,
                    "batch": batch,
                    "device": jax.devices()[0].device_kind,
                    "converged": bool(np.all(converged)),
                    "first_call_s": round(times[0], 3),
                    "compiled_s": round(compiled, 3),
                    "per_draw_s": round(compiled / batch, 4),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
