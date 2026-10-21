"""Time and memory of the full and low-rank fake-news Jacobians at one steady
state (SSJ's calibration), for grids where the full ones may not batch.

    pixi run -e cuda13 python benchmarks/reduced_basis_jacobians.py --size hd \
        --method full --steady-state ss_hd.npz --reference J_hd.npz
    pixi run -e cuda13 python benchmarks/reduced_basis_jacobians.py --size hd \
        --method lowrank --steady-state ss_hd.npz --reference J_hd.npz --batch 8

Run each measurement in its own process: the peak memory is the process's.
`--steady-state` caches the full steady state (solved on first use);
`--method full` saves the Jacobians to `--reference`, and `--method lowrank`
compares with them. Where the full ones do not fit, `--save-reference` saves
low-rank ones of high rank instead.

Prints one JSON line: the time per draw alone and in a batch (copies of the
same draw), the peak GPU memory, and with a reference the errors in the
Jacobians and in capital's response to TFP.
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from reduced_basis_model import (
    Grid,
    fake_news,
    impulse_response,
    jacobians,
    lowrank_jacobians,
    solve_ge,
)

from models import SSJ_BETA

PERIODS = 300
TFP_PERSISTENCE = 0.8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="hd")
    parser.add_argument("--method", choices=["full", "lowrank"], required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rank", type=int, default=20)
    parser.add_argument("--oversampling", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--steady-state", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--save-reference",
        action="store_true",
        help="save these Jacobians as the reference (the default for --method full)",
    )
    args = parser.parse_args()

    grid = Grid(args.size)
    theta = jnp.array([SSJ_BETA, 0.5, 0.966])
    start = time.perf_counter()
    K, Va, D, s = steady_state(grid, theta, args.steady_state)
    steady_state_seconds = time.perf_counter() - start

    def one(K, Va, s, D):
        if args.method == "full":
            return jacobians(fake_news(grid, theta, K, Va, s, D, PERIODS))
        return lowrank_jacobians(
            grid,
            theta,
            K,
            Va,
            s,
            D,
            PERIODS,
            args.rank,
            args.oversampling,
            args.chunk,
        )

    fn = jax.jit(jax.vmap(one))
    single = [x[None] for x in (K, Va, s, D)]
    J = fn(*single)[0]
    ms_one = milliseconds(fn, single)
    batched = [jnp.broadcast_to(x, (args.batch, *x.shape)) for x in (K, Va, s, D)]
    ms_batched = milliseconds(fn, batched) / args.batch

    out = {
        "size": args.size,
        "method": args.method,
        "batch": args.batch,
        "steady_state_seconds": steady_state_seconds,
        "ms_per_draw_one": ms_one,
        "ms_per_draw_batched": ms_batched,
        "peak_gpu_memory_mb": peak_memory_mb(),
        "device": jax.devices()[0].device_kind,
    }
    if args.method == "lowrank":
        out |= {
            "rank": args.rank,
            "oversampling": args.oversampling,
            "chunk": args.chunk,
        }
    if args.reference is not None:
        if args.method == "full" or args.save_reference:
            np.save(args.reference, np.asarray(J))
        elif args.reference.exists():
            J_ref = jnp.asarray(np.load(args.reference))
            dK = impulse_response(J, K, TFP_PERSISTENCE, PERIODS)
            dK_ref = impulse_response(J_ref, K, TFP_PERSISTENCE, PERIODS)
            out["error_jacobian"] = float(
                jnp.max(
                    jnp.abs(J - J_ref)
                    / jnp.max(jnp.abs(J_ref), axis=(1, 2), keepdims=True)
                )
            )
            out["error_impulse_response"] = float(
                jnp.max(jnp.abs(dK - dK_ref)) / jnp.max(jnp.abs(dK_ref))
            )
    print(json.dumps(out))


def steady_state(grid, theta, cache):
    if cache.exists():
        loaded = np.load(cache)
        return tuple(jnp.asarray(loaded[k]) for k in ("K", "Va", "D", "s"))
    K, Va, D, s = jax.jit(lambda th: solve_ge(grid, th))(theta)
    np.savez(
        cache, K=np.asarray(K), Va=np.asarray(Va), D=np.asarray(D), s=np.asarray(s)
    )
    return K, Va, D, s


def milliseconds(fn, args, repeat=3):
    jax.block_until_ready(fn(*args))
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times))


def peak_memory_mb():
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use", 0) / 2**20


if __name__ == "__main__":
    main()
