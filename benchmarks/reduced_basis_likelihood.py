"""Does the reduced-basis steady state change the likelihood? A grid comparison.

    pixi run -e cuda13 python benchmarks/reduced_basis_likelihood.py --size small

Data: OBSERVATIONS periods of capital in levels, simulated from the linearized
model at TRUE (discount factor, TFP persistence), with measurement error. In
levels, the discount factor matters through the steady state's capital as well
as through the dynamics.

On a grid of (discount factor, TFP persistence), the log-likelihood by two
pipelines, which differ only in the steady state:

- full: the steady state solved in full, then the full fake-news Jacobians;
- reduced: the reduced-basis steady state of `reduced_basis.py`, then the same
  full Jacobians, at the reduced steady state.

TFP's persistence moves neither the steady state nor the household Jacobians,
so each pipeline solves one steady state per discount factor on the grid.
Income risk stays at SSJ's values, inside the reduced basis's training box.

Prints one JSON line: the largest difference in the log-likelihood over the
grid and over the points within 10 log points of the maximum (after removing
each surface's maximum, which is what a posterior sees), the grid posteriors'
means and standard deviations under flat priors, and the times per steady
state and per likelihood.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from reduced_basis import (
    MODES,
    PERIODS,
    build,
    chunks,
    full_jacobians,
    offline,
    reduced_distribution,
    solve,
)
from reduced_basis_model import Grid, impulse_response, marginal_value, solve_ge

from pymamo import estimation

TRUE = {"discount_factor": 0.982, "tfp_persistence": 0.8}
INCOME = (0.5, 0.966)
"""Income risk (cross-sectional sd, persistence): SSJ's calibration."""

TFP_SD = 0.01
MEASUREMENT_ERROR = 0.005
OBSERVATIONS = 200

_START = time.perf_counter()


def progress(message):
    """Progress to stderr, with the seconds since the start."""
    print(
        f"[{time.perf_counter() - _START:7.1f} s] {message}",
        file=sys.stderr,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["100x7", "200x7", "small"], default="small")
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--test", type=int, default=20)
    parser.add_argument(
        "--snapshots", type=Path, help="cache of the offline solves (.npz)"
    )
    parser.add_argument("--betas", type=int, default=25)
    parser.add_argument("--rhos", type=int, default=25)
    parser.add_argument("--beta-range", type=float, nargs=2, default=[0.9812, 0.9828])
    parser.add_argument("--rho-range", type=float, nargs=2, default=[0.6, 0.95])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--surfaces", type=Path, help="save both log-likelihood surfaces (.npz)"
    )
    args = parser.parse_args()
    grid = Grid(args.size)
    progress(f"offline stage (cache: {args.snapshots})")
    snap = offline(grid, args.train, args.test, args.snapshots)
    betas = np.linspace(*args.beta_range, args.betas)
    rhos = np.linspace(*args.rho_range, args.rhos)
    out, surfaces = run(grid, snap, betas, rhos, args.seed)
    if args.surfaces is not None:
        np.savez(args.surfaces, betas=betas, rhos=rhos, **surfaces)
    progress("done")
    print(json.dumps(out | {"size": args.size}))


def run(grid, snap, betas, rhos, seed):
    progress("simulating data at TRUE (full steady state and Jacobians)")
    data = simulate(grid, seed)
    thetas = jnp.asarray([[b, *INCOME] for b in betas])
    basis = build(snap, *MODES)

    progress(f"full steady states, {len(betas)} discount factors")
    full_ss = jax.jit(jax.vmap(lambda th: solve_ge(grid, th)))
    K, Va, D, s = jax.block_until_ready(full_ss(thetas))
    progress(f"reduced steady states, {len(betas)} discount factors")
    reduced_ss = jax.jit(jax.vmap(lambda th: steady_state(grid, basis, th)))
    K_red, Va_red, D_red, s_red = jax.block_until_ready(reduced_ss(thetas))

    surfaces = {}
    for name, ss in [
        ("full", (K, Va, s, D)),
        ("reduced", (K_red, Va_red, s_red, D_red)),
    ]:
        progress(f"{name}: Jacobians and {len(betas) * len(rhos)} likelihoods")
        J = jacobians_in_chunks(grid, thetas, *ss)
        surfaces[name] = np.asarray(log_likelihoods(J, ss[0], rhos, data))

    difference = surfaces["reduced"] - surfaces["full"]
    relative = (surfaces["reduced"] - surfaces["reduced"].max()) - (
        surfaces["full"] - surfaces["full"].max()
    )
    near = surfaces["full"] >= surfaces["full"].max() - 10
    progress(
        f"largest log-likelihood difference {np.max(np.abs(difference)):.2e}; timing"
    )
    return {
        "true": TRUE,
        "grid": {"betas": len(betas), "rhos": len(rhos)},
        "steady_state_K_error": float(np.max(np.abs(np.asarray(K_red / K - 1)))),
        "log_likelihood_difference": float(np.max(np.abs(difference))),
        "log_likelihood_difference_less_maximum": float(np.max(np.abs(relative))),
        "same_less_maximum_within_10_of_peak": float(np.max(np.abs(relative[near]))),
        "posterior_full": grid_posterior(surfaces["full"], betas, rhos),
        "posterior_reduced": grid_posterior(surfaces["reduced"], betas, rhos),
        "ms": timings(grid, basis, thetas, (K, Va, s, D), rhos, data),
    }, surfaces


def steady_state(grid, basis, theta):
    K, s, _ = solve(grid, basis, theta)
    D = reduced_distribution(grid, basis, theta, s).reshape(s.shape)
    return K, marginal_value(grid, s, theta, K), D, s


def jacobians_in_chunks(grid, thetas, K, Va, s, D):
    return jnp.concatenate(
        [full_jacobians(*c) for c in chunks(grid, thetas, K, Va, s, D, size=5)]
    )


@jax.jit
def log_likelihoods(J, K, rhos, data):
    """Log-likelihood per (discount factor, TFP persistence), shape
    (len(K), len(rhos)): capital in levels, less the model's steady state."""

    def one(J, K, rho):
        responses = TFP_SD * impulse_response(J, K, rho, PERIODS)
        gamma = estimation.autocovariances(responses[:, None, None], len(data))
        return estimation.log_likelihood(
            (data - K)[:, None], gamma, jnp.asarray([MEASUREMENT_ERROR])
        )

    return jax.vmap(lambda J, K: jax.vmap(lambda r: one(J, K, r))(rhos))(J, K)


def simulate(grid, seed):
    """Capital in levels from the full linearized model at TRUE."""
    theta = jnp.asarray([TRUE["discount_factor"], *INCOME])
    K, Va, D, s = jax.jit(lambda th: solve_ge(grid, th))(theta)
    J = full_jacobians(grid, theta[None], K[None], Va[None], s[None], D[None])[0]
    responses = np.asarray(
        TFP_SD * impulse_response(J, K, TRUE["tfp_persistence"], PERIODS)
    )
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(OBSERVATIONS + PERIODS)
    path = np.convolve(shocks, responses)[PERIODS : PERIODS + OBSERVATIONS]
    noise = MEASUREMENT_ERROR * rng.standard_normal(OBSERVATIONS)
    return jnp.asarray(float(K) + path + noise)


def grid_posterior(log_likelihood, betas, rhos):
    """Means and standard deviations under flat priors on the grid."""
    weights = np.exp(log_likelihood - log_likelihood.max())
    weights /= weights.sum()
    out = {}
    for name, values, axis in [("beta", betas, 1), ("rho", rhos, 0)]:
        marginal = weights.sum(axis=axis)
        mean = marginal @ values
        out[name] = {
            "mean": float(mean),
            "sd": float(np.sqrt(marginal @ (values - mean) ** 2)),
        }
    return out


def timings(grid, basis, thetas, ss, rhos, data):
    """Milliseconds: one steady state alone and per draw over the grid's
    discount factors, by each pipeline; the Jacobians per steady state; the
    likelihoods per grid point."""

    def ms(label, fn, *args, repeat=3):
        progress(f"  timing: {label}")
        jax.block_until_ready(fn(*args))
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            jax.block_until_ready(fn(*args))
            times.append(time.perf_counter() - start)
        return 1e3 * float(np.median(times))

    n = len(thetas)
    full_ss = jax.jit(jax.vmap(lambda th: solve_ge(grid, th)))
    reduced_ss = jax.jit(jax.vmap(lambda th: steady_state(grid, basis, th)))
    K, Va, s, D = ss
    J = jacobians_in_chunks(grid, thetas, K, Va, s, D)
    out = {}
    for label, fn, args, per in [
        ("full_steady_state_alone", full_ss, (thetas[:1],), 1),
        ("full_steady_state_per_draw", full_ss, (thetas,), n),
        ("reduced_steady_state_alone", reduced_ss, (thetas[:1],), 1),
        ("reduced_steady_state_per_draw", reduced_ss, (thetas,), n),
        (
            "jacobians_per_steady_state",
            lambda: jacobians_in_chunks(grid, thetas, K, Va, s, D),
            (),
            n,
        ),
        (
            "likelihood_per_grid_point",
            log_likelihoods,
            (J, K, rhos, data),
            n * len(rhos),
        ),
    ]:
        out[label] = ms(label, fn, *args) / per
    return out


if __name__ == "__main__":
    main()
