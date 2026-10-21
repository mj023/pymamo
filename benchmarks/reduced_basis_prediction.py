"""Fake news for T0 < T periods, extrapolated to T by linear prediction.

    pixi run -e cuda13 python benchmarks/reduced_basis_prediction.py --size small
    pixi run -e cuda13 python benchmarks/reduced_basis_prediction.py --size hd \
        --reference J_hd.npy --steady-state ss_hd.npz

On `hd` the full Jacobians do not fit, so `--reference` takes others (e.g.
low-rank ones of high rank from `reduced_basis_jacobians.py
--save-reference`), and only SSJ's calibration is computed: from T0 periods,
with the orders chosen, against the reference, and timed.

T0 steps of the fake-news algorithm's backward and forward passes give the
fake-news matrix F[t, s] for t, s < T0. Every part of F is a sum of decaying
modes: along s (the horizon of the news) of the powers of the linearized EGM
step, along t of the powers of the transition. So F is extrapolated in two
sweeps of Hankel DMD (the matrix-pencil form of linear prediction): along s
for the T0 computed rows, then along t for all columns. The fits start at
s = 1 (news today comes from another operator) and t = 1 (row 0 is curly_Y).

The order p of each sweep is fixed or chosen per draw: extrapolate from all
but the last HOLDOUT computed periods with each order in ORDERS, keep the one
that predicts those periods best, and refit with it on all of them. The
holdout error estimates the extrapolation's.

Prints one JSON line:

- at SSJ's calibration and the corners of the reduced-basis box, the errors
  of the Jacobians and of capital's response to TFP for each T0, with each
  fixed order and with the chosen one (its orders and holdout errors), and
  with plain truncation (F = 0 beyond T0) as the baseline;
- at SSJ's calibration with T0 = 80 and p = 10, the Jacobians' errors by
  region of (t, s);
- milliseconds for one draw at SSJ's calibration (its steady state given):
  the full algorithm, and for each T0 the passes alone and the passes with
  the extrapolation (orders chosen).
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from reduced_basis import LOWER, PERIODS, TFP_PERSISTENCE, UPPER
from reduced_basis_jacobians import milliseconds, peak_memory_mb, steady_state
from reduced_basis_model import (
    Grid,
    accumulate,
    distribution_change,
    egm_step_at,
    fake_news,
    impulse_response,
    jacobians,
    linearized_egm,
    prices,
    solve_ge,
    transition,
)

from models import SSJ_BETA

T0S = (40, 60, 80, 120)
ORDERS = (5, 10, 15, 20, 30)
HOLDOUT = 10
CHUNK = 25
"""Horizons of the backward iteration per chunk, at most."""
DETAIL = (80, 10)
"""(T0, p) of the errors by region."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--size", choices=["100x7", "200x7", "small", "hd"], default="small"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Jacobians at SSJ's calibration (.npy), for grids where the full "
        "ones do not fit: then only that draw, from T0 periods, with the orders "
        "chosen, timed",
    )
    parser.add_argument(
        "--steady-state", type=Path, help="cache of SSJ's steady state (.npz)"
    )
    args = parser.parse_args()
    grid = Grid(args.size)
    if args.reference is not None:
        print(json.dumps(against_reference(grid, args.reference, args.steady_state)))
        return
    thetas = {
        "ssj": [SSJ_BETA, 0.5, 0.966],
        "lower_corner": LOWER.tolist(),
        "upper_corner": UPPER.tolist(),
    }
    out = {"size": args.size}
    for name, values in thetas.items():
        print(f"{name}: {values}", file=sys.stderr, flush=True)
        theta = jnp.asarray(values)
        K, Va, D, s = jax.jit(lambda th: solve_ge(grid, th))(theta)
        F = fake_news_matrix(grid, theta, K, Va, s, D, PERIODS)
        J = jacobians_from(F)
        draw = {}
        for T0 in T0S:
            block = F[:, :T0, :T0]
            draw[f"T0={T0} truncated"] = errors(
                jacobians_from(jnp.zeros_like(F).at[:, :T0, :T0].set(block)), J, K
            )
            for p in ORDERS:
                F_p, _ = predicted(block, PERIODS, (p,))
                draw[f"T0={T0} p={p}"] = errors(jacobians_from(F_p), J, K)
            F_p, (orders, holdout) = predicted(block, PERIODS, ORDERS)
            draw[f"T0={T0} chosen"] = errors(jacobians_from(F_p), J, K) | {
                "orders (s, t)": [int(o) for o in orders],
                "holdout errors (s, t)": [float(h) for h in holdout],
            }
        out[name] = {"theta": theta.tolist(), "errors": draw}
        if name == "ssj":
            F_p, _ = predicted(F[:, : DETAIL[0], : DETAIL[0]], PERIODS, DETAIL[1:])
            out[name]["by_region"] = by_region(J, jacobians_from(F_p))
            print("timing", file=sys.stderr, flush=True)
            out["ms"] = timings(grid, theta, K, Va, s, D)
    print(json.dumps(out))


def against_reference(grid, reference, cache):
    """At SSJ's calibration, for each T0: the errors against the reference
    Jacobians with the orders chosen, milliseconds for the passes alone and
    with the extrapolation, and the peak GPU memory so far (T0 grows, so it
    is about T0's own). Last, at T = PERIODS without extrapolation, the same
    for `fake_news_matrix` and `fake_news_matrix_jvp`, the difference between
    them, and the time of the first by part."""
    theta = jnp.asarray([SSJ_BETA, 0.5, 0.966])
    K, Va, D, s = steady_state(grid, theta, cache)
    J_ref = jnp.asarray(np.load(reference))
    out = {"size": grid_size(grid)}
    for T0 in T0S:
        print(f"T0 = {T0}", file=sys.stderr, flush=True)

        def passes(theta, K, Va, s, D, T0=T0):
            return fake_news_matrix(grid, theta, K, Va, s, D, T0)

        def extrapolated(theta, K, Va, s, D, T0=T0):
            block = fake_news_matrix(grid, theta, K, Va, s, D, T0)
            F, (orders, holdout) = predicted(block, PERIODS, ORDERS)
            return accumulate(F), orders, holdout

        J, orders, holdout = jax.jit(extrapolated)(theta, K, Va, s, D)
        out[f"T0={T0}"] = errors(J, J_ref, K) | {
            "orders (s, t)": [int(o) for o in orders],
            "holdout errors (s, t)": [float(h) for h in holdout],
            "ms passes": milliseconds(jax.jit(passes), (theta, K, Va, s, D)),
            "ms passes and extrapolation": milliseconds(
                jax.jit(extrapolated), (theta, K, Va, s, D)
            ),
            "peak_gpu_memory_mb": peak_memory_mb(),
        }
    args = (theta, K, Va, s, D)
    for name, matrix in [
        ("streamed", fake_news_matrix),
        ("streamed with jvp", fake_news_matrix_jvp),
    ]:
        print(f"{name}, T = {PERIODS}", file=sys.stderr, flush=True)

        def streamed(theta, K, Va, s, D, matrix=matrix):
            return accumulate(matrix(grid, theta, K, Va, s, D, PERIODS))

        J = jax.jit(streamed)(*args)
        out[f"{name} T={PERIODS}"] = errors(J, J_ref, K) | {
            "ms": milliseconds(jax.jit(streamed), args),
            "peak_gpu_memory_mb": peak_memory_mb(),
        }
        if name == "streamed":
            J_new = J
        else:
            out[f"{name} T={PERIODS}"]["difference from streamed"] = float(
                jnp.max(jnp.abs(J - J_new)) / jnp.max(jnp.abs(J_new))
            )
    out[f"streamed T={PERIODS} ms by part"] = parts(grid, *args)
    return out


def parts(grid, theta, K, Va, s, D):
    """Milliseconds of `fake_news_matrix` at T = PERIODS by part: the
    premultiplied expectation vectors, the backward iteration (each chunk only
    summed), and the rest (the products), as the difference."""

    def forward(theta, s, D):
        return premultiplied_expectations(grid, theta, s, D, PERIODS)

    def backward(theta, K, Va):
        return policy_changes(
            grid, theta, K, Va, PERIODS, lambda ds: jnp.sum(ds, axis=(-2, -1))
        )

    def total(theta, K, Va, s, D):
        return fake_news_matrix(grid, theta, K, Va, s, D, PERIODS)

    out = {
        "forward": milliseconds(jax.jit(forward), (theta, s, D)),
        "backward": milliseconds(jax.jit(backward), (theta, K, Va)),
        "total": milliseconds(jax.jit(total), (theta, K, Va, s, D)),
    }
    out["products"] = out["total"] - out["forward"] - out["backward"]
    return out


def grid_size(grid):
    return f"{grid.n_a}x{grid.n_z}"


@functools.partial(jax.jit, static_argnums=(0, 6))
def fake_news_matrix(grid, theta, K, Va, s, D, T):
    """F (2, T, T) from T steps of both passes, F[t, s] = Ẽ_t' ds_s: the
    savings' response to news of an input s periods ahead, ds_s, against the
    premultiplied expectation vectors Ẽ of `premultiplied_expectations`. The
    backward iteration runs in chunks (`policy_changes`), and each chunk is
    multiplied by Ẽ at once. Memory is O(N (T + CHUNK)). The same as
    `fake_news_matrix_jvp`, faster: the EGM step is linearized once, and the
    distribution change is applied once per expectation vector instead of
    once per horizon and input."""
    tilde = premultiplied_expectations(grid, theta, s, D, T)

    def product(ds):
        return ds.reshape(*ds.shape[:-2], -1) @ tilde.T

    f0, f = policy_changes(grid, theta, K, Va, T, product)
    # f0 holds F's column 0 and f, horizon first, the others
    return jnp.concatenate([f0[:, :, None], f.transpose(1, 2, 0)], axis=2)


def premultiplied_expectations(grid, theta, s, D, T):
    """Ẽ (T, N): D, then Γ'E_k for k < T - 1, with SSJ's expectation vectors
    E_0 = s, E_k = L'E_(k-1), and Γ the change of tomorrow's distribution with
    today's savings, so that E_k' Γ ds = Ẽ_(k+1)' ds and D' ds is A's change.
    Γ ds has zero mass, so Γ'1 = 0 and E needs no centring."""
    expectation = jax.linear_transpose(transition(grid, theta, s), D)
    _, change = jax.linearize(lambda s: transition(grid, theta, s)(D), s)
    change_transposed = jax.linear_transpose(change, s)

    def forward(E, _):
        return expectation(E)[0], change_transposed(E)[0].ravel()

    _, tilde = jax.lax.scan(forward, s, None, length=T - 1)
    return jnp.concatenate([D.ravel()[None], tilde])


def policy_changes(grid, theta, K, Va, T, product):
    """`product` of the savings' responses ds to news of r and w: at horizon
    0, (2, ...), and at horizons 1, ..., T - 1, (T - 1, 2, ...). The EGM step is
    linearized once (`jax.linearize`: the steady state's brackets, weights
    and slopes are computed once, not at every step), and the backward
    iteration runs in chunks of at most CHUNK horizons, with `product` applied
    to each chunk. The last chunk may run past T - 1 horizons; the extra ones
    are dropped."""
    r, w = prices(K)
    news, _ = linearized_egm(grid, theta, K, Va)
    _, propagate = jax.linearize(lambda V: egm_step_at(grid, V, theta, r, w), Va)

    def backward(dVa, _):
        return jax.vmap(propagate)(dVa)

    def step(dVa, _):
        dVa, ds = jax.lax.scan(backward, dVa, None, length=chunk)
        return dVa, product(ds)

    n_chunks = -(-(T - 1) // CHUNK)
    chunk = -(-(T - 1) // n_chunks)
    dVa, ds = jax.vmap(news)(jnp.eye(2)[0], jnp.eye(2)[1])
    _, f = jax.lax.scan(step, dVa, None, length=n_chunks)
    return product(ds), f.reshape(-1, *f.shape[2:])[: T - 1]


@functools.partial(jax.jit, static_argnums=(0, 6))
def fake_news_matrix_jvp(grid, theta, K, Va, s, D, T):
    """F (2, T, T) from T steps of both passes: F[0] = curly_Y and
    F[t] = (E_(t-1) - K)' curly_D, streamed, with `jax.jvp` at every step.
    The T - 1 expectation vectors are kept; the backward iteration runs in
    chunks of at most CHUNK horizons, and each chunk's distribution changes
    are multiplied by the expectation vectors at once, so neither Va's
    responses nor the distribution changes are kept for more than a chunk.
    Memory is O(N (T + CHUNK)). The last chunk may run past T - 1 horizons;
    the extra ones are dropped."""
    news, propagate = linearized_egm(grid, theta, K, Va)
    change = distribution_change(grid, theta, s, D)
    expectation = jax.linear_transpose(transition(grid, theta, s), D)

    def forward(E, _):
        return expectation(E)[0], (E - K).ravel()

    _, E = jax.lax.scan(forward, s, None, length=T - 1)

    def outputs(ds):
        """A's change and (E_k - K)' curly_D for k < T - 1."""
        return jnp.sum(D * ds), E @ change(ds).ravel()

    def backward(dVa, _):
        return jax.vmap(propagate)(dVa)

    def step(dVa, _):
        dVa, ds = jax.lax.scan(backward, dVa, None, length=chunk)
        return dVa, jax.vmap(jax.vmap(outputs))(ds)

    n_chunks = -(-(T - 1) // CHUNK)
    chunk = -(-(T - 1) // n_chunks)
    dVa, ds = jax.vmap(news)(jnp.eye(2)[0], jnp.eye(2)[1])
    y0, f0 = jax.vmap(outputs)(ds)
    _, (y, f) = jax.lax.scan(step, dVa, None, length=n_chunks)
    curly_Y = jnp.concatenate([y0[:, None], y.reshape(-1, 2)[: T - 1].T], axis=1)
    # news at horizons 0, ..., T - 1: (T, 2, T - 1) -> (2, T - 1, T)
    rest = jnp.concatenate([f0[None], f.reshape(-1, 2, T - 1)[: T - 1]])
    return jnp.concatenate([curly_Y[:, None], rest.transpose(1, 2, 0)], axis=1)


@functools.partial(jax.jit, static_argnums=(1, 2))
def predicted(block, T, orders):
    """F (2, T, T) from its first T0 x T0 block, and each sweep's order and
    holdout error (zero for a single order)."""
    T0 = block.shape[1]
    # along s, from s = 1: the computed rows of both inputs are the channels
    rows = jnp.moveaxis(block[:, :, 1:], 2, 0).reshape(T0 - 1, -1)
    rows, order_s, holdout_s = extrapolate(rows, T - 1, orders)
    F_s = jnp.concatenate(
        [block[:, :, :1], jnp.moveaxis(rows.reshape(T - 1, 2, T0), 0, 2)], axis=2
    )
    # along t, from t = 1: all columns of both inputs are the channels
    columns = jnp.moveaxis(F_s[:, 1:], 1, 0).reshape(T0 - 1, -1)
    columns, order_t, holdout_t = extrapolate(columns, T - 1, orders)
    F = jnp.concatenate(
        [F_s[:, :1], jnp.moveaxis(columns.reshape(T - 1, 2, T), 0, 1)], axis=1
    )
    return F, (jnp.stack([order_s, order_t]), jnp.stack([holdout_s, holdout_t]))


def extrapolate(Y, length, orders):
    """Y (n, channels) continued to `length` entries, with the order from
    `orders` that best predicts Y's last HOLDOUT entries from the others (the
    largest error relative to Y's largest entry), and that error."""
    if len(orders) == 1:
        p = orders[0]
        return continued(dmd(Y), Y, length, p), jnp.asarray(p), jnp.asarray(0.0)
    n = len(Y)
    known = Y[: n - HOLDOUT]
    fit = dmd(known)
    trials = jnp.stack([continued(fit, known, n, p) for p in orders])
    error = jnp.max(jnp.abs(trials[:, n - HOLDOUT :] - Y[n - HOLDOUT :]), axis=(1, 2))
    error = error / jnp.max(jnp.abs(Y))
    best = jnp.argmin(error)
    branches = [lambda fit, p=p: continued(fit, Y, length, p) for p in orders]
    out = jax.lax.switch(best, branches, dmd(Y))
    return out, jnp.asarray(orders)[best], error[best]


def dmd(Y):
    """Hankel DMD of Y (n, channels) with n // 3 delays: the shift on the delay
    embedding projected on the embedding's leading singular vectors, the rows
    of those vectors for the newest delay, and the coordinates of the newest
    delay window."""
    n, channels = Y.shape
    delays = n // 3
    m = n - delays + 1
    H = jnp.concatenate([Y[i : i + m].T for i in range(delays)], axis=0)
    U, S, Vt = jnp.linalg.svd(H[:, :-1], full_matrices=False)
    inverse = jnp.where(1e-13 * S[0] < S, 1 / S, 0.0)
    shift = U.T @ H[:, 1:] @ Vt.T * inverse
    return shift, U[-channels:], U.T @ H[:, -1]


def continued(fit, Y, length, order):
    """Y continued to `length` entries by propagating its newest delay window
    with the shift's p = `order` leading coordinates (all of them if fewer),
    through the shift's eigenvalues: unstable ones (|lam| >= 1) are set to 0."""
    shift, newest, z = fit
    p = min(order, len(shift))
    lam, W = jnp.linalg.eig(shift[:p, :p])
    lam = jnp.where(jnp.abs(lam) < 1, lam, 0.0)
    b = jnp.linalg.solve(W, z[:p].astype(W.dtype))
    powers = jnp.cumprod(jnp.broadcast_to(lam, (length - len(Y), p)), axis=0)
    ahead = jnp.real((powers * b) @ (newest[:, :p] @ W).T)
    return jnp.concatenate([Y, ahead])


def jacobians_from(F):
    return accumulate(F)


@jax.jit
def response(J, K):
    return impulse_response(J, K, TFP_PERSISTENCE, PERIODS)


def errors(J, J_ref, K):
    """Largest errors of the Jacobians and of capital's response to TFP,
    relative to the largest entry of the reference."""
    dK, dK_ref = response(J, K), response(J_ref, K)
    return {
        "jacobian": float(jnp.max(jnp.abs(J - J_ref)) / jnp.max(jnp.abs(J_ref))),
        "impulse_response": float(
            jnp.max(jnp.abs(dK - dK_ref)) / jnp.max(jnp.abs(dK_ref))
        ),
    }


def by_region(J_ref, J):
    """Each Jacobian's largest error relative to its largest entry, by region of
    (t, s) against DETAIL's T0, and the largest relative error of the entries
    above 1e-3 of the largest."""
    J_ref, J = np.asarray(J_ref), np.asarray(J)
    T0 = DETAIL[0]
    t, s = np.meshgrid(np.arange(PERIODS), np.arange(PERIODS), indexing="ij")
    regions = {
        "t, s < T0 (computed)": (t < T0) & (s < T0),
        "t >= T0, s < T0": (t >= T0) & (s < T0),
        "t < T0, s >= T0": (t < T0) & (s >= T0),
        "t, s >= T0": (t >= T0) & (s >= T0),
    }
    out = {}
    for x, name in enumerate(("r", "w")):
        scale = np.max(np.abs(J_ref[x]))
        error = np.abs(J[x] - J_ref[x])
        large = np.abs(J_ref[x]) > 1e-3 * scale
        out[name] = {
            label: float(error[m].max() / scale) for label, m in regions.items()
        }
        out[name]["relative, entries above 1e-3 of the largest"] = float(
            np.max(error[large] / np.abs(J_ref[x][large]))
        )
    return out


def timings(grid, theta, K, Va, s, D, repeat=5):
    """Milliseconds for one draw, the steady state given: the median of
    `repeat` runs after one to compile."""

    def ms(fn):
        jax.block_until_ready(fn(theta, K, Va, s, D))
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            jax.block_until_ready(fn(theta, K, Va, s, D))
            times.append(time.perf_counter() - start)
        return 1e3 * float(np.median(times))

    def full(theta, K, Va, s, D):
        return jacobians(fake_news(grid, theta, K, Va, s, D, PERIODS))

    out = {"full": ms(jax.jit(full))}
    for T0 in T0S:

        def passes(theta, K, Va, s, D, T0=T0):
            return fake_news_matrix(grid, theta, K, Va, s, D, T0)

        def extrapolated(theta, K, Va, s, D, T0=T0):
            block = fake_news_matrix(grid, theta, K, Va, s, D, T0)
            return accumulate(predicted(block, PERIODS, ORDERS)[0])

        out[f"T0={T0} passes"] = ms(jax.jit(passes))
        out[f"T0={T0} passes and extrapolation"] = ms(jax.jit(extrapolated))
    return out


if __name__ == "__main__":
    main()
