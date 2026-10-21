"""Prototype: the steady state across parameters by a reduced basis.

    pixi run -e cuda13 python benchmarks/reduced_basis.py --size small

Parameters theta = (discount factor, income sd, income persistence) in a box.

Offline, at training draws of theta: the steady state, the household
solutions at nearby capital (Gauss-Newton passes there), and the adjoint phi of
aggregate savings. Bases: principal directions of the savings policy s (U), the
distribution D (Psi) and the adjoint (Phi).

Online, per draw, a fixed number of Gauss-Newton steps on (b, log K) with
s = mean + U b:

- policy: s - EGM(s) = 0, one EGM step per evaluation;
- distribution: D = Psi g with Phi' (F_s - I) Psi g = 0 and 1' Psi g = 1, the
  Petrov-Galerkin projection tested with the adjoint basis, so that K = s'D is
  exact when phi lies in span(Phi);
- equilibrium: s'D = K.

Then the sequence-space Jacobians of aggregate savings with respect to r and w
at the reduced steady state, and capital's response to TFP. By default by the
full fake-news algorithm (`--jacobians full`); with `--jacobians reduced`, its
backward iteration is projected on a basis of Va's responses to news, taken
across the training draws. On `small` the reduced Jacobians save little (7 ms
against 23 per draw with 160 vectors) for an error of 2e-4 in the impulse
response; they are kept for grids where the full ones do not batch, like `hd`.
With `--jacobians lowrank`, the expectation vectors are compressed per draw by
a randomized range finder and streamed, so memory is O(N rank) instead of
O(N T) and their product with the distribution changes O(T N rank) instead of
O(T^2 N); no basis across draws is needed.

Prints one JSON line: compressibility of each object, the error in K of each
projection of the distribution (at the exact policy), the errors and times of
the online solver and of the Jacobians on test draws, and the offline time.
"""

import argparse
import functools
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from reduced_basis_model import (
    Grid,
    accumulate,
    aggregate,
    distribution_change,
    egm_step,
    fake_news,
    impulse_response,
    jacobians,
    linearized_egm,
    lowrank_jacobians,
    marginal_value,
    poisson,
    prices,
    savings_path,
    solve_ge,
    transition,
)
from scipy.stats import qmc

from models import SSJ_BETA

LOWER = np.array([0.978, 0.40, 0.950])
UPPER = np.array([0.986, 0.60, 0.975])
OFF_EQUILIBRIUM = np.array([0.97, 0.985, 1.015, 1.03])
"""Capital, relative to the steady state, at which training draws are also
solved, so that the bases cover the Gauss-Newton path."""

MODES = (20, 60, 40)
"""Basis sizes of the policy, the distribution and the adjoint; the distribution
needs more than the adjoint."""

PERIODS = 300
BACKWARD_MODES = 160
"""Basis size of Va's responses to news in the backward iteration."""

SNAPSHOTS_PER_DRAW = 120
"""Leading directions of Va's responses kept per training draw, before the
basis is taken across draws."""

TFP_PERSISTENCE = 0.8

LOWRANK_RANK = 20
LOWRANK_OVERSAMPLING = 10
LOWRANK_CHUNK = 25
"""Directions of the expectation vectors kept by `--jacobians lowrank`: rank plus
oversampling. On `small`, rank 20 errs by 8e-6 in capital's response to TFP.
Horizons are streamed in chunks of LOWRANK_CHUNK."""

FULL_JACOBIAN_BATCH = 8
"""The full Jacobians are timed in smaller batches: each draw stores its
expectation vectors and distribution changes at every horizon."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["100x7", "200x7", "small"], default="small")
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--test", type=int, default=20)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument(
        "--sequence-batch",
        type=int,
        default=32,
        help="draws per batch for the Jacobians (the full ones need 40 MB each)",
    )
    parser.add_argument(
        "--snapshots", type=Path, help="cache of the offline solves (.npz)"
    )
    parser.add_argument(
        "--jacobians",
        choices=["full", "reduced", "lowrank"],
        default="full",
        help="the fake-news algorithm in full, with its backward iteration reduced, "
        "or with its expectation vectors compressed per draw",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.size,
                args.train,
                args.test,
                args.batch,
                args.sequence_batch,
                args.snapshots,
                args.jacobians,
            )
        )
    )


def run(size, n_train, n_test, batch, sequence_batch, cache, jacobians):
    grid = Grid(size)
    start = time.perf_counter()
    snap = offline(grid, n_train, n_test, cache)
    offline_seconds = time.perf_counter() - start

    ssj_K, fake_news_error = check_full_model(grid)
    out = {
        "size": size,
        "K_at_ssj_calibration": ssj_K,
        "fake_news_vs_direct_jvp": fake_news_error,
        "device": jax.devices()[0].device_kind,
        "train": n_train,
        "test": n_test,
        "offline_seconds": offline_seconds,
        "projection_error": compressibility(snap),
        "K_error_by_projection": compare_projections(grid, snap),
    }
    basis = build(snap, *MODES)
    out["modes"] = dict(zip(("policy", "distribution", "adjoint"), MODES, strict=True))
    out |= online(grid, snap, basis, batch)
    approximate, settings = None, {}
    if jacobians == "reduced":
        V = build_backward_basis(backward_snapshots(grid, snap, cache), BACKWARD_MODES)

        def approximate(theta, K, s, D):
            return reduced_jacobians(grid, V, theta, K, s, D)

        settings = {"backward_modes": BACKWARD_MODES}
    elif jacobians == "lowrank":

        def approximate(theta, K, s, D):
            Va = marginal_value(grid, s, theta, K)
            return lowrank_jacobians(
                grid,
                theta,
                K,
                Va,
                s,
                D,
                PERIODS,
                LOWRANK_RANK,
                LOWRANK_OVERSAMPLING,
                LOWRANK_CHUNK,
            )

        settings = {
            "rank": LOWRANK_RANK,
            "oversampling": LOWRANK_OVERSAMPLING,
            "chunk": LOWRANK_CHUNK,
        }
    out |= {"jacobians": jacobians} | settings
    out |= sequence_space(grid, snap, basis, jacobians, approximate, sequence_batch)
    return out


def check_full_model(grid):
    """K at SSJ's calibration (3.142857), and the largest difference between
    columns of the fake-news Jacobians and the derivatives of savings along the
    price path, relative to each column's largest entry."""
    theta = jnp.array([SSJ_BETA, 0.5, 0.966])
    K, Va, D, s = jax.jit(lambda th: solve_ge(grid, th))(theta)
    J = jax.jit(lambda: jacobians(fake_news(grid, theta, K, Va, s, D, PERIODS)))()
    base = tuple(jnp.full(PERIODS, p) for p in prices(K))

    @jax.jit
    def column(tangents):
        path = functools.partial(savings_path, grid, theta, Va, D)
        return jax.jvp(path, base, tuple(tangents))[1]

    error = 0.0
    for x in range(2):
        for horizon in (0, 50, PERIODS - 1):
            tangents = jnp.zeros((2, PERIODS)).at[x, horizon].set(1.0)
            direct = column(tangents)
            error = max(
                error,
                float(
                    jnp.max(jnp.abs(direct - J[x, :, horizon]))
                    / jnp.max(jnp.abs(direct))
                ),
            )
    return float(K), error


# --------------------------------------------------------------------------------------
# Offline
# --------------------------------------------------------------------------------------


def offline(grid, n_train, n_test, cache):
    if cache is not None and cache.exists():
        return dict(np.load(cache))
    train = LOWER + (UPPER - LOWER) * qmc.Sobol(3, seed=0).random(n_train)
    test = LOWER + (UPPER - LOWER) * np.random.default_rng(1).random((n_test, 3))
    ge = jax.jit(jax.vmap(lambda th: solve_ge(grid, th)))
    household = jax.jit(jax.vmap(lambda th, K: aggregate(grid, th, K)))
    adjoint = jax.jit(jax.vmap(lambda th, s, D: poisson(grid, th, s, D)))

    K_train, Va_train, D_train, s_train = ge(jnp.asarray(train))
    K_test, Va_test, D_test, s_test = ge(jnp.asarray(test))
    theta_off = np.repeat(train, len(OFF_EQUILIBRIUM), 0)
    K_off = (np.asarray(K_train)[:, None] * OFF_EQUILIBRIUM).ravel()
    _, Va_off, D_off, s_off = household(jnp.asarray(theta_off), jnp.asarray(K_off))

    theta = np.concatenate([train, theta_off])
    s = np.concatenate([s_train, s_off])
    D = np.concatenate([D_train, D_off])
    snap = {
        "theta": theta,
        "train": train,
        "K_train": np.asarray(K_train),
        "s": s,
        "D": D,
        "Va": np.concatenate([Va_train, Va_off]),
        "phi": np.asarray(adjoint(jnp.asarray(theta), jnp.asarray(s), jnp.asarray(D))),
        "test": test,
        "K_test": np.asarray(K_test),
        "Va_test": np.asarray(Va_test),
        "s_test": np.asarray(s_test),
        "D_test": np.asarray(D_test),
        "phi_test": np.asarray(adjoint(jnp.asarray(test), s_test, D_test)),
    }
    snap["J_test"] = np.concatenate(
        [
            np.asarray(full_jacobians(*chunk))
            for chunk in chunks(
                grid, jnp.asarray(test), K_test, Va_test, s_test, D_test, size=5
            )
        ]
    )
    if cache is not None:
        np.savez(cache, **snap)
    return snap


def chunks(grid, *arrays, size):
    """Bound arguments for a function vmapped over draws, in chunks of draws."""
    n = len(arrays[0])
    for start in range(0, n, size):
        yield (grid, *(a[start : start + size] for a in arrays))


@functools.partial(jax.jit, static_argnums=0)
def full_jacobians(grid, theta, K, Va, s, D):
    return jax.vmap(
        lambda th, K, Va, s, D: jacobians(fake_news(grid, th, K, Va, s, D, PERIODS))
    )(theta, K, Va, s, D)


def backward_snapshots(grid, snap, cache):
    """At each training steady state, the leading directions of Va's responses to
    news of r and w at every horizon (SSJ's backward iteration). Only the reduced
    Jacobians need them, so they are computed on first use and added to the
    cache."""
    if "backward" not in snap:
        n = len(snap["train"])
        steady_states = (snap[k][:n] for k in ("Va", "s", "D"))
        arrays = (jnp.asarray(snap["train"]), snap["K_train"], *steady_states)
        snap["backward"] = np.concatenate(
            [np.asarray(jacobian_snapshots(*c)) for c in chunks(grid, *arrays, size=8)]
        )
        if cache is not None:
            np.savez(cache, **snap)
    return snap["backward"]


@functools.partial(jax.jit, static_argnums=0)
def jacobian_snapshots(grid, theta, K, Va, s, D):
    def one(theta, K, Va, s, D):
        news = fake_news(grid, theta, K, Va, s, D, PERIODS)
        return leading(news.curly_V.reshape(-1, Va.size), SNAPSHOTS_PER_DRAW)

    return jax.vmap(one)(theta, K, Va, s, D)


def leading(X, r, power_steps=2):
    """The r leading left singular vectors of X' times their singular values, by a
    randomized range finder (rows of X are snapshots)."""
    Y = X.T @ jax.random.normal(jax.random.key(0), (X.shape[0], r + 10))
    for _ in range(power_steps):
        Y = X.T @ (X @ jnp.linalg.qr(Y)[0])
    Q = jnp.linalg.qr(Y)[0]
    U, S, _ = jnp.linalg.svd(Q.T @ X.T, full_matrices=False)
    return (Q @ U[:, :r]) * S[:r]


def principal_directions(X, r, *, center=False):
    X = X.reshape(X.shape[0], -1)
    mean = X.mean(0) if center else np.zeros(X.shape[1])
    return np.linalg.svd((X - mean).T, full_matrices=False)[0][:, :r], mean


def compressibility(snap):
    """Largest error of projecting the test solutions on r principal directions,
    relative to their largest entry."""
    out = {}
    for name in ("s", "Va", "D", "phi"):
        U, _ = principal_directions(snap[name], 80)
        Y = snap[f"{name}_test"].reshape(len(snap["test"]), -1).T
        out[name] = {
            r: float(
                np.max(np.abs(Y - U[:, :r] @ (U[:, :r].T @ Y))) / np.max(np.abs(Y))
            )
            for r in (10, 20, 40, 80)
        }
    return out


def compare_projections(grid, snap, r_d=60, r_phi=40):
    """Error in K of projections of the distribution, at the exact policy."""
    Psi = jnp.asarray(principal_directions(snap["D"], r_d)[0])
    Phi = jnp.asarray(principal_directions(snap["phi"], r_phi)[0])
    mass = Psi.sum(0)[None]

    def errors(theta, s, K):
        M = applied(grid, theta, s, Psi) - Psi
        # the mass condition replaces one row (Galerkin) or is weighted heavily
        rhs = jnp.zeros(M.shape[0] + 1).at[-1].set(1e3)
        least_squares = jnp.linalg.lstsq(jnp.vstack([M, 1e3 * mass]), rhs)[0]
        galerkin = jnp.linalg.solve(
            jnp.vstack([(Psi.T @ M)[:-1], mass]), jnp.zeros(r_d).at[-1].set(1.0)
        )
        adjoint = adjoint_tested(M, Phi, mass)
        return jnp.array(
            [
                jnp.abs(Psi @ g @ s.ravel() / K - 1)
                for g in (least_squares, galerkin, adjoint)
            ]
        )

    e = jax.jit(jax.vmap(errors))(
        jnp.asarray(snap["test"]),
        jnp.asarray(snap["s_test"]),
        jnp.asarray(snap["K_test"]),
    )
    e = np.asarray(e).max(0)
    return {
        "least_squares": float(e[0]),
        "galerkin": float(e[1]),
        "adjoint_tested": float(e[2]),
    }


def applied(grid, theta, s, basis):
    """The distribution's transition under s applied to each column of basis."""
    forward = transition(grid, theta, s)
    shape = (grid.n_a, grid.n_z)
    return jax.vmap(lambda v: forward(v.reshape(shape)).ravel(), 1, 1)(basis)


def adjoint_tested(M, Phi, mass):
    """Coefficients g with Phi' M g = 0 and mass g = 1, of least norm."""
    # with as many conditions as coefficients, A A' is singular and the
    # solution is garbage without an error
    if Phi.shape[1] + 1 > M.shape[1]:
        raise ValueError(
            f"The distribution needs more basis vectors than the adjoint: got "
            f"{M.shape[1]} for the distribution and {Phi.shape[1]} for the adjoint."
        )
    A = jnp.vstack([Phi.T @ M, mass])
    rhs = jnp.zeros(A.shape[0]).at[-1].set(1.0)
    return A.T @ jnp.linalg.solve(A @ A.T, rhs)


# --------------------------------------------------------------------------------------
# Online
# --------------------------------------------------------------------------------------


class Basis(NamedTuple):
    U: jax.Array
    s_mean: jax.Array
    Psi: jax.Array
    Phi: jax.Array
    b0: jax.Array
    log_K_coef: jax.Array
    """Linear regression of log K on (1, theta) over the training draws: the
    starting guess."""


def build(snap, r_s, r_d, r_phi):
    n_train = len(snap["train"])
    U, s_mean = principal_directions(snap["s"], r_s, center=True)
    regressors = np.c_[np.ones(n_train), snap["train"]]
    return Basis(
        U=jnp.asarray(U),
        s_mean=jnp.asarray(s_mean),
        Psi=jnp.asarray(principal_directions(snap["D"], r_d)[0]),
        Phi=jnp.asarray(principal_directions(snap["phi"], r_phi)[0]),
        b0=jnp.asarray(
            U.T @ (snap["s"][:n_train].reshape(n_train, -1) - s_mean).mean(0)
        ),
        log_K_coef=jnp.asarray(
            np.linalg.lstsq(regressors, np.log(snap["K_train"]), rcond=None)[0]
        ),
    )


def policy(grid, basis, b):
    return (basis.s_mean + basis.U @ b).reshape(grid.n_a, grid.n_z)


def reduced_distribution(grid, basis, theta, s):
    M = applied(grid, theta, s, basis.Psi) - basis.Psi
    return basis.Psi @ adjoint_tested(M, basis.Phi, basis.Psi.sum(0)[None])


def solve(grid, basis, theta, steps=6, weight=10.0):
    """Gauss-Newton on (b, log K); returns K, the policy and the residual norms."""

    def policy_residual(x):
        s, K = policy(grid, basis, x[:-1]), jnp.exp(x[-1])
        _, s_new = egm_step(grid, marginal_value(grid, s, theta, K), theta, K)
        return (s_new - s).ravel()

    def savings(b):
        s = policy(grid, basis, b)
        return reduced_distribution(grid, basis, theta, s) @ s.ravel()

    def step(x, _):
        f = policy_residual(x)
        J = jax.jacfwd(policy_residual)(x)
        # the gradient of savings is one reverse pass through the distribution
        A, dA = jax.value_and_grad(savings)(x[:-1])
        K = jnp.exp(x[-1])
        f = jnp.append(f, weight * (A / K - 1))
        J = jnp.vstack([J, jnp.append(weight * dA / K, -weight * A / K)])
        return x + jnp.linalg.solve(J.T @ J, -J.T @ f), jnp.linalg.norm(f)

    x0 = jnp.append(basis.b0, basis.log_K_coef @ jnp.r_[1.0, theta])
    x, norms = jax.lax.scan(step, x0, None, length=steps)
    return jnp.exp(x[-1]), policy(grid, basis, x[:-1]), norms


def online(grid, snap, basis, batch):
    one = jax.jit(lambda th: solve(grid, basis, th))
    many = jax.jit(jax.vmap(lambda th: solve(grid, basis, th)))
    test = jnp.asarray(snap["test"])
    K, s, norms = many(test)

    def outputs(theta, K, s, D):
        c = grid.cash_on_hand(theta, K) - s
        return jnp.array([jnp.sum(D * s), jnp.sum(D * c), jnp.sum(D[0])])

    D = jax.vmap(lambda th, s: reduced_distribution(grid, basis, th, s))(test, s)
    D = D.reshape(-1, grid.n_a, grid.n_z)
    reduced = jax.vmap(outputs)(test, K, s, D)
    exact = jax.vmap(outputs)(
        test,
        jnp.asarray(snap["K_test"]),
        jnp.asarray(snap["s_test"]),
        jnp.asarray(snap["D_test"]),
    )
    error = np.asarray(jnp.abs(reduced / exact - 1)).max(0)

    one(test[0])[0].block_until_ready()
    times = []
    for theta in test:
        start = time.perf_counter()
        one(theta)[0].block_until_ready()
        times.append(time.perf_counter() - start)
    draws = jnp.asarray(np.resize(snap["test"], (batch, 3)))
    many(draws)[0].block_until_ready()
    start = time.perf_counter()
    many(draws)[0].block_until_ready()
    batch_seconds = time.perf_counter() - start

    return {
        "K_error": float(np.max(np.abs(np.asarray(K) / snap["K_test"] - 1))),
        "C_error": float(error[1]),
        "constrained_mass_error": float(error[2]),
        "policy_error": float(np.max(np.abs(np.asarray(s) - snap["s_test"]))),
        "residual_norms": [float(v) for v in np.asarray(norms).max(0)],
        "ms_per_draw": 1e3 * float(np.median(times)),
        "batch": batch,
        "ms_per_draw_batched": 1e3 * batch_seconds / batch,
    }


# --------------------------------------------------------------------------------------
# Sequence-space Jacobians
# --------------------------------------------------------------------------------------


def build_backward_basis(X, r):
    return jnp.asarray(
        principal_directions(X.swapaxes(0, 1).reshape(X.shape[1], -1).T, r)[0]
    )


def reduced_jacobians(grid, V, theta, K, s, D, T=PERIODS):
    """The fake-news algorithm with the backward iteration projected (Galerkin) on
    the basis V of Va's responses: Jacobians (2, T, T) of aggregate savings with
    respect to r and w at a steady state (K, s, D).

    The expectation vectors are computed in full: they cost T products with the
    transition of one vector. Reducing them too was tried: Galerkin on their
    recursion (centred by K, which makes it exact) errs by 2e-3 in the impulse
    response with 40 vectors; testing it with distribution changes propagated
    forward (as BPOD does) has a condition number of 6e8 and is unstable.
    """
    shape = (grid.n_a, grid.n_z)
    Va = marginal_value(grid, s, theta, K)
    news, propagate = linearized_egm(grid, theta, K, Va)
    change = distribution_change(grid, theta, s, D)

    # Va's response to news s periods ahead is V c_s, with c_s = A c_(s-1)
    dVa0, ds0 = jax.vmap(news)(jnp.eye(2)[0], jnp.eye(2)[1])
    AV, SV = jax.vmap(lambda v: propagate(v.reshape(shape)))(V.T)
    A = V.T @ AV.reshape(len(AV), -1).T
    c0 = dVa0.reshape(2, -1) @ V

    def backward(c, _):
        c = c @ A.T
        return c, c

    _, later = jax.lax.scan(backward, c0, None, length=T - 2)
    C = jnp.concatenate([c0[None], later])  # news at horizons 1, ..., T - 1
    curly_Y = jnp.concatenate(
        [
            jnp.sum(D * ds0, axis=(1, 2))[:, None],
            (C @ (SV.reshape(len(SV), -1) @ D.ravel())).T,
        ],
        axis=1,
    )
    # the distribution's changes: exact at horizon 0, in the span of Q after
    Q = jax.vmap(change)(SV).reshape(len(SV), -1)
    q0 = jax.vmap(change)(ds0).reshape(2, -1)

    expectation = jax.linear_transpose(transition(grid, theta, s), D)

    def forward(E, _):
        return expectation(E)[0], E

    _, E = jax.lax.scan(forward, s, None, length=T - 1)
    E = E.reshape(T - 1, -1)

    F = jnp.zeros((2, T, T))
    F = F.at[:, 0].set(curly_Y)
    F = F.at[:, 1:, 0].set((E @ q0.T).T)
    F = F.at[:, 1:, 1:].set(jnp.einsum("kv,sxv->xks", E @ Q.T, C))
    return accumulate(F)


def sequence_space(grid, snap, basis, method, approximate, batch):
    """Errors of the Jacobians and of capital's response to TFP on the test
    draws, against the full fake-news algorithm at the exact steady state, and
    times per draw. The pipeline is the reduced steady state, the Jacobians and
    the impulse response. With approximate Jacobians (`approximate`, a function
    of theta, K, s and D), the two sources of error are also shown apart:

    - approximate Jacobians at the exact steady state (their own error);
    - full Jacobians at the reduced steady state (the steady state's error).
    """
    test = jnp.asarray(snap["test"])
    K, s, D = (jnp.asarray(snap[k]) for k in ("K_test", "s_test", "D_test"))
    K_red, s_red, _ = jax.jit(jax.vmap(lambda th: solve(grid, basis, th)))(test)
    D_red = jax.vmap(lambda th, s: reduced_distribution(grid, basis, th, s))(
        test, s_red
    ).reshape(s.shape)
    J_ref = jnp.asarray(snap["J_test"])
    irf = jax.vmap(lambda J, K: impulse_response(J, K, TFP_PERSISTENCE, PERIODS))
    dK_ref = irf(J_ref, K)

    def errors(J, K):
        dK = irf(J, K)
        return {
            "jacobian": float(
                jnp.max(
                    jnp.abs(J - J_ref)
                    / jnp.max(jnp.abs(J_ref), axis=(2, 3), keepdims=True)
                )
            ),
            "impulse_response": float(
                jnp.max(
                    jnp.abs(dK - dK_ref)
                    / jnp.max(jnp.abs(dK_ref), axis=1, keepdims=True)
                )
            ),
        }

    Va_red = jax.vmap(lambda th, s, K: marginal_value(grid, s, th, K))(
        test, s_red, K_red
    )
    J_full_at_red = jnp.concatenate(
        [
            full_jacobians(*c)
            for c in chunks(grid, test, K_red, Va_red, s_red, D_red, size=5)
        ]
    )
    if approximate is None:
        out = {"error_pipeline": errors(J_full_at_red, K_red)}
    else:
        approx = jax.jit(jax.vmap(approximate))
        out = {
            "error_pipeline": errors(approx(test, K_red, s_red, D_red), K_red),
            f"error_{method}_jacobians_exact_steady_state": errors(
                approx(test, K, s, D), K
            ),
            "error_full_jacobians_reduced_steady_state": errors(J_full_at_red, K_red),
        }
    return out | timings(grid, snap, basis, method, approximate, batch)


def timings(grid, snap, basis, method, approximate, batch):
    """Milliseconds per draw of the full Jacobians, of the approximate ones if
    used, and of the pipeline. Anything with full Jacobians runs in batches of
    at most FULL_JACOBIAN_BATCH draws."""

    def jacobians_at(theta, K, s, D):
        if approximate is not None:
            return approximate(theta, K, s, D)
        Va = marginal_value(grid, s, theta, K)
        return jacobians(fake_news(grid, theta, K, Va, s, D, PERIODS))

    def pipeline(theta):
        K, s, _ = solve(grid, basis, theta)
        D = reduced_distribution(grid, basis, theta, s).reshape(s.shape)
        J = jacobians_at(theta, K, s, D)
        return impulse_response(J, K, TFP_PERSISTENCE, PERIODS)

    test = jnp.asarray(snap["test"])
    K, Va, s, D = (
        jnp.asarray(snap[k]) for k in ("K_test", "Va_test", "s_test", "D_test")
    )
    full_batch = min(batch, FULL_JACOBIAN_BATCH)
    runs = [
        (
            "full_jacobians",
            lambda *a: full_jacobians(grid, *a),
            (test, K, Va, s, D),
            full_batch,
        )
    ]
    if approximate is not None:
        approx = jax.jit(jax.vmap(jacobians_at))
        runs.append((f"{method}_jacobians", approx, (test, K, s, D), batch))
    runs.append(
        (
            "pipeline",
            jax.jit(jax.vmap(pipeline)),
            (test,),
            batch if approximate is not None else full_batch,
        )
    )
    return {f"ms_per_draw_{name}": per_draw(*run) for name, *run in runs}


def per_draw(fn, args, batch):
    """Milliseconds per draw: alone (median over draws) and in a batch."""
    first = [a[:1] for a in args]
    jax.block_until_ready(fn(*first))
    times = []
    for k in range(len(args[0])):
        one = [a[k : k + 1] for a in args]
        start = time.perf_counter()
        jax.block_until_ready(fn(*one))
        times.append(time.perf_counter() - start)
    many = [jnp.asarray(np.resize(a, (batch, *a.shape[1:]))) for a in args]
    jax.block_until_ready(fn(*many))
    start = time.perf_counter()
    jax.block_until_ready(fn(*many))
    return {
        "one": 1e3 * float(np.median(times)),
        "batched": 1e3 * (time.perf_counter() - start) / batch,
        "batch": batch,
    }


if __name__ == "__main__":
    main()
