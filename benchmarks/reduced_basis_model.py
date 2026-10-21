"""The Krusell-Smith economy of models.py, written out in JAX for the
reduced-basis benchmark, which needs single EGM steps, single transitions of
the distribution and their transposes as functions of the policy.

Parameters theta = (discount factor, cross-sectional sd of log income,
persistence of log income); everything else as in models.py. Arrays are
indexed (assets, income).
"""

from math import comb
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from models import SIZES, SSJ_Z

jax.config.update("jax_enable_x64", True)  # noqa: FBT003

ALPHA = 0.11
DELTA = 0.025


class Grid:
    def __init__(self, size: str, a_max: float = 200.0) -> None:
        self.n_a, self.n_z = SIZES[size]
        a = np.geomspace(0.25, a_max + 0.25, self.n_a) - 0.25
        a[0] = 0.0
        self.a = jnp.asarray(a)

    def income(self, theta):
        """Income levels (mean one) and transition matrix, by Rouwenhorst."""
        _, sd, rho = theta
        n = self.n_z
        half_width = jnp.sqrt(n - 1.0) * sd
        z = jnp.linspace(-half_width, half_width, n)
        p = (1 + rho) / 2
        Pi = jnp.array([[p, 1 - p], [1 - p, p]])
        for m in range(3, n + 1):
            zc, zr = jnp.zeros((m - 1, 1)), jnp.zeros((1, m))
            Pi = (
                p * jnp.block([[Pi, zc], [zr]])
                + (1 - p) * jnp.block([[zc, Pi], [zr]])
                + (1 - p) * jnp.block([[zr], [Pi, zc]])
                + p * jnp.block([[zr], [zc, Pi]])
            )
            Pi = Pi.at[1:-1].divide(2)
        stationary = jnp.asarray([comb(n - 1, k) for k in range(n)]) / 2 ** (n - 1)
        return jnp.exp(z) / (stationary @ jnp.exp(z)), Pi

    def cash_on_hand(self, theta, K):
        return self.resources(theta, *prices(K))

    def resources(self, theta, r, w):
        e, _ = self.income(theta)
        return (1 + r) * self.a[:, None] + w * e[None, :]


def prices(K, Z=0.0):
    r = ALPHA * SSJ_Z * jnp.exp(Z) * K ** (ALPHA - 1) - DELTA
    w = (1 - ALPHA) * SSJ_Z * jnp.exp(Z) * K**ALPHA
    return r, w


def marginal_value(grid, s, theta, K):
    """Va = (1 + r) u'(c) of the savings policy s (log utility)."""
    r, _ = prices(K)
    return (1 + r) / jnp.maximum(grid.cash_on_hand(theta, K) - s, 1e-10)


def egm_step(grid, Va, theta, K):
    """One EGM step from next period's Va: this period's Va and savings."""
    return egm_step_at(grid, Va, theta, *prices(K))


def egm_step_at(grid, Va, theta, r, w):
    """One EGM step at this period's prices r and w."""
    _, Pi = grid.income(theta)
    a = grid.a
    c_endo = 1 / (theta[0] * Va @ Pi.T)
    m_endo = c_endo + a[:, None]
    m = grid.resources(theta, r, w)
    s = jax.vmap(jnp.interp, in_axes=(1, 1, None), out_axes=1)(m, m_endo, a)
    # linear extrapolation above the endogenous grid, the borrowing limit below
    slope = (a[-1] - a[-2]) / (m_endo[-1] - m_endo[-2])
    s = jnp.where(m > m_endo[-1], a[-1] + slope * (m - m_endo[-1]), s)
    s = jnp.maximum(s, 0.0)
    return (1 + r) / (m - s), s


def transition(grid, theta, s):
    """The distribution's transition D -> D' under savings s (Young's lottery)."""
    _, Pi = grid.income(theta)
    a = grid.a
    i = jnp.clip(jnp.searchsorted(a, s, side="right") - 1, 0, grid.n_a - 2)
    weight = jnp.clip((a[i + 1] - s) / (a[i + 1] - a[i]), 0.0, 1.0)
    cols = jnp.arange(grid.n_z)[None, :]

    def forward(D):
        moved = jnp.zeros_like(D).at[i, cols].add(D * weight)
        moved = moved.at[i + 1, cols].add(D * (1 - weight))
        return moved @ Pi

    return forward


def _iterate(step, x0, tol, maxit):
    def cond(state):
        _, err, it = state
        return (err > tol) & (it < maxit)

    def body(state):
        x, _, it = state
        x_new = step(x)
        return x_new, jnp.max(jnp.abs(x_new - x)), it + 1

    return jax.lax.while_loop(cond, body, (x0, jnp.inf, 0))[0]


def solve_household(grid, theta, K, Va0=None, tol=1e-12):
    if Va0 is None:
        r, _ = prices(K)
        Va0 = (1 + r) / (0.1 * grid.cash_on_hand(theta, K) + 0.1)
    Va = _iterate(lambda V: egm_step(grid, V, theta, K)[0], Va0, tol, 5000)
    return Va, egm_step(grid, Va, theta, K)[1]


def stationary_distribution(grid, theta, s, D0=None, tol=1e-13):
    if D0 is None:
        D0 = jnp.full((grid.n_a, grid.n_z), 1 / (grid.n_a * grid.n_z))
    return _iterate(transition(grid, theta, s), D0, tol, 20_000)


def aggregate(grid, theta, K, Va0=None, D0=None):
    """Household savings A at capital K, and the household solution."""
    Va, s = solve_household(grid, theta, K, Va0)
    D = stationary_distribution(grid, theta, s, D0)
    return jnp.sum(D * s), Va, D, s


def solve_ge(grid, theta, K0=3.14, tol=1e-10, maxit=40):
    """Secant on K = A(K) with warm starts. Returns K, Va, D, s."""
    A, Va, D, _ = aggregate(grid, theta, K0)

    def cond(state):
        *_, f, it = state
        return (jnp.abs(f) > tol) & (it < maxit)

    def body(state):
        K_old, f_old, K, Va, D, _, it = state
        A, Va, D, _ = aggregate(grid, theta, K, Va, D)
        f = A - K
        K_new = jnp.where(jnp.abs(f) > tol, K - f * (K - K_old) / (f - f_old), K)
        return K, f, K_new, Va, D, f, it + 1

    state = (K0, A - K0, 1.01 * K0, Va, D, jnp.inf, 0)
    K = jax.lax.while_loop(cond, body, state)[2]
    _, Va, D, s = aggregate(grid, theta, K, Va, D)
    return K, Va, D, s


def poisson(grid, theta, s, D, tol=1e-12):
    """The adjoint of aggregate savings: phi - E[phi'] = s - K with D'phi = 0.

    phi is the sum over horizons of the expectation vectors E_t s - K of the
    sequence-space Jacobian, and K - K_hat = phi'(F D_hat - D_hat) for any
    D_hat of mass one.
    """
    forward = transition(grid, theta, s)
    expectation = jax.linear_transpose(forward, D)
    f = s - jnp.sum(D * s)

    def step(phi):
        phi = f + expectation(phi)[0]
        return phi - jnp.sum(D * phi)

    return _iterate(step, jnp.zeros_like(s), tol, 20_000)


# --------------------------------------------------------------------------------------
# Sequence-space Jacobians
# --------------------------------------------------------------------------------------

INPUTS = ("r", "w")
"""Inputs of the household block, in the order of the Jacobians' first axis."""


class FakeNews(NamedTuple):
    """The objects of the fake-news algorithm (Auclert et al. 2021) for aggregate
    savings A_t = D_t's_t, with respect to r and w; s indexes horizons."""

    curly_V: Array
    """Change of today's Va from news of an input s periods ahead, (2, T, n_a, n_z)."""

    curly_Y: Array
    """Change of today's A from that news, (2, T)."""

    curly_D: Array
    """Change of tomorrow's distribution from that news, (2, T, n_a, n_z)."""

    E: Array
    """Expectation vectors E_k = (F')^k s, k < T - 1, (T - 1, n_a, n_z)."""


def linearized_egm(grid, theta, K, Va):
    """The EGM step linearized at the steady state: its response to inputs (the
    news of this period) and to next period's Va."""
    r, w = prices(K)

    def at(V, r, w):
        return egm_step_at(grid, V, theta, r, w)

    def news(dr, dw):
        return jax.jvp(lambda r, w: at(Va, r, w), (r, w), (dr, dw))[1]

    def propagate(dVa):
        return jax.jvp(lambda V: at(V, r, w), (Va,), (dVa,))[1]

    return news, propagate


def distribution_change(grid, theta, s, D):
    """Tomorrow's distribution's change from a change ds of today's savings."""

    def change(ds):
        return jax.jvp(lambda s: transition(grid, theta, s)(D), (s,), (ds,))[1]

    return change


def fake_news(grid, theta, K, Va, s, D, T):
    news, propagate = linearized_egm(grid, theta, K, Va)
    dVa, ds = jax.vmap(news)(jnp.eye(2)[0], jnp.eye(2)[1])

    def backward(dVa, _):
        dVa_next, ds = jax.vmap(propagate)(dVa)
        return dVa_next, (dVa_next, ds)

    _, (dVa_rest, ds_rest) = jax.lax.scan(backward, dVa, None, length=T - 1)
    curly_V = jnp.concatenate([dVa[:, None], jnp.swapaxes(dVa_rest, 0, 1)], axis=1)
    ds = jnp.concatenate([ds[:, None], jnp.swapaxes(ds_rest, 0, 1)], axis=1)
    change = distribution_change(grid, theta, s, D)
    curly_D = jax.vmap(jax.vmap(change))(ds)

    expectation = jax.linear_transpose(transition(grid, theta, s), D)

    def forward(E, _):
        return expectation(E)[0], E

    _, E = jax.lax.scan(forward, s, None, length=T - 1)
    return FakeNews(curly_V, jnp.sum(D * ds, axis=(2, 3)), curly_D, E)


def jacobians(news):
    """Jacobians (2, T, T) of A_t with respect to the inputs at s."""
    F = jnp.concatenate(
        [news.curly_Y[:, None], jnp.einsum("kij,xsij->xks", news.E, news.curly_D)],
        axis=1,
    )
    return accumulate(F)


def accumulate(F):
    """J[t, s] = F[t, s] + J[t - 1, s - 1], over the last two axes: a cumulative
    sum along each diagonal of F. F is sheared so that its diagonals become
    columns, G[t, d] = F[t, t + d - (T - 1)] (zero outside F), summed with one
    `cumsum` over t, and sheared back; no sequential loop over the T rows."""
    T = F.shape[-1]
    t = jnp.arange(T)[:, None]
    diagonal = jnp.arange(2 * T - 1)[None, :] - (T - 1)  # s - t
    column = t + diagonal
    inside = (column >= 0) & (column < T)
    batch = F.shape[:-2]
    sheared = jnp.where(
        inside,
        jnp.take_along_axis(
            F, jnp.broadcast_to(jnp.clip(column, 0, T - 1), (*batch, T, 2 * T - 1)), -1
        ),
        0.0,
    )
    summed = jnp.cumsum(sheared, axis=-2)
    back = jnp.arange(T)[None, :] - t + (T - 1)  # the column of (t, s)
    return jnp.take_along_axis(summed, jnp.broadcast_to(back, (*batch, T, T)), -1)


def savings_path(grid, theta, Va, D, r_path, w_path):
    """A_t along price paths, from the steady state's Va after the last period
    and its distribution before the first: for checking the Jacobians."""

    def backward(V, prices_t):
        V, s = egm_step_at(grid, V, theta, *prices_t)
        return V, s

    _, s = jax.lax.scan(backward, Va, (r_path, w_path), reverse=True)

    def forward(D, s_t):
        return transition(grid, theta, s_t)(D), jnp.sum(D * s_t)

    return jax.lax.scan(forward, D, s)[1]


def impulse_response(J, K, rho, T):
    """Capital's response to a TFP shock Z_t = rho^t (log points), from the
    household Jacobians, with K_{t+1} = A_t and K_0 given."""
    dr, dw = jax.jacfwd(prices, argnums=(0, 1))(K, 0.0)
    J_K = J[0] * dr[0] + J[1] * dw[0]
    J_Z = J[0] * dr[1] + J[1] * dw[1]
    shift = jnp.eye(T, k=-1)
    z = rho ** jnp.arange(T)
    return jnp.linalg.solve(J_K @ shift - jnp.eye(T), -J_Z @ z)


def lowrank_jacobians(grid, theta, K, Va, s, D, T, rank, oversampling=10, chunk=25):
    """The Jacobians of `jacobians(fake_news(...))` with the expectation vectors
    compressed to `rank + oversampling` directions by a randomized range finder
    (Halko, Martinsson and Tropp 2011), streamed in chunks of horizons: the
    expectation vectors and the distribution changes are kept for one chunk at a
    time, so memory is O(N (rank + oversampling + chunk)) instead of O(N T), and
    their product costs O(T N rank) instead of O(T^2 N). Each chunk's
    distribution changes and projections are one batched operation, not one per
    horizon.

    The expectation vectors are centred by K, which no distribution change
    sees (they have zero mass). Two passes of their recursion: the first sketches
    them; the second, fused with the backward iteration, projects them on the
    orthonormal basis W of the sketch, and projects each chunk of distribution
    changes on W. The last chunk may run past T - 1 horizons; the extra ones are
    dropped.
    """
    m = rank + oversampling
    n_chunks = -(-(T - 1) // chunk)
    news, propagate = linearized_egm(grid, theta, K, Va)
    change = distribution_change(grid, theta, s, D)
    expectation = jax.linear_transpose(transition(grid, theta, s), D)
    mean = jnp.sum(D * s)

    def expectations(E):
        """The next chunk of expectation vectors, centred and flattened."""

        def step(E, _):
            return expectation(E)[0], (E - mean).ravel()

        return jax.lax.scan(step, E, None, length=chunk)

    def sketch(carry, omegas):
        E, Y = carry
        E, chunk_of_E = expectations(E)
        return (E, Y + chunk_of_E.T @ omegas), None

    omegas = jax.random.normal(jax.random.key(0), (n_chunks * chunk, m))
    omegas = omegas * (jnp.arange(n_chunks * chunk) < T - 1)[:, None]
    (_, Y), _ = jax.lax.scan(
        sketch, (s, jnp.zeros((s.size, m))), omegas.reshape(n_chunks, chunk, m)
    )
    W = jnp.linalg.qr(Y)[0]

    def project(ds):
        return jnp.sum(D * ds), W.T @ change(ds).ravel()

    dVa, ds = jax.vmap(news)(jnp.eye(2)[0], jnp.eye(2)[1])
    y0, g0 = jax.vmap(project)(ds)

    # one pass: the expectation vectors' coordinates in W, and the backward
    # iteration with each chunk of distribution changes projected on W
    def backward(dVa, _):
        return jax.vmap(propagate)(dVa)

    def step(carry, _):
        E, dVa = carry
        E, chunk_of_E = expectations(E)
        dVa, ds = jax.lax.scan(backward, dVa, None, length=chunk)
        return (E, dVa), (chunk_of_E @ W, jax.vmap(jax.vmap(project))(ds))

    _, (P, (y, g)) = jax.lax.scan(step, (s, dVa), None, length=n_chunks)
    P = P.reshape(-1, m)[: T - 1]
    y = y.reshape(-1, 2)[: T - 1]
    g = g.reshape(-1, 2, m)[: T - 1]
    curly_Y = jnp.concatenate([y0[:, None], y.T], axis=1)
    G = jnp.concatenate([g0[None], g])  # (T, 2, m): news at horizons 0, ..., T - 1
    F = jnp.concatenate([curly_Y[:, None], jnp.einsum("km,sxm->xks", P, G)], axis=1)
    return accumulate(F)
