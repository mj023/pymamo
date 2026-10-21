"""The two-asset HANK economy of Auclert, Bardoczy, Rognlie and Straub (2021,
"Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent
Models", Econometrica; SSJ below), written out in JAX. The household block
follows SSJ's `sequence_jacobian/hetblocks/hh_twoasset.py` (their appendix E)
step by step, including its interpolation and extrapolation conventions, so
that its steady state can be checked against SSJ's published test values.

Households hold liquid assets b >= 0 with return rb and illiquid assets a >= 0
with return ra, and pay the portfolio adjustment cost

    Psi(a', a) = chi1 / chi2 |a' - (1 + ra) a|^chi2 / ((1 + ra) a + chi0)^(chi2 - 1)

on changes of illiquid assets. Income is z e, with e a Rouwenhorst AR(1) of mean
one and z = (1 - tax) w N. Arrays are indexed (income, liquid, illiquid), and
`V_p` denotes the expectation over next period's income of next period's
marginal values, as in SSJ.
"""

from math import comb
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

jax.config.update("jax_enable_x64", True)  # noqa: FBT003

SIZES = {
    "ssj_test": (3, 10, 16, 4),
    "ssj": (3, 50, 70, 50),
}
"""(income states, liquid points, illiquid points, multiplier points): the
small grid of SSJ's example module and the paper's grid (also SSJ's test)."""

CALIBRATION = {
    "Y": 1.0,
    "N": 1.0,
    "K": 10.0,
    "r": 0.0125,
    "tot_wealth": 14.0,
    "delta": 0.02,
    "kappap": 0.1,
    "muw": 1.1,
    "Bh": 1.04,
    "Bg": 2.8,
    "G": 0.2,
    "eis": 0.5,
    "frisch": 1.0,
    "chi0": 0.25,
    "chi2": 2.0,
    "epsI": 4.0,
    "omega": 0.005,
    "kappaw": 0.1,
    "phi": 1.5,
    "rho_z": 0.966,
    "sigma_z": 0.92,
}
"""SSJ's calibration (their `two_asset.py`); beta and chi1 are calibrated."""

BMAX, AMAX, KMAX = 50.0, 4000.0, 1.0


def agrid(amax, n, amin=0.0):
    """SSJ's grid: equidistant in log(x - amin + 0.25)."""
    pivot = abs(amin) + 0.25
    grid = np.geomspace(amin + pivot, amax + pivot, n) - pivot
    grid[0] = amin
    return grid


class Grid:
    def __init__(self, size: str) -> None:
        self.n_z, self.n_b, self.n_a, self.n_k = SIZES[size]
        self.b = jnp.asarray(agrid(BMAX, self.n_b))
        self.a = jnp.asarray(agrid(AMAX, self.n_a))
        self.k = jnp.asarray(agrid(KMAX, self.n_k)[::-1].copy())

    def coordinates(self, axis, x):
        """`coordinates` of x on the liquid ("b") or illiquid ("a") grid in
        closed form: the grids are equidistant in log(x + 0.25)."""
        values, top, n = (
            (self.b, BMAX, self.n_b) if axis == "b" else (self.a, AMAX, self.n_a)
        )
        step = np.log((top + 0.25) / 0.25) / (n - 1)
        position = jnp.floor(jnp.log((x + 0.25) / 0.25) / step).astype(jnp.int32)
        i = jnp.clip(position, 0, n - 2)
        low, high = values[i], values[i + 1]
        return i, (high - x) / (high - low)

    @property
    def shape(self):
        return (self.n_z, self.n_b, self.n_a)

    def income(self, rho, sigma):
        """Rouwenhorst: income levels e (mean one), their stationary
        distribution (binomial, exactly) and the transition matrix."""
        n = self.n_z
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
        pi = jnp.asarray([comb(n - 1, k) for k in range(n)]) / 2 ** (n - 1)
        s = jnp.linspace(-1.0, 1.0, n)
        s = s * sigma / jnp.sqrt(pi @ s**2 - (pi @ s) ** 2)
        return jnp.exp(s) / (pi @ jnp.exp(s)), pi, Pi


class Household(NamedTuple):
    """The household block's parameters and inputs."""

    beta: Array
    eis: Array
    chi0: Array
    chi1: Array
    chi2: Array
    rb: Array
    ra: Array
    z: Array
    """Income levels (n_z,): (1 - tax) w N e."""


# --------------------------------------------------------------------------------------
# Interpolation, as in SSJ
# --------------------------------------------------------------------------------------


def coordinates(x, xq):
    """Brackets of the query points xq in the ascending data x, along the last
    axis (x (..., n), xq (..., m)): xq = pi x[i] + (1 - pi) x[i + 1], with
    linear extrapolation beyond x's ends (SSJ's `interpolate_coord`, and
    `interpolate_coord_robust` for unsorted xq). Each query is compared with
    all of x at once, which is fast for the short axes here (n of 50 to 70)
    and costs n m comparisons; on the fixed grids `Grid.coordinates` needs
    none."""
    n = x.shape[-1]
    i = jnp.clip(jnp.sum(x[..., None, :] < xq[..., :, None], axis=-1) - 1, 0, n - 2)
    low = jnp.take_along_axis(x, i, axis=-1)
    high = jnp.take_along_axis(x, i + 1, axis=-1)
    return i, (high - xq) / (high - low)


def apply(i, pi, y):
    """pi y[i] + (1 - pi) y[i + 1] along the last axis (SSJ's `apply_coord`)."""
    y = jnp.broadcast_to(y, (*i.shape[:-1], y.shape[-1]))
    return pi * jnp.take_along_axis(y, i, axis=-1) + (1 - pi) * jnp.take_along_axis(
        y, i + 1, axis=-1
    )


def crossing(lhs, a_grid, ra, chi0, chi1, chi2):
    """For lhs (..., n) on the a' grid, for each a_j the bracket i and weight
    pi where lhs = 1 + Psi1(a', a_j) by linear interpolation in a' (SSJ's
    `lhs_equals_rhs_interpolate` with rhs = 1 + Psi1 on the (a', a) grid): i = 0
    and pi = 1 if lhs < rhs already at i = 0, extrapolation from the last two
    points if lhs >= rhs everywhere, and the solution made increasing in j.

    Without forming rhs on the grid: Psi1(a'_i, a) falls strictly with a, so
    lhs_i < 1 + Psi1(a'_i, a) exactly when a < a*_i, the a at which they are
    equal, (a'_i - s chi0) / ((1 + ra) (1 + s)) with s = sign(y) |y|^(1 / (chi2 -
    1)) and y = (lhs_i - 1) / chi1 (and no such a, so always, if 1 + s <= 0).
    Psi1 is then needed at the two bracketing points only."""
    n = a_grid.shape[0]
    y = (lhs - 1) / chi1
    s = jnp.sign(y) * power(jnp.abs(y), 1 / (chi2 - 1))
    threshold = jnp.where(
        1 + s > 0, (a_grid - s * chi0) / ((1 + ra) * (1 + s)), jnp.inf
    )
    below = a_grid < threshold[..., :, None]  # (..., n, m): lhs_i < rhs_ij
    first = jnp.where(jnp.any(below, axis=-2), jnp.argmax(below, axis=-2), n - 1)
    first = jax.lax.cummax(first, axis=first.ndim - 1)
    lower_index = jnp.maximum(first - 1, 0)

    def excess(i):
        """rhs - lhs at (i_j, j)."""
        psi1 = adjustment_cost(a_grid[i], a_grid, ra, chi0, chi1, chi2)[1]
        return 1 + psi1 - jnp.take_along_axis(lhs, i, axis=-1)

    upper, lower = excess(first), excess(lower_index)
    pi = jnp.where(first == 0, 1.0, upper / (upper - lower))
    return lower_index, pi


# --------------------------------------------------------------------------------------
# The household's problem
# --------------------------------------------------------------------------------------


def power(x, p):
    """x ** p, without XLA's float64 `power` where p is a constant multiple of
    1/2: XLA only simplifies p = 1 and p = 2, and on this GPU a float64 power
    costs about 13 times a multiplication, square root or reciprocal square
    root. Traced p falls back to `power`."""
    if isinstance(p, (int, float)) and float(2 * p).is_integer():
        doubled = round(2 * p)
        if doubled % 2 == 0:
            return jax.lax.integer_pow(x, doubled // 2)
        root = jax.lax.sqrt(x) if doubled > 0 else jax.lax.rsqrt(x)
        return root * jax.lax.integer_pow(
            x, (doubled - (1 if doubled > 0 else -1)) // 2
        )
    return x**p


def adjustment_cost(ap, a, ra, chi0, chi1, chi2):
    """Psi(a', a) and its derivatives with respect to a' and a."""
    with_return = (1 + ra) * a
    change = ap - with_return
    denominator = with_return + chi0
    core = power(jnp.abs(change) / denominator, chi2 - 1)
    psi = chi1 / chi2 * jnp.abs(change) * core
    psi1 = chi1 * jnp.sign(change) * core
    psi2 = -(1 + ra) * (psi1 + (chi2 - 1) * psi / denominator)
    return psi, psi1, psi2


class Policies(NamedTuple):
    Va: Array
    Vb: Array
    a: Array
    b: Array
    c: Array
    uc: Array
    psi: Array


def egm_step(grid, Va_p, Vb_p, hh):
    """One backward step from the expected marginal values Va_p, Vb_p (SSJ's
    `hh`, steps 2 to 7)."""
    a_grid, b_grid, k_grid = grid.a, grid.b, grid.k
    z = hh.z[:, None, None]
    # step 2: Wb(z, b', a') and Wa(z, b', a')
    Wb = hh.beta * Vb_p
    Wa = hh.beta * Va_p
    W_ratio = Wa / Wb

    # step 3: a'(z, b', a) unconstrained, where W_ratio = 1 + Psi1
    i, pi = crossing(W_ratio, a_grid, hh.ra, hh.chi0, hh.chi1, hh.chi2)
    a_endo_unc = apply(i, pi, a_grid)
    c_endo_unc = power(apply(i, pi, Wb), -hh.eis)

    # step 4: b(z, b', a) from the budget constraint, then b'(z, b, a), a'(z, b, a)
    b_endo = (
        c_endo_unc
        + a_endo_unc
        - z
        + b_grid[None, :, None]
        - (1 + hh.ra) * a_grid
        + adjustment_cost(a_endo_unc, a_grid, hh.ra, hh.chi0, hh.chi1, hh.chi2)[0]
    ) / (1 + hh.rb)
    i, pi = coordinates(
        b_endo.swapaxes(1, 2), jnp.broadcast_to(b_grid, (*grid.shape[::2], grid.n_b))
    )
    a_unc = apply(i, pi, a_endo_unc.swapaxes(1, 2)).swapaxes(1, 2)
    b_unc = apply(i, pi, b_grid).swapaxes(1, 2)

    # step 5: a'(z, kappa, a) constrained (b' = 0), with multiplier kappa
    lhs = W_ratio[:, 0:1, :] / (1 + k_grid[None, :, None])
    i, pi = crossing(lhs, a_grid, hh.ra, hh.chi0, hh.chi1, hh.chi2)
    a_endo_con = apply(i, pi, a_grid)
    c_endo_con = power(1 + k_grid[None, :, None], -hh.eis) * power(
        apply(i, pi, Wb[:, 0:1, :]), -hh.eis
    )

    # step 6: b(z, kappa, a), then a'(z, b, a) constrained
    b_endo = (
        c_endo_con
        + a_endo_con
        - z
        + b_grid[0]
        - (1 + hh.ra) * a_grid
        + adjustment_cost(a_endo_con, a_grid, hh.ra, hh.chi0, hh.chi1, hh.chi2)[0]
    ) / (1 + hh.rb)
    i, pi = coordinates(
        b_endo.swapaxes(1, 2), jnp.broadcast_to(b_grid, (*grid.shape[::2], grid.n_b))
    )
    a_con = apply(i, pi, a_endo_con.swapaxes(1, 2)).swapaxes(1, 2)

    # step 7: combine, then consumption and the envelope conditions
    constrained = b_unc <= b_grid[0]
    b = jnp.where(constrained, b_grid[0], b_unc)
    a = jnp.where(constrained, a_con, a_unc)
    psi, _, psi2 = adjustment_cost(a, a_grid, hh.ra, hh.chi0, hh.chi1, hh.chi2)
    c = z + (1 + hh.rb) * b_grid[None, :, None] + (1 + hh.ra) * a_grid - psi - a - b
    uc = power(c, -1 / hh.eis)
    return Policies((1 + hh.ra - psi2) * uc, (1 + hh.rb) * uc, a, b, c, uc, psi)


def expectation(Pi, V):
    """Expectation over next period's income: (Pi V)[z] = sum_z' Pi[z, z'] V[z']."""
    return jnp.einsum("zw,wba->zba", Pi, V)


def initial_marginal_values(grid, eis):
    """SSJ's `hh_init`."""
    b, a = grid.b[:, None], grid.a[None, :]
    ones = jnp.ones((grid.n_z, 1, 1))
    Va = power(0.6 + 1.1 * b + a, -1 / eis) * ones
    Vb = power(0.5 + b + 1.2 * a, -1 / eis) * ones
    return Va, Vb


STEPS_PER_CHECK = 10
"""Iterations per convergence check of the steady state's loops."""


def _iterate(step, x0, distance, tol, maxit, every=None):
    """Iterate step from x0 until distance between consecutive iterates is at
    most tol, checking every `every` iterations (STEPS_PER_CHECK by default):
    those are one unrolled loop body, so the GPU runs them without a round
    trip to the host for the loop's condition, and XLA can fuse across them.
    Up to every - 1 iterations more than needed."""
    every = STEPS_PER_CHECK if every is None else every

    def cond(state):
        _, err, it = state
        return (err > tol) & (it < maxit)

    def body(state):
        x, _, it = state
        x = jax.lax.fori_loop(0, every - 1, lambda _, x: step(x), x, unroll=True)
        x_new = step(x)
        return x_new, distance(x_new, x), it + every

    return jax.lax.while_loop(cond, body, (x0, jnp.inf, 0))


def solve_household(grid, hh, Pi, V0=None, tol=1e-12, maxit=20_000):
    """The steady state's marginal values and policies, by backward iteration
    until the policies change by less than tol."""
    if V0 is None:
        V0 = initial_marginal_values(grid, hh.eis)

    def step(state):
        Va, Vb, _, _ = state
        out = egm_step(grid, expectation(Pi, Va), expectation(Pi, Vb), hh)
        return out.Va, out.Vb, out.a, out.b

    def distance(new, old):
        return jnp.maximum(
            jnp.max(jnp.abs(new[2] - old[2])), jnp.max(jnp.abs(new[3] - old[3]))
        )

    zeros = jnp.zeros(grid.shape)
    (Va, Vb, _, _), _, iterations = _iterate(
        step, (*V0, zeros, zeros), distance, tol, maxit
    )
    policies = egm_step(grid, expectation(Pi, Va), expectation(Pi, Vb), hh)
    return policies, iterations


def transition(grid, Pi, b, a):
    """D -> D': the lottery of the policies (b, a) over the (b, a) grid, then
    the income transition. D is after this period's income draw."""
    ib, pb = grid.coordinates("b", b)
    ia, pa = grid.coordinates("a", a)
    zs = jnp.broadcast_to(jnp.arange(grid.n_z)[:, None, None], grid.shape)

    def forward(D):
        moved = jnp.zeros_like(D)
        moved = moved.at[zs, ib, ia].add(D * pb * pa)
        moved = moved.at[zs, ib + 1, ia].add(D * (1 - pb) * pa)
        moved = moved.at[zs, ib, ia + 1].add(D * pb * (1 - pa))
        moved = moved.at[zs, ib + 1, ia + 1].add(D * (1 - pb) * (1 - pa))
        return jnp.einsum("zw,zba->wba", Pi, moved)

    return forward


def stationary_distribution(grid, Pi, pi, b, a, D0=None, tol=1e-13, maxit=100_000):
    if D0 is None:
        D0 = pi[:, None, None] * jnp.full(grid.shape[1:], 1 / (grid.n_b * grid.n_a))
    D, _, iterations = _iterate(
        transition(grid, Pi, b, a),
        D0,
        lambda new, old: jnp.max(jnp.abs(new - old)),
        tol,
        maxit,
    )
    return D, iterations


def aggregates(D, policies, e):
    return {
        "A": jnp.sum(D * policies.a),
        "B": jnp.sum(D * policies.b),
        "C": jnp.sum(D * policies.c),
        "UCE": jnp.sum(D * e[:, None, None] * policies.uc),
        "CHI": jnp.sum(D * policies.psi),
    }


# --------------------------------------------------------------------------------------
# General equilibrium in the steady state
# --------------------------------------------------------------------------------------


def firm_constants(calibration=CALIBRATION):
    """SSJ's analytical calibration (`partial_ss`) at their targets: the markup,
    the capital share and TFP that give r, K, Y and total wealth p + Bg."""
    c = calibration
    p = c["tot_wealth"] - c["Bg"]
    mc = 1 - c["r"] * (p - c["K"]) / c["Y"]
    alpha = (c["r"] + c["delta"]) * c["K"] / c["Y"] / mc
    Z = c["Y"] * c["K"] ** (-alpha) * c["N"] ** (alpha - 1)
    return {"mup": 1 / mc, "alpha": alpha, "Z": Z}


FIRMS = firm_constants()


class Theta(NamedTuple):
    """The parameters that move the steady state, estimated."""

    beta: Array
    chi1: Array
    sigma_z: Array


def prices(r, calibration=CALIBRATION, firms=FIRMS):
    """The steady state's aggregates other than households' at real rate r,
    with N = 1, zero inflation and Q = 1: capital from the valuation equation,
    output, the wage, dividends, the equity price p = div / r, the tax rate,
    the two returns and households' income scale (1 - tax) w N."""
    c, f = calibration, firms
    N, delta, mc = c["N"], c["delta"], 1 / f["mup"]
    K = N * (f["alpha"] * f["Z"] * mc / (r + delta)) ** (1 / (1 - f["alpha"]))
    Y = f["Z"] * K ** f["alpha"] * N ** (1 - f["alpha"])
    w = mc * (1 - f["alpha"]) * Y / N
    div = Y - w * N - delta * K
    tax = (r * c["Bg"] + c["G"]) / (w * N)
    return {
        "K": K,
        "Y": Y,
        "w": w,
        "mc": mc,
        "div": div,
        "p": div / r,
        "tax": tax,
        "I": delta * K,
        "ra": r,
        "rb": r - c["omega"],
        "income": (1 - tax) * w * N,
    }


def household_at(grid, theta, r, calibration=CALIBRATION):
    """The Household inputs at real rate r, and the income process."""
    c = calibration
    e, pi, Pi = grid.income(c["rho_z"], theta.sigma_z)
    agg = prices(r, calibration)
    hh = Household(
        beta=theta.beta,
        eis=c["eis"],
        chi0=c["chi0"],
        chi1=theta.chi1,
        chi2=c["chi2"],
        rb=agg["rb"],
        ra=agg["ra"],
        z=agg["income"] * e,
    )
    return hh, e, pi, Pi, agg


def steady_state_at(grid, theta, r, V0=None, D0=None):
    """Households' steady state at real rate r: policies, distribution,
    aggregates, and the asset market's excess supply A + B - p - Bg."""
    hh, e, pi, Pi, agg = household_at(grid, theta, r)
    policies, _ = solve_household(grid, hh, Pi, V0)
    D, _ = stationary_distribution(grid, Pi, pi, policies.b, policies.a, D0)
    out = aggregates(D, policies, e) | agg
    out["asset_mkt"] = out["A"] + out["B"] - out["p"] - CALIBRATION["Bg"]
    return policies, D, out


def solve_ge(grid, theta, r0=0.0125, r1=0.0126, tol=1e-10, maxit=30):
    """The steady state: the real rate that clears the asset market, by the
    secant method, each household solve starting from the last one's
    marginal values and distribution. vmappable."""

    def excess(r, V0, D0):
        policies, D, out = steady_state_at(grid, theta, r, V0, D0)
        return out["asset_mkt"], (policies.Va, policies.Vb), D

    f0, V, D = excess(r0, None, None)
    f1, V, D = excess(r1, V, D)

    def cond(state):
        *_, f1, _, _, it = state
        return (jnp.abs(f1) > tol) & (it < maxit)

    def body(state):
        r0, r1, f0, f1, V, D, it = state
        r2 = r1 - f1 * (r1 - r0) / (f1 - f0)
        f2, V, D = excess(r2, V, D)
        return r1, r2, f1, f2, V, D, it + 1

    _, r, _, _, V, D, _ = jax.lax.while_loop(cond, body, (r0, r1, f0, f1, V, D, 0))
    return (*steady_state_at(grid, theta, r, V, D), r)


def labor_disutility(out, calibration=CALIBRATION):
    """vphi such that the wage Phillips curve holds at N = 1 (SSJ's `union_ss`)."""
    c = calibration
    return (
        (1 - out["tax"])
        * out["w"]
        * out["UCE"]
        / c["muw"]
        / c["N"] ** (1 + 1 / c["frisch"])
    )


def goods_market(out, calibration=CALIBRATION):
    """C + I + G + CHI + omega B - Y, zero by Walras' law."""
    c = calibration
    return out["C"] + out["I"] + c["G"] + out["CHI"] + c["omega"] * out["B"] - out["Y"]


CALIBRATED = Theta(beta=0.9762739039313334, chi1=6.416418442564316, sigma_z=0.92)
"""beta and chi1 calibrated as SSJ do (r = 0.0125 and B = 1.04, on the "ssj"
grid), with SSJ's income risk."""


# --------------------------------------------------------------------------------------
# Sequence space: the household block's Jacobians
# --------------------------------------------------------------------------------------

INPUTS = ("ra", "rb", "income")
"""Inputs of the household block, in the order of the Jacobians' second axis;
income is the scale (1 - tax) w N of incomes z = income e."""

OUTPUTS = ("A", "B", "C", "UCE", "CHI")
"""Outputs, in the order of the Jacobians' first axis."""

CHUNK = 25
"""Horizons of the backward iteration per chunk, at most."""


def outcomes(policies, e):
    """The individual outcomes that OUTPUTS aggregate, (5, n_z, n_b, n_a)."""
    return jnp.stack(
        [
            policies.a,
            policies.b,
            policies.c,
            e[:, None, None] * policies.uc,
            policies.psi,
        ]
    )


def household_step(grid, theta, r):
    """The steady state's household inputs x0 = (ra, rb, income), and the EGM
    step as a function of expected marginal values and inputs."""
    hh, e, _, Pi, agg = household_at(grid, theta, r)
    x0 = jnp.stack([hh.ra, hh.rb, agg["income"]])

    def step(V_p, x):
        return egm_step(grid, *V_p, hh._replace(ra=x[0], rb=x[1], z=x[2] * e))

    return step, x0, e, Pi


def household_jacobians(grid, theta, r, policies, D, T):
    """Jacobians (5, 3, T, T) of OUTPUTS at t with respect to INPUTS at s, by
    the fake-news algorithm: the EGM step linearized once, the distribution
    change premultiplied into the expectation vectors (F[t, s] = Ẽ_(t-1)' (db,
    da)_s), and the backward iteration in chunks of at most CHUNK horizons."""
    step, x0, e, Pi = household_step(grid, theta, r)
    V_p = (expectation(Pi, policies.Va), expectation(Pi, policies.Vb))
    _, propagate = jax.linearize(lambda V: step(V, x0), V_p)

    # premultiplied expectation vectors, (5, T - 1, 2 N): Γ'E_k for each output
    forward = transition(grid, Pi, policies.b, policies.a)
    expectation_t = jax.linear_transpose(forward, D)
    _, change = jax.linearize(
        lambda b, a: transition(grid, Pi, b, a)(D), policies.b, policies.a
    )
    change_t = jax.linear_transpose(change, policies.b, policies.a)

    def premultiplied(E):
        return jnp.concatenate([x.ravel() for x in change_t(E)])

    def forward_step(E, _):
        return jax.vmap(lambda E: expectation_t(E)[0])(E), jax.vmap(premultiplied)(E)

    _, tilde = jax.lax.scan(forward_step, outcomes(policies, e), None, length=T - 1)
    tilde = tilde.swapaxes(0, 1)

    def news(dx):
        return jax.jvp(lambda x: step(V_p, x), (x0,), (dx,))[1]

    d0 = jax.vmap(news)(jnp.eye(3))

    def backward(d, _):
        d = jax.vmap(
            lambda Va, Vb: propagate((expectation(Pi, Va), expectation(Pi, Vb)))
        )(d.Va, d.Vb)
        return d, d

    def chunk_step(d, _):
        d, ds = jax.lax.scan(backward, d, None, length=chunk)
        today, later = jax.vmap(products_inputs)(ds)
        return d, (today, later)

    def products_inputs(d):
        today = jax.vmap(lambda d: jnp.sum(D * outcomes(d, e), axis=(1, 2, 3)))(d)
        policy = jnp.concatenate([d.b.reshape(3, -1), d.a.reshape(3, -1)], axis=-1)
        return today.T, jnp.einsum("otn,xn->oxt", tilde, policy)

    n_chunks = -(-(T - 1) // CHUNK)
    chunk = -(-(T - 1) // n_chunks)
    y0, f0 = products_inputs(d0)
    _, (y, f) = jax.lax.scan(chunk_step, d0, None, length=n_chunks)
    y = y.reshape(-1, 5, 3)[: T - 1]  # horizons 1, ..., T - 1
    f = f.reshape(-1, 5, 3, T - 1)[: T - 1]
    curly_Y = jnp.concatenate([y0[None], y]).transpose(1, 2, 0)  # (5, 3, T)
    rest = jnp.concatenate([f0[None], f]).transpose(1, 2, 3, 0)  # (5, 3, T - 1, T)
    F = jnp.concatenate([curly_Y[:, :, None], rest], axis=2)
    return accumulate(F)


def accumulate(F):
    """J[t, s] = F[t, s] + J[t - 1, s - 1], over the last two axes: a cumulative
    sum along each diagonal of F. F is sheared so that its diagonals become
    columns, G[t, d] = F[t, t + d - (T - 1)] (zero outside F), summed with one
    `cumsum` over t, and sheared back; no sequential loop over the T rows."""
    T = F.shape[-1]
    t = jnp.arange(T)[:, None]
    column = t + jnp.arange(2 * T - 1)[None, :] - (T - 1)
    inside = (column >= 0) & (column < T)
    batch = F.shape[:-2]
    index = jnp.broadcast_to(jnp.clip(column, 0, T - 1), (*batch, T, 2 * T - 1))
    sheared = jnp.where(inside, jnp.take_along_axis(F, index, -1), 0.0)
    summed = jnp.cumsum(sheared, axis=-2)
    back = jnp.broadcast_to(jnp.arange(T)[None, :] - t + (T - 1), (*batch, T, T))
    return jnp.take_along_axis(summed, back, -1)


def household_path(grid, theta, r, policies, D, x):
    """OUTPUTS along paths x (3, T) of INPUTS, from the steady state's marginal
    values after the last period and its distribution before the first: for
    checking the Jacobians."""
    step, _, e, Pi = household_step(grid, theta, r)

    def backward(V, x_t):
        out = step((expectation(Pi, V[0]), expectation(Pi, V[1])), x_t)
        return (out.Va, out.Vb), out

    _, path = jax.lax.scan(backward, (policies.Va, policies.Vb), x.T, reverse=True)

    def forward_step(D, t):
        pol = jax.tree.map(lambda p: p[t], path)
        out = jnp.sum(D * outcomes(pol, e), axis=(1, 2, 3))
        return transition(grid, Pi, pol.b, pol.a)(D), out

    return jax.lax.scan(forward_step, D, jnp.arange(x.shape[1]))[1].T


# --------------------------------------------------------------------------------------
# Sequence space: the model
# --------------------------------------------------------------------------------------

UNKNOWNS = ("r", "w", "Y", "pi", "p", "K", "Q")
"""Paths solved for. SSJ solve for (r, w, Y), with (pi, p, K, Q) inside solved
blocks; here all are unknowns of one linear system."""

TARGETS = ("asset_mkt", "fisher", "wnkpc", "nkpc", "equity", "inv", "val")
EXOGENOUS = ("rstar", "Z", "G")

DYNAMICS = {"kappap": 0.1, "kappaw": 0.1, "phi": 1.5, "epsI": 4.0}
"""SSJ's calibration of the parameters that move only the dynamics."""


def steady_state_values(theta, r, out, calibration=CALIBRATION, firms=FIRMS):
    """The aggregates the model's equations need, at the steady state."""
    agg = prices(r, calibration, firms)
    return agg | {
        "r": r,
        "N": calibration["N"],
        "Q": 1.0,
        "pi": 0.0,
        "i": r,
        "rstar": r,
        "Z": firms["Z"],
        "G": calibration["G"],
        "beta": theta.beta,
        "vphi": labor_disutility(out, calibration),
        "A": out["A"],
        "B": out["B"],
        "C": out["C"],
        "UCE": out["UCE"],
        "CHI": out["CHI"],
    }


def residuals(
    U, X, ss, household, dynamics=DYNAMICS, calibration=CALIBRATION, firms=FIRMS
):
    """The targets (7, T) along paths U (7, T) of UNKNOWNS and X (3, T) of
    EXOGENOUS, in levels, from and back to the steady state ss. household maps
    paths (3, T) of INPUTS to paths (5, T) of OUTPUTS (its Jacobians, or the
    nonlinear household)."""
    c, f, d = calibration, firms, dynamics
    r, w, Y, pi, p, K, Q = U
    rstar, Z, G = X
    alpha, delta, mup, epsI = f["alpha"], c["delta"], f["mup"], d["epsI"]

    def lag(x, name):
        return jnp.concatenate([jnp.asarray(ss[name])[None], x[:-1]])

    def lead(x, name):
        return jnp.concatenate([x[1:], jnp.asarray(ss[name])[None]])

    K_lag = lag(K, "K")
    N = (Y / Z / K_lag**alpha) ** (1 / (1 - alpha))
    mc = w * N / (1 - alpha) / Y
    N_lead = lead(N, "N")
    mc_lead = lead(mc, "mc")
    inv = (K / K_lag - 1) / (delta * epsI) + 1 - Q
    growth = lead(K, "K") / K
    val = (
        alpha * lead(Z, "Z") * (N_lead / K) ** (1 - alpha) * mc_lead
        - (growth - (1 - delta) + (growth - 1) ** 2 / (2 * delta * epsI))
        + growth * lead(Q, "Q")
        - (1 + lead(r, "r")) * Q
    )
    nkpc = (
        d["kappap"] * (mc - 1 / mup)
        + lead(Y, "Y") / Y * jnp.log(1 + lead(pi, "pi")) / (1 + lead(r, "r"))
        - jnp.log(1 + pi)
    )
    psip = mup / (mup - 1) / 2 / d["kappap"] * jnp.log(1 + pi) ** 2 * Y
    investment = (
        K - (1 - delta) * K_lag + K_lag * (K / K_lag - 1) ** 2 / (2 * delta * epsI)
    )
    div = Y - w * N - investment - psip
    equity = lead(div, "div") + lead(p, "p") - p * (1 + lead(r, "r"))
    i = rstar + d["phi"] * pi
    tax = (r * c["Bg"] + G) / (w * N)
    rb = r - c["omega"]
    # the illiquid fund holds equity and the government bonds households do not
    # hold directly, in steady-state proportions: pshare = p / A_ss
    ra = (div + p) / ss["A"] + (1 - lag(p, "p") / ss["A"]) * (1 + r) - 1
    fisher = 1 + lag(i, "i") - (1 + r) * (1 + pi)
    piw = (1 + pi) * w / lag(w, "w") - 1
    A, B, _, UCE, _ = household(jnp.stack([ra, rb, (1 - tax) * w * N]))
    wnkpc = (
        d["kappaw"]
        * (ss["vphi"] * N ** (1 + 1 / c["frisch"]) - (1 - tax) * w * N * UCE / c["muw"])
        + ss["beta"] * jnp.log(1 + lead(piw, "pi"))
        - jnp.log(1 + piw)
    )
    asset_mkt = p + c["Bg"] - A - B
    return jnp.stack([asset_mkt, fisher, wnkpc, nkpc, equity, inv, val])


def steady_state_paths(ss, T):
    U = jnp.stack([jnp.full(T, ss[k]) for k in UNKNOWNS])
    X = jnp.stack([jnp.full(T, ss[k]) for k in EXOGENOUS])
    x = jnp.stack([jnp.full(T, ss[k]) for k in INPUTS])
    y = jnp.stack([jnp.full(T, ss[k]) for k in OUTPUTS])
    return U, X, x, y


def linear_household(J, x_ss, y_ss):
    """The household block linearized: OUTPUTS = y_ss + J (INPUTS - x_ss)."""

    def household(x):
        return y_ss + jnp.einsum("oxts,xs->ot", J, x - x_ss)

    return household


def general_equilibrium(J, ss, T, dynamics=DYNAMICS):
    """The unknowns' responses to the exogenous paths, G_U (7, T, 3, T):
    -H_U^(-1) H_X, with H_U (7T x 7T) and H_X by forward-mode differentiation
    of `residuals` with the household linearized."""
    U, X, x_ss, y_ss = steady_state_paths(ss, T)
    household = linear_household(J, x_ss, y_ss)

    def H(U, X):
        return residuals(U, X, ss, household, dynamics)

    H_U = jax.jacfwd(H, argnums=0)(U, X).reshape(7 * T, 7 * T)
    H_X = jax.jacfwd(H, argnums=1)(U, X).reshape(7 * T, 3 * T)
    return (-jnp.linalg.solve(H_U, H_X)).reshape(7, T, 3, T)
