"""The reduction of Bayer and Luetticke (2020), with the selection criterion of
Bayer, Born and Luetticke (2024).

Bayer and Luetticke, "Solving discrete time heterogeneous agent models with
aggregate risk and many idiosyncratic states by perturbation", Quantitative
Economics 11 (2020); Bayer, Born and Luetticke, "Shocks, frictions, and
inequality in US business cycles", American Economic Review 114 (2024).

"""

import dataclasses
import functools
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.fft import dctn, idct

from pymamo.reduction._core import (
    BlockReduction,
    Layout,
    Projection,
    ReductionProblem,
    as_partial,
)

_EMPTY = 1e-100
"""Mass below which a pair of asset cells counts as empty."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class BayerLuetticke:
    """Reduce each agent block as Bayer and Luetticke (2020) do.

    - **Backward variable.** Its log (or its level, if it is not positive)
      moves through a few coefficients of its two-dimensional discrete cosine
      transform (DCT) over assets and income, around the steady state. The
      coefficients are those that make up most of the steady state's DCT
      energy, plus those that make up most of its response to a permanent
      change in each aggregate variable (the criterion of Bayer, Born and
      Luetticke, 2024). The rows are the DCT of the relative residuals at the
      same coefficients.
    - **Distribution.** The copula of assets and income stays at the steady
      state; only the asset marginal moves, so the income marginal stays
      fixed. The coefficients are the deviations of the asset CDF on the grid
      (or on `marginal_points` knots, interpolated linearly), and the rows are
      the residuals of the asset CDF.

    """

    backward_tol: float = 1e-6
    """Share of the energy (sum of squared DCT coefficients) of the transformed
    steady-state backward variable the kept coefficients may leave out; 0 keeps
    all of them."""

    response_tol: float | None = 1e-6
    """The same share for the response to each aggregate variable; None skips
    this criterion."""

    marginal_points: int | None = None
    """Number of knots on which the asset CDF moves, spread evenly over the
    grid's indices; None uses every grid point."""

    transform: Literal["auto", "log", "level"] = "auto"
    """Perturb the log of the backward variable or its level; "auto" takes the
    log if the backward variable is positive (EGM's marginal value)."""

    response_max_iter: int = 5_000
    """Iterations of the linearized backward step for the responses."""

    def __call__(self, problem: ReductionProblem) -> dict[str, BlockReduction]:
        for block, layout in problem.layout.blocks.items():
            if len(layout.shape) != 2 or layout.backward_shape is not None:  # noqa: PLR2004
                raise ValueError(
                    f"BayerLuetticke reduces blocks with one endogenous state; "
                    f"{block!r} has states of shape {layout.shape}."
                )
        responses = (
            {}
            if self.response_tol is None
            else _permanent_responses(problem, max_iter=self.response_max_iter)
        )
        return {
            block: BlockReduction(
                backward=self._backward(
                    problem.agents[block].backward, responses.get(block)
                ),
                distribution=_fixed_copula(
                    problem.agents[block].distribution, self.marginal_points
                ),
            )
            for block in problem.layout.blocks
        }

    def _backward(self, steady_state: Array, responses: Array | None) -> Projection:
        steady_state = jnp.asarray(steady_state)
        log = self.transform == "log" or (
            self.transform == "auto" and bool((steady_state > 0).all())
        )
        scale = steady_state if log else jnp.ones_like(steady_state)
        level = jnp.log(steady_state) if log else steady_state
        selected = _select(dctn(level, norm="ortho"), self.backward_tol)
        if responses is not None:
            for response in responses:
                selected |= _select(
                    dctn(response / scale, norm="ortho"), self.response_tol
                )
        dct_basis = _dct_basis(steady_state.shape, sorted(selected))
        scale = scale.reshape(-1, 1)
        return Projection(basis=scale * dct_basis, test=dct_basis / scale)


def _select(coefficients: Array, tol: float) -> set[int]:
    """Flat indices of the largest coefficients that together make up at least
    a share 1 - tol of the energy."""
    energy = np.asarray(coefficients).ravel() ** 2
    total = energy.sum()
    if total == 0:
        return set()
    order = np.argsort(energy)[::-1]
    if tol <= 0:
        return set(order.tolist())
    share = np.cumsum(energy[order]) / total
    n = min(int(np.searchsorted(share, 1 - tol)) + 1, order.size)
    return set(order[:n].tolist())


def _dct_basis(shape: tuple[int, int], indices: list[int]) -> Array:
    """Shape (n_a * n_z, len(indices)): the inverse orthonormal 2D DCT of each
    unit coefficient, flattened as the grid (assets first)."""
    n_a, n_z = shape
    rows, cols = np.divmod(np.asarray(indices, dtype=int), n_z)
    assets = idct(jnp.eye(n_a), norm="ortho", axis=0)[:, rows]
    income = idct(jnp.eye(n_z), norm="ortho", axis=0)[:, cols]
    return jnp.einsum("ak,zk->azk", assets, income).reshape(n_a * n_z, len(indices))


def _fixed_copula(distribution: Array, marginal_points: int | None) -> Projection:
    """Deviations of the distribution that keep its copula and income marginal.

    With the copula C fixed, the joint CDF is G(i, j) = C(F_a(i), F_z(j)), so a
    deviation dF_a of the asset CDF moves it by dG(i, j) = dC/du dF_a(i). We
    take the slope of the copula at a grid point by central differences, which
    is the income distribution among agents in asset cells i and i + 1 (the
    stationary income distribution where these are empty). A unit deviation of
    F_a at i thus moves this income distribution from cell i + 1 to cell i.

    The rows are the residuals of the asset CDF, so test.T @ basis = I.

    """
    D = jnp.asarray(distribution)
    n_a, n_z = D.shape
    pair = D[:-1] + D[1:]
    mass = pair.sum(axis=1, keepdims=True)
    income = jnp.where(
        mass > _EMPTY, pair / jnp.where(mass > _EMPTY, mass, 1.0), D.sum(axis=0)
    )  # (n_a - 1, n_z)

    knots = (
        np.arange(n_a - 1)
        if marginal_points is None
        else np.unique(np.round(np.linspace(0, n_a - 2, marginal_points)).astype(int))
    )
    weights = jnp.asarray(  # dF_a(i) = weights[i] @ coefficients
        np.stack(
            [np.interp(np.arange(n_a - 1), knots, unit) for unit in np.eye(knots.size)],
            axis=1,
        )
    )
    moved = weights[:, None, :] * income[:, :, None]  # (n_a - 1, n_z, k)
    zero = jnp.zeros((1, n_z, knots.size))
    basis = jnp.concatenate([moved, zero]) - jnp.concatenate([zero, moved])

    # test.T @ r = (W^T W)^{-1} W^T (CDF of r at i = 0 .. n_a - 2); the CDF at i
    # sums the residuals of all cells with assets up to i.
    dual = weights @ jnp.linalg.inv(weights.T @ weights)
    cumulative = jnp.cumsum(dual[::-1], axis=0)[::-1]  # sum over k >= i
    test = jnp.broadcast_to(
        jnp.concatenate([cumulative, jnp.zeros((1, knots.size))])[:, None, :],
        (n_a, n_z, knots.size),
    )
    k = knots.size
    return Projection(
        basis=basis.reshape(n_a * n_z, k)[:-1], test=test.reshape(n_a * n_z, k)[:-1]
    )


def _permanent_responses(problem: ReductionProblem, *, max_iter: int) -> dict:
    """Per block, shape (n_aggregates, n_a, n_z): the steady-state response of
    the backward variable to a permanent unit change of each aggregate variable,
    from iterating its linearized backward step."""
    layout = problem.layout
    x = problem.steady_state
    responses = _responses(
        as_partial(problem.residuals),
        x,
        jnp.zeros(problem.n_shocks, x.dtype),
        layout=layout,
        max_iter=max_iter,
    )
    return {
        b: r.reshape(len(layout.aggregates), *layout.blocks[b].shape)
        for b, r in responses.items()
    }


@functools.partial(jax.jit, static_argnames=("layout", "max_iter"))
def _responses(
    residuals: Callable, x: Array, eps: Array, *, layout: Layout, max_iter: int
) -> dict:
    n_aggregates = len(layout.aggregates)
    _, jvp = jax.linearize(residuals, x, x, x, eps)
    zero_shocks = jnp.zeros_like(eps)

    def backward_rows(lag: Array, current: Array, lead: Array) -> dict:
        rows = jvp(lag, current, lead, zero_shocks)
        return {b: parts[0] for b, parts in layout.split(rows)[1].items()}

    def direct(unit: Array) -> dict:
        change = layout.join(aggregates=unit)
        return {b: -r for b, r in backward_rows(change, change, change).items()}

    def step(backward: dict) -> dict:
        lead = layout.join(blocks={b: (v, None) for b, v in backward.items()})
        zero = jnp.zeros_like(lead)
        return {b: -r for b, r in backward_rows(zero, zero, lead).items()}

    impulse = jax.vmap(direct)(jnp.eye(n_aggregates))

    def body(state: tuple) -> tuple:
        backward, _, i = state
        new = jax.vmap(step)(backward)
        new = {b: new[b] + impulse[b] for b in new}
        change = sum(jnp.abs(new[b] - backward[b]).max(axis=1) for b in new)
        scale = sum(jnp.abs(new[b]).max(axis=1) for b in new)
        return new, (change > 1e-10 * scale).any(), i + 1

    state = (impulse, jnp.array(True), 0)  # noqa: FBT003
    backward, _, _ = jax.lax.while_loop(lambda s: s[1] & (s[2] < max_iter), body, state)
    return backward
