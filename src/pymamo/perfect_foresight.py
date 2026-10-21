"""Nonlinear perfect-foresight paths in the sequence space (Auclert, Bardóczy,
Rognlie and Straub 2021, Section 6).

With every innovation known at period 0 and no further uncertainty, the
model's equilibrium over periods t = 0 .. T-1 is a path Y of the aggregate
variables that sets the aggregate rows to zero,

    R(Y) = 0,

where the agents respond nonlinearly to the whole path: their backward
variables are iterated backward from the steady state at T, their
distributions forward from the state at the beginning of period 0. The
path is found by a quasi-Newton method with the sequence-space Jacobian H of
the steady state, factorized once:

    Y <- Y - H^(-1) R(Y).

The path starts from `initial`, the state at the end of period -1 (stored
aggregates and distributions), and is at the steady state from period T on.
With `initial` at the steady state and innovations, it is the nonlinear
response to temporary shocks; with `initial` another steady state (and no
innovations), the transition between the two.

"""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.scipy.linalg
from jax import Array

from pymamo.reduction import Layout, Residuals, as_partial
from pymamo.sequence_space import SequenceSpaceSystem


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class PerfectForesightPath:
    """The aggregate variables along a nonlinear perfect-foresight path."""

    values: Array
    """Shape (T, n): the aggregate variables in periods 0 .. T-1, in levels,
    stored as in `Model.linearize` (`next_<state>` holds a state's value at
    the beginning of the next period)."""

    steady_state: Array
    """Shape (n,): the aggregate variables at the steady state that the path
    reaches at T."""

    agents: dict[str, Array] | None
    """If requested, per block `<block>.<backward>` and
    `<block>.next_distribution` in levels, shape (T, n_a, n_z), as stored in
    periods 0 .. T-1; the distribution includes its last cell."""

    n_iter: Array
    """Quasi-Newton steps taken."""

    residual: Array
    """Largest absolute aggregate row along the path."""

    converged: Array

    var_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})

    @property
    def deviations(self) -> Array:
        """Shape (T, n): `values` minus the steady state reached at T."""
        return self.values - self.steady_state

    @property
    def periods(self) -> int:
        return self.values.shape[0]


def perfect_foresight_path(
    residuals: Residuals,
    *,
    layout: Layout,
    initial: Array,
    terminal: Array,
    system: SequenceSpaceSystem,
    innovations: Array,
    tol: float,
    max_iter: int,
    agents: bool,
) -> PerfectForesightPath:
    """`Model.perfect_foresight` from the residuals on the full variable
    vector; `initial` and `terminal` are full variable vectors, `innovations`
    has shape (T, n_eps)."""
    values, n_iter, residual, agent_paths = _solve(
        as_partial(residuals),
        jnp.asarray(initial),
        jnp.asarray(terminal),
        system.jacobian,
        jnp.asarray(innovations),
        jnp.asarray(tol),
        jnp.asarray(max_iter),
        layout=layout,
        agents=agents,
    )
    steady_state = layout.split(jnp.asarray(terminal))[0]
    if agents:
        periods = values.shape[0]
        backward, distribution = agent_paths
        agent_paths = {}
        for block, block_layout in layout.blocks.items():
            agent_paths[f"{block}.{block_layout.backward_name}"] = backward[
                block
            ].reshape(periods, *(block_layout.backward_shape or block_layout.shape))
            cells = distribution[block]
            cells = jnp.concatenate([cells, 1 - cells.sum(-1, keepdims=True)], axis=-1)
            agent_paths[f"{block}.next_distribution"] = cells.reshape(
                periods, *block_layout.shape
            )
    return PerfectForesightPath(
        values=values,
        steady_state=steady_state,
        agents=agent_paths,
        n_iter=n_iter,
        residual=residual,
        converged=residual <= tol,
        var_names=layout.aggregates,
    )


@functools.partial(jax.jit, static_argnames=("layout", "agents"))
def _solve(
    residuals: Callable,
    initial: Array,
    terminal: Array,
    jacobian: Array,
    innovations: Array,
    tol: Array,
    max_iter: Array,
    *,
    layout: Layout,
    agents: bool,
) -> tuple:
    periods, n = jacobian.shape[:2]
    factorization = jax.scipy.linalg.lu_factor(
        jacobian.reshape(periods * n, periods * n)
    )

    def rows(y: Array) -> Array:
        return _evaluate(residuals, initial, terminal, innovations, y, layout)[0]

    def not_done(state: tuple) -> Array:
        _, r, k = state
        return (k < max_iter) & (jnp.abs(r).max() > tol)

    def step(state: tuple) -> tuple:
        y, r, k = state
        y = y - jax.scipy.linalg.lu_solve(factorization, r.ravel()).reshape(periods, n)
        return y, rows(y), k + 1

    y = jnp.broadcast_to(layout.split(terminal)[0], (periods, n))
    y, r, k = jax.lax.while_loop(not_done, step, (y, rows(y), 0))
    agent_paths = (
        _evaluate(residuals, initial, terminal, innovations, y, layout)[1]
        if agents
        else None
    )
    return y, k, jnp.abs(r).max(), agent_paths


def _evaluate(
    residuals: Callable,
    initial: Array,
    terminal: Array,
    innovations: Array,
    y: Array,
    layout: Layout,
) -> tuple[Array, tuple[dict, dict]]:
    """The aggregate rows of periods 0 .. T-1 along the aggregate path y
    (shape (T, n), levels), and per block the backward variables and the
    distributions (without their last cell) of these periods.

    Each block's rows are its variable minus what the period implies (see
    `Model.residual_function`), so evaluating them at any value of the
    variable, here the terminal steady state's, gives what the period
    implies."""
    periods = y.shape[0]
    y_initial, blocks_initial = layout.split(initial)
    y_terminal, blocks_terminal = layout.split(terminal)
    v_terminal = {b: v for b, (v, _) in blocks_terminal.items()}
    d_terminal = {b: d for b, (_, d) in blocks_terminal.items()}
    d_initial = {b: d for b, (_, d) in blocks_initial.items()}
    # ys[t + 1] for t = -1 .. T + 1; innovations for t = 0 .. T.
    ys = jnp.concatenate([y_initial[None], y, y_terminal[None], y_terminal[None]])
    eps = jnp.concatenate([innovations, jnp.zeros((1, innovations.shape[1]))])

    def full(y: Array, v: dict, d: dict) -> Array:
        return layout.join(aggregates=y, blocks={b: (v[b], d[b]) for b in v})

    def backward_step(v_next: dict, t: Array) -> tuple[dict, dict]:
        rows = residuals(
            full(ys[t], v_terminal, d_terminal),
            full(ys[t + 1], v_terminal, d_terminal),
            full(ys[t + 2], v_next, d_terminal),
            eps[t],
        )
        v = {b: v_terminal[b] - rv for b, (rv, _) in layout.split(rows)[1].items()}
        return v, v

    # Periods T .. 0; period T still sees the path through its lag.
    _, v = jax.lax.scan(
        backward_step, v_terminal, jnp.arange(periods + 1), reverse=True
    )

    def forward_step(d_lag: dict, t: Array) -> tuple[dict, tuple]:
        rows = residuals(
            full(ys[t], v_terminal, d_lag),
            full(ys[t + 1], v_terminal, d_terminal),
            full(ys[t + 2], {b: v[b][t + 1] for b in v}, d_terminal),
            eps[t],
        )
        aggregate_rows, block_rows = layout.split(rows)
        d = {b: d_terminal[b] - rd for b, (_, rd) in block_rows.items()}
        return d, (aggregate_rows, d)

    _, (aggregate_rows, d) = jax.lax.scan(forward_step, d_initial, jnp.arange(periods))
    return aggregate_rows, ({b: v[b][:periods] for b in v}, d)
