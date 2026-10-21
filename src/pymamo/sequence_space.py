"""Linear dynamics in the sequence space (Auclert, Bardóczy, Rognlie and
Straub 2021).

The agent blocks are linear systems driven by the aggregate variables (see
`pymamo.reduction._bpod`). Starting from the steady-state distribution, they can be
eliminated: the aggregate rows dR_t of periods t = 0 .. T-1 are then linear in
the paths of the aggregate variables dY_s,

    dR_t = sum_s H[t, s] dY_s + (effect of eps_t),

where H includes the rows' direct dependence on Y_{t-1}, Y_t and Y_{t+1} and
the agents' responses to the whole path. Only the aggregate rows remain, a
system of T * n_aggregates equations:

    system = model.sequence_space(params, steady_state, periods=300)
    solution = pymamo.solve_sequence_space(system)
    solution.impulse_response("Z", 40)

H follows from one backward sweep by the fake-news algorithm. With an impulse
h periods ahead:

- R_h: the aggregate rows at t, with the distribution at its steady state
  (its direct effects and those through the backward variables);
- W_h: each block's input to its distribution, d_t = Lambda d_{t-1} + W_h
  (SSJ's curly D).

The aggregate rows see the distribution through M d_{t-1}, and an input at
period u affects period t > u through the expectation vector
E_(t-1-u) = (Lambda^T)^(t-1-u) M^T. The "fake news" F has first row R_s and
rows E_(t-1)^T W_s for t >= 1, and H[t, s] = H[t-1, s-1] + F[t, s].

With end-of-period storage, rows dated t can depend on Y_{t-1}, so impulses
have horizons from -1: F has a column for an impulse at s = -1, which feeds
the recursion and is dropped at the end.

"""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo.exceptions import SolverError
from pymamo.reduction import BlockStructureError, Layout, Residuals, as_partial
from pymamo.reduction._bpod import (
    _distribution_maps,
    _n_horizons,
    _observed_rows,
    _sweep,
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class SequenceSpaceSystem:
    """The aggregate rows of periods t = 0 .. T-1, linearized around the
    steady state, with the agent blocks eliminated:

        sum_s jacobian[t, :, s, :] @ dY_s + shocks @ eps_t = 0,

    with dY_s the deviations of the aggregate variables from the steady state.
    They are zero before period 0 and from period T on, and the distribution
    is at its steady state at the beginning of period 0.

    """

    jacobian: Array
    """Shape (T, n, T, n): entry [t, r, s, k] is the derivative of aggregate
    row r at period t with respect to aggregate variable k at period s."""

    shocks: Array
    """Shape (n, n_eps): the derivative of the aggregate rows of a period with
    respect to that period's innovations."""

    var_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})
    """The aggregate variables, named as in `Model.linearize`."""

    shock_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})

    exogenous_rows: tuple[int, ...] | None = dataclasses.field(
        default=None, metadata={"static": True}
    )
    """Per innovation, the row of the law of motion it enters, that of the
    exogenous state of the same name; None if the innovations are not of this
    form. With them, `solve_sequence_space` also gives the responses to paths
    of the exogenous states."""

    @property
    def periods(self) -> int:
        return self.jacobian.shape[0]

    @property
    def n(self) -> int:
        return self.jacobian.shape[-1]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class SequenceSpaceSolution:
    """Responses of the aggregate variables to the innovations."""

    responses: Array
    """Shape (T, n, T, n_eps): entry [t, k, s, e] is the response of
    aggregate variable k at period t to a unit innovation e at period s,
    announced at period 0 (news if s > 0). With s = 0 these are the impulse
    responses; under certainty equivalence, the response to an innovation at
    s that arrives unannounced is the one at s = 0, shifted by s periods."""

    exogenous_jacobian: Array | None
    """Shape (T, n, T, n_exo), if the system has `exogenous_rows`: entry
    [t, k, s, e] is the response of aggregate variable k at period t to the
    exogenous state of innovation e being one unit higher at period s, with
    the whole path known at period 0 (SSJ's G). It does not depend on the
    exogenous states' laws of motion, so other shock processes need no new
    solve: see `impulse_responses`."""

    winding_number: Array
    """Of the determinant of the stacked system's Toeplitz symbol around the
    unit circle (Auclert, Rognlie and Straub 2023): 0 if the model is
    determinate, positive if it is indeterminate, negative if it has no
    bounded solution."""

    var_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})
    shock_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})

    @property
    def periods(self) -> int:
        return self.responses.shape[0]

    @property
    def determinate(self) -> Array:
        return self.winding_number == 0

    def impulse_response(
        self, shock: str, periods: int | None = None, size: float = 1.0, *, at: int = 0
    ) -> Array:
        """Deviations from the steady state after a one-time innovation at
        period `at`, announced at period 0, shape (periods, n); with at = 0 as
        `StateSpaceSolution.impulse_response`. At most the system's T periods;
        responses near T are distorted by the return to the steady state
        imposed at T."""
        periods = self._periods(periods)
        if not 0 <= at < self.periods:
            raise ValueError(f"at must be a period from 0 to {self.periods - 1}.")
        return self.responses[:periods, :, at, self.shock_names.index(shock)] * size

    def paths(self, innovations: Array, periods: int | None = None) -> Array:
        """Deviations from the steady state when the innovations of periods
        0, 1, ... (shape (S, n_eps), S <= T) are all known at period 0;
        shape (periods, n)."""
        periods = self._periods(periods)
        innovations = jnp.asarray(innovations)
        if innovations.ndim != 2 or innovations.shape[1] != len(self.shock_names):  # noqa: PLR2004
            raise ValueError(
                f"innovations must have shape (S, {len(self.shock_names)}), got "
                f"{innovations.shape}."
            )
        if innovations.shape[0] > self.periods:
            raise ValueError(
                f"The solution has {self.periods} periods; got innovations for "
                f"{innovations.shape[0]}."
            )
        responses = self.responses[:periods, :, : innovations.shape[0]]
        return jnp.einsum("tkse,se->tk", responses, innovations)

    def impulse_responses(self, impulses: Array) -> Array:
        """Responses to the innovations for other shock processes.

        Args:
            impulses: Shape (S, n_exo, n_eps) with S <= T: the deviation of
                each exogenous state in periods 0 .. S-1 after a unit
                innovation at period 0, e.g. from `Model.exogenous_impulses`.

        Returns:
            Shape (T, n, n_eps), as `responses[:, :, 0]` for these processes.

        """
        if self.exogenous_jacobian is None:
            raise ValueError(
                "The system has no exogenous_rows, so the responses to the "
                "exogenous states are unknown."
            )
        impulses = jnp.asarray(impulses)
        n_exo = self.exogenous_jacobian.shape[-1]
        if impulses.ndim != 3 or impulses.shape[1] != n_exo:  # noqa: PLR2004
            raise ValueError(
                f"impulses must have shape (S, {n_exo}, n_eps), got {impulses.shape}."
            )
        jacobian = self.exogenous_jacobian[:, :, : impulses.shape[0]]
        return jnp.einsum("tkse,sef->tkf", jacobian, impulses)

    def _periods(self, periods: int | None) -> int:
        periods = self.periods if periods is None else periods
        if periods > self.periods:
            raise ValueError(
                f"The solution has {self.periods} periods; asked for {periods}."
            )
        return periods


def solve_sequence_space(
    system: SequenceSpaceSystem, *, raise_on_failure: bool = True
) -> SequenceSpaceSolution:
    """Solve the stacked aggregate rows for the responses to each innovation,
    and check determinacy by the winding number.

    Args:
        system: The stacked system.
        raise_on_failure: Raise `SolverError` if the winding number is not 0.
            Pass False inside estimation loops and inspect
            `solution.determinate` instead.

    """
    responses, exogenous_jacobian, winding_number = _solve(
        system.jacobian,
        system.shocks,
        exogenous=_exogenous(system),
    )
    solution = SequenceSpaceSolution(
        responses=responses,
        exogenous_jacobian=exogenous_jacobian,
        winding_number=winding_number,
        var_names=system.var_names,
        shock_names=system.shock_names,
    )
    if raise_on_failure:
        winding = int(winding_number)
        if winding > 0:
            raise SolverError(
                f"The model is indeterminate: the winding number is {winding}."
            )
        if winding < 0:
            raise SolverError(
                f"The model has no bounded solution: the winding number is {winding}."
            )
    return solution


def _exogenous(system: SequenceSpaceSystem) -> tuple | None:
    """The exogenous states' rows and variables, or None."""
    if system.exogenous_rows is None:
        return None
    return (
        system.exogenous_rows,
        tuple(system.var_names.index(name) for name in system.shock_names),
    )


@functools.partial(jax.jit, static_argnames=("exogenous",))
def _solve(
    jacobian: Array, shocks: Array, *, exogenous: tuple | None
) -> tuple[Array, Array | None, Array]:
    periods, n = jacobian.shape[:2]
    impulses = jnp.kron(jnp.eye(periods), shocks)
    stacked = jacobian.reshape(periods * n, periods * n)
    responses = -jnp.linalg.solve(stacked, impulses)
    responses = responses.reshape(periods, n, periods, -1)
    exogenous_jacobian = (
        None if exogenous is None else _exogenous_jacobian(jacobian, *exogenous)
    )
    return responses, exogenous_jacobian, _winding_number(jacobian)


def _exogenous_jacobian(
    jacobian: Array, exogenous_rows: tuple[int, ...], exogenous_vars: tuple[int, ...]
) -> Array:
    """-H_UU^(-1) H_UZ, the responses of the other variables U to paths of the
    exogenous states Z from the rows other than the exogenous laws of motion,
    with the exogenous states themselves on the unit paths."""
    periods, n = jacobian.shape[:2]
    n_exo = len(exogenous_vars)
    rows = [r for r in range(n) if r not in exogenous_rows]
    others = [k for k in range(n) if k not in exogenous_vars]
    h = jacobian[:, rows]
    h_uu = h[:, :, :, others].reshape(periods * len(rows), periods * len(others))
    h_uz = h[:, :, :, list(exogenous_vars)].reshape(periods * len(rows), -1)
    g_u = -jnp.linalg.solve(h_uu, h_uz).reshape(periods, len(others), periods, n_exo)
    unit = jnp.eye(periods)[:, None, :, None] * jnp.eye(n_exo)[None, :, None, :]
    out = jnp.zeros((periods, n, periods, n_exo))
    return out.at[:, others].set(g_u).at[:, list(exogenous_vars)].set(unit)


_WINDING_POINTS = 4096
"""Points on the unit circle at which the winding number's symbol is
evaluated."""


def _winding_number(jacobian: Array) -> Array:
    """The winding number of det A(z) around the unit circle, with
    A(z) = sum_j H_j z^j and H_j = jacobian[t, :, t + j, :] far from the
    boundaries, read off the middle column. For x_t = a x_{t+1} (H_0 = 1,
    H_1 = -a) it is 1 if |a| > 1, when every path converges; for
    x_t = rho x_{t-1} (H_-1 = -rho) it is -1 if |rho| > 1, when none does."""
    periods = jacobian.shape[0]
    middle = periods // 2
    column = jacobian[:, :, middle, :]  # row t holds H_(middle - t)
    lags = middle - jnp.arange(periods)
    omega = 2 * jnp.pi * jnp.arange(_WINDING_POINTS) / _WINDING_POINTS
    symbol = jnp.einsum(
        "wt,trk->wrk", jnp.exp(1j * omega[:, None] * lags[None, :]), column
    )
    det = jnp.linalg.det(symbol)
    steps = jnp.angle(jnp.roll(det, -1) / det)
    return jnp.round(steps.sum() / (2 * jnp.pi)).astype(int)


def sequence_space_system(
    residuals: Residuals,
    steady_state: Array,
    *,
    layout: Layout,
    shock_names: tuple[str, ...],
    periods: int,
) -> SequenceSpaceSystem:
    """`Model.sequence_space` from the residuals on the full variable vector.

    The residuals must have the block structure
    `pymamo.reduction.check_block_structure` verifies.

    Raises:
        BlockStructureError: If an innovation enters the agents' rows.

    """
    rows, exogenous_rows = sequence_space_structure(
        residuals, steady_state, layout=layout, shock_names=shock_names
    )
    return build_sequence_space_system(
        residuals,
        steady_state,
        rows=rows,
        exogenous_rows=exogenous_rows,
        layout=layout,
        shock_names=shock_names,
        periods=periods,
    )


def sequence_space_structure(
    residuals: Residuals,
    steady_state: Array,
    *,
    layout: Layout,
    shock_names: tuple[str, ...],
) -> tuple[dict[str, Array], tuple[int, ...] | None]:
    """What `build_sequence_space_system` needs to know about the model's
    structure, which does not change with its parameters: per block, the
    aggregate rows that see its distribution, and the rows the innovations
    enter (`SequenceSpaceSystem.exogenous_rows`).

    Raises:
        BlockStructureError: If an innovation enters the agents' rows.

    """
    residuals = as_partial(residuals)
    x = jnp.asarray(steady_state)
    eps = jnp.zeros(len(shock_names), x.dtype)
    rows = {}
    for block in layout.blocks:
        m_t = _observed_rows(residuals, x, eps, layout=layout, block=block)
        keep = np.flatnonzero(np.asarray(jnp.abs(m_t).max(axis=0) > 0))
        rows[block] = jnp.asarray(keep, dtype=int)
    shocks = _shock_rows(residuals, x, eps)
    aggregate_rows, block_rows = layout.split(shocks.T)
    for block, pair in block_rows.items():
        if any(float(jnp.abs(part).max(initial=0.0)) > 0 for part in pair):
            raise BlockStructureError(
                f"Innovations enter the rows of {block!r}; the sequence space "
                "needs them to enter only the aggregate rows."
            )
    return rows, _exogenous_rows(aggregate_rows.T, layout.aggregates, shock_names)


def build_sequence_space_system(
    residuals: Residuals,
    steady_state: Array,
    *,
    rows: dict[str, Array],
    exogenous_rows: tuple[int, ...] | None,
    layout: Layout,
    shock_names: tuple[str, ...],
    periods: int,
) -> SequenceSpaceSystem:
    """The system, given `sequence_space_structure`; a pure function of the
    residuals and the steady state, which can be compiled and batched."""
    residuals = as_partial(residuals)
    x = jnp.asarray(steady_state)
    eps = jnp.zeros(len(shock_names), x.dtype)
    observed = {
        b: _observed_rows(residuals, x, eps, layout=layout, block=b)[:, rows[b]]
        for b in layout.blocks
    }
    jacobian = _jacobian(
        residuals, x, eps, observed, rows, layout=layout, periods=periods
    )
    return SequenceSpaceSystem(
        jacobian=jacobian,
        shocks=layout.split(_shock_rows(residuals, x, eps).T)[0].T,
        var_names=layout.aggregates,
        shock_names=tuple(shock_names),
        exogenous_rows=exogenous_rows,
    )


@jax.jit
def _shock_rows(residuals: Callable, x: Array, eps: Array) -> Array:
    """The derivative of all rows with respect to the innovations, (n, n_eps)."""
    return jax.jacfwd(lambda e: residuals(x, x, x, e))(eps)


def _exogenous_rows(
    shocks: Array, var_names: tuple[str, ...], shock_names: tuple[str, ...]
) -> tuple[int, ...] | None:
    """The row each innovation enters, if it enters exactly one and is named
    after an aggregate variable (the exogenous state it drives)."""
    rows = []
    for e, name in enumerate(shock_names):
        entered = np.flatnonzero(np.asarray(shocks[:, e]) != 0)
        if name not in var_names or len(entered) != 1:
            return None
        rows.append(int(entered[0]))
    return tuple(rows)


def expand_paths(
    residuals: Residuals,
    steady_state: Array,
    n_shocks: int,
    layout: Layout,
    path: Array,
) -> dict[str, Array]:
    """`Model.expand_sequence` from the residuals on the full variable vector."""
    path = jnp.asarray(path)
    n_aggregates = len(layout.aggregates)
    if path.ndim != 2 or path.shape[1] != n_aggregates:  # noqa: PLR2004
        raise ValueError(f"path must have shape (T, {n_aggregates}), got {path.shape}.")
    x = jnp.asarray(steady_state)
    backward, distribution = _agent_paths(
        as_partial(residuals),
        x,
        jnp.zeros(n_shocks, x.dtype),
        path,
        layout=layout,
    )
    periods = path.shape[0]
    out = {name: path[:, i] for i, name in enumerate(layout.aggregates)}
    for block, block_layout in layout.blocks.items():
        out[f"{block}.{block_layout.backward_name}"] = backward[block].reshape(
            periods, *(block_layout.backward_shape or block_layout.shape)
        )
        cells = distribution[block]
        cells = jnp.concatenate([cells, -cells.sum(-1, keepdims=True)], axis=-1)
        out[f"{block}.next_distribution"] = cells.reshape(periods, *block_layout.shape)
    return out


@functools.partial(jax.jit, static_argnames=("layout",))
def _agent_paths(
    residuals: Callable, x: Array, eps: Array, path: Array, *, layout: Layout
) -> tuple[dict, dict]:
    """Per block, the backward variable and the distribution (without its last
    cell) in periods 0 .. T-1, when the aggregates follow `path` and are at
    the steady state before and after: the backward variable from its rows
    backward, then the distribution from its rows forward, starting from the
    steady state."""
    n_aggregates = len(layout.aggregates)
    zero = jnp.zeros(n_aggregates)
    v_zero = {b: jnp.zeros(lay.backward_size) for b, lay in layout.blocks.items()}
    d_zero = {b: jnp.zeros(lay.size - 1) for b, lay in layout.blocks.items()}

    def block_rows(
        y_lag: Array, d_lag: dict, y: Array, y_lead: Array, v_lead: dict
    ) -> dict:
        lag = layout.join(
            aggregates=y_lag, blocks={b: (None, d) for b, d in d_lag.items()}
        )
        lead = layout.join(
            aggregates=y_lead, blocks={b: (v, None) for b, v in v_lead.items()}
        )
        rows = residuals(x + lag, x + layout.join(aggregates=y), x + lead, eps)
        return layout.split(rows)[1]

    def backward_rows(y_lag: Array, y: Array, y_lead: Array, v_lead: dict) -> dict:
        rows = block_rows(y_lag, d_zero, y, y_lead, v_lead)
        return {b: -rv for b, (rv, _) in rows.items()}

    def forward_rows(
        y_lag: Array, d_lag: dict, y: Array, y_lead: Array, v_lead: dict
    ) -> dict:
        rows = block_rows(y_lag, d_lag, y, y_lead, v_lead)
        return {b: -rd for b, (_, rd) in rows.items()}

    _, backward = jax.linearize(backward_rows, zero, zero, zero, v_zero)
    _, forward = jax.linearize(forward_rows, zero, d_zero, zero, zero, v_zero)

    periods = path.shape[0]
    # y[t + 1] for t = -1 .. T + 1.
    y = jnp.concatenate(
        [jnp.zeros((1, n_aggregates)), path, jnp.zeros((2, n_aggregates))]
    )

    def backward_step(v_next: dict, t: Array) -> tuple[dict, dict]:
        v = backward(y[t], y[t + 1], y[t + 2], v_next)
        return v, v

    # Periods T .. 0; period T still sees the path through its lag.
    _, v = jax.lax.scan(backward_step, v_zero, jnp.arange(periods + 1), reverse=True)

    def forward_step(d_lag: dict, t: Array) -> tuple[dict, dict]:
        d = forward(y[t], d_lag, y[t + 1], y[t + 2], {b: v[b][t + 1] for b in v})
        return d, d

    _, d = jax.lax.scan(forward_step, d_zero, jnp.arange(periods))
    return {b: v[b][:periods] for b in v}, d


@functools.partial(jax.jit, static_argnames=("layout", "periods"))
def _jacobian(
    residuals: Callable,
    x: Array,
    eps: Array,
    observed: dict,
    rows: dict,
    *,
    layout: Layout,
    periods: int,
) -> Array:
    """The jacobian; per block, `observed` holds the nonzero columns of M^T
    and `rows` the aggregate rows they belong to."""
    n_aggregates = len(layout.aggregates)
    n_horizons = _n_horizons(periods - 1)
    expectations = {
        b: _expectation_vectors(residuals, x, eps, m_t, layout, b, periods - 1)
        for b, m_t in observed.items()
    }
    first, news = _sweep(
        residuals,
        x,
        eps,
        (
            jnp.zeros((n_horizons, n_aggregates, n_aggregates)),
            jnp.zeros((periods - 1, n_horizons, n_aggregates, n_aggregates)),
        ),
        {b: (expectations[b], rows[b]) for b in layout.blocks},
        layout=layout,
        horizon=periods - 1,
        accumulate=_fake_news,
    )
    # Columns are impulses at s = -1 .. T-1.
    fake = jnp.concatenate([first[None, : periods + 1], news[:, : periods + 1]])

    def diagonal(previous: Array, fake_t: Array) -> tuple[Array, Array]:
        current = fake_t + jnp.concatenate(
            [jnp.zeros_like(previous[:1]), previous[:-1]]
        )
        return current, current

    _, h = jax.lax.scan(diagonal, jnp.zeros_like(fake[0]), fake)
    return jnp.moveaxis(h[:, 1:], 2, 1)


def _expectation_vectors(
    residuals: Callable,
    x: Array,
    eps: Array,
    observed: Array,
    layout: Layout,
    block: str,
    length: int,
) -> Array:
    """E_l = (Lambda^T)^l M^T for l = 0 .. length-1, shape (length, n_d, n_out)."""
    lam_t = _distribution_maps(residuals, x, eps, layout, block)[1]

    def body(e: Array, _: None) -> tuple:
        return lam_t(e), e

    return jax.lax.scan(body, observed, None, length=length)[1]


def _fake_news(
    carry: tuple, start: Array, rows: Array, _v: dict, w: dict, data: dict
) -> tuple:
    """Accumulator of `_sweep`: store the chunk's R_h, shape (horizons,
    n_rows, n_aggregates), and E_l^T W_h, shape (l, horizons, n_rows,
    n_aggregates)."""
    first, news = carry
    first = jax.lax.dynamic_update_slice_in_dim(
        first, jnp.swapaxes(rows, 1, 2), start, 0
    )
    chunk = rows.shape[0]
    update = jnp.zeros((news.shape[0], chunk, *news.shape[2:]))
    for b, (expectations, observed_rows) in data.items():
        update = update.at[:, :, observed_rows].add(
            jnp.einsum("lno,hkn->lhok", expectations, w[b])
        )
    return first, jax.lax.dynamic_update_slice_in_dim(news, update, start, 1)
