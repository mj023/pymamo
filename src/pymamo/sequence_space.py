"""Linear dynamics in the sequence space (Auclert, Bardóczy, Rognlie and
Straub 2021).

The agent blocks are linear systems driven by the aggregate variables (see
`pymamo._bpod`). Starting from the steady-state distribution, they can be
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

from pymamo._bpod import _distribution_maps, _n_horizons, _observed_rows, _sweep
from pymamo.reduction import BlockStructureError, Layout, Residuals, as_partial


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
    """Shape (T, n, n_eps): dY_t after a unit innovation at period 0."""

    var_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})
    shock_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})

    @property
    def periods(self) -> int:
        return self.responses.shape[0]

    def impulse_response(
        self, shock: str, periods: int | None = None, size: float = 1.0
    ) -> Array:
        """Deviations from the steady state after a one-time innovation at
        period 0, shape (periods, n), as `StateSpaceSolution.impulse_response`.
        At most the system's T periods; responses near T are distorted by the
        return to the steady state imposed at T."""
        periods = self.periods if periods is None else periods
        if periods > self.periods:
            raise ValueError(
                f"The solution has {self.periods} periods; asked for {periods}."
            )
        return self.responses[:periods, :, self.shock_names.index(shock)] * size


def solve_sequence_space(system: SequenceSpaceSystem) -> SequenceSpaceSolution:
    """Solve the stacked aggregate rows for the responses to each innovation."""
    return SequenceSpaceSolution(
        responses=_solve(system.jacobian, system.shocks),
        var_names=system.var_names,
        shock_names=system.shock_names,
    )


@jax.jit
def _solve(jacobian: Array, shocks: Array) -> Array:
    periods, n = jacobian.shape[:2]
    impulse = jnp.zeros((periods * n, shocks.shape[1])).at[:n].set(shocks)
    stacked = jacobian.reshape(periods * n, periods * n)
    return -jnp.linalg.solve(stacked, impulse).reshape(periods, n, -1)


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
    residuals = as_partial(residuals)
    x = jnp.asarray(steady_state)
    eps = jnp.zeros(len(shock_names), x.dtype)
    observed, rows = {}, {}
    for block in layout.blocks:
        m_t = _observed_rows(residuals, x, eps, layout=layout, block=block)
        keep = np.flatnonzero(np.asarray(jnp.abs(m_t).max(axis=0) > 0))
        observed[block] = m_t[:, keep]
        rows[block] = jnp.asarray(keep, dtype=int)
    jacobian, shocks = _jacobian(
        residuals, x, eps, observed, rows, layout=layout, periods=periods
    )
    aggregate_rows, block_rows = layout.split(shocks.T)
    for block, pair in block_rows.items():
        if any(float(jnp.abs(part).max(initial=0.0)) > 0 for part in pair):
            raise BlockStructureError(
                f"Innovations enter the rows of {block!r}; the sequence space "
                "needs them to enter only the aggregate rows."
            )
    return SequenceSpaceSystem(
        jacobian=jacobian,
        shocks=aggregate_rows.T,
        var_names=layout.aggregates,
        shock_names=tuple(shock_names),
    )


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
) -> tuple[Array, Array]:
    """The jacobian and the derivative of all rows with respect to the
    innovations; per block, `observed` holds the nonzero columns of M^T and
    `rows` the aggregate rows they belong to."""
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
    shocks = jax.jacfwd(lambda e: residuals(x, x, x, e))(eps)
    return jnp.moveaxis(h[:, 1:], 2, 1), shocks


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
