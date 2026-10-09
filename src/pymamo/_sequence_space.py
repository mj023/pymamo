"""Sequence-space Jacobians (Auclert, Bardóczy, Rognlie and Straub 2021).

The agent blocks are linear systems driven by the aggregate variables (see
`pymamo._bpod`). Starting from the steady-state distribution, they can be
eliminated: the aggregate rows dR_t of periods t = 0 .. T-1 are then linear in
the paths of the aggregate variables dY_s,

    dR_t = sum_s H[t, s] dY_s,

where H includes the rows' direct dependence on Y_{t-1}, Y_t and Y_{t+1} and
the agents' responses to the whole path. Only the aggregate rows remain, a
system of T * n_aggregates equations.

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

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo._bpod import _distribution_maps, _n_horizons, _observed_rows, _sweep
from pymamo.reduction import Layout, Residuals, as_partial


def jacobian(
    residuals: Residuals,
    steady_state: Array,
    n_shocks: int,
    layout: Layout,
    periods: int,
) -> Array:
    """The sequence-space Jacobian H of the aggregate rows.

    Args:
        residuals: F(x_lag, x, x_lead, eps) on the full variable vector, with
            the block structure `pymamo.reduction.check_block_structure`
            verifies.
        steady_state: The full steady-state vector.
        n_shocks: Number of innovations.
        layout: The order of the variables and rows.
        periods: T.

    Returns:
        Shape (T, n_aggregates, T, n_aggregates): entry [t, r, s, k] is the
        derivative of aggregate row r at period t with respect to aggregate
        variable k at period s.

    """
    residuals = as_partial(residuals)
    x = jnp.asarray(steady_state)
    eps = jnp.zeros(n_shocks, x.dtype)
    observed, rows = {}, {}
    for block in layout.blocks:
        m_t = _observed_rows(residuals, x, eps, layout=layout, block=block)
        keep = np.flatnonzero(np.asarray(jnp.abs(m_t).max(axis=0) > 0))
        observed[block] = m_t[:, keep]
        rows[block] = jnp.asarray(keep, dtype=int)
    return _jacobian(residuals, x, eps, observed, rows, layout=layout, periods=periods)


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
    """`jacobian`; per block, `observed` holds the nonzero columns of M^T and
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
