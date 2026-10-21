"""Reduction by balanced proper orthogonal decomposition (BPOD).

Each agent block is a linear system driven by the aggregate variables: its
backward variable v runs backward in time and its distribution d forward,

    v_t = A_v v_{t+1} + (effect of y_{t-1}, y_t, y_{t+1}),
    d_t = Lambda d_{t-1} + w_t,    w_t = (effect of v_{t+1}, y_{t-1}, y_t, y_{t+1}),

and the distribution feeds back into the aggregates through o_t = M d_{t-1}.
All of these maps are products with the Jacobians of the residuals, so they
come from jvps and vjps; no Jacobian is formed.

- The backward variable is projected (Galerkin) onto the span of its responses
  to impulses of each aggregate variable at horizons up to `horizon`: every
  path it can take is a combination of these.
- The distribution is reduced by balanced truncation (Moore 1981), computed
  from snapshots as in Rowley (2005): its reachable directions are those that
  the inputs w (SSJ's "curly D") move it to, propagated by Lambda; its
  observable directions are those the aggregates see (SSJ's expectation
  vectors M^T, Lambda^T M^T, ...). The Hankel matrix of the two has entries
  M Lambda^(i+j) w, so only products with a few vectors are needed; its
  singular values measure how much each direction matters for the aggregates.

The snapshot matrices of the backward variable and of w have one column per
aggregate variable and horizon, too many to store on fine grids. Their leading
singular vectors are found by a randomized range finder (Halko, Martinsson
and Tropp 2011) that streams over the horizons.

"""

import dataclasses
import functools
import warnings
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo.reduction._core import (
    BlockReduction,
    Layout,
    Projection,
    ReductionProblem,
    as_partial,
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class BPOD:
    """Reduce each agent block by balanced truncation of its distribution and
    a projection of its backward variable on its impulse responses.

    The number of coefficients follows from `tol`: the backward variable keeps
    the singular vectors of its impulse responses down to `tol` times the
    largest singular value, the distribution the balanced directions whose
    Hankel singular values are at least `tol` times the largest. Errors in the
    aggregates' responses are of the order of `tol`.

    The distribution keeps only what the aggregates see: directions that move
    no aggregate variable are dropped, so a reduced distribution's response
    reproduces its effect on the aggregates, not every cell.

    """

    tol: float = 1e-6
    """Relative singular value below which directions are dropped."""

    horizon: int = 600
    """Periods over which impulse responses (anticipation) and the
    distribution's propagation are followed. The neglected tail shrinks like
    the backward step's and the distribution's contraction to this power."""

    sketch_size: int = 200
    """Columns of the random sketches of the snapshot matrices; bounds the
    number of directions found for the backward variable and the inputs of
    the distribution."""

    seed: int = 0

    def __call__(self, problem: ReductionProblem) -> dict[str, BlockReduction]:
        backward, inputs = _impulse_bases(
            problem, self.horizon, self.sketch_size, self.tol, self.seed
        )
        out = {}
        for block in problem.layout.blocks:
            basis_v, singular_v = backward[block]
            distribution, hankel = _balanced_distribution(
                problem, block, inputs[block], self.horizon, self.tol
            )
            out[block] = BlockReduction(
                backward=Projection(basis=basis_v, test=basis_v),
                distribution=distribution,
                diagnostics={
                    "backward_singular_values": singular_v,
                    "hankel_singular_values": hankel,
                },
            )
        return out


# ======================================================================================
# Impulse responses of the backward variable and the distribution's inputs
# ======================================================================================


def _impulse_bases(
    problem: ReductionProblem, horizon: int, sketch_size: int, tol: float, seed: int
) -> tuple[dict, dict]:
    """Per block, the leading left singular vectors of the backward variable's
    impulse responses, and of the inputs w scaled by their singular values.

    Each aggregate variable's responses are scaled to unit Frobenius norm, so
    that the units of the aggregates do not matter.

    """
    layout = problem.layout
    n_aggregates = len(layout.aggregates)
    n_columns = n_aggregates * (horizon + 2)
    size = min(
        sketch_size, n_columns, *(lay.size - 1 for lay in layout.blocks.values())
    )
    n_horizons = _n_horizons(horizon)
    x = problem.steady_state
    sweep = functools.partial(
        _sweep,
        as_partial(problem.residuals),
        x,
        jnp.zeros(problem.n_shocks, x.dtype),
        layout=layout,
        horizon=horizon,
    )

    zeros = jnp.zeros(n_aggregates)
    norms = sweep(
        dict.fromkeys(layout.blocks, (zeros, zeros)), None, accumulate=_squared_norms
    )
    weights = {
        b: tuple(
            jnp.where(n > 0, 1 / jnp.sqrt(jnp.where(n > 0, n, 1.0)), 0.0) for n in pair
        )
        for b, pair in norms.items()
    }

    key_v, key_w = jax.random.split(jax.random.key(seed))
    omegas = (
        jax.random.normal(key_v, (n_horizons, n_aggregates, size)),
        jax.random.normal(key_w, (n_horizons, n_aggregates, size)),
    )
    sketches = sweep(
        {
            b: (jnp.zeros((lay.backward_size, size)), jnp.zeros((lay.size - 1, size)))
            for b, lay in layout.blocks.items()
        },
        (weights, omegas),
        accumulate=_sketch,
    )
    ranges = {
        b: tuple(jnp.linalg.qr(s)[0] for s in pair) for b, pair in sketches.items()
    }
    zeros = jnp.zeros((n_horizons, size, n_aggregates))
    projections = sweep(
        dict.fromkeys(layout.blocks, (zeros, zeros)),
        (weights, ranges),
        accumulate=_project,
    )

    def rank(s: Array) -> int:
        r = _rank(s, tol)
        if r > size - _OVERSAMPLING and size < n_columns:
            warnings.warn(
                f"{r} directions are above tol, too close to the sketch's {size} "
                "columns for the randomized range finder to be accurate; increase "
                "sketch_size (or tol).",
                stacklevel=4,
            )
        return r

    backward, inputs = {}, {}
    for b, pair in projections.items():
        (qv, qw), (pv, pw) = ranges[b], pair
        u, s, _ = jnp.linalg.svd(
            jnp.moveaxis(pv, 1, 0).reshape(size, -1), full_matrices=False
        )
        backward[b] = (qv @ u[:, : rank(s)], s)
        u, s, _ = jnp.linalg.svd(
            jnp.moveaxis(pw, 1, 0).reshape(size, -1), full_matrices=False
        )
        r = rank(s)
        inputs[b] = qw @ (u[:, :r] * s[:r])
    return backward, inputs


# Accumulators of `_sweep`: (carry, start, rows, v, w, data) -> carry.


def _squared_norms(
    carry: dict, _start: Array, _rows: Array, v: dict, w: dict, _data: None
) -> dict:
    return {
        b: (nv + (v[b] ** 2).sum((0, 2)), nw + (w[b] ** 2).sum((0, 2)))
        for b, (nv, nw) in carry.items()
    }


def _sketch(
    carry: dict, start: Array, _rows: Array, v: dict, w: dict, data: tuple
) -> dict:
    """Add the chunk's weighted responses times random vectors."""
    weights, (omega_v, omega_w) = data
    chunk = v[next(iter(v))].shape[0]
    ov = jax.lax.dynamic_slice_in_dim(omega_v, start, chunk)
    ow = jax.lax.dynamic_slice_in_dim(omega_w, start, chunk)
    out = {}
    for b, (sv, sw) in carry.items():
        cv, cw = weights[b]
        out[b] = (
            sv + jnp.einsum("hmn,hmp->np", cv[:, None] * v[b], ov),
            sw + jnp.einsum("hmn,hmp->np", cw[:, None] * w[b], ow),
        )
    return out


def _project(
    carry: dict, start: Array, _rows: Array, v: dict, w: dict, data: tuple
) -> dict:
    """Store the chunk's weighted responses in the coordinates of the ranges."""
    weights, ranges = data
    out = {}
    for b, (pv, pw) in carry.items():
        qv, qw = ranges[b]
        cv, cw = weights[b]
        out[b] = (
            jax.lax.dynamic_update_slice_in_dim(
                pv, jnp.einsum("np,hmn->hpm", qv, cv[:, None] * v[b]), start, 0
            ),
            jax.lax.dynamic_update_slice_in_dim(
                pw, jnp.einsum("np,hmn->hpm", qw, cw[:, None] * w[b]), start, 0
            ),
        )
    return out


_OVERSAMPLING = 10
"""Sketch columns beyond the rank the range finder needs to be accurate."""

_CHUNK = 64
"""Horizons whose responses are collected before they update a sketch: one
large matrix product instead of many rank-one updates of a large matrix."""


def _n_horizons(horizon: int) -> int:
    """Horizons -1 .. horizon, padded to whole chunks."""
    chunk = min(_CHUNK, horizon + 2)
    return -(-(horizon + 2) // chunk) * chunk


@functools.partial(jax.jit, static_argnames=("layout", "horizon", "accumulate"))
def _sweep(
    residuals: Callable,
    x: Array,
    eps: Array,
    init: dict,
    data: object,
    *,
    layout: Layout,
    horizon: int,
    accumulate: Callable,
) -> dict:
    """Fold `accumulate(carry, start, rows, v, w, data)` over chunks of
    horizons h = -1, 0, 1, .... When each aggregate variable has a unit impulse
    h periods ahead, for the chunk's horizons, which begin at index `start`
    (h + 1):

    - rows, shape (chunk, n_aggregates, n_aggregates), holds the aggregate
      rows with the distribution at its steady state: their direct dependence
      on the aggregates and that through the backward variables;
    - per block, v and w, shape (chunk, n_aggregates, n), hold the backward
      variable and the distribution's input.

    Horizons beyond `horizon` are zero."""
    n_aggregates = len(layout.aggregates)
    chunk = min(_CHUNK, horizon + 2)

    def responses(y_lag: Array, y: Array, y_lead: Array, v_lead: dict) -> tuple:
        lead = layout.join(
            aggregates=y_lead, blocks={b: (v, None) for b, v in v_lead.items()}
        )
        rows = residuals(
            x + layout.join(aggregates=y_lag),
            x + layout.join(aggregates=y),
            x + lead,
            eps,
        )
        aggregate_rows, block_rows = layout.split(rows)
        return aggregate_rows, {b: (-rv, -rd) for b, (rv, rd) in block_rows.items()}

    zero = jnp.zeros(n_aggregates)
    v_zero = {b: jnp.zeros(lay.backward_size) for b, lay in layout.blocks.items()}
    _, step = jax.linearize(responses, zero, zero, zero, v_zero)

    def one(unit: Array, h: Array, v_next: dict) -> tuple:
        return step(unit * (h == -1), unit * (h == 0), unit * (h == 1), v_next)

    def horizon_step(v_next: dict, h: Array) -> tuple:
        rows, out = jax.vmap(one, in_axes=(0, None, 0))(
            jnp.eye(n_aggregates), h, v_next
        )
        v = {b: pair[0] for b, pair in out.items()}
        masked = jax.tree.map(
            lambda part: jnp.where(h <= horizon, part, 0.0), (rows, out)
        )
        return v, masked

    def chunk_step(carry: tuple, start: Array) -> tuple:
        acc, v_next = carry
        v_next, (rows, out) = jax.lax.scan(
            horizon_step, v_next, start - 1 + jnp.arange(chunk)
        )
        v = {b: pair[0] for b, pair in out.items()}
        w = {b: pair[1] for b, pair in out.items()}
        return (accumulate(acc, start, rows, v, w, data), v_next), None

    v_start = {
        b: jnp.zeros((n_aggregates, lay.backward_size))
        for b, lay in layout.blocks.items()
    }
    starts = jnp.arange(0, _n_horizons(horizon), chunk)
    (acc, _), _ = jax.lax.scan(chunk_step, (init, v_start), starts)
    return acc


# ======================================================================================
# Balanced truncation of the distribution
# ======================================================================================


def _balanced_distribution(
    problem: ReductionProblem, block: str, inputs: Array, horizon: int, tol: float
) -> tuple[Projection, Array]:
    """The balanced basis of one block's distribution and its Hankel singular
    values; `inputs` (n_d, r) spans the inputs, scaled by importance.

    The Hankel matrix has blocks M Lambda^(i+j) inputs = E_(i+j)^T inputs, with
    the expectation vectors E_l = Lambda^T^l M^T. There is one per aggregate
    row that sees the distribution, usually a single one, so they are what we
    propagate.

    """
    x = problem.steady_state
    model = (
        as_partial(problem.residuals),
        x,
        jnp.zeros(problem.n_shocks, x.dtype),
    )
    static = {"layout": problem.layout, "block": block}

    observed = _observed_rows(*model, **static)
    observed = observed[:, np.asarray(jnp.abs(observed).max(axis=0) > 0)]
    blocks = _hankel_blocks(*model, observed, inputs, **static, horizon=horizon)
    n_out, n_in = blocks.shape[1], blocks.shape[2]
    index = np.arange(horizon + 1)
    hankel = blocks[index[:, None] + index[None, :]]  # (J+1, J+1, n_out, n_in)
    hankel = jnp.moveaxis(hankel, 2, 1).reshape((horizon + 1) * n_out, -1)
    u, s, vt = jnp.linalg.svd(hankel, full_matrices=False)
    r = _rank(s, tol)
    scale = 1 / jnp.sqrt(s[:r])
    right = (vt[:r].T * scale).reshape(horizon + 1, n_in, r)
    left = (u[:, :r] * scale).reshape(horizon + 1, n_out, r)
    basis, test = _balanced_bases(*model, observed, inputs, right, left, **static)
    return Projection(basis=basis, test=test), s


def _distribution_maps(
    residuals: Callable, x: Array, eps: Array, layout: Layout, block: str
) -> tuple:
    """Column-wise products with Lambda and Lambda^T, and the transpose of
    d -> (Lambda d, M d), for one block's lagged distribution d."""
    n_d = layout.blocks[block].size - 1

    def dynamics(d_lag: Array) -> tuple[Array, Array]:
        lag = x + layout.join(blocks={block: (None, d_lag)})
        aggregate_rows, block_rows = layout.split(residuals(lag, x, x, eps))
        return -block_rows[block][1], aggregate_rows

    _, linear = jax.linearize(dynamics, jnp.zeros(n_d))
    transpose = jax.linear_transpose(linear, jnp.zeros(n_d))
    lam = jax.vmap(lambda c: linear(c)[0], in_axes=1, out_axes=1)
    lam_t = jax.vmap(
        lambda c: transpose((c, jnp.zeros(len(layout.aggregates))))[0],
        in_axes=1,
        out_axes=1,
    )
    return lam, lam_t, transpose


@functools.partial(jax.jit, static_argnames=("layout", "block"))
def _observed_rows(
    residuals: Callable, x: Array, eps: Array, *, layout: Layout, block: str
) -> Array:
    """M^T, shape (n_d, n_aggregates)."""
    transpose = _distribution_maps(residuals, x, eps, layout, block)[2]
    n_d = layout.blocks[block].size - 1
    return jax.vmap(lambda u: transpose((jnp.zeros(n_d), u))[0], out_axes=1)(
        jnp.eye(len(layout.aggregates))
    )


@functools.partial(jax.jit, static_argnames=("layout", "block", "horizon"))
def _hankel_blocks(
    residuals: Callable,
    x: Array,
    eps: Array,
    observed: Array,
    inputs: Array,
    *,
    layout: Layout,
    block: str,
    horizon: int,
) -> Array:
    """E_l^T inputs for l = 0 .. 2 horizon, shape (2J+1, n_out, r)."""
    lam_t = _distribution_maps(residuals, x, eps, layout, block)[1]

    def body(expectations: Array, _: None) -> tuple:
        return lam_t(expectations), expectations.T @ inputs

    return jax.lax.scan(body, observed, None, length=2 * horizon + 1)[1]


@functools.partial(jax.jit, static_argnames=("layout", "block"))
def _balanced_bases(
    residuals: Callable,
    x: Array,
    eps: Array,
    observed: Array,
    inputs: Array,
    right: Array,
    left: Array,
    *,
    layout: Layout,
    block: str,
) -> tuple[Array, Array]:
    lam, lam_t, _ = _distribution_maps(residuals, x, eps, layout, block)
    n_d, r = observed.shape[0], right.shape[2]

    # basis = sum_j Lambda^j inputs right_j, by Horner's scheme.
    def reachable(acc: Array, right_j: Array) -> tuple:
        return lam(acc) + inputs @ right_j, None

    basis, _ = jax.lax.scan(reachable, jnp.zeros((n_d, r)), right[::-1])

    # test = sum_i E_i left_i.
    def observable(carry: tuple, left_i: Array) -> tuple:
        expectations, acc = carry
        return (lam_t(expectations), acc + expectations @ left_i), None

    (_, test), _ = jax.lax.scan(observable, (observed, jnp.zeros((n_d, r))), left)
    # In exact arithmetic test.T @ basis = I already, but the columns are
    # scaled by 1 / sqrt(s), which amplifies rounding. Orthonormal bases of
    # the same spans, with the test basis made dual to the basis, are well
    # conditioned.
    basis = jnp.linalg.qr(basis)[0]
    test = jnp.linalg.qr(test)[0]
    return basis, jnp.linalg.solve(test.T @ basis, test.T).T


def _rank(singular_values: Array, tol: float) -> int:
    s = np.asarray(singular_values)
    if s.size == 0 or s[0] == 0:
        return 0
    return int((s >= tol * s[0]).sum())
