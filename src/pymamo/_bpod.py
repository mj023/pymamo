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
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo.reduction import BlockReduction, Projection, ReductionProblem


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
    sweep, n_horizons = _impulse_sweep(problem, horizon)

    def squared_norms(carry: dict, _start: Array, v: dict, w: dict) -> dict:
        return {
            b: (nv + (v[b] ** 2).sum((0, 2)), nw + (w[b] ** 2).sum((0, 2)))
            for b, (nv, nw) in carry.items()
        }

    zeros = jnp.zeros(n_aggregates)
    norms = sweep(squared_norms, {b: (zeros, zeros) for b in layout.blocks})
    weights = {
        b: tuple(
            jnp.where(n > 0, 1 / jnp.sqrt(jnp.where(n > 0, n, 1.0)), 0.0) for n in pair
        )
        for b, pair in norms.items()
    }

    key_v, key_w = jax.random.split(jax.random.key(seed))
    omega_v = jax.random.normal(key_v, (n_horizons, n_aggregates, size))
    omega_w = jax.random.normal(key_w, (n_horizons, n_aggregates, size))

    def sketch(carry: dict, start: Array, v: dict, w: dict) -> dict:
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

    sketches = sweep(
        sketch,
        {
            b: (jnp.zeros((lay.size, size)), jnp.zeros((lay.size - 1, size)))
            for b, lay in layout.blocks.items()
        },
    )
    ranges = {
        b: tuple(jnp.linalg.qr(s)[0] for s in pair) for b, pair in sketches.items()
    }

    def project(carry: dict, start: Array, v: dict, w: dict) -> dict:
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

    projections = sweep(
        project,
        {
            b: (
                jnp.zeros((n_horizons, size, n_aggregates)),
                jnp.zeros((n_horizons, size, n_aggregates)),
            )
            for b in layout.blocks
        },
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


_OVERSAMPLING = 10
"""Sketch columns beyond the rank the range finder needs to be accurate."""

_CHUNK = 64
"""Horizons whose responses are collected before they update a sketch: one
large matrix product instead of many rank-one updates of a large matrix."""


def _impulse_sweep(problem: ReductionProblem, horizon: int):  # noqa: ANN202
    """A function that folds `accumulate(carry, start, v, w)` over chunks of
    horizons h = -1, 0, 1, ..., and their number. Per block, v and w have
    shape (chunk, n_aggregates, n): the backward variable and the
    distribution's input when each aggregate variable has a unit impulse h
    periods ahead, for the chunk's horizons, which begin at index `start`
    (h + 1). Horizons beyond `horizon` are zero."""
    layout = problem.layout
    x = problem.steady_state
    eps = jnp.zeros(problem.n_shocks, x.dtype)
    n_aggregates = len(layout.aggregates)
    chunk = min(_CHUNK, horizon + 2)
    n_chunks = -(-(horizon + 2) // chunk)

    def responses(y_lag: Array, y: Array, y_lead: Array, v_lead: dict) -> dict:
        lead = layout.join(
            aggregates=y_lead, blocks={b: (v, None) for b, v in v_lead.items()}
        )
        rows = problem.residuals(
            x + layout.join(aggregates=y_lag),
            x + layout.join(aggregates=y),
            x + lead,
            eps,
        )
        return {b: (-rv, -rd) for b, (rv, rd) in layout.split(rows)[1].items()}

    def sweep(accumulate, init):  # noqa: ANN001, ANN202
        @jax.jit
        def run(init: dict) -> dict:
            zero = jnp.zeros(n_aggregates)
            v_zero = {b: jnp.zeros(lay.size) for b, lay in layout.blocks.items()}
            _, step = jax.linearize(responses, zero, zero, zero, v_zero)

            def one(unit: Array, h: Array, v_next: dict) -> dict:
                return step(unit * (h == -1), unit * (h == 0), unit * (h == 1), v_next)

            def horizon_step(v_next: dict, h: Array) -> tuple:
                out = jax.vmap(one, in_axes=(0, None, 0))(
                    jnp.eye(n_aggregates), h, v_next
                )
                v = {b: pair[0] for b, pair in out.items()}
                keep = h <= horizon
                masked = {
                    b: tuple(jnp.where(keep, part, 0.0) for part in pair)
                    for b, pair in out.items()
                }
                return v, masked

            def chunk_step(carry: tuple, start: Array) -> tuple:
                acc, v_next = carry
                v_next, out = jax.lax.scan(
                    horizon_step, v_next, start - 1 + jnp.arange(chunk)
                )
                v = {b: pair[0] for b, pair in out.items()}
                w = {b: pair[1] for b, pair in out.items()}
                return (accumulate(acc, start, v, w), v_next), None

            v_start = {
                b: jnp.zeros((n_aggregates, lay.size))
                for b, lay in layout.blocks.items()
            }
            (acc, _), _ = jax.lax.scan(
                chunk_step, (init, v_start), chunk * jnp.arange(n_chunks)
            )
            return acc

        return run(init)

    return sweep, n_chunks * chunk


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
    layout = problem.layout
    x = problem.steady_state
    eps = jnp.zeros(problem.n_shocks, x.dtype)
    n_d = layout.blocks[block].size - 1
    n_aggregates = len(layout.aggregates)

    def dynamics(d_lag: Array) -> tuple[Array, Array]:
        """Lambda d_lag, and the aggregate rows' response M d_lag."""
        lag = x + layout.join(blocks={block: (None, d_lag)})
        aggregate_rows, block_rows = layout.split(problem.residuals(lag, x, x, eps))
        return -block_rows[block][1], aggregate_rows

    def maps() -> tuple:
        """Products with Lambda and Lambda^T, column by column."""
        _, linear = jax.linearize(dynamics, jnp.zeros(n_d))
        transpose = jax.linear_transpose(linear, jnp.zeros(n_d))
        lam = jax.vmap(lambda c: linear(c)[0], in_axes=1, out_axes=1)
        lam_t = jax.vmap(
            lambda c: transpose((c, jnp.zeros(n_aggregates)))[0],
            in_axes=1,
            out_axes=1,
        )
        return lam, lam_t, transpose

    @jax.jit
    def observed_rows() -> Array:
        """M^T, shape (n_d, n_aggregates)."""
        transpose = maps()[2]
        return jax.vmap(lambda u: transpose((jnp.zeros(n_d), u))[0], out_axes=1)(
            jnp.eye(n_aggregates)
        )

    observed = observed_rows()
    observed = observed[:, np.asarray(jnp.abs(observed).max(axis=0) > 0)]

    @jax.jit
    def hankel_blocks(observed: Array, inputs: Array) -> Array:
        """E_l^T inputs for l = 0 .. 2 horizon, shape (2J+1, n_out, r)."""
        lam_t = maps()[1]

        def body(expectations: Array, _: None) -> tuple:
            return lam_t(expectations), expectations.T @ inputs

        return jax.lax.scan(body, observed, None, length=2 * horizon + 1)[1]

    blocks = hankel_blocks(observed, inputs)
    n_out, n_in = blocks.shape[1], blocks.shape[2]
    index = np.arange(horizon + 1)
    hankel = blocks[index[:, None] + index[None, :]]  # (J+1, J+1, n_out, n_in)
    hankel = jnp.moveaxis(hankel, 2, 1).reshape((horizon + 1) * n_out, -1)
    u, s, vt = jnp.linalg.svd(hankel, full_matrices=False)
    r = _rank(s, tol)
    scale = 1 / jnp.sqrt(s[:r])
    right = (vt[:r].T * scale).reshape(horizon + 1, n_in, r)
    left = (u[:, :r] * scale).reshape(horizon + 1, n_out, r)

    @jax.jit
    def bases(observed: Array, inputs: Array, right: Array, left: Array) -> tuple:
        lam, lam_t, _ = maps()

        # basis = sum_j Lambda^j inputs right_j, by Horner's scheme.
        def reachable(acc: Array, right_j: Array) -> tuple:
            return lam(acc) + inputs @ right_j, None

        basis, _ = jax.lax.scan(reachable, jnp.zeros((n_d, r)), right[::-1])

        # test = sum_i E_i left_i.
        def observable(carry: tuple, left_i: Array) -> tuple:
            expectations, acc = carry
            return (lam_t(expectations), acc + expectations @ left_i), None

        (_, test), _ = jax.lax.scan(
            observable, (observed, jnp.zeros((n_d, r))), left
        )
        # In exact arithmetic test.T @ basis = I already, but the columns are
        # scaled by 1 / sqrt(s), which amplifies rounding. Orthonormal bases of
        # the same spans, with the test basis made dual to the basis, are well
        # conditioned.
        basis = jnp.linalg.qr(basis)[0]
        test = jnp.linalg.qr(test)[0]
        return basis, jnp.linalg.solve(test.T @ basis, test.T).T

    basis, test = bases(observed, inputs, right, left)
    return Projection(basis=basis, test=test), s


def _rank(singular_values: Array, tol: float) -> int:
    s = np.asarray(singular_values)
    if s.size == 0 or s[0] == 0:
        return 0
    return int((s >= tol * s[0]).sum())
