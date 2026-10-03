"""Reduced coordinates for the agent blocks of a model, applied before
linearization.

Each agent block contributes one variable per grid point for its backward
variable and for its distribution, so the full `LinearSystem` of a model with
fine grids is too large to solve. A `ReducedBasis` replaces each of these by a
few coefficients xi,

    x = x_ss + basis @ xi,

and the variable's residual rows r by their projection test.T @ r. Aggregate
variables and rows are unchanged. The reduction applies to the nonlinear
residual function, so linearizing it differentiates only in the directions of
the bases and the full Jacobians are never formed:

    basis = model.reduce(params, steady_state, method)
    system = model.linearize(params, steady_state, basis=basis)
    paths = basis.expand(pymamo.solve(system).impulse_response("Z", 40))

A reduction method is any callable that maps a `ReductionProblem` to a
`BlockReduction` per agent block; bases can also be built directly.

"""

import dataclasses
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo.exceptions import PymamoError

if TYPE_CHECKING:
    from pymamo.model import AgentSteadyState

Residuals = Callable[[Array, Array, Array, Array], Array]
"""F(x_lag, x, x_lead, eps), see `Model.residual_function`."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Projection:
    """Reduced coordinates of one variable of an agent block (its backward
    variable or its distribution) and of its residual rows."""

    basis: Array
    """Shape (n, k): the variable's deviation from the steady state is
    basis @ xi, for the k coefficients xi."""

    test: Array
    """Shape (n, k): the variable's residual rows r become test.T @ r. Must
    satisfy test.T @ basis = I, so that each coefficient's own row has unit
    slope in it, as each full row has in its own variable."""

    def __post_init__(self) -> None:
        basis, test = jnp.asarray(self.basis), jnp.asarray(self.test)
        if basis.ndim != 2 or basis.shape != test.shape:  # noqa: PLR2004
            raise ValueError(
                f"basis and test must be matrices of the same shape, got "
                f"{basis.shape} and {test.shape}."
            )
        if basis.shape[1] > basis.shape[0]:
            raise ValueError(
                f"A basis of {basis.shape[0]} values can have at most that many "
                f"columns, got {basis.shape[1]}."
            )
        deviation = float(jnp.abs(test.T @ basis - jnp.eye(basis.shape[1])).max())
        if not deviation <= 1e-6:  # noqa: PLR2004
            raise ValueError(
                f"test.T @ basis must be the identity; it differs by {deviation:.1e}."
            )
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "test", test)

    @classmethod
    def galerkin(cls, basis: Array) -> Projection:
        """Project the rows on the span of the basis itself, after
        orthonormalizing it."""
        orthonormal, _ = jnp.linalg.qr(jnp.asarray(basis))
        return cls(basis=orthonormal, test=orthonormal)

    @property
    def n_coefficients(self) -> int:
        return self.basis.shape[1]


@dataclasses.dataclass(frozen=True, kw_only=True)
class BlockReduction:
    """Reduced coordinates of one agent block."""

    backward: Projection
    """Of the backward variable, on the grid (size n_a * n_z)."""

    distribution: Projection
    """Of the distribution without its last cell (size n_a * n_z - 1)."""

    diagnostics: Mapping[str, Array] = dataclasses.field(
        default_factory=dict, compare=False
    )
    """What the reduction method reports, e.g. singular values."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class BlockLayout:
    backward_name: str
    """`Va` for EGM, `V` for grid search."""

    shape: tuple[int, int]
    """The block's grid, (n_a, n_z)."""

    @property
    def size(self) -> int:
        return self.shape[0] * self.shape[1]


@dataclasses.dataclass(frozen=True, kw_only=True)
class Layout:
    """The order of the full variable vector x, which the residual rows share:
    the aggregate variables, then per agent block its backward variable and its
    distribution without the last cell (see `Model.residual_function`)."""

    aggregates: tuple[str, ...]
    blocks: dict[str, BlockLayout]

    def __hash__(self) -> int:  # a static argument of compiled functions
        return hash((self.aggregates, tuple(self.blocks.items())))

    @property
    def n(self) -> int:
        return len(self.aggregates) + sum(2 * b.size - 1 for b in self.blocks.values())

    @property
    def var_names(self) -> tuple[str, ...]:
        names = list(self.aggregates)
        for block, layout in self.blocks.items():
            n_a, n_z = layout.shape
            cells = [f"{i},{j}" for i in range(n_a) for j in range(n_z)]
            names += [f"{block}.{layout.backward_name}[{c}]" for c in cells]
            names += [f"{block}.next_distribution[{c}]" for c in cells[:-1]]
        return tuple(names)

    def split(self, x: Array) -> tuple[Array, dict[str, tuple[Array, Array]]]:
        """Split the last axis of x (variables or rows) into the aggregate part
        and each block's backward and distribution parts."""
        return _split(
            x,
            len(self.aggregates),
            {b: (lay.size, lay.size - 1) for b, lay in self.blocks.items()},
        )

    def join(
        self,
        aggregates: Array | None = None,
        blocks: Mapping[str, tuple[Array | None, Array | None]] | None = None,
    ) -> Array:
        """The inverse of `split` for a single vector; parts left out are zero."""
        blocks = blocks or {}
        parts = [jnp.zeros(len(self.aggregates)) if aggregates is None else aggregates]
        for block, layout in self.blocks.items():
            backward, distribution = blocks.get(block, (None, None))
            parts += [
                jnp.zeros(layout.size) if backward is None else backward,
                jnp.zeros(layout.size - 1) if distribution is None else distribution,
            ]
        return jnp.concatenate(parts)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReducedBasis:
    """Reduced coordinates of every agent block of a model.

    The reduced variable vector stacks the aggregate variables, as in the full
    vector, then per block the coefficients of its backward variable and of its
    distribution. The reduced steady state has all coefficients zero.

    """

    layout: Layout
    """The full variable vector this basis reduces."""

    blocks: Mapping[str, BlockReduction]

    def __post_init__(self) -> None:
        blocks = dict(self.blocks)
        if set(blocks) != set(self.layout.blocks):
            raise ValueError(
                f"The basis must reduce every agent block, "
                f"{sorted(self.layout.blocks)}; got {sorted(blocks)}."
            )
        for block, layout in self.layout.blocks.items():
            for part, size in (
                ("backward", layout.size),
                ("distribution", layout.size - 1),
            ):
                n = getattr(blocks[block], part).basis.shape[0]
                if n != size:
                    raise ValueError(
                        f"The {part} basis of {block!r} has {n} rows; the block "
                        f"has {size} values."
                    )
        object.__setattr__(self, "blocks", {b: blocks[b] for b in self.layout.blocks})

    @property
    def n(self) -> int:
        """Length of the reduced variable vector."""
        return len(self.layout.aggregates) + sum(
            r.backward.n_coefficients + r.distribution.n_coefficients
            for r in self.blocks.values()
        )

    @property
    def var_names(self) -> tuple[str, ...]:
        names = list(self.layout.aggregates)
        for block, reduction in self.blocks.items():
            backward = self.layout.blocks[block].backward_name
            names += [
                f"{block}.{backward}_mode[{k}]"
                for k in range(reduction.backward.n_coefficients)
            ]
            names += [
                f"{block}.next_distribution_mode[{k}]"
                for k in range(reduction.distribution.n_coefficients)
            ]
        return tuple(names)

    def residual_function(
        self, residuals: Residuals, steady_state: Array
    ) -> tuple[Residuals, Array]:
        """The residuals in reduced coordinates, and the reduced steady state.

        Args:
            residuals: F(x_lag, x, x_lead, eps) on the full variable vector.
            steady_state: The full steady-state vector x_ss.

        """
        x_ss = jnp.asarray(steady_state)
        bases = tuple(  # in the layout's order; jit would sort a dict's keys
            (
                r.backward.basis,
                r.backward.test,
                r.distribution.basis,
                r.distribution.test,
            )
            for r in self.blocks.values()
        )
        aggregates_ss = self.layout.split(x_ss)[0]
        xi_ss = jnp.concatenate(
            [aggregates_ss, jnp.zeros(self.n - aggregates_ss.shape[0], x_ss.dtype)]
        )
        # The bases are arguments, not constants: compiled functions that close
        # over them would embed a copy, which does not fit in memory on fine
        # grids. A module-level function also lets compiled functions be reused.
        return (
            jax.tree_util.Partial(
                _reduced_residuals, as_partial(residuals), bases, x_ss
            ),
            xi_ss,
        )

    def expand(self, path: Array) -> dict[str, Array]:
        """Map reduced deviations from the steady state (e.g. an impulse
        response, shape (..., n)) back to the model's variables.

        Returns the aggregate variables, each of shape (...), and per block
        `<block>.<backward>` and `<block>.next_distribution` of shape
        (..., n_a, n_z); the distribution includes its last cell, so each
        deviation sums to zero.

        """
        path = jnp.asarray(path)
        aggregates, coefficients = self._split(path)
        out = {
            name: aggregates[..., i] for i, name in enumerate(self.layout.aggregates)
        }
        batch = path.shape[:-1]
        for block, (backward, distribution) in coefficients.items():
            reduction, layout = self.blocks[block], self.layout.blocks[block]
            out[f"{block}.{layout.backward_name}"] = (
                backward @ reduction.backward.basis.T
            ).reshape(*batch, *layout.shape)
            cells = distribution @ reduction.distribution.basis.T
            cells = jnp.concatenate([cells, -cells.sum(-1, keepdims=True)], axis=-1)
            out[f"{block}.next_distribution"] = cells.reshape(*batch, *layout.shape)
        return out

    def _split(self, xi: Array) -> tuple[Array, dict[str, tuple[Array, Array]]]:
        return _split(
            xi,
            len(self.layout.aggregates),
            {
                b: (r.backward.n_coefficients, r.distribution.n_coefficients)
                for b, r in self.blocks.items()
            },
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReductionProblem:
    """What a reduction method builds its bases from."""

    residuals: Residuals
    """F(x_lag, x, x_lead, eps) on the full variable vector, with the block
    structure `check_block_structure` verifies."""

    steady_state: Array
    """The full steady-state vector x_ss."""

    n_shocks: int

    layout: Layout

    agents: Mapping[str, AgentSteadyState]
    """Each block's steady state: backward variable, distribution, grid."""


class ReductionMethod(Protocol):
    def __call__(self, problem: ReductionProblem) -> Mapping[str, BlockReduction]:
        """One `BlockReduction` per agent block."""


class BlockStructureError(PymamoError):
    """The residuals lack the block structure reduction methods rely on."""


def check_block_structure(
    residuals: Residuals,
    steady_state: Array,
    n_shocks: int,
    layout: Layout,
    *,
    seed: int = 0,
) -> None:
    """Check, in random directions, how the agents' variables enter the residuals.

    Reduction methods treat each block as a system driven by the aggregates:
    its backward variable runs backward in time, its distribution forward. They
    need, for each block (with end-of-period storage, the "lagged" distribution
    is the one at the beginning of the period):

    - the current value of each agent variable enters only its own rows, with
      unit slope;
    - the backward variable enters no rows lagged, the distribution none as a
      lead;
    - the lagged distribution does not enter backward-variable rows;
    - a block's variables do not enter another block's rows.

    Raises:
        BlockStructureError: If any of these fails.

    """
    x_ss = jnp.asarray(steady_state)
    eps = jnp.zeros(n_shocks, x_ss.dtype)
    aggregates_ss, blocks_ss = layout.split(x_ss)
    rng = np.random.default_rng(seed)
    parts = [
        (block, part)
        for block in layout.blocks
        for part in ("backward", "distribution")
    ]
    directions = {}
    for block, part in parts:
        direction = {
            b: [jnp.zeros_like(v), jnp.zeros_like(d)] for b, (v, d) in blocks_ss.items()
        }
        index = 0 if part == "backward" else 1
        size = direction[block][index].shape[0]
        direction[block][index] = jnp.asarray(rng.standard_normal(size))
        directions[block, part] = jnp.concatenate(
            [jnp.zeros_like(aggregates_ss)]
            + [jnp.concatenate(direction[b]) for b in layout.blocks]
        )

    derivatives = _directional_derivatives(
        as_partial(residuals), (x_ss, x_ss, x_ss, eps), directions
    )

    names = {
        (b, p): f"{b}.{lay.backward_name}" if p == "backward" else f"{b}.distribution"
        for b, lay in layout.blocks.items()
        for p in ("backward", "distribution")
    }
    when = {0: "lagged", 1: "current", 2: "next-period"}
    for (block, part, position), rows in derivatives.items():
        aggregate_rows, block_rows = layout.split(rows)
        segments = {"aggregates": aggregate_rows} | {
            (b, p): values
            for b, pair in block_rows.items()
            for p, values in zip(("backward", "distribution"), pair, strict=True)
        }
        allowed = _allowed_dependence(block, part, position)
        tol = 1e-8 * max(1.0, float(jnp.abs(rows).max()))
        for segment, values in segments.items():
            if segment in allowed or float(jnp.abs(values).max(initial=0.0)) <= tol:
                continue
            row_name = "the aggregates" if segment == "aggregates" else names[segment]
            raise BlockStructureError(
                f"The rows of {row_name} depend on the {when[position]} value of "
                f"{names[block, part]}, which reduction methods rule out (see "
                "`check_block_structure`)."
            )
        if position == 1:
            direction = layout.split(directions[block, part])[1][block]
            expected = direction[0 if part == "backward" else 1]
            if float(jnp.abs(segments[block, part] - expected).max()) > tol:
                raise BlockStructureError(
                    f"The rows of {names[block, part]} do not have unit slope in "
                    "its current value (see `check_block_structure`)."
                )


@jax.jit
def _directional_derivatives(
    residuals: Residuals, primals: tuple, directions: dict
) -> dict:
    """The derivative of the residuals in each direction, applied to the lagged,
    current and next-period variables in turn."""
    out = {}
    for key, direction in directions.items():
        for position in range(3):
            tangents = [jnp.zeros_like(p) for p in primals]
            tangents[position] = direction
            out[(*key, position)] = jax.jvp(residuals, primals, tuple(tangents))[1]
    return out


def _allowed_dependence(block: str, part: str, position: int) -> set:
    """Row segments that may depend on (block, part) at position 0 (lagged),
    1 (current) or 2 (next-period); `check_block_structure` lists the rules."""
    if position == 1:
        return {(block, part)}  # where its slope must be one instead
    if position == 0 and part == "distribution":
        return {"aggregates", (block, "distribution")}
    if position == 2 and part == "backward":  # noqa: PLR2004
        return {"aggregates", (block, "backward"), (block, "distribution")}
    return set()


def as_partial(residuals: Residuals) -> jax.tree_util.Partial:
    """Residuals as a pytree, to pass as an argument of compiled functions;
    `Model.residual_function` already returns one."""
    if isinstance(residuals, jax.tree_util.Partial):
        return residuals
    return jax.tree_util.Partial(residuals)


def _reduced_residuals(
    residuals: Residuals,
    bases: tuple[tuple[Array, Array, Array, Array], ...],
    x_ss: Array,
    xi_lag: Array,
    xi: Array,
    xi_lead: Array,
    eps: Array,
) -> Array:
    """`ReducedBasis.residual_function`; `bases` holds per block the basis and
    test of its backward variable and of its distribution, in layout order."""
    sizes = {i: (vb.shape[0], db.shape[0]) for i, (vb, _, db, _) in enumerate(bases)}
    coefficients = {
        i: (vb.shape[1], db.shape[1]) for i, (vb, _, db, _) in enumerate(bases)
    }
    n_aggregates = x_ss.shape[0] - sum(v + d for v, d in sizes.values())
    _, blocks_ss = _split(x_ss, n_aggregates, sizes)

    def full(xi: Array) -> Array:
        aggregates, parts = _split(xi, n_aggregates, coefficients)
        out = [aggregates]
        for i, (backward, distribution) in parts.items():
            backward_basis, _, distribution_basis, _ = bases[i]
            backward_ss, distribution_ss = blocks_ss[i]
            out += [
                backward_ss + backward_basis @ backward,
                distribution_ss + distribution_basis @ distribution,
            ]
        return jnp.concatenate(out)

    rows = residuals(full(xi_lag), full(xi), full(xi_lead), eps)
    aggregate_rows, block_rows = _split(rows, n_aggregates, sizes)
    out = [aggregate_rows]
    for i, (backward, distribution) in block_rows.items():
        _, backward_test, _, distribution_test = bases[i]
        out += [backward_test.T @ backward, distribution_test.T @ distribution]
    return jnp.concatenate(out)


def _split(
    x: Array, n_aggregates: int, sizes: Mapping[str, tuple[int, int]]
) -> tuple[Array, dict[str, tuple[Array, Array]]]:
    """Split the last axis into the aggregate part and per block two parts of
    the given sizes."""
    parts = {}
    offset = n_aggregates
    for block, (n_backward, n_distribution) in sizes.items():
        middle = offset + n_backward
        end = middle + n_distribution
        parts[block] = (x[..., offset:middle], x[..., middle:end])
        offset = end
    if offset != x.shape[-1]:
        raise ValueError(
            f"Expected {offset} entries on the last axis, got {x.shape[-1]}."
        )
    return x[..., :n_aggregates], parts
