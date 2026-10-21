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

from pymamo.reduction._bayer_luetticke import BayerLuetticke
from pymamo.reduction._bpod import BPOD
from pymamo.reduction._core import (
    BlockLayout,
    BlockReduction,
    BlockStructureError,
    Layout,
    Projection,
    ReducedBasis,
    ReductionMethod,
    ReductionProblem,
    Residuals,
    as_partial,
    check_block_structure,
)

__all__ = [
    "BPOD",
    "BayerLuetticke",
    "BlockLayout",
    "BlockReduction",
    "BlockStructureError",
    "Layout",
    "Projection",
    "ReducedBasis",
    "ReductionMethod",
    "ReductionProblem",
    "Residuals",
    "as_partial",
    "check_block_structure",
]
