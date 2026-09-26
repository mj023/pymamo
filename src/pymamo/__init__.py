"""Solution of macroeconomic (DSGE and HANK) models on GPUs with JAX."""

import jax

# Steady states and linearizations of heterogeneous-agent models need double
# precision; float32 would silently degrade every downstream result.
jax.config.update("jax_enable_x64", True)  # noqa: FBT003

from pymamo.exceptions import (  # noqa: E402
    BlanchardKahnError,
    PymamoError,
    SolverError,
    UnitRootError,
)
from pymamo.grids import IrregSpacedGrid, LinSpacedGrid, LogSpacedGrid  # noqa: E402
from pymamo.households import Households  # noqa: E402
from pymamo.linear_system import LinearSystem  # noqa: E402
from pymamo.linearize import linearize  # noqa: E402
from pymamo.model import Model, SteadyState, SteadyStateError  # noqa: E402
from pymamo.processes import RouwenhorstAR1Process  # noqa: E402
from pymamo.solution import (  # noqa: E402
    SolutionStatus,
    SolverMethod,
    StateSpaceSolution,
)
from pymamo.solve import solve  # noqa: E402
from pymamo.solvers import (  # noqa: E402
    solve_cyclic_reduction,
    solve_newton,
    solve_qz,
)
from pymamo.taste_shocks import ExtremeValueTasteShocks  # noqa: E402

__all__ = [
    "BlanchardKahnError",
    "ExtremeValueTasteShocks",
    "Households",
    "IrregSpacedGrid",
    "LinSpacedGrid",
    "LinearSystem",
    "LogSpacedGrid",
    "Model",
    "PymamoError",
    "RouwenhorstAR1Process",
    "SolutionStatus",
    "SolverError",
    "SolverMethod",
    "StateSpaceSolution",
    "SteadyState",
    "SteadyStateError",
    "UnitRootError",
    "linearize",
    "solve",
    "solve_cyclic_reduction",
    "solve_newton",
    "solve_qz",
]
