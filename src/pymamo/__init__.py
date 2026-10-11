"""Solution of macroeconomic (DSGE and HANK) models on GPUs with JAX."""

import jax

# Steady states and linearizations of heterogeneous-agent models need double
# precision; float32 would silently degrade every downstream result.
jax.config.update("jax_enable_x64", True)  # noqa: FBT003

from pymamo import estimation  # noqa: E402
from pymamo._bayer_luetticke import BayerLuetticke  # noqa: E402
from pymamo._bpod import BPOD  # noqa: E402
from pymamo.agent_solvers import EGM, GridSearch, LiquidMargin  # noqa: E402
from pymamo.agents import Agents  # noqa: E402
from pymamo.exceptions import (  # noqa: E402
    BlanchardKahnError,
    PymamoError,
    SolverError,
    UnitRootError,
)
from pymamo.grids import IrregSpacedGrid, LinSpacedGrid, LogSpacedGrid  # noqa: E402
from pymamo.linear_system import LinearSystem  # noqa: E402
from pymamo.linearize import linearize  # noqa: E402
from pymamo.model import (  # noqa: E402
    AgentSteadyState,
    Model,
    SteadyState,
    SteadyStateError,
)
from pymamo.perfect_foresight import PerfectForesightPath  # noqa: E402
from pymamo.processes import RouwenhorstAR1Process  # noqa: E402
from pymamo.reduction import (  # noqa: E402
    BlockReduction,
    Projection,
    ReducedBasis,
    ReductionProblem,
)
from pymamo.sequence_space import (  # noqa: E402
    SequenceSpaceSolution,
    SequenceSpaceSystem,
    solve_sequence_space,
)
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
    "BPOD",
    "EGM",
    "AgentSteadyState",
    "Agents",
    "BayerLuetticke",
    "BlanchardKahnError",
    "BlockReduction",
    "ExtremeValueTasteShocks",
    "GridSearch",
    "IrregSpacedGrid",
    "LinSpacedGrid",
    "LinearSystem",
    "LiquidMargin",
    "LogSpacedGrid",
    "Model",
    "PerfectForesightPath",
    "Projection",
    "PymamoError",
    "ReducedBasis",
    "ReductionProblem",
    "RouwenhorstAR1Process",
    "SequenceSpaceSolution",
    "SequenceSpaceSystem",
    "SolutionStatus",
    "SolverError",
    "SolverMethod",
    "StateSpaceSolution",
    "SteadyState",
    "SteadyStateError",
    "UnitRootError",
    "estimation",
    "linearize",
    "solve",
    "solve_cyclic_reduction",
    "solve_newton",
    "solve_qz",
    "solve_sequence_space",
]
