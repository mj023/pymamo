"""Steady states of a `Model`.

- In full (`Model.steady_state`): Newton's method on the aggregates, with every
  agent block solved on its grid at each trial point.
- From a reduced basis across parameters (`Model.steady_state_basis`, then
  `Model.steady_state(..., basis=...)`): solved in full at training draws once,
  then for any parameters by a few Gauss-Newton steps in a handful of
  coefficients per block; see `pymamo.steady_state._reduced`.

"""

from pymamo.steady_state._reduced import BlockSteadyStateBasis, SteadyStateBasis
from pymamo.steady_state._types import AgentSteadyState, SteadyState, SteadyStateError

__all__ = [
    "AgentSteadyState",
    "BlockSteadyStateBasis",
    "SteadyState",
    "SteadyStateBasis",
    "SteadyStateError",
]
