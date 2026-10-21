"""The results of a steady-state solve."""

import dataclasses
from typing import NamedTuple

import jax
from jax import Array

from pymamo._agents import AgentGrid, AgentPeriod
from pymamo._egm import EGMGrid
from pymamo.exceptions import PymamoError


class SteadyStateError(PymamoError):
    """The steady state could not be computed."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class AgentSteadyState:
    backward: Array
    """The block's backward variable, shape (n_a, n_z): the value function
    (grid search) or the marginal value of the endogenous state (EGM); with two
    assets their marginal values, shape (2, n_liquid, n_illiquid, n_z)."""

    distribution: Array
    """Distribution over agent states, shape (n_a, n_z), or (n_liquid,
    n_illiquid, n_z) with two assets."""

    choices: dict[str, Array]
    """Agent variables: per (state, choice) for grid search, shape
    (n_a, n_z, n_choices); at the optimal choice for EGM, shape (n_a, n_z), and
    with two assets, the distribution's shape."""

    choice_probabilities: Array | None
    """Shape (n_a, n_z, n_choices); None for EGM."""

    grid: AgentGrid | EGMGrid


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class SteadyState:
    values: dict[str, Array]
    """States, unknowns, function outputs and agent aggregates."""

    agents: dict[str, AgentSteadyState]

    x: Array
    """The steady state as the variable vector of the `LinearSystem`."""

    n_iter: Array
    """Newton steps on the aggregates that the solve took."""


class AgentOutcome(NamedTuple):
    period: AgentPeriod
    aggregates: dict[str, Array]
    backward: Array | None = None
    distribution: Array | None = None
    vfi_converged: Array | None = None
    distribution_converged: Array | None = None
