"""The user-facing declaration of a block of heterogeneous agents (pylcm-style)."""

import dataclasses
from collections.abc import Callable, Mapping
from types import MappingProxyType

import dags

from pymamo.agent_solvers import (
    EGM,
    INVERSE_MARGINAL_UTILITY,
    MARGINAL_UTILITY,
    GridSearch,
    LiquidMargin,
    PortfolioMargin,
    Solver,
    TwoAssetEGM,
)
from pymamo.grids import Grid, IrregSpacedGrid, LinSpacedGrid, LogSpacedGrid
from pymamo.processes import Process, RouwenhorstAR1Process
from pymamo.taste_shocks import ExtremeValueTasteShocks

_GRID_TYPES = (LinSpacedGrid, LogSpacedGrid, IrregSpacedGrid)
_PROCESS_TYPES = (RouwenhorstAR1Process,)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Agents:
    """A continuum of agents solving the same infinite-horizon problem.

    Functions are wired by argument name, as in pylcm. Names defined here are
    private to the block. Any other argument is either an aggregate variable of
    the `Model` in the same period (e.g. a price) or a parameter, looked up in
    `params[<block name>]` and then at the top level of the params.

    The discount factor is the parameter `discount_factor`, unless `functions`
    defines a function of that name (e.g. depending on a state).

    Current restrictions: any number of exogenous states, which are discretized
    processes. With `GridSearch` (the default), one endogenous state with a
    grid and a transition, and one or more actions, each with a grid, chosen
    subject to taste shocks; with `EGM`, the same endogenous state and one
    consumption action described by `liquid`, without taste shocks; with
    `TwoAssetEGM`, two endogenous states (a liquid and an illiquid asset), one
    consumption action described by `portfolio`, no transitions (the choices
    are the next states) and no taste shocks.

    """

    states: Mapping[str, Grid | Process]
    """Endogenous state (a grid) and exogenous states (discretized processes)."""

    actions: Mapping[str, Grid | None]
    """Choices. Grid search treats every combination of grid points as a discrete
    alternative; EGM needs no grid for its consumption action."""

    functions: Mapping[str, Callable]
    """Must include `utility`; may define any helper quantities."""

    state_transitions: Mapping[str, Callable]
    """Transition of the endogenous state; its value is available as
    `next_<state>` to the other functions and to the aggregates."""

    constraints: Mapping[str, Callable] = dataclasses.field(default_factory=dict)
    """Boolean functions; choices violating any of them have probability zero."""

    aggregates: Mapping[str, Callable] = dataclasses.field(default_factory=dict)
    """Aggregate quantities the block exports to the model, under these names.
    They receive agent variables with one entry per (state, choice) combination
    and `distribution`, the joint distribution over states and choices, so that
    e.g. `jnp.sum(next_assets * distribution)` is aggregate savings."""

    taste_shocks: ExtremeValueTasteShocks | None = None
    """Required by grid search: they make choices, and hence the linearization,
    smooth. Not supported by EGM yet."""

    liquid: LiquidMargin | None = None
    """Roles of the consumption-savings margin; required by EGM."""

    portfolio: PortfolioMargin | None = None
    """Roles of the two assets' margins; required by TwoAssetEGM."""

    solver: Solver = dataclasses.field(default_factory=GridSearch)

    def __post_init__(self) -> None:
        for field in (
            "states",
            "actions",
            "functions",
            "state_transitions",
            "constraints",
            "aggregates",
        ):
            object.__setattr__(
                self, field, MappingProxyType(dict(getattr(self, field)))
            )
        _validate(self)

    @property
    def endogenous_state(self) -> str:
        return self.endogenous_states[0]

    @property
    def endogenous_states(self) -> tuple[str, ...]:
        return tuple(n for n, s in self.states.items() if isinstance(s, _GRID_TYPES))

    @property
    def exogenous_states(self) -> tuple[str, ...]:
        return tuple(n for n, s in self.states.items() if isinstance(s, _PROCESS_TYPES))


def _validate(agents: Agents) -> None:
    errors = _structure_errors(agents) + _name_errors(agents)
    if isinstance(agents.solver, EGM):
        errors += _egm_errors(agents)
    elif isinstance(agents.solver, TwoAssetEGM):
        errors += _two_asset_errors(agents)
    else:
        errors += _grid_search_errors(agents)
    if errors:
        raise ValueError("Invalid Agents:\n  " + "\n  ".join(errors))


def _structure_errors(agents: Agents) -> list[str]:
    errors = []
    grids = [n for n, s in agents.states.items() if isinstance(s, _GRID_TYPES)]
    unknown = [
        n
        for n, s in agents.states.items()
        if not isinstance(s, _GRID_TYPES + _PROCESS_TYPES)
    ]
    if unknown:
        errors.append(f"States {unknown} are neither grids nor processes.")
    errors += [
        f"Process {n!r} needs n_points: agents need a discretized process."
        for n, s in agents.states.items()
        if isinstance(s, _PROCESS_TYPES) and s.n_points is None
    ]
    if isinstance(agents.solver, TwoAssetEGM):
        if len(grids) != 2:  # noqa: PLR2004
            errors.append(
                f"TwoAssetEGM needs two endogenous states (with grids), got {grids}."
            )
        if agents.state_transitions:
            errors.append(
                "With TwoAssetEGM the choices are the next states, so "
                "state_transitions must be empty; got "
                f"{sorted(agents.state_transitions)}."
            )
    elif len(grids) != 1:
        errors.append(
            f"Exactly one endogenous state (with a grid) is supported, got {grids}."
        )
    elif set(agents.state_transitions) != set(grids):
        errors.append(
            f"state_transitions must define exactly the endogenous state {grids[0]!r}"
            f"; processes have intrinsic transitions. Got "
            f"{sorted(agents.state_transitions)}."
        )
    if not agents.actions:
        errors.append("At least one action is required.")
    if "utility" not in agents.functions:
        errors.append("functions must include 'utility'.")
    return errors


def _name_errors(agents: Agents) -> list[str]:
    names: dict[str, list[str]] = {}
    for kind in ("states", "actions", "functions", "constraints", "aggregates"):
        for name in getattr(agents, kind):
            names.setdefault(name, []).append(kind)
    for state in agents.state_transitions:
        names.setdefault(f"next_{state}", []).append("state_transitions")
    if isinstance(agents.solver, TwoAssetEGM):
        for state in agents.endogenous_states:
            names.setdefault(f"next_{state}", []).append("choices")
    names.setdefault("distribution", []).append("reserved")
    clashes = {n: k for n, k in names.items() if len(k) > 1}
    return [f"Names are defined more than once: {clashes}."] if clashes else []


def _grid_search_errors(agents: Agents) -> list[str]:
    errors = []
    if agents.taste_shocks is None:
        errors.append(
            "Grid search needs taste_shocks: they make the choices smooth, as "
            "linearization requires."
        )
    bad_actions = [
        n for n, g in agents.actions.items() if not isinstance(g, _GRID_TYPES)
    ]
    if bad_actions:
        errors.append(f"Actions {bad_actions} need a grid for grid search.")
    if INVERSE_MARGINAL_UTILITY in agents.functions:
        errors.append(f"{INVERSE_MARGINAL_UTILITY!r} is only used by EGM.")
    return errors


def _egm_errors(agents: Agents) -> list[str]:
    liquid = agents.liquid
    if liquid is None:
        return ["EGM needs liquid=pm.LiquidMargin(...)."]
    errors = []
    if agents.taste_shocks is not None:
        errors.append("EGM does not support taste shocks yet.")
    if agents.constraints:
        errors.append(
            "EGM does not support constraints; the lowest point of the savings "
            "grid is the borrowing limit."
        )
    if set(agents.actions) != {liquid.action}:
        errors.append(
            f"EGM needs exactly one action, {liquid.action!r}; got "
            f"{sorted(agents.actions)}."
        )
    if liquid.state not in agents.state_transitions:
        errors.append(
            f"The liquid state {liquid.state!r} must be the endogenous state."
        )
    if "discount_factor" in agents.functions:
        errors.append("EGM does not support a discount_factor function yet.")
    missing = [
        n
        for n in (liquid.resources, liquid.post_decision_state)
        if n not in agents.functions
    ]
    if missing:
        return [*errors, f"liquid names functions {missing} that are not defined."]
    return errors + _egm_dependency_errors(agents, liquid)


def _egm_dependency_errors(agents: Agents, liquid: LiquidMargin) -> list[str]:
    errors = []
    functions = {
        k: v for k, v in agents.functions.items() if k != INVERSE_MARGINAL_UTILITY
    }
    post_args = set(dags.get_free_arguments(functions[liquid.post_decision_state]))
    if post_args != {liquid.resources, liquid.action}:
        errors.append(
            f"{liquid.post_decision_state!r} must be a function of "
            f"{liquid.resources!r} and {liquid.action!r} only, got {sorted(post_args)}."
        )
    else:
        value = functions[liquid.post_decision_state](
            **{liquid.resources: 1.3, liquid.action: 0.4}
        )
        if abs(float(value) - 0.9) > 1e-12:  # noqa: PLR2004
            errors.append(
                f"{liquid.post_decision_state!r} must equal {liquid.resources} - "
                f"{liquid.action}."
            )
    own = {*agents.states, *agents.actions}
    transition = agents.state_transitions.get(liquid.state, _none)
    used = (own | set(functions)) & set(dags.get_free_arguments(transition))
    if used - {liquid.post_decision_state}:
        errors.append(
            f"The transition of {liquid.state!r} may depend on "
            f"{liquid.post_decision_state!r} only among the agent's variables, got "
            f"{sorted(used)}."
        )
    utility = dags.concatenate_functions(functions, targets="utility")
    if liquid.state in dags.get_free_arguments(utility):
        errors.append(
            "With EGM, utility may not depend on the endogenous state "
            f"{liquid.state!r}."
        )
    inverse = agents.functions.get(INVERSE_MARGINAL_UTILITY)
    if inverse is not None:
        args = set(dags.get_free_arguments(inverse))
        if MARGINAL_UTILITY not in args:
            errors.append(
                f"{INVERSE_MARGINAL_UTILITY!r} needs the argument {MARGINAL_UTILITY!r}."
            )
        if args & ({liquid.state, liquid.action} | set(functions)):
            errors.append(
                f"{INVERSE_MARGINAL_UTILITY!r} may depend on exogenous states and "
                "parameters only, besides the marginal utility."
            )
    return errors


def _two_asset_errors(agents: Agents) -> list[str]:
    portfolio = agents.portfolio
    if portfolio is None:
        return ["TwoAssetEGM needs portfolio=pm.PortfolioMargin(...)."]
    errors = []
    if agents.taste_shocks is not None:
        errors.append("TwoAssetEGM does not support taste shocks.")
    if agents.constraints:
        errors.append(
            "TwoAssetEGM does not support constraints; the lowest grid points are "
            "the borrowing limits."
        )
    if set(agents.actions) != {portfolio.action}:
        errors.append(
            f"TwoAssetEGM needs exactly one action, {portfolio.action!r}; got "
            f"{sorted(agents.actions)}."
        )
    states = (portfolio.liquid, portfolio.illiquid)
    if set(states) != set(agents.endogenous_states):
        errors.append(
            f"portfolio names the assets {states}, but the endogenous states are "
            f"{agents.endogenous_states}."
        )
    if "discount_factor" in agents.functions:
        errors.append("TwoAssetEGM does not support a discount_factor function.")
    missing = [
        n
        for n in (portfolio.income, portfolio.adjustment_cost)
        if n not in agents.functions
    ]
    if missing:
        return [*errors, f"portfolio names functions {missing} that are not defined."]
    return errors + _two_asset_dependency_errors(agents, portfolio)


def _two_asset_dependency_errors(
    agents: Agents, portfolio: PortfolioMargin
) -> list[str]:
    errors = []
    functions = {
        k: v for k, v in agents.functions.items() if k != INVERSE_MARGINAL_UTILITY
    }
    own = {*agents.endogenous_states, portfolio.action}
    for target, allowed in ((portfolio.income, set()), ("utility", {portfolio.action})):
        used = set(
            dags.get_free_arguments(
                dags.concatenate_functions(functions, targets=target)
            )
        )
        if used & (own - allowed):
            errors.append(
                f"{target!r} may depend on the exogenous states, aggregate variables "
                f"and parameters only, got {sorted(used & (own - allowed))}."
            )
    cost_args = set(dags.get_free_arguments(functions[portfolio.adjustment_cost]))
    needed = {f"next_{portfolio.illiquid}", portfolio.illiquid}
    if not needed <= cost_args:
        errors.append(
            f"{portfolio.adjustment_cost!r} must take {sorted(needed)}, got "
            f"{sorted(cost_args)}."
        )
    inverse = agents.functions.get(INVERSE_MARGINAL_UTILITY)
    if inverse is not None and MARGINAL_UTILITY not in dags.get_free_arguments(inverse):
        errors.append(
            f"{INVERSE_MARGINAL_UTILITY!r} needs the argument {MARGINAL_UTILITY!r}."
        )
    return errors


def _none() -> None:
    return None
