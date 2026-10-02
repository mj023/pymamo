"""The user-facing declaration of a block of heterogeneous agents (pylcm-style)."""

import dataclasses
from collections.abc import Callable, Mapping
from types import MappingProxyType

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

    Current restrictions: exactly one endogenous state, which has a grid and a
    transition; any number of exogenous states, which are discretized processes;
    one or more actions, each with a grid, chosen subject to taste shocks.

    """

    states: Mapping[str, Grid | Process]
    """Endogenous state (a grid) and exogenous states (discretized processes)."""

    actions: Mapping[str, Grid]
    """Choices; every combination of grid points is a discrete alternative."""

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

    taste_shocks: ExtremeValueTasteShocks
    """Required: they make choices, and hence the linearization, smooth."""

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
        return next(n for n, s in self.states.items() if isinstance(s, _GRID_TYPES))

    @property
    def exogenous_states(self) -> tuple[str, ...]:
        return tuple(n for n, s in self.states.items() if isinstance(s, _PROCESS_TYPES))


def _validate(agents: Agents) -> None:
    errors = _structure_errors(agents) + _name_errors(agents)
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
    if len(grids) != 1:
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
    bad_actions = [
        n for n, g in agents.actions.items() if not isinstance(g, _GRID_TYPES)
    ]
    if bad_actions:
        errors.append(f"Actions {bad_actions} need a grid.")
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
    names.setdefault("distribution", []).append("reserved")
    clashes = {n: k for n, k in names.items() if len(k) > 1}
    return [f"Names are defined more than once: {clashes}."] if clashes else []
