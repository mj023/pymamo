"""The user-facing declaration of a heterogeneous-household block (pylcm-style)."""

import dataclasses
from collections.abc import Callable, Mapping
from types import MappingProxyType

from pymamo.grids import Grid, IrregSpacedGrid, LinSpacedGrid, LogSpacedGrid
from pymamo.processes import Process, RouwenhorstAR1Process
from pymamo.taste_shocks import ExtremeValueTasteShocks

_GRID_TYPES = (LinSpacedGrid, LogSpacedGrid, IrregSpacedGrid)
_PROCESS_TYPES = (RouwenhorstAR1Process,)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Households:
    """A continuum of households solving the same infinite-horizon problem.

    Functions are wired by argument name, as in pylcm. Besides the household's own
    states, actions and functions, arguments may name aggregate states and
    aggregate functions of the `Model` (e.g. prices), or parameters.

    Current restrictions: exactly one endogenous state, which has a grid and a
    transition; any number of exogenous states, which are discretized processes;
    one or more actions, each with a grid, chosen subject to taste shocks.

    """

    states: Mapping[str, Grid | Process]
    """Endogenous state (a grid) and exogenous states (processes)."""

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
    """Functions computing aggregate quantities. They receive household
    variables with one entry per (state, choice) combination and `distribution`,
    the joint distribution over states and choices, so that e.g.
    `jnp.sum(next_assets * distribution)` is aggregate savings."""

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


def _validate(households: Households) -> None:
    errors = _structure_errors(households) + _name_errors(households)
    if errors:
        raise ValueError("Invalid Households:\n  " + "\n  ".join(errors))


def _structure_errors(households: Households) -> list[str]:
    errors = []
    grids = [n for n, s in households.states.items() if isinstance(s, _GRID_TYPES)]
    unknown = [
        n
        for n, s in households.states.items()
        if not isinstance(s, _GRID_TYPES + _PROCESS_TYPES)
    ]
    if unknown:
        errors.append(f"States {unknown} are neither grids nor processes.")
    if len(grids) != 1:
        errors.append(
            f"Exactly one endogenous state (with a grid) is supported, got {grids}."
        )
    elif set(households.state_transitions) != set(grids):
        errors.append(
            f"state_transitions must define exactly the endogenous state {grids[0]!r}"
            f"; processes have intrinsic transitions. Got "
            f"{sorted(households.state_transitions)}."
        )
    if not households.actions:
        errors.append("At least one action is required.")
    bad_actions = [
        n for n, g in households.actions.items() if not isinstance(g, _GRID_TYPES)
    ]
    if bad_actions:
        errors.append(f"Actions {bad_actions} need a grid.")
    if "utility" not in households.functions:
        errors.append("functions must include 'utility'.")
    return errors


def _name_errors(households: Households) -> list[str]:
    names: dict[str, list[str]] = {}
    for kind in ("states", "actions", "functions", "constraints", "aggregates"):
        for name in getattr(households, kind):
            names.setdefault(name, []).append(kind)
    for state in households.state_transitions:
        names.setdefault(f"next_{state}", []).append("state_transitions")
    names.setdefault("distribution", []).append("reserved")
    clashes = {n: k for n, k in names.items() if len(k) > 1}
    return [f"Names are defined more than once: {clashes}."] if clashes else []
