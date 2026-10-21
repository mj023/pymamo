"""Analysis of a `Model` declaration: what each name is, what must be stored in
the variable vector, which parameters are needed, and the graph that evaluates
one period.

Within a period, the model's functions and the agent blocks form one dags graph.
Each block is a node: it takes the aggregate variables it uses and returns its
aggregates. The inputs of the graph are the states, the unknowns and the
parameters; a loop that does not pass through one of them is an error.

"""

import dataclasses
import inspect
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import dags
import dags.exceptions

from pymamo._agents import AgentKernel
from pymamo._kernels import make_kernel
from pymamo._params import ParamSpec, Template
from pymamo.processes import RouwenhorstAR1Process

if TYPE_CHECKING:
    from pymamo.model import Model

PROCESS_TYPES = (RouwenhorstAR1Process,)

AGENT_INPUTS = "_agent_inputs"
"""Graph input holding, per block, its arrays (value function, distribution,
grid) and its parameters."""

AgentNode = Callable[..., object]


@dataclasses.dataclass(frozen=True)
class ModelStructure:
    exogenous_states: tuple[str, ...]
    """States following a process; each brings a shock of the same name."""

    endogenous_states: tuple[str, ...]
    """States whose law of motion is a function of this period's variables."""

    unknowns: tuple[str, ...]

    leads: tuple[str, ...]
    """Variables (neither states nor unknowns) whose next-period value an
    equilibrium condition uses; they are stored in the variable vector."""

    kernels: Mapping[str, AgentKernel]

    agent_variables: Mapping[str, tuple[str, ...]]
    """Model variables each agent block uses."""

    params: ParamSpec

    @property
    def stored(self) -> tuple[str, ...]:
        """Aggregate entries of the variable vector, in order."""
        return (
            *self.exogenous_states,
            *self.endogenous_states,
            *self.unknowns,
            *self.leads,
        )


def analyze(model: Model) -> ModelStructure:
    analysis = _Analysis(model)
    analysis.check_definitions()
    analysis.check_laws_of_motion()
    analysis.check_functions()
    analysis.check_conditions()
    analysis.check_agents()
    if not analysis.errors:
        analysis.check_loops()
    if analysis.errors:
        raise ValueError("Invalid Model:\n  " + "\n  ".join(analysis.errors))
    return analysis.structure()


def period_graph(
    model: Model,
    structure: ModelStructure,
    agent_node: Callable[[str, AgentKernel], AgentNode],
) -> Callable[..., dict]:
    """dags function computing every function output, agent aggregate and agent
    block result (under the block's name) of one period.

    `agent_node(block, kernel)` returns the function evaluating a block; it is
    called with `_agent_inputs` and the model variables the block uses.
    """
    functions: dict[str, Callable] = dict(model.functions)
    for block, kernel in structure.kernels.items():
        functions[block] = _with_signature(
            agent_node(block, kernel),
            (AGENT_INPUTS, *structure.agent_variables[block]),
        )
        for name in kernel.agents.aggregates:
            functions[name] = _aggregate_getter(block, name)
    return dags.concatenate_functions(
        functions, targets=list(functions), return_type="dict"
    )


class _Analysis:
    """Collects errors, parameters and leads while checking a `Model`."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.errors: list[str] = []
        self.kernels = {b: make_kernel(a) for b, a in model.agents.items()}
        self.exogenous = tuple(
            n for n, law in model.laws_of_motion.items() if _is_process(law)
        )
        self.endogenous = tuple(
            n for n in model.laws_of_motion if n not in self.exogenous
        )
        self.aggregates = {
            name: block
            for block, agents in model.agents.items()
            for name in agents.aggregates
        }
        self.variables = {
            *model.laws_of_motion,
            *model.unknowns,
            *model.functions,
            *self.aggregates,
        }
        self.model_params: Template = {}
        self.block_params: dict[str, Template] = {b: {} for b in model.agents}
        self.agent_variables: dict[str, list[str]] = {b: [] for b in model.agents}
        self.leads: list[str] = []

    def structure(self) -> ModelStructure:
        return ModelStructure(
            exogenous_states=self.exogenous,
            endogenous_states=self.endogenous,
            unknowns=tuple(self.model.unknowns),
            leads=tuple(self.leads),
            kernels=self.kernels,
            agent_variables={b: tuple(v) for b, v in self.agent_variables.items()},
            params=ParamSpec(model=self.model_params, blocks=self.block_params),
        )

    # ----------------------------------------------------------------------------
    # Names
    # ----------------------------------------------------------------------------

    def check_definitions(self) -> None:
        model = self.model
        kinds: dict[str, list[str]] = {}
        for name in model.laws_of_motion:
            kinds.setdefault(name, []).append("laws_of_motion")
        for name in model.unknowns:
            kinds.setdefault(name, []).append("unknowns")
        for name in model.functions:
            kinds.setdefault(name, []).append("functions")
        for name, block in self.aggregates.items():
            kinds.setdefault(name, []).append(f"aggregates of {block!r}")
        for name in model.agents:
            kinds.setdefault(name, []).append("agents")
        self.errors += [
            f"{name!r} is defined more than once: in {', '.join(k)}."
            for name, k in kinds.items()
            if len(k) > 1
        ]
        self.errors += [
            f"{name!r}: names starting with 'next_' are reserved for leads."
            for name in kinds
            if name.startswith("next_")
        ]
        if AGENT_INPUTS in kinds:
            self.errors.append(f"{AGENT_INPUTS!r} is a reserved name.")
        for block, kernel in self.kernels.items():
            local = {*kernel.variables, "distribution"}
            self.errors += [
                f"{name!r} is defined in agents {block!r} and in the model."
                for name in sorted(local & set(kinds))
            ]

    # ----------------------------------------------------------------------------
    # Model-level functions
    # ----------------------------------------------------------------------------

    def check_laws_of_motion(self) -> None:
        for name, law in self.model.laws_of_motion.items():
            if _is_process(law):
                if law.runtime_param_names:
                    self.model_params[name] = dict.fromkeys(law.runtime_param_names)
            elif callable(law):
                self._check_args(f"The law of motion of {name!r}", law)
            else:
                self.errors.append(
                    f"The law of motion of {name!r} must be a function or a process."
                )

    def check_functions(self) -> None:
        for name, fn in self.model.functions.items():
            self._check_args(f"Function {name!r}", fn)

    def _check_args(self, what: str, fn: Callable) -> None:
        for arg in dags.get_free_arguments(fn):
            if arg.startswith("next_"):
                self.errors.append(
                    f"{what} uses the lead {arg!r}; only equilibrium conditions "
                    "may use leads."
                )
            elif arg in self.model.agents:
                self.errors.append(f"{what} uses the agent block name {arg!r}.")
            elif arg not in self.variables:
                self.model_params[arg] = None

    def check_conditions(self) -> None:
        model = self.model
        if len(set(model.unknowns)) != len(model.unknowns):
            self.errors.append(f"unknowns contains duplicates: {model.unknowns}.")
        if len(model.unknowns) != len(model.equilibrium_conditions):
            self.errors.append(
                f"{len(model.unknowns)} unknown(s) need as many equilibrium "
                f"conditions, got {len(model.equilibrium_conditions)}."
            )
        stored = {*model.laws_of_motion, *model.unknowns}
        for name, fn in model.equilibrium_conditions.items():
            for arg in dags.get_free_arguments(fn):
                base = arg.removeprefix("next_")
                if arg == base:
                    if arg in model.agents:
                        self.errors.append(
                            f"Equilibrium condition {name!r} uses the agent block "
                            f"name {arg!r}."
                        )
                    elif arg not in self.variables:
                        self.model_params[arg] = None
                elif base not in self.variables:
                    self.errors.append(
                        f"Equilibrium condition {name!r} uses {arg!r}, but {base!r} "
                        "is not a model variable."
                    )
                elif base not in stored and base not in self.leads:
                    self.leads.append(base)

    # ----------------------------------------------------------------------------
    # Agents
    # ----------------------------------------------------------------------------

    def check_agents(self) -> None:
        for block, kernel in self.kernels.items():
            args = dict.fromkeys(
                (
                    *kernel.external_args,
                    *kernel.aggregate_external_args,
                    *kernel.builtin_param_names,
                )
            )
            for arg in args:
                self._check_agent_arg(block, kernel, arg)

    def _check_agent_arg(self, block: str, kernel: AgentKernel, arg: str) -> None:
        if arg.startswith("next_"):
            self.errors.append(
                f"Agents {block!r} use the lead {arg!r}; only equilibrium "
                "conditions may use leads."
            )
        elif arg in self.model.agents:
            self.errors.append(f"Agents {block!r} use the agent block name {arg!r}.")
        elif arg in self.variables:
            self.agent_variables[block].append(arg)
        else:
            self.block_params[block][arg] = kernel.nested_param_template(arg)

    # ----------------------------------------------------------------------------
    # Loops within a period
    # ----------------------------------------------------------------------------

    def check_loops(self) -> None:
        structure = self.structure()
        try:
            period_graph(self.model, structure, lambda _block, _kernel: _noop)
        except dags.exceptions.CyclicDependencyError as error:
            self.errors.append(
                "Variables depend on each other within a period (agent blocks "
                "appear under their name). Declare one variable of each loop as an "
                "unknown and add an equilibrium condition that pins it down. "
                f"{error}"
            )


def _is_process(law: object) -> bool:
    return isinstance(law, PROCESS_TYPES)


def _noop(**_kwargs: object) -> None:
    return None


def _with_signature(fn: Callable, args: tuple[str, ...]) -> Callable:
    def wrapper(**kwargs: object) -> object:
        return fn(**kwargs)

    wrapper.__signature__ = inspect.Signature(
        [inspect.Parameter(a, inspect.Parameter.KEYWORD_ONLY) for a in args]
    )
    return wrapper


def _aggregate_getter(block: str, name: str) -> Callable:
    def getter(**kwargs: object) -> object:
        return kwargs[block].aggregates[name]

    return _with_signature(getter, (block,))


def _call(fn: Callable, available: Mapping) -> Any:  # noqa: ANN401
    args = dags.get_free_arguments(fn)
    missing = [a for a in args if a not in available]
    if missing:
        raise KeyError(f"{getattr(fn, '__name__', fn)!r} needs {missing}.")
    return fn(**{a: available[a] for a in args})


def _prefixed(ns: Mapping) -> dict:
    return {f"next_{k}": v for k, v in ns.items()}
