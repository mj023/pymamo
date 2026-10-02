"""The user-facing model: agent blocks plus aggregate functions, laws of motion,
unknowns and equilibrium conditions. Computes the steady state and the
`LinearSystem`.

Timing and notation:

- Every aggregate variable is dated in the period it belongs to. States are
  predetermined: their value at t is known at the beginning of t. A state's law
  of motion is either a function of period-t variables, returning its value at
  t+1, or a process, which makes the state exogenous and brings a shock of the
  same name.
- Functions compute period-t variables from period-t variables. Agent blocks use
  period-t aggregate variables and export their aggregates.
- Unknowns are variables no function computes; each needs an equilibrium
  condition, a residual that is zero in equilibrium. Only equilibrium
  conditions may use leads: `next_<name>` is next period's value of a variable.

The variable vector x_t stacks the states, the unknowns, the variables used as
leads, and for each agent block its value function on the grid and its
distribution without the last cell (it equals one minus the rest), which removes
the unit root of mass conservation. Entries are stored when they are determined
(end-of-period timing, as in Dynare): endogenous states and distributions hold
their beginning-of-next-period values. See `Model.residual_function`.

"""

import dataclasses
import functools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

import dags
import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize
from jax import Array

from pymamo._agents import AgentGrid, AgentKernel, AgentPeriod
from pymamo._params import Params
from pymamo._structure import AGENT_INPUTS, analyze, period_graph
from pymamo.agents import Agents
from pymamo.exceptions import PymamoError
from pymamo.linear_system import LinearSystem
from pymamo.linearize import linearize
from pymamo.processes import Process


class SteadyStateError(PymamoError):
    """The steady state could not be computed."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class AgentSteadyState:
    value_function: Array
    """Value function, shape (n_a, n_z)."""

    distribution: Array
    """Distribution over agent states, shape (n_a, n_z)."""

    choice_probabilities: Array
    """Shape (n_a, n_z, n_choices)."""

    grid: AgentGrid


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class SteadyState:
    values: dict[str, Array]
    """States, unknowns, function outputs and agent aggregates."""

    agents: dict[str, AgentSteadyState]

    x: Array
    """The steady state as the variable vector of the `LinearSystem`."""


class _AgentOutcome(NamedTuple):
    period: AgentPeriod
    aggregates: dict[str, Array]
    value_function: Array | None = None
    distribution: Array | None = None
    vfi_converged: Array | None = None
    distribution_converged: Array | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class Model:
    """A heterogeneous-agent model; see the module docstring for timing."""

    agents: Mapping[str, Agents] = dataclasses.field(default_factory=dict)
    functions: Mapping[str, Callable] = dataclasses.field(default_factory=dict)
    laws_of_motion: Mapping[str, Callable | Process] = dataclasses.field(
        default_factory=dict
    )
    unknowns: tuple[str, ...] = ()
    equilibrium_conditions: Mapping[str, Callable] = dataclasses.field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        for field in (
            "agents",
            "functions",
            "laws_of_motion",
            "equilibrium_conditions",
        ):
            object.__setattr__(
                self, field, MappingProxyType(dict(getattr(self, field)))
            )
        object.__setattr__(self, "unknowns", tuple(self.unknowns))
        object.__setattr__(self, "_structure", analyze(self))

    # ----------------------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------------------

    @property
    def shocks(self) -> tuple[str, ...]:
        """One shock per exogenous state, named after it."""
        return self._structure.exogenous_states

    def get_params_template(self) -> dict[str, Any]:
        """All parameters the model needs, with None as placeholder values.

        Parameters of an agent block appear under its name. Any of them may move
        to the top level instead, where they apply to every block that uses them.
        """
        return self._structure.params.template()

    def steady_state(
        self,
        params: Params,
        initial_guess: Mapping[str, float] | None = None,
        *,
        tol: float = 1e-9,
        vfi_tol: float = 1e-12,
        distribution_tol: float = 1e-14,
    ) -> SteadyState:
        """Solve for the steady state by root-finding over the endogenous states
        and the unknowns; exogenous states are at their unconditional mean.

        For each guess, every agent block solves its problem by value function
        iteration and its stationary distribution by forward iteration; the
        residuals are the laws of motion of the endogenous states and the
        equilibrium conditions, with every variable at its steady-state value.

        Args:
            params: Parameters; see `get_params_template`.
            initial_guess: Starting values of the endogenous states and unknowns
                (default 0).
            tol: Maximum absolute residual of the aggregate conditions.
            vfi_tol: Convergence tolerance of value function iteration.
            distribution_tol: Convergence tolerance of the distributions.

        """
        model_params, block_params = self._structure.params.resolve(params)
        searched = self._searched
        guess = dict(initial_guess or {})
        unknown = set(guess) - set(searched)
        if unknown:
            raise ValueError(
                f"initial_guess names {sorted(unknown)}, which are neither "
                "endogenous states nor unknowns."
            )
        grids = self._build_grids(block_params)
        evaluate = jax.jit(
            functools.partial(
                self._steady_state_evaluation,
                vfi_tol=vfi_tol,
                distribution_tol=distribution_tol,
            )
        )
        warm_start = {"V": {b: jnp.zeros(g.shape) for b, g in grids.items()}}

        def aggregate_residuals(values: np.ndarray) -> np.ndarray:
            out = evaluate(
                jnp.asarray(values), model_params, block_params, grids, warm_start["V"]
            )
            if all(bool(jnp.all(jnp.isfinite(V))) for V in out["V"].values()):
                warm_start["V"] = out["V"]
            return np.asarray(out["residuals"])

        x0 = np.array([guess.get(n, 0.0) for n in searched], dtype=np.float64)
        if searched:
            x0 = scipy.optimize.root(
                aggregate_residuals, x0, method="hybr", options={"xtol": 1e-13}
            ).x
        out = evaluate(
            jnp.asarray(x0), model_params, block_params, grids, warm_start["V"]
        )
        self._fail_if_not_steady_state(out, tol)

        values = out["values"]
        agents = {
            b: AgentSteadyState(
                value_function=out["V"][b],
                distribution=out["D"][b],
                choice_probabilities=out["probabilities"][b],
                grid=grids[b],
            )
            for b in self.agents
        }
        x = jnp.concatenate(
            [
                jnp.asarray([values[n] for n in self._structure.stored]).reshape(-1),
                *(
                    jnp.concatenate(
                        [a.value_function.ravel(), a.distribution.ravel()[:-1]]
                    )
                    for a in agents.values()
                ),
            ]
        )
        return SteadyState(values=values, agents=agents, x=x)

    def residual_function(
        self, params: Params, steady_state: SteadyState
    ) -> Callable[[Array, Array, Array, Array], Array]:
        """F(x_lag, x, x_lead, eps), zero in equilibrium, on the steady-state grids.

        Every entry of x_t is dated when it is determined (end-of-period timing),
        so that each row dated t uses only period-t information and expectations
        of x_{t+1}: exogenous states, unknowns and lead variables hold their
        period-t value; endogenous states and distributions hold their value at
        the beginning of t+1, which is determined at t.

        """
        model_params, block_params = self._structure.params.resolve(params)
        structure = self._structure
        grids = {b: a.grid for b, a in steady_state.agents.items()}
        unpack = self._unpacker(grids)
        graph = period_graph(self, structure, _period_node)

        def F(x_lag: Array, x: Array, x_lead: Array, eps: Array) -> Array:
            shocks = dict(zip(structure.exogenous_states, eps, strict=True))
            stored_lag, _, D_now = unpack(x_lag)  # D_now: distributions at start of t
            stored, V, D_next = unpack(x)
            stored_lead, V_lead, _ = unpack(x_lead)

            given = (
                {z: stored[z] for z in structure.exogenous_states}
                | {k: stored_lag[k] for k in structure.endogenous_states}
                | {u: stored[u] for u in structure.unknowns}
            )
            agent_inputs = {
                b: {
                    "V_next": V_lead[b],
                    "D": D_now[b],
                    "params": block_params[b],
                    "grid": grids[b],
                }
                for b in self.agents
            }
            ns, outcomes = self._evaluate_period(
                graph, given, model_params, agent_inputs
            )
            leads = {f"next_{k}": stored[k] for k in structure.endogenous_states} | {
                f"next_{n}": stored_lead[n]
                for n in (
                    *structure.exogenous_states,
                    *structure.unknowns,
                    *structure.leads,
                )
            }

            laws = []
            for name, law in self.laws_of_motion.items():
                if name in structure.exogenous_states:
                    rho_sigma_mu = law.resolve(model_params.get(name, {}))
                    next_value = law.law_of_motion(
                        stored_lag[name], shocks[name], **rho_sigma_mu
                    )
                else:
                    next_value = _call(law, ns | model_params)
                laws.append(stored[name] - next_value)
            conditions = [
                _call(fn, ns | leads | model_params)
                for fn in self.equilibrium_conditions.values()
            ]
            lead_definitions = [stored[n] - ns[n] for n in structure.leads]
            agent_rows = []
            for block, kernel in structure.kernels.items():
                period = outcomes[block].period
                agent_rows.append((V[block] - period.value_function).ravel())
                forward = kernel.forward(grids[block], period, D_now[block])
                agent_rows.append((D_next[block] - forward).ravel()[:-1])
            return jnp.concatenate(
                [
                    jnp.asarray(laws + conditions + lead_definitions).reshape(-1),
                    *agent_rows,
                ]
            )

        return F

    def linearize(self, params: Params, steady_state: SteadyState) -> LinearSystem:
        """First-order approximation around the steady state.

        Variable names follow the storage timing of `residual_function`:
        endogenous states and distributions appear as `next_<name>`; agent
        entries are prefixed with the block name.

        """
        structure = self._structure
        names = [
            *structure.exogenous_states,
            *(f"next_{k}" for k in structure.endogenous_states),
            *structure.unknowns,
            *structure.leads,
        ]
        for block, agents in steady_state.agents.items():
            n_a, n_z = agents.grid.shape
            cells = [f"{i},{j}" for i in range(n_a) for j in range(n_z)]
            names += [f"{block}.V[{c}]" for c in cells]
            names += [f"{block}.next_distribution[{c}]" for c in cells[:-1]]
        return linearize(
            self.residual_function(params, steady_state),
            steady_state.x,
            var_names=names,
            shock_names=self.shocks,
        )

    # ----------------------------------------------------------------------------
    # Internals
    # ----------------------------------------------------------------------------

    @property
    def _searched(self) -> tuple[str, ...]:
        """Variables the steady-state root-finder solves for."""
        return (*self._structure.endogenous_states, *self._structure.unknowns)

    def _build_grids(self, block_params: Mapping[str, Mapping]) -> dict[str, AgentGrid]:
        return {
            b: kernel.build_grid(block_params[b])
            for b, kernel in self._structure.kernels.items()
        }

    def _unpacker(
        self, grids: Mapping[str, AgentGrid]
    ) -> Callable[[Array], tuple[dict, dict, dict]]:
        stored_names = self._structure.stored
        n_s = len(stored_names)

        def unpack(x: Array) -> tuple[dict, dict, dict]:
            stored = dict(zip(stored_names, x[:n_s], strict=True))
            V, D = {}, {}
            offset = n_s
            for block, grid in grids.items():
                n_a, n_z = grid.shape
                N = n_a * n_z
                V[block] = x[offset : offset + N].reshape(n_a, n_z)
                D_reduced = x[offset + N : offset + 2 * N - 1]
                D[block] = jnp.append(D_reduced, 1.0 - D_reduced.sum()).reshape(
                    n_a, n_z
                )
                offset += 2 * N - 1
            return stored, V, D

        return unpack

    def _evaluate_period(
        self,
        graph: Callable[..., dict],
        given: Mapping[str, Array],
        model_params: Mapping,
        agent_inputs: Mapping,
    ) -> tuple[dict, dict[str, _AgentOutcome]]:
        available = {**model_params, **given, AGENT_INPUTS: agent_inputs}
        out = _call(graph, available)
        outcomes = {b: out.pop(b) for b in self.agents}
        return dict(given) | out, outcomes

    def _steady_state_evaluation(
        self,
        searched_values: Array,
        model_params: Mapping,
        block_params: Mapping,
        grids: Mapping[str, AgentGrid],
        V_init: Mapping[str, Array],
        *,
        vfi_tol: float,
        distribution_tol: float,
    ) -> dict[str, Any]:
        structure = self._structure
        given = dict(zip(self._searched, searched_values, strict=True))
        for name in structure.exogenous_states:
            process = self.laws_of_motion[name]
            resolved = process.resolve(model_params.get(name, {}))
            given[name] = process.mean(resolved["rho"], resolved["mu"])
        agent_inputs = {
            b: {"V_init": V_init[b], "params": block_params[b], "grid": grids[b]}
            for b in self.agents
        }
        graph = period_graph(
            self,
            structure,
            functools.partial(
                _steady_state_node, vfi_tol=vfi_tol, distribution_tol=distribution_tol
            ),
        )
        ns, outcomes = self._evaluate_period(graph, given, model_params, agent_inputs)
        residuals = [
            ns[name] - _call(self.laws_of_motion[name], ns | model_params)
            for name in structure.endogenous_states
        ] + [
            _call(fn, ns | _prefixed(ns) | model_params)
            for fn in self.equilibrium_conditions.values()
        ]
        return {
            "residuals": jnp.asarray(residuals, dtype=searched_values.dtype).reshape(
                -1
            ),
            "values": ns,
            "V": {b: o.value_function for b, o in outcomes.items()},
            "D": {b: o.distribution for b, o in outcomes.items()},
            "probabilities": {b: o.period.probabilities for b, o in outcomes.items()},
            "vfi_converged": {b: o.vfi_converged for b, o in outcomes.items()},
            "distribution_converged": {
                b: o.distribution_converged for b, o in outcomes.items()
            },
        }

    def _fail_if_not_steady_state(self, out: Mapping, tol: float) -> None:
        problems = []
        for block in self.agents:
            if not bool(jnp.all(jnp.isfinite(out["V"][block]))):
                problems.append(
                    f"the value function of {block!r} is not finite: some states "
                    "have no feasible choice (check the constraints and the action "
                    "grids)"
                )
            if not bool(out["vfi_converged"][block]):
                problems.append(
                    f"value function iteration of {block!r} did not converge"
                )
            if not bool(out["distribution_converged"][block]):
                problems.append(f"the distribution of {block!r} did not converge")
        residuals = np.asarray(out["residuals"])
        if not np.all(np.abs(residuals) <= tol):
            names = [*self._structure.endogenous_states, *self.equilibrium_conditions]
            detail = ", ".join(
                f"{n}={r:.2e}" for n, r in zip(names, residuals, strict=True)
            )
            problems.append(f"aggregate residuals exceed tol={tol:g}: {detail}")
        if problems:
            raise SteadyStateError(
                "Steady state not found: " + "; ".join(problems) + ". Try a "
                "different initial_guess."
            )


# ----------------------------------------------------------------------------------
# Agent blocks as graph nodes
# ----------------------------------------------------------------------------------


def _period_node(block: str, kernel: AgentKernel) -> Callable[..., _AgentOutcome]:
    """One period of the block, given next period's value function and the
    distribution at the beginning of the period."""

    def node(**kwargs: Any) -> _AgentOutcome:  # noqa: ANN401
        inputs = kwargs.pop(AGENT_INPUTS)[block]
        external = {**inputs["params"], **kwargs}
        period = kernel.period(
            inputs["grid"],
            external,
            inputs["V_next"],
            scale=kernel.taste_shock_scale(inputs["params"]),
        )
        return _AgentOutcome(period, kernel.aggregates(period, inputs["D"], external))

    return node


def _steady_state_node(
    block: str, kernel: AgentKernel, *, vfi_tol: float, distribution_tol: float
) -> Callable[..., _AgentOutcome]:
    """The block's stationary solution and distribution at constant prices."""

    def node(**kwargs: Any) -> _AgentOutcome:  # noqa: ANN401
        inputs = kwargs.pop(AGENT_INPUTS)[block]
        external = {**inputs["params"], **kwargs}
        grid = inputs["grid"]
        scale = kernel.taste_shock_scale(inputs["params"])
        V, vfi_converged = kernel.solve_value_function(
            grid,
            external,
            inputs["V_init"],
            scale=scale,
            tol=vfi_tol,
            max_iter=100_000,
        )
        period = kernel.period(grid, external, V, scale=scale)
        D, distribution_converged = kernel.stationary_distribution(
            grid, period, tol=distribution_tol, max_iter=1_000_000
        )
        return _AgentOutcome(
            period,
            kernel.aggregates(period, D, external),
            value_function=V,
            distribution=D,
            vfi_converged=vfi_converged,
            distribution_converged=distribution_converged,
        )

    return node


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------


def _call(fn: Callable, available: Mapping) -> Any:  # noqa: ANN401
    args = dags.get_free_arguments(fn)
    missing = [a for a in args if a not in available]
    if missing:
        raise KeyError(f"{getattr(fn, '__name__', fn)!r} needs {missing}.")
    return fn(**{a: available[a] for a in args})


def _prefixed(ns: Mapping) -> dict:
    return {f"next_{k}": v for k, v in ns.items()}
