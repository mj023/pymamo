"""The user-facing model: households plus aggregate states, functions and
equilibrium conditions. Computes the steady state and the `LinearSystem`.

Timing and notation:

- Aggregate states are dated at the beginning of the period. A state either has
  a `state_transitions` entry or is pinned down by an equilibrium condition.
  A transition that uses a shock makes the state exogenous: next value =
  f(this period's exogenous states, next period's shocks). Other transitions may
  use any of this period's variables.
- Equilibrium conditions are residuals (zero in equilibrium) of this period's
  aggregate states, aggregate functions and household aggregates. An argument
  `next_<name>` refers to next period's value of an aggregate state or function.
- Household choices at t depend on V_{t+1}; a lead of a household aggregate
  would need V_{t+2} and is not available. Use an aggregate state instead.

The variable vector x_t stacks the aggregate states, the household value function
V_t on the grid, and the distribution over states without its last cell (it
equals one minus the rest), which removes the unit root of mass conservation.
Entries are stored when they are determined (end-of-period timing, as in Dynare):
endogenous states and the distribution hold their beginning-of-next-period
values. See `Model.residual_function`.

"""

import dataclasses
import functools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import dags
import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize
from jax import Array

from pymamo._household import HouseholdGrid, HouseholdKernel, HouseholdPeriod
from pymamo.exceptions import PymamoError
from pymamo.households import Households
from pymamo.linear_system import LinearSystem
from pymamo.linearize import linearize

Params = Mapping[str, Any]


class SteadyStateError(PymamoError):
    """The steady state could not be computed."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class SteadyState:
    values: dict[str, Array]
    """Aggregate states, aggregate functions and household aggregates."""

    value_function: Array
    """Household value function, shape (n_a, n_z)."""

    distribution: Array
    """Distribution over household states, shape (n_a, n_z)."""

    choice_probabilities: Array
    """Shape (n_a, n_z, n_choices)."""

    grid: HouseholdGrid

    x: Array
    """The steady state as the variable vector of the `LinearSystem`."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Model:
    """A heterogeneous-agent model; see the module docstring for timing."""

    households: Households
    states: tuple[str, ...]
    functions: Mapping[str, Callable] = dataclasses.field(default_factory=dict)
    state_transitions: Mapping[str, Callable] = dataclasses.field(default_factory=dict)
    equilibrium_conditions: Mapping[str, Callable] = dataclasses.field(
        default_factory=dict
    )
    shocks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("functions", "state_transitions", "equilibrium_conditions"):
            object.__setattr__(
                self, field, MappingProxyType(dict(getattr(self, field)))
            )
        object.__setattr__(self, "states", tuple(self.states))
        object.__setattr__(self, "shocks", tuple(self.shocks))
        object.__setattr__(self, "_kernel", HouseholdKernel(self.households))
        object.__setattr__(self, "_param_names", _validate_and_find_params(self))
        object.__setattr__(
            self,
            "_exogenous_states",
            tuple(
                name
                for name, fn in self.state_transitions.items()
                if set(dags.get_free_arguments(fn)) & set(self.shocks)
            ),
        )

    # ----------------------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------------------

    def get_params_template(self) -> dict[str, Any]:
        """All parameters the model needs, with None as placeholder values."""
        template: dict[str, Any] = dict.fromkeys(self._param_names)
        template["discount_factor"] = None
        if self.households.taste_shocks.scale is None:
            template["taste_shocks"] = {"scale": None}
        for name in self._kernel.exogenous:
            process = self.households.states[name]
            if process.runtime_param_names:
                template[name] = dict.fromkeys(process.runtime_param_names)
        return template

    def steady_state(
        self,
        params: Params,
        initial_guess: Mapping[str, float] | None = None,
        *,
        tol: float = 1e-9,
        vfi_tol: float = 1e-11,
        distribution_tol: float = 1e-14,
    ) -> SteadyState:
        """Solve for the steady state by root-finding over the aggregate states.

        For each guess of the aggregate states, the household problem is solved
        by value function iteration and the stationary distribution by forward
        iteration; the residuals are the state transitions and equilibrium
        conditions with every variable at its steady-state value.

        Args:
            params: Parameters; see `get_params_template`.
            initial_guess: Starting values of the aggregate states (default 0).
            tol: Maximum absolute residual of the aggregate conditions.
            vfi_tol: Convergence tolerance of value function iteration.
            distribution_tol: Convergence tolerance of the distribution.

        """
        self._check_params(params)
        guess = dict(initial_guess or {})
        unknown = set(guess) - set(self.states)
        if unknown:
            raise ValueError(f"initial_guess names unknown states {sorted(unknown)}.")
        grid = self._kernel.build_grid(params)
        evaluate = jax.jit(
            functools.partial(
                self._steady_state_evaluation,
                vfi_tol=vfi_tol,
                distribution_tol=distribution_tol,
            )
        )
        warm_start = {"V": jnp.zeros(grid.shape)}

        def aggregate_residuals(state_values: np.ndarray) -> np.ndarray:
            out = evaluate(jnp.asarray(state_values), params, grid, warm_start["V"])
            if bool(jnp.all(jnp.isfinite(out["value_function"]))):
                warm_start["V"] = out["value_function"]
            return np.asarray(out["residuals"])

        x0 = np.array([guess.get(s, 0.0) for s in self.states], dtype=np.float64)
        root = scipy.optimize.root(
            aggregate_residuals, x0, method="hybr", options={"xtol": 1e-13}
        )
        out = evaluate(jnp.asarray(root.x), params, grid, warm_start["V"])
        self._fail_if_not_steady_state(out, tol)

        x = jnp.concatenate(
            [
                jnp.asarray(root.x),
                out["value_function"].ravel(),
                out["distribution"].ravel()[:-1],
            ]
        )
        return SteadyState(
            values=out["values"],
            value_function=out["value_function"],
            distribution=out["distribution"],
            choice_probabilities=out["probabilities"],
            grid=grid,
            x=x,
        )

    def residual_function(
        self, params: Params, steady_state: SteadyState
    ) -> Callable[[Array, Array, Array, Array], Array]:
        """F(x_lag, x, x_lead, eps), zero in equilibrium, on the steady state grid.

        Every entry of x_t is dated when it is determined (end-of-period timing),
        so that each row dated t uses only period-t information and expectations
        of x_{t+1}: exogenous states hold their period-t value; endogenous states
        and the distribution hold their value at the beginning of t+1, which is
        determined by choices at t.

        """
        self._check_params(params)
        grid = steady_state.grid
        n_s = len(self.states)
        n_a, n_z = grid.shape
        N = n_a * n_z
        exogenous = set(self._exogenous_states)

        def unpack(x: Array) -> tuple[dict[str, Array], Array, Array]:
            stored = dict(zip(self.states, x[:n_s], strict=True))
            V = x[n_s : n_s + N].reshape(n_a, n_z)
            D_reduced = x[n_s + N :]
            D = jnp.append(D_reduced, 1.0 - D_reduced.sum()).reshape(n_a, n_z)
            return stored, V, D

        def states_at(stored_before: Mapping, stored_now: Mapping) -> dict:
            """Beginning-of-period values: endogenous ones were stored a period
            earlier, exogenous ones in the same period."""
            return {
                s: stored_now[s] if s in exogenous else stored_before[s]
                for s in self.states
            }

        def F(x_lag: Array, x: Array, x_lead: Array, eps: Array) -> Array:
            shocks = dict(zip(self.shocks, eps, strict=True))
            stored_lag, _, D_now = unpack(x_lag)  # D_now: distribution at start of t
            stored, V, D_next = unpack(x)
            stored_lead, V_lead, _ = unpack(x_lead)

            ns = self._aggregate_level(states_at(stored_lag, stored), params)
            ns_next = self._aggregate_level(states_at(stored, stored_lead), params)
            hh = self._household_period(grid, ns, V_lead, params)
            ns |= self._kernel.aggregates(hh, D_now, ns | dict(params))

            transitions = [
                stored[name]
                - _call(
                    fn,
                    (stored_lag if name in exogenous else ns) | shocks | dict(params),
                )
                for name, fn in self.state_transitions.items()
            ]
            conditions = [
                _call(fn, ns | _prefixed(ns_next) | dict(params))
                for fn in self.equilibrium_conditions.values()
            ]
            bellman = V - hh.value_function
            law_of_motion = D_next - self._kernel.forward(grid, hh, D_now)
            return jnp.concatenate(
                [
                    jnp.asarray(transitions + conditions).reshape(-1),
                    bellman.ravel(),
                    law_of_motion.ravel()[:-1],
                ]
            )

        return F

    def linearize(self, params: Params, steady_state: SteadyState) -> LinearSystem:
        """First-order approximation around the steady state.

        Variable names follow the storage timing of `residual_function`:
        endogenous states and the distribution appear as `next_<name>`.

        """
        n_a, n_z = steady_state.grid.shape
        cells = [f"{i},{j}" for i in range(n_a) for j in range(n_z)]
        var_names = (
            *(s if s in self._exogenous_states else f"next_{s}" for s in self.states),
            *(f"V[{c}]" for c in cells),
            *(f"next_distribution[{c}]" for c in cells[:-1]),
        )
        return linearize(
            self.residual_function(params, steady_state),
            steady_state.x,
            var_names=var_names,
            shock_names=self.shocks,
        )

    # ----------------------------------------------------------------------------
    # Internals
    # ----------------------------------------------------------------------------

    def _aggregate_level(self, states: Mapping[str, Array], params: Params) -> dict:
        ns = dict(states)
        if self.functions:
            ns |= _call(self._aggregate_functions, ns | dict(params))
        return ns

    @functools.cached_property
    def _aggregate_functions(self) -> Callable[..., dict]:
        return dags.concatenate_functions(
            dict(self.functions), targets=list(self.functions), return_type="dict"
        )

    def _household_period(
        self, grid: HouseholdGrid, ns: Mapping, V_next: Array, params: Params
    ) -> HouseholdPeriod:
        available = {**params, **ns}
        external = {a: available[a] for a in self._kernel.external_args}
        return self._kernel.period(
            grid,
            external,
            V_next,
            discount_factor=params["discount_factor"],
            scale=self._taste_shock_scale(params),
        )

    def _taste_shock_scale(self, params: Params) -> Array:
        scale = self.households.taste_shocks.scale
        return params["taste_shocks"]["scale"] if scale is None else scale

    def _steady_state_evaluation(
        self,
        state_values: Array,
        params: Params,
        grid: HouseholdGrid,
        V_init: Array,
        *,
        vfi_tol: float,
        distribution_tol: float,
    ) -> dict[str, Any]:
        states = dict(zip(self.states, state_values, strict=True))
        ns = self._aggregate_level(states, params)
        available = {**params, **ns}
        V, vfi_converged = self._kernel.solve_value_function(
            grid,
            {a: available[a] for a in self._kernel.external_args},
            V_init,
            discount_factor=params["discount_factor"],
            scale=self._taste_shock_scale(params),
            tol=vfi_tol,
            max_iter=100_000,
        )
        hh = self._household_period(grid, ns, V, params)
        D, distribution_converged = self._kernel.stationary_distribution(
            grid, hh, tol=distribution_tol, max_iter=1_000_000
        )
        ns |= self._kernel.aggregates(hh, D, ns | dict(params))
        shocks = dict.fromkeys(self.shocks, 0.0)
        residuals = [
            states[name] - _call(fn, ns | shocks | dict(params))
            for name, fn in self.state_transitions.items()
        ] + [
            _call(fn, ns | _prefixed(ns) | dict(params))
            for fn in self.equilibrium_conditions.values()
        ]
        return {
            "residuals": jnp.asarray(residuals, dtype=state_values.dtype).reshape(-1),
            "values": ns,
            "value_function": V,
            "distribution": D,
            "probabilities": hh.probabilities,
            "vfi_converged": vfi_converged,
            "distribution_converged": distribution_converged,
        }

    def _fail_if_not_steady_state(self, out: Mapping, tol: float) -> None:
        problems = []
        if not bool(jnp.all(jnp.isfinite(out["value_function"]))):
            problems.append(
                "the value function is not finite: some states have no feasible "
                "choice (check the constraints and the action grids)"
            )
        if not bool(out["vfi_converged"]):
            problems.append("value function iteration did not converge")
        if not bool(out["distribution_converged"]):
            problems.append("the distribution did not converge")
        residuals = np.asarray(out["residuals"])
        if not np.all(np.abs(residuals) <= tol):
            names = [*self.state_transitions, *self.equilibrium_conditions]
            detail = ", ".join(
                f"{n}={r:.2e}" for n, r in zip(names, residuals, strict=True)
            )
            problems.append(f"aggregate residuals exceed tol={tol:g}: {detail}")
        if problems:
            raise SteadyStateError(
                "Steady state not found: " + "; ".join(problems) + ". Try a "
                "different initial_guess."
            )

    def _check_params(self, params: Params) -> None:
        missing = _missing(self.get_params_template(), params)
        if missing:
            raise ValueError(f"Missing parameters: {missing}.")


# ----------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------


def _validate_and_find_params(model: Model) -> tuple[str, ...]:
    """Check how the pieces are wired and return the names of scalar params."""
    wiring = _Wiring(model)
    wiring.check_names()
    wiring.check_counts()
    wiring.check_households()
    wiring.check_aggregate_functions()
    wiring.check_aggregates()
    wiring.check_transitions()
    wiring.check_conditions()
    if wiring.errors:
        raise ValueError("Invalid Model:\n  " + "\n  ".join(wiring.errors))
    reserved = {"discount_factor", "taste_shocks", *wiring.kernel.exogenous}
    return tuple(sorted(wiring.params - reserved))


class _Wiring:
    """Collects wiring errors and parameter names while checking a `Model`."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.kernel = HouseholdKernel(model.households)
        self.errors: list[str] = []
        self.params: set[str] = set()
        self.household_names = {*self.kernel.variables, "distribution"}
        self.aggregate_names = set(model.households.aggregates)
        self.model_names = {*model.states, *model.functions}
        self.namespace = self.model_names | self.aggregate_names
        self.exogenous = {
            name
            for name, fn in model.state_transitions.items()
            if set(dags.get_free_arguments(fn)) & set(model.shocks)
        }

    def check_names(self) -> None:
        model = self.model
        self.errors += [
            f"{name!r} is defined both by the households and the model."
            for name in sorted(self.model_names & self.household_names)
        ]
        if len(set(model.states)) != len(model.states):
            self.errors.append(f"states contains duplicates: {model.states}.")
        self.errors += [
            f"{name!r} is both a state and a function."
            for name in sorted(set(model.states) & set(model.functions))
        ]
        self.errors += [
            f"Shock {name!r} clashes with a variable name."
            for name in sorted(
                set(model.shocks) & (self.namespace | self.household_names)
            )
        ]

    def check_counts(self) -> None:
        model = self.model
        unknown = set(model.state_transitions) - set(model.states)
        if unknown:
            self.errors.append(
                f"state_transitions for unknown states {sorted(unknown)}."
            )
        n_pinned = len(set(model.states) - set(model.state_transitions))
        if n_pinned != len(model.equilibrium_conditions):
            self.errors.append(
                f"{n_pinned} state(s) without a transition need as many equilibrium "
                f"conditions, got {len(model.equilibrium_conditions)}."
            )
        used = {
            arg
            for fn in model.state_transitions.values()
            for arg in dags.get_free_arguments(fn)
        }
        unused = set(model.shocks) - used
        if unused:
            self.errors.append(f"Shocks {sorted(unused)} enter no state transition.")

    def check_households(self) -> None:
        for arg in self.kernel.external_args:
            if arg in self.aggregate_names:
                self.errors.append(
                    f"Household functions use the aggregate {arg!r} of the same "
                    "period, which depends on their own choices. Use an aggregate "
                    "state."
                )
            elif arg not in self.namespace:
                self.params.add(arg)

    def check_aggregate_functions(self) -> None:
        if not self.model.functions:
            return
        combined = dags.concatenate_functions(
            dict(self.model.functions), targets=list(self.model.functions)
        )
        for arg in dags.get_free_arguments(combined):
            if arg in self.aggregate_names:
                self.errors.append(
                    f"Aggregate functions may not depend on household aggregates "
                    f"({arg!r}): households take them as given."
                )
            elif arg not in self.model.states:
                self.params.add(arg)

    def check_aggregates(self) -> None:
        for name, args in self.kernel.aggregate_args.items():
            for arg in set(args) - self.household_names:
                if arg in self.aggregate_names:
                    self.errors.append(
                        f"Aggregate {name!r} depends on another aggregate {arg!r}."
                    )
                elif arg not in self.namespace:
                    self.params.add(arg)

    def check_transitions(self) -> None:
        for name, fn in self.model.state_transitions.items():
            for arg in dags.get_free_arguments(fn):
                self._check_transition_arg(name, arg)

    def _check_transition_arg(self, name: str, arg: str) -> None:
        if arg.startswith("next_"):
            self.errors.append(f"Transition of {name!r} uses the lead {arg!r}.")
        elif arg in self.model.shocks:
            return
        elif name in self.exogenous and arg in self.namespace - self.exogenous:
            self.errors.append(
                f"Transition of the exogenous state {name!r} (it uses a shock) may "
                f"only depend on exogenous states, shocks and parameters, not on "
                f"{arg!r}."
            )
        elif arg not in self.namespace:
            self.params.add(arg)

    def check_conditions(self) -> None:
        for name, fn in self.model.equilibrium_conditions.items():
            for arg in dags.get_free_arguments(fn):
                self._check_condition_arg(name, arg)

    def _check_condition_arg(self, name: str, arg: str) -> None:
        lead = arg.removeprefix("next_") if arg.startswith("next_") else None
        if lead in self.aggregate_names:
            self.errors.append(
                f"Equilibrium condition {name!r} uses {arg!r}: household aggregates "
                "have no lead (it would need V two periods ahead)."
            )
        elif lead in self.model_names:
            return
        elif arg in self.model.shocks:
            self.errors.append(
                f"Equilibrium condition {name!r} uses the shock {arg!r}."
            )
        elif arg not in self.namespace:
            self.params.add(arg)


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


def _missing(template: Mapping, params: Mapping, prefix: str = "") -> list[str]:
    missing = []
    for key, value in template.items():
        if key not in params:
            missing.append(prefix + key)
        elif isinstance(value, Mapping):
            missing += _missing(value, params[key], prefix=f"{prefix}{key}.")
    return missing
