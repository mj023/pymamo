"""Agent numerics: choice values, smoothed Bellman operator, distribution.

Arrays are indexed (endogenous state, exogenous state, choice): `(n_a, n_z, n_k)`.
Exogenous processes are combined into one Markov chain (Kronecker product) and
actions into one list of alternatives (Cartesian product).

With taste-shock scale sigma and choice values
    W[i, j, k] = u[i, j, k] + beta * sum_z' Pi[j, z'] V_next(a'[i, j, k], z'),
the Bellman operator is V = sigma * logsumexp_k(W / sigma) and the choice
probabilities are softmax_k(W / sigma). V_next is linearly interpolated (and
extrapolated) in a'; mass at a' is split between the two neighbouring grid points
(Young's lottery). All of this is smooth in prices, as linearization requires.

"""

import dataclasses
from collections.abc import Mapping
from typing import NamedTuple

import dags
import jax
import jax.numpy as jnp
from jax import Array

from pymamo.agents import Agents


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class AgentGrid:
    endogenous: Array
    """Grid of the endogenous state, shape (n_a,)."""

    exogenous: dict[str, Array]
    """Values of each exogenous state on the combined chain, each shape (n_z,)."""

    actions: dict[str, Array]
    """Values of each action on the combined alternatives, each shape (n_k,)."""

    transition: Array
    """Transition matrix of the combined exogenous chain, shape (n_z, n_z)."""

    @property
    def shape(self) -> tuple[int, int]:
        return self.endogenous.shape[0], self.transition.shape[0]

    @property
    def n_choices(self) -> int:
        return next(iter(self.actions.values())).shape[0]


class AgentPeriod(NamedTuple):
    """Agent quantities in one period, given next period's value function."""

    choices: dict[str, Array]
    """Agent variables per (state, choice), shape (n_a, n_z, n_k)."""

    value_function: Array
    """Bellman update, shape (n_a, n_z)."""

    probabilities: Array
    """Choice probabilities, shape (n_a, n_z, n_k)."""


class AgentKernel:
    """Compiled form of an `Agents` declaration."""

    def __init__(self, agents: Agents) -> None:
        self.agents = agents
        self.endogenous = agents.endogenous_state
        self.exogenous = agents.exogenous_states
        self.actions = tuple(agents.actions)
        self.next_endogenous = f"next_{self.endogenous}"

        functions = {
            **agents.functions,
            self.next_endogenous: agents.state_transitions[self.endogenous],
            **agents.constraints,
        }
        self.outputs = tuple(functions)
        self._point_function = dags.concatenate_functions(
            functions, targets=list(functions), return_type="dict"
        )
        own = {self.endogenous, *self.exogenous, *self.actions}
        self.external_args = tuple(
            a for a in dags.get_free_arguments(self._point_function) if a not in own
        )
        self.variables = (*own, *self.outputs)
        self.aggregate_args = {
            name: tuple(dags.get_free_arguments(fn))
            for name, fn in agents.aggregates.items()
        }
        local = {*self.variables, "distribution"}
        self.aggregate_external_args = tuple(
            dict.fromkeys(
                a
                for args in self.aggregate_args.values()
                for a in args
                if a not in local
            )
        )
        """Arguments of the aggregate functions that are not agent variables."""

    @property
    def builtin_param_names(self) -> tuple[str, ...]:
        """Parameters the block needs besides the arguments of its functions."""
        names = (
            [] if "discount_factor" in self.agents.functions else ["discount_factor"]
        )
        if self.agents.taste_shocks.scale is None:
            names.append("taste_shocks")
        names += [
            name
            for name in self.exogenous
            if self.agents.states[name].runtime_param_names
        ]
        return tuple(names)

    def nested_param_template(self, name: str) -> dict | None:
        """Template of a builtin parameter that is a dict, else None."""
        if name == "taste_shocks":
            return {"scale": None}
        if name in self.exogenous:
            return dict.fromkeys(self.agents.states[name].runtime_param_names)
        return None

    def taste_shock_scale(self, params: Mapping) -> Array:
        scale = self.agents.taste_shocks.scale
        return params["taste_shocks"]["scale"] if scale is None else scale

    # ----------------------------------------------------------------------------
    # Grid
    # ----------------------------------------------------------------------------

    def build_grid(self, params: Mapping) -> AgentGrid:
        states = self.agents.states
        values, transition = [], jnp.ones((1, 1))
        for name in self.exogenous:
            process = states[name]
            process_params = process.resolve(params.get(name, {}))
            values.append(process.gridpoints(**process_params))
            transition = jnp.kron(
                transition, process.transition_matrix(process_params["rho"])
            )
        exogenous = {
            name: mesh.ravel()
            for name, mesh in zip(
                self.exogenous, jnp.meshgrid(*values, indexing="ij"), strict=True
            )
        }
        action_grids = [self.agents.actions[a].to_jax() for a in self.actions]
        actions = {
            name: mesh.ravel()
            for name, mesh in zip(
                self.actions, jnp.meshgrid(*action_grids, indexing="ij"), strict=True
            )
        }
        return AgentGrid(
            endogenous=states[self.endogenous].to_jax(),
            exogenous=exogenous,
            actions=actions,
            transition=transition,
        )

    # ----------------------------------------------------------------------------
    # One period
    # ----------------------------------------------------------------------------

    def choices(self, grid: AgentGrid, external: Mapping) -> dict[str, Array]:
        """Evaluate all agent functions for every (state, choice)."""
        n_a, n_z = grid.shape
        shape = (n_a, n_z, grid.n_choices)
        own = {
            self.endogenous: jnp.broadcast_to(grid.endogenous[:, None, None], shape),
            **{
                n: jnp.broadcast_to(v[None, :, None], shape)
                for n, v in grid.exogenous.items()
            },
            **{
                n: jnp.broadcast_to(v[None, None, :], shape)
                for n, v in grid.actions.items()
            },
        }
        flat = {n: v.ravel() for n, v in own.items()}
        args = {a: external[a] for a in self.external_args}
        outputs = jax.vmap(lambda point: self._point_function(**point, **args))(flat)
        return own | {n: v.reshape(shape) for n, v in outputs.items()}

    def period(
        self,
        grid: AgentGrid,
        external: Mapping,
        value_function_next: Array,
        *,
        scale: Array,
    ) -> AgentPeriod:
        """`external` holds the aggregate variables and parameters the agent
        functions use, and `discount_factor` unless it is an agent function."""
        choices = self.choices(grid, external)
        discount_factor = choices.get(
            "discount_factor", external.get("discount_factor")
        )
        feasible = jnp.ones(choices["utility"].shape, dtype=bool)
        for name in self.agents.constraints:
            feasible &= choices[name]
        continuation = _interpolate(
            grid.endogenous, value_function_next, choices[self.next_endogenous]
        )
        expected = jnp.einsum("ijkm,jm->ijk", continuation, grid.transition)
        W = jnp.where(
            feasible, choices["utility"] + discount_factor * expected, -jnp.inf
        )
        V = scale * jax.scipy.special.logsumexp(W / scale, axis=-1)
        probabilities = jax.nn.softmax(W / scale, axis=-1)
        return AgentPeriod(choices, V, probabilities)

    def aggregates(
        self, period: AgentPeriod, distribution: Array, available: Mapping
    ) -> dict[str, Array]:
        joint = distribution[:, :, None] * period.probabilities
        inputs = {**available, **period.choices, "distribution": joint}
        return {
            name: fn(**{a: inputs[a] for a in self.aggregate_args[name]})
            for name, fn in self.agents.aggregates.items()
        }

    def forward(
        self, grid: AgentGrid, period: AgentPeriod, distribution: Array
    ) -> Array:
        """Distribution over states next period (Young's lottery, then Pi)."""
        n_a, n_z = grid.shape
        index, lower_weight = _lottery(
            grid.endogenous, period.choices[self.next_endogenous]
        )
        mass = distribution[:, :, None] * period.probabilities
        z = jnp.broadcast_to(jnp.arange(n_z)[None, :, None], mass.shape)
        end_of_period = (
            jnp.zeros((n_a, n_z))
            .at[index, z]
            .add(lower_weight * mass)
            .at[index + 1, z]
            .add((1 - lower_weight) * mass)
        )
        return end_of_period @ grid.transition

    # ----------------------------------------------------------------------------
    # Steady state
    # ----------------------------------------------------------------------------

    def solve_value_function(
        self,
        grid: AgentGrid,
        external: Mapping,
        initial: Array,
        *,
        scale: Array,
        tol: float,
        max_iter: int,
    ) -> tuple[Array, Array]:
        """Value function iteration; returns (V, converged)."""

        def update(V: Array) -> Array:
            return self.period(grid, external, V, scale=scale).value_function

        def not_done(state: tuple[Array, Array, Array]) -> Array:
            _, change, it = state
            # ~isnan, not isfinite: the loop starts from change = inf.
            return (change > tol) & (it < max_iter) & ~jnp.isnan(change)

        def step(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            V, _, it = state
            V_new = update(V)
            return V_new, jnp.max(jnp.abs(V_new - V)), it + 1

        V, change, _ = jax.lax.while_loop(
            not_done, step, (initial, jnp.asarray(jnp.inf), jnp.asarray(0))
        )
        return V, change <= tol

    def stationary_distribution(
        self, grid: AgentGrid, period: AgentPeriod, *, tol: float, max_iter: int
    ) -> tuple[Array, Array]:
        """Forward iteration from the uniform distribution; returns (D, converged)."""
        n_a, n_z = grid.shape

        def not_done(state: tuple[Array, Array, Array]) -> Array:
            _, change, it = state
            # ~isnan, not isfinite: the loop starts from change = inf.
            return (change > tol) & (it < max_iter) & ~jnp.isnan(change)

        def step(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            D, _, it = state
            D_new = self.forward(grid, period, D)
            # Rounding in the transition probabilities would otherwise let the
            # total mass drift over many iterations.
            D_new = D_new / D_new.sum()
            return D_new, jnp.max(jnp.abs(D_new - D)), it + 1

        D0 = jnp.full((n_a, n_z), 1.0 / (n_a * n_z))
        D, change, _ = jax.lax.while_loop(
            not_done, step, (D0, jnp.asarray(jnp.inf), jnp.asarray(0))
        )
        return D, change <= tol


def _locate(grid: Array, x: Array) -> tuple[Array, Array]:
    """Index of the grid interval containing x (end intervals for points outside)
    and the position t of x within it (t outside [0, 1] when extrapolating)."""
    index = jnp.clip(jnp.searchsorted(grid, x, side="right") - 1, 0, grid.shape[0] - 2)
    t = (x - grid[index]) / (grid[index + 1] - grid[index])
    return index, t


def _interpolate(grid: Array, values: Array, x: Array) -> Array:
    """Linear interpolation of `values` (n_a, m) at x (...), returning (..., m)."""
    index, t = _locate(grid, x)
    lower, upper = values[index], values[index + 1]
    return lower + t[..., None] * (upper - lower)


def _lottery(grid: Array, x: Array) -> tuple[Array, Array]:
    """Lower grid index and the share of mass placed there; points outside the
    grid put all mass on the nearest end point. `where` rather than `clip`, so that
    the derivative at exactly the grid bounds is that of the interior branch."""
    index, t = _locate(grid, x)
    lower_weight = jnp.where(t < 0, 1.0, jnp.where(t > 1, 0.0, 1.0 - t))
    return index, lower_weight
