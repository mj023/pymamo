"""Agent numerics for the endogenous grid method (Carroll 2006).

Arrays are indexed (endogenous state, exogenous state): `(n_a, n_z)`; the
savings grid has `n_s` points. The backward variable is the marginal value of
the endogenous state, Va. One step, given next period's Va:

1. Next period's endogenous state a'(s) on the savings grid, and da'/ds.
2. Expected marginal value EVa(s, z) = da'/ds * sum_z' Pi[z, z'] Va(a'(s), z'),
   interpolating Va linearly in a'.
3. The Euler equation u'(c) = beta * EVa gives consumption on the savings grid,
   and resources m = c + s at which that choice is optimal (the endogenous grid).
4. Savings at each state's resources by interpolating s(m) along the endogenous
   grid; savings below the lowest savings point are set to it, which is the
   borrowing limit.
5. The envelope condition Va = u'(c) * dm/da.

All of this is differentiable almost everywhere in prices and in next period's
Va, which is what implicit differentiation of the steady state needs.

"""

import dataclasses
from collections.abc import Callable, Mapping
from typing import NamedTuple

import dags
import jax
import jax.numpy as jnp
from jax import Array

from pymamo._agents import (
    AgentKernel,
    AgentPeriod,
    _locate,
    _lottery,
    _tangent_solve,
    stationary_distribution,
)
from pymamo.agent_solvers import EGM, INVERSE_MARGINAL_UTILITY, MARGINAL_UTILITY
from pymamo.agents import Agents

_NEWTON_STEPS = 50
"""Maximum steps of the numerical inverse of marginal utility (Newton in log c);
it stops once a step changes log c by at most 1e-14."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class EGMGrid:
    endogenous: Array
    """Grid of the endogenous state, shape (n_a,)."""

    exogenous: dict[str, Array]
    """Values of each exogenous state on the combined chain, each shape (n_z,)."""

    transition: Array
    """Transition matrix of the combined exogenous chain, shape (n_z, n_z)."""

    savings: Array
    """Grid of the post-decision state, shape (n_s,)."""

    @property
    def shape(self) -> tuple[int, int]:
        return self.endogenous.shape[0], self.transition.shape[0]


class EGMPrepared(NamedTuple):
    """The parts of an EGM step that do not depend on the marginal value."""

    index: Array
    """Grid interval of next period's endogenous state per savings point."""

    t: Array
    """Position of next period's endogenous state in that interval."""

    next_state_slope: Array
    """da'/ds per savings point."""

    resources: Array
    """Resources at every state, shape (n_a, n_z)."""

    resources_slope: Array
    """dm/da at every state, shape (n_a, n_z)."""


class EGMKernel(AgentKernel):
    """Compiled form of an `Agents` declaration solved by EGM."""

    backward_name = "Va"

    max_iter = 100_000
    """Maximum number of EGM steps; each one contracts roughly by beta."""

    def __init__(self, agents: Agents) -> None:
        super().__init__(agents)
        liquid = agents.liquid
        self.action = liquid.action
        self.resources = liquid.resources
        self.post_decision_state = liquid.post_decision_state
        functions = {
            k: v for k, v in agents.functions.items() if k != INVERSE_MARGINAL_UTILITY
        }
        self._utility = dags.concatenate_functions(functions, targets="utility")
        self._resources = dags.concatenate_functions(functions, targets=self.resources)
        self._transition = agents.state_transitions[self.endogenous]
        self._inverse = agents.functions.get(INVERSE_MARGINAL_UTILITY)
        if self._inverse is not None:
            own = {*self.exogenous, MARGINAL_UTILITY, *self.external_args}
            self.external_args = (
                *self.external_args,
                *(a for a in dags.get_free_arguments(self._inverse) if a not in own),
            )

    # ----------------------------------------------------------------------------
    # Grid
    # ----------------------------------------------------------------------------

    def build_grid(self, params: Mapping) -> EGMGrid:
        exogenous, transition = self.exogenous_chain(params)
        solver = self.agents.solver
        assert isinstance(solver, EGM)  # noqa: S101
        return EGMGrid(
            endogenous=self.agents.states[self.endogenous].to_jax(),
            exogenous=exogenous,
            transition=transition,
            savings=solver.savings_grid.to_jax(),
        )

    def initial_backward(self, grid: EGMGrid) -> Array:
        """NaN: `solve_backward` then starts from consuming a tenth of resources,
        which needs prices."""
        return jnp.full(grid.shape, jnp.nan)

    def policy_shape(self, grid: EGMGrid) -> tuple[int, ...]:
        return grid.shape

    def policy(self, grid: EGMGrid, period: AgentPeriod) -> Array:  # noqa: ARG002
        """Savings, the post-decision state."""
        return period.choices[self.post_decision_state]

    def backward_from_policy(
        self, grid: EGMGrid, external: Mapping, policy: Array
    ) -> Array:
        """Va of saving `policy`, by the envelope condition."""
        prepared = self._prepare(grid, external)
        return self._marginal_value(
            grid, external, prepared, prepared.resources - policy
        )

    # ----------------------------------------------------------------------------
    # One period
    # ----------------------------------------------------------------------------

    def period(
        self, grid: EGMGrid, external: Mapping, backward_next: Array
    ) -> AgentPeriod:
        """One period, given next period's marginal value. `external` holds the
        aggregate variables and the block's parameters."""
        Va, consumption = self._step(grid, external, backward_next)
        n_a, n_z = grid.shape
        own = {
            self.endogenous: jnp.broadcast_to(grid.endogenous[:, None], (n_a, n_z)),
            **{
                n: jnp.broadcast_to(v[None, :], (n_a, n_z))
                for n, v in grid.exogenous.items()
            },
            self.action: consumption,
        }
        return AgentPeriod(self.evaluate(own, external), Va, None)

    def aggregates(
        self, period: AgentPeriod, distribution: Array, available: Mapping
    ) -> dict[str, Array]:
        inputs = {**available, **period.choices, "distribution": distribution}
        return {
            name: fn(**{a: inputs[a] for a in self.aggregate_args[name]})
            for name, fn in self.agents.aggregates.items()
        }

    def forward(self, grid: EGMGrid, period: AgentPeriod, distribution: Array) -> Array:
        """Distribution over states next period (Young's lottery, then Pi)."""
        return self._forward_map(grid, period)(distribution)

    # ----------------------------------------------------------------------------
    # Steady state
    # ----------------------------------------------------------------------------

    def solve_backward(
        self, grid: EGMGrid, external: Mapping, initial: Array, *, tol: float
    ) -> tuple[Array, Array]:
        """The fixed point of the EGM step; returns (Va, converged).

        Iterates until the largest change of Va, relative to 1 + |Va|, is at most
        `tol`. Entries of `initial` that are NaN start from consuming a tenth of
        resources. Derivatives come from the implicit function theorem
        (`custom_root`), not from the iterations.
        """
        prepared = self._prepare(grid, external)
        guess = self._marginal_value(grid, external, prepared, 0.1 * prepared.resources)
        start = jnp.where(jnp.isnan(initial), guess, initial)

        def residual(Va: Array) -> Array:
            return self._step(grid, external, Va)[0] - Va

        def solve(_residual: Callable, Va0: Array) -> tuple[Array, Array]:
            return self._iterate(grid, external, prepared, Va0, tol=tol)

        return jax.lax.custom_root(residual, start, solve, _tangent_solve, has_aux=True)

    def stationary_distribution(
        self,
        grid: EGMGrid,
        period: AgentPeriod,
        initial: Array,
        *,
        tol: float,
        max_iter: int,
    ) -> tuple[Array, Array]:
        return stationary_distribution(
            self._forward_map(grid, period), initial, tol=tol, max_iter=max_iter
        )

    # ----------------------------------------------------------------------------
    # Internals
    # ----------------------------------------------------------------------------

    def _iterate(
        self,
        grid: EGMGrid,
        external: Mapping,
        prepared: EGMPrepared,
        initial: Array,
        *,
        tol: float,
    ) -> tuple[Array, Array]:
        def not_done(state: tuple[Array, Array, Array]) -> Array:
            _, change, it = state
            # ~isnan, not isfinite: the loop starts from change = inf.
            return (change > tol) & (it < self.max_iter) & ~jnp.isnan(change)

        def step(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            Va, _, it = state
            Va_new, _ = self._step(grid, external, Va, prepared)
            change = jnp.max(jnp.abs(Va_new - Va) / (1 + jnp.abs(Va)))
            return Va_new, change, it + 1

        Va, change, _ = jax.lax.while_loop(
            not_done, step, (initial, jnp.asarray(jnp.inf), jnp.asarray(0))
        )
        return Va, change <= tol

    def _prepare(self, grid: EGMGrid, external: Mapping) -> EGMPrepared:
        def next_state(savings: Array) -> Array:
            return _call(
                self._transition, {**external, self.post_decision_state: savings}
            )

        a_next, slope = jax.vmap(jax.value_and_grad(next_state))(grid.savings)
        index, t = _locate(grid.endogenous, a_next)
        resources, resources_slope = self._resources_and_slope(grid, external)
        return EGMPrepared(index, t, slope, resources, resources_slope)

    def _step(
        self,
        grid: EGMGrid,
        external: Mapping,
        Va_next: Array,
        prepared: EGMPrepared | None = None,
    ) -> tuple[Array, Array]:
        """One EGM step; returns (Va, consumption), each shape (n_a, n_z)."""
        if prepared is None:
            prepared = self._prepare(grid, external)
        savings_grid = grid.savings
        index, t = prepared.index, prepared.t
        Va_at = Va_next[index] + t[:, None] * (Va_next[index + 1] - Va_next[index])
        expected = (Va_at @ grid.transition.T) * prepared.next_state_slope[:, None]
        consumption_endo = self._inverse_marginal_utility(
            grid, external, external["discount_factor"] * expected
        )
        resources_endo = consumption_endo + savings_grid[:, None]
        savings = jax.vmap(_interpolate, in_axes=(1, 1, None), out_axes=1)(
            prepared.resources, resources_endo, savings_grid
        )
        consumption = prepared.resources - jnp.maximum(savings, savings_grid[0])
        Va = self._marginal_value(grid, external, prepared, consumption)
        return Va, consumption

    def _marginal_value(
        self,
        grid: EGMGrid,
        external: Mapping,
        prepared: EGMPrepared,
        consumption: Array,
    ) -> Array:
        """Envelope condition: Va = u'(c) * dm/da on the state grid."""
        marginal = self._marginal_utility(grid, external, consumption)
        return marginal * prepared.resources_slope

    def _resources_and_slope(
        self, grid: EGMGrid, external: Mapping
    ) -> tuple[Array, Array]:
        """Resources m and dm/da at every state, each shape (n_a, n_z)."""
        n_a, n_z = grid.shape

        def resources(a: Array, exogenous: Mapping) -> Array:
            return _call(self._resources, {**external, **exogenous, self.endogenous: a})

        a = jnp.broadcast_to(grid.endogenous[:, None], (n_a, n_z)).ravel()
        values, slopes = jax.vmap(jax.value_and_grad(resources))(
            a, _exogenous_points(grid, (n_a, n_z))
        )
        return values.reshape(n_a, n_z), slopes.reshape(n_a, n_z)

    def _marginal_utility(
        self, grid: EGMGrid, external: Mapping, consumption: Array
    ) -> Array:
        """u'(c) for consumption of shape (m, n_z)."""
        marginal = self._marginal_utility_at(external)
        values = jax.vmap(marginal)(
            consumption.ravel(), _exogenous_points(grid, consumption.shape)
        )
        return values.reshape(consumption.shape)

    def _marginal_utility_at(
        self, external: Mapping
    ) -> Callable[[Array, Mapping], Array]:
        return marginal_utility_at(self._utility, self.action, external)

    def _inverse_marginal_utility(
        self, grid: EGMGrid, external: Mapping, marginal_utility: Array
    ) -> Array:
        """Consumption c with u'(c) = marginal_utility, shape (m, n_z)."""
        exogenous = _exogenous_points(grid, marginal_utility.shape)
        if self._inverse is not None:

            def inverse(m: Array, exogenous: Mapping) -> Array:
                return _call(
                    self._inverse, {**external, **exogenous, MARGINAL_UTILITY: m}
                )

        else:
            inverse = self._numeric_inverse(external)
        values = jax.vmap(inverse)(marginal_utility.ravel(), exogenous)
        return values.reshape(marginal_utility.shape)

    def _numeric_inverse(self, external: Mapping) -> Callable[[Array, Mapping], Array]:
        return numeric_inverse(self._utility, self.action, external)

    def _forward_map(
        self, grid: EGMGrid, period: AgentPeriod
    ) -> Callable[[Array], Array]:
        index, lower_weight = _lottery(
            grid.endogenous, period.choices[self.next_endogenous]
        )
        n_a, n_z = grid.shape
        z = jnp.broadcast_to(jnp.arange(n_z)[None, :], (n_a, n_z))

        def forward(distribution: Array) -> Array:
            end_of_period = (
                jnp.zeros((n_a, n_z))
                .at[index, z]
                .add(lower_weight * distribution)
                .at[index + 1, z]
                .add((1 - lower_weight) * distribution)
            )
            return end_of_period @ grid.transition

        return forward


def marginal_utility_at(
    utility: Callable, action: str, external: Mapping
) -> Callable[[Array, Mapping], Array]:
    """u'(c) at one point, as a function of c and the exogenous states."""

    def at(c: Array, exogenous: Mapping) -> Array:
        return _call(utility, {**external, **exogenous, action: c})

    return jax.grad(at)


def numeric_inverse(
    utility: Callable, action: str, external: Mapping
) -> Callable[[Array, Mapping], Array]:
    """Newton's method on log u'(exp(y)) = log m, which is linear in y for
    CRRA utility, followed by one corrector step: the iterations are not
    differentiated, and the corrector gives the implicit derivative
    dc/dm = 1 / u''(c) (as in pylcm)."""
    marginal = marginal_utility_at(utility, action, external)
    fixed = marginal_utility_at(utility, action, jax.lax.stop_gradient(external))

    def inverse(m: Array, exogenous: Mapping) -> Array:
        target = jnp.log(jax.lax.stop_gradient(m))
        exogenous_fixed = jax.lax.stop_gradient(exogenous)

        def log_marginal(y: Array) -> Array:
            return jnp.log(fixed(jnp.exp(y), exogenous_fixed))

        def not_done(state: tuple[Array, Array, Array]) -> Array:
            _, change, it = state
            return (change > 1e-14) & (it < _NEWTON_STEPS)  # noqa: PLR2004

        def newton(state: tuple[Array, Array, Array]) -> tuple:
            y, _, it = state
            value, slope = jax.value_and_grad(log_marginal)(y)
            step = jnp.clip((value - target) / slope, -5.0, 5.0)
            return y - step, jnp.abs(step), it + 1

        y, _, _ = jax.lax.while_loop(
            not_done, newton, (jnp.zeros_like(target), jnp.inf, 0)
        )
        c = jax.lax.stop_gradient(jnp.exp(y))
        value, slope = jax.value_and_grad(marginal)(c, exogenous)
        return c - (value - m) / slope

    return inverse


def _exogenous_points(grid: EGMGrid, shape: tuple[int, int]) -> dict[str, Array]:
    """Exogenous state values, broadcast to `shape` (..., n_z) and flattened."""
    return {
        n: jnp.broadcast_to(v[None, :], shape).ravel()
        for n, v in grid.exogenous.items()
    }


def _interpolate(x: Array, xp: Array, fp: Array) -> Array:
    """Linear interpolation (and extrapolation) of fp(xp) at x; xp increasing."""
    index, t = _locate(xp, x)
    return fp[index] + t * (fp[index + 1] - fp[index])


def _call(fn: Callable, available: Mapping) -> Array:
    return fn(**{a: available[a] for a in dags.get_free_arguments(fn)})
