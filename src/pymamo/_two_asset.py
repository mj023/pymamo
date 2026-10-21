"""Agent numerics for two assets: the two-asset endogenous grid method of
Auclert, Bardoczy, Rognlie and Straub (2021, appendix E; `hh_twoasset.py` of
their `sequence_jacobian` package).

States are a liquid asset b, an illiquid asset a and the exogenous states z.
Public arrays are indexed (liquid, illiquid, exogenous): `(n_b, n_a, n_z)`;
inside a step they are indexed `(n_z, n_b, n_a)`, as in SSJ, so that the
interpolations run along the last axis. The backward variable stacks the
marginal values of the illiquid and the liquid asset, shape (2, n_b, n_a, n_z).

With W_a, W_b the discounted expected marginal values of the next states, one
step solves, on the grid of next period's liquid asset b':

1. where the liquid choice is unconstrained, W_a / W_b = 1 + Psi_1(a', a) for
   a' (the adjustment cost's derivative in its first argument), at each a;
   consumption from u'(c) = W_b(b', a'); today's liquid asset b from the
   budget constraint, which inverts to b'(b, a) and a'(b, a);
2. where the liquid borrowing limit binds (b' at its lowest point), the same
   with u'(c) = (1 + kappa) W_b and W_a / W_b / (1 + kappa) = 1 + Psi_1 on a
   grid of multipliers kappa, which inverts to a'(b, a);
3. consumption from the budget constraint, and the envelope conditions
   V_a = (1 + r_a - Psi_2) u'(c), V_b = (1 + r_b) u'(c).

Interpolation and extrapolation follow SSJ, so that the steady state matches
theirs. All of it is differentiable almost everywhere, as the implicit
differentiation of the steady state and the sequence space need.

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
    _lottery,
    _tangent_solve,
    stationary_distribution,
)
from pymamo._egm import marginal_utility_at, numeric_inverse
from pymamo.agent_solvers import INVERSE_MARGINAL_UTILITY, MARGINAL_UTILITY, TwoAssetEGM
from pymamo.agents import Agents

STEPS_PER_CHECK = 10
"""Backward steps per convergence check: they are one unrolled loop body, so
the GPU runs them without a round trip to the host for the loop's condition."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TwoAssetGrid:
    liquid: Array
    """Grid of the liquid asset, shape (n_b,); its lowest point is the limit."""

    illiquid: Array
    """Grid of the illiquid asset, shape (n_a,)."""

    exogenous: dict[str, Array]
    """Values of each exogenous state on the combined chain, each shape (n_z,)."""

    transition: Array
    """Transition matrix of the combined exogenous chain, shape (n_z, n_z)."""

    multiplier: Array
    """The multipliers kappa of the constrained step, decreasing, (n_k,)."""

    @property
    def shape(self) -> tuple[int, int, int]:
        return (
            self.liquid.shape[0],
            self.illiquid.shape[0],
            self.transition.shape[0],
        )


class TwoAssetPrepared(NamedTuple):
    """The parts of a step that do not depend on the marginal values."""

    income: Array
    """Income per exogenous state, (n_z,)."""

    liquid_return: Array
    illiquid_return: Array

    cost_slope: Array
    """Psi_1(a'_i, a_j) on the illiquid grid, (n_a, n_a)."""


class TwoAssetKernel(AgentKernel):
    """Compiled form of an `Agents` declaration solved by `TwoAssetEGM`."""

    backward_name = "marginal_values"

    max_iter = 100_000
    """Maximum number of backward steps; each one contracts roughly by beta."""

    def __init__(self, agents: Agents) -> None:
        # Not AgentKernel.__init__: there are two endogenous states, and the
        # choices are the next states rather than transitions.
        self.agents = agents
        portfolio = agents.portfolio
        self.portfolio = portfolio
        self.liquid, self.illiquid = portfolio.liquid, portfolio.illiquid
        self.endogenous = (self.liquid, self.illiquid)
        self.exogenous = agents.exogenous_states
        self.action = portfolio.action
        self.actions = (self.action,)
        self.next_liquid = f"next_{self.liquid}"
        self.next_illiquid = f"next_{self.illiquid}"

        functions = {
            k: v for k, v in agents.functions.items() if k != INVERSE_MARGINAL_UTILITY
        }
        self.outputs = tuple(functions)
        self._point_function = dags.concatenate_functions(
            functions, targets=list(functions), return_type="dict"
        )
        self._utility = dags.concatenate_functions(functions, targets="utility")
        self._income = dags.concatenate_functions(functions, targets=portfolio.income)
        self._cost = dags.concatenate_functions(
            functions, targets=portfolio.adjustment_cost
        )
        self._inverse = agents.functions.get(INVERSE_MARGINAL_UTILITY)
        own = {
            *self.endogenous,
            *self.exogenous,
            self.action,
            self.next_liquid,
            self.next_illiquid,
        }
        inverse_args = (
            [] if self._inverse is None else dags.get_free_arguments(self._inverse)
        )
        self.external_args = tuple(
            dict.fromkeys(
                a
                for a in (
                    *dags.get_free_arguments(self._point_function),
                    *inverse_args,
                    portfolio.liquid_return,
                    portfolio.illiquid_return,
                )
                if a not in own and a != MARGINAL_UTILITY
            )
        )
        point_args = dags.get_free_arguments(self._point_function)
        self._point_args = tuple(a for a in point_args if a not in own)
        self._point_own = tuple(a for a in point_args if a in own)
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

    def evaluate(self, own: Mapping[str, Array], external: Mapping) -> dict:
        """All agent functions at the given states and choices (arrays of one
        shape), together with `own`."""
        shape = next(iter(own.values())).shape
        flat = {n: jnp.broadcast_to(own[n], shape).ravel() for n in self._point_own}
        args = {a: external[a] for a in self._point_args}
        outputs = jax.vmap(lambda point: self._point_function(**point, **args))(flat)
        return dict(own) | {n: v.reshape(shape) for n, v in outputs.items()}

    # ----------------------------------------------------------------------------
    # Grid
    # ----------------------------------------------------------------------------

    def build_grid(self, params: Mapping) -> TwoAssetGrid:
        exogenous, transition = self.exogenous_chain(params)
        solver = self.agents.solver
        assert isinstance(solver, TwoAssetEGM)  # noqa: S101
        return TwoAssetGrid(
            liquid=self.agents.states[self.liquid].to_jax(),
            illiquid=self.agents.states[self.illiquid].to_jax(),
            exogenous=exogenous,
            transition=transition,
            multiplier=jnp.sort(solver.multiplier_grid.to_jax())[::-1],
        )

    def backward_shape(self, grid: TwoAssetGrid) -> tuple[int, ...]:
        return (2, *grid.shape)

    def initial_backward(self, grid: TwoAssetGrid) -> Array:
        """NaN: `solve_backward` then starts from consuming a tenth of
        resources, which needs prices."""
        return jnp.full(self.backward_shape(grid), jnp.nan)

    def policy_shape(self, grid: TwoAssetGrid) -> tuple[int, ...]:
        return (2, *grid.shape)

    def policy(self, grid: TwoAssetGrid, period: AgentPeriod) -> Array:  # noqa: ARG002
        """The next illiquid and liquid positions, (2, n_b, n_a, n_z)."""
        return jnp.stack(
            [period.choices[self.next_illiquid], period.choices[self.next_liquid]]
        )

    def backward_from_policy(
        self, grid: TwoAssetGrid, external: Mapping, policy: Array
    ) -> Array:
        """The marginal values of choosing `policy`, by the budget constraint
        and the envelope conditions."""
        prepared = self._prepare(grid, external)
        rb, ra = prepared.liquid_return, prepared.illiquid_return
        a_next, b_next = (_to_inner(x) for x in policy)
        a_grid, b_grid = grid.illiquid, grid.liquid
        psi = jnp.vectorize(self._cost_at(external))(a_next, a_grid)
        psi2 = jnp.vectorize(self._cost_slopes(external))(a_next, a_grid)[1]
        c = (
            prepared.income[:, None, None]
            + (1 + rb) * b_grid[None, :, None]
            + (1 + ra) * a_grid
            - psi
            - a_next
            - b_next
        )
        uc = self._marginal_utility(grid, external, c)
        return jnp.stack([_to_outer((1 + ra - psi2) * uc), _to_outer((1 + rb) * uc)])

    # ----------------------------------------------------------------------------
    # One period
    # ----------------------------------------------------------------------------

    def period(
        self, grid: TwoAssetGrid, external: Mapping, backward_next: Array
    ) -> AgentPeriod:
        """One period, given next period's marginal values. `external` holds the
        aggregate variables and the block's parameters."""
        step = self._step(grid, external, backward_next)
        n_b, n_a, n_z = grid.shape
        own = {
            self.liquid: jnp.broadcast_to(grid.liquid[:, None, None], grid.shape),
            self.illiquid: jnp.broadcast_to(grid.illiquid[None, :, None], grid.shape),
            **{
                n: jnp.broadcast_to(v[None, None, :], (n_b, n_a, n_z))
                for n, v in grid.exogenous.items()
            },
            self.action: step.consumption,
            self.next_liquid: step.liquid,
            self.next_illiquid: step.illiquid,
        }
        return AgentPeriod(self.evaluate(own, external), step.backward, None)

    def aggregates(
        self, period: AgentPeriod, distribution: Array, available: Mapping
    ) -> dict[str, Array]:
        inputs = {**available, **period.choices, "distribution": distribution}
        return {
            name: fn(**{a: inputs[a] for a in self.aggregate_args[name]})
            for name, fn in self.agents.aggregates.items()
        }

    def forward(
        self, grid: TwoAssetGrid, period: AgentPeriod, distribution: Array
    ) -> Array:
        """Distribution over states next period (lotteries in both assets, then
        the exogenous transition)."""
        return self._forward_map(grid, period)(distribution)

    # ----------------------------------------------------------------------------
    # Steady state
    # ----------------------------------------------------------------------------

    def solve_backward(
        self, grid: TwoAssetGrid, external: Mapping, initial: Array, *, tol: float
    ) -> tuple[Array, Array]:
        """The fixed point of the backward step; returns (marginal values,
        converged). Iterates until the largest change of the marginal values,
        relative to 1 + their size, is at most `tol`, checking every
        STEPS_PER_CHECK steps. If `initial` has NaN entries, the iteration
        starts from consuming a tenth of resources. Derivatives come from the
        implicit function theorem (`custom_root`)."""
        prepared = self._prepare(grid, external)
        start = jnp.where(
            jnp.isnan(initial), self._initial_guess(grid, external, prepared), initial
        )

        def residual(V: Array) -> Array:
            return self._step(grid, external, V).backward - V

        def solve(_residual: Callable, V0: Array) -> tuple[Array, Array]:
            return self._iterate(grid, external, prepared, V0, tol=tol)

        return jax.lax.custom_root(residual, start, solve, _tangent_solve, has_aux=True)

    def stationary_distribution(
        self,
        grid: TwoAssetGrid,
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
        grid: TwoAssetGrid,
        external: Mapping,
        prepared: TwoAssetPrepared,
        initial: Array,
        *,
        tol: float,
    ) -> tuple[Array, Array]:
        def step(V: Array) -> Array:
            return self._step(grid, external, V, prepared).backward

        def not_done(state: tuple[Array, Array, Array]) -> Array:
            _, change, it = state
            # ~isnan, not isfinite: the loop starts from change = inf.
            return (change > tol) & (it < self.max_iter) & ~jnp.isnan(change)

        def body(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            V, _, it = state
            V = jax.lax.fori_loop(
                0, STEPS_PER_CHECK - 1, lambda _, V: step(V), V, unroll=True
            )
            V_new = step(V)
            change = jnp.max(jnp.abs(V_new - V) / (1 + jnp.abs(V)))
            return V_new, change, it + STEPS_PER_CHECK

        V, change, _ = jax.lax.while_loop(
            not_done, body, (initial, jnp.asarray(jnp.inf), jnp.asarray(0))
        )
        return V, change <= tol

    def _prepare(self, grid: TwoAssetGrid, external: Mapping) -> TwoAssetPrepared:
        portfolio = self.portfolio
        income = jax.vmap(
            lambda exogenous: _call(self._income, {**external, **exogenous})
        )(grid.exogenous)
        a = grid.illiquid
        slope = jax.vmap(
            jax.vmap(self._cost_slopes(external), in_axes=(None, 0)), in_axes=(0, None)
        )(a, a)[0]
        return TwoAssetPrepared(
            income=income,
            liquid_return=external[portfolio.liquid_return],
            illiquid_return=external[portfolio.illiquid_return],
            cost_slope=slope,
        )

    def _cost_at(self, external: Mapping) -> Callable[[Array, Array], Array]:
        """Psi(a', a) at one point."""

        def cost(next_illiquid: Array, illiquid: Array) -> Array:
            return _call(
                self._cost,
                {
                    **external,
                    self.next_illiquid: next_illiquid,
                    self.illiquid: illiquid,
                },
            )

        return cost

    def _cost_slopes(self, external: Mapping) -> Callable:
        """(Psi_1, Psi_2) at one point."""
        return jax.grad(self._cost_at(external), argnums=(0, 1))

    def _initial_guess(
        self, grid: TwoAssetGrid, external: Mapping, prepared: TwoAssetPrepared
    ) -> Array:
        """Marginal values of consuming a tenth of resources."""
        rb, ra = prepared.liquid_return, prepared.illiquid_return
        resources = (
            prepared.income[None, None, :]
            + (1 + rb) * grid.liquid[:, None, None]
            + (1 + ra) * grid.illiquid[None, :, None]
        )
        marginal = self._marginal_utility(grid, external, _to_inner(0.1 * resources))
        marginal = _to_outer(marginal)
        return jnp.stack([(1 + ra) * marginal, (1 + rb) * marginal])

    class _Step(NamedTuple):
        backward: Array
        illiquid: Array
        liquid: Array
        consumption: Array

    def _step(
        self,
        grid: TwoAssetGrid,
        external: Mapping,
        V_next: Array,
        prepared: TwoAssetPrepared | None = None,
    ) -> TwoAssetKernel._Step:
        """One backward step from next period's marginal values (2, n_b, n_a,
        n_z); the policies and this period's marginal values."""
        if prepared is None:
            prepared = self._prepare(grid, external)
        a_grid, b_grid, k_grid = grid.illiquid, grid.liquid, grid.multiplier
        n_b, n_a, n_z = grid.shape
        rb, ra = prepared.liquid_return, prepared.illiquid_return
        income = prepared.income[:, None, None]
        cost = jnp.vectorize(self._cost_at(external))
        beta = external["discount_factor"]
        # discounted expected marginal values of (b', a'), (n_z, n_b, n_a)
        Wa = beta * _to_inner(V_next[0] @ grid.transition.T)
        Wb = beta * _to_inner(V_next[1] @ grid.transition.T)
        ratio = Wa / Wb
        rhs = 1 + prepared.cost_slope
        queries = jnp.broadcast_to(b_grid, (n_z, n_a, n_b))

        # 1. unconstrained: a'(z, b', a), consumption, then b'(z, b, a), a'(z, b, a)
        i, pi = _crossing(ratio, rhs)
        a_endo = _apply(i, pi, a_grid)
        c_endo = self._consumption(grid, external, _apply(i, pi, Wb))
        b_endo = (
            c_endo + a_endo - income + b_grid[None, :, None] - (1 + ra) * a_grid
        ) + cost(a_endo, a_grid)
        i, pi = _coordinates((b_endo / (1 + rb)).swapaxes(1, 2), queries)
        a_unconstrained = _apply(i, pi, a_endo.swapaxes(1, 2)).swapaxes(1, 2)
        b_unconstrained = _apply(i, pi, b_grid).swapaxes(1, 2)

        # 2. constrained (b' at the limit): a'(z, kappa, a), then a'(z, b, a)
        shadow = 1 + k_grid[None, :, None]
        i, pi = _crossing(ratio[:, :1, :] / shadow, rhs)
        a_endo = _apply(i, pi, a_grid)
        c_endo = self._consumption(grid, external, shadow * _apply(i, pi, Wb[:, :1, :]))
        b_endo = (c_endo + a_endo - income + b_grid[0] - (1 + ra) * a_grid) + cost(
            a_endo, a_grid
        )
        i, pi = _coordinates((b_endo / (1 + rb)).swapaxes(1, 2), queries)
        a_constrained = _apply(i, pi, a_endo.swapaxes(1, 2)).swapaxes(1, 2)

        # 3. combine; consumption and the envelope conditions
        constrained = b_unconstrained <= b_grid[0]
        b_next = jnp.where(constrained, b_grid[0], b_unconstrained)
        a_next = jnp.where(constrained, a_constrained, a_unconstrained)
        psi = cost(a_next, a_grid)
        psi2 = jnp.vectorize(self._cost_slopes(external))(a_next, a_grid)[1]
        c = (
            income
            + (1 + rb) * b_grid[None, :, None]
            + (1 + ra) * a_grid
            - psi
            - a_next
            - b_next
        )
        uc = self._marginal_utility(grid, external, c)
        backward = jnp.stack(
            [_to_outer((1 + ra - psi2) * uc), _to_outer((1 + rb) * uc)]
        )
        return self._Step(backward, _to_outer(a_next), _to_outer(b_next), _to_outer(c))

    def _marginal_utility(
        self, grid: TwoAssetGrid, external: Mapping, consumption: Array
    ) -> Array:
        """u'(c) for consumption indexed (n_z, ...)."""
        marginal = marginal_utility_at(self._utility, self.action, external)
        return _per_state(marginal, consumption, grid)

    def _consumption(
        self, grid: TwoAssetGrid, external: Mapping, marginal_utility: Array
    ) -> Array:
        """c with u'(c) = marginal_utility, indexed (n_z, ...)."""
        if self._inverse is None:
            inverse = numeric_inverse(self._utility, self.action, external)
        else:

            def inverse(m: Array, exogenous: Mapping) -> Array:
                return _call(
                    self._inverse, {**external, **exogenous, MARGINAL_UTILITY: m}
                )

        return _per_state(inverse, marginal_utility, grid)

    def _forward_map(
        self, grid: TwoAssetGrid, period: AgentPeriod
    ) -> Callable[[Array], Array]:
        ib, wb = _lottery(grid.liquid, period.choices[self.next_liquid])
        ia, wa = _lottery(grid.illiquid, period.choices[self.next_illiquid])
        z = jnp.broadcast_to(jnp.arange(grid.shape[2])[None, None, :], grid.shape)

        def forward(distribution: Array) -> Array:
            end_of_period = (
                jnp.zeros(grid.shape)
                .at[ib, ia, z]
                .add(wb * wa * distribution)
                .at[ib + 1, ia, z]
                .add((1 - wb) * wa * distribution)
                .at[ib, ia + 1, z]
                .add(wb * (1 - wa) * distribution)
                .at[ib + 1, ia + 1, z]
                .add((1 - wb) * (1 - wa) * distribution)
            )
            return end_of_period @ grid.transition

        return forward


# --------------------------------------------------------------------------------------
# Interpolation, as in SSJ
# --------------------------------------------------------------------------------------


def _coordinates(x: Array, xq: Array) -> tuple[Array, Array]:
    """Brackets of the query points xq in the ascending data x, along the last
    axis (x (..., n), xq (..., m)): xq = pi x[i] + (1 - pi) x[i + 1], with
    linear extrapolation beyond x's ends (SSJ's `interpolate_coord`). Each
    query is compared with all of x at once, which is fast for short axes."""
    n = x.shape[-1]
    i = jnp.clip(jnp.sum(x[..., None, :] < xq[..., :, None], axis=-1) - 1, 0, n - 2)
    low = jnp.take_along_axis(x, i, axis=-1)
    high = jnp.take_along_axis(x, i + 1, axis=-1)
    return i, (high - xq) / (high - low)


def _apply(i: Array, pi: Array, y: Array) -> Array:
    """pi y[i] + (1 - pi) y[i + 1] along the last axis (SSJ's `apply_coord`)."""
    y = jnp.broadcast_to(y, (*i.shape[:-1], y.shape[-1]))
    low = jnp.take_along_axis(y, i, axis=-1)
    return pi * low + (1 - pi) * jnp.take_along_axis(y, i + 1, axis=-1)


def _crossing(lhs: Array, rhs: Array) -> tuple[Array, Array]:
    """For lhs (..., n) and rhs (n, m), for each j < m the bracket i and weight
    pi where lhs = rhs[:, j] by linear interpolation, with lhs - rhs
    decreasing in i and the solution increasing in j (SSJ's
    `lhs_equals_rhs_interpolate`): i = 0 and pi = 1 if lhs < rhs already at
    i = 0, and extrapolation from the last two points if lhs >= rhs
    everywhere."""
    n = rhs.shape[0]
    difference = lhs[..., :, None] - rhs
    below = difference < 0
    first = jnp.where(jnp.any(below, axis=-2), jnp.argmax(below, axis=-2), n - 1)
    first = jax.lax.cummax(first, axis=first.ndim - 1)
    lower_index = jnp.maximum(first - 1, 0)

    def excess(index: Array) -> Array:
        return -jnp.take_along_axis(difference, index[..., None, :], axis=-2)[..., 0, :]

    upper, lower = excess(first), excess(lower_index)
    # where first = 0 both brackets are the same point; a safe denominator
    # keeps the unused branch finite, without which reverse mode gives NaN
    at_start = first == 0
    gap = jnp.where(at_start, 1.0, upper - lower)
    return lower_index, jnp.where(at_start, 1.0, upper / gap)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _to_inner(x: Array) -> Array:
    """(n_b, n_a, n_z) -> (n_z, n_b, n_a)."""
    return jnp.moveaxis(x, -1, 0)


def _to_outer(x: Array) -> Array:
    """(n_z, n_b, n_a) -> (n_b, n_a, n_z)."""
    return jnp.moveaxis(x, 0, -1)


def _per_state(
    fn: Callable[[Array, Mapping], Array], x: Array, grid: TwoAssetGrid
) -> Array:
    """fn(x, exogenous) at every entry of x, indexed (n_z, ...)."""
    exogenous = {
        n: jnp.broadcast_to(v.reshape(-1, *([1] * (x.ndim - 1))), x.shape).ravel()
        for n, v in grid.exogenous.items()
    }
    return jax.vmap(fn)(x.ravel(), exogenous).reshape(x.shape)


def _call(fn: Callable, available: Mapping) -> Array:
    return fn(**{a: available[a] for a in dags.get_free_arguments(fn)})
