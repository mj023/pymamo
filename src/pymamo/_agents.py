"""Agent numerics for grid search: choice values, smoothed Bellman operator,
distribution. The shared parts (grid, evaluation of the agent functions,
aggregates, stationary distribution) are also used by the EGM kernel.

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
import functools
from collections.abc import Callable, Mapping
from typing import NamedTuple

import dags
import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg
import numpy as np
from jax import Array

from pymamo.agent_solvers import INVERSE_MARGINAL_UTILITY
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
    """Agent quantities in one period, given next period's backward variable."""

    choices: dict[str, Array]
    """Agent variables per (state, choice), shape (n_a, n_z, n_k) for grid
    search; at the optimal choice, shape (n_a, n_z), for EGM."""

    backward: Array
    """This period's backward variable, shape (n_a, n_z): the value function
    (grid search) or the marginal value of the endogenous state (EGM)."""

    probabilities: Array | None
    """Choice probabilities, shape (n_a, n_z, n_k); None for EGM."""


class AgentChoices(NamedTuple):
    """The parts of a period that do not depend on the value function."""

    choices: dict[str, Array]
    """Agent variables per (state, choice), shape (n_a, n_z, n_k)."""

    feasible: Array
    """Whether each choice satisfies all constraints, shape (n_a, n_z, n_k)."""

    discount_factor: Array
    """A scalar, or per (state, choice) if it is an agent function."""

    index: Array
    """Lower grid index of next period's endogenous state, shape (n_a, n_z, n_k)."""

    t: Array
    """Position of next period's endogenous state in that grid interval."""


class AgentKernel:
    """Compiled form of an `Agents` declaration, solved by grid search."""

    backward_name = "V"
    """Name of the backward variable in the variable vector."""

    max_iter = 100
    """Maximum number of steps of the backward solve (Newton steps here)."""

    def __init__(self, agents: Agents) -> None:
        self.agents = agents
        self.endogenous = agents.endogenous_state
        self.exogenous = agents.exogenous_states
        self.actions = tuple(agents.actions)
        self.next_endogenous = f"next_{self.endogenous}"

        functions = {
            **{
                k: v
                for k, v in agents.functions.items()
                if k != INVERSE_MARGINAL_UTILITY
            },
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
        taste_shocks = self.agents.taste_shocks
        if taste_shocks is not None and taste_shocks.scale is None:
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
        exogenous, transition = self.exogenous_chain(params)
        action_grids = [self.agents.actions[a].to_jax() for a in self.actions]
        actions = {
            name: mesh.ravel()
            for name, mesh in zip(
                self.actions, jnp.meshgrid(*action_grids, indexing="ij"), strict=True
            )
        }
        return AgentGrid(
            endogenous=self.agents.states[self.endogenous].to_jax(),
            exogenous=exogenous,
            actions=actions,
            transition=transition,
        )

    def exogenous_chain(self, params: Mapping) -> tuple[dict[str, Array], Array]:
        """Values of each exogenous state on the combined Markov chain, and its
        transition matrix."""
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
        return exogenous, transition

    # ----------------------------------------------------------------------------
    # One period
    # ----------------------------------------------------------------------------

    def backward_shape(self, grid: AgentGrid) -> tuple[int, ...]:
        """Shape of the backward variable: the grid's, (n_a, n_z)."""
        return grid.shape

    def initial_backward(self, grid: AgentGrid) -> Array:
        """Starting value of the backward variable when nothing better is known."""
        return jnp.zeros(grid.shape)

    # The coordinates a reduced steady state (`pymamo.steady_state`) works in:
    # a policy from which one step rebuilds the backward variable. Grid search
    # has no such policy and uses the value function itself.

    def policy_shape(self, grid: AgentGrid) -> tuple[int, ...]:
        return self.backward_shape(grid)

    def policy(self, grid: AgentGrid, period: AgentPeriod) -> Array:  # noqa: ARG002
        """The coordinates of the block's solution in a period: the value
        function."""
        return period.backward

    def backward_from_policy(
        self,
        grid: AgentGrid,  # noqa: ARG002
        external: Mapping,  # noqa: ARG002
        policy: Array,
    ) -> Array:
        """The backward variable for which `policy` is the solution."""
        return policy

    def evaluate(self, own: Mapping[str, Array], external: Mapping) -> dict:
        """All agent functions at the given states and actions (arrays of one
        shape), together with `own`."""
        shape = next(iter(own.values())).shape
        flat = {n: jnp.broadcast_to(v, shape).ravel() for n, v in own.items()}
        args = {a: external[a] for a in self.external_args}
        outputs = jax.vmap(lambda point: self._point_function(**point, **args))(flat)
        return dict(own) | {n: v.reshape(shape) for n, v in outputs.items()}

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
        return self.evaluate(own, external)

    def prepare(self, grid: AgentGrid, external: Mapping) -> AgentChoices:
        """Everything about the choices that does not depend on the value function.

        `external` holds the aggregate variables and parameters the agent
        functions use, and `discount_factor` unless it is an agent function.
        """
        choices = self.choices(grid, external)
        feasible = jnp.ones(choices["utility"].shape, dtype=bool)
        for name in self.agents.constraints:
            feasible &= choices[name]
        index, t = _locate(grid.endogenous, choices[self.next_endogenous])
        return AgentChoices(
            choices=choices,
            feasible=feasible,
            discount_factor=choices.get(
                "discount_factor", external.get("discount_factor")
            ),
            index=index,
            t=t,
        )

    def bellman(
        self,
        grid: AgentGrid,
        prepared: AgentChoices,
        value_function_next: Array,
        *,
        scale: Array,
    ) -> tuple[Array, Array]:
        """Smoothed Bellman update; returns (V, choice probabilities).

        The expectation over next period's exogenous states is taken on the grid
        before interpolating: both are linear, and the interpolation weights do
        not depend on the exogenous state.
        """
        expected = value_function_next @ grid.transition.T
        z = jnp.arange(grid.shape[1])[None, :, None]
        lower = expected[prepared.index, z]
        upper = expected[prepared.index + 1, z]
        continuation = lower + prepared.t * (upper - lower)
        W = prepared.choices["utility"] + prepared.discount_factor * continuation
        # Mask after scaling: -inf / scale would make the derivative with respect
        # to the scale inf * 0 = nan at infeasible choices.
        logits = jnp.where(prepared.feasible, W / scale, -jnp.inf)
        V = scale * jax.scipy.special.logsumexp(logits, axis=-1)
        probabilities = jax.nn.softmax(logits, axis=-1)
        return V, probabilities

    def period(
        self, grid: AgentGrid, external: Mapping, backward_next: Array
    ) -> AgentPeriod:
        """One period, given next period's value function. `external` holds the
        aggregate variables and the block's parameters."""
        prepared = self.prepare(grid, external)
        V, probabilities = self.bellman(
            grid, prepared, backward_next, scale=self.taste_shock_scale(external)
        )
        return AgentPeriod(prepared.choices, V, probabilities)

    def aggregates(
        self, period: AgentPeriod, distribution: Array, available: Mapping
    ) -> dict[str, Array]:
        joint = distribution[:, :, None] * period.probabilities
        inputs = {**available, **period.choices, "distribution": joint}
        return {
            name: fn(**{a: inputs[a] for a in self.aggregate_args[name]})
            for name, fn in self.agents.aggregates.items()
        }

    def lottery(self, grid: AgentGrid, period: AgentPeriod) -> Array:
        """Probability of moving from (i, j) to endogenous grid point l, before
        the exogenous transition: shape (n_a, n_z, n_a) (Young's lottery)."""
        index, lower_weight = _lottery(
            grid.endogenous, period.choices[self.next_endogenous]
        )
        return _choice_matrix(index, lower_weight, period.probabilities)

    def forward(
        self, grid: AgentGrid, period: AgentPeriod, distribution: Array
    ) -> Array:
        """Distribution over states next period."""
        return _apply_forward(self.lottery(grid, period), distribution, grid)

    # ----------------------------------------------------------------------------
    # Steady state
    # ----------------------------------------------------------------------------

    def solve_backward(
        self, grid: AgentGrid, external: Mapping, initial: Array, *, tol: float
    ) -> tuple[Array, Array]:
        """The root of T(V) - V; returns (V, converged).

        Derivatives (with respect to prices and parameters, through `external`)
        come from the implicit function theorem, (I - T'(V)) dV = dT, not from
        differentiating the iterations; see `_value_function_jvp`.
        """
        prepared = self.prepare(grid, external)
        scale = self.taste_shock_scale(external)
        return _value_function(self, grid, prepared, initial, scale, tol, self.max_iter)

    def _newton_value_function(
        self,
        grid: AgentGrid,
        prepared: AgentChoices,
        initial: Array,
        *,
        scale: Array,
        tol: float,
        max_iter: int,
    ) -> tuple[Array, Array]:
        """Newton's method on V - T(V) = 0; returns (V, converged).

        With taste shocks, the Bellman operator T is smooth, with derivative
        T'(V) H = discount * sum_k p_k * interpolate(H Pi'), so Newton's method
        is policy iteration: it converges in a few steps instead of the
        hundreds that value function iteration needs at a discount factor close
        to one. The Newton system is solved inexactly by BiCGStab, which only
        needs products with T'(V) (GMRES needed several times more of them).
        Convergence: max |T(V) - V| <= tol.
        """

        def not_done(state: tuple[Array, Array, Array]) -> Array:
            _, change, it = state
            # ~isnan, not isfinite: the loop starts from change = inf.
            return (change > tol) & (it < max_iter) & ~jnp.isnan(change)

        def step(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            V, _, it = state
            V_new, probabilities = self.bellman(grid, prepared, V, scale=scale)
            residual = V_new - V
            weights = _choice_matrix(
                prepared.index,
                1.0 - prepared.t,
                probabilities * prepared.discount_factor,
            )

            def newton_matrix(H: Array) -> Array:
                expected = H @ grid.transition.T
                return H - jnp.einsum("ijl,lj->ij", weights, expected)

            newton_step, _ = jax.scipy.sparse.linalg.bicgstab(
                newton_matrix, residual, tol=1e-6, atol=0.1 * tol
            )
            return V + newton_step, jnp.max(jnp.abs(residual)), it + 1

        V, change, _ = jax.lax.while_loop(
            not_done, step, (initial, jnp.asarray(jnp.inf), jnp.asarray(0))
        )
        return V, change <= tol

    def stationary_distribution(
        self,
        grid: AgentGrid,
        period: AgentPeriod,
        initial: Array,
        *,
        tol: float,
        max_iter: int,
    ) -> tuple[Array, Array]:
        """The stationary distribution; returns (D, converged). The transition is
        built once, so each step is a matrix product."""
        lottery = self.lottery(grid, period)
        return stationary_distribution(
            lambda D: _apply_forward(lottery, D, grid),
            initial,
            tol=tol,
            max_iter=max_iter,
        )


def stationary_distribution(
    forward: Callable[[Array], Array],
    initial: Array,
    *,
    tol: float,
    max_iter: int,
) -> tuple[Array, Array]:
    """The fixed point of the linear map `forward` with total mass one; returns
    (D, converged).

    D is the root of f(D) = forward(D) - D - (sum(D) - 1) / N: at a root,
    summing over all N cells gives sum(D) = 1, and then D is stationary. The
    last term also makes the Jacobian of f non-singular (forward - I alone is
    singular, by mass conservation), as the implicit function theorem requires.
    f is affine, so the root is found by BiCGStab, starting from `initial`, then
    made non-negative and polished by forward iteration until the change is at
    most `tol`. Derivatives come from `custom_root`.
    """
    n_cells = initial.size

    def residual(D: Array) -> Array:
        return forward(D) - D - (D.sum() - 1.0) / n_cells

    def solve(f: Callable, D0: Array) -> tuple[Array, Array]:
        constant = f(jnp.zeros_like(D0))
        D, _ = jax.scipy.sparse.linalg.bicgstab(
            lambda D: f(D) - constant, -constant, x0=D0, tol=1e-13, atol=0.0
        )
        # The Krylov solution can have entries of order -1e-15 where the mass is
        # zero; forward iteration keeps D non-negative from here.
        D = jnp.maximum(D, 0.0)
        # BiCGStab can break down without notice (NaN), e.g. on the larger
        # transitions of two-asset blocks; forward iteration from the initial
        # guess still converges then.
        usable = jnp.all(jnp.isfinite(D)) & (D.sum() > 0)
        D = jnp.where(usable, D / jnp.where(usable, D.sum(), 1.0), D0)
        return _iterate_distribution(forward, D, tol=tol, max_iter=max_iter)

    return jax.lax.custom_root(residual, initial, solve, _tangent_solve, has_aux=True)


def _iterate_distribution(
    forward: Callable[[Array], Array], initial: Array, *, tol: float, max_iter: int
) -> tuple[Array, Array]:
    """Forward iteration from `initial`; returns (D, converged)."""

    def not_done(state: tuple[Array, Array, Array]) -> Array:
        _, change, it = state
        # ~isnan, not isfinite: the loop starts from change = inf.
        return (change > tol) & (it < max_iter) & ~jnp.isnan(change)

    def step(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        D, _, it = state
        D_new = forward(D)
        # Rounding in the transition probabilities would otherwise let the total
        # mass drift over many iterations.
        D_new = D_new / D_new.sum()
        return D_new, jnp.max(jnp.abs(D_new - D)), it + 1

    D, change, _ = jax.lax.while_loop(
        not_done, step, (initial, jnp.asarray(jnp.inf), jnp.asarray(0))
    )
    return D, change <= tol


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _value_function(
    kernel: AgentKernel,
    grid: AgentGrid,
    prepared: AgentChoices,
    initial: Array,
    scale: Array,
    tol: Array,
    max_iter: Array,
) -> tuple[Array, Array]:
    return kernel._newton_value_function(  # noqa: SLF001
        grid, prepared, initial, scale=scale, tol=tol, max_iter=max_iter
    )


@_value_function.defjvp
def _value_function_jvp(
    kernel: AgentKernel, primals: tuple, tangents: tuple
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    """Implicit differentiation of V = T(V): (I - T'(V)) dV = dT, where dT is the
    change of T at the fixed V. `jax.lax.custom_root` would apply T' as a full
    jvp of the Bellman operator; the explicit matrix of choice probabilities
    and interpolation weights is far cheaper. The solve is a
    `custom_linear_solve` with a transpose, so reverse mode works as well."""
    grid, prepared, initial, scale, tol, max_iter = primals
    grid_dot, prepared_dot, _, scale_dot, _, _ = tangents
    V, converged = _value_function(
        kernel, grid, prepared, initial, scale, tol, max_iter
    )

    def bellman_at_root(
        grid: AgentGrid, prepared: AgentChoices, scale: Array
    ) -> tuple[Array, Array]:
        return kernel.bellman(grid, prepared, V, scale=scale)

    (_, probabilities), (rhs, _) = jax.jvp(
        bellman_at_root, (grid, prepared, scale), (grid_dot, prepared_dot, scale_dot)
    )
    weights = _choice_matrix(
        prepared.index, 1.0 - prepared.t, probabilities * prepared.discount_factor
    )

    def newton_matrix(H: Array) -> Array:
        return H - jnp.einsum("ijl,lj->ij", weights, H @ grid.transition.T)

    V_dot = _linear_solve(newton_matrix, rhs)
    return (V, converged), (V_dot, np.zeros(converged.shape, jax.dtypes.float0))


def _tangent_solve(linearized: Callable[[Array], Array], rhs: Array) -> Array:
    """Solve linearized(x) = rhs, for the derivatives of a root (custom_root)."""
    return _linear_solve(linearized, rhs)


def _linear_solve(matvec: Callable[[Array], Array], rhs: Array) -> Array:
    """Solve matvec(x) = rhs, for implicit derivatives.

    Wrapped in `custom_linear_solve` with an explicit transpose, without which
    JAX cannot transpose the Krylov solver, so reverse mode (`jax.grad`) would
    fail.
    """
    return jax.lax.custom_linear_solve(
        matvec, rhs, solve=_krylov_solve, transpose_solve=_krylov_solve
    )


def _krylov_solve(
    matvec: Callable[[Array], Array], b: Array, *, rtol: float = 1e-10
) -> Array:
    """BiCGStab, continued by restarted GMRES if it has not converged.

    BiCGStab is fast here but can break down without notice (it does on the
    transposed systems of reverse mode); GMRES never increases the residual.
    The fallback is a while loop rather than a `cond`, so that under `vmap`
    (e.g. in `jacfwd`) it only runs when needed.
    """
    target = rtol * jnp.linalg.norm(b)
    x, _ = jax.scipy.sparse.linalg.bicgstab(matvec, b, tol=rtol, atol=0.0)

    def not_converged(state: tuple[Array, Array]) -> Array:
        x, it = state
        error = jnp.linalg.norm(matvec(x) - b)
        return (error > target) & (it < 20) & ~jnp.isnan(error)  # noqa: PLR2004

    def restart(state: tuple[Array, Array]) -> tuple[Array, Array]:
        x, it = state
        x, _ = jax.scipy.sparse.linalg.gmres(
            matvec,
            b,
            x0=x,
            tol=rtol,
            atol=0.0,
            restart=50,
            maxiter=1,
            solve_method="incremental",
        )
        return x, it + 1

    x, _ = jax.lax.while_loop(not_converged, restart, (x, jnp.asarray(0)))
    return x


def _choice_matrix(index: Array, lower_weight: Array, mass: Array) -> Array:
    """Sum over choices k of mass[i, j, k], split between the grid points
    index[i, j, k] (share lower_weight) and index + 1: shape (n_a, n_z, n_a)."""
    n_a, n_z, _ = mass.shape
    i = jnp.broadcast_to(jnp.arange(n_a)[:, None, None], mass.shape)
    j = jnp.broadcast_to(jnp.arange(n_z)[None, :, None], mass.shape)
    return (
        jnp.zeros((n_a, n_z, n_a))
        .at[i, j, index]
        .add(lower_weight * mass)
        .at[i, j, index + 1]
        .add((1 - lower_weight) * mass)
    )


def _apply_forward(lottery: Array, distribution: Array, grid: AgentGrid) -> Array:
    end_of_period = jnp.einsum("ij,ijl->lj", distribution, lottery)
    return end_of_period @ grid.transition


def _locate(grid: Array, x: Array) -> tuple[Array, Array]:
    """Index of the grid interval containing x (end intervals for points outside)
    and the position t of x within it (t outside [0, 1] when extrapolating)."""
    index = jnp.clip(jnp.searchsorted(grid, x, side="right") - 1, 0, grid.shape[0] - 2)
    t = (x - grid[index]) / (grid[index + 1] - grid[index])
    return index, t


def _lottery(grid: Array, x: Array) -> tuple[Array, Array]:
    """Lower grid index and the share of mass placed there; points outside the
    grid put all mass on the nearest end point. `where` rather than `clip`, so that
    the derivative at exactly the grid bounds is that of the interior branch."""
    index, t = _locate(grid, x)
    lower_weight = jnp.where(t < 0, 1.0, jnp.where(t > 1, 0.0, 1.0 - t))
    return index, lower_weight
