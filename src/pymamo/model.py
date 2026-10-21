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
leads, and for each agent block its backward variable on the grid (the value
function for grid search, the marginal value for EGM) and its
distribution without the last cell (it equals one minus the rest), which removes
the unit root of mass conservation. Entries are stored when they are determined
(end-of-period timing, as in Dynare): endogenous states and distributions hold
their beginning-of-next-period values. See `Model.residual_function`.

"""

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from pymamo._agents import AgentGrid, AgentKernel
from pymamo._params import Params
from pymamo._structure import AGENT_INPUTS, _call, analyze, period_graph
from pymamo.agents import Agents
from pymamo.exceptions import SolverError
from pymamo.linear_system import LinearSystem
from pymamo.linearize import linearize
from pymamo.perfect_foresight import PerfectForesightPath, perfect_foresight_path
from pymamo.processes import Process
from pymamo.reduction import (
    BlockLayout,
    Layout,
    ReducedBasis,
    ReductionMethod,
    ReductionProblem,
    check_block_structure,
)
from pymamo.sequence_space import (
    SequenceSpaceSolution,
    SequenceSpaceSystem,
    build_sequence_space_system,
    expand_paths,
    sequence_space_structure,
    sequence_space_system,
    solve_sequence_space,
)
from pymamo.steady_state._newton import fail_if_not_steady_state, solve_steady_state
from pymamo.steady_state._reduced import (
    SteadyStateBasis,
    reduced_steady_state,
    steady_state_basis,
)
from pymamo.steady_state._types import (
    AgentOutcome,
    AgentSteadyState,
    SteadyState,
)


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
        object.__setattr__(
            self,
            "_steady_state_solver",
            jax.jit(functools.partial(solve_steady_state, self)),
        )
        object.__setattr__(
            self,
            "_reduced_solver",
            jax.jit(
                functools.partial(reduced_steady_state, self),
                static_argnames=("steps", "polish"),
            ),
        )
        object.__setattr__(self, "_residuals", self._make_residuals())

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
        max_iter: int = 50,
        basis: SteadyStateBasis | None = None,
        steps: int = 8,
        polish: int = 0,
    ) -> SteadyState:
        """Solve for the steady state by root-finding over the endogenous states
        and the unknowns; exogenous states are at their unconditional mean.

        With a `basis` (from `steady_state_basis`), the agent blocks are solved
        in their reduced coordinates instead, together with the aggregates, by
        `steps` Gauss-Newton steps from the basis' starting point;
        `initial_guess`, `vfi_tol`, `distribution_tol` and `max_iter` are then
        not used, and `tol` only checks the aggregate residuals.

        For each guess, every agent block solves its problem (Newton's method on
        the Bellman equation) and its stationary distribution (forward
        iteration); the residuals are the laws of motion of the endogenous states
        and the equilibrium conditions, with every variable at its steady-state
        value. The guesses are updated by Newton's method with a backtracking
        line search, using the exact Jacobian of the residuals. The whole solve
        is one compiled JAX function, compiled once per model.

        Args:
            params: Parameters; see `get_params_template`.
            initial_guess: Starting values of the endogenous states and unknowns
                (default 0).
            tol: Maximum absolute residual of the aggregate conditions.
            vfi_tol: Convergence tolerance of the agents' backward variables:
                max |T(V) - V| for grid search, the largest change of the
                marginal value relative to 1 + its size for EGM.
            distribution_tol: Convergence tolerance of the distributions.
            max_iter: Maximum number of Newton steps on the aggregates.
            basis: A reduced basis of the steady state; see above.
            steps: Gauss-Newton steps of the reduced solve.
            polish: Forward iterations of each reduced distribution after the
                solve, for the Jacobians that use it; the aggregates do not
                change.

        """
        model_params, block_params = self._structure.params.resolve(params)
        if basis is not None:
            grids = self._build_grids(block_params)
            out = self._reduced_solver(
                basis, model_params, block_params, grids, steps=steps, polish=polish
            )
            fail_if_not_steady_state(self, out, tol)
            return self._steady_state_from(out, grids)
        searched = self._searched
        guess = dict(initial_guess or {})
        unknown = set(guess) - set(searched)
        if unknown:
            raise ValueError(
                f"initial_guess names {sorted(unknown)}, which are neither "
                "endogenous states nor unknowns."
            )
        grids = self._build_grids(block_params)
        x0 = jnp.asarray([float(guess.get(n, 0.0)) for n in searched])
        initial = {
            b: {
                "V": self._structure.kernels[b].initial_backward(g),
                "D": jnp.full(g.shape, 1.0 / math.prod(g.shape)),
            }
            for b, g in grids.items()
        }
        out = self._steady_state_solver(
            x0,
            model_params,
            block_params,
            grids,
            initial,
            tol=tol,
            vfi_tol=vfi_tol,
            distribution_tol=distribution_tol,
            max_iter=max_iter,
        )
        fail_if_not_steady_state(self, out, tol)
        return self._steady_state_from(out, grids)

    def steady_state_basis(
        self,
        params_draws: Sequence[Params],
        steady_state: SteadyState,
        *,
        modes: tuple[int, int, int] | Mapping[str, tuple[int, int, int]] = (20, 60, 40),
        perturbations: int = 4,
        perturbation_size: float = 0.02,
        seed: int = 0,
        tol: float = 1e-9,
    ) -> SteadyStateBasis:
        """A reduced basis of the steady state across parameters, for
        `steady_state(..., basis=...)` and `sequence_space_function(...,
        basis=...)` (see `pymamo.steady_state`).

        Solves the steady state in full at each training draw (starting from
        `steady_state`), and each agent block also at its aggregate inputs
        perturbed `perturbations` times by up to `perturbation_size` (relative),
        so that the basis covers the Gauss-Newton iterates. From these
        solutions: per block, the principal directions of its policy, of its
        distribution and of the adjoints of its aggregates, and a linear
        regression of the solution on the parameters that vary across the
        draws, the online starting point. The grids' sizes must not change
        with the parameters.

        Args:
            params_draws: Training parameters, e.g. quasi-random draws from the
                region the estimation will explore.
            steady_state: A steady state of the model, the starting point of
                each full solve.
            modes: Principal directions of the policy, the distribution and the
                adjoints; per block, or for every block. The distribution
                needs more than the adjoints.
            perturbations: Off-equilibrium solves per draw and block.
            perturbation_size: Their largest relative change of an input.
            seed: Of the perturbations.
            tol: As in `steady_state`, for the full solves.

        """
        return steady_state_basis(
            self,
            params_draws,
            steady_state,
            modes=modes,
            perturbations=perturbations,
            perturbation_size=perturbation_size,
            seed=seed,
            tol=tol,
        )

    def _steady_state_from(self, out: Mapping[str, Any], grids: Mapping) -> SteadyState:
        values = out["values"]
        agents = {
            b: AgentSteadyState(
                backward=out["V"][b],
                distribution=out["D"][b],
                choices=out["choices"][b],
                choice_probabilities=out["probabilities"][b],
                grid=grids[b],
            )
            for b in self.agents
        }
        return SteadyState(
            values=values,
            agents=agents,
            x=self._steady_state_vector(out),
            n_iter=out["n_iter"],
        )

    def residual_function(
        self, params: Params, steady_state: SteadyState
    ) -> Callable[[Array, Array, Array, Array], Array]:
        """F(x_lag, x, x_lead, eps), zero in equilibrium, on the steady-state grids.

        Every entry of x_t is dated when it is determined (end-of-period timing),
        so that each row dated t uses only period-t information and expectations
        of x_{t+1}: exogenous states, unknowns and lead variables hold their
        period-t value; endogenous states and distributions hold their value at
        the beginning of t+1, which is determined at t.

        The result is a `jax.tree_util.Partial` that binds the parameters and
        grids as arrays: functions compiled with it as an argument are compiled
        once per model and reused for other parameters.

        """
        model_params, block_params = self._structure.params.resolve(params)
        grids = {b: a.grid for b, a in steady_state.agents.items()}
        return jax.tree_util.Partial(self._residuals, model_params, block_params, grids)

    def reduce(
        self, params: Params, steady_state: SteadyState, method: ReductionMethod
    ) -> ReducedBasis:
        """Reduced coordinates for the agent blocks, for `linearize`.

        Checks first that the residuals have the block structure reduction
        methods rely on (`pymamo.reduction.check_block_structure`).

        """
        residuals = self.residual_function(params, steady_state)
        layout = self._layout(steady_state)
        check_block_structure(residuals, steady_state.x, len(self.shocks), layout)
        problem = ReductionProblem(
            residuals=residuals,
            steady_state=steady_state.x,
            n_shocks=len(self.shocks),
            layout=layout,
            agents=steady_state.agents,
        )
        return ReducedBasis(layout=layout, blocks=method(problem))

    def linearize(
        self,
        params: Params,
        steady_state: SteadyState,
        *,
        basis: ReducedBasis | None = None,
        chunk_size: int = 256,
    ) -> LinearSystem:
        """First-order approximation around the steady state.

        Variable names follow the storage timing of `residual_function`:
        endogenous states and distributions appear as `next_<name>`; agent
        entries are prefixed with the block name.

        Args:
            params: Parameters; see `get_params_template`.
            steady_state: The result of `steady_state`.
            basis: Reduced coordinates for the agent blocks (see `reduce`). The
                residuals are reduced before they are differentiated, so the
                full Jacobians are never formed. Agent variables are then named
                `<block>.<backward>_mode[k]` and
                `<block>.next_distribution_mode[k]`; `basis.expand` maps
                results back to the grid.
            chunk_size: Number of Jacobian columns computed at once (see
                `pymamo.linearize`); lower it if fine grids run out of memory.

        """
        residuals = self.residual_function(params, steady_state)
        layout = self._layout(steady_state)
        if basis is None:
            return linearize(
                residuals,
                steady_state.x,
                var_names=layout.var_names,
                shock_names=self.shocks,
                chunk_size=chunk_size,
            )
        if basis.layout != layout:
            raise ValueError(
                "The basis was built for different variables than this model and "
                f"steady state have: {basis.layout} instead of {layout}."
            )
        reduced, reduced_steady_state = basis.residual_function(
            residuals, steady_state.x
        )
        return linearize(
            reduced,
            reduced_steady_state,
            var_names=basis.var_names,
            shock_names=self.shocks,
            chunk_size=chunk_size,
        )

    def sequence_space(
        self, params: Params, steady_state: SteadyState, *, periods: int = 300
    ) -> SequenceSpaceSystem:
        """First-order approximation in the sequence space, for
        `pymamo.solve_sequence_space`.

        The agent blocks are eliminated by their responses to the paths of the
        aggregate variables over `periods` periods (see
        `pymamo.sequence_space`), which leaves the aggregate rows, stacked over
        the periods. The full `LinearSystem` is never formed. Variables are the
        aggregate variables of `linearize`.

        Checks first that the residuals have the block structure this relies
        on (`pymamo.reduction.check_block_structure`).

        """
        residuals = self.residual_function(params, steady_state)
        layout = self._layout(steady_state)
        check_block_structure(residuals, steady_state.x, len(self.shocks), layout)
        return sequence_space_system(
            residuals,
            steady_state.x,
            layout=layout,
            shock_names=self.shocks,
            periods=periods,
        )

    def sequence_space_function(
        self,
        params: Params,
        steady_state: SteadyState,
        *,
        periods: int = 300,
        tol: float = 1e-9,
        vfi_tol: float = 1e-12,
        distribution_tol: float = 1e-14,
        max_iter: int = 50,
        basis: SteadyStateBasis | None = None,
        steps: int = 8,
        polish: int = 0,
    ) -> Callable[[Params], tuple[SequenceSpaceSolution, dict[str, Array]]]:
        """A pure function from the parameters to the solution in the sequence
        space, for estimation: it can be compiled, batched over parameter
        draws with `vmap` and differentiated.

        For each parameter draw it solves the steady state (starting from
        `steady_state`), computes the sequence-space Jacobian and solves the
        stacked system, as `steady_state`, `sequence_space` and
        `solve_sequence_space` do. What does not change with the parameters
        is checked here once, at `params` and `steady_state`: the block
        structure, which rows see the distributions, which rows the
        innovations enter. The grids' sizes must not change with the
        parameters.

        Failures do not raise; the function returns `(solution, info)`, where
        `info` holds:

        - `steady_state`: the aggregate variables at the steady state, shape
          (n,), in the order of `solution.var_names`;
        - `steady_state_residual`: the largest absolute aggregate residual;
        - `converged`: whether the steady state was found within the
          tolerances;
        - `determinate`: whether the winding number is zero.

        Args:
            params: Parameters at which the structure is checked.
            steady_state: The steady state under `params`; also the starting
                point of every steady-state solve.
            periods: T.
            tol, vfi_tol, distribution_tol, max_iter: As in `steady_state`.
            basis, steps, polish: Solve each steady state from this reduced
                basis (`steady_state_basis`) instead of in full, as in
                `steady_state`.

        """
        residuals = self.residual_function(params, steady_state)
        layout = self._layout(steady_state)
        check_block_structure(residuals, steady_state.x, len(self.shocks), layout)
        rows, exogenous_rows = sequence_space_structure(
            residuals, steady_state.x, layout=layout, shock_names=self.shocks
        )
        start = jnp.asarray([steady_state.values[n] for n in self._searched])
        initial = {
            b: {"V": a.backward, "D": a.distribution}
            for b, a in steady_state.agents.items()
        }

        def solve(params: Params) -> tuple[SequenceSpaceSolution, dict[str, Array]]:
            model_params, block_params = self._structure.params.resolve(params)
            grids = self._build_grids(block_params)
            if basis is None:
                out = self._steady_state_solver(
                    start,
                    model_params,
                    block_params,
                    grids,
                    initial,
                    tol=tol,
                    vfi_tol=vfi_tol,
                    distribution_tol=distribution_tol,
                    max_iter=max_iter,
                )
            else:
                out = self._reduced_solver(
                    basis, model_params, block_params, grids, steps=steps, polish=polish
                )
            x = self._steady_state_vector(out)
            system = build_sequence_space_system(
                jax.tree_util.Partial(
                    self._residuals, model_params, block_params, grids
                ),
                x,
                rows=rows,
                exogenous_rows=exogenous_rows,
                layout=layout,
                shock_names=self.shocks,
                periods=periods,
            )
            solution = solve_sequence_space(system, raise_on_failure=False)
            residual = jnp.abs(out["residuals"]).max(initial=0.0)
            converged = residual <= tol
            for block in self.agents:
                converged &= (
                    out["vfi_converged"][block]
                    & out["distribution_converged"][block]
                    & jnp.all(jnp.isfinite(out["V"][block]))
                )
            return solution, {
                "steady_state": layout.split(x)[0],
                "steady_state_residual": residual,
                "converged": converged,
                "determinate": solution.determinate,
            }

        return solve

    def expand_sequence(
        self, params: Params, steady_state: SteadyState, path: Array
    ) -> dict[str, Array]:
        """The agents' variables along a path of the aggregate variables in the
        sequence space, e.g. `SequenceSpaceSolution.impulse_response`.

        The aggregates are at the steady state before period 0 and from period
        T on, and the distribution starts at the steady state.

        Args:
            params: Parameters; see `get_params_template`.
            steady_state: The result of `steady_state`.
            path: Deviations of the aggregate variables from the steady state,
                shape (T, n), in the order of `SequenceSpaceSystem.var_names`.

        Returns:
            As `ReducedBasis.expand`: the aggregate variables, each of shape
            (T,), and per block `<block>.<backward>` and
            `<block>.next_distribution` of shape (T, n_a, n_z); the
            distribution includes its last cell, so each deviation sums to
            zero.

        """
        residuals = self.residual_function(params, steady_state)
        layout = self._layout(steady_state)
        return expand_paths(residuals, steady_state.x, len(self.shocks), layout, path)

    def exogenous_impulses(self, params: Params, periods: int) -> Array:
        """The deviation of each exogenous state after a unit innovation at
        period 0, from the laws of motion linearized at their means, for
        `SequenceSpaceSolution.impulse_responses`. Jittable in `params`.

        Returns:
            Shape (periods, n_exo, n_eps), in the order of `shocks`; each
            innovation moves only its own state.

        """
        model_params, _ = self._structure.params.resolve(params)
        columns = []
        for name in self.shocks:
            law = self.laws_of_motion[name]
            p = law.resolve(model_params.get(name, {}))
            mean = law.mean(p["rho"], p["mu"])
            law_of_motion = functools.partial(law.law_of_motion, **p)
            persistence = jax.grad(law_of_motion, argnums=0)(mean, 0.0)
            impact = jax.grad(law_of_motion, argnums=1)(mean, 0.0)
            columns.append(impact * persistence ** jnp.arange(periods))
        path = jnp.stack(columns, axis=-1)  # (periods, n_exo)
        return path[:, :, None] * jnp.eye(len(self.shocks))

    def perfect_foresight(
        self,
        params: Params,
        steady_state: SteadyState,
        *,
        innovations: Array | None = None,
        initial: SteadyState | None = None,
        system: SequenceSpaceSystem | None = None,
        periods: int = 300,
        tol: float = 1e-10,
        max_iter: int = 50,
        agents: bool = False,
        raise_on_failure: bool = True,
    ) -> PerfectForesightPath:
        """The nonlinear path of the economy when every innovation is known at
        period 0 (see `pymamo.perfect_foresight`).

        The path starts from `initial` and is at `steady_state` from period T
        on. With innovations, it is the nonlinear response to temporary
        shocks; with `initial` the steady state of other parameters, the
        transition to `steady_state` after a permanent change to `params`.

        Args:
            params: Parameters in effect from period 0 on.
            steady_state: The steady state under `params`, where the path ends.
            innovations: Shape (S, n_eps) with S <= T: the innovations of
                periods 0 .. S-1. Default: none.
            initial: Where period 0 starts: the stored aggregates and
                distributions at the end of period -1 are this steady state's.
                It must have the same grids. Default: `steady_state`.
            system: The sequence-space Jacobian used for the quasi-Newton
                steps; its T is the path's. Default:
                `sequence_space(params, steady_state, periods=periods)`.
            periods: T, if `system` is not given.
            tol: Largest absolute aggregate row along the path.
            max_iter: Maximum quasi-Newton steps.
            agents: Also return the agents' variables along the path.
            raise_on_failure: Raise `SolverError` if the path does not
                converge; otherwise check `converged`.

        """
        if system is None:
            system = self.sequence_space(params, steady_state, periods=periods)
        initial = steady_state if initial is None else initial
        layout = self._layout(steady_state)
        if self._layout(initial) != layout:
            raise ValueError(
                "initial must have the same variables and grids as steady_state."
            )
        n_shocks = len(self.shocks)
        if innovations is None:
            innovations = jnp.zeros((0, n_shocks))
        innovations = jnp.asarray(innovations, dtype=float)
        if innovations.ndim != 2 or innovations.shape[1] != n_shocks:  # noqa: PLR2004
            raise ValueError(
                f"innovations must have shape (S, {n_shocks}), got {innovations.shape}."
            )
        if innovations.shape[0] > system.periods:
            raise ValueError(
                f"The path has {system.periods} periods; got innovations for "
                f"{innovations.shape[0]}."
            )
        innovations = (
            jnp.zeros((system.periods, n_shocks))
            .at[: innovations.shape[0]]
            .set(innovations)
        )
        path = perfect_foresight_path(
            self.residual_function(params, steady_state),
            layout=layout,
            initial=initial.x,
            terminal=steady_state.x,
            system=system,
            innovations=innovations,
            tol=tol,
            max_iter=max_iter,
            agents=agents,
        )
        if raise_on_failure and not bool(path.converged):
            raise SolverError(
                f"The perfect-foresight path did not converge in {int(path.n_iter)} "
                f"steps: the largest aggregate row is {float(path.residual):.1e}, "
                f"above tol={tol:g}."
            )
        return path

    # ----------------------------------------------------------------------------
    # Internals
    # ----------------------------------------------------------------------------

    @property
    def _searched(self) -> tuple[str, ...]:
        """Variables the steady-state root-finder solves for."""
        return (*self._structure.endogenous_states, *self._structure.unknowns)

    def _layout(self, steady_state: SteadyState) -> Layout:
        structure = self._structure
        return Layout(
            aggregates=(
                *structure.exogenous_states,
                *(f"next_{k}" for k in structure.endogenous_states),
                *structure.unknowns,
                *structure.leads,
            ),
            blocks={
                block: BlockLayout(
                    backward_name=structure.kernels[block].backward_name,
                    shape=tuple(agents.grid.shape),
                    backward_shape=_backward_shape(
                        structure.kernels[block], agents.grid
                    ),
                )
                for block, agents in steady_state.agents.items()
            },
        )

    def _steady_state_vector(self, out: Mapping[str, Any]) -> Array:
        """The full variable vector x from the output of the steady-state
        solver."""
        values = out["values"]
        return jnp.concatenate(
            [
                jnp.asarray([values[n] for n in self._structure.stored]).reshape(-1),
                *(
                    jnp.concatenate([out["V"][b].ravel(), out["D"][b].ravel()[:-1]])
                    for b in self.agents
                ),
            ]
        )

    def _make_residuals(self) -> Callable[..., Array]:
        """The residuals as a function of the parameters, grids and variables;
        `residual_function` binds the first three. Created once per model, so
        that compiled functions taking it as an argument are reused."""
        structure = self._structure
        graph = period_graph(self, structure, _period_node)

        def residuals(
            model_params: Mapping,
            block_params: Mapping,
            grids: Mapping,
            x_lag: Array,
            x: Array,
            x_lead: Array,
            eps: Array,
        ) -> Array:
            unpack = self._unpacker(grids)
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
                agent_rows.append((V[block] - period.backward).ravel())
                forward = kernel.forward(grids[block], period, D_now[block])
                agent_rows.append((D_next[block] - forward).ravel()[:-1])
            return jnp.concatenate(
                [
                    jnp.asarray(laws + conditions + lead_definitions).reshape(-1),
                    *agent_rows,
                ]
            )

        return residuals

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
            for block in self.agents:  # dicts passed through jit come back sorted
                grid = grids[block]
                backward_shape = self._structure.kernels[block].backward_shape(grid)
                n_v, n_d = math.prod(backward_shape), math.prod(grid.shape)
                V[block] = x[offset : offset + n_v].reshape(backward_shape)
                D_reduced = x[offset + n_v : offset + n_v + n_d - 1]
                D[block] = jnp.append(D_reduced, 1.0 - D_reduced.sum()).reshape(
                    grid.shape
                )
                offset += n_v + n_d - 1
            return stored, V, D

        return unpack

    def _evaluate_period(
        self,
        graph: Callable[..., dict],
        given: Mapping[str, Array],
        model_params: Mapping,
        agent_inputs: Mapping,
    ) -> tuple[dict, dict[str, AgentOutcome]]:
        available = {**model_params, **given, AGENT_INPUTS: agent_inputs}
        out = _call(graph, available)
        outcomes = {b: out.pop(b) for b in self.agents}
        return dict(given) | out, outcomes


# ----------------------------------------------------------------------------------
# Agent blocks as graph nodes
# ----------------------------------------------------------------------------------


def _period_node(block: str, kernel: AgentKernel) -> Callable[..., AgentOutcome]:
    """One period of the block, given next period's value function and the
    distribution at the beginning of the period."""

    def node(**kwargs: Any) -> AgentOutcome:  # noqa: ANN401
        inputs = kwargs.pop(AGENT_INPUTS)[block]
        external = {**inputs["params"], **kwargs}
        period = kernel.period(inputs["grid"], external, inputs["V_next"])
        return AgentOutcome(period, kernel.aggregates(period, inputs["D"], external))

    return node


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------


def _backward_shape(kernel: AgentKernel, grid: AgentGrid) -> tuple[int, ...] | None:
    """The block's backward shape for its `BlockLayout`: None if it is the
    grid's."""
    shape = tuple(kernel.backward_shape(grid))
    return None if shape == tuple(grid.shape) else shape
