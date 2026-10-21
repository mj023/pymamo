"""The steady state by Newton's method on the aggregates, with every agent
block solved in full at each trial point (`Model.steady_state`)."""

import functools
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo._agents import AgentGrid, AgentKernel
from pymamo._structure import AGENT_INPUTS, _call, _prefixed, period_graph
from pymamo.steady_state._types import AgentOutcome, SteadyStateError

if TYPE_CHECKING:
    from pymamo.model import Model


def solve_steady_state(
    model: "Model",  # noqa: UP037 (jax.jit evaluates the annotations)
    x0: Array,
    model_params: Mapping,
    block_params: Mapping,
    grids: Mapping[str, AgentGrid],
    initial: Mapping[str, Mapping[str, Array]],
    *,
    tol: Array,
    vfi_tol: Array,
    distribution_tol: Array,
    max_iter: Array,
) -> dict[str, Any]:
    """Newton's method on the aggregate residuals, inside one jit.

    Each trial point computes the residuals and their Jacobian together
    (forward-mode differentiation through the agents' solutions), so an
    accepted step needs no further evaluation. The same pass gives the
    derivatives of the agents' backward variables and distributions with
    respect to the unknowns; each trial point starts its agents' solves from
    their first-order prediction, so that the starting error is quadratic in
    the step rather than linear.
    """

    def evaluate(x: Array, warm: Mapping) -> tuple[Array, dict]:
        def residuals(x: Array) -> tuple[tuple[Array, dict], dict]:
            out = steady_state_evaluation(
                model,
                x,
                model_params,
                block_params,
                grids,
                warm,
                vfi_tol=vfi_tol,
                distribution_tol=distribution_tol,
            )
            return (out["residuals"], {"V": out["V"], "D": out["D"]}), out

        if x.shape[0] == 0:
            return jnp.zeros((0, 0)), residuals(x)[1]
        (J, sensitivities), out = jax.jacfwd(residuals, has_aux=True)(x)
        return J, out | {"sensitivities": sensitivities}

    def warm_start(out: Mapping, dx: Array) -> dict:
        """First-order prediction of the agents' solutions after a step dx."""
        sensitivities = out["sensitivities"]
        return {
            b: {name: out[name][b] + sensitivities[name][b] @ dx for name in ("V", "D")}
            for b in model.agents
        }

    if x0.shape[0] == 0:
        return evaluate(x0, initial)[1] | {"n_iter": jnp.asarray(0)}
    out, n_iter = newton(
        evaluate, x0, initial, warm_start=warm_start, tol=tol, max_iter=max_iter
    )
    return out | {"n_iter": n_iter}


def steady_state_evaluation(
    model: Model,
    searched_values: Array,
    model_params: Mapping,
    block_params: Mapping,
    grids: Mapping[str, AgentGrid],
    initial: Mapping[str, Mapping[str, Array]],
    *,
    vfi_tol: float,
    distribution_tol: float,
) -> dict[str, Any]:
    agent_inputs = {
        b: {
            "V_init": initial[b]["V"],
            "D_init": initial[b]["D"],
            "params": block_params[b],
            "grid": grids[b],
        }
        for b in model.agents
    }
    node = functools.partial(
        steady_state_node, vfi_tol=vfi_tol, distribution_tol=distribution_tol
    )
    ns, outcomes, residuals = evaluate_period(
        model, searched_values, model_params, agent_inputs, node
    )
    return {
        "residuals": residuals,
        "values": ns,
        "V": {b: o.backward for b, o in outcomes.items()},
        "choices": {b: o.period.choices for b, o in outcomes.items()},
        "D": {b: o.distribution for b, o in outcomes.items()},
        "probabilities": {b: o.period.probabilities for b, o in outcomes.items()},
        "vfi_converged": {b: o.vfi_converged for b, o in outcomes.items()},
        "distribution_converged": {
            b: o.distribution_converged for b, o in outcomes.items()
        },
    }


def evaluate_period(
    model: Model,
    searched_values: Array,
    model_params: Mapping,
    agent_inputs: Mapping,
    agent_node: Callable,
) -> tuple[dict, dict[str, AgentOutcome], Array]:
    """One steady-state period at the searched values (the endogenous states
    and unknowns), with the exogenous states at their means and each agent
    block evaluated by `agent_node(block, kernel)`: the variables, the blocks'
    outcomes and the aggregate residuals (laws of motion of the endogenous
    states, then the equilibrium conditions)."""
    structure = model._structure
    given = dict(zip(model._searched, searched_values, strict=True))
    for name in structure.exogenous_states:
        process = model.laws_of_motion[name]
        resolved = process.resolve(model_params.get(name, {}))
        given[name] = process.mean(resolved["rho"], resolved["mu"])
    graph = period_graph(model, structure, agent_node)
    ns, outcomes = model._evaluate_period(graph, given, model_params, agent_inputs)
    residuals = [
        ns[name] - _call(model.laws_of_motion[name], ns | model_params)
        for name in structure.endogenous_states
    ] + [
        _call(fn, ns | _prefixed(ns) | model_params)
        for fn in model.equilibrium_conditions.values()
    ]
    residuals = jnp.asarray(residuals, dtype=searched_values.dtype).reshape(-1)
    return ns, outcomes, residuals


def fail_if_not_steady_state(model: Model, out: Mapping, tol: float) -> None:
    problems = []
    for block in model.agents:
        if not bool(jnp.all(jnp.isfinite(out["V"][block]))):
            problems.append(
                f"the backward variable of {block!r} is not finite: some states "
                "have no feasible choice (check the constraints and the action "
                "grids)"
            )
        if not bool(out["vfi_converged"][block]):
            problems.append(f"the backward solve of {block!r} did not converge")
        if not bool(out["distribution_converged"][block]):
            problems.append(f"the distribution of {block!r} did not converge")
    residuals = np.asarray(out["residuals"])
    if not np.all(np.abs(residuals) <= tol):
        names = [*model._structure.endogenous_states, *model.equilibrium_conditions]
        detail = ", ".join(
            f"{n}={r:.2e}" for n, r in zip(names, residuals, strict=True)
        )
        problems.append(
            f"aggregate residuals exceed tol={tol:g} after {int(out['n_iter'])} "
            f"Newton steps: {detail}"
        )
    if problems:
        raise SteadyStateError(
            "Steady state not found: " + "; ".join(problems) + ". Try a "
            "different initial_guess."
        )


def steady_state_node(
    block: str, kernel: AgentKernel, *, vfi_tol: float, distribution_tol: float
) -> Callable[..., AgentOutcome]:
    """The block's stationary solution and distribution at constant prices."""

    def node(**kwargs: Any) -> AgentOutcome:  # noqa: ANN401
        inputs = kwargs.pop(AGENT_INPUTS)[block]
        external = {**inputs["params"], **kwargs}
        grid = inputs["grid"]
        V, vfi_converged = kernel.solve_backward(
            grid, external, inputs["V_init"], tol=vfi_tol
        )
        period = kernel.period(grid, external, V)
        D, distribution_converged = kernel.stationary_distribution(
            grid,
            period,
            inputs["D_init"],
            tol=distribution_tol,
            max_iter=1_000_000,
        )
        return AgentOutcome(
            period,
            kernel.aggregates(period, D, external),
            backward=V,
            distribution=D,
            vfi_converged=vfi_converged,
            distribution_converged=distribution_converged,
        )

    return node


def newton(
    evaluate: Callable[[Array, Any], tuple[Array, dict]],
    x0: Array,
    initial: Any,  # noqa: ANN401
    *,
    warm_start: Callable[[dict, Array], Any],
    tol: Array,
    max_iter: Array,
) -> tuple[dict, Array]:
    """Newton's method with a backtracking line search on the sum of squares.

    `evaluate(x, warm)` returns the Jacobian of the residuals and a dict holding
    them under "residuals"; `warm_start(out, dx)` gives `warm` for evaluating at
    a step dx from the point that produced `out`. Returns the last accepted
    evaluation and the number of steps.
    """

    def sum_of_squares(out: Mapping) -> Array:
        return jnp.sum(out["residuals"] ** 2)

    def not_done(state: tuple) -> Array:
        _, _, out, it = state
        error = jnp.max(jnp.abs(out["residuals"]))
        return (error > tol) & (it < max_iter) & ~jnp.isnan(error)

    def newton_step(state: tuple) -> tuple:
        x, J, out, it = state
        step = -jnp.linalg.solve(J, out["residuals"])
        current = sum_of_squares(out)

        def trial(scale: Array) -> tuple:
            dx = scale * step
            return scale, *evaluate(x + dx, warm_start(out, dx))

        def reject(search: tuple) -> Array:
            scale, _, out_new, k = search
            new = sum_of_squares(out_new)
            sufficient = new <= (1 - 1e-4 * scale) * current
            return ~(sufficient & jnp.isfinite(new)) & (k < 20)  # noqa: PLR2004

        def halve(search: tuple) -> tuple:
            scale, _, _, k = search
            return (*trial(scale / 2), k + 1)

        scale, J_new, out_new, _ = jax.lax.while_loop(
            reject, halve, (*trial(jnp.asarray(1.0)), jnp.asarray(0))
        )
        return x + scale * step, J_new, out_new, it + 1

    J0, out0 = evaluate(x0, initial)
    _, _, out, n_iter = jax.lax.while_loop(
        not_done, newton_step, (x0, J0, out0, jnp.asarray(0))
    )
    return out, n_iter
