import jax
import jax.numpy as jnp
import pytest
from krusell_smith_model import (
    SSJ_K,
    build_egm_households,
    build_egm_model,
    ssj_params,
)

import pymamo as pm
from pymamo._egm import EGMKernel


@pytest.fixture(scope="module")
def model():
    return build_egm_model()


@pytest.fixture(scope="module")
def params():
    return ssj_params()


def household_savings(kernel, params, r, w):
    """Aggregate savings of the stationary distribution at given prices."""
    grid = kernel.build_grid(params)
    external = {**params, "r": r, "w": w}
    Va, converged = kernel.solve_backward(
        grid, external, kernel.initial_backward(grid), tol=1e-12
    )
    period = kernel.period(grid, external, Va)
    D, _ = kernel.stationary_distribution(
        grid,
        period,
        jnp.full(grid.shape, 1 / (grid.shape[0] * grid.shape[1])),
        tol=1e-14,
        max_iter=1_000_000,
    )
    return kernel.aggregates(period, D, external)["A"], converged


# ======================================================================================
# Agreement with SSJ
# ======================================================================================


def test_savings_match_ssj_at_its_prices(model, params):
    """At SSJ's steady-state prices r = 0.01, w = 0.89 (Auclert et al. 2021, Table
    B.1), households save what SSJ's capital market clears at. SSJ iterates its
    marginal value to 1e-8, which bounds the agreement."""
    kernel = model._structure.kernels["households"]  # noqa: SLF001
    assert isinstance(kernel, EGMKernel)
    savings, converged = jax.jit(
        lambda: household_savings(kernel, params["households"], 0.01, 0.89)
    )()
    assert bool(converged)
    assert float(savings) == pytest.approx(SSJ_K, abs=1e-6)


def test_steady_state_matches_ssj(model, params):
    steady_state = model.steady_state(params, initial_guess={"K": 3.0})
    values = {k: float(v) for k, v in steady_state.values.items()}
    assert values["K"] == pytest.approx(SSJ_K, abs=1e-6)
    assert values["r"] == pytest.approx(0.01, abs=1e-8)
    households = steady_state.agents["households"]
    assert households.choice_probabilities is None
    assert households.choices["consumption"].shape == (500, 7)
    assert float(households.distribution.min()) >= 0


def test_linearization_is_not_supported_yet(model, params):
    steady_state = model.steady_state(params, initial_guess={"K": 3.0})
    with pytest.raises(NotImplementedError, match="EGM"):
        model.linearize(params, steady_state)


# ======================================================================================
# Derivatives and the inverse of marginal utility
# ======================================================================================


def test_implicit_derivatives_match_finite_difference(model, params):
    kernel = model._structure.kernels["households"]  # noqa: SLF001

    def savings(r):
        return household_savings(kernel, params["households"], r, 0.89)[0]

    h = 1e-6
    value = jax.jit(savings)
    finite_difference = float((value(0.01 + h) - value(0.01 - h)) / (2 * h))
    forward = float(jax.jit(jax.jacfwd(savings))(0.01))
    reverse = float(jax.jit(jax.grad(savings))(0.01))
    assert forward > 0
    assert forward == pytest.approx(finite_difference, rel=1e-4)
    assert reverse == pytest.approx(forward, rel=1e-8)


def test_closed_form_inverse_marginal_utility_gives_same_solution(params):
    """For log utility, (u')^{-1}(m) = 1 / m; the numerical inverse must agree."""
    households = build_egm_households(
        n_assets=100,
        functions={
            "inverse_marginal_utility": lambda marginal_utility: 1 / marginal_utility
        },
    )
    closed_form = EGMKernel(households)
    numerical = EGMKernel(build_egm_households(n_assets=100))
    a = household_savings(closed_form, params["households"], 0.01, 0.89)[0]
    b = household_savings(numerical, params["households"], 0.01, 0.89)[0]
    assert float(a) == pytest.approx(float(b), rel=1e-10)


# ======================================================================================
# Validation
# ======================================================================================


def _egm_households(**changes):
    households = build_egm_households(n_assets=20)
    kwargs = {
        "states": dict(households.states),
        "actions": dict(households.actions),
        "functions": dict(households.functions),
        "state_transitions": dict(households.state_transitions),
        "aggregates": dict(households.aggregates),
        "liquid": households.liquid,
        "solver": households.solver,
    } | changes
    return pm.Agents(**kwargs)


def test_egm_needs_a_liquid_margin():
    with pytest.raises(ValueError, match="EGM needs liquid"):
        _egm_households(liquid=None)


def test_egm_rejects_taste_shocks():
    with pytest.raises(ValueError, match="EGM does not support taste shocks"):
        _egm_households(taste_shocks=pm.ExtremeValueTasteShocks(scale=0.1))


def test_post_decision_state_must_be_resources_minus_action():
    def bad_savings(cash_on_hand, consumption):
        return 0.9 * cash_on_hand - consumption

    functions = dict(build_egm_households(n_assets=20).functions)
    with pytest.raises(ValueError, match="must equal cash_on_hand - consumption"):
        _egm_households(functions=functions | {"savings": bad_savings})


def test_transition_may_only_use_savings():
    with pytest.raises(ValueError, match="may depend on 'savings' only"):
        _egm_households(
            state_transitions={"assets": lambda savings, income: savings + income}
        )


def test_grid_search_needs_taste_shocks():
    households = build_egm_households(n_assets=20)
    with pytest.raises(ValueError, match="Grid search needs taste_shocks"):
        _egm_households(
            solver=pm.GridSearch(),
            actions={"consumption": households.solver.savings_grid},
        )
