import jax.numpy as jnp
import numpy as np
import pytest
from krusell_smith_model import (
    aggregate_savings,
    build_model,
    default_params,
    interest_rate,
)
from numpy.testing import assert_allclose

import pymamo as pm


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def params():
    return default_params()


@pytest.fixture(scope="module")
def steady_state(model, params):
    return model.steady_state(params, initial_guess={"K": 5.0})


@pytest.fixture(scope="module")
def system(model, params, steady_state):
    return model.linearize(params, steady_state)


@pytest.fixture(scope="module")
def solution(system):
    return pm.solve(system)


# ======================================================================================
# Model definition
# ======================================================================================


def test_params_template(model):
    assert model.get_params_template() == {
        "alpha": None,
        "delta": None,
        "discount_factor": None,
        "income": {"rho": None, "sigma": None, "mu": None},
        "labor": None,
        "rho_Z": None,
        "risk_aversion": None,
        "sigma_Z": None,
        "taste_shocks": {"scale": None},
    }


def test_missing_params_are_reported(model, params):
    incomplete = {k: v for k, v in params.items() if k != "alpha"}
    with pytest.raises(ValueError, match="Missing parameters: \\['alpha'\\]"):
        model.steady_state(incomplete)


def _model_with(**changes):
    model = build_model()
    kwargs = {
        "households": model.households,
        "states": model.states,
        "functions": dict(model.functions),
        "state_transitions": dict(model.state_transitions),
        "equilibrium_conditions": dict(model.equilibrium_conditions),
        "shocks": model.shocks,
    } | changes
    return pm.Model(**kwargs)


def test_lead_of_household_aggregate_is_rejected():
    def bad_condition(next_A, K):
        return next_A - K

    with pytest.raises(ValueError, match="household aggregates have no lead"):
        _model_with(equilibrium_conditions={"capital_market": bad_condition})


def test_exogenous_transition_may_not_use_endogenous_states():
    def bad_next_Z(Z, K, eps_Z, rho_Z):
        return rho_Z * Z + 0.01 * K + eps_Z

    with pytest.raises(ValueError, match="may only depend on exogenous states"):
        _model_with(state_transitions={"Z": bad_next_Z})


def test_number_of_conditions_must_match_pinned_states():
    with pytest.raises(ValueError, match="need as many equilibrium conditions"):
        _model_with(equilibrium_conditions={})


def test_households_may_not_use_same_period_aggregates():
    def bad_interest_rate(K, Z, A, alpha, delta, labor):
        return interest_rate(K, Z, alpha, delta, labor) + 0 * A

    model = build_model()
    households = pm.Households(
        states=dict(model.households.states),
        actions=dict(model.households.actions),
        functions=dict(model.households.functions) | {"r_private": bad_interest_rate},
        state_transitions=dict(model.households.state_transitions),
        constraints=dict(model.households.constraints),
        aggregates={"A": aggregate_savings},
        taste_shocks=model.households.taste_shocks,
    )
    with pytest.raises(ValueError, match="aggregate 'A' of the same period"):
        _model_with(households=households)


# ======================================================================================
# Steady state
# ======================================================================================


def test_steady_state_is_an_incomplete_markets_equilibrium(steady_state, params):
    values = {k: float(v) for k, v in steady_state.values.items()}
    beta = params["discount_factor"]

    assert values["A"] == pytest.approx(values["K"], abs=1e-8)
    # Precautionary savings push r below the complete-markets rate 1/beta - 1.
    assert 0 < values["r"] < 1 / beta - 1
    assert values["Z"] == pytest.approx(0.0, abs=1e-12)

    D = np.asarray(steady_state.distribution)
    assert D.min() >= 0
    assert D.sum() == pytest.approx(1.0, abs=1e-12)
    assert D[0].sum() > 0.01  # some households are at the borrowing limit
    assert D[-1].sum() < 1e-4  # the grid is wide enough


def test_steady_state_solves_the_dynamic_equations(model, params, steady_state):
    F = model.residual_function(params, steady_state)
    x = steady_state.x
    residual = F(x, x, x, jnp.zeros(1))
    assert float(jnp.max(jnp.abs(residual))) < 1e-8


# ======================================================================================
# Linearization and solution
# ======================================================================================


def test_linear_system_has_unique_stable_solution(system, solution):
    n_a, n_z = 40, 3
    assert system.n == 2 + n_a * n_z + (n_a * n_z - 1)
    assert system.var_names[:2] == ("next_K", "Z")
    assert bool(solution.solved)
    assert solution.method == pm.SolverMethod.NEWTON


def test_newton_matches_qz(system, solution):
    qz = pm.solve_qz(system)
    assert_allclose(solution.P, qz.P, atol=1e-8)
    assert_allclose(solution.Q, qz.Q, atol=1e-8)


def test_impulse_response_to_tfp_shock(system, solution):
    irf = np.asarray(solution.impulse_response("eps_Z", periods=200))
    next_K = irf[:, system.var_names.index("next_K")]
    Z = irf[:, system.var_names.index("Z")]

    assert Z[0] == pytest.approx(0.01)  # sigma_Z
    assert_allclose(Z[1:5] / Z[:4], 0.8)  # rho_Z
    # Higher TFP raises income and savings: capital builds up, then returns.
    assert next_K[0] > 0
    peak = int(np.argmax(next_K))
    assert 0 < peak < 100
    assert abs(next_K[-1]) < 0.05 * next_K[peak]


def test_linearization_error_is_second_order(model, params, steady_state, solution):
    """Along the linear solution, the nonlinear residuals must shrink with the square
    of the shock size; an error in the Jacobians or the timing would leave a
    first-order residual."""
    F = model.residual_function(params, steady_state)
    x_ss = steady_state.x

    def residual_norm(size):
        x0 = solution.Q[:, 0] * size
        x1 = solution.P @ x0
        eps = jnp.array([size])
        return float(jnp.linalg.norm(F(x_ss, x_ss + x0, x_ss + x1, eps)))

    # At this size the second-order term dominates round-off, while a P that is
    # off by only 0.01% already drives the ratio to about 2.
    ratio = residual_norm(1e-2) / residual_norm(5e-3)
    assert ratio == pytest.approx(4.0, rel=0.02)
