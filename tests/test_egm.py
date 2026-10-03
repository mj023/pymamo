import jax
import jax.numpy as jnp
import numpy as np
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


# ======================================================================================
# Linearization (a coarse grid keeps the dense Jacobian and QZ cheap)
# ======================================================================================


@pytest.fixture(scope="module")
def coarse():
    economy = build_egm_model(n_assets=50, n_income=3)
    calibration = ssj_params(n_income=3)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    system = economy.linearize(calibration, steady_state)
    return economy, calibration, steady_state, system, pm.solve(system)


def test_linear_system_has_unique_stable_solution(coarse):
    _, _, _, system, solution = coarse
    n_a, n_z = 50, 3
    assert system.n == 2 + n_a * n_z + (n_a * n_z - 1)
    assert system.var_names[:3] == ("Z", "next_K", "households.Va[0,0]")
    assert bool(solution.solved)
    assert solution.method == pm.SolverMethod.NEWTON


def test_newton_matches_qz(coarse):
    _, _, _, system, solution = coarse
    qz = pm.solve_qz(system)
    np.testing.assert_allclose(solution.P, qz.P, atol=1e-8)
    np.testing.assert_allclose(solution.Q, qz.Q, atol=1e-8)


def test_impulse_response_to_tfp_shock(coarse):
    _, _, _, system, solution = coarse
    irf = np.asarray(solution.impulse_response("Z", periods=300))
    next_K = irf[:, system.var_names.index("next_K")]
    assert next_K[0] > 0
    peak = int(np.argmax(next_K))
    assert 0 < peak < 150
    assert abs(next_K[-1]) < 0.05 * next_K[peak]


def test_jacobians_match_finite_differences(coarse):
    """EGM is only piecewise smooth (the borrowing limit, interpolation
    intervals), so check the Jacobians directly, in random directions."""
    economy, calibration, steady_state, system, _ = coarse
    F = economy.residual_function(calibration, steady_state)
    x_ss, eps = steady_state.x, jnp.zeros(1)
    rng = np.random.default_rng(0)
    for position, jacobian in enumerate((system.C, system.B, system.A)):
        v = jnp.asarray(rng.standard_normal(system.n))
        h = 1e-6

        def shifted(step, position=position, v=v):
            args = [x_ss + step * v if k == position else x_ss for k in range(3)]
            return F(*args, eps)

        finite_difference = (shifted(h) - shifted(-h)) / (2 * h)
        np.testing.assert_allclose(
            jacobian @ v,
            finite_difference,
            atol=1e-8 * float(jnp.abs(jacobian @ v).max()),
        )


def test_linearization_error_is_second_order(coarse):
    """Along the linear solution the nonlinear residuals must shrink with the
    square of the shock size; wrong Jacobians or timing leave a first-order
    residual. On finer grids, states crossing a kink of EGM's piecewise-smooth
    residuals can distort this ratio."""
    economy, calibration, steady_state, _, solution = coarse
    F = economy.residual_function(calibration, steady_state)
    x_ss = steady_state.x

    def residual_norm(size):
        x0 = solution.Q[:, 0] * size
        x1 = solution.P @ x0
        eps = jnp.array([size])
        return float(jnp.linalg.norm(F(x_ss, x_ss + x0, x_ss + x1, eps)))

    ratio = residual_norm(1e-2) / residual_norm(5e-3)
    assert ratio == pytest.approx(4.0, rel=0.02)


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
    # Scatter-adds on the GPU are not deterministic: the two differ by ~1e-8.
    assert reverse == pytest.approx(forward, rel=1e-7)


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
