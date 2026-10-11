"""Nonlinear perfect-foresight paths."""

import copy

import jax.numpy as jnp
import numpy as np
import pytest
from krusell_smith_model import build_egm_model, ssj_params

import pymamo as pm

N_ASSETS, N_INCOME = 50, 3


@pytest.fixture(scope="module")
def coarse():
    economy = build_egm_model(n_assets=N_ASSETS, n_income=N_INCOME)
    calibration = ssj_params(n_income=N_INCOME)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    system = economy.sequence_space(calibration, steady_state, periods=300)
    return economy, calibration, steady_state, system


def tfp_path(coarse, size):
    economy, calibration, steady_state, system = coarse
    return economy.perfect_foresight(
        calibration,
        steady_state,
        innovations=jnp.array([[size]]),
        system=system,
        tol=1e-12,
    )


def test_small_shocks_match_linear_response(coarse):
    *_, system = coarse
    linear = np.asarray(pm.solve_sequence_space(system).impulse_response("Z"))
    size = 1e-2
    up, down = tfp_path(coarse, size), tfp_path(coarse, -size)
    derivative = (up.deviations - down.deviations) / (2 * size)

    # The central difference is exact to second order.
    np.testing.assert_allclose(
        derivative, linear, rtol=0, atol=1e-8 * np.abs(linear).max()
    )


def test_large_shocks_are_asymmetric(coarse):
    size = 1.0  # TFP 1% above its mean
    base, up, down = (tfp_path(coarse, s) for s in (0.0, size, -size))
    response = np.abs(up.deviations - base.deviations).max()
    asymmetry = (up.deviations + down.deviations) / 2 - base.deviations

    assert int(up.n_iter) <= 10
    assert float(up.residual) <= 1e-12
    assert np.abs(asymmetry).max() > 1e-3 * response
    # Without innovations the economy stays at the steady state.
    np.testing.assert_allclose(base.deviations, 0.0, atol=1e-10)


def test_transition_between_steady_states(coarse):
    economy, calibration, steady_state, _ = coarse
    impatient = copy.deepcopy(calibration)
    impatient["households"]["discount_factor"] *= 0.999
    new = economy.steady_state(impatient, initial_guess={"K": 3.0})
    change = abs(float(new.values["K"]) - float(steady_state.values["K"]))

    paths = {
        periods: economy.perfect_foresight(
            impatient,
            new,
            initial=steady_state,
            periods=periods,
            tol=1e-12,
            agents=periods == 300,
        )
        for periods in (300, 500)
    }
    path = paths[300]
    k = path.var_names.index("next_K")

    # The path ends at the new steady state and does not depend on T.
    assert abs(float(path.deviations[-1, k])) < 1e-6 * change
    np.testing.assert_allclose(
        paths[500].values[:100], path.values[:100], rtol=0, atol=1e-9 * change
    )
    distribution = path.agents["households.next_distribution"]
    np.testing.assert_allclose(distribution.sum(axis=(1, 2)), 1.0, atol=1e-13)
    assert float(distribution.min()) >= -1e-15
