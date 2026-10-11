"""Responses to other shock processes, autocovariances and the likelihood."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from krusell_smith_model import build_egm_model, ssj_params

import pymamo as pm
from pymamo.estimation import autocovariances, log_likelihood

N_ASSETS, N_INCOME = 50, 3
PERIODS = 300


@pytest.fixture(scope="module")
def coarse():
    economy = build_egm_model(n_assets=N_ASSETS, n_income=N_INCOME)
    calibration = ssj_params(n_income=N_INCOME)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    system = economy.sequence_space(calibration, steady_state, periods=PERIODS)
    return economy, calibration, steady_state, pm.solve_sequence_space(system)


def with_tfp_process(calibration, rho, sigma):
    out = copy.deepcopy(calibration)
    out["Z"] = {"rho": rho, "sigma": sigma, "mu": 0.0}
    return out


def test_exogenous_impulses_reproduce_responses(coarse):
    economy, calibration, _, solution = coarse
    impulses = economy.exogenous_impulses(calibration, PERIODS)
    expected = solution.responses[:, :, 0]

    np.testing.assert_allclose(
        solution.impulse_responses(impulses),
        expected,
        rtol=0,
        atol=1e-10 * np.abs(expected).max(),
    )


def test_other_shock_process_needs_no_new_solve(coarse):
    economy, _, steady_state, solution = coarse
    # TFP has mean zero, so its process does not change the steady state.
    other = with_tfp_process(coarse[1], rho=0.9, sigma=0.02)
    expected = pm.solve_sequence_space(
        economy.sequence_space(other, steady_state, periods=PERIODS)
    ).responses[:, :, 0]

    np.testing.assert_allclose(
        solution.impulse_responses(economy.exogenous_impulses(other, PERIODS)),
        expected,
        rtol=0,
        atol=1e-10 * np.abs(expected).max(),
    )


def test_autocovariances_match_state_space(coarse):
    economy, calibration, steady_state, solution = coarse
    full = pm.solve(economy.linearize(calibration, steady_state))
    P, Q = np.asarray(full.P), np.asarray(full.Q)
    # The stationary covariance of x_t = P x_{t-1} + Q eps_t, by doubling.
    covariance, power = Q @ Q.T, P
    for _ in range(40):
        covariance = covariance + power @ covariance @ power.T
        power = power @ power
    observed = [full.var_names.index(name) for name in ("Z", "next_K")]
    lags = 20
    expected = np.stack(
        [
            (np.linalg.matrix_power(P, k) @ covariance)[np.ix_(observed, observed)]
            for k in range(lags)
        ]
    )

    gamma = autocovariances(solution.responses[:, observed, 0], lags)
    np.testing.assert_allclose(
        gamma, expected, rtol=0, atol=1e-8 * np.abs(expected).max()
    )


def test_log_likelihood_matches_dense_normal(coarse):
    *_, solution = coarse
    periods, n_obs = 25, 2
    gamma = np.asarray(autocovariances(solution.responses[:, :, 0], periods))
    error = np.array([1e-3, 2e-3])
    data = np.random.default_rng(0).standard_normal((periods, n_obs)) * 0.01

    covariance = np.zeros((periods * n_obs, periods * n_obs))
    for t in range(periods):
        for s in range(periods):
            block = gamma[t - s] if t >= s else gamma[s - t].T
            covariance[t * n_obs : (t + 1) * n_obs, s * n_obs : (s + 1) * n_obs] = block
    covariance += np.diag(np.tile(error**2, periods))
    _, logdet = np.linalg.slogdet(covariance)
    y = data.ravel()
    expected = -0.5 * (
        y.size * np.log(2 * np.pi) + logdet + y @ np.linalg.solve(covariance, y)
    )

    actual = log_likelihood(jnp.asarray(data), jnp.asarray(gamma), error)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_likelihood_batches_over_shock_parameters(coarse):
    economy, calibration, _, solution = coarse
    data = jnp.asarray(np.random.default_rng(1).standard_normal((40, 2)) * 0.01)
    error = jnp.array([1e-3, 1e-3])

    @jax.jit
    def likelihood(rho, sigma):
        params = with_tfp_process(calibration, rho, sigma)
        responses = solution.impulse_responses(
            economy.exogenous_impulses(params, PERIODS)
        )
        return log_likelihood(data, autocovariances(responses, 40), error)

    rhos, sigmas = jnp.array([0.5, 0.8, 0.95]), jnp.array([0.005, 0.01, 0.02])
    batched = jax.vmap(likelihood)(rhos, sigmas)
    one_by_one = [likelihood(r, s) for r, s in zip(rhos, sigmas, strict=True)]
    np.testing.assert_allclose(batched, one_by_one, rtol=1e-9)
    assert np.all(np.isfinite(batched))


def with_discount_factor(calibration, beta):
    out = copy.deepcopy(calibration)
    out["households"]["discount_factor"] = beta
    return out


def test_sequence_space_function_matches_model_methods(coarse):
    economy, calibration, steady_state, solution = coarse
    function = economy.sequence_space_function(
        calibration, steady_state, periods=PERIODS
    )
    actual, info = function(calibration)
    expected = solution.responses

    assert bool(info["converged"])
    assert bool(info["determinate"])
    np.testing.assert_allclose(
        info["steady_state"], steady_state.x[: len(solution.var_names)], atol=1e-12
    )
    np.testing.assert_allclose(
        actual.responses, expected, rtol=0, atol=1e-10 * np.abs(expected).max()
    )


def test_sequence_space_function_batches_over_model_parameters(coarse):
    economy, calibration, steady_state, _ = coarse
    function = economy.sequence_space_function(
        calibration, steady_state, periods=PERIODS
    )
    beta = calibration["households"]["discount_factor"]
    betas = jnp.array([0.998, 1.0, 1.002]) * beta

    @jax.jit
    @jax.vmap
    def batched(beta):
        solution, info = function(with_discount_factor(calibration, beta))
        return solution.responses[:, :, 0], info

    responses, info = batched(betas)

    assert np.all(info["converged"])
    for i, b in enumerate(betas):
        params = with_discount_factor(calibration, float(b))
        new = economy.steady_state(params, initial_guess={"K": 3.0})
        expected = pm.solve_sequence_space(
            economy.sequence_space(params, new, periods=PERIODS)
        ).responses[:, :, 0]
        # Both steady states are within tol = 1e-9.
        np.testing.assert_allclose(
            responses[i], expected, rtol=0, atol=1e-7 * np.abs(expected).max()
        )
