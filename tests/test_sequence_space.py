"""Sequence-space Jacobians."""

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
    system = economy.linearize(calibration, steady_state)
    return economy, calibration, steady_state, system


def simulated_jacobian(system, n_aggregates, periods):
    """H by brute force from the full linear system: for a unit impulse of
    each aggregate variable in each period, solve the agents' rows backward
    (marginal value) and forward (distribution, from the steady state), then
    evaluate the aggregate rows."""
    A, B, C = (np.asarray(getattr(system, m)) for m in "ABC")
    size = (system.n - n_aggregates + 1) // 2
    g = slice(0, n_aggregates)
    v = slice(n_aggregates, n_aggregates + size)
    d = slice(n_aggregates + size, None)
    n_columns = periods * n_aggregates

    # x[t + 1] for t = -1 .. T + 1; columns are the impulses (s, k).
    x = np.zeros((periods + 3, system.n, n_columns))
    x[1 : periods + 1, g] = np.eye(n_columns).reshape(periods, n_aggregates, -1)
    for t in range(periods, -1, -1):
        x[t + 1, v] = -(A[v] @ x[t + 2] + B[v, g] @ x[t + 1, g] + C[v] @ x[t])
    for t in range(periods + 1):
        x[t + 1, d] = -(
            A[d] @ x[t + 2]
            + B[d, g] @ x[t + 1, g]
            + B[d, v] @ x[t + 1, v]
            + C[d] @ x[t]
        )
    rows = np.stack(
        [A[g] @ x[t + 2] + B[g] @ x[t + 1] + C[g] @ x[t] for t in range(periods)]
    )
    return rows.reshape(periods, n_aggregates, periods, n_aggregates)


def test_jacobian_matches_simulation(coarse):
    economy, calibration, steady_state, full = coarse
    periods = 80  # more than one chunk of horizons in the sweep
    system = economy.sequence_space(calibration, steady_state, periods=periods)
    expected = simulated_jacobian(full, system.n, periods)

    assert system.var_names == full.var_names[: system.n]
    assert system.jacobian.shape == expected.shape
    np.testing.assert_allclose(
        system.jacobian, expected, rtol=0, atol=1e-11 * np.abs(expected).max()
    )


def test_impulse_responses_match_state_space(coarse):
    economy, calibration, steady_state, full = coarse
    responses = {
        periods: pm.solve_sequence_space(
            economy.sequence_space(calibration, steady_state, periods=periods)
        ).impulse_response("Z", 100)
        for periods in (200, 300)
    }
    n = responses[300].shape[1]
    expected = np.asarray(pm.solve(full).impulse_response("Z", 100))[:, :n]
    scale = np.abs(expected).max()

    # Returning to the steady state at T barely matters 100 periods earlier.
    np.testing.assert_allclose(
        responses[200], responses[300], rtol=0, atol=1e-10 * scale
    )
    # The state-space solution is accurate to about 2e-10 here: its residual
    # is 1e-14, but the slow dynamics of the distribution amplify it.
    np.testing.assert_allclose(responses[300], expected, rtol=0, atol=1e-9 * scale)
