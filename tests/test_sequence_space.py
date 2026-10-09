"""Sequence-space Jacobians."""

import numpy as np
import pytest
from krusell_smith_model import build_egm_model, ssj_params

from pymamo._sequence_space import jacobian

N_ASSETS, N_INCOME = 50, 3
PERIODS = 80  # more than one chunk of horizons in the sweep


@pytest.fixture(scope="module")
def coarse():
    economy = build_egm_model(n_assets=N_ASSETS, n_income=N_INCOME)
    calibration = ssj_params(n_income=N_INCOME)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    return economy, calibration, steady_state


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
    economy, calibration, steady_state = coarse
    system = economy.linearize(calibration, steady_state)
    layout = economy._layout(steady_state)  # noqa: SLF001
    n_aggregates = len(layout.aggregates)

    h = jacobian(
        economy.residual_function(calibration, steady_state),
        steady_state.x,
        len(economy.shocks),
        layout,
        PERIODS,
    )
    expected = simulated_jacobian(system, n_aggregates, PERIODS)

    assert h.shape == expected.shape
    np.testing.assert_allclose(h, expected, atol=1e-11 * np.abs(expected).max())
