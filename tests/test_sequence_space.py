"""Linear dynamics in the sequence space."""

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
    system = economy.linearize(calibration, steady_state)
    return economy, calibration, steady_state, system


@pytest.fixture(scope="module")
def solved(coarse):
    """The sequence-space solution with T = 300, and the state-space
    solution's impulse responses to TFP over 100 periods."""
    economy, calibration, steady_state, full = coarse
    system = economy.sequence_space(calibration, steady_state, periods=300)
    expected = np.asarray(pm.solve(full).impulse_response("Z", 100))
    return pm.solve_sequence_space(system), expected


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


def test_impulse_responses_match_state_space(coarse, solved):
    economy, calibration, steady_state, _ = coarse
    solution, expected = solved
    response = solution.impulse_response("Z", 100)
    shorter = pm.solve_sequence_space(
        economy.sequence_space(calibration, steady_state, periods=200)
    ).impulse_response("Z", 100)
    expected = expected[:, : response.shape[1]]
    scale = np.abs(expected).max()

    assert bool(solution.determinate)
    # Returning to the steady state at T barely matters 100 periods earlier.
    np.testing.assert_allclose(shorter, response, rtol=0, atol=1e-10 * scale)
    # The state-space solution is accurate to about 2e-10 here: its residual
    # is 1e-14, but the slow dynamics of the distribution amplify it.
    np.testing.assert_allclose(response, expected, rtol=0, atol=1e-9 * scale)


def test_agent_paths_match_state_space(coarse, solved):
    economy, calibration, steady_state, full = coarse
    solution, expected = solved
    paths = economy.expand_sequence(
        calibration, steady_state, solution.impulse_response("Z")
    )
    names = full.var_names
    size = N_ASSETS * N_INCOME
    va = names.index("households.Va[0,0]")
    distribution = names.index("households.next_distribution[0,0]")
    scale = np.abs(expected).max()

    np.testing.assert_allclose(
        paths["next_K"][:100], expected[:, names.index("next_K")], atol=1e-9 * scale
    )
    np.testing.assert_allclose(
        paths["households.Va"][:100].reshape(100, size),
        expected[:, va : va + size],
        rtol=0,
        atol=1e-9 * scale,
    )
    cells = np.asarray(paths["households.next_distribution"][:100]).reshape(100, size)
    np.testing.assert_allclose(
        cells[:, :-1], expected[:, distribution:], rtol=0, atol=1e-9 * scale
    )
    np.testing.assert_allclose(cells.sum(axis=1), 0.0, atol=1e-12)


def test_news_shock(solved):
    solution, _ = solved
    z, k = solution.var_names.index("Z"), solution.var_names.index("next_K")
    surprise = solution.impulse_response("Z", 100)
    news = solution.impulse_response("Z", 100, at=10)
    scale = np.abs(surprise).max()

    # TFP is exogenous: it moves only when the innovation arrives ...
    np.testing.assert_allclose(news[:10, z], 0.0, atol=1e-12)
    np.testing.assert_allclose(news[10:, z], surprise[:90, z], atol=1e-12)
    # ... but capital responds to the announcement.
    assert np.abs(news[:10, k]).max() > 1e-3 * scale

    innovations = jnp.zeros((11, 1)).at[0, 0].set(1.0).at[10, 0].set(0.5)
    np.testing.assert_allclose(
        solution.paths(innovations, 100), surprise + 0.5 * news, atol=1e-12
    )


@pytest.mark.parametrize(
    ("lag", "lead", "winding"),
    [
        (0.5, 0.0, 0),  # x_t = 0.5 x_{t-1} + eps_t: stable
        (2.0, 0.0, -1),  # explosive: no bounded solution
        (0.0, 0.5, 0),  # x_t = 0.5 x_{t+1} + eps_t: unique forward solution
        (0.0, 2.0, 1),  # every path converges: indeterminate
    ],
)
def test_winding_number(lag, lead, winding):
    periods = 100
    jacobian = (
        np.eye(periods) - lag * np.eye(periods, k=-1) - lead * np.eye(periods, k=1)
    )
    system = pm.SequenceSpaceSystem(
        jacobian=jnp.asarray(jacobian)[:, None, :, None],
        shocks=-jnp.ones((1, 1)),
        var_names=("x",),
        shock_names=("eps",),
    )
    solution = pm.solve_sequence_space(system, raise_on_failure=False)
    assert int(solution.winding_number) == winding
    if winding:
        with pytest.raises(pm.SolverError, match="winding number"):
            pm.solve_sequence_space(system)
