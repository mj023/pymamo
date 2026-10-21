"""Reduced coordinates for the agent blocks, applied before linearization."""

import jax.numpy as jnp
import numpy as np
import pytest
from krusell_smith_model import build_egm_model, ssj_params

import pymamo as pm
from pymamo.reduction import BlockStructureError, check_block_structure
from pymamo.reduction._bayer_luetticke import _fixed_copula

N_ASSETS, N_INCOME = 50, 3


@pytest.fixture(scope="module")
def coarse():
    economy = build_egm_model(n_assets=N_ASSETS, n_income=N_INCOME)
    calibration = ssj_params(n_income=N_INCOME)
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    system = economy.linearize(calibration, steady_state)
    return economy, calibration, steady_state, system


def identity(problem):
    return {
        block: pm.BlockReduction(
            backward=pm.Projection.galerkin(jnp.eye(layout.size)),
            distribution=pm.Projection.galerkin(jnp.eye(layout.size - 1)),
        )
        for block, layout in problem.layout.blocks.items()
    }


def rotation(problem):
    """Full-rank orthonormal bases in random directions: the reduced system is
    the full one in other coordinates."""
    rng = np.random.default_rng(0)

    def random(n):
        return pm.Projection.galerkin(jnp.asarray(rng.standard_normal((n, n))))

    return {
        block: pm.BlockReduction(
            backward=random(layout.size), distribution=random(layout.size - 1)
        )
        for block, layout in problem.layout.blocks.items()
    }


def test_identity_basis_reproduces_full_system(coarse):
    economy, calibration, steady_state, full = coarse
    basis = economy.reduce(calibration, steady_state, identity)
    reduced = economy.linearize(calibration, steady_state, basis=basis)
    assert reduced.var_names[:3] == ("Z", "next_K", "households.Va_mode[0]")
    assert reduced.n == full.n
    for name in "ABCD":
        np.testing.assert_allclose(
            getattr(reduced, name), getattr(full, name), atol=1e-12
        )


def test_rotated_basis_gives_full_impulse_responses(coarse):
    economy, calibration, steady_state, full = coarse
    basis = economy.reduce(calibration, steady_state, rotation)
    reduced = economy.linearize(calibration, steady_state, basis=basis)
    periods = 50
    paths = basis.expand(pm.solve(reduced).impulse_response("Z", periods))
    expected = np.asarray(pm.solve(full).impulse_response("Z", periods))
    names = full.var_names
    size = N_ASSETS * N_INCOME
    va = names.index("households.Va[0,0]")
    distribution = names.index("households.next_distribution[0,0]")
    scale = np.abs(expected).max()

    np.testing.assert_allclose(
        paths["next_K"], expected[:, names.index("next_K")], atol=1e-9 * scale
    )
    np.testing.assert_allclose(
        paths["households.Va"].reshape(periods, size),
        expected[:, va : va + size],
        atol=1e-9 * scale,
    )
    cells = np.asarray(paths["households.next_distribution"]).reshape(periods, size)
    np.testing.assert_allclose(
        cells[:, :-1], expected[:, distribution:], atol=1e-9 * scale
    )
    np.testing.assert_allclose(cells.sum(axis=1), 0.0, atol=1e-12)


def test_structure_check_rejects_backward_rows_with_lagged_distribution(coarse):
    economy, calibration, steady_state, _ = coarse
    residuals = economy.residual_function(calibration, steady_state)
    layout = economy._layout(steady_state)  # noqa: SLF001
    first_va_row = len(layout.aggregates)
    first_distribution = first_va_row + N_ASSETS * N_INCOME

    def coupled(x_lag, x, x_lead, eps):
        rows = residuals(x_lag, x, x_lead, eps)
        return rows.at[first_va_row].add(x_lag[first_distribution])

    with pytest.raises(
        BlockStructureError,
        match=r"households\.Va depend on the lagged value of households\.distribution",
    ):
        check_block_structure(coupled, steady_state.x, 1, layout)


def test_projection_needs_unit_slope():
    basis = jnp.eye(3)[:, :2]
    with pytest.raises(ValueError, match="identity"):
        pm.Projection(basis=basis, test=2 * basis)


# ======================================================================================
# Bayer-Luetticke
# ======================================================================================


@pytest.mark.parametrize("marginal_points", [None, 10])
def test_fixed_copula_keeps_mass_and_income_marginal(coarse, marginal_points):
    _, _, steady_state, _ = coarse
    projection = _fixed_copula(
        steady_state.agents["households"].distribution, marginal_points
    )
    cells = np.asarray(projection.basis)
    cells = np.vstack([cells, -cells.sum(axis=0, keepdims=True)])  # last cell
    columns = cells.reshape(N_ASSETS, N_INCOME, -1)
    np.testing.assert_allclose(columns.sum(axis=0), 0.0, atol=1e-14)
    assert projection.n_coefficients == (marginal_points or N_ASSETS - 1)


def test_bayer_luetticke_keeps_every_coefficient_without_tolerance(coarse):
    economy, calibration, steady_state, _ = coarse
    basis = economy.reduce(
        calibration,
        steady_state,
        pm.BayerLuetticke(backward_tol=0.0, response_tol=None),
    )
    assert basis.blocks["households"].backward.n_coefficients == N_ASSETS * N_INCOME


def test_bayer_luetticke_impulse_response_is_close_to_full(coarse):
    """The fixed copula is an approximation: about 7% of the distribution's
    response lies outside its span, which moves the response of capital by
    about 1% of its peak."""
    economy, calibration, steady_state, full = coarse
    basis = economy.reduce(calibration, steady_state, pm.BayerLuetticke())
    reduced = economy.linearize(calibration, steady_state, basis=basis)
    assert reduced.n < 0.6 * full.n
    periods = 200
    K = basis.expand(pm.solve(reduced).impulse_response("Z", periods))["next_K"]
    expected = np.asarray(pm.solve(full).impulse_response("Z", periods))[
        :, full.var_names.index("next_K")
    ]
    assert np.abs(K - expected).max() < 0.02 * np.abs(expected).max()


# ======================================================================================
# Balanced proper orthogonal decomposition
# ======================================================================================


@pytest.fixture(scope="module")
def full_responses(coarse):
    _, _, _, full = coarse
    return np.asarray(pm.solve(full).impulse_response("Z", 200))


def _errors(economy, calibration, steady_state, full, responses, method):
    """The reduced system's size, and the largest errors of the responses of
    capital and of the marginal value, relative to their peaks."""
    basis = economy.reduce(calibration, steady_state, method)
    reduced = economy.linearize(calibration, steady_state, basis=basis)
    paths = basis.expand(pm.solve(reduced).impulse_response("Z", responses.shape[0]))
    K = responses[:, full.var_names.index("next_K")]
    first = full.var_names.index("households.Va[0,0]")
    Va = responses[:, first : first + N_ASSETS * N_INCOME]
    reduced_Va = np.asarray(paths["households.Va"]).reshape(Va.shape)
    return (
        basis,
        reduced.n,
        np.abs(paths["next_K"] - K).max() / np.abs(K).max(),
        np.abs(reduced_Va - Va).max() / np.abs(Va).max(),
    )


def test_bpod_reproduces_full_impulse_responses(coarse, full_responses):
    economy, calibration, steady_state, full = coarse
    basis, n, error_K, error_Va = _errors(
        economy, calibration, steady_state, full, full_responses, pm.BPOD()
    )
    assert n < 0.3 * full.n
    assert error_K < 1e-5
    assert error_Va < 1e-5
    hankel = np.asarray(
        basis.blocks["households"].diagnostics["hankel_singular_values"]
    )
    assert np.all(np.diff(hankel) <= 0)


def test_bpod_error_follows_tolerance(coarse, full_responses):
    economy, calibration, steady_state, full = coarse
    _, n, error_K, _ = _errors(
        economy, calibration, steady_state, full, full_responses, pm.BPOD(tol=1e-4)
    )
    assert n < 0.15 * full.n
    assert 1e-6 < error_K < 1e-3
