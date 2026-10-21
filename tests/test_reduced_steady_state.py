"""The reduced steady state (`Model.steady_state_basis`, then `steady_state(...,
basis=...)`) against the full one, on a coarse Krusell-Smith economy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from krusell_smith_model import SSJ_BETA, build_egm_model, ssj_params
from scipy.stats import qmc

import pymamo as pm

LOWER = np.array([0.978, 0.40, 0.950])
UPPER = np.array([0.986, 0.60, 0.975])
"""Discount factor, cross-sectional sd and persistence of income."""


def params(theta):
    beta, sd, rho = map(float, theta)
    p = ssj_params(rho=rho, cross_sectional_sd=sd)
    p["households"]["discount_factor"] = beta
    return p


@pytest.fixture(scope="module")
def model():
    return build_egm_model(n_assets=100)


@pytest.fixture(scope="module")
def steady_state(model):
    return model.steady_state(params([SSJ_BETA, 0.5, 0.966]), initial_guess={"K": 3.1})


@pytest.fixture(scope="module")
def basis(model, steady_state):
    train = LOWER + (UPPER - LOWER) * qmc.Sobol(3, seed=0).random(16)
    return model.steady_state_basis([params(t) for t in train], steady_state)


@pytest.fixture(scope="module")
def test_draws():
    return LOWER + (UPPER - LOWER) * np.random.default_rng(1).random((3, 3))


def test_reduced_capital_matches_the_full_steady_state(model, basis, test_draws):
    """With 16 training draws the capital stock is right to about 1e-5 inside
    the training box; the distribution itself is not (percents), but the
    aggregate is, because the distribution is tested with its adjoint."""
    for theta in test_draws:
        p = params(theta)
        full = model.steady_state(p, initial_guess={"K": 3.1})
        reduced = model.steady_state(p, basis=basis)
        assert isinstance(reduced, pm.SteadyState)
        assert float(reduced.values["K"]) == pytest.approx(
            float(full.values["K"]), rel=5e-5
        )


def test_reduced_steady_state_in_the_sequence_space_batches(
    model, steady_state, basis, test_draws
):
    """The estimation pipeline with the basis compiles under vmap, converges,
    and gives the full pipeline's impulse responses closely."""
    p0 = params([SSJ_BETA, 0.5, 0.966])
    draws = jax.tree.map(
        lambda *x: jnp.asarray(np.stack(x)), *[params(t) for t in test_draws]
    )
    full = jax.vmap(model.sequence_space_function(p0, steady_state, periods=100))
    reduced = jax.vmap(
        model.sequence_space_function(p0, steady_state, periods=100, basis=basis)
    )
    (solution_full, _), (solution, info) = full(draws), reduced(draws)
    assert bool(jnp.all(info["converged"]))
    assert bool(jnp.all(info["determinate"]))
    exact = solution_full.responses[:, :, :, 0, 0]
    approximate = solution.responses[:, :, :, 0, 0]
    error = jnp.max(jnp.abs(approximate - exact)) / jnp.max(jnp.abs(exact))
    assert float(error) < 5e-3


def test_basis_needs_more_distribution_than_adjoint_directions(model, steady_state):
    with pytest.raises(ValueError, match=r"more directions than the adjoints"):
        model.steady_state_basis(
            [params([SSJ_BETA, 0.5, 0.966])] * 2,
            steady_state,
            modes=(1, 2, 2),
            perturbations=0,
        )
