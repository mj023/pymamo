import jax
import jax.numpy as jnp
import pytest
from krusell_smith_model import build_households, default_params

from pymamo._agents import AgentKernel


KERNEL = AgentKernel(build_households())
PARAMS = default_params()["households"]


def household_savings(r):
    """Aggregate savings of the stationary distribution at given prices."""
    kernel, params = KERNEL, PARAMS
    grid = kernel.build_grid(params)
    external = {**params, "r": r, "w": 1.2}
    scale = kernel.taste_shock_scale(params)
    V, _ = kernel.solve_value_function(
        grid, external, jnp.zeros(grid.shape), scale=scale, tol=1e-12, max_iter=100
    )
    period = kernel.period(grid, external, V, scale=scale)
    D, _ = kernel.stationary_distribution(
        grid,
        period,
        jnp.full(grid.shape, 1 / (grid.shape[0] * grid.shape[1])),
        tol=1e-14,
        max_iter=1_000_000,
    )
    return kernel.aggregates(period, D, external)["A"]


@pytest.fixture(scope="module")
def finite_difference():
    savings = jax.jit(household_savings)
    h = 1e-5
    return float((savings(0.03 + h) - savings(0.03 - h)) / (2 * h))


def test_implicit_forward_derivative_matches_finite_difference(finite_difference):
    derivative = float(jax.jit(jax.jacfwd(household_savings))(0.03))
    assert derivative > 0  # a higher interest rate raises savings
    assert derivative == pytest.approx(finite_difference, rel=1e-5)


def test_implicit_reverse_derivative_matches_finite_difference(finite_difference):
    derivative = float(jax.jit(jax.grad(household_savings))(0.03))
    assert derivative == pytest.approx(finite_difference, rel=1e-5)


def total_value(r):
    kernel, params = KERNEL, PARAMS
    grid = kernel.build_grid(params)
    V, _ = kernel.solve_value_function(
        grid,
        {**params, "r": r, "w": 1.2},
        jnp.zeros(grid.shape),
        scale=kernel.taste_shock_scale(params),
        tol=1e-12,
        max_iter=100,
    )
    return V.sum()


def test_value_function_derivatives_match_finite_difference():
    """Reverse mode solves the transposed system, on which BiCGStab alone broke
    down without notice."""
    value = jax.jit(total_value)
    h = 1e-5
    finite_difference = float((value(0.03 + h) - value(0.03 - h)) / (2 * h))
    forward = float(jax.jit(jax.jacfwd(total_value))(0.03))
    reverse = float(jax.jit(jax.grad(total_value))(0.03))
    assert forward == pytest.approx(finite_difference, rel=1e-6)
    assert reverse == pytest.approx(finite_difference, rel=1e-6)
