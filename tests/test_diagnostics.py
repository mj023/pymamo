import jax.numpy as jnp
import numpy as np
import pytest

from pymamo.solvers._diagnostics import spectral_radius_estimate


def _matrices():
    rng = np.random.default_rng(0)
    n = 30
    yield "random", rng.normal(size=(n, n)) / np.sqrt(n)
    yield "near unit root", np.diag(np.linspace(0.1, 0.999, n))
    # Strongly non-normal: norm >> spectral radius.
    yield "non-normal", 0.5 * np.eye(n) + np.triu(10 * rng.normal(size=(n, n)), 1)
    yield (
        "rotation",
        0.9 * np.array([[np.cos(1.0), -np.sin(1.0)], [np.sin(1.0), np.cos(1.0)]]),
    )
    yield "explosive", 1.5 * np.eye(3)
    # Like the distribution block of a HANK model: stochastic, eigenvalue near one.
    W = rng.random((200, 200)) ** 8
    yield "near-unit-root stochastic", 0.995 * W / W.sum(axis=0)


@pytest.mark.parametrize(("name", "P"), list(_matrices()))
def test_spectral_radius_estimate_is_tight_upper_bound(name, P):  # noqa: ARG001
    rho = np.abs(np.linalg.eigvals(P)).max()
    estimate = float(spectral_radius_estimate(jnp.asarray(P)))
    # The strongly non-normal case is the loosest (~4e-4); the others are ~1e-8.
    assert rho - 1e-12 <= estimate <= rho * (1 + 1e-3)


def test_spectral_radius_estimate_of_nilpotent_and_zero_matrix():
    nilpotent = np.triu(np.ones((5, 5)), 1)
    assert float(spectral_radius_estimate(jnp.asarray(nilpotent))) == 0.0
    assert float(spectral_radius_estimate(jnp.zeros((3, 3)))) == 0.0
