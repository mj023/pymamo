"""Quantities shared by all state-space solvers. Pure JAX, jittable, GPU-friendly."""

import jax
import jax.numpy as jnp
from jax import Array


def relative_residual(A: Array, B: Array, C: Array, P: Array) -> Array:
    """||A P^2 + B P + C|| / (||A|| + ||B|| + ||C||), Frobenius norms."""
    R = (A @ P + B) @ P + C
    scale = jnp.linalg.norm(A) + jnp.linalg.norm(B) + jnp.linalg.norm(C)
    return jnp.linalg.norm(R) / scale


def impact_matrix(A: Array, B: Array, D: Array, P: Array) -> Array:
    """Q = -(A P + B)^{-1} D."""
    return -jnp.linalg.solve(A @ P + B, D)


def spectral_radius_estimate(P: Array, n_squarings: int = 20) -> Array:
    """Estimate the spectral radius of P using only matrix products (GPU-friendly).

    Uses ||P^m||^(1/m) with m = 2^n_squarings (Gelfand's formula), computed by
    repeated squaring with renormalization so that nothing overflows. In exact
    arithmetic this is an upper bound on rho(P) for every m, and it tightens as m
    grows (to ~1e-9 relative for a near-unit-root stochastic matrix at m = 2^20).

    In floating point it is an estimate, not a certificate: for extremely
    non-normal P, the normalized powers can lose the eigenvalue information below
    machine precision. More squarings make this worse, not better; m = 2^20
    balances tightness against that loss. A nilpotent P gives 0; NaNs propagate.

    """
    norm0 = jnp.linalg.norm(P)
    M = P / jnp.where(norm0 > 0, norm0, 1.0)
    # Invariant: P^(2^k) = exp(log_scale) * M.
    log_scale = jnp.log(norm0)

    def square(_: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        M, log_scale = carry
        M2 = M @ M
        s = jnp.linalg.norm(M2)
        return M2 / jnp.where(s > 0, s, 1.0), 2.0 * log_scale + jnp.log(s)

    _, log_scale = jax.lax.fori_loop(0, n_squarings, square, (M, log_scale))
    return jnp.exp(log_scale / 2.0**n_squarings)
