"""Linearize equilibrium residuals around the steady state into a `LinearSystem`."""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax import Array

from pymamo.linear_system import LinearSystem

Residuals = Callable[[Array, Array, Array, Array], Array]
"""F(x_lag, x, x_lead, eps) -> residual vector of length n; zero in equilibrium."""


def linearize(
    residuals: Residuals,
    steady_state: Array,
    *,
    var_names: Sequence[str],
    shock_names: Sequence[str],
    steady_state_tol: float | None = 1e-8,
) -> LinearSystem:
    """Differentiate `residuals` at the steady state with forward-mode autodiff.

    Args:
        residuals: Equilibrium conditions F(x_lag, x, x_lead, eps). Parameters are
            bound beforehand, e.g. with `functools.partial`.
        steady_state: The steady-state vector x_ss of length n.
        var_names: Names of the n variables, in the order of `steady_state`.
        shock_names: Names of the innovations; the steady state has eps = 0.
        steady_state_tol: Raise if max |F(x_ss, x_ss, x_ss, 0)| exceeds this.
            None skips the check (e.g. inside `jit`).

    """
    x_ss = jnp.asarray(steady_state)
    eps_ss = jnp.zeros(len(shock_names), dtype=x_ss.dtype)

    if steady_state_tol is not None:
        max_residual = float(
            jnp.abs(jax.jit(residuals)(x_ss, x_ss, x_ss, eps_ss)).max()
        )
        if not max_residual <= steady_state_tol:
            raise ValueError(
                f"The steady state does not satisfy the residuals: "
                f"max |F(x_ss, x_ss, x_ss, 0)| = {max_residual:.3e} > "
                f"{steady_state_tol:.1e}."
            )

    jacobians = jax.jit(jax.jacfwd(residuals, argnums=(0, 1, 2, 3)))
    C, B, A, D = jacobians(x_ss, x_ss, x_ss, eps_ss)
    return LinearSystem(
        A=A,
        B=B,
        C=C,
        D=D,
        var_names=tuple(var_names),
        shock_names=tuple(shock_names),
    )
