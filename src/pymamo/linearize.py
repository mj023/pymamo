"""Linearize equilibrium residuals around the steady state into a `LinearSystem`."""

import functools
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
    chunk_size: int = 256,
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
        chunk_size: Number of Jacobian columns computed at once. Memory grows
            with it; with heterogeneous agents each column carries a derivative
            through every agent array, so all columns at once do not fit.

    """
    # As an argument of the compiled function, the arrays a `Partial` binds are
    # inputs rather than constants embedded in the program.
    if not isinstance(residuals, jax.tree_util.Partial):
        residuals = jax.tree_util.Partial(residuals)
    max_residual, (C, B, A, D) = _linearize(
        residuals, steady_state, n_shocks=len(shock_names), chunk_size=chunk_size
    )
    if steady_state_tol is not None:
        max_residual = float(max_residual)
        if not max_residual <= steady_state_tol:
            raise ValueError(
                f"The steady state does not satisfy the residuals: "
                f"max |F(x_ss, x_ss, x_ss, 0)| = {max_residual:.3e} > "
                f"{steady_state_tol:.1e}."
            )
    return LinearSystem(
        A=A,
        B=B,
        C=C,
        D=D,
        var_names=tuple(var_names),
        shock_names=tuple(shock_names),
    )


@functools.partial(jax.jit, static_argnames=("n_shocks", "chunk_size"))
def _linearize(
    residuals: Residuals, steady_state: Array, *, n_shocks: int, chunk_size: int
) -> tuple[Array, list[Array]]:
    """max |F(x_ss, x_ss, x_ss, 0)| and the Jacobians, in one compiled function."""
    x_ss = jnp.asarray(steady_state)
    eps_ss = jnp.zeros(n_shocks, dtype=x_ss.dtype)
    return _jacobians(residuals, (x_ss, x_ss, x_ss, eps_ss), chunk_size=chunk_size)


def _jacobians(
    residuals: Residuals, primals: tuple[Array, ...], *, chunk_size: int
) -> tuple[Array, list[Array]]:
    """max |residuals(*primals)|, and the Jacobian of `residuals` with respect to
    each argument, in chunks of columns: linearize once per argument, then
    apply the linear map to blocks of unit vectors one after the other."""
    jacobians = []
    for position, primal in enumerate(primals):

        def partial(arg: Array, position: int = position) -> Array:
            args = list(primals)
            args[position] = arg
            return residuals(*args)

        n = primal.shape[0]
        out, linear = jax.linearize(partial, primal)
        max_residual = jnp.abs(out).max()
        if n == 0:
            jacobians.append(jnp.zeros((out.shape[0], 0), out.dtype))
            continue
        size = min(chunk_size, n)
        n_chunks = -(-n // size)
        indices = jnp.arange(n_chunks * size).reshape(n_chunks, size)

        def columns(chunk: Array, n: int = n, linear: Callable = linear) -> Array:
            basis = jax.nn.one_hot(chunk, n, dtype=primals[0].dtype)
            return jax.vmap(linear)(basis)

        blocks = jax.lax.map(columns, indices)
        jacobians.append(blocks.reshape(-1, out.shape[0])[:n].T)
    return max_residual, jacobians
