"""Cyclic reduction for A P^2 + B P + C = 0 (GPU-friendly).

The solution P generates x_{k+1} = P x_k, so every period satisfies

    A0 x_{k-1} + A1 x_k + A2 x_{k+1} = 0,   (A0, A1, A2) = (C, B, A).

Eliminating every other period (solve the odd equations for x_{k-1} and x_{k+1}
and substitute) gives the same form over steps of two, with S = A1^{-1} and

    A0' = -A0 S A0,   A1' = A1 - A0 S A2 - A2 S A0,   A2' = -A2 S A2,
    Ahat' = Ahat - A2 S A0,

starting from Ahat = B. At the limit, P = -Ahat^{-1} C (Bini, Latouche & Meini,
2005). Each iteration is one LU factorization and a handful of matrix products,
and the error shrinks like (|root_n| / |root_{n+1}|)^(2^k), where the roots are
sorted by modulus. So even for roots close to the unit circle on both sides,
e.g. 0.998 and 1.01, about 15 iterations suffice.

Cyclic reduction converges to the solution built from the n smallest roots. That
is the stable solution only if Blanchard-Kahn holds; otherwise it returns an
unstable or non-unique P, which `finalize_solution` flags. If roots n and n+1 have
equal modulus (e.g. a complex pair straddling the split), it does not converge.

"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from pymamo.linear_system import LinearSystem
from pymamo.solution import SolverMethod, StateSpaceSolution
from pymamo.solvers._finalize import finalize_solution


class _CyclicReductionState(NamedTuple):
    A0: Array
    A1: Array
    A2: Array
    A_hat: Array
    increment: Array
    n_iter: Array


@jax.jit
def solve_cyclic_reduction(
    system: LinearSystem,
    *,
    max_iter: int = 60,
    residual_tol: float = 1e-8,
    unit_root_tol: float = 1e-6,
    bk_margin: float = 1e-2,
) -> StateSpaceSolution:
    """Solve `system` by cyclic reduction. Jittable and vmappable.

    Args:
        system: The linear system (no batch dimensions; `vmap` for batches).
        max_iter: Maximum number of cyclic reduction steps.
        residual_tol: Maximum relative residual for `converged`.
        unit_root_tol: `converged` requires rho(P) < 1 - unit_root_tol and
            `determinate` requires rho((A P + B)^{-1} A) < 1 - unit_root_tol.
        bk_margin: A spectral radius above 1 + bk_margin makes a Blanchard-Kahn
            failure conclusive (see `SolutionStatus`); closer to 1 it is
            `INCONCLUSIVE`.

    """
    P, iteration_converged, n_iter = cyclic_reduction(
        system.A, system.B, system.C, max_iter=max_iter
    )
    return finalize_solution(
        system,
        P,
        iteration_converged=iteration_converged,
        informative=True,
        n_iter=n_iter,
        method=SolverMethod.CYCLIC_REDUCTION,
        residual_tol=residual_tol,
        unit_root_tol=unit_root_tol,
        bk_margin=bk_margin,
    )


def cyclic_reduction(
    A: Array, B: Array, C: Array, max_iter: int
) -> tuple[Array, Array, Array]:
    """Return (P, converged, n_iter). Iterates until the update of Ahat is below
    machine precision relative to Ahat."""
    eps = jnp.finfo(A.dtype).eps

    def not_done(state: _CyclicReductionState) -> Array:
        return (
            (state.n_iter < max_iter)
            & (state.increment > eps)
            & jnp.isfinite(state.increment)
        )

    def reduction_step(state: _CyclicReductionState) -> _CyclicReductionState:
        lu_and_piv = jax.scipy.linalg.lu_factor(state.A1)
        S_A0 = jax.scipy.linalg.lu_solve(lu_and_piv, state.A0)
        S_A2 = jax.scipy.linalg.lu_solve(lu_and_piv, state.A2)
        A2_S_A0 = state.A2 @ S_A0
        return _CyclicReductionState(
            A0=-state.A0 @ S_A0,
            A1=state.A1 - state.A0 @ S_A2 - A2_S_A0,
            A2=-state.A2 @ S_A2,
            A_hat=state.A_hat - A2_S_A0,
            increment=jnp.linalg.norm(A2_S_A0) / jnp.linalg.norm(state.A_hat),
            n_iter=state.n_iter + 1,
        )

    init = _CyclicReductionState(
        A0=C,
        A1=B,
        A2=A,
        A_hat=B,
        increment=jnp.asarray(1.0, dtype=A.dtype),  # any finite value > eps
        n_iter=jnp.asarray(0),
    )
    final = jax.lax.while_loop(not_done, reduction_step, init)
    P = -jnp.linalg.solve(final.A_hat, C)
    converged = (final.increment <= eps) & jnp.all(jnp.isfinite(P))
    return P, converged, final.n_iter
