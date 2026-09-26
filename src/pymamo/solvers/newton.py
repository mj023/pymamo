"""Newton's method for the matrix quadratic A P^2 + B P + C = 0 (GPU-friendly).

Newton converges quadratically, but to whichever solution of the quadratic is
closest to its starting point, and from an arbitrary start that is often an
unstable one. It is therefore used in two roles:

- warm start: from the solution at nearby parameters (e.g. the previous draw in
  an estimation), it typically needs one or two steps;
- polishing: without a starting point, we start from cyclic reduction, which
  reliably targets the stable solution, and let Newton refine its accuracy.

Each Newton step solves the linearization of the quadratic around the current P,

    (A P + B) H + A H P = -(A P^2 + B P + C),

a generalized Sylvester equation. With M = A P + B and K = M^{-1} A it reads
H + K H P = G with G = -M^{-1} R, whose solution is the series
H = sum_j (-K)^j G P^j. We sum it by doubling (quadratic convergence), which needs
only matrix products and one LU factorization per Newton step, and converges when
rho(K) rho(P) < 1, i.e. near a stable, determinate solution.

As a safeguard against overshooting, the step is P <- P + t H with t chosen by
exact line search (Higham & Kim, 2001): along the Newton direction the residual is
exactly (1 - t) R + t^2 A H^2, so its squared norm is a quartic in t that only
needs three inner products. Convergence is judged on the full Newton step H, not
on t H, so that a line search stalling at t = 0 is not mistaken for convergence.

"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from pymamo.linear_system import LinearSystem
from pymamo.solution import SolverMethod, StateSpaceSolution
from pymamo.solvers._diagnostics import relative_residual
from pymamo.solvers._finalize import finalize_solution
from pymamo.solvers.cyclic_reduction import cyclic_reduction


class _NewtonState(NamedTuple):
    P: Array
    residual: Array
    step: Array
    n_iter: Array


class _DoublingState(NamedTuple):
    H: Array
    K_power: Array
    P_power: Array
    increment: Array
    n_iter: Array


@partial(jax.jit, static_argnames=("line_search",))
def solve_newton(
    system: LinearSystem,
    P0: Array | None = None,
    *,
    tol: float = 1e-10,
    max_iter: int = 50,
    max_cyclic_reduction_iter: int = 60,
    max_doubling: int = 60,
    line_search: bool = True,
    residual_tol: float = 1e-8,
    unit_root_tol: float = 1e-6,
    bk_margin: float = 1e-2,
) -> StateSpaceSolution:
    """Solve `system` by Newton's method. Jittable and vmappable.

    Args:
        system: The linear system (no batch dimensions; `vmap` for batches).
        P0: Initial guess for P. Pass the solution at nearby parameters to warm
            start. If None, cyclic reduction provides the starting point.
        tol: Convergence tolerance on the relative Newton step ||H|| / ||P||.
            Newton converges quadratically, so once the step is below `tol` the
            new iterate is accurate to (nearly) machine precision. The iteration
            also stops if the relative residual falls below machine epsilon.
        max_iter: Maximum number of Newton iterations.
        max_cyclic_reduction_iter: Maximum cyclic reduction steps if P0 is None.
        max_doubling: Maximum number of doubling steps per Sylvester solve.
        line_search: Use exact line search in the Newton steps.
        residual_tol: Maximum relative residual for `converged`.
        unit_root_tol: `converged` requires rho(P) < 1 - unit_root_tol and
            `determinate` requires rho((A P + B)^{-1} A) < 1 - unit_root_tol.
        bk_margin: A spectral radius above 1 + bk_margin makes a Blanchard-Kahn
            failure conclusive (see `SolutionStatus`). Only cold starts, which
            polish the cyclic reduction result, can fail conclusively.

    Returns:
        The solution; `n_iter` counts cyclic reduction and Newton iterations
        together. `converged` is False if the tolerance was not met or the
        solution is not stable, and `determinate` is False if it is not the
        unique stable one. Neither raises, so that batches can be solved under
        `vmap`.

    """
    A, B, C = system.A, system.B, system.C
    eps = jnp.finfo(A.dtype).eps
    if P0 is None:
        P0, informative, n_iter_init = cyclic_reduction(
            A, B, C, max_iter=max_cyclic_reduction_iter
        )
    else:
        informative, n_iter_init = jnp.asarray(False), jnp.asarray(0)  # noqa: FBT003

    def has_converged(state: _NewtonState) -> Array:
        return (state.step <= tol) | (state.residual <= eps)

    def not_done(state: _NewtonState) -> Array:
        return (
            (state.n_iter < max_iter)
            & ~has_converged(state)
            & jnp.isfinite(state.residual)
        )

    def newton_step(state: _NewtonState) -> _NewtonState:
        P = state.P
        M = A @ P + B
        R = M @ P + C
        lu_and_piv = jax.scipy.linalg.lu_factor(M)
        K = jax.scipy.linalg.lu_solve(lu_and_piv, A)
        G = -jax.scipy.linalg.lu_solve(lu_and_piv, R)
        H = _solve_sylvester_doubling(K, P, G, max_doubling=max_doubling)
        t = _exact_line_search_step_length(R=R, S=A @ H @ H) if line_search else 1.0
        P_new = P + t * H
        return _NewtonState(
            P=P_new,
            residual=relative_residual(A, B, C, P_new),
            step=jnp.linalg.norm(H) / jnp.maximum(jnp.linalg.norm(P_new), eps),
            n_iter=state.n_iter + 1,
        )

    init = _NewtonState(
        P=P0,
        residual=relative_residual(A, B, C, P0),
        step=jnp.asarray(jnp.inf, dtype=A.dtype),
        n_iter=jnp.asarray(0),
    )
    final = jax.lax.while_loop(not_done, newton_step, init)
    return finalize_solution(
        system,
        final.P,
        iteration_converged=has_converged(final) & jnp.isfinite(final.residual),
        informative=informative,
        n_iter=n_iter_init + final.n_iter,
        method=SolverMethod.NEWTON,
        residual_tol=residual_tol,
        unit_root_tol=unit_root_tol,
        bk_margin=bk_margin,
    )


def _exact_line_search_step_length(R: Array, S: Array) -> Array:
    """argmin over t in [0, 2] of ||(1 - t) R + t^2 S||_F^2 (Higham & Kim, 2001).

    The quartic is evaluated on a grid containing t = 1 exactly, so that close to
    the solution (where S = A H^2 is negligible) the full Newton step is taken and
    quadratic convergence is retained.

    """
    rr = jnp.vdot(R, R)
    rs = jnp.vdot(R, S)
    ss = jnp.vdot(S, S)
    t = jnp.arange(201, dtype=R.dtype) / 100.0
    quartic = (1 - t) ** 2 * rr + 2 * t**2 * (1 - t) * rs + t**4 * ss
    return t[jnp.argmin(quartic)]


def _solve_sylvester_doubling(K: Array, P: Array, G: Array, max_doubling: int) -> Array:
    """Solve H + K H P = G via H = sum_j (-K)^j G P^j, summed by doubling.

    After k steps, H holds the first 2^k terms: H <- H + (-K)^(2^k) H P^(2^k).

    """
    eps = jnp.finfo(G.dtype).eps

    def not_done(state: _DoublingState) -> Array:
        return (
            (state.n_iter < max_doubling)
            & (state.increment > eps)
            & jnp.isfinite(state.increment)
        )

    def doubling_step(state: _DoublingState) -> _DoublingState:
        dH = state.K_power @ state.H @ state.P_power
        H = state.H + dH
        return _DoublingState(
            H=H,
            K_power=state.K_power @ state.K_power,
            P_power=state.P_power @ state.P_power,
            increment=jnp.linalg.norm(dH) / jnp.maximum(jnp.linalg.norm(H), eps),
            n_iter=state.n_iter + 1,
        )

    init = _DoublingState(
        H=G,
        K_power=-K,
        P_power=P,
        increment=jnp.asarray(1.0, dtype=G.dtype),  # any finite value > eps
        n_iter=jnp.asarray(0),
    )
    return jax.lax.while_loop(not_done, doubling_step, init).H
