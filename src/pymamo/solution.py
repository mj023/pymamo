"""The solved linear model: the output of every state-space solver."""

import dataclasses
import enum

import jax
from jax import Array


class SolverMethod(enum.IntEnum):
    """Which solver produced a `StateSpaceSolution` (stored per batch member)."""

    NEWTON = 0
    QZ = 1
    CYCLIC_REDUCTION = 2


class SolutionStatus(enum.IntEnum):
    """Outcome for one member of a batch (stored per member in `status`).

    Failures are either decided *conclusively* on the GPU, from a cyclic reduction
    result whose spectral radius estimates are clearly away from 1, or by QZ. Only
    `INCONCLUSIVE` members are sent to QZ by the default fallback.

    """

    SOLVED = 0
    """Unique stable solution found."""

    NO_STABLE_SOLUTION = 1
    """Fewer stable roots than required: no bounded solution exists."""

    INDETERMINATE = 2
    """More stable roots than required: stable solutions exist but are not unique."""

    UNIT_ROOT = 3
    """QZ found roots within `unit_root_tol` of the unit circle."""

    SOLVER_FAILURE = 4
    """QZ failed numerically, or the pencil is singular (dependent equations)."""

    INCONCLUSIVE = 5
    """The GPU solver could not decide and QZ was not run."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class StateSpaceSolution:
    """Recursive solution of a `LinearSystem`.

        x_t = P @ x_{t-1} + Q @ eps_t

    `P` is the solution of A P^2 + B P + C = 0 whose eigenvalues all lie inside the
    unit circle, and Q = -(A P + B)^{-1} D. All array fields carry the same leading
    batch dimensions as the `LinearSystem` they were computed from.

    """

    P: Array
    """Transition matrix, shape (..., n, n). Columns of variables that never appear
    lagged are zero."""

    Q: Array
    """Impact matrix of the innovations, shape (..., n, n_eps)."""

    converged: Array
    """Whether the solver met its tolerance and found a stable solution."""

    determinate: Array
    """Whether P is the *unique* stable solution (Blanchard-Kahn conditions hold).
    Only a converged solution can be determinate. See
    `dual_spectral_radius_estimate` for how Newton checks this."""

    n_iter: Array
    """Iterations used: cyclic reduction and Newton steps together (0 for QZ)."""

    residual: Array
    """Relative residual ||A P^2 + B P + C|| / (||A|| + ||B|| + ||C||) (Frobenius)."""

    spectral_radius_estimate: Array
    """Spectral radius of P: exact for QZ, a matrix-product estimate for Newton (see
    `spectral_radius_estimate`). `< 1` means the solution is stable; uniqueness is
    checked via `dual_spectral_radius_estimate`."""

    dual_spectral_radius_estimate: Array
    """Spectral radius of K = (A P + B)^{-1} A: exact for QZ, estimated for Newton.

    From A l^2 + B l + C = (A l + A P + B)(l I - P), the roots of the quadratic are
    the eigenvalues of P plus the reciprocals of the eigenvalues of -K (zero
    eigenvalues of K are infinite roots). So given a stable P, the Blanchard-Kahn
    conditions hold if and only if this is `< 1`: every other root is unstable. It
    equals 1 / |smallest unstable root|, so its distance to 1 is the margin to
    indeterminacy."""

    method: Array
    """`SolverMethod` value that produced this member of the batch."""

    status: Array
    """`SolutionStatus` value: solved, or why not."""

    var_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})
    shock_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})

    @property
    def is_stable(self) -> Array:
        return self.spectral_radius_estimate < 1.0

    def impulse_response(self, shock: str, periods: int, size: float = 1.0) -> Array:
        """Deviations from steady state after a one-time innovation at period 0.

        Returns an array of shape (periods, n): row t is x_t = P^t Q e_shock size.
        Only for a single (unbatched) solution.

        """
        if self.P.ndim != 2:  # noqa: PLR2004
            raise ValueError("impulse_response needs an unbatched solution.")
        x0 = self.Q[:, self.shock_names.index(shock)] * size

        def step(x: Array, _: None) -> tuple[Array, Array]:
            return self.P @ x, x

        _, path = jax.lax.scan(step, x0, None, length=periods)
        return path

    @property
    def solved(self) -> Array:
        """Converged to the unique stable solution; what `solve` requires."""
        return self.converged & self.determinate
