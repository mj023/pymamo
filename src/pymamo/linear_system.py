"""The linearized model: the boundary between model building and model solution.

Everything upstream (specification, steady state, linearization) produces a
`LinearSystem`; every solver (Newton on GPU, QZ on CPU, ...) consumes one. Users may
construct it directly, e.g. from matrices exported by another toolbox.

"""

import dataclasses

import jax
from jax import Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class LinearSystem:
    """First-order system around the steady state, in deviations from it.

        A @ E_t[x_{t+1}] + B @ x_t + C @ x_{t-1} + D @ eps_t = 0

    with `x` the n endogenous variables and `eps` the n_eps i.i.d. innovations. The
    matrices are the Jacobians of the equilibrium residuals with respect to the lead,
    the current value, the lag and the innovation, respectively.

    The matrices may carry leading batch dimensions (e.g. one system per parameter
    draw); `solve` supports a single leading batch axis.

    """

    A: Array
    """Jacobian w.r.t. x_{t+1}, shape (..., n, n)."""

    B: Array
    """Jacobian w.r.t. x_t, shape (..., n, n)."""

    C: Array
    """Jacobian w.r.t. x_{t-1}, shape (..., n, n)."""

    D: Array
    """Jacobian w.r.t. eps_t, shape (..., n, n_eps)."""

    var_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})
    """Names of the endogenous variables, in the order of the columns of A, B, C."""

    shock_names: tuple[str, ...] = dataclasses.field(metadata={"static": True})
    """Names of the innovations, in the order of the columns of D."""

    @property
    def n(self) -> int:
        return self.A.shape[-1]

    @property
    def n_shocks(self) -> int:
        return self.D.shape[-1]

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.A.shape[:-2]


def validate_linear_system(system: LinearSystem) -> None:
    """Check shapes and names. Call outside of `jit`; it inspects concrete shapes."""
    n = len(system.var_names)
    n_eps = len(system.shock_names)
    batch = system.A.shape[:-2]
    expected = {
        "A": (*batch, n, n),
        "B": (*batch, n, n),
        "C": (*batch, n, n),
        "D": (*batch, n, n_eps),
    }
    for name, shape in expected.items():
        actual = getattr(system, name).shape
        if actual != shape:
            raise ValueError(
                f"LinearSystem.{name} has shape {actual}, expected {shape} "
                f"(n={n} variables, n_eps={n_eps} shocks, batch shape {batch})."
            )
    for label in ("var_names", "shock_names"):
        names = getattr(system, label)
        if len(set(names)) != len(names):
            raise ValueError(f"LinearSystem.{label} contains duplicates: {names}.")
