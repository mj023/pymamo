"""Exogenous processes, for agent states and aggregate states.

Agents need a discretized process (`n_points`); in the `laws_of_motion` of a
`Model`, the process is continuous and enters the linearization through
`law_of_motion`, so `n_points` may be None there.

As in pylcm, parameters left as None are runtime parameters, supplied in the params
under the state's name, e.g. `{"income": {"rho": 0.9, "sigma": 0.2, "mu": 0.0}}`.

"""

import dataclasses
from collections.abc import Mapping

import jax.numpy as jnp
from jax import Array


@dataclasses.dataclass(frozen=True, kw_only=True)
class RouwenhorstAR1Process:
    r"""AR(1) process $y_t = \mu + \rho y_{t-1} + \varepsilon_t$,
    $\varepsilon_t \sim N(0, \sigma^2)$, discretized by Rouwenhorst (1995).

    Rouwenhorst matches the persistence and conditional variance exactly and is
    the standard choice for highly persistent income processes (Kopecky & Suen,
    2010).

    """

    n_points: int | None = None
    """Number of grid points; required when the process is an agent state."""

    rho: float | None = None
    sigma: float | None = None
    mu: float | None = None

    def __post_init__(self) -> None:
        if self.n_points is not None and self.n_points < 2:  # noqa: PLR2004
            raise ValueError(
                f"A process needs at least two points, got {self.n_points}."
            )

    @property
    def runtime_param_names(self) -> tuple[str, ...]:
        return tuple(
            name for name in ("rho", "sigma", "mu") if getattr(self, name) is None
        )

    def resolve(self, runtime_params: Mapping[str, Array]) -> dict[str, Array]:
        return {
            name: runtime_params[name]
            if getattr(self, name) is None
            else jnp.asarray(getattr(self, name))
            for name in ("rho", "sigma", "mu")
        }

    def mean(self, rho: Array, mu: Array) -> Array:
        """Unconditional mean, the value in a steady state without shocks."""
        return mu / (1 - rho)

    def law_of_motion(
        self, value: Array, innovation: Array, rho: Array, sigma: Array, mu: Array
    ) -> Array:
        """Next period's value given a standard-normal innovation."""
        return mu + rho * value + sigma * innovation

    def gridpoints(self, rho: Array, sigma: Array, mu: Array) -> Array:
        n_points = self._discretized_n_points()
        half_width = jnp.sqrt((n_points - 1) / (1 - rho**2)) * sigma
        mean = self.mean(rho, mu)
        return jnp.linspace(mean - half_width, mean + half_width, n_points)

    def transition_matrix(self, rho: Array) -> Array:
        """Row-stochastic matrix, built by the Rouwenhorst recursion."""
        n_points = self._discretized_n_points()
        p = (1 + rho) / 2
        Pi = jnp.array([[p, 1 - p], [1 - p, p]])
        for n in range(3, n_points + 1):
            zero_col = jnp.zeros((n - 1, 1))
            zero_row = jnp.zeros((1, n))
            top_left = jnp.block([[Pi, zero_col], [zero_row]])
            top_right = jnp.block([[zero_col, Pi], [zero_row]])
            bottom_left = jnp.block([[zero_row], [Pi, zero_col]])
            bottom_right = jnp.block([[zero_row], [zero_col, Pi]])
            Pi = (
                p * top_left
                + (1 - p) * top_right
                + (1 - p) * bottom_left
                + p * bottom_right
            )
            Pi = Pi.at[1:-1].divide(2)
        return Pi

    def _discretized_n_points(self) -> int:
        if self.n_points is None:
            raise ValueError("The process has no n_points, so it has no grid.")
        return self.n_points


Process = RouwenhorstAR1Process
