"""Discretized exogenous processes for household states.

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

    n_points: int
    rho: float | None = None
    sigma: float | None = None
    mu: float | None = None

    def __post_init__(self) -> None:
        if self.n_points < 2:  # noqa: PLR2004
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

    def gridpoints(self, rho: Array, sigma: Array, mu: Array) -> Array:
        half_width = jnp.sqrt((self.n_points - 1) / (1 - rho**2)) * sigma
        mean = mu / (1 - rho)
        return jnp.linspace(mean - half_width, mean + half_width, self.n_points)

    def transition_matrix(self, rho: Array) -> Array:
        """Row-stochastic matrix, built by the Rouwenhorst recursion."""
        p = (1 + rho) / 2
        Pi = jnp.array([[p, 1 - p], [1 - p, p]])
        for n in range(3, self.n_points + 1):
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


Process = RouwenhorstAR1Process
