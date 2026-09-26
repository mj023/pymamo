"""Grids for household states and actions.

Names and signatures follow pylcm, so that household blocks read the same.

"""

import dataclasses

import jax.numpy as jnp
from jax import Array


@dataclasses.dataclass(frozen=True, kw_only=True)
class LinSpacedGrid:
    """Linearly spaced grid, e.g. start=0, stop=10, n_points=3 gives [0, 5, 10]."""

    start: float
    stop: float
    n_points: int

    def __post_init__(self) -> None:
        _validate_bounds(self.start, self.stop, self.n_points)

    def to_jax(self) -> Array:
        return jnp.linspace(self.start, self.stop, self.n_points)


@dataclasses.dataclass(frozen=True, kw_only=True)
class LogSpacedGrid:
    """Logarithmically spaced grid; requires start > 0."""

    start: float
    stop: float
    n_points: int

    def __post_init__(self) -> None:
        _validate_bounds(self.start, self.stop, self.n_points)
        if self.start <= 0:
            raise ValueError(f"LogSpacedGrid requires start > 0, got {self.start}.")

    def to_jax(self) -> Array:
        return jnp.geomspace(self.start, self.stop, self.n_points)


@dataclasses.dataclass(frozen=True, kw_only=True)
class IrregSpacedGrid:
    """Grid with user-supplied, strictly increasing points."""

    points: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.points) < 2:  # noqa: PLR2004
            raise ValueError("IrregSpacedGrid needs at least two points.")
        if any(b <= a for a, b in zip(self.points, self.points[1:], strict=False)):
            raise ValueError("IrregSpacedGrid points must be strictly increasing.")

    @property
    def n_points(self) -> int:
        return len(self.points)

    def to_jax(self) -> Array:
        return jnp.asarray(self.points)


Grid = LinSpacedGrid | LogSpacedGrid | IrregSpacedGrid


def _validate_bounds(start: float, stop: float, n_points: int) -> None:
    if n_points < 2:  # noqa: PLR2004
        raise ValueError(f"A grid needs at least two points, got {n_points}.")
    if not start < stop:
        raise ValueError(f"A grid needs start < stop, got {start} and {stop}.")
