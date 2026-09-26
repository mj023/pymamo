"""Extreme-value taste shocks, which make grid-search choices differentiable."""

import dataclasses


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExtremeValueTasteShocks:
    """IID extreme-value (Gumbel) taste shocks on every action-grid combination.

    The hard maximum over the action grid becomes the smoothed maximum
    `scale * logsumexp(Q / scale)`, and choices become logit probabilities
    `softmax(Q / scale)`. Both are smooth in prices, which is what makes the
    household block linearizable; without taste shocks, grid-search policies are
    step functions with zero derivatives.

    The shocks are part of the model: the scale should be small relative to the
    utility spread across the action grid, but large relative to the utility
    difference between neighbouring grid points, otherwise the choice
    probabilities are nearly step functions and the Jacobian becomes spiky.

    As in pylcm, a `scale` of None is a runtime parameter,
    `params["taste_shocks"]["scale"]`.

    """

    scale: float | None = None

    def __post_init__(self) -> None:
        if self.scale is not None and not self.scale > 0:
            raise ValueError(
                f"The taste shock scale must be positive, got {self.scale}."
            )
