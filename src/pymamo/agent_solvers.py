"""Solvers for the problem of an agent block, and the roles EGM needs.

As in pylcm, the solver carries numerical configuration only; the roles of the
agents' names (which state is liquid wealth, which action is consumption) are
declared on the `Agents` block with a `LiquidMargin`.

"""

import dataclasses

from pymamo.grids import Grid


@dataclasses.dataclass(frozen=True, kw_only=True)
class GridSearch:
    """Grid search over every combination of the action grids.

    Requires taste shocks on the `Agents` block: they turn the choice into
    smooth choice probabilities, which makes the block differentiable.
    """


@dataclasses.dataclass(frozen=True, kw_only=True)
class EGM:
    """The endogenous grid method (Carroll 2006) for a consumption-savings block.

    One endogenous state (liquid wealth), one continuous action (consumption)
    paid from resources, and savings = resources - consumption as the
    post-decision state; see `LiquidMargin`. The Euler equation is inverted on
    the savings grid, so no choice is searched over and no taste shocks are
    needed.

    Marginal utility is the derivative of the block's `utility` with respect to
    the action. Its inverse is the block's function `inverse_marginal_utility`,
    with argument `marginal_utility`, if it defines one, and otherwise found by
    Newton's method in log consumption.
    """

    savings_grid: Grid
    """Grid of the post-decision state; its lowest point is the borrowing limit."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class LiquidMargin:
    """Names of the liquid margin of a consumption-savings block (as in pylcm)."""

    state: str
    """The endogenous state, e.g. assets."""

    action: str
    """The continuous action paid from resources, e.g. consumption."""

    resources: str
    """Function of the states: resources available for the action and savings."""

    post_decision_state: str
    """Function of `resources` and `action` only, equal to resources - action,
    e.g. savings. The state transition depends on it alone."""


Solver = GridSearch | EGM

INVERSE_MARGINAL_UTILITY = "inverse_marginal_utility"
"""Name of an agent function supplying the inverse of marginal utility to EGM."""

MARGINAL_UTILITY = "marginal_utility"
"""Argument of `inverse_marginal_utility` holding the marginal utility."""
