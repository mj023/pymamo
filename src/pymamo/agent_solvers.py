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


@dataclasses.dataclass(frozen=True, kw_only=True)
class TwoAssetEGM:
    """The two-asset endogenous grid method of Auclert, Bardoczy, Rognlie and
    Straub (2021, appendix E) for a block with a liquid and an illiquid asset;
    see `PortfolioMargin` for the roles and the budget constraint.

    Each step, given next period's marginal values of both assets: where the
    liquid asset is unconstrained, the first-order conditions give the
    illiquid choice from the ratio of the marginal values and the adjustment
    cost's derivative, then consumption, and the liquid asset from the budget
    constraint; where the liquid borrowing limit binds, the same with the
    multiplier on the limit taking the place of the liquid choice, on
    `multiplier_grid`. The envelope conditions give this period's marginal
    values. The backward variable stacks the marginal values of the illiquid
    and the liquid asset, shape (2, n_liquid, n_illiquid, n_z).
    """

    multiplier_grid: Grid
    """Values of the multiplier kappa on the liquid borrowing limit, relative
    to the marginal value of liquid assets, for the constrained step; from
    zero up to a bound that the constrained states do not exceed (SSJ use 50
    points up to 1). The order of the points does not matter."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class PortfolioMargin:
    """Names of the margins of a two-asset block (`TwoAssetEGM`). The budget
    constraint is

        action + next_<liquid> + next_<illiquid> + adjustment_cost
            = income + (1 + liquid_return) <liquid> + (1 + illiquid_return)
              <illiquid>,

    with the borrowing limits at the lowest points of the two grids, and the
    transitions next_<liquid> and next_<illiquid> the choices.
    """

    liquid: str
    """The liquid endogenous state, e.g. liquid assets b."""

    illiquid: str
    """The illiquid endogenous state, e.g. illiquid assets a."""

    action: str
    """Consumption: utility depends on it, the exogenous states and
    parameters only."""

    income: str
    """Function of the exogenous states, aggregate variables and parameters:
    income per exogenous state."""

    liquid_return: str
    """Aggregate variable or parameter: the net return on the liquid asset."""

    illiquid_return: str
    """Aggregate variable or parameter: the net return on the illiquid asset."""

    adjustment_cost: str
    """Function of next_<illiquid> and <illiquid> (and aggregate variables
    and parameters): the cost of moving between the illiquid asset with its
    return and the new illiquid position, convex in next_<illiquid>. Its
    derivatives come from JAX."""


Solver = GridSearch | EGM | TwoAssetEGM

INVERSE_MARGINAL_UTILITY = "inverse_marginal_utility"
"""Name of an agent function supplying the inverse of marginal utility to EGM."""

MARGINAL_UTILITY = "marginal_utility"
"""Argument of `inverse_marginal_utility` holding the marginal utility."""
