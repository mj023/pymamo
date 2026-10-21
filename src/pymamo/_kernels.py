"""The agent kernel for each solver."""

from pymamo._agents import AgentKernel
from pymamo._egm import EGMKernel
from pymamo._two_asset import TwoAssetKernel
from pymamo.agent_solvers import EGM, TwoAssetEGM
from pymamo.agents import Agents


def make_kernel(agents: Agents) -> AgentKernel:
    """The kernel for the block's solver."""
    if isinstance(agents.solver, EGM):
        return EGMKernel(agents)
    if isinstance(agents.solver, TwoAssetEGM):
        return TwoAssetKernel(agents)
    return AgentKernel(agents)
