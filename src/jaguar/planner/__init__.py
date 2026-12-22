"""JAGUAR planning stack (proposal §4.4, §4.8, §5.4).

All modules are pure numpy / torch-free by contract (INTERFACES §0.3), so
eager exports are safe everywhere. Integration-finalized (plan P3.4).
"""

from jaguar.planner.adaptive_planner import (
    AdaptiveDualSpeedPlanner,
    PlanResult,
    gate_predicate,
)
from jaguar.planner.cem import WarmStartCEML2
from jaguar.planner.verify_repair import LatentProgressMonitor, VerifyRepairLoop

__all__ = [
    "AdaptiveDualSpeedPlanner",
    "PlanResult",
    "gate_predicate",
    "WarmStartCEML2",
    "VerifyRepairLoop",
    "LatentProgressMonitor",
]
