"""Evaluation stack (proposal §8).

SVP metrics (M1–M8), the Stage V validator, the LocoMan harness, and the
baselines registry — all pure numpy / torch-tolerant. Integration-finalized
exports (plan P7.5).
"""

from jaguar.eval.stage_v import (
    PREREGISTERED,
    TARGET_STATUS,
    StageValidator,
    gate_evaluation,
    r1_reference_distance_rate,
    r2_rank_test,
    r3_info_nce_accuracy,
    r4_discriminator_auc,
)
from jaguar.eval.svp_metrics import (
    latent_distance,
    m1_manifold_nn,
    m2_demo_match,
    m5_energy_calibration,
    m6_diversity_coverage,
    m7_condition_sensitivity,
    m8_progress_monotonicity,
    rank_auc,
)
from jaguar.eval.locoman_harness import (
    LocoManHarness,
    MockDynamics,
    format_leaderboard_row,
)
from jaguar.eval.baselines import BASELINES, score_drift_check, weighted_overall

__all__ = [
    "PREREGISTERED",
    "TARGET_STATUS",
    "StageValidator",
    "gate_evaluation",
    "r1_reference_distance_rate",
    "r2_rank_test",
    "r3_info_nce_accuracy",
    "r4_discriminator_auc",
    "latent_distance",
    "rank_auc",
    "m1_manifold_nn",
    "m2_demo_match",
    "m5_energy_calibration",
    "m6_diversity_coverage",
    "m7_condition_sensitivity",
    "m8_progress_monotonicity",
    "LocoManHarness",
    "MockDynamics",
    "format_leaderboard_row",
    "BASELINES",
    "score_drift_check",
    "weighted_overall",
]
