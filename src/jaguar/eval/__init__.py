"""Evaluation stack (proposal §8).

SVP metrics (M1–M8) and the Stage V validator are pure numpy and exported
here. The LocoMan harness + baselines registry (plan P7.3/P7.4) land with
Wave 2 — their exports are added at final integration.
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
]

# TODO(Wave 2 / final integration): export LocoManHarness + BASELINES +
# score_drift_check once eval/locoman_harness.py and eval/baselines.py land.
