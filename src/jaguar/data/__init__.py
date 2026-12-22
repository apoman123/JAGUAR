"""Data pipeline (proposal §7): LocoMan dataset, human video, Stage S
segmentation, and the reference latent bank. All torch-free (contract
INTERFACES §0.3); torch conversion is the trainer's job.
"""

from jaguar.data.human_video import (
    MOCK_LABEL,
    HumanVideoDataset,
    latent_action_pseudo_labels,
)
from jaguar.data.locoman_dataset import (
    CATEGORIES,
    TaskSpec,
    LocoManCollator,
    LocoManDataset,
    LocoManTaskRegistry,
)
from jaguar.data.reference_bank import ReferenceBank, ReferenceRecord
from jaguar.data.segmentation import (
    Segment,
    bocpd_change_points,
    cusum_change_points,
    frame_distances,
    segment_trajectories,
)
from jaguar.data.stage_s import (
    build_reference_bank_from_dataset,
    save_stage_s_outputs,
)

__all__ = [
    "CATEGORIES",
    "TaskSpec",
    "LocoManCollator",
    "LocoManDataset",
    "LocoManTaskRegistry",
    "MOCK_LABEL",
    "HumanVideoDataset",
    "latent_action_pseudo_labels",
    "ReferenceBank",
    "ReferenceRecord",
    "Segment",
    "frame_distances",
    "cusum_change_points",
    "bocpd_change_points",
    "segment_trajectories",
    "build_reference_bank_from_dataset",
    "save_stage_s_outputs",
]
