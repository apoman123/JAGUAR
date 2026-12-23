"""Data pipeline (proposal §7): HF-datasets-format LocoMan/human-video
datasets, Stage S segmentation, and the reference latent bank (INTERFACES
§7). All modules are torch-free (contract §0.3); torch conversion is the
trainer's job.
"""

from jaguar.data.human_video import (
    MOCK_LABEL,
    HumanVideoDataset,
    build_synthetic_human_video,
    human_video_features,
    latent_action_pseudo_labels,
)
from jaguar.data.locoman_dataset import (
    LOCOMAN_HUB_ID,
    CATEGORIES,
    TaskSpec,
    LocoManCollator,
    LocoManDataset,
    LocoManMappingError,
    LocoManTaskRegistry,
    build_synthetic_locoman,
    load_locoman,
    locoman_features,
    map_g1_real_columns,
    map_lerobot_v21_columns,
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
    "LOCOMAN_HUB_ID",
    "CATEGORIES",
    "MOCK_LABEL",
    "Segment",
    "TaskSpec",
    "ReferenceBank",
    "ReferenceRecord",
    "LocoManCollator",
    "LocoManDataset",
    "LocoManMappingError",
    "LocoManTaskRegistry",
    "HumanVideoDataset",
    "bocpd_change_points",
    "build_synthetic_human_video",
    "build_synthetic_locoman",
    "build_reference_bank_from_dataset",
    "cusum_change_points",
    "frame_distances",
    "human_video_features",
    "latent_action_pseudo_labels",
    "load_locoman",
    "locoman_features",
    "map_g1_real_columns",
    "map_lerobot_v21_columns",
    "save_stage_s_outputs",
    "segment_trajectories",
]
