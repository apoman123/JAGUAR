"""Data pipeline (proposal §7): Stage S segmentation + reference latent bank.

Note: ``locoman_dataset`` (P5.1) and ``human_video`` (P5.4) land in a later
batch; this package currently exports the pure-numpy Stage S modules so the
segmentation/reference logic is testable without torch or datasets.
"""

from jaguar.data.reference_bank import ReferenceBank, ReferenceRecord
from jaguar.data.segmentation import (
    Segment,
    bocpd_change_points,
    cusum_change_points,
    frame_distances,
    segment_trajectories,
)

__all__ = [
    "Segment",
    "frame_distances",
    "cusum_change_points",
    "bocpd_change_points",
    "segment_trajectories",
    "ReferenceBank",
    "ReferenceRecord",
]
