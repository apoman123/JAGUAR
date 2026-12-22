"""Training stages (proposal §7): Stage A/B/C/D (LGD + RAG) / E.

Each stage module exposes ``stage_X_run(cfg, mock=False, **overrides)``.
All modules import torch-free (lazy torch inside functions, INTERFACES
§0.3); *executing* a stage requires torch (server-side). Exports
finalized at integration (plan P6.8).
"""

from jaguar.training.common import BaseTrainer
from jaguar.training.stage_a_encoder import stage_a_run
from jaguar.training.stage_b_latent_actions import stage_b_run
from jaguar.training.stage_c_j1 import stage_c_run
from jaguar.training.stage_d_lgd import stage_d_lgd_run
from jaguar.training.stage_d_rag import stage_d_rag_run
from jaguar.training.stage_e_self_improve import stage_e_run

__all__ = [
    "BaseTrainer",
    "stage_a_run",
    "stage_b_run",
    "stage_c_run",
    "stage_d_lgd_run",
    "stage_d_rag_run",
    "stage_e_run",
]
