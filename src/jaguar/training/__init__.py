"""Training stages (proposal §7): Stage A/B/C/D (LGD + RAG) / E.

Each stage module exposes ``stage_X_run(cfg, mock=False, **overrides)``;
exports are finalized during integration. Import stage modules directly,
e.g. ``from jaguar.training.stage_c_j1 import stage_c_run``.
"""
