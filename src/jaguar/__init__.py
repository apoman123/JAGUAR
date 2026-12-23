"""JAGUAR: JEPA-Augmented Goal-conditioned Unified Action Reasoning.

Implementation of the humanoid loco-manipulation proposal (v0.14):
three-layer System 2/1/0 stack with JEPA latent goal planning,
adaptive dual-speed planning, LGD/RAG training, and Stage V validation.

Module map (proposal sections in parentheses):
- ``representation``: frozen V-JEPA 2.1 encoder + proprio/action encoders (§4.1).
- ``modeling``: transformers-style PreTrainedModel components + configs —
  predictor (J1-A), energy (J1-B, torch-tolerant), flow policy (J1-C), LGF +
  grounding + feasibility heads (J2/J0), RAG-5 discriminator, encoders
  (§4.2–§4.8, §5.2–§5.8; INTERFACES §6).
- ``planner``: adaptive dual-speed planner, warm-start CEM-L2, Verify–Repair (§4.4, §4.8).
- ``tta``: gated test-time adaptation + advantage distillation (§4.5, §4.6).
- ``data``: HF-datasets-format LocoMan/human-video datasets, Stage S
  segmentation, reference bank (§7 Stage S; INTERFACES §7).
- ``training``: Stages A/B/C/D(LGD+RAG)/E (§7).
- ``eval``: LocoMan harness, Stage V validation, SVP metrics M1–M8 (§8).
"""

__version__ = "0.1.0"
