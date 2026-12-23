"""Backward-compatible shim for the representation encoders (INTERFACES §6.1).

W4 refactor moved :class:`ProprioEncoder` / :class:`ActionEncoder` into
:mod:`jaguar.modeling.modeling_encoders` (transformers-style
``PreTrainedModel`` + config-first construction, INTERFACES §6.2–§6.3), and
the canonical action-space constants into torch-free :mod:`jaguar.constants`
(INTERFACES §7.4). This module only re-exports them so pre-refactor import
sites keep working::

    from jaguar.representation.encoders import ActionEncoder, SONIC_DIM  # OK
    from jaguar.representation import ProprioEncoder                    # OK

The module was torch-gated before the refactor (module-level ``torch``
import) and stays torch-gated — no regression for torch-free consumers,
which use :mod:`jaguar.constants` (or their own local constants, e.g.
``training/stage_b_latent_actions.py``) instead.

New code should import from the canonical locations:

- ``jaguar.modeling.modeling_encoders`` — encoder classes;
- ``jaguar.constants`` — SONIC_DIM / FINGER_DIM / ACTION_DIM / CHUNK /
  BINARY_HAND_DIM / BINARY_ACTION_DIM.

Construction note: the migrated classes are config-first
(``ProprioEncoder(JaguarProprioEncoderConfig(...))``) but still accept
legacy keyword arguments (``ProprioEncoder(num_joints=29, ...)``) for
backward compatibility — ``training/stage_c_j1.py`` relies on the latter.
"""

from __future__ import annotations

import torch  # noqa: F401  (torch-gated module, preserved from pre-refactor)

from jaguar.constants import CHUNK, FINGER_DIM, SONIC_DIM
from jaguar.modeling.modeling_encoders import ActionEncoder, ProprioEncoder

__all__ = [
    "ProprioEncoder",
    "ActionEncoder",
    "SONIC_DIM",
    "FINGER_DIM",
    "CHUNK",
]