"""Proprioception and action encoders (proposal §4.1).

- :class:`ProprioEncoder`: shallow MLP over proprioceptive state (joint
  positions/velocities, base pose, CoM estimate from SONIC tracker internal
  state) → ``u_t``.
- :class:`ActionEncoder`: SONIC whole-body token space — 78-dim =
  64-dim motion token + 14-dim finger (full interface). The LocoMan protocol
  simplifies the hand command to binary (closed-loop linkage switch).
  Chunk granularity: H=16 tokens @ ~10 token/s = 1.6s (§4.1).
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ProprioEncoder", "ActionEncoder", "SONIC_DIM", "FINGER_DIM", "CHUNK"]

SONIC_DIM = 64
FINGER_DIM = 14
CHUNK = 16


class ProprioEncoder(nn.Module):
    """Encode proprioceptive state ``p_t`` to ``u_t`` with a shallow MLP.

    Args:
        num_joints: Joint count (29 = modified Unitree G1, LocoMan config).
        base_dim: Base pose dim (default 6: 3 position + 3 orientation).
        com_dim: CoM estimate dim (default 3).
        hidden: Hidden width.
        out_dim: Output width ``d_u``.
    """

    def __init__(
        self,
        num_joints: int = 29,
        base_dim: int = 6,
        com_dim: int = 3,
        hidden: int = 256,
        out_dim: int = 256,
    ) -> None:
        super().__init__()
        in_dim = 2 * num_joints + base_dim + com_dim
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(
        self,
        joints_pos: torch.Tensor,
        joints_vel: torch.Tensor,
        base_pose: torch.Tensor,
        com: torch.Tensor,
    ) -> torch.Tensor:
        """Encode proprioceptive state.

        Args:
            joints_pos: ``(B, num_joints)`` joint positions.
            joints_vel: ``(B, num_joints)`` joint velocities.
            base_pose: ``(B, base_dim)`` base pose.
            com: ``(B, com_dim)`` CoM estimate.

        Returns:
            ``(B, out_dim)`` proprioceptive embedding ``u_t``.
        """
        x = torch.cat([joints_pos, joints_vel, base_pose, com], dim=-1)
        return self.net(x)


class ActionEncoder(nn.Module):
    """Encode SONIC whole-body action tokens per chunk step.

    Args:
        sonic_dim: SONIC motion token width (64).
        finger_dim: Finger joint width (14) in the full 78-dim interface.
        chunk: Chunk horizon H (16 @ ~10 token/s = 1.6s).
        out_dim: Output width ``d_a``.
        locoman_binary_hand: LocoMan protocol switch — the hand command
            becomes binary (closed-loop linkage), collapsing the finger
            section to ``binary_hand_dim`` channels.
        binary_hand_dim: Binary hand command channels (default 2: L/R).
    """

    def __init__(
        self,
        sonic_dim: int = SONIC_DIM,
        finger_dim: int = FINGER_DIM,
        chunk: int = CHUNK,
        out_dim: int = 256,
        locoman_binary_hand: bool = False,
        binary_hand_dim: int = 2,
    ) -> None:
        super().__init__()
        self.sonic_dim = sonic_dim
        self.finger_dim = finger_dim
        self.chunk = chunk
        self.out_dim = out_dim
        self.locoman_binary_hand = locoman_binary_hand
        self.binary_hand_dim = binary_hand_dim
        self.action_dim = sonic_dim + (
            binary_hand_dim if locoman_binary_hand else finger_dim
        )
        self.embed = nn.Sequential(
            nn.Linear(self.action_dim, out_dim), nn.LayerNorm(out_dim)
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """Embed per-step action tokens of a chunk.

        Args:
            actions: ``(B, H, action_dim)`` token chunk.

        Returns:
            ``(B, H, out_dim)`` embeddings.
        """
        return self.embed(actions)
