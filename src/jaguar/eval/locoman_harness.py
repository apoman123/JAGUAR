"""LocoMan-Base evaluation harness (proposal §8.1–§8.6; plan P7.3).

Protocol: 36 tasks × 20 fixed initial scenes = 720 trials per method
(LocoMan-Base). Scoring (§8.1): subgoal achievement = latent energy
criterion (A1 hypothesis τ — 【目標】placeholder pending pilot
calibration); Long-Horizon tasks receive partial credit by subgoal
completion ratio. Scores are on the 0–100 scale to match the §8.2
leaderboard. Aggregation: per-category mean → Overall (Base has 6 tasks
per category, so the equal-weight category mean equals the task mean).

Low-level interface: mock = deterministic synthetic dynamics (labeled
MOCK — pipeline check only, not research results); real = Isaac Sim/G1
adapter (TODO server — §8.4; raises a clear error until wired).

Policy protocol (matches scripts/run_eval_locoman.py):
    policy.reset(trial)        # once per trial
    action = policy.step(obs)  # per subgoal chunk
    # action: (T, D) array-like — (16, 78) expected; shapes are recorded
    # in diagnostics. Mock dynamics is action-independent by design.

Future M3/M4 note: ``score_trial`` is structured so a GFS-reach /
sim-render checker (eval/svp_metrics.py stubs) can plug in per trial
without changing the protocol loop.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from jaguar.data.locoman_dataset import CATEGORIES, LocoManTaskRegistry
from jaguar.modeling.modeling_energy import spatial_energy_np

__all__ = [
    "MOCK_LABEL",
    "LocoManHarness",
    "MockDynamics",
    "SubgoalOutcome",
    "format_leaderboard_row",
]

MOCK_LABEL = "MOCK — pipeline check only, not research results"

# Per-category mock energy scales (arbitrary MOCK constants — they spread
# success rates across categories so aggregation/partial-credit paths are
# exercised; NOT research results). With tau=1.0 and E|N(0,s)|≈0.8·s:
# lower_body≈0.40, upper_body≈0.72, whole_body≈0.88 (mostly succeed);
# postural≈1.28, bimanual≈1.04, long_horizon≈1.44 (mostly fail/borderline).
_MOCK_CATEGORY_SCALES = {
    "lower_body": 0.5,
    "upper_body": 0.9,
    "postural": 1.6,
    "whole_body": 1.1,
    "bimanual": 1.3,
    "long_horizon": 1.8,
}


@dataclass
class SubgoalOutcome:
    """One subgoal's mock execution result.

    Attributes:
        subgoal_index: Zero-based subgoal position within the trial.
        energy: Latent energy value (Prop 0 global L1 criterion).
        success: ``energy < tau``.
    """

    subgoal_index: int
    energy: float
    success: bool


class MockDynamics:
    """Deterministic synthetic dynamics for pipeline checks (MOCK).

    Generates seeded pred/goal latent pairs per (seed, trial_id, subgoal);
    energy is computed through :func:`spatial_energy_np` (Prop 0 global
    L1, uniform single region); success when ``energy < tau``.
    Action-independent by design — the point is exercising
    enumeration/scoring/aggregation, not policy quality.
    """

    def __init__(
        self,
        seed: int = 0,
        tau: float = 1.0,
        patch_dim: int = 8,
        num_patches: int = 4,
    ):
        """Initialize the mock dynamics.

        Args:
            seed: RNG seed (Spawn-derived per trial/subgoal).
            tau: Subgoal achievement energy threshold — 【目標】placeholder.
            patch_dim: Latent patch dimension for synthetic pairs.
            num_patches: Number of synthetic patches.
        """
        self._seed = int(seed)
        self._tau = float(tau)
        self._patch_dim = int(patch_dim)
        self._num_patches = int(num_patches)

    def run_subgoal(self, trial: dict, subgoal_index: int) -> SubgoalOutcome:
        """Simulate one subgoal execution and score it by the energy criterion.

        Args:
            trial: Trial dict (uses ``trial_id`` and ``category``).
            subgoal_index: Zero-based subgoal position.

        Returns:
            :class:`SubgoalOutcome` with finite energy and threshold verdict.
        """
        seq = np.random.SeedSequence(
            [
                self._seed,
                zlib.crc32(str(trial["trial_id"]).encode()),
                int(subgoal_index),
            ]
        )
        rng = np.random.default_rng(seq)
        scale = _MOCK_CATEGORY_SCALES.get(trial.get("category", ""), 0.9)
        goal = rng.normal(size=(self._num_patches, self._patch_dim))
        pred = goal + rng.normal(scale=scale, size=(self._num_patches, self._patch_dim))
        energy = float(
            spatial_energy_np(
                pred,
                goal,
                np.ones((1, self._num_patches)),
                lam=0.0,
                mu=0.0,
                nu=0.0,
            )
        )
        return SubgoalOutcome(
            subgoal_index=int(subgoal_index),
            energy=energy,
            success=bool(energy < self._tau),
        )


class LocoManHarness:
    """720-trial LocoMan-Base protocol driver (proposal §8.1).

    Args:
        registry: Task registry; defaults to :class:`LocoManTaskRegistry`.
        n_scenes: Fixed initial scenes per task (LocoMan-Base: 20).
        mock_dynamics: True = deterministic synthetic dynamics (MOCK);
            False = real Isaac Sim/G1 adapter (TODO server — raises).
        seed: RNG seed for the mock dynamics.
        tau_energy: Subgoal achievement energy threshold — 【目標】
            placeholder pending pilot calibration (§8.11 discipline).
        long_horizon_subgoals: Subgoal count for Long-Horizon tasks (mock
            convention; the real count comes from release metadata —
            Risk R3 server TODO).
        dynamics: Pre-built :class:`MockDynamics` override (testability).
    """

    def __init__(
        self,
        registry: Optional[Any] = None,
        n_scenes: int = 20,
        mock_dynamics: bool = True,
        seed: int = 0,
        tau_energy: float = 1.0,
        long_horizon_subgoals: int = 4,
        dynamics: Optional[MockDynamics] = None,
    ):
        self._registry = registry if registry is not None else LocoManTaskRegistry()
        self._n_scenes = int(n_scenes)
        self._mock = bool(mock_dynamics)
        self._tau = float(tau_energy)
        self._lh_subgoals = int(long_horizon_subgoals)
        if dynamics is not None:
            self._dynamics: Optional[MockDynamics] = dynamics
        elif self._mock:
            self._dynamics = MockDynamics(seed=seed, tau=self._tau)
        else:
            self._dynamics = None

    def trials(self) -> list:
        """Enumerate the 720-trial protocol (36 tasks × n_scenes).

        Returns:
            List of trial dicts with trial_id/task_id/category/scene_id/
            instruction/n_subgoals.
        """
        out = []
        for task in self._registry.harness_tasks():
            n_sub = self._lh_subgoals if task.category == "long_horizon" else 1
            for scene in range(self._n_scenes):
                out.append(
                    {
                        "trial_id": f"{task.task_id}_s{scene:02d}",
                        "task_id": task.task_id,
                        "category": task.category,
                        "scene_id": f"scene_{scene:02d}",
                        "instruction": task.instruction,
                        "n_subgoals": n_sub,
                    }
                )
        return out

    def score_trial(self, policy: Any, trial: dict) -> dict:
        """Drive one trial through the policy protocol and score it.

        Args:
            policy: Object with ``reset(trial)`` and ``step(obs)``.
            trial: Trial dict from :meth:`trials`.

        Returns:
            Per-trial result dict: score (0–100), subgoal counts, energies,
            action shapes, mock flag.

        Raises:
            NotImplementedError: When real dynamics are requested but the
                Isaac Sim/G1 adapter is not wired (§8.4 server TODO).
        """
        if self._dynamics is None:
            raise NotImplementedError(
                "real dynamics = Isaac Sim/G1 adapter TODO server (§8.4): "
                "wire SONIC 1.1 execution + fixed-scene resets + real "
                "subgoal detectors here; the mock path is the only locally "
                "runnable one"
            )
        policy.reset(trial)
        obs = {
            "trial": trial,
            "subgoal_index": 0,
            "n_subgoals": trial["n_subgoals"],
            "observation": {"synthetic": True},
        }
        energies: list = []
        shapes: list = []
        n_success = 0
        for idx in range(trial["n_subgoals"]):
            obs["subgoal_index"] = idx
            action = np.asarray(policy.step(obs))
            shapes.append(tuple(action.shape))
            outcome = self._dynamics.run_subgoal(trial, idx)
            energies.append(outcome.energy)
            n_success += int(outcome.success)
            obs["observation"] = {"synthetic": True, "last_energy": outcome.energy}
        score = 100.0 * n_success / max(1, int(trial["n_subgoals"]))
        return {
            "trial_id": trial["trial_id"],
            "task_id": trial["task_id"],
            "category": trial["category"],
            "scene_id": trial["scene_id"],
            "score": float(score),
            "n_subgoals": int(trial["n_subgoals"]),
            "n_success": n_success,
            "energies": energies,
            "action_shapes": shapes,
            "mock": self._mock,
        }

    def run_method(self, policy: Any, trials: Optional[list] = None) -> dict:
        """Run a full method evaluation and aggregate scores.

        Args:
            policy: Protocol object (reset/step) per module docstring.
            trials: Optional pre-enumerated trials; defaults to
                :meth:`trials`.

        Returns:
            Dict with ``overall`` (0–100), ``per_category`` (6 categories),
            ``n_trials``, per-trial ``results``, ``tau_energy``, ``mock``,
            and ``label`` (MOCK marker when synthetic).
        """
        trial_list = trials if trials is not None else self.trials()
        results = [self.score_trial(policy, t) for t in trial_list]
        per_category = {}
        for cat in CATEGORIES:
            cat_scores = [r["score"] for r in results if r["category"] == cat]
            per_category[cat] = (
                float(np.mean(cat_scores)) if cat_scores else float("nan")
            )
        present = [v for v in per_category.values() if not np.isnan(v)]
        overall = float(np.mean(present)) if present else float("nan")
        return {
            "overall": overall,
            "per_category": per_category,
            "n_trials": len(results),
            "results": results,
            "tau_energy": self._tau,
            "mock": self._mock,
            "label": MOCK_LABEL if self._mock else None,
        }


def format_leaderboard_row(method: str, scores: dict) -> str:
    """Format one leaderboard line (method + 6 category columns + Overall).

    Column order follows the registry's canonical ``CATEGORIES`` order
    (lower_body, upper_body, postural, whole_body, bimanual, long_horizon)
    — note this differs from the §8.2 paper-table column order.

    Args:
        method: Method name (e.g. ``"jaguar"`` or a baseline key).
        scores: Output dict of :meth:`LocoManHarness.run_method`.

    Returns:
        Markdown table row matching the §8.2 column layout.
    """
    cells = " | ".join(f"{scores['per_category'][c]:.2f}" for c in CATEGORIES)
    return f"| {method} | {cells} | {scores['overall']:.2f} |"
