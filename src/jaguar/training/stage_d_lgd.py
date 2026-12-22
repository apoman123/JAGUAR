"""Stage D-LGD: decomposer training, three phases (proposal §7.1, plan P6.5).

LGD — Latent-Grounded Decomposition — trains the J2 decomposer (VLM
seq2seq: instruction + observation → s_1..s_N + grounding) through the
three-phase schedule of proposal §7.1:

* **LGD-1 reference SFT** — standard seq2seq supervision on the Stage S
  reference decompositions (:class:`jaguar.data.reference_bank.ReferenceBank`).
  ``lgd.vlm.model = null`` → MOCK small transformer (torch-gated); the real
  Qwen2.5-VL path is an adapter point that raises a clear error (TODO server).
* **LGD-2 adversarial preference (DPO)** — six synthetic corruption
  generators (proposal §7.1): four text-level corruptions
  (``shuffle`` / ``merge`` / ``over_split`` / ``object_swap`` — torch-free,
  locally testable) plus two JEPA-native latent corruptions
  (``latent_inconsistent`` — boundaries re-cut at low-change statistics via
  :mod:`jaguar.data.segmentation`; ``unreachable`` — sub-goal with excessive
  predictor energy via an injected energy callback). Both latent corruptions
  are pluggable (callable injection). Loss = DPO (§7.1 formula) with
  ``rag.beta_dpo``.
* **LGD-3 execution-grounded advantage-conditioned RL** — reward assembly
  ``r = r_task + Σ_i w_i·ΔE_i − penalty_chain_length·chain_len
  − penalty_repair_count·repairs`` (config ``lgd.reward.*``; per-boundary
  energy differences as dense per-sub-task credit, proposal §7.1 / N6).
  Advantage assembly reuses :func:`jaguar.tta.advantage_distill.assemble_advantage`
  and :func:`jaguar.tta.advantage_distill.recap_weights` (RECAP-style
  advantage conditioning, §5.6). ``repair_count`` is read from
  :class:`jaguar.planner.verify_repair.VerifyRepairLoop` output (§4.9).
  Rollout collection is a sim hook (TODO server: Isaac Sim / LocoMan
  harness, §8.1); mock transitions are provided for smoke runs.

Torch discipline (INTERFACES §0.3): this module imports **without torch**;
``import torch`` happens only inside the training-phase helpers. Corruption
generators, DPO loss (numpy mirror), reward assembly, tokenizer and data
plumbing are pure numpy/python and tested locally.

Honesty (INTERFACES §0.5): mock outputs carry
``MOCK_LABEL``; ``lgd.reward.*`` weights are 【目標】 placeholders pending
pilot calibration (proposal §8.11) and must never be reported as achieved.
"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from jaguar.data.reference_bank import ReferenceBank, ReferenceRecord
from jaguar.data.segmentation import cusum_change_points, frame_distances
from jaguar.tta.advantage_distill import assemble_advantage, recap_weights
from jaguar.utils import MetricsLogger, save_checkpoint, set_seed

__all__ = [
    "MOCK_LABEL",
    "CORRUPTION_NAMES",
    "TEXT_CORRUPTIONS",
    "LATENT_CORRUPTIONS",
    "DecompositionSample",
    "SFTExample",
    "DPOPair",
    "render_decomposition",
    "build_synthetic_reference_bank",
    "proxy_stream_from_records",
    "build_decomposition_samples",
    "build_sft_dataset",
    "SimpleWordTokenizer",
    "corrupt_shuffle",
    "corrupt_merge",
    "corrupt_over_split",
    "corrupt_object_swap",
    "corrupt_latent_inconsistent",
    "corrupt_unreachable",
    "CORRUPTIONS",
    "apply_corruption",
    "build_corruptors",
    "build_dpo_pairs",
    "dpo_loss_np",
    "dpo_loss_torch",
    "load_real_vlm",
    "build_mock_vlm",
    "build_decomposer_vlm",
    "assemble_lgd3_reward",
    "lgd3_recap_weights",
    "mock_verify_repair_loop",
    "collect_mock_rollouts",
    "prepare_lgd_data",
    "stage_d_lgd_run",
]

logger = logging.getLogger(__name__)

MOCK_LABEL = "MOCK — pipeline check only, not research results"

#: The six LGD-2 corruption names (proposal §7.1; configs/stage_d_lgd.yaml
#: ``lgd.corruptions``). Order follows the proposal's numbered list.
TEXT_CORRUPTIONS: Tuple[str, ...] = (
    "shuffle",
    "merge",
    "over_split",
    "object_swap",
)
LATENT_CORRUPTIONS: Tuple[str, ...] = (
    "latent_inconsistent",
    "unreachable",
)
CORRUPTION_NAMES: Tuple[str, ...] = TEXT_CORRUPTIONS + LATENT_CORRUPTIONS

#: Stopwords for the text-level noun heuristics (object_swap / unreachable).
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "then", "to", "up", "down", "on", "in",
        "of", "into", "onto", "with", "it", "its", "for", "from", "at",
        "by", "is", "are", "be", "place", "put", "move", "pick", "wipe",
        "grasp", "close", "open", "stack", "clean", "lift", "carry",
        "drop", "reach", "toward",
    }
)

# Synthetic LGD-1/2 smoke instructions (MOCK): three clauses each so the
# template namer yields one sub-task per segmented segment, and the clauses
# share scene-object nouns (cup/table/plate/...) for the text corruptions.
_SYNTH_INSTRUCTIONS: Tuple[str, ...] = (
    "pick up the red cup, wipe the wooden table, and place the cup on the blue plate",
    "move the bottle to the shelf, close the drawer, and stack the books",
    "grasp the towel, clean the counter, and put the towel on the rack",
    "lift the box, carry the box to the desk, and drop the box down",
)


# ---------------------------------------------------------------------------
# config / environment helpers (torch-free)
# ---------------------------------------------------------------------------


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    """Read a dotted config key from Config-like objects or plain dicts.

    Supports :class:`jaguar.config.Config` dotted ``get``, a flat dict
    carrying the literal dotted key, and a nested dict
    ``{"<namespace>": {"<key>": ...}}`` (mirrors ``jaguar.planner.verify_repair``).

    Args:
        cfg: Config object / nested dict / flat dotted dict / ``None``.
        key: Dotted key, e.g. ``"rag.beta_dpo"``.
        default: Value returned when the key is absent everywhere.

    Returns:
        Resolved value or ``default``.
    """
    if cfg is None:
        return default
    get = getattr(cfg, "get", None)
    if callable(get):
        try:
            val = get(key, None)
        except TypeError:  # pragma: no cover — exotic get signatures
            val = None
        if val is not None:
            return val
    if isinstance(cfg, dict):
        # full dotted traversal over nested plain dicts (also accepts a
        # flat dict carrying the literal dotted key)
        node: Any = cfg
        if key in node:
            return node[key]
        for part in key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node
    return default


def _import_torch() -> Any:
    """Lazily import torch, raising a clear error when it is absent.

    Returns:
        The ``torch`` module.

    Raises:
        RuntimeError: If torch is not installed (server-side training path;
            the pure-logic helpers of this module stay torch-free, §0.3).
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server-only path
        raise RuntimeError(
            "torch is required for the LGD training phases (server-side); "
            "corruption generators / DPO loss / reward assembly in this "
            "module are torch-free (INTERFACES §0.3)"
        ) from exc
    return torch


def _try_base_trainer() -> Any:
    """Lazily import the sibling ``BaseTrainer`` (``training/common.py``).

    ``training/common.py`` (owner H) is developed in parallel and may not
    exist yet; this module must not depend on it (INTERFACES §0.1). The
    import is lazy and failure-tolerant: availability is only *reported* in
    the run summary; the phase loops below run a minimal internal trainer
    until the BaseTrainer API is frozen (TODO integration).

    Returns:
        The ``BaseTrainer`` class, or ``None`` when unavailable.
    """
    try:
        from jaguar.training.common import BaseTrainer  # sibling H (lazy)

        return BaseTrainer
    except ImportError:
        return None


def _apply_overrides(cfg: Any, overrides: Mapping[str, Any]) -> Any:
    """Apply ``**overrides`` (dotted keys) onto ``cfg`` in place.

    Args:
        cfg: :class:`jaguar.config.Config` or plain nested dict.
        overrides: Dotted-key overrides, e.g. ``{"training.epochs": 2}``.

    Returns:
        The same ``cfg`` object (mutated).
    """
    if not overrides:
        return cfg
    setter = getattr(cfg, "set", None)
    if callable(setter):
        for key, value in overrides.items():
            setter(key, value)
        return cfg
    if isinstance(cfg, dict):
        for key, value in overrides.items():
            node: Any = cfg
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
    return cfg


# ---------------------------------------------------------------------------
# data structures (torch-free)
# ---------------------------------------------------------------------------


@dataclass
class DecompositionSample:
    """One trajectory-level decomposition example (proposal §7.1 LGD).

    Attributes:
        trajectory_id: Source trajectory identifier.
        task_id: LocoMan task identifier.
        scene_id: Scene identifier.
        instruction: Task instruction ``ℓ`` (SFT/LGD-2 prompt side).
        steps: Sub-task texts ``s_1..s_N`` (target side).
        boundaries: Frame boundary indices per step end (``end`` of each
            segment); required by :func:`corrupt_latent_inconsistent`.
        z_stream: ``(T, P, d)`` latent stream of the trajectory (real Stage S
            encodings or the deterministic interpolation proxy from
            :func:`proxy_stream_from_records`); required by
            :func:`corrupt_latent_inconsistent`.
        goals: Per-step reference goal latents ``(P, d)`` (``z*_i``,
            §7 Stage S); used by :func:`corrupt_unreachable`.
    """

    trajectory_id: str
    task_id: str
    instruction: str
    steps: List[str]
    scene_id: str = ""
    boundaries: Optional[List[int]] = None
    z_stream: Optional[np.ndarray] = None
    goals: Optional[List[np.ndarray]] = None

    def with_steps(self, steps: Sequence[str]) -> "DecompositionSample":
        """Return a copy with replaced ``steps`` (corruption helper).

        Args:
            steps: New sub-task text list.

        Returns:
            New :class:`DecompositionSample` sharing other fields.
        """
        return replace(self, steps=list(steps))


@dataclass
class SFTExample:
    """One LGD-1 reference-SFT seq2seq example (§7.1 LGD-1).

    Attributes:
        sample_id: Identifies the source trajectory.
        instruction_text: Prompt side (instruction [+ optional observation]).
        target_text: Target side — the rendered reference decomposition
            ``s_1; s_2; ...; s_N``.
    """

    sample_id: str
    instruction_text: str
    target_text: str


@dataclass
class DPOPair:
    """One LGD-2 preference pair ``(y+, y−)`` given prompt ``x`` (§7.1).

    Attributes:
        sample_id: Source trajectory identifier.
        corruption: Name of the corruption generator that produced ``y−``.
        prompt_text: Condition ``x`` (instruction text).
        chosen_text: ``y+`` — the reference decomposition rendering.
        rejected_text: ``y−`` — the corrupted rendering.
    """

    sample_id: str
    corruption: str
    prompt_text: str
    chosen_text: str
    rejected_text: str


def render_decomposition(steps: Sequence[str], sep: str = "; ") -> str:
    """Render a sub-task list as the seq2seq target text (§7.1 LGD-1 output).

    Args:
        steps: Sub-task texts ``s_1..s_N``.
        sep: Separator between sub-tasks.

    Returns:
        ``"s_1{sep}s_2{sep}...{sep}s_N"``.
    """
    return sep.join(s.strip() for s in steps if s.strip())


# ---------------------------------------------------------------------------
# synthetic reference bank + sample building (torch-free)
# ---------------------------------------------------------------------------


def _make_clause_namer() -> Callable[[np.ndarray, str], str]:
    """Build a deterministic template namer for the synthetic bank (MOCK).

    Splits the instruction on commas / ``and`` into clauses and returns the
    ``i``-th clause for the ``i``-th call per instruction (cycling), so each
    segmented sub-task receives one clause text with scene-object nouns.

    Returns:
        A ``ReferenceBank.build``-compatible ``vlm_namer``.
    """
    counters: Dict[str, int] = {}

    def namer(_z_seg: np.ndarray, instruction: str) -> str:
        clauses = [c.strip() for c in re.split(r",|\band\b", instruction) if c.strip()]
        if not clauses:
            clauses = [instruction]
        idx = counters.get(instruction, 0)
        counters[instruction] = idx + 1
        return clauses[idx % len(clauses)]

    return namer


def build_synthetic_reference_bank(
    seed: int = 0,
    n_traj: int = 4,
    n_seg: int = 3,
    frames_per_seg: int = 12,
    P: int = 4,
    d: int = 8,
) -> Tuple[ReferenceBank, Dict[str, str]]:
    """Build a deterministic synthetic reference bank for LGD smoke runs (MOCK).

    Piecewise-constant latent regimes with per-segment noise give the change
    -point statistics something to detect; segment texts come from the
    template clause namer over :data:`_SYNTH_INSTRUCTIONS`.

    Args:
        seed: RNG seed (deterministic regimes).
        n_traj: Number of synthetic trajectories.
        n_seg: Segments (sub-tasks) per trajectory.
        frames_per_seg: Frames per segment.
        P: Patch count per frame.
        d: Feature dimension.

    Returns:
        ``(bank, instructions)`` — the built :class:`ReferenceBank` and a
        ``{trajectory_id: instruction}`` mapping (the bank records do not
        carry the instruction; LGD-1 needs it for the prompt side).
    """
    rng = np.random.default_rng(seed)
    z_streams: Dict[str, np.ndarray] = {}
    segments: Dict[str, List[Tuple[int, int]]] = {}
    metas: Dict[str, dict] = {}
    instructions: Dict[str, str] = {}
    for ti in range(n_traj):
        tid = f"traj_{ti}"
        instruction = _SYNTH_INSTRUCTIONS[ti % len(_SYNTH_INSTRUCTIONS)]
        instructions[tid] = instruction
        T = n_seg * frames_per_seg
        z = np.zeros((T, P, d), dtype=np.float64)
        seg_list: List[Tuple[int, int]] = []
        for si in range(n_seg):
            regime = rng.normal(size=(P, d))  # per-segment latent regime
            lo = si * frames_per_seg
            hi = lo + frames_per_seg
            z[lo:hi] = regime + 0.02 * rng.normal(size=(frames_per_seg, P, d))
            seg_list.append((lo, hi))
        z_streams[tid] = z
        segments[tid] = seg_list
        metas[tid] = {
            "task_id": f"task_{ti % 3}",
            "scene_id": f"scene_{ti % 2}",
            "instruction": instruction,
        }
    bank = ReferenceBank.build(z_streams, segments, metas, vlm_namer=_make_clause_namer())
    return bank, instructions


def proxy_stream_from_records(records: Sequence[ReferenceRecord]) -> np.ndarray:
    """Interpolate a per-trajectory latent stream proxy from bank records.

    Bank records (and their ``.npz`` persistence) store only ``z_context``
    (segment start) and ``z_boundary`` (segment end); the full ``(T, P, d)``
    stream lives server-side (Stage S encoder outputs, TODO server). For the
    latent corruptions we reconstruct a deterministic proxy: linear
    interpolation between ``z_context`` and ``z_boundary`` inside each
    segment. ``z[end-1] == z_boundary`` holds exactly, keeping boundary
    statistics consistent with the reference goals.

    Args:
        records: Records of ONE trajectory (any order; sorted internally).

    Returns:
        ``(T, P, d)`` float64 proxy stream, ``T = max(end)``.

    Raises:
        ValueError: On an empty record list.
    """
    if not records:
        raise ValueError("proxy_stream_from_records needs at least one record")
    ordered = sorted(records, key=lambda r: r.subtask_index)
    T = max(r.end for r in ordered)
    P, d = np.asarray(ordered[0].z_context).shape
    z = np.zeros((T, P, d), dtype=np.float64)
    for r in ordered:
        n = int(r.end) - int(r.start)
        zc = np.asarray(r.z_context, dtype=np.float64)
        zb = np.asarray(r.z_boundary, dtype=np.float64)
        for k in range(n):
            alpha = k / max(n - 1, 1)
            z[int(r.start) + k] = zc + alpha * (zb - zc)
    return z


def _extract_instruction(records: Sequence[ReferenceRecord]) -> Optional[str]:
    """Recover the instruction from a ``vlm_namer=None`` template bank.

    The Stage S fallback namer writes ``"subtask {i+1}: {instruction}"``;
    when that template is present the instruction is parsed back out.

    Args:
        records: Records of one trajectory (sub-task order irrelevant).

    Returns:
        The parsed instruction, or ``None`` when the template is absent.
    """
    for r in records:
        m = re.match(r"^subtask\s+\d+\s*:\s*(.+)$", r.subtask_text.strip())
        if m:
            return m.group(1).strip()
    return None


def build_decomposition_samples(
    bank: ReferenceBank,
    instructions: Optional[Mapping[str, str]] = None,
    z_streams: Optional[Mapping[str, np.ndarray]] = None,
) -> List[DecompositionSample]:
    """Group bank records per trajectory into :class:`DecompositionSample`s.

    Instruction resolution order: explicit ``instructions`` mapping →
    ``"subtask N: ..."`` template parsing → ``task_id`` fallback (degraded
    prompt for banks loaded from ``.npz``, which do not persist the
    instruction — TODO server: persist instructions in the bank format).

    Args:
        bank: Stage S reference bank.
        instructions: Optional ``{trajectory_id: instruction}`` mapping.
        z_streams: Optional real ``{trajectory_id: (T, P, d)}`` streams; when
            absent, :func:`proxy_stream_from_records` builds the proxy.

    Returns:
        One sample per trajectory (records sorted by ``subtask_index``).
    """
    by_traj: Dict[str, List[ReferenceRecord]] = {}
    for r in bank.records:
        by_traj.setdefault(r.trajectory_id, []).append(r)
    samples: List[DecompositionSample] = []
    for tid, records in by_traj.items():
        ordered = sorted(records, key=lambda r: r.subtask_index)
        first = ordered[0]
        instruction = None
        if instructions is not None and tid in instructions:
            instruction = instructions[tid]
        if instruction is None:
            instruction = _extract_instruction(ordered)
        if instruction is None:
            instruction = first.task_id  # degraded fallback (documented)
        if z_streams is not None and tid in z_streams:
            z = np.asarray(z_streams[tid])
        else:
            z = proxy_stream_from_records(ordered)
        samples.append(
            DecompositionSample(
                trajectory_id=tid,
                task_id=first.task_id,
                scene_id=first.scene_id,
                instruction=instruction,
                steps=[r.subtask_text for r in ordered],
                boundaries=[int(r.end) for r in ordered],
                z_stream=z,
                goals=[np.asarray(r.z_boundary, dtype=np.float64) for r in ordered],
            )
        )
    return samples


def build_sft_dataset(
    samples: Sequence[DecompositionSample],
    observation_text: Optional[str] = None,
) -> List[SFTExample]:
    """Build LGD-1 seq2seq examples: instruction (+ observation) → decomposition.

    Proposal §7.1 LGD-1: input = task instruction ℓ + initial observation;
    output = ``s_1..s_N`` + grounding. The mock VLM consumes text only; the
    real Qwen2.5-VL adapter would additionally encode the observation image
    (TODO server). ``observation_text`` is an optional hook for a coarse
    observation summary.

    Args:
        samples: Trajectory decomposition samples.
        observation_text: Optional observation summary appended to the prompt.

    Returns:
        List of :class:`SFTExample` (one per sample).
    """
    dataset: List[SFTExample] = []
    for s in samples:
        prompt = f"decompose task: {s.instruction}"
        if observation_text:
            prompt = f"{prompt}\nobservation: {observation_text}"
        dataset.append(
            SFTExample(
                sample_id=s.trajectory_id,
                instruction_text=prompt,
                target_text=render_decomposition(s.steps),
            )
        )
    return dataset


class SimpleWordTokenizer:
    """Deterministic word-level tokenizer for the MOCK decomposer (torch-free).

    Vocab = special tokens (fixed ids, in :attr:`SPECIAL_TOKENS` order) +
    sorted lowercase alnum tokens with ``min_freq``. Pure python/numpy —
    the real Qwen2.5-VL tokenizer is an adapter-point concern (TODO server).
    """

    SPECIAL_TOKENS: Tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")

    def __init__(self, vocab: Optional[Dict[str, int]] = None):
        """Store a vocab mapping token → id.

        Args:
            vocab: Full vocab (specials included); ``None`` → specials only.
        """
        self.vocab: Dict[str, int] = dict(vocab) if vocab else {}
        for i, tok in enumerate(self.SPECIAL_TOKENS):
            self.vocab.setdefault(tok, i)

    @classmethod
    def fit(cls, texts: Sequence[str], min_freq: int = 1) -> "SimpleWordTokenizer":
        """Fit the vocab on a corpus (sorted for determinism).

        Args:
            texts: Corpus strings.
            min_freq: Minimum token frequency to enter the vocab.

        Returns:
            Fitted tokenizer.
        """
        counts: Dict[str, int] = {}
        for text in texts:
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                counts[tok] = counts.get(tok, 0) + 1
        words = sorted(w for w, c in counts.items() if c >= min_freq)
        vocab = {tok: i for i, tok in enumerate(cls.SPECIAL_TOKENS)}
        for w in words:
            vocab[w] = len(vocab)
        return cls(vocab)

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        """Encode text to ids (unknown words → ``<unk>``).

        Args:
            text: Input string.
            add_special: Wrap with ``<bos>`` / ``<eos>``.

        Returns:
            List of token ids.
        """
        ids = [self.vocab["<bos>"]] if add_special else []
        unk = self.vocab["<unk>"]
        ids.extend(self.vocab.get(w, unk) for w in re.findall(r"[a-z0-9]+", text.lower()))
        if add_special:
            ids.append(self.vocab["<eos>"])
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode ids back to space-joined words (specials skipped).

        Args:
            ids: Token ids.

        Returns:
            Decoded string.
        """
        specials = set(self.SPECIAL_TOKENS)
        inv = {i: t for t, i in self.vocab.items()}
        return " ".join(inv.get(int(i), "<unk>") for i in ids if inv.get(int(i), "") not in specials)

    @property
    def vocab_size(self) -> int:
        """Total vocab size (specials included)."""
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        """Id of ``<pad>``."""
        return self.vocab["<pad>"]

    @property
    def unk_id(self) -> int:
        """Id of ``<unk>``."""
        return self.vocab["<unk>"]

    @property
    def bos_id(self) -> int:
        """Id of ``<bos>``."""
        return self.vocab["<bos>"]

    @property
    def eos_id(self) -> int:
        """Id of ``<eos>``."""
        return self.vocab["<eos>"]


# ---------------------------------------------------------------------------
# LGD-2 corruption generators (§7.1) — torch-free
# ---------------------------------------------------------------------------


def _as_rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    """Normalize an rng argument to a ``numpy.random.Generator``.

    Args:
        rng: Generator, ``None`` (→ deterministic ``default_rng(0)``), or
            anything ``default_rng`` accepts (e.g. an int seed).

    Returns:
        A generator.
    """
    if rng is None:
        return np.random.default_rng(0)
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _content_tokens(text: str) -> List[Tuple[int, str]]:
    """Return ``(word_index, token)`` pairs of content-like words.

    Content-like = alnum, length ≥ 3, not a stopword (heuristic noun finder
    for the text-level corruptions; deterministic).

    Args:
        text: Input string.

    Returns:
        List of ``(index_in_whitespace_split, token)``.
    """
    words = text.split()
    out: List[Tuple[int, str]] = []
    for i, w in enumerate(words):
        tok = re.sub(r"[^a-z0-9]", "", w.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS:
            out.append((i, tok))
    return out


def corrupt_shuffle(
    sample: DecompositionSample, rng: Optional[np.random.Generator] = None
) -> DecompositionSample:
    """Corruption 1 — adjacent sub-task swap (proposal §7.1: 顺序打乱).

    Swaps one rng-chosen adjacent pair ``steps[i], steps[i+1]``. With fewer
    than two steps the sample is returned unchanged (the pair builder then
    drops the degenerate ``y− == y+`` case).

    Args:
        sample: Source decomposition.
        rng: Generator for the pair choice (``None`` → ``default_rng(0)``).

    Returns:
        New sample with shuffled step order (multiset of steps preserved).
    """
    rng = _as_rng(rng)
    steps = list(sample.steps)
    if len(steps) < 2:
        return sample.with_steps(steps)
    i = int(rng.integers(0, len(steps) - 1))
    steps[i], steps[i + 1] = steps[i + 1], steps[i]
    return sample.with_steps(steps)


def corrupt_merge(
    sample: DecompositionSample, rng: Optional[np.random.Generator] = None
) -> DecompositionSample:
    """Corruption 2 — merge two adjacent sub-tasks into one (过粗, §7.1).

    Picks one rng-chosen adjacent pair and joins their texts with ``" and "``
    (a separator distinct from the ``"; "`` rendering join, so the corrupted
    decomposition stays textually detectable); the result has ``N−1`` steps.
    Fewer than two steps → unchanged.

    Args:
        sample: Source decomposition.
        rng: Generator for the pair choice.

    Returns:
        New sample with one merged (too-coarse) step.
    """
    rng = _as_rng(rng)
    steps = list(sample.steps)
    if len(steps) < 2:
        return sample.with_steps(steps)
    i = int(rng.integers(0, len(steps) - 1))
    merged = f"{steps[i].strip()} and {steps[i + 1].strip()}"
    steps[i : i + 2] = [merged]
    return sample.with_steps(steps)


def corrupt_over_split(
    sample: DecompositionSample,
    rng: Optional[np.random.Generator] = None,
    template: Optional[Callable[[str], List[str]]] = None,
) -> DecompositionSample:
    """Corruption 3 — over-split one sub-task into trivial steps (过细, §7.1).

    Splits one rng-chosen step into two fragments at a random word boundary
    (words preserved). ``template`` optionally maps the chosen step text to
    a list of trivial sub-steps (模板拆碎 injection point); the default is
    the raw word split. Result has ``N+1`` steps.

    Args:
        sample: Source decomposition.
        rng: Generator for the step/word-boundary choice.
        template: Optional ``text -> [trivial steps]`` callable.

    Returns:
        New sample with one over-split (too-fine) step.
    """
    rng = _as_rng(rng)
    steps = list(sample.steps)
    if not steps:
        return sample.with_steps(steps)
    i = int(rng.integers(0, len(steps)))
    text = steps[i].strip()
    if template is not None:
        fragments = [f.strip() for f in template(text) if f.strip()]
    else:
        words = text.split()
        if len(words) < 2:
            fragments = [text, text]  # degenerate single word: duplicate
        else:
            cut = int(rng.integers(1, len(words)))
            fragments = [" ".join(words[:cut]), " ".join(words[cut:])]
    steps[i : i + 1] = fragments
    return sample.with_steps(steps)


def corrupt_object_swap(
    sample: DecompositionSample,
    rng: Optional[np.random.Generator] = None,
    object_pool: Optional[Sequence[str]] = None,
) -> DecompositionSample:
    """Corruption 4 — replace a scene-object noun with another object (§7.1).

    Finds content-token occurrences across the steps, picks one rng-chosen
    occurrence and replaces its token with a different scene object: first
    preference goes to another noun present in the decomposition, falling
    back to ``object_pool`` when the scene has a single distinct noun. With
    fewer than two distinct content nouns the sample is unchanged.

    Args:
        sample: Source decomposition.
        rng: Generator for the occurrence/target choices.
        object_pool: Optional scene-object vocabulary for the fallback.

    Returns:
        New sample with one swapped object noun.
    """
    rng = _as_rng(rng)
    steps = list(sample.steps)
    occurrences: List[Tuple[int, int, str]] = []  # (step_idx, word_idx, token)
    for si, text in enumerate(steps):
        for wi, tok in _content_tokens(text):
            occurrences.append((si, wi, tok))
    if not occurrences:
        return sample.with_steps(steps)
    distinct = sorted({tok for _, _, tok in occurrences})
    si, wi, tok = occurrences[int(rng.integers(0, len(occurrences)))]
    if len(distinct) >= 2:
        # prefer another noun already present in the scene decomposition
        candidates = [t for t in distinct if t != tok]
    elif object_pool:
        # single scene noun → fall back to the injected object pool
        candidates = [
            re.sub(r"[^a-z0-9]", "", str(o).lower())
            for o in object_pool
            if re.sub(r"[^a-z0-9]", "", str(o).lower()) not in (tok, "")
        ]
    else:
        return sample.with_steps(steps)
    new_tok = candidates[int(rng.integers(0, len(candidates)))]
    words = steps[si].split()
    words[wi] = new_tok
    steps[si] = " ".join(words)
    return sample.with_steps(steps)


def corrupt_latent_inconsistent(
    sample: DecompositionSample,
    rng: Optional[np.random.Generator] = None,
    quantile: float = 0.25,
    min_margin: int = 1,
) -> DecompositionSample:
    """Corruption 5 — JEPA-native: re-cut a boundary where nothing changes.

    Proposal §7.1 negative 5: a boundary with no observable state change in
    representation space is a meaningless cut. Uses
    :func:`jaguar.data.segmentation.frame_distances` (change-point
    statistics) to find low-change frame positions (distances at or below
    the ``quantile`` of the distance stream, away from detected CUSUM change
    points), moves one rng-chosen interior boundary there, and redistributes
    the two affected steps' words proportionally to their new frame spans
    (proxy assumption: words are spread uniformly over frames).

    Args:
        sample: Source decomposition (needs ``z_stream`` and ``boundaries``).
        rng: Generator for boundary/candidate choices.
        quantile: Distance-stream quantile defining "low change".
        min_margin: Minimum frame distance between neighbouring boundaries.

    Returns:
        New sample with one boundary moved to a low-change position.

    Raises:
        ValueError: If ``z_stream``/``boundaries`` are missing or malformed.
    """
    rng = _as_rng(rng)
    if sample.z_stream is None or sample.boundaries is None:
        raise ValueError(
            "corrupt_latent_inconsistent requires sample.z_stream and "
            "sample.boundaries (Stage S latents; §7.1 negative 5)"
        )
    z = np.asarray(sample.z_stream)
    if z.ndim != 3 or z.shape[0] < 3:
        raise ValueError(f"z_stream must be (T,P,d) with T>=3, got shape {z.shape}")
    bounds = [int(b) for b in sample.boundaries]
    n = len(bounds)
    T = int(z.shape[0])
    if n < 1 or bounds[-1] != T or any(b <= 0 for b in bounds[:-1]):
        raise ValueError(f"boundaries {bounds} invalid for T={T}")

    dists = frame_distances(z)  # (T-1,) — §5.0 patch-distance convention
    thr = float(np.quantile(dists, quantile))
    change_points = set(cusum_change_points(dists))
    low = [p for p in range(1, T) if dists[p - 1] <= thr and all(abs(p - c) > 1 for c in change_points)]
    if not low:  # fallback: keep low-change set, drop change-point exclusion
        low = [p for p in range(1, T) if dists[p - 1] <= thr]

    # Choose an interior boundary (between two steps; the final boundary at
    # T stays fixed) and a replacement position within its feasible span
    # (neighbour boundaries ± min_margin), excluding the current position
    # so the corruption always moves.
    if n < 2:
        return sample.with_steps(list(sample.steps))  # degenerate: single step
    j = int(rng.integers(0, n - 1))
    lo = (bounds[j - 1] if j > 0 else 0) + min_margin
    hi = (bounds[j + 1] if j < n - 1 else T) - min_margin
    candidates = [p for p in low if lo < p < hi and p != bounds[j]]
    if not candidates:
        candidates = [p for p in range(lo + 1, hi) if p != bounds[j]]
    if not candidates:
        return sample.with_steps(list(sample.steps))  # degenerate: no room
    p_new = int(candidates[int(rng.integers(0, len(candidates)))])
    delta = p_new - bounds[j]

    # Proportional word redistribution between the two affected steps.
    steps = list(sample.steps)
    words_j = steps[j].split()
    words_j1 = steps[j + 1].split() if j + 1 < len(steps) else []
    if words_j1 and delta != 0:
        if delta > 0:
            # step j grows → it takes words from step j+1
            src_span = bounds[j + 1] - bounds[j]
            raw = int(round(abs(delta) / max(src_span, 1) * len(words_j1)))
            transfer = raw if raw != 0 else (1 if len(words_j1) >= 2 else 0)
            transfer = min(transfer, max(len(words_j1) - 1, 0))
            if transfer > 0:
                steps[j] = " ".join(words_j + words_j1[:transfer])
                steps[j + 1] = " ".join(words_j1[transfer:])
        else:
            # step j shrinks → it gives words to step j+1
            src_span = (bounds[j] - bounds[j - 1]) if j > 0 else bounds[j]
            raw = int(round(abs(delta) / max(src_span, 1) * len(words_j)))
            transfer = raw if raw != 0 else (1 if len(words_j) >= 2 else 0)
            transfer = min(transfer, max(len(words_j) - 1, 0))
            if transfer > 0:
                keep = len(words_j) - transfer
                steps[j] = " ".join(words_j[:keep])
                steps[j + 1] = " ".join(words_j[keep:] + words_j1)

    new_bounds = list(bounds)
    new_bounds[j] = p_new
    out = sample.with_steps(steps)
    return replace(out, boundaries=new_bounds)


def _default_goal_energy(goal: np.ndarray, context: np.ndarray) -> float:
    """Default predictor-energy proxy: global L1 distance to context (§7.1 neg 6).

    Args:
        goal: Goal latent ``(P, d)``.
        context: Context latent ``(P, d)``.

    Returns:
        ``mean(|goal − context|)`` (higher = less reachable).
    """
    return float(np.mean(np.abs(np.asarray(goal) - np.asarray(context))))


def corrupt_unreachable(
    sample: DecompositionSample,
    rng: Optional[np.random.Generator] = None,
    energy_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    candidate_goals: Optional[Sequence[Tuple[str, np.ndarray]]] = None,
    context: Optional[np.ndarray] = None,
) -> DecompositionSample:
    """Corruption 6 — JEPA-native: inject an unreachable sub-goal (§7.1).

    Proposal §7.1 negative 6: a sub-task whose reference goal has excessive
    predictor energy. Scores candidate goals with the injected
    ``energy_fn(goal, context)`` (predictor-energy callback; default: global
    L1 distance), takes the argmax (most unreachable) candidate, replaces
    the target step's goal latent with it, and updates the step text by
    swapping in the candidate's object name (or appending ``toward <name>``
    when the step has no swappable noun).

    Args:
        sample: Source decomposition (``goals`` preferred for target choice).
        rng: Generator for tie-breaking / random target step.
        energy_fn: ``(goal (P,d), context (P,d)) -> float`` predictor-energy
            callback (pluggable; default :func:`_default_goal_energy`).
        candidate_goals: ``(name, goal latent)`` pool; ``None`` → built from
            the sample's own per-step goals.
        context: Context latent for the energy callback; ``None`` → mean of
            the sample's goals (or zeros when no goals exist).

    Returns:
        New sample whose target step references the highest-energy goal.

    Raises:
        ValueError: If neither ``sample.goals`` nor ``candidate_goals`` is
            available (no energy signal to select on).
    """
    rng = _as_rng(rng)
    if energy_fn is None:
        energy_fn = _default_goal_energy
    goals = list(sample.goals) if sample.goals else []
    if candidate_goals is None:
        candidate_goals = [(f"object_{i}", g) for i, g in enumerate(goals)]
    candidate_goals = [(str(name), np.asarray(g, dtype=np.float64)) for name, g in candidate_goals]
    if not candidate_goals and not goals:
        raise ValueError(
            "corrupt_unreachable needs sample.goals or injected "
            "candidate_goals (predictor-energy callback signal, §7.1 neg 6)"
        )
    if context is None:
        if goals:
            context = np.mean(np.stack(goals), axis=0)
        else:
            P, d = np.asarray(candidate_goals[0][1]).shape
            context = np.zeros((P, d))
    context = np.asarray(context, dtype=np.float64)

    # Most unreachable candidate = argmax injected energy (§7.1 neg 6).
    energies = [float(energy_fn(g, context)) for _, g in candidate_goals]
    pick = int(np.argmax(energies))
    new_name, new_goal = candidate_goals[pick]

    steps = list(sample.steps)
    new_goals = list(goals)
    if goals:
        # Replace the *most reachable* step's goal (the cheapest victim):
        # its energy is minimal under the same callback.
        step_energies = [float(energy_fn(g, context)) for g in goals]
        target = int(np.argmin(step_energies))
    else:
        target = int(rng.integers(0, len(steps)))
    if target < len(new_goals):
        new_goals[target] = new_goal

    # Text update: swap an existing content noun with the candidate name,
    # else append a "toward <name>" clause (deterministic given rng).
    nouns = _content_tokens(steps[target])
    if nouns:
        wi, _tok = nouns[int(rng.integers(0, len(nouns)))]
        words = steps[target].split()
        words[wi] = new_name
        steps[target] = " ".join(words)
    else:
        steps[target] = f"{steps[target].strip()} toward {new_name}"

    out = sample.with_steps(steps)
    return replace(out, goals=new_goals if new_goals else None)


#: Name → generator registry (proposal §7.1 six corruptions).
CORRUPTIONS: Dict[str, Callable[..., DecompositionSample]] = {
    "shuffle": corrupt_shuffle,
    "merge": corrupt_merge,
    "over_split": corrupt_over_split,
    "object_swap": corrupt_object_swap,
    "latent_inconsistent": corrupt_latent_inconsistent,
    "unreachable": corrupt_unreachable,
}


def apply_corruption(
    name: str,
    sample: DecompositionSample,
    rng: Optional[np.random.Generator] = None,
    **kwargs: Any,
) -> DecompositionSample:
    """Dispatch one named corruption generator.

    Args:
        name: One of :data:`CORRUPTION_NAMES`.
        sample: Source decomposition.
        rng: Generator passed through to the corruption.
        **kwargs: Extra generator kwargs (e.g. ``object_pool``,
            ``energy_fn``, ``candidate_goals``).

    Returns:
        Corrupted sample.

    Raises:
        ValueError: On an unknown corruption name.
    """
    fn = CORRUPTIONS.get(name)
    if fn is None:
        raise ValueError(
            f"unknown corruption {name!r}; available: {sorted(CORRUPTIONS)}"
        )
    return fn(sample, rng, **kwargs)


def build_corruptors(
    names: Optional[Sequence[str]] = None,
    injections: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Callable[[DecompositionSample, Optional[np.random.Generator]], DecompositionSample]]:
    """Build the pluggable corruption callables for LGD-2 (§7.1).

    ``injections`` per name supports two shapes:

    * a callable — full override with signature
      ``(sample, rng) -> DecompositionSample``;
    * a dict — kwargs bound onto the default generator (e.g.
      ``{"unreachable": {"energy_fn": fn, "candidate_goals": [...]}}``).

    Args:
        names: Corruption names to include (``None`` → all six).
        injections: Per-name callable overrides / kwargs bindings.

    Returns:
        Dict ``name -> (sample, rng) -> sample``.

    Raises:
        ValueError: On an unknown name.
    """
    names = list(names) if names is not None else list(CORRUPTION_NAMES)
    injections = injections or {}
    out: Dict[str, Callable[..., DecompositionSample]] = {}
    for name in names:
        fn = CORRUPTIONS.get(name)
        if fn is None:
            raise ValueError(f"unknown corruption {name!r}; available: {sorted(CORRUPTIONS)}")
        inj = injections.get(name)
        if callable(inj):
            out[name] = inj  # full callable override (pluggable injection)
        elif isinstance(inj, dict):
            kw = dict(inj)

            def _bound(sample: DecompositionSample, rng: Optional[np.random.Generator], _fn=fn, _kw=kw, **extra: Any):
                # injected kwargs win; caller-supplied extras are merged in
                return _fn(sample, rng, **{**extra, **_kw})

            out[name] = _bound
        else:
            out[name] = fn
    return out


def _filter_kwargs(fn: Callable[..., Any], kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep only kwargs the generator's signature accepts (or all if **kwargs).

    Duck-typed signature probe (stdlib ``inspect``, no torch) — mirrors the
    ``_probe_residual_param`` pattern in :mod:`jaguar.planner.verify_repair`.

    Args:
        fn: Corruption generator.
        kwargs: Candidate kwargs from :func:`build_dpo_pairs`.

    Returns:
        Filtered kwargs dict.
    """
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover — builtins/C calls
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def build_dpo_pairs(
    samples: Sequence[DecompositionSample],
    corruptors: Mapping[str, Callable[..., DecompositionSample]],
    rng: Optional[np.random.Generator] = None,
    prompt_render: Optional[Callable[[DecompositionSample], str]] = None,
    **corruption_kwargs: Any,
) -> Tuple[List[DPOPair], Dict[str, int]]:
    """Build LGD-2 preference pairs ``(y+, y−)`` from corruptions (§7.1).

    For every sample × corruption the generator produces ``y−``; degenerate
    pairs (``render(y−) == render(y+)``) are skipped and counted. Global
    ``corruption_kwargs`` are forwarded per generator, filtered to the
    parameters each signature accepts (see :func:`_filter_kwargs`). When the
    ``unreachable`` corruption runs without an injected ``candidate_goals``
    pool, a default pool is built from all samples' reference goals.

    Args:
        samples: Trajectory decomposition samples.
        corruptors: Name → generator callables (see :func:`build_corruptors`).
        rng: Generator (sequential consumption; deterministic given seed).
        prompt_render: Optional custom prompt renderer (default:
            ``"decompose task: {instruction}"``).
        **corruption_kwargs: Extra kwargs forwarded to the generators that
            accept them (e.g. ``object_pool``, ``energy_fn``,
            ``candidate_goals``).

    Returns:
        ``(pairs, stats)`` — the pair list and per-corruption
        ``{"generated": n, "degenerate": m}`` statistics.
    """
    rng = _as_rng(rng)
    if prompt_render is None:
        prompt_render = lambda s: f"decompose task: {s.instruction}"  # noqa: E731
    kwargs = dict(corruption_kwargs)
    if "unreachable" in corruptors and "candidate_goals" not in kwargs:
        pool = [
            (f"object_{i}_{j}", g)
            for i, s in enumerate(samples)
            for j, g in enumerate(s.goals or [])
        ]
        if pool:
            kwargs["candidate_goals"] = pool
    pairs: List[DPOPair] = []
    stats: Dict[str, Dict[str, int]] = {
        name: {"generated": 0, "degenerate": 0} for name in corruptors
    }
    for s in samples:
        chosen = render_decomposition(s.steps)
        prompt = prompt_render(s)
        for name, fn in corruptors.items():
            corrupted = fn(s, rng, **_filter_kwargs(fn, kwargs))
            rejected = render_decomposition(corrupted.steps)
            stats[name]["generated"] += 1
            if rejected == chosen:
                stats[name]["degenerate"] += 1
                continue
            pairs.append(
                DPOPair(
                    sample_id=s.trajectory_id,
                    corruption=name,
                    prompt_text=prompt,
                    chosen_text=chosen,
                    rejected_text=rejected,
                )
            )
    return pairs, stats


# ---------------------------------------------------------------------------
# DPO loss (§7.1 LGD-2 formula) — numpy mirror + torch-gated training loss
# ---------------------------------------------------------------------------


def dpo_loss_np(
    logp_chosen: Any,
    logp_rejected: Any,
    ref_logp_chosen: Any,
    ref_logp_rejected: Any,
    beta: float = 0.1,
) -> Any:
    """DPO loss (proposal §7.1 LGD-2), pure-numpy mirror.

    ``L = −log σ( β[logπ(y+|x) − logπ(y−|x)] − β[logπ_ref(y+|x) − logπ_ref(y−|x)] )``
    — discriminator-free adversarial preference (§7.1 mechanism table).
    Numerically stable via ``logaddexp`` (``log σ(z) = −logaddexp(0, −z)``).

    Args:
        logp_chosen: Policy log-prob of ``y+`` (scalar or array).
        logp_rejected: Policy log-prob of ``y−``.
        ref_logp_chosen: Frozen reference-model log-prob of ``y+``.
        ref_logp_rejected: Frozen reference-model log-prob of ``y−``.
        beta: DPO β (``rag.beta_dpo``, default 0.1 per INTERFACES §3).

    Returns:
        Loss (same shape as the broadcast input; scalar for scalar inputs).
    """
    beta = float(beta)
    pc = np.asarray(logp_chosen, dtype=np.float64)
    pr = np.asarray(logp_rejected, dtype=np.float64)
    rc = np.asarray(ref_logp_chosen, dtype=np.float64)
    rr = np.asarray(ref_logp_rejected, dtype=np.float64)
    margin = beta * ((pc - pr) - (rc - rr))
    # -log sigmoid(margin) = log(1 + exp(-margin)) = logaddexp(0, -margin)
    return np.logaddexp(0.0, -margin)


def dpo_loss_torch(
    logp_chosen: Any,
    logp_rejected: Any,
    ref_logp_chosen: Any,
    ref_logp_rejected: Any,
    beta: float = 0.1,
) -> Any:
    """Torch-gated DPO training loss (numerically mirrors :func:`dpo_loss_np`).

    Args:
        logp_chosen: Policy log-prob batch of ``y+`` (torch tensor).
        logp_rejected: Policy log-prob batch of ``y−``.
        ref_logp_chosen: Reference log-prob batch of ``y+``.
        ref_logp_rejected: Reference log-prob batch of ``y−``.
        beta: DPO β (``rag.beta_dpo``).

    Returns:
        Mean scalar ``torch.Tensor`` loss.

    Raises:
        RuntimeError: If torch is not installed.
    """
    torch = _import_torch()
    import torch.nn.functional as F

    margin = float(beta) * ((logp_chosen - logp_rejected) - (ref_logp_chosen - ref_logp_rejected))
    return -F.logsigmoid(margin).mean()


# ---------------------------------------------------------------------------
# VLM construction (LGD-1) — mock transformer (torch-gated) + adapter point
# ---------------------------------------------------------------------------


def load_real_vlm(model_path: str, **kwargs: Any) -> Any:
    """Adapter point for the real Qwen2.5-VL decomposer (TODO server).

    Raises a clear error by design: wiring the real VLM
    (``transformers.AutoProcessor`` + ``AutoModelForVision2Seq``, LoRA via
    ``peft``, proposal §4 分解器 row / §7.1 LGD-1) is a server-side adapter
    task and is intentionally not stubbed silently.

    Args:
        model_path: Local Qwen2.5-VL weights directory / HF id.
        **kwargs: Reserved for the future adapter (e.g. ``load_in_4bit``).

    Returns:
        Never returns — this function always raises.

    Raises:
        NotImplementedError: Always, with adapter-point guidance.
    """
    raise NotImplementedError(
        f"Real VLM loading ({model_path!r}) is an adapter point not wired yet — "
        "TODO(server): Qwen2.5-VL via transformers (AutoProcessor + "
        "AutoModelForVision2Seq; peft/LoRA fine-tune; proposal §7.1 LGD-1). "
        "Set lgd.vlm.model=null (or run with --mock) to use the MOCK small "
        "transformer instead."
    )


def build_mock_vlm(
    vocab_size: int = 64,
    max_len: int = 256,
    hidden: int = 64,
    depth: int = 2,
    heads: int = 4,
    seed: int = 0,
    pad_id: int = 0,
    unk_id: int = 1,
    bos_id: int = 2,
    eos_id: int = 3,
) -> Any:
    """Build the MOCK small-transformer seq2seq decomposer (torch-gated).

    Proposal §7.1 LGD-1 with ``lgd.vlm.model = null``: a tiny causal
    transformer over ``[prompt tokens][target tokens]`` (MOCK — pipeline
    check only, not research results). API:

    * ``loss(input_ids, target_ids)`` — 1-D id lists/tensors; returns the
      negative log-likelihood of the target tokens (seq2seq CE, uniform).
    * ``logprob(input_ids, target_ids)`` — summed target-token log-prob
      (DPO scoring; differentiable w.r.t. the policy).
    * standard ``nn.Module`` surface (``parameters()``, ``state_dict()``).

    Args:
        vocab_size: Vocabulary size (must cover the tokenizer vocab).
        max_len: Maximum sequence length (prompt + target).
        hidden: Model width.
        depth: Number of transformer layers.
        heads: Attention heads (must divide ``hidden``).
        seed: Torch seed.
        pad_id: ``<pad>`` id (unused by the single-example API, kept for
            API compatibility with padded batches).
        unk_id: ``<unk>`` id (reserved).
        bos_id: ``<bos>`` id (prompt prefix comes from the tokenizer).
        eos_id: ``<eos>`` id (target suffix comes from the tokenizer).

    Returns:
        A ``torch.nn.Module`` instance.

    Raises:
        RuntimeError: If torch is not installed.
        ValueError: If ``heads`` does not divide ``hidden``.
    """
    torch = _import_torch()
    from torch import nn

    if hidden % heads != 0:
        raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads})")
    torch.manual_seed(int(seed))

    class MockDecomposerVLM(nn.Module):
        """MOCK small causal transformer seq2seq (§7.1 LGD-1 mock path)."""

        def __init__(self) -> None:
            """Create embeddings, causal transformer stack and LM head."""
            super().__init__()
            self.pad_id = int(pad_id)
            self.unk_id = int(unk_id)
            self.bos_id = int(bos_id)
            self.eos_id = int(eos_id)
            self.max_len = int(max_len)
            self.embed = nn.Embedding(vocab_size, hidden)
            self.pos_embed = nn.Parameter(torch.randn(max_len, hidden) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=heads,
                dim_feedforward=4 * hidden,
                batch_first=True,
                dropout=0.0,
            )
            self.encoder = nn.TransformerEncoder(layer, depth)
            self.lm_head = nn.Linear(hidden, vocab_size)

        def _seq_logprobs(self, input_ids: Any, target_ids: Any) -> Any:
            """Per-position log-probs of ``seq[1:]`` given ``seq[:-1]``."""
            inp = torch.as_tensor(input_ids, dtype=torch.long).reshape(-1)
            tgt = torch.as_tensor(target_ids, dtype=torch.long).reshape(-1)
            seq = torch.cat([inp, tgt]).unsqueeze(0)  # (1, L)
            length = seq.shape[1]
            if length > self.max_len:
                raise ValueError(f"sequence length {length} exceeds max_len {self.max_len}")
            x = self.embed(seq) + self.pos_embed[:length][None]
            causal = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=seq.device), diagonal=1
            )
            h = self.encoder(x, mask=causal)
            logits = self.lm_head(h)[:, :-1, :]  # predict positions 1..L-1
            logp = torch.log_softmax(logits, dim=-1)
            return logp.gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)  # (1, L-1)

        def loss(self, input_ids: Any, target_ids: Any) -> Any:
            """Seq2seq NLL of ``target_ids`` given ``input_ids`` (single example).

            Args:
                input_ids: Prompt token ids (1-D list/tensor; carries bos/eos).
                target_ids: Target token ids (1-D list/tensor; carries eos).

            Returns:
                Scalar loss tensor (``−Σ log π(target)``).
            """
            tok = self._seq_logprobs(input_ids, target_ids)
            n_tgt = int(torch.as_tensor(target_ids).reshape(-1).shape[0])
            return -tok[0, -n_tgt:].sum()

        def logprob(self, input_ids: Any, target_ids: Any) -> Any:
            """Summed log-prob of the target tokens under the current policy.

            Args:
                input_ids: Prompt token ids (1-D list/tensor).
                target_ids: Target token ids (1-D list/tensor).

            Returns:
                Scalar log-prob tensor (differentiable).
            """
            tok = self._seq_logprobs(input_ids, target_ids)
            n_tgt = int(torch.as_tensor(target_ids).reshape(-1).shape[0])
            return tok[0, -n_tgt:].sum()

    return MockDecomposerVLM()


def build_decomposer_vlm(
    cfg: Any,
    mock: bool = False,
    seed: int = 0,
    vocab_size: int = 64,
    max_len: int = 256,
    vlm_loader: Optional[Callable[[Any, Any], Any]] = None,
    tokenizer: Optional[SimpleWordTokenizer] = None,
) -> Any:
    """Construct the LGD-1 decomposer from config (§7.1).

    Resolution order:

    1. ``vlm_loader`` injection (callable ``(model_path, cfg) -> module``) —
       the future real-VLM adapter hook;
    2. ``lgd.vlm.model`` set → :func:`load_real_vlm` (adapter point TODO,
       raises a clear ``NotImplementedError``); in ``mock`` mode this is
       downgraded to the MOCK transformer with a logged warning;
    3. ``lgd.vlm.model = null`` → :func:`build_mock_vlm` (MOCK small
       transformer, torch-gated).

    Args:
        cfg: Merged config (reads ``lgd.vlm.model``).
        mock: Mock-mode flag (forces the MOCK transformer when a real model
            path is configured).
        seed: Torch seed for the MOCK transformer.
        vocab_size: MOCK vocab size (default 64).
        max_len: MOCK max sequence length (default 256).
        vlm_loader: Optional real-loader injection.
        tokenizer: Optional tokenizer (used for special-id alignment of the
            MOCK transformer).

    Returns:
        The decomposer module (duck-typed ``loss``/``logprob`` API).
    """
    model_path = _cfg_get(cfg, "lgd.vlm.model", None)
    if vlm_loader is not None:
        return vlm_loader(model_path, cfg)
    if model_path not in (None, "", "null"):
        if mock:
            logger.warning(
                "lgd.vlm.model=%r configured but mock=True — downgrading to "
                "the MOCK small transformer (real VLM is an adapter point, "
                "TODO server)", model_path,
            )
        else:
            return load_real_vlm(str(model_path))
    if tokenizer is not None:
        vocab_size = max(vocab_size, tokenizer.vocab_size)
    return build_mock_vlm(
        vocab_size=vocab_size,
        max_len=max_len,
        seed=seed,
        pad_id=tokenizer.pad_id if tokenizer is not None else 0,
        unk_id=tokenizer.unk_id if tokenizer is not None else 1,
        bos_id=tokenizer.bos_id if tokenizer is not None else 2,
        eos_id=tokenizer.eos_id if tokenizer is not None else 3,
    )


# ---------------------------------------------------------------------------
# LGD-3 execution-grounded reward assembly + mock rollouts (torch-free)
# ---------------------------------------------------------------------------


def _reward_params(cfg: Any) -> Dict[str, float]:
    """Read the ``lgd.reward.*`` namespace with §3-consistent defaults.

    Args:
        cfg: Merged config.

    Returns:
        Dict with keys ``w_energy``, ``penalty_chain_length``,
        ``penalty_repair_count``, ``gamma``.
    """
    return {
        # per-boundary ΔE weight — 【目標】 placeholder, pilot-calibrated later
        "w_energy": float(_cfg_get(cfg, "lgd.reward.w_energy", 1.0)),
        "penalty_chain_length": float(_cfg_get(cfg, "lgd.reward.penalty_chain_length", 0.01)),
        "penalty_repair_count": float(_cfg_get(cfg, "lgd.reward.penalty_repair_count", 0.05)),
        "gamma": float(_cfg_get(cfg, "lgd.reward.gamma", 0.9)),
    }


def assemble_lgd3_reward(
    energy_decreases: Sequence[float] | np.ndarray,
    task_success: Optional[bool] = None,
    chain_length: int = 1,
    repair_count: int = 0,
    w_energy: float = 1.0,
    penalty_chain_length: float = 0.01,
    penalty_repair_count: float = 0.05,
    gamma: float = 0.9,
    r_task: Optional[float] = None,
    human_correction: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble the LGD-3 execution-grounded reward (proposal §7.1 LGD-3).

    ``r = r_task + Σ_i w_i·ΔE_i − penalty_chain_length·chain_len
    − penalty_repair_count·repairs`` where ``ΔE_i`` is the per-boundary
    energy decrease toward ``g_i`` (dense per-sub-task credit, §7.1 / N6)
    and ``r_task`` defaults to binary success (Long-Horizon partial credit
    can be passed explicitly, LocoMan protocol §8.1). The per-step advantage
    reuses :func:`jaguar.tta.advantage_distill.assemble_advantage` (dense
    ΔE + ``γ^(K−1)·success`` sparse term + optional human-correction hook,
    §4.6/§5.6).

    Args:
        energy_decreases: ``(K,)`` per-sub-task energy decreases ``ΔE_i``
            (``E(z at boundary_{i−1}) − E(z at boundary_i)`` toward ``g_i``).
        task_success: Binary task outcome, or ``None`` when unknown.
        chain_length: Number of sub-tasks executed (chain length).
        repair_count: Verify–Repair regeneration count — must come from the
            :class:`jaguar.planner.verify_repair.VerifyRepairLoop` output
            (``"repair_count"``, §4.9; §7.1 penalty signal).
        w_energy: Per-boundary ΔE weight ``w_i`` (``lgd.reward.w_energy``,
            【目標】 placeholder).
        penalty_chain_length: Chain-length penalty coefficient.
        penalty_repair_count: Repair-count penalty coefficient.
        gamma: Discount for the sparse success term (``lgd.reward.gamma``).
        r_task: Explicit task-reward value (Long-Horizon partial credit);
            ``None`` → ``1.0`` on success else ``0.0``.
        human_correction: Optional correction magnitude passed through to
            :func:`assemble_advantage` (§4.6 hook placeholder).

    Returns:
        Dict with ``"reward"`` (trajectory scalar), ``"advantage"``
        ``(K,)`` float64 ndarray, and ``"components"`` (the additive terms).

    Raises:
        ValueError: On negative chain/repair counts or non-finite weights.
    """
    if chain_length < 0:
        raise ValueError(f"chain_length must be >= 0, got {chain_length}")
    if repair_count < 0:
        raise ValueError(f"repair_count must be >= 0, got {repair_count}")
    for name, value in (
        ("w_energy", w_energy),
        ("penalty_chain_length", penalty_chain_length),
        ("penalty_repair_count", penalty_repair_count),
    ):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")
    de = np.asarray(energy_decreases, dtype=np.float64)
    if de.ndim != 1:
        raise ValueError(f"energy_decreases must be 1-D (K,), got shape {de.shape}")
    if r_task is None:
        r_task = 1.0 if task_success else 0.0
    energy_term = float(w_energy) * float(de.sum()) if de.size else 0.0
    pen_chain = float(penalty_chain_length) * int(chain_length)
    pen_repair = float(penalty_repair_count) * int(repair_count)
    reward = float(r_task) + energy_term - pen_chain - pen_repair
    advantage = assemble_advantage(de, task_success, float(gamma), human_correction)
    return {
        "reward": reward,
        "advantage": advantage,
        "components": {
            "r_task": float(r_task),
            "energy_term": energy_term,
            "penalty_chain": pen_chain,
            "penalty_repair": pen_repair,
        },
    }


def lgd3_recap_weights(rewards: Sequence[float] | np.ndarray, beta: float = 1.0) -> np.ndarray:
    """RECAP-style softmax trajectory weights (reuses ``recap_weights``, §5.6).

    Args:
        rewards: ``(B,)`` per-trajectory LGD-3 rewards.
        beta: Softmax temperature (default 1.0; smaller ⇒ sharper).

    Returns:
        ``(B,)`` float64 weights summing to 1.

    Raises:
        ValueError: Propagated from :func:`jaguar.tta.advantage_distill.recap_weights`
            on empty/non-1-D input or ``beta == 0``.
    """
    return recap_weights(np.asarray(rewards, dtype=np.float64), float(beta))


class _MockLGF:
    """Deterministic numpy LGF proxy for mock Verify–Repair rollouts (§4.4 duck-type)."""

    def __init__(self, rng: np.random.Generator, goal_scale: float = 1.5):
        """Store rng and goal-noise scale.

        Args:
            rng: Generator for goal sampling.
            goal_scale: Noise scale around ``z_t`` (large ⇒ unreachable).
        """
        self.rng = rng
        self.goal_scale = float(goal_scale)

    def sample_goals(self, z_t: Any, subtask_emb: Any, env: Any, J: int = 8, steps: int = 8) -> np.ndarray:
        """Sample ``(1, J, P, d)`` goals = ``z_t`` + scaled gaussian noise.

        Args:
            z_t: Current latent ``(1, P, d)``.
            subtask_emb: Sub-task embedding ``(1, S,)`` (unused).
            env: Envelope summary ``(1, E,)`` (unused).
            J: Number of goals.
            steps: Flow steps (unused by the proxy).

        Returns:
            ``(1, J, P, d)`` float64 goals.
        """
        z = np.asarray(z_t, dtype=np.float64)  # (1, P, d) single-sample convention
        z0 = z[0] if z.ndim == 3 else z  # (P, d)
        noise = self.rng.normal(scale=self.goal_scale, size=(int(J),) + z0.shape)
        return (z0 + noise)[None]  # (1, J, P, d)


class _MockPredictor:
    """Deterministic identity predictor proxy for mock rollouts (§4.1 duck-type)."""

    def __init__(self, n_heads: int = 2):
        """Store the ensemble head count.

        Args:
            n_heads: ``M`` heads (all identical — identity proxy).
        """
        self.n_heads = int(n_heads)

    def rollout(self, z0: Any, actions: Any, steps: Optional[int] = None) -> np.ndarray:
        """Return the identity rollout ``(B, M, S, P, d)``.

        Args:
            z0: Start latents ``(B, P, d)``.
            actions: Action chunks ``(B, S, D)`` (ignored — identity proxy).
            steps: Rollout step count ``S``.

        Returns:
            ``(B, M, S, P, d)`` float64 where every step equals ``z0``.
        """
        z = np.asarray(z0, dtype=np.float64)
        B, P, d = z.shape
        S = int(steps) if steps is not None else int(np.asarray(actions).shape[1])
        out = np.repeat(z[:, None, None], self.n_heads * S, axis=1)  # (B, M*S, P, d)
        return out.reshape(B, self.n_heads, S, P, d)


def _mock_energy_fn(pred_z: np.ndarray, goal: np.ndarray, region_weights: np.ndarray,
                     ensemble_var: Any = None, feasibility: Any = None,
                     balance: Any = None) -> np.ndarray:
    """Batched global-L1 energy proxy (positional §5.1 call convention).

    Args:
        pred_z: Predicted latents ``(B, P, d)``.
        goal: Goal latents ``(B, P, d)``.
        region_weights: Region masks ``(B, R, P)`` (unused — global L1).
        ensemble_var: Unused (None per §4.2 skip).
        feasibility: Unused.
        balance: Unused.

    Returns:
        ``(B,)`` float64 energies ``mean(|pred − goal|)``.
    """
    pred = np.asarray(pred_z, dtype=np.float64)
    g = np.asarray(goal, dtype=np.float64)
    return np.mean(np.abs(pred - g), axis=tuple(range(1, pred.ndim)))


def mock_verify_repair_loop(
    seed: int = 0,
    goal_scale: float = 1.5,
    tau_verify: float = 1.0,
    max_repairs: int = 2,
) -> Any:
    """Build a :class:`VerifyRepairLoop` over deterministic numpy proxies.

    ``goal_scale`` small (≪ ``tau_verify``) ⇒ verification passes directly
    (``repair_count == 0``); large ⇒ every candidate fails and the loop
    burns ``max_repairs`` regenerations before escalating (§4.8). Used by
    :func:`collect_mock_rollouts` so the LGD-3 ``repair_count`` genuinely
    comes from VerifyRepairLoop output (§4.9 / §7.1).

    Args:
        seed: RNG seed for the mock LGF.
        goal_scale: Mock goal-noise scale (drives repair frequency).
        tau_verify: Reachability threshold (【目標】 placeholder, §2).
        max_repairs: Maximum LGF regenerations (§3 ``verify_repair``).

    Returns:
        A configured :class:`jaguar.planner.verify_repair.VerifyRepairLoop`.
    """
    from jaguar.planner.verify_repair import VerifyRepairLoop

    return VerifyRepairLoop(
        lgf=_MockLGF(np.random.default_rng(seed), goal_scale=goal_scale),
        predictor=_MockPredictor(),
        energy_fn=_mock_energy_fn,
        max_repairs=int(max_repairs),
        cfg={"verify_repair.tau_verify": float(tau_verify), "predictor.horizon": 4},
    )


def collect_mock_rollouts(
    samples: Sequence[DecompositionSample],
    seed: int = 0,
    use_verify_repair: bool = True,
    base_energy: float = 0.5,
    decay: float = 0.8,
    noise: float = 0.05,
    success_prob: float = 0.5,
    goal_scale: float = 0.1,
) -> List[Dict[str, Any]]:
    """Collect deterministic MOCK rollouts for the LGD-3 smoke path (§7.1).

    Each rollout tuple carries ``(分解, 轨迹, return)``-shaped signals:
    per-sub-task energy decreases (geometric decay + noise), a synthetic
    task outcome, the chain length, and — when ``use_verify_repair`` — the
    ``repair_count`` read from a mock-collaborator
    :class:`~jaguar.planner.verify_repair.VerifyRepairLoop` run (§4.9).
    **MOCK — pipeline check only, not research results**; the real path is
    the sim hook (TODO server: Isaac Sim / LocoMan harness, §8.1).

    Args:
        samples: Decomposition samples (one rollout per sample).
        seed: Global seed (per-sample rng derived deterministically).
        use_verify_repair: Run the mock Verify–Repair loop for
            ``repair_count`` (True) vs. synthetic ``rng.integers(0, 3)``.
        base_energy: Base per-sub-task energy decrease.
        decay: Geometric decay per sub-task.
        noise: Gaussian noise scale on the decreases.
        success_prob: Bernoulli success probability.
        goal_scale: Mock LGF goal-noise scale for the verify loop.

    Returns:
        List of rollout dicts with keys ``sample_id``, ``energy_decreases``,
        ``task_success``, ``chain_length``, ``repair_count``, ``label``.
    """
    rollouts: List[Dict[str, Any]] = []
    for i, s in enumerate(samples):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        K = max(len(s.steps), 1)
        decreases = np.abs(base_energy * decay ** np.arange(K)) + noise * rng.normal(size=K)
        decreases = np.maximum(decreases, 0.0)
        task_success = bool(rng.random() < success_prob)
        if use_verify_repair:
            z_t = (
                np.asarray(s.goals[0], dtype=np.float64)
                if s.goals
                else np.zeros((int(s.z_stream.shape[1]), int(s.z_stream.shape[2])))
                if s.z_stream is not None
                else np.zeros((4, 8))
            )
            loop = mock_verify_repair_loop(seed=seed + i, goal_scale=goal_scale)
            result = loop.run(
                z_t,
                np.zeros(16),  # subtask_emb (S,) — mock dimension
                np.zeros(8),   # env (E,) — mock dimension
                J=8,
            )
            repair_count = int(result["repair_count"])
        else:
            repair_count = int(rng.integers(0, 3))
        rollouts.append(
            {
                "sample_id": s.trajectory_id,
                "energy_decreases": decreases,
                "task_success": task_success,
                "chain_length": max(len(s.steps), 1),
                "repair_count": repair_count,
                "label": MOCK_LABEL,
            }
        )
    return rollouts


# ---------------------------------------------------------------------------
# training phases (torch-gated; pure logic above is locally testable)
# ---------------------------------------------------------------------------


def _encode_example(tokenizer: SimpleWordTokenizer, prompt: str, target: str) -> Tuple[List[int], List[int]]:
    """Encode one example into ``(prompt_ids, target_ids)`` for the mock VLM.

    Args:
        tokenizer: Fitted tokenizer.
        prompt: Prompt text.
        target: Target text.

    Returns:
        ``(prompt_ids_with_specials, target_ids_plus_eos)``.
    """
    return tokenizer.encode(prompt, add_special=True), tokenizer.encode(target, add_special=False) + [tokenizer.eos_id]


def _run_sft_phase(
    vlm: Any,
    dataset: Sequence[SFTExample],
    tokenizer: SimpleWordTokenizer,
    cfg: Any,
    metrics: MetricsLogger,
    seed: int,
) -> Dict[str, Any]:
    """Run LGD-1 reference SFT on the mock VLM (torch-gated).

    Minimal internal loop (AdamW + grad clipping); TODO integration: hand
    the epoch loop to the sibling ``BaseTrainer`` (``training/common.py``,
    owner H) once its API is frozen — availability is probed lazily via
    :func:`_try_base_trainer` and reported in the run summary.

    Args:
        vlm: Decomposer module (``loss(input_ids, target_ids)`` API).
        dataset: SFT examples.
        tokenizer: Fitted tokenizer.
        cfg: Merged config (``training.epochs/batch_size/lr``).
        metrics: Metrics logger.
        seed: RNG seed for batch shuffling.

    Returns:
        Summary dict (``loss``, ``epochs``, ``n_examples``, ``steps``).

    Raises:
        RuntimeError: If torch is not installed.
    """
    torch = _import_torch()
    epochs = max(1, int(_cfg_get(cfg, "training.epochs", 1)))
    lr = float(_cfg_get(cfg, "training.lr", 2.0e-5))
    batch_size = max(1, int(_cfg_get(cfg, "training.batch_size", 8)))
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(vlm.parameters(), lr=lr)
    encoded = [_encode_example(tokenizer, ex.instruction_text, ex.target_text) for ex in dataset]
    step = 0
    epoch_losses: List[float] = []
    for epoch in range(epochs):
        order = rng.permutation(len(encoded))
        running, count = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = [encoded[i] for i in order[start : start + batch_size]]
            optimizer.zero_grad()
            losses = [vlm.loss(torch.as_tensor(a), torch.as_tensor(b)) for a, b in batch]
            loss = torch.stack([l.reshape(()) for l in losses]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vlm.parameters(), 1.0)
            optimizer.step()
            running += float(loss)
            count += 1
            step += 1
        epoch_loss = running / max(count, 1)
        epoch_losses.append(epoch_loss)
        metrics.log(step, phase="sft", epoch=epoch, loss=epoch_loss, lr=lr)
    return {
        "loss": float(np.mean(epoch_losses)) if epoch_losses else None,
        "epochs": epochs,
        "n_examples": len(dataset),
        "steps": step,
    }


def _run_dpo_phase(
    policy: Any,
    ref_policy: Any,
    pairs: Sequence[DPOPair],
    tokenizer: SimpleWordTokenizer,
    beta: float,
    cfg: Any,
    metrics: MetricsLogger,
    seed: int,
) -> Dict[str, Any]:
    """Run the LGD-2 DPO phase against a frozen reference policy (torch-gated).

    Args:
        policy: Trainable decomposer (``logprob`` API).
        ref_policy: Frozen reference model (DPO §7.1; ``requires_grad`` off).
        pairs: Preference pairs.
        tokenizer: Fitted tokenizer.
        beta: DPO β (``rag.beta_dpo``).
        cfg: Merged config (``training.epochs/batch_size/lr``).
        metrics: Metrics logger.
        seed: RNG seed.

    Returns:
        Summary dict (``loss``, ``n_pairs``, ``beta``, ``steps``).

    Raises:
        RuntimeError: If torch is not installed.
        ValueError: On an empty pair list.
    """
    torch = _import_torch()
    if not pairs:
        raise ValueError("LGD-2 DPO phase needs at least one preference pair")
    epochs = max(1, int(_cfg_get(cfg, "training.epochs", 1)))
    lr = float(_cfg_get(cfg, "training.lr", 2.0e-5))
    batch_size = max(1, int(_cfg_get(cfg, "training.batch_size", 8)))
    rng = np.random.default_rng(seed + 1)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    encoded = [
        (
            torch.as_tensor(tokenizer.encode(p.prompt_text, add_special=True)),
            torch.as_tensor(tokenizer.encode(p.chosen_text, add_special=False) + [tokenizer.eos_id]),
            torch.as_tensor(tokenizer.encode(p.rejected_text, add_special=False) + [tokenizer.eos_id]),
        )
        for p in pairs
    ]
    step = 0
    epoch_losses: List[float] = []
    for epoch in range(epochs):
        order = rng.permutation(len(encoded))
        running, count = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = [encoded[i] for i in order[start : start + batch_size]]
            optimizer.zero_grad()
            pol_c, pol_r, ref_c, ref_r = [], [], [], []
            with torch.no_grad():
                for inp, ch, rj in batch:
                    ref_c.append(ref_policy.logprob(inp, ch))
                    ref_r.append(ref_policy.logprob(inp, rj))
            for inp, ch, rj in batch:
                pol_c.append(policy.logprob(inp, ch))
                pol_r.append(policy.logprob(inp, rj))
            loss = dpo_loss_torch(
                torch.stack(pol_c), torch.stack(pol_r), torch.stack(ref_c), torch.stack(ref_r), beta
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            running += float(loss)
            count += 1
            step += 1
        epoch_loss = running / max(count, 1)
        epoch_losses.append(epoch_loss)
        metrics.log(step, phase="dpo", epoch=epoch, loss=epoch_loss, beta=beta)
    return {
        "loss": float(np.mean(epoch_losses)) if epoch_losses else None,
        "n_pairs": len(pairs),
        "beta": float(beta),
        "steps": step,
    }


def _run_rl_phase(
    policy: Any,
    samples: Sequence[DecompositionSample],
    dataset: Sequence[SFTExample],
    tokenizer: SimpleWordTokenizer,
    rollout_hook: Optional[Callable[[DecompositionSample], Dict[str, Any]]],
    cfg: Any,
    metrics: MetricsLogger,
    seed: int,
) -> Dict[str, Any]:
    """Run the LGD-3 advantage-conditioned offline phase (torch-gated).

    Collects rollouts (injected sim hook per sample, else the deterministic
    MOCK collector), assembles §7.1 rewards, converts them to RECAP-style
    weights (:func:`lgd3_recap_weights`, §5.6) and performs advantage-
    weighted decomposition supervision (RECAP-style offline objective,
    proposal §7.1 LGD-3 / §5.6).

    Args:
        policy: Trainable decomposer (``loss`` API).
        samples: Decomposition samples (rollout inputs).
        dataset: Parallel SFT dataset (targets distilled under weights).
        tokenizer: Fitted tokenizer.
        rollout_hook: Optional per-sample sim hook
            ``sample -> rollout dict`` (TODO server: Isaac Sim / LocoMan
            harness, §8.1); ``None`` → :func:`collect_mock_rollouts`.
        cfg: Merged config (``lgd.reward.*``, ``tta.beta``, ``training.*``).
        metrics: Metrics logger.
        seed: RNG seed.

    Returns:
        Summary dict (``loss``, ``mean_reward``, ``n_rollouts``, ``weights``).

    Raises:
        RuntimeError: If torch is not installed.
        ValueError: On sample/dataset length mismatch.
    """
    torch = _import_torch()
    if len(samples) != len(dataset):
        raise ValueError("rollout samples and dataset must align (one per trajectory)")
    params = _reward_params(cfg)
    if rollout_hook is not None:
        rollouts = [rollout_hook(s) for s in samples]
    else:
        rollouts = collect_mock_rollouts(samples, seed=seed)
    rewards, advantages = [], []
    for ro in rollouts:
        out = assemble_lgd3_reward(
            ro["energy_decreases"],
            ro.get("task_success"),
            int(ro.get("chain_length", 1)),
            int(ro.get("repair_count", 0)),
            **params,
        )
        rewards.append(out["reward"])
        advantages.append(out["advantage"])
    recap_beta = float(_cfg_get(cfg, "tta.beta", 1.0))
    weights = lgd3_recap_weights(rewards, beta=recap_beta)

    epochs = max(1, int(_cfg_get(cfg, "training.epochs", 1)))
    lr = float(_cfg_get(cfg, "training.lr", 2.0e-5))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    encoded = [_encode_example(tokenizer, ex.instruction_text, ex.target_text) for ex in dataset]
    step = 0
    epoch_losses: List[float] = []
    n = len(encoded)
    for epoch in range(epochs):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        for i in range(n):
            inp, tgt = encoded[i]
            loss_i = policy.loss(torch.as_tensor(inp), torch.as_tensor(tgt))
            total = total + float(weights[i]) * loss_i.reshape(())
        total.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        step += 1
        epoch_loss = float(total) / max(n, 1)
        epoch_losses.append(epoch_loss)
        metrics.log(step, phase="rl", epoch=epoch, loss=epoch_loss, mean_reward=float(np.mean(rewards)))
    return {
        "loss": float(np.mean(epoch_losses)) if epoch_losses else None,
        "mean_reward": float(np.mean(rewards)) if rewards else None,
        "n_rollouts": len(rollouts),
        "weights": weights.tolist(),
        "advantages": [a.tolist() for a in advantages],
    }


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def prepare_lgd_data(
    cfg: Any = None,
    mock: bool = True,
    seed: int = 0,
    corruptions: Optional[Sequence[str]] = None,
    injections: Optional[Mapping[str, Any]] = None,
    bank: Optional[ReferenceBank] = None,
    instructions: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Prepare all LGD data structures torch-free (bank → samples → pairs).

    This is the locally testable core of :func:`stage_d_lgd_run`: reference
    bank resolution (loaded ``.npz`` or deterministic synthetic MOCK bank),
    decomposition samples, SFT dataset, tokenizer, corruption callables and
    DPO pairs — no torch, no model construction.

    Args:
        cfg: Merged config (reads ``reference_bank.path``, ``data.synthetic``,
            ``lgd.corruptions``, ``lgd.n_synth_traj``); ``None`` → synthetic.
        mock: Mock flag (synthetic bank fallback when the path is missing).
        seed: RNG seed.
        corruptions: Corruption names (default: config or all six).
        injections: Pluggable corruption injections (see
            :func:`build_corruptors`).
        bank: Pre-built bank override.
        instructions: Pre-built instruction mapping override.

    Returns:
        Dict with ``bank``, ``instructions``, ``samples``, ``dataset``,
        ``tokenizer``, ``corruptors``, ``pairs``, ``pair_stats``.
    """
    if bank is None:
        bank, instructions = _resolve_reference_bank(cfg, mock, seed)
    samples = build_decomposition_samples(bank, instructions=instructions)
    dataset = build_sft_dataset(samples)
    corpus = [ex.instruction_text for ex in dataset] + [ex.target_text for ex in dataset]
    tokenizer = SimpleWordTokenizer.fit(corpus)
    names = list(corruptions) if corruptions is not None else [
        str(c) for c in _cfg_get(cfg, "lgd.corruptions", list(CORRUPTION_NAMES))
    ]
    corruptors = build_corruptors(names, injections=injections)
    pairs, pair_stats = build_dpo_pairs(samples, corruptors, rng=np.random.default_rng(seed + 2))
    return {
        "bank": bank,
        "instructions": instructions,
        "samples": samples,
        "dataset": dataset,
        "tokenizer": tokenizer,
        "corruptors": corruptors,
        "pairs": pairs,
        "pair_stats": pair_stats,
    }


def _resolve_reference_bank(cfg: Any, mock: bool, seed: int) -> Tuple[ReferenceBank, Optional[Dict[str, str]]]:
    """Resolve the reference bank from config (load / synthetic fallback).

    Args:
        cfg: Merged config (``reference_bank.path``, ``data.synthetic``,
            ``lgd.n_synth_traj``).
        mock: Mock flag — allows the synthetic fallback on a missing path.
        seed: Synthetic-bank seed.

    Returns:
        ``(bank, instructions)`` — instructions is ``None`` for loaded banks
        (the ``.npz`` format does not persist them; degraded prompt side).

    Raises:
        FileNotFoundError: If the configured path is missing and the
            synthetic fallback is not allowed.
    """
    path = _cfg_get(cfg, "reference_bank.path", None)
    if path:
        p = Path(str(path))
        if p.exists():
            return ReferenceBank.load(p), None
        if not (mock or bool(_cfg_get(cfg, "data.synthetic", False))):
            raise FileNotFoundError(f"reference_bank.path not found: {p}")
        logger.warning("reference_bank.path %s missing — falling back to the synthetic MOCK bank", p)
    n_traj = int(_cfg_get(cfg, "lgd.n_synth_traj", 4))
    return build_synthetic_reference_bank(seed=seed, n_traj=n_traj)


def stage_d_lgd_run(
    cfg: Any,
    mock: bool = False,
    *,
    rollout_hook: Optional[Callable[[DecompositionSample], Dict[str, Any]]] = None,
    vlm_loader: Optional[Callable[[Any, Any], Any]] = None,
    corruption_injections: Optional[Mapping[str, Any]] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Run Stage D-LGD: the §7.1 three-phase decomposer training.

    Contract (INTERFACES §4.13): ``stage_d_lgd_run(cfg, mock=False,
    **overrides) -> dict`` returning losses, checkpoint path and MetricsLogger
    path. Phases come from ``lgd.phases`` (default ``[sft, dpo, rl]``):

    * ``sft`` — LGD-1 reference SFT on the bank decompositions;
    * ``dpo`` — LGD-2 adversarial preference over the six corruptions
      (``lgd.corruptions``), β = ``rag.beta_dpo``;
    * ``rl`` — LGD-3 execution-grounded advantage-conditioned offline
      objective over collected rollouts (``lgd.reward.*``; sim hook TODO
      server, mock transitions for smoke).

    Training requires torch (server-side); the data/corruption/reward logic
    above is torch-free and locally testable.

    Args:
        cfg: Merged config (jaguar.config.Config or nested dict).
        mock: Mock mode — synthetic data + MOCK transformer; outputs carry
            :data:`MOCK_LABEL`.
        rollout_hook: Optional per-sample sim hook for LGD-3
            (``sample -> rollout dict``; TODO server integration).
        vlm_loader: Optional real-VLM loader injection
            ``(model_path, cfg) -> module``.
        corruption_injections: Pluggable LGD-2 corruption injections
            (callable overrides or kwargs bindings, see :func:`build_corruptors`).
        **overrides: Dotted config overrides applied before running
            (e.g. ``training.epochs=2``).

    Returns:
        Summary dict with ``stage``/``phase``/``mock``/``seed``/``phases``/
        ``losses``/``n_samples``/``n_dpo_pairs``/``beta_dpo``/
        ``reward_params``/``metrics_path``/``checkpoint``/``label`` and
        honest-note fields.

    Raises:
        RuntimeError: If torch is missing (training phases) — clear error.
        ValueError: On unknown phase/corruption names.
        FileNotFoundError: On a missing ``reference_bank.path`` without the
            synthetic fallback.
    """
    cfg = _apply_overrides(cfg, overrides)
    seed = int(_cfg_get(cfg, "training.seed", _cfg_get(cfg, "seed", 0)) or 0)
    set_seed(seed)
    phases = [str(p) for p in _cfg_get(cfg, "lgd.phases", ["sft", "dpo", "rl"])]
    unknown = [p for p in phases if p not in ("sft", "dpo", "rl")]
    if unknown:
        raise ValueError(f"unknown LGD phases {unknown}; allowed: sft/dpo/rl")
    corruption_names = [
        str(c) for c in _cfg_get(cfg, "lgd.corruptions", list(CORRUPTION_NAMES))
    ]
    unknown_c = [c for c in corruption_names if c not in CORRUPTIONS]
    if unknown_c:
        raise ValueError(f"unknown corruptions {unknown_c}; available: {sorted(CORRUPTIONS)}")
    beta_dpo = float(_cfg_get(cfg, "rag.beta_dpo", 0.1))

    output_dir = Path(str(_cfg_get(cfg, "training.output_dir", "outputs")))
    run_dir = output_dir / "stage_d_lgd"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = MetricsLogger(run_dir / "metrics.jsonl")

    # -- torch-free data preparation (§7.1 LGD-1/2 inputs) -------------------
    data = prepare_lgd_data(
        cfg, mock=mock, seed=seed, corruptions=corruption_names,
        injections=corruption_injections,
    )
    samples, dataset = data["samples"], data["dataset"]
    tokenizer, pairs = data["tokenizer"], data["pairs"]
    logger.info(
        "LGD data ready: %d samples, %d SFT examples, %d DPO pairs (vocab %d)",
        len(samples), len(dataset), len(pairs), tokenizer.vocab_size,
    )

    # -- torch-gated model construction + training ---------------------------
    _import_torch()  # clear RuntimeError when torch is absent (server path)
    max_len = 256
    for ex in dataset:
        max_len = max(max_len, len(tokenizer.encode(ex.instruction_text)) + len(tokenizer.encode(ex.target_text)) + 8)
    vlm = build_decomposer_vlm(
        cfg, mock=mock, seed=seed, vocab_size=tokenizer.vocab_size,
        max_len=min(max_len + 8, 512), vlm_loader=vlm_loader, tokenizer=tokenizer,
    )
    losses: Dict[str, Any] = {}
    if "sft" in phases:
        losses["sft"] = _run_sft_phase(vlm, dataset, tokenizer, cfg, metrics, seed)
    if "dpo" in phases:
        if not pairs:
            logger.warning("LGD-2 produced no non-degenerate pairs — skipping DPO phase")
        else:
            ref_policy = copy.deepcopy(vlm)
            for p in ref_policy.parameters():
                p.requires_grad_(False)
            ref_policy.eval()
            losses["dpo"] = _run_dpo_phase(
                vlm, ref_policy, pairs, tokenizer, beta_dpo, cfg, metrics, seed
            )
    if "rl" in phases:
        losses["rl"] = _run_rl_phase(
            vlm, samples, dataset, tokenizer, rollout_hook, cfg, metrics, seed
        )

    # -- checkpoint + summary --------------------------------------------------
    checkpoint: Optional[str] = None
    if losses:
        ckpt_path = run_dir / "stage_d_lgd_final.pt"
        save_checkpoint(
            ckpt_path,
            {"model": vlm.state_dict()},
            metadata={"stage": "d", "phase": "lgd", "mock": bool(mock), "seed": seed},
        )
        checkpoint = str(ckpt_path)
    metrics.log(
        0, phase="summary",
        n_samples=len(samples), n_dpo_pairs=len(pairs),
        **{f"loss_{k}": (v.get("loss") if isinstance(v, dict) else v) for k, v in losses.items()},
    )
    summary: Dict[str, Any] = {
        "stage": "d",
        "phase": "lgd",
        "mock": bool(mock),
        "seed": seed,
        "phases": phases,
        "corruptions": corruption_names,
        "n_samples": len(samples),
        "n_dpo_pairs": len(pairs),
        "pair_stats": data["pair_stats"],
        "beta_dpo": beta_dpo,
        "reward_params": _reward_params(cfg),
        "losses": losses,
        "metrics_path": str(run_dir / "metrics.jsonl"),
        "checkpoint": checkpoint,
        "base_trainer_available": _try_base_trainer() is not None,
        "honest_notes": [
            "lgd.reward.* weights (w_energy/penalties) are [目標] placeholders pending pilot calibration (proposal §8.11)",
            "LGD-3 rollouts are MOCK sim-hook stubs until the server sim integration (Isaac Sim / LocoMan harness, §8.1)",
        ],
    }
    if mock:
        summary["label"] = MOCK_LABEL
    return summary