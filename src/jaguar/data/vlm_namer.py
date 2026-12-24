"""Stage S sub-task naming via an OpenAI-compatible VLM endpoint (E3).

The LocoMan release carries no sub-task labels (verified 2026-12-24, R6);
Stage S *generates* them: segmentation proposes boundaries, and this namer
asks a vision-language model to name each segment from its keyframes plus
the task instruction. Discipline:

* **Honesty (INTERFACES §7.4)** — VLM text is machine-generated: named/
  failed counts land in the Stage S summary; the QC sheet (human review,
  kappa >= 0.7) stays the guard; endpoint failures degrade to the
  deterministic template, never silently.
* **Determinism** — temperature 0; ``reasoning_effort="none"`` verified
  accepted by the user-hosted basalt endpoint (2026-12-24). Default "high"
  reasoning eats small ``max_tokens`` budgets and yields null content.
* **Deps** — stdlib ``urllib`` + PIL/numpy only (torch-free, §0.3).
* The endpoint is deployment-specific: configure at runtime
  (``--set stage_s.vlm_namer.endpoint=...``); never commit LAN URLs to the
  public repo.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "VlmNamerError",
    "OpenAICompatibleVlmNamer",
    "build_vlm_namer_from_cfg",
]

DEFAULT_MAX_TEXT_CHARS = 200

_SYSTEM_PROMPT = (
    "You are a sub-task annotator for humanoid robot teleoperation demos. "
    "Given keyframes of one segment and the overall task instruction, name "
    "the sub-task this segment accomplishes. Reply with ONLY the sub-task "
    "text: a short imperative phrase (max 12 words), in the same language "
    "as the instruction. No quotes, no numbering, no explanation."
)


class VlmNamerError(RuntimeError):
    """VLM naming call failed (endpoint error, null/empty content, bad parse)."""


def _frame_to_data_uri(frame: np.ndarray) -> str:
    """Convert a ``(3,H,W)`` uint8 frame to a PNG base64 data URI.

    Args:
        frame: CHW uint8 image (other dtypes are clipped/cast defensively).

    Returns:
        ``data:image/png;base64,...`` URI.

    Raises:
        ValueError: On non-CHW input.
    """
    from PIL import Image  # lazy: keep module import light

    if frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError(f"frame must be (3,H,W), got {frame.shape}")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    img = Image.fromarray(frame.transpose(1, 2, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class OpenAICompatibleVlmNamer:
    """Names segments via an OpenAI-compatible ``/chat/completions`` endpoint.

    Args:
        endpoint: Base URL including ``/v1``; ``/chat/completions`` is
            appended.
        model: Model id served by the endpoint.
        temperature: Sampling temperature (0 = deterministic).
        max_tokens: Completion budget — must accommodate the model's
            reasoning tokens when reasoning is enabled.
        timeout_s: Per-request timeout.
        retries: Extra attempts after the first failure (exponential
            backoff, capped at 8 s).
        reasoning_effort: Optional reasoning-effort hint (e.g. ``"none"``);
            sent as ``reasoning_effort`` when not None.
        api_key_env: Optional env var name holding an API key; when set and
            present, sent as ``Authorization: Bearer <key>``.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 90.0,
        retries: int = 2,
        reasoning_effort: Optional[str] = "none",
        api_key_env: Optional[str] = None,
    ) -> None:
        if not endpoint:
            raise ValueError("endpoint must be non-empty")
        if not model:
            raise ValueError("model must be non-empty")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.retries = int(retries)
        self.reasoning_effort = reasoning_effort
        self.api_key_env = api_key_env

    # -- naming --------------------------------------------------------------

    def name_segment(
        self,
        frames: Sequence[np.ndarray],
        *,
        instruction: str,
        trajectory_id: str = "",
        start: int = -1,
        end: int = -1,
        segment_index: int = -1,
    ) -> str:
        """Name one segment from its keyframes + the task instruction.

        Args:
            frames: Keyframes as ``(3,H,W)`` uint8 arrays (start/middle/end).
            instruction: Overall task instruction (language anchor).
            trajectory_id: Provenance (prompt context only).
            start: Segment start frame (prompt context only).
            end: Segment end frame, exclusive (prompt context only).
            segment_index: Index of the segment within its trajectory.

        Returns:
            Sub-task text (stripped, length-capped).

        Raises:
            VlmNamerError: On endpoint failure after retries, null/empty
                content, or unparsable response.
        """
        if not frames:
            raise VlmNamerError("name_segment requires at least one frame")
        content: List[Dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _frame_to_data_uri(f)}}
            for f in frames
        ]
        content.append(
            {
                "type": "text",
                "text": (
                    f"Task instruction: {instruction}\n"
                    f"Segment {segment_index} (frames {start}-{end}) of trajectory "
                    f"{trajectory_id}: the attached images are its keyframes "
                    "(start / middle / end). Name the sub-task this segment "
                    "accomplishes."
                ),
            }
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if key:
                headers["Authorization"] = f"Bearer {key}"

        url = self.endpoint + "/chat/completions"
        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(min(2.0 ** attempt, 8.0))
            try:
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode(), headers=headers
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return self._extract_text(body)
            except (
                urllib.error.URLError,
                TimeoutError,
                ValueError,
                KeyError,
            ) as exc:
                last_err = exc
        raise VlmNamerError(
            f"VLM naming failed after {self.retries + 1} attempts: {last_err}"
        ) from last_err

    @staticmethod
    def _extract_text(body: Dict[str, Any]) -> str:
        """Parse and sanitize the chat-completion response.

        Args:
            body: Parsed JSON response body.

        Returns:
            Stripped sub-task text within ``DEFAULT_MAX_TEXT_CHARS``.

        Raises:
            VlmNamerError: On missing/null/empty content (e.g. the token
                budget was consumed by reasoning).
        """
        choices = body.get("choices") or []
        if not choices:
            raise VlmNamerError(f"no choices in response: {str(body)[:200]}")
        message = choices[0].get("message") or {}
        text = message.get("content")
        if text is None or not str(text).strip():
            raise VlmNamerError(
                "null/empty content (token budget consumed by reasoning? "
                "raise max_tokens or set reasoning_effort='none')"
            )
        text = str(text).strip().strip("\"'“”‘’")
        if len(text) > DEFAULT_MAX_TEXT_CHARS:
            text = text[:DEFAULT_MAX_TEXT_CHARS].rstrip()
        if not text:
            raise VlmNamerError("content sanitized to empty")
        return text


def build_vlm_namer_from_cfg(cfg: Any) -> Optional[OpenAICompatibleVlmNamer]:
    """Construct the namer from ``stage_s.vlm_namer.*`` config keys.

    Args:
        cfg: Merged config supporting dotted ``get``.

    Returns:
        The namer, or ``None`` when no endpoint is configured (callers then
        use the deterministic template fallback).

    Raises:
        ValueError: Endpoint configured but ``model`` missing.
    """
    endpoint = cfg.get("stage_s.vlm_namer.endpoint", None)
    if endpoint is None or str(endpoint).strip() == "":
        return None
    model = cfg.get("stage_s.vlm_namer.model", None)
    if model is None or str(model).strip() == "":
        raise ValueError(
            "stage_s.vlm_namer.endpoint set but stage_s.vlm_namer.model missing"
        )
    return OpenAICompatibleVlmNamer(
        endpoint=str(endpoint),
        model=str(model),
        temperature=float(cfg.get("stage_s.vlm_namer.temperature", 0.0)),
        max_tokens=int(cfg.get("stage_s.vlm_namer.max_tokens", 512)),
        timeout_s=float(cfg.get("stage_s.vlm_namer.timeout_s", 90.0)),
        retries=int(cfg.get("stage_s.vlm_namer.retries", 2)),
        reasoning_effort=cfg.get("stage_s.vlm_namer.reasoning_effort", "none"),
        api_key_env=cfg.get("stage_s.vlm_namer.api_key_env", None),
    )
