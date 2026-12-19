#!/usr/bin/env python3
"""Target-specific screen for classes outside the seven-item profile set.

The seven competition objects use ``competition_postprocess``. This module
guards the remaining workbench targets (chair, table, bottle, phone, remote,
mouse, TV and person) where a generic confidence threshold can latch onto the floor,
walls or other broad low-texture regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from competition_postprocess import StableTargetVoter, VoteResult


@dataclass(frozen=True)
class TargetGuardConfig:
    minimum_confidence: float
    minimum_width_fraction: float = 0.0
    minimum_height_fraction: float = 0.0
    minimum_area_fraction: float = 0.003
    maximum_area_fraction: float = 0.88
    minimum_aspect_ratio: float = 0.0
    maximum_aspect_ratio: float = float("inf")


@dataclass(frozen=True)
class GuardFeatures:
    width_fraction: float
    height_fraction: float
    area_fraction: float
    aspect_ratio: float
    center_y_fraction: float
    bottom_fraction: float
    mean_saturation: float
    edge_density: float


@dataclass(frozen=True)
class GuardResult:
    target: str
    accepted: bool
    confidence: float
    score: float
    reason: str
    box: tuple[int, int, int, int]
    features: GuardFeatures


TARGET_CONFIGS: dict[str, TargetGuardConfig] = {
    "mouse": TargetGuardConfig(minimum_confidence=0.60),
    "bottle": TargetGuardConfig(
        minimum_confidence=0.55,
        minimum_height_fraction=0.10,
        maximum_area_fraction=0.55,
        minimum_aspect_ratio=0.20,
        maximum_aspect_ratio=1.05,
    ),
    "cell phone": TargetGuardConfig(
        minimum_confidence=0.60,
        minimum_area_fraction=0.003,
        maximum_area_fraction=0.30,
        minimum_aspect_ratio=0.30,
        maximum_aspect_ratio=1.35,
    ),
    "remote": TargetGuardConfig(
        minimum_confidence=0.65,
        minimum_area_fraction=0.004,
        maximum_area_fraction=0.35,
        minimum_aspect_ratio=1.00,
        maximum_aspect_ratio=4.50,
    ),
    "chair": TargetGuardConfig(
        minimum_confidence=0.65,
        minimum_width_fraction=0.08,
        minimum_height_fraction=0.18,
        minimum_area_fraction=0.012,
        maximum_area_fraction=0.76,
        minimum_aspect_ratio=0.28,
        maximum_aspect_ratio=1.85,
    ),
    "dining table": TargetGuardConfig(
        minimum_confidence=0.70,
        minimum_width_fraction=0.20,
        minimum_height_fraction=0.045,
        minimum_area_fraction=0.025,
        maximum_area_fraction=0.72,
        minimum_aspect_ratio=1.05,
        maximum_aspect_ratio=4.80,
    ),
    "tv": TargetGuardConfig(
        minimum_confidence=0.65,
        minimum_width_fraction=0.16,
        minimum_height_fraction=0.08,
        minimum_area_fraction=0.012,
        maximum_area_fraction=0.72,
        minimum_aspect_ratio=1.10,
        maximum_aspect_ratio=3.20,
    ),
    "person": TargetGuardConfig(
        minimum_confidence=0.62,
        minimum_height_fraction=0.38,
        minimum_area_fraction=0.025,
        maximum_area_fraction=0.85,
        minimum_aspect_ratio=0.25,
        maximum_aspect_ratio=1.35,
    ),
}


def _clip_box(
    box: Iterable[float],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    values = tuple(float(value) for value in box)
    if len(values) != 4 or not all(np.isfinite(values)):
        raise ValueError("bounding box must contain four finite coordinates")
    x1, y1, x2, y2 = values
    x1 = max(0, min(frame_width - 1, int(round(x1))))
    y1 = max(0, min(frame_height - 1, int(round(y1))))
    x2 = max(x1 + 1, min(frame_width, int(round(x2))))
    y2 = max(y1 + 1, min(frame_height, int(round(y2))))
    return x1, y1, x2, y2


def _features(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
) -> GuardFeatures:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 145) > 0
    return GuardFeatures(
        width_fraction=width / frame_width,
        height_fraction=height / frame_height,
        area_fraction=(width * height) / (frame_width * frame_height),
        aspect_ratio=width / height,
        center_y_fraction=((y1 + y2) / 2.0) / frame_height,
        bottom_fraction=y2 / frame_height,
        mean_saturation=float(hsv[:, :, 1].mean()),
        edge_density=float(edges.mean()),
    )


def _floor_like(features: GuardFeatures) -> bool:
    """Reject the broad, flat foreground patches that commonly become a table."""

    return bool(
        features.area_fraction >= 0.32
        and features.center_y_fraction >= 0.62
        and features.edge_density <= 0.035
        and features.mean_saturation <= 42.0
    )


def screen_target_candidate(
    frame: np.ndarray,
    target: str,
    box: Iterable[float],
    confidence: float,
    *,
    minimum_confidence: float | None = None,
) -> GuardResult:
    """Validate one non-seven-item target detection against its own profile."""

    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a BGR image")
    config = TARGET_CONFIGS.get(target)
    if config is None:
        raise ValueError(f"unsupported guarded target: {target}")

    frame_height, frame_width = frame.shape[:2]
    clipped = _clip_box(box, frame_width, frame_height)
    features = _features(frame, clipped)
    score = max(0.0, min(1.0, float(confidence)))

    reason = ""
    if score < (config.minimum_confidence if minimum_confidence is None else minimum_confidence):
        reason = "confidence_below_target_threshold"
    elif not config.minimum_aspect_ratio <= features.aspect_ratio <= config.maximum_aspect_ratio:
        reason = "aspect_ratio_out_of_range"
    elif features.width_fraction < config.minimum_width_fraction:
        reason = "candidate_too_narrow"
    elif features.height_fraction < config.minimum_height_fraction:
        reason = "candidate_too_short"
    elif not config.minimum_area_fraction <= features.area_fraction <= config.maximum_area_fraction:
        reason = "candidate_area_out_of_range"
    elif target in {"chair", "dining table"} and _floor_like(features):
        reason = "rejected_floor_like_foreground"
    elif (
        target == "dining table"
        and features.bottom_fraction >= 0.995
        and features.center_y_fraction >= 0.67
        and features.edge_density <= 0.025
    ):
        reason = "rejected_textureless_bottom_region"
    else:
        reason = "accepted"

    return GuardResult(
        target=target,
        accepted=reason == "accepted",
        confidence=score,
        score=score,
        reason=reason,
        box=clipped,
        features=features,
    )


class GuardedTargetVoter:
    """Use a stricter temporal vote for large background-prone classes."""

    def __init__(self) -> None:
        self._voters: dict[str, StableTargetVoter] = {}

    def reset(self, target: str = "") -> None:
        if target:
            self._voters.pop(target, None)
        else:
            self._voters.clear()

    def update(
        self,
        target: str,
        accepted: bool,
        score: float,
        timestamp: float | None = None,
    ) -> VoteResult:
        voter = self._voters.get(target)
        if voter is None:
            if target in {"chair", "dining table", "person"}:
                voter = StableTargetVoter(
                    required_hits=4,
                    window_frames=9,
                    minimum_duration_s=0.65,
                )
            else:
                voter = StableTargetVoter(
                    required_hits=3,
                    window_frames=6,
                    minimum_duration_s=0.65,
                )
            self._voters[target] = voter
        return voter.update(target, accepted, score, timestamp)
