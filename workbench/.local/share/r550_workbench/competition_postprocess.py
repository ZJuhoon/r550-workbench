#!/usr/bin/env python3
"""Target-conditioned YOLO post-processing for the seven competition items.

This module does not replace YOLO. It converts low-confidence systemic
confusions (sports ball/apple/orange and remote/keyboard) into explicitly
guarded alias evidence, adds image-shape/color checks, and applies temporal
confirmation. Unknown or contradictory evidence is rejected.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import cv2
import numpy as np


COMPETITION_CLASSES = (
    "apple",
    "book",
    "orange",
    "cup",
    "banana",
    "keyboard",
    "scissors",
)


@dataclass(frozen=True)
class AliasRule:
    source_class: str
    minimum_confidence: float
    minimum_aspect_ratio: float = 0.0
    maximum_aspect_ratio: float = float("inf")
    minimum_red_fraction: float = 0.0
    maximum_red_fraction: float = 1.0
    minimum_orange_fraction: float = 0.0
    maximum_orange_fraction: float = 1.0
    minimum_edge_density: float = 0.0


@dataclass(frozen=True)
class ClassProfile:
    direct_threshold: float
    strong_direct_threshold: float | None = None
    direct_min_aspect_ratio: float = 0.0
    direct_max_aspect_ratio: float = float("inf")
    direct_min_red_fraction: float = 0.0
    direct_max_red_fraction: float = 1.0
    direct_min_orange_fraction: float = 0.0
    direct_max_orange_fraction: float = 1.0
    aliases: tuple[AliasRule, ...] = ()


PROFILES: dict[str, ClassProfile] = {
    "apple": ClassProfile(
        direct_threshold=0.20,
        strong_direct_threshold=0.80,
        direct_min_aspect_ratio=0.72,
        direct_max_aspect_ratio=1.38,
        direct_min_red_fraction=0.45,
        direct_max_orange_fraction=0.75,
        aliases=(
            AliasRule(
                source_class="sports ball",
                minimum_confidence=0.42,
                minimum_aspect_ratio=0.72,
                maximum_aspect_ratio=1.38,
                minimum_red_fraction=0.45,
                maximum_orange_fraction=0.75,
            ),
        ),
    ),
    "book": ClassProfile(
        direct_threshold=0.14,
        direct_min_aspect_ratio=0.85,
        direct_max_aspect_ratio=1.80,
    ),
    "orange": ClassProfile(
        direct_threshold=0.48,
        direct_min_aspect_ratio=0.72,
        direct_max_aspect_ratio=1.38,
        direct_max_red_fraction=0.25,
        direct_min_orange_fraction=0.55,
        aliases=(
            AliasRule(
                source_class="sports ball",
                minimum_confidence=0.45,
                minimum_aspect_ratio=0.72,
                maximum_aspect_ratio=1.38,
                maximum_red_fraction=0.25,
                minimum_orange_fraction=0.55,
            ),
        ),
    ),
    "cup": ClassProfile(
        direct_threshold=0.40,
        direct_min_aspect_ratio=0.60,
        direct_max_aspect_ratio=1.50,
    ),
    "banana": ClassProfile(
        direct_threshold=0.55,
        direct_min_aspect_ratio=0.30,
        direct_max_aspect_ratio=2.25,
    ),
    "keyboard": ClassProfile(
        direct_threshold=0.45,
        direct_min_aspect_ratio=1.15,
        direct_max_aspect_ratio=3.50,
        aliases=(
            AliasRule(
                source_class="remote",
                minimum_confidence=0.82,
                minimum_aspect_ratio=1.25,
                maximum_aspect_ratio=3.50,
                minimum_edge_density=0.055,
            ),
        ),
    ),
    "scissors": ClassProfile(
        direct_threshold=0.42,
        strong_direct_threshold=0.90,
        direct_min_aspect_ratio=1.30,
        direct_max_aspect_ratio=5.00,
    ),
}


@dataclass
class CropFeatures:
    aspect_ratio: float
    area_fraction: float
    red_fraction: float
    orange_fraction: float
    yellow_fraction: float
    edge_density: float
    mean_saturation: float


@dataclass
class TargetEvidence:
    class_name: str
    confidence: float
    calibrated_score: float
    source_class: str
    variant: str
    box: tuple[int, int, int, int]
    features: CropFeatures
    rule: str


@dataclass
class TargetDecision:
    target: str
    accepted: bool
    score: float
    reason: str
    evidence: list[TargetEvidence] = field(default_factory=list)
    variant_count: int = 0


@dataclass
class VoteResult:
    confirmed: bool
    hits: int
    frames: int
    span_seconds: float
    score: float
    reason: str


def extract_crop_features(
    image: np.ndarray,
    box: Iterable[float],
) -> CropFeatures:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in box)
    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(x1 + 1, min(width, int(round(x2))))
    y2 = max(y1 + 1, min(height, int(round(y2))))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError(f"Empty crop for box {(x1, y1, x2, y2)}")

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    red_mask = ((hue < 5) | (hue > 170)) & (saturation > 90) & (value > 45)
    orange_mask = (
        (hue >= 5)
        & (hue < 35)
        & (saturation > 100)
        & (value > 45)
    )
    yellow_mask = (
        (hue >= 20)
        & (hue < 40)
        & (saturation > 90)
        & (value > 80)
    )
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160) > 0
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    return CropFeatures(
        aspect_ratio=box_width / box_height,
        area_fraction=(box_width * box_height) / (width * height),
        red_fraction=float(red_mask.mean()),
        orange_fraction=float(orange_mask.mean()),
        yellow_fraction=float(yellow_mask.mean()),
        edge_density=float(edges.mean()),
        mean_saturation=float(saturation.mean()),
    )


def is_floor_like_table(
    image: np.ndarray,
    box: Iterable[float],
) -> bool:
    """Reject broad, low-texture lower-frame boxes that are usually floor.

    A real table viewed from the side has visible structure or a raised lower
    edge. The false-positive pattern observed on the R550 camera is a very
    wide box that starts in the lower half, reaches the bottom edge and covers
    much of the floor with low saturation and very few strong edges.
    """

    image_height, image_width = image.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in box)
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    area_fraction = (
        (min(image_width, max(0.0, x2)) - max(0.0, x1))
        * (min(image_height, max(0.0, y2)) - max(0.0, y1))
    ) / float(image_width * image_height)
    center_y = (y1 + y2) / (2.0 * image_height)
    bottom_fraction = y2 / float(image_height)
    width_fraction = box_width / float(image_width)
    height_fraction = box_height / float(image_height)
    features = extract_crop_features(image, box)
    lower_frame_floor = all(
        (
            center_y >= 0.62,
            bottom_fraction >= 0.92,
            width_fraction >= 0.42,
            height_fraction >= 0.18,
            area_fraction >= 0.16,
            features.mean_saturation <= 95.0,
            features.edge_density <= 0.075,
        )
    )
    full_frame_floor = all(
        (
            area_fraction >= 0.82,
            width_fraction >= 0.88,
            y1 / float(image_height) <= 0.25,
            bottom_fraction >= 0.92,
        )
    )
    return lower_frame_floor or full_frame_floor


def _passes_alias_rule(features: CropFeatures, rule: AliasRule) -> bool:
    return all(
        (
            rule.minimum_aspect_ratio
            <= features.aspect_ratio
            <= rule.maximum_aspect_ratio,
            rule.minimum_red_fraction
            <= features.red_fraction
            <= rule.maximum_red_fraction,
            rule.minimum_orange_fraction
            <= features.orange_fraction
            <= rule.maximum_orange_fraction,
            features.edge_density >= rule.minimum_edge_density,
        )
    )


def target_decision(
    target: str,
    image_path: str,
    predictions_by_variant: dict[str, list[dict[str, Any]]],
    image: np.ndarray | None = None,
    *,
    minimum_confidence_for_class: Callable[[str], float] | None = None,
) -> TargetDecision:
    if target not in PROFILES:
        raise ValueError(f"Unsupported target: {target}")
    image_array = (
        image if image is not None else cv2.imread(image_path, cv2.IMREAD_COLOR)
    )
    if image_array is None:
        raise RuntimeError(f"Cannot read image: {image_path}")
    profile = PROFILES[target]
    evidence: list[TargetEvidence] = []
    variants: set[str] = set()
    target_threshold = (
        minimum_confidence_for_class(target) if minimum_confidence_for_class else 0.0
    )

    for variant, predictions in predictions_by_variant.items():
        for prediction in predictions:
            class_name = str(prediction["class"])
            confidence = float(prediction["confidence"])
            if minimum_confidence_for_class is not None and confidence < max(
                target_threshold, minimum_confidence_for_class(class_name)
            ):
                continue
            box = tuple(float(value) for value in prediction["box"])
            if (
                class_name == "dining table"
                and confidence < 0.90
                and is_floor_like_table(image_array, box)
            ):
                continue
            features = extract_crop_features(image_array, box)
            strong_direct = (
                class_name == target
                and profile.strong_direct_threshold is not None
                and confidence >= profile.strong_direct_threshold
            )
            if (
                class_name == target
                and confidence >= profile.direct_threshold
                and (
                    strong_direct
                    or (
                        profile.direct_min_aspect_ratio
                        <= features.aspect_ratio
                        <= profile.direct_max_aspect_ratio
                        and profile.direct_min_red_fraction
                        <= features.red_fraction
                        <= profile.direct_max_red_fraction
                        and profile.direct_min_orange_fraction
                        <= features.orange_fraction
                        <= profile.direct_max_orange_fraction
                    )
                )
            ):
                evidence.append(
                    TargetEvidence(
                        class_name=target,
                        confidence=confidence,
                        calibrated_score=confidence,
                        source_class=class_name,
                        variant=variant,
                        box=tuple(int(value) for value in box),
                        features=features,
                        rule="direct",
                    )
                )
                variants.add(variant)
            for alias_rule in profile.aliases:
                if (
                    class_name == alias_rule.source_class
                    and confidence >= alias_rule.minimum_confidence
                    and _passes_alias_rule(features, alias_rule)
                ):
                    evidence.append(
                        TargetEvidence(
                            class_name=target,
                            confidence=confidence,
                            calibrated_score=confidence,
                            source_class=class_name,
                            variant=variant,
                            box=tuple(int(value) for value in box),
                            features=features,
                            rule=f"alias:{class_name}->{target}",
                        )
                    )
                    variants.add(variant)

    evidence.sort(key=lambda item: item.calibrated_score, reverse=True)
    if not evidence:
        return TargetDecision(
            target=target,
            accepted=False,
            score=0.0,
            reason="no_profile_evidence",
        )

    best = evidence[0]
    # One strong run is sufficient only above a high score. Lower-confidence
    # alias/direct evidence must be reproduced by at least two independent runs.
    strong_single_run = best.calibrated_score >= 0.85
    reproduced = len(variants) >= 2
    accepted = strong_single_run or reproduced
    reason = (
        "confirmed_strong"
        if strong_single_run
        else "confirmed_reproduced"
        if reproduced
        else "single_run_only"
    )
    return TargetDecision(
        target=target,
        accepted=accepted,
        score=best.calibrated_score,
        reason=reason,
        evidence=evidence,
        variant_count=len(variants),
    )


class StableTargetVoter:
    """Sliding-window target confirmation with bounded memory."""

    def __init__(
        self,
        required_hits: int = 3,
        window_frames: int = 5,
        minimum_duration_s: float = 0.50,
    ) -> None:
        if required_hits < 1 or window_frames < required_hits:
            raise ValueError("Invalid voting window")
        self.required_hits = required_hits
        self.window_frames = window_frames
        self.minimum_duration_s = minimum_duration_s
        self.target = ""
        self.samples: list[tuple[float, bool, float]] = []

    def reset(self, target: str = "") -> None:
        self.target = target
        self.samples.clear()

    def update(
        self,
        target: str,
        accepted: bool,
        score: float,
        timestamp: float | None = None,
    ) -> VoteResult:
        now = time.monotonic() if timestamp is None else float(timestamp)
        if target != self.target:
            self.reset(target)
        self.samples.append((now, bool(accepted), float(score)))
        self.samples = self.samples[-self.window_frames :]
        hits = sum(1 for _stamp, hit, _score in self.samples if hit)
        span = (
            self.samples[-1][0] - self.samples[0][0]
            if len(self.samples) >= 2
            else 0.0
        )
        confirmed = (
            hits >= self.required_hits
            and span >= self.minimum_duration_s
        )
        accepted_scores = [
            score for _stamp, hit, score in self.samples if hit
        ]
        return VoteResult(
            confirmed=confirmed,
            hits=hits,
            frames=len(self.samples),
            span_seconds=round(span, 4),
            score=max(accepted_scores, default=0.0),
            reason="confirmed" if confirmed else "collecting_votes",
        )


def decision_as_dict(decision: TargetDecision) -> dict[str, Any]:
    return {
        "target": decision.target,
        "accepted": decision.accepted,
        "score": round(decision.score, 6),
        "reason": decision.reason,
        "variant_count": decision.variant_count,
        "evidence": [
            {
                "source_class": item.source_class,
                "confidence": round(item.confidence, 6),
                "variant": item.variant,
                "rule": item.rule,
                "box": list(item.box),
                "features": {
                    "aspect_ratio": round(item.features.aspect_ratio, 5),
                    "area_fraction": round(item.features.area_fraction, 5),
                    "red_fraction": round(item.features.red_fraction, 5),
                    "orange_fraction": round(item.features.orange_fraction, 5),
                    "yellow_fraction": round(item.features.yellow_fraction, 5),
                    "edge_density": round(item.features.edge_density, 5),
                    "mean_saturation": round(
                        item.features.mean_saturation,
                        3,
                    ),
                },
            }
            for item in decision.evidence[:10]
        ],
    }
