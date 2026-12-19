#!/usr/bin/env python3
"""Lazy multi-view detector intended for workbench integration."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from competition_postprocess import TargetDecision, target_decision


FAST_VIEWS = (
    ("baseline_640", 640, False),
    ("tta_640", 640, True),
)
FALLBACK_VIEWS = (
    ("baseline_416", 416, False),
    ("highres_960", 960, False),
)


@dataclass
class LiveDecision:
    target: str
    decision: TargetDecision
    predictions_by_variant: dict[str, list[dict[str, Any]]]
    timings_ms: dict[str, float] = field(default_factory=dict)
    escalated: bool = False

    @property
    def total_ms(self) -> float:
        return round(sum(self.timings_ms.values()), 3)


def _predict_view(
    model: Any,
    image: np.ndarray,
    imgsz: int,
    augment: bool,
    conf: float,
) -> tuple[list[dict[str, Any]], float]:
    began = time.perf_counter()
    result = model.predict(
        image,
        device="cpu",
        imgsz=imgsz,
        conf=conf,
        iou=0.55,
        augment=augment,
        verbose=False,
        max_det=150,
    )[0]
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    names = result.names
    predictions = [
        {
            "class": names[int(class_id)],
            "confidence": float(confidence),
            "box": [round(float(value), 2) for value in box],
        }
        for box, class_id, confidence in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
        )
    ]
    return predictions, round(elapsed_ms, 3)


def detect_target_lazy(
    model: Any,
    image: np.ndarray,
    image_path: str,
    target: str,
    conf: float = 0.01,
    *,
    minimum_confidence_for_class: Callable[[str], float] | None = None,
) -> LiveDecision:
    """Run two fast views, then escalate only if the target is not accepted."""
    predictions: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, float] = {}
    for name, imgsz, augment in FAST_VIEWS:
        predictions[name], timings[name] = _predict_view(
            model,
            image,
            imgsz,
            augment,
            conf,
        )
    decision = target_decision(
        target,
        image_path,
        predictions,
        image=image,
        minimum_confidence_for_class=minimum_confidence_for_class,
    )
    if decision.accepted:
        return LiveDecision(
            target=target,
            decision=decision,
            predictions_by_variant=predictions,
            timings_ms=timings,
            escalated=False,
        )

    for name, imgsz, augment in FALLBACK_VIEWS:
        predictions[name], timings[name] = _predict_view(
            model,
            image,
            imgsz,
            augment,
            conf,
        )
    decision = target_decision(
        target,
        image_path,
        predictions,
        image=image,
        minimum_confidence_for_class=minimum_confidence_for_class,
    )
    return LiveDecision(
        target=target,
        decision=decision,
        predictions_by_variant=predictions,
        timings_ms=timings,
        escalated=True,
    )
