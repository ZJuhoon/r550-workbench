#!/usr/bin/env python3
"""Deterministic tests for non-seven-item target screening."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "vision_calibration"))

from competition_target_guard import GuardedTargetVoter, screen_target_candidate


class ScreeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def test_uniform_floor_is_not_a_table(self) -> None:
        floor = self.frame.copy()
        floor[210:480, :] = (76, 76, 76)
        result = screen_target_candidate(
            floor,
            "dining table",
            (0, 220, 640, 480),
            0.96,
        )
        self.assertFalse(result.accepted)
        self.assertIn("floor", result.reason)

    def test_table_with_visible_outline_is_accepted(self) -> None:
        scene = self.frame.copy()
        cv2.rectangle(scene, (95, 245), (545, 390), (105, 190, 220), -1)
        cv2.rectangle(scene, (95, 245), (545, 390), (20, 40, 60), 5)
        for y in range(270, 386, 22):
            cv2.line(scene, (100, y), (540, y), (50, 80, 110), 2)
        result = screen_target_candidate(
            scene,
            "dining table",
            (90, 240, 550, 395),
            0.91,
        )
        self.assertTrue(result.accepted, result.reason)

    def test_tall_chair_is_accepted(self) -> None:
        scene = self.frame.copy()
        cv2.rectangle(scene, (250, 95), (390, 420), (90, 160, 210), -1)
        cv2.rectangle(scene, (250, 95), (390, 420), (20, 40, 60), 4)
        cv2.line(scene, (270, 220), (370, 220), (30, 60, 90), 4)
        cv2.line(scene, (260, 300), (380, 300), (30, 60, 90), 4)
        result = screen_target_candidate(
            scene,
            "chair",
            (245, 90, 395, 425),
            0.88,
        )
        self.assertTrue(result.accepted, result.reason)

    def test_wall_wide_chair_is_rejected_by_aspect(self) -> None:
        result = screen_target_candidate(
            self.frame,
            "chair",
            (20, 80, 620, 390),
            0.93,
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "aspect_ratio_out_of_range")

    def test_bottle_requires_tall_shape(self) -> None:
        accepted = screen_target_candidate(
            self.frame,
            "bottle",
            (280, 130, 350, 430),
            0.81,
        )
        rejected = screen_target_candidate(
            self.frame,
            "bottle",
            (100, 300, 500, 410),
            0.91,
        )
        self.assertTrue(accepted.accepted)
        self.assertFalse(rejected.accepted)

    def test_voter_requires_sustained_table_confirmation(self) -> None:
        voter = GuardedTargetVoter()
        results = [
            voter.update("dining table", True, 0.9, timestamp / 10.0)
            for timestamp in range(10)
        ]
        self.assertFalse(results[3].confirmed)
        self.assertTrue(results[9].confirmed)
        self.assertGreaterEqual(results[9].span_seconds, 0.65)


if __name__ == "__main__":
    unittest.main(verbosity=2)
