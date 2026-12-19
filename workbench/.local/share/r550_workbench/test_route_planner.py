"""Tests for shared R550 mission parsing and four-room route planning."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r550_route_planner as planner


class RoutePlannerTests(unittest.TestCase):
    def test_search_command(self):
        command = planner.parse_mission_command("去卧室寻找香蕉")
        self.assertEqual(command.kind, "search")
        self.assertEqual(command.room, "卧室")
        self.assertEqual(command.object_cn, "香蕉")
        self.assertEqual(command.object_en, "banana")

    def test_cruise_command(self):
        for text in ("开始四房间巡航", "按顺序巡视所有房间", "巡逻四个房间"):
            command = planner.parse_mission_command(text)
            self.assertEqual(command.kind, "cruise", text)

    def test_navigation_room_and_coordinates(self):
        room = planner.parse_mission_command("导航到餐厅")
        self.assertEqual(room.kind, "navigate")
        self.assertAlmostEqual(room.x, -1.792045474, places=6)
        self.assertAlmostEqual(room.y, 8.956156731, places=6)

        point = planner.parse_mission_command("导航到 x=1.2 y=3.4 yaw=90")
        self.assertEqual(point.kind, "navigate")
        self.assertEqual((point.x, point.y, point.yaw), (1.2, 3.4, 90.0))

    def test_cruise_route_covers_four_rooms_and_exit(self):
        route = planner.build_cruise_route((0.392, 0.656))
        self.assertEqual(len(route), 5)
        self.assertEqual({point.name for point in route[:-1]}, {
            "客厅",
            "卧室",
            "书房",
            "餐厅",
        })
        self.assertEqual(
            [point.id for point in route],
            ["P1", "P6", "P5", "P7", "P9"],
        )
        self.assertEqual(route[-1].id, "P9")
        self.assertEqual(route[-1].kind, "exit")

        no_exit = planner.build_cruise_route(
            (0.392, 0.656),
            include_exit=False,
        )
        self.assertEqual(len(no_exit), 4)
        self.assertEqual([point.id for point in no_exit], ["P1", "P6", "P7", "P5"])
        self.assertNotIn("exit", {point.kind for point in no_exit})

    def test_including_exit_changes_the_optimal_room_order(self):
        start = (0.392, 0.656)
        direct_to_exit = planner.build_cruise_route(start)
        open_route = planner.build_cruise_route(start, include_exit=False)
        exit_waypoint = direct_to_exit[-1]
        self.assertLess(
            planner.route_length(start, direct_to_exit),
            planner.route_length(start, [*open_route, exit_waypoint]),
        )

    def test_invalid_coordinate_is_rejected(self):
        with self.assertRaises(ValueError):
            planner.parse_mission_command("导航到 x=100 y=100")
        with self.assertRaises(ValueError):
            planner.parse_mission_command("导航到 x=1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
