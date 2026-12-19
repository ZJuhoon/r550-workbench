#!/usr/bin/env python3
"""Headless Gazebo + R550 robot bringup for VM bench testing."""
import os

from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable, TimerAction
from launch_ros.actions import Node


def generate_launch_description():
    home = os.path.expanduser("~")
    world = os.path.join(home, "r550_sim/worlds/r550_room.world")
    urdf = os.path.join(home, "r550_sim/r550_sim.urdf")
    with open(urdf, "r", encoding="utf-8") as fh:
        robot_desc = fh.read()

    return LaunchDescription([
        SetEnvironmentVariable("GAZEBO_MODEL_PATH", "/usr/share/gazebo-11/models"),
        ExecuteProcess(
            cmd=["gzserver", "--verbose", world,
                 "-s", "libgazebo_ros_init.so",
                 "-s", "libgazebo_ros_factory.so"],
            output="screen",
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": robot_desc}],
            output="screen",
        ),
        TimerAction(period=4.0, actions=[
            Node(
                package="gazebo_ros",
                executable="spawn_entity.py",
                arguments=["-entity", "r550", "-topic", "robot_description",
                           "-x", "0.122", "-y", "1.314", "-z", "0.08", "-Y", "1.808"],
                output="screen",
            ),
        ]),
    ])
