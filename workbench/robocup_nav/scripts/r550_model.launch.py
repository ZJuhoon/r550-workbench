"""R550 mini_mec model with the vendor base and IMU frame connections."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    description = (
        Path(get_package_share_directory("wheeltec_robot_urdf"))
        / "urdf/mini_mec_robot.urdf"
    ).read_text()
    nodes = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher_mini_mec",
            parameters=[{"robot_description": description}],
        )
    ]
    for name, child, translation in [
        ("base_to_link", "base_link", (0.0, 0.0, 0.0)),
        ("base_to_gyro", "gyro_link", (0.0, 0.0, 0.0)),
        ("base_to_laser", "laser", (0.03163, 0.00009, 0.09502)),
    ]:
        nodes.append(Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name=name,
            arguments=[
                "--x", str(translation[0]),
                "--y", str(translation[1]),
                "--z", str(translation[2]),
                "--roll", "0", "--pitch", "0", "--yaw", "0",
                "--frame-id", "base_footprint", "--child-frame-id", child,
            ],
        ))
    return LaunchDescription(nodes)
