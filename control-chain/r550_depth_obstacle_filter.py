#!/usr/bin/env python3
"""Filter the R550 depth cloud into a low-latency Nav2 obstacle cloud."""

from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener


def first_point_per_voxel(voxels: np.ndarray) -> np.ndarray:
    order = np.lexsort((voxels[:, 2], voxels[:, 1], voxels[:, 0]))
    sorted_voxels = voxels[order]
    starts = np.empty(len(order), dtype=bool)
    starts[:1] = True
    starts[1:] = np.any(sorted_voxels[1:] != sorted_voxels[:-1], axis=1)
    return order[starts]


class DepthObstacleFilter(Node):
    def __init__(self) -> None:
        super().__init__("r550_depth_obstacle_filter")
        self.declare_parameter(
            "input_topic", "/camera/depth/points"
        )
        self.declare_parameter(
            "fallback_input_topic", "/camera/depth_registered/points"
        )
        self.declare_parameter("output_topic", "/r550/depth_obstacles")
        self.declare_parameter("target_frame", "base_footprint")
        # The earlier 0.06 m cut retained floor returns when the camera TF had a
        # small pitch/height error. 0.12 m is still below table tops, chair
        # frames and low luggage while preventing a false table-like slab.
        self.declare_parameter("min_height", 0.12)
        self.declare_parameter("max_height", 1.20)
        self.declare_parameter("min_range", 0.12)
        self.declare_parameter("max_range", 3.0)
        self.declare_parameter("voxel_size", 0.08)
        self.declare_parameter("sample_step", 3)
        self.declare_parameter("publish_period", 0.20)
        self.declare_parameter("max_points", 12000)

        self.input_topic = str(self.get_parameter("input_topic").value)
        self.fallback_input_topic = str(
            self.get_parameter("fallback_input_topic").value
        )
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.target_frame = str(self.get_parameter("target_frame").value)
        self.min_height = float(self.get_parameter("min_height").value)
        self.max_height = float(self.get_parameter("max_height").value)
        self.min_range = float(self.get_parameter("min_range").value)
        self.max_range = float(self.get_parameter("max_range").value)
        self.voxel_size = max(
            0.02, float(self.get_parameter("voxel_size").value)
        )
        self.sample_step = max(1, int(self.get_parameter("sample_step").value))
        self.publish_period = max(
            0.05, float(self.get_parameter("publish_period").value)
        )
        self.max_points = max(
            1000, int(self.get_parameter("max_points").value)
        )

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.publisher = self.create_publisher(
            PointCloud2, self.output_topic, qos
        )
        self.depth_subs = []
        self.depth_subs.append(
            self.create_subscription(
                PointCloud2,
                self.input_topic,
                lambda msg: self.on_cloud(msg, self.input_topic),
                qos,
            )
        )
        if (
            self.fallback_input_topic
            and self.fallback_input_topic != self.input_topic
        ):
            self.depth_subs.append(
                self.create_subscription(
                    PointCloud2,
                    self.fallback_input_topic,
                    lambda msg: self.on_cloud(msg, self.fallback_input_topic),
                    qos,
                )
            )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.last_publish = 0.0
        self.last_warning = 0.0
        self.input_frames = 0
        self.output_frames = 0
        self.selected_input = ""
        self.selected_input_last = 0.0
        self.get_logger().info(
            f"depth obstacle filter: {self.input_topic} / "
            f"{self.fallback_input_topic or 'disabled'} -> "
            f"{self.output_topic} in {self.target_frame}"
        )

    def warn_throttled(self, text: str) -> None:
        now = time.monotonic()
        if now - self.last_warning >= 3.0:
            self.get_logger().warning(text)
            self.last_warning = now

    def publish_empty(self, msg: PointCloud2) -> None:
        cloud = point_cloud2.create_cloud_xyz32(msg.header, [])
        cloud.header.frame_id = self.target_frame
        cloud.header.stamp = msg.header.stamp
        self.publisher.publish(cloud)

    @staticmethod
    def field_array(
        raw: np.ndarray,
        point_step: int,
        offset: int,
        count: int,
    ) -> np.ndarray:
        return np.ndarray(
            shape=(count,),
            dtype=np.float32,
            buffer=raw,
            offset=offset,
            strides=(point_step,),
        )

    def on_cloud(self, msg: PointCloud2, source_topic: str) -> None:
        now = time.monotonic()
        if (
            self.selected_input
            and source_topic != self.selected_input
            and now - self.selected_input_last < 2.0
        ):
            return
        if now - self.last_publish < self.publish_period:
            return
        self.last_publish = now

        if msg.width == 0 or msg.height == 0 or not msg.data:
            return
        fields = {field.name: field for field in msg.fields}
        if not all(name in fields for name in ("x", "y", "z")):
            self.warn_throttled("point cloud has no x/y/z fields")
            return
        if any(fields[name].datatype != 7 for name in ("x", "y", "z")):
            self.warn_throttled("point cloud x/y/z are not float32")
            return

        count = int(msg.width) * int(msg.height)
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        if raw.size < count * msg.point_step:
            self.warn_throttled("point cloud data is truncated")
            return

        x = self.field_array(raw, msg.point_step, fields["x"].offset, count)
        y = self.field_array(raw, msg.point_step, fields["y"].offset, count)
        z = self.field_array(raw, msg.point_step, fields["z"].offset, count)
        stride = self.sample_step
        points = np.column_stack((x[::stride], y[::stride], z[::stride]))
        finite = np.isfinite(points).all(axis=1)
        points = points[finite]
        if points.size == 0:
            self.publish_empty(msg)
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                msg.header.frame_id,
                msg.header.stamp,
                timeout=Duration(seconds=0.15),
            )
        except TransformException as exc:
            self.warn_throttled(
                f"depth transform {msg.header.frame_id} -> "
                f"{self.target_frame} unavailable: {exc}"
            )
            return

        translation = transform.transform.translation
        rotation = transform.transform.rotation
        qx, qy, qz, qw = (
            rotation.x,
            rotation.y,
            rotation.z,
            rotation.w,
        )
        rotation_matrix = np.array(
            [
                [
                    1.0 - 2.0 * (qy * qy + qz * qz),
                    2.0 * (qx * qy - qz * qw),
                    2.0 * (qx * qz + qy * qw),
                ],
                [
                    2.0 * (qx * qy + qz * qw),
                    1.0 - 2.0 * (qx * qx + qz * qz),
                    2.0 * (qy * qz - qx * qw),
                ],
                [
                    2.0 * (qx * qz - qy * qw),
                    2.0 * (qy * qz + qx * qw),
                    1.0 - 2.0 * (qx * qx + qy * qy),
                ],
            ],
            dtype=np.float32,
        )
        transformed = points @ rotation_matrix.T + np.array(
            [translation.x, translation.y, translation.z],
            dtype=np.float32,
        )

        bx, by, bz = transformed[:, 0], transformed[:, 1], transformed[:, 2]
        distance = np.hypot(bx, by)
        keep = (
            (bz >= self.min_height)
            & (bz <= self.max_height)
            & (distance >= self.min_range)
            & (distance <= self.max_range)
        )
        filtered = transformed[keep]
        if filtered.size == 0:
            self.publish_empty(msg)
            return

        voxel_grid = np.floor(filtered / self.voxel_size).astype(np.int32)
        filtered = filtered[first_point_per_voxel(voxel_grid)]
        if len(filtered) > self.max_points:
            stride = max(1, math.ceil(len(filtered) / self.max_points))
            filtered = filtered[::stride]

        cloud = point_cloud2.create_cloud_xyz32(
            msg.header,
            filtered,
        )
        cloud.header.frame_id = self.target_frame
        cloud.header.stamp = msg.header.stamp
        self.publisher.publish(cloud)
        self.selected_input = source_topic
        self.selected_input_last = now
        self.input_frames += 1
        self.output_frames += 1


def main() -> None:
    rclpy.init()
    node = DepthObstacleFilter()
    # TF subscriptions must be serviced while the point-cloud callback waits
    # for the transform at the image timestamp.
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
