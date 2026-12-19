import os, select, sys, time
import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from jpeg_wire import HEADER, MAX_JPEG

MAX_WIDTH = 640
JPEG_QUALITY = 90


def main():
    rclpy.init()
    node = rclpy.create_node('r550_ssh_jpeg_source')
    fd = sys.stdout.fileno()
    os.set_blocking(fd, False)
    last = 0.
    last_received = 0.
    broken = False
    def send(msg, encoded):
        nonlocal last, broken
        now = time.monotonic()
        if now-last < 1/10 or not 1 <= len(encoded) <= MAX_JPEG:
            return
        stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        if not -0.5 < time.time()-stamp/1e9 < 0.5:
            return
        frame = msg.header.frame_id.encode('utf-8')
        if len(frame) > 256: return
        data = memoryview(HEADER.pack(stamp, len(frame), len(encoded))+frame+bytes(encoded))
        deadline = now + .5
        try:
            while data:
                remain = deadline-time.monotonic()
                if remain <= 0 or not select.select([], [fd], [], remain)[1]:
                    raise TimeoutError('JPEG output blocked')
                try: data = data[os.write(fd, data):]
                except BlockingIOError: continue
        except (OSError, TimeoutError) as exc:
            print(str(exc), file=sys.stderr)
            broken = True
        last = now

    def on_image(msg):
        nonlocal last_received
        now = time.monotonic()
        # The Astra driver publishes faster than the workbench consumes. Drop
        # frames before color conversion and JPEG encoding to protect Nav2 CPU.
        if now - last_received < 1 / 10:
            return
        last_received = now
        if msg.height <= 0 or msg.width <= 0:
            return
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.encoding == 'rgb8':
            image = raw.reshape((msg.height, msg.width, 3))[:, :, ::-1]
        elif msg.encoding == 'bgr8':
            image = raw.reshape((msg.height, msg.width, 3))
        elif msg.encoding == 'mono8':
            image = cv2.cvtColor(
                raw.reshape((msg.height, msg.width)),
                cv2.COLOR_GRAY2BGR,
            )
        else:
            return
        height, width = image.shape[:2]
        if width > MAX_WIDTH:
            scale = MAX_WIDTH / width
            image = cv2.resize(
                image,
                (MAX_WIDTH, max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, encoded = cv2.imencode(
            '.jpg',
            image,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        if ok:
            send(msg, encoded.tobytes())

    sub = node.create_subscription(
        Image,
        '/camera/color/image_raw',
        on_image,
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
    )
    try:
        while rclpy.ok() and not broken:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__': main()
