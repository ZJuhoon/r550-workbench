#!/usr/bin/env python3
"""Run the R550 seven-class YOLO detector on the RDK X5."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


LABELS = ("book", "orange", "banana", "apple", "keyboard", "scissors", "mouse")
MODEL_DIR = Path(__file__).parent / "models"
BPU_MODEL = MODEL_DIR / "r550_yolo11s_7class_bayese_320x320_nv12.bin"
CPU_MODEL = MODEL_DIR / "r550_yolo11s_7class_cpu.onnx"
INPUT_SIZE = 320
MIN_CONFIDENCE = 0.60
DFL_BINS = np.arange(16, dtype=np.float32)


def letterbox(image):
    height, width = image.shape[:2]
    scale = INPUT_SIZE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left = (INPUT_SIZE - size[0]) // 2
    top = (INPUT_SIZE - size[1]) // 2
    padded = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    padded[top:top + size[1], left:left + size[0]] = cv2.resize(image, size)
    return padded, scale, left, top


def bgr_to_nv12(padded):
    pixels = INPUT_SIZE * INPUT_SIZE
    i420 = cv2.cvtColor(padded, cv2.COLOR_BGR2YUV_I420).ravel()
    nv12 = np.empty_like(i420)
    nv12[:pixels] = i420[:pixels]
    nv12[pixels::2] = i420[pixels:pixels + pixels // 4]
    nv12[pixels + 1::2] = i420[pixels + pixels // 4:]
    return nv12


def float_output(tensor):
    raw = tensor.buffer
    if raw.dtype.kind == "f":
        return raw
    scales = np.asarray(tensor.properties.scale_data, dtype=np.float32)
    if scales.size not in (1, raw.shape[-1]):
        raise RuntimeError(f"Unexpected output scales {scales.shape} for {raw.shape}")
    return raw.astype(np.float32) * scales


def finalize_boxes(xyxy, scores, classes, image, scale, left, top):
    if not len(xyxy):
        return []
    xywh = np.column_stack((xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]))
    keep = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores, classes, 0.0, 0.70)
    height, width = image.shape[:2]
    xyxy[:, 0::2] = np.clip((xyxy[:, 0::2] - left) / scale, 0, width)
    xyxy[:, 1::2] = np.clip((xyxy[:, 1::2] - top) / scale, 0, height)
    return [
        {"class": LABELS[classes[i]], "confidence": round(scores[i], 6),
         "box": xyxy[i].round(2).tolist()}
        for i in keep
    ]


class BpuDetector:
    backend = "BPU"

    def __init__(self, path):
        from hobot_dnn import pyeasy_dnn as dnn

        self.model = dnn.load(str(path))[0]
        input_shape = tuple(self.model.inputs[0].properties.shape)
        if input_shape not in ((1, 3, INPUT_SIZE, INPUT_SIZE), (1, INPUT_SIZE, INPUT_SIZE, 3)):
            raise RuntimeError(f"Unexpected RDK model input shape {input_shape}")

    def predict(self, image):
        padded, scale, left, top = letterbox(image)
        encoded = bgr_to_nv12(padded)
        started = time.perf_counter()
        outputs = self.model.forward(encoded)
        bpu_ms = (time.perf_counter() - started) * 1000
        if len(outputs) != 6:
            raise RuntimeError(f"Expected six YOLO output tensors, received {len(outputs)}")

        boxes, scores, classes = [], [], []
        min_logit = np.log(MIN_CONFIDENCE / (1.0 - MIN_CONFIDENCE))
        for index, stride in enumerate((8, 16, 32)):
            grid = INPUT_SIZE // stride
            logits = float_output(outputs[2 * index]).reshape(grid, grid, len(LABELS))
            y, x = np.where(logits.max(axis=-1) >= min_logit)
            if not len(x):
                continue
            class_logits = logits[y, x]
            class_ids = class_logits.argmax(axis=-1)
            confidence = 1.0 / (1.0 + np.exp(-class_logits[np.arange(len(x)), class_ids]))
            dfl = float_output(outputs[2 * index + 1]).reshape(grid, grid, 64)
            edges = dfl[y, x].reshape(-1, 4, 16)
            weights = np.exp(edges - edges.max(axis=-1, keepdims=True))
            distances = (weights @ DFL_BINS) / weights.sum(axis=-1)
            centers = np.column_stack((x, y)) + 0.5
            boxes.append(np.column_stack((centers - distances[:, :2], centers + distances[:, 2:])) * stride)
            scores.extend(confidence.tolist())
            classes.extend(class_ids.tolist())

        if not boxes:
            return [], bpu_ms
        return finalize_boxes(np.concatenate(boxes), scores, classes, image, scale, left, top), bpu_ms


class CpuDetector:
    backend = "CPU"

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def predict(self, image):
        padded, scale, left, top = letterbox(image)
        self.net.setInput(cv2.dnn.blobFromImage(padded, scalefactor=1 / 255, swapRB=True))
        started = time.perf_counter()
        predictions = self.net.forward()[0].T
        latency_ms = (time.perf_counter() - started) * 1000
        if predictions.shape[1] != 4 + len(LABELS):
            raise RuntimeError(f"Unexpected ONNX YOLO shape {predictions.shape}")
        class_prob = predictions[:, 4:]
        classes = class_prob.argmax(axis=1)
        scores = class_prob[np.arange(len(predictions)), classes]
        keep = scores >= MIN_CONFIDENCE
        centers = predictions[keep, :2]
        distance = predictions[keep, 2:4] * 0.5
        boxes = np.column_stack((centers - distance, centers + distance))
        return finalize_boxes(
            boxes, scores[keep].tolist(), classes[keep].tolist(), image, scale, left, top
        ), latency_ms


def infer_camera(model, count, topic):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("r550_7class_bpu_preview")
    received = 0
    next_frame = 0.0

    def on_image(msg):
        nonlocal received, next_frame
        now = time.monotonic()
        if now < next_frame or msg.encoding not in ("rgb8", "bgr8"):
            return
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        bgr = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
        received += 1
        report(model, bgr, f"camera:{received}")
        next_frame = now + 0.2

    node.create_subscription(Image, topic, on_image, qos_profile_sensor_data)
    deadline = time.monotonic() + 10
    try:
        while received < count and time.monotonic() < max(deadline, next_frame + 10):
            rclpy.spin_once(node, timeout_sec=0.1)
        if received != count:
            raise RuntimeError(f"Received {received}/{count} camera frames from {topic}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def report(model, image, source):
    boxes, latency_ms = model.predict(image)
    result = {"source": source, "backend": model.backend,
              "inference_ms": round(latency_ms, 2), "detections": boxes}
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--camera-frames", type=int, default=0)
    parser.add_argument("--topic", default="/camera/color/image_raw")
    args = parser.parse_args()
    if args.camera_frames < 0 or bool(args.images) == bool(args.camera_frames):
        parser.error("Provide image files or a positive --camera-frames count.")
    path = args.model or (BPU_MODEL if BPU_MODEL.is_file() else CPU_MODEL)
    cv2.setNumThreads(1)
    model = CpuDetector(path) if path.suffix == ".onnx" else BpuDetector(path)
    for path in args.images:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Could not read {path}")
        report(model, image, path.name)
    if args.camera_frames:
        infer_camera(model, args.camera_frames, args.topic)


if __name__ == "__main__":
    main()
