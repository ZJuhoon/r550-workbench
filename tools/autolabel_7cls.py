#!/usr/bin/env python3
"""Auto-label the rc photo set with COCO yolo11s for the 7 competition classes."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from ultralytics import YOLO

HOME = Path.home()
IMG_DIR = HOME / "r550-yolo-apple" / "images"
OUT = HOME / "r550-yolo-apple"
MODEL = HOME / "robocup_yolo" / "yolo11s.pt"

# COCO id -> our class index (7-class competition set)
COCO_TO_OURS = {
    41: (4, "cup"),
    46: (2, "banana"),
    47: (3, "apple"),
    49: (1, "orange"),
    66: (5, "keyboard"),
    73: (0, "book"),
    76: (6, "scissors"),
}

files = sorted(IMG_DIR.glob("*.jpg"))
model = YOLO(str(MODEL))

report = {"total": len(files), "per_class": Counter(), "images_with_label": 0,
          "empty": [], "conf": defaultdict(list), "multi_label_images": 0}
for path in files:
    res = model.predict(source=str(path), conf=0.15, imgsz=640,
                        classes=list(COCO_TO_OURS), verbose=False)[0]
    lines = []
    boxes = res.boxes
    if boxes is not None and len(boxes) > 0:
        h_img, w_img = res.orig_shape
        dets = []
        for i in range(len(boxes)):
            cls = int(boxes.cls[i])
            if cls not in COCO_TO_OURS:
                continue
            our, name = COCO_TO_OURS[cls]
            conf = float(boxes.conf[i])
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i]]
            dets.append((our, name, conf, x1, y1, x2, y2))
        # keep per-class best box only (one instance per class per photo)
        best = {}
        for d in dets:
            if d[0] not in best or d[2] > best[d[0]][2]:
                best[d[0]] = d
        for our, name, conf, x1, y1, x2, y2 in best.values():
            cx = (x1 + x2) / 2 / w_img
            cy = (y1 + y2) / 2 / h_img
            bw = (x2 - x1) / w_img
            bh = (y2 - y1) / h_img
            lines.append(f"{our} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            report["per_class"][name] += 1
            report["conf"][name].append(round(conf, 3))
        if len(best) > 1:
            report["multi_label_images"] += 1
    label_dir = OUT / "labels_coco"
    label_dir.mkdir(parents=True, exist_ok=True)
    if lines:
        (label_dir / (path.stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        report["images_with_label"] += 1
    else:
        report["empty"].append(path.name)
        stale = label_dir / (path.stem + ".txt")
        if stale.exists():
            stale.unlink()

summary = {
    "total": report["total"],
    "images_with_label": report["images_with_label"],
    "empty_count": len(report["empty"]),
    "per_class": dict(report["per_class"]),
    "conf_stats": {k: {"n": len(v), "min": min(v), "avg": round(sum(v) / len(v), 3)}
                   for k, v in report["conf"].items()},
    "multi_label_images": report["multi_label_images"],
    "empty_sample": report["empty"][:20],
}
(OUT / "coco_label_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
