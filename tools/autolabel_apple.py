#!/usr/bin/env python3
"""Auto-label the rc apple photos with the COCO yolo11s model (class 47 = apple)."""
import json
from pathlib import Path

from ultralytics import YOLO

HOME = Path.home()
IMG_DIR = HOME / "r550-yolo-apple" / "images"
OUT = HOME / "r550-yolo-apple"
LAB = OUT / "labels_auto"
MODEL = HOME / "robocup_yolo" / "yolo11s.pt"

LAB.mkdir(parents=True, exist_ok=True)
files = sorted(IMG_DIR.glob("*.jpg"))
model = YOLO(str(MODEL))

stats = {"total": len(files), "labeled": 0, "missed": [], "multi": 0, "conf": []}
for path in files:
    res = model.predict(source=str(path), conf=0.10, imgsz=640, classes=[47],
                        verbose=False)[0]
    boxes = res.boxes
    label_path = LAB / (path.stem + ".txt")
    if boxes is None or len(boxes) == 0:
        stats["missed"].append(path.name)
        if label_path.exists():
            label_path.unlink()
        continue
    if len(boxes) > 1:
        stats["multi"] += 1
    confs = [float(c) for c in boxes.conf]
    best = int(max(range(len(confs)), key=lambda i: confs[i]))
    x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[best]]
    w_img, h_img = res.orig_shape[1], res.orig_shape[0]
    cx = (x1 + x2) / 2 / w_img
    cy = (y1 + y2) / 2 / h_img
    bw = (x2 - x1) / w_img
    bh = (y2 - y1) / h_img
    label_path.write_text(f"3 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
    stats["labeled"] += 1
    stats["conf"].append(round(confs[best], 3))

stats["conf_min"] = min(stats["conf"]) if stats["conf"] else None
stats["conf_avg"] = round(sum(stats["conf"]) / len(stats["conf"]), 3) if stats["conf"] else None
stats["conf_lt_025"] = sum(1 for c in stats["conf"] if c < 0.25)
(OUT / "auto_label_report.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in stats.items() if k != "conf"}, indent=2, ensure_ascii=False)[:1500])
print("conf_min/avg:", stats["conf_min"], stats["conf_avg"], "lt0.25:", stats["conf_lt_025"])
