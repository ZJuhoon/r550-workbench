#!/usr/bin/env python3
"""Build the merged 7-class YOLO dataset for the R550 competition objects."""
import os
import shutil

WS = r"<project-root>"
OLD = r"<dataset-root>"
RC_IMG = os.path.join(WS, "datasets", "rc_jpg")
RC_LAB = os.path.join(WS, "datasets", "labels_coco")
OUT = os.path.join(WS, "datasets", "combined")

NAMES = ["book", "orange", "banana", "apple", "cup", "keyboard", "scissors"]
SPLITS = ("train", "val", "test")


def ensure():
    for split in SPLITS:
        os.makedirs(os.path.join(OUT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT, "labels", split), exist_ok=True)


def copy_old():
    counts = {}
    for split in SPLITS:
        img_dir = os.path.join(OLD, "images", split)
        lab_dir = os.path.join(OLD, "labels", split)
        n = 0
        for f in sorted(os.listdir(img_dir)):
            stem = os.path.splitext(f)[0]
            lab = os.path.join(lab_dir, stem + ".txt")
            if not os.path.isfile(lab):
                continue
            shutil.copy2(os.path.join(img_dir, f), os.path.join(OUT, "images", split, "old_" + f))
            shutil.copy2(lab, os.path.join(OUT, "labels", split, "old_" + stem + ".txt"))
            n += 1
        counts["old_" + split] = n
    return counts


def copy_rc():
    files = sorted(f for f in os.listdir(RC_LAB) if f.endswith(".txt"))
    counts = {"rc_train": 0, "rc_val": 0, "rc_test": 0}
    for i, lab_name in enumerate(files):
        stem = os.path.splitext(lab_name)[0]
        img_path = os.path.join(RC_IMG, stem + ".jpg")
        if not os.path.isfile(img_path):
            continue
        if i % 13 == 0:
            split = "test"
        elif i % 6 == 0:
            split = "val"
        else:
            split = "train"
        shutil.copy2(img_path, os.path.join(OUT, "images", split, "rc_" + stem + ".jpg"))
        shutil.copy2(os.path.join(RC_LAB, lab_name),
                     os.path.join(OUT, "labels", split, "rc_" + stem + ".txt"))
        counts["rc_" + split] += 1
    return counts


def write_yaml():
    lines = [
        "path: .",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for i, n in enumerate(NAMES):
        lines.append(f"  {i}: {n}")
    with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def summary():
    for split in SPLITS:
        imgs = len(os.listdir(os.path.join(OUT, "images", split)))
        labs = len(os.listdir(os.path.join(OUT, "labels", split)))
        print(f"  {split:5s} images={imgs:4d} labels={labs:4d}")
    from collections import Counter
    c = Counter()
    for split in SPLITS:
        d = os.path.join(OUT, "labels", split)
        for f in os.listdir(d):
            for line in open(os.path.join(d, f), encoding="utf-8"):
                p = line.split()
                if p:
                    c[NAMES[int(p[0])]] += 1
    print("  class boxes:", dict(c))


if __name__ == "__main__":
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    ensure()
    print("old:", copy_old())
    print("rc :", copy_rc())
    write_yaml()
    print("dataset at", OUT)
    summary()
