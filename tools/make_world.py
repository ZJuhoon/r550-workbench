#!/usr/bin/env python3
"""Generate a Gazebo world from the competition map (row/column runs -> boxes)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MAP_DIR = Path("~/maps")
PGM = MAP_DIR / "r550_room_20261117_205100_table_closed_solid.pgm"
OUT = Path.home() / "r550_sim/worlds/r550_room.world"
RES = 0.05
ORIGIN = (-15.9, -8.86)
HEIGHT = 1.0
THICK = 0.07

img = np.array(Image.open(PGM).convert("L"))
H, W = img.shape
occ = img < 100

boxes = []


def world_xy(col, row):
    return (ORIGIN[0] + (col + 0.5) * RES, ORIGIN[1] + (H - 1 - row + 0.5) * RES)


# horizontal runs
for r in range(H):
    row = occ[r]
    c = 0
    while c < W:
        if row[c]:
            start = c
            while c < W and row[c]:
                c += 1
            if c - start >= 2:
                cx, cy = world_xy((start + c - 1) / 2, r)
                sx = (c - start) * RES + 0.02
                boxes.append((cx, cy, sx, THICK))
        else:
            c += 1

# vertical runs
for c in range(W):
    col = occ[:, c]
    r = 0
    while r < H:
        if col[r]:
            start = r
            while r < H and col[r]:
                r += 1
            if r - start >= 2:
                cx, cy = world_xy(c, (start + r - 1) / 2)
                sy = (r - start) * RES + 0.02
                boxes.append((cx, cy, THICK, sy))
        else:
            r += 1

print("boxes:", len(boxes))

parts = [
    """<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="r550_room">
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <physics type="ode"><max_step_size>0.001</max_step_size><real_time_update_rate>1000</real_time_update_rate></physics>
"""
]
for i, (x, y, sx, sy) in enumerate(boxes):
    parts.append(
        "    <model name=\"wall_%d\">\n"
        "      <static>true</static>\n"
        "      <pose>%.3f %.3f %.3f 0 0 0</pose>\n"
        "      <link name=\"link\">\n"
        "        <collision name=\"col\"><geometry><box><size>%.3f %.3f %.3f</size></box></geometry></collision>\n"
        "        <visual name=\"vis\"><geometry><box><size>%.3f %.3f %.3f</size></box></geometry>\n"
        "          <material><ambient>0.7 0.7 0.7 1</ambient><diffuse>0.7 0.7 0.7 1</diffuse></material>\n"
        "        </visual>\n"
        "      </link>\n"
        "    </model>\n"
        % (i, x, y, HEIGHT / 2, sx, sy, HEIGHT, sx, sy, HEIGHT)
    )
parts.append("  </world>\n</sdf>\n")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("".join(parts), encoding="utf-8")
print("written", OUT, OUT.stat().st_size, "bytes")
