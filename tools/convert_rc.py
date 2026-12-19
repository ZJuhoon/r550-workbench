#!/usr/bin/env python3
"""Convert the rc HEIC photos to training-ready JPEGs."""
import os

import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

SRC = r"<project-root>\datasets\rc_raw"
DST = r"<project-root>\datasets\rc_jpg"
MAX_SIDE = 1600

os.makedirs(DST, exist_ok=True)
files = sorted(f for f in os.listdir(SRC) if f.lower().endswith(".heic"))
print("heic:", len(files))
done = 0
for name in files:
    out = os.path.join(DST, os.path.splitext(name)[0] + ".jpg")
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        done += 1
        continue
    try:
        with Image.open(os.path.join(SRC, name)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            scale = min(1.0, MAX_SIDE / max(w, h))
            if scale < 1.0:
                im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
            im.save(out, "JPEG", quality=90, optimize=True)
        done += 1
    except Exception as exc:
        print("FAIL", name, exc)
print("converted:", done)
sizes = [os.path.getsize(os.path.join(DST, f)) for f in os.listdir(DST)]
print("avg KB:", round(sum(sizes) / len(sizes) / 1024, 1) if sizes else 0)
