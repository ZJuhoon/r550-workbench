#!/usr/bin/env python3
"""Build the 60-page source-code PDF required by CPCC software copyright registration.

Rules implemented:
  * first 30 continuous pages + last 30 continuous pages
  * 50 lines per page (>=50 required)
  * header with software name + version, footer with page number
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WS = Path(r"<project-root>")
SRC = WS / "src_workbench.py"
OUT = WS / "源程序_智能寻物机器人视觉导航工作台软件V1.0.pdf"

SOFTWARE = "智能寻物机器人视觉导航工作台软件"
VERSION = "V1.0"

DPI = 200
W, H = int(8.27 * DPI), int(11.69 * DPI)   # A4
LINES_PER_PAGE = 50
MARGIN_X = 80
HEADER_Y = 60
RULE_Y = 108
BODY_TOP = 132
LINE_H = 42

FONT_CODE = r"C:\Windows\Fonts\simsun.ttc"      # NSimSun, 等宽中文
FONT_UI = r"C:\Windows\Fonts\msyh.ttc"


def load_font(path, size, index=0):
    return ImageFont.truetype(path, size, index=index)


code_font = load_font(FONT_CODE, 19, index=1)
head_font = load_font(FONT_UI, 24)
meta_font = load_font(FONT_UI, 18)
page_font = load_font(FONT_UI, 18)

raw = SRC.read_text(encoding="utf-8", errors="replace").splitlines()
total = len(raw)
print("source lines:", total)

need = LINES_PER_PAGE * 60
after = raw[: LINES_PER_PAGE * 30]
before = raw[-(LINES_PER_PAGE * 30):]
lines = after + before
print("submitted lines:", len(lines), "pages:", len(lines) // LINES_PER_PAGE)


def fit(text, font, max_px):
    if font.getlength(text) <= max_px:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.getlength(text[:mid]) <= max_px:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


pages = []
max_px = W - 2 * MARGIN_X
for page_index in range(60):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    d.text((MARGIN_X, HEADER_Y), f"{SOFTWARE} {VERSION}", font=head_font, fill="#111111")
    d.text((W - MARGIN_X, HEADER_Y + 2), "源程序", font=meta_font, fill="#333333", anchor="ra")
    d.line([(MARGIN_X, RULE_Y), (W - MARGIN_X, RULE_Y)], fill="#666666", width=1)

    chunk = lines[page_index * LINES_PER_PAGE:(page_index + 1) * LINES_PER_PAGE]
    y = BODY_TOP
    for line in chunk:
        text = line.rstrip("\n").replace("\t", "    ")
        if not text:
            text = " "
        d.text((MARGIN_X, y), fit(text, code_font, max_px), font=code_font, fill="#000000")
        y += LINE_H

    d.line([(MARGIN_X, H - 110), (W - MARGIN_X, H - 110)], fill="#666666", width=1)
    d.text((W // 2, H - 85), f"第 {page_index + 1} 页  共 60 页", font=page_font, fill="#333333", anchor="ma")

    pages.append(img)

pages[0].save(OUT, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
print("saved:", OUT)
print("size MB:", round(OUT.stat().st_size / 1024 / 1024, 2))
