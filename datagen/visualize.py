#!/usr/bin/env python
"""Рисует пару с разметкой: все объекты цветом и рамки изменений красным.
python visualize.py dataset/pairs/<pair_id> [out.png]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
COL = {"outer_wall": (220, 50, 50), "partition": (30, 120, 230), "window": (0, 180, 200), "door": (30, 160, 60), "sanitary": (200, 40, 200), "furniture": (150, 150, 150), "stairs": (200, 140, 0), "room": (120, 120, 120)}
FONTS = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"]


def font(size):
    """Шрифт с кириллицей: macOS, Linux или Windows; иначе встроенный шрифт Pillow."""
    for f in FONTS:
        try: return ImageFont.truetype(f, size)
        except OSError: pass
    return ImageFont.load_default()


def draw(d, side, show_rooms=False):
    im = cv2.cvtColor(cv2.imread(str(d / f"{side}.png"), 0), cv2.COLOR_GRAY2BGR); js = json.load(open(d / f"{side}.json")); ch = json.load(open(d / "changes.json"))["changes"]
    for o in js["objects"]:
        if o["type"] == "room" and not show_rooms: continue
        for p in o["polygons"]: cv2.polylines(im, [np.round(np.array(p)).astype(np.int32)], True, COL[o["type"]][::-1], 1, cv2.LINE_AA)
    for c in ch:
        x0, y0, x1, y1 = map(int, c["bbox_" + side]); cv2.rectangle(im, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), (30, 30, 230), 3)
        cv2.putText(im, f"#{c['id']}", (x0, max(14, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 230), 2)
    return im


def main():
    d = Path(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else str(d / "overlay.png")
    A, B = draw(d, "before"), draw(d, "after"); W = 900
    rs = lambda x: cv2.cvtColor(cv2.resize(x, (W, round(x.shape[0] * W / x.shape[1])), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    A, B = rs(A), rs(B); H = max(A.shape[0], B.shape[0]); meta = json.load(open(d / "changes.json"))
    c = Image.new("RGB", (W * 2 + 30, H + 120), (255, 255, 255)); dr = ImageDraw.Draw(c); f1 = font(22); f2 = font(17)
    dr.text((10, 6), f"{meta['meta']['pair_id']} ({meta['meta']['split']}): " + "; ".join(f"#{x['id']} {x['description_ru']}" for x in meta["changes"]) if meta["changes"] else f"{meta['meta']['pair_id']}: изменений нет", fill=(20, 33, 61), font=f1)
    m = meta["meta"]; dr.text((10, 40), f"ДО: профиль {m['before']['profile']}, поворот {m['before']['rotation_deg']}°, сдвиг {m['before']['shift_px']}", fill=(90, 100, 120), font=f2)
    dr.text((W + 40, 40), f"ПОСЛЕ: профиль {m['after']['profile']}, поворот {m['after']['rotation_deg']}°, сдвиг {m['after']['shift_px']}, масштаб {m['after']['scale']}", fill=(90, 100, 120), font=f2)
    c.paste(Image.fromarray(A), (0, 70)); c.paste(Image.fromarray(B), (W + 30, 70)); c.save(out); print(out)


if __name__ == "__main__": main()
