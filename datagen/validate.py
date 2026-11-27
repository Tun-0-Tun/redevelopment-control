#!/usr/bin/env python
"""Проверка датасета: python validate.py dataset
Для каждой пары сверяет списки изменений с реальной разницей двух описаний плана (по uid), размеры картинок и рамки."""
import json, sys
from collections import Counter
from pathlib import Path
import cv2

root = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset"); bad = Counter(); n = 0
for line in open(root / "index.jsonl"):
    m = json.loads(line); d = root / m["path"]; n += 1
    B, A = json.load(open(d / "before.json")), json.load(open(d / "after.json")); ch = json.load(open(d / "changes.json"))["changes"]
    ob, oa = {o["uid"]: o for o in B["objects"]}, {o["uid"]: o for o in A["objects"]}
    removed = set(ob) - set(oa); added = set(oa) - set(ob)
    if removed != {u for c in ch for u in c["uids_removed"]}: bad["removed не совпадает"] += 1
    if added != {u for c in ch for u in c["uids_added"]}: bad["added не совпадает"] += 1
    for c in ch:
        for u in c["uids_moved"]:
            if u not in ob or u not in oa: bad["moved: нет объекта в одной из картинок"] += 1
        for k in ("bbox_before", "bbox_after"):
            x0, y0, x1, y1 = c[k]
            if x1 <= x0 or y1 <= y0: bad["пустая рамка"] += 1
    for side, js in (("before", B), ("after", A)):
        im = cv2.imread(str(d / f"{side}.png"), 0)
        if im is None or list(im.shape[::-1]) != [js["image"]["width"], js["image"]["height"]]: bad["размер картинки не совпадает с json"] += 1
    if bool(ch) != m["positive"]: bad["positive не совпадает"] += 1
print(f"пар проверено: {n}; ошибок: {sum(bad.values())}", dict(bad))
sys.exit(1 if bad else 0)
