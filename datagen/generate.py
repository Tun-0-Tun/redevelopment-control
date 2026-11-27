#!/usr/bin/env python
"""Генератор датасета «план до / план после» из векторных планов CubiCasa5K (SVG).

Для каждого плана строится пара картинок и три JSON: описание плана «до», описание плана «после», список изменений.
Изменения вносятся правкой SVG (стены, сантехника, двери, окна, пристройки), поэтому разметка точная.
В «после» (и немного в «до») добавляются смещение, поворот, масштаб листа и растровые искажения; все координаты в JSON
пересчитаны в пиксели соответствующей картинки.

python generate.py --src <папка с планами CubiCasa5K> --out dataset [--pos 1] [--neg 1] [--limit N]
"""
import argparse
import copy
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import fitz
import numpy as np

NS = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", "http://www.w3.org/2000/svg")
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
WIDTH = 1400
SANI = ("Toilet", "Sink", "DoubleSink", "Bath", "Bathtub", "Shower", "ShowerCab", "ShowerScreen", "ShowerPlatform", "Urinal")
ANNEX = ("Garage", "CarPort", "Sauna")
PROFILES = ["clean", "clean", "jpeg_low", "binary", "lowres", "blur_jpeg", "noisy_scan"]
OBJ_RU = {"partition": "перегородка", "sanitary": "сантехнический прибор", "door": "дверь", "window": "окно", "annex": "пристройка"}
VERB_RU = {"f": {"added": "добавлена", "removed": "удалена", "moved": "перемещена"}, "m": {"added": "добавлен", "removed": "удалён", "moved": "перемещён"},
           "n": {"added": "добавлено", "removed": "удалено", "moved": "перемещено"}}
GENDER = {"partition": "f", "sanitary": "m", "door": "f", "window": "n", "annex": "f"}
OBJ_TYPES = ["outer_wall", "partition", "window", "door", "sanitary", "furniture", "stairs", "room"]


# ---------------------------------------------------------------- SVG
def mat(t):
    M = np.eye(3)
    for name, args in re.findall(r"(\w+)\(([^)]*)\)", t or ""):
        a = [float(x) for x in re.split(r"[ ,]+", args.strip()) if x]
        if name == "matrix": N = np.array([[a[0], a[2], a[4]], [a[1], a[3], a[5]], [0, 0, 1]])
        elif name == "translate": N = np.array([[1, 0, a[0]], [0, 1, a[1] if len(a) > 1 else 0], [0, 0, 1]])
        elif name == "scale": N = np.diag([a[0], a[1] if len(a) > 1 else a[0], 1])
        else: continue
        M = M @ N
    return M


def pts(el):
    v = [float(x) for x in re.split(r"[ ,]+", el.get("points", "").strip()) if x]
    return np.array(v).reshape(-1, 2) if len(v) >= 6 else None


def tx(p, M): return p @ M[:2, :2].T + M[:2, 2]


def parents(root): return {c: p for p in root.iter() for c in p}


def acc(el, par):
    chain = []
    while el is not None: chain.append(el); el = par.get(el)
    M = np.eye(3)
    for e in reversed(chain): M = M @ mat(e.get("transform"))
    return M


def scan(root):
    """Все объекты плана: dict(kind, subtype, el, polys в единицах SVG)."""
    out = []
    def desc_polys(el, M):
        r = []
        for c in el:
            M2 = M @ mat(c.get("transform"))
            if c.tag == NS + "polygon" and pts(c) is not None: r.append(tx(pts(c), M2))
            elif c.tag == NS + "g": r += desc_polys(c, M2)
        return r
    def rec(el, M):
        M = M @ mat(el.get("transform")); tok = (el.get("class") or "").split(); direct = [tx(pts(p), M) for p in el if p.tag == NS + "polygon" and pts(p) is not None]
        if "Wall" in tok and direct: out.append(dict(kind="outer_wall" if "External" in tok else "partition", subtype="", el=el, polys=direct))
        elif "Window" in tok and direct: out.append(dict(kind="window", subtype="", el=el, polys=direct[:1]))
        elif "Door" in tok and direct: out.append(dict(kind="door", subtype="", el=el, polys=direct[:1]))
        elif tok[:1] == ["FixedFurniture"]:
            ps = []
            for c in el:
                if "BoundaryPolygon" in (c.get("class") or ""): ps += [tx(pts(p), M @ mat(c.get("transform"))) for p in c if p.tag == NS + "polygon" and pts(p) is not None]
            if ps: out.append(dict(kind="sanitary" if any(t in SANI for t in tok) else "furniture", subtype=tok[1] if len(tok) > 1 else "", el=el, polys=ps))
        elif tok[:1] == ["Stairs"]:
            ps = desc_polys(el, M)
            if ps: out.append(dict(kind="stairs", subtype="", el=el, polys=ps))
        elif tok[:1] == ["Space"] and len(tok) > 1 and direct: out.append(dict(kind="room", subtype=tok[1], el=el, polys=direct[:1]))
        for c in el:
            if c.tag == NS + "g": rec(c, M)
    rec(root, np.eye(3)); return out


def load_floor0(path):
    """Первый этаж (остальные в SVG скрыты display:none), кадр обрезан по стенам, объектам присвоены устойчивые uid."""
    root = ET.parse(path).getroot(); par = parents(root)
    floors = [g for g in root.iter(NS + "g") if (g.get("class") or "") == "Floor"]
    for g in floors[1:]: par[g].remove(g)
    for g in [g for g in root.iter(NS + "g") if (g.get("class") or "") == "FloorsCompose"]: par[g].remove(g)
    for e in [e for e in root.iter() if "display: none" in (e.get("style") or "") or "display:none" in (e.get("style") or "")]:
        par = parents(root)
        if e in par: par[e].remove(e)   # скрытые в CubiCasa элементы (размерные выноски), но PyMuPDF рисует их чёрными прямоугольниками
    walls = [p for o in scan(root) if o["kind"] in ("outer_wall", "partition") for p in o["polys"]]
    if not walls: return None
    allp = np.vstack(walls); x0, y0 = allp.min(0) - 90; x1, y1 = allp.max(0) + 90
    wrap = ET.Element(NS + "g", {"transform": f"translate({-x0:.2f} {-y0:.2f})"})
    for c in list(root):
        if c.tag != NS + "defs": root.remove(c); wrap.append(c)
    root.append(wrap); w, h = x1 - x0, y1 - y0
    root.set("width", f"{w:.2f}"); root.set("height", f"{h:.2f}"); root.set("viewBox", f"0 0 {w:.2f} {h:.2f}")
    cnt = Counter()
    for o in scan(root):
        cnt[o["kind"]] += 1; o["el"].set("data-uid", f"{o['kind']}_{cnt[o['kind']]}")
    return root


def render(root, s):
    page = fitz.open(stream=ET.tostring(root, encoding="utf-8"), filetype="svg")[0]
    pm = page.get_pixmap(matrix=fitz.Matrix(s, s), colorspace=fitz.csGRAY, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width).copy()


def subtree_uids(el): return [e.get("data-uid") for e in el.iter() if e.get("data-uid")]


def mask_of(polys, s, shape, grow=0):
    m = np.zeros(shape, np.uint8)
    for p in polys: cv2.fillPoly(m, [np.round(p * s).astype(np.int32)], 1)
    if grow: m = cv2.dilate(m, np.ones((2 * grow + 1,) * 2, np.uint8))
    return m


def bbox_of(polys):
    a = np.vstack(polys); return a.min(0), a.max(0)


# ---------------------------------------------------------------- правки
class Ctx:
    def __init__(s_, s, shape, rng): s_.s, s_.shape, s_.rng, s_.n, s_.used = s, shape, rng, 0, np.zeros(shape, np.uint8)
    def free(s_, polys): return not (mask_of(polys, s_.s, s_.shape) & s_.used).any()
    def take(s_, polys): s_.used |= mask_of(polys, s_.s, s_.shape, grow=int(25 * s_.s))
    def new_uid(s_, kind): s_.n += 1; return f"{kind}_new{s_.n}"


def rec_of(op, obj, removed=(), added=(), moved=(), polys=None, old=None, new=None, extra=None):
    return dict(op=op, object_type=obj, removed=list(removed), added=list(added), moved=list(moved), polys=polys, old=old, new=new, extra=extra or {})


def op_partition_remove(root, objs, ctx):
    c = [o for o in objs if o["kind"] == "partition" and max(np.ptp(o["polys"][0], 0)) >= 70 and min(np.ptp(o["polys"][0], 0)) <= 40]
    if not c: return None
    o = ctx.rng.choice(c); inside = set(o["el"].iter()); polys = [p for q in objs if q["el"] in inside for p in q["polys"]]
    if not ctx.free(polys): return None
    parents(root)[o["el"]].remove(o["el"]); return rec_of("remove", "partition", removed=subtree_uids(o["el"]), polys=polys)


def op_partition_add(root, objs, ctx):
    walls = [o for o in objs if o["kind"] == "partition"] or [o for o in objs if o["kind"] == "outer_wall"]
    rooms = [o for o in objs if o["kind"] == "room" and o["subtype"] not in ("Undefined", "Outdoor")]
    if not walls or not rooms: return None
    th = min(max(float(np.median([min(np.ptp(p, 0)) for o in walls for p in o["polys"] if min(np.ptp(p, 0)) > 3] or [14])), 10), 24)
    occ = mask_of([p for o in objs if o["kind"] != "room" for p in o["polys"]], ctx.s, ctx.shape)
    par = parents(root); rooms = rooms[:]; ctx.rng.shuffle(rooms)
    for r in rooms:
        poly = r["polys"][0]; x0, y0 = poly.min(0); x1, y1 = poly.max(0); w, h = x1 - x0, y1 - y0
        if min(w, h) < 220: continue
        room = mask_of([poly], ctx.s, ctx.shape)
        for _ in range(8):
            f = ctx.rng.uniform(0.35, 0.65)
            box = [x0 + 0.2 * w, y0 + f * h - th / 2, x1 - 0.2 * w, y0 + f * h + th / 2] if w >= h else [x0 + f * w - th / 2, y0 + 0.2 * h, x0 + f * w + th / 2, y1 - 0.2 * h]
            q = [int(v * ctx.s) for v in box]
            if q[2] <= q[0] or q[3] <= q[1] or room[q[1]:q[3], q[0]:q[2]].mean() < .97 or occ[q[1]:q[3], q[0]:q[2]].mean() > .02: continue
            poly_box = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
            if not ctx.free([poly_box]): continue
            tmpl = ctx.rng.choice(walls)["el"]; new = copy.deepcopy(tmpl)
            for c in list(new):
                if c.tag != NS + "polygon": new.remove(c)
            for c in list(new)[1:]: new.remove(c)
            Mi = np.linalg.inv(acc(par[tmpl], par)); loc = tx(poly_box, Mi)
            new.find(NS + "polygon").set("points", " ".join(f"{x:.2f},{y:.2f}" for x, y in loc))
            if "transform" in new.attrib: del new.attrib["transform"]
            uid = ctx.new_uid("partition"); new.set("data-uid", uid); new.set("class", "Wall Added"); par[tmpl].append(new)
            return rec_of("add", "partition", added=[uid], polys=[poly_box])
    return None


def san_candidates(objs): return [o for o in objs if o["kind"] == "sanitary"]


def op_fixture_remove(root, objs, ctx):
    c = san_candidates(objs)
    if not c: return None
    o = ctx.rng.choice(c)
    if not ctx.free(o["polys"]): return None
    parents(root)[o["el"]].remove(o["el"]); return rec_of("remove", "sanitary", removed=subtree_uids(o["el"]), polys=o["polys"])


def op_fixture_move(root, objs, ctx):
    c = san_candidates(objs)
    if not c: return None
    o = ctx.rng.choice(c); ang = ctx.rng.uniform(0, 2 * np.pi); d = ctx.rng.uniform(80, 160); dx, dy = d * np.cos(ang), d * np.sin(ang)
    new = [p + [dx, dy] for p in o["polys"]]
    if not ctx.free(o["polys"] + new): return None
    o["el"].set("transform", f"translate({dx:.2f} {dy:.2f}) " + (o["el"].get("transform") or ""))
    return rec_of("move", "sanitary", moved=[o["el"].get("data-uid")], polys=o["polys"] + new, old=o["polys"], new=new)


def op_fixture_add(root, objs, ctx):
    c = san_candidates(objs); rooms = [o for o in objs if o["kind"] == "room" and o["subtype"] not in ("Undefined", "Outdoor")]
    if not c or not rooms: return None
    o = ctx.rng.choice(c); ang = ctx.rng.uniform(0, 2 * np.pi); d = ctx.rng.uniform(120, 220); dx, dy = d * np.cos(ang), d * np.sin(ang)
    new = [p + [dx, dy] for p in o["polys"]]; cen = np.vstack(new).mean(0)
    if not any(cv2.pointPolygonTest(r["polys"][0].astype(np.float32), tuple(map(float, cen)), False) >= 0 for r in rooms): return None
    occ = mask_of([p for q in objs if q["kind"] not in ("room",) for p in q["polys"]], ctx.s, ctx.shape)
    if (occ & mask_of(new, ctx.s, ctx.shape)).sum() > 0.05 * max(1, mask_of(new, ctx.s, ctx.shape).sum()) or not ctx.free(new): return None
    par = parents(root); cp = copy.deepcopy(o["el"]); uid = ctx.new_uid("sanitary")
    for e in cp.iter():
        if e.get("data-uid"): del e.attrib["data-uid"]
    cp.set("data-uid", uid); cp.set("transform", f"translate({dx:.2f} {dy:.2f}) " + (cp.get("transform") or "")); par[o["el"]].append(cp)
    return rec_of("add", "sanitary", added=[uid], polys=new)


def _opening(kind):
    def f(root, objs, ctx):
        c = [o for o in objs if o["kind"] == kind]
        if not c: return None
        o = ctx.rng.choice(c)
        if not ctx.free(o["polys"]): return None
        parents(root)[o["el"]].remove(o["el"]); return rec_of("remove", kind, removed=subtree_uids(o["el"]), polys=o["polys"])
    return f


def op_door_move(root, objs, ctx):
    doors = [o for o in objs if o["kind"] == "door"]
    if not doors: return None
    o = ctx.rng.choice(doors); p = o["polys"][0].astype(np.float32); (cx, cy), (w, h), a = cv2.minAreaRect(p)
    L = max(w, h); ax = np.radians(a if w >= h else a + 90); u = np.array([np.cos(ax), np.sin(ax)])
    if L < 40: return None
    walls = mask_of([q["polys"][0] for q in objs if q["kind"] in ("outer_wall", "partition")], ctx.s, ctx.shape)
    others = mask_of([q["polys"][0] for q in objs if q["kind"] in ("door", "window") and q is not o], ctx.s, ctx.shape, grow=int(8 * ctx.s))
    for _ in range(10):
        d = ctx.rng.choice([-1, 1]) * ctx.rng.uniform(1.0, 3.0) * L; new = [o["polys"][0] + u * d]; nm = mask_of(new, ctx.s, ctx.shape)
        if nm.sum() == 0 or (nm & walls).sum() / nm.sum() < .9 or (nm & others).sum() > 0.03 * nm.sum() or not ctx.free(o["polys"] + new): continue
        o["el"].set("transform", f"translate({u[0] * d:.2f} {u[1] * d:.2f}) " + (o["el"].get("transform") or ""))
        return rec_of("move", "door", moved=[o["el"].get("data-uid")], polys=o["polys"] + new, old=o["polys"], new=new)
    return None


def op_annex_remove(root, objs, ctx):
    rooms = [o for o in objs if o["kind"] == "room"]; indoor = [r for r in rooms if r["subtype"] not in ANNEX + ("Outdoor", "Undefined")]
    cand = [r for r in rooms if r["subtype"] in ANNEX]
    if not cand or len(indoor) < 3: return None
    ctx.rng.shuffle(cand); shape = ctx.shape; s = ctx.s
    hull = cv2.convexHull(np.round(np.vstack([r["polys"][0] for r in indoor]) * s).astype(np.int32)); hm = np.zeros(shape, np.uint8); cv2.fillConvexPoly(hm, hull, 1)
    indoor_m = mask_of([r["polys"][0] for r in indoor], s, shape); par = parents(root)
    for r in cand:
        poly = r["polys"][0]; am = mask_of([poly], s, shape)
        x0, y0 = poly.min(0) * s; x1, y1 = poly.max(0) * s; area = (x1 - x0) * (y1 - y0)
        if area < 0.02 * am.size or area > 0.35 * am.size or (am & hm).sum() / max(1, am.sum()) > 0.35: continue
        region = cv2.dilate(am, np.ones((int(2 * 45 * s) | 1,) * 2, np.uint8)); drop = []
        for o in objs:
            if o["kind"] in ("outer_wall", "partition"):
                wm = mask_of(o["polys"], s, shape); a = wm.sum()
                if a and (wm & region).sum() / a >= 0.75 and (cv2.dilate(wm, np.ones((int(2 * 22 * s) | 1,) * 2, np.uint8)) & indoor_m).sum() <= 0.04 * a: drop.append(o)
            elif o["kind"] in ("sanitary", "furniture", "stairs"):
                c = np.round(np.vstack(o["polys"]).mean(0) * s).astype(int)
                if 0 <= c[1] < shape[0] and 0 <= c[0] < shape[1] and region[c[1], c[0]]: drop.append(o)
        if sum(o["kind"] in ("outer_wall", "partition") for o in drop) < 2: continue
        polys = [p for o in drop + [r] for p in o["polys"]]
        if not ctx.free(polys): continue
        uids = []
        for o in drop + [r]:
            if o["el"] in par and o["el"] in par[o["el"]]:
                uids += subtree_uids(o["el"]); par[o["el"]].remove(o["el"])
        return rec_of("remove", "annex", removed=uids, polys=polys, extra={"annex_type": r["subtype"], "room_uid": r["el"].get("data-uid")})
    return None


OPS = {"partition_remove": op_partition_remove, "partition_add": op_partition_add, "fixture_remove": op_fixture_remove, "fixture_move": op_fixture_move,
       "fixture_add": op_fixture_add, "door_remove": _opening("door"), "window_remove": _opening("window"), "door_move": op_door_move, "annex_remove": op_annex_remove}
WEIGHTS = {"partition_remove": 3, "partition_add": 3, "fixture_remove": 2, "fixture_move": 3, "fixture_add": 2, "door_remove": 2, "window_remove": 2, "door_move": 2, "annex_remove": 3}


# ---------------------------------------------------------------- геометрия листа и растр
def sheet_transform(rng, shape, strong):
    h, w = shape
    ang = rng.uniform(0.3, 3.0) * rng.choice([-1, 1]) if strong else rng.uniform(-0.5, 0.5)
    sc = rng.uniform(0.95, 1.05) if strong else rng.uniform(0.99, 1.01)
    sh = (rng.uniform(-0.04, 0.04) * w, rng.uniform(-0.04, 0.04) * h) if strong else (rng.uniform(-0.01, 0.01) * w, rng.uniform(-0.01, 0.01) * h)
    G = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc); G[:, 2] += sh
    return G, {"rotation_deg": round(ang, 3), "scale": round(sc, 4), "shift_px": [round(sh[0], 1), round(sh[1], 1)]}


def raster(img, prof, rng):
    S = np.eye(3)
    if prof == "jpeg_low": img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(15, 30)])[1], 0)
    elif prof == "binary": img = ((img > 170) * 255).astype(np.uint8)
    elif prof == "lowres":
        k = rng.uniform(0.4, 0.6); h, w = img.shape; img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA); S = np.diag([k, k, 1.0])
    elif prof == "blur_jpeg": img = cv2.imdecode(cv2.imencode(".jpg", cv2.GaussianBlur(img, (0, 0), 1.3), [cv2.IMWRITE_JPEG_QUALITY, 35])[1], 0)
    elif prof == "noisy_scan":
        n = np.random.default_rng(rng.randint(0, 10 ** 6)).normal(0, 12, img.shape); img = np.clip(cv2.GaussianBlur(img, (0, 0), 0.8).astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img, S


def to_pixels(polys, s, T): return [np.round(tx(p * s, T), 1).tolist() for p in polys]


def describe(objs, s, T, plan, floor_name, fname, size):
    out = []
    for o in objs:
        px = to_pixels(o["polys"], s, T); a = np.vstack([np.array(p) for p in px])
        d = {"uid": o["el"].get("data-uid"), "type": o["kind"], "polygons": px, "bbox": [*np.round(a.min(0), 1).tolist(), *np.round(a.max(0), 1).tolist()]}
        if o["subtype"]: d["subtype"] = o["subtype"]
        if o["kind"] == "room": d["annex"] = o["subtype"] in ANNEX
        out.append(d)
    return {"schema": "plan-description/1.0", "source": {"dataset": "CubiCasa5K", "plan_id": plan, "floor": floor_name}, "image": {"file": fname, "width": size[1], "height": size[0]}, "units": "px", "objects": out}


def bbox_px(polys, s, T):
    a = np.vstack([tx(p * s, T) for p in polys]); return [*np.round(a.min(0), 1).tolist(), *np.round(a.max(0), 1).tolist()]


def make_pair(plan, path, rng, positive, pid, out_dir, split, prefer_annex=False):
    base = load_floor0(path)
    if base is None: return None
    w = float(base.get("width")); s = WIDTH / w; objs0 = scan(base)
    B, A = copy.deepcopy(base), copy.deepcopy(base); shape = render(base, s).shape; ctx = Ctx(s, shape, rng); recs = []
    if positive:
        k = rng.choices([1, 2, 3], [5, 3, 2])[0]; tries = 0
        while len(recs) < k and tries < 25:
            tries += 1; name = "annex_remove" if (prefer_annex and tries == 1) else rng.choices(list(OPS), [WEIGHTS[n] for n in OPS])[0]; target = rng.choice(["before", "after"]); T_ = B if target == "before" else A
            r = OPS[name](T_, scan(T_), ctx)
            if r is None: continue
            ctx.take(r["polys"]); r["name"] = name; r["target"] = target; recs.append(r)
        if not recs: return None
    oB, oA = scan(B), scan(A); uB = {o["el"].get("data-uid") for o in oB}; uA = {o["el"].get("data-uid") for o in oA}
    exp_removed = {u for r in recs for u in (r["removed"] if r["target"] == "after" else r["added"])}
    exp_added = {u for r in recs for u in (r["added"] if r["target"] == "after" else r["removed"])}
    if (uB - uA) != exp_removed or (uA - uB) != exp_added: return None  # внутренняя проверка согласованности
    imB, imA = render(B, s), render(A, s)
    GB, gB = sheet_transform(rng, shape, False); GA, gA = sheet_transform(rng, shape, True)
    imB = cv2.warpAffine(imB, GB, (shape[1], shape[0]), flags=cv2.INTER_LINEAR, borderValue=255); imA = cv2.warpAffine(imA, GA, (shape[1], shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
    pB, pA = rng.choice(PROFILES), rng.choice(PROFILES)
    if rng.random() < 0.4: pA = pB
    imB, SB = raster(imB, pB, rng); imA, SA = raster(imA, pA, rng)
    TB = SB @ np.vstack([GB, [0, 0, 1]]); TA = SA @ np.vstack([GA, [0, 0, 1]]); T_ba = TA @ np.linalg.inv(TB)
    d = out_dir / pid; d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "before.png"), imB); cv2.imwrite(str(d / "after.png"), imA)
    json.dump(describe(oB, s, TB, plan, "first", "before.png", imB.shape), open(d / "before.json", "w"), ensure_ascii=False)
    json.dump(describe(oA, s, TA, plan, "first", "after.png", imA.shape), open(d / "after.json", "w"), ensure_ascii=False)
    changes = []
    for i, r in enumerate(recs, 1):
        tgt = r["target"]
        if r["op"] == "move":
            old, new = r["old"], r["new"]; vb, va = (old, new) if tgt == "after" else (new, old); verb = "moved"
            bb, ba = bbox_px(vb, s, TB), bbox_px(va, s, TA); removed, added, moved = [], [], r["moved"]
        else:
            # действие над «после»: remove даёт «удалено», add даёт «добавлено»; над «до» наоборот
            verb = ("removed" if r["op"] == "remove" else "added") if tgt == "after" else ("added" if r["op"] == "remove" else "removed")
            bb, ba = bbox_px(r["polys"], s, TB), bbox_px(r["polys"], s, TA); removed = r["removed"] if verb == "removed" else []; added = r["added"] if verb == "added" else []
            if verb == "removed": removed = r["removed"] if r["op"] == "remove" else r["added"]
            else: added = r["removed"] if r["op"] == "remove" else r["added"]
            moved = []
        typ = f"{'plumbing' if r['object_type'] == 'sanitary' else r['object_type']}_{verb}"
        desc = f"{OBJ_RU[r['object_type']].capitalize()} {VERB_RU[GENDER[r['object_type']]][verb]}"
        if r["object_type"] == "annex": desc += f" ({r['extra'].get('annex_type')})"
        changes.append({"id": i, "type": typ, "object_type": r["object_type"], "operation": verb, "description_ru": desc, "uids_removed": removed, "uids_added": added, "uids_moved": moved,
                        "bbox_before": bb, "bbox_after": ba, **({"annex_type": r["extra"]["annex_type"]} if r["object_type"] == "annex" else {})})
    meta = {"pair_id": pid, "plan_id": plan, "split": split, "positive": bool(recs), "n_changes": len(changes), "change_types": sorted({c["type"] for c in changes}),
            "before": {"profile": pB, **gB, "size": list(imB.shape[::-1])}, "after": {"profile": pA, **gA, "size": list(imA.shape[::-1])},
            "transform_before_to_after": np.round(T_ba, 6).tolist(), "note": "bbox: [x0,y0,x1,y1] в пикселях соответствующей картинки; transform_before_to_after: 3x3, точки before -> after"}
    json.dump({"meta": meta, "changes": changes}, open(d / "changes.json", "w"), ensure_ascii=False, indent=1)
    return meta


def split_of(plan):
    h = int(hashlib.md5(plan.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", default="dataset"); ap.add_argument("--pos", type=int, default=1)
    ap.add_argument("--neg", type=int, default=1); ap.add_argument("--limit", type=int); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    src = Path(a.src); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); ids = sorted(p.name for p in src.iterdir() if p.is_dir())[: a.limit]
    index = []; skipped = Counter()
    for n, plan in enumerate(ids):
        path = src / plan / "model.svg"
        for kind, cnt in (("pos", a.pos), ("neg", a.neg)):
            for j in range(cnt):
                for attempt in range(6):  # если правки не получились, пробуем другой сид
                    rng = random.Random(f"{a.seed}-{plan}-{kind}-{j}-{attempt}")
                    pid = f"{plan}_{kind}{j}"; m = make_pair(plan, path, rng, kind == "pos", pid, out / "pairs" / kind, split_of(plan), prefer_annex=(kind == "pos" and j == 0 and attempt < 3))
                    if m: index.append(m); break
                else: skipped[kind] += 1
        if n % 20 == 0: print(f"{n}/{len(ids)} планов, пар: {len(index)}", flush=True)
    with open(out / "index.jsonl", "w") as f:
        for m in index: f.write(json.dumps({"path": f"pairs/{'pos' if m['positive'] else 'neg'}/{m['pair_id']}", **{k: m[k] for k in ("pair_id", "plan_id", "split", "positive", "n_changes", "change_types")}}, ensure_ascii=False) + "\n")
    c = Counter(t for m in index for t in m["change_types"]); sp = Counter(m["split"] for m in index)
    print("пар:", len(index), "пропущено:", dict(skipped)); print("сплиты:", dict(sp)); print("типы изменений (пар с таким типом):", dict(c))


if __name__ == "__main__":
    main()
