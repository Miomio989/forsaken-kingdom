"""
MBSE CG Foundry - first-person weapon sprites (Staff, Wand, Ethereal Crossbow).

3D high-poly base models (lathe/sweep/superquadric meshes) with PBR materials & procedural normal maps, an armoured
gloved forearm, keyframed animation poses (idle + attack), then HDR VFX (flames, lightning, bursts, bloom) -> baked to
768x576 RGBA sprite sheets in assets/sprites/weapons/.  Models are exported as dev resources to dev_assets/models/.

    python tools/model_weapons.py [sprites] [fx] [beauty] [obj]     (default: all)
"""
from __future__ import annotations
import sys, os, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw
from gfx3d import *
import matlib as ml
import vfx2d as fx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "assets", "sprites", "weapons")
FXOUT = os.path.join(ROOT, "assets", "sprites", "fx")
OBJ = os.path.join(ROOT, "dev_assets", "models")
PREV = os.path.join(ROOT, "visual-preview")
W, H, SS = 960, 576, 3          # 5:3 canvas: wide enough to place the weapon right of centre (Duke 3D style)
SCREEN_CX = 0.60                  # horizontal screen position (fraction of width) of the frame centre
CAM = dict(eye=(0, 0, 0), target=(0, 0, -1), fov=44.0)
_M = {}


def mats():
    if _M:
        return _M
    _M.update(
        ebony=ml.oak("ebony_oak_runed", seed=11, dark=(0.05, 0.03, 0.02), light=(0.20, 0.11, 0.055), runes=4, rune_col=(0.2, 0.5, 1.0), rune_i=0.8),
        stock=ml.oak("walnut_stock", seed=21, dark=(0.12, 0.06, 0.03), light=(0.36, 0.20, 0.10)),
        gold=ml.metal("gilded_bronze", (1.0, 0.72, 0.28), rough=0.27, seed=2, dent=0.35, patina=(0.35, 0.2, 0.05)),
        bronze=ml.metal("aged_bronze", (0.78, 0.50, 0.26), rough=0.38, seed=4, dent=0.6, patina=(0.10, 0.30, 0.22)),
        steel=ml.metal("blued_steel", (0.46, 0.50, 0.58), rough=0.28, seed=6, dent=0.4),
        iron=ml.metal("black_iron", (0.22, 0.22, 0.25), rough=0.5, seed=8, dent=0.8),
        glove=ml.skin_glove(), sleeve=ml.cloth("crimson_sleeve", (0.55, 0.07, 0.08)),
        leather=ml.leather("grip_leather", (0.30, 0.13, 0.07)),
        cblue=ml.crystal("ether_crystal_blue", (0.22, 0.52, 1.0)), camber=ml.crystal("ember_orb", (1.0, 0.50, 0.10)),
        cgreen=ml.crystal("ether_crystal_green", (0.25, 1.0, 0.35)),
        limb=ml.metal("ethereal_limb", (0.30, 0.34, 0.38), rough=0.28, seed=13, dent=0.3, runes=9, rune_col=(0.3, 1.0, 0.45), rune_i=1.4),
        cord=ml.flame_core("ether_cord", (0.4, 1.0, 0.5), 2.4),
        ebonycore=ml.oak("ebony_core", seed=31, dark=(0.03, 0.02, 0.02), light=(0.12, 0.07, 0.05)),
    )
    return _M


def project(p):
    p = np.asarray(p, np.float64); eye = np.asarray(CAM["eye"], float)
    fwd = nz(np.asarray(CAM["target"], float) - eye); right = nz(np.cross(fwd, (0, 1, 0))); up = np.cross(right, fwd)
    r = p - eye; z = r @ fwd; f = (H / 2) / math.tan(math.radians(CAM["fov"]) / 2)
    return W / 2 + (r @ right) / z * f, H / 2 - (r @ up) / z * f, f / z


def tf(M, p):
    return (np.asarray(M, np.float64) @ np.array([p[0], p[1], p[2], 1.0]))[:3]


# --------------------------------------------------------------- hand & arm
def fist(shaft_r, M, axis_tilt=0.0):
    """Armoured gloved fist wrapping a vertical shaft (Y axis); back of hand faces +Z (camera). Returns meshes (local)."""
    m = mats(); fr = 0.0135; Rf = shaft_r + fr * 0.9; ms = []
    for i in range(4):
        y = (1.5 - i) * 0.0272; rad = fr * (1.0 if i < 3 else 0.82)
        t = np.linspace(0, 1, 30); phi = -0.55 + t * (4.3 if i < 3 else 3.7)
        yy = y - 0.004 * np.sin(t * math.pi) * (1 if i % 2 else -1)
        path = np.stack([Rf * np.sin(phi), yy, Rf * np.cos(phi)], 1)
        r = rad * (1 - 0.22 * t ** 2) * (1 + 0.28 * np.exp(-((t - 0.07) / 0.06) ** 2))
        ms += sweep(path, r, r * 0.95, m["glove"], segs=14, uv=(1, 2))
        # bronze knuckle guard
        ph = -0.12
        kp = np.array([Rf * 1.02 * math.sin(ph), y, Rf * 1.02 * math.cos(ph)])
        ms += place(superq((0.011, 0.0105, 0.0035), m["bronze"], e=(0.35, 0.35), nu=20, nv=12),
                    xf(mat_t(*kp), mat_ry(ph), mat_rx(0.0)))
    # palm / back of hand block, gilded back plate
    ms += place(superq((0.038, 0.066, 0.032), m["glove"], e=(0.4, 0.4), nu=28, nv=18, uv=(2, 2)), mat_t(-0.034, 0.0, 0.050))
    ms += place(superq((0.032, 0.056, 0.0065), m["gold"], e=(0.3, 0.3), nu=28, nv=14), xf(mat_t(-0.032, 0.0, 0.0845), mat_ry(-0.2)))
    ms += place(superq((0.020, 0.040, 0.0045), m["bronze"], e=(0.4, 0.4), nu=20, nv=12), xf(mat_t(-0.032, 0.0, 0.0905), mat_ry(-0.2)))
    # thumb wrapping over the index finger
    tp = catmull([(-0.056, 0.036, 0.066), (-0.043, 0.075, 0.042), (-0.012, 0.090, 0.004), (0.028, 0.086, -0.018)], 20)
    tr = np.linspace(0.0155, 0.0105, 20)
    ms += sweep(tp, tr, tr * 0.92, m["glove"], segs=14, uv=(1, 2))
    return place(ms, M)


def arm(wrist_w, shoulder, k=1.0):
    m = mats(); wrist_w = np.asarray(wrist_w, float); sh = np.asarray(shoulder, float)
    d = sh - wrist_w
    pts = [wrist_w, wrist_w + d * 0.30 + np.array([0, -0.02, 0.0]), wrist_w + d * 0.66, sh]
    path = catmull(pts, 44)
    r = np.linspace(0.044, 0.074, 44) * k
    ms = sweep(path, r, r, m["sleeve"], segs=18, uv=(2, 3), caps=False)
    ms += sweep(path[:20], r[:20] + 0.008 * k, r[:20] + 0.008 * k, m["steel"], segs=20, uv=(2, 1))
    for j in (0, 6, 12, 19):
        ms += sweep(path[max(0, j - 1):j + 2], r[j] + 0.0125 * k, r[j] + 0.0125 * k, m["gold"], segs=20)
    return ms


def lights(glow_pos=None, glow_col=(0.3, 0.6, 1.0), glow_i=1.0, key_i=2.1):
    L = [dict(type="dir", dir=(0.42, -0.58, -0.70), color=(1.0, 0.80, 0.58), i=key_i, shadow=True),
         dict(type="dir", dir=(-0.55, -0.12, 0.82), color=(0.38, 0.55, 1.0), i=1.5),
         dict(type="dir", dir=(0.75, 0.25, -0.55), color=(0.9, 0.45, 0.30), i=0.45)]
    if glow_pos is not None:
        L.append(dict(type="point", pos=tuple(glow_pos), color=glow_col, i=glow_i, radius=0.85))
    return L


ENV = dict(sky=(0.22, 0.25, 0.38), ground=(0.08, 0.06, 0.06), amb=0.9, rim=(0.45, 0.65, 1.0),
           boxes=[((-0.5, 0.7, 0.55), (1.0, 0.82, 0.62), 0.30, 2.2), ((0.85, 0.25, 0.5), (0.45, 0.62, 1.0), 0.35, 1.3),
                  ((0.0, 0.2, -1.0), (0.9, 0.6, 0.4), 0.4, 0.8)])


# ---------------------------------------------------------------- the weapons
def staff_model(p):
    m = mats(); ms = []
    prof = catmull([(0.026, -1.05), (0.0275, -0.45), (0.0262, 0.0), (0.0275, 0.20), (0.027, 0.30)], 28)
    ms += lathe([tuple(a) for a in prof], m["ebony"], 44, uv=(1, 5))
    ms += lathe([(0.033, -0.17), (0.0338, -0.10), (0.0338, 0.10), (0.033, 0.15)], m["leather"], 36, uv=(2, 2))
    for y0 in (0.17, -0.30):
        ms += lathe([(0.028, y0), (0.040, y0 + 0.005), (0.044, y0 + 0.016), (0.040, y0 + 0.027), (0.028, y0 + 0.032)], m["gold"], 36)
    shaft = ms; ms = []
    ms += lathe([(0.028, 0.44), (0.040, 0.445), (0.044, 0.456), (0.040, 0.467), (0.028, 0.472)], m["gold"], 36)
    # collar cup
    ms += lathe([(0.031, 0.47), (0.044, 0.495), (0.054, 0.53), (0.047, 0.56), (0.034, 0.575)], m["gold"], 40)
    ms += lathe([(0.034, 0.575), (0.0, 0.575)], m["bronze"], 40)
    # four spiralling bronze claws holding the crystal
    for k in range(4):
        a_k = k * math.pi / 2 + 0.3; t = np.linspace(0, 1, 30)
        rr = np.interp(t, [0, 0.2, 0.5, 0.8, 1], [0.045, 0.088, 0.098, 0.072, 0.012])
        yy = np.interp(t, [0, 0.2, 0.5, 0.8, 1], [0.56, 0.63, 0.74, 0.86, 0.97])
        aa = a_k + 1.1 * t
        path = np.stack([rr * np.cos(aa), yy, rr * np.sin(aa)], 1)
        rad = 0.0115 * (1 - 0.6 * t) + 0.0028
        ms += sweep(path, rad, rad * 0.8, m["gold"], segs=10)
        ms += place(superq((0.0085, 0.0085, 0.0085), m["gold"], e=(1, 1), nu=12, nv=8), mat_t(*path[-1]))
    ms += place(superq((0.022, 0.022, 0.022), m["gold"], e=(1, 1), nu=16, nv=10), mat_t(0, 0.975, 0))
    # faceted ether crystal
    cry = lathe([(0.0, 0.575), (0.040, 0.62), (0.062, 0.70), (0.058, 0.78), (0.030, 0.86), (0.0, 0.915)], m["cblue"].with_emis(p["glow"]), 6)
    ms += [c.flat() for c in cry]
    # orbiting rune rings
    for j, (tilt, ph, rad) in enumerate(((0.55, p["ring"], 0.128), (-0.7, -p["ring"] * 1.3 + 1.0, 0.152))):
        a = np.linspace(0, 2 * math.pi, 56, endpoint=False)
        path = np.stack([rad * np.cos(a), 0 * a, rad * np.sin(a)], 1)
        path = np.vstack([path, path[:1]])
        ms += place(sweep(path, 0.0045, 0.0045, m["gold"], segs=8, caps=False), xf(mat_t(0, 0.745, 0), mat_ry(ph), mat_rx(tilt + 0.2 * j), mat_rz(0.25 * (j * 2 - 1))))
    ms = shaft + place(ms, mat_t(0, -0.28, 0))
    return ms, (0.0, 0.745 - 0.28, 0.0), (-0.03, -0.075, 0.06), 0.027


def wand_model(p):
    m = mats(); ms = []
    ms += lathe([(0.0135, -0.20), (0.0145, 0.0), (0.0145, 0.20), (0.0135, 0.22)], m["ebonycore"], 32, uv=(1, 2))
    ms += lathe([(0.0195, -0.14), (0.0200, -0.06), (0.0200, 0.08), (0.0195, 0.10)], m["leather"], 32, uv=(2, 2))
    for s in range(2):
        t = np.linspace(0, 1, 90); ang = 2 * math.pi * 1.7 * t + s * math.pi
        path = np.stack([0.019 * np.cos(ang), 0.10 + 0.115 * t, 0.019 * np.sin(ang)], 1)
        ms += sweep(path, 0.0048, 0.0048, m["gold"], segs=8)
    ms += place(superq((0.024, 0.024, 0.024), m["gold"], e=(1, 1), nu=20, nv=12), mat_t(0, -0.21, 0))
    ms += lathe([(0.0155, 0.095), (0.026, 0.099), (0.028, 0.109), (0.026, 0.119), (0.0155, 0.123)], m["gold"], 28)
    shaft = ms; ms = []
    ms += lathe([(0.0155, 0.30), (0.026, 0.304), (0.028, 0.314), (0.026, 0.324), (0.0155, 0.328)], m["gold"], 28)
    ms += lathe([(0.0125, 0.335), (0.028, 0.358), (0.031, 0.382), (0.022, 0.405)], m["gold"], 32)
    for k in range(3):
        a_k = k * 2 * math.pi / 3 + 0.4; t = np.linspace(0, 1, 26)
        rr = np.interp(t, [0, 0.25, 0.55, 0.85, 1], [0.022, 0.052, 0.056, 0.036, 0.010])
        yy = np.interp(t, [0, 0.25, 0.55, 0.85, 1], [0.39, 0.43, 0.49, 0.56, 0.60]); aa = a_k + 0.7 * t
        path = np.stack([rr * np.cos(aa), yy, rr * np.sin(aa)], 1)
        rad = 0.0075 * (1 - 0.6 * t) + 0.0025
        ms += sweep(path, rad, rad * 0.8, m["gold"], segs=8)
    for sgn in (-1, 1):  # elven wing guards
        path = catmull([(sgn * 0.016, 0.352, 0), (sgn * 0.058, 0.372, 0), (sgn * 0.092, 0.425, 0), (sgn * 0.098, 0.47, 0)], 22)
        ww = np.linspace(0.0, 0.011, 22) ** 0.8 * 0 + np.interp(np.linspace(0, 1, 22), [0, 0.5, 1], [0.011, 0.016, 0.0025])
        ms += sweep(path, 0.0035, ww, m["gold"], segs=8, up=(0, 0, 1))
    orb = superq((0.036, 0.040, 0.036), m["camber"].with_emis(p["glow"]), e=(1, 1), nu=36, nv=24)
    ms += place(orb, mat_t(0, 0.49, 0))
    ms += place(lathe([(0.0, 0.595), (0.008, 0.60), (0.005, 0.625), (0.0, 0.645)], m["gold"], 10), mat_t(0, 0, 0))
    ms = shaft + place(ms, mat_t(0, -0.17, 0))
    return ms, (0.0, 0.49 - 0.17, 0.0), (-0.03, -0.075, 0.06), 0.0155


def crossbow_model(p):
    """Local: x right, y up, -z forward (muzzle). Returns meshes in local space; hand under the grip."""
    m = mats(); ms = []
    ten = p["tension"]
    # stock - tapering sweep along z
    path = np.stack([np.zeros(24), np.zeros(24), np.linspace(0.20, -0.46, 24)], 1)
    rx = np.interp(np.linspace(0, 1, 24), [0, 0.3, 1], [0.040, 0.034, 0.026]); ry = np.interp(np.linspace(0, 1, 24), [0, 0.3, 1], [0.050, 0.044, 0.030])
    ms += sweep(path, rx, ry, m["stock"], segs=22, uv=(2, 3), up=(0, 1, 0))
    ms += place(superq((0.036, 0.046, 0.010), m["bronze"], e=(0.3, 0.3), nu=24, nv=14), mat_t(0, 0, 0.205))   # butt cap
    ms += place(superq((0.0095, 0.007, 0.34), m["iron"], e=(0.3, 0.3), nu=16, nv=10), mat_t(0, 0.040, -0.06))  # rail
    for z0 in (0.17, -0.12, -0.34):
        ms += place(superq((0.037, 0.047, 0.007), m["bronze"], e=(0.25, 0.25), nu=22, nv=12), mat_t(0, 0.0, z0))
    ms += place(superq((0.014, 0.020, 0.045), m["iron"], e=(0.3, 0.3), nu=16, nv=10), mat_t(0, 0.052, -0.17 + 0.0))  # latch
    # pistol grip + trigger guard
    gp = catmull([(0, -0.03, 0.15), (0, -0.09, 0.165), (0, -0.19, 0.19)], 12)
    ms += sweep(gp, np.linspace(0.027, 0.024, 12), np.linspace(0.022, 0.026, 12), m["leather"], segs=16, uv=(2, 2))
    tg = catmull([(0, -0.035, 0.06), (0, -0.075, 0.04), (0, -0.075, 0.0), (0, -0.04, -0.02)], 16)
    ms += sweep(tg, 0.0055, 0.011, m["steel"], segs=8)
    # prod / limbs: iron riser block + two bowed limbs
    zc = -0.40
    ms += place(superq((0.058, 0.044, 0.040), m["iron"], e=(0.3, 0.3), nu=24, nv=14), mat_t(0, 0.012, zc))
    for sgn in (-1, 1):
        xs = np.linspace(0.04, 0.47, 34)
        bow = np.interp(ten, [-0.5, 0, 1], [-0.10, -0.012, 0.092]) * (xs / 0.47) ** 2.2
        path = np.stack([sgn * xs, 0.012 + 0 * xs, zc + bow], 1)
        rr = np.interp(xs, [0.04, 0.2, 0.47], [0.021, 0.016, 0.0065]); hh = np.interp(xs, [0.04, 0.2, 0.47], [0.038, 0.030, 0.014])
        ms += sweep(path, rr, hh, m["limb"], segs=14, uv=(1, 2), up=(0, 1, 0))
        for xb in (0.14, 0.30):
            k = int((xb - 0.04) / 0.43 * 33)
            ms += sweep(path[k - 1:k + 2], np.interp(xb, [0.04, 0.47], [0.024, 0.01]), np.interp(xb, [0.04, 0.47], [0.04, 0.019]), m["bronze"], segs=14)
        tip = path[-1]
        ms += place(superq((0.014, 0.014, 0.016), m["gold"], e=(0.8, 0.8), nu=16, nv=10), mat_t(*tip))
        ms += place([c.flat() for c in lathe([(0, 0.0), (0.009, 0.014), (0.0, 0.034)], m["cgreen"].with_emis(p["glow"]), 6)],
                    xf(mat_t(tip[0], tip[1] + 0.0, tip[2]), mat_rx(-math.pi / 2)))
    # stirrup ring
    a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    ring = np.vstack([np.stack([0.034 * np.cos(a), 0.034 * np.sin(a), 0 * a], 1)] * 1); ring = np.vstack([ring, ring[:1]])
    ms += place(sweep(ring, 0.006, 0.006, m["steel"], segs=8, caps=False), mat_t(0, 0.0, -0.475))
    # string
    zs = np.interp(ten, [-0.5, 0, 1], [zc - 0.05, zc - 0.0, zc + 0.215]) if p.get("string_back", True) else zc
    tipL = (-0.47, 0.012, zc + np.interp(ten, [-0.5, 0, 1], [-0.10, -0.012, 0.092])); tipR = (0.47, tipL[1], tipL[2])
    sp = np.vstack([catmull([tipL, (-0.2, 0.044, (tipL[2] + zs) / 2 + 0.0), (0, 0.047, zs)], 18), catmull([(0, 0.047, zs), (0.2, 0.044, (tipL[2] + zs) / 2), tipR], 18)[1:]])
    ms += sweep(sp, 0.0034, 0.0034, m["cord"].with_emis(p["glow"] * 1.1), segs=8)
    # bolt
    if p.get("bolt", 0) > 0:
        bz = p.get("bolt_z", zs); head = bz - 0.52
        bp = np.stack([np.zeros(10), np.full(10, 0.054), np.linspace(bz, head, 10)], 1)
        ms += sweep(bp, 0.0068, 0.0068, m["steel"], segs=10, caps=False)
        for k in range(3):
            ang = k * 2 * math.pi / 3 + math.pi / 2
            ms += place(superq((0.0015, 0.020, 0.036), m["gold"], e=(0.3, 0.3), nu=12, nv=8),
                        xf(mat_t(0, 0.054, bz - 0.02), mat_rz(ang), mat_t(0, 0.016, 0)))
        ms += place([c.flat() for c in lathe([(0, 0.0), (0.0165, 0.012), (0.0, 0.075)], m["cgreen"].with_emis(p["glow"] * 1.2), 6)],
                    xf(mat_t(0, 0.054, head), mat_rx(-math.pi / 2)))
    return ms, (0.0, 0.054, zs - 0.45), None, None


# ------------------------------------------------------------------ poses
def wmat(pos, off, rot, sc):
    return xf(mat_t(pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]), mat_rz(rot[2]), mat_ry(rot[1]), mat_rx(rot[0]), mat_s(sc))


CFG = {
    "staff": dict(model=staff_model, pos=(0.20, -0.37, -1.15), sc=1.15, base_rot=(0.0, 0.0, 0.17), shoulder=(0.85, -1.0, 0.55)),
    "wand": dict(model=wand_model, pos=(0.17, -0.27, -1.05), sc=1.25, base_rot=(0.0, 0.0, 0.14), shoulder=(0.90, -0.95, 0.45)),
    # crossbow: FPS "equipped weapon" framing - held low-right, muzzle foreshortened toward the crosshair, hand at the bottom edge
    "crossbow": dict(model=crossbow_model, pos=(0.36, -0.37, -1.95), sc=1.9, base_rot=(0.42, 0.26, -0.04), shoulder=(1.5, -1.9, 0.9), offk=1.52),
}


def poses(name):
    """(anim, tics_per_frame, pose dict) lists."""
    P = []
    if name == "staff":
        for k in range(4):
            ph = k / 4 * 2 * math.pi
            P.append(("idle", 8, dict(off=(0, 0.004 * math.sin(ph), 0), rot=(0.01 * math.sin(ph), 0, 0), glow=2.0 + 0.7 * math.sin(ph), ring=ph, fx="idle", k=k)))
        A = [((0.04, -0.07, 0.10), (0.30, 0, 0.0), 3.2, "charge"), ((-0.03, 0.05, -0.26), (-0.42, 0, -0.03), 4.2, "strike1"),
             ((-0.07, 0.09, -0.44), (-0.62, 0, -0.06), 5.0, "strike2"), ((-0.05, 0.06, -0.36), (-0.52, 0, -0.04), 3.8, "strike3"),
             ((-0.01, 0.01, -0.14), (-0.22, 0, 0.0), 2.8, "recover"), ((0.0, 0.0, -0.03), (-0.04, 0, 0.0), 2.2, "settle")]
        for i, (o, r, g, f) in enumerate(A):
            P.append(("attack", 4 if i != 2 else 6, dict(off=o, rot=r, glow=g, ring=1.3 + i * 1.2, fx=f, k=i)))
    elif name == "wand":
        for k in range(4):
            ph = k / 4 * 2 * math.pi
            P.append(("idle", 8, dict(off=(0, 0.004 * math.sin(ph), 0), rot=(0.01 * math.sin(ph), 0, 0), glow=2.2 + 0.8 * math.sin(ph), ring=0, fx="idle", k=k)))
        A = [((0.0, -0.02, 0.05), (0.10, 0, 0.0), 3.6, "charge"), ((0.0, -0.04, 0.14), (0.20, 0, 0.0), 5.5, "fire1"),
             ((0.0, -0.05, 0.19), (0.26, 0, 0.0), 4.4, "fire2"), ((0.0, -0.02, 0.09), (0.13, 0, 0.0), 3.0, "recover"), ((0.0, 0.0, 0.02), (0.03, 0, 0.0), 2.3, "settle")]
        for i, (o, r, g, f) in enumerate(A):
            P.append(("attack", 3, dict(off=o, rot=r, glow=g, ring=0, fx=f, k=i)))
    else:
        for k in range(3):
            ph = k / 3 * 2 * math.pi
            P.append(("idle", 10, dict(off=(0, 0.003 * math.sin(ph), 0), rot=(0, 0, 0), glow=1.6 + 0.6 * math.sin(ph), tension=1.0, bolt=1, fx="idle", k=k)))
        A = [((0, 0.01, 0.05), (0.05, 0, 0), 4.2, -0.35, 0, "release"), ((0, 0.015, 0.09), (0.09, 0, 0), 3.2, 0.25, 0, "flex"),
             ((0, 0.005, 0.05), (0.04, 0, 0), 2.4, -0.04, 0, "settle"), ((0, 0.0, 0.02), (0.0, 0, 0), 2.6, 0.35, 1, "reload1"),
             ((0, 0.0, 0.01), (0.0, 0, 0), 3.0, 0.75, 1, "reload2"), ((0, 0.0, 0.0), (0.0, 0, 0), 2.4, 1.0, 1, "cock")]
        for i, (o, r, g, t, b, f) in enumerate(A):
            P.append(("attack", 4, dict(off=o, rot=r, glow=g, tension=t, bolt=b, fx=f, k=i, string_back=True)))
    return P


def build_frame(name, p):
    cfg = CFG[name]
    ok = cfg.get("offk", 1.0)
    M = wmat(cfg["pos"], tuple(o * ok for o in p["off"]), tuple(a + b for a, b in zip(p["rot"], cfg["base_rot"])), cfg["sc"])
    local, fxpos, wrist, shaft_r = cfg["model"](p)
    ms = place(local, M)
    if name == "crossbow":
        Mh = xf(M, mat_t(0, -0.115, 0.172), mat_rx(-0.24))
        ms += place(fist(0.027, np.eye(4)), Mh)
        wrist_w = tf(Mh, (-0.03, -0.075, 0.06))
    else:
        ms += fist(shaft_r, M)
        wrist_w = tf(M, wrist)
    ms += arm(wrist_w, cfg["shoulder"], cfg["sc"] / 1.25)
    return ms, tf(M, fxpos), M


def fx_layer(name, p, cp, h, w):
    """Procedural HDR VFX for this pose. cp = projected (x, y, px-per-meter) of the weapon's emitter point."""
    cx, cy, ppm = cp; L = np.zeros((h, w, 3), np.float32); f = p["fx"]; k = p["k"]
    seed = 100 + k * 7
    if name == "staff":
        blue = (0.35, 0.65, 1.0)
        L += fx.glow_disc(h, w, cx, cy, 70 * p["glow"] / 2.5, blue, 0.30 * p["glow"] / 2.5)
        if f == "idle":
            L += fx.motes(h, w, 5, 22, (cx - 120, cy - 150, cx + 120, cy + 90), blue, 0.9, t=k / 4)
            if k % 2 == 0: L += fx.lightning(h, w, (cx, cy - 18), (cx + 60 - k * 55, cy - 70 + k * 12), seed=seed, color=blue, i=0.8, width=1.6, branches=1, depth=5)
        elif f == "charge":
            L += fx.motes(h, w, 9, 40, (cx - 170, cy - 180, cx + 170, cy + 120), blue, 1.3, t=0.4)
            for j in range(3): L += fx.lightning(h, w, (cx, cy), (cx + 90 * math.cos(j * 2.1 + 0.4), cy + 90 * math.sin(j * 2.1 + 0.4)), seed=seed + j, color=blue, i=1.0, width=1.8)
        elif f == "strike1":
            L += fx.starburst(h, w, cx, cy, 110, 8, blue, 0.9, seed=seed)
            for j in range(3): L += fx.lightning(h, w, (cx, cy), (cx - 150 + j * 140, cy - 150 - j * 15), seed=seed + j, color=blue, i=1.2, width=2.2)
        elif f == "strike2":
            L += fx.starburst(h, w, cx, cy, 210, 12, (0.55, 0.8, 1.0), 1.3, rot=0.2, seed=seed)
            L += fx.ring(h, w, cx, cy, 105, 12, (0.7, 0.9, 1.0), 1.4) + fx.ring(h, w, cx, cy, 165, 18, blue, 0.9)
            for j in range(6): L += fx.lightning(h, w, (cx, cy), (cx + 240 * math.cos(j * 1.05 + 0.3), cy + 200 * math.sin(j * 1.05 + 0.3)), seed=seed + j, color=blue, i=1.4, width=2.6)
            L += fx.sparks(h, w, (cx, cy), 46, 1.0, (10, 55), (0, -1), (0.7, 0.9, 1.0), seed=seed, i=2.0, cone=2.0)
        elif f == "strike3":
            L += fx.starburst(h, w, cx, cy, 150, 10, blue, 0.9, rot=0.5, seed=seed)
            L += fx.ring(h, w, cx, cy, 205, 24, blue, 0.8)
            for j in range(3): L += fx.lightning(h, w, (cx, cy), (cx + 220 * math.cos(j * 2.0 + 1.0), cy + 190 * math.sin(j * 2.0 + 1.0)), seed=seed + j, color=blue, i=1.3, width=2.2)
            L += fx.sparks(h, w, (cx, cy), 30, 1.1, (8, 40), (0, -1), blue, seed=seed, i=1.6, cone=2.0)
        elif f == "recover":
            L += fx.ring(h, w, cx, cy, 235, 30, blue, 0.4)
            L += fx.sparks(h, w, (cx, cy), 18, 1.0, (6, 30), (0, -1), blue, seed=seed, i=1.2, cone=2.0)
            L += fx.motes(h, w, 6, 18, (cx - 160, cy - 160, cx + 160, cy + 100), blue, 0.9, t=0.7)
        else:
            L += fx.motes(h, w, 7, 12, (cx - 120, cy - 130, cx + 120, cy + 90), blue, 0.7, t=0.2)
    elif name == "wand":
        amb = (1.0, 0.55, 0.14)
        L += fx.glow_disc(h, w, cx, cy, 70 * p["glow"] / 2.5, amb, 0.55 * p["glow"] / 2.5)
        t = k / 4 if f == "idle" else k / 5
        L += fx.flame(h, w, cx, cy - 4, 30, 100, t=t, seed=3, intensity=1.5, speed=1.0)
        if f in ("idle", "charge"):
            L += fx.sparks(h, w, (cx, cy - 25), 8 if f == "idle" else 20, 0.6, (5, 22), (0, -1), (1.0, 0.8, 0.4), seed=seed, i=1.4, cone=0.9)
        if f == "charge":
            L += fx.starburst(h, w, cx, cy, 70, 6, amb, 1.2, seed=seed)
        elif f == "fire1":
            L += fx.starburst(h, w, cx, cy - 10, 210, 8, (1.0, 0.8, 0.35), 2.3, seed=seed) + fx.ring(h, w, cx, cy, 80, 12, (1.0, 0.8, 0.4), 1.5)
            L += fx.flame(h, w, cx, cy + 10, 50, 150, t=0.3, seed=5, intensity=1.8)
            L += fx.sparks(h, w, (cx, cy), 38, 1.0, (10, 50), (0, -1), (1.0, 0.85, 0.45), seed=seed, i=2.0, cone=0.8)
        elif f == "fire2":
            L += fx.flame(h, w, cx, cy - 10, 38, 190, t=0.6, seed=6, intensity=1.5, lean=0.0)
            L += fx.ring(h, w, cx, cy, 130, 16, amb, 1.0)
            L += fx.glow_disc(h, w, cx, cy - 165, 60, (1.0, 0.8, 0.4), 1.0) + fx.starburst(h, w, cx, cy - 165, 50, 6, (1.0, 0.9, 0.5), 1.4, seed=seed)
            L += fx.sparks(h, w, (cx, cy), 30, 1.2, (8, 40), (0, -1), (1.0, 0.8, 0.4), seed=seed, i=1.6, cone=0.7)
        elif f == "recover":
            L += fx.sparks(h, w, (cx, cy), 14, 0.8, (6, 26), (0, -1), amb, seed=seed, i=1.2, cone=1.0)
    else:  # crossbow: emitter is the muzzle on the rail
        green = (0.3, 1.0, 0.45)
        L += fx.glow_disc(h, w, cx, cy, 55 * p["glow"] / 2.5, green, 0.4)
        if f == "idle":
            L += fx.motes(h, w, 3 + k, 14, (cx - 260, cy - 30, cx + 260, cy + 70), green, 0.8, t=k / 3)
        elif f == "release":
            L += fx.starburst(h, w, cx, cy - 6, 150, 8, green, 2.2, seed=seed) + fx.ring(h, w, cx, cy, 55, 9, (0.7, 1.0, 0.75), 1.6)
            L += fx.lightning(h, w, (cx - 230, cy + 60), (cx + 230, cy + 60), seed=seed, color=green, i=1.4, width=2.0, branches=2)
            L += fx.sparks(h, w, (cx, cy), 34, 0.9, (8, 46), (0, -1), (0.6, 1.0, 0.6), seed=seed, i=1.8, cone=1.2)
            for s in (-1, 1): L += fx.glow_disc(h, w, cx + s * 230, cy + 70, 40, green, 1.0)
        elif f == "flex":
            L += fx.glow_disc(h, w, cx, cy - 6, 90, green, 0.9)
            L += fx.sparks(h, w, (cx, cy), 22, 1.0, (6, 34), (0, -1), green, seed=seed, i=1.4, cone=1.4)
        elif f == "settle":
            L += fx.sparks(h, w, (cx, cy), 10, 0.8, (5, 20), (0, -1), green, seed=seed, i=1.0, cone=1.2)
        elif f.startswith("reload"):
            L += fx.glow_disc(h, w, cx, cy + 40, 50, green, 0.6) + fx.ring(h, w, cx, cy + 20, 30 + k * 10, 6, green, 0.8)
        elif f == "cock":
            L += fx.starburst(h, w, cx, cy + 20, 70, 6, green, 1.2, seed=seed)
    return L


def render_frame(args):
    name, i, p = args
    ms, fxpos, M = build_frame(name, p)
    lc = {"staff": (0.3, 0.6, 1.0), "wand": (1.0, 0.55, 0.2), "crossbow": (0.3, 1.0, 0.45)}[name]
    ls = lights(fxpos, lc, 0.5 * p["glow"] / 2.5)
    pm, g = render(ms, CAM, ls, W, H, ss=SS, env=ENV, exposure=1.0, ssao=0.8, ao_radius=0.12)
    cp = project(fxpos)
    if name == "crossbow":
        mz = tf(M, (0.0, 0.054, fxpos_muzzle(p)))
        cp = project(mz)
    L = bloom_layer(g, 1.0, 1.0) + fx_layer(name, p, cp, H, W)
    out = add_light(pm, L)
    xs = np.arange(W, dtype=np.float32); ef = np.clip(np.minimum(xs, W - 1 - xs) / 56.0, 0, 1); ef = ef * ef * (3 - 2 * ef)
    out = out * ef[None, :, None]
    return i, np.asarray(to_image(out)), len(ms), sum(m.tri_count for m in ms)


def fxpos_muzzle(p):
    return -0.70


def make_sprites(names=("staff", "wand", "crossbow")):
    os.makedirs(OUT, exist_ok=True)
    meta_all = {}
    with Pool(4) as pool:
        for name in names:
            t0 = time.time(); P = poses(name)
            res = list(pool.imap(render_frame, [(name, i, p) for i, (a, t, p) in enumerate(P)]))
            res.sort(key=lambda r: r[0])
            cols = 4; rows = (len(res) + cols - 1) // cols
            sheet = np.zeros((rows * H, cols * W, 4), np.uint8)
            for i, arr, nm, tris in res:
                r, c = divmod(i, cols); sheet[r * H:(r + 1) * H, c * W:(c + 1) * W] = arr
            Image.fromarray(sheet, "RGBA").save(os.path.join(OUT, f"weapon_{name}.png"), optimize=True)
            anims = {}
            for i, (a, t, p) in enumerate(P):
                anims.setdefault(a, {"frames": [], "tics": []}); anims[a]["frames"].append(i); anims[a]["tics"].append(t)
            meta_all[name] = dict(file=f"weapon_{name}.png", frame_w=W, frame_h=H, cols=cols, rows=rows, anims=anims,
                                  triangles=res[0][3], anchor=[W // 2, H], screen_cx=SCREEN_CX)
            print(f"[{name}] {len(res)} frames, {res[0][3]} tris/frame, {time.time() - t0:.1f}s")
    with open(os.path.join(OUT, "weapons.json"), "w") as f:
        json.dump(meta_all, f, indent=1)


# ---------------------------------------------------------------- VFX sheets
def make_fx_sheets():
    """Projectile & impact sprite sheets (192x192) for the three weapons."""
    os.makedirs(FXOUT, exist_ok=True)
    S = 192; meta = {}
    def sheet(name, frames, tics):
        cols = 4; rows = (len(frames) + cols - 1) // cols
        sh = np.zeros((rows * S, cols * S, 4), np.uint8)
        for i, L in enumerate(frames):
            out = add_light(np.zeros((S, S, 4), np.float32), L)
            r, c = divmod(i, cols); sh[r * S:(r + 1) * S, c * S:(c + 1) * S] = np.asarray(to_image(out))
        Image.fromarray(sh, "RGBA").save(os.path.join(FXOUT, f"fx_{name}.png"), optimize=True)
        meta[name] = dict(file=f"fx_{name}.png", size=S, cols=cols, frames=len(frames), tics=tics)
    c = S / 2
    blue, amber, green = (0.35, 0.65, 1.0), (1.0, 0.6, 0.18), (0.3, 1.0, 0.45)
    # staff impact: arcane shock burst
    fr = []
    for k in range(6):
        t = k / 5; r = 30 + 62 * t; a = 1.0 - 0.8 * t
        L = fx.starburst(S, S, c, c, r * 1.3, 10, blue, 2.2 * a, rot=k * 0.2, seed=k) + fx.ring(S, S, c, c, r, 5 + 5 * t, (0.7, 0.9, 1), 1.8 * a)
        L += fx.glow_disc(S, S, c, c, 40 * (1.2 - t), blue, 1.3 * a) + fx.sparks(S, S, (c, c), 14, 0.9, (4, 18), (0, -1), blue, seed=k, i=1.6 * a, cone=2.0)
        fr.append(L)
    sheet("staff_impact", fr, [2, 2, 2, 3, 3, 3])
    # wand bolt (looping) & impact
    fr = [fx.flame(S, S, c, c + 34, 20, 90, t=k / 4, seed=7, intensity=2.0, lean=0.0) + fx.starburst(S, S, c, c + 6, 34, 6, (1, 0.85, 0.45), 1.8, rot=k * 0.5, seed=k)
          + fx.glow_disc(S, S, c, c + 6, 36, amber, 1.3) for k in range(4)]
    sheet("wand_bolt", fr, [2, 2, 2, 2])
    fr = []
    for k in range(6):
        t = k / 5; a = 1 - 0.75 * t
        L = fx.flame(S, S, c, c + 40, 26 + 34 * t, 40 + 70 * t, t=t, seed=9, intensity=2.2 * a) + fx.starburst(S, S, c, c, 30 + 60 * t, 8, amber, 2.0 * a, rot=k, seed=k)
        L += fx.ring(S, S, c, c, 18 + 62 * t, 6, (1, 0.8, 0.4), 1.4 * a) + fx.sparks(S, S, (c, c), 16, 0.9, (4, 18), (0, -1), (1, 0.8, 0.4), seed=k, i=1.6 * a, cone=2.0)
        fr.append(L)
    sheet("wand_impact", fr, [2, 2, 2, 3, 3, 3])
    # crossbow bolt flight (ether streak facing viewer) & impact
    fr = [fx.glow_disc(S, S, c, c, 38, green, 1.6) + fx.starburst(S, S, c, c, 46, 4, (0.7, 1, 0.8), 1.6, rot=k * 0.4, seed=k)
          + fx.ring(S, S, c, c, 22 + 4 * k, 3, green, 1.1) for k in range(3)]
    sheet("bolt_flight", fr, [2, 2, 2])
    fr = []
    for k in range(6):
        t = k / 5; a = 1 - 0.8 * t
        L = fx.starburst(S, S, c, c, 28 + 66 * t, 12, green, 2.0 * a, rot=k * 0.3, seed=k) + fx.glow_disc(S, S, c, c, 46, green, 1.4 * a)
        L += fx.ring(S, S, c, c, 14 + 70 * t, 5, (0.8, 1, 0.85), 1.3 * a) + fx.lightning(S, S, (c, c), (c + 80 * math.cos(k), c + 80 * math.sin(k)), seed=k, color=green, i=1.5 * a, width=1.8)
        L += fx.sparks(S, S, (c, c), 18, 0.9, (4, 16), (0, -1), green, seed=k, i=1.6 * a, cone=2.0)
        fr.append(L)
    sheet("bolt_impact", fr, [2, 2, 2, 3, 3, 3])
    with open(os.path.join(FXOUT, "fx.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("fx sheets done")


# ------------------------------------------------------- dev resources / previews
def export_and_beauty():
    os.makedirs(OBJ, exist_ok=True); os.makedirs(PREV, exist_ok=True)
    tiles = []
    for name in ("staff", "wand", "crossbow"):
        p = poses(name)[0][2]
        ms, fxpos, M = build_frame(name, p)
        local = CFG[name]["model"](p)[0]
        export_obj(local, os.path.join(OBJ, f"weapon_{name}.obj.gz"), f"weapon_{name}")
        # standalone 3/4 turntable beauty of the weapon model (no arm)
        if name == "crossbow":
            M2 = xf(mat_ry(-0.75), mat_rx(0.38)); eye, tgt, fov = (0, 0.22, 2.15), (0.02, 0.0, -0.1), 36
        else:
            M2 = xf(mat_ry(-0.7), mat_t(0, -0.30 if name == "staff" else -0.2, 0)); eye, tgt, fov = (0, 0.18, 1.9 if name == "staff" else 1.25), (0, 0.18, 0), 36
        bm = place(local, M2)
        cam = dict(eye=eye, target=tgt, fov=fov)
        pm, g = render(bm, cam, lights(None), 640, 800, ss=2, env=ENV, ssao=0.8, ao_radius=0.12)
        out = add_light(pm, bloom_layer(g, 1.0, 1.2))
        tiles.append((name, to_image(out), sum(m.tri_count for m in bm)))
    sheet = Image.new("RGB", (1920, 860), (24, 22, 32)); d = ImageDraw.Draw(sheet)
    for i, (n, im, tri) in enumerate(tiles):
        bg = Image.new("RGBA", im.size, (36, 33, 46, 255)); bg.alpha_composite(im)
        sheet.paste(bg.convert("RGB"), (i * 640, 60))
        d.text((i * 640 + 16, 20), f"weapon_{n}.obj  |  {tri:,} tris  |  PBR: albedo / rough / metal / normal / emissive", fill=(244, 214, 142))
    d.text((16, 836), "FORSAKEN KINGDOM | MBSE CG FOUNDRY - 3D base models of the first-person weapons (dev resource, not shipped)", fill=(190, 196, 215))
    sheet.save(os.path.join(PREV, "14_model_weapons_3d_base.png"), optimize=True)
    print("beauty + obj done")


def sheet_preview():
    """Contact sheet of the baked weapon sprites (dev preview of the shipped assets)."""
    meta = json.load(open(os.path.join(OUT, "weapons.json")))
    th = 288; tw = 384
    rows = []
    for name, m in meta.items():
        im = Image.open(os.path.join(OUT, m["file"]))
        frames = []
        n = sum(len(a["frames"]) for a in m["anims"].values())
        for i in range(n):
            r, c = divmod(i, m["cols"])
            fr = im.crop((c * W, r * H, (c + 1) * W, (r + 1) * H)).resize((tw, th), Image.LANCZOS)
            frames.append(fr)
        rows.append((name, frames))
    mx = max(len(f) for _, f in rows)
    cols = 5
    total_rows = sum((len(f) + cols - 1) // cols for _, f in rows)
    sh = Image.new("RGB", (cols * tw, total_rows * th), (30, 28, 40)); y = 0; d = ImageDraw.Draw(sh)
    for name, frames in rows:
        for i, fr in enumerate(frames):
            bg = Image.new("RGBA", fr.size, (52, 48, 66, 255)); bg.alpha_composite(fr)
            x = (i % cols) * tw; yy = y + (i // cols) * th
            sh.paste(bg.convert("RGB"), (x, yy)); d.text((x + 8, yy + 6), f"{name} #{i}", fill=(244, 214, 142))
        y += ((len(frames) + cols - 1) // cols) * th
    sh.save(os.path.join(PREV, "15_weapon_sprite_frames.png"), optimize=True)


if __name__ == "__main__":
    args = sys.argv[1:] or ["sprites", "fx", "beauty"]
    if "sprites" in args: make_sprites()
    if "fx" in args: make_fx_sheets()
    if "beauty" in args: export_and_beauty()
    if "sheet" in args or "sprites" in args: sheet_preview()
