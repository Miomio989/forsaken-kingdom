"""
MBSE CG Foundry - static level-prop sprites (Build-Engine workflow: 3D PBR base model -> baked 2D sprite).

Props (built from scratch after the Heretic-style prop sheet reference, restyled to the MBSE dark-gothic palette):
  brazier_gargoyle (8f flame) | chandelier_iron (4f) | torch_serpent (4f) | torch_wall (4f) | censer_hanging (4f)
  column_twisted | barrel_banded | stalagmite_cluster | stalactite_cluster
Outputs: assets/sprites/props/prop_<name>.png (horizontal frame strips) + props.json, dev OBJ models, previews.

    python tools/model_props.py [sprites] [beauty]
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
OUT = os.path.join(ROOT, "assets", "sprites", "props")
OBJ = os.path.join(ROOT, "dev_assets", "models")
PREV = os.path.join(ROOT, "visual-preview")
PPM = 170.0           # sprite texel density (pixels per metre)
D = 14.0              # sprite camera distance (narrow-fov, near-orthographic)
_M = {}


def mats():
    if _M:
        return _M
    stone = ml.rock("castle_stone", seed=41, base=(0.19, 0.17, 0.155), moss=(0.07, 0.15, 0.05))
    barrel = ml.oak("barrel_oak", seed=51, dark=(0.14, 0.07, 0.035), light=(0.40, 0.22, 0.10))
    g = ((np.arange(ml.TS) / ml.TS * 14) % 1.0 < 0.035)[None, :]
    barrel = Material("barrel_staves", np.where(g[..., None], barrel.albedo * 0.35, barrel.albedo), rough=0.7, height=barrel.height - g * 0.9,
                      nstr=1.6, uv=(1, 1), rim=0.1)
    obs = ml.rock("obsidian_stone", seed=43, base=(0.055, 0.05, 0.065), moss=(0.04, 0.05, 0.045)); obs.rough = 0.5; obs.spec = 0.7
    _M.update(
        stone=stone, barrel=barrel, obs=obs,
        iron=ml.metal("wrought_iron", (0.24, 0.24, 0.27), rough=0.5, seed=8, dent=0.9),
        bronze=ml.metal("aged_bronze", (0.80, 0.52, 0.27), rough=0.36, seed=4, dent=0.6, patina=(0.10, 0.32, 0.24)),
        gold=ml.metal("gilded_bronze", (1.0, 0.72, 0.28), rough=0.27, seed=2, dent=0.35, patina=(0.35, 0.2, 0.05)),
        scales=ml.metal("serpent_scales", (0.42, 0.56, 0.26), rough=0.34, seed=17, dent=1.6, patina=(0.08, 0.2, 0.1)),
        censer=ml.metal("censer_bronze", (0.72, 0.46, 0.24), rough=0.34, seed=19, dent=0.5, runes=7, rune_col=(1.0, 0.5, 0.12), rune_i=2.2),
        oak=ml.oak("torch_oak", seed=23, dark=(0.10, 0.05, 0.025), light=(0.32, 0.18, 0.08)),
        cloth=ml.cloth("torch_wrap", (0.30, 0.22, 0.14)), wax=ml.wax(),
        bone=ml.metal("bone", (0.78, 0.72, 0.60), rough=0.6, seed=29, dent=0.4, metalness=0.0),
        dark=Material("socket", (0.01, 0.01, 0.012), rough=0.9),
        eye=ml.flame_core("demon_eye", (1.0, 0.18, 0.08), 3.0),
        ember=ml.flame_core("embers", (1.0, 0.42, 0.08), 2.4),
        rock=ml.rock("cave_rock", seed=47, base=(0.15, 0.125, 0.10), moss=(0.06, 0.14, 0.05)),
        wetrock=ml.rock("wet_cave_rock", seed=49, base=(0.12, 0.115, 0.125), moss=(0.05, 0.12, 0.07)),
    )
    _M["wetrock"].rough = 0.58; _M["wetrock"].spec = 0.9
    return _M


def ring_path(R, n=56, y=0.0):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    p = np.stack([R * np.cos(a), np.full(n, y), R * np.sin(a)], 1)
    return np.vstack([p, p[:1]])


def chain(p0, p1, mat, links=12, r=0.017):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); n = links * 5
    path = p0[None, :] + (p1 - p0)[None, :] * np.linspace(0, 1, n)[:, None]
    t = np.linspace(0, 1, n)
    rx = r * (0.62 + 0.38 * np.abs(np.sin(math.pi * links * t))); ry = r * (0.62 + 0.38 * np.abs(np.cos(math.pi * links * t)))
    return sweep(path, rx, ry, mat, segs=10, up=(0, 0, 1))


def skull(m, M):
    ms = superq((0.085, 0.095, 0.09), m["bone"], e=(0.75, 0.75), nu=24, nv=16) + place(superq((0.058, 0.04, 0.06), m["bone"], e=(0.6, 0.6), nu=16, nv=10), mat_t(0, -0.092, 0.03))
    for s in (-1, 1):
        ms += place(superq((0.026, 0.028, 0.02), m["dark"], e=(1, 1), nu=12, nv=8), mat_t(s * 0.036, 0.0, 0.074))
    ms += place(superq((0.011, 0.02, 0.012), m["dark"], e=(1, 1), nu=10, nv=6), mat_t(0, -0.035, 0.088))
    return place(ms, M)


def gargoyle_head(m, M):
    ms = superq((0.13, 0.12, 0.14), m["stone"], e=(0.6, 0.6), nu=28, nv=18, uv=(2, 2))
    ms += place(superq((0.075, 0.055, 0.10), m["stone"], e=(0.5, 0.5), nu=20, nv=12), mat_t(0, -0.04, 0.14))
    ms += place(superq((0.10, 0.025, 0.05), m["stone"], e=(0.4, 0.4), nu=16, nv=8), mat_t(0, 0.07, 0.12))
    for s in (-1, 1):
        ms += place(superq((0.022, 0.022, 0.022), m["eye"], e=(1, 1), nu=12, nv=8), mat_t(s * 0.055, 0.035, 0.125))
        hp = catmull([(s * 0.09, 0.08, -0.01), (s * 0.17, 0.15, -0.04), (s * 0.20, 0.27, -0.07)], 14)
        r = np.linspace(0.030, 0.007, 14)
        ms += sweep(hp, r, r, m["bronze"], segs=10)
        ms += place(superq((0.02, 0.05, 0.03), m["stone"], e=(0.5, 0.5), nu=12, nv=8), xf(mat_t(s * 0.13, 0.02, 0.03), mat_rz(-s * 0.4)))
    return place(ms, M)


# ------------------------------------------------------------------ builders
def b_brazier(k, n):
    m = mats(); ms = []
    prof = catmull([(0.46, 0.0), (0.46, 0.08), (0.40, 0.13), (0.30, 0.20), (0.24, 0.5), (0.27, 0.85), (0.36, 0.92), (0.30, 1.0)], 40)
    ms += lathe([tuple(a) for a in prof], m["stone"], 8, uv=(2, 2))  # octagonal Q3-style plinth
    for y0 in (0.30, 0.90):
        ms += lathe([(0.265, y0), (0.30, y0 + 0.012), (0.31, y0 + 0.03), (0.30, y0 + 0.048), (0.265, y0 + 0.06)], m["gold"], 32)
    for j in range(3):
        a = j * 2 * math.pi / 3 + 0.5
        ms += gargoyle_head(m, xf(mat_ry(a + math.pi / 2), mat_t(0, 0, 0), mat_t(0.0, 0.56, 0.0), mat_ry(0), mat_t(0, 0, 0.0)) @ np.eye(4) if False else
                            xf(mat_t(0.27 * math.sin(a), 0.60, 0.27 * math.cos(a)), mat_ry(a), mat_rx(0.15), mat_s(0.9)))
    bowl = catmull([(0.16, 1.0), (0.30, 1.10), (0.46, 1.28), (0.55, 1.40), (0.52, 1.43)], 24)
    ms += lathe([tuple(a) for a in bowl] + [None] + [(0.52, 1.43), (0.47, 1.42), (0.40, 1.34), (0.28, 1.22), (0.0, 1.16)], m["bronze"], 40, uv=(2, 1))
    for j in range(14):
        a = j / 14 * 2 * math.pi
        ms += place(superq((0.022, 0.022, 0.022), m["gold"], e=(1, 1), nu=10, nv=6), mat_t(0.545 * math.sin(a), 1.425, 0.545 * math.cos(a)))
    ms += place(superq((0.42, 0.075, 0.42), m["ember"], e=(0.9, 1.0), nu=36, nv=10), mat_t(0, 1.35, 0))
    for j in range(5):
        a = j * 1.3
        ms += place(superq((0.07, 0.05, 0.06), m["ember"], e=(0.7, 0.7), nu=12, nv=8), xf(mat_t(0.22 * math.sin(a), 1.4, 0.22 * math.cos(a)), mat_ry(a)))
    return ms


def b_chandelier(k, n):
    m = mats(); ms = []; sway = 0.012 * math.sin(k / n * 2 * math.pi)
    body = []
    body += sweep(ring_path(0.78), 0.036, 0.036, m["iron"], segs=14, caps=False)
    body += sweep(ring_path(0.46, y=-0.10), 0.026, 0.026, m["iron"], segs=12, caps=False)
    body += sweep(ring_path(0.78, y=0.065), 0.012, 0.012, m["gold"], segs=8, caps=False)
    for j in range(6):
        a = j * math.pi / 3
        sp = catmull([(0, -0.2, 0), (0.25 * math.cos(a), -0.14, 0.25 * math.sin(a)), (0.78 * math.cos(a), 0.0, 0.78 * math.sin(a))], 14)
        body += sweep(sp, 0.016, 0.016, m["iron"], segs=8)
    for j in range(8):
        a = j * math.pi / 4 + 0.2; x, z = 0.78 * math.cos(a), 0.78 * math.sin(a)
        body += lathe([(0.0, 0.03), (0.06, 0.04), (0.075, 0.075), (0.045, 0.085), (0.04, 0.10)], m["bronze"], 20)[0:1] and place(
            lathe([(0.0, 0.03), (0.06, 0.04), (0.075, 0.075), (0.045, 0.085), (0.04, 0.10)], m["bronze"], 20), mat_t(x, 0.0, z))
        body += place(lathe([(0.0, 0.10), (0.032, 0.10), (0.033, 0.28), (0.028, 0.295), (0.0, 0.30)], m["wax"], 16), mat_t(x, 0.0, z))
        body += place(superq((0.012, 0.02, 0.012), m["bronze"], e=(1, 1), nu=8, nv=6), mat_t(x, 0.295, z))
        # hanging spikes
        sp = np.array([[x, -0.02, z], [x * 1.05, -0.2, z * 1.05]])
        body += sweep(np.vstack([sp[0], (sp[0] + sp[1]) / 2, sp[1]]), np.array([0.026, 0.016, 0.002]), np.array([0.026, 0.016, 0.002]), m["iron"], segs=8)
    body += place(superq((0.07, 0.10, 0.07), m["gold"], e=(0.9, 0.9), nu=20, nv=14), mat_t(0, -0.28, 0))
    for j in range(4):
        a = j * math.pi / 2 + 0.78
        top = np.array([0.0, 1.55, 0.0]); rim = np.array([0.78 * math.cos(a), 0.0, 0.78 * math.sin(a)])
        body += chain(rim, top, m["iron"], links=14)
    body += place(superq((0.07, 0.05, 0.07), m["gold"], e=(0.8, 0.8), nu=16, nv=10), mat_t(0, 1.58, 0))
    body += sweep(np.array([[0, 1.62, 0], [0, 1.68, 0]]), 0.045, 0.045, m["iron"], segs=12)
    return place(body, xf(mat_t(0, 1.58, 0), mat_rz(sway), mat_rx(sway * 0.6), mat_t(0, -1.58, 0)))


def b_torch_serpent(k, n):
    m = mats(); ms = []
    ms += lathe([(0.0, 0.0), (0.30, 0.0), (0.30, 0.10), (0.24, 0.16), (0.14, 0.24), (0.12, 0.30)], m["stone"], 8, uv=(2, 1))
    t = np.linspace(0, 1, 90); ang = 2 * math.pi * 1.55 * t + 0.4
    r = 0.15 * (1 - 0.35 * t)
    path = np.stack([r * np.cos(ang), 0.28 + 1.55 * t, r * np.sin(ang)], 1)
    rad = 0.075 * (1 - 0.45 * t) + 0.02
    ms += sweep(path, rad, rad * 0.9, m["scales"], segs=16, uv=(6, 12))
    head = path[-1]
    ms += place(superq((0.075, 0.06, 0.12), m["scales"], e=(0.7, 0.7), nu=20, nv=14), xf(mat_t(*head), mat_rx(-0.3), mat_t(0, 0.02, 0.05)))
    for s in (-1, 1):
        ms += place(superq((0.014, 0.014, 0.014), m["eye"], e=(1, 1), nu=10, nv=6), mat_t(head[0] + s * 0.05, head[1] + 0.07, head[2] + 0.06))
    # torch bowl held above the serpent
    top = np.array([head[0], head[1] + 0.12, head[2]])
    ms += place(lathe([(0.0, 0.0), (0.04, 0.0), (0.08, 0.05), (0.16, 0.14), (0.17, 0.17), (0.14, 0.16), (0.07, 0.07), (0.0, 0.06)], m["bronze"], 28), mat_t(*top))
    ms += place(superq((0.11, 0.03, 0.11), m["ember"], e=(0.9, 1), nu=20, nv=8), mat_t(top[0], top[1] + 0.14, top[2]))
    return ms


def b_torch_wall(k, n):
    m = mats(); ms = []
    ms += place(superq((0.14, 0.24, 0.025), m["iron"], e=(0.3, 0.3), nu=24, nv=14), mat_t(0, 0.0, 0.0))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms += place(superq((0.014, 0.014, 0.012), m["gold"], e=(1, 1), nu=10, nv=6), mat_t(sx * 0.10, sy * 0.19, 0.03))
    arm = catmull([(0, -0.08, 0.02), (0, -0.02, 0.17), (0, 0.10, 0.28), (0, 0.18, 0.30)], 20)
    r = np.linspace(0.028, 0.018, 20)
    ms += sweep(arm, r, r, m["iron"], segs=10)
    ms += place(lathe([(0.0, 0.0), (0.03, 0.0), (0.06, 0.04), (0.10, 0.12), (0.105, 0.15), (0.085, 0.145), (0.05, 0.05), (0.0, 0.04)], m["bronze"], 24), mat_t(0, 0.17, 0.30))
    ms += place(lathe([(0.0, 0.0), (0.026, 0.0), (0.028, 0.34), (0.0, 0.34)], m["oak"], 14, uv=(1, 2)), xf(mat_t(0, 0.20, 0.30), mat_rx(0.0)))
    ms += place(lathe([(0.026, 0.28), (0.052, 0.30), (0.058, 0.34), (0.046, 0.40), (0.0, 0.41)], m["cloth"], 18), mat_t(0, 0.20, 0.30))
    ms += place(superq((0.05, 0.03, 0.05), m["ember"], e=(1, 1), nu=12, nv=8), mat_t(0, 0.60, 0.30))
    return ms


def b_censer(k, n):
    m = mats(); ms = []; sway = 0.02 * math.sin(k / n * 2 * math.pi)
    body = lathe([(0.0, -0.46), (0.06, -0.455), (0.12, -0.40), (0.20, -0.28), (0.23, -0.17), (0.22, -0.12), (0.26, -0.10), (0.27, -0.08), None,
                  (0.25, -0.06), (0.24, 0.0), (0.20, 0.10), (0.13, 0.18), (0.06, 0.22), (0.0, 0.23)], m["censer"], 28, uv=(1, 1))
    body += lathe([(0.27, -0.08), (0.25, -0.06)], m["gold"], 28)
    body += sweep(ring_path(0.265, 40, -0.075), 0.012, 0.012, m["gold"], segs=8, caps=False)
    body += place(superq((0.035, 0.07, 0.035), m["gold"], e=(0.8, 0.8), nu=14, nv=10), mat_t(0, 0.27, 0))
    for j in range(3):
        a = j * 2 * math.pi / 3 + 0.5
        body += chain((0.24 * math.cos(a), 0.0, 0.24 * math.sin(a)), (0, 0.80, 0), m["bronze"], links=10, r=0.014)
    body += sweep(ring_path(0.06, 20, 0.84), 0.012, 0.012, m["gold"], segs=8, caps=False)
    body += place(superq((0.05, 0.05, 0.05), m["gold"], e=(1, 1), nu=12, nv=8), mat_t(0, 0.80, 0))
    body += sweep(np.array([[0, 0.84, 0], [0, 0.90, 0]]), 0.035, 0.035, m["iron"], segs=10)
    return place(body, xf(mat_t(0, 0.84, 0), mat_rz(sway), mat_t(0, -0.84, 0)))


def b_column(k, n):
    m = mats(); ms = []
    ms += lathe([(0.0, 0.0), (0.56, 0.0), (0.58, 0.10), (0.50, 0.18), (0.42, 0.30), (0.34, 0.36)], m["obs"], 8, uv=(2, 1))
    ms += lathe([(0.34, 0.36), (0.28, 0.40), (0.26, 0.55)], m["obs"], 24)
    for j in range(4):
        a = j * math.pi / 2 + math.pi / 4
        ms += skull(m, xf(mat_t(0.40 * math.sin(a), 0.22, 0.40 * math.cos(a)), mat_ry(a), mat_rx(-0.12)))
    ms += lathe([(0.25, 0.54), (0.30, 0.56), (0.31, 0.60), (0.30, 0.64), (0.25, 0.66)], m["gold"], 28)
    ms += lathe([(0.0, 0.60), (0.20, 0.60), (0.20, 3.02), (0.0, 3.02)], m["obs"], 24)
    for s in range(3):
        t = np.linspace(0, 1, 120); ang = 2 * math.pi * 2.3 * t + s * 2 * math.pi / 3
        path = np.stack([0.155 * np.cos(ang), 0.62 + 2.40 * t, 0.155 * np.sin(ang)], 1)
        rr = 0.105 * (1 - 0.0 * t)
        ms += sweep(path, rr, rr, m["obs"], segs=16, uv=(3, 12))
        ms += sweep(path, rr * 0.30, rr * 0.30, m["gold"], segs=8) if False else []
    for y0 in (0.60, 3.0):
        ms += lathe([(0.20, y0), (0.30, y0 + 0.02), (0.32, y0 + 0.06), (0.30, y0 + 0.10), (0.20, y0 + 0.12)], m["gold"], 28)
    ms += lathe([(0.26, 3.12), (0.34, 3.18), (0.44, 3.30), (0.50, 3.40), None, (0.50, 3.40), (0.0, 3.40)], m["obs"], 8, uv=(2, 1))
    ms += lathe([(0.52, 3.38), (0.54, 3.42), (0.52, 3.46), (0.50, 3.44)], m["gold"], 8)
    return ms


def b_barrel(k, n):
    m = mats(); ms = []
    prof = catmull([(0.0, 0.0), (0.34, 0.0), (0.42, 0.20), (0.46, 0.50), (0.42, 0.80), (0.34, 1.0)], 30)
    ms += lathe([tuple(a) for a in prof] + [None, (0.34, 1.0), (0.0, 1.0)], m["barrel"], 32, uv=(1, 1))
    for y0, rr in ((0.12, 0.395), (0.38, 0.452), (0.62, 0.452), (0.88, 0.385)):
        ms += lathe([(rr - 0.004, y0), (rr + 0.016, y0 + 0.006), (rr + 0.018, y0 + 0.05), (rr + 0.016, y0 + 0.094), (rr - 0.004, y0 + 0.10)], m["iron"], 40)
    ms += lathe([(0.0, 1.0), (0.32, 1.0), (0.335, 1.012), (0.32, 1.024), (0.0, 1.024)], m["iron"], 32)
    for j in range(16):
        a = j / 16 * 2 * math.pi
        ms += place(superq((0.012, 0.012, 0.01), m["gold"], e=(1, 1), nu=8, nv=6), xf(mat_t(0.466 * math.sin(a), 0.43, 0.466 * math.cos(a)), mat_ry(a)))
    return ms


def _rock_cluster(mat, seed, specs, hang=False):
    """specs: (cx, cz, base_r, height). Noise-displaced stalagmite/stalactite cones."""
    ms = []
    for i, (cx, cz, br, hh) in enumerate(specs):
        R, C = 36, 40
        nzv = noise2d(R, C, seed + i, 3, (3, 5))
        t = np.linspace(0, 1, R)[:, None]
        prof = br * (1 - t) ** 1.55 * (1 + 0.55 * np.exp(-t * 7)) + 0.012
        a = np.linspace(0, 2 * math.pi, C, endpoint=False)[None, :]
        rr = prof * (0.78 + 0.5 * nzv)
        yy = hh * t * (1 + 0.05 * nzv) * np.ones((1, C))
        yy = -yy if hang else yy
        P = np.stack([cx + rr * np.cos(a + t * 0.8), yy, cz + rr * np.sin(a + t * 0.8)], -1)
        ms += [grid_mesh(P, mat, wrap_u=True, uv=(3, 3))]
    return ms


def b_stalagmite(k, n):
    m = mats()
    return _rock_cluster(m["rock"], 70, [(0, 0, 0.42, 2.5), (-0.55, 0.18, 0.28, 1.4), (0.5, -0.1, 0.24, 1.0), (0.18, 0.5, 0.17, 0.62)])


def b_stalactite(k, n):
    m = mats()
    ms = _rock_cluster(m["wetrock"], 80, [(0, 0, 0.40, 2.6), (-0.5, 0.1, 0.27, 1.5), (0.5, -0.12, 0.22, 1.1), (0.15, 0.45, 0.15, 0.6)], hang=True)
    return ms


# name: (builder, frames, w_m, y0, y1, elev_deg, kind, solid_r, light(rgb, radius, intensity) or None, flames)
def flames_for(name, k, n, P):
    """HDR flame VFX in sprite space; P(world)->(x,y) pixels."""
    h = {"brazier_gargoyle": 0, "chandelier_iron": 1}.get(name, 2)
    out = []
    if name == "brazier_gargoyle":
        x, y = P((0, 1.40, 0)); s = PPM
        out += [("f", x, y + 6, 0.36 * s, 0.95 * s, k / n, 3, 1.7, "fire", 0.0), ("f", x - 0.12 * s, y + 4, 0.2 * s, 0.6 * s, (k / n + 0.35) % 1, 4, 1.3, "fire", -0.2),
                ("f", x + 0.14 * s, y + 3, 0.18 * s, 0.5 * s, (k / n + 0.7) % 1, 5, 1.2, "fire", 0.2), ("s", x, y - 20, 0.5 * s)]
    elif name == "chandelier_iron":
        for j in range(8):
            a = j * math.pi / 4 + 0.2
            sway = 0.012 * math.sin(k / n * 2 * math.pi)
            x, y = P((0.78 * math.cos(a), 0.30, 0.78 * math.sin(a)))
            out.append(("f", x, y + 2, 0.045 * PPM, 0.20 * PPM, (k / n + j * 0.17) % 1, 10 + j, 1.5, "fire", 0.0))
    elif name == "torch_serpent":
        # head position derived from path end (matches builder)
        t = 1.0; ang = 2 * math.pi * 1.55 * t + 0.4; r = 0.15 * 0.65
        hx, hy, hz = r * math.cos(ang), 0.28 + 1.55, r * math.sin(ang)
        x, y = P((hx, hy + 0.12 + 0.14, hz))
        out += [("f", x, y + 4, 0.20 * PPM, 0.58 * PPM, k / n, 20, 1.6, "fire", 0.0), ("s", x, y - 10, 0.3 * PPM)]
    elif name == "torch_wall":
        x, y = P((0, 0.60, 0.30))
        out += [("f", x, y + 4, 0.12 * PPM, 0.40 * PPM, k / n, 30, 1.7, "fire", 0.1), ("s", x, y - 8, 0.2 * PPM)]
    elif name == "censer_hanging":
        x, y = P((0, -0.12, 0.0))
        out += [("g", x, y, 0.35 * PPM), ("f", x, y - 0.18 * PPM, 0.05 * PPM, 0.10 * PPM, k / n, 40, 0.8, "amber", 0.0)]
    return out


PROPS = {
    "brazier_gargoyle": (b_brazier, 8, 1.4, 0.0, 1.95, 6, "floor", 0.50, ((1.0, 0.62, 0.28), 15.0, 1.5)),
    "chandelier_iron": (b_chandelier, 4, 2.1, -0.40, 1.72, -13, "ceiling", 0.0, ((1.0, 0.72, 0.36), 16.0, 1.7)),
    "torch_serpent": (b_torch_serpent, 4, 0.9, 0.0, 2.35, 6, "floor", 0.34, ((1.0, 0.62, 0.28), 14.0, 1.3)),
    "torch_wall": (b_torch_wall, 4, 0.7, -0.30, 0.95, 4, "wall", 0.0, ((1.0, 0.62, 0.28), 12.0, 1.1)),
    "censer_hanging": (b_censer, 4, 0.9, -0.55, 0.95, -6, "ceiling", 0.0, ((1.0, 0.5, 0.18), 9.0, 0.8)),
    "column_twisted": (b_column, 1, 1.4, 0.0, 3.55, 5, "floor", 0.56, None),
    "barrel_banded": (b_barrel, 1, 1.2, 0.0, 1.1, 8, "floor", 0.46, None),
    "stalagmite_cluster": (b_stalagmite, 1, 1.7, 0.0, 2.6, 4, "floor", 0.45, None),
    "stalactite_cluster": (b_stalactite, 1, 1.7, -2.7, 0.10, -6, "ceiling", 0.0, None),
}

PLIGHTS = [dict(type="dir", dir=(0.45, -0.62, -0.62), color=(1.0, 0.82, 0.62), i=1.9, shadow=True),
           dict(type="dir", dir=(-0.6, -0.15, 0.8), color=(0.38, 0.55, 1.0), i=1.3),
           dict(type="dir", dir=(0.0, 0.8, -0.35), color=(0.9, 0.5, 0.3), i=0.5)]
PENV = dict(sky=(0.24, 0.27, 0.38), ground=(0.12, 0.09, 0.08), amb=1.0, rim=(0.45, 0.65, 1.0),
            boxes=[((-0.5, 0.7, 0.55), (1.0, 0.82, 0.62), 0.30, 2.0), ((0.85, 0.25, 0.5), (0.45, 0.62, 1.0), 0.35, 1.2)])


def camera(name, rot_y=0.0):
    b, nf, wm, y0, y1, elev, kind, sr, lt = PROPS[name]
    W = int(math.ceil(wm * PPM)); Hh = int(math.ceil((y1 - y0) * PPM))
    ymid = (y0 + y1) / 2; e = math.radians(elev)
    tgt = np.array([0, ymid, 0.0]); eye = tgt + D * np.array([0, math.sin(e), math.cos(e)])
    fov = math.degrees(2 * math.atan((Hh / PPM / 2) / D))
    cam = dict(eye=tuple(eye), target=tuple(tgt), fov=fov)
    f = (Hh / 2) / math.tan(math.radians(fov) / 2)
    fwd = nz(tgt - eye); right = nz(np.cross(fwd, (0, 1, 0))); up = np.cross(right, fwd)
    def P(p):
        r = np.asarray(p, float) - eye; z = r @ fwd
        return W / 2 + (r @ right) / z * f, Hh / 2 - (r @ up) / z * f
    return cam, W, Hh, P


def render_prop_frame(args):
    name, k = args
    b, nf, wm, y0, y1, elev, kind, sr, lt = PROPS[name]
    cam, W, Hh, P = camera(name)
    ms = b(k, nf)
    ls = [dict(l) for l in PLIGHTS]
    if lt is not None and name in ("brazier_gargoyle", "torch_serpent", "torch_wall", "chandelier_iron", "censer_hanging"):
        pos = {"brazier_gargoyle": (0, 1.6, 0.25), "torch_serpent": (0, 2.1, 0.3), "torch_wall": (0, 0.7, 0.45), "chandelier_iron": (0, 0.25, 0.0), "censer_hanging": (0, -0.1, 0.1)}[name]
        fl = 1 + 0.12 * math.sin(k * 2.1 + 0.5)
        ls.append(dict(type="point", pos=pos, color=lt[0], i=1.1 * fl, radius=1.5))
    pm, g = render(ms, cam, ls, W, Hh, ss=3, env=PENV, ssao=0.8, ao_radius=0.1, exposure=0.85)
    L = bloom_layer(g, 1.0, 0.7)
    for f in flames_for(name, k, nf, P):
        if f[0] == "f":
            _, x, y, fw, fh, t, seed, inten, ramp_name, lean = f
            L += fx.flame(Hh, W, x, y, max(2, fw), max(4, fh), t=t, seed=seed, intensity=inten, rampname=ramp_name, lean=lean)
            L += fx.glow_disc(Hh, W, x, y - fh * 0.35, fh * 0.55, (1.0, 0.55, 0.15), 0.28)
        elif f[0] == "s":
            _, x, y, r = f
            L += fx.sparks(Hh, W, (x, y), 5, 0.5, (3, 12), (0, -1), (1.0, 0.8, 0.4), seed=k * 3 + 1, i=1.4, cone=0.8)
        elif f[0] == "g":
            _, x, y, r = f
            L += fx.glow_disc(Hh, W, x, y, r, (1.0, 0.45, 0.1), 0.35 + 0.1 * math.sin(k * 1.7))
    out = add_light(pm, L)
    return name, k, np.asarray(to_image(out))


def make_sprites():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, k) for n, v in PROPS.items() for k in range(v[1])]
    t0 = time.time(); res = {}
    with Pool(4) as pool:
        for name, k, arr in pool.imap_unordered(render_prop_frame, jobs):
            res[(name, k)] = arr
    meta = {}
    for name, (b, nf, wm, y0, y1, elev, kind, sr, lt) in PROPS.items():
        cam, W, Hh, P = camera(name)
        strip = np.concatenate([res[(name, k)] for k in range(nf)], axis=1)
        Image.fromarray(strip, "RGBA").save(os.path.join(OUT, f"prop_{name}.png"), optimize=True)
        ref_y = {"floor": 0.0, "ceiling": y1 - 0.0 if name != "stalactite_cluster" else 0.0, "wall": 0.0}[kind]
        if name == "chandelier_iron": ref_y = 1.72
        if name == "censer_hanging": ref_y = 0.95
        ref_px = P((0, ref_y, 0))[1]
        meta[name] = dict(file=f"prop_{name}.png", frames=nf, frame_w=W, frame_h=Hh, ppm=PPM, kind=kind, ref_px=round(float(ref_px), 2),
                          fps=8 if nf > 1 else 0, solid_radius=sr, height_m=round(Hh / PPM, 2), width_m=round(W / PPM, 2),
                          light=None if lt is None else dict(color=list(lt[0]), radius=lt[1], intensity=lt[2]))
    with open(os.path.join(OUT, "props.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{len(jobs)} prop frames in {time.time() - t0:.1f}s")
    # dev preview: sprite contact sheet
    tiles = []
    for name in PROPS:
        im = Image.open(os.path.join(OUT, f"prop_{name}.png")); m = meta[name]
        tiles.append((name, im.crop((0, 0, m["frame_w"], m["frame_h"]))))
    cellw, cellh = 330, 560
    sh = Image.new("RGB", (cellw * 5, cellh * 2), (30, 28, 40)); d = ImageDraw.Draw(sh)
    for i, (n, im) in enumerate(tiles):
        sc = min((cellw - 20) / im.width, (cellh - 50) / im.height, 1.0)
        im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
        bg = Image.new("RGBA", im2.size, (58, 54, 74, 255)); bg.alpha_composite(im2)
        x, y = (i % 5) * cellw + (cellw - im2.width) // 2, (i // 5) * cellh + 36
        sh.paste(bg.convert("RGB"), (x, y)); d.text(((i % 5) * cellw + 10, (i // 5) * cellh + 10), f"prop_{n}.png  x{PROPS[n][1]}f", fill=(244, 214, 142))
    sh.save(os.path.join(PREV, "17_prop_sprites.png"), optimize=True)


def make_beauty():
    os.makedirs(OBJ, exist_ok=True)
    tiles = []
    for name, (b, nf, wm, y0, y1, elev, kind, sr, lt) in PROPS.items():
        ms = b(0, nf)
        export_obj(ms, os.path.join(OBJ, f"prop_{name}.obj.gz"), f"prop_{name}")
        ms = place(ms, mat_ry(0.62))
        cam, W, Hh, P = camera(name)
        cam["eye"] = tuple(np.array(cam["target"]) + D * np.array([0, math.sin(math.radians(abs(elev) + 8)) * (1 if elev >= 0 else -1), math.cos(math.radians(abs(elev) + 8))]))
        pm, g = render(ms, cam, PLIGHTS, W, Hh, ss=2, env=PENV, ssao=0.8, ao_radius=0.1)
        out = add_light(pm, bloom_layer(g, 1.0, 0.7))
        tiles.append((name, to_image(out), sum(m.tri_count for m in ms)))
    cellw, cellh = 330, 560
    sh = Image.new("RGB", (cellw * 5, cellh * 2), (24, 22, 32)); d = ImageDraw.Draw(sh)
    for i, (n, im, tri) in enumerate(tiles):
        sc = min((cellw - 20) / im.width, (cellh - 50) / im.height, 1.0)
        im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
        bg = Image.new("RGBA", im2.size, (40, 36, 52, 255)); bg.alpha_composite(im2)
        x, y = (i % 5) * cellw + (cellw - im2.width) // 2, (i // 5) * cellh + 36
        sh.paste(bg.convert("RGB"), (x, y)); d.text(((i % 5) * cellw + 10, (i // 5) * cellh + 10), f"prop_{n}.obj  {tri:,} tris", fill=(244, 214, 142))
    sh.save(os.path.join(PREV, "16_model_props_3d_base.png"), optimize=True)
    print("props beauty + obj done")


if __name__ == "__main__":
    a = sys.argv[1:] or ["sprites", "beauty"]
    if "sprites" in a: make_sprites()
    if "beauty" in a: make_beauty()
