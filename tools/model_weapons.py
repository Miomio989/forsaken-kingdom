"""
MBSE CG Foundry - First-Person Weapon Sprites & 3D Base Models (v0.00.00.00.4).
Weapons: Runed Aether Staff, Elven Ember Wand, Ethereal Crossbow.

Major v0.00.00.00.4 craft upgrades:
  - Fully remodeled Gothic Plate Gauntlet & Articulated Vambrace (layered blackened steel lames,
    tarnished-gold filigree trim, riveted knuckles, dark crimson brocade cuff - zero plain cylinders).
  - Authentic Duke 3D right-of-centre FPS framing (`screen_cx` 0.60-0.63) with proper foreshortening:
    Ethereal Crossbow aimed naturally downrange toward the screen crosshair (fixes upward pitch),
    dark walnut carved stock with gold cheek inlays, double-compound runed steel limbs & dragon tips.
  - Enriched 3D Staff (tiered sapphire-studded lotus crown, fluted gilded claws, ornate astrolabe rings)
    and Elven Ember Wand (layered phoenix-feather wing guards, braided gold-ebony shaft, magma orb).
  - Layered MBSE HDR VFX (crisp branching lightning, concentric rune halos, ember sparks) without
    blown-out solid white blobs obscuring the weapon or crosshair.
  - Smooth 11-12 frame tic-timed loops baked at 960x576 RGBA (3x supersampled) + upgraded FX sheets.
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
W, H, SS = 960, 576, 3
CAM = dict(eye=(0, 0, 0), target=(0, 0, -1), fov=44.0)
_M = {}


def mats():
    if _M:
        return _M
    _M.update(
        ebony=ml.oak("ebony_oak_runed", seed=11, dark=(0.035, 0.022, 0.018), light=(0.15, 0.085, 0.045),
                     runes=4, rune_col=(0.24, 0.62, 1.0), rune_i=1.1, rough=0.46),
        stock=ml.oak("royal_walnut_stock", seed=21, dark=(0.065, 0.026, 0.014), light=(0.22, 0.098, 0.042), rough=0.44),
        gold=ml.metal("antique_gold", (0.98, 0.72, 0.25), rough=0.24, seed=2, dent=0.35, patina=(0.24, 0.14, 0.04)),
        bronze=ml.metal("ornate_bronze", (0.72, 0.44, 0.20), rough=0.34, seed=4, dent=0.55, patina=(0.08, 0.24, 0.18)),
        steel=ml.metal("dark_knight_steel", (0.24, 0.27, 0.34), rough=0.25, seed=6, dent=0.42, patina=(0.09, 0.10, 0.14)),
        iron=ml.metal("forged_black_iron", (0.14, 0.15, 0.18), rough=0.42, seed=8, dent=0.75),
        glove=ml.leather("war_glove_leather", (0.085, 0.055, 0.045), seed=15, rough=0.52, uv=(3, 3)),
        sleeve=ml.cloth("crimson_brocade_sleeve", (0.36, 0.035, 0.045), seed=16, uv=(4, 4)),
        leather=ml.leather("wrapped_grip_leather", (0.18, 0.072, 0.036), seed=17, rough=0.58, uv=(2, 3)),
        cblue=ml.crystal("ether_crystal_blue", (0.20, 0.56, 1.0), i=2.2),
        camber=ml.crystal("ember_orb", (1.0, 0.46, 0.08), i=2.3),
        cgreen=ml.crystal("ether_crystal_green", (0.22, 1.0, 0.40), i=2.4),
        limb=ml.metal("ethereal_limb", (0.18, 0.23, 0.27), rough=0.24, seed=13, dent=0.32,
                      runes=9, rune_col=(0.24, 1.0, 0.46), rune_i=1.7),
        cord=ml.flame_core("ether_cord", (0.35, 1.0, 0.52), 2.8),
        ebonycore=ml.oak("ebony_core", seed=31, dark=(0.025, 0.018, 0.018), light=(0.10, 0.058, 0.038), rough=0.42),
    )
    return _M


def project(p):
    p = np.asarray(p, np.float64); eye = np.asarray(CAM["eye"], float)
    fwd = nz(np.asarray(CAM["target"], float) - eye); right = nz(np.cross(fwd, (0, 1, 0))); up = np.cross(right, fwd)
    r = p - eye; z = r @ fwd; f = (H / 2) / math.tan(math.radians(CAM["fov"]) / 2)
    return W / 2 + (r @ right) / z * f, H / 2 - (r @ up) / z * f, f / z


def tf(M, p):
    return (np.asarray(M, np.float64) @ np.array([p[0], p[1], p[2], 1.0]))[:3]


# --------------------------------------------------------------- Gothic Armored Gauntlet & Articulated Vambrace
def fist(shaft_r, M):
    """High-detail Gothic armored war-gauntlet wrapping a shaft (local Y up, back of hand +Z)."""
    m = mats(); fr = 0.0132; Rf = shaft_r + fr * 0.88; ms = []
    # Four anatomically curled armored leather fingers + articulated blackened-steel knuckle lames + gold studs
    for i in range(4):
        y = (1.5 - i) * 0.0265
        rad = fr * (1.02 if i == 1 else (0.98 if i in (0, 2) else 0.82))
        t = np.linspace(0, 1, 28)
        phi = -0.52 + t * (4.15 if i < 3 else 3.65)
        yy = y - 0.003 * np.sin(t * math.pi) * (1 if i % 2 else -1)
        path = np.stack([Rf * np.sin(phi), yy, Rf * np.cos(phi)], 1)
        r = rad * (1.0 - 0.20 * t ** 2) * (1.0 + 0.18 * np.exp(-((t - 0.10) / 0.07) ** 2))
        ms += sweep(path, r, r * 0.94, m["glove"], segs=14, uv=(1, 2))
        # Two articulated dark-steel finger armor scales + gilded bronze knuckle ridge
        for ph, sc_w, mat_k in ((-0.16, 0.0115, "steel"), (0.36, 0.010, "steel")):
            kp = np.array([Rf * 1.05 * math.sin(ph), y, Rf * 1.05 * math.cos(ph)])
            ms += place(superq((sc_w, 0.0105, 0.0042), m[mat_k], e=(0.30, 0.30), nu=18, nv=10),
                        xf(mat_t(*kp), mat_ry(ph)))
        # Golden spiked knuckle rivet on primary knuckle
        kn = np.array([Rf * 1.09 * math.sin(-0.18), y, Rf * 1.09 * math.cos(-0.18)])
        ms += place(superq((0.0048, 0.0048, 0.0055), m["gold"], e=(0.6, 0.6), nu=12, nv=8),
                    xf(mat_t(*kn), mat_ry(-0.18)))

    # Sculpted leather palm & metacarpal base
    ms += place(superq((0.036, 0.064, 0.030), m["glove"], e=(0.45, 0.45), nu=24, nv=16, uv=(2, 2)),
                mat_t(-0.032, -0.002, 0.048))
    # Layered Gothic blackened-steel backplate (NOT a beige wood block!) with central flared ridge & gold border
    ms += place(superq((0.034, 0.056, 0.0095), m["steel"], e=(0.32, 0.42), nu=28, nv=16),
                xf(mat_t(-0.030, -0.002, 0.080), mat_ry(-0.22)))
    # Second overlapping wrist-guard steel plate
    ms += place(superq((0.036, 0.024, 0.010), m["steel"], e=(0.30, 0.38), nu=24, nv=12),
                xf(mat_t(-0.034, -0.046, 0.082), mat_ry(-0.22), mat_rx(0.14)))
    # Ornate gilded gothic spine crest + twin gold filigree edge strips on gauntlet backplate
    ms += place(superq((0.0055, 0.046, 0.0055), m["gold"], e=(0.35, 0.35), nu=16, nv=10),
                xf(mat_t(-0.031, 0.002, 0.090), mat_ry(-0.22)))
    for sy in (-0.048, 0.048):
        ms += place(superq((0.028, 0.0042, 0.0050), m["gold"], e=(0.35, 0.35), nu=18, nv=8),
                    xf(mat_t(-0.031, sy, 0.088), mat_ry(-0.22)))
    # Small inlaid sapphire/gold medallion boss at center of gauntlet back
    ms += place(superq((0.011, 0.014, 0.0045), m["gold"], e=(0.55, 0.55), nu=16, nv=10),
                xf(mat_t(-0.031, 0.002, 0.0915), mat_ry(-0.22)))
    ms += place(superq((0.0055, 0.0075, 0.0038), m["bronze"], e=(0.7, 0.7), nu=12, nv=8),
                xf(mat_t(-0.031, 0.002, 0.0945), mat_ry(-0.22)))

    # Articulated armored thumb clamping naturally over the grip
    tp = catmull([(-0.052, 0.030, 0.062), (-0.040, 0.068, 0.040), (-0.010, 0.084, 0.005), (0.026, 0.080, -0.016)], 20)
    tr = np.linspace(0.0148, 0.0102, 20)
    ms += sweep(tp, tr, tr * 0.92, m["glove"], segs=14, uv=(1, 2))
    # Steel thumb knuckle plates
    for ti in (6, 12):
        ms += place(superq((0.011, 0.009, 0.005), m["steel"], e=(0.35, 0.35), nu=14, nv=8),
                    xf(mat_t(*(tp[ti] + np.array([-0.004, 0.006, 0.007]))), mat_rz(-0.45)))
    return place(ms, M)


def arm(wrist_w, shoulder, sc=1.0):
    """Articulated Gothic armored forearm: crimson brocade inner sleeve + overlapping dark-steel vambrace lames + gold trim."""
    m = mats(); wrist_w = np.asarray(wrist_w, float); sh = np.asarray(shoulder, float)
    d = sh - wrist_w
    pts = [wrist_w, wrist_w + d * 0.28 + np.array([0.012, -0.018, 0.0]) * sc, wrist_w + d * 0.65, sh]
    path = catmull(pts, 48)
    r = np.linspace(0.040, 0.072, 48) * sc
    # Inner crimson-velvet embroidered tunic sleeve (visible at wrist cuff and upper forearm)
    ms = sweep(path, r * 0.98, r * 0.98, m["sleeve"], segs=20, uv=(2, 3), caps=False)
    # Flared dark-steel gothic cuff + 3 overlapping sculpted vambrace armor plates
    for a, b, flare in ((1, 10, 1.15), (9, 21, 1.19), (19, 33, 1.22)):
        sub = path[a:b]
        t = np.linspace(0, 1, len(sub))
        rr = r[a:b] * (flare + 0.07 * np.sin(t * math.pi))
        ms += sweep(sub, rr, rr * 0.94, m["steel"], segs=22, uv=(2, 1))
        # Gilded bronze rim band at leading & trailing edge of each steel plate
        ms += sweep(path[a:a + 3], r[a:a + 3] * (flare + 0.045), r[a:a + 3] * (flare + 0.045), m["gold"], segs=22)
    # Raised golden filigree ridge running along the outer dorsal spine of the vambrace
    T = nz(np.gradient(path, axis=0))
    up_v = np.array([0.0, 1.0, 0.0])
    spine_pts = []
    for k in range(2, 32):
        n = up_v - T[k] * np.dot(T[k], up_v)
        n = n / (np.linalg.norm(n) + 1e-9)
        spine_pts.append(path[k] + n * (r[k] * 1.24))
    ms += sweep(np.array(spine_pts), 0.0055 * sc, 0.0040 * sc, m["gold"], segs=10)
    # Decorative gold bracer clasp ring near elbow
    ms += sweep(path[31:35], r[31:35] * 1.26, r[31:35] * 1.26, m["gold"], segs=22)
    return ms


def lights(glow_pos=None, glow_col=(0.3, 0.6, 1.0), glow_i=1.0, key_i=2.3):
    L = [dict(type="dir", dir=(0.44, -0.58, -0.68), color=(1.0, 0.84, 0.62), i=key_i, shadow=True),
         dict(type="dir", dir=(-0.58, -0.14, 0.80), color=(0.36, 0.56, 1.0), i=1.55),
         dict(type="dir", dir=(0.72, 0.28, -0.56), color=(0.95, 0.48, 0.28), i=0.55)]
    if glow_pos is not None:
        L.append(dict(type="point", pos=tuple(glow_pos), color=glow_col, i=glow_i, radius=0.95))
    return L


ENV = dict(sky=(0.20, 0.24, 0.38), ground=(0.07, 0.055, 0.055), amb=0.88, rim=(0.48, 0.68, 1.0),
           boxes=[((-0.5, 0.72, 0.55), (1.0, 0.84, 0.64), 0.28, 2.5), ((0.85, 0.25, 0.5), (0.42, 0.62, 1.0), 0.34, 1.45),
                  ((0.0, 0.2, -1.0), (0.9, 0.58, 0.38), 0.38, 0.9)])


# ---------------------------------------------------------------- WEAPON 1: RUNED AETHER STAFF
def staff_model(p):
    m = mats(); ms = []
    # Tapered runed ebony staff shaft + leather grip wrap + ornate tiered gold rings
    prof = catmull([(0.025, -1.05), (0.027, -0.45), (0.0265, 0.0), (0.0285, 0.22), (0.030, 0.34)], 32)
    ms += lathe([tuple(a) for a in prof], m["ebony"], 44, uv=(1, 5))
    ms += lathe([(0.032, -0.17), (0.0335, -0.10), (0.0335, 0.10), (0.032, 0.15)], m["leather"], 36, uv=(2, 3))
    # Crossed golden leather-grip spiral strapping
    for sgn in (-1, 1):
        t = np.linspace(0, 1, 60)
        ang = sgn * 2.2 * math.pi * t
        gp = np.stack([0.0342 * np.cos(ang), -0.15 + 0.29 * t, 0.0342 * np.sin(ang)], 1)
        ms += sweep(gp, 0.0028, 0.0028, m["gold"], segs=8)
    for y0 in (0.16, -0.28):
        ms += lathe([(0.028, y0), (0.042, y0 + 0.006), (0.047, y0 + 0.018), (0.042, y0 + 0.030), (0.028, y0 + 0.036)], m["gold"], 40)
    shaft = ms; ms = []

    # Sculpted ornate tiered lotus/chalice crown socket studded with sapphire cabochons
    ms += lathe([(0.029, 0.41), (0.046, 0.425), (0.056, 0.455), (0.048, 0.478), (0.036, 0.49),
                 (0.055, 0.525), (0.068, 0.558), (0.054, 0.580), (0.036, 0.588)], m["gold"], 44)
    ms += lathe([(0.036, 0.588), (0.0, 0.588)], m["bronze"], 36)
    for k in range(6):
        ak = k * math.tau / 6.0
        ms += place(superq((0.010, 0.012, 0.007), m["cblue"].with_emis(p["glow"] * 0.7), e=(0.8, 0.8), nu=12, nv=8),
                    xf(mat_t(0.062 * math.cos(ak), 0.552, 0.062 * math.sin(ak)), mat_ry(-ak)))

    # 4 primary sculpted spiralling gilded claws + 4 sharp secondary lotus petal fins
    for k in range(4):
        a_k = k * math.pi / 2 + 0.35; t = np.linspace(0, 1, 34)
        rr = np.interp(t, [0, 0.22, 0.50, 0.80, 1], [0.052, 0.098, 0.108, 0.078, 0.014])
        yy = np.interp(t, [0, 0.22, 0.50, 0.80, 1], [0.56, 0.64, 0.76, 0.88, 0.99])
        aa = a_k + 0.95 * t
        path = np.stack([rr * np.cos(aa), yy, rr * np.sin(aa)], 1)
        rad = 0.0135 * (1 - 0.58 * t) + 0.0032
        ms += sweep(path, rad, rad * 0.72, m["gold"], segs=12)
        # Flared Gothic spur barb halfway up each claw
        mid_p = path[15]
        spur_dir = nz(np.array([mid_p[0], 0.04, mid_p[2]]))
        spur_p = catmull([mid_p, mid_p + spur_dir * 0.035 + np.array([0, 0.025, 0]), mid_p + spur_dir * 0.048 + np.array([0, 0.060, 0])], 12)
        ms += sweep(spur_p, np.linspace(0.0085, 0.0022, 12), np.linspace(0.0065, 0.0018, 12), m["gold"], segs=8)
        # Secondary low lotus petal between primary claws
        ap = a_k + math.pi / 4.0
        lp = catmull([(0.048 * math.cos(ap), 0.56, 0.048 * math.sin(ap)),
                      (0.088 * math.cos(ap), 0.62, 0.088 * math.sin(ap)),
                      (0.072 * math.cos(ap), 0.70, 0.072 * math.sin(ap))], 14)
        ms += sweep(lp, np.linspace(0.011, 0.0025, 14), np.linspace(0.004, 0.0015, 14), m["bronze"], segs=8)

    # Crown spire finial atop the claws
    ms += place(lathe([(0.0, 0.96), (0.022, 0.985), (0.014, 1.03), (0.0, 1.065)], m["gold"], 16), mat_t(0, 0, 0))

    # Multi-faceted glowing Aether Crystal core (8-sided sharp gem cut)
    cry = lathe([(0.0, 0.585), (0.044, 0.635), (0.068, 0.725), (0.062, 0.810), (0.034, 0.895), (0.0, 0.945)],
                m["cblue"].with_emis(p["glow"]), 8)
    ms += [c.flat() for c in cry]

    # Twin orbiting astrolabe rune rings studded with glowing nodes
    for j, (tilt, ph, rad) in enumerate(((0.56, p["ring"], 0.132), (-0.72, -p["ring"] * 1.3 + 1.0, 0.158))):
        a = np.linspace(0, 2 * math.pi, 60, endpoint=False)
        path = np.stack([rad * np.cos(a), 0 * a, rad * np.sin(a)], 1)
        path = np.vstack([path, path[:1]])
        Mr = xf(mat_t(0, 0.76, 0), mat_ry(ph), mat_rx(tilt + 0.18 * j), mat_rz(0.24 * (j * 2 - 1)))
        ms += place(sweep(path, 0.0055, 0.0038, m["gold"], segs=10, caps=False), Mr)
        for q in range(4):
            aq = q * math.pi / 2.0
            ms += place(superq((0.009, 0.009, 0.009), m["cblue"].with_emis(p["glow"] * 0.9), e=(0.8, 0.8), nu=10, nv=8),
                        xf(Mr, mat_t(rad * math.cos(aq), 0.0, rad * math.sin(aq))))

    ms = shaft + place(ms, mat_t(0, -0.26, 0))
    return ms, (0.0, 0.76 - 0.26, 0.0), (-0.03, -0.075, 0.06), 0.027


# ---------------------------------------------------------------- WEAPON 2: ELVEN EMBER WAND
def wand_model(p):
    m = mats(); ms = []
    # Dark sculpted ebony wand shaft + ornate leather grip + twin braided golden serpents
    ms += lathe([(0.014, -0.22), (0.0155, 0.0), (0.016, 0.22), (0.0145, 0.24)], m["ebonycore"], 32, uv=(1, 2))
    ms += lathe([(0.020, -0.14), (0.021, -0.06), (0.021, 0.08), (0.020, 0.10)], m["leather"], 32, uv=(2, 2))
    for s in range(2):
        t = np.linspace(0, 1, 90); ang = 2 * math.pi * 1.9 * t + s * math.pi
        path = np.stack([0.020 * np.cos(ang), 0.095 + 0.135 * t, 0.020 * np.sin(ang)], 1)
        ms += sweep(path, 0.0052, 0.0042, m["gold"], segs=10)
    # Ornate pommel jewel
    ms += place(superq((0.026, 0.028, 0.026), m["gold"], e=(0.8, 0.8), nu=20, nv=12), mat_t(0, -0.22, 0))
    ms += lathe([(0.016, 0.092), (0.028, 0.098), (0.031, 0.110), (0.028, 0.122), (0.016, 0.128)], m["gold"], 32)
    shaft = ms; ms = []

    # Sculpted chalice collar + 3 flared flame-prongs
    ms += lathe([(0.016, 0.29), (0.030, 0.298), (0.034, 0.314), (0.028, 0.328), (0.018, 0.338),
                 (0.034, 0.362), (0.038, 0.386), (0.026, 0.408)], m["gold"], 36)
    for k in range(3):
        a_k = k * 2 * math.pi / 3 + 0.42; t = np.linspace(0, 1, 28)
        rr = np.interp(t, [0, 0.25, 0.55, 0.85, 1], [0.024, 0.056, 0.062, 0.038, 0.010])
        yy = np.interp(t, [0, 0.25, 0.55, 0.85, 1], [0.39, 0.44, 0.505, 0.575, 0.618]); aa = a_k + 0.65 * t
        path = np.stack([rr * np.cos(aa), yy, rr * np.sin(aa)], 1)
        rad = 0.0085 * (1 - 0.55 * t) + 0.0026
        ms += sweep(path, rad, rad * 0.78, m["gold"], segs=10)
    # Double-layered Phoenix-Wing sculpted elven guards (primary + secondary feather vanes!)
    for sgn in (-1, 1):
        p1 = catmull([(sgn * 0.018, 0.352, 0), (sgn * 0.064, 0.376, 0.005), (sgn * 0.102, 0.435, 0.008), (sgn * 0.108, 0.492, 0.004)], 26)
        w1 = np.interp(np.linspace(0, 1, 26), [0, 0.45, 1], [0.012, 0.018, 0.0028])
        ms += sweep(p1, 0.0042, w1, m["gold"], segs=10, up=(0, 0, 1))
        # Secondary outer flame-feather vane
        p2 = catmull([(sgn * 0.024, 0.336, -0.006), (sgn * 0.072, 0.348, -0.008), (sgn * 0.118, 0.395, -0.006), (sgn * 0.128, 0.438, -0.004)], 22)
        w2 = np.interp(np.linspace(0, 1, 22), [0, 0.5, 1], [0.008, 0.013, 0.0022])
        ms += sweep(p2, 0.0032, w2, m["bronze"], segs=8, up=(0, 0, 1))
    # Radiant Ember Sun-Orb + delicate orbiting gold halo
    orb = superq((0.039, 0.043, 0.039), m["camber"].with_emis(p["glow"]), e=(0.95, 0.95), nu=36, nv=24)
    ms += place(orb, mat_t(0, 0.50, 0))
    ms += place(lathe([(0.0, 0.608), (0.010, 0.616), (0.006, 0.646), (0.0, 0.668)], m["gold"], 12), mat_t(0, 0, 0))
    ms = shaft + place(ms, mat_t(0, -0.16, 0))
    return ms, (0.0, 0.50 - 0.16, 0.0), (-0.03, -0.075, 0.06), 0.016


# ---------------------------------------------------------------- WEAPON 3: ETHEREAL CROSSBOW
def crossbow_model(p):
    """High-detail Gothic Ethereal Crossbow (local: +X right, +Y up, -Z forward muzzle)."""
    m = mats(); ms = []
    ten = p["tension"]

    # Sculpted dark royal-walnut carved stock with graceful taper & cheek swell
    path = np.stack([np.zeros(28), np.interp(np.linspace(0, 1, 28), [0, 0.35, 1], [-0.010, 0.004, 0.006]), np.linspace(0.24, -0.48, 28)], 1)
    rx = np.interp(np.linspace(0, 1, 28), [0, 0.25, 0.65, 1], [0.036, 0.040, 0.034, 0.025])
    ry = np.interp(np.linspace(0, 1, 28), [0, 0.25, 0.65, 1], [0.052, 0.048, 0.040, 0.029])
    ms += sweep(path, rx, ry, m["stock"], segs=24, uv=(2, 3), up=(0, 1, 0))

    # Ornate hammered-gold & blackened-steel buttplate + cheek filigree side plates + barrel bands
    ms += place(superq((0.038, 0.054, 0.014), m["iron"], e=(0.28, 0.28), nu=24, nv=14), mat_t(0, -0.010, 0.245))
    ms += place(superq((0.030, 0.044, 0.006), m["gold"], e=(0.35, 0.35), nu=20, nv=10), mat_t(0, -0.010, 0.256))
    for sgn in (-1, 1):
        ms += place(superq((0.0045, 0.022, 0.22), m["gold"], e=(0.32, 0.32), nu=16, nv=10), mat_t(sgn * 0.036, 0.002, -0.02))
        ms += place(superq((0.0055, 0.013, 0.16), m["steel"], e=(0.30, 0.30), nu=16, nv=10), mat_t(sgn * 0.039, 0.002, -0.02))
    for z0, scb in ((0.18, 1.02), (0.02, 0.98), (-0.15, 0.90), (-0.33, 0.80)):
        ms += place(superq((0.040 * scb, 0.050 * scb, 0.009), m["gold"], e=(0.25, 0.25), nu=22, nv=12), mat_t(0, 0.001, z0))

    # Forged grooved steel bolt rail + twin gothic iron sight horns + rolling nut latch mechanism
    ms += place(superq((0.014, 0.009, 0.36), m["steel"], e=(0.25, 0.25), nu=18, nv=10), mat_t(0, 0.040, -0.09))
    for sgn in (-1, 1):
        ms += place(superq((0.004, 0.007, 0.34), m["gold"], e=(0.3, 0.3), nu=12, nv=8), mat_t(sgn * 0.013, 0.047, -0.10))
    ms += place(superq((0.018, 0.024, 0.048), m["iron"], e=(0.28, 0.28), nu=18, nv=10), mat_t(0, 0.052, -0.16))
    # Rear ornate V-notch iron sight arch & forward hooded sight ring
    for sgn in (-1, 1):
        ms += place(superq((0.0045, 0.022, 0.008), m["gold"], e=(0.35, 0.35), nu=12, nv=8),
                    xf(mat_t(sgn * 0.018, 0.062, 0.08), mat_rz(-sgn * 0.22)))
        ms += place(superq((0.0055, 0.026, 0.010), m["steel"], e=(0.32, 0.32), nu=12, nv=8),
                    xf(mat_t(sgn * 0.022, 0.058, -0.40), mat_rz(sgn * 0.16)))

    # Sculpted leather-wrapped pistol grip + curved steel trigger guard + trigger lever
    gp = catmull([(0, -0.032, 0.155), (0, -0.095, 0.172), (0, -0.195, 0.198)], 14)
    ms += sweep(gp, np.linspace(0.028, 0.024, 14), np.linspace(0.024, 0.027, 14), m["leather"], segs=16, uv=(2, 2))
    tg = catmull([(0, -0.036, 0.065), (0, -0.080, 0.042), (0, -0.080, -0.004), (0, -0.042, -0.022)], 18)
    ms += sweep(tg, 0.0058, 0.011, m["steel"], segs=10)

    # Heavy forged iron riser block with gilded demon-wing front crest + double-compound recurved rune limbs!
    zc = -0.41
    ms += place(superq((0.064, 0.048, 0.046), m["iron"], e=(0.28, 0.28), nu=24, nv=14), mat_t(0, 0.012, zc))
    ms += place(superq((0.048, 0.034, 0.014), m["gold"], e=(0.35, 0.35), nu=20, nv=12), mat_t(0, 0.018, zc - 0.044))

    for sgn in (-1, 1):
        xs = np.linspace(0.045, 0.44, 34)
        # Authentic recurved bow silhouette (curves slightly back, flares gracefully at tips!)
        bow_flex = np.interp(ten, [-0.5, 0, 1], [-0.09, -0.012, 0.095]) * (xs / 0.44) ** 2.1
        recurve = -0.022 * np.sin((xs / 0.44) ** 2 * math.pi)
        path_l = np.stack([sgn * xs, 0.014 + 0.008 * (xs / 0.44) ** 2, zc + bow_flex + recurve], 1)
        rr = np.interp(xs, [0.045, 0.20, 0.44], [0.022, 0.016, 0.007])
        hh = np.interp(xs, [0.045, 0.20, 0.44], [0.038, 0.030, 0.015])
        ms += sweep(path_l, rr, hh, m["limb"], segs=16, uv=(1, 2), up=(0, 1, 0))
        # Secondary upper dark-steel reinforce leaf spring
        xs2 = xs[:18]
        p_sec = np.stack([sgn * xs2, 0.036 + 0.004 * (xs2 / 0.24), zc + bow_flex[:18] * 0.85 - 0.012], 1)
        ms += sweep(p_sec, np.linspace(0.011, 0.004, 18), np.linspace(0.012, 0.005, 18), m["steel"], segs=10, up=(0, 1, 0))
        # Gold limb reinforcement collars
        for xb in (0.14, 0.29):
            k = int((xb - 0.045) / 0.395 * 33)
            ms += sweep(path_l[k - 1:k + 2], np.interp(xb, [0.045, 0.44], [0.025, 0.011]),
                        np.interp(xb, [0.045, 0.44], [0.042, 0.020]), m["gold"], segs=14)
        # Sculpted gilded dragon-claw limb tip + glowing emerald crystal spire!
        tip = path_l[-1]
        ms += place(superq((0.016, 0.016, 0.020), m["gold"], e=(0.75, 0.75), nu=16, nv=10), mat_t(*tip))
        ms += place([c.flat() for c in lathe([(0, 0.0), (0.010, 0.016), (0.0, 0.042)], m["cgreen"].with_emis(p["glow"]), 6)],
                    xf(mat_t(*tip), mat_rx(-math.pi / 2)))

    # Forged steel foot stirrup ring at front nose
    a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    ring = np.vstack([np.stack([0.038 * np.cos(a), 0.038 * np.sin(a), 0 * a], 1)])
    ring = np.vstack([ring, ring[:1]])
    ms += place(sweep(ring, 0.0065, 0.0065, m["steel"], segs=10, caps=False), mat_t(0, 0.004, -0.495))

    # Glowing twin etheric energy bowstring
    zs = np.interp(ten, [-0.5, 0, 1], [zc - 0.045, zc, zc + 0.21]) if p.get("string_back", True) else zc
    flex_tip = np.interp(ten, [-0.5, 0, 1], [-0.09, -0.012, 0.095])
    tipL = (-0.44, 0.022, zc + flex_tip)
    tipR = (0.44, 0.022, zc + flex_tip)
    sp = np.vstack([catmull([tipL, (-0.19, 0.046, (tipL[2] + zs) * 0.5), (0, 0.050, zs)], 18),
                    catmull([(0, 0.050, zs), (0.19, 0.046, (tipL[2] + zs) * 0.5), tipR], 18)[1:]])
    ms += sweep(sp, 0.0038, 0.0038, m["cord"].with_emis(p["glow"] * 1.15), segs=8)

    # Ethereal fletched bolt seated cleanly along the rail!
    if p.get("bolt", 0) > 0:
        bz = p.get("bolt_z", zs); head = bz - 0.50
        bp = np.stack([np.zeros(10), np.full(10, 0.056), np.linspace(bz, head, 10)], 1)
        ms += sweep(bp, 0.0072, 0.0072, m["steel"], segs=12, caps=False)
        for k in range(3):
            ang = k * 2 * math.pi / 3 + math.pi / 2
            ms += place(superq((0.0018, 0.022, 0.040), m["gold"], e=(0.3, 0.3), nu=12, nv=8),
                        xf(mat_t(0, 0.056, bz - 0.025), mat_rz(ang), mat_t(0, 0.017, 0)))
        ms += place([c.flat() for c in lathe([(0, 0.0), (0.018, 0.014), (0.0, 0.082)], m["cgreen"].with_emis(p["glow"] * 1.25), 6)],
                    xf(mat_t(0, 0.056, head), mat_rx(-math.pi / 2)))
    return ms, (0.0, 0.056, zs - 0.44), None, None


# ------------------------------------------------------------------ Duke 3D Right-of-Centre FPS Framing
def wmat(pos, off, rot, sc):
    return xf(mat_t(pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]), mat_rz(rot[2]), mat_ry(rot[1]), mat_rx(rot[0]), mat_s(sc))


CFG = {
    # All three weapons placed slightly right-of-centre (Duke 3D heritage, screen_cx ~0.61-0.63)
    "staff": dict(model=staff_model, pos=(0.18, -0.44, -1.22), sc=1.12, base_rot=(0.02, 0.04, 0.16), shoulder=(0.88, -1.08, 0.42)),
    "wand":  dict(model=wand_model,  pos=(0.15, -0.28, -1.06), sc=1.22, base_rot=(0.02, 0.04, 0.13), shoulder=(0.88, -0.96, 0.38)),
    # Crossbow: low-right authentic FPS shouldered framing! Level pitch (+0.11 rad) + gentle inward yaw (+0.19 rad)
    # so the glowing bolt aims straight downrange toward the center crosshair while the limb sits cleanly below horizon!
    "crossbow": dict(model=crossbow_model, pos=(0.24, -0.35, -1.62), sc=1.68, base_rot=(0.11, 0.19, -0.05), shoulder=(1.32, -1.52, 0.58), offk=1.35),
}


def poses(name):
    """Smooth 11-12 frame tic-timed animations with authentic anticipation, recoil & damped recovery."""
    P = []
    if name == "staff":
        for k in range(4):
            ph = k / 4 * math.tau
            P.append(("idle", 7, dict(off=(0.002 * math.cos(ph), 0.005 * math.sin(ph), 0), rot=(0.012 * math.sin(ph), 0, 0),
                                      glow=1.9 + 0.55 * math.sin(ph), ring=ph, fx="idle", k=k)))
        A = [
            ((0.03, -0.05, 0.08),  (0.20, 0.02, 0.02),  2.7, "charge"),
            ((0.01, -0.01, -0.08), (-0.12, 0.0, -0.01), 3.3, "strike1"),
            ((-0.03, 0.04, -0.24), (-0.36, -0.02, -0.03), 3.8, "strike2"),
            ((-0.04, 0.05, -0.28), (-0.42, -0.03, -0.04), 3.4, "strike3"),
            ((-0.02, 0.03, -0.20), (-0.28, -0.01, -0.02), 2.8, "strike4"),
            ((0.0, 0.01, -0.10),   (-0.14, 0.0, 0.0),   2.4, "recover"),
            ((0.01, -0.005, -0.02),(-0.03, 0.0, 0.0),   2.0, "settle"),
            ((0.0, 0.0, 0.0),      (0.0, 0.0, 0.0),     1.9, "settle2"),
        ]
        for i, (o, r, g, f) in enumerate(A):
            P.append(("attack", 3 if i != 2 else 4, dict(off=o, rot=r, glow=g, ring=0.9 + i * 0.95, fx=f, k=i)))
    elif name == "wand":
        for k in range(4):
            ph = k / 4 * math.tau
            P.append(("idle", 7, dict(off=(0.002 * math.cos(ph), 0.004 * math.sin(ph), 0), rot=(0.01 * math.sin(ph), 0, 0),
                                      glow=2.0 + 0.65 * math.sin(ph), ring=0, fx="idle", k=k)))
        A = [
            ((0.01, -0.02, 0.04),  (0.08, 0, 0.01),  3.0, "charge"),
            ((0.0, -0.03, 0.11),   (0.16, 0, 0.0),   4.0, "fire1"),
            ((0.0, -0.04, 0.15),   (0.22, 0, -0.01), 3.5, "fire2"),
            ((0.0, -0.025, 0.10),  (0.14, 0, 0.0),   2.8, "fire3"),
            ((0.0, -0.01, 0.04),   (0.06, 0, 0.0),   2.4, "recover"),
            ((0.0, 0.0, 0.01),     (0.01, 0, 0.0),   2.1, "settle"),
            ((0.0, 0.0, 0.0),      (0.0, 0, 0.0),    2.0, "settle2"),
        ]
        for i, (o, r, g, f) in enumerate(A):
            P.append(("attack", 3, dict(off=o, rot=r, glow=g, ring=0, fx=f, k=i)))
    else:
        for k in range(4):
            ph = k / 4 * math.tau
            P.append(("idle", 8, dict(off=(0.002 * math.cos(ph), 0.003 * math.sin(ph), 0), rot=(0, 0, 0),
                                      glow=1.7 + 0.45 * math.sin(ph), tension=1.0, bolt=1, fx="idle", k=k)))
        A = [
            ((0.0, 0.012, 0.055),  (0.06, 0, 0),   3.5, -0.35, 0, "release"),
            ((0.0, 0.018, 0.085),  (0.085, 0, 0),  2.8, 0.22,  0, "flex"),
            ((0.0, 0.008, 0.050),  (0.04, 0, 0),   2.2, -0.05, 0, "settle"),
            ((0.0, -0.008, 0.025), (-0.02, 0, 0),  2.1, 0.15,  1, "reload1"),
            ((0.0, -0.012, 0.018), (-0.03, 0, 0),  2.4, 0.48,  1, "reload2"),
            ((0.0, -0.005, 0.010), (-0.01, 0, 0),  2.7, 0.78,  1, "reload3"),
            ((0.0, 0.002, 0.004),  (0.005, 0, 0),  2.4, 1.00,  1, "cock"),
            ((0.0, 0.0, 0.0),      (0.0, 0, 0),    1.9, 1.00,  1, "ready"),
        ]
        for i, (o, r, g, t, b, f) in enumerate(A):
            P.append(("attack", 3, dict(off=o, rot=r, glow=g, tension=t, bolt=b, fx=f, k=i, string_back=True)))
    return P


def build_frame(name, p):
    cfg = CFG[name]
    ok = cfg.get("offk", 1.0)
    M = wmat(cfg["pos"], tuple(o * ok for o in p["off"]), tuple(a + b for a, b in zip(p["rot"], cfg["base_rot"])), cfg["sc"])
    local, fxpos, wrist, shaft_r = cfg["model"](p)
    ms = place(local, M)
    if name == "crossbow":
        Mh = xf(M, mat_t(0.0, -0.112, 0.174), mat_rx(-0.24))
        ms += place(fist(0.027, np.eye(4)), Mh)
        wrist_w = tf(Mh, (-0.032, -0.072, 0.062))
    else:
        ms += fist(shaft_r, M)
        wrist_w = tf(M, wrist)
    ms += arm(wrist_w, cfg["shoulder"], cfg["sc"] / 1.25)
    return ms, tf(M, fxpos), M


def fx_layer(name, p, cp, h, w):
    """Crisp, layered MBSE HDR VFX (vivid colour core + lightning + runes + sparks, ZERO blinding white blobs!)."""
    cx, cy, ppm = cp; L = np.zeros((h, w, 3), np.float32); f = p["fx"]; k = p["k"]
    seed = 200 + k * 11
    if name == "staff":
        sapphire = (0.18, 0.56, 1.0)
        cyan = (0.45, 0.85, 1.0)
        L += fx.glow_disc(h, w, cx, cy, 62 * p["glow"] / 2.5, sapphire, 0.28 * p["glow"] / 2.5)
        if f == "idle":
            L += fx.motes(h, w, 5 + k, 20, (cx - 110, cy - 140, cx + 110, cy + 80), cyan, 0.85, t=k / 4)
            if k % 2 == 0:
                L += fx.lightning(h, w, (cx, cy - 14), (cx + 58 - k * 52, cy - 68 + k * 14), seed=seed, color=cyan, i=0.75, width=1.4, branches=1, depth=5)
        elif f == "charge":
            L += fx.ring(h, w, cx, cy, 78, 5, sapphire, 0.85)
            L += fx.motes(h, w, 9, 36, (cx - 140, cy - 150, cx + 140, cy + 100), cyan, 1.1, t=0.4)
            for j in range(3):
                L += fx.lightning(h, w, (cx, cy), (cx + 86 * math.cos(j * 2.1 + 0.5), cy + 86 * math.sin(j * 2.1 + 0.5)), seed=seed + j, color=cyan, i=0.95, width=1.6)
        elif f == "strike1":
            L += fx.starburst(h, w, cx, cy, 115, 8, sapphire, 0.72, seed=seed, taper=0.045)
            L += fx.ring(h, w, cx, cy, 68, 6, cyan, 1.05)
            for j in range(4):
                L += fx.lightning(h, w, (cx, cy), (cx + 135 * math.cos(j * 1.55 + 0.2), cy + 125 * math.sin(j * 1.55 + 0.2)), seed=seed + j, color=cyan, i=1.05, width=1.8)
        elif f == "strike2":
            # Crisp concentric arcane rune rings + radiant star + branching electric arcs (keeps crystal silhouette legible!)
            L += fx.starburst(h, w, cx, cy, 185, 12, sapphire, 0.88, rot=0.2, seed=seed, taper=0.038)
            L += fx.ring(h, w, cx, cy, 92, 6.5, cyan, 1.25) + fx.ring(h, w, cx, cy, 148, 8.5, sapphire, 0.92) + fx.ring(h, w, cx, cy, 196, 5.0, (0.25, 0.60, 1.0), 0.55)
            for j in range(6):
                L += fx.lightning(h, w, (cx, cy), (cx + 215 * math.cos(j * 1.05 + 0.25), cy + 185 * math.sin(j * 1.05 + 0.25)), seed=seed + j, color=cyan, i=1.20, width=2.0)
            L += fx.sparks(h, w, (cx, cy), 42, 0.95, (10, 48), (0, -1), (0.65, 0.92, 1.0), seed=seed, i=1.55, cone=2.0)
        elif f == "strike3":
            L += fx.starburst(h, w, cx, cy, 140, 10, sapphire, 0.72, rot=0.45, seed=seed, taper=0.040)
            L += fx.ring(h, w, cx, cy, 130, 8, cyan, 0.95) + fx.ring(h, w, cx, cy, 185, 10, sapphire, 0.65)
            for j in range(4):
                L += fx.lightning(h, w, (cx, cy), (cx + 195 * math.cos(j * 1.57 + 0.8), cy + 170 * math.sin(j * 1.57 + 0.8)), seed=seed + j, color=cyan, i=1.05, width=1.8)
            L += fx.sparks(h, w, (cx, cy), 28, 1.0, (8, 38), (0, -1), cyan, seed=seed, i=1.35, cone=2.0)
        elif f == "strike4":
            L += fx.ring(h, w, cx, cy, 175, 12, sapphire, 0.55)
            L += fx.sparks(h, w, (cx, cy), 20, 1.0, (6, 30), (0, -1), cyan, seed=seed, i=1.1, cone=2.0)
            L += fx.motes(h, w, 12, 24, (cx - 160, cy - 160, cx + 160, cy + 100), cyan, 0.9, t=0.6)
        elif f == "recover":
            L += fx.ring(h, w, cx, cy, 205, 14, sapphire, 0.30)
            L += fx.motes(h, w, 6, 18, (cx - 140, cy - 140, cx + 140, cy + 90), cyan, 0.75, t=0.8)
        else:
            L += fx.motes(h, w, 7 + k, 12, (cx - 110, cy - 120, cx + 110, cy + 80), cyan, 0.65, t=0.2)
    elif name == "wand":
        amb = (1.0, 0.48, 0.10)
        gold = (1.0, 0.78, 0.28)
        L += fx.glow_disc(h, w, cx, cy, 58 * p["glow"] / 2.5, amb, 0.42 * p["glow"] / 2.5)
        t = k / 4 if f == "idle" else k / 7
        L += fx.flame(h, w, cx, cy - 2, 26, 86, t=t, seed=3, intensity=1.35, speed=1.0)
        if f in ("idle", "charge"):
            L += fx.sparks(h, w, (cx, cy - 22), 9 if f == "idle" else 20, 0.55, (5, 22), (0, -1), gold, seed=seed, i=1.25, cone=0.85)
        if f == "charge":
            L += fx.ring(h, w, cx, cy, 52, 5, gold, 0.95)
            L += fx.starburst(h, w, cx, cy, 72, 6, amb, 0.85, seed=seed, taper=0.045)
        elif f == "fire1":
            L += fx.starburst(h, w, cx, cy - 8, 175, 10, amb, 1.35, seed=seed, taper=0.042)
            L += fx.ring(h, w, cx, cy, 74, 7, gold, 1.20) + fx.ring(h, w, cx, cy, 118, 9, amb, 0.75)
            L += fx.flame(h, w, cx, cy + 8, 44, 145, t=0.25, seed=5, intensity=1.55)
            L += fx.sparks(h, w, (cx, cy), 36, 0.95, (10, 48), (0, -1), gold, seed=seed, i=1.65, cone=0.85)
        elif f == "fire2":
            L += fx.flame(h, w, cx, cy - 10, 36, 175, t=0.55, seed=6, intensity=1.45, lean=0.0)
            L += fx.ring(h, w, cx, cy, 112, 10, amb, 0.85)
            L += fx.glow_disc(h, w, cx, cy - 150, 52, gold, 0.85) + fx.starburst(h, w, cx, cy - 150, 48, 6, gold, 1.15, seed=seed, taper=0.05)
            L += fx.sparks(h, w, (cx, cy), 28, 1.1, (8, 38), (0, -1), gold, seed=seed, i=1.4, cone=0.75)
        elif f == "fire3":
            L += fx.ring(h, w, cx, cy, 148, 12, amb, 0.55)
            L += fx.sparks(h, w, (cx, cy), 20, 0.9, (6, 30), (0, -1), amb, seed=seed, i=1.2, cone=0.9)
        elif f == "recover":
            L += fx.sparks(h, w, (cx, cy), 12, 0.75, (5, 22), (0, -1), amb, seed=seed, i=1.0, cone=1.0)
    else:  # crossbow
        green = (0.24, 1.0, 0.45)
        jade = (0.55, 1.0, 0.72)
        L += fx.glow_disc(h, w, cx, cy, 48 * p["glow"] / 2.5, green, 0.34)
        if f == "idle":
            L += fx.motes(h, w, 3 + k, 14, (cx - 210, cy - 35, cx + 210, cy + 65), green, 0.78, t=k / 4)
        elif f == "release":
            L += fx.starburst(h, w, cx, cy - 4, 138, 8, green, 1.45, seed=seed, taper=0.042)
            L += fx.ring(h, w, cx, cy, 52, 6.5, jade, 1.35) + fx.ring(h, w, cx, cy, 92, 8.0, green, 0.85)
            L += fx.lightning(h, w, (cx - 195, cy + 45), (cx + 195, cy + 45), seed=seed, color=green, i=1.25, width=1.8, branches=2)
            L += fx.sparks(h, w, (cx, cy), 32, 0.85, (8, 42), (0, -1), jade, seed=seed, i=1.55, cone=1.2)
            for s in (-1, 1):
                L += fx.glow_disc(h, w, cx + s * 195, cy + 52, 34, green, 0.85)
        elif f == "flex":
            L += fx.glow_disc(h, w, cx, cy - 4, 78, green, 0.72) + fx.ring(h, w, cx, cy, 82, 8, green, 0.65)
            L += fx.sparks(h, w, (cx, cy), 20, 0.9, (6, 30), (0, -1), green, seed=seed, i=1.25, cone=1.3)
        elif f == "settle":
            L += fx.sparks(h, w, (cx, cy), 10, 0.75, (5, 20), (0, -1), green, seed=seed, i=0.95, cone=1.2)
        elif f.startswith("reload"):
            L += fx.glow_disc(h, w, cx, cy + 28, 42, green, 0.55) + fx.ring(h, w, cx, cy + 16, 26 + k * 7, 5, green, 0.75)
        elif f == "cock":
            L += fx.starburst(h, w, cx, cy + 14, 64, 6, jade, 1.05, seed=seed, taper=0.048)
    return L


def fxpos_muzzle(p):
    return -0.68


def render_frame(args):
    name, i, p = args
    ms, fxpos, M = build_frame(name, p)
    lc = {"staff": (0.28, 0.62, 1.0), "wand": (1.0, 0.52, 0.16), "crossbow": (0.26, 1.0, 0.45)}[name]
    ls = lights(fxpos, lc, 0.55 * p["glow"] / 2.5)
    pm, g = render(ms, CAM, ls, W, H, ss=SS, env=ENV, exposure=1.02, ssao=0.82, ao_radius=0.11)
    cp = project(fxpos)
    if name == "crossbow":
        mz = tf(M, (0.0, 0.056, fxpos_muzzle(p)))
        cp = project(mz)
    L = bloom_layer(g, 0.78, 0.92) + fx_layer(name, p, cp, H, W)
    out = add_light(pm, L)
    xs = np.arange(W, dtype=np.float32); ef = np.clip(np.minimum(xs, W - 1 - xs) / 56.0, 0, 1); ef = ef * ef * (3 - 2 * ef)
    out = out * ef[None, :, None]
    return i, np.asarray(to_image(out)), len(ms), sum(m.tri_count for m in ms)


def make_sprites(names=("staff", "wand", "crossbow")):
    os.makedirs(OUT, exist_ok=True)
    meta_all = {}
    with Pool(2) as pool:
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
            # Check mass centre of idle frame 0 for QA visibility
            a0 = res[0][1][..., 3].astype(np.float32) / 255.0
            ys = np.arange(H)[:, None]
            cy_rel = float((a0 * ys).sum() / max(a0.sum(), 1e-5)) / H
            bot_cov = float(a0[-4:].sum())
            scx = {"staff": 0.61, "wand": 0.61, "crossbow": 0.60}[name]
            meta_all[name] = dict(file=f"weapon_{name}.png", frame_w=W, frame_h=H, cols=cols, rows=rows, anims=anims,
                                  triangles=res[0][3], anchor=[W // 2, H], screen_cx=scx)
            print(f"[{name}] {len(res)} frames, {res[0][3]:,} tris/frame, idle cy={cy_rel:.2f}, bot_px={bot_cov:.0f}, {time.time() - t0:.1f}s", flush=True)
    with open(os.path.join(OUT, "weapons.json"), "w") as f:
        json.dump(meta_all, f, indent=1)


# ---------------------------------------------------------------- VFX sheets
def make_fx_sheets():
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
    blue, amber, green = (0.28, 0.64, 1.0), (1.0, 0.56, 0.14), (0.26, 1.0, 0.45)
    fr = []
    for k in range(6):
        t = k / 5; r = 26 + 64 * t; a = 1.0 - 0.78 * t
        L = fx.starburst(S, S, c, c, r * 1.25, 10, blue, 1.9 * a, rot=k * 0.22, seed=k, taper=0.05) + fx.ring(S, S, c, c, r, 4.5 + 4 * t, (0.65, 0.90, 1.0), 1.6 * a)
        L += fx.glow_disc(S, S, c, c, 38 * (1.2 - t), blue, 1.15 * a) + fx.sparks(S, S, (c, c), 16, 0.9, (4, 20), (0, -1), blue, seed=k, i=1.5 * a, cone=2.0)
        fr.append(L)
    sheet("staff_impact", fr, [2, 2, 2, 3, 3, 3])
    fr = [fx.flame(S, S, c, c + 34, 20, 90, t=k / 4, seed=7, intensity=1.9, lean=0.0) + fx.starburst(S, S, c, c + 6, 36, 6, (1, 0.85, 0.45), 1.6, rot=k * 0.5, seed=k)
          + fx.glow_disc(S, S, c, c + 6, 36, amber, 1.2) for k in range(4)]
    sheet("wand_bolt", fr, [2, 2, 2, 2])
    fr = []
    for k in range(6):
        t = k / 5; a = 1 - 0.75 * t
        L = fx.flame(S, S, c, c + 40, 26 + 34 * t, 40 + 70 * t, t=t, seed=9, intensity=2.0 * a) + fx.starburst(S, S, c, c, 30 + 60 * t, 8, amber, 1.8 * a, rot=k, seed=k)
        L += fx.ring(S, S, c, c, 18 + 62 * t, 5.5, (1, 0.8, 0.4), 1.35 * a) + fx.sparks(S, S, (c, c), 18, 0.9, (4, 18), (0, -1), (1, 0.8, 0.4), seed=k, i=1.5 * a, cone=2.0)
        fr.append(L)
    sheet("wand_impact", fr, [2, 2, 2, 3, 3, 3])
    fr = [fx.glow_disc(S, S, c, c, 36, green, 1.45) + fx.starburst(S, S, c, c, 46, 4, (0.65, 1, 0.78), 1.5, rot=k * 0.4, seed=k)
          + fx.ring(S, S, c, c, 20 + 4 * k, 3, green, 1.1) for k in range(4)]
    sheet("bolt_flight", fr, [2, 2, 2, 2])
    fr = []
    for k in range(6):
        t = k / 5; a = 1 - 0.78 * t
        L = fx.starburst(S, S, c, c, 28 + 66 * t, 12, green, 1.8 * a, rot=k * 0.3, seed=k, taper=0.05) + fx.glow_disc(S, S, c, c, 44, green, 1.3 * a)
        L += fx.ring(S, S, c, c, 14 + 70 * t, 5, (0.75, 1, 0.82), 1.3 * a) + fx.lightning(S, S, (c, c), (c + 78 * math.cos(k), c + 78 * math.sin(k)), seed=k, color=green, i=1.4 * a, width=1.8)
        L += fx.sparks(S, S, (c, c), 18, 0.9, (4, 16), (0, -1), green, seed=k, i=1.5 * a, cone=2.0)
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
        local = CFG[name]["model"](p)[0]
        export_obj(local, os.path.join(OBJ, f"weapon_{name}.obj.gz"), f"weapon_{name}")
        if name == "crossbow":
            M2 = xf(mat_ry(-0.75), mat_rx(0.36)); eye, tgt, fov = (0, 0.22, 2.05), (0.02, 0.0, -0.08), 36
        else:
            M2 = xf(mat_ry(-0.7), mat_t(0, -0.28 if name == "staff" else -0.18, 0)); eye, tgt, fov = (0, 0.18, 1.92 if name == "staff" else 1.28), (0, 0.18, 0), 36
        bm = place(local, M2)
        cam = dict(eye=eye, target=tgt, fov=fov)
        pm, g = render(bm, cam, lights(None), 640, 800, ss=2, env=ENV, ssao=0.82, ao_radius=0.11)
        out = add_light(pm, bloom_layer(g, 0.9, 1.1))
        tiles.append((name, to_image(out), sum(m.tri_count for m in bm)))
    sheet = Image.new("RGB", (1920, 860), (20, 18, 28)); d = ImageDraw.Draw(sheet)
    for i, (n, im, tri) in enumerate(tiles):
        bg = Image.new("RGBA", im.size, (32, 30, 44, 255)); bg.alpha_composite(im)
        sheet.paste(bg.convert("RGB"), (i * 640, 60))
        d.text((i * 640 + 16, 20), f"weapon_{n}.obj  |  {tri:,} tris  |  PBR: albedo / rough / metal / normal / emissive", fill=(244, 214, 142))
    d.text((16, 836), "FORSAKEN KINGDOM (v0.00.00.00.4) | MBSE CG FOUNDRY - High-Poly 3D Base Models of Equipped Weapons (dev resource)", fill=(190, 196, 215))
    sheet.save(os.path.join(PREV, "14_model_weapons_3d_base.png"), optimize=True)
    print("beauty + obj done")


def sheet_preview():
    meta = json.load(open(os.path.join(OUT, "weapons.json")))
    th = 240; tw = int(th * W / H)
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
    cols = 4
    total_rows = sum((len(f) + cols - 1) // cols for _, f in rows)
    sh = Image.new("RGB", (cols * tw, total_rows * th), (24, 22, 34)); y = 0; d = ImageDraw.Draw(sh)
    for name, frames in rows:
        for i, fr in enumerate(frames):
            bg = Image.new("RGBA", fr.size, (44, 40, 58, 255)); bg.alpha_composite(fr)
            x = (i % cols) * tw; yy = y + (i // cols) * th
            sh.paste(bg.convert("RGB"), (x, yy))
            d.text((x + 8, yy + 6), f"{name} #{i}", fill=(244, 214, 142))
        y += ((len(frames) + cols - 1) // cols) * th
    sh.save(os.path.join(PREV, "15_weapon_sprite_frames.png"), optimize=True)


if __name__ == "__main__":
    args = sys.argv[1:] or ["sprites", "fx", "beauty"]
    if "sprites" in args: make_sprites()
    if "fx" in args: make_fx_sheets()
    if "beauty" in args: export_and_beauty()
    if "sheet" in args or "sprites" in args: sheet_preview()
