"""
MBSE CG Foundry - matlib: procedural PBR material library (albedo / roughness / metalness / height->normal / emission).
All maps are tileable, 512x512, authored from scratch with fractal noise, cellular fields and vector-drawn rune glyphs
(PIL vector strokes drawn at 4x and Lanczos-resolved).
"""
from __future__ import annotations
import math, random
import numpy as np
from PIL import Image, ImageDraw
from gfx3d import Material, noise2d, ridged, cellular, lerp_color, ramp, norm01

TS = 512


def rune_mask(h=TS, w=TS, rows=2, cols=9, seed=0, band=(0.30, 0.70)):
    """Vector-drawn angular rune glyphs (futhark-like) in horizontal bands - tileable around u."""
    ss = 4
    im = Image.new("L", (w * ss, h * ss), 0); d = ImageDraw.Draw(im); rng = random.Random(seed)
    for r in range(rows):
        for c in range(cols):
            cx = (c + 0.5) / cols * w * ss
            cy = (band[0] + (r + 0.5) / rows * (band[1] - band[0])) * h * ss
            gw = w * ss / cols * 0.30; gh = h * ss * (band[1] - band[0]) / rows * 0.36
            lw = max(2, int(gw * 0.26))
            d.line([(cx, cy - gh), (cx, cy + gh)], fill=255, width=lw)
            for _ in range(rng.randint(2, 4)):
                y0 = rng.uniform(-gh, gh); sgn = rng.choice([-1, 1])
                d.line([(cx, cy + y0), (cx + sgn * gw, cy + y0 + rng.uniform(-0.9, 0.9) * gh * 0.8)], fill=255, width=lw)
    im = im.resize((w, h), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def oak(name="oak", seed=1, dark=(0.13, 0.065, 0.03), light=(0.42, 0.24, 0.11), runes=None, rune_col=(0.3, 0.7, 1.0), rune_i=0.0,
        rough=0.52, uv=(1, 1)):
    g = noise2d(TS, TS, seed, 5, (2, 44))
    rings = 0.5 + 0.5 * np.sin((np.arange(TS)[None, :] / TS * 22 + g * 4.0) * 2 * math.pi)
    pores = noise2d(TS, TS, seed + 1, 3, (40, 200))
    t = 0.55 * g + 0.45 * rings
    alb = lerp_color(t, dark, light) * (0.86 + 0.28 * pores)[..., None]
    h = 0.5 * rings + 0.35 * g + 0.15 * pores
    emis = None
    if runes is not None:
        m = rune_mask(seed=runes)
        alb = alb * (1 - 0.65 * m)[..., None]; h = h - 0.9 * m
        emis = m[..., None] * np.asarray(rune_col, np.float32)
    return Material(name, alb.astype(np.float32), rough=(rough + 0.25 * (1 - g)).astype(np.float32), height=h,
                    nstr=1.5, emis=emis, emis_i=rune_i, uv=uv, rim=0.15)


def metal(name, color, rough=0.32, seed=3, dent=0.5, patina=None, runes=None, rune_col=(0.3, 0.7, 1.0), rune_i=0.0,
          scratch=0.5, uv=(1, 1), metalness=1.0):
    cel = cellular(TS, TS, 9, seed)
    fine = noise2d(TS, TS, seed + 1, 4, (6, 6))
    scr = noise2d(TS, TS, seed + 2, 3, (2, 150))
    h = 0.55 * (1 - cel) ** 0.8 * dent + 0.25 * fine + scratch * 0.2 * scr
    alb = np.asarray(color, np.float32)[None, None, :] * (0.78 + 0.34 * fine)[..., None]
    if patina is not None:
        low = np.clip(1 - h * 1.6, 0, 1) * noise2d(TS, TS, seed + 4, 4, (5, 5))
        alb = alb * (1 - low[..., None] * 0.7) + np.asarray(patina, np.float32) * (low[..., None] * 0.7)
    emis = None
    if runes is not None:
        m = rune_mask(seed=runes, cols=11)
        alb = alb * (1 - 0.7 * m)[..., None]; h = h - m
        emis = m[..., None] * np.asarray(rune_col, np.float32)
    r = np.clip(rough + 0.28 * scr - 0.1 * (1 - fine) + 0.1 * (1 - cel), 0.08, 0.9)
    return Material(name, alb.astype(np.float32), rough=r.astype(np.float32), metal=metalness, height=h, nstr=1.2,
                    emis=emis, emis_i=rune_i, uv=uv, rim=0.12)


def leather(name, color, seed=5, rough=0.62, uv=(2, 2), stitch=False):
    cel = cellular(TS, TS, 40, seed)
    crease = ridged(TS, TS, seed + 1, 4, (6, 6))
    h = (1 - cel) * 0.6 + crease * 0.4
    mott = noise2d(TS, TS, seed + 2, 5, (4, 4))
    alb = np.asarray(color, np.float32)[None, None, :] * (0.62 + 0.55 * mott)[..., None] * (0.82 + 0.3 * (1 - cel))[..., None]
    return Material(name, alb.astype(np.float32), rough=rough, height=h, nstr=1.9, uv=uv, spec=0.55, rim=0.1, wrap=0.3)


def cloth(name, color, seed=6, uv=(6, 6)):
    x = np.arange(TS)[None, :] / TS; y = np.arange(TS)[:, None] / TS
    weave = 0.5 + 0.25 * np.sin(x * 2 * math.pi * 48) + 0.25 * np.sin(y * 2 * math.pi * 48 + 1.0)
    n = noise2d(TS, TS, seed, 5, (4, 4))
    alb = np.asarray(color, np.float32)[None, None, :] * (0.55 + 0.7 * n * weave)[..., None]
    return Material(name, alb.astype(np.float32), rough=0.9, height=weave, nstr=1.0, uv=uv, spec=0.15, wrap=0.4, rim=0.05)


def rock(name="rock", seed=7, base=(0.30, 0.27, 0.24), moss=(0.15, 0.27, 0.10), uv=(2, 2)):
    big = ridged(TS, TS, seed, 6, (3, 3)); fine = noise2d(TS, TS, seed + 1, 5, (10, 10))
    h = 0.7 * big + 0.3 * fine
    low = np.clip(1.15 - h * 1.7, 0, 1) * noise2d(TS, TS, seed + 2, 4, (4, 4))
    alb = lerp_color(fine, np.asarray(base) * 0.55, np.asarray(base) * 1.25)
    alb = alb * (1 - low[..., None] * 0.55) + np.asarray(moss, np.float32) * (low[..., None] * 0.55)
    return Material(name, alb.astype(np.float32), rough=0.88, height=h, nstr=2.4, uv=uv, spec=0.35, wrap=0.3)


def crystal(name, color, i=2.0, seed=9, uv=(1, 1)):
    sw = noise2d(TS, TS, seed, 5, (3, 3)); fil = ridged(TS, TS, seed + 1, 4, (4, 4))
    em = np.asarray(color, np.float32)[None, None, :] * (0.35 + 0.9 * sw * fil + 0.35 * fil)[..., None]
    alb = np.asarray(color, np.float32)[None, None, :] * 0.10 * (0.5 + sw[..., None])
    return Material(name, alb.astype(np.float32), rough=0.07, height=fil * 0.5, nstr=0.7, emis=em.astype(np.float32),
                    emis_i=i, uv=uv, rim=1.4, spec=1.6, wrap=0.4)


def wax(name="wax", color=(0.85, 0.78, 0.6)):
    return Material(name, color, rough=0.45, height=noise2d(TS, TS, 12, 4, (3, 8)), nstr=0.6, wrap=0.6, spec=0.5)


def skin_glove(name="glove", color=(0.075, 0.055, 0.05), seed=15):
    return leather(name, color, seed=seed, rough=0.5, uv=(3, 3))


def flame_core(name, color=(1.0, 0.55, 0.12), i=2.2):
    return Material(name, (0.02, 0.02, 0.02), rough=0.5, emis=color, emis_i=i)
