"""
MBSE CG Foundry - vfx2d: procedural HDR VFX layers composited over baked 3D renders:
turbulent flames (domain-warped fractal noise through a blackbody ramp), arc-lightning (midpoint displacement),
sparks / embers, star-burst flares, shock rings. All layers are float HDR (HxWx3) to be added with gfx3d.add_light.
"""
from __future__ import annotations
import math, random
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from gfx3d import noise2d, ramp, blur

RAMPS = {
    "fire":  [(0, (0, 0, 0)), (0.22, (0.50, 0.04, 0.0)), (0.48, (1.0, 0.32, 0.02)), (0.74, (1.0, 0.74, 0.18)), (1.0, (1.0, 0.97, 0.78))],
    "blue":  [(0, (0, 0, 0)), (0.22, (0.02, 0.08, 0.50)), (0.48, (0.08, 0.40, 1.0)), (0.74, (0.45, 0.8, 1.0)), (1.0, (0.92, 0.98, 1.0))],
    "green": [(0, (0, 0, 0)), (0.22, (0.02, 0.30, 0.06)), (0.48, (0.10, 0.85, 0.20)), (0.74, (0.55, 1.0, 0.45)), (1.0, (0.92, 1.0, 0.85))],
    "amber": [(0, (0, 0, 0)), (0.22, (0.45, 0.10, 0.0)), (0.48, (1.0, 0.45, 0.05)), (0.74, (1.0, 0.85, 0.35)), (1.0, (1.0, 1.0, 0.85))],
}
_NZ = {}


def _nz(seed):
    if seed not in _NZ:
        _NZ[seed] = noise2d(512, 512, seed, 6, (3, 3))
    return _NZ[seed]


def _coords(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx, yy


def flame(h, w, cx, base_y, fw, fh, t=0.0, seed=1, turb=0.9, rampname="fire", intensity=1.6, speed=1.0, lean=0.0):
    """Turbulent flame tongue. cx/base_y in px, fw = half width, fh = height in px, t = animation phase 0..1 (loops)."""
    xx, yy = _coords(h, w)
    vn = (base_y - yy) / fh
    xn = (xx - cx - lean * np.clip(vn, 0, 1) ** 2 * fw) / fw
    N = _nz(seed)
    ph = t * 512.0 * speed
    def samp(sx, sy):
        return ndi.map_coordinates(N, [(sy % 512), (sx % 512)], order=1, mode="grid-wrap")
    n1 = samp(xx * 0.55 + 13, yy * 0.55 + ph)
    n2 = samp(xx * 1.3 + 91, yy * 1.3 + ph * 1.7)
    n = 0.65 * n1 + 0.35 * n2
    heat = 1.0 - np.abs(xn) * (0.9 + vn * 1.3) - np.clip(vn, 0, None) * 0.95 + (n - 0.5) * turb * (0.5 + np.clip(vn, 0, 1) * 2.2)
    heat = np.clip(heat, 0, 1) * (vn > -0.04) * np.clip(1 + vn * 6, 0, 1)
    heat = heat ** 0.85
    return ramp(heat, RAMPS[rampname]) * (heat[..., None] ** 0.6) * intensity


def glow_disc(h, w, cx, cy, r, color, i=1.0, pw=1.6):
    xx, yy = _coords(h, w)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    k = np.exp(-(d ** pw) * 3.0)
    return k[..., None] * np.asarray(color, np.float32) * i


def ring(h, w, cx, cy, r, thick, color, i=1.0):
    xx, yy = _coords(h, w)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    k = np.exp(-(((d - r) / thick) ** 2))
    return k[..., None] * np.asarray(color, np.float32) * i


def _draw_layer(h, w, drawfn, glow_sigma, ss=2):
    im = Image.new("L", (w * ss, h * ss), 0); d = ImageDraw.Draw(im)
    drawfn(d, ss)
    a = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255.0
    return a, blur(np.repeat(a[..., None], 3, -1), glow_sigma)[..., 0]


def sparks(h, w, origin, n=24, spread=1.0, length=(8, 40), direction=(0, -1), color=(1.0, 0.8, 0.35), seed=1, i=1.8, width=1.6, cone=1.0):
    rng = random.Random(seed)
    ox, oy = origin; dx0, dy0 = direction
    ang0 = math.atan2(dy0, dx0)
    def dr(d, ss):
        for _ in range(n):
            a = ang0 + rng.uniform(-cone, cone) * math.pi * 0.5
            dist = rng.uniform(0.15, 1.0) * spread * min(h, w) * 0.5
            L = rng.uniform(*length)
            x0 = ox + math.cos(a) * dist; y0 = oy + math.sin(a) * dist
            d.line([(x0 * ss, y0 * ss), ((x0 + math.cos(a) * L) * ss, (y0 + math.sin(a) * L) * ss)], fill=255, width=max(1, int(width * ss * rng.uniform(0.6, 1.2))))
    core, glow = _draw_layer(h, w, dr, 2.2)
    c = np.asarray(color, np.float32)
    return (core[..., None] * (c * 0.85 + 0.25) + glow[..., None] * c * 1.3) * i


def lightning(h, w, p0, p1, seed=1, color=(0.45, 0.75, 1.0), i=2.0, width=2.0, jag=0.16, branches=3, depth=6):
    rng = random.Random(seed)
    segs = []
    def bolt(a, b, off, lvl, wscale):
        pts = [a, b]
        for _ in range(depth):
            new = [pts[0]]
            for k in range(len(pts) - 1):
                (x0, y0), (x1, y1) = pts[k], pts[k + 1]
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                L = math.hypot(x1 - x0, y1 - y0) + 1e-6
                nx, ny = -(y1 - y0) / L, (x1 - x0) / L
                o = rng.uniform(-1, 1) * off * L
                new.append((mx + nx * o, my + ny * o)); new.append(pts[k + 1])
            pts = new; off *= 0.62
        segs.append((pts, wscale))
        return pts
    main = bolt(p0, p1, jag, 0, 1.0)
    for _ in range(branches):
        s = rng.randint(len(main) // 5, len(main) * 4 // 5); a = main[s]
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) + rng.uniform(-1.1, 1.1)
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * rng.uniform(0.18, 0.42)
        bolt(a, (a[0] + math.cos(ang) * L, a[1] + math.sin(ang) * L), jag * 1.3, 1, 0.55)
    def dr(d, ss):
        for pts, ws in segs:
            d.line([(x * ss, y * ss) for x, y in pts], fill=255, width=max(1, int(width * ss * ws)), joint="curve")
    core, glow = _draw_layer(h, w, dr, 3.5)
    c = np.asarray(color, np.float32)
    return (core[..., None] * (c * 0.6 + 0.5) + glow[..., None] * c * 1.5) * i


def starburst(h, w, cx, cy, r, rays=8, color=(1.0, 0.7, 0.25), i=2.0, rot=0.0, seed=1, taper=0.07):
    rng = random.Random(seed)
    def dr(d, ss):
        for k in range(rays):
            a = rot + k / rays * 2 * math.pi + rng.uniform(-0.08, 0.08)
            L = r * (1.0 if k % 2 == 0 else 0.55) * rng.uniform(0.8, 1.1)
            tw = r * taper
            pts = [(cx + math.cos(a + math.pi / 2) * tw, cy + math.sin(a + math.pi / 2) * tw),
                   (cx + math.cos(a) * L, cy + math.sin(a) * L),
                   (cx + math.cos(a - math.pi / 2) * tw, cy + math.sin(a - math.pi / 2) * tw)]
            d.polygon([(x * ss, y * ss) for x, y in pts], fill=255)
    core, glow = _draw_layer(h, w, dr, max(2.0, r * 0.09))
    c = np.asarray(color, np.float32)
    return (core[..., None] * (c * 0.8 + 0.3) + glow[..., None] * c * 1.3) * i + glow_disc(h, w, cx, cy, r * 0.42, c, i * 0.6)


def motes(h, w, rng_seed, n, box, color=(0.6, 0.8, 1.0), i=1.0, size=(1.0, 2.6), t=0.0):
    rng = random.Random(rng_seed)
    x0, y0, x1, y1 = box
    def dr(d, ss):
        for _ in range(n):
            px = rng.uniform(x0, x1); py = rng.uniform(y0, y1) - t * rng.uniform(20, 60)
            py = y0 + (py - y0) % max(1, (y1 - y0))
            r = rng.uniform(*size)
            d.ellipse([(px - r) * ss, (py - r) * ss, (px + r) * ss, (py + r) * ss], fill=int(rng.uniform(120, 255)))
    core, glow = _draw_layer(h, w, dr, 3.0)
    c = np.asarray(color, np.float32)
    return (core[..., None] * c + glow[..., None] * c * 1.2) * i
