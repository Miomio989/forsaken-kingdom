"""
MBSE CG Foundry - Complete AAA Painterly PBR Texture Overhaul (v0.00.00.00.3 - Master Pass 2).
Rebuilds all 29 architectural, floor, liquid, banner, portcullis, and panoramic skybox
textures from scratch using 1024x1024 -> 512x512 supersampled sculpted heightmaps,
high-frequency chiseled rock facets, chipped irregular mortar, hammered steel micro-relief,
Cook-Torrance GGX PBR lighting, multi-radius cavity AO, and painterly brushwork.

Calibrated to match the tonal depth, micro-surface richness, and dark-fantasy gravitas
of the 8 sculpted hero reliefs and MBSE studio visual references.
"""
from __future__ import annotations
import math, os, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEX_DIR = os.path.join(ROOT, "assets", "textures")
PREV_DIR = os.path.join(ROOT, "visual-preview")
os.makedirs(TEX_DIR, exist_ok=True)
os.makedirs(PREV_DIR, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg_shader import (
    periodic_value_noise, periodic_fbm, periodic_worley, ridged_fbm, domain_warp
)

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# =============================================================================
# CORE SCULPTED ROCK / METAL / PBR SHADING HELPERS (100% SEAMLESS WRAP)
# =============================================================================
def wrap_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    if a.ndim == 3:
        return np.stack([ndi.gaussian_filter(a[..., c], sigma, mode="wrap") for c in range(a.shape[2])], axis=-1)
    return ndi.gaussian_filter(a, sigma, mode="wrap")


def norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(a)), float(np.max(a))
    if hi - lo < 1e-7:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-7), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def rock_micro_detail(S: int, seed: int = 1):
    """
    High-frequency chiseled quarry rock relief:
      - macro strata & cleavage planes
      - jagged Worley micro-facets
      - fine pitted stone grain (up to freq 128)
      - sharp dark hairline fractures
    Returns (relief_height [-0.5..+0.5], grit [0..1], cracks [0..1]).
    """
    macro = periodic_fbm(S, S, 6, 5, seed=seed)
    mid = ridged_fbm(S, S, 12, 5, seed=seed + 11)
    fine = periodic_fbm(S, S, 36, 4, seed=seed + 23)
    grit = periodic_value_noise(S, S, 128, 128, seed=seed + 37) * 0.55 + periodic_value_noise(S, S, 256, 256, seed=seed + 41) * 0.45
    f1, f2, edge, _ = periodic_worley(S, S, 18, 18, seed=seed + 53, jitter=0.92)
    facets = norm01(f2 - f1) * 0.5 + (1.0 - norm01(f1)) * 0.5
    cracks = smoothstep(0.74, 0.93, ridged_fbm(S, S, 7, 5, seed=seed + 67))
    relief = (macro - 0.5) * 0.44 + (mid - 0.5) * 0.30 + (facets - 0.5) * 0.24 + (fine - 0.5) * 0.20 + (grit - 0.5) * 0.14 - cracks * 0.26
    return relief.astype(np.float32), norm01(0.45 * macro + 0.30 * fine + 0.25 * grit), cracks.astype(np.float32)


def painterly_brush_field(h: int, w: int, seed: int = 10) -> np.ndarray:
    b1 = periodic_fbm(h, w, base_freq=10, octaves=4, seed=seed, aniso_x=2.2, aniso_y=0.75)
    b2 = periodic_fbm(h, w, base_freq=18, octaves=4, seed=seed + 31, aniso_x=0.75, aniso_y=2.2)
    return norm01(0.55 * b1 + 0.45 * b2)


def shade_pbr_mbse(
    albedo: np.ndarray,
    height: np.ndarray,
    rough: np.ndarray | float = 0.58,
    metal: np.ndarray | float = 0.0,
    normal_strength: float = 9.5,
    ao_strength: float = 0.72,
    key_dir: tuple[float, float, float] = (-0.54, -0.60, 0.59),
    fill_dir: tuple[float, float, float] = (0.64, 0.30, 0.70),
    emis: np.ndarray | None = None,
    brush_seed: int = 42,
    brush_amt: float = 0.08,
    sat_boost: float = 1.14,
    edge_boost: float = 0.28,
) -> np.ndarray:
    """Cook-Torrance GGX PBR + multi-scale cavity AO + chiseled micro-normals + crisp highlight wear."""
    H, W = height.shape
    h_f = height.astype(np.float32)
    alb = np.clip(albedo.astype(np.float32), 0.0, 1.0)
    rgh = np.clip(np.broadcast_to(np.asarray(rough, np.float32), (H, W)), 0.08, 0.96)
    met = np.clip(np.broadcast_to(np.asarray(metal, np.float32), (H, W)), 0.0, 1.0)

    # Dual-scale normals: broad sculpted slope + crisp high-frequency micro-chisel relief
    h_sm = wrap_blur(h_f, 1.1)
    gx_b = (np.roll(h_sm, -1, axis=1) - np.roll(h_sm, 1, axis=1)) * 0.5 * normal_strength
    gy_b = (np.roll(h_sm, -1, axis=0) - np.roll(h_sm, 1, axis=0)) * 0.5 * normal_strength
    gx_m = (np.roll(h_f, -1, axis=1) - np.roll(h_f, 1, axis=1)) * 0.5 * (normal_strength * 0.85)
    gy_m = (np.roll(h_f, -1, axis=0) - np.roll(h_f, 1, axis=0)) * 0.5 * (normal_strength * 0.85)
    nx = -(gx_b + gx_m)
    ny = -(gy_b + gy_m)
    nz = np.ones_like(h_f)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    # Multi-radius Ambient Occlusion (deep stone crevices & sharp micro-pits)
    ao_micro = np.clip(wrap_blur(h_f, 1.8) - h_f, 0.0, 1.0)
    ao_small = np.clip(wrap_blur(h_f, 5.5) - h_f, 0.0, 1.0)
    ao_med = np.clip(wrap_blur(h_f, 16.0) - h_f, 0.0, 1.0)
    ao = np.clip(1.0 - (ao_micro * 2.2 + ao_small * 1.45 + ao_med * 0.95) * ao_strength, 0.16, 1.0)

    # Sharp convex ridge wear (stone chips, hammered metal edge catchlights)
    convex = np.clip(h_f - wrap_blur(h_f, 3.0), 0.0, 1.0)
    edge_wear = smoothstep(0.015, 0.16, convex)

    def eval_light(ldir, lcol, inten):
        lx, ly, lz = ldir
        ll = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / ll, ly / ll, lz / ll
        ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        wrap_d = np.clip((nx * lx + ny * ly + nz * lz + 0.22) / 1.22, 0.0, 1.0)
        hx, hy, hz = lx, ly, lz + 1.0
        hl = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hl, hy / hl, hz / hl
        ndoth = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)
        ndotv = np.clip(nz, 0.05, 1.0)
        vdoth = max(0.05, hz)
        a2 = (rgh * rgh) ** 2
        denom = (ndoth * ndoth * (a2 - 1.0) + 1.0)
        D = a2 / (math.pi * denom * denom + 1e-6)
        k = ((rgh + 1.0) ** 2) * 0.125
        G = (ndotv / (ndotv * (1.0 - k) + k)) * (ndotl / (ndotl * (1.0 - k) + k + 1e-6))
        F0 = 0.04 * (1.0 - met)[..., None] + alb * met[..., None]
        F = F0 + (1.0 - F0) * ((1.0 - vdoth) ** 5)
        spec = ((D * G) / (4.0 * ndotv * np.maximum(ndotl, 0.05) + 1e-4))[..., None] * F * ndotl[..., None]
        diff = alb * (1.0 - met)[..., None] * wrap_d[..., None]
        return (diff * 0.95 + spec * 0.92) * np.asarray(lcol, np.float32)[None, None, :] * inten

    amb_col = np.array([0.26, 0.28, 0.35], np.float32)[None, None, :]
    col = alb * (1.0 - met * 0.55)[..., None] * amb_col * (ao[..., None] ** 1.25)
    col += eval_light(key_dir, (1.00, 0.90, 0.76), 1.15) * (0.28 + 0.72 * ao[..., None])
    col += eval_light(fill_dir, (0.52, 0.65, 0.94), 0.38) * ao[..., None]

    # Chiseled edge catchlight
    edge_col = alb * 0.72 + np.array([0.34, 0.31, 0.26], np.float32) * (0.45 + 0.55 * met[..., None])
    col += edge_wear[..., None] * edge_col * edge_boost * (0.35 + 0.65 * ao[..., None])

    if brush_amt > 0:
        bf = painterly_brush_field(H, W, seed=brush_seed)
        col *= (1.0 + (bf - 0.5) * brush_amt * 2.0)[..., None]

    if emis is not None:
        col += emis.astype(np.float32)

    col = np.clip(col, 0.0, 5.0)
    col = (col * (2.35 * col + 0.06)) / (col * (2.10 * col + 0.64) + 0.08)
    lum = (col @ LUMA)[..., None]
    col = np.clip(lum + (col - lum) * sat_boost, 0.0, 1.0)
    col = np.clip(col * 0.76 + (col * col * (3.0 - 2.0 * col)) * 0.24, 0.0, 1.0)
    return col


def save_tex(rgb: np.ndarray, name: str, alpha: np.ndarray | None = None, size: tuple[int, int] = (512, 512)):
    if alpha is not None:
        arr = np.concatenate([np.clip(rgb, 0, 1), np.clip(alpha[..., None], 0, 1)], axis=-1)
        im = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGBA")
    else:
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")
    if im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    if alpha is None:
        im = im.filter(ImageFilter.UnsharpMask(radius=0.95, percent=68, threshold=2))
    out_p = os.path.join(TEX_DIR, f"{name}.png")
    im.save(out_p, "PNG", optimize=True)
    return out_p


def brick_layout(S: int, rows: int, cols: int, seed: int = 1, mortar_px: float = 6.5,
                 stagger: bool = True, bevel_px: float = 10.0, row_heights: list[float] | None = None,
                 chip_amp: float = 11.0):
    """Hand-hewn medieval masonry with jagged chipped stone corners & realistic uneven mortar."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    # Two-frequency edge chipping (broad block waviness + sharp chipped stone nicks)
    wx = (periodic_fbm(S, S, 7, 4, seed=seed + 10) - 0.5) * chip_amp + (periodic_fbm(S, S, 24, 3, seed=seed + 11) - 0.5) * (chip_amp * 0.45)
    wy = (periodic_fbm(S, S, 7, 4, seed=seed + 20) - 0.5) * (chip_amp * 0.8) + (periodic_fbm(S, S, 24, 3, seed=seed + 21) - 0.5) * (chip_amp * 0.40)
    xw = (xx + wx) % S
    yw = (yy + wy) % S

    if row_heights is None:
        rh = np.full(rows, S / rows, dtype=np.float32)
    else:
        rh = np.asarray(row_heights, dtype=np.float32)
        rh = rh / rh.sum() * S
    edges_y = np.concatenate([[0.0], np.cumsum(rh)])
    row_idx = np.clip(np.searchsorted(edges_y[1:], yw, side="right"), 0, rows - 1)
    y0 = edges_y[row_idx]
    y1 = edges_y[row_idx + 1]
    dy = np.minimum(yw - y0, y1 - yw)

    col_w = S / cols
    row_off = np.array([(r % 2) * 0.5 * col_w + (rng.random() - 0.5) * col_w * 0.18 if stagger else 0.0 for r in range(rows)], np.float32)
    xs_row = (xw + row_off[row_idx]) % S
    col_idx = np.floor(xs_row / col_w).astype(np.int32) % cols
    x_in = xs_row - col_idx * col_w
    dx = np.minimum(x_in, col_w - x_in)

    # Slight corner rounding/chipping
    dist = np.minimum(dx, dy) - 0.14 * np.exp(-np.hypot(dx, dy) / 14.0) * 10.0
    mortar = 1.0 - smoothstep(mortar_px * 0.4, mortar_px * 1.1, dist)
    bevel = smoothstep(mortar_px * 0.65, mortar_px + bevel_px, dist)

    cid_lut = rng.random((rows, cols)).astype(np.float32)
    cid = cid_lut[row_idx, col_idx]
    # Per-block slight random face slope (authentic hand-set stones!)
    tx = (rng.random((rows, cols)).astype(np.float32) - 0.5) * 0.12
    ty = (rng.random((rows, cols)).astype(np.float32) - 0.5) * 0.12
    u_loc = x_in / col_w - 0.5
    v_loc = (yw - y0) / (y1 - y0 + 1e-5) - 0.5
    slope = tx[row_idx, col_idx] * u_loc + ty[row_idx, col_idx] * v_loc

    h_stone = bevel * (0.68 + 0.16 * cid + slope)
    return np.clip(h_stone, 0.0, 1.0).astype(np.float32), mortar.astype(np.float32), cid, np.clip(dist / (bevel_px + mortar_px), 0, 1)


def forged_iron_maps(S: int, seed: int = 400):
    """Crisp hammered-steel relief + fine brushed grain + tight dark oxide scale (NO blurry cloud blotches!)."""
    f1, f2, edge, _ = periodic_worley(S, S, 20, 20, seed=seed, jitter=0.9)
    hammer = norm01(f1) * 0.55 + periodic_fbm(S, S, 16, 4, seed=seed + 7) * 0.45
    brush = periodic_fbm(S, S, 24, 4, seed=seed + 13, aniso_x=0.30, aniso_y=3.2)
    pitting = smoothstep(0.66, 0.90, periodic_fbm(S, S, 28, 4, seed=seed + 19))
    oxide_grain = periodic_fbm(S, S, 18, 5, seed=seed + 29)
    return hammer, brush, pitting, oxide_grain


# =============================================================================
# 1. CHISELED MASONRY, STONE & TIMBER WALLS (10 TEXTURES)
# =============================================================================
def build_wall_stone_ashlar():
    S = 1024
    rh = [1.04, 1.06, 1.00, 0.78, 1.00, 1.06, 1.06]
    h_b, mortar, cid, ed = brick_layout(S, 7, 4, seed=101, mortar_px=6.0, bevel_px=9.0, row_heights=rh, chip_amp=12.0)
    relief, grit, cracks = rock_micro_detail(S, seed=111)

    # Signature carved Gothic dentil/triglyph frieze band across course 3!
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    f_lo, f_hi = sum(rh[:3]) / sum(rh) * S, sum(rh[:4]) / sum(rh) * S
    in_frieze = smoothstep(f_lo - 4, f_lo + 6, yy) * (1.0 - smoothstep(f_hi - 6, f_hi + 4, yy))
    # Sculpted rectangular gothic slots (matches reference ashlar middle band!)
    slot_x = (xx / (S / 16.0)) % 1.0
    slot_y = (yy - f_lo) / max(1.0, (f_hi - f_lo))
    in_slot = smoothstep(0.18, 0.28, slot_x) * (1.0 - smoothstep(0.72, 0.82, slot_x)) * \
              smoothstep(0.24, 0.34, slot_y) * (1.0 - smoothstep(0.66, 0.76, slot_y))
    rail = (np.exp(-((yy - (f_lo + 9)) / 4.5) ** 2) + np.exp(-((yy - (f_hi - 9)) / 4.5) ** 2))

    h = h_b * 0.74 + relief * 0.32
    h = h * (1.0 - in_frieze * 0.45) + in_frieze * (0.64 + 0.16 * rail - 0.30 * in_slot + relief * 0.18)
    h = np.clip(h * (1.0 - mortar * 0.88), 0.0, 1.0)

    # Deep weathered castle granite (matches wall_guardian_statue & wall_gargoyle_relief tonal range!)
    c_slate = np.array([0.21, 0.23, 0.27], np.float32)
    c_warm = np.array([0.28, 0.265, 0.24], np.float32)
    c_dark = np.array([0.16, 0.175, 0.21], np.float32)
    stone = np.where(cid[..., None] < 0.35, c_dark, c_slate * (1.0 - cid[..., None]) + c_warm * cid[..., None])
    stone *= (0.62 + 0.76 * grit[..., None])
    # Rain streaking & weathered mineral grime
    streaks = periodic_fbm(S, S, 5, 5, seed=115, aniso_x=1.8, aniso_y=0.38)
    stone *= (0.72 + 0.42 * streaks[..., None])
    # Carved limestone contrast on frieze + darkened dentil slots
    frieze_c = np.array([0.32, 0.31, 0.30], np.float32) * (0.72 + 0.56 * grit[..., None]) * (1.0 - in_slot[..., None] * 0.62)
    alb = stone * (1.0 - in_frieze[..., None] * 0.72) + frieze_c * (in_frieze[..., None] * 0.72)
    # Dark gritty mortar & cracks
    alb = alb * (1.0 - mortar[..., None]) + np.array([0.055, 0.058, 0.068], np.float32) * mortar[..., None]
    alb *= (1.0 - cracks[..., None] * 0.45)

    rough = np.clip(0.76 - 0.18 * grit + 0.18 * mortar, 0.32, 0.96)
    lit = shade_pbr_mbse(alb, h, rough=rough, normal_strength=10.5, ao_strength=0.78, brush_seed=116, sat_boost=1.08, edge_boost=0.32)
    save_tex(lit, "wall_stone_ashlar")


def build_wall_cobble_dark():
    """Rough-hewn dark dungeon basalt & iron-stained cobble masonry (rich chiseled grit, zero cartoon motifs!)."""
    S = 1024
    rh = [1.05, 0.82, 1.16, 0.88, 1.12, 0.92, 1.08, 0.97]
    h_b, mortar, cid, _ = brick_layout(S, 8, 5, seed=201, mortar_px=7.5, bevel_px=9.0, row_heights=rh, chip_amp=14.0)
    relief, grit, cracks = rock_micro_detail(S, seed=211)
    oxide = smoothstep(0.55, 0.86, periodic_fbm(S, S, 10, 5, seed=215, aniso_x=1.6, aniso_y=0.5)) * (0.45 + 0.55 * grit)

    h = np.clip((h_b * 0.74 + relief * 0.36) * (1.0 - mortar * 0.90), 0.0, 1.0)
    c_basalt = np.array([0.14, 0.145, 0.17], np.float32)
    c_umber = np.array([0.23, 0.18, 0.14], np.float32)
    c_slate = np.array([0.19, 0.20, 0.21], np.float32)
    alb = np.where(cid[..., None] < 0.4, c_basalt, np.where(cid[..., None] > 0.72, c_umber, c_slate))
    alb *= (0.58 + 0.82 * grit[..., None])
    alb = alb * (1.0 - oxide[..., None] * 0.30) + np.array([0.26, 0.14, 0.08], np.float32) * (oxide[..., None] * 0.30)
    alb = alb * (1.0 - mortar[..., None]) + np.array([0.045, 0.048, 0.052], np.float32) * mortar[..., None]
    alb *= (1.0 - cracks[..., None] * 0.48)

    rough = np.clip(0.68 - 0.20 * grit + 0.22 * mortar, 0.26, 0.95)
    lit = shade_pbr_mbse(alb, h, rough=rough, normal_strength=11.0, ao_strength=0.80, brush_seed=216, sat_boost=1.12, edge_boost=0.30)
    save_tex(lit, "wall_cobble_dark")


def build_wall_mossy_stone():
    """Ancient weathered damp fortress stone encrusted with organic clumpy moss & lichen tufts."""
    S = 1024
    h_b, mortar, cid, ed = brick_layout(S, 7, 4, seed=301, mortar_px=8.0, bevel_px=9.5, chip_amp=14.0)
    relief, grit, cracks = rock_micro_detail(S, seed=311)

    # Organic clumpy creeping moss (irregular dense patches spilling over stone shoulders + deep crevices)
    moss_macro = domain_warp(periodic_fbm(S, S, 4, 5, seed=314), strength=34.0, freq=4, seed=315)
    moss_clump = periodic_fbm(S, S, 18, 5, seed=316)
    moss_fine = periodic_value_noise(S, S, 128, 128, seed=317)
    moss_score = moss_macro * 0.62 + moss_clump * 0.35 + mortar * 0.52 + (1.0 - ed) * 0.22 - 0.26
    moss_mask = smoothstep(0.32, 0.56, moss_score)

    h_st = np.clip((h_b * 0.74 + relief * 0.36) * (1.0 - mortar * 0.86), 0.0, 1.0)
    h_mo = np.clip(0.50 + 0.28 * moss_clump + 0.16 * moss_fine + 0.10 * moss_macro, 0.0, 1.0)
    h = h_st * (1.0 - moss_mask * 0.78) + h_mo * (moss_mask * 0.78)

    st_col = (np.array([0.19, 0.21, 0.20], np.float32) + np.array([0.09, 0.085, 0.07], np.float32) * cid[..., None]) * (0.60 + 0.78 * grit[..., None])
    st_col = st_col * (1.0 - mortar[..., None]) + np.array([0.055, 0.065, 0.05], np.float32) * mortar[..., None]
    st_col *= (1.0 - cracks[..., None] * 0.45)

    # Deep lush painterly forest-olive moss
    mt = np.clip(moss_clump * 0.55 + moss_fine * 0.35 + moss_macro * 0.25, 0.0, 1.0)[..., None]
    m_deep = np.array([0.045, 0.11, 0.032], np.float32)
    m_mid = np.array([0.13, 0.24, 0.065], np.float32)
    m_hi = np.array([0.28, 0.39, 0.11], np.float32)
    m_col = np.where(mt < 0.55, m_deep + (m_mid - m_deep) * (mt / 0.55), m_mid + (m_hi - m_mid) * ((mt - 0.55) / 0.45))

    alb = st_col * (1.0 - moss_mask[..., None]) + m_col * moss_mask[..., None]
    rough = np.clip(0.68 * (1.0 - moss_mask) + 0.92 * moss_mask, 0.32, 0.96)
    lit = shade_pbr_mbse(alb, h, rough=rough, normal_strength=10.8, ao_strength=0.78, brush_seed=318, sat_boost=1.14, edge_boost=0.28)
    save_tex(lit, "wall_mossy_stone")


def build_wall_iron_rivets_and_trident():
    """Heavy dark forged battleship-iron armor plating with tight seam rust, hammered dents & glowing arcane Trident."""
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    hammer, brush, pitting, ox_g = forged_iron_maps(S, seed=401)

    plate_x = np.abs(((xx % (S / 4)) - (S / 8))) / (S / 8)
    seam_v = smoothstep(0.93, 0.995, plate_x)
    seam_near = smoothstep(0.76, 0.98, plate_x)
    strap_y = np.minimum(np.abs(yy - S * 0.04), np.minimum(np.abs(yy - S * 0.50), np.abs(yy - S * 0.96)))
    strap = 1.0 - smoothstep(26.0, 32.0, strap_y)
    strap_bev = 1.0 - smoothstep(18.0, 31.0, strap_y)
    strap_edge = smoothstep(24.0, 32.0, strap_y) * (1.0 - smoothstep(32.0, 48.0, strap_y))

    # Crisp forged bolt/rivet domes + tight dark oxide ring around each bolt!
    riv = np.zeros((S, S), np.float32)
    riv_halo = np.zeros((S, S), np.float32)
    for cx in [i * (S / 4) for i in range(4)]:
        for off in (-18, 18):
            rx = (cx + off) % S
            for ry in np.linspace(S * 0.11, S * 0.89, 8):
                if abs(ry - S * 0.50) < 42:
                    continue
                dx = np.minimum(np.abs(xx - rx), S - np.abs(xx - rx))
                dy = np.minimum(np.abs(yy - ry), S - np.abs(yy - ry))
                d = np.sqrt(dx * dx + dy * dy)
                riv = np.maximum(riv, np.clip(1.0 - (d / 9.0) ** 2, 0.0, 1.0))
                riv_halo = np.maximum(riv_halo, smoothstep(18.0, 9.0, d))
    for ry in (S * 0.04, S * 0.50, S * 0.96):
        for rx in np.linspace(32, S - 32, 12):
            dx = np.minimum(np.abs(xx - rx), S - np.abs(xx - rx))
            dy = np.minimum(np.abs(yy - ry), S - np.abs(yy - ry))
            d = np.sqrt(dx * dx + dy * dy)
            riv = np.maximum(riv, np.clip(1.0 - (d / 8.5) ** 2, 0.0, 1.0))
            riv_halo = np.maximum(riv_halo, smoothstep(17.0, 8.5, d))

    # Realistic tight crevice rust ONLY along seams, strap edges, and rivet collars (NOT floating cloud blotches!)
    crevice_rust = smoothstep(0.32, 0.72, (seam_near * 0.65 + strap_edge * 0.85 + riv_halo * 0.60) * (0.45 + 0.75 * ox_g))

    h = 0.46 + 0.18 * strap_bev + 0.30 * riv - 0.30 * seam_v + (hammer - 0.5) * 0.14 + (brush - 0.5) * 0.06 - pitting * 0.08
    h = np.clip(h, 0.0, 1.0)

    # Dark gunmetal forged iron with crisp steel edges & warm dark oxide patina in crevices
    steel = np.array([0.21, 0.23, 0.28], np.float32) * (0.72 + 0.50 * hammer[..., None]) * (0.86 + 0.28 * brush[..., None])
    strap_c = np.array([0.26, 0.28, 0.33], np.float32) * (0.78 + 0.42 * brush[..., None])
    alb = steel * (1.0 - strap[..., None] * 0.55) + strap_c * (strap[..., None] * 0.55)
    alb = alb * (1.0 - crevice_rust[..., None] * 0.65) + np.array([0.29, 0.13, 0.055], np.float32) * (crevice_rust[..., None] * 0.65)
    alb = alb * (1.0 - riv[..., None] * 0.42) + np.array([0.56, 0.58, 0.62], np.float32) * (riv[..., None] * 0.42)
    alb *= (1.0 - seam_v[..., None] * 0.72)

    rough = np.clip(0.30 + 0.20 * (1.0 - hammer) + 0.45 * crevice_rust - 0.12 * riv, 0.14, 0.88)
    metal = np.clip(0.92 - 0.65 * crevice_rust, 0.25, 0.96)
    lit = shade_pbr_mbse(alb, h, rough=rough, metal=metal, normal_strength=8.8, ao_strength=0.68, brush_seed=404, sat_boost=1.08, edge_boost=0.35)
    save_tex(lit, "wall_iron_rivets")

    # wall_iron_trident: forged recessed gothic escutcheon + glowing sapphire trident crest
    im_e = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(im_e)
    dr.rounded_rectangle([S * 0.28, S * 0.26, S * 0.72, S * 0.74], radius=22, fill=135, outline=255, width=24)
    plaque = np.asarray(im_e.filter(ImageFilter.GaussianBlur(2.6)), np.float32) / 255.0

    im_t = Image.new("L", (S, S), 0)
    dt = ImageDraw.Draw(im_t)
    cx, cy = S // 2, S // 2
    dt.line([(cx, cy - 155), (cx, cy + 165)], fill=255, width=24)
    dt.polygon([(cx, cy - 196), (cx - 28, cy - 134), (cx + 28, cy - 134)], fill=255)
    for sgn in (-1, 1):
        dt.line([(cx, cy + 54), (cx + sgn * 84, cy + 36), (cx + sgn * 116, cy - 28), (cx + sgn * 112, cy - 130)], fill=255, width=22, joint="curve")
        dt.polygon([(cx + sgn * 112, cy - 174), (cx + sgn * 84, cy - 114), (cx + sgn * 138, cy - 114)], fill=255)
    dt.line([(cx - 58, cy + 106), (cx + 58, cy + 106)], fill=255, width=20)
    trid_core = np.asarray(im_t.filter(ImageFilter.GaussianBlur(2.0)), np.float32) / 255.0
    trid_glow = np.asarray(im_t.filter(ImageFilter.GaussianBlur(20.0)), np.float32) / 255.0

    in_plaque = smoothstep(0.30, 0.55, plaque)
    frame_rim = smoothstep(0.65, 0.92, plaque)
    h2 = h * (1.0 - in_plaque) + in_plaque * (0.36 + 0.42 * frame_rim + 0.22 * trid_core)
    alb2 = alb * (1.0 - in_plaque[..., None]) + np.array([0.08, 0.10, 0.16], np.float32) * (in_plaque[..., None] * (1.0 - frame_rim[..., None])) + np.array([0.48, 0.51, 0.58], np.float32) * frame_rim[..., None]
    alb2 = alb2 * (1.0 - trid_core[..., None]) + np.array([0.24, 0.65, 1.00], np.float32) * trid_core[..., None]
    emis = trid_core[..., None] * np.array([0.28, 0.72, 1.35], np.float32) + trid_glow[..., None] * np.array([0.10, 0.36, 0.78], np.float32)
    lit2 = shade_pbr_mbse(alb2, h2, rough=rough * (1.0 - 0.4 * trid_core), metal=metal, normal_strength=8.8, ao_strength=0.68, emis=emis, brush_seed=405, sat_boost=1.15, edge_boost=0.35)
    save_tex(lit2, "wall_iron_trident")


def wood_grain_maps(S: int, vertical: bool = True, seed: int = 500):
    an_x, an_y = (4.8, 0.52) if vertical else (0.52, 4.8)
    warp = periodic_fbm(S, S, 4, 4, seed=seed, aniso_x=an_x * 0.5, aniso_y=an_y * 0.5)
    coord = (np.arange(S)[None, :] / S) if vertical else (np.arange(S)[:, None] / S)
    rings = 0.5 + 0.5 * np.sin((coord * 30.0 + warp * 5.6) * math.tau)
    fibers = periodic_fbm(S, S, 20, 4, seed=seed + 13, aniso_x=an_x, aniso_y=an_y)
    splinter = periodic_value_noise(S, S, 160 if not vertical else 40, 40 if not vertical else 160, seed=seed + 29)
    return norm01(0.42 * rings + 0.35 * fibers + 0.13 * warp + 0.10 * splinter), fibers


def build_wood_textures():
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    g, fib = wood_grain_maps(S, vertical=True, seed=501)
    gh, fibh = wood_grain_maps(S, vertical=False, seed=511)

    # 1) wall_wood_planks
    n_planks = 6
    pw = S / n_planks
    p_idx = np.floor(xx / pw).astype(np.int32)
    px = xx - p_idx * pw
    seam = 1.0 - smoothstep(3.5, 10.5, np.minimum(px, pw - px))
    rng = np.random.default_rng(502)
    p_tone = rng.uniform(0.74, 1.16, n_planks).astype(np.float32)[p_idx]
    nails = np.zeros((S, S), np.float32)
    for i in range(n_planks):
        nx = (i + 0.5) * pw
        for ny in (S * 0.14, S * 0.54, S * 0.90):
            d = np.hypot(xx - nx, yy - ny)
            nails = np.maximum(nails, np.clip(1.0 - (d / 8.5) ** 2, 0, 1))
    h = np.clip(0.54 + 0.24 * g + 0.12 * fib - 0.48 * seam + 0.26 * nails, 0, 1)
    alb = (np.array([0.11, 0.055, 0.025], np.float32) + np.array([0.27, 0.145, 0.06], np.float32) * g[..., None]) * p_tone[..., None]
    alb = alb * (1.0 - seam[..., None] * 0.78)
    alb = alb * (1.0 - nails[..., None]) + np.array([0.48, 0.42, 0.34], np.float32) * nails[..., None]
    lit = shade_pbr_mbse(alb, h, rough=0.60 - 0.32 * nails, metal=nails * 0.88, normal_strength=7.8, ao_strength=0.68, brush_seed=503, sat_boost=1.14)
    save_tex(lit, "wall_wood_planks")

    # 2) flat_wood_planks
    h_b, seam_h, cid_h, _ = brick_layout(S, 8, 2, seed=512, mortar_px=5.0, bevel_px=8.0, stagger=True, chip_amp=4.0)
    h_fl = np.clip(h_b * 0.62 + 0.24 * gh + 0.12 * fibh, 0, 1) * (1.0 - seam_h * 0.88)
    alb_fl = (np.array([0.12, 0.062, 0.028], np.float32) + np.array([0.25, 0.14, 0.062], np.float32) * gh[..., None]) * (0.76 + 0.42 * cid_h[..., None])
    alb_fl *= (1.0 - seam_h[..., None] * 0.78)
    lit_fl = shade_pbr_mbse(alb_fl, h_fl, rough=0.56, normal_strength=7.4, ao_strength=0.66, brush_seed=513, sat_boost=1.14)
    save_tex(lit_fl, "flat_wood_planks")

    # 3) wall_wood_door (double oak castle gate with forged iron bands, bolts & antique bronze knockers)
    hammer, brush, _, ox_g = forged_iron_maps(S, seed=521)
    im_iron = Image.new("L", (S, S), 0)
    di = ImageDraw.Draw(im_iron)
    for by in (int(S * 0.19), int(S * 0.80)):
        di.rectangle([0, by - 40, S, by + 40], fill=215)
        for rx in np.linspace(56, S - 56, 10):
            di.ellipse([rx - 13, by - 13, rx + 13, by + 13], fill=255)
    di.rectangle([S // 2 - 14, 0, S // 2 + 14, S], fill=175)
    iron_m = np.asarray(im_iron.filter(ImageFilter.GaussianBlur(1.8)), np.float32) / 255.0
    iron_solid = smoothstep(0.35, 0.72, iron_m)

    im_ring = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(im_ring)
    for sx in (-1, 1):
        rcx, rcy = S // 2 + sx * 110, S // 2 + 18
        dr.ellipse([rcx - 54, rcy - 54, rcx + 54, rcy + 54], outline=255, width=18)
        dr.ellipse([rcx - 26, rcy - 78, rcx + 26, rcy - 26], fill=240)
    ring_m = np.asarray(im_ring.filter(ImageFilter.GaussianBlur(1.8)), np.float32) / 255.0
    ring_sh = np.roll(np.roll(wrap_blur(ring_m, 9.0), 14, axis=0), 10, axis=1)

    h_d = np.clip(h * (1.0 - iron_solid * 0.5) + iron_m * 0.44 + ring_m * 0.46, 0, 1)
    alb_d = alb * (1.0 - ring_sh[..., None] * 0.62)
    iron_tex = np.array([0.14, 0.15, 0.19], np.float32) * (0.74 + 0.48 * hammer[..., None])
    alb_d = alb_d * (1.0 - iron_solid[..., None]) + iron_tex * iron_solid[..., None]
    ring_solid = smoothstep(0.28, 0.62, ring_m)
    alb_d = alb_d * (1.0 - ring_solid[..., None]) + np.array([0.80, 0.58, 0.22], np.float32) * ring_solid[..., None]
    lit_d = shade_pbr_mbse(alb_d, h_d, rough=np.clip(0.60 * (1.0 - iron_solid) + 0.34 * iron_solid - 0.16 * ring_solid, 0.16, 0.85),
                           metal=np.clip(iron_solid * 0.88 + ring_solid * 0.94, 0.0, 0.95),
                           normal_strength=8.5, ao_strength=0.70, brush_seed=522, sat_boost=1.15)
    save_tex(lit_d, "wall_wood_door")

    # 4) wall_timber_plaster (rough aged stucco + weathered charred oak beams)
    relief_p, grit_p, cracks_p = rock_micro_detail(S, seed=531)
    im_bm = Image.new("L", (S, S), 0)
    db = ImageDraw.Draw(im_bm)
    bw = 54
    db.rectangle([0, 0, S, bw], fill=255); db.rectangle([0, S - bw, S, S], fill=255)
    db.rectangle([0, 0, bw, S], fill=255); db.rectangle([S - bw, 0, S, S], fill=255)
    db.rectangle([S // 2 - bw // 2, 0, S // 2 + bw // 2, S], fill=255)
    db.rectangle([0, S // 2 - bw // 2, S, S // 2 + bw // 2], fill=255)
    db.line([(bw, bw), (S // 2 - bw // 2, S // 2 - bw // 2)], fill=245, width=44)
    db.line([(S // 2 - bw // 2, bw), (bw, S // 2 - bw // 2)], fill=245, width=44)
    db.line([(S * 0.75, bw), (S * 0.75, S // 2 - bw // 2)], fill=245, width=38)
    db.line([(S // 2 + bw // 2, S * 0.25), (S - bw, S * 0.25)], fill=245, width=38)
    bm = np.asarray(im_bm.filter(ImageFilter.GaussianBlur(2.8)), np.float32) / 255.0
    bm_solid = smoothstep(0.35, 0.68, bm)

    stain = periodic_fbm(S, S, 4, 4, seed=533, aniso_x=1.6, aniso_y=0.4)
    plaster_col = np.array([0.40, 0.37, 0.32], np.float32) * (0.68 + 0.56 * grit_p[..., None]) * (0.76 + 0.36 * stain[..., None]) * (1.0 - cracks_p[..., None] * 0.35)
    wood_col = np.array([0.11, 0.058, 0.026], np.float32) + np.array([0.23, 0.13, 0.055], np.float32) * g[..., None]
    alb_tp = plaster_col * (1.0 - bm_solid[..., None]) + wood_col * bm_solid[..., None]
    h_tp = np.clip((0.32 + relief_p * 0.24) * (1.0 - bm_solid) + bm * (0.72 + 0.22 * g), 0, 1)
    lit_tp = shade_pbr_mbse(alb_tp, h_tp, rough=0.84 - 0.22 * bm_solid, normal_strength=8.8, ao_strength=0.72, brush_seed=534, sat_boost=1.10)
    save_tex(lit_tp, "wall_timber_plaster")

    # 5) wall_celtic_knot_wood (carved relief woodwork with deeper recessed shadow & gilded oak gleam)
    im_k = Image.new("L", (S, S), 0)
    dk = ImageDraw.Draw(im_k)
    dk.rectangle([0, 0, 92, S], fill=220); dk.rectangle([S - 92, 0, S, S], fill=220)
    for cy in (S // 4, 3 * S // 4):
        pts_a, pts_b = [], []
        for k in range(181):
            t = k / 180.0 * math.tau
            pts_a.append((S * 0.5 + S * 0.37 * math.sin(t), cy + S * 0.21 * math.sin(2.0 * t)))
            pts_b.append((S * 0.5 + S * 0.35 * math.cos(t), cy + S * 0.20 * math.sin(t)))
        dk.line(pts_b, fill=200, width=42, joint="curve")
        dk.line(pts_a, fill=255, width=46, joint="curve")
    knot = np.asarray(im_k.filter(ImageFilter.GaussianBlur(4.2)), np.float32) / 255.0
    knot_m = smoothstep(0.24, 0.62, knot)
    h_ck = np.clip(0.18 + 0.14 * fib + knot * 0.66 + (g - 0.5) * 0.10 * knot_m, 0, 1)
    bg_oak = np.array([0.085, 0.045, 0.020], np.float32) * (0.72 + 0.52 * g[..., None])
    carved_oak = np.array([0.44, 0.26, 0.10], np.float32) * (0.70 + 0.55 * gh[..., None])
    alb_ck = bg_oak * (1.0 - knot_m[..., None]) + carved_oak * knot_m[..., None]
    lit_ck = shade_pbr_mbse(alb_ck, h_ck, rough=0.52 - 0.18 * knot_m, metal=0.14 * knot_m, normal_strength=9.2, ao_strength=0.74, brush_seed=541, sat_boost=1.18)
    save_tex(lit_ck, "wall_celtic_knot_wood")


def build_sandstone_textures():
    """Chiseled, weathered ancient golden sandstone temple carvings & rough diamond flagstones."""
    S = 1024
    relief, grit, cracks = rock_micro_detail(S, seed=601)
    strata = periodic_fbm(S, S, 14, 4, seed=602, aniso_x=0.32, aniso_y=2.4)

    # 1) wall_sandstone_carved
    im_s = Image.new("L", (S, S), 90)
    ds = ImageDraw.Draw(im_s)
    for r in range(2):
        for c in range(2):
            x0, y0 = c * 512 + 20, r * 512 + 20
            x1, y1 = (c + 1) * 512 - 20, (r + 1) * 512 - 20
            ds.rectangle([x0, y0, x1, y1], fill=220, outline=65, width=18)
            ds.rectangle([x0 + 54, y0 + 54, x1 - 54, y1 - 54], fill=135, outline=245, width=16)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            ds.polygon([(cx, cy - 115), (cx + 115, cy), (cx, cy + 115), (cx - 115, cy)], fill=235, outline=75, width=12)
            ds.polygon([(cx, cy - 58), (cx + 58, cy), (cx, cy + 58), (cx - 58, cy)], fill=165)
    carve = np.asarray(im_s.filter(ImageFilter.GaussianBlur(3.2)), np.float32) / 255.0
    h = np.clip(carve * 0.68 + relief * 0.34 + (strata - 0.5) * 0.12, 0, 1)
    c_lo = np.array([0.36, 0.22, 0.10], np.float32)
    c_hi = np.array([0.66, 0.46, 0.22], np.float32)
    alb = (c_lo + (c_hi - c_lo) * (0.42 * grit + 0.32 * strata + 0.26 * carve)[..., None]) * (1.0 - cracks[..., None] * 0.42)
    lit = shade_pbr_mbse(alb, h, rough=0.78, normal_strength=10.0, ao_strength=0.74, brush_seed=604, sat_boost=1.14, edge_boost=0.30)
    save_tex(lit, "wall_sandstone_carved")

    # 2) flat_sandstone_diamond
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    wx = (periodic_fbm(S, S, 8, 4, seed=611) - 0.5) * 14.0
    wy = (periodic_fbm(S, S, 8, 4, seed=612) - 0.5) * 14.0
    u = ((xx + yy + wx + wy) / (S / 2.0)) % 1.0
    v = ((xx - yy + wx - wy) / (S / 2.0)) % 1.0
    dist = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v)) * (S / 2.0)
    seam = 1.0 - smoothstep(4.5, 11.5, dist)
    bevel = smoothstep(6.5, 19.0, dist)
    cid = (((np.floor((xx + yy) / (S / 2.0)).astype(np.int32) * 7 + np.floor((xx - yy) / (S / 2.0)).astype(np.int32) * 13) & 7) / 7.0).astype(np.float32)
    h_f = np.clip((bevel * (0.68 + 0.12 * cid) + relief * 0.36 + (strata - 0.5) * 0.10) * (1.0 - seam * 0.85), 0, 1)
    alb_f = (np.array([0.38, 0.24, 0.11], np.float32) + np.array([0.30, 0.22, 0.11], np.float32) * (0.48 * grit + 0.32 * strata + 0.20 * cid)[..., None])
    alb_f = alb_f * (1.0 - seam[..., None] * 0.72) + np.array([0.11, 0.07, 0.035], np.float32) * (seam[..., None] * 0.72)
    alb_f *= (1.0 - cracks[..., None] * 0.42)
    lit_f = shade_pbr_mbse(alb_f, h_f, rough=0.76, normal_strength=10.2, ao_strength=0.74, brush_seed=613, sat_boost=1.14, edge_boost=0.30)
    save_tex(lit_f, "flat_sandstone_diamond")


# =============================================================================
# 2. ORNATE TAPESTRY BANNERS & FORGED IRON PORTCULLIS
# =============================================================================
def build_banners_and_portcullis():
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    ashlar_bg = np.asarray(Image.open(os.path.join(TEX_DIR, "wall_stone_ashlar.png")).convert("RGB").resize((S, S), Image.Resampling.LANCZOS), np.float32) / 255.0

    im_b = Image.new("L", (S, S), 0)
    db = ImageDraw.Draw(im_b)
    pts = [(226, 98), (798, 98), (798, 745), (512, 926), (226, 745)]
    db.polygon(pts, fill=255)
    bmask = np.asarray(im_b.filter(ImageFilter.GaussianBlur(2.0)), np.float32) / 255.0
    b_solid = smoothstep(0.35, 0.65, bmask)
    shadow = np.roll(np.roll(wrap_blur(b_solid, 18.0), 24, axis=0), 18, axis=1)

    im_trim = Image.new("L", (S, S), 0)
    dt = ImageDraw.Draw(im_trim)
    dt.polygon(pts, outline=255, width=34)
    dt.polygon([(274, 146), (750, 146), (750, 718), (512, 872), (274, 718)], outline=195, width=10)
    dt.polygon([(512, 232), (692, 468), (512, 704), (332, 468)], outline=220, width=18)
    trim = np.asarray(im_trim.filter(ImageFilter.GaussianBlur(1.8)), np.float32) / 255.0 * b_solid

    im_tr = Image.new("L", (S, S), 0)
    dtr = ImageDraw.Draw(im_tr)
    dtr.line([(512, 286), (512, 650)], fill=255, width=26)
    dtr.polygon([(512, 235), (482, 305), (542, 305)], fill=255)
    for sgn in (-1, 1):
        dtr.line([(512, 535), (512 + sgn * 96, 512), (512 + sgn * 130, 444), (512 + sgn * 124, 326)], fill=255, width=24, joint="curve")
        dtr.polygon([(512 + sgn * 124, 280), (512 + sgn * 94, 344), (512 + sgn * 152, 344)], fill=255)
    dtr.line([(446, 588), (578, 588)], fill=255, width=22)
    crest = np.asarray(im_tr.filter(ImageFilter.GaussianBlur(2.0)), np.float32) / 255.0 * b_solid

    im_rod = Image.new("L", (S, S), 0)
    drd = ImageDraw.Draw(im_rod)
    drd.rectangle([164, 78, 860, 114], fill=240)
    drd.ellipse([128, 64, 196, 128], fill=255)
    drd.ellipse([828, 64, 896, 128], fill=255)
    rod = np.asarray(im_rod.filter(ImageFilter.GaussianBlur(1.6)), np.float32) / 255.0
    rod_solid = smoothstep(0.32, 0.65, rod)

    fold_x = np.sin((xx - 226) / 572.0 * math.pi * 5.0) * 0.55 + np.sin((xx - 226) / 572.0 * math.pi * 11.0 + 0.8) * 0.25
    fold_sag = smoothstep(105.0, 260.0, yy) * (1.0 - smoothstep(780.0, 920.0, yy) * 0.35)
    folds = fold_x * fold_sag
    weave = 0.5 + 0.25 * np.sin(xx * 0.72) + 0.25 * np.sin(yy * 0.72)
    damask = smoothstep(0.45, 0.74, periodic_fbm(S, S, 14, 4, seed=701))
    wear = periodic_fbm(S, S, 6, 5, seed=702)

    for variant, base_col, accent_col, crest_col in [
        ("wall_banner_crimson", np.array([0.42, 0.038, 0.048], np.float32), np.array([0.84, 0.64, 0.22], np.float32), np.array([0.92, 0.72, 0.24], np.float32)),
        ("wall_banner_cobalt",  np.array([0.045, 0.125, 0.44], np.float32), np.array([0.82, 0.65, 0.24], np.float32), np.array([0.84, 0.18, 0.14], np.float32)),
    ]:
        cloth_alb = base_col * (0.70 + 0.38 * damask[..., None]) * (0.78 + 0.34 * wear[..., None]) * (0.90 + 0.20 * weave[..., None])
        cloth_alb *= (1.0 - smoothstep(640.0, 930.0, yy)[..., None] * 0.32)
        t_m = smoothstep(0.25, 0.65, trim)
        c_m = smoothstep(0.25, 0.65, crest)
        cloth_alb = cloth_alb * (1.0 - t_m[..., None]) + accent_col * (0.78 + 0.36 * wear[..., None]) * t_m[..., None]
        cloth_alb = cloth_alb * (1.0 - c_m[..., None]) + crest_col * (0.82 + 0.30 * wear[..., None]) * c_m[..., None]
        rod_c = np.array([0.74, 0.54, 0.22], np.float32) * (0.78 + 0.36 * wear[..., None])

        h_cloth = np.clip(0.50 + 0.22 * folds + 0.18 * trim + 0.22 * crest + 0.05 * weave, 0, 1)
        lit_cloth = shade_pbr_mbse(cloth_alb, h_cloth, rough=np.clip(0.84 - 0.54 * t_m - 0.54 * c_m, 0.20, 0.90),
                                   metal=np.clip(0.86 * t_m + 0.80 * c_m, 0.0, 0.90), normal_strength=7.2, ao_strength=0.48, brush_seed=705, sat_boost=1.18)
        h_rod = np.clip(rod * (0.65 + 0.35 * np.sin(np.clip((yy - 64) / 64.0, 0, 1) * math.pi)), 0, 1)
        lit_rod = shade_pbr_mbse(rod_c, h_rod, rough=0.28, metal=0.92, normal_strength=8.0, ao_strength=0.42, brush_seed=706, sat_boost=1.12)

        out = ashlar_bg * (1.0 - shadow[..., None] * 0.64)
        out = out * (1.0 - b_solid[..., None]) + lit_cloth * b_solid[..., None]
        out = out * (1.0 - rod_solid[..., None]) + lit_rod * rod_solid[..., None]
        save_tex(out, variant)

    # 3) wall_iron_portcullis (Forged crisp dark-iron bars + riveted crossbeams + tight rivet oxidation — ZERO cloud blotches!)
    hammer, brush, _, ox_g = forged_iron_maps(S, seed=711)
    alpha = np.zeros((S, S), np.float32)
    h_p = np.zeros((S, S), np.float32)
    joint_rust = np.zeros((S, S), np.float32)
    bar_xs = np.linspace(S / 14.0, S - S / 14.0, 7)
    for bx in bar_xs:
        dx = np.abs(xx - bx)
        tip_t = np.clip((yy - 20.0) / 135.0, 0.0, 1.0)
        tip_w = np.where(yy < 155.0, np.where(yy < 110.0, 42.0 * (tip_t / 0.67), 42.0 * (1.0 - (tip_t - 0.67) / 0.33 * 0.52)), 20.0)
        cyl = np.sqrt(np.clip(1.0 - (dx / np.maximum(tip_w, 1.0)) ** 2, 0.0, 1.0))
        a_bar = smoothstep(tip_w + 1.5, tip_w - 2.0, dx) * smoothstep(18.0, 24.0, yy)
        alpha = np.maximum(alpha, a_bar)
        h_p = np.maximum(h_p, cyl * a_bar * 0.72)

    for by in (205.0, 485.0, 755.0, 965.0):
        dy = np.abs(yy - by)
        a_hb = smoothstep(28.0, 23.0, dy)
        prof = np.sqrt(np.clip(1.0 - (dy / 26.0) ** 2, 0.0, 1.0))
        alpha = np.maximum(alpha, a_hb)
        h_p = np.maximum(h_p, (0.35 + 0.48 * prof) * a_hb)
        for bx in bar_xs:
            d = np.hypot(xx - bx, yy - by)
            rv = np.clip(1.0 - (d / 12.0) ** 2, 0.0, 1.0)
            h_p = np.maximum(h_p, (0.78 + 0.22 * rv) * smoothstep(13.0, 10.0, d))
            joint_rust = np.maximum(joint_rust, smoothstep(32.0, 12.0, d))

    rust_tight = smoothstep(0.35, 0.75, joint_rust * (0.55 + 0.65 * ox_g))
    alb_p = np.array([0.24, 0.26, 0.32], np.float32) * (0.74 + 0.48 * hammer[..., None]) * (0.88 + 0.24 * brush[..., None])
    alb_p = alb_p * (1.0 - rust_tight[..., None] * 0.62) + np.array([0.32, 0.14, 0.06], np.float32) * (rust_tight[..., None] * 0.62)
    lit_p = shade_pbr_mbse(alb_p, np.clip(h_p + (hammer - 0.5) * 0.08, 0, 1),
                           rough=0.28 + 0.42 * rust_tight, metal=0.92 - 0.60 * rust_tight,
                           normal_strength=9.5, ao_strength=0.45, brush_seed=713, sat_boost=1.08, edge_boost=0.38)
    save_tex(lit_p, "wall_iron_portcullis", alpha=smoothstep(0.15, 0.85, alpha))


# =============================================================================
# 3. CARPETS, CHISELED STONE FLOORS, JADE MARBLE, GRATES & VOLCANIC LIQUIDS
# =============================================================================
def build_carpets_and_inlays():
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

    # 1) flat_crimson_carpet (Fine woven gothic damask brocade velvet — NO big bullseye circles!)
    warp = domain_warp(periodic_fbm(S, S, 5, 5, seed=801), strength=18.0, freq=4, seed=802)
    weave = 0.5 + 0.25 * np.sin(xx * 0.85) + 0.25 * np.sin(yy * 0.85)
    # Fine diamond-filigree woven damask lattice repeating 8x8 cleanly
    du = np.abs(((xx / (S / 8.0)) % 1.0) - 0.5) * 2.0
    dv = np.abs(((yy / (S / 8.0)) % 1.0) - 0.5) * 2.0
    lat = np.abs((du + dv) - 0.82)
    filigree = (1.0 - smoothstep(0.04, 0.14, lat)) * 0.65 + (1.0 - smoothstep(0.10, 0.24, np.hypot(du, dv))) * 0.55
    velvet = np.stack([
        0.34 + 0.20 * warp + 0.12 * filigree,
        0.018 + 0.024 * (warp ** 1.6) + 0.018 * filigree,
        0.025 + 0.030 * (warp ** 1.6) + 0.016 * filigree,
    ], axis=-1) * (0.86 + 0.24 * weave[..., None])
    h_c = np.clip(0.45 + 0.22 * filigree + 0.14 * weave + 0.14 * warp, 0, 1)
    lit_c = shade_pbr_mbse(velvet, h_c, rough=0.84 - 0.14 * filigree, normal_strength=4.8, ao_strength=0.48, brush_seed=804, sat_boost=1.20)
    save_tex(lit_c, "flat_crimson_carpet")

    # 2) flat_chaos_star (Dark granite border + gilded trim + damask velvet + sculpted pewter/gold 8-pointed Chaos Star)
    relief_s, grit_s, cracks_s = rock_micro_detail(S, seed=811)
    frame_d = np.minimum(np.minimum(xx, S - 1 - xx), np.minimum(yy, S - 1 - yy))
    in_stone = 1.0 - smoothstep(46.0, 56.0, frame_d)
    gold_trim = (smoothstep(48.0, 54.0, frame_d) * (1.0 - smoothstep(74.0, 82.0, frame_d))) + \
                (smoothstep(94.0, 99.0, frame_d) * (1.0 - smoothstep(106.0, 112.0, frame_d)))

    dx, dy = xx - S * 0.5, yy - S * 0.5
    rad = np.hypot(dx, dy)
    star_h = np.zeros((S, S), np.float32)
    star_m = np.zeros((S, S), np.float32)
    for k in range(8):
        a0 = k * math.pi / 4.0
        ca, sa = math.cos(a0), math.sin(a0)
        u = dx * ca + dy * sa
        v = np.abs(-dx * sa + dy * ca)
        L = 338.0 if (k % 2 == 0) else 292.0
        w_head = np.where((u > L - 92.0) & (u <= L), (L - u) / 92.0 * 58.0, 0.0)
        w = np.maximum(np.where((u >= 44.0) & (u <= L - 52.0), 22.0, 0.0), w_head)
        bev = np.clip(1.0 - v / np.maximum(w, 1.0), 0.0, 1.0)
        m_r = smoothstep(w + 2.5, w - 2.0, v) * smoothstep(38.0, 44.0, u) * smoothstep(L + 2.5, L - 2.0, u)
        star_m = np.maximum(star_m, m_r)
        star_h = np.maximum(star_h, (0.35 + 0.65 * bev) * m_r)
    ring_m = smoothstep(76.0, 68.0, rad) * smoothstep(34.0, 42.0, rad)
    ring_h = np.sqrt(np.clip(1.0 - ((rad - 55.0) / 21.0) ** 2, 0, 1)) * ring_m
    gem_m = smoothstep(38.0, 32.0, rad)
    gem_h = np.sqrt(np.clip(1.0 - (rad / 36.0) ** 2, 0, 1)) * gem_m
    star_m = np.maximum(star_m, ring_m)
    star_h = np.maximum(star_h, ring_h * 0.95)
    star_sh = np.roll(np.roll(wrap_blur(np.maximum(star_m, gem_m), 11.0), 14, axis=0), 10, axis=1)

    hammer_s, _, _, _ = forged_iron_maps(S, seed=812)
    alb_cs = velvet * (1.0 - star_sh[..., None] * 0.58)
    stone_c = np.array([0.20, 0.21, 0.25], np.float32) * (0.64 + 0.72 * grit_s[..., None])
    alb_cs = alb_cs * (1.0 - in_stone[..., None]) + stone_c * in_stone[..., None]
    gold_c = np.array([0.82, 0.60, 0.21], np.float32) * (0.76 + 0.42 * hammer_s[..., None])
    alb_cs = alb_cs * (1.0 - gold_trim[..., None]) + gold_c * gold_trim[..., None]
    pewter_c = np.array([0.50, 0.52, 0.57], np.float32) * (0.74 + 0.44 * hammer_s[..., None])
    alb_cs = alb_cs * (1.0 - star_m[..., None]) + pewter_c * star_m[..., None]
    alb_cs = alb_cs * (1.0 - ring_m[..., None]) + gold_c * ring_m[..., None]
    alb_cs = alb_cs * (1.0 - gem_m[..., None]) + np.array([0.80, 0.07, 0.09], np.float32) * gem_m[..., None]

    h_cs = np.clip(h_c * 0.38 + in_stone * (0.38 + relief_s * 0.26) + gold_trim * 0.34 + star_h * 0.56 + gem_h * 0.60, 0, 1)
    lit_cs = shade_pbr_mbse(alb_cs, h_cs, rough=np.clip(0.82 - 0.52 * gold_trim - 0.56 * star_m - 0.70 * gem_m, 0.10, 0.90),
                            metal=np.clip(0.90 * gold_trim + 0.86 * star_m, 0.0, 0.94), normal_strength=8.8, ao_strength=0.65,
                            emis=gem_m[..., None] * np.array([0.24, 0.02, 0.02], np.float32), brush_seed=813, sat_boost=1.18)
    save_tex(lit_cs, "flat_chaos_star")

    # 3) flat_stone_bronze_inlay (Chiseled dark granite surround + hammered gilded-bronze temple medallion)
    relief_b, grit_b, cracks_b = rock_micro_detail(S, seed=821)
    hammer_b, _, _, ox_b = forged_iron_maps(S, seed=822)
    tile = S / 4.0
    wx = (periodic_fbm(S, S, 8, 4, seed=823) - 0.5) * 9.0
    wy = (periodic_fbm(S, S, 8, 4, seed=824) - 0.5) * 9.0
    gx = np.minimum((xx + wx) % tile, tile - ((xx + wx) % tile))
    gy = np.minimum((yy + wy) % tile, tile - ((yy + wy) % tile))
    seam = 1.0 - smoothstep(4.0, 10.0, np.minimum(gx, gy))
    bev = smoothstep(6.0, 16.0, np.minimum(gx, gy))
    in_br = smoothstep(tile - 4, tile + 6, xx) * (1.0 - smoothstep(3 * tile - 6, 3 * tile + 4, xx)) * \
            smoothstep(tile - 4, tile + 6, yy) * (1.0 - smoothstep(3 * tile - 6, 3 * tile + 4, yy))
    br_dx, br_dy = np.abs(xx - S * 0.5), np.abs(yy - S * 0.5)
    br_box = np.maximum(br_dx, br_dy)
    br_rad = np.hypot(br_dx, br_dy)
    br_relief = (smoothstep(235, 224, br_box) * smoothstep(200, 210, br_box)) + \
                (smoothstep(178, 168, br_rad) * smoothstep(140, 150, br_rad)) + \
                (smoothstep(95, 86, br_rad) * (0.5 + 0.5 * np.cos(np.arctan2(yy - S * 0.5, xx - S * 0.5) * 8.0))) * 0.72
    br_relief = np.clip(br_relief, 0.0, 1.0) * in_br
    patina = smoothstep(0.58, 0.86, ox_b) * (1.0 - br_relief * 0.75) * 0.35
    cid = (((np.floor(xx / tile).astype(np.int32) * 5 + np.floor(yy / tile).astype(np.int32) * 11) & 7) / 7.0).astype(np.float32)

    st_c = (np.array([0.21, 0.23, 0.27], np.float32) + np.array([0.08, 0.075, 0.06], np.float32) * cid[..., None]) * (0.62 + 0.74 * grit_b[..., None])
    st_c *= (1.0 - seam[..., None] * 0.78) * (1.0 - cracks_b[..., None] * 0.40)
    br_c = (np.array([0.52, 0.33, 0.14], np.float32) * (1.0 - br_relief[..., None] * 0.55) + np.array([0.84, 0.60, 0.23], np.float32) * (br_relief[..., None] * 0.55)) * (0.74 + 0.48 * hammer_b[..., None])
    br_c = br_c * (1.0 - patina[..., None]) + np.array([0.14, 0.32, 0.24], np.float32) * patina[..., None]

    alb_bi = st_c * (1.0 - in_br[..., None]) + br_c * in_br[..., None]
    h_bi = np.clip((bev * 0.64 + relief_b * 0.32) * (1.0 - seam * 0.86) * (1.0 - in_br) + in_br * (0.56 + 0.30 * br_relief + (hammer_b - 0.5) * 0.10), 0, 1)
    lit_bi = shade_pbr_mbse(alb_bi, h_bi, rough=np.clip(0.74 * (1.0 - in_br) + (0.30 + 0.28 * patina - 0.10 * br_relief) * in_br, 0.16, 0.92),
                            metal=in_br * (0.90 - 0.40 * patina), normal_strength=9.6, ao_strength=0.72, brush_seed=825, sat_boost=1.15, edge_boost=0.34)
    save_tex(lit_bi, "flat_stone_bronze_inlay")


def build_core_floors():
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

    # 1) flat_diamond_slate (Deep weathered chiseled slate courtyard diamonds!)
    relief, grit, cracks = rock_micro_detail(S, seed=901)
    wx = (periodic_fbm(S, S, 8, 4, seed=902) - 0.5) * 10.0
    wy = (periodic_fbm(S, S, 8, 4, seed=903) - 0.5) * 10.0
    u = ((xx + yy + wx + wy) / (S / 4.0)) % 1.0
    v = ((xx - yy + wx - wy) / (S / 4.0)) % 1.0
    dist = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v)) * (S / 4.0)
    seam = 1.0 - smoothstep(3.5, 9.0, dist)
    bev = smoothstep(5.0, 14.0, dist)
    cid = (((np.floor((xx + yy) / (S / 4.0)).astype(np.int32) * 7 + np.floor((xx - yy) / (S / 4.0)).astype(np.int32) * 19) & 15) / 15.0).astype(np.float32)
    h = np.clip((bev * (0.68 + 0.14 * cid) + relief * 0.34) * (1.0 - seam * 0.88), 0, 1)
    alb = (np.array([0.16, 0.18, 0.23], np.float32) + np.array([0.11, 0.11, 0.11], np.float32) * cid[..., None]) * (0.60 + 0.76 * grit[..., None])
    alb *= (1.0 - seam[..., None] * 0.76) * (1.0 - cracks[..., None] * 0.42)
    lit = shade_pbr_mbse(alb, h, rough=0.52 - 0.18 * grit + 0.28 * seam, normal_strength=10.2, ao_strength=0.76, brush_seed=905, sat_boost=1.08, edge_boost=0.34)
    save_tex(lit, "flat_diamond_slate")

    # 2) flat_stone_bricks (Rough hewn fortress granite paving blocks)
    h_b, mortar, cid_b, _ = brick_layout(S, 6, 4, seed=911, mortar_px=7.0, bevel_px=9.0, chip_amp=13.0)
    relief2, grit2, cracks2 = rock_micro_detail(S, seed=912)
    h2 = np.clip((h_b * 0.74 + relief2 * 0.36) * (1.0 - mortar * 0.88), 0, 1)
    alb2 = (np.array([0.22, 0.235, 0.275], np.float32) + np.array([0.09, 0.08, 0.06], np.float32) * cid_b[..., None]) * (0.60 + 0.78 * grit2[..., None])
    alb2 = alb2 * (1.0 - mortar[..., None]) + np.array([0.055, 0.06, 0.072], np.float32) * mortar[..., None]
    alb2 *= (1.0 - cracks2[..., None] * 0.45)
    lit2 = shade_pbr_mbse(alb2, h2, rough=0.68 - 0.18 * grit2, normal_strength=10.4, ao_strength=0.76, brush_seed=913, sat_boost=1.08, edge_boost=0.32)
    save_tex(lit2, "flat_stone_bricks")

    # 3) flat_moss_stone (Cracked irregular courtyard flagstones with dense organic moss clumps!)
    wxm = (periodic_fbm(S, S, 6, 4, seed=920) - 0.5) * 28.0
    wym = (periodic_fbm(S, S, 6, 4, seed=921) - 0.5) * 28.0
    f1, f2, edge, cid_w = periodic_worley(S, S, 6, 6, seed=922, jitter=0.86)
    # Apply subtle warp to Voronoi fields for jagged natural stone silhouettes
    yi = ((yy + wym).astype(np.int32)) % S
    xi = ((xx + wxm).astype(np.int32)) % S
    edge = edge[yi, xi]
    cid_w = cid_w[yi, xi]
    relief_m, grit_m, cracks_m = rock_micro_detail(S, seed=923)
    seam_w = 1.0 - smoothstep(0.025, 0.09, edge)
    bev_w = smoothstep(0.04, 0.16, edge)
    moss_n = domain_warp(periodic_fbm(S, S, 5, 5, seed=924), strength=32.0, freq=4, seed=925)
    moss_clump = periodic_fbm(S, S, 20, 4, seed=926)
    moss_fine = periodic_value_noise(S, S, 128, 128, seed=927)
    moss_m = smoothstep(0.32, 0.58, moss_n * 0.58 + moss_clump * 0.34 + seam_w * 0.62 - 0.18)
    ctone = ((cid_w * 19) % 11) / 11.0
    st = (np.array([0.19, 0.21, 0.21], np.float32) + np.array([0.10, 0.095, 0.08], np.float32) * ctone[..., None]) * (0.58 + 0.80 * grit_m[..., None])
    st *= (1.0 - seam_w[..., None] * 0.82) * (1.0 - cracks_m[..., None] * 0.45)
    mt = np.clip(moss_clump * 0.55 + moss_fine * 0.35 + moss_n * 0.25, 0, 1)[..., None]
    m_col = np.array([0.05, 0.13, 0.038], np.float32) * (1.0 - mt) + np.array([0.26, 0.38, 0.10], np.float32) * mt
    alb_m = st * (1.0 - moss_m[..., None]) + m_col * moss_m[..., None]
    h_m = np.clip((bev_w * 0.70 + relief_m * 0.36) * (1.0 - seam_w * 0.85) * (1.0 - moss_m * 0.72) + (0.52 + 0.30 * moss_clump + 0.16 * moss_fine) * (moss_m * 0.72), 0, 1)
    lit_m = shade_pbr_mbse(alb_m, h_m, rough=0.72 + 0.20 * moss_m, normal_strength=10.8, ao_strength=0.78, brush_seed=928, sat_boost=1.14, edge_boost=0.28)
    save_tex(lit_m, "flat_moss_stone")

    # 4) flat_green_marble (Polished royal jade serpentine marble with deep mineral veins)
    gx = np.minimum(xx % (S / 2.0), (S / 2.0) - (xx % (S / 2.0)))
    gy = np.minimum(yy % (S / 2.0), (S / 2.0) - (yy % (S / 2.0)))
    se_m = 1.0 - smoothstep(3.0, 9.0, np.minimum(gx, gy))
    bv_m = smoothstep(5.0, 16.0, np.minimum(gx, gy))
    w_m = domain_warp(periodic_fbm(S, S, 4, 6, seed=931), strength=58.0, freq=4, seed=932)
    vein1 = smoothstep(0.68, 0.94, ridged_fbm(S, S, 4, 5, seed=933))
    vein2 = smoothstep(0.75, 0.96, ridged_fbm(S, S, 9, 4, seed=934))
    alb_j = np.array([0.045, 0.13, 0.088], np.float32) + np.array([0.09, 0.17, 0.11], np.float32) * w_m[..., None]
    alb_j = alb_j * (1.0 - vein1[..., None] * 0.56) + np.array([0.36, 0.54, 0.40], np.float32) * (vein1[..., None] * 0.56)
    alb_j = alb_j * (1.0 - vein2[..., None] * 0.34) + np.array([0.52, 0.45, 0.22], np.float32) * (vein2[..., None] * 0.34)
    alb_j *= (1.0 - se_m[..., None] * 0.80)
    h_j = np.clip((bv_m * 0.72 + (w_m - 0.5) * 0.10 + vein1 * 0.06) * (1.0 - se_m * 0.88), 0, 1)
    lit_j = shade_pbr_mbse(alb_j, h_j, rough=0.22 + 0.50 * se_m, metal=0.10, normal_strength=6.0, ao_strength=0.58, brush_seed=935, sat_boost=1.20)
    save_tex(lit_j, "flat_green_marble")

    # 5) flat_obsidian_panel (Carved black obsidian temple coffer with tarnished gold fillet & fine volcanic sheen)
    relief_o, grit_o, _ = rock_micro_detail(S, seed=941)
    bd = np.minimum(np.minimum(xx, S - 1 - xx), np.minimum(yy, S - 1 - yy))
    outer_r = smoothstep(12.0, 28.0, bd) * (1.0 - smoothstep(118.0, 134.0, bd))
    inner_p = smoothstep(155.0, 185.0, bd)
    gold_line = smoothstep(134.0, 140.0, bd) * (1.0 - smoothstep(148.0, 155.0, bd))
    ob_n = domain_warp(periodic_fbm(S, S, 6, 5, seed=942), strength=22.0, freq=5, seed=943)
    h_o = np.clip(0.30 + 0.32 * outer_r + 0.34 * inner_p + 0.22 * gold_line + relief_o * 0.14, 0, 1)
    alb_o = np.array([0.075, 0.085, 0.12], np.float32) * (0.65 + 0.62 * (0.5 * ob_n + 0.5 * grit_o)[..., None])
    alb_o = alb_o * (1.0 - gold_line[..., None]) + np.array([0.58, 0.44, 0.21], np.float32) * gold_line[..., None]
    lit_o = shade_pbr_mbse(alb_o, h_o, rough=0.22 + 0.14 * (1.0 - ob_n), metal=0.28 + 0.65 * gold_line, normal_strength=7.5, ao_strength=0.62, brush_seed=944, sat_boost=1.12, edge_boost=0.34)
    save_tex(lit_o, "flat_obsidian_panel")

    # 6) flat_iron_grate (Crisp forged iron catwalk grate with metallic wear on treads & tight joint rust!)
    hammer_g, brush_g, _, ox_g = forged_iron_maps(S, seed=951)
    frame_d = np.minimum(np.minimum(xx, S - 1 - xx), np.minimum(yy, S - 1 - yy))
    frame = 1.0 - smoothstep(42.0, 50.0, frame_d)
    hbar_y = np.abs(((yy % (S / 8.0)) - (S / 16.0)))
    hbars = 1.0 - smoothstep(18.0, 23.0, hbar_y)
    vrib_x = np.minimum(np.abs(xx - S * 0.25), np.minimum(np.abs(xx - S * 0.50), np.abs(xx - S * 0.75)))
    vribs = 1.0 - smoothstep(16.0, 21.0, vrib_x)
    metal_mask = np.clip(np.maximum(frame, np.maximum(hbars, vribs)), 0, 1)
    h_gr = np.clip(frame * 0.78 + hbars * (0.68 * np.sqrt(np.clip(1.0 - (hbar_y / 23.0) ** 2, 0, 1))) + vribs * 0.58, 0, 1)
    j_rust = smoothstep(0.45, 0.85, (frame * 0.55 + vribs * 0.65) * ox_g)
    void_c = np.array([0.02, 0.024, 0.036], np.float32)
    bar_c = np.array([0.27, 0.29, 0.34], np.float32) * (0.74 + 0.48 * hammer_g[..., None]) * (0.88 + 0.24 * brush_g[..., None])
    bar_c = bar_c * (1.0 - j_rust[..., None] * 0.52) + np.array([0.32, 0.14, 0.06], np.float32) * (j_rust[..., None] * 0.52)
    alb_gr = void_c * (1.0 - metal_mask[..., None]) + bar_c * metal_mask[..., None]
    lit_gr = shade_pbr_mbse(alb_gr, np.clip(h_gr + (hammer_g - 0.5) * 0.06, 0, 1),
                            rough=0.28 + 0.40 * j_rust, metal=0.90 * metal_mask * (1.0 - 0.55 * j_rust),
                            normal_strength=9.5, ao_strength=0.65, brush_seed=953, sat_boost=1.08, edge_boost=0.38)
    save_tex(lit_gr, "flat_iron_grate")


def build_arcane_and_liquids():
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

    # 1) flat_cobalt_runestone (Chiseled dark midnight-indigo temple stones + luminous arcane sapphire rune seams)
    wx = (periodic_fbm(S, S, 6, 4, seed=1000) - 0.5) * 24.0
    wy = (periodic_fbm(S, S, 6, 4, seed=1001) - 0.5) * 24.0
    f1, f2, edge, cid = periodic_worley(S, S, 7, 7, seed=1002, jitter=0.86)
    yi, xi = ((yy + wy).astype(np.int32)) % S, ((xx + wx).astype(np.int32)) % S
    edge, cid = edge[yi, xi], cid[yi, xi]
    relief, grit, cracks = rock_micro_detail(S, seed=1003)
    crack_glow = 1.0 - smoothstep(0.014, 0.078, edge)
    bev = smoothstep(0.035, 0.16, edge)
    ct = ((cid * 17) % 9) / 9.0
    basalt = (np.array([0.075, 0.105, 0.21], np.float32) + np.array([0.055, 0.085, 0.14], np.float32) * ct[..., None]) * (0.60 + 0.78 * grit[..., None])
    alb_cr = basalt * (1.0 - crack_glow[..., None] * 0.72) + np.array([0.16, 0.52, 0.98], np.float32) * (crack_glow[..., None] * 0.72)
    emis_cr = crack_glow[..., None] * np.array([0.12, 0.42, 0.95], np.float32) * (0.65 + 0.65 * grit[..., None])
    h_cr = np.clip((bev * 0.74 + relief * 0.34) * (1.0 - crack_glow * 0.85), 0, 1)
    lit_cr = shade_pbr_mbse(alb_cr, h_cr, rough=0.42 + 0.24 * (1.0 - grit), metal=0.22, normal_strength=9.8, ao_strength=0.72, emis=emis_cr, brush_seed=1004, sat_boost=1.15, edge_boost=0.30)
    save_tex(lit_cr, "flat_cobalt_runestone")

    # 2) flat_trident_tile (Chiseled dark granite + deep lapis corners + glowing sculpted silver-blue trident)
    relief_t, grit_t, cracks_t = rock_micro_detail(S, seed=1011)
    dx, dy = np.abs(xx - S * 0.5), np.abs(yy - S * 0.5)
    manh = (dx + dy) / (S * 0.5)
    diam_rim = smoothstep(0.80, 0.86, manh) * (1.0 - smoothstep(0.92, 0.98, manh))
    in_corner = smoothstep(0.96, 1.02, manh)
    outer_border = 1.0 - smoothstep(22.0, 32.0, np.minimum(np.minimum(xx, S - 1 - xx), np.minimum(yy, S - 1 - yy)))

    im_t = Image.new("L", (S, S), 0)
    dt = ImageDraw.Draw(im_t)
    cx, cy = S // 2, S // 2
    dt.line([(cx, cy - 190), (cx, cy + 200)], fill=255, width=28)
    dt.polygon([(cx, cy - 245), (cx - 34, cy - 170), (cx + 34, cy - 170)], fill=255)
    for sgn in (-1, 1):
        dt.line([(cx, cy + 75), (cx + sgn * 108, cy + 52), (cx + sgn * 145, cy - 22), (cx + sgn * 138, cy - 155)], fill=255, width=26, joint="curve")
        dt.polygon([(cx + sgn * 138, cy - 208), (cx + sgn * 105, cy - 138), (cx + sgn * 170, cy - 138)], fill=255)
    dt.line([(cx - 72, cy + 132), (cx + 72, cy + 132)], fill=255, width=24)
    trid = np.asarray(im_t.filter(ImageFilter.GaussianBlur(2.2)), np.float32) / 255.0
    trid_glow = np.asarray(im_t.filter(ImageFilter.GaussianBlur(18.0)), np.float32) / 255.0

    granite = np.array([0.23, 0.25, 0.30], np.float32) * (0.62 + 0.74 * grit_t[..., None]) * (1.0 - cracks_t[..., None] * 0.35)
    lapis = np.array([0.055, 0.14, 0.38], np.float32) * (0.64 + 0.70 * grit_t[..., None])
    alb_t = granite * (1.0 - in_corner[..., None]) + lapis * in_corner[..., None]
    alb_t = alb_t * (1.0 - outer_border[..., None] * 0.5) + granite * (outer_border[..., None] * 0.5)
    alb_t = alb_t * (1.0 - diam_rim[..., None] * 0.45) + np.array([0.46, 0.50, 0.58], np.float32) * (diam_rim[..., None] * 0.45)
    alb_t = alb_t * (1.0 - trid[..., None]) + np.array([0.28, 0.68, 1.00], np.float32) * trid[..., None]
    h_t = np.clip(0.46 + 0.24 * diam_rim + 0.16 * outer_border + 0.28 * trid - 0.12 * in_corner + relief_t * 0.24, 0, 1)
    emis_t = trid[..., None] * np.array([0.18, 0.54, 1.05], np.float32) + trid_glow[..., None] * np.array([0.06, 0.24, 0.56], np.float32)
    lit_t = shade_pbr_mbse(alb_t, h_t, rough=0.44 - 0.26 * trid, metal=0.18 + 0.68 * trid, normal_strength=9.5, ao_strength=0.68, emis=emis_t, brush_seed=1012, sat_boost=1.16, edge_boost=0.32)
    save_tex(lit_t, "flat_trident_tile")

    # 3) flat_lava_magma (SWIRLING DOMAIN-WARPED volcanic magma + torn cooling basalt crusts + fiery fissures!)
    flow_x = (domain_warp(periodic_fbm(S, S, 4, 5, seed=1020), strength=65.0, freq=3, seed=1021) - 0.5) * 145.0
    flow_y = (domain_warp(periodic_fbm(S, S, 4, 5, seed=1022), strength=65.0, freq=3, seed=1023) - 0.5) * 145.0
    f1l, f2l, edgel, _ = periodic_worley(S, S, 5, 5, seed=1024, jitter=0.92)
    yi = ((yy + flow_y).astype(np.int32)) % S
    xi = ((xx + flow_x).astype(np.int32)) % S
    edgel_w = edgel[yi, xi]
    mag_turb = domain_warp(periodic_fbm(S, S, 6, 5, seed=1025), strength=42.0, freq=4, seed=1026)
    sub_cr = smoothstep(0.62, 0.90, ridged_fbm(S, S, 10, 5, seed=1027))

    crust_raw = smoothstep(0.055, 0.21, edgel_w + (mag_turb - 0.5) * 0.14)
    fissure = 1.0 - crust_raw
    heat = np.clip(fissure * 1.12 + sub_cr * 0.42 * (1.0 - crust_raw * 0.55) + (mag_turb - 0.5) * 0.24, 0.0, 1.0)
    stops = [
        (0.00, (0.055, 0.022, 0.018)),
        (0.24, (0.16, 0.032, 0.015)),
        (0.46, (0.68, 0.10, 0.012)),
        (0.70, (1.00, 0.36, 0.025)),
        (0.88, (1.00, 0.80, 0.18)),
        (1.00, (1.00, 0.98, 0.82)),
    ]
    pos_s = np.array([s[0] for s in stops], np.float32)
    col_s = np.array([s[1] for s in stops], np.float32)
    lava_rgb = np.stack([np.interp(heat, pos_s, col_s[:, c]) for c in range(3)], axis=-1).astype(np.float32)
    crust_h = np.clip(crust_raw * (0.62 + 0.38 * periodic_fbm(S, S, 16, 5, seed=1028)), 0, 1)
    lit_lava = shade_pbr_mbse(lava_rgb * 0.40, crust_h, rough=0.84, normal_strength=8.5, ao_strength=0.45,
                              emis=lava_rgb * (0.38 + 1.25 * (heat ** 1.32))[..., None], brush_seed=1029, brush_amt=0.04, sat_boost=1.20)
    save_tex(lit_lava, "flat_lava_magma")

    # 4) flat_cobalt_water (Deep sapphire reflection water with crisp optical caustics)
    w_flow = domain_warp(periodic_fbm(S, S, 4, 5, seed=1031), strength=44.0, freq=4, seed=1032)
    c1 = ridged_fbm(S, S, 6, 4, seed=1033)
    c2 = ridged_fbm(S, S, 11, 4, seed=1034)
    caust = np.clip((c1 ** 2.5) * 0.74 + (c2 ** 2.9) * 0.56, 0.0, 1.0)
    rip = 0.5 + 0.5 * np.sin((yy / S * 9.0 + w_flow * 2.8) * math.tau)
    t_w = np.clip(0.32 * w_flow + 0.28 * rip + 0.58 * caust, 0.0, 1.0)
    wat = np.array([0.025, 0.095, 0.30], np.float32) * (1.0 - t_w[..., None]) + np.array([0.06, 0.30, 0.70], np.float32) * t_w[..., None]
    wat = wat * (1.0 - caust[..., None] * 0.58) + np.array([0.36, 0.78, 1.00], np.float32) * (caust[..., None] * 0.58)
    wat += np.array([0.85, 0.96, 1.00], np.float32) * (smoothstep(0.62, 0.94, caust)[..., None] * 0.48)
    lit_w = shade_pbr_mbse(wat * 0.58, np.clip(0.45 + 0.30 * rip + 0.25 * caust, 0, 1),
                           rough=0.14, normal_strength=5.2, ao_strength=0.25,
                           emis=wat * (0.42 + 0.58 * caust[..., None]), brush_seed=1035, brush_amt=0.04, sat_boost=1.20)
    save_tex(lit_w, "flat_cobalt_water")


def build_storm_skybox():
    H, W = 1024, 2048
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = yy / float(H - 1)
    u = xx / float(W)

    c_macro = domain_warp(periodic_fbm(H, W, 3, 6, seed=1101, aniso_x=1.0, aniso_y=1.6), strength=72.0, freq=3, seed=1102)
    c_mid = domain_warp(periodic_fbm(H, W, 6, 5, seed=1103, aniso_x=1.2, aniso_y=2.2), strength=38.0, freq=5, seed=1104)
    c_wisp = periodic_fbm(H, W, 14, 4, seed=1105, aniso_x=1.5, aniso_y=3.2)
    cloud = np.clip(0.54 * c_macro + 0.32 * c_mid + 0.14 * c_wisp, 0.0, 1.0)

    c_sm = ndi.gaussian_filter(cloud, (5.0, 8.0), mode="wrap")
    rim_lit = np.clip((c_sm - np.roll(c_sm, -12, axis=0)) * 6.0 + (c_sm - np.roll(c_sm, 10, axis=1)) * 2.8, 0.0, 1.0)

    # Dramatic storm moon-break + distant thunderhead electric glow
    az_d = np.minimum(np.abs(u - 0.36), 1.0 - np.abs(u - 0.36))
    moon_break = np.exp(-((az_d / 0.15) ** 2 + ((v - 0.55) / 0.18) ** 2)) * (0.40 + 0.60 * (1.0 - cloud))
    az_d2 = np.minimum(np.abs(u - 0.80), 1.0 - np.abs(u - 0.80))
    bolt_glow = np.exp(-((az_d2 / 0.11) ** 2 + ((v - 0.60) / 0.14) ** 2)) * smoothstep(0.35, 0.80, c_mid)

    zenith_c = np.array([0.042, 0.054, 0.105], np.float32)
    storm_dark = np.array([0.085, 0.105, 0.165], np.float32)
    storm_mid = np.array([0.23, 0.27, 0.37], np.float32)
    silver_rim = np.array([0.70, 0.76, 0.88], np.float32)
    moon_warm = np.array([0.96, 0.90, 0.78], np.float32)
    abyss_mist = np.array([0.055, 0.070, 0.118], np.float32)

    elev_t = smoothstep(0.05, 0.68, v)[..., None]
    sky = zenith_c * (1.0 - elev_t) + storm_dark * elev_t
    c_body = smoothstep(0.24, 0.76, cloud)[..., None]
    sky = sky * (1.0 - c_body * 0.72) + storm_mid * (c_body * 0.72)
    sky += silver_rim * (rim_lit[..., None] * (0.35 + 0.65 * elev_t) * 0.58)
    sky += moon_warm * (moon_break[..., None] * 0.82)
    sky += np.array([0.50, 0.68, 1.00], np.float32) * (bolt_glow[..., None] * 0.52)

    hor_glow = np.exp(-(((v - 0.68) / 0.11) ** 2))[..., None]
    sky = sky * (1.0 - hor_glow * 0.28) + np.array([0.30, 0.36, 0.48], np.float32) * (hor_glow * 0.28)
    nadir = smoothstep(0.74, 0.99, v)[..., None]
    sky = sky * (1.0 - nadir * 0.84) + abyss_mist * (nadir * 0.84)

    sky = np.clip(sky, 0.0, 1.0)
    sky = np.clip(sky * 0.76 + (sky * sky * (3.0 - 2.0 * sky)) * 0.24, 0.0, 1.0)
    save_tex(sky, "sky_storm_panorama", size=(2048, 1024))


def rebuild_catalogs():
    allt = sorted(f[:-4] for f in os.listdir(TEX_DIR) if f.endswith(".png"))
    plain = ("ashlar", "cobble", "mossy", "timber", "rivets", "iron_trident", "wood_planks", "wood_door", "sandstone", "celtic")
    walls = [n for n in allt if n.startswith("wall_")]
    masonry = [n for n in walls if any(k in n for k in plain)]
    ornate = [n for n in walls if n not in masonry]
    flats = [n for n in allt if n.startswith("flat_") or n.startswith("sky_")]

    def draw_sheet(names, out_name, title, cols=5, tw=248):
        rows = (len(names) + cols - 1) // cols
        sh = Image.new("RGB", (cols * (tw + 14) + 14, rows * (tw + 34) + 60), (16, 15, 22))
        d = ImageDraw.Draw(sh)
        d.text((16, 18), f"FORSAKEN KINGDOM (v0.00.00.00.3) | MBSE PBR PAINTERLY FOUNDRY - {title} ({len(names)} assets)", fill=(244, 214, 142))
        for i, n in enumerate(names):
            im = Image.open(os.path.join(TEX_DIR, f"{n}.png")).convert("RGBA")
            if im.width > im.height * 1.5:
                im = im.resize((tw, int(tw * im.height / im.width)), Image.Resampling.LANCZOS)
            else:
                im = im.resize((tw, tw), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", im.size, (38, 36, 52, 255))
            bg.alpha_composite(im)
            x = 14 + (i % cols) * (tw + 14)
            y = 50 + (i // cols) * (tw + 34)
            sh.paste(bg.convert("RGB"), (x, y))
            d.text((x, y + im.height + 6), n, fill=(196, 202, 220))
        sh.save(os.path.join(PREV_DIR, out_name), "PNG", optimize=True)

    draw_sheet(masonry, "01_stone_masonry_sheet.png", "Masonry, Timber & Forged Iron Walls", cols=5)
    draw_sheet(ornate, "02_ornate_walls_catalog.png", "Tapestry Banners, Portcullis, Stained Glass & Reliefs", cols=5)
    draw_sheet(flats, "03_flats_and_sky_catalog.png", "Imperial Carpets, Temple Floors, Liquids & Storm Skybox", cols=5)
    print(f"Rebuilt texture catalogs: {len(masonry)} masonry, {len(ornate)} ornate, {len(flats)} flats/sky")


def main():
    t0 = time.time()
    steps = [
        ("wall_stone_ashlar", build_wall_stone_ashlar),
        ("wall_cobble_dark", build_wall_cobble_dark),
        ("wall_mossy_stone", build_wall_mossy_stone),
        ("wall_iron_rivets + wall_iron_trident", build_wall_iron_rivets_and_trident),
        ("wood & timber suite (5 textures)", build_wood_textures),
        ("sandstone suite (2 textures)", build_sandstone_textures),
        ("tapestry banners & forged portcullis (3 textures)", build_banners_and_portcullis),
        ("imperial carpets & bronze inlay (3 textures)", build_carpets_and_inlays),
        ("core stone/marble/obsidian/grate floors (6 textures)", build_core_floors),
        ("arcane runestone, trident tile, magma & water (4 textures)", build_arcane_and_liquids),
        ("panoramic storm skybox (2048x1024)", build_storm_skybox),
    ]
    for label, fn in steps:
        ts = time.time()
        fn()
        print(f"  [OK] {label} ({time.time() - ts:.2f}s)", flush=True)
    rebuild_catalogs()
    print(f"Texture Master Pass 2 complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
