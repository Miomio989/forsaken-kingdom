"""
MBSE CG Foundry - Professional Pre-Rendered Gothic UI Artwork Generator (v0.00.00.00.4).
Replaces flat code-drawn HUD rectangles with beveled obsidian, hammered antique-gold
filigree frames, crimson-enamel corner gems, compass bezels, and a Gothic crosshair reticle.

Outputs:
  assets/ui/ui_zone_plaque.png
  assets/ui/ui_telemetry_bar.png
  assets/ui/ui_controls_strip.png
  assets/ui/ui_minimap_frame.png
  assets/ui/ui_toast_banner.png
  assets/ui/ui_crosshair.png
  visual-preview/22_ui_assets_showcase.png
"""
from __future__ import annotations
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UI_DIR = os.path.join(ROOT, "assets", "ui")
PREV_DIR = os.path.join(ROOT, "visual-preview")
os.makedirs(UI_DIR, exist_ok=True)
os.makedirs(PREV_DIR, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rework_textures import shade_pbr_mbse, smoothstep, norm01
from cg_shader import periodic_fbm


def build_gothic_panel(W: int, H: int, name: str, border: int = 12,
                       corner_gems: bool = True, inner_alpha: float = 0.84,
                       seed: int = 700, hollow_well: bool = False, pad_px: int = 8):
    """Render a 2x-supersampled sculpted obsidian + hammered-gold Gothic UI panel with drop shadow."""
    ss = 2
    Sw, Sh = W * ss, H * ss
    pad = pad_px * ss
    yy, xx = np.mgrid[0:Sh, 0:Sw].astype(np.float32)

    # Outer octagonal chamfered Gothic plaque silhouette
    x0, y0, x1, y1 = pad, pad, Sw - pad, Sh - pad
    ch = min(border * ss * 1.45, min(x1 - x0, y1 - y0) * 0.28)

    im_m = Image.new("L", (Sw, Sh), 0)
    d = ImageDraw.Draw(im_m)
    poly = [
        (x0 + ch, y0), (x1 - ch, y0), (x1, y0 + ch), (x1, y1 - ch),
        (x1 - ch, y1), (x0 + ch, y1), (x0, y1 - ch), (x0, y0 + ch),
    ]
    d.polygon(poly, fill=255)
    body = np.asarray(im_m.filter(ImageFilter.GaussianBlur(1.4)), np.float32) / 255.0
    body_s = smoothstep(0.35, 0.68, body)

    # Sculpted distance from chamfered panel boundary
    dist_in = ndi.distance_transform_edt(body_s > 0.5).astype(np.float32)
    bpx = border * ss

    # Tiered outer hammered-gold rim + dark iron inner bevel + thin inner gold pinstripe
    gold_outer = (1.0 - smoothstep(bpx * 0.52, bpx * 0.72, dist_in)) * body_s
    iron_step = smoothstep(bpx * 0.55, bpx * 0.70, dist_in) * (1.0 - smoothstep(bpx * 1.05, bpx * 1.25, dist_in))
    gold_pin = smoothstep(bpx * 1.15, bpx * 1.28, dist_in) * (1.0 - smoothstep(bpx * 1.40, bpx * 1.54, dist_in))
    well_mask = smoothstep(bpx * 1.35, bpx * 1.60, dist_in)

    # Ornate corner diamond bosses & crimson-enamel cabochon studs
    boss_m = np.zeros((Sh, Sw), np.float32)
    gem_m = np.zeros((Sh, Sw), np.float32)
    if corner_gems:
        cr = bpx * 0.85
        for cx in (x0 + bpx * 0.75, x1 - bpx * 0.75):
            for cy in (y0 + bpx * 0.75, y1 - bpx * 0.75):
                dm = (np.abs(xx - cx) + np.abs(yy - cy))
                boss_m = np.maximum(boss_m, 1.0 - smoothstep(cr * 0.78, cr * 1.05, dm))
                rg = np.hypot(xx - cx, yy - cy)
                gem_m = np.maximum(gem_m, 1.0 - smoothstep(cr * 0.30, cr * 0.42, rg))

    # Subtle gothic filigree diamond scrollwork along top & bottom gold rims
    scroll = (0.5 + 0.5 * np.cos((xx - Sw * 0.5) / (12.0 * ss) * math.tau)) * (gold_outer * (1.0 - boss_m))

    # Tileable brushed-metal & obsidian micro-texture (using power-of-2 noise cropped/tiled smoothly)
    ns = 512
    n_met = periodic_fbm(ns, ns, 8, 4, seed=seed)
    n_obs = periodic_fbm(ns, ns, 6, 5, seed=seed + 17)
    yi = (yy.astype(np.int32)) % ns
    xi = (xx.astype(np.int32)) % ns
    nm = n_met[yi, xi]
    no = n_obs[yi, xi]

    # Heightmap: sculpted rounded gold bezel + recessed dark obsidian well + raised corner bosses + gems
    rim_profile = np.sin(np.clip(dist_in / max(bpx * 0.72, 1.0), 0, 1) * math.pi)
    h = np.clip(
        0.22 * well_mask
        + (0.48 + 0.34 * rim_profile + 0.08 * scroll) * gold_outer
        + 0.40 * iron_step
        + 0.54 * gold_pin
        + 0.78 * boss_m
        + 0.94 * gem_m
        + (nm - 0.5) * 0.06 * (gold_outer + iron_step + boss_m)
        + (no - 0.5) * 0.04 * well_mask,
        0.0, 1.0
    )

    # PBR Albedo, Roughness, Metalness
    obs_c = np.array([0.052, 0.058, 0.088], np.float32) * (0.78 + 0.44 * no[..., None])
    # Subtle dark vertical vignette gradient inside the plaque well
    vy = np.clip((yy - y0) / max(1.0, (y1 - y0)), 0, 1)[..., None]
    obs_c *= (1.14 - 0.32 * vy)
    iron_c = np.array([0.16, 0.18, 0.23], np.float32) * (0.78 + 0.42 * nm[..., None])
    gold_c = np.array([0.88, 0.65, 0.22], np.float32) * (0.76 + 0.44 * nm[..., None])
    gem_c = np.array([0.78, 0.06, 0.09], np.float32)

    gold_any = np.clip(np.maximum(gold_outer, np.maximum(gold_pin, boss_m)), 0, 1)
    alb = obs_c * (1.0 - iron_step[..., None]) + iron_c * iron_step[..., None]
    alb = alb * (1.0 - gold_any[..., None]) + gold_c * gold_any[..., None]
    alb = alb * (1.0 - gem_m[..., None]) + gem_c * gem_m[..., None]

    rough = np.clip(0.55 * well_mask + 0.34 * iron_step + 0.22 * gold_any + 0.10 * gem_m, 0.08, 0.85)
    metal = np.clip(0.12 * well_mask + 0.86 * iron_step + 0.94 * gold_any, 0.0, 0.96) * (1.0 - gem_m)
    emis = gem_m[..., None] * np.array([0.28, 0.03, 0.04], np.float32)

    lit = shade_pbr_mbse(alb, h, rough=rough, metal=metal, normal_strength=7.5, ao_strength=0.52,
                         emis=emis, brush_seed=seed + 33, brush_amt=0.04, sat_boost=1.18, edge_boost=0.34)

    # Alpha mask: opaque metal frame, subtly translucent dark obsidian well (or transparent for minimap overlay) + soft drop shadow!
    sh_alpha = np.roll(np.roll(ndi.gaussian_filter(body_s, 4.5 * ss), 3 * ss, axis=0), 2 * ss, axis=1) * 0.62
    well_a = (0.76 if hollow_well else inner_alpha)
    fg_a = body_s * np.clip(well_a + (1.0 - well_a) * np.clip(gold_any + iron_step + gem_m, 0, 1), 0.0, 1.0)
    out_a = np.clip(fg_a + sh_alpha * (1.0 - fg_a), 0.0, 1.0)
    out_rgb = np.where(out_a[..., None] > 1e-4, (lit * fg_a[..., None]) / np.maximum(out_a[..., None], 1e-4), 0.0)

    rgba = np.concatenate([np.clip(out_rgb, 0, 1), out_a[..., None]], axis=-1)
    im = Image.fromarray((rgba * 255.0 + 0.5).astype(np.uint8), "RGBA")
    im = im.resize((W, H), Image.Resampling.LANCZOS)
    out_p = os.path.join(UI_DIR, f"{name}.png")
    im.save(out_p, "PNG", optimize=True)
    return im


def build_crosshair():
    """Sculpted gilded-gold Gothic diamond crosshair reticle with ruby pinpoint."""
    S = 96
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx, dy = xx - S * 0.5, yy - S * 0.5
    rad = np.hypot(dx, dy)
    ax, ay = np.abs(dx), np.abs(dy)

    # 4 tapered golden Gothic needle ticks + delicate outer diamond ring + tiny ruby center dot
    h_tick = smoothstep(3.2, 1.0, ay) * smoothstep(9.0, 12.0, ax) * (1.0 - smoothstep(26.0, 32.0, ax))
    v_tick = smoothstep(3.2, 1.0, ax) * smoothstep(9.0, 12.0, ay) * (1.0 - smoothstep(26.0, 32.0, ay))
    diam = 1.0 - smoothstep(1.2, 2.8, np.abs((ax + ay) - 18.0))
    dot = 1.0 - smoothstep(2.2, 4.0, rad)

    gold_m = np.clip(np.maximum(np.maximum(h_tick, v_tick), diam * 0.82), 0, 1)
    shadow = ndi.gaussian_filter(np.clip(gold_m + dot, 0, 1), 2.4) * 0.72
    rgb = np.zeros((S, S, 3), np.float32)
    rgb += gold_m[..., None] * np.array([0.96, 0.78, 0.36], np.float32)
    rgb = rgb * (1.0 - dot[..., None]) + np.array([1.0, 0.24, 0.20], np.float32) * dot[..., None]
    a = np.clip(np.maximum(gold_m * 0.92, dot) + shadow * (1.0 - np.maximum(gold_m, dot)), 0, 1)
    out_rgb = np.where(a[..., None] > 1e-4, rgb * np.maximum(gold_m, dot)[..., None] / np.maximum(a[..., None], 1e-4), 0.0)
    im = Image.fromarray((np.concatenate([np.clip(out_rgb, 0, 1), a[..., None]], axis=-1) * 255 + 0.5).astype(np.uint8), "RGBA")
    im = im.resize((48, 48), Image.Resampling.LANCZOS)
    im.save(os.path.join(UI_DIR, "ui_crosshair.png"), "PNG", optimize=True)
    return im


def main():
    plaque = build_gothic_panel(476, 84, "ui_zone_plaque", border=8, corner_gems=True, inner_alpha=0.86, seed=701, pad_px=6)
    telem = build_gothic_panel(404, 52, "ui_telemetry_bar", border=6, corner_gems=True, inner_alpha=0.86, seed=702, pad_px=4)
    strip = build_gothic_panel(1140, 42, "ui_controls_strip", border=5, corner_gems=False, inner_alpha=0.84, seed=703, pad_px=4)
    mmap = build_gothic_panel(272, 272, "ui_minimap_frame", border=9, corner_gems=True, inner_alpha=0.88, seed=704, hollow_well=True, pad_px=6)
    toast = build_gothic_panel(460, 52, "ui_toast_banner", border=6, corner_gems=True, inner_alpha=0.90, seed=705, pad_px=4)
    xhair = build_crosshair()

    # Build MBSE UI Showcase preview sheet
    sh = Image.new("RGB", (1240, 560), (20, 19, 28))
    d = ImageDraw.Draw(sh)
    d.text((22, 16), "FORSAKEN KINGDOM (v0.00.00.00.4) | MBSE PRE-RENDERED GOTHIC UI ASSETS (assets/ui/)", fill=(244, 214, 142))
    def paste_rgba(im, x, y, label):
        sh.paste(im, (x, y), im)
        d.text((x + 6, y + im.height + 4), label, fill=(192, 198, 218))
    paste_rgba(plaque, 24, 58, "ui_zone_plaque.png (476x84)")
    paste_rgba(telem, 24, 174, "ui_telemetry_bar.png (392x46)")
    paste_rgba(toast, 24, 254, "ui_toast_banner.png (440x46)")
    paste_rgba(xhair.resize((96, 96), Image.Resampling.LANCZOS), 540, 110, "ui_crosshair.png (48x48, 2x zoom)")
    paste_rgba(mmap, 820, 58, "ui_minimap_frame.png (268x268)")
    paste_rgba(strip, 24, 430, "ui_controls_strip.png (1120x38)")
    sh.save(os.path.join(PREV_DIR, "22_ui_assets_showcase.png"), "PNG", optimize=True)
    print("Built 6 Gothic UI assets in assets/ui/ + visual-preview/22_ui_assets_showcase.png")


if __name__ == "__main__":
    main()
