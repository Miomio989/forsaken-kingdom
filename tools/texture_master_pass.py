"""
MBSE CG Foundry - Texture Master Pass (v0.00.00.00.2).

Raster finishing over the SVG-vector-authored texture suite so every wall / flat / sky shares the art direction of the new
PBR-baked sprites. All filters run in wrap mode, so seamless tiling is preserved exactly:
  1. multi-scale clarity (local-contrast / unsharp in luminance only)   - restores sculptural depth, no pixel mosaic
  2. cavity ambient occlusion (difference-of-gaussians)                  - darkens mortar, cracks & carved recesses
  3. directional edge light from the upper-left key                      - warm rim on raised edges (matches sprite key)
  4. adaptive vibrance + MBSE split-tone grade (cool shadows / warm highlights) with a gentle filmic S-curve
  5. tileable micro-grain to kill gradient banding
Self-emissive surfaces (lava, water, stained glass) only receive clarity + vibrance.  The pass is idempotent: processed
files carry a PNG text flag (fk_master) and are skipped on re-runs.  Also rebuilds the dev catalog sheets.

    python tools/texture_master_pass.py
"""
from __future__ import annotations
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo
from scipy import ndimage as ndi

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEX = os.path.join(ROOT, "assets", "textures")
PREV = os.path.join(ROOT, "visual-preview")
EMISSIVE = ("flat_lava_magma", "flat_cobalt_water", "wall_stained_glass_arch", "wall_stained_glass_eye")
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def g(a, s):
    return ndi.gaussian_filter(a, s, mode="wrap")


def tile_noise(h, w, seed):
    r = np.random.default_rng(seed)
    n = r.standard_normal((h // 2, w // 2)).astype(np.float32)
    n = ndi.zoom(n, 2, order=1, mode="grid-wrap", grid_mode=True)
    return n[:h, :w]


def master(rgb: np.ndarray, name: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    emis = name in EMISSIVE
    sky = name.startswith("sky_")
    L = rgb @ LUMA
    # 1. clarity (two scales, luminance-weighted)
    c = (L - g(L, 10.0)) * 0.55 + (L - g(L, 2.2)) * 0.45
    gain = 1.0 + np.clip(c / (g(L, 10.0) + 0.12), -0.5, 0.6) * (0.55 if not sky else 0.3)
    out = rgb * gain[..., None]
    if not emis and not sky:
        # 2. cavity AO
        cav = np.clip(g(L, 2.6) - L, 0, None)
        out = out * (1.0 - np.clip(cav * 3.4, 0, 0.30))[..., None]
        # 3. edge light from upper-left (directional derivative of a lightly blurred height proxy)
        hp = g(L, 1.1)
        d = (np.roll(hp, 1, 1) - np.roll(hp, -1, 1)) * 0.5 + (np.roll(hp, 1, 0) - np.roll(hp, -1, 0)) * 0.5
        rim = np.clip(d * 2.4, -0.25, 0.25)
        out = out + np.where(rim[..., None] > 0, rim[..., None] * np.array([1.0, 0.86, 0.66], np.float32) * 0.5, rim[..., None] * 0.45)
    # 4. adaptive vibrance + split-tone + S-curve
    lum = out @ LUMA
    mx = out.max(-1); mn = out.min(-1)
    sat = (mx - mn) / (mx + 1e-4)
    vib = 1.0 + (0.16 if not sky else 0.08) * (1.0 - sat)
    out = lum[..., None] + (out - lum[..., None]) * vib[..., None]
    t = np.clip(lum, 0, 1)[..., None]
    out = out + (1 - t) ** 2 * np.array([-0.006, 0.0, 0.014], np.float32) + t ** 2 * np.array([0.012, 0.006, -0.008], np.float32)
    out = np.clip(out, 0, 1)
    out = out + (out * out * (3 - 2 * out) - out) * 0.22
    # 5. micro-grain
    n = tile_noise(h, w, abs(hash(name)) % 10000) * 0.010
    out = out + n[..., None]
    return np.clip(out, 0, 1)


def run():
    done = skipped = 0
    for fn in sorted(os.listdir(TEX)):
        if not fn.endswith(".png"):
            continue
        p = os.path.join(TEX, fn); name = fn[:-4]
        im = Image.open(p)
        if im.info.get("fk_master") == "1":
            skipped += 1; continue
        im = im.convert("RGBA"); arr = np.asarray(im, np.float32) / 255.0
        rgb, a = arr[..., :3], arr[..., 3:]
        res = master(rgb, name)
        res = np.where(a > 0.004, res, rgb)           # keep fully-transparent texels untouched
        outim = Image.fromarray((np.concatenate([res, a], -1) * 255 + 0.5).astype(np.uint8), "RGBA")
        info = PngInfo(); info.add_text("fk_master", "1"); info.add_text("fk_pipeline", "svg-vector + raster master pass v2")
        outim.save(p, optimize=True, pnginfo=info)
        done += 1
    print(f"master pass: {done} processed, {skipped} already graded")


def sheet(names, out_name, title, cols=6, tw=240):
    th = tw
    rows = (len(names) + cols - 1) // cols
    sh = Image.new("RGB", (cols * (tw + 14) + 14, rows * (th + 34) + 58), (20, 19, 28)); d = ImageDraw.Draw(sh)
    d.text((16, 16), f"FORSAKEN KINGDOM | MBSE TEXTURE FOUNDRY - {title}  (master-graded, {len(names)} textures)", fill=(244, 214, 142))
    for i, n in enumerate(names):
        im = Image.open(os.path.join(TEX, n + ".png")).convert("RGBA")
        if im.width > im.height * 1.5:
            im = im.resize((tw, int(tw * im.height / im.width)), Image.LANCZOS)
        else:
            im = im.resize((tw, th), Image.LANCZOS)
        chk = Image.new("RGBA", im.size, (52, 48, 66, 255)); chk.alpha_composite(im)
        x = 14 + (i % cols) * (tw + 14); y = 48 + (i // cols) * (th + 34)
        sh.paste(chk.convert("RGB"), (x, y)); d.text((x, y + im.height + 6), n, fill=(190, 196, 215))
    sh.save(os.path.join(PREV, out_name), optimize=True)


def catalogs():
    allt = sorted(f[:-4] for f in os.listdir(TEX) if f.endswith(".png"))
    plain = ("ashlar", "cobble", "mossy", "timber", "rivets", "iron_trident", "wood_planks", "wood_door", "sandstone", "celtic", "stone")
    walls = [n for n in allt if n.startswith("wall_")]
    masonry = [n for n in walls if any(k in n for k in plain)]
    ornate = [n for n in walls if n not in masonry]
    flats = [n for n in allt if n.startswith("flat_") or n.startswith("sky_")]
    sheet(masonry, "01_stone_masonry_sheet.png", "Masonry, Timber & Iron Walls", cols=5)
    sheet(ornate, "02_ornate_walls_catalog.png", "Ornate Walls, Banners, Glass & Reliefs", cols=5)
    sheet(flats, "03_flats_and_sky_catalog.png", "Floors, Liquids & Storm Sky", cols=5)
    print("catalog sheets rebuilt:", len(masonry), len(ornate), len(flats))


if __name__ == "__main__":
    os.makedirs(PREV, exist_ok=True)
    run(); catalogs()
