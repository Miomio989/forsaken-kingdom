"""
Integrates and raster-finishes high-detail painterly sculptural reliefs and stained glass
assets into the 512x512 MBSE Forsaken Kingdom texture atlas with cohesive color grading,
vibrance matching, subtle vignette/bevel edge integration, and crisp sharpening.
"""
import os, sys
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from cg_shader import make_contact_sheet, save_512_texture, periodic_fbm, domain_warp, shade_pbr_painterly

HERO_SRC = "/app/.ref-inspect/hero_gen"
OUT_DIR = os.path.join(ROOT, "assets", "textures")
PREV_DIR = os.path.join(ROOT, "visual-preview")

HERO_SPECS = [
    ("wall_stained_glass_arch", 1.18, 1.06, 0.90),
    ("wall_stained_glass_eye",  1.18, 1.06, 0.90),
    ("wall_guardian_statue",    1.04, 1.08, 0.85),
    ("wall_gargoyle_relief",    1.06, 1.08, 0.85),
    ("wall_obsidian_skull",     1.12, 1.06, 0.88),
    ("wall_knights_relief",     1.12, 1.06, 0.88),
    ("wall_green_temple",       1.14, 1.06, 0.86),
    ("wall_demon_relief",       1.10, 1.08, 0.88),
]

for name, sat, contrast, sharp in HERO_SPECS:
    src = os.path.join(HERO_SRC, f"{name}.png")
    im = Image.open(src).convert("RGB")
    # Center-crop to square if slightly rectangular
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
    im = im.resize((512, 512), Image.Resampling.LANCZOS)
    im = ImageEnhance.Color(im).enhance(sat)
    im = ImageEnhance.Contrast(im).enhance(contrast)
    im = im.filter(ImageFilter.UnsharpMask(radius=1.1, percent=int(65 * sharp), threshold=2))
    im.save(os.path.join(OUT_DIR, f"{name}.png"), "PNG", optimize=True)
    print(f"Polished hero texture -> {name}.png")

# Deepen flat_crimson_carpet to rich royal blood-velvet (less neon)
S = 1024
c_macro = domain_warp(periodic_fbm(S, S, base_freq=5, octaves=6, seed=385), strength=24.0, freq=4, seed=386)
c_weave = periodic_fbm(S, S, base_freq=28, octaves=4, seed=387)
alb = np.stack([
    0.34 + 0.34 * c_macro,
    0.015 + 0.045 * (c_macro ** 1.6),
    0.025 + 0.055 * (c_macro ** 1.6),
], axis=-1) * (0.84 + 0.28 * c_weave[..., None])
h_full = np.clip(0.5 + (c_macro - 0.5) * 0.28 + (c_weave - 0.5) * 0.14, 0.0, 1.0)
lit = shade_pbr_painterly(alb, h_full, normal_strength=4.5, ao_strength=0.62,
                          spec_intensity=0.16, edge_wear_strength=0.06, painterly_seed=388, saturation_boost=1.14)
save_512_texture(lit, os.path.join(OUT_DIR, "flat_crimson_carpet.png"))

# Re-render Contact Sheet 02 (13 ornate walls -> 4 cols x 4 rows? Let's show the 12 core ornate + demon relief!)
walls2 = [
    ("wall_banner_crimson", os.path.join(OUT_DIR, "wall_banner_crimson.png")),
    ("wall_banner_cobalt", os.path.join(OUT_DIR, "wall_banner_cobalt.png")),
    ("wall_stained_glass_arch", os.path.join(OUT_DIR, "wall_stained_glass_arch.png")),
    ("wall_stained_glass_eye", os.path.join(OUT_DIR, "wall_stained_glass_eye.png")),
    ("wall_green_temple", os.path.join(OUT_DIR, "wall_green_temple.png")),
    ("wall_obsidian_skull", os.path.join(OUT_DIR, "wall_obsidian_skull.png")),
    ("wall_gargoyle_relief", os.path.join(OUT_DIR, "wall_gargoyle_relief.png")),
    ("wall_guardian_statue", os.path.join(OUT_DIR, "wall_guardian_statue.png")),
    ("wall_knights_relief", os.path.join(OUT_DIR, "wall_knights_relief.png")),
    ("wall_demon_relief", os.path.join(OUT_DIR, "wall_demon_relief.png")),
    ("wall_celtic_knot_wood", os.path.join(OUT_DIR, "wall_celtic_knot_wood.png")),
    ("wall_iron_portcullis", os.path.join(OUT_DIR, "wall_iron_portcullis.png")),
]
make_contact_sheet(
    walls2,
    os.path.join(PREV_DIR, "02_ornate_walls_catalog.png"),
    cols=4, thumb=256,
    title="FORSAKEN KINGDOM | MBSE CG TEXTURE FOUNDRY - BATCH 2A (BANNERS, STAINED GLASS & SCULPTURAL RELIEFS, 512x512)"
)

flats2 = [
    ("flat_chaos_star", os.path.join(OUT_DIR, "flat_chaos_star.png")),
    ("flat_crimson_carpet", os.path.join(OUT_DIR, "flat_crimson_carpet.png")),
    ("flat_trident_tile", os.path.join(OUT_DIR, "flat_trident_tile.png")),
    ("flat_green_marble", os.path.join(OUT_DIR, "flat_green_marble.png")),
    ("flat_moss_stone", os.path.join(OUT_DIR, "flat_moss_stone.png")),
    ("flat_wood_planks", os.path.join(OUT_DIR, "flat_wood_planks.png")),
    ("flat_obsidian_panel", os.path.join(OUT_DIR, "flat_obsidian_panel.png")),
    ("flat_stone_bronze_inlay", os.path.join(OUT_DIR, "flat_stone_bronze_inlay.png")),
    ("flat_cobalt_runestone", os.path.join(OUT_DIR, "flat_cobalt_runestone.png")),
    ("flat_cobalt_water", os.path.join(OUT_DIR, "flat_cobalt_water.png")),
    ("flat_lava_magma", os.path.join(OUT_DIR, "flat_lava_magma.png")),
    ("sky_storm_panorama (2048x1024)", os.path.join(OUT_DIR, "sky_storm_panorama.png")),
]
make_contact_sheet(
    flats2,
    os.path.join(PREV_DIR, "03_flats_and_sky_catalog.png"),
    cols=4, thumb=256,
    title="FORSAKEN KINGDOM | MBSE CG TEXTURE FOUNDRY - BATCH 2B (IMPERIAL FLATS, LIQUIDS & STORM SKYBOX)"
)
print("Updated contact sheets 02 and 03 ready!")
