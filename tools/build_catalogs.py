"""Rebuild the texture catalog sheets (visual-preview 01-03) from the current assets after the APainty pass."""
import os, sys
from PIL import Image, ImageDraw
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEX = os.path.join(ROOT, "assets", "textures"); PREV = os.path.join(ROOT, "visual-preview")
MASONRY = ["wall_stone_ashlar", "wall_cobble_dark", "wall_mossy_stone", "wall_sandstone_carved", "flat_stone_bricks", "flat_diamond_slate",
           "flat_stone_bronze_inlay", "wall_timber_plaster", "wall_wood_planks", "flat_wood_planks", "wall_iron_rivets"]


def sheet(names, cols, out, title, cell=256, tile=2):
    rows = (len(names) + cols - 1) // cols
    sh = Image.new("RGB", (cols * (cell + 8) + 8, rows * (cell + 26) + 44), (22, 20, 30)); d = ImageDraw.Draw(sh)
    d.text((10, 12), title, fill=(244, 214, 142))
    for i, n in enumerate(names):
        im = Image.open(os.path.join(TEX, n + ".png")).convert("RGBA")
        if n.startswith("sky"):
            im = im.resize((cell, cell // 2), Image.LANCZOS)
        else:
            im = im.resize((cell, cell), Image.LANCZOS)
        bg = Image.new("RGBA", im.size, (40, 36, 52, 255)); bg.alpha_composite(im)
        x = 8 + (i % cols) * (cell + 8); y = 44 + (i // cols) * (cell + 26)
        sh.paste(bg.convert("RGB"), (x, y)); d.text((x, y + im.height + 6), n, fill=(190, 182, 170))
    sh.save(os.path.join(PREV, out), optimize=True)


allt = sorted(f[:-4] for f in os.listdir(TEX) if f.endswith(".png"))
sheet(MASONRY, 4, "01_stone_masonry_sheet.png", "FORSAKEN KINGDOM (v0.00.00.00.5) | Masonry, floors, timber & iron after the APainty hand-paint pass (streaks, dust, chips, hairline cracks, moss)")
walls = [n for n in allt if n.startswith("wall_") and n not in MASONRY]
sheet(walls, 6, "02_ornate_walls_catalog.png", "Ornate walls catalog (relief, banners, stained glass, doors, portcullis)", cell=200)
flats = [n for n in allt if n.startswith("flat_") and n not in MASONRY] + ["sky_storm_panorama"]
sheet(flats, 5, "03_flats_and_sky_catalog.png", "Flats, liquids and skybox catalog", cell=220)
print("catalogs rebuilt", len(MASONRY), len(walls), len(flats))
