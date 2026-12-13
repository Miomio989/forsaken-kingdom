"""
MBSE CG Foundry - APainty hand-paint pass over the level textures (v0.00.00.00.5).
Workflow per texture (like a texture artist repainting a tileable in Photoshop):
  1. roll the tile by half so the seams sit in the middle of the canvas, keep every stroke >= 36 px away from the canvas edge
     -> the painted result stays perfectly seamless once rolled back;
  2. open the PNG in APainty (https://github.com/Miomio989/APainty) and paint on separate layers with real brushes:
       grime   (airbrush, multiply)  - soot / damp streaks running down from ledges, pressure-tapered
       dust    (chalk,  soft-light)  - pale dry-brush dust on the lit edges
       wear    (pencil, normal)      - chipped arris highlights and scratches
       cracks  (ink,    multiply)    - wandering hairline fractures with tapered ends and a light bevel stroke beside them
       moss / rust / stains (sponge / watercolor / oil impasto) depending on the material family
       glaze   (oil,    overlay)     - broad warm / cool glaze strokes that unify the tile painterly
  3. export, roll back, verify the wrap seam.
Usage: python tools/apainty_texture_pass.py [names...]
"""
from __future__ import annotations
import os, random, subprocess, sys, math, shutil
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEX = os.path.join(ROOT, "assets", "textures")
AP = os.environ.get("APAINTY_BIN", "/tmp/APainty/bin/apainty.js")
WORK = "/tmp/ap_work"
LO, HI = 40, 472

# family recipes: grime colour, dust colour, chips colour, crack colour, extras
RECIPES = {
    "wall_stone_ashlar":      dict(fam="stone", grime="#2b231c", dust="#d8cfb8", chip="#efe3c8", seed=11, moss=0.0, cracks=7, glaze=("#ffb060", "#5070b0")),
    "wall_cobble_dark":       dict(fam="stone", grime="#171512", dust="#9aa0a8", chip="#c8ccd2", seed=12, moss=0.25, cracks=6, glaze=("#e08850", "#406090")),
    "wall_mossy_stone":       dict(fam="stone", grime="#1c2314", dust="#b8c09a", chip="#d8e0b0", seed=13, moss=1.0, cracks=6, glaze=("#c8b060", "#305070")),
    "wall_sandstone_carved":  dict(fam="stone", grime="#3a2a1a", dust="#f0dfb0", chip="#fff0c8", seed=14, moss=0.0, cracks=5, glaze=("#ffc070", "#6070a0")),
    "flat_stone_bricks":      dict(fam="floor", grime="#231c16", dust="#cfc6b0", chip="#e8dcc0", seed=15, moss=0.15, cracks=7, glaze=("#e0a060", "#405880")),
    "flat_diamond_slate":     dict(fam="floor", grime="#14161c", dust="#8890a0", chip="#c0c8d8", seed=16, moss=0.0, cracks=6, glaze=("#c08850", "#304878")),
    "flat_stone_bronze_inlay": dict(fam="floor", grime="#1e1812", dust="#b8a888", chip="#ffd890", seed=17, moss=0.0, cracks=5, glaze=("#e8a050", "#385078")),
    "wall_timber_plaster":    dict(fam="wood", grime="#2a1c10", dust="#e8dcc0", chip="#f6ecd0", seed=18, moss=0.0, cracks=6, glaze=("#e09860", "#506088")),
    "wall_wood_planks":       dict(fam="wood", grime="#1c1008", dust="#c8a070", chip="#f0c890", seed=19, moss=0.0, cracks=8, glaze=("#e89050", "#405070")),
    "flat_wood_planks":       dict(fam="wood", grime="#1c1008", dust="#c8a070", chip="#f0c890", seed=20, moss=0.0, cracks=8, glaze=("#e89050", "#405070")),
    "wall_iron_rivets":       dict(fam="iron", grime="#100e0e", dust="#6a7280", chip="#c8d0e0", seed=21, moss=0.0, cracks=3, glaze=("#c88858", "#304060")),
    # ---- v0.00.00.00.5 [3/8]: second batch (reliefs, statuary, door, grate, floors) -----------------------------------------
    "flat_sandstone_diamond": dict(fam="floor", grime="#3a2a1a", dust="#f0dfb0", chip="#fff0c8", seed=31, moss=0.0, cracks=5, glaze=("#ffc070", "#6070a0")),
    "flat_moss_stone":        dict(fam="floor", grime="#1c2314", dust="#b8c09a", chip="#d8e0b0", seed=32, moss=1.0, cracks=6, glaze=("#c8b060", "#305070")),
    "flat_green_marble":      dict(fam="floor", grime="#101c16", dust="#c8e0d0", chip="#e8fff0", seed=33, moss=0.0, cracks=4, glaze=("#e0c080", "#306068")),
    "flat_trident_tile":      dict(fam="floor", grime="#14161c", dust="#98a0b0", chip="#d0d8e8", seed=34, moss=0.0, cracks=5, glaze=("#c08850", "#304878")),
    "flat_obsidian_panel":    dict(fam="floor", grime="#08080c", dust="#7a7090", chip="#b8b0d0", seed=35, moss=0.0, cracks=4, glaze=("#a06070", "#303a70")),
    "flat_iron_grate":        dict(fam="iron", grime="#100e0e", dust="#6a7280", chip="#c8d0e0", seed=36, moss=0.0, cracks=2, glaze=("#c88858", "#304060")),
    "wall_iron_portcullis":   dict(fam="iron", grime="#0e0c0c", dust="#6a7280", chip="#c8d0e0", seed=37, moss=0.0, cracks=2, glaze=("#c88858", "#304060")),
    "wall_iron_trident":      dict(fam="iron", grime="#100e0e", dust="#6a7280", chip="#c8d0e0", seed=38, moss=0.0, cracks=3, glaze=("#c88858", "#304060")),
    "wall_wood_door":         dict(fam="wood", grime="#1c1008", dust="#c8a070", chip="#f0c890", seed=39, moss=0.0, cracks=6, glaze=("#e89050", "#405070")),
    "wall_celtic_knot_wood":  dict(fam="wood", grime="#1c1008", dust="#c8a070", chip="#f0c890", seed=40, moss=0.0, cracks=4, glaze=("#e89050", "#405070")),
    "wall_green_temple":      dict(fam="stone", grime="#101c16", dust="#b8d0c0", chip="#e0f0e0", seed=41, moss=0.35, cracks=5, glaze=("#d0c070", "#306068")),
    "wall_demon_relief":      dict(fam="stone", grime="#1a1210", dust="#c8b8a8", chip="#f0e0d0", seed=42, moss=0.0, cracks=5, glaze=("#e08850", "#404878")),
    "wall_gargoyle_relief":   dict(fam="stone", grime="#171512", dust="#aab0b0", chip="#d8dcdc", seed=43, moss=0.3, cracks=5, glaze=("#e0a060", "#405880")),
    "wall_knights_relief":    dict(fam="stone", grime="#1a1612", dust="#c0b8a0", chip="#ece4c8", seed=44, moss=0.0, cracks=5, glaze=("#e0a060", "#405880")),
    "wall_guardian_statue":   dict(fam="stone", grime="#1a1814", dust="#b8b8b0", chip="#e8e8e0", seed=45, moss=0.2, cracks=4, glaze=("#e0b070", "#405070")),
    "wall_obsidian_skull":    dict(fam="stone", grime="#08080c", dust="#8a80a0", chip="#c0b8d8", seed=46, moss=0.0, cracks=4, glaze=("#b06070", "#303a70")),
    # ---- v0.00.00.00.5 [5/8]: cloth family (velvet banners, damask carpets) + arcane runestone ------------------------------
    "wall_banner_crimson":    dict(fam="cloth", grime="#1c0508", dust="#e8a8a0", chip="#ffd890", seed=51, moss=0.0, cracks=0, glaze=("#ff9060", "#402060")),
    "wall_banner_cobalt":     dict(fam="cloth", grime="#050a1c", dust="#a0b8f0", chip="#ffe0a0", seed=52, moss=0.0, cracks=0, glaze=("#ffb060", "#2040a0")),
    "flat_crimson_carpet":    dict(fam="cloth", grime="#1c0508", dust="#e8a8a0", chip="#ffd890", seed=53, moss=0.0, cracks=0, glaze=("#ff9060", "#402060"), flat=True),
    "flat_chaos_star":        dict(fam="cloth", grime="#14081c", dust="#d0a8e8", chip="#ffd890", seed=54, moss=0.0, cracks=0, glaze=("#ff8060", "#4030a0"), flat=True),
    "flat_cobalt_runestone":  dict(fam="floor", grime="#050a1c", dust="#8aa0d8", chip="#b8d8ff", seed=55, moss=0.0, cracks=5, glaze=("#6080e0", "#203080")),
}


def R(rnd, a, b):
    return rnd.uniform(a, b)


def pts(lst):
    return " ".join(f"{x:.0f},{y:.0f}" for x, y in lst)


def wander(rnd, x, y, n, step, ang0, jitter, bounds=(LO, HI)):
    out = [(x, y)]; a = ang0
    for _ in range(n):
        a += R(rnd, -jitter, jitter); x += math.cos(a) * step; y += math.sin(a) * step
        x = min(max(x, bounds[0]), bounds[1]); y = min(max(y, bounds[0]), bounds[1]); out.append((x, y))
    return out


def sp(rnd, i, n):
    """Jittered-grid (stratified) position: strokes are spread evenly so no tile has a stamp-like hot spot."""
    g = math.ceil(math.sqrt(n)); cx = (i % g + rnd.random()) / g; cy = ((i // g) % g + rnd.random()) / g
    return LO + cx * (HI - LO), LO + cy * (HI - LO)


def script_for(name, r, density=1.0):
    rnd = random.Random(r["seed"]); L = []
    A = L.append
    fam = r["fam"]
    n = lambda k: max(1, int(k * density))
    # ---- grime: fine soot / damp streaks running down from the ledges (many, slender, light)
    A(f'layer new name=grime blend=multiply opacity={0.85 if fam not in ("iron", "cloth") else 0.6 if fam == "iron" else 0.42}')
    N = n(30 if fam not in ("floor",) and not r.get("flat") else 20)
    for i in range(N):
        x, y = sp(rnd, i, N); ln = R(rnd, 36, 100)
        if fam == "floor" or r.get("flat"):
            p = wander(rnd, x, y, 3, ln / 3, R(rnd, 0, 6.28), 0.9)
        else:
            p = [(x, y), (x + R(rnd, -4, 4), y + ln * 0.5), (x + R(rnd, -7, 7), min(HI, y + ln))]
        A(f'stroke pts="{pts(p)}" brush=airbrush size={R(rnd, 5, 15):.0f} flow={R(rnd, 0.10, 0.22):.2f} opacity={R(rnd, 0.25, 0.55):.2f} color={r["grime"]} p=bell')
    # ---- family layers
    if r["moss"] > 0:
        A("layer new name=moss blend=normal opacity=0.8")
        M = n(int(16 * r["moss"]) + 3)
        for i in range(M):
            cx, cy = sp(rnd, i, M)
            p = wander(rnd, cx - 14, cy, 3, 14, R(rnd, -0.4, 0.4), 0.5)
            A(f'stroke pts="{pts(p)}" brush=sponge size={R(rnd, 9, 20):.0f} opacity={R(rnd, 0.28, 0.55):.2f} color=#3c5c2a')
            A(f'stroke pts="{pts([(x + 2, y - 2) for x, y in p])}" brush=oil size={R(rnd, 3, 6):.0f} opacity=0.4 color=#7a9a44')
    if fam == "iron":
        A("layer new name=rust blend=multiply opacity=0.7")
        N = n(16)
        for i in range(N):
            x, y = sp(rnd, i, N)
            A(f'stroke pts="{pts([(x, y), (x + R(rnd, -4, 4), y + 40), (x + R(rnd, -6, 6), min(HI, y + R(rnd, 60, 120)))])}" brush=watercolor size={R(rnd, 4, 10):.0f} flow=0.3 opacity=0.5 color=#7a3a14 p=fall')
    if fam in ("floor", "stone"):
        A("layer new name=stain blend=multiply opacity=0.35")
        N = n(4)
        for i in range(N):
            cx, cy = sp(rnd, i, N)
            A(f'stroke pts="{pts(wander(rnd, cx, cy, 3, 18, R(rnd, 0, 6.28), 1.2))}" brush=watercolor size={R(rnd, 16, 30):.0f} flow=0.25 opacity=0.5 color=#4a1612')
    if fam == "cloth":
        # soft vertical drape folds (multiply) + sheen along the fold crests (soft-light) + pulled threads / frayed wear (fine pencil)
        flat = r.get("flat", False)
        A("layer new name=folds blend=multiply opacity=0.55")
        N = n(14)
        for i in range(N):
            x, y = sp(rnd, i, N); ln = R(rnd, 90, 200)
            q = [(x, y), (x + R(rnd, -8, 8), y + ln * 0.5), (x + R(rnd, -14, 14), min(HI, y + ln))] if not flat else wander(rnd, x, y, 3, ln / 3, R(rnd, 0, 6.28), 0.7)
            A(f'stroke pts="{pts(q)}" brush=airbrush size={R(rnd, 14, 30):.0f} flow=0.14 opacity={R(rnd, 0.25, 0.5):.2f} color={r["grime"]} p=bell')
        A("layer new name=sheen blend=soft-light opacity=0.7")
        for i in range(N):
            x, y = sp(rnd, i + 3, N); ln = R(rnd, 70, 150)
            q = [(x + 9, y), (x + 9 + R(rnd, -6, 6), y + ln * 0.5), (x + 9 + R(rnd, -10, 10), min(HI, y + ln))] if not flat else wander(rnd, x, y, 3, ln / 3, R(rnd, 0, 6.28), 0.7)
            A(f'stroke pts="{pts(q)}" brush=airbrush size={R(rnd, 6, 14):.0f} flow=0.2 opacity={R(rnd, 0.3, 0.55):.2f} color={r["dust"]} p=bell')
        A("layer new name=threads blend=normal opacity=0.55")
        N = n(26)
        for i in range(N):
            x, y = sp(rnd, i, N); ln = R(rnd, 10, 26)
            a0 = math.pi / 2 + R(rnd, -0.25, 0.25) if i % 3 else R(rnd, -0.2, 0.2)
            A(f'stroke pts="{pts([(x, y), (x + math.cos(a0) * ln * 0.5 + R(rnd, -1.5, 1.5), y + math.sin(a0) * ln * 0.5), (x + math.cos(a0) * ln, y + math.sin(a0) * ln)])}" brush=pencil size={R(rnd, 0.8, 1.3):.1f} opacity={R(rnd, 0.2, 0.42):.2f} color={r["chip"]} taper=0.3,0.4')
    # ---- dust (dry chalk, soft-light) + chipped arrises / scratches (fine pencil)
    A("layer new name=dust blend=soft-light opacity=0.65")
    N = n(24)
    for i in range(N):
        x, y = sp(rnd, i, N)
        A(f'stroke pts="{pts(wander(rnd, x, y, 2, R(rnd, 12, 28), R(rnd, -0.3, 0.3), 0.25))}" brush=chalk size={R(rnd, 5, 12):.0f} opacity={R(rnd, 0.22, 0.5):.2f} color={r["dust"]}')
    A("layer new name=wear blend=normal opacity=0.7")
    N = n(16)
    for i in range(N):
        x, y = sp(rnd, i, N)
        ang = R(rnd, 0, 6.28) if fam != "wood" else R(rnd, -0.1, 0.1) + (math.pi / 2 if "wall" in name else 0)
        A(f'stroke pts="{pts([(x, y), (x + math.cos(ang) * R(rnd, 3, 8), y + math.sin(ang) * R(rnd, 3, 8))])}" curve=0 brush=pencil size={R(rnd, 0.9, 1.5):.1f} opacity={R(rnd, 0.2, 0.45):.2f} color={r["chip"]}')
    # ---- hairline cracks (ink, tapered) with a soft bevel highlight beside them
    A("layer new name=cracks blend=multiply opacity=0.75")
    cr = []
    for i in range(n(2) if r["cracks"] else 0):
        x, y = sp(rnd, i * 3 + 1, max(4, n(6)))
        p = wander(rnd, x, y, rnd.randint(4, 6), R(rnd, 8, 14), R(rnd, 0, 6.28), 0.45); cr.append(p)
        A(f'stroke pts="{pts(p)}" brush=ink size={R(rnd, 0.8, 1.4):.1f} color=#1a120d taper=0.3,0.4 opacity=0.65')
    A("layer new name=crackedge blend=soft-light opacity=0.7")
    for p in cr:
        A(f'stroke pts="{pts([(x + 1.6, y + 1.6) for x, y in p])}" brush=pencil size=1.2 color={r["chip"]} opacity=0.6 taper=0.2,0.3')
    # ---- unifying painterly glaze: very soft warm / cool washes
    A("layer new name=glaze blend=overlay opacity=0.16")
    warm, cool = r["glaze"]
    N = n(8)
    for i in range(N):
        x, y = sp(rnd, i, N)
        A(f'stroke pts="{pts([(x - 40, y), (x, y + R(rnd, -15, 15)), (x + 40, y + R(rnd, -15, 15))])}" brush=soft size={R(rnd, 80, 130):.0f} flow=0.5 opacity=0.4 color={warm if i % 2 == 0 else cool}')
    A("layer flatten")
    return "\n".join(L) + "\n"


def run_pass(arr, roll, name, r, seed_off, density):
    os.makedirs(WORK, exist_ok=True)
    rolled = Image.fromarray(np.roll(arr, roll, axis=(0, 1)), "RGBA").convert("RGB")
    tmp = os.path.join(WORK, f"{name}_in.png"); out = os.path.join(WORK, f"{name}_out.png"); proj = os.path.join(WORK, f"proj_{name}")
    rolled.save(tmp)
    if os.path.exists(proj):
        shutil.rmtree(proj)
    if os.path.exists(out):
        os.remove(out)
    rr = dict(r); rr["seed"] = r["seed"] + seed_off
    subprocess.run(["node", AP, "-p", proj, "open", tmp], capture_output=True, text=True)
    cmds = script_for(name, rr, density) + f"export {out}\n"
    res = subprocess.run(["node", AP, "-p", proj, "-k", "run", "-"], input=cmds, capture_output=True, text=True)
    if not os.path.exists(out):
        print(name, "FAILED\n", res.stdout[-1200:], res.stderr[-800:]); return arr
    painted = np.asarray(Image.open(out).convert("RGB")).astype(np.float32)
    painted = np.roll(painted, (-roll[0], -roll[1]), axis=(0, 1))
    return np.dstack([painted, arr[..., 3]]).clip(0, 255).astype(np.uint8)


def paint(name):
    r = RECIPES[name]
    orig = np.asarray(Image.open(os.path.join(TEX, f"{name}.png")).convert("RGBA"))
    a = run_pass(orig, (256, 256), name, r, 0, 0.55)       # seams in the middle of the canvas
    a = run_pass(a, (0, 0), name, r, 101, 0.55)            # the first pass' dead-zone gets painted here
    o = orig.astype(np.float32); q = a.astype(np.float32)
    s0 = float(np.abs(o[:, 0, :3] - o[:, -1, :3]).mean()); s1 = float(np.abs(q[:, 0, :3] - q[:, -1, :3]).mean())
    t0 = float(np.abs(o[0, :, :3] - o[-1, :, :3]).mean()); t1 = float(np.abs(q[0, :, :3] - q[-1, :, :3]).mean())
    Image.fromarray(a, "RGBA").save(os.path.join(TEX, f"{name}.png"), optimize=True)
    print(f"{name}: painted | wrap seam diff x {s0:.1f}->{s1:.1f}  y {t0:.1f}->{t1:.1f}")
    return True


if __name__ == "__main__":
    names = sys.argv[1:] or list(RECIPES)
    for n in names:
        paint(n)
