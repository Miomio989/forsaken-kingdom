"""
MBSE CG Foundry - Static & Animated Gothic Level Props (v0.00.00.00.4).
Build-Engine workflow: high-poly sculpted 3D PBR base models -> supersampled 2D sprite strips.

12 Props (all 9 original props remodeled from scratch + 3 new Gothic landmarks):
  1. brazier_gargoyle (8f)  - Horned winged-gargoyle dark stone brazier & scalloped bronze fire cauldron
  2. chandelier_iron (4f)   - Double-ring Gothic wrought-iron & gold scrollwork chandelier with 8 flames
  3. torch_serpent (4f)     - Double-helix bronze-and-jade twin serpent candelabrum (replaces worm!)
  4. torch_wall (4f)        - Forged trefoil wrought-iron Gothic sconce & caged fire-basket
  5. censer_hanging (4f)    - Filigree runed bronze thurible with hanging chains & amber incense glow
  6. column_twisted (1f)    - Obsidian Solomonic spiral column with gold vine, stone skull reliefs & horned capital
  7. barrel_banded (1f)     - Aged dark oak fortress cask with rusted forged iron hoops & bronze rivets
  8. stalagmite_cluster (1f)- Stratified damp cavern dripstone stalagmite cluster
  9. stalactite_cluster (1f)- Stratified wet cavern limestone stalactite cluster
 10. gargoyle_statue (1f)   - NEW: Monumental perched winged stone gargoyle guardian on octagonal plinth
 11. iron_cage_skull (4f)   - NEW: Blood-inspired hanging wrought-iron gibbet lantern with skull & spirit ember
 12. arcane_pedestal (4f)   - NEW: Gilded-obsidian reliquary stand cradling a hovering pulsing Arcane Orb

Outputs: assets/sprites/props/prop_<name>.png + props.json, dev_assets/models/prop_*.obj.gz,
         visual-preview/16_model_props_3d_base.png & 17_prop_sprites.png.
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
PPM = 170.0
D = 14.0
_M = {}


def mats():
    if _M:
        return _M
    stone = ml.rock("gothic_basalt_stone", seed=41, base=(0.115, 0.112, 0.125), moss=(0.045, 0.075, 0.042))
    stone.rough = 0.72; stone.spec = 0.62
    carved_stone = ml.rock("carved_dark_limestone", seed=44, base=(0.21, 0.195, 0.180), moss=(0.06, 0.085, 0.055))
    carved_stone.rough = 0.70; carved_stone.spec = 0.52
    barrel = ml.oak("aged_cask_oak", seed=51, dark=(0.085, 0.042, 0.020), light=(0.26, 0.135, 0.058), rough=0.58)
    g = ((np.arange(ml.TS) / ml.TS * 16) % 1.0 < 0.042)[None, :]
    barrel = Material("barrel_staves", np.where(g[..., None], barrel.albedo * 0.28, barrel.albedo),
                      rough=0.68, height=barrel.height - g * 1.1, nstr=1.9, uv=(1, 1), rim=0.12)
    obs = ml.rock("obsidian_stone", seed=43, base=(0.065, 0.062, 0.085), moss=(0.04, 0.048, 0.055))
    obs.rough = 0.36; obs.spec = 0.85
    cave_dry = ml.rock("cavern_limestone", seed=47, base=(0.105, 0.098, 0.092), moss=(0.05, 0.075, 0.048))
    cave_dry.rough = 0.72; cave_dry.spec = 0.55
    cave_wet = ml.rock("wet_cavern_stone", seed=49, base=(0.13, 0.135, 0.155), moss=(0.055, 0.095, 0.075))
    cave_wet.rough = 0.34; cave_wet.spec = 1.05
    _M.update(
        stone=stone, carved=carved_stone, barrel=barrel, obs=obs,
        iron=ml.metal("forged_black_iron", (0.17, 0.18, 0.22), rough=0.40, seed=8, dent=0.95, patina=(0.20, 0.09, 0.04)),
        bronze=ml.metal("antique_bronze", (0.76, 0.48, 0.22), rough=0.33, seed=4, dent=0.60, patina=(0.08, 0.26, 0.19)),
        gold=ml.metal("gilded_bronze", (0.98, 0.72, 0.26), rough=0.24, seed=2, dent=0.35, patina=(0.28, 0.16, 0.04)),
        serpent=ml.metal("jade_bronze_scales", (0.28, 0.44, 0.25), rough=0.30, seed=17, dent=1.5, patina=(0.68, 0.48, 0.20)),
        censer=ml.metal("censer_bronze", (0.72, 0.45, 0.22), rough=0.32, seed=19, dent=0.5, runes=7, rune_col=(1.0, 0.52, 0.12), rune_i=2.4),
        oak=ml.oak("torch_oak", seed=23, dark=(0.07, 0.035, 0.018), light=(0.24, 0.12, 0.05)),
        cloth=ml.cloth("pitch_cloth", (0.18, 0.12, 0.075)),
        wax=ml.wax(),
        bone=ml.rock("aged_bone", seed=29, base=(0.46, 0.41, 0.33), moss=(0.16, 0.13, 0.10)),
        dark=Material("socket", (0.01, 0.01, 0.014), rough=0.92),
        eye=ml.flame_core("demon_eye", (1.0, 0.18, 0.05), 3.4),
        ember=ml.flame_core("embers", (1.0, 0.44, 0.08), 2.6),
        cblue=ml.crystal("arcane_orb_blue", (0.20, 0.62, 1.0), i=2.5),
        rock=cave_dry, wetrock=cave_wet,
    )
    _M["bone"].rough = 0.62
    return _M


def ring_path(R, n=56, y=0.0):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    p = np.stack([R * np.cos(a), np.full(n, y), R * np.sin(a)], 1)
    return np.vstack([p, p[:1]])


def chain(p0, p1, mat, links=12, r=0.017):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); n = links * 5
    path = p0[None, :] + (p1 - p0)[None, :] * np.linspace(0, 1, n)[:, None]
    t = np.linspace(0, 1, n)
    rx = r * (0.62 + 0.38 * np.abs(np.sin(math.pi * links * t)))
    ry = r * (0.62 + 0.38 * np.abs(np.cos(math.pi * links * t)))
    return sweep(path, rx, ry, mat, segs=10, up=(0, 0, 1))


def carved_skull(m, M, mat_key="carved"):
    """Deeply sculpted Gothic skull relief (cheekbones, brow ridge, recessed dark sockets, jaw - NOT a white cartoon dot!)."""
    mat = m[mat_key]
    ms = superq((0.088, 0.098, 0.092), mat, e=(0.72, 0.72), nu=24, nv=16)
    # Brow ridge + cheekbones + tapered jaw
    ms += place(superq((0.072, 0.022, 0.042), mat, e=(0.45, 0.45), nu=16, nv=10), mat_t(0, 0.032, 0.068))
    ms += place(superq((0.056, 0.048, 0.058), mat, e=(0.55, 0.55), nu=16, nv=10), mat_t(0, -0.078, 0.036))
    for s in (-1, 1):
        ms += place(superq((0.028, 0.025, 0.028), mat, e=(0.5, 0.5), nu=12, nv=8), mat_t(s * 0.054, -0.022, 0.062))
        ms += place(superq((0.026, 0.026, 0.024), m["dark"], e=(0.8, 0.8), nu=12, nv=8), mat_t(s * 0.034, 0.004, 0.078))
    ms += place(superq((0.012, 0.022, 0.016), m["dark"], e=(0.8, 0.8), nu=10, nv=6), mat_t(0, -0.034, 0.088))
    return place(ms, M)


def demon_gargoyle_head(m, M):
    """Fierce Gothic horned gargoyle bust (sharp angular brow, snarling snout, fangs, swept ram horns & folded ears)."""
    ms = superq((0.125, 0.135, 0.138), m["stone"], e=(0.55, 0.55), nu=28, nv=18, uv=(2, 2))
    # Angular scowling brow ridge + snarling lower jaw
    ms += place(superq((0.105, 0.028, 0.065), m["stone"], e=(0.35, 0.35), nu=18, nv=10), xf(mat_t(0, 0.068, 0.105), mat_rx(0.18)))
    ms += place(superq((0.072, 0.048, 0.095), m["stone"], e=(0.45, 0.45), nu=20, nv=12), xf(mat_t(0, -0.045, 0.125), mat_rx(0.10)))
    ms += place(superq((0.055, 0.024, 0.065), m["dark"], e=(0.5, 0.5), nu=12, nv=8), mat_t(0, -0.048, 0.165))
    for s in (-1, 1):
        # Recessed burning ember eyes under brow
        ms += place(superq((0.020, 0.016, 0.020), m["eye"], e=(0.8, 0.8), nu=12, nv=8), mat_t(s * 0.048, 0.036, 0.122))
        # Sharp stone fangs
        ms += place(lathe([(0.0, 0.0), (0.011, 0.006), (0.0, 0.038)], m["bone"], 8),
                    xf(mat_t(s * 0.034, -0.036, 0.188), mat_rx(math.pi)))
        # Sweeping ribbed curved horns (arch back and flare outward!)
        hp = catmull([(s * 0.075, 0.095, 0.01), (s * 0.155, 0.175, -0.04), (s * 0.215, 0.255, -0.09), (s * 0.185, 0.335, -0.04)], 18)
        r = np.linspace(0.034, 0.006, 18)
        ms += sweep(hp, r, r * 0.85, m["iron"], segs=10)
        # Pointed bat ears sweeping back
        ep = catmull([(s * 0.105, 0.025, 0.0), (s * 0.185, 0.065, -0.05), (s * 0.235, 0.125, -0.10)], 12)
        ms += sweep(ep, np.linspace(0.026, 0.004, 12), np.linspace(0.010, 0.003, 12), m["stone"], segs=8)
    return place(ms, M)


# ------------------------------------------------------------------ 1..9 REMODELED PROPS
def b_brazier(k, n):
    m = mats(); ms = []
    # Stepped octagonal dark gothic stone pedestal with carved plinth mouldings
    prof = catmull([(0.50, 0.0), (0.50, 0.10), (0.44, 0.15), (0.35, 0.22), (0.28, 0.45),
                    (0.29, 0.82), (0.38, 0.92), (0.34, 1.02)], 42)
    ms += lathe([tuple(a) for a in prof], m["stone"], 8, uv=(2, 2))
    # Forged black-iron & gilded-bronze collar rings around pedestal
    for y0, rr in ((0.22, 0.35), (0.91, 0.36)):
        ms += lathe([(rr - 0.03, y0), (rr + 0.015, y0 + 0.012), (rr + 0.028, y0 + 0.035), (rr + 0.015, y0 + 0.058), (rr - 0.03, y0 + 0.07)], m["gold"], 32)
    # 3 Fierce horned demon gargoyle busts + curved iron scroll brackets supporting the cauldron!
    for j in range(3):
        a = j * math.tau / 3.0 + 0.52
        ms += demon_gargoyle_head(m, xf(mat_t(0.28 * math.sin(a), 0.62, 0.28 * math.cos(a)), mat_ry(a), mat_rx(0.12), mat_s(0.88)))
        # Iron scroll strut under bowl
        a2 = a + math.pi / 3.0
        sp = catmull([(0.29 * math.sin(a2), 0.86, 0.29 * math.cos(a2)),
                      (0.48 * math.sin(a2), 1.08, 0.48 * math.cos(a2)),
                      (0.55 * math.sin(a2), 1.38, 0.55 * math.cos(a2))], 16)
        ms += sweep(sp, 0.022, 0.018, m["iron"], segs=10)
    # Deep scalloped blackened-iron & gilded-bronze fire cauldron
    bowl = catmull([(0.18, 1.00), (0.34, 1.10), (0.50, 1.28), (0.58, 1.42), (0.54, 1.46)], 26)
    ms += lathe([tuple(a) for a in bowl] + [None] + [(0.54, 1.46), (0.48, 1.44), (0.40, 1.34), (0.28, 1.22), (0.0, 1.16)], m["iron"], 40, uv=(2, 1))
    ms += sweep(ring_path(0.56, 48, 1.42), 0.022, 0.022, m["gold"], segs=10, caps=False)
    for j in range(12):
        a = j / 12 * math.tau
        ms += place(lathe([(0.0, 0.0), (0.026, 0.014), (0.0, 0.085)], m["gold"], 8),
                    xf(mat_t(0.57 * math.sin(a), 1.44, 0.57 * math.cos(a)), mat_ry(a), mat_rx(0.28)))
    # Glowing coal bed & jagged ember chunks
    ms += place(superq((0.44, 0.085, 0.44), m["ember"], e=(0.9, 1.0), nu=36, nv=10), mat_t(0, 1.36, 0))
    for j in range(6):
        a = j * 1.05
        ms += place(superq((0.075, 0.055, 0.065), m["ember"], e=(0.65, 0.65), nu=12, nv=8),
                    xf(mat_t(0.24 * math.sin(a), 1.42, 0.24 * math.cos(a)), mat_ry(a)))
    return ms


def b_chandelier(k, n):
    m = mats(); ms = []; sway = 0.012 * math.sin(k / n * math.tau)
    body = []
    # Double-tier forged iron rings with gilded filigree bands
    body += sweep(ring_path(0.82), 0.040, 0.036, m["iron"], segs=14, caps=False)
    body += sweep(ring_path(0.82, y=0.048), 0.014, 0.014, m["gold"], segs=10, caps=False)
    body += sweep(ring_path(0.82, y=-0.048), 0.012, 0.012, m["gold"], segs=10, caps=False)
    body += sweep(ring_path(0.46, y=-0.12), 0.028, 0.026, m["iron"], segs=12, caps=False)
    body += sweep(ring_path(0.46, y=-0.085), 0.010, 0.010, m["gold"], segs=8, caps=False)
    for j in range(8):
        a = j * math.pi / 4.0
        sp = catmull([(0, -0.22, 0), (0.28 * math.cos(a), -0.15, 0.28 * math.sin(a)), (0.82 * math.cos(a), 0.0, 0.82 * math.sin(a))], 16)
        body += sweep(sp, 0.017, 0.017, m["iron"], segs=8)
    for j in range(8):
        a = j * math.pi / 4.0 + 0.20; x, z = 0.82 * math.cos(a), 0.82 * math.sin(a)
        body += place(lathe([(0.0, 0.03), (0.068, 0.042), (0.086, 0.080), (0.050, 0.092), (0.044, 0.11)], m["gold"], 20), mat_t(x, 0.0, z))
        body += place(lathe([(0.0, 0.11), (0.034, 0.11), (0.035, 0.29), (0.029, 0.31), (0.0, 0.315)], m["wax"], 16), mat_t(x, 0.0, z))
        body += place(superq((0.012, 0.02, 0.012), m["iron"], e=(1, 1), nu=8, nv=6), mat_t(x, 0.31, z))
        # Hanging Gothic iron spear finial beneath every candle
        body += place(lathe([(0.0, 0.0), (0.026, 0.05), (0.014, 0.14), (0.0, 0.23)], m["iron"], 8),
                      xf(mat_t(x, -0.02, z), mat_rx(math.pi)))
    # Ornate central finial drop
    body += place(lathe([(0.0, -0.40), (0.025, -0.34), (0.082, -0.26), (0.055, -0.18), (0.0, -0.15)], m["gold"], 20), mat_t(0, 0, 0))
    for j in range(4):
        a = j * math.pi / 2 + 0.78
        body += chain((0.82 * math.cos(a), 0.02, 0.82 * math.sin(a)), (0.0, 1.56, 0.0), m["iron"], links=15, r=0.018)
    body += place(superq((0.078, 0.055, 0.078), m["gold"], e=(0.8, 0.8), nu=16, nv=10), mat_t(0, 1.58, 0))
    body += sweep(np.array([[0, 1.62, 0], [0, 1.70, 0]]), 0.048, 0.048, m["iron"], segs=12)
    return place(body, xf(mat_t(0, 1.58, 0), mat_rz(sway), mat_rx(sway * 0.6), mat_t(0, -1.58, 0)))


def b_torch_serpent(k, n):
    """REMODELED: Double-helix bronze & jade dragon-serpent temple candelabrum on stepped obsidian plinth!"""
    m = mats(); ms = []
    # Stepped octagonal dark obsidian plinth with gilded collar ring
    ms += lathe([(0.0, 0.0), (0.34, 0.0), (0.34, 0.11), (0.28, 0.17), (0.22, 0.26), (0.16, 0.34)], m["obs"], 8, uv=(2, 1))
    ms += lathe([(0.16, 0.28), (0.22, 0.30), (0.23, 0.34), (0.17, 0.36)], m["gold"], 24)
    # Central iron-and-bronze fluted core rod
    ms += lathe([(0.036, 0.32), (0.032, 1.10), (0.038, 1.84)], m["iron"], 16, uv=(1, 4))
    # TWO intertwined sculpted jade-bronze serpents spiraling up the core rod!
    for s in range(2):
        t = np.linspace(0, 1, 95)
        ang = math.tau * 1.85 * t + s * math.pi + 0.3
        r = 0.105 * (1.0 - 0.18 * t) + 0.03 * np.sin(t * math.pi)
        path = np.stack([r * np.cos(ang), 0.30 + 1.52 * t, r * np.sin(ang)], 1)
        rad = 0.056 * (1.0 - 0.36 * t) + 0.020
        ms += sweep(path, rad, rad * 0.84, m["serpent"] if s == 0 else m["bronze"], segs=14, uv=(5, 14))
        # Golden dorsal crest along spine
        spine = path + np.stack([0.04 * np.cos(ang), 0 * t, 0.04 * np.sin(ang)], 1)
        ms += sweep(spine, rad * 0.26, rad * 0.26, m["gold"], segs=8)
        # Fierce horned dragon-serpent head flaring outward at top cradling the fire basin!
        hd = path[-1]; ha = ang[-1]
        Mh = xf(mat_t(*hd), mat_ry(-ha + math.pi / 2), mat_rx(-0.28))
        ms += place(superq((0.064, 0.052, 0.105), m["serpent"] if s == 0 else m["bronze"], e=(0.6, 0.6), nu=18, nv=12), Mh)
        for sgn in (-1, 1):
            ms += place(superq((0.013, 0.013, 0.013), m["eye"], e=(1, 1), nu=10, nv=6), xf(Mh, mat_t(sgn * 0.042, 0.025, 0.068)))
            hp = catmull([(sgn * 0.035, 0.04, -0.02), (sgn * 0.065, 0.09, -0.07), (sgn * 0.075, 0.14, -0.10)], 10)
            ms += place(sweep(hp, np.linspace(0.016, 0.004, 10), np.linspace(0.014, 0.004, 10), m["gold"], segs=8), Mh)
    # Ornate spiked gilded-bronze lotus fire cup held aloft at y = 1.94
    ms += place(lathe([(0.0, 0.0), (0.065, 0.0), (0.11, 0.055), (0.21, 0.15), (0.23, 0.19), (0.19, 0.18), (0.09, 0.08), (0.0, 0.06)], m["gold"], 32), mat_t(0, 1.84, 0))
    for j in range(8):
        aj = j * math.pi / 4.0
        ms += place(lathe([(0.0, 0.0), (0.020, 0.01), (0.0, 0.075)], m["gold"], 8),
                    xf(mat_t(0.22 * math.cos(aj), 2.02, 0.22 * math.sin(aj)), mat_ry(-aj), mat_rz(-0.32)))
    ms += place(superq((0.145, 0.038, 0.145), m["ember"], e=(0.9, 1), nu=22, nv=8), mat_t(0, 2.01, 0))
    return ms


def b_torch_wall(k, n):
    """REMODELED: Forged gothic trefoil iron wall sconce + scroll bracket + caged fire basket!"""
    m = mats(); ms = []
    # Pointed Gothic wrought-iron escutcheon backplate + gilded border & rivets
    ms += place(superq((0.135, 0.25, 0.022), m["iron"], e=(0.35, 0.35), nu=24, nv=14), mat_t(0, 0.0, 0.0))
    ms += place(lathe([(0.0, 0.22), (0.11, 0.24), (0.05, 0.35), (0.0, 0.42)], m["iron"], 8), mat_t(0, 0.0, 0.0))
    ms += place(lathe([(0.0, -0.22), (0.09, -0.24), (0.0, -0.38)], m["iron"], 8), mat_t(0, 0.0, 0.0))
    for sy in (-0.18, 0.18):
        for sx in (-1, 1):
            ms += place(superq((0.015, 0.015, 0.014), m["gold"], e=(0.8, 0.8), nu=10, nv=6), mat_t(sx * 0.095, sy, 0.026))
    # Forged S-curve iron wall arm + reinforcing scroll brace
    arm = catmull([(0, -0.10, 0.02), (0, -0.02, 0.16), (0, 0.08, 0.28), (0, 0.18, 0.30)], 22)
    ms += sweep(arm, np.linspace(0.028, 0.018, 22), np.linspace(0.022, 0.016, 22), m["iron"], segs=10)
    brace = catmull([(0, -0.22, 0.02), (0, -0.12, 0.15), (0, 0.04, 0.24)], 16)
    ms += sweep(brace, 0.014, 0.014, m["gold"], segs=8)
    # Ornate bronze socket cup + iron-caged fire basket!
    ms += place(lathe([(0.0, 0.0), (0.035, 0.0), (0.075, 0.045), (0.115, 0.125), (0.12, 0.155), (0.095, 0.145), (0.05, 0.05), (0.0, 0.04)], m["bronze"], 24), mat_t(0, 0.16, 0.30))
    ms += place(lathe([(0.0, 0.0), (0.028, 0.0), (0.030, 0.34), (0.0, 0.34)], m["oak"], 14, uv=(1, 2)), mat_t(0, 0.20, 0.30))
    ms += place(lathe([(0.028, 0.26), (0.062, 0.29), (0.070, 0.35), (0.056, 0.42), (0.0, 0.43)], m["cloth"], 18), mat_t(0, 0.20, 0.30))
    # 6 curved forged-iron cage ribs cradling the blazing pitch head!
    for j in range(6):
        aj = j * math.tau / 6.0
        cg = catmull([(0.075 * math.cos(aj), 0.34, 0.30 + 0.075 * math.sin(aj)),
                      (0.115 * math.cos(aj), 0.48, 0.30 + 0.115 * math.sin(aj)),
                      (0.095 * math.cos(aj), 0.62, 0.30 + 0.095 * math.sin(aj))], 14)
        ms += sweep(cg, 0.0085, 0.0085, m["iron"], segs=8)
    ms += place(sweep(ring_path(0.105, 28, 0.56), 0.010, 0.010, m["gold"], segs=8, caps=False), mat_t(0, 0.0, 0.30))
    ms += place(superq((0.065, 0.036, 0.065), m["ember"], e=(1, 1), nu=14, nv=8), mat_t(0, 0.60, 0.30))
    return ms


def b_censer(k, n):
    m = mats(); ms = []; sway = 0.022 * math.sin(k / n * math.tau)
    body = lathe([(0.0, -0.50), (0.025, -0.47), (0.07, -0.45), (0.14, -0.39), (0.22, -0.26), (0.25, -0.15), (0.24, -0.10), (0.28, -0.07), None,
                  (0.26, -0.05), (0.25, 0.01), (0.21, 0.11), (0.14, 0.20), (0.06, 0.24), (0.0, 0.26)], m["censer"], 32, uv=(1, 1))
    body += sweep(ring_path(0.275, 44, -0.065), 0.016, 0.016, m["gold"], segs=10, caps=False)
    body += sweep(ring_path(0.245, 36, 0.04), 0.010, 0.010, m["gold"], segs=8, caps=False)
    body += place(lathe([(0.0, 0.25), (0.048, 0.28), (0.022, 0.34), (0.0, 0.38)], m["gold"], 16), mat_t(0, 0, 0))
    for j in range(3):
        a = j * math.tau / 3.0 + 0.5
        body += chain((0.25 * math.cos(a), 0.01, 0.25 * math.sin(a)), (0, 0.82, 0), m["bronze"], links=11, r=0.014)
    body += sweep(ring_path(0.065, 22, 0.85), 0.014, 0.014, m["gold"], segs=8, caps=False)
    body += place(superq((0.052, 0.052, 0.052), m["gold"], e=(1, 1), nu=12, nv=8), mat_t(0, 0.82, 0))
    body += sweep(np.array([[0, 0.85, 0], [0, 0.92, 0]]), 0.036, 0.036, m["iron"], segs=10)
    return place(body, xf(mat_t(0, 0.85, 0), mat_rz(sway), mat_t(0, -0.85, 0)))


def b_column(k, n):
    """REMODELED: Obsidian Solomonic spiral column with deeply shadowed stone skull reliefs, gold vine & horned gothic capital!"""
    m = mats(); ms = []
    # Heavy octagonal stepped dark-obsidian plinth
    ms += lathe([(0.0, 0.0), (0.58, 0.0), (0.60, 0.12), (0.52, 0.20), (0.44, 0.36), (0.36, 0.44), (0.30, 0.56)], m["obs"], 8, uv=(2, 1))
    # 4 deeply shadowed CARVED STONE skull reliefs inset cleanly into the plinth (NOT pure white cartoon dots!)
    for j in range(4):
        a = j * math.pi / 2 + math.pi / 4
        ms += carved_skull(m, xf(mat_t(0.41 * math.sin(a), 0.24, 0.41 * math.cos(a)), mat_ry(a), mat_rx(-0.14), mat_s(1.15)), mat_key="carved")
    # Molded gilded-bronze torus rings
    for y0 in (0.54, 3.00):
        ms += lathe([(0.24, y0), (0.34, y0 + 0.02), (0.36, y0 + 0.065), (0.34, y0 + 0.11), (0.24, y0 + 0.13)], m["gold"], 32)
    # Central dark core + triple-twisted deep obsidian helices + intertwined gilded-bronze filigree vine!
    ms += lathe([(0.0, 0.60), (0.20, 0.60), (0.20, 3.04), (0.0, 3.04)], m["obs"], 24)
    for s in range(3):
        t = np.linspace(0, 1, 120); ang = math.tau * 2.35 * t + s * math.tau / 3.0
        path = np.stack([0.16 * np.cos(ang), 0.62 + 2.40 * t, 0.16 * np.sin(ang)], 1)
        ms += sweep(path, 0.112, 0.112, m["obs"], segs=16, uv=(3, 12))
    # Intertwined gleaming gold vine weaving through the spiral valleys!
    t_v = np.linspace(0, 1, 110); ang_v = math.tau * 2.35 * t_v + math.pi / 3.0
    vpath = np.stack([0.235 * np.cos(ang_v), 0.64 + 2.36 * t_v, 0.235 * np.sin(ang_v)], 1)
    ms += sweep(vpath, 0.018, 0.018, m["gold"], segs=10)
    # Flared Gothic horned capital (matches reference!)
    ms += lathe([(0.26, 3.12), (0.36, 3.20), (0.48, 3.34), (0.54, 3.44), None, (0.54, 3.44), (0.0, 3.44)], m["obs"], 8, uv=(2, 1))
    ms += lathe([(0.54, 3.40), (0.58, 3.44), (0.54, 3.48), (0.48, 3.45)], m["gold"], 8)
    for j in range(4):
        aj = j * math.pi / 2 + math.pi / 4
        hp = catmull([(0.44 * math.cos(aj), 3.36, 0.44 * math.sin(aj)),
                      (0.60 * math.cos(aj), 3.46, 0.60 * math.sin(aj)),
                      (0.68 * math.cos(aj), 3.60, 0.68 * math.sin(aj))], 12)
        ms += sweep(hp, np.linspace(0.048, 0.008, 12), np.linspace(0.040, 0.008, 12), m["iron"], segs=10)
    return ms


def b_barrel(k, n):
    m = mats(); ms = []
    prof = catmull([(0.0, 0.0), (0.35, 0.0), (0.43, 0.20), (0.47, 0.50), (0.43, 0.80), (0.35, 1.0)], 32)
    ms += lathe([tuple(a) for a in prof] + [None, (0.35, 1.0), (0.0, 1.0)], m["barrel"], 36, uv=(1, 1))
    for y0, rr in ((0.10, 0.40), (0.36, 0.456), (0.60, 0.456), (0.86, 0.39)):
        ms += lathe([(rr - 0.004, y0), (rr + 0.018, y0 + 0.006), (rr + 0.020, y0 + 0.048), (rr + 0.018, y0 + 0.090), (rr - 0.004, y0 + 0.096)], m["iron"], 40)
        for j in range(12):
            a = j / 12 * math.tau
            ms += place(superq((0.012, 0.012, 0.010), m["bronze"], e=(0.9, 0.9), nu=8, nv=6),
                        xf(mat_t((rr + 0.022) * math.sin(a), y0 + 0.048, (rr + 0.022) * math.cos(a)), mat_ry(a)))
    ms += lathe([(0.0, 1.0), (0.33, 1.0), (0.345, 1.015), (0.33, 1.030), (0.0, 1.030)], m["iron"], 32)
    return ms


def _karst_cluster(mat, seed, specs, hang=False):
    """REMODELED: Stratified fluted cavern dripstone formations (terraced mineral ledges & flutes - NOT smooth cones!)."""
    ms = []
    for i, (cx, cz, br, hh) in enumerate(specs):
        R, C = 44, 44
        nzv = noise2d(R, C, seed + i, 4, (4, 6))
        t = np.linspace(0, 1, R)[:, None]
        # Stepped horizontal dripstone mineral shelves + vertical calcite fluting
        terrace = 0.09 * np.sin(t * math.tau * (4.5 + i)) * (1.0 - t)
        a = np.linspace(0, math.tau, C, endpoint=False)[None, :]
        flutes = 0.14 * np.cos(a * (5 + i * 2) + t * 1.4) + 0.08 * np.sin(a * 9 - t * 2.0)
        prof = br * (1.0 - t) ** 1.35 * (1.0 + 0.42 * np.exp(-t * 6.0) + terrace) + 0.018
        rr = prof * (0.76 + 0.36 * nzv + flutes)
        # Organic slight sway along height
        sway_x = 0.08 * hh * np.sin(t * math.pi) * math.cos(seed + i * 2.1)
        sway_z = 0.08 * hh * np.sin(t * math.pi) * math.sin(seed + i * 2.1)
        yy = hh * t * (1.0 + 0.04 * nzv) * np.ones((1, C))
        yy = -yy if hang else yy
        P = np.stack([cx + sway_x + rr * np.cos(a), yy, cz + sway_z + rr * np.sin(a)], -1)
        ms += [grid_mesh(P, mat, wrap_u=True, uv=(3, 4))]
    return ms


def b_stalagmite(k, n):
    m = mats()
    return _karst_cluster(m["rock"], 70, [(0, 0, 0.44, 2.45), (-0.52, 0.16, 0.30, 1.45), (0.48, -0.12, 0.27, 1.15), (0.16, 0.46, 0.21, 0.72), (-0.24, -0.40, 0.20, 0.65)])


def b_stalactite(k, n):
    m = mats()
    return _karst_cluster(m["wetrock"], 80, [(0, 0, 0.42, 2.55), (-0.48, 0.12, 0.28, 1.55), (0.46, -0.14, 0.24, 1.20), (0.14, 0.42, 0.18, 0.70), (-0.22, -0.38, 0.18, 0.62)], hang=True)


# ------------------------------------------------------------------ 10..12 BRAND-NEW GOTHIC PROPS
def b_gargoyle_statue(k, n):
    """NEW: Monumental Winged Hooded Stone Guardian statue with broadsword & sweeping fluted robes on a Gothic plinth."""
    m = mats(); ms = []
    # Stepped carved dark basalt octagonal Gothic pedestal (y = 0 .. 0.62)
    prof = catmull([(0.56, 0.0), (0.56, 0.12), (0.48, 0.18), (0.42, 0.46), (0.50, 0.54), (0.52, 0.62), (0.0, 0.62)], 32)
    ms += lathe([tuple(a) for a in prof], m["obs"], 8, uv=(2, 2))
    ms += lathe([(0.44, 0.48), (0.51, 0.52), (0.44, 0.56)], m["gold"], 8)

    # Sculpted pleated floor-length Gothic stone robes (custom fluted grid_mesh!)
    R, C = 34, 40
    t = np.linspace(0, 1, R)[:, None]
    a = np.linspace(0, math.tau, C, endpoint=False)[None, :]
    base_r = 0.40 * (1.0 - 0.48 * t) * (1.0 + 0.14 * np.sin(t * math.pi))
    pleats = 0.042 * np.cos(a * 9.0 + 0.4 * np.sin(t * math.pi)) * (1.0 - 0.45 * t)
    rr = base_r + pleats
    yy = 0.60 + 1.18 * t * np.ones((1, C))
    P = np.stack([rr * np.cos(a), yy, rr * np.sin(a) * 0.86], -1)
    ms += [grid_mesh(P, m["stone"], wrap_u=True, uv=(3, 3))]

    # Broad armored mantle / draped shoulder cape + ornate gilded breastplate chain
    ms += place(superq((0.36, 0.15, 0.25), m["stone"], e=(0.55, 0.55), nu=28, nv=16, uv=(2, 2)), mat_t(0, 1.74, -0.02))
    for s in (-1, 1):
        # Draped mantle folds falling smoothly down the front arms (no awkward detached limbs!)
        slv = catmull([(s * 0.30, 1.76, 0.02), (s * 0.28, 1.50, 0.14), (s * 0.14, 1.38, 0.24)], 18)
        ms += sweep(slv, np.linspace(0.115, 0.075, 18), np.linspace(0.11, 0.072, 18), m["stone"], segs=14)

    # Deep gothic pointed stone cowl / hood enclosing a shadowed abyss with twin glowing ember eyes!
    cowl_p = catmull([(0.0, 1.76, -0.06), (0.0, 1.94, -0.02), (0.0, 2.12, 0.04), (0.0, 2.24, -0.04)], 22)
    crx = np.interp(np.linspace(0, 1, 22), [0, 0.45, 0.80, 1], [0.22, 0.19, 0.12, 0.02])
    crz = np.interp(np.linspace(0, 1, 22), [0, 0.45, 0.80, 1], [0.22, 0.21, 0.15, 0.02])
    ms += sweep(cowl_p, crx, crz, m["stone"], segs=20, uv=(2, 2))
    # Shadowed hollow face recess inside hood + subtle burning eyes
    ms += place(superq((0.11, 0.135, 0.10), m["dark"], e=(0.8, 0.8), nu=18, nv=12), mat_t(0, 1.97, 0.11))
    for s in (-1, 1):
        ms += place(superq((0.017, 0.012, 0.015), m["eye"], e=(0.8, 0.8), nu=10, nv=6), mat_t(s * 0.042, 1.99, 0.19))

    # Tall vertical Greatsword / Relic Blade resting point-down on the plinth, gripped by clasped stone hands!
    ms += place(superq((0.042, 0.46, 0.016), m["iron"], e=(0.25, 0.25), nu=16, nv=12), mat_t(0, 1.08, 0.29))
    ms += place(superq((0.016, 0.44, 0.022), m["gold"], e=(0.35, 0.35), nu=12, nv=10), mat_t(0, 1.08, 0.295))
    # Ornate gilded crossguard & pommel
    ms += place(superq((0.22, 0.028, 0.028), m["gold"], e=(0.30, 0.30), nu=20, nv=10), mat_t(0, 1.54, 0.29))
    ms += place(lathe([(0.0, 1.54), (0.024, 1.54), (0.022, 1.72), (0.042, 1.76), (0.0, 1.80)], m["gold"], 16), mat_t(0, 0, 0.29))
    # Clasped gloved stone hands resting symmetrically atop the sword crossguard
    ms += place(superq((0.125, 0.068, 0.072), m["carved"], e=(0.45, 0.45), nu=20, nv=12), mat_t(0, 1.48, 0.26))

    # Sweeping majestic Gothic stone bat-wings rising sharply behind the Guardian's shoulders!
    for s in (-1, 1):
        w_top = catmull([(s * 0.10, 1.70, -0.10), (s * 0.46, 2.24, -0.20), (s * 0.72, 2.30, -0.12), (s * 0.62, 1.72, -0.06)], 26)
        ms += sweep(w_top, np.linspace(0.056, 0.014, 26), np.linspace(0.044, 0.012, 26), m["stone"], segs=12)
        for rib_t, tip_pt in ((0.40, (s * 0.44, 1.18, -0.15)), (0.68, (s * 0.58, 1.32, -0.10))):
            p_start = w_top[int(rib_t * 25)]
            rb = catmull([p_start, (p_start + np.array(tip_pt)) * 0.5 + np.array([s * 0.05, 0.08, -0.04]), tip_pt], 12)
            ms += sweep(rb, np.linspace(0.030, 0.010, 12), np.linspace(0.018, 0.008, 12), m["stone"], segs=8)
        wg = np.zeros((10, 10, 3), np.float64)
        for ri in range(10):
            u = ri / 9.0
            a_pt = w_top[int(u * 20)]
            b_pt = np.array([s * (0.14 + 0.44 * u), 1.08 + 0.22 * math.sin(u * math.pi), -0.13])
            for ci in range(10):
                v = ci / 9.0
                wg[ri, ci] = a_pt * (1.0 - v) + b_pt * v + np.array([0, 0, -0.03 * math.sin(v * math.pi)])
        ms += [grid_mesh(wg, m["stone"], wrap_u=False, uv=(2, 2))]
    return ms


def b_iron_cage_skull(k, n):
    """NEW: Blood/Heretic hanging wrought-iron gibbet lantern enclosing a weathered skull & eerie spirit flame!"""
    m = mats(); ms = []; sway = 0.018 * math.sin(k / n * math.tau)
    body = []
    # Top & bottom forged iron rings + tapered iron finial
    body += sweep(ring_path(0.28, 36, 0.16), 0.022, 0.022, m["iron"], segs=10, caps=False)
    body += sweep(ring_path(0.32, 36, -0.14), 0.022, 0.022, m["iron"], segs=10, caps=False)
    body += sweep(ring_path(0.24, 36, -0.42), 0.024, 0.024, m["iron"], segs=10, caps=False)
    body += place(lathe([(0.0, -0.68), (0.04, -0.58), (0.16, -0.44), (0.24, -0.42), (0.0, -0.40)], m["iron"], 16), mat_t(0, 0, 0))
    # 6 bowed Gothic iron gibbet bars
    for j in range(6):
        aj = j * math.tau / 6.0
        bp = catmull([(0.06 * math.cos(aj), 0.40, 0.06 * math.sin(aj)),
                      (0.29 * math.cos(aj), 0.16, 0.29 * math.sin(aj)),
                      (0.33 * math.cos(aj), -0.14, 0.33 * math.sin(aj)),
                      (0.24 * math.cos(aj), -0.42, 0.24 * math.sin(aj))], 20)
        body += sweep(bp, 0.015, 0.015, m["iron"], segs=8)
    # Domed Gothic iron cap + chain suspension
    body += place(lathe([(0.0, 0.46), (0.08, 0.42), (0.20, 0.30), (0.28, 0.16)], m["iron"], 16), mat_t(0, 0, 0))
    body += place(superq((0.048, 0.048, 0.048), m["gold"], e=(0.8, 0.8), nu=12, nv=8), mat_t(0, 0.48, 0))
    body += chain((0, 0.50, 0), (0, 1.38, 0), m["iron"], links=12, r=0.022)
    # Weathered skull resting inside the cage on glowing embers!
    body += place(superq((0.18, 0.045, 0.18), m["ember"], e=(0.8, 0.8), nu=18, nv=8), mat_t(0, -0.37, 0))
    body += carved_skull(m, xf(mat_t(0, -0.18, 0.02), mat_ry(0.18), mat_rx(0.08), mat_s(1.65)), mat_key="bone")
    for s in (-1, 1):
        body += place(superq((0.024, 0.022, 0.022), m["eye"], e=(1, 1), nu=10, nv=6), mat_t(s * 0.056, -0.165, 0.142))
    return place(body, xf(mat_t(0, 1.38, 0), mat_rz(sway), mat_t(0, -1.38, 0)))


def b_arcane_pedestal(k, n):
    """NEW: Sculpted obsidian & gilded-bronze reliquary stand cradling a hovering pulsing sapphire Arcane Orb!"""
    m = mats(); ms = []
    bob = 0.045 * math.sin(k / n * math.tau)
    rot = k / n * math.tau
    # Octagonal stepped obsidian altar pedestal with gold mouldings
    prof = catmull([(0.46, 0.0), (0.46, 0.10), (0.38, 0.18), (0.26, 0.32), (0.22, 0.72),
                    (0.28, 1.02), (0.38, 1.14), (0.32, 1.22), (0.0, 1.22)], 38)
    ms += lathe([tuple(a) for a in prof], m["obs"], 8, uv=(2, 2))
    for y0, rr in ((0.22, 0.34), (0.72, 0.25), (1.12, 0.38)):
        ms += lathe([(rr - 0.02, y0), (rr + 0.025, y0 + 0.025), (rr - 0.02, y0 + 0.055)], m["gold"], 24)
    # 3 curved gilded claw prongs cradling the hovering orb
    for j in range(3):
        aj = j * math.tau / 3.0 + 0.5
        cp = catmull([(0.24 * math.cos(aj), 1.20, 0.24 * math.sin(aj)),
                      (0.36 * math.cos(aj), 1.48, 0.36 * math.sin(aj)),
                      (0.28 * math.cos(aj), 1.80, 0.28 * math.sin(aj))], 18)
        ms += sweep(cp, np.linspace(0.032, 0.010, 18), np.linspace(0.026, 0.008, 18), m["gold"], segs=10)
    # Hovering glowing faceted Arcane Crystal Orb + orbiting gold astrolabe ring!
    orb_y = 1.62 + bob
    glow_i = 2.1 + 0.7 * math.sin(k / n * math.tau)
    orb = superq((0.20, 0.22, 0.20), m["cblue"].with_emis(glow_i), e=(0.85, 0.85), nu=24, nv=16)
    ms += place([c.flat() for c in orb], xf(mat_t(0, orb_y, 0), mat_ry(rot * 0.5)))
    ms += place(sweep(ring_path(0.32, 48, 0.0), 0.012, 0.009, m["gold"], segs=8, caps=False),
                xf(mat_t(0, orb_y, 0), mat_ry(rot), mat_rx(0.55)))
    return ms


# ------------------------------------------------------------------ FLAME / ARCANE VFX OVERLAYS
def flames_for(name, k, n, P):
    out = []
    if name == "brazier_gargoyle":
        x, y = P((0, 1.42, 0)); s = PPM
        out += [("f", x, y + 6, 0.38 * s, 0.98 * s, k / n, 3, 1.75, "fire", 0.0),
                ("f", x - 0.13 * s, y + 4, 0.22 * s, 0.62 * s, (k / n + 0.35) % 1, 4, 1.35, "fire", -0.22),
                ("f", x + 0.14 * s, y + 3, 0.20 * s, 0.54 * s, (k / n + 0.70) % 1, 5, 1.25, "fire", 0.22),
                ("s", x, y - 22, 0.52 * s)]
    elif name == "chandelier_iron":
        for j in range(8):
            a = j * math.pi / 4.0 + 0.20
            x, y = P((0.82 * math.cos(a), 0.315, 0.82 * math.sin(a)))
            out.append(("f", x, y + 2, 0.048 * PPM, 0.22 * PPM, (k / n + j * 0.17) % 1, 10 + j, 1.55, "fire", 0.0))
    elif name == "torch_serpent":
        x, y = P((0.0, 2.02, 0.0))
        out += [("f", x, y + 4, 0.22 * PPM, 0.62 * PPM, k / n, 20, 1.65, "fire", 0.0), ("s", x, y - 12, 0.32 * PPM)]
    elif name == "torch_wall":
        x, y = P((0, 0.60, 0.30))
        out += [("f", x, y + 4, 0.14 * PPM, 0.44 * PPM, k / n, 30, 1.72, "fire", 0.08), ("s", x, y - 8, 0.22 * PPM)]
    elif name == "censer_hanging":
        x, y = P((0, -0.10, 0.0))
        out += [("g", x, y, 0.38 * PPM, (1.0, 0.48, 0.12)), ("f", x, y - 0.18 * PPM, 0.055 * PPM, 0.12 * PPM, k / n, 40, 0.85, "amber", 0.0)]
    elif name == "iron_cage_skull":
        x, y = P((0, -0.34, 0.0))
        out += [("f", x, y + 2, 0.15 * PPM, 0.38 * PPM, k / n, 50, 1.25, "fire", 0.0),
                ("g", x, y - 16, 0.34 * PPM, (1.0, 0.38, 0.08))]
    elif name == "arcane_pedestal":
        bob = 0.045 * math.sin(k / n * math.tau)
        x, y = P((0, 1.62 + bob, 0.0))
        out += [("g", x, y, 0.52 * PPM, (0.22, 0.66, 1.0)),
                ("sb", x, y, 0.36 * PPM, (0.45, 0.85, 1.0), k)]
    return out


# name: (builder, frames, w_m, y0, y1, elev_deg, kind, solid_r, light(rgb, radius, intensity) or None)
PROPS = {
    "brazier_gargoyle":   (b_brazier, 8, 1.45, 0.0, 2.05, 6, "floor", 0.52, ((1.0, 0.62, 0.26), 15.5, 1.55)),
    "chandelier_iron":    (b_chandelier, 4, 2.15, -0.45, 1.74, -13, "ceiling", 0.0, ((1.0, 0.72, 0.36), 16.5, 1.7)),
    "torch_serpent":      (b_torch_serpent, 4, 0.95, 0.0, 2.45, 6, "floor", 0.35, ((1.0, 0.62, 0.26), 14.5, 1.35)),
    "torch_wall":         (b_torch_wall, 4, 0.72, -0.42, 0.98, 4, "wall", 0.0, ((1.0, 0.62, 0.26), 12.5, 1.15)),
    "censer_hanging":     (b_censer, 4, 0.90, -0.56, 0.96, -6, "ceiling", 0.0, ((1.0, 0.50, 0.16), 9.5, 0.85)),
    "column_twisted":     (b_column, 1, 1.45, 0.0, 3.65, 5, "floor", 0.56, None),
    "barrel_banded":      (b_barrel, 1, 1.20, 0.0, 1.10, 8, "floor", 0.46, None),
    "stalagmite_cluster": (b_stalagmite, 1, 1.70, 0.0, 2.55, 4, "floor", 0.45, None),
    "stalactite_cluster": (b_stalactite, 1, 1.70, -2.65, 0.10, -6, "ceiling", 0.0, None),
    "gargoyle_statue":    (b_gargoyle_statue, 1, 1.65, 0.0, 2.38, 6, "floor", 0.56, None),
    "iron_cage_skull":    (b_iron_cage_skull, 4, 0.92, -0.72, 1.42, -6, "ceiling", 0.0, ((1.0, 0.42, 0.14), 10.5, 0.95)),
    "arcane_pedestal":    (b_arcane_pedestal, 4, 1.15, 0.0, 2.15, 6, "floor", 0.46, ((0.26, 0.65, 1.0), 15.0, 1.45)),
}

PLIGHTS = [dict(type="dir", dir=(0.45, -0.62, -0.62), color=(1.0, 0.84, 0.64), i=2.05, shadow=True),
           dict(type="dir", dir=(-0.60, -0.15, 0.80), color=(0.38, 0.58, 1.0), i=1.40),
           dict(type="dir", dir=(0.0, 0.80, -0.35), color=(0.95, 0.52, 0.28), i=0.55)]
PENV = dict(sky=(0.22, 0.26, 0.38), ground=(0.10, 0.08, 0.08), amb=0.95, rim=(0.48, 0.68, 1.0),
            boxes=[((-0.5, 0.72, 0.55), (1.0, 0.84, 0.64), 0.30, 2.2), ((0.85, 0.25, 0.5), (0.45, 0.64, 1.0), 0.35, 1.35)])


def camera(name):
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
    if lt is not None:
        pos = {"brazier_gargoyle": (0, 1.62, 0.28), "torch_serpent": (0, 2.15, 0.30), "torch_wall": (0, 0.70, 0.45),
               "chandelier_iron": (0, 0.28, 0.0), "censer_hanging": (0, -0.10, 0.14), "iron_cage_skull": (0, -0.28, 0.12),
               "arcane_pedestal": (0, 1.65, 0.25)}.get(name, (0, 1.2, 0.25))
        fl = 1.0 + 0.14 * math.sin(k * 2.1 + 0.5)
        ls.append(dict(type="point", pos=pos, color=lt[0], i=1.25 * fl, radius=1.7))
    pm, g = render(ms, cam, ls, W, Hh, ss=3, env=PENV, ssao=0.82, ao_radius=0.10, exposure=0.92)
    L = bloom_layer(g, 0.95, 0.72)
    for f in flames_for(name, k, nf, P):
        if f[0] == "f":
            _, x, y, fw, fh, t, seed, inten, ramp_name, lean = f
            L += fx.flame(Hh, W, x, y, max(2, fw), max(4, fh), t=t, seed=seed, intensity=inten, rampname=ramp_name, lean=lean)
            L += fx.glow_disc(Hh, W, x, y - fh * 0.35, fh * 0.55, (1.0, 0.54, 0.14), 0.26)
        elif f[0] == "s":
            _, x, y, r = f
            L += fx.sparks(Hh, W, (x, y), 6, 0.5, (3, 13), (0, -1), (1.0, 0.82, 0.42), seed=k * 3 + 1, i=1.45, cone=0.85)
        elif f[0] == "g":
            _, x, y, r, gc = f
            L += fx.glow_disc(Hh, W, x, y, r, gc, 0.38 + 0.10 * math.sin(k * 1.7))
        elif f[0] == "sb":
            _, x, y, r, gc, kk = f
            L += fx.starburst(Hh, W, x, y, r, 6, gc, 0.65, rot=kk * 0.4, seed=kk + 7, taper=0.05)
            L += fx.motes(Hh, W, 14 + kk, 10, (x - r, y - r, x + r, y + r), gc, 0.85, t=kk / 4)
    out = add_light(pm, L)
    return name, k, np.asarray(to_image(out))


def make_sprites():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, k) for n, v in PROPS.items() for k in range(v[1])]
    t0 = time.time(); res = {}
    with Pool(2) as pool:
        for name, k, arr in pool.imap_unordered(render_prop_frame, jobs):
            res[(name, k)] = arr
    meta = {}
    for name, (b, nf, wm, y0, y1, elev, kind, sr, lt) in PROPS.items():
        cam, W, Hh, P = camera(name)
        strip = np.concatenate([res[(name, k)] for k in range(nf)], axis=1)
        Image.fromarray(strip, "RGBA").save(os.path.join(OUT, f"prop_{name}.png"), optimize=True)
        ref_y = {"floor": 0.0, "ceiling": y1 if name != "stalactite_cluster" else 0.0, "wall": 0.0}[kind]
        if name == "chandelier_iron": ref_y = 1.74
        if name == "censer_hanging": ref_y = 0.96
        if name == "iron_cage_skull": ref_y = 1.42
        ref_px = P((0, ref_y, 0))[1]
        meta[name] = dict(file=f"prop_{name}.png", frames=nf, frame_w=W, frame_h=Hh, ppm=PPM, kind=kind,
                          ref_px=round(float(ref_px), 2), fps=8 if nf > 1 else 0, solid_radius=sr,
                          height_m=round(Hh / PPM, 2), width_m=round(W / PPM, 2),
                          light=None if lt is None else dict(color=list(lt[0]), radius=lt[1], intensity=lt[2]))
    with open(os.path.join(OUT, "props.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Baked {len(jobs)} prop frames across {len(PROPS)} props in {time.time() - t0:.1f}s")
    tiles = []
    for name in PROPS:
        im = Image.open(os.path.join(OUT, f"prop_{name}.png")); m = meta[name]
        tiles.append((name, im.crop((0, 0, m["frame_w"], m["frame_h"]))))
    cols = 4; rows = (len(tiles) + cols - 1) // cols
    cellw, cellh = 340, 480
    sh = Image.new("RGB", (cellw * cols, cellh * rows + 40), (22, 20, 30)); d = ImageDraw.Draw(sh)
    d.text((16, 12), f"FORSAKEN KINGDOM (v0.00.00.00.4) | MBSE CG FOUNDRY - Baked Gothic Level Prop Sprites ({len(PROPS)} props)", fill=(244, 214, 142))
    for i, (n, im) in enumerate(tiles):
        sc = min((cellw - 20) / im.width, (cellh - 46) / im.height, 1.0)
        im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
        bg = Image.new("RGBA", im2.size, (46, 42, 60, 255)); bg.alpha_composite(im2)
        x = (i % cols) * cellw + (cellw - im2.width) // 2
        y = 40 + (i // cols) * cellh + 32
        sh.paste(bg.convert("RGB"), (x, y))
        d.text(((i % cols) * cellw + 10, 40 + (i // cols) * cellh + 8), f"prop_{n}.png  x{PROPS[n][1]}f", fill=(244, 214, 142))
    sh.save(os.path.join(PREV, "17_prop_sprites.png"), optimize=True)


def make_beauty():
    os.makedirs(OBJ, exist_ok=True)
    tiles = []
    for name, (b, nf, wm, y0, y1, elev, kind, sr, lt) in PROPS.items():
        ms = b(0, nf)
        export_obj(ms, os.path.join(OBJ, f"prop_{name}.obj.gz"), f"prop_{name}")
        ms = place(ms, mat_ry(0.58))
        cam, W, Hh, P = camera(name)
        cam["eye"] = tuple(np.array(cam["target"]) + D * np.array([0, math.sin(math.radians(abs(elev) + 8)) * (1 if elev >= 0 else -1), math.cos(math.radians(abs(elev) + 8))]))
        pm, g = render(ms, cam, PLIGHTS, W, Hh, ss=2, env=PENV, ssao=0.82, ao_radius=0.10)
        out = add_light(pm, bloom_layer(g, 0.9, 0.7))
        tiles.append((name, to_image(out), sum(m.tri_count for m in ms)))
    cols = 4; rows = (len(tiles) + cols - 1) // cols
    cellw, cellh = 340, 480
    sh = Image.new("RGB", (cellw * cols, cellh * rows + 40), (18, 17, 26)); d = ImageDraw.Draw(sh)
    d.text((16, 12), f"FORSAKEN KINGDOM (v0.00.00.00.4) | MBSE CG FOUNDRY - High-Poly 3D Base Models of Level Props ({len(PROPS)} models)", fill=(244, 214, 142))
    for i, (n, im, tri) in enumerate(tiles):
        sc = min((cellw - 20) / im.width, (cellh - 46) / im.height, 1.0)
        im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
        bg = Image.new("RGBA", im2.size, (34, 31, 46, 255)); bg.alpha_composite(im2)
        x = (i % cols) * cellw + (cellw - im2.width) // 2
        y = 40 + (i // cols) * cellh + 32
        sh.paste(bg.convert("RGB"), (x, y))
        d.text(((i % cols) * cellw + 10, 40 + (i // cols) * cellh + 8), f"prop_{n}.obj  {tri:,} tris", fill=(244, 214, 142))
    sh.save(os.path.join(PREV, "16_model_props_3d_base.png"), optimize=True)
    print("props beauty + obj done")


if __name__ == "__main__":
    a = sys.argv[1:] or ["sprites", "beauty"]
    if "sprites" in a: make_sprites()
    if "beauty" in a: make_beauty()
