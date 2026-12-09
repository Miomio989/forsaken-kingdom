"""
Forsaken Kingdom - Quake III Arena-style detail pass for the Level 01 compiler.

  * round_column : 16-sided curved column (torus plinth, entasis shaft with taper, flared moulded capital) with smooth
                   per-vertex normals - replaces the old octagonal pillars everywhere in the citadel
  * arch_ring    : elliptical voussoir archivolt (soffit + moulded faces) under every gothic portal frame
  * tower_trim   : plinth + string-course mouldings and round corner buttress-turrets on the four towers
  * place_props  : collision-validated placement of the sprite props (braziers, chandeliers, torches, columns, barrels,
                   stalagmites / stalactites, censers) - floors / ceilings / walls are probed against level colliders
"""
from __future__ import annotations
import json, math, os, random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROPS_JSON = os.path.join(ROOT, "assets", "sprites", "props", "props.json")


# ----------------------------------------------------------------- curved columns
def lathe_quads(lb, tex, profile, cx, cz, segs, ybase, uv_scale=(2.0, 1.0)):
    """profile: [(r, y, v)] bottom->top. Emits smooth-shaded quads (per-vertex normals, baked AO ramp)."""
    n = len(profile); norms = []
    for i in range(n):
        a = profile[max(0, i - 1)]; b = profile[min(n - 1, i + 1)]
        dr, dy = b[0] - a[0], b[1] - a[1]; l = math.hypot(dr, dy) or 1.0
        norms.append((dy / l, -dr / l))
    ao = [0.74 + 0.26 * min(1.0, max(0.0, (p[1] - ybase) / 2.4)) for p in profile]
    out = lb.tris[tex]
    for j in range(segs):
        a0 = 2 * math.pi * j / segs; a1 = 2 * math.pi * (j + 1) / segs
        ca0, sa0, ca1, sa1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        ua, ub = j / segs * uv_scale[0], (j + 1) / segs * uv_scale[0]
        for i in range(n - 1):
            (r0, y0, v0), (r1, y1, v1) = profile[i], profile[i + 1]
            nr0, ny0 = norms[i]; nr1, ny1 = norms[i + 1]
            q = [((cx + r0 * ca1, y0, cz + r0 * sa1), (nr0 * ca1, ny0, nr0 * sa1), (ub, v0 * uv_scale[1]), ao[i]),
                 ((cx + r0 * ca0, y0, cz + r0 * sa0), (nr0 * ca0, ny0, nr0 * sa0), (ua, v0 * uv_scale[1]), ao[i]),
                 ((cx + r1 * ca0, y1, cz + r1 * sa0), (nr1 * ca0, ny1, nr1 * sa0), (ua, v1 * uv_scale[1]), ao[i + 1]),
                 ((cx + r1 * ca1, y1, cz + r1 * sa1), (nr1 * ca1, ny1, nr1 * sa1), (ub, v1 * uv_scale[1]), ao[i + 1])]
            for k in (0, 1, 2, 0, 2, 3):
                out.append(q[k])


def round_column(lb, cx, y0, cz, radius, height, tex="wall_stone_ashlar", cap_tex="flat_obsidian_panel",
                 collide=True, segs=16):
    R = radius; b = min(0.62, 0.13 * height); H = height
    if collide:
        lb.colliders.append([round(cx - R * 0.92, 3), round(y0, 3), round(cz - R * 0.92, 3),
                             round(cx + R * 0.92, 3), round(y0 + H, 3), round(cz + R * 0.92, 3)])
    base = [(1.38 * R, y0, 0.0), (1.38 * R, y0 + 0.22 * b, 0.2), (1.27 * R, y0 + 0.50 * b, 0.4),
            (1.13 * R, y0 + 0.74 * b, 0.6), (1.04 * R, y0 + b, 0.8)]
    lathe_quads(lb, cap_tex, base, cx, cz, segs, y0, (2.0, 1.0))
    K = 8; shaft = []
    for k in range(K):
        t = k / (K - 1)
        shaft.append((R * (1.0 + 0.07 * math.sin(math.pi * t) - 0.08 * t), y0 + b + (H - 2 * b) * t, (H - 2 * b) * t / 3.5))
    lathe_quads(lb, tex, shaft, cx, cz, segs, y0, (2.0, 1.0))
    cap = [(0.93 * R, y0 + H - b, 0.0), (1.0 * R, y0 + H - 0.86 * b, 0.2), (1.2 * R, y0 + H - 0.55 * b, 0.4),
           (1.38 * R, y0 + H - 0.28 * b, 0.6), (1.46 * R, y0 + H - 0.12 * b, 0.8), (1.46 * R, y0 + H, 1.0),
           (0.0, y0 + H, 1.0)]
    lathe_quads(lb, cap_tex, cap, cx, cz, segs, y0, (2.0, 1.0))


# ----------------------------------------------------------------- arches
def arch_ring(lb, cx, y0, cz, width, height, thickness, axis, tex, pillar_w):
    hw = width * 0.5; ht = thickness * 0.5
    ix = hw - pillar_w - 0.9
    top = y0 + height - 1.1; spring = y0 + height - 2.2
    ry = top - spring
    if ix < 0.9 or ry < 0.5 or spring - y0 < 2.1:
        return
    rx, t, K = ix, 0.40, 16
    pts_i = [(rx * math.cos(math.pi * k / K), spring + ry * math.sin(math.pi * k / K)) for k in range(K + 1)]
    pts_o = [((rx + t) * math.cos(math.pi * k / K), spring + (ry + t * 0.8) * math.sin(math.pi * k / K)) for k in range(K + 1)]

    def P(px, py, d):
        return (cx + px, py, cz + d) if axis == "z" else (cx + d, py, cz + px)
    for k in range(K):
        u0, u1 = k / K * 2.0, (k + 1) / K * 2.0
        for d in (-ht, ht):      # moulded archivolt faces
            lb.add_quad(tex, P(*pts_i[k], d), P(*pts_o[k], d), P(*pts_o[k + 1], d), P(*pts_i[k + 1], d),
                        (u0, 0.0), (u0, 0.4), (u1, 0.4), (u1, 0.0), double_sided=True)
        lb.add_quad(tex, P(*pts_i[k], -ht), P(*pts_i[k], ht), P(*pts_i[k + 1], ht), P(*pts_i[k + 1], -ht),
                    (u0, 0.0), (u0, 1.0), (u1, 1.0), (u1, 0.0), double_sided=True)   # soffit


# ----------------------------------------------------------------- tower trim
def tower_trim(lb):
    """Plinth + string courses on the real wall extents and round buttress-turrets on the four corners."""
    for z in lb.zones:
        if z["kind"] != "tower":
            continue
        zb = z["bounds"]; x0, y0, z0, x1, y1, z1 = zb
        tall = [c for c in lb.colliders if (c[4] - c[1]) >= 6.0 and c[1] <= 0.6 and c[0] >= x0 - 1 and c[3] <= x1 + 1 and c[2] >= z0 - 1 and c[5] <= z1 + 1]
        if not tall:
            continue
        ax0 = min(c[0] for c in tall); ax1 = max(c[3] for c in tall)
        az0 = min(c[2] for c in tall); az1 = max(c[5] for c in tall)
        top = min(y1, max(c[4] for c in tall))
        for yy, hh, ext in ((0.0, 1.0, 0.34), (top - 3.6, 0.42, 0.26), (top * 0.5, 0.34, 0.2)):
            for (a, b_, c_, d_) in ((ax0 - ext, az0 - ext, ax1 + ext, az0), (ax0 - ext, az1, ax1 + ext, az1 + ext),
                                    (ax0 - ext, az0, ax0, az1), (ax1, az0, ax1 + ext, az1)):
                lb.add_box(a, yy, b_, c_, yy + hh, d_, tex="flat_obsidian_panel", top_tex="flat_stone_bronze_inlay", uv_scale=2.0, collide=False)
        for (cx, cz) in ((ax0, az0), (ax1, az0), (ax0, az1), (ax1, az1)):
            round_column(lb, cx, 0.0, cz, 0.78, top - 0.4, tex="wall_stone_ashlar", cap_tex="flat_obsidian_panel", collide=False, segs=18)


# ----------------------------------------------------------------- props
def _load_meta():
    with open(PROPS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def floor_at(lb, x, z, ref):
    best = None
    for b in lb.colliders:
        if b[0] <= x <= b[3] and b[2] <= z <= b[5] and ref - 1.6 <= b[4] <= ref + 0.7:
            if best is None or b[4] > best:
                best = b[4]
    return best


def ceiling_at(lb, x, z, floor):
    best = None
    for b in lb.colliders:
        if b[0] <= x <= b[3] and b[2] <= z <= b[5] and b[1] >= floor + 2.8:
            if best is None or b[1] < best:
                best = b[1]
    return best


def is_free(lb, x, z, r, floor, h=1.7):
    for b in lb.colliders:
        if b[4] > floor + 0.18 and b[1] < floor + h:
            nx = min(max(x, b[0]), b[3]); nz = min(max(z, b[2]), b[5])
            if (nx - x) ** 2 + (nz - z) ** 2 < r * r:
                return False
    return True


SOLID_H = {
    "brazier_gargoyle": 1.45, "torch_serpent": 1.3, "barrel_banded": 1.0,
    "column_twisted": 3.4, "stalagmite_cluster": 1.4,
    "gargoyle_statue": 2.25, "arcane_pedestal": 1.95,
}
FLAME_DY = {
    "brazier_gargoyle": 1.75, "torch_serpent": 2.25, "torch_wall": 0.62,
    "chandelier_iron": -1.30, "censer_hanging": -0.85,
    "iron_cage_skull": -1.45, "arcane_pedestal": 1.65,
}


def place_props(lb, seed=7):
    meta = _load_meta()
    rnd = random.Random(seed)
    lb.props = []
    taken: list[tuple[float, float, float]] = []

    def add(ptype, x, y, z, **kw):
        m = meta[ptype]
        for (tx, ty, tz) in taken:
            if abs(ty - y) < 1.5 and (tx - x) ** 2 + (tz - z) ** 2 < 1.1 ** 2:
                return False
        taken.append((x, y, z))
        lb.props.append(dict(type=ptype, x=round(x, 2), y=round(y, 2), z=round(z, 2), phase=round(rnd.random(), 3), **kw))
        if ptype in SOLID_H and m["solid_radius"] > 0:
            r = m["solid_radius"] * 0.8
            lb.colliders.append([round(x - r, 3), round(y, 3), round(z - r, 3), round(x + r, 3), round(y + SOLID_H[ptype], 3), round(z + r, 3)])
        if m.get("light"):
            L = m["light"]; lb.add_light(x, y + FLAME_DY.get(ptype, 1.5), z, rgb=tuple(L["color"]), radius=L["radius"], intensity=L["intensity"])
            lb.plan_boxes.append(("box", x - 0.35, z - 0.35, x + 0.35, z + 0.35, (255, 170, 60), ""))
        else:
            lb.plan_boxes.append(("box", x - 0.3, z - 0.3, x + 0.3, z + 0.3, (170, 150, 120), ""))
        return True

    def floor_prop(ptype, x, z, refs, rad=None):
        m = meta[ptype]; r = rad if rad is not None else max(0.3, m["solid_radius"] if m["solid_radius"] > 0 else 0.35)
        for ref in refs:
            f = floor_at(lb, x, z, ref)
            if f is not None and is_free(lb, x, z, r, f):
                if add(ptype, x, f, z):
                    return True
        return False

    def ceil_prop(ptype, x, z, refs):
        for ref in refs:
            f = floor_at(lb, x, z, ref)
            if f is None:
                continue
            c = ceiling_at(lb, x, z, f)
            if c is None or c - f > 16:
                continue
            if is_free(lb, x, z, 0.8 if ptype == "chandelier_iron" else 0.4, f, h=c - f - 0.3):
                if add(ptype, x, c, z):
                    return True
        return False

    def wall_torches(zone_b, refs, limit, spacing=7.0):
        x0, y0, z0, x1, y1, z1 = zone_b; n = 0; placed = []
        boxes = [c for c in lb.colliders if (c[4] - c[1]) >= 3.2 and x0 - 1 <= c[0] and c[3] <= x1 + 1 and z0 - 1 <= c[2] and c[5] <= z1 + 1]
        rnd.shuffle(boxes)
        for b in boxes:
            sides = [(b[0] - 0.3, None, (b[2] + 1.0, b[5] - 1.0)), (b[3] + 0.3, None, (b[2] + 1.0, b[5] - 1.0)),
                     (None, b[2] - 0.3, (b[0] + 1.0, b[3] - 1.0)), (None, b[5] + 0.3, (b[0] + 1.0, b[3] - 1.0))]
            for fx, fz, (lo, hi) in sides:
                if hi <= lo:
                    continue
                t = (lo + hi) * 0.5
                x, z = (fx, t) if fx is not None else (t, fz)
                for ref in refs:
                    f = floor_at(lb, x, z, ref)
                    if f is None or abs(f - b[1]) > 0.9:
                        continue
                    if not is_free(lb, x, z, 0.24, f, h=2.5):
                        continue
                    if any((px - x) ** 2 + (pz - z) ** 2 < spacing ** 2 and abs(py - f) < 3 for px, py, pz in placed):
                        continue
                    if add("torch_wall", x, f + 1.85, z):
                        placed.append((x, f, z)); n += 1
                    break
                if n >= limit:
                    return

    Z = {z["name"]: z["bounds"] for z in lb.zones}
    def zone(sub):
        for k, v in Z.items():
            if sub in k:
                return v
        return None

    # --- Citadel Inner Yard
    yard = [0.2]
    for (x, z) in ((-7, 7), (7, 7), (-7, -5), (7, -5)): floor_prop("brazier_gargoyle", x, z, yard)
    for (x, z) in ((-13.2, 12.4), (-12.3, 13.2), (-13.4, 13.7), (13.0, 12.6), (12.1, 13.4)): floor_prop("barrel_banded", x, z, yard)
    for (x, z) in ((-11, 5.8), (11, 5.8), (-11, -5.8), (11, -5.8)): floor_prop("column_twisted", x, z, yard)   # keep the E/W viaduct gates (|z|<3.5) clear
    for (x, z) in ((-3.5, -13), (3.5, -13), (-3.5, 13.5), (3.5, 13.5)): floor_prop("torch_serpent", x, z, yard)
    for (x, z) in ((-9.8, -10.4), (9.8, -10.4)): floor_prop("gargoyle_statue", x, z, yard)
    # --- Grand Cathedral
    cath = [1.6]
    for zz in (-37, -46, -55):
        for sx in (-6.5, 6.5): floor_prop("column_twisted", sx, zz, cath)
    for zz in (-40, -49, -58):
        add("chandelier_iron", 0.0, 16.5, zz)
    for (x, z) in ((-12, -34), (12, -34), (-12, -62), (12, -62)): floor_prop("brazier_gargoyle", x, z, cath)
    for (x, z) in ((-11.2, -43), (11.2, -43), (-11.2, -55), (11.2, -55)): floor_prop("gargoyle_statue", x, z, cath)
    for (x, z) in ((-3.5, -43), (3.5, -43), (-3.5, -52), (3.5, -52)): add("censer_hanging", x, 15.2, z)
    for (x, z) in ((-14.5, -40), (14.5, -40), (-14.5, -52), (14.5, -52)): floor_prop("torch_serpent", x, z, cath)
    if zone("Cathedral"): wall_torches(zone("Cathedral"), cath, 6)
    # --- Azure Tide / Molten Maw temples
    az = [0.0, 1.0]
    for (x, z) in ((-40, -7), (-40, 7), (-53, -7), (-53, 7)): floor_prop("brazier_gargoyle", x, z, az)
    for (x, z) in ((-46, -11), (-46, 11)): floor_prop("torch_serpent", x, z, az)
    for (x, z) in ((-51.5, -3.5), (-51.5, 3.5)): floor_prop("arcane_pedestal", x, z, az)
    for (x, z) in ((-44, 0), (-49, 0)): ceil_prop("censer_hanging", x, z, az)
    if zone("Azure"): wall_torches(zone("Azure"), az, 3)
    mm = [-1.0, 0.0, 1.0]
    for (x, z) in ((36, -8), (36, 8), (57, -8), (57, 8)): floor_prop("brazier_gargoyle", x, z, mm)
    for (x, z) in ((40, -5), (40, 5), (52, -5), (52, 5)): floor_prop("column_twisted", x, z, mm)
    for (x, z) in ((46, -12), (46, 12)): floor_prop("torch_serpent", x, z, mm)
    for (x, z) in ((56.5, -4.5), (56.5, 4.5)): floor_prop("gargoyle_statue", x, z, mm)
    if zone("Molten"): wall_torches(zone("Molten"), mm, 3)
    # --- Cloister of the Overgrown Vault
    cl = [0.0, 1.0]
    for (x, z) in ((-12.5, 40), (-11.6, 41), (-33, 53), (-32, 54.2)): floor_prop("barrel_banded", x, z, cl)
    for (x, z) in ((-30, 38), (-14, 38), (-30, 54), (-14, 54)): floor_prop("torch_serpent", x, z, cl)
    for (x, z) in ((-22, 46), (-27, 44), (-17, 44)): floor_prop("column_twisted", x, z, cl)
    for (x, z) in ((-28.0, 51.5), (-16.0, 51.5)): floor_prop("gargoyle_statue", x, z, cl)
    if zone("Cloister"): wall_torches(zone("Cloister"), cl, 3)
    # --- Dungeon corridors, Abyssal Catacomb Balcony & Crypt-Temple (y = -5)
    dg = [-5.0]
    for (x, z) in ((-2.6, 31.5), (-2.6, 39.5), (8.5, 30), (-2.6, 45.5), (8.4, 45)): floor_prop("barrel_banded", x, z, dg)
    for (x, z) in ((0.0, 33.5), (0.0, 42.5)): ceil_prop("iron_cage_skull", x, z, dg)
    for (x, z) in ((2.0, 24), (2.0, 38)): ceil_prop("censer_hanging", x, z, dg)
    if zone("Dungeon"): wall_torches(zone("Dungeon"), dg, 5, 7.5)
    # Abyssal Catacomb Balcony props (y = -5.0, z = 51..64)
    for (x, z) in ((-3.6, 53.5), (3.6, 53.5)): floor_prop("gargoyle_statue", x, z, dg)
    for (x, z) in ((-3.6, 60.5), (3.6, 60.5)): floor_prop("brazier_gargoyle", x, z, dg)
    for (x, z) in ((-2.2, 56.5), (2.2, 56.5)): add("iron_cage_skull", x, 0.7, z)
    # Crypt-Temple of the Twin Knights
    for (x, z) in ((12, 37.5), (32, 37.5), (12, 55), (32, 55), (22, 56), (33, 46), (11.4, 46)): floor_prop("stalagmite_cluster", x, z, dg)
    for (x, z) in ((16, 41), (28, 41), (16, 51), (28, 51), (22, 46)): ceil_prop("stalactite_cluster", x, z, dg)
    for (x, z) in ((18, 42), (26, 42), (18, 50), (26, 50)): floor_prop("column_twisted", x, z, dg)
    for (x, z) in ((22, 38.5), (22, 54)): floor_prop("brazier_gargoyle", x, z, dg)
    for (x, z) in ((17.5, 46.0), (26.5, 46.0)): ceil_prop("iron_cage_skull", x, z, dg)
    if zone("Crypt"): wall_torches(zone("Crypt"), dg, 4)
    # --- Belvederes (Thunder Spire & Reliquary Pavilion)
    for (x, z) in ((28.0, -24.5), (28.0, -18.5)): floor_prop("arcane_pedestal", x, z, [0.0])
    for (x, z) in ((-28.2, -24.2), (-28.2, -18.8)): floor_prop("torch_serpent", x, z, [0.0])
    # --- Four towers: corner serpent torches on every storey + braziers, arcane pedestals & wall torches
    for key in ("Bastion", "Spire", "Watchtower", "Obsidian"):
        tb = zone(key)
        if not tb: continue
        x0, y0, z0, x1, y1, z1 = tb
        refs = [0.5 + 4.2 * i for i in range(7)]
        for (x, z) in ((x0 + 2.2, z0 + 2.2), (x1 - 2.2, z0 + 2.2), (x0 + 2.2, z1 - 2.2), (x1 - 2.2, z1 - 2.2)):
            for ref in refs:
                floor_prop("torch_serpent", x, z, [ref])
        if key in ("Obsidian", "Bastion"):
            floor_prop("arcane_pedestal", (x0 + x1) / 2, (z0 + z1) / 2, [0.5])
        else:
            floor_prop("brazier_gargoyle", (x0 + x1) / 2, (z0 + z1) / 2, [0.5])
        wall_torches(tb, refs, 4, 8.0)
    # per-prop tint from nearby baked lights (flame props stay fullbright)
    for p in lb.props:
        m = meta[p["type"]]
        if m.get("light"):
            p["tint"] = [1.0, 1.0, 1.0]; continue
        s = 0.0
        for l in lb.lights:
            d = math.dist((p["x"], p["y"] + 1.0, p["z"]), l["pos"])
            a = max(0.0, 1.0 - d / l["radius"]); s += a * a * l["intensity"]
        t = min(1.15, 0.66 + 0.5 * s)
        p["tint"] = [round(t, 3), round(t, 3), round(t * 1.03, 3)]
    print(f"Placed {len(lb.props)} props: " + ", ".join(f"{k}={sum(1 for p in lb.props if p['type'] == k)}" for k in meta))


# ------------------------------------------------------------------------------------------------ belvederes (v3)
def _landing(lb, side, cz=-21.5):
    """Causeway landing (z = cz -3.4 .. +3.4) that joins the N-S causeway at x = side*46 to a spur bridge."""
    x0, x1 = (43.2, 48.8) if side > 0 else (-48.8, -43.2)
    lb.add_box(x0, -1.4, cz - 3.4, x1, 0.0, cz + 3.4, tex="wall_stone_ashlar", top_tex="flat_diamond_slate", uv_scale=3.0)
    lb.add_box(x0 + 1.0, -17.0, cz - 2.6, x1 - 1.0, -1.4, cz + 2.6, tex="wall_mossy_stone", uv_scale=4.0)          # pier
    outer = (x1 - 0.5, x1) if side > 0 else (x0, x0 + 0.5)
    inner = (x0, x0 + 0.5) if side > 0 else (x1 - 0.5, x1)
    lb.add_box(outer[0], 0.0, cz - 3.4, outer[1], 1.1, cz + 3.4, tex="wall_stone_ashlar", uv_scale=3.0)             # outer parapet
    for a, b in ((cz - 3.4, cz - 2.3), (cz + 2.3, cz + 3.4)):                                                      # inner parapet, open at the spur
        lb.add_box(inner[0], 0.0, a, inner[1], 1.1, b, tex="wall_stone_ashlar", uv_scale=3.0)
    bx = side * 47.7                                                    # braziers hug the outer parapet, lane stays free
    lb.add_brazier_lamp(bx, 0.0, cz - 2.6, rgb=(1.0, 0.62, 0.26), radius=13.0, intensity=1.1)
    lb.add_brazier_lamp(bx, 0.0, cz + 2.6, rgb=(1.0, 0.62, 0.26), radius=13.0, intensity=1.1)


def _pavilion_shell(lb, cx, cz, side, side_tex, floor_tex, col_tex):
    """Shared plan: 11x11 platform over the chasm, parapets (open towards the spur), 4 round columns, floor inlay."""
    h = 5.5
    lb.add_box(cx - h, -1.4, cz - h, cx + h, 0.0, cz + h, tex=side_tex, top_tex=floor_tex, uv_scale=3.0)
    lb.add_box(cx - 3.4, -17.0, cz - 3.4, cx + 3.4, -1.4, cz + 3.4, tex="wall_mossy_stone", uv_scale=4.0)           # pier into the abyss
    t = 0.5; ph = 1.15
    for (a, b, c, d) in ((cx - h, cz - h, cx + h, cz - h + t), (cx - h, cz + h - t, cx + h, cz + h)):             # N / S parapets
        lb.add_box(a, 0.0, b, c, ph, d, tex=side_tex, uv_scale=3.0)
    if side > 0:                                                                                                    # entrance east
        lb.add_box(cx - h, 0.0, cz - h, cx - h + t, ph, cz + h, tex=side_tex, uv_scale=3.0)
        gate = [(cx + h - t, cz - h, cx + h, cz - 2.3), (cx + h - t, cz + 2.3, cx + h, cz + h)]
    else:                                                                                                           # entrance west
        lb.add_box(cx + h - t, 0.0, cz - h, cx + h, ph, cz + h, tex=side_tex, uv_scale=3.0)
        gate = [(cx - h, cz - h, cx - h + t, cz - 2.3), (cx - h, cz + 2.3, cx - h + t, cz + h)]
    for (x0, z0, x1, z1) in gate:
        lb.add_box(x0, 0.0, z0, x1, ph, z1, tex=side_tex, uv_scale=3.0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            round_column(lb, cx + sx * 4.5, 0.0, cz + sz * 4.5, 0.55, 7.0, tex=col_tex, cap_tex="flat_obsidian_panel")
    for z in (cz - 4.5, cz + 4.5):                                                                                  # architrave
        lb.add_box(cx - 5.0, 7.0, z - 0.45, cx + 5.0, 7.8, z + 0.45, tex=side_tex, uv_scale=3.0, collide=False)
    for x in (cx - 4.5, cx + 4.5):
        lb.add_box(x - 0.45, 7.0, cz - 5.0, x + 0.45, 7.8, cz + 5.0, tex=side_tex, uv_scale=3.0, collide=False)
    lb.add_box(cx - 3.0, 0.0, cz - 3.0, cx + 3.0, 0.03, cz + 3.0, tex=side_tex, top_tex="flat_chaos_star", faces="U",
               uv_scale=6.0, fit_faces={"U"}, collide=False)


def belvederes(lb, cz=-21.5):
    """Two new chasm pavilions: NE 'Thunder Spire Belvedere' (lightning rod, storm-driven light) and NW 'Reliquary
    Pavilion of the Drowned Saint' (roofed sandstone shrine, candle light + stained glass), each reached by a spur bridge
    from a landing on the east / west causeway."""
    import math
    # ---- NE: Thunder Spire Belvedere -------------------------------------------------------------------------
    cx = 31.0
    _landing(lb, +1, cz)
    lb.add_viaduct(43.3, cz, 36.6, cz, y=0.0, width=4.6, deck_tex="flat_obsidian_panel", side_tex="wall_iron_rivets",
                   parapet=True, piers=False, open_gaps=False, lamp_rgb=(0.45, 0.68, 1.0))
    _pavilion_shell(lb, cx, cz, +1, "wall_iron_rivets", "flat_obsidian_panel", "wall_cobble_dark")
    lb.add_box(cx - 1.5, 0.0, cz - 1.5, cx + 1.5, 0.6, cz + 1.5, tex="wall_iron_trident", top_tex="flat_trident_tile", uv_scale=3.0, fit_faces={"N", "S", "E", "W"})
    lb.add_box(cx - 0.95, 0.6, cz - 0.95, cx + 0.95, 1.5, cz + 0.95, tex="wall_obsidian_skull", top_tex="flat_obsidian_panel", uv_scale=2.0, fit_faces={"N", "S", "E", "W"})
    lb.add_oct_pillar(cx, 1.5, cz, 0.34, 11.0, tex="wall_iron_rivets", cap_tex="flat_obsidian_panel")
    lb.add_box(cx - 0.3, 12.5, cz - 0.3, cx + 0.3, 13.3, cz + 0.3, tex="flat_cobalt_water", top_tex="flat_cobalt_water", uv_scale=1.0,
               collide=False, bottom_ao=1.6, top_ao=1.8)
    lb.add_light(cx, 11.0, cz, rgb=(0.55, 0.76, 1.0), radius=36.0, intensity=2.6, style="storm")        # surges with every lightning strike
    lb.add_light(cx, 3.0, cz, rgb=(0.40, 0.62, 1.0), radius=14.0, intensity=1.2, style="pulse")
    for sx in (-1, 1):
        for sz in (-1, 1):
            lb.add_light(cx + sx * 4.5, 3.4, cz + sz * 4.5, rgb=(0.35, 0.58, 1.0), radius=10.0, intensity=0.9, style="pulse")
    lb.add_zone("Thunder Spire Belvedere", "Lightning-Rod Pavilion over the Chasm", "courtyard",
                (cx - 6.0, -4.0, cz - 6.0, cx + 6.0, 16.0, cz + 6.0), view_pos=(cx + 4.6, 1.75, cz), view_yaw=-math.pi / 2, view_pitch=0.10)
    lb.plan_boxes.append(("courtyard", cx - 5.5, cz - 5.5, cx + 5.5, cz + 5.5, (44, 78, 110), "Thunder Spire"))

    # ---- NW: Reliquary Pavilion of the Drowned Saint -----------------------------------------------------------
    cx = -31.0
    _landing(lb, -1, cz)
    lb.add_viaduct(-43.3, cz, -36.6, cz, y=0.0, width=4.6, deck_tex="flat_sandstone_diamond", side_tex="wall_sandstone_carved",
                   parapet=True, piers=False, open_gaps=False, lamp_rgb=(1.0, 0.78, 0.42))
    _pavilion_shell(lb, cx, cz, -1, "wall_sandstone_carved", "flat_sandstone_diamond", "wall_sandstone_carved")
    lb.add_box(cx + 4.9, 0.0, cz - 5.0, cx + 5.5, 7.8, cz + 5.0, tex="wall_sandstone_carved", uv_scale=3.0)          # back wall
    lb.add_box(cx + 4.8, 1.0, cz - 2.2, cx + 4.9, 6.6, cz + 2.2, tex="wall_stained_glass_arch", faces="W", fit_faces={"W"}, collide=False)
    lb.add_box(cx - 1.3, 0.0, cz - 1.3, cx + 1.3, 4.4, cz + 1.3, tex="wall_sandstone_carved", top_tex="flat_green_marble",
               west_tex="wall_guardian_statue", fit_faces={"W"}, uv_scale=3.0)                                       # reliquary shrine
    lb.add_box(cx - 1.7, 0.0, cz - 1.7, cx + 1.7, 0.5, cz + 1.7, tex="wall_sandstone_carved", top_tex="flat_green_marble", uv_scale=3.0)
    lb.add_box(cx - 5.6, 7.8, cz - 5.6, cx + 5.6, 8.5, cz + 5.6, tex="wall_sandstone_carved", bottom_tex="flat_wood_planks", uv_scale=3.0)
    lb.add_pyramid_roof(cx, 8.5, cz, 7.9, 4.6, sides=4, tex="flat_diamond_slate", rot_offset=math.pi / 4)
    for sx in (-1, 1):
        for sz in (-1, 1):
            lb.add_light(cx + sx * 2.7, 1.7, cz + sz * 2.7, rgb=(1.0, 0.78, 0.42), radius=12.0, intensity=1.1, style="candle")
    lb.add_light(cx, 5.4, cz, rgb=(0.40, 1.0, 0.72), radius=18.0, intensity=1.3, style="pulse")
    lb.add_light(cx - 2.0, 5.5, cz, rgb=(1.0, 0.55, 0.30), radius=16.0, intensity=1.0, style="flame")
    lb.add_zone("Reliquary Pavilion of the Drowned Saint", "Sandstone Shrine, Candles & Stained Glass over the Chasm", "courtyard",
                (cx - 6.0, -4.0, cz - 6.0, cx + 6.0, 14.0, cz + 6.0), view_pos=(cx - 4.6, 1.75, cz), view_yaw=math.pi / 2, view_pitch=0.08)
    lb.plan_boxes.append(("courtyard", cx - 5.5, cz - 5.5, cx + 5.5, cz + 5.5, (110, 92, 52), "Reliquary Pavilion"))


# ------------------------------------------------------------------------------------------------ v0.00.00.00.4 architectural upgrades
def cathedral_vault(lb, cy: float = 1.6):
    """Soaring multi-segment Gothic Ribbed Vaulted Nave Ceiling replacing the flat slab in Grand Cathedral."""
    z0, z1 = -64.5, -29.5
    # Pointed Gothic barrel vault profile spanning x = -16.6 .. +16.6, rising from y = cy+12.2 to cy+16.6
    K = 10
    pts = []
    for i in range(K + 1):
        t = i / K
        ang = math.pi * (1.0 - t)
        px = 16.6 * math.cos(ang)
        # Pointed Gothic arch lift (higher lancet peak at centre!)
        py = cy + 12.2 + 4.4 * (math.sin(ang) ** 0.78)
        pts.append((px, py))

    # Vault web shells (subdivided longitudinally for crisp chandelier/candle light gradients!)
    nz = 7
    zs = [z0 + (z1 - z0) * j / nz for j in range(nz + 1)]
    for j in range(nz):
        za, zb = zs[j], zs[j + 1]
        for i in range(K):
            xa, ya = pts[i]
            xb, yb = pts[i + 1]
            # Inward-facing underside of vault (CCW viewed from below)
            lb.add_quad("flat_obsidian_panel",
                        (xa, ya, za), (xb, yb, za), (xb, yb, zb), (xa, ya, zb),
                        (i * 0.5, j * 0.8), ((i + 1) * 0.5, j * 0.8),
                        ((i + 1) * 0.5, (j + 1) * 0.8), (i * 0.5, (j + 1) * 0.8),
                        ao=(0.82, 0.86, 0.86, 0.82))

    # Sculpted stone transverse Gothic vault ribs at every nave bay!
    for rz in (-33.0, -41.0, -49.0, -56.5, -63.0):
        hw = 0.55
        drop = 0.62
        for i in range(K):
            xa, ya = pts[i]; xb, yb = pts[i + 1]
            # Inner soffit + two moulded rib sides
            lb.add_quad("wall_stone_ashlar",
                        (xa, ya - drop, rz - hw), (xb, yb - drop, rz - hw),
                        (xb, yb - drop, rz + hw), (xa, ya - drop, rz + hw),
                        (i * 0.4, 0.0), ((i + 1) * 0.4, 0.0), ((i + 1) * 0.4, 0.4), (i * 0.4, 0.4),
                        ao=(0.88, 0.92, 0.92, 0.88))
            for sgn in (-1, 1):
                z_f = rz + sgn * hw
                lb.add_quad("wall_stone_ashlar",
                            (xa, ya - drop, z_f), (xb, yb - drop, z_f), (xb, yb, z_f), (xa, ya, z_f),
                            (i * 0.4, 0.0), ((i + 1) * 0.4, 0.0), ((i + 1) * 0.4, 0.35), (i * 0.4, 0.35),
                            double_sided=True, ao=(0.85, 0.90, 0.82, 0.80))

    # Gable tympanum end-caps sealing the pointed vault at North (-64.5) and South (-29.5)
    for z_end, flip in ((z0, False), (z1, True)):
        for i in range(K):
            xa, ya = pts[i]; xb, yb = pts[i + 1]
            if not flip:
                lb.add_quad("wall_stone_ashlar", (xa, cy + 12.2, z_end), (xb, cy + 12.2, z_end), (xb, yb, z_end), (xa, ya, z_end),
                            (xa / 4.0, 0.0), (xb / 4.0, 0.0), (xb / 4.0, (yb - cy - 12.2) / 4.0), (xa / 4.0, (ya - cy - 12.2) / 4.0))
            else:
                lb.add_quad("wall_stone_ashlar", (xb, cy + 12.2, z_end), (xa, cy + 12.2, z_end), (xa, ya, z_end), (xb, yb, z_end),
                            (xb / 4.0, 0.0), (xa / 4.0, 0.0), (xa / 4.0, (ya - cy - 12.2) / 4.0), (xb / 4.0, (yb - cy - 12.2) / 4.0))


def dungeon_barrel_vault(lb, dy_fl: float = -5.0):
    """Curved stone barrel-vault arches overhead inside the subterranean dungeon corridor (z = 28..48.5)."""
    K = 8
    hw = 3.45
    y_spring = dy_fl + 3.95
    ry = 1.65
    pts = [(hw * math.cos(math.pi * (1.0 - i / K)), y_spring + ry * math.sin(math.pi * (1.0 - i / K))) for i in range(K + 1)]
    for rz in (30.5, 35.0, 39.5, 44.0, 48.0):
        rt = 0.42
        for i in range(K):
            xa, ya = pts[i]; xb, yb = pts[i + 1]
            lb.add_quad("wall_stone_ashlar",
                        (xa, ya - 0.32, rz - rt), (xb, yb - 0.32, rz - rt),
                        (xb, yb - 0.32, rz + rt), (xa, ya - 0.32, rz + rt),
                        (i * 0.35, 0.0), ((i + 1) * 0.35, 0.0), ((i + 1) * 0.35, 0.35), (i * 0.35, 0.35),
                        double_sided=True, ao=(0.76, 0.84, 0.84, 0.76))


def viaduct_arches(lb, axis: str, c_other: float, a0: float, a1: float, y: float, half_w: float,
                   n_piers: int, tex: str = "wall_stone_ashlar"):
    """True curved stone masonry underside arches spanning between chasm viaduct piers."""
    if n_piers < 2:
        return
    span = (a1 - a0) / n_piers
    if span < 5.0:
        return
    K = 8
    r_arch = min(span * 0.42, 4.4)
    y_top = y - 1.35
    y_spring = y_top - r_arch * 0.72
    hw = half_w * 0.86
    for seg in range(n_piers):
        mid = a0 + (seg + 0.5) * span
        for i in range(K):
            t0 = math.pi * i / K; t1 = math.pi * (i + 1) / K
            p0 = mid - r_arch * math.cos(t0); py0 = y_spring + r_arch * 0.72 * math.sin(t0)
            p1 = mid - r_arch * math.cos(t1); py1 = y_spring + r_arch * 0.72 * math.sin(t1)
            if axis == "z":
                # Bridge runs along Z, width along X
                lb.add_quad(tex, (c_other - hw, py0, p0), (c_other + hw, py0, p0),
                            (c_other + hw, py1, p1), (c_other - hw, py1, p1),
                            (0.0, i / K), (1.2, i / K), (1.2, (i + 1) / K), (0.0, (i + 1) / K), double_sided=True)
                for sx in (-hw, hw):
                    lb.add_quad(tex, (c_other + sx, py0, p0), (c_other + sx, py1, p1),
                                (c_other + sx, y_top, p1), (c_other + sx, y_top, p0),
                                (i / K, 0.0), ((i + 1) / K, 0.0), ((i + 1) / K, 0.8), (i / K, 0.8), double_sided=True)
            else:
                # Bridge runs along X, width along Z
                lb.add_quad(tex, (p0, py0, c_other - hw), (p0, py0, c_other + hw),
                            (p1, py1, c_other + hw), (p1, py1, c_other - hw),
                            (0.0, i / K), (1.2, i / K), (1.2, (i + 1) / K), (0.0, (i + 1) / K), double_sided=True)
                for sz in (-hw, hw):
                    lb.add_quad(tex, (p0, py0, c_other + sz), (p1, py1, c_other + sz),
                                (p1, y_top, c_other + sz), (p0, y_top, c_other + sz),
                                (i / K, 0.0), ((i + 1) / K, 0.0), ((i + 1) / K, 0.8), (i / K, 0.8), double_sided=True)


def catacomb_balcony(lb, dy_fl: float = -5.0):
    """
    NEW 15th Landmark: Abyssal Catacomb Balcony (x = -5.6..+5.6, z = 49.5..64.5, y = -5.0).
    A vaulted subterranean cliffside Gothic gallery opening South out of the Vaulted Dungeon Corridors,
    framed by towering open Gothic storm arches, spiked iron portcullis valances, and an unobstructed view
    over the bottomless storm chasm and distant abyssal monoliths!
    """
    z0, z1 = 49.5, 64.5
    # Deep foundational rock pier plunging into the bottomless chasm
    lb.add_box(-5.6, -34.0, z0, 5.6, dy_fl - 1.4, z1, tex="wall_cobble_dark", uv_scale=4.5, collide=False)
    # Main gallery floor (y = -5.0) + inlaid crimson Chaos-Star ceremonial dais
    lb.add_box(-5.6, dy_fl - 1.4, z0, 5.6, dy_fl, z1, tex="wall_cobble_dark", top_tex="flat_diamond_slate",
               uv_scale=3.4, plan_color=(98, 58, 128))
    lb.add_box(-2.8, dy_fl, z0 + 4.8, 2.8, dy_fl + 0.06, z0 + 10.4, tex="wall_stone_ashlar", top_tex="flat_chaos_star",
               faces="U", fit_faces={"U"}, collide=False)
    # Side flanking walls with gothic overlook openings & hooded guardian shrine alcoves
    for sx in (-1, 1):
        wx0 = -5.6 if sx < 0 else 4.6
        wx1 = -4.6 if sx < 0 else 5.6
        lb.add_box(wx0, dy_fl, z0, wx1, dy_fl + 6.2, z0 + 4.2, tex="wall_cobble_dark", uv_scale=3.6)
        # Hooded Guardian Statue shrine panel mounted on inner flanking wall!
        face_in = "E" if sx < 0 else "W"
        px_in = -4.55 if sx < 0 else 4.55
        lb.add_box(px_in - 0.06, dy_fl + 0.3, z0 + 0.6, px_in + 0.06, dy_fl + 5.2, z0 + 3.6,
                   tex="wall_guardian_statue", fit_faces={face_in}, faces=face_in, collide=False)
        # Low crenelated chasm balcony parapet along open sides & South cliff edge!
        lb.add_box(wx0, dy_fl, z0 + 4.2, wx1, dy_fl + 1.15, z1, tex="wall_stone_ashlar", top_tex="flat_obsidian_panel", uv_scale=3.0)
        # Sculpted round colonnade columns carrying the open Gothic chasm canopy
        for cz in (z0 + 4.5, z0 + 9.5, z1 - 0.8):
            round_column(lb, sx * 5.0, dy_fl, cz, 0.56, 6.2, tex="wall_stone_ashlar", cap_tex="flat_obsidian_panel")
        # Side upper iron portcullis valance framing the storm abyss (true-scale vertical bars!)
        lb.add_box(wx0 + 0.42, dy_fl + 4.4, z0 + 5.0, wx0 + 0.56, dy_fl + 6.1, z1 - 1.2,
                   tex="wall_iron_portcullis", uv_scale=2.2, faces="EW", collide=False)

    # South dramatic chasm overlook parapet (open panoramic view straight into the tempest void!)
    lb.add_box(-5.6, dy_fl, z1 - 0.9, 5.6, dy_fl + 1.12, z1, tex="wall_stone_ashlar", top_tex="flat_obsidian_panel", uv_scale=3.0)
    # South grand pointed Gothic portal arch framing the storm horizon
    lb.add_arch_frame(0.0, dy_fl, z1 - 0.5, 10.6, 6.4, 1.0, axis="z", tex="wall_stone_ashlar", pillar_w=0.9, collide=False)
    lb.add_box(-4.2, dy_fl + 4.3, z1 - 0.55, 4.2, dy_fl + 6.0, z1 - 0.42,
               tex="wall_iron_portcullis", uv_scale=2.2, faces="NS", collide=False)

    # Roof canopy + Gothic peaked spire over the outer balcony (leaves sides & south open to storm lightning!)
    lb.add_box(-5.8, dy_fl + 6.0, z0, 5.8, dy_fl + 7.2, z1 + 0.2, tex="wall_stone_ashlar",
               top_tex="flat_diamond_slate", bottom_tex="flat_obsidian_panel", uv_scale=3.6, collide=False)
    lb.add_pyramid_roof(0.0, dy_fl + 7.2, (z0 + z1) * 0.5 + 1.5, 6.8, 5.4, sides=4, tex="flat_diamond_slate", rot_offset=math.pi / 4)

    # Rich Build-Engine layered lighting: warm flickering braziers + storm-linked abyssal sky spill + dying fault sconce!
    lb.add_light(0.0, dy_fl + 4.5, z0 + 11.5, rgb=(0.50, 0.72, 1.0), radius=24.0, intensity=1.8, style="storm")
    lb.add_light(-3.2, dy_fl + 3.2, z0 + 3.0, rgb=(1.0, 0.58, 0.22), radius=14.0, intensity=1.15, style="fault")
    lb.add_light(3.2, dy_fl + 3.2, z0 + 3.0, rgb=(1.0, 0.62, 0.24), radius=14.0, intensity=1.20, style="flame")
    lb.add_light(0.0, dy_fl + 2.8, z0 + 7.6, rgb=(1.0, 0.42, 0.16), radius=16.0, intensity=1.10, style="pulse")

    lb.add_zone(
        "Abyssal Catacomb Balcony", "Subterranean Cliffside Gothic Overlook & Storm Portal", "dungeon",
        (-5.8, dy_fl - 1.0, z0, 5.8, dy_fl + 8.0, z1 + 1.0),
        view_pos=(0.0, dy_fl + 1.75, z0 + 2.0), view_yaw=math.pi, view_pitch=0.04
    )
    lb.plan_boxes.append(("dungeon", -5.6, z0, 5.6, z1, (108, 62, 138), "Abyssal Balcony"))


def chasm_monoliths(lb):
    """Distant abyssal rock spires & ruined gothic watch-monoliths rising from the storm chasm around the citadel."""
    specs = [
        # (x, z, base_y, top_y, radius, tex, crown_rgb)
        (-78.0, -68.0, -45.0, 14.0, 5.2, "wall_stone_ashlar", (0.35, 0.62, 1.0)),
        ( 78.0, -68.0, -45.0, 18.0, 5.6, "wall_cobble_dark",  (1.0, 0.44, 0.16)),
        (-86.0,   4.0, -45.0, 11.0, 4.8, "wall_mossy_stone",  None),
        ( 86.0,   6.0, -45.0, 15.0, 5.0, "wall_cobble_dark",  (1.0, 0.36, 0.12)),
        (-76.0,  72.0, -45.0, 13.0, 5.2, "wall_mossy_stone",  None),
        ( 76.0,  72.0, -45.0, 19.0, 5.5, "flat_obsidian_panel", (0.32, 0.58, 1.0)),
        (  0.0,  86.0, -45.0, 16.0, 5.4, "flat_obsidian_panel", (0.45, 0.68, 1.0)),
        (  0.0, -92.0, -45.0, 22.0, 6.2, "wall_stone_ashlar",   (1.0, 0.65, 0.28)),
    ]
    for (mx, mz, y0, y1, r, tex, glow) in specs:
        # Tapered 6-sided jagged chasm monolith (ultra lightweight ~36 tris each, non-colliding!)
        sides = 6
        pts_b = [(mx + r * 1.35 * math.cos(math.tau * i / sides), mz + r * 1.35 * math.sin(math.tau * i / sides)) for i in range(sides)]
        pts_t = [(mx + r * 0.72 * math.cos(math.tau * i / sides + 0.18), mz + r * 0.72 * math.sin(math.tau * i / sides + 0.18)) for i in range(sides)]
        for i in range(sides):
            xa, za = pts_b[i]; xb, zb = pts_b[(i + 1) % sides]
            xc, zc = pts_t[i]; xd, zd = pts_t[(i + 1) % sides]
            lb.add_quad(tex, (xb, y0, zb), (xa, y0, za), (xc, y1, zc), (xd, y1, zd),
                        (0.0, 4.0), (1.5, 4.0), (1.5, 0.0), (0.0, 0.0), ao=(0.35, 0.35, 0.92, 0.92))
        lb.add_pyramid_roof(mx, y1, mz, r * 0.78, r * 2.2, sides=6, tex="flat_diamond_slate", rot_offset=0.18)
        if glow is not None:
            # Tiny glowing distant beacon slit atop the monolith
            lb.add_box(mx - 0.8, y1 - 3.5, mz - 0.8, mx + 0.8, y1 - 1.2, mz + 0.8,
                       tex="flat_cobalt_water" if glow[2] > glow[0] else "flat_lava_magma",
                       collide=False, bottom_ao=1.5, top_ao=1.6)
