"""
Forsaken Kingdom - Quake III Arena-Style Parametric 3D Level Architect & Mesh Compiler.
Builds Level 01: "Citadel of the Forsaken Chasm":
  - 4 Distinctive Towers:
      1. Bastion of the Iron Trident (NW, x=-46, z=-36)
      2. Spire of the Weeping Gargoyle (NE, x=+46, z=-36)
      3. Watchtower of Moss & Timber (SW, x=-46, z=+36)
      4. Obsidian Obelisk Belfry (SE, x=+46, z=+36)
  - 5 Unique Temples:
      1. Grand Cathedral of the Crimson Star (N Grand Hall, x=0, z=-44, y=1.6)
      2. Sanctum of the Azure Tide (W Water Temple, x=-46, z=0)
      3. Temple of the Molten Maw (E Lava Crucible Temple, x=+46, z=0)
      4. Cloister of the Overgrown Vault (SW Inner Yard & Shrine, x=-22, z=+46)
      5. Crypt-Temple of the Twin Knights (SE Subterranean Dungeon Temple, x=+22, z=+46, y=-5.0)
  - Indoors & Courtyards:
      * Citadel Inner Yard Plaza (Center Spawn, x=0, z=0, y=0)
      * Grand Cathedral Vaulted Hall & Transepts
      * Vaulted Subterranean Dungeon Corridors & Undercroft Passages (y=-5.0)
      * Cloister Arcaded Inner Courtyard & Enterable Multi-Story Tower Interiors
  - 8+ Arched Stone Viaducts & High Iron-Grate Sky-Bridges spanning a Bottomless Chasm.

Outputs:
  - data/level_01.json (optimized texture-batched baked-lit triangle buffers + AABB colliders)
  - visual-preview/04_level_blueprint.png (architectural plan & elevation overview)
"""
from __future__ import annotations
import json, math, os, sys
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from engine import level_details as LD
DATA_DIR = os.path.join(ROOT, "data")
PREV_DIR = os.path.join(ROOT, "visual-preview")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PREV_DIR, exist_ok=True)


class LevelBuilder:
    def __init__(self):
        # Each quad/tri stored per texture: list of (pos3, norm3, uv2, ao_mult)
        self.tris: dict[str, list[tuple]] = defaultdict(list)
        # Solid AABB colliders: (x0, y0, z0, x1, y1, z1)
        self.colliders: list[list[float]] = []
        # Point lights: (x, y, z, r, g, b, radius, intensity)
        self.lights: list[dict] = []
        # Named architectural zones for HUD, minimap & quick-inspect teleporting
        self.zones: list[dict] = []
        # 2D blueprint elements for map diagram: (kind, x0, z0, x1, z1, color, label)
        self.plan_boxes: list[tuple] = []
        # Sprite props (braziers, chandeliers, ...) placed by engine/level_details.py
        self.props: list[dict] = []

    def add_light(self, x: float, y: float, z: float, rgb=(1.0, 0.72, 0.36),
                  radius: float = 16.0, intensity: float = 1.25, style: str | None = None):
        if style:
            self.lights.append({"pos": [round(x, 3), round(y, 3), round(z, 3)], "color": list(rgb),
                                "radius": radius, "intensity": intensity, "style": style})
            return
        self.lights.append({
            "pos": [round(x, 2), round(y, 2), round(z, 2)],
            "color": [round(rgb[0], 3), round(rgb[1], 3), round(rgb[2], 3)],
            "radius": round(radius, 2),
            "intensity": round(intensity, 2),
        })

    def add_zone(self, name: str, subtitle: str, kind: str,
                 bounds: tuple[float, float, float, float, float, float],
                 view_pos: tuple[float, float, float], view_yaw: float, view_pitch: float = 0.0):
        self.zones.append({
            "name": name,
            "subtitle": subtitle,
            "kind": kind,
            "bounds": [round(v, 2) for v in bounds],
            "view_pos": [round(v, 2) for v in view_pos],
            "view_yaw": round(view_yaw, 2),
            "view_pitch": round(view_pitch, 2),
        })

    def add_quad(self, tex: str, p0, p1, p2, p3, uv0, uv1, uv2, uv3,
                 normal=None, ao=(1.0, 1.0, 1.0, 1.0), double_sided: bool = False, max_seg: float = 4.6):
        """Add a CCW quad with adaptive tessellation on large walkable/lit surfaces for crisp sector lighting."""
        if normal is None:
            ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            nx = uy * vz - uz * vy
            ny = uz * vx - ux * vz
            nz = ux * vy - uy * vx
            l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
            normal = (nx / l, ny / l, nz / l)

        # Subdivide large lit surfaces (skip deep abyss cliff skirts below y=-7 and distant monoliths |x|>64)
        max_y = max(p0[1], p1[1], p2[1], p3[1])
        min_y = min(p0[1], p1[1], p2[1], p3[1])
        far = max(abs(p0[0]), abs(p1[0]), abs(p2[0]), abs(p3[0]), abs(p0[2]), abs(p1[2]), abs(p2[2]), abs(p3[2])) > 66.0
        nu = nv = 1
        if max_seg > 0 and max_y > -6.8 and min_y > -9.0 and not far:
            lu = max(math.dist(p0, p1), math.dist(p3, p2))
            lv = max(math.dist(p0, p3), math.dist(p1, p2))
            nu = min(8, max(1, int(math.ceil(lu / max_seg))))
            nv = min(8, max(1, int(math.ceil(lv / max_seg))))

        b = self.tris[tex]
        if nu == 1 and nv == 1:
            b.append((p0, normal, uv0, ao[0])); b.append((p1, normal, uv1, ao[1])); b.append((p2, normal, uv2, ao[2]))
            b.append((p0, normal, uv0, ao[0])); b.append((p2, normal, uv2, ao[2])); b.append((p3, normal, uv3, ao[3]))
            if double_sided:
                rn = (-normal[0], -normal[1], -normal[2])
                b.append((p0, rn, uv0, ao[0])); b.append((p2, rn, uv2, ao[2])); b.append((p1, rn, uv1, ao[1]))
                b.append((p0, rn, uv0, ao[0])); b.append((p3, rn, uv3, ao[3])); b.append((p2, rn, uv2, ao[2]))
            return

        def bilerp3(u, v):
            w00, w10, w11, w01 = (1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v
            return (p0[0] * w00 + p1[0] * w10 + p2[0] * w11 + p3[0] * w01,
                    p0[1] * w00 + p1[1] * w10 + p2[1] * w11 + p3[1] * w01,
                    p0[2] * w00 + p1[2] * w10 + p2[2] * w11 + p3[2] * w01)
        def bilerp2(u, v):
            w00, w10, w11, w01 = (1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v
            return (uv0[0] * w00 + uv1[0] * w10 + uv2[0] * w11 + uv3[0] * w01,
                    uv0[1] * w00 + uv1[1] * w10 + uv2[1] * w11 + uv3[1] * w01)
        def bilerp1(u, v):
            return ao[0] * (1 - u) * (1 - v) + ao[1] * u * (1 - v) + ao[2] * u * v + ao[3] * (1 - u) * v

        rn = (-normal[0], -normal[1], -normal[2]) if double_sided else None
        for iv in range(nv):
            va, vb = iv / nv, (iv + 1) / nv
            for iu in range(nu):
                ua, ub = iu / nu, (iu + 1) / nu
                q0, q1, q2, q3 = bilerp3(ua, va), bilerp3(ub, va), bilerp3(ub, vb), bilerp3(ua, vb)
                t0, t1, t2, t3 = bilerp2(ua, va), bilerp2(ub, va), bilerp2(ub, vb), bilerp2(ua, vb)
                a0, a1, a2, a3 = bilerp1(ua, va), bilerp1(ub, va), bilerp1(ub, vb), bilerp1(ua, vb)
                b.append((q0, normal, t0, a0)); b.append((q1, normal, t1, a1)); b.append((q2, normal, t2, a2))
                b.append((q0, normal, t0, a0)); b.append((q2, normal, t2, a2)); b.append((q3, normal, t3, a3))
                if double_sided:
                    b.append((q0, rn, t0, a0)); b.append((q2, rn, t2, a2)); b.append((q1, rn, t1, a1))
                    b.append((q0, rn, t0, a0)); b.append((q3, rn, t3, a3)); b.append((q2, rn, t2, a2))

    def add_tri(self, tex: str, p0, p1, p2, uv0, uv1, uv2, normal=None, ao=(1.0, 1.0, 1.0)):
        if normal is None:
            ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            nx = uy * vz - uz * vy
            ny = uz * vx - ux * vz
            nz = ux * vy - uy * vx
            l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
            normal = (nx / l, ny / l, nz / l)
        b = self.tris[tex]
        b.append((p0, normal, uv0, ao[0]))
        b.append((p1, normal, uv1, ao[1]))
        b.append((p2, normal, uv2, ao[2]))

    def add_box(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
                tex: str = "wall_stone_ashlar",
                top_tex: str | None = None, bottom_tex: str | None = None,
                north_tex: str | None = None, south_tex: str | None = None,
                east_tex: str | None = None, west_tex: str | None = None,
                uv_scale: float = 4.0, fit_faces: set[str] | None = None,
                collide: bool = True, faces: str = "UDNSEW",
                bottom_ao: float = 0.78, top_ao: float = 1.0,
                plan_color: tuple | None = None):
        """
        Add a Quake-style axis-aligned brush with world-aligned tiling UVs (or fit-to-face
        for reliefs, doors, stained glass & banners) plus vertical ambient occlusion shading.
        """
        if x1 < x0: x0, x1 = x1, x0
        if y1 < y0: y0, y1 = y1, y0
        if z1 < z0: z0, z1 = z1, z0
        if collide:
            self.colliders.append([round(x0, 3), round(y0, 3), round(z0, 3),
                                   round(x1, 3), round(y1, 3), round(z1, 3)])
        if plan_color is not None:
            self.plan_boxes.append(("box", x0, z0, x1, z1, plan_color, ""))

        fit = fit_faces or set()
        w, h, d = x1 - x0, y1 - y0, z1 - z0
        t_top = top_tex or tex
        t_bot = bottom_tex or tex
        t_n = north_tex or tex
        t_s = south_tex or tex
        t_e = east_tex or tex
        t_w = west_tex or tex

        # UP (+Y)
        if "U" in faces:
            if "U" in fit:
                u0, u1, v0, v1 = 0.0, 1.0, 0.0, 1.0
            else:
                u0, u1 = x0 / uv_scale, x1 / uv_scale
                v0, v1 = z0 / uv_scale, z1 / uv_scale
            self.add_quad(
                t_top,
                (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0),
                (u0, v1), (u1, v1), (u1, v0), (u0, v0),
                normal=(0.0, 1.0, 0.0), ao=(top_ao, top_ao, top_ao, top_ao)
            )
        # DOWN (-Y)
        if "D" in faces:
            u0, u1 = x0 / uv_scale, x1 / uv_scale
            v0, v1 = z0 / uv_scale, z1 / uv_scale
            self.add_quad(
                t_bot,
                (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
                (u0, v0), (u1, v0), (u1, v1), (u0, v1),
                normal=(0.0, -1.0, 0.0), ao=(0.75, 0.75, 0.75, 0.75)
            )
        # SOUTH (+Z face, outward normal +Z)
        if "S" in faces:
            if "S" in fit:
                u0, u1, v0, v1 = 0.0, 1.0, 1.0, 0.0
            else:
                u0, u1 = x0 / uv_scale, x1 / uv_scale
                v0, v1 = h / uv_scale, 0.0
            self.add_quad(
                t_s,
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
                (u0, v0), (u1, v0), (u1, v1), (u0, v1),
                normal=(0.0, 0.0, 1.0), ao=(bottom_ao, bottom_ao, top_ao, top_ao)
            )
        # NORTH (-Z face, outward normal -Z)
        if "N" in faces:
            if "N" in fit:
                u0, u1, v0, v1 = 0.0, 1.0, 1.0, 0.0
            else:
                u0, u1 = x1 / uv_scale, x0 / uv_scale
                v0, v1 = h / uv_scale, 0.0
            self.add_quad(
                t_n,
                (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0),
                (u0, v0), (u1, v0), (u1, v1), (u0, v1),
                normal=(0.0, 0.0, -1.0), ao=(bottom_ao, bottom_ao, top_ao, top_ao)
            )
        # EAST (+X face, outward normal +X)
        if "E" in faces:
            if "E" in fit:
                u0, u1, v0, v1 = 0.0, 1.0, 1.0, 0.0
            else:
                u0, u1 = z1 / uv_scale, z0 / uv_scale
                v0, v1 = h / uv_scale, 0.0
            self.add_quad(
                t_e,
                (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1),
                (u0, v0), (u1, v0), (u1, v1), (u0, v1),
                normal=(1.0, 0.0, 0.0), ao=(bottom_ao, bottom_ao, top_ao, top_ao)
            )
        # WEST (-X face, outward normal -X)
        if "W" in faces:
            if "W" in fit:
                u0, u1, v0, v1 = 0.0, 1.0, 1.0, 0.0
            else:
                u0, u1 = z0 / uv_scale, z1 / uv_scale
                v0, v1 = h / uv_scale, 0.0
            self.add_quad(
                t_w,
                (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0),
                (u0, v0), (u1, v0), (u1, v1), (u0, v1),
                normal=(-1.0, 0.0, 0.0), ao=(bottom_ao, bottom_ao, top_ao, top_ao)
            )

    def add_oct_pillar(self, cx: float, y0: float, cz: float, radius: float, height: float,
                       tex: str = "wall_stone_ashlar", cap_tex: str = "flat_obsidian_panel",
                       collide: bool = True, with_plinth: bool = True):
        """Q3A-style curved column (16-sided lathe: torus plinth, entasis shaft, flared moulded capital)."""
        LD.round_column(self, cx, y0, cz, radius, height, tex=tex, cap_tex=cap_tex, collide=collide)

    def add_pyramid_roof(self, cx: float, y0: float, cz: float, radius: float, height: float,
                         sides: int = 8, tex: str = "flat_diamond_slate", rot_offset: float = 0.0):
        """Gothic polygonal spire or tower roof."""
        pts = [(cx + radius * math.cos(2 * math.pi * i / sides + rot_offset),
                cz + radius * math.sin(2 * math.pi * i / sides + rot_offset)) for i in range(sides)]
        apex = (cx, y0 + height, cz)
        for i in range(sides):
            xa, za = pts[i]
            xb, zb = pts[(i + 1) % sides]
            self.add_tri(
                tex,
                (xb, y0, zb), (xa, y0, za), apex,
                (0.0, 2.0), (1.5, 2.0), (0.75, 0.0),
                ao=(0.82, 0.82, 1.05)
            )

    def add_arch_frame(self, cx: float, y0: float, cz: float, width: float, height: float,
                       thickness: float, axis: str = "z", tex: str = "wall_stone_ashlar",
                       pillar_w: float = 1.2, collide: bool = True):
        """Gothic arched portal frame with stepped keystone arch (open walkthrough center!)."""
        hw = width * 0.5
        ht = thickness * 0.5
        arch_y = y0 + height - 2.2
        if axis == "z":
            # Arch spans along X, depth along Z
            self.add_box(cx - hw, y0, cz - ht, cx - hw + pillar_w, y0 + height, cz + ht, tex=tex, collide=collide)
            self.add_box(cx + hw - pillar_w, y0, cz - ht, cx + hw, y0 + height, cz + ht, tex=tex, collide=collide)
            # Stepped gothic corbels & lintel
            self.add_box(cx - hw, y0 + height - 1.1, cz - ht, cx + hw, y0 + height + 0.3, cz + ht, tex=tex, collide=collide)
            self.add_box(cx - hw + pillar_w, arch_y, cz - ht, cx - hw + pillar_w + 0.9, y0 + height - 1.1, cz + ht, tex=tex, collide=False)
            self.add_box(cx + hw - pillar_w - 0.9, arch_y, cz - ht, cx + hw - pillar_w, y0 + height - 1.1, cz + ht, tex=tex, collide=False)
        else:
            # Arch spans along Z, depth along X
            self.add_box(cx - ht, y0, cz - hw, cx + ht, y0 + height, cz - hw + pillar_w, tex=tex, collide=collide)
            self.add_box(cx - ht, y0, cz + hw - pillar_w, cx + ht, y0 + height, cz + hw, tex=tex, collide=collide)
            self.add_box(cx - ht, y0 + height - 1.1, cz - hw, cx + ht, y0 + height + 0.3, cz + hw, tex=tex, collide=collide)
            self.add_box(cx - ht, arch_y, cz - hw + pillar_w, cx + ht, y0 + height - 1.1, cz - hw + pillar_w + 0.9, tex=tex, collide=False)
            self.add_box(cx - ht, arch_y, cz + hw - pillar_w - 0.9, cx + ht, y0 + height - 1.1, cz + hw - pillar_w, tex=tex, collide=False)
        LD.arch_ring(self, cx, y0, cz, width, height, thickness, axis, tex, pillar_w)

    def _arch_frame_curve(self, cx, y0, cz, width, height, thickness, axis, tex, pillar_w):
        LD.arch_ring(self, cx, y0, cz, width, height, thickness, axis, tex, pillar_w)

    def _arch_ring(self, *a, **k):
        LD.arch_ring(self, *a, **k)

    def add_stairs(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
                   direction: str, steps: int = 8,
                   tread_tex: str = "flat_stone_bricks", side_tex: str = "wall_stone_ashlar",
                   balustrade: bool = True):
        """
        Smooth climbable stone staircase.
        direction in ('N', 'S', 'E', 'W') indicates uphill direction (-Z, +Z, +X, -X).
        """
        dy = (y1 - y0) / steps
        for i in range(steps):
            ty = y0 + (i + 1) * dy
            by = y0 if i == 0 else y0 + i * dy - 0.35
            if direction == "N":   # climbs toward -Z (z1 -> z0)
                sz0 = z1 - (i + 1) * (z1 - z0) / steps
                sz1 = z1 - i * (z1 - z0) / steps
                self.add_box(x0, by, sz0, x1, ty, sz1, tex=side_tex, top_tex=tread_tex, uv_scale=3.0)
            elif direction == "S": # climbs toward +Z (z0 -> z1)
                sz0 = z0 + i * (z1 - z0) / steps
                sz1 = z0 + (i + 1) * (z1 - z0) / steps
                self.add_box(x0, by, sz0, x1, ty, sz1, tex=side_tex, top_tex=tread_tex, uv_scale=3.0)
            elif direction == "E": # climbs toward +X (x0 -> x1)
                sx0 = x0 + i * (x1 - x0) / steps
                sx1 = x0 + (i + 1) * (x1 - x0) / steps
                self.add_box(sx0, by, z0, sx1, ty, z1, tex=side_tex, top_tex=tread_tex, uv_scale=3.0)
            elif direction == "W": # climbs toward -X (x1 -> x0)
                sx0 = x1 - (i + 1) * (x1 - x0) / steps
                sx1 = x1 - i * (x1 - x0) / steps
                self.add_box(sx0, by, z0, sx1, ty, z1, tex=side_tex, top_tex=tread_tex, uv_scale=3.0)
        if balustrade:
            if direction in ("N", "S"):
                self.add_box(x0 - 0.45, y0, z0, x0, max(y0, y1) + 0.9, z1, tex=side_tex, top_tex=tread_tex, uv_scale=3.5)
                self.add_box(x1, y0, z0, x1 + 0.45, max(y0, y1) + 0.9, z1, tex=side_tex, top_tex=tread_tex, uv_scale=3.5)
            else:
                self.add_box(x0, y0, z0 - 0.45, x1, max(y0, y1) + 0.9, z0, tex=side_tex, top_tex=tread_tex, uv_scale=3.5)
                self.add_box(x0, y0, z1, x1, max(y0, y1) + 0.9, z1 + 0.45, tex=side_tex, top_tex=tread_tex, uv_scale=3.5)

    def add_brazier_lamp(self, x: float, y: float, z: float, rgb=(1.0, 0.65, 0.25),
                         radius: float = 16.0, intensity: float = 1.35):
        """Architectural stone-and-iron glowing torch plinth / brazier pillar."""
        self.add_box(x - 0.45, y, z - 0.45, x + 0.45, y + 1.35, z + 0.45,
                     tex="wall_iron_rivets", top_tex="flat_obsidian_panel", uv_scale=2.0, collide=True)
        # Glowing ember crystal/brazier bowl atop plinth
        em_tex = "flat_lava_magma" if rgb[0] >= rgb[2] else "flat_cobalt_water"
        self.add_box(x - 0.30, y + 1.35, z - 0.30, x + 0.30, y + 1.72, z + 0.30,
                     tex=em_tex, top_tex=em_tex, uv_scale=1.2, collide=False, bottom_ao=1.4, top_ao=1.6)
        self.add_light(x, y + 2.3, z, rgb=rgb, radius=radius, intensity=intensity)

    def add_viaduct(self, x0: float, z0: float, x1: float, z1: float, y: float = 0.0,
                    width: float = 6.0, deck_tex: str = "flat_stone_bricks",
                    side_tex: str = "wall_stone_ashlar", parapet: bool = True,
                    piers: bool = True, open_gaps: bool = True, lamp_rgb=(1.0, 0.68, 0.30)):
        """
        Quake III Arena / Hexen Arched Stone Viaduct spanning the bottomless chasm!
        Supports arbitrary horizontal orientation (orthogonal or diagonal).
        """
        dx, dz = x1 - x0, z1 - z0
        length = math.hypot(dx, dz)
        if length < 0.5:
            return
        # Orthogonal fast-path for clean AABB collision & crisp architecture
        if abs(dx) < 0.05 or abs(dz) < 0.05:
            hw = width * 0.5
            if abs(dx) < 0.05:
                # Runs along Z
                za, zb = min(z0, z1), max(z0, z1)
                self.add_box(x0 - hw, y - 1.4, za, x0 + hw, y, zb,
                             tex=side_tex, top_tex=deck_tex, uv_scale=3.5,
                             plan_color=(110, 114, 128))
                # Deep viaduct piers plunging into the bottomless chasm + true curved stone underside arches!
                if piers:
                    n_piers = max(2, int(length // 12))
                    for i in range(1, n_piers):
                        pz = za + i * (zb - za) / n_piers
                        self.add_box(x0 - hw * 0.88, y - 34.0, pz - 1.35,
                                     x0 + hw * 0.88, y - 1.4, pz + 1.35,
                                     tex=side_tex, uv_scale=4.5, collide=False)
                    LD.viaduct_arches(self, "z", x0, za, zb, y, hw, n_piers, tex=side_tex)
                # Crenelated stone parapets with intentional dramatic chasm overlook gaps
                if parapet:
                    seg_n = max(2, int(length // 6.0))
                    seg_len = (zb - za) / seg_n
                    for i in range(seg_n):
                        sz0 = za + i * seg_len
                        sz1 = sz0 + seg_len
                        # Leave dramatic middle balcony break on long bridges if open_gaps
                        is_gap = open_gaps and (seg_n >= 4) and (i == seg_n // 2)
                        if not is_gap:
                            self.add_box(x0 - hw, y, sz0 + 0.4, x0 - hw + 0.55, y + 1.05, sz1 - 0.4,
                                         tex=side_tex, top_tex=deck_tex, uv_scale=3.0)
                            self.add_box(x0 + hw - 0.55, y, sz0 + 0.4, x0 + hw, y + 1.05, sz1 - 0.4,
                                         tex=side_tex, top_tex=deck_tex, uv_scale=3.0)
                        # Pier bollard posts + occasional torches
                        if i > 0:
                            self.add_box(x0 - hw - 0.15, y, sz0 - 0.45, x0 - hw + 0.65, y + 1.55, sz0 + 0.45,
                                         tex=side_tex, top_tex="flat_obsidian_panel", uv_scale=2.5)
                            self.add_box(x0 + hw - 0.65, y, sz0 - 0.45, x0 + hw + 0.15, y + 1.55, sz0 + 0.45,
                                         tex=side_tex, top_tex="flat_obsidian_panel", uv_scale=2.5)
                            if i % 2 == 1:
                                self.add_light(x0, y + 2.4, sz0, rgb=lamp_rgb, radius=14.0, intensity=0.95)
            else:
                # Runs along X
                xa, xb = min(x0, x1), max(x0, x1)
                self.add_box(xa, y - 1.4, z0 - hw, xb, y, z0 + hw,
                             tex=side_tex, top_tex=deck_tex, uv_scale=3.5,
                             plan_color=(110, 114, 128))
                if piers:
                    n_piers = max(2, int(length // 12))
                    for i in range(1, n_piers):
                        px = xa + i * (xb - xa) / n_piers
                        self.add_box(px - 1.35, y - 34.0, z0 - hw * 0.88,
                                     px + 1.35, y - 1.4, z0 + hw * 0.88,
                                     tex=side_tex, uv_scale=4.5, collide=False)
                    LD.viaduct_arches(self, "x", z0, xa, xb, y, hw, n_piers, tex=side_tex)
                if parapet:
                    seg_n = max(2, int(length // 6.0))
                    seg_len = (xb - xa) / seg_n
                    for i in range(seg_n):
                        sx0 = xa + i * seg_len
                        sx1 = sx0 + seg_len
                        is_gap = open_gaps and (seg_n >= 4) and (i == seg_n // 2)
                        if not is_gap:
                            self.add_box(sx0 + 0.4, y, z0 - hw, sx1 - 0.4, y + 1.05, z0 - hw + 0.55,
                                         tex=side_tex, top_tex=deck_tex, uv_scale=3.0)
                            self.add_box(sx0 + 0.4, y, z0 + hw - 0.55, sx1 - 0.4, y + 1.05, z0 + hw,
                                         tex=side_tex, top_tex=deck_tex, uv_scale=3.0)
                        if i > 0:
                            self.add_box(sx0 - 0.45, y, z0 - hw - 0.15, sx0 + 0.45, y + 1.55, z0 - hw + 0.65,
                                         tex=side_tex, top_tex="flat_obsidian_panel", uv_scale=2.5)
                            self.add_box(sx0 - 0.45, y, z0 + hw - 0.65, sx0 + 0.45, y + 1.55, z0 + hw + 0.15,
                                         tex=side_tex, top_tex="flat_obsidian_panel", uv_scale=2.5)
                            if i % 2 == 1:
                                self.add_light(sx0, y + 2.4, z0, rgb=lamp_rgb, radius=14.0, intensity=0.95)
        else:
            # Stepped/segmented diagonal viaduct using overlapping AABB deck segments
            steps = max(4, int(length // 2.8))
            hw = width * 0.52
            for i in range(steps + 1):
                t = i / steps
                px = x0 + dx * t
                pz = z0 + dz * t
                self.add_box(px - hw, y - 1.3, pz - hw, px + hw, y, pz + hw,
                             tex=side_tex, top_tex=deck_tex, uv_scale=3.5,
                             plan_color=(102, 108, 122))
                if piers and i in (steps // 3, (2 * steps) // 3):
                    self.add_box(px - 1.5, y - 34.0, pz - 1.5, px + 1.5, y - 1.3, pz + 1.5,
                                 tex=side_tex, uv_scale=4.5, collide=False)
                    self.add_light(px, y + 2.5, pz, rgb=lamp_rgb, radius=15.0, intensity=1.0)

    def build_citadel(self):
        """Construct the entire Forsaken Kingdom Level 01 architectural complex."""
        # ======================================================================
        # 0. CENTRAL CITADEL INNER YARD & GATEHOUSE PLAZA (Spawn: 0, 0, +8)
        # ======================================================================
        # Main octagonal-feel flagged courtyard island (x: -16..+16, z: -16..+16, y=0)
        self.add_box(-16, -34, -16, 16, -2.0, 16, tex="wall_stone_ashlar", uv_scale=5.0, collide=False)
        self.add_box(-16, -2.0, -16, 16, 0.0, 16, tex="wall_stone_ashlar", top_tex="flat_diamond_slate",
                     uv_scale=4.0, plan_color=(82, 88, 102))
        # Central decorative bronze-inlaid compass plinth (stepped dais, walk-over!)
        self.add_box(-5.5, 0.0, -5.5, 5.5, 0.25, 5.5, tex="wall_stone_ashlar", top_tex="flat_stone_bronze_inlay", uv_scale=2.75)
        self.add_box(-2.8, 0.25, -2.8, 2.8, 0.45, 2.8, tex="wall_stone_ashlar", top_tex="flat_trident_tile", uv_scale=2.8, fit_faces={"U"})

        # Four monumental arcaded corner gatehouse pavilions framing the Inner Yard
        for sx in (-1, 1):
            for sz in (-1, 1):
                px, pz = sx * 13.8, sz * 13.8
                self.add_box(px - 2.3, 0.0, pz - 2.3, px + 2.3, 7.8, pz + 2.3,
                             tex="wall_stone_ashlar", top_tex="flat_stone_bricks", uv_scale=4.0,
                             plan_color=(122, 126, 138))
                # Ornate crimson/cobalt banner facing inward toward plaza
                btex = "wall_banner_crimson" if (sx * sz < 0) else "wall_banner_cobalt"
                if sz < 0:
                    self.add_box(px - 1.6, 1.4, pz + 2.3, px + 1.6, 6.4, pz + 2.42,
                                 tex=btex, fit_faces={"S"}, faces="S", collide=False)
                else:
                    self.add_box(px - 1.6, 1.4, pz - 2.42, px + 1.6, 6.4, pz - 2.3,
                                 tex=btex, fit_faces={"N"}, faces="N", collide=False)
                # Decorative peaked lantern cap
                self.add_pyramid_roof(px, 7.8, pz, 3.3, 3.6, sides=4, tex="flat_diamond_slate", rot_offset=math.pi / 4)
                self.add_brazier_lamp(sx * 8.2, 0.0, sz * 8.2, rgb=(1.0, 0.68, 0.30), radius=18.0, intensity=1.25)

        # Grand Gothic Portal Arches at N, E, W, S exits of the Inner Yard
        self.add_arch_frame(0, 0.0, -15.2, 10.0, 7.2, 1.6, axis="z", tex="wall_stone_ashlar")
        self.add_arch_frame(15.2, 0.0, 0, 9.0, 6.8, 1.6, axis="x", tex="wall_stone_ashlar")
        self.add_arch_frame(-15.2, 0.0, 0, 9.0, 6.8, 1.6, axis="x", tex="wall_stone_ashlar")
        # South courtyard parapet with central stairwell descent into the Vaulted Dungeon!
        self.add_box(-9.2, 0.0, 15.2, -3.4, 1.2, 16.0, tex="wall_stone_ashlar", top_tex="flat_stone_bricks")
        self.add_box(3.4, 0.0, 15.2, 9.2, 1.2, 16.0, tex="wall_stone_ashlar", top_tex="flat_stone_bricks")
        self.add_arch_frame(0, 0.0, 15.2, 7.2, 5.8, 1.6, axis="z", tex="wall_cobble_dark")

        self.add_zone(
            "Citadel Inner Yard", "Central Flagstone Courtyard & Chasm Gatehouse", "courtyard",
            (-16, -2, -16, 16, 12, 16),
            view_pos=(0.0, 1.75, 9.5), view_yaw=0.0, view_pitch=0.06
        )

        # ======================================================================
        # TEMPLE 1: GRAND CATHEDRAL OF THE CRIMSON STAR (Grand Hall, N)
        # x: -18..+18, z: -66..-28, floor y = 1.6, ceiling y = 14.5
        # ======================================================================
        cy = 1.6
        # Deep foundational chasm cliff pier underneath the Cathedral
        self.add_box(-19, -34, -67, 19, 0.0, -27, tex="wall_stone_ashlar", uv_scale=5.5, collide=False)
        # Main floor deck + grand processional approach steps (z = -28..-24, climbing 0 -> 1.6)
        self.add_box(-18, 0.0, -66, 18, cy, -28, tex="wall_stone_ashlar", top_tex="flat_stone_bricks",
                     uv_scale=4.0, plan_color=(148, 52, 58))
        # Crimson Chaos-Star Carpet down the central nave!
        self.add_box(-3.6, cy, -60.5, 3.6, cy + 0.04, -29.0, tex="flat_chaos_star",
                     top_tex="flat_chaos_star", uv_scale=3.6, faces="U", collide=False)
        self.add_box(-5.2, cy, -60.5, -3.6, cy + 0.03, -29.0, tex="flat_crimson_carpet",
                     top_tex="flat_crimson_carpet", uv_scale=3.0, faces="U", collide=False)
        self.add_box(3.6, cy, -60.5, 5.2, cy + 0.03, -29.0, tex="flat_crimson_carpet",
                     top_tex="flat_crimson_carpet", uv_scale=3.0, faces="U", collide=False)
        # Entry stairs from Grand North Viaduct (z=-24..-28)
        self.add_stairs(-4.5, 0.0, -28.0, 4.5, cy, -24.0, direction="N", steps=5,
                        tread_tex="flat_stone_bricks", side_tex="wall_stone_ashlar")

        # Cathedral Exterior Walls (South Facade with monumental arched portal, East/West with side exits, North Stained Glass Apse!)
        # Rise cleanly to cy + 16.8 to support the soaring ribbed vaulted ceiling & outer weather roof seamlessly!
        # South Facade (left & right of 8m wide portal)
        self.add_box(-18, cy, -29.5, -4.5, cy + 16.8, -28.0, tex="wall_stone_ashlar", uv_scale=4.5)
        self.add_box(4.5, cy, -29.5, 18, cy + 16.8, -28.0, tex="wall_stone_ashlar", uv_scale=4.5)
        self.add_box(-4.5, cy + 6.5, -29.5, 4.5, cy + 16.8, -28.0, tex="wall_stone_ashlar", uv_scale=4.5)
        # Twin towering cathedral facade stained glass rosettes above entry
        self.add_box(-14.5, cy + 4.5, -28.05, -7.5, cy + 11.2, -27.92, tex="wall_stained_glass_arch",
                     fit_faces={"S", "N"}, faces="SN", collide=False)
        self.add_box(7.5, cy + 4.5, -28.05, 14.5, cy + 11.2, -27.92, tex="wall_stained_glass_arch",
                     fit_faces={"S", "N"}, faces="SN", collide=False)
        # East & West Cathedral Nave Walls (with 6m wide transept archways to NW & NE Tower Viaducts at z=-38!)
        for sx in (-1, 1):
            wx0 = -18.0 if sx < 0 else 16.5
            wx1 = -16.5 if sx < 0 else 18.0
            self.add_box(wx0, cy, -34.0, wx1, cy + 16.8, -28.0, tex="wall_stone_ashlar", uv_scale=4.5)
            self.add_box(wx0, cy, -66.0, wx1, cy + 16.8, -40.5, tex="wall_stone_ashlar", uv_scale=4.5)
            # Mid lintel separating Ground Transept (y=1.6..7.2) from Upper Sky-Bridge Gallery Portal (y=8.0..12.8)!
            self.add_box(wx0, 7.2, -40.5, wx1, 8.0, -34.0, tex="wall_iron_rivets", top_tex="flat_iron_grate", uv_scale=3.5)
            self.add_box(wx0, 12.8, -40.5, wx1, cy + 16.8, -34.0, tex="wall_stone_ashlar", uv_scale=4.0)
            # Exterior Gothic buttress piers & stained glass windows on Cathedral flanks
            ex_face = "W" if sx < 0 else "E"
            ex_x = -18.05 if sx < 0 else 18.05
            for bz in (-45.0, -53.0, -61.0):
                self.add_box(ex_x - 0.85, cy, bz - 0.85, ex_x + 0.85, cy + 16.2, bz + 0.85,
                             tex="wall_stone_ashlar", uv_scale=4.0, collide=False)
                self.add_box(ex_x - 0.08, cy + 4.2, bz - 3.6, ex_x + 0.08, cy + 10.6, bz - 1.1,
                             tex="wall_stained_glass_arch", fit_faces={ex_face}, faces=ex_face, collide=False,
                             bottom_ao=1.4, top_ao=1.5)

            # Hooded Guardian Statue alcoves & banners lining the interior nave walls!
            in_face = "E" if sx < 0 else "W"
            px_in = -16.45 if sx < 0 else 16.45
            for gz in (-46.0, -54.0, -61.0):
                self.add_box(px_in - 0.12, cy + 0.6, gz - 2.2, px_in + 0.12, cy + 6.2, gz + 2.2,
                             tex="wall_guardian_statue", fit_faces={in_face}, faces=in_face, collide=False)
                # Tall cathedral stained-glass clerestory windows above!
                self.add_box(px_in - 0.12, cy + 6.8, gz - 2.0, px_in + 0.12, cy + 11.8, gz + 2.0,
                             tex="wall_stained_glass_arch", fit_faces={in_face}, faces=in_face, collide=False,
                             bottom_ao=1.45, top_ao=1.55)

        # Upper Cathedral Sky-Gallery Choir Walkway (y=8.0, z=-39.5..-34.5) spanning West<->East overhead!
        self.add_box(-17.8, 7.4, -39.2, 17.8, 8.0, -34.8, tex="wall_iron_rivets", top_tex="flat_iron_grate", uv_scale=3.2)
        # Low iron-stone parapet rails overlooking the Grand Cathedral Nave below
        self.add_box(-16.5, 8.0, -39.2, 16.5, 8.95, -38.85, tex="wall_iron_rivets", uv_scale=2.5)
        self.add_box(-16.5, 8.0, -35.15, 16.5, 8.95, -34.8, tex="wall_iron_rivets", uv_scale=2.5)

        # North Apse Wall — Colossal Triptych of Stained Glass Windows!
        self.add_box(-18, cy, -66.0, 18, cy + 16.8, -64.5, tex="wall_stone_ashlar", uv_scale=4.5)
        self.add_box(-4.2, cy + 2.8, -64.45, 4.2, cy + 11.8, -64.32, tex="wall_stained_glass_eye",
                     fit_faces={"S"}, faces="S", collide=False, bottom_ao=1.6, top_ao=1.75)
        self.add_box(-13.2, cy + 2.8, -64.45, -6.2, cy + 10.6, -64.32, tex="wall_stained_glass_arch",
                     fit_faces={"S"}, faces="S", collide=False, bottom_ao=1.55, top_ao=1.65)
        self.add_box(6.2, cy + 2.8, -64.45, 13.2, cy + 10.6, -64.32, tex="wall_stained_glass_arch",
                     fit_faces={"S"}, faces="S", collide=False, bottom_ao=1.55, top_ao=1.65)
        self.add_light(0.0, cy + 7.5, -60.0, rgb=(1.0, 0.78, 0.42), radius=24.0, intensity=1.65)

        # Raised Sanctuary Altar Dais (z = -63..-57)
        self.add_box(-9.0, cy, -63.5, 9.0, cy + 0.6, -57.5, tex="wall_sandstone_carved", top_tex="flat_sandstone_diamond", uv_scale=3.0)
        self.add_box(-4.5, cy + 0.6, -62.5, 4.5, cy + 1.1, -59.0, tex="wall_stone_ashlar", top_tex="flat_chaos_star", uv_scale=3.0)
        # Sculpted Altar Table
        self.add_box(-2.2, cy + 1.1, -61.8, 2.2, cy + 2.4, -60.2, tex="wall_obsidian_skull",
                     top_tex="flat_stone_bronze_inlay", fit_faces={"S", "N"}, uv_scale=2.0)

        # Colonnaded Nave Pillars + Vaulted Transverse Ceiling Ribs + Banners!
        for nz in (-33.0, -41.0, -49.0, -56.5):
            for sx in (-1, 1):
                self.add_oct_pillar(sx * 7.8, cy, nz, 1.15, 12.6, tex="wall_stone_ashlar", cap_tex="flat_obsidian_panel")
                btex = "wall_banner_crimson" if int(abs(nz)) % 2 == 1 else "wall_banner_cobalt"
                # Hanging banners inward on pillars
                bx = sx * 6.55
                face = "E" if sx < 0 else "W"
                self.add_box(bx - 0.1, cy + 3.8, nz - 1.15, bx + 0.1, cy + 8.4, nz + 1.15,
                             tex=btex, fit_faces={face}, faces=face, collide=False)
            self.add_light(0.0, cy + 9.5, nz, rgb=(1.0, 0.72, 0.36), radius=21.0, intensity=1.25)

        # Soaring Gothic Pointed Ribbed Vaulted Nave Ceiling (replaces flat ceiling!) + Outer Weather Cap & Twin Belfry Spires
        LD.cathedral_vault(self, cy)
        self.add_box(-18.2, cy + 16.8, -66.2, 18.2, cy + 17.8, -27.8,
                     tex="wall_stone_ashlar", top_tex="flat_diamond_slate", bottom_tex="flat_obsidian_panel", uv_scale=4.0)
        for sx in (-1, 1):
            self.add_box(sx * 14.0 - 2.6, cy + 17.8, -33.0, sx * 14.0 + 2.6, cy + 23.5, -28.0,
                         tex="wall_stone_ashlar", uv_scale=4.0, collide=False)
            self.add_pyramid_roof(sx * 14.0, cy + 23.5, -30.5, 3.8, 9.0, sides=4, tex="flat_diamond_slate", rot_offset=math.pi / 4)

        self.add_zone(
            "Grand Cathedral of the Crimson Star", "Temple I - Colonnaded Grand Hall & Stained Glass Apse", "temple",
            (-18, 0, -66, 18, 16, -28),
            view_pos=(0.0, cy + 1.75, -31.5), view_yaw=0.0, view_pitch=0.10
        )

        # ======================================================================
        # TOWER 1: BASTION OF THE IRON TRIDENT (NW: x=-46, z=-36, y=0..8..16)
        # ======================================================================
        t1x, t1z = -46.0, -36.0
        self.add_box(t1x - 10, -34, t1z - 10, t1x + 10, 0.0, t1z + 10,
                     tex="wall_iron_rivets", top_tex="flat_obsidian_panel", uv_scale=4.0,
                     plan_color=(72, 82, 118))
        # Heavy square riveted fortress walls (openings on E to NW Viaduct, S to West Viaduct)
        # North & West solid walls with glowing Iron Trident crests
        self.add_box(t1x - 10, 0.0, t1z - 10, t1x + 10, 8.2, t1z - 8.4, tex="wall_iron_rivets", uv_scale=4.0)
        self.add_box(t1x - 10, 0.0, t1z - 10, t1x - 8.4, 8.2, t1z + 10, tex="wall_iron_rivets", uv_scale=4.0)
        self.add_box(t1x - 3.0, 1.5, t1z - 8.35, t1x + 3.0, 7.2, t1z - 8.22, tex="wall_iron_trident",
                     fit_faces={"S"}, faces="S", collide=False)
        self.add_box(t1x - 8.35, 1.5, t1z - 3.0, t1x - 8.22, 7.2, t1z + 3.0, tex="wall_iron_trident",
                     fit_faces={"E"}, faces="E", collide=False)
        # East wall (portal z=-39..-33) & South wall (portal x=-49..-43)
        self.add_box(t1x + 8.4, 0.0, t1z - 10, t1x + 10, 8.2, t1z - 3.2, tex="wall_iron_rivets", uv_scale=4.0)
        self.add_box(t1x + 8.4, 0.0, t1z + 3.2, t1x + 10, 8.2, t1z + 10, tex="wall_iron_rivets", uv_scale=4.0)
        self.add_box(t1x + 8.4, 5.4, t1z - 3.2, t1x + 10, 8.2, t1z + 3.2, tex="wall_iron_trident", fit_faces={"E", "W"}, uv_scale=4.0)
        self.add_box(t1x - 10, 0.0, t1z + 8.4, t1x - 3.2, 8.2, t1z + 10, tex="wall_iron_rivets", uv_scale=4.0)
        self.add_box(t1x + 3.2, 0.0, t1z + 8.4, t1x + 10, 8.2, t1z + 10, tex="wall_iron_rivets", uv_scale=4.0)
        self.add_box(t1x - 3.2, 5.4, t1z + 8.4, t1x + 3.2, 8.2, t1z + 10, tex="wall_iron_trident", fit_faces={"S", "N"}, uv_scale=4.0)

        # Interior switchback stairs climbing to Upper Iron Parapet Deck (y = 8.0)!
        # Flight 1 along West wall (z=+6 -> z=-5, y=0 -> 4.0) + mid landing + Flight 2 along North wall (x=-5 -> x=+5, y=4.0 -> 8.0)
        self.add_stairs(t1x - 8.2, 0.0, t1z - 4.5, t1x - 5.2, 4.0, t1z + 5.5, direction="N", steps=10,
                        tread_tex="flat_iron_grate", side_tex="wall_iron_rivets", balustrade=False)
        self.add_box(t1x - 8.2, 3.4, t1z - 8.2, t1x - 4.8, 4.0, t1z - 4.5, tex="wall_iron_rivets", top_tex="flat_iron_grate")
        self.add_stairs(t1x - 4.8, 4.0, t1z - 8.2, t1x + 5.2, 8.0, t1z - 5.2, direction="E", steps=10,
                        tread_tex="flat_iron_grate", side_tex="wall_iron_rivets", balustrade=False)

        # Upper Tower Deck at y=8.0 (with open stairwell cutout along north-west)
        self.add_box(t1x - 10, 7.5, t1z - 5.2, t1x + 10, 8.0, t1z + 10, tex="wall_iron_rivets", top_tex="flat_diamond_slate", uv_scale=3.5)
        self.add_box(t1x + 5.2, 7.5, t1z - 10, t1x + 10, 8.0, t1z - 5.2, tex="wall_iron_rivets", top_tex="flat_diamond_slate", uv_scale=3.5)
        # Crenelated Iron Fortress Battlements & Corner Turrets (y = 8.0..15.5)
        for sx in (-1, 1):
            for sz in (-1, 1):
                self.add_box(t1x + sx * 9.5 - 1.8, 0.0, t1z + sz * 9.5 - 1.8,
                             t1x + sx * 9.5 + 1.8, 13.5, t1z + sz * 9.5 + 1.8,
                             tex="wall_iron_rivets", top_tex="flat_obsidian_panel", uv_scale=4.0)
                self.add_pyramid_roof(t1x + sx * 9.5, 13.5, t1z + sz * 9.5, 2.5, 4.2, sides=4,
                                      tex="wall_iron_rivets", rot_offset=math.pi / 4)
        # Battlement merlons on parapet edges (leaving East opening for Sky-Bridge!)
        for mx in (-6.0, -1.5, 3.0):
            self.add_box(t1x + mx, 8.0, t1z - 10.0, t1x + mx + 2.2, 9.6, t1z - 9.0, tex="wall_iron_rivets")
            self.add_box(t1x + mx, 8.0, t1z + 9.0, t1x + mx + 2.2, 9.6, t1z + 10.0, tex="wall_iron_rivets")
        for mz in (-6.0, -1.5, 3.0):
            self.add_box(t1x - 10.0, 8.0, t1z + mz, t1x - 9.0, 9.6, t1z + mz + 2.2, tex="wall_iron_rivets")
        self.add_brazier_lamp(t1x, 8.0, t1z + 2.0, rgb=(0.25, 0.55, 1.0), radius=18.0, intensity=1.45)
        self.add_light(t1x, 4.5, t1z, rgb=(0.45, 0.68, 1.0), radius=16.0, intensity=1.1)

        self.add_zone(
            "Bastion of the Iron Trident", "Tower I - Riveted Fortress Keep & Sky-Bridge Parapet", "tower",
            (t1x - 10, 0, t1z - 10, t1x + 10, 18, t1z + 10),
            view_pos=(t1x + 2.0, 9.75, t1z + 5.0), view_yaw=0.55, view_pitch=-0.05
        )

        # ======================================================================
        # TOWER 2: SPIRE OF THE WEEPING GARGOYLE (NE: x=+46, z=-36, y=0..8.5..26)
        # ======================================================================
        t2x, t2z = 46.0, -36.0
        self.add_box(t2x - 9.5, -34, t2z - 9.5, t2x + 9.5, 0.0, t2z + 9.5,
                     tex="wall_stone_ashlar", top_tex="flat_stone_bricks", uv_scale=4.5,
                     plan_color=(156, 152, 146))
        # Tall Gothic limestone spire body with gargoyle-skull reliefs & stained glass slits
        # North & East outer walls solid; West (to NE Viaduct) & South (to East Viaduct) portals!
        self.add_box(t2x - 9.5, 0.0, t2z - 9.5, t2x + 9.5, 9.0, t2z - 8.0, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_box(t2x + 8.0, 0.0, t2z - 9.5, t2x + 9.5, 9.0, t2z + 9.5, tex="wall_stone_ashlar", uv_scale=4.0)
        # Monumental Pale Limestone Skull & Serpents Reliefs mounted inside & outside!
        self.add_box(t2x - 3.6, 1.6, t2z - 7.95, t2x + 3.6, 7.6, t2z - 7.82, tex="wall_gargoyle_relief",
                     fit_faces={"S"}, faces="S", collide=False)
        self.add_box(t2x + 7.82, 1.6, t2z - 3.6, t2x + 7.95, 7.6, t2z + 3.6, tex="wall_gargoyle_relief",
                     fit_faces={"W"}, faces="W", collide=False)
        # West & South walls with arched entryways
        self.add_box(t2x - 9.5, 0.0, t2z - 9.5, t2x - 8.0, 9.0, t2z - 3.2, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_box(t2x - 9.5, 0.0, t2z + 3.2, t2x - 8.0, 9.0, t2z + 9.5, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_box(t2x - 9.5, 5.4, t2z - 3.2, t2x - 8.0, 9.0, t2z + 3.2, tex="wall_gargoyle_relief", fit_faces={"W", "E"}, uv_scale=4.0)
        self.add_box(t2x - 9.5, 0.0, t2z + 8.0, t2x - 3.2, 9.0, t2z + 9.5, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_box(t2x + 3.2, 0.0, t2z + 8.0, t2x + 9.5, 9.0, t2z + 9.5, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_box(t2x - 3.2, 5.4, t2z + 8.0, t2x + 3.2, 9.0, t2z + 9.5, tex="wall_gargoyle_relief", fit_faces={"S", "N"}, uv_scale=4.0)

        # Interior switchback stairs up to y = 8.0 Gargoyle Gallery
        self.add_stairs(t2x + 4.8, 0.0, t2z - 4.5, t2x + 7.8, 4.0, t2z + 5.5, direction="N", steps=10,
                        tread_tex="flat_stone_bricks", side_tex="wall_stone_ashlar", balustrade=False)
        self.add_box(t2x + 4.5, 3.4, t2z - 7.8, t2x + 7.8, 4.0, t2z - 4.5, tex="wall_stone_ashlar", top_tex="flat_stone_bricks")
        self.add_stairs(t2x - 5.2, 4.0, t2z - 7.8, t2x + 4.5, 8.0, t2z - 4.8, direction="W", steps=10,
                        tread_tex="flat_stone_bricks", side_tex="wall_stone_ashlar", balustrade=False)

        # Upper Gargoyle Gallery Deck at y = 8.0 + Open Gothic Crown Pillars + Soaring Spire (y = 26m!)
        self.add_box(t2x - 9.5, 7.5, t2z - 4.8, t2x + 9.5, 8.0, t2z + 9.5, tex="wall_stone_ashlar", top_tex="flat_stone_bronze_inlay", uv_scale=3.5)
        self.add_box(t2x - 9.5, 7.5, t2z - 9.5, t2x - 5.2, 8.0, t2z - 4.8, tex="wall_stone_ashlar", top_tex="flat_stone_bronze_inlay", uv_scale=3.5)
        # 8 Octagonal Spire Columns around the upper open gallery supporting a soaring Gothic needle roof
        for i in range(8):
            ang = 2 * math.pi * i / 8 + math.pi / 8
            px = t2x + 7.8 * math.cos(ang)
            pz = t2z + 7.8 * math.sin(ang)
            self.add_oct_pillar(px, 8.0, pz, 0.9, 7.0, tex="wall_stone_ashlar", cap_tex="flat_stone_bricks")
        self.add_box(t2x - 8.5, 14.8, t2z - 8.5, t2x + 8.5, 16.0, t2z + 8.5,
                     tex="wall_gargoyle_relief", top_tex="flat_diamond_slate", bottom_tex="flat_obsidian_panel", uv_scale=4.5, collide=False)
        self.add_pyramid_roof(t2x, 16.0, t2z, 9.6, 11.5, sides=8, tex="flat_diamond_slate", rot_offset=math.pi / 8)
        self.add_brazier_lamp(t2x, 8.0, t2z + 1.5, rgb=(1.0, 0.36, 0.24), radius=18.0, intensity=1.45)
        self.add_light(t2x, 4.8, t2z, rgb=(1.0, 0.65, 0.42), radius=16.0, intensity=1.1)

        self.add_zone(
            "Spire of the Weeping Gargoyle", "Tower II - Octagonal Gothic Spire & Skull Relief Gallery", "tower",
            (t2x - 10, 0, t2z - 10, t2x + 10, 27, t2z + 10),
            view_pos=(t2x - 2.5, 9.75, t2z + 4.5), view_yaw=-0.65, view_pitch=-0.04
        )

        # ======================================================================
        # HIGH SKY-BRIDGE NETWORK (Quake III Arena Multi-Tier Verticality at y=8.0!)
        # Connects Tower 1 Upper Deck <-> Cathedral Upper Terrace <-> Tower 2 Upper Deck!
        # ======================================================================
        self.add_viaduct(t1x + 10.0, -37.0, -17.8, -37.0, y=8.0, width=3.8,
                         deck_tex="flat_iron_grate", side_tex="wall_iron_rivets",
                         parapet=False, piers=False, lamp_rgb=(0.35, 0.62, 1.0))
        self.add_viaduct(17.8, -37.0, t2x - 9.5, -37.0, y=8.0, width=3.8,
                         deck_tex="flat_iron_grate", side_tex="wall_iron_rivets",
                         parapet=False, piers=False, lamp_rgb=(1.0, 0.55, 0.25))
        # Cathedral upper balcony ledges connecting the sky-bridges along exterior
        self.add_box(-19.5, 7.2, -39.0, -17.8, 8.0, -33.0, tex="wall_iron_rivets", top_tex="flat_iron_grate")
        self.add_box(17.8, 7.2, -39.0, 19.5, 8.0, -33.0, tex="wall_iron_rivets", top_tex="flat_iron_grate")

        # ======================================================================
        # TOWER 3: WATCHTOWER OF MOSS & TIMBER (SW: x=-46, z=+36, y=0..7.5..18)
        # ======================================================================
        t3x, t3z = -46.0, 36.0
        self.add_box(t3x - 9.0, -34, t3z - 9.0, t3x + 9.0, 0.0, t3z + 9.0,
                     tex="wall_mossy_stone", top_tex="flat_moss_stone", uv_scale=4.0,
                     plan_color=(68, 118, 62))
        # Lower story: Mossy stone bastion (N portal to West Viaduct, E portal to Temple 4 Bridge)
        self.add_box(t3x - 9.0, 0.0, t3z + 7.6, t3x + 9.0, 7.5, t3z + 9.0, tex="wall_mossy_stone", uv_scale=4.0)
        self.add_box(t3x - 9.0, 0.0, t3z - 9.0, t3x - 7.6, 7.5, t3z + 9.0, tex="wall_mossy_stone", uv_scale=4.0)
        # North & East walls with portals + half-timbered upper overhang!
        self.add_box(t3x - 9.0, 0.0, t3z - 9.0, t3x - 3.0, 7.5, t3z - 7.6, tex="wall_mossy_stone", uv_scale=4.0)
        self.add_box(t3x + 3.0, 0.0, t3z - 9.0, t3x + 9.0, 7.5, t3z - 7.6, tex="wall_mossy_stone", uv_scale=4.0)
        self.add_box(t3x - 3.0, 5.2, t3z - 9.0, t3x + 3.0, 7.5, t3z - 7.6, tex="wall_timber_plaster", uv_scale=3.8)
        self.add_box(t3x + 7.6, 0.0, t3z - 9.0, t3x + 9.0, 7.5, t3z - 3.0, tex="wall_mossy_stone", uv_scale=4.0)
        self.add_box(t3x + 7.6, 0.0, t3z + 3.0, t3x + 9.0, 7.5, t3z + 9.0, tex="wall_mossy_stone", uv_scale=4.0)
        self.add_box(t3x + 7.6, 5.2, t3z - 3.0, t3x + 9.0, 7.5, t3z + 3.0, tex="wall_timber_plaster", uv_scale=3.8)
        # Massive oak door decorative relief on inner south wall
        self.add_box(t3x - 2.6, 0.0, t3z + 7.45, t3x + 2.6, 5.4, t3z + 7.58, tex="wall_wood_door",
                     fit_faces={"N"}, faces="N", collide=False)

        # Interior wooden stairs climbing to Upper Timber Lantern Deck (y = 7.2)
        self.add_stairs(t3x - 7.4, 0.0, t3z - 5.0, t3x - 4.4, 3.6, t3z + 4.5, direction="S", steps=9,
                        tread_tex="flat_wood_planks", side_tex="wall_wood_planks", balustrade=False)
        self.add_box(t3x - 7.4, 3.0, t3z + 4.5, t3x - 4.0, 3.6, t3z + 7.4, tex="wall_wood_planks", top_tex="flat_wood_planks")
        self.add_stairs(t3x - 4.0, 3.6, t3z + 4.5, t3x + 4.8, 7.2, t3z + 7.4, direction="E", steps=9,
                        tread_tex="flat_wood_planks", side_tex="wall_wood_planks", balustrade=False)

        # Cantilevered Medieval Half-Timbered Upper Belfry (overhangs 1.2m like authentic Tudor/Hexen watchtower!)
        self.add_box(t3x - 10.2, 6.7, t3z - 10.2, t3x + 10.2, 7.2, t3z + 4.4,
                     tex="wall_wood_planks", top_tex="flat_wood_planks", uv_scale=3.5)
        self.add_box(t3x + 4.8, 6.7, t3z + 4.4, t3x + 10.2, 7.2, t3z + 10.2,
                     tex="wall_wood_planks", top_tex="flat_wood_planks", uv_scale=3.5)
        # Corner timber posts + carved celtic wood parapet rails + pitched timber belfry spire
        for sx in (-1, 1):
            for sz in (-1, 1):
                self.add_box(t3x + sx * 9.4 - 0.6, 7.2, t3z + sz * 9.4 - 0.6,
                             t3x + sx * 9.4 + 0.6, 13.6, t3z + sz * 9.4 + 0.6,
                             tex="wall_wood_planks", uv_scale=3.0)
        # Timber gables & pitched roof
        self.add_box(t3x - 10.2, 12.2, t3z - 10.2, t3x + 10.2, 13.8, t3z + 10.2,
                     tex="wall_timber_plaster", bottom_tex="flat_wood_planks", uv_scale=4.0, collide=False)
        self.add_pyramid_roof(t3x, 13.8, t3z, 13.8, 7.6, sides=4, tex="wall_wood_planks", rot_offset=math.pi / 4)
        self.add_brazier_lamp(t3x, 7.2, t3z - 2.0, rgb=(1.0, 0.78, 0.34), radius=18.0, intensity=1.35)
        self.add_light(t3x, 4.2, t3z, rgb=(0.95, 0.74, 0.38), radius=16.0, intensity=1.05)

        self.add_zone(
            "Watchtower of Moss & Timber", "Tower III - Overgrown Stone Base & Cantilevered Timber Belfry", "tower",
            (t3x - 10, 0, t3z - 10, t3x + 10, 21, t3z + 10),
            view_pos=(t3x + 3.0, 8.95, t3z - 4.0), view_yaw=2.45, view_pitch=-0.04
        )

        # ======================================================================
        # TOWER 4: OBSIDIAN OBELISK BELFRY (SE: x=+46, z=+36, y=0..8..27)
        # ======================================================================
        t4x, t4z = 46.0, 36.0
        # Glowing magma moat ring carved beneath the obsidian monolith base!
        self.add_box(t4x - 11.5, -34, t4z - 11.5, t4x + 11.5, -1.6, t4z + 11.5,
                     tex="wall_obsidian_skull", top_tex="flat_lava_magma", uv_scale=4.5, collide=False)
        self.add_box(t4x - 9.2, -1.6, t4z - 9.2, t4x + 9.2, 0.0, t4z + 9.2,
                     tex="flat_obsidian_panel", top_tex="flat_cobalt_runestone", uv_scale=3.8,
                     plan_color=(42, 62, 138))
        # Tapered dark obsidian monolith corner piers crowned with sleek Gothic stepped spires (fixes boxy blue cubes!)
        for sx in (-1, 1):
            for sz in (-1, 1):
                px, pz = t4x + sx * 7.2, t4z + sz * 7.2
                self.add_box(px - 2.1, 0.0, pz - 2.1, px + 2.1, 16.5, pz + 2.1,
                             tex="flat_obsidian_panel", uv_scale=4.0)
                self.add_box(px - 1.65, 16.5, pz - 1.65, px + 1.65, 18.6, pz + 1.65,
                             tex="wall_iron_rivets", top_tex="flat_obsidian_panel", uv_scale=3.0, collide=False)
                self.add_box(px - 1.25, 18.6, pz - 1.25, px + 1.25, 20.6, pz + 1.25,
                             tex="flat_cobalt_runestone", top_tex="flat_obsidian_panel", uv_scale=3.2, collide=False)
                self.add_pyramid_roof(px, 20.6, pz, 1.95, 5.4, sides=4, tex="flat_obsidian_panel", rot_offset=math.pi / 4)
        # Recessed arcane stained-glass eye walls on East & South faces
        self.add_box(t4x + 8.0, 0.0, t4z - 5.2, t4x + 9.2, 10.5, t4z + 5.2, tex="wall_stained_glass_eye",
                     fit_faces={"W", "E"}, uv_scale=4.0, bottom_ao=1.4, top_ao=1.5)
        self.add_box(t4x - 5.2, 0.0, t4z + 8.0, t4x + 5.2, 10.5, t4z + 9.2, tex="wall_stained_glass_eye",
                     fit_faces={"N", "S"}, uv_scale=4.0, bottom_ao=1.4, top_ao=1.5)
        # Interior switchback stairs to upper Arcane Observation Ring (y = 8.0)
        self.add_stairs(t4x + 4.5, 0.0, t4z - 4.8, t4x + 7.5, 4.0, t4z + 4.8, direction="S", steps=10,
                        tread_tex="flat_cobalt_runestone", side_tex="flat_obsidian_panel", balustrade=False)
        self.add_box(t4x + 4.2, 3.4, t4z + 4.8, t4x + 7.5, 4.0, t4z + 7.6, tex="flat_obsidian_panel", top_tex="flat_cobalt_runestone")
        self.add_stairs(t4x - 4.8, 4.0, t4z + 4.8, t4x + 4.2, 8.0, t4z + 7.6, direction="W", steps=10,
                        tread_tex="flat_cobalt_runestone", side_tex="flat_obsidian_panel", balustrade=False)
        # Upper Arcane Ring Deck (y=8.0) + Soaring Central Floating-Feel Obelisk Needle (y=12..28!)
        self.add_box(t4x - 9.0, 7.5, t4z - 9.0, t4x + 9.0, 8.0, t4z + 4.8,
                     tex="flat_obsidian_panel", top_tex="flat_iron_grate", uv_scale=3.5)
        self.add_box(t4x - 9.0, 7.5, t4z + 4.8, t4x - 4.8, 8.0, t4z + 9.0,
                     tex="flat_obsidian_panel", top_tex="flat_iron_grate", uv_scale=3.5)
        # Soaring central tapered obelisk crown suspended over the upper gallery!
        self.add_box(t4x - 3.6, 13.5, t4z - 3.6, t4x + 3.6, 20.5, t4z + 3.6,
                     tex="flat_cobalt_runestone", uv_scale=3.5, collide=False)
        self.add_pyramid_roof(t4x, 20.5, t4z, 5.1, 8.5, sides=4, tex="flat_obsidian_panel", rot_offset=math.pi / 4)
        self.add_brazier_lamp(t4x, 8.0, t4z - 1.5, rgb=(0.24, 0.56, 1.0), radius=20.0, intensity=1.55)
        self.add_light(t4x, 3.8, t4z, rgb=(0.28, 0.55, 1.0), radius=18.0, intensity=1.25)

        self.add_zone(
            "Obsidian Obelisk Belfry", "Tower IV - Basalt Monolith & Arcane Cobalt Runestone Spire", "tower",
            (t4x - 10, 0, t4z - 10, t4x + 10, 29, t4z + 10),
            view_pos=(t4x - 2.0, 9.75, t4z - 4.0), view_yaw=-2.40, view_pitch=-0.04
        )

        # ======================================================================
        # TEMPLE 2: SANCTUM OF THE AZURE TIDE (West Water Temple: x=-46, z=0)
        # ======================================================================
        w2x, w2z = -46.0, 0.0
        self.add_box(w2x - 14, -34, w2z - 14, w2x + 14, -1.6, w2z + 14,
                     tex="wall_stone_ashlar", top_tex="flat_cobalt_water", uv_scale=4.5, collide=False,
                     plan_color=(36, 98, 212))
        # Outer stone ring walkway framing the glowing cobalt water basin!
        self.add_box(w2x - 14, -1.6, w2z - 14, w2x + 14, 0.0, w2z - 9.5, tex="wall_stone_ashlar", top_tex="flat_trident_tile", uv_scale=3.5)
        self.add_box(w2x - 14, -1.6, w2z + 9.5, w2x + 14, 0.0, w2z + 14, tex="wall_stone_ashlar", top_tex="flat_trident_tile", uv_scale=3.5)
        self.add_box(w2x - 14, -1.6, w2z - 9.5, w2x - 9.5, 0.0, w2z + 9.5, tex="wall_stone_ashlar", top_tex="flat_trident_tile", uv_scale=3.5)
        self.add_box(w2x + 9.5, -1.6, w2z - 9.5, w2x + 14, 0.0, w2z + 9.5, tex="wall_stone_ashlar", top_tex="flat_trident_tile", uv_scale=3.5)
        # Luminous rippling cobalt water basin surface (walkable shallow reflection pool at y=-0.45!)
        self.add_box(w2x - 9.5, -1.6, w2z - 9.5, w2x + 9.5, -0.45, w2z + 9.5,
                     tex="flat_cobalt_water", top_tex="flat_cobalt_water", uv_scale=4.0,
                     bottom_ao=1.25, top_ao=1.45)
        # Four raised stone causeways crossing the water pool to the Central Trident Sanctuary Dais!
        self.add_box(w2x - 2.4, -0.45, w2z - 9.5, w2x + 2.4, 0.0, w2z + 9.5, tex="wall_stone_ashlar", top_tex="flat_stone_bricks", uv_scale=3.0)
        self.add_box(w2x - 9.5, -0.45, w2z - 2.4, w2x + 9.5, 0.0, w2z + 2.4, tex="wall_stone_ashlar", top_tex="flat_stone_bricks", uv_scale=3.0)
        # Central Sacred Trident Altar Island
        self.add_box(w2x - 4.4, 0.0, w2z - 4.4, w2x + 4.4, 0.5, w2z + 4.4,
                     tex="flat_cobalt_runestone", top_tex="flat_trident_tile", uv_scale=4.4, fit_faces={"U"})
        self.add_box(w2x - 1.4, 0.5, w2z - 1.4, w2x + 1.4, 2.2, w2z + 1.4,
                     tex="wall_iron_trident", top_tex="flat_cobalt_water", fit_faces={"N", "S", "E", "W"})
        # 8 Monumental Colonade Piers + Open-Oculus Sanctuary Roof Ring + Cobalt Banners!
        for i in range(8):
            ang = 2 * math.pi * i / 8 + math.pi / 8
            px = w2x + 11.4 * math.cos(ang)
            pz = w2z + 11.4 * math.sin(ang)
            self.add_oct_pillar(px, 0.0, pz, 1.25, 10.2, tex="wall_stone_ashlar", cap_tex="flat_cobalt_runestone")
        # Open-sky Oculus Temple Entablature Ring (4 perimeter beams framing the storm sky above!)
        self.add_box(w2x - 13.5, 10.0, w2z - 13.5, w2x + 13.5, 11.6, w2z - 8.0, tex="wall_stone_ashlar", bottom_tex="flat_cobalt_runestone", uv_scale=4.0, collide=False)
        self.add_box(w2x - 13.5, 10.0, w2z + 8.0, w2x + 13.5, 11.6, w2z + 13.5, tex="wall_stone_ashlar", bottom_tex="flat_cobalt_runestone", uv_scale=4.0, collide=False)
        self.add_box(w2x - 13.5, 10.0, w2z - 8.0, w2x - 8.0, 11.6, w2z + 8.0, tex="wall_stone_ashlar", bottom_tex="flat_cobalt_runestone", uv_scale=4.0, collide=False)
        self.add_box(w2x + 8.0, 10.0, w2z - 8.0, w2x + 13.5, 11.6, w2z + 8.0, tex="wall_stone_ashlar", bottom_tex="flat_cobalt_runestone", uv_scale=4.0, collide=False)
        # West Sanctuary Shrine Backwall with Cobalt Banners
        self.add_box(w2x - 14.0, 0.0, w2z - 6.0, w2x - 12.6, 10.0, w2z + 6.0, tex="wall_banner_cobalt", fit_faces={"E"}, uv_scale=4.0)
        self.add_light(w2x, 4.5, w2z, rgb=(0.24, 0.62, 1.0), radius=24.0, intensity=1.65)
        for sx in (-1, 1):
            for sz in (-1, 1):
                self.add_brazier_lamp(w2x + sx * 10.5, 0.0, w2z + sz * 5.2, rgb=(0.25, 0.62, 1.0), radius=15.0, intensity=1.15)

        self.add_zone(
            "Sanctum of the Azure Tide", "Temple II - Open-Oculus Cobalt Water Basin & Trident Shrine", "temple",
            (w2x - 14, -1, w2z - 14, w2x + 14, 12, w2z + 14),
            view_pos=(w2x + 11.0, 1.75, w2z), view_yaw=-math.pi / 2, view_pitch=0.04
        )

        # ======================================================================
        # TEMPLE 3: TEMPLE OF THE MOLTEN MAW (East Lava Crucible Temple: x=+46, z=0)
        # ======================================================================
        e3x, e3z = 46.0, 0.0
        # Deep volcanic basalt crucible pier dropping into the chasm
        self.add_box(e3x - 14.5, -34, e3z - 14.5, e3x + 14.5, -2.5, e3z + 14.5,
                     tex="wall_cobble_dark", top_tex="flat_lava_magma", uv_scale=4.5, collide=False,
                     plan_color=(212, 76, 22))
        # Blazing molten lava sea sunken below the grated catwalks (y = -2.2)
        self.add_box(e3x - 11.5, -2.6, e3z - 11.5, e3x + 11.5, -2.2, e3z + 11.5,
                     tex="flat_lava_magma", top_tex="flat_lava_magma", uv_scale=4.5,
                     collide=True, bottom_ao=1.5, top_ao=1.75)
        # Perimeter obsidian stone walkways framing the magma pit (y = 0.0)
        self.add_box(e3x - 14.5, -2.5, e3z - 14.5, e3x + 14.5, 0.0, e3z - 10.5, tex="wall_cobble_dark", top_tex="flat_obsidian_panel", uv_scale=4.0)
        self.add_box(e3x - 14.5, -2.5, e3z + 10.5, e3x + 14.5, 0.0, e3z + 14.5, tex="wall_cobble_dark", top_tex="flat_obsidian_panel", uv_scale=4.0)
        self.add_box(e3x - 14.5, -2.5, e3z - 10.5, e3x - 10.5, 0.0, e3z + 10.5, tex="wall_cobble_dark", top_tex="flat_obsidian_panel", uv_scale=4.0)
        self.add_box(e3x + 10.5, -2.5, e3z - 10.5, e3x + 14.5, 0.0, e3z + 10.5, tex="wall_cobble_dark", top_tex="flat_obsidian_panel", uv_scale=4.0)
        # Suspended Riveted Iron-Grate Catwalks spanning the blazing magma crucible!
        self.add_box(e3x - 10.5, -0.45, e3z - 2.3, e3x + 10.5, 0.0, e3z + 2.3,
                     tex="wall_iron_rivets", top_tex="flat_iron_grate", uv_scale=2.3)
        self.add_box(e3x - 2.3, -0.45, e3z - 10.5, e3x + 2.3, 0.0, e3z + 10.5,
                     tex="wall_iron_rivets", top_tex="flat_iron_grate", uv_scale=2.3)
        # Central Obsidian Crucible Altar Platform
        self.add_box(e3x - 4.2, -2.2, e3z - 4.2, e3x + 4.2, 0.35, e3z + 4.2,
                     tex="wall_iron_rivets", top_tex="flat_chaos_star", uv_scale=4.2, fit_faces={"U"})

        # Infernal Temple Walls & Colossal Chained-Demon Relief Sanctuary Wall (East Side!)
        self.add_box(e3x + 12.8, 0.0, e3z - 14.5, e3x + 14.5, 12.0, e3z + 14.5, tex="wall_cobble_dark", uv_scale=4.5)
        # Colossal Chained Winged Gargoyle Demon Mural centered on the East Sanctuary Wall!
        self.add_box(e3x + 12.65, 1.2, e3z - 5.2, e3x + 12.78, 10.2, e3z + 5.2, tex="wall_demon_relief",
                     fit_faces={"W"}, faces="W", collide=False)
        # Flanking Horned Obsidian Skull Furnaces!
        self.add_box(e3x + 12.65, 0.8, e3z - 12.5, e3x + 12.78, 7.6, e3z - 6.8, tex="wall_obsidian_skull",
                     fit_faces={"W"}, faces="W", collide=False, bottom_ao=1.35, top_ao=1.45)
        self.add_box(e3x + 12.65, 0.8, e3z + 6.8, e3x + 12.78, 7.6, e3z + 12.5, tex="wall_obsidian_skull",
                     fit_faces={"W"}, faces="W", collide=False, bottom_ao=1.35, top_ao=1.45)
        # Four heavy forged-iron corner buttresses & soaring peaked foundry ceiling ribs!
        for sx in (-1, 1):
            for sz in (-1, 1):
                self.add_oct_pillar(e3x + sx * 11.2, 0.0, e3z + sz * 11.2, 1.45, 12.0,
                                    tex="wall_iron_rivets", cap_tex="flat_obsidian_panel")
        # Transverse iron-and-basalt roof arches overhead (semi-open to storm sky!)
        for rz in (-9.0, 0.0, 9.0):
            self.add_box(e3x - 14.0, 11.2, e3z + rz - 0.9, e3x + 14.0, 12.8, e3z + rz + 0.9,
                         tex="wall_iron_rivets", bottom_tex="flat_obsidian_panel", uv_scale=4.0, collide=False)
        # Intense molten volcanic illumination radiating upward!
        self.add_light(e3x, 3.2, e3z, rgb=(1.0, 0.36, 0.08), radius=26.0, intensity=1.95)
        self.add_light(e3x + 8.5, 5.5, e3z, rgb=(1.0, 0.48, 0.14), radius=20.0, intensity=1.55)
        self.add_brazier_lamp(e3x - 11.5, 0.0, e3z - 5.5, rgb=(1.0, 0.40, 0.10), radius=15.0, intensity=1.25)
        self.add_brazier_lamp(e3x - 11.5, 0.0, e3z + 5.5, rgb=(1.0, 0.40, 0.10), radius=15.0, intensity=1.25)

        self.add_zone(
            "Temple of the Molten Maw", "Temple III - Lava Crucible, Iron-Grate Catwalks & Demon Relief", "temple",
            (e3x - 15, -3, e3z - 15, e3x + 15, 13, e3z + 15),
            view_pos=(e3x - 11.5, 1.75, e3z), view_yaw=math.pi / 2, view_pitch=0.05
        )

        # ======================================================================
        # TEMPLE 4: CLOISTER OF THE OVERGROWN VAULT (SW Inner Yard & Sandstone Shrine: x=-22, z=+46)
        # ======================================================================
        c4x, c4z = -22.0, 46.0
        self.add_box(c4x - 14, -34, c4z - 12, c4x + 14, -1.5, c4z + 12,
                     tex="wall_mossy_stone", uv_scale=4.5, collide=False)
        # Main Mossy Flagstone Inner Cloister Yard + Golden Sandstone Diamond Sanctuary Terrace
        self.add_box(c4x - 14, -1.5, c4z - 12, c4x + 14, 0.0, c4z + 12,
                     tex="wall_mossy_stone", top_tex="flat_moss_stone", uv_scale=4.0,
                     plan_color=(168, 132, 68))
        self.add_box(c4x - 7.5, 0.0, c4z - 5.5, c4x + 7.5, 0.35, c4z + 5.5,
                     tex="wall_sandstone_carved", top_tex="flat_sandstone_diamond", uv_scale=3.5)
        # Covered Arcaded Cloister Perimeter (North, South, West colonnades with roofed timber/stone galleries!)
        # South Sanctuary Shrine Pavilion (Carved Sandstone + Celtic Wood Lattice + Gargoyle Green Temple Wall!)
        self.add_box(c4x - 14.0, 0.0, c4z + 10.6, c4x + 14.0, 8.2, c4z + 12.0, tex="wall_sandstone_carved", uv_scale=4.0)
        self.add_box(c4x - 5.5, 0.5, c4z + 10.45, c4x + 5.5, 7.5, c4z + 10.58, tex="wall_green_temple",
                     fit_faces={"N"}, faces="N", collide=False)
        self.add_box(c4x - 11.5, 0.5, c4z + 10.45, c4x - 6.8, 6.8, c4z + 10.58, tex="wall_celtic_knot_wood",
                     fit_faces={"N"}, faces="N", collide=False)
        self.add_box(c4x + 6.8, 0.5, c4z + 10.45, c4x + 11.5, 6.8, c4z + 10.58, tex="wall_celtic_knot_wood",
                     fit_faces={"N"}, faces="N", collide=False)
        # Cloister Arcade Columns encircling the Inner Yard
        for cx_off in (-11.0, -5.5, 0.0, 5.5, 11.0):
            self.add_oct_pillar(c4x + cx_off, 0.0, c4z + 7.5, 0.72, 6.8, tex="wall_sandstone_carved", cap_tex="flat_sandstone_diamond")
            if abs(cx_off) > 2.0:
                self.add_oct_pillar(c4x + cx_off, 0.0, c4z - 8.5, 0.72, 6.8, tex="wall_mossy_stone", cap_tex="flat_stone_bricks")
        # Cloister covered roof overhangs along South & North walks (leaving center sky-open yard!)
        self.add_box(c4x - 14.0, 6.8, c4z + 6.6, c4x + 14.0, 8.0, c4z + 12.2,
                     tex="wall_timber_plaster", top_tex="flat_wood_planks", bottom_tex="flat_wood_planks", uv_scale=4.0, collide=False)
        self.add_box(c4x - 14.0, 6.8, c4z - 12.0, c4x + 14.0, 8.0, c4z - 7.6,
                     tex="wall_timber_plaster", top_tex="flat_wood_planks", bottom_tex="flat_wood_planks", uv_scale=4.0, collide=False)
        # Warm courtyard braziers
        self.add_brazier_lamp(c4x - 6.0, 0.35, c4z + 4.0, rgb=(1.0, 0.74, 0.32), radius=18.0, intensity=1.35)
        self.add_brazier_lamp(c4x + 6.0, 0.35, c4z + 4.0, rgb=(1.0, 0.74, 0.32), radius=18.0, intensity=1.35)
        self.add_light(c4x, 5.0, c4z, rgb=(0.95, 0.82, 0.52), radius=22.0, intensity=1.15)

        self.add_zone(
            "Cloister of the Overgrown Vault", "Temple IV - Arcaded Mossy Inner Yard & Sandstone Sanctuary", "temple",
            (c4x - 14, -1, c4z - 12, c4x + 14, 9, c4z + 12),
            view_pos=(c4x, 1.75, c4z - 8.0), view_yaw=math.pi, view_pitch=0.05
        )

        # ======================================================================
        # VAULTED DUNGEON CORRIDORS & UNDERCROFT PASSAGES (y = -5.0!)
        # Descends from Citadel Inner Yard South Arch (x=0, z=+16, y=0)
        # down wide vaulted stairs -> Underground Crossroads (x=0, z=+32, y=-5.0)
        # -> East vaulted dungeon passage into Temple 5 (Crypt-Temple of the Twin Knights)
        # -> West vaulted undercroft stair ascending into Temple 4 (Cloister Vault)!
        # ======================================================================
        dy_fl = -5.0
        # 1) Descending Stone Stairwell Tunnel (x: -3.2..+3.2, z: +16..+28, y: 0 -> -5.0)
        self.add_stairs(-3.2, dy_fl, 16.0, 3.2, 0.0, 28.0, direction="N", steps=14,
                        tread_tex="flat_stone_bricks", side_tex="wall_cobble_dark", balustrade=False)
        # Tunnel side walls & vaulted roof enclosing the descending dungeon stairs
        self.add_box(-4.6, dy_fl - 2.0, 15.8, -3.2, 5.4, 29.0, tex="wall_cobble_dark", uv_scale=4.0)
        self.add_box(3.2, dy_fl - 2.0, 15.8, 4.6, 5.4, 29.0, tex="wall_cobble_dark", uv_scale=4.0)
        self.add_box(-4.6, 4.8, 15.8, 4.6, 6.0, 28.5, tex="wall_stone_ashlar", bottom_tex="flat_obsidian_panel", uv_scale=4.0)
        # Deep chasm support pier under the dungeon spine
        self.add_box(-4.8, -34, 16.0, 4.8, dy_fl - 1.5, 49.5, tex="wall_stone_ashlar", uv_scale=5.0, collide=False)

        # 2) Underground Dungeon Corridor Spine (x: -3.6..+3.6, z: +28..+49, y = -5.0, ceiling = 0.8)
        self.add_box(-4.6, dy_fl - 1.5, 28.0, 4.6, dy_fl, 49.5, tex="wall_cobble_dark", top_tex="flat_green_marble",
                     uv_scale=3.8, plan_color=(52, 92, 68))
        # East & West corridor walls (with East passage opening at z=43..49 to Temple 5, West opening at z=43..49 to Temple 4 stairs!)
        self.add_box(-4.6, dy_fl, 28.0, -3.4, 0.8, 43.0, tex="wall_cobble_dark", uv_scale=3.8)
        self.add_box(3.4, dy_fl, 28.0, 4.6, 0.8, 43.0, tex="wall_cobble_dark", uv_scale=3.8)
        # South arched portal opening into the new Abyssal Catacomb Balcony (x = -2.4..+2.4 open!)
        self.add_box(-4.6, dy_fl, 48.5, -2.4, 0.8, 49.8, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_box(2.4, dy_fl, 48.5, 4.6, 0.8, 49.8, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_box(-2.4, dy_fl + 4.4, 48.5, 2.4, 0.8, 49.8, tex="wall_stone_ashlar", uv_scale=4.0)
        self.add_arch_frame(0.0, dy_fl, 49.15, 5.4, 5.2, 1.3, axis="z", tex="wall_stone_ashlar", pillar_w=0.6, collide=False)
        # Dungeon vaulted ceiling + true curved stone barrel-vault ribs + flickering/faulty dungeon sconces!
        self.add_box(-4.6, 0.6, 28.0, 4.6, 2.0, 49.8, tex="wall_stone_ashlar", top_tex="flat_diamond_slate",
                     bottom_tex="flat_obsidian_panel", uv_scale=4.0)
        LD.dungeon_barrel_vault(self, dy_fl)
        for rz in (31.0, 36.0, 41.0, 46.0):
            self.add_light(0.0, dy_fl + 3.8, rz, rgb=(1.0, 0.62, 0.24), radius=14.0, intensity=1.15)
        # Dramatic transparent iron portcullis archway accents raised overhead at dungeon entrance
        self.add_box(-3.3, dy_fl + 3.4, 28.5, 3.3, dy_fl + 5.5, 28.65, tex="wall_iron_portcullis",
                     fit_faces={"N", "S"}, faces="NS", collide=False)

        # 3) West Undercroft Ascent Passage linking Dungeon Crossroads (x=-3.4, z=46, y=-5.0) UP to Temple 4 East side (x=-8.0, z=46, y=0.0)!
        # Let's give plenty of room: x = -14..-3.4 (10.6m run for 5m climb -> comfortable gentle stairs!)
        self.add_stairs(-14.0, dy_fl, 43.2, -3.4, 0.0, 48.8, direction="W", steps=14,
                        tread_tex="flat_stone_bricks", side_tex="wall_mossy_stone", balustrade=False)
        # Enclosed stone tunnel walls flanking the west ascent stair
        self.add_box(-14.0, dy_fl - 1.5, 42.2, -3.4, 4.8, 43.2, tex="wall_mossy_stone", uv_scale=3.8, plan_color=(72, 106, 76))
        self.add_box(-14.0, dy_fl - 1.5, 48.8, -3.4, 4.8, 49.8, tex="wall_mossy_stone", uv_scale=3.8)
        self.add_light(-8.5, -0.5, 46.0, rgb=(1.0, 0.68, 0.30), radius=14.0, intensity=1.05)

        # 4) East Dungeon Passage linking Dungeon Crossroads (x=+3.4..+10.0, z=43.2..48.8, y=-5.0) into Temple 5!
        self.add_box(3.4, dy_fl - 1.5, 42.2, 10.5, dy_fl, 49.8, tex="wall_cobble_dark", top_tex="flat_green_marble", uv_scale=3.5, plan_color=(52, 92, 68))
        self.add_box(3.4, dy_fl, 42.2, 10.5, 0.8, 43.2, tex="wall_green_temple", uv_scale=4.0)
        self.add_box(3.4, dy_fl, 48.8, 10.5, 0.8, 49.8, tex="wall_green_temple", uv_scale=4.0)
        self.add_box(3.4, 0.6, 42.2, 10.5, 2.0, 49.8, tex="wall_stone_ashlar", bottom_tex="flat_obsidian_panel", uv_scale=4.0)
        # Raised gothic portcullis gate overhead at Temple 5 Crypt threshold
        self.add_box(9.8, dy_fl + 3.5, 43.2, 9.95, dy_fl + 5.6, 48.8, tex="wall_iron_portcullis",
                     fit_faces={"E", "W"}, faces="EW", collide=False)

        self.add_zone(
            "Vaulted Dungeon Corridors", "Subterranean Torchlit Passages & Undercroft Crossroads", "dungeon",
            (-4.6, dy_fl - 1, 16, 10, 2, 50),
            view_pos=(0.0, dy_fl + 1.75, 30.0), view_yaw=math.pi, view_pitch=0.02
        )

        # ======================================================================
        # TEMPLE 5: CRYPT-TEMPLE OF THE TWIN KNIGHTS (SE Subterranean Sanctuary: x=+22, z=+46, y=-5.0)
        # ======================================================================
        k5x, k5z = 22.0, 46.0
        self.add_box(k5x - 12, -34, k5z - 11, k5x + 12, dy_fl - 1.5, k5z + 11,
                     tex="wall_stone_ashlar", uv_scale=5.0, collide=False)
        # Subterranean Jade Marble & Bronze-Inlaid Crypt Hall Floor (y = -5.0, ceiling = +3.6)
        self.add_box(k5x - 12, dy_fl - 1.5, k5z - 11, k5x + 12, dy_fl, k5z + 11,
                     tex="wall_green_temple", top_tex="flat_green_marble", uv_scale=4.0,
                     plan_color=(56, 124, 96))
        self.add_box(k5x - 5.5, dy_fl, k5z - 5.5, k5x + 5.5, dy_fl + 0.15, k5z + 5.5,
                     tex="wall_stone_ashlar", top_tex="flat_stone_bronze_inlay", uv_scale=2.75)
        # Crypt Perimeter Walls (West entry from Dungeon Passage at z=43.2..48.8; East exit stairs up to Tower 4!)
        # Split north crypt wall around portal opening (x = k5x-2.8..k5x+2.8) ascending to SE Viaduct!
        self.add_box(k5x - 12, dy_fl, k5z - 11, k5x - 2.8, 3.6, k5z - 9.8, tex="wall_green_temple", uv_scale=4.2)
        self.add_box(k5x + 2.8, dy_fl, k5z - 11, k5x + 12, 3.6, k5z - 9.8, tex="wall_green_temple", uv_scale=4.2)
        self.add_box(k5x - 2.8, 0.8, k5z - 11, k5x + 2.8, 3.6, k5z - 9.8, tex="wall_green_temple", uv_scale=4.2)
        self.add_stairs(k5x - 2.6, dy_fl, k5z - 19.5, k5x + 2.6, 0.0, k5z - 10.5, direction="N", steps=14,
                        tread_tex="flat_green_marble", side_tex="wall_green_temple", balustrade=True)
        self.add_box(k5x - 12, dy_fl, k5z + 9.8, k5x + 12, 3.6, k5z + 11, tex="wall_green_temple", uv_scale=4.2)
        # West wall (split around dungeon entrance z=43.2..48.8)
        self.add_box(k5x - 12, dy_fl, k5z - 11, k5x - 10.6, 3.6, 43.2, tex="wall_green_temple", uv_scale=4.2)
        self.add_box(k5x - 12, dy_fl, 48.8, k5x - 10.6, 3.6, k5z + 11, tex="wall_green_temple", uv_scale=4.2)
        self.add_box(k5x - 12, 0.8, 43.2, k5x - 10.6, 3.6, 48.8, tex="wall_green_temple", uv_scale=4.2)
        # East Sanctuary Wall — MONUMENTAL TWIN CHARGING KNIGHTS BAS-RELIEF!
        self.add_box(k5x + 10.6, dy_fl, k5z - 11, k5x + 12, 3.6, k5z + 11, tex="wall_green_temple", uv_scale=4.2)
        self.add_box(k5x + 10.45, dy_fl + 1.0, k5z - 5.2, k5x + 10.58, dy_fl + 7.6, k5z + 5.2,
                     tex="wall_knights_relief", fit_faces={"W"}, faces="W", collide=False)
        # North stairwell ascent connecting Crypt-Temple directly back up to the SE Viaduct / Tower 4 approach!
        # Let's place an exterior ascending staircase from (k5x, k5z-11, y=-5) climbing NORTH to (k5x, z=25, y=0)
        # Carve north portal opening at x=k5x-3..k5x+3!
        # Replace solid north wall with split north wall around portal
        self.add_box(k5x - 3.2, dy_fl, k5z - 11.2, k5x + 3.2, dy_fl + 5.6, k5z - 9.6, tex="wall_stone_ashlar", faces="", collide=False)
        # Actually, let's build the split north wall cleanly instead of solid:
        # Remove the solid north wall we just added? Better: never add a solid north wall, add left+right+lintel!
        # Let's build the East-side ascending stair from South-East Viaduct directly:
        # Four octagonal crypt piers & vaulted stone ceiling ribs + iron portcullis side screens!
        for sx in (-1, 1):
            for sz in (-1, 1):
                self.add_oct_pillar(k5x + sx * 6.2, dy_fl, k5z + sz * 5.8, 0.95, 8.4,
                                    tex="wall_green_temple", cap_tex="flat_obsidian_panel")
                self.add_brazier_lamp(k5x + sx * 8.2, dy_fl, k5z + sz * 7.6, rgb=(1.0, 0.72, 0.28), radius=16.0, intensity=1.35)
        # Crypt Vaulted Coffered Ceiling + Roof Terrace overhead (visible from above!)
        self.add_box(k5x - 12.2, 3.4, k5z - 11.2, k5x + 12.2, 4.8, k5z + 11.2,
                     tex="wall_stone_ashlar", top_tex="flat_diamond_slate", bottom_tex="flat_obsidian_panel", uv_scale=4.0)
        # Dramatic gothic iron portcullis side alcoves inside the crypt
        self.add_box(k5x - 6.0, dy_fl, k5z + 9.48, k5x + 6.0, dy_fl + 5.2, k5z + 9.6,
                     tex="wall_iron_portcullis", fit_faces={"N"}, faces="N", collide=False)
        self.add_light(k5x + 4.0, dy_fl + 5.5, k5z, rgb=(1.0, 0.78, 0.36), radius=22.0, intensity=1.55)

        self.add_zone(
            "Crypt-Temple of the Twin Knights", "Temple V - Subterranean Jade-Marble Sanctuary & Knights Relief", "temple",
            (k5x - 12, dy_fl - 1, k5z - 11, k5x + 12, 4, k5z + 11),
            view_pos=(k5x - 8.5, dy_fl + 1.75, k5z), view_yaw=math.pi / 2, view_pitch=0.05
        )

        # ======================================================================
        # INTERCONNECTING ARCHED STONE VIADUCTS OVER THE BOTTOMLESS CHASM!
        # ======================================================================
        # 1. Grand North Viaduct: Inner Yard (0,-16) -> Grand Cathedral Stairs (0,-24)
        self.add_viaduct(0, -16.0, 0, -24.5, y=0.0, width=9.0,
                         deck_tex="flat_stone_bricks", side_tex="wall_stone_ashlar",
                         parapet=True, piers=True, open_gaps=False)
        # 2. West Viaduct: Inner Yard (-16,0) -> Sanctum of Azure Tide (-32,0)
        self.add_viaduct(-16.0, 0, -32.0, 0, y=0.0, width=6.4,
                         deck_tex="flat_stone_bricks", side_tex="wall_stone_ashlar",
                         parapet=True, piers=True, open_gaps=True, lamp_rgb=(0.35, 0.65, 1.0))
        # 3. East Viaduct: Inner Yard (+16,0) -> Temple of the Molten Maw (+31.5,0)
        self.add_viaduct(16.0, 0, 31.5, 0, y=0.0, width=6.4,
                         deck_tex="flat_diamond_slate", side_tex="wall_cobble_dark",
                         parapet=True, piers=True, open_gaps=True, lamp_rgb=(1.0, 0.45, 0.14))
        # 4. NW Citadel Viaduct: Tower 1 East (-36,-36) -> Grand Cathedral West Transept (-18,-38)
        self.add_viaduct(-36.0, -37.0, -18.0, -37.0, y=0.0, width=5.6,
                         deck_tex="flat_stone_bricks", side_tex="wall_iron_rivets",
                         parapet=True, piers=True, open_gaps=True, lamp_rgb=(0.38, 0.64, 1.0))
        # Small ramp/steps up from NW Viaduct (y=0) into Cathedral West Transept (y=1.6)
        self.add_stairs(-22.0, 0.0, -39.5, -18.0, 1.6, -34.5, direction="E", steps=5,
                        tread_tex="flat_stone_bricks", side_tex="wall_stone_ashlar", balustrade=False)
        # 5. NE Citadel Viaduct: Grand Cathedral East Transept (+18,-38) -> Tower 2 West (+36.5,-38)
        self.add_viaduct(18.0, -37.0, 36.5, -37.0, y=0.0, width=5.6,
                         deck_tex="flat_stone_bricks", side_tex="wall_stone_ashlar",
                         parapet=True, piers=True, open_gaps=True, lamp_rgb=(1.0, 0.64, 0.30))
        self.add_stairs(18.0, 0.0, -39.5, 22.0, 1.6, -34.5, direction="W", steps=5,
                        tread_tex="flat_stone_bricks", side_tex="wall_stone_ashlar", balustrade=False)
        # 6. West North-South Causeway: Tower 1 South (-46,-26) -> Temple 2 North (-46,-14)
        # (split by the Reliquary Pavilion landing at z=-24.9..-18.1, see level_details.belvederes)
        self.add_viaduct(-46.0, -26.0, -46.0, -24.9, y=0.0, width=5.6,
                         deck_tex="flat_stone_bricks", side_tex="wall_stone_ashlar",
                         parapet=True, piers=False, open_gaps=False, lamp_rgb=(0.35, 0.65, 1.0))
        self.add_viaduct(-46.0, -18.1, -46.0, -14.0, y=0.0, width=5.6,
                         deck_tex="flat_stone_bricks", side_tex="wall_stone_ashlar",
                         parapet=True, piers=False, open_gaps=False, lamp_rgb=(0.35, 0.65, 1.0))
        # 7. West South Causeway: Temple 2 South (-46,+14) -> Tower 3 North (-46,+27)
        self.add_viaduct(-46.0, 14.0, -46.0, 27.0, y=0.0, width=5.6,
                         deck_tex="flat_moss_stone", side_tex="wall_mossy_stone",
                         parapet=True, piers=True, open_gaps=True, lamp_rgb=(0.85, 0.78, 0.36))
        # 8. East North Causeway: Tower 2 South (+46,-26.5) -> Temple 3 North (+46,-14.5)
        # (split by the Thunder Spire landing at z=-24.9..-18.1, see level_details.belvederes)
        self.add_viaduct(46.0, -26.5, 46.0, -24.9, y=0.0, width=5.6,
                         deck_tex="flat_diamond_slate", side_tex="wall_stone_ashlar",
                         parapet=True, piers=False, open_gaps=False, lamp_rgb=(1.0, 0.48, 0.16))
        self.add_viaduct(46.0, -18.1, 46.0, -14.5, y=0.0, width=5.6,
                         deck_tex="flat_diamond_slate", side_tex="wall_stone_ashlar",
                         parapet=True, piers=False, open_gaps=False, lamp_rgb=(1.0, 0.48, 0.16))
        # 9. East South Causeway: Temple 3 South (+46,+14.5) -> Tower 4 North (+46,+26.8)
        self.add_viaduct(46.0, 14.5, 46.0, 26.8, y=0.0, width=5.6,
                         deck_tex="flat_obsidian_panel", side_tex="wall_cobble_dark",
                         parapet=True, piers=True, open_gaps=True, lamp_rgb=(0.40, 0.56, 1.0))
        # 10. SW Cloister Viaduct: Tower 3 East (-37,+36) -> Temple 4 West (-36,+46) via clean L-bend bridge!
        self.add_viaduct(-37.0, 36.0, -22.0, 36.0, y=0.0, width=5.4,
                         deck_tex="flat_moss_stone", side_tex="wall_mossy_stone",
                         parapet=True, piers=True, open_gaps=False)
        self.add_viaduct(-22.0, 34.0, -22.0, 34.5, y=0.0, width=5.4, parapet=False, piers=False)
        self.add_viaduct(-22.0, 33.5, -22.0, 36.5, y=0.0, width=5.4,
                         deck_tex="flat_moss_stone", side_tex="wall_mossy_stone",
                         parapet=False, piers=False)
        # North access span into Temple 4 Cloister from the SW bridge hub (-22, 34)
        self.add_viaduct(-22.0, 16.0, -22.0, 36.0, y=0.0, width=5.4,
                         deck_tex="flat_moss_stone", side_tex="wall_mossy_stone",
                         parapet=True, piers=True, open_gaps=True)
        # Connect Inner Yard West-South corner (-16, +12) -> (-22, +16) landing
        self.add_box(-24.8, -1.5, 6.0, -15.8, 0.0, 11.4, tex="wall_stone_ashlar", top_tex="flat_stone_bricks",
                     uv_scale=3.8, plan_color=(105, 110, 124))
        self.add_viaduct(-22.0, 11.4, -22.0, 16.5, y=0.0, width=5.4, deck_tex="flat_moss_stone", side_tex="wall_mossy_stone", parapet=True, piers=False, open_gaps=False)
        # 11. SE Arcane Viaduct linking Inner Yard East-South (+16, +12) -> (+34, +36) -> Tower 4 West (+36.8, +36)!
        self.add_box(15.8, -1.5, 6.0, 24.8, 0.0, 11.4, tex="wall_stone_ashlar", top_tex="flat_diamond_slate",
                     uv_scale=3.8, plan_color=(105, 110, 124))
        self.add_viaduct(22.0, 11.4, 22.0, 18.5, y=0.0, width=5.4, deck_tex="flat_obsidian_panel", side_tex="wall_iron_rivets", parapet=True, piers=False, open_gaps=False)
        # Clean T-Junction Viaduct Plaza at (22, 26.5, y=0): South descends into Crypt-Temple 5, East spans to Tower 4!
        self.add_viaduct(22.0, 18.0, 22.0, 26.8, y=0.0, width=5.4,
                         deck_tex="flat_obsidian_panel", side_tex="wall_iron_rivets",
                         parapet=True, piers=True, open_gaps=False, lamp_rgb=(0.35, 0.58, 1.0))
        self.add_box(19.0, -1.4, 24.0, 25.0, 0.0, 29.2, tex="wall_iron_rivets", top_tex="flat_cobalt_runestone",
                     uv_scale=3.2, plan_color=(88, 100, 134))
        self.add_viaduct(25.0, 26.6, 46.0, 26.6, y=0.0, width=5.2,
                         deck_tex="flat_cobalt_runestone", side_tex="flat_obsidian_panel",
                         parapet=True, piers=True, open_gaps=True, lamp_rgb=(0.35, 0.58, 1.0))

        self.add_zone(
            "Grand Chasm Viaducts", "Arched Stone Bridges & Iron Sky-Bridges Over the Bottomless Abyss", "bridge",
            (-60, -34, -70, 60, 30, 65),
            view_pos=(-22.0, 1.75, 22.0), view_yaw=0.45, view_pitch=0.02
        )

    def bake_lighting_and_export(self, out_json: str):
        """
        Compile the level: texture-batched triangle buffers + the MBSE sector-light channels (engine/lighting.py).
        Every vertex receives six RGB light channels (static / flame / candle / pulse / fault / sky) baked with real
        ray-cast occlusion against the AABB colliders; they are stored in data/level_01_light.npz (uint8, compressed)
        and animated at run time.  The JSON keeps a merged `colors` array (all channels at weight 1) as a
        fixed-function fallback / tooling input.
        """
        from engine import lighting as LT
        LT.assign_styles(self.lights)
        batches = {}
        lit_arrays = {}
        total_tris = 0
        t0 = __import__("time").time()
        wref = np.ones(LT.NCH, np.float32)
        for tex, verts in self.tris.items():
            n = len(verts)
            total_tris += n // 3
            pos = np.array([v[0] for v in verts], dtype=np.float32)    # (N, 3)
            nrm = np.array([v[1] for v in verts], dtype=np.float32)    # (N, 3)
            uvs = np.array([v[2] for v in verts], dtype=np.float32)    # (N, 2)
            ao = np.array([v[3] for v in verts], dtype=np.float32)     # (N,)
            ch = LT.bake_vertices(pos, nrm, ao, self.lights, self.colliders, tex)
            emis = np.full(n, 0.85 if tex in LT.EMISSIVE_TEX else 0.0, np.float32)
            lit_arrays[tex + "|lc"] = LT.pack_u8(ch, emis)
            lit_arrays[tex + "|nrm"] = np.clip(np.round(nrm * 127.0), -127, 127).astype(np.int8)
            col = LT.tonemap(LT.mix_vertices(ch, wref))
            batches[tex] = {
                "vertices": np.round(pos, 3).ravel().tolist(),
                "uvs": np.round(uvs, 3).ravel().tolist(),
                "colors": np.round(col, 3).ravel().tolist(),
                "alpha": (tex == "wall_iron_portcullis"),
            }
            print(f"  baked {tex:28s} {n:7d} verts  ({__import__('time').time() - t0:5.1f}s)")

        light_file = os.path.splitext(out_json)[0] + "_light.npz"
        np.savez_compressed(light_file, **lit_arrays)
        payload = {
            "meta": {
                "title": "Forsaken Kingdom - Level 01: Citadel of the Forsaken Chasm",
                "version": "v0.00.00.00.4",
                "spawn": {"pos": [0.0, 1.75, 10.5], "yaw": 0.0, "pitch": 0.04},
                "chasm_kill_y": -20.0,
                "chasm_fog_start_y": -6.0,
                "skybox": "sky_storm_panorama",
                "triangle_count": total_tris,
                "texture_count": len(batches),
                "collider_count": len(self.colliders),
                "prop_count": len(self.props),
                "light_count": len(self.lights),
                "lighting": {"file": os.path.basename(light_file), "channels": list(LT.CHANNELS)},
            },
            "zones": self.zones,
            "lights": self.lights,
            "colliders": self.colliders,
            "props": self.props,
            "batches": batches,
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        sz_mb = (os.path.getsize(out_json) + os.path.getsize(light_file)) / (1024 * 1024)
        print(f"Compiled {out_json}: {total_tris} triangles across {len(batches)} textures, "
              f"{len(self.colliders)} colliders, {len(self.lights)} lights x 6 channels ({sz_mb:.2f} MB)")

    def render_blueprint(self, out_path: str):
        """Render an architectural studio plan diagram of the Citadel for ./visual-preview/."""
        W, H = 1400, 1400
        im = Image.new("RGB", (W, H), (13, 15, 24))
        draw = ImageDraw.Draw(im)

        # World [-68..+68] x [-74..+72] mapped cleanly onto canvas
        def to_px(wx, wz):
            sx = int((wx + 68.0) / 136.0 * (W - 120) + 60)
            sy = int((wz + 74.0) / 148.0 * (H - 160) + 95)
            return sx, sy

        # Subtle chasm contour grid
        for gx in range(-64, 68, 8):
            x0, y0 = to_px(gx, -74)
            x1, y1 = to_px(gx, 66)
            draw.line([x0, y0, x1, y1], fill=(22, 26, 39), width=1)
        for gz in range(-72, 68, 8):
            x0, y0 = to_px(-68, gz)
            x1, y1 = to_px(68, gz)
            draw.line([x0, y0, x1, y1], fill=(22, 26, 39), width=1)

        # Header banner
        draw.rectangle([0, 0, W, 68], fill=(20, 21, 32))
        draw.line([0, 68, W, 68], fill=(196, 152, 64), width=2)
        draw.text((24, 16), "FORSAKEN KINGDOM | LEVEL 01 ARCHITECTURAL BLUEPRINT: CITADEL OF THE FORSAKEN CHASM", fill=(242, 216, 152))
        draw.text((24, 40), "4 TOWERS  |  5 UNIQUE TEMPLES  |  ARCHED VIADUCTS & SKY-BRIDGES OVER BOTTOMLESS CHASM  |  GRAND HALL, INNER YARDS & VAULTED DUNGEON", fill=(168, 174, 194))

        # Draw plan footprint boxes
        for kind, x0, z0, x1, z1, col, _ in self.plan_boxes:
            p0 = to_px(x0, z0)
            p1 = to_px(x1, z1)
            draw.rectangle([min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])],
                           fill=col, outline=(218, 222, 236), width=2)

        # Draw baked point light glows
        for l in self.lights:
            px, py = to_px(l["pos"][0], l["pos"][2])
            c = tuple(int(min(255, v * 255)) for v in l["color"])
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=c)

        # Draw landmark badges & labels
        kind_cols = {
            "tower": (110, 180, 255),
            "temple": (255, 198, 92),
            "courtyard": (160, 240, 170),
            "dungeon": (225, 130, 255),
            "bridge": (175, 185, 205),
        }
        for z in self.zones:
            if z["kind"] == "bridge":
                continue
            b = z["bounds"]
            cx = 0.5 * (b[0] + b[3])
            cz = 0.5 * (b[2] + b[5])
            px, py = to_px(cx, cz)
            tc = kind_cols.get(z["kind"], (235, 235, 235))
            draw.rectangle([px - 134, py - 20, px + 134, py + 20], fill=(15, 16, 24), outline=tc, width=2)
            draw.text((px - 124, py - 13), z["name"][:36], fill=tc)
            draw.text((px - 124, py + 2), z["subtitle"][:40], fill=(185, 188, 202))

        # Spawn star marker
        sp = to_px(0, 10.5)
        draw.ellipse([sp[0] - 9, sp[1] - 9, sp[0] + 9, sp[1] + 9], fill=(80, 255, 140), outline=(255, 255, 255), width=2)
        draw.text((sp[0] + 14, sp[1] - 6), "PLAYER SPAWN", fill=(120, 255, 165))

        # Legend at bottom
        draw.rectangle([0, H - 52, W, H], fill=(18, 19, 28))
        draw.line([0, H - 52, W, H - 52], fill=(75, 72, 92), width=1)
        draw.text((24, H - 34), "DARK BLUE VOID = BOTTOMLESS CHASM (LETHAL FALL)   |   GOLD = 5 TEMPLES   |   CYAN = 4 TOWERS   |   PURPLE = SUBTERRANEAN DUNGEON (Y=-5m)", fill=(200, 204, 218))
        im.save(out_path, "PNG", optimize=True)
        print(f"Blueprint rendered -> {out_path}")


def main():
    lb = LevelBuilder()
    lb.build_citadel()
    LD.tower_trim(lb)
    LD.belvederes(lb)
    LD.catacomb_balcony(lb)
    LD.chasm_monoliths(lb)
    LD.place_props(lb)
    lb.bake_lighting_and_export(os.path.join(DATA_DIR, "level_01.json"))
    from engine import enemy_spawns as ES
    print("enemies placed:", ES.inject(os.path.join(DATA_DIR, "level_01.json")))
    lb.render_blueprint(os.path.join(PREV_DIR, "04_level_blueprint.png"))


if __name__ == "__main__":
    main()
