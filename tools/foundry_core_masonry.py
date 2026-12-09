"""
MBSE Texture Foundry - Batch 1: Core Masonry, Timber, Iron, Moss & Structural Flats.
Generates synchronized SVG 2.0 vector designs (saved to dev_assets/vectors/) + heightmaps,
rasterizes at 1024x1024 via @resvg/resvg-js, then applies organic edge-chipping domain warp
and the MBSE Painterly CG Shader to produce seamless 512x512 dark-fantasy textures.
"""
import json, os, subprocess, sys
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from cg_shader import (
    periodic_fbm, periodic_worley, ridged_fbm, wood_fiber_field,
    domain_warp, shade_pbr_painterly, load_rgba_float, load_gray_float,
    save_512_texture, make_contact_sheet
)

VEC_DIR = os.path.join(ROOT, "dev_assets", "vectors")
TMP_DIR = os.path.join(ROOT, ".tmp_raster")
OUT_DIR = os.path.join(ROOT, "assets", "textures")
PREV_DIR = os.path.join(ROOT, "visual-preview")
os.makedirs(VEC_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PREV_DIR, exist_ok=True)

S = 1024


def svg_wrap(body: str, bg: str = "#1c1c20", defs: str = "", size: int = S) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="{size}" height="{size}">'
        f'<defs>{defs}</defs>'
        f'<rect width="{size}" height="{size}" fill="{bg}"/>'
        f'{body}</svg>'
    )


def add_wrapped_rect(parts: list, x: float, y: float, w: float, h: float,
                     fill: str, rx: float = 6, stroke: str = "none", sw: float = 0,
                     size: int = S):
    for ox in (-size, 0, size):
        for oy in (-size, 0, size):
            rx0 = x + ox
            ry0 = y + oy
            if rx0 + w >= -8 and rx0 <= size + 8 and ry0 + h >= -8 and ry0 <= size + 8:
                parts.append(
                    f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{w:.1f}" height="{h:.1f}" '
                    f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"/>'
                )


def chip_stone_pair(alb: np.ndarray, vh: np.ndarray, strength: float = 9.0, freq: int = 8, seed: int = 50):
    """Organic hand-chiseled rock edge warping applied identically to albedo and height."""
    dx = (periodic_fbm(S, S, base_freq=freq, octaves=4, seed=seed) - 0.5) * 2.0 * strength
    dy = (periodic_fbm(S, S, base_freq=freq, octaves=4, seed=seed + 37) - 0.5) * 2.0 * strength
    ys = (np.arange(S, dtype=np.float32)[:, None] + dy) % S
    xs = (np.arange(S, dtype=np.float32)[None, :] + dx) % S
    y0 = np.floor(ys).astype(np.int32) % ys.shape[0]
    x0 = np.floor(xs).astype(np.int32) % xs.shape[1]
    y1 = (y0 + 1) % S
    x1 = (x0 + 1) % S
    fy = ys - y0
    fx = xs - x0

    def sample2(arr):
        return (arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx) * (1 - fy) + (arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx) * fy

    def sample3(arr):
        fx3, fy3 = fx[..., None], fy[..., None]
        return (arr[y0, x0] * (1 - fx3) + arr[y0, x1] * fx3) * (1 - fy3) + (arr[y1, x0] * (1 - fx3) + arr[y1, x1] * fx3) * fy3

    return sample3(alb), sample2(vh)


def build_batch1_svgs():
    jobs = []

    def reg(name: str, albedo_svg: str, height_svg: str, mask_svg: str | None = None):
        a_svg = os.path.join(VEC_DIR, f"{name}.svg")
        h_svg = os.path.join(TMP_DIR, f"{name}_h.svg")
        with open(a_svg, "w", encoding="utf-8") as f:
            f.write(albedo_svg)
        with open(h_svg, "w", encoding="utf-8") as f:
            f.write(height_svg)
        jobs.append({"svg": a_svg, "png": os.path.join(TMP_DIR, f"{name}_a.png"), "width": S})
        jobs.append({"svg": h_svg, "png": os.path.join(TMP_DIR, f"{name}_h.png"), "width": S})
        if mask_svg is not None:
            m_svg = os.path.join(TMP_DIR, f"{name}_m.svg")
            with open(m_svg, "w", encoding="utf-8") as f:
                f.write(mask_svg)
            jobs.append({"svg": m_svg, "png": os.path.join(TMP_DIR, f"{name}_m.png"), "width": S})

    # 1. wall_stone_ashlar
    a, h = [], []
    rows_spec = [
        (0, 128, [0, 320, 680]),
        (128, 128, [160, 520, 840]),
        (256, 128, [60, 380, 740]),
        (384, 96, [0, 256, 512, 768]),
        (480, 144, [120, 460, 800]),
        (624, 136, [0, 350, 690]),
        (760, 132, [190, 540, 880]),
        (892, 132, [40, 360, 720]),
    ]
    shades = ["#505357", "#474a4f", "#58595d", "#4a4d52", "#5c5b5e", "#44474d"]
    idx = 0
    for r_i, (y, rh, xs) in enumerate(rows_spec):
        n = len(xs)
        for j in range(n):
            x0 = xs[j]
            x1 = xs[j + 1] if j + 1 < n else xs[0] + S
            bw = x1 - x0 - 14
            bh = rh - 14
            col = shades[(idx * 7 + r_i * 3) % len(shades)]
            idx += 1
            add_wrapped_rect(a, x0 + 7, y + 7, bw, bh, col, rx=6)
            add_wrapped_rect(a, x0 + 18, y + 18, max(8, bw - 22), max(8, bh - 22), "#5e6064", rx=4)
            add_wrapped_rect(h, x0 + 6, y + 6, bw + 2, bh + 2, "#888888", rx=7)
            add_wrapped_rect(h, x0 + 18, y + 18, max(8, bw - 22), max(8, bh - 22), "#d6d6d6", rx=5)
            if r_i == 3:
                for k in range(4):
                    mx = x0 + 26 + k * 54
                    add_wrapped_rect(a, mx, y + 22, 34, 52, "#3a3c40", rx=2)
                    add_wrapped_rect(a, mx + 6, y + 28, 22, 40, "#6c6e73", rx=2)
                    add_wrapped_rect(h, mx, y + 22, 34, 52, "#343434", rx=2)
                    add_wrapped_rect(h, mx + 6, y + 28, 22, 40, "#f2f2f2", rx=2)
    reg("wall_stone_ashlar", svg_wrap("".join(a), "#15161a"), svg_wrap("".join(h), "#0c0c0c"))

    # 2. wall_timber_plaster
    a, h, m = [], [], []
    a.append('<rect width="1024" height="1024" fill="#635f59"/>')
    h.append('<rect width="1024" height="1024" fill="#626262"/>')
    for px, py, pw, ph in [(64, 64, 384, 384), (576, 64, 384, 384), (64, 576, 384, 384), (576, 576, 384, 384)]:
        a.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#706c64" stroke="#3e3c37" stroke-width="10"/>')
        h.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#747474"/>')
    a.append('<line x1="60" y1="60" x2="488" y2="488" stroke="#543519" stroke-width="60" stroke-linecap="square"/>')
    a.append('<line x1="488" y1="60" x2="60" y2="488" stroke="#4d3016" stroke-width="60" stroke-linecap="square"/>')
    h.append('<line x1="60" y1="60" x2="488" y2="488" stroke="#c8c8c8" stroke-width="60"/>')
    h.append('<line x1="488" y1="60" x2="60" y2="488" stroke="#d4d4d4" stroke-width="60"/>')
    m.append('<line x1="60" y1="60" x2="488" y2="488" stroke="#ffffff" stroke-width="60"/>')
    m.append('<line x1="488" y1="60" x2="60" y2="488" stroke="#ffffff" stroke-width="60"/>')
    beams = [
        (0, 0, 1024, 72), (0, 476, 1024, 76), (0, 952, 1024, 72),
        (0, 0, 72, 1024), (476, 0, 76, 1024), (952, 0, 72, 1024),
        (728, 60, 46, 430), (540, 250, 430, 46),
    ]
    for bx, by, bw, bh in beams:
        a.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#533317" stroke="#261608" stroke-width="6"/>')
        a.append(f'<rect x="{bx+10}" y="{by+10}" width="{max(4,bw-20)}" height="{max(4,bh-20)}" fill="#653f1e"/>')
        h.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#d0d0d0"/>')
        h.append(f'<rect x="{bx+10}" y="{by+10}" width="{max(4,bw-20)}" height="{max(4,bh-20)}" fill="#ececec"/>')
        m.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#ffffff"/>')
    for ix in (36, 514, 988):
        for iy in (36, 514, 988):
            a.append(f'<circle cx="{ix}" cy="{iy}" r="14" fill="#2e3138" stroke="#14161a" stroke-width="4"/>')
            h.append(f'<circle cx="{ix}" cy="{iy}" r="14" fill="#ffffff"/>')
    reg("wall_timber_plaster", svg_wrap("".join(a), "#5d5a54"), svg_wrap("".join(h), "#646464"),
        svg_wrap("".join(m), "#000000"))

    # 3. wall_mossy_stone - heavy ancient blocks + organic crevice moss clusters
    a, h = [], []
    courses = [
        (0, 170, [0, 290, 620]),
        (170, 172, [140, 480, 810]),
        (342, 170, [30, 340, 700]),
        (512, 170, [190, 520, 850]),
        (682, 172, [60, 400, 740]),
        (854, 170, [150, 490, 820]),
    ]
    c_shades = ["#4b524d", "#434a46", "#535852", "#3f4642", "#565a53"]
    ci = 0
    for y, rh, xs in courses:
        for j in range(len(xs)):
            x0 = xs[j]
            x1 = xs[j + 1] if j + 1 < len(xs) else xs[0] + S
            bw = x1 - x0 - 18
            bh = rh - 18
            add_wrapped_rect(a, x0 + 9, y + 9, bw, bh, c_shades[ci % len(c_shades)], rx=12)
            add_wrapped_rect(a, x0 + 24, y + 24, max(10, bw - 30), max(10, bh - 30), "#596058", rx=8)
            add_wrapped_rect(h, x0 + 9, y + 9, bw, bh, "#888888", rx=12)
            add_wrapped_rect(h, x0 + 26, y + 26, max(10, bw - 34), max(10, bh - 34), "#d6d6d6", rx=8)
            ci += 1
    reg("wall_mossy_stone", svg_wrap("".join(a), "#151a15"), svg_wrap("".join(h), "#0e0e0e"))

    # 4. wall_iron_rivets
    a, h = [], []
    for col in range(4):
        x = col * 256
        a.append(f'<rect x="{x+6}" y="0" width="244" height="1024" fill="#2e3138"/>')
        a.append(f'<rect x="{x+18}" y="12" width="220" height="1000" fill="#373b44"/>')
        h.append(f'<rect x="{x+6}" y="0" width="244" height="1024" fill="#989898"/>')
        h.append(f'<rect x="{x+18}" y="12" width="220" height="1000" fill="#b4b4b4"/>')
    for by in (0, 480, 960):
        bh = 64 if by != 480 else 72
        a.append(f'<rect x="0" y="{by}" width="1024" height="{bh}" fill="#23262d"/>')
        a.append(f'<rect x="0" y="{by+10}" width="1024" height="{bh-20}" fill="#41454f"/>')
        h.append(f'<rect x="0" y="{by}" width="1024" height="{bh}" fill="#d0d0d0"/>')
        h.append(f'<rect x="0" y="{by+10}" width="1024" height="{bh-20}" fill="#e6e6e6"/>')
    for col in range(4):
        cx1 = col * 256 + 34
        cx2 = col * 256 + 222
        for ry in [32, 140, 260, 380, 516, 650, 770, 890, 992]:
            for cx in (cx1, cx2):
                a.append(f'<circle cx="{cx}" cy="{ry}" r="13" fill="#181a1f"/>')
                a.append(f'<circle cx="{cx}" cy="{ry}" r="9" fill="#5e6470"/>')
                h.append(f'<circle cx="{cx}" cy="{ry}" r="12" fill="#ffffff"/>')
    reg("wall_iron_rivets", svg_wrap("".join(a), "#121418"), svg_wrap("".join(h), "#1c1c1c"))

    # 5. wall_iron_trident
    a5, h5, m5 = list(a), list(h), []
    a5.append('<rect x="332" y="312" width="360" height="400" rx="18" fill="#1c2028" stroke="#5b6373" stroke-width="14"/>')
    a5.append('<rect x="358" y="338" width="308" height="348" rx="10" fill="#252a36" stroke="#13161d" stroke-width="8"/>')
    h5.append('<rect x="332" y="312" width="360" height="400" rx="18" fill="#ececec"/>')
    h5.append('<rect x="358" y="338" width="308" height="348" rx="10" fill="#525252"/>')
    for rx in (356, 668):
        for ry in (336, 688):
            a5.append(f'<circle cx="{rx}" cy="{ry}" r="12" fill="#687080"/>')
            h5.append(f'<circle cx="{rx}" cy="{ry}" r="12" fill="#ffffff"/>')
    trident = (
        '<g stroke="#0e1e70" stroke-width="10" stroke-linejoin="round">'
        '<path d="M512 374 L544 432 L526 432 L526 576 L576 576 L576 604 L526 604 L526 654 L498 654 L498 604 L448 604 L448 576 L498 576 L498 432 L480 432 Z" fill="#1842e8"/>'
        '<path d="M412 406 L444 442 L428 446 C428 508, 456 534, 498 534 L498 564 C436 564, 398 522, 398 446 L384 442 Z" fill="#2052ff"/>'
        '<path d="M612 406 L640 442 L626 446 C626 522, 588 564, 526 564 L526 534 C568 534, 596 508, 596 446 L580 442 Z" fill="#2052ff"/>'
        '</g>'
    )
    a5.append(trident)
    m5.append(trident.replace('#1842e8', '#ffffff').replace('#2052ff', '#ffffff').replace('#0e1e70', '#606060'))
    h5.append(trident.replace('#1842e8', '#f5f5f5').replace('#2052ff', '#f5f5f5').replace('#0e1e70', '#808080'))
    reg("wall_iron_trident", svg_wrap("".join(a5), "#121418"), svg_wrap("".join(h5), "#1c1c1c"),
        svg_wrap("".join(m5), "#000000"))

    # 6. wall_wood_door
    a, h, m = [], [], []
    plank_w = 128
    p_cols = ["#5b3719", "#653e1d", "#513015", "#6c4420", "#573417", "#633c1b", "#4e2e14", "#603a1a"]
    for i in range(8):
        x = i * plank_w
        a.append(f'<rect x="{x+4}" y="0" width="{plank_w-8}" height="1024" fill="{p_cols[i]}"/>')
        h.append(f'<rect x="{x+4}" y="0" width="{plank_w-8}" height="1024" fill="#a8a8a8"/>')
    a.append('<rect x="504" y="0" width="16" height="1024" fill="#1a0e06"/>')
    h.append('<rect x="504" y="0" width="16" height="1024" fill="#181818"/>')
    for sy in (140, 740):
        a.append(f'<path d="M 0 {sy} L 340 {sy} L 400 {sy+28} L 624 {sy+28} L 684 {sy} L 1024 {sy} '
                 f'L 1024 {sy+140} L 684 {sy+140} L 624 {sy+112} L 400 {sy+112} L 340 {sy+140} L 0 {sy+140} Z" '
                 f'fill="#30343c" stroke="#15171c" stroke-width="8"/>')
        h.append(f'<path d="M 0 {sy} L 340 {sy} L 400 {sy+28} L 624 {sy+28} L 684 {sy} L 1024 {sy} '
                 f'L 1024 {sy+140} L 684 {sy+140} L 624 {sy+112} L 400 {sy+112} L 340 {sy+140} L 0 {sy+140} Z" fill="#e2e2e2"/>')
        m.append(f'<path d="M 0 {sy} L 340 {sy} L 400 {sy+28} L 624 {sy+28} L 684 {sy} L 1024 {sy} '
                 f'L 1024 {sy+140} L 684 {sy+140} L 624 {sy+112} L 400 {sy+112} L 340 {sy+140} L 0 {sy+140} Z" fill="#ffffff"/>')
        for bx in (70, 190, 310, 440, 584, 714, 834, 954):
            a.append(f'<circle cx="{bx}" cy="{sy+70}" r="16" fill="#525864" stroke="#191b20" stroke-width="5"/>')
            h.append(f'<circle cx="{bx}" cy="{sy+70}" r="16" fill="#ffffff"/>')
    for kx in (380, 644):
        a.append(f'<circle cx="{kx}" cy="512" r="56" fill="none" stroke="#6b5c42" stroke-width="18"/>')
        a.append(f'<circle cx="{kx}" cy="462" r="26" fill="#3a3d45" stroke="#181a1e" stroke-width="6"/>')
        h.append(f'<circle cx="{kx}" cy="512" r="56" fill="none" stroke="#f0f0f0" stroke-width="18"/>')
        h.append(f'<circle cx="{kx}" cy="462" r="26" fill="#ffffff"/>')
        m.append(f'<circle cx="{kx}" cy="512" r="56" fill="none" stroke="#ffffff" stroke-width="20"/>')
    reg("wall_wood_door", svg_wrap("".join(a), "#221409"), svg_wrap("".join(h), "#222222"),
        svg_wrap("".join(m), "#000000"))

    # 7. wall_sandstone_carved
    a, h = [], []
    for py in (0, 512):
        a.append(f'<rect x="14" y="{py+14}" width="996" height="484" rx="8" fill="#9a6c3c"/>')
        a.append(f'<rect x="54" y="{py+54}" width="916" height="404" rx="5" fill="#7c542b"/>')
        a.append(f'<rect x="78" y="{py+78}" width="868" height="356" rx="5" fill="#a67744"/>')
        for px in (104, 534):
            a.append(f'<rect x="{px}" y="{py+104}" width="386" height="304" rx="6" fill="#895e33" stroke="#5b3b1a" stroke-width="8"/>')
            a.append(f'<rect x="{px+28}" y="{py+132}" width="330" height="248" rx="4" fill="#ad7f4a"/>')
            cx, cy = px + 193, py + 256
            a.append(f'<polygon points="{cx},{cy-76} {cx+96},{cy} {cx},{cy+76} {cx-96},{cy}" fill="#bc8c53" stroke="#68431d" stroke-width="8"/>')
            a.append(f'<polygon points="{cx},{cy-42} {cx+54},{cy} {cx},{cy+42} {cx-54},{cy}" fill="#976a38"/>')
        h.append(f'<rect x="14" y="{py+14}" width="996" height="484" rx="8" fill="#c8c8c8"/>')
        h.append(f'<rect x="54" y="{py+54}" width="916" height="404" rx="5" fill="#686868"/>')
        h.append(f'<rect x="78" y="{py+78}" width="868" height="356" rx="5" fill="#bebebe"/>')
        for px in (104, 534):
            h.append(f'<rect x="{px}" y="{py+104}" width="386" height="304" rx="6" fill="#848484"/>')
            h.append(f'<rect x="{px+28}" y="{py+132}" width="330" height="248" rx="4" fill="#d4d4d4"/>')
            cx, cy = px + 193, py + 256
            h.append(f'<polygon points="{cx},{cy-76} {cx+96},{cy} {cx},{cy+76} {cx-96},{cy}" fill="#f0f0f0"/>')
            h.append(f'<polygon points="{cx},{cy-42} {cx+54},{cy} {cx},{cy+42} {cx-54},{cy}" fill="#9e9e9e"/>')
    reg("wall_sandstone_carved", svg_wrap("".join(a), "#422a12"), svg_wrap("".join(h), "#161616"))

    # 8. wall_cobble_dark - rough dark cobble + ornate sculpted winged raven/gargoyle ember shrine
    a, h, m = [], [], []
    rng = np.random.default_rng(808)
    for row in range(8):
        y = row * 128
        offset = (row % 2) * 85
        for xbase in range(0, S, 170):
            x = (xbase + offset) % S
            v = int(rng.integers(48, 76))
            tint = int(rng.integers(-5, 8))
            col = f"#{v+tint:02x}{v:02x}{max(28,v-2):02x}"
            add_wrapped_rect(a, x + 7, y + 7, 156, 114, col, rx=16)
            add_wrapped_rect(h, x + 7, y + 7, 156, 114, "#929292", rx=16)
            add_wrapped_rect(h, x + 22, y + 22, 126, 84, "#d4d4d4", rx=10)
    # Recessed gothic carved stone arch & winged raven-iron crest (walls.png Row 1 Col 14-15)
    a.append('<rect x="128" y="296" width="768" height="432" rx="12" fill="#2d3038" stroke="#535762" stroke-width="14"/>')
    a.append('<rect x="164" y="332" width="696" height="360" rx="8" fill="#18191e" stroke="#454954" stroke-width="8"/>')
    # Sculpted gothic arched pediment & iron wings spreading left/right
    wing_l = "M 512 455 C 445 385, 340 365, 225 405 C 295 435, 330 475, 240 505 C 325 510, 365 545, 285 585 C 375 568, 435 555, 485 520 Z"
    wing_r = "M 512 455 C 579 385, 684 365, 799 405 C 729 435, 694 475, 784 505 C 699 510, 659 545, 739 585 C 649 568, 589 555, 539 520 Z"
    a.append(f'<path d="{wing_l}" fill="#3b3e47" stroke="#14151a" stroke-width="8"/>')
    a.append(f'<path d="{wing_r}" fill="#3b3e47" stroke="#14151a" stroke-width="8"/>')
    # Fiery brazier/hearth crystal core nestled between the wings
    a.append('<path d="M 512 375 C 562 435, 578 515, 512 630 C 446 515, 462 435, 512 375 Z" fill="#c93608" stroke="#22130e" stroke-width="8"/>')
    a.append('<path d="M 512 415 C 546 462, 552 518, 512 590 C 472 518, 478 462, 512 415 Z" fill="#ff7c14"/>')
    a.append('<path d="M 512 452 C 532 486, 534 522, 512 562 C 490 522, 492 486, 512 452 Z" fill="#ffe66b"/>')
    # Carved arch bars flanking the hearth
    for bx in (200, 824):
        a.append(f'<rect x="{bx-14}" y="328" width="28" height="368" fill="#4c505a" stroke="#181a20" stroke-width="6"/>')
    h.append('<rect x="128" y="296" width="768" height="432" rx="12" fill="#d0d0d0"/>')
    h.append('<rect x="164" y="332" width="696" height="360" rx="8" fill="#242424"/>')
    h.append(f'<path d="{wing_l}" fill="#e6e6e6"/>')
    h.append(f'<path d="{wing_r}" fill="#e6e6e6"/>')
    h.append('<path d="M 512 375 C 562 435, 578 515, 512 630 C 446 515, 462 435, 512 375 Z" fill="#ffffff"/>')
    m.append('<path d="M 512 375 C 562 435, 578 515, 512 630 C 446 515, 462 435, 512 375 Z" fill="#b82400"/>')
    m.append('<path d="M 512 415 C 546 462, 552 518, 512 590 C 472 518, 478 462, 512 415 Z" fill="#ff7a10"/>')
    m.append('<path d="M 512 452 C 532 486, 534 522, 512 562 C 490 522, 492 486, 512 452 Z" fill="#ffee80"/>')
    reg("wall_cobble_dark", svg_wrap("".join(a), "#121317"), svg_wrap("".join(h), "#0e0e0e"),
        svg_wrap("".join(m), "#000000"))

    # 9. flat_diamond_slate - FIXED full-tile seamless diagonal beveled slate cobbles!
    a, h = [], []
    step = 256
    half = step // 2
    d_cols = ["#45484f", "#4f525a", "#3e4148", "#4a4d54"]
    for gy in range(-2, 11):
        for gx in range(-2, 7):
            cx = gx * step + (half if (gy % 2) else 0)
            cy = gy * half
            pts_o = f"{cx},{cy-half+8} {cx+half-8},{cy} {cx},{cy+half-8} {cx-half+8},{cy}"
            pts_i = f"{cx},{cy-half+24} {cx+half-24},{cy} {cx},{cy+half-24} {cx-half+24},{cy}"
            col = d_cols[(gx * 3 + gy * 5) % len(d_cols)]
            a.append(f'<polygon points="{pts_o}" fill="{col}"/>')
            a.append(f'<polygon points="{pts_i}" fill="#585b63"/>')
            h.append(f'<polygon points="{pts_o}" fill="#8c8c8c"/>')
            h.append(f'<polygon points="{pts_i}" fill="#dcdcdc"/>')
    reg("flat_diamond_slate", svg_wrap("".join(a), "#14161a"), svg_wrap("".join(h), "#0e0e0e"))

    # 10. flat_stone_bricks
    a, h = [], []
    f_rows = [
        (0, 256, [0, 340, 700]),
        (256, 256, [170, 520, 860]),
        (512, 256, [40, 390, 740]),
        (768, 256, [210, 570, 900]),
    ]
    f_cols = ["#54575d", "#4b4e54", "#5d6066", "#4f5359", "#585b61"]
    fi = 0
    for y, rh, xs in f_rows:
        for j in range(len(xs)):
            x0 = xs[j]
            x1 = xs[j + 1] if j + 1 < len(xs) else xs[0] + S
            bw = x1 - x0 - 16
            bh = rh - 16
            add_wrapped_rect(a, x0 + 8, y + 8, bw, bh, f_cols[fi % len(f_cols)], rx=10)
            add_wrapped_rect(a, x0 + 24, y + 24, max(12, bw - 32), max(12, bh - 32), "#666a70", rx=6)
            add_wrapped_rect(h, x0 + 8, y + 8, bw, bh, "#909090", rx=10)
            add_wrapped_rect(h, x0 + 26, y + 26, max(12, bw - 36), max(12, bh - 36), "#dcdcdc", rx=6)
            fi += 1
    reg("flat_stone_bricks", svg_wrap("".join(a), "#181a1e"), svg_wrap("".join(h), "#101010"))

    # 11. flat_sandstone_diamond
    a, h = [], []
    step = 512
    half = step // 2
    s_cols = ["#9f6d3d", "#aa7644", "#946437", "#a47140"]
    for gy in range(-1, 6):
        for gx in range(-1, 4):
            cx = gx * step + (half if (gy % 2) else 0)
            cy = gy * half
            pts_o = f"{cx},{cy-half+12} {cx+half-12},{cy} {cx},{cy+half-12} {cx-half+12},{cy}"
            pts_i = f"{cx},{cy-half+34} {cx+half-34},{cy} {cx},{cy+half-34} {cx-half+34},{cy}"
            a.append(f'<polygon points="{pts_o}" fill="{s_cols[(gx+gy)%4]}"/>')
            a.append(f'<polygon points="{pts_i}" fill="#b8834d"/>')
            h.append(f'<polygon points="{pts_o}" fill="#949494"/>')
            h.append(f'<polygon points="{pts_i}" fill="#e0e0e0"/>')
    reg("flat_sandstone_diamond", svg_wrap("".join(a), "#442a12"), svg_wrap("".join(h), "#101010"))

    # 12. flat_iron_grate
    a, h, m = [], [], []
    a.append('<rect width="1024" height="1024" fill="#100e10"/>')
    h.append('<rect width="1024" height="1024" fill="#080808"/>')
    for vx in (280, 512, 744):
        a.append(f'<rect x="{vx-16}" y="70" width="32" height="884" fill="#3a3330"/>')
        h.append(f'<rect x="{vx-16}" y="70" width="32" height="884" fill="#686868"/>')
        m.append(f'<rect x="{vx-16}" y="70" width="32" height="884" fill="#909090"/>')
    for gy in range(136, 920, 128):
        a.append(f'<rect x="72" y="{gy}" width="880" height="44" rx="4" fill="#575c67"/>')
        a.append(f'<rect x="72" y="{gy+10}" width="880" height="22" fill="#6f7582"/>')
        h.append(f'<rect x="72" y="{gy}" width="880" height="44" rx="4" fill="#d0d0d0"/>')
        h.append(f'<rect x="72" y="{gy+10}" width="880" height="22" fill="#ececec"/>')
        m.append(f'<rect x="72" y="{gy}" width="880" height="44" fill="#ffffff"/>')
    a.append('<path d="M0 0 H1024 V1024 H0 Z M84 84 V940 H940 V84 Z" fill="#4b505a" fill-rule="evenodd"/>')
    a.append('<rect x="18" y="18" width="988" height="988" fill="none" stroke="#686e7b" stroke-width="18"/>')
    h.append('<path d="M0 0 H1024 V1024 H0 Z M84 84 V940 H940 V84 Z" fill="#e6e6e6" fill-rule="evenodd"/>')
    m.append('<path d="M0 0 H1024 V1024 H0 Z M84 84 V940 H940 V84 Z" fill="#ffffff" fill-rule="evenodd"/>')
    for rv in (42, 276, 512, 748, 982):
        for rx, ry in [(rv, 42), (rv, 982), (42, rv), (982, rv)]:
            a.append(f'<circle cx="{rx}" cy="{ry}" r="14" fill="#7c8290" stroke="#22252c" stroke-width="4"/>')
            h.append(f'<circle cx="{rx}" cy="{ry}" r="14" fill="#ffffff"/>')
    reg("flat_iron_grate", svg_wrap("".join(a), "#0d0b0c"), svg_wrap("".join(h), "#080808"),
        svg_wrap("".join(m), "#000000"))

    return jobs


def rasterize_jobs(jobs: list):
    manifest = os.path.join(TMP_DIR, "manifest_batch1.json")
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(jobs, f)
    subprocess.run(["node", os.path.join(ROOT, "tools", "render_svg.mjs"), manifest], check=True)


def shade_batch1():
    print("Shading Batch 1 (with organic chiseled rock warp & billowing moss)...")
    hammer = periodic_fbm(S, S, base_freq=12, octaves=5, seed=41)
    brush = periodic_fbm(S, S, base_freq=8, octaves=5, seed=42, aniso_x=0.6, aniso_y=3.0)

    def stone_micro(seed_off=0, crack_amt=0.18):
        f = periodic_fbm(S, S, base_freq=9, octaves=6, seed=200 + seed_off)
        c = ridged_fbm(S, S, base_freq=6, octaves=5, seed=250 + seed_off)
        fissure = np.clip(c - 0.68, 0.0, 1.0) * 3.0
        pitting = np.clip((f - 0.5) * 0.28 - fissure * crack_amt, -0.32, 0.24)
        return f, fissure, pitting

    # 1. wall_stone_ashlar
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_stone_ashlar_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "wall_stone_ashlar_h.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=7.5, freq=10, seed=11)
    vh = gaussian_filter(vh, sigma=2.0, mode='wrap')
    f, fis, pit = stone_micro(1, 0.20)
    grime = np.clip(1.0 - vh, 0.0, 1.0)
    alb = alb * (0.74 + 0.48 * f[..., None]) * (1.0 - 0.38 * grime[..., None] - 0.26 * fis[..., None])
    h_full = np.clip(vh * 0.78 + 0.16 + pit, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.4, ao_strength=0.80,
                              spec_intensity=0.22, edge_wear_strength=0.22, painterly_seed=11)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_stone_ashlar.png"))

    # 2. wall_timber_plaster
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_timber_plaster_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_timber_plaster_h.png")), sigma=1.8, mode='wrap')
    wmask = load_gray_float(os.path.join(TMP_DIR, "wall_timber_plaster_m.png"))
    wf = 0.5 * wood_fiber_field(S, S, True, 21) + 0.5 * wood_fiber_field(S, S, False, 22)
    plaster = periodic_fbm(S, S, base_freq=7, octaves=6, seed=23)
    p_crack = np.clip(ridged_fbm(S, S, base_freq=5, octaves=5, seed=24) - 0.72, 0.0, 1.0) * 3.0
    wood_alb = alb * (0.68 + 0.58 * wf[..., None])
    plas_alb = alb * (0.74 + 0.46 * plaster[..., None]) * (1.0 - 0.30 * p_crack[..., None])
    stain = periodic_fbm(S, S, base_freq=6, octaves=4, seed=25, aniso_x=2.0, aniso_y=0.5)
    plas_alb *= (0.84 + 0.24 * stain[..., None])
    alb_mix = wood_alb * wmask[..., None] + plas_alb * (1.0 - wmask[..., None])
    micro = (wf - 0.5) * 0.16 * wmask + ((plaster - 0.5) * 0.22 - p_crack * 0.16) * (1.0 - wmask)
    h_full = np.clip(vh * 0.82 + 0.14 + micro, 0.0, 1.0)
    lit = shade_pbr_painterly(alb_mix, h_full, normal_strength=6.5, ao_strength=0.78,
                              spec_intensity=0.20, edge_wear_strength=0.18, painterly_seed=26, saturation_boost=1.18)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_timber_plaster.png"))

    # 3. wall_mossy_stone - ORGANIC sprawling moss clumps erupting from mortar seams!
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_mossy_stone_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "wall_mossy_stone_h.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=10.5, freq=8, seed=31)
    vh = gaussian_filter(vh, sigma=2.2, mode='wrap')
    f, fis, pit = stone_micro(3, 0.22)
    stone_rgb = alb * (0.72 + 0.48 * f[..., None]) * (1.0 - 0.24 * fis[..., None])

    # Crevice proximity field + domain-warped organic moss clouds (just like walls.png Row 5 Col 4!)
    crevice = gaussian_filter(np.clip(1.0 - vh * 1.15, 0.0, 1.0), sigma=18.0, mode='wrap')
    moss_macro = periodic_fbm(S, S, base_freq=4, octaves=5, seed=34)
    moss_cluster = periodic_fbm(S, S, base_freq=9, octaves=5, seed=35)
    moss_leaf = periodic_fbm(S, S, base_freq=24, octaves=4, seed=36)
    moss_density = domain_warp(crevice * 0.72 + moss_macro * 0.58 + moss_cluster * 0.28, strength=26.0, freq=5, seed=37)
    mmask = np.clip((moss_density - 0.60) * 6.5, 0.0, 1.0)
    # Lush painterly dark-emerald -> olive -> bright mossy-green gradient
    moss_tone = np.clip(0.45 * moss_cluster + 0.55 * moss_leaf, 0.0, 1.0)
    moss_rgb = np.stack([
        0.07 + 0.22 * (moss_tone ** 1.2),
        0.24 + 0.42 * moss_tone,
        0.04 + 0.09 * moss_tone,
    ], axis=-1)
    # Dark damp stone halo right around moss edges
    damp_halo = np.clip(gaussian_filter(mmask, sigma=8.0, mode='wrap') - mmask, 0.0, 1.0)
    stone_rgb = stone_rgb * (1.0 - 0.35 * damp_halo[..., None])
    alb_mix = stone_rgb * (1.0 - mmask[..., None]) + moss_rgb * mmask[..., None]
    moss_h = 0.52 + 0.36 * moss_tone + 0.14 * mmask
    h_full = np.clip((vh * 0.78 + 0.14 + pit) * (1.0 - mmask) + moss_h * mmask, 0.0, 1.0)
    lit = shade_pbr_painterly(alb_mix, h_full, normal_strength=7.5, ao_strength=0.80,
                              spec_intensity=0.20, edge_wear_strength=0.16, painterly_seed=38, saturation_boost=1.24)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_mossy_stone.png"))

    # 4. wall_iron_rivets
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_iron_rivets_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_iron_rivets_h.png")), sigma=1.6, mode='wrap')
    rust = np.clip(periodic_fbm(S, S, base_freq=6, octaves=4, seed=43) - 0.64, 0.0, 1.0) * 2.5
    alb = alb * (0.76 + 0.40 * (0.6 * brush + 0.4 * hammer)[..., None])
    rust_col = np.array([0.42, 0.20, 0.09], dtype=np.float32)[None, None, :]
    seam_f = np.clip(1.0 - vh * 1.1, 0.0, 1.0)
    w_r = 0.45 * rust[..., None] * (0.35 + 0.65 * seam_f[..., None])
    alb = alb * (1.0 - w_r) + rust_col * w_r
    h_full = np.clip(vh * 0.84 + 0.12 + (hammer - 0.5) * 0.10, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.2, ao_strength=0.75,
                              spec_power=38.0, spec_intensity=0.52, edge_wear_strength=0.28, painterly_seed=44)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_iron_rivets.png"))

    # 5. wall_iron_trident
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_iron_trident_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_iron_trident_h.png")), sigma=1.6, mode='wrap')
    em_mask = load_gray_float(os.path.join(TMP_DIR, "wall_iron_trident_m.png"))
    alb = alb * (0.78 + 0.38 * (0.6 * brush + 0.4 * hammer)[..., None])
    h_full = np.clip(vh * 0.84 + 0.12 + (hammer - 0.5) * 0.09, 0.0, 1.0)
    em_rgb = np.stack([em_mask * 0.06, em_mask * 0.24, em_mask * 0.92], axis=-1)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.2, ao_strength=0.75,
                              spec_power=42.0, spec_intensity=0.56, emissive_rgb=em_rgb,
                              edge_wear_strength=0.28, painterly_seed=45, saturation_boost=1.20)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_iron_trident.png"))

    # 6. wall_wood_door
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_wood_door_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_wood_door_h.png")), sigma=1.8, mode='wrap')
    imask = load_gray_float(os.path.join(TMP_DIR, "wall_wood_door_m.png"))
    wf = wood_fiber_field(S, S, vertical=True, seed=61)
    alb_mix = alb * (0.68 + 0.58 * wf[..., None]) * (1.0 - imask[..., None]) + alb * (0.76 + 0.42 * hammer[..., None]) * imask[..., None]
    micro = (wf - 0.5) * 0.16 * (1.0 - imask) + (hammer - 0.5) * 0.10 * imask
    h_full = np.clip(vh * 0.82 + 0.12 + micro, 0.0, 1.0)
    lit = shade_pbr_painterly(alb_mix, h_full, normal_strength=6.8, ao_strength=0.80,
                              spec_power=34.0, spec_intensity=0.45, spec_mask=0.25 + 0.75 * imask,
                              edge_wear_strength=0.24, painterly_seed=62, saturation_boost=1.18)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_wood_door.png"))

    # 7. wall_sandstone_carved
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_sandstone_carved_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "wall_sandstone_carved_h.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=6.0, freq=9, seed=71)
    vh = gaussian_filter(vh, sigma=2.0, mode='wrap')
    f, fis, pit = stone_micro(7, 0.20)
    strata = periodic_fbm(S, S, base_freq=6, octaves=5, seed=72, aniso_x=0.5, aniso_y=2.2)
    alb = alb * (0.74 + 0.34 * f[..., None] + 0.16 * strata[..., None]) * (1.0 - 0.28 * fis[..., None])
    h_full = np.clip(vh * 0.78 + 0.15 + pit + (strata - 0.5) * 0.08, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.2, ao_strength=0.78,
                              spec_intensity=0.20, edge_wear_strength=0.22,
                              key_color=(1.15, 1.05, 0.88), painterly_seed=73, saturation_boost=1.16)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_sandstone_carved.png"))

    # 8. wall_cobble_dark
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_cobble_dark_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "wall_cobble_dark_h.png"))
    em_rgb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_cobble_dark_m.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=6.5, freq=10, seed=80)
    vh = gaussian_filter(vh, sigma=2.0, mode='wrap')
    f, fis, pit = stone_micro(8, 0.22)
    alb = alb * (0.72 + 0.48 * f[..., None]) * (1.0 - 0.22 * fis[..., None])
    h_full = np.clip(vh * 0.78 + 0.16 + pit, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.8, ao_strength=0.84,
                              spec_intensity=0.30, emissive_rgb=em_rgb * 1.15,
                              edge_wear_strength=0.24, painterly_seed=81, saturation_boost=1.20)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_cobble_dark.png"))

    # 9. flat_diamond_slate
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_diamond_slate_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "flat_diamond_slate_h.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=7.5, freq=10, seed=90)
    vh = gaussian_filter(vh, sigma=2.2, mode='wrap')
    f, fis, pit = stone_micro(9, 0.20)
    alb = alb * (0.72 + 0.48 * f[..., None]) * (1.0 - 0.26 * fis[..., None])
    h_full = np.clip(vh * 0.78 + 0.15 + pit, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.8, ao_strength=0.84,
                              spec_intensity=0.26, edge_wear_strength=0.24, painterly_seed=91)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_diamond_slate.png"))

    # 10. flat_stone_bricks
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_stone_bricks_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "flat_stone_bricks_h.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=9.0, freq=9, seed=100)
    vh = gaussian_filter(vh, sigma=2.2, mode='wrap')
    f, fis, pit = stone_micro(10, 0.22)
    alb = alb * (0.72 + 0.48 * f[..., None]) * (1.0 - 0.28 * fis[..., None])
    h_full = np.clip(vh * 0.78 + 0.15 + pit, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.4, ao_strength=0.82,
                              spec_intensity=0.22, edge_wear_strength=0.22, painterly_seed=100)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_stone_bricks.png"))

    # 11. flat_sandstone_diamond
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_sandstone_diamond_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "flat_sandstone_diamond_h.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=10.0, freq=8, seed=110)
    vh = gaussian_filter(vh, sigma=2.2, mode='wrap')
    f, fis, pit = stone_micro(11, 0.24)
    alb = alb * (0.72 + 0.46 * f[..., None]) * (1.0 - 0.30 * fis[..., None])
    h_full = np.clip(vh * 0.78 + 0.16 + pit, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.6, ao_strength=0.78,
                              spec_intensity=0.20, edge_wear_strength=0.24,
                              key_color=(1.15, 1.05, 0.88), painterly_seed=111, saturation_boost=1.18)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_sandstone_diamond.png"))

    # 12. flat_iron_grate
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_iron_grate_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "flat_iron_grate_h.png")), sigma=1.6, mode='wrap')
    gmask = load_gray_float(os.path.join(TMP_DIR, "flat_iron_grate_m.png"))
    rust = np.clip(periodic_fbm(S, S, base_freq=9, octaves=5, seed=121) - 0.56, 0.0, 1.0) * 2.2
    rust_col = np.array([0.52, 0.23, 0.08], dtype=np.float32)[None, None, :]
    alb = alb * (0.76 + 0.42 * hammer[..., None])
    alb = alb * (1.0 - 0.50 * rust[..., None] * gmask[..., None]) + rust_col * (0.50 * rust[..., None] * gmask[..., None])
    h_full = np.clip(vh * 0.85 + 0.10 + (hammer - 0.5) * 0.08 * gmask, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.5, ao_strength=0.82,
                              spec_power=38.0, spec_intensity=0.52, spec_mask=gmask,
                              edge_wear_strength=0.26, painterly_seed=122, saturation_boost=1.15)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_iron_grate.png"))

    items = [
        ("wall_stone_ashlar", os.path.join(OUT_DIR, "wall_stone_ashlar.png")),
        ("wall_timber_plaster", os.path.join(OUT_DIR, "wall_timber_plaster.png")),
        ("wall_mossy_stone", os.path.join(OUT_DIR, "wall_mossy_stone.png")),
        ("wall_iron_rivets", os.path.join(OUT_DIR, "wall_iron_rivets.png")),
        ("wall_iron_trident", os.path.join(OUT_DIR, "wall_iron_trident.png")),
        ("wall_wood_door", os.path.join(OUT_DIR, "wall_wood_door.png")),
        ("wall_sandstone_carved", os.path.join(OUT_DIR, "wall_sandstone_carved.png")),
        ("wall_cobble_dark", os.path.join(OUT_DIR, "wall_cobble_dark.png")),
        ("flat_diamond_slate", os.path.join(OUT_DIR, "flat_diamond_slate.png")),
        ("flat_stone_bricks", os.path.join(OUT_DIR, "flat_stone_bricks.png")),
        ("flat_sandstone_diamond", os.path.join(OUT_DIR, "flat_sandstone_diamond.png")),
        ("flat_iron_grate", os.path.join(OUT_DIR, "flat_iron_grate.png")),
    ]
    make_contact_sheet(
        items,
        os.path.join(PREV_DIR, "01_stone_masonry_sheet.png"),
        cols=4, thumb=256,
        title="FORSAKEN KINGDOM | MBSE CG TEXTURE FOUNDRY - BATCH 1 (CORE MASONRY, IRON, TIMBER & FLATS, 512x512)"
    )
    print("Batch 1 refined & contact sheet updated!")


if __name__ == "__main__":
    jobs = build_batch1_svgs()
    rasterize_jobs(jobs)
    shade_batch1()
