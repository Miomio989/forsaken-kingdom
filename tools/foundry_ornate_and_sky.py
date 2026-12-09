"""
MBSE Texture Foundry - Batch 2: Ornate Banners, Stained Glass Cathedral Windows,
Sculptural Gothic Reliefs, Portcullis, Imperial Flats, Magma, Cobalt Water & Storm Skybox.
All textures built from scratch via SVG 2.0 vector blueprints + multi-pass MBSE CG Shader.
"""
import json, math, os, subprocess, sys
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from cg_shader import (
    periodic_fbm, periodic_worley, ridged_fbm, wood_fiber_field,
    domain_warp, shade_pbr_painterly, load_rgba_float, load_gray_float,
    save_512_texture, make_contact_sheet
)
from foundry_core_masonry import svg_wrap, add_wrapped_rect, chip_stone_pair

VEC_DIR = os.path.join(ROOT, "dev_assets", "vectors")
TMP_DIR = os.path.join(ROOT, ".tmp_raster")
OUT_DIR = os.path.join(ROOT, "assets", "textures")
PREV_DIR = os.path.join(ROOT, "visual-preview")
S = 1024


def svg_wrap_rect(body: str, bg: str = "#16171c", w: int = S, h: int = S, defs: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}"><defs>{defs}</defs>'
        + (f'<rect width="{w}" height="{h}" fill="{bg}"/>' if bg != "none" else "")
        + f'{body}</svg>'
    )


def stone_wall_backdrop(a: list, h: list, seed: int = 10, tint_hex=("#4d5056", "#44474e", "#55585e", "#494c52")):
    rows = [
        (0, 170, [0, 320, 680]),
        (170, 172, [150, 500, 840]),
        (342, 170, [40, 380, 720]),
        (512, 170, [200, 540, 870]),
        (682, 172, [70, 410, 750]),
        (854, 170, [160, 510, 840]),
    ]
    idx = 0
    for y, rh, xs in rows:
        for j in range(len(xs)):
            x0 = xs[j]
            x1 = xs[j + 1] if j + 1 < len(xs) else xs[0] + S
            bw, bh = x1 - x0 - 14, rh - 14
            add_wrapped_rect(a, x0 + 7, y + 7, bw, bh, tint_hex[(idx + seed) % len(tint_hex)], rx=8)
            add_wrapped_rect(h, x0 + 7, y + 7, bw, bh, "#848484", rx=8)
            add_wrapped_rect(h, x0 + 22, y + 22, max(10, bw - 30), max(10, bh - 30), "#c8c8c8", rx=6)
            idx += 1


def ornate_trident_svg(cx: float, cy: float, scale: float, fill: str, stroke: str) -> str:
    return (
        f'<g transform="translate({cx},{cy}) scale({scale})" stroke="{stroke}" stroke-width="8" stroke-linejoin="round">'
        f'<path d="M0 -138 L30 -82 L14 -82 L14 68 L62 68 L62 94 L14 94 L14 146 L-14 146 L-14 94 L-62 94 L-62 68 L-14 68 L-14 -82 L-30 -82 Z" fill="{fill}"/>'
        f'<path d="M-98 -106 L-64 -68 L-80 -64 C-80 -4, -52 24, -14 24 L-14 54 C-74 54, -112 12, -112 -64 L-126 -68 Z" fill="{fill}"/>'
        f'<path d="M98 -106 L126 -68 L112 -64 C112 12, 74 54, 14 54 L14 24 C52 24, 80 -4, 80 -64 L64 -68 Z" fill="{fill}"/>'
        f'</g>'
    )


def build_batch2_svgs():
    jobs = []

    def reg(name: str, albedo_svg: str, height_svg: str, mask_svg: str | None = None, width: int = S):
        a_svg = os.path.join(VEC_DIR, f"{name}.svg")
        h_svg = os.path.join(TMP_DIR, f"{name}_h.svg")
        with open(a_svg, "w", encoding="utf-8") as f:
            f.write(albedo_svg)
        with open(h_svg, "w", encoding="utf-8") as f:
            f.write(height_svg)
        jobs.append({"svg": a_svg, "png": os.path.join(TMP_DIR, f"{name}_a.png"), "width": width})
        jobs.append({"svg": h_svg, "png": os.path.join(TMP_DIR, f"{name}_h.png"), "width": width})
        if mask_svg is not None:
            m_svg = os.path.join(TMP_DIR, f"{name}_m.svg")
            with open(m_svg, "w", encoding="utf-8") as f:
                f.write(mask_svg)
            jobs.append({"svg": m_svg, "png": os.path.join(TMP_DIR, f"{name}_m.png"), "width": width})

    # ------------------------------------------------------------------
    # 13 & 14. wall_banner_crimson & wall_banner_cobalt
    # ------------------------------------------------------------------
    for bname, primary, dark_p, accent, trim in [
        ("wall_banner_crimson", "#b51218", "#6b060a", "#f2b824", "#e4a41e"),
        ("wall_banner_cobalt",  "#142cb8", "#0a1562", "#e8222a", "#ebb42c"),
    ]:
        a, h, m = [], [], []
        stone_wall_backdrop(a, h, seed=13 if "crimson" in bname else 14)
        # Shadow cast by banner onto stone wall
        a.append('<path d="M 244 82 L 796 82 L 796 760 L 520 946 L 244 760 Z" fill="#09090c" opacity="0.62"/>')
        # Forged iron & brass banner crossbar + finials
        a.append('<rect x="170" y="54" width="684" height="36" rx="14" fill="#3b3e47" stroke="#181a20" stroke-width="6"/>')
        a.append('<circle cx="176" cy="72" r="28" fill="#d9a12b" stroke="#5c3e08" stroke-width="6"/>')
        a.append('<circle cx="848" cy="72" r="28" fill="#d9a12b" stroke="#5c3e08" stroke-width="6"/>')
        h.append('<rect x="170" y="54" width="684" height="36" rx="14" fill="#f0f0f0"/>')
        h.append('<circle cx="176" cy="72" r="28" fill="#ffffff"/>')
        h.append('<circle cx="848" cy="72" r="28" fill="#ffffff"/>')
        # Hanging banner body (swallowtail gothic heraldic shield shape)
        b_path = "M 236 86 L 788 86 L 788 738 L 512 918 L 236 738 Z"
        b_inner = "M 274 122 L 750 122 L 750 714 L 512 870 L 274 714 Z"
        a.append(f'<path d="{b_path}" fill="{trim}" stroke="#3e2605" stroke-width="8"/>')
        a.append(f'<path d="{b_inner}" fill="{primary}" stroke="{dark_p}" stroke-width="8"/>')
        # Vertical cloth drapery folds
        for fx in (336, 424, 512, 600, 688):
            a.append(f'<line x1="{fx}" y1="126" x2="{fx}" y2="{855 if fx==512 else 745}" stroke="{dark_p}" stroke-width="18" opacity="0.42"/>')
        # Gold embroidery corner knots & lower tassel border
        a.append(f'<path d="M 294 142 L 730 142 L 730 702 L 512 842 L 294 702 Z" fill="none" stroke="{trim}" stroke-width="10" stroke-dasharray="26 12"/>')
        # Ornate gilded emblem at center
        a.append(ornate_trident_svg(512, 468, 1.52, accent, "#502804"))
        # Decorative golden diamond halo behind trident
        a.append(f'<polygon points="512,216 676,468 512,720 348,468" fill="none" stroke="{trim}" stroke-width="12" opacity="0.88"/>')

        h.append(f'<path d="{b_path}" fill="#dadada"/>')
        h.append(f'<path d="{b_inner}" fill="#cccccc"/>')
        # Cloth wave ridges in heightmap!
        for fx in (336, 424, 512, 600, 688):
            h.append(f'<line x1="{fx}" y1="126" x2="{fx}" y2="{855 if fx==512 else 745}" stroke="#a0a0a0" stroke-width="26"/>')
            h.append(f'<line x1="{fx+26}" y1="126" x2="{fx+26}" y2="{845 if fx==512 else 735}" stroke="#e4e4e4" stroke-width="22"/>')
        h.append(ornate_trident_svg(512, 468, 1.52, "#ffffff", "#b8b8b8"))
        # Mask: white = banner fabric/gold, black = stone wall
        m.append(f'<path d="{b_path}" fill="#ffffff"/>')
        reg(bname, svg_wrap("".join(a), "#14161a"), svg_wrap("".join(h), "#0e0e0e"),
            svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 15. wall_stained_glass_arch — Luminous Jewel-Toned Cathedral Stained Glass
    # (Inspired by walls.png Sec 1 Row 5 Col 7 & Sec 2 Row 3 Col 8)
    # ------------------------------------------------------------------
    defs15 = """
    <radialGradient id="sg_glow" cx="50%" cy="46%" r="54%">
      <stop offset="0%" stop-color="#fff099"/>
      <stop offset="35%" stop-color="#ff3060"/>
      <stop offset="72%" stop-color="#6b18cc"/>
      <stop offset="100%" stop-color="#1432cc"/>
    </radialGradient>
    """
    a, h, m = [], [], []
    # Stone gothic arch border framing the window
    a.append('<rect width="1024" height="1024" fill="#2c2f36"/>')
    h.append('<rect width="1024" height="1024" fill="#c8c8c8"/>')
    # Pointed Gothic lancet outer frame
    arch_path = "M 76 980 L 76 420 Q 76 110 512 48 Q 948 110 948 420 L 948 980 Z"
    a.append(f'<path d="{arch_path}" fill="#141620" stroke="#525662" stroke-width="24"/>')
    h.append(f'<path d="{arch_path}" fill="#3a3a3a" stroke="#e4e4e4" stroke-width="24"/>')
    # Luminous stained glass interior mosaic
    glass_clip = f'<clipPath id="archClip"><path d="{arch_path}"/></clipPath>'
    mosaic = ['<g clip-path="url(#archClip)">']
    # Vibrant checkered & geometric stained glass border columns (ruby, cobalt, emerald, amber, violet)
    pal = ["#e6182c", "#1a4aff", "#14b848", "#f7b514", "#9e1ee6", "#ff5214"]
    tile = 64
    for gy in range(0, 1024, tile):
        for gx in range(0, 1024, tile):
            col = pal[(gx // tile * 3 + gy // tile * 5) % len(pal)]
            mosaic.append(f'<rect x="{gx}" y="{gy}" width="{tile}" height="{tile}" fill="{col}" stroke="#121216" stroke-width="7"/>')
    # Gothic pointed inner tracery bands
    mosaic.append('<path d="M 164 950 L 164 435 Q 164 195 512 132 Q 860 195 860 435 L 860 950 Z" fill="#1838d8" stroke="#101014" stroke-width="14"/>')
    # Radiant rose sunburst rays behind central sovereign medallion
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        x2 = 512 + math.cos(rad) * 440
        y2 = 460 + math.sin(rad) * 440
        rcol = "#ff2048" if (deg // 15) % 2 == 0 else "#f7b212"
        mosaic.append(f'<path d="M512 460 L{x2:.1f} {y2:.1f} L{512+math.cos(rad+0.26)*440:.1f} {460+math.sin(rad+0.26)*440:.1f} Z" fill="{rcol}" stroke="#111116" stroke-width="8"/>')
    # Glowing emerald & cobalt diamond spandrels in lower nave
    mosaic.append('<polygon points="512,620 790,790 512,960 234,790" fill="#16b84a" stroke="#111116" stroke-width="12"/>')
    mosaic.append('<polygon points="512,670 710,790 512,910 314,790" fill="#1e54ff" stroke="#111116" stroke-width="10"/>')
    mosaic.append('<polygon points="512,720 630,790 512,860 394,790" fill="#f7c41c" stroke="#111116" stroke-width="10"/>')
    # Central concentric Gothic rose medallion
    mosaic.append('<circle cx="512" cy="450" r="245" fill="url(#sg_glow)" stroke="#121218" stroke-width="16"/>')
    mosaic.append('<circle cx="512" cy="450" r="196" fill="none" stroke="#121218" stroke-width="10"/>')
    mosaic.append('<circle cx="512" cy="450" r="142" fill="#8e18d4" stroke="#121218" stroke-width="10"/>')
    # Radiant ruby & gold Trident Sacred Emblem inside the rose!
    mosaic.append(ornate_trident_svg(512, 452, 1.02, "#ffdf36", "#141018"))
    # Heavy stone gothic mullions & leaded framework
    mosaic.append('<line x1="512" y1="48" x2="512" y2="980" stroke="#111218" stroke-width="14"/>')
    mosaic.append('<line x1="76" y1="680" x2="948" y2="680" stroke="#111218" stroke-width="14"/>')
    mosaic.append('</g>')
    a.append("".join(mosaic))
    # Height: lead cames slightly raised, glass smooth recessed, outer stone high
    h.append(f'<path d="{arch_path}" fill="#484848"/>')
    h.append('<circle cx="512" cy="450" r="245" fill="none" stroke="#b8b8b8" stroke-width="16"/>')
    h.append('<line x1="512" y1="48" x2="512" y2="980" stroke="#b8b8b8" stroke-width="14"/>')
    h.append('<line x1="76" y1="680" x2="948" y2="680" stroke="#b8b8b8" stroke-width="14"/>')
    # Mask: white = illuminated stained glass interior
    m.append(f'<path d="{arch_path}" fill="#ffffff"/>')
    reg("wall_stained_glass_arch",
        svg_wrap("".join(a), "#2a2d34", defs=defs15 + glass_clip),
        svg_wrap("".join(h), "#c8c8c8"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 16. wall_stained_glass_eye — All-Seeing Mystic Eye & Crimson Robed Mage Stained Glass
    # (Faithfully capturing walls.png Sec 2 Row 3 Col 7!)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    a.append('<rect width="1024" height="1024" fill="#181a22"/>')
    h.append('<rect width="1024" height="1024" fill="#b8b8b8"/>')
    # Outer mosaic stained-glass frame
    frame_pal = ["#9c1ee0", "#f2b816", "#18a846", "#1a4aff", "#e01a32"]
    for i in range(16):
        c1 = frame_pal[i % len(frame_pal)]
        c2 = frame_pal[(i + 2) % len(frame_pal)]
        a.append(f'<rect x="16" y="{i*64}" width="72" height="64" fill="{c1}" stroke="#0e0e14" stroke-width="7"/>')
        a.append(f'<rect x="936" y="{i*64}" width="72" height="64" fill="{c2}" stroke="#0e0e14" stroke-width="7"/>')
        a.append(f'<rect x="{i*64}" y="944" width="64" height="68" fill="{c1}" stroke="#0e0e14" stroke-width="7"/>')
    # Glowing deep emerald & violet cathedral interior background
    a.append('<rect x="88" y="24" width="848" height="920" fill="#1b3cc4" stroke="#0d0d12" stroke-width="12"/>')
    # Emerald side lancet panels
    a.append('<path d="M 96 936 L 96 290 Q 220 220 330 290 L 330 936 Z" fill="#159e3c" stroke="#0e0e14" stroke-width="12"/>')
    a.append('<path d="M 694 936 L 694 290 Q 804 220 928 290 L 928 936 Z" fill="#159e3c" stroke="#0e0e14" stroke-width="12"/>')
    # Diagonal leaded emerald diamond cuts
    for dy in range(320, 920, 96):
        a.append(f'<line x1="96" y1="{dy}" x2="330" y2="{dy+70}" stroke="#0e0e14" stroke-width="7"/>')
        a.append(f'<line x1="330" y1="{dy}" x2="96" y2="{dy+70}" stroke="#0e0e14" stroke-width="7"/>')
        a.append(f'<line x1="694" y1="{dy}" x2="928" y2="{dy+70}" stroke="#0e0e14" stroke-width="7"/>')
        a.append(f'<line x1="928" y1="{dy}" x2="694" y2="{dy+70}" stroke="#0e0e14" stroke-width="7"/>')
    # Central violet/cobalt mandorla aura
    a.append('<ellipse cx="512" cy="590" rx="228" ry="320" fill="#7c16c8" stroke="#0e0e14" stroke-width="12"/>')
    # Outstretched Crimson-Robed Sovereign / Arcane Figure (walls.png Sec 2 Row 3 Col 7)
    a.append('<path d="M 512 370 L 390 480 L 145 535 L 175 615 L 385 570 L 350 920 L 674 920 L 639 570 L 849 615 L 879 535 L 634 480 Z" fill="#d91622" stroke="#0e0e14" stroke-width="12"/>')
    # Gold collar, stole & sash trim on crimson robes
    a.append('<path d="M 464 410 L 560 410 L 538 920 L 486 920 Z" fill="#f5b818" stroke="#0e0e14" stroke-width="9"/>')
    a.append('<path d="M 380 485 L 644 485 L 624 548 L 400 548 Z" fill="#f5b818" stroke="#0e0e14" stroke-width="9"/>')
    # Hooded head & glowing golden eyes
    a.append('<path d="M 436 420 Q 512 266 588 420 Z" fill="#9c0e18" stroke="#0e0e14" stroke-width="10"/>')
    a.append('<ellipse cx="512" cy="390" rx="44" ry="50" fill="#1a1018" stroke="#0e0e14" stroke-width="8"/>')
    a.append('<circle cx="494" cy="388" r="10" fill="#ffe44d"/><circle cx="530" cy="388" r="10" fill="#ffe44d"/>')
    # Crown: Radiant All-Seeing Golden Mystic Eye at top!
    a.append('<path d="M 164 166 Q 512 -18 860 166 Q 512 346 164 166 Z" fill="#f5c018" stroke="#0e0e14" stroke-width="14"/>')
    a.append('<path d="M 244 166 Q 512 42 780 166 Q 512 290 244 166 Z" fill="#fff2a8" stroke="#0e0e14" stroke-width="10"/>')
    a.append('<circle cx="512" cy="166" r="88" fill="#1c4eff" stroke="#0e0e14" stroke-width="12"/>')
    a.append('<circle cx="512" cy="166" r="46" fill="#101222" stroke="#ffe055" stroke-width="8"/>')
    a.append('<circle cx="530" cy="148" r="14" fill="#ffffff"/>')
    h.append('<rect x="88" y="24" width="848" height="920" fill="#4c4c4c"/>')
    h.append('<path d="M 164 166 Q 512 -18 860 166 Q 512 346 164 166 Z" fill="none" stroke="#c8c8c8" stroke-width="14"/>')
    m.append('<rect x="16" y="16" width="992" height="992" fill="#ffffff"/>')
    reg("wall_stained_glass_eye", svg_wrap("".join(a), "#14161e"), svg_wrap("".join(h), "#b8b8b8"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 17. wall_green_temple — Moss-jade temple stone + carved gargoyle cornice + bronze trident diamond
    # (Matching walls.png Sec 2 Row 3 Col 3-5!)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    stone_wall_backdrop(a, h, seed=17, tint_hex=("#3e4d3b", "#354434", "#455541", "#3a4838"))
    # Sculpted menacing stone gargoyle visage along the top cornice
    a.append('<path d="M 180 0 L 844 0 L 760 156 L 640 218 L 512 246 L 384 218 L 264 156 Z" fill="#465642" stroke="#1b2419" stroke-width="10"/>')
    # Horns, glaring brow ridges & fanged maw
    a.append('<path d="M 280 28 C 230 96, 286 156, 378 164 L 348 110 C 318 84, 336 46, 366 28 Z" fill="#596b54" stroke="#1e271c" stroke-width="8"/>')
    a.append('<path d="M 744 28 C 794 96, 738 156, 646 164 L 676 110 C 706 84, 688 46, 658 28 Z" fill="#596b54" stroke="#1e271c" stroke-width="8"/>')
    a.append('<polygon points="410,92 486,118 432,140" fill="#182116"/>')
    a.append('<polygon points="614,92 538,118 592,140" fill="#182116"/>')
    a.append('<path d="M 432 184 Q 512 222 592 184 L 570 162 Q 512 182 454 162 Z" fill="#182116"/>')
    h.append('<path d="M 180 0 L 844 0 L 760 156 L 640 218 L 512 246 L 384 218 L 264 156 Z" fill="#e0e0e0"/>')
    h.append('<polygon points="410,92 486,118 432,140" fill="#242424"/>')
    h.append('<polygon points="614,92 538,118 592,140" fill="#242424"/>')
    # Central recessed diamond bronze-gold trident medallion
    a.append('<polygon points="512,356 692,536 512,716 332,536" fill="#2c382a" stroke="#5c6e56" stroke-width="14"/>')
    a.append('<polygon points="512,396 652,536 512,676 372,536" fill="#212c20" stroke="#141c13" stroke-width="8"/>')
    a.append(ornate_trident_svg(512, 536, 0.72, "#e8921c", "#4d2804"))
    h.append('<polygon points="512,356 692,536 512,716 332,536" fill="#e6e6e6"/>')
    h.append('<polygon points="512,396 652,536 512,676 372,536" fill="#404040"/>')
    h.append(ornate_trident_svg(512, 536, 0.72, "#ffffff", "#909090"))
    m.append(ornate_trident_svg(512, 536, 0.72, "#ff9920", "#552200"))
    reg("wall_green_temple", svg_wrap("".join(a), "#131912"), svg_wrap("".join(h), "#0e0e0e"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 18. wall_obsidian_skull — Infernal dark basalt skull & blazing iron furnace shrine
    # (Matching walls.png Sec 1 Row 5 Col 5!)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    a.append('<rect width="1024" height="1024" fill="#262830"/>')
    # Gothic iron-ribbed arch framing + side rivets
    for bx in (0, 884):
        a.append(f'<rect x="{bx}" y="0" width="140" height="1024" fill="#32353f" stroke="#12141a" stroke-width="8"/>')
        h.append(f'<rect x="{bx}" y="0" width="140" height="1024" fill="#d0d0d0"/>')
        for ry in range(70, 990, 140):
            a.append(f'<circle cx="{bx+70}" cy="{ry}" r="16" fill="#5e6472" stroke="#14161c" stroke-width="5"/>')
            h.append(f'<circle cx="{bx+70}" cy="{ry}" r="16" fill="#ffffff"/>')
    # Sweeping gothic demon-ribbed arch framing the furnace
    a.append('<path d="M 164 880 L 164 360 Q 164 90 512 72 Q 860 90 860 360 L 860 880 Z" fill="#181920" stroke="#4f5462" stroke-width="22"/>')
    h.append('<path d="M 164 880 L 164 360 Q 164 90 512 72 Q 860 90 860 360 L 860 880 Z" fill="#323232" stroke="#e4e4e4" stroke-width="22"/>')
    # Blazing furnace cavity behind iron grate bars
    a.append('<rect x="332" y="420" width="360" height="390" rx="22" fill="#c93608"/>')
    a.append('<rect x="366" y="454" width="292" height="322" rx="14" fill="#ff7c14"/>')
    a.append('<rect x="412" y="494" width="200" height="242" rx="10" fill="#ffdb52"/>')
    m.append('<rect x="332" y="420" width="360" height="390" rx="22" fill="#c42c00"/>')
    m.append('<rect x="366" y="454" width="292" height="322" rx="14" fill="#ff7610"/>')
    m.append('<rect x="412" y="494" width="200" height="242" rx="10" fill="#ffe866"/>')
    # Iron furnace bars over the blaze
    for gx in range(368, 668, 58):
        a.append(f'<rect x="{gx}" y="416" width="20" height="398" fill="#282b33" stroke="#101216" stroke-width="4"/>')
        h.append(f'<rect x="{gx}" y="416" width="20" height="398" fill="#e0e0e0"/>')
        m.append(f'<rect x="{gx}" y="416" width="20" height="398" fill="#000000"/>')
    for gy in (510, 620, 730):
        a.append(f'<rect x="328" y="{gy}" width="368" height="22" fill="#2c3039"/>')
        h.append(f'<rect x="328" y="{gy}" width="368" height="22" fill="#e8e8e8"/>')
        m.append(f'<rect x="328" y="{gy}" width="368" height="22" fill="#000000"/>')
    # Sculpted horned skull crowning the furnace
    a.append('<path d="M 350 260 C 260 190, 265 92, 342 84 C 312 130, 326 176, 396 200 Z" fill="#525765" stroke="#14161c" stroke-width="8"/>')
    a.append('<path d="M 674 260 C 764 190, 759 92, 682 84 C 712 130, 698 176, 628 200 Z" fill="#525765" stroke="#14161c" stroke-width="8"/>')
    a.append('<path d="M 412 246 C 412 140, 612 140, 612 246 C 612 308, 578 338, 566 392 L 458 392 C 446 338, 412 308, 412 246 Z" fill="#646a7a" stroke="#14161c" stroke-width="10"/>')
    a.append('<ellipse cx="468" cy="264" rx="28" ry="24" fill="#120608"/><ellipse cx="556" cy="264" rx="28" ry="24" fill="#120608"/>')
    a.append('<circle cx="468" cy="264" r="10" fill="#ff5410"/><circle cx="556" cy="264" r="10" fill="#ff5410"/>')
    a.append('<polygon points="512,290 528,334 496,334" fill="#14161c"/>')
    for tx in range(472, 560, 20):
        a.append(f'<rect x="{tx}" y="352" width="14" height="36" rx="3" fill="#8d93a3" stroke="#16181f" stroke-width="3"/>')
    h.append('<path d="M 412 246 C 412 140, 612 140, 612 246 C 612 308, 578 338, 566 392 L 458 392 C 446 338, 412 308, 412 246 Z" fill="#f4f4f4"/>')
    m.append('<circle cx="468" cy="264" r="12" fill="#ff6614"/><circle cx="556" cy="264" r="12" fill="#ff6614"/>')
    # Bottom cobalt rune diamond
    a.append('<polygon points="512,846 576,912 512,978 448,912" fill="#1c3ce0" stroke="#586070" stroke-width="10"/>')
    m.append('<polygon points="512,866 556,912 512,958 468,912" fill="#2458ff"/>')
    reg("wall_obsidian_skull", svg_wrap("".join(a), "#1a1c22"), svg_wrap("".join(h), "#262626"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 19. wall_gargoyle_relief — Pale limestone coiled-serpents & crimson-eyed skull relief
    # (Faithfully capturing walls.png Sec 1 Row 5 Col 3!)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    a.append('<rect width="1024" height="1024" fill="#82807a"/>')
    # Outer limestone frame + lower frieze bar
    a.append('<rect x="18" y="18" width="988" height="726" rx="10" fill="#686660" stroke="#9e9c95" stroke-width="18"/>')
    a.append('<rect x="58" y="58" width="908" height="646" rx="8" fill="#54534e" stroke="#363532" stroke-width="10"/>')
    h.append('<rect x="18" y="18" width="988" height="726" rx="10" fill="#b4b4b4"/>')
    h.append('<rect x="58" y="58" width="908" height="646" rx="8" fill="#525252"/>')
    # Two symmetrical coiling stone serpents/dragons framing the giant skull
    serp_l = "M 390 612 C 180 612, 120 490, 148 340 C 172 222, 272 170, 344 226 C 288 260, 266 340, 294 426 C 320 492, 378 518, 434 518 Z"
    serp_r = "M 634 612 C 844 612, 904 490, 876 340 C 852 222, 752 170, 680 226 C 736 260, 758 340, 730 426 C 704 492, 646 518, 590 518 Z"
    for sp in (serp_l, serp_r):
        a.append(f'<path d="{sp}" fill="#a4a29a" stroke="#383733" stroke-width="12"/>')
        h.append(f'<path d="{sp}" fill="#ececec"/>')
    # Giant monumental central limestone skull
    skull_p = "M 358 310 C 358 136, 666 136, 666 310 C 666 404, 616 448, 598 548 L 426 548 C 408 448, 358 404, 358 310 Z"
    a.append(f'<path d="{skull_p}" fill="#bebcb4" stroke="#32312e" stroke-width="12"/>')
    h.append(f'<path d="{skull_p}" fill="#ffffff"/>')
    # Deep brow, crimson glowing eye sockets, nasal cavity & carved teeth
    a.append('<ellipse cx="446" cy="340" rx="44" ry="38" fill="#180a0c"/><ellipse cx="578" cy="340" rx="44" ry="38" fill="#180a0c"/>')
    a.append('<circle cx="446" cy="342" r="18" fill="#ff1e24"/><circle cx="578" cy="342" r="18" fill="#ff1e24"/>')
    a.append('<polygon points="512,382 540,452 484,452" fill="#22211e"/>')
    for tx in range(442, 586, 28):
        a.append(f'<rect x="{tx}" y="484" width="22" height="58" rx="4" fill="#d0cec6" stroke="#2f2e2b" stroke-width="5"/>')
    h.append('<ellipse cx="446" cy="340" rx="44" ry="38" fill="#202020"/><ellipse cx="578" cy="340" rx="44" ry="38" fill="#202020"/>')
    m.append('<circle cx="446" cy="342" r="22" fill="#ff1820"/><circle cx="578" cy="342" r="22" fill="#ff1820"/>')
    # Lower frieze row of 5 carved skulls!
    a.append('<rect x="0" y="758" width="1024" height="266" fill="#4f4e49" stroke="#9e9c95" stroke-width="12"/>')
    h.append('<rect x="0" y="758" width="1024" height="266" fill="#707070"/>')
    for sx in (110, 310, 512, 714, 914):
        a.append(f'<ellipse cx="{sx}" cy="874" rx="58" ry="68" fill="#b4b2aa" stroke="#2c2b28" stroke-width="8"/>')
        a.append(f'<rect x="{sx-34}" y="914" width="68" height="44" rx="8" fill="#aca9a1" stroke="#2c2b28" stroke-width="6"/>')
        a.append(f'<circle cx="{sx-22}" cy="868" r="14" fill="#1b1a18"/><circle cx="{sx+22}" cy="868" r="14" fill="#1b1a18"/>')
        h.append(f'<ellipse cx="{sx}" cy="874" rx="58" ry="68" fill="#f0f0f0"/>')
    reg("wall_gargoyle_relief", svg_wrap("".join(a), "#42413d"), svg_wrap("".join(h), "#404040"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 20. wall_guardian_statue — Gothic arched stone alcove with hooded robed guardian statue
    # (Matching walls.png Sec 1 Row 2 Col 5-6!)
    # ------------------------------------------------------------------
    a, h = [], []
    a.append('<rect width="1024" height="1024" fill="#3a3d42"/>')
    # Deep pointed cathedral stone niche
    a.append('<path d="M 118 980 L 118 330 Q 118 74 512 44 Q 906 74 906 330 L 906 980 Z" fill="#15161a" stroke="#62666e" stroke-width="26"/>')
    h.append('<rect width="1024" height="1024" fill="#d8d8d8"/>')
    h.append('<path d="M 118 980 L 118 330 Q 118 74 512 44 Q 906 74 906 330 L 906 980 Z" fill="#181818" stroke="#ececec" stroke-width="26"/>')
    # Stone pedestal
    a.append('<rect x="200" y="886" width="624" height="114" rx="8" fill="#5e6168" stroke="#25272c" stroke-width="10"/>')
    h.append('<rect x="200" y="886" width="624" height="114" rx="8" fill="#d6d6d6"/>')
    # Sculpted hooded stone robe & wide draped sleeves
    robe = "M 512 132 C 624 132, 682 224, 668 320 C 760 368, 804 494, 782 652 L 690 676 L 732 886 L 292 886 L 334 676 L 242 652 C 220 494, 264 368, 356 320 C 342 224, 400 132, 512 132 Z"
    a.append(f'<path d="{robe}" fill="#7c8088" stroke="#26282e" stroke-width="12"/>')
    h.append(f'<path d="{robe}" fill="#e6e6e6"/>')
    # Deep cowl shadow hood + serene stone brow
    a.append('<path d="M 418 286 C 418 176, 606 176, 606 286 C 580 350, 444 350, 418 286 Z" fill="#1b1d22" stroke="#5a5e66" stroke-width="10"/>')
    h.append('<path d="M 418 286 C 418 176, 606 176, 606 286 C 580 350, 444 350, 418 286 Z" fill="#323232"/>')
    # Vertical sculpted drapery folds on robe
    for fx, sw in [(364, 18), (430, 22), (512, 26), (594, 22), (660, 18)]:
        a.append(f'<path d="M {fx} 420 Q {fx + (fx-512)*0.12:.0f} 660 {fx + (fx-512)*0.2:.0f} 882" fill="none" stroke="#484b52" stroke-width="{sw}"/>')
        h.append(f'<path d="M {fx} 420 Q {fx + (fx-512)*0.12:.0f} 660 {fx + (fx-512)*0.2:.0f} 882" fill="none" stroke="#949494" stroke-width="{sw}"/>')
    # Clasped stone gauntlets holding a hanging iron chain & talisman pendant!
    a.append('<ellipse cx="458" cy="516" rx="52" ry="42" fill="#8f939c" stroke="#2a2c32" stroke-width="8"/>')
    a.append('<ellipse cx="566" cy="516" rx="52" ry="42" fill="#8f939c" stroke="#2a2c32" stroke-width="8"/>')
    h.append('<ellipse cx="458" cy="516" rx="52" ry="42" fill="#ffffff"/>')
    h.append('<ellipse cx="566" cy="516" rx="52" ry="42" fill="#ffffff"/>')
    for cy in range(566, 756, 36):
        a.append(f'<ellipse cx="512" cy="{cy}" rx="16" ry="22" fill="none" stroke="#a6aab4" stroke-width="10"/>')
        h.append(f'<ellipse cx="512" cy="{cy}" rx="16" ry="22" fill="none" stroke="#ffffff" stroke-width="10"/>')
    a.append(ornate_trident_svg(512, 796, 0.44, "#9ca0aa", "#2a2c32"))
    h.append(ornate_trident_svg(512, 796, 0.44, "#ffffff", "#808080"))
    reg("wall_guardian_statue", svg_wrap("".join(a), "#2a2c32"), svg_wrap("".join(h), "#c8c8c8"))

    # ------------------------------------------------------------------
    # 21. wall_knights_relief — Monumental bas-relief of twin charging knights flanking golden trident
    # (Matching walls.png Sec 2 Row 4 Col 1! Square 1024x1024 with wide frieze composition)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    a.append('<rect width="1024" height="1024" fill="#3a453b"/>')
    a.append('<rect x="28" y="28" width="968" height="968" rx="14" fill="#2c352d" stroke="#5a685b" stroke-width="24"/>')
    a.append('<rect x="64" y="64" width="896" height="896" rx="8" fill="#252e26" stroke="#181f19" stroke-width="10"/>')
    h.append('<rect width="1024" height="1024" fill="#c8c8c8"/>')
    h.append('<rect x="64" y="64" width="896" height="896" rx="8" fill="#464646"/>')
    # Ornate dot-boss border framing the bas-relief
    for p in range(110, 930, 74):
        for bx, by in [(p, 46), (p, 978), (46, p), (978, p)]:
            a.append(f'<circle cx="{bx}" cy="{by}" r="14" fill="#6e7c6f" stroke="#222a23" stroke-width="4"/>')
            h.append(f'<circle cx="{bx}" cy="{by}" r="14" fill="#f4f4f4"/>')
    # Central glowing golden-amber Trident Crest between the charging knights
    a.append(ornate_trident_svg(512, 310, 0.92, "#f09c18", "#542a04"))
    h.append(ornate_trident_svg(512, 310, 0.92, "#ffffff", "#a0a0a0"))
    m.append(ornate_trident_svg(512, 310, 0.92, "#ff9914", "#552200"))

    # Helper to draw symmetrical rearing warhorse + armored knight relief
    def knight_relief(flip: int):
        tx = 512 if flip == -1 else 512
        sx = flip
        g = f'<g transform="translate(512,0) scale({sx},1) translate(-512,0)">'
        # Warhorse body, arching neck, mane, rearing forelegs & sweeping tail
        horse = (
            '<path d="M 118 820 C 138 690, 210 594, 304 568 C 344 504, 376 436, 434 422 '
            'C 462 440, 460 478, 428 504 C 446 544, 434 590, 466 632 L 424 654 L 386 604 '
            'C 374 676, 398 762, 436 832 L 384 844 C 350 778, 326 724, 316 686 '
            'C 256 710, 224 776, 206 844 L 154 838 C 166 774, 182 728, 200 694 '
            'C 162 724, 144 772, 118 820 Z" fill="#6e7c6f" stroke="#1c241d" stroke-width="10"/>'
        )
        # Armored rider torso, crested helm, shield & raised battle-lance/mace
        rider = (
            '<path d="M 244 576 L 260 412 L 326 412 L 344 576 Z" fill="#7c8b7d" stroke="#1c241d" stroke-width="9"/>'
            '<ellipse cx="294" cy="364" rx="34" ry="42" fill="#889889" stroke="#1c241d" stroke-width="8"/>'
            '<path d="M 294 316 C 242 296, 218 338, 204 378 C 238 370, 266 352, 294 342 Z" fill="#647265" stroke="#1c241d" stroke-width="6"/>'
            # Raised spear/scepter
            '<line x1="230" y1="220" x2="276" y2="540" stroke="#8e9e8f" stroke-width="16"/>'
            '<polygon points="222,164 246,232 208,236" fill="#a2b2a3" stroke="#1c241d" stroke-width="6"/>'
            # Kite shield
            '<path d="M 304 452 L 376 452 L 370 554 L 336 604 L 302 554 Z" fill="#606e61" stroke="#1c241d" stroke-width="8"/>'
        )
        return g + horse + rider + '</g>'

    a.append(knight_relief(1))
    a.append(knight_relief(-1))
    h.append(knight_relief(1).replace('#6e7c6f', '#e2e2e2').replace('#7c8b7d', '#efefef').replace('#889889', '#ffffff').replace('#606e61', '#dcdcdc'))
    h.append(knight_relief(-1).replace('#6e7c6f', '#e2e2e2').replace('#7c8b7d', '#efefef').replace('#889889', '#ffffff').replace('#606e61', '#dcdcdc'))
    # Carved stone ground plinth beneath hooves
    a.append('<rect x="86" y="838" width="852" height="72" rx="6" fill="#525e53" stroke="#1a211b" stroke-width="8"/>')
    h.append('<rect x="86" y="838" width="852" height="72" rx="6" fill="#d4d4d4"/>')
    reg("wall_knights_relief", svg_wrap("".join(a), "#222923"), svg_wrap("".join(h), "#404040"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 22. wall_celtic_knot_wood — Interlaced carved bronze-wood knotwork lattice
    # (Matching walls.png Sec 2 Row 1 Col 11!)
    # ------------------------------------------------------------------
    a, h = [], []
    a.append('<rect width="1024" height="1024" fill="#2c1c10"/>')
    h.append('<rect width="1024" height="1024" fill="#282828"/>')
    # Vertical side pillar rails
    for bx in (0, 924):
        a.append(f'<rect x="{bx}" y="0" width="100" height="1024" fill="#7c522c" stroke="#2a180a" stroke-width="8"/>')
        h.append(f'<rect x="{bx}" y="0" width="100" height="1024" fill="#dcdcdc"/>')
    # Interlacing Celtic S-curves & braided rings
    for cy in (256, 768):
        a.append(f'<ellipse cx="512" cy="{cy}" rx="340" ry="200" fill="none" stroke="#8f5f34" stroke-width="58"/>')
        a.append(f'<ellipse cx="512" cy="{cy}" rx="340" ry="200" fill="none" stroke="#b37c46" stroke-width="26"/>')
        a.append(f'<path d="M 100 {cy-256} C 320 {cy-120}, 704 {cy+120}, 924 {cy+256}" fill="none" stroke="#85562e" stroke-width="56"/>')
        a.append(f'<path d="M 924 {cy-256} C 704 {cy-120}, 320 {cy+120}, 100 {cy+256}" fill="none" stroke="#966336" stroke-width="56"/>')
        a.append(f'<path d="M 100 {cy-256} C 320 {cy-120}, 704 {cy+120}, 924 {cy+256}" fill="none" stroke="#bd864e" stroke-width="22"/>')
        a.append(f'<path d="M 924 {cy-256} C 704 {cy-120}, 320 {cy+120}, 100 {cy+256}" fill="none" stroke="#bd864e" stroke-width="22"/>')
        h.append(f'<ellipse cx="512" cy="{cy}" rx="340" ry="200" fill="none" stroke="#dcdcdc" stroke-width="58"/>')
        h.append(f'<path d="M 100 {cy-256} C 320 {cy-120}, 704 {cy+120}, 924 {cy+256}" fill="none" stroke="#ececec" stroke-width="56"/>')
        h.append(f'<path d="M 924 {cy-256} C 704 {cy-120}, 320 {cy+120}, 100 {cy+256}" fill="none" stroke="#ffffff" stroke-width="56"/>')
    reg("wall_celtic_knot_wood", svg_wrap("".join(a), "#26170c"), svg_wrap("".join(h), "#222222"))

    # ------------------------------------------------------------------
    # 23. wall_wood_planks — Vertical dark mahogany planks with bronze studs
    # ------------------------------------------------------------------
    a, h = [], []
    pcols = ["#4e2c14", "#583418", "#472711", "#5c371a", "#4c2b13", "#563217", "#442510", "#543016"]
    for i in range(8):
        x = i * 128
        a.append(f'<rect x="{x+4}" y="0" width="120" height="1024" fill="{pcols[i]}"/>')
        h.append(f'<rect x="{x+4}" y="0" width="120" height="1024" fill="#b8b8b8"/>')
        for sy in (96, 512, 928):
            a.append(f'<circle cx="{x+64}" cy="{sy}" r="11" fill="#82683e" stroke="#24160a" stroke-width="4"/>')
            h.append(f'<circle cx="{x+64}" cy="{sy}" r="11" fill="#ffffff"/>')
    reg("wall_wood_planks", svg_wrap("".join(a), "#1a0e06"), svg_wrap("".join(h), "#1c1c1c"))

    # ------------------------------------------------------------------
    # 24. wall_iron_portcullis — RGBA transparent gothic spiked iron grate gate!
    # ------------------------------------------------------------------
    a, h = [], []
    # Horizontal crossbars
    for gy in (180, 500, 820, 964):
        a.append(f'<rect x="0" y="{gy}" width="1024" height="46" fill="#464b56" stroke="#181a20" stroke-width="6"/>')
        a.append(f'<rect x="0" y="{gy+10}" width="1024" height="22" fill="#646a78"/>')
        h.append(f'<rect x="0" y="{gy}" width="1024" height="46" fill="#d8d8d8"/>')
    # Vertical iron spears with Gothic finial spikes
    for gx in range(64, 1024, 128):
        a.append(f'<rect x="{gx-20}" y="124" width="40" height="900" fill="#4e5460" stroke="#181a20" stroke-width="6"/>')
        a.append(f'<polygon points="{gx},14 {gx+34},132 {gx},164 {gx-34},132" fill="#6c7382" stroke="#181a20" stroke-width="6"/>')
        h.append(f'<rect x="{gx-20}" y="124" width="40" height="900" fill="#e4e4e4"/>')
        h.append(f'<polygon points="{gx},14 {gx+34},132 {gx},164 {gx-34},132" fill="#ffffff"/>')
        for gy in (203, 523, 843):
            a.append(f'<circle cx="{gx}" cy="{gy}" r="12" fill="#7c8494" stroke="#1c1e24" stroke-width="4"/>')
            h.append(f'<circle cx="{gx}" cy="{gy}" r="12" fill="#ffffff"/>')
    reg("wall_iron_portcullis", svg_wrap_rect("".join(a), bg="none"), svg_wrap_rect("".join(h), bg="none"))

    # ------------------------------------------------------------------
    # 25. flat_chaos_star — Imperial Crimson Carpet + Silver Stone Trim + 8-Pointed Iron Star
    # (Iconic flats.png Sec 1 Row 3 Col 8-11!)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    # Chiseled silver-stone border frame
    a.append('<rect width="1024" height="1024" fill="#7c7f86"/>')
    a.append('<rect x="52" y="52" width="920" height="920" fill="#980d14" stroke="#42454c" stroke-width="14"/>')
    h.append('<rect width="1024" height="1024" fill="#d8d8d8"/>')
    h.append('<rect x="52" y="52" width="920" height="920" fill="#707070"/>')
    # Ornate gold inner fillet around crimson carpet
    a.append('<rect x="86" y="86" width="852" height="852" fill="none" stroke="#c8942a" stroke-width="10"/>')
    # Bold 8-pointed sculpted dark-steel Chaos / Compass Star with barbed arrow tips!
    star_parts = []
    for i in range(8):
        ang = i * 45
        length = 370 if i % 2 == 0 else 285
        star_parts.append(
            f'<g transform="translate(512,512) rotate({ang})">'
            f'<path d="M-22 0 L-22 {-length+96} L-62 {-length+96} L0 {-length} L62 {-length+96} L22 {-length+96} L22 0 Z" '
            f'fill="#565961" stroke="#22242a" stroke-width="8" stroke-linejoin="round"/>'
            f'<polygon points="0,{-length+12} 36,{-length+86} 0,{-length+74}" fill="#767a84"/>'
            f'</g>'
        )
    a.append("".join(star_parts))
    a.append('<circle cx="512" cy="512" r="56" fill="#646872" stroke="#22242a" stroke-width="10"/>')
    a.append('<circle cx="512" cy="512" r="24" fill="#b8161e"/>')
    h.append("".join(star_parts).replace('#565961', '#e8e8e8').replace('#767a84', '#ffffff'))
    h.append('<circle cx="512" cy="512" r="56" fill="#ffffff"/>')
    m.append('<rect x="52" y="52" width="920" height="920" fill="#ffffff"/>')
    reg("flat_chaos_star", svg_wrap("".join(a), "#52555c"), svg_wrap("".join(h), "#808080"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 26. flat_trident_tile — Bevelled stone diamond inlay + glowing cobalt-blue Trident floor tile
    # (Matching flats.png Sec 1 Row 2 Col 2-5, 7!)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    a.append('<rect width="1024" height="1024" fill="#5e6168"/>')
    a.append('<rect x="24" y="24" width="976" height="976" rx="10" fill="#6c7078" stroke="#2e3138" stroke-width="14"/>')
    # Corner cobalt triangular inlays (matching flats.png Row 2 Col 7!)
    for pts in ["34,34 450,34 34,450", "990,34 574,34 990,450", "34,990 450,990 34,574", "990,990 574,990 990,574"]:
        a.append(f'<polygon points="{pts}" fill="#14229e" stroke="#2e3240" stroke-width="10"/>')
    # Central beveled stone diamond frame
    a.append('<polygon points="512,38 986,512 512,986 38,512" fill="#60646c" stroke="#2a2d34" stroke-width="16"/>')
    a.append('<polygon points="512,118 906,512 512,906 118,512" fill="#4f535b" stroke="#23262c" stroke-width="10"/>')
    a.append(ornate_trident_svg(512, 512, 1.88, "#1846f0", "#09185c"))
    h.append('<rect x="24" y="24" width="976" height="976" rx="10" fill="#b4b4b4"/>')
    h.append('<polygon points="512,38 986,512 512,986 38,512" fill="#dcdcdc"/>')
    h.append('<polygon points="512,118 906,512 512,906 118,512" fill="#848484"/>')
    h.append(ornate_trident_svg(512, 512, 1.88, "#ffffff", "#808080"))
    m.append(ornate_trident_svg(512, 512, 1.88, "#225aff", "#0a1a66"))
    reg("flat_trident_tile", svg_wrap("".join(a), "#202228"), svg_wrap("".join(h), "#282828"),
        svg_wrap("".join(m), "#000000"))

    # ------------------------------------------------------------------
    # 27. flat_green_marble — Deep veined jade-moss marble tiles
    # ------------------------------------------------------------------
    a, h = [], []
    for gy in range(2):
        for gx in range(2):
            col = "#3f5940" if (gx + gy) % 2 == 0 else "#466146"
            a.append(f'<rect x="{gx*512+8}" y="{gy*512+8}" width="496" height="496" rx="8" fill="{col}"/>')
            h.append(f'<rect x="{gx*512+8}" y="{gy*512+8}" width="496" height="496" rx="8" fill="#d0d0d0"/>')
    reg("flat_green_marble", svg_wrap("".join(a), "#1a241a"), svg_wrap("".join(h), "#1c1c1c"))

    # ------------------------------------------------------------------
    # 28. flat_wood_planks — Horizontal dark walnut castle floorboards
    # ------------------------------------------------------------------
    a, h = [], []
    wcols = ["#593818", "#4f3114", "#613e1c", "#4b2e13", "#5b3919", "#523315", "#603d1b", "#4d2f14"]
    for i in range(8):
        y = i * 128
        a.append(f'<rect x="0" y="{y+5}" width="1024" height="118" fill="{wcols[i]}"/>')
        h.append(f'<rect x="0" y="{y+5}" width="1024" height="118" fill="#c0c0c0"/>')
        split_x = ((i * 317 + 180) % 780) + 120
        a.append(f'<rect x="{split_x}" y="{y}" width="10" height="128" fill="#1e1107"/>')
        h.append(f'<rect x="{split_x}" y="{y}" width="10" height="128" fill="#1c1c1c"/>')
    reg("flat_wood_planks", svg_wrap("".join(a), "#1c1006"), svg_wrap("".join(h), "#1c1c1c"))

    # ------------------------------------------------------------------
    # 29. flat_obsidian_panel — Recessed black-basalt temple coffer ceiling/floor slab
    # ------------------------------------------------------------------
    a, h = [], []
    a.append('<rect x="16" y="16" width="992" height="992" rx="14" fill="#2a2d34" stroke="#14161a" stroke-width="14"/>')
    a.append('<rect x="136" y="136" width="752" height="752" rx="10" fill="#1f2228" stroke="#454a56" stroke-width="16"/>')
    a.append('<rect x="248" y="248" width="528" height="528" rx="8" fill="#292d35" stroke="#15171c" stroke-width="12"/>')
    h.append('<rect x="16" y="16" width="992" height="992" rx="14" fill="#d8d8d8"/>')
    h.append('<rect x="136" y="136" width="752" height="752" rx="10" fill="#686868"/>')
    h.append('<rect x="248" y="248" width="528" height="528" rx="8" fill="#c0c0c0"/>')
    reg("flat_obsidian_panel", svg_wrap("".join(a), "#0e1014"), svg_wrap("".join(h), "#181818"))

    # ------------------------------------------------------------------
    # 30. flat_stone_bronze_inlay — Pale ashlar border framing burnished copper-bronze core
    # (Matching flats.png Sec 2 Row 1 Col 1!)
    # ------------------------------------------------------------------
    a, h, m = [], [], []
    # Perimeter stone blocks (4 per side)
    for k in range(4):
        p = k * 256
        for rx, ry in [(p, 0), (p, 768), (0, p), (768, p)]:
            add_wrapped_rect(a, rx + 8, ry + 8, 240, 240, "#75787f" if (k % 2 == 0) else "#696c73", rx=8)
            add_wrapped_rect(h, rx + 8, ry + 8, 240, 240, "#c8c8c8", rx=8)
    # Burnished bronze-copper center inlay
    a.append('<rect x="256" y="256" width="512" height="512" rx="10" fill="#8f5324" stroke="#302418" stroke-width="16"/>')
    a.append('<rect x="292" y="292" width="440" height="440" rx="6" fill="#ab6830"/>')
    h.append('<rect x="256" y="256" width="512" height="512" rx="10" fill="#e8e8e8"/>')
    m.append('<rect x="256" y="256" width="512" height="512" fill="#ffffff"/>')
    reg("flat_stone_bronze_inlay", svg_wrap("".join(a), "#23252a"), svg_wrap("".join(h), "#1c1c1c"),
        svg_wrap("".join(m), "#000000"))

    return jobs


def rasterize_jobs(jobs: list):
    manifest = os.path.join(TMP_DIR, "manifest_batch2.json")
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(jobs, f)
    subprocess.run(["node", os.path.join(ROOT, "tools", "render_svg.mjs"), manifest], check=True)


def shade_batch2():
    print("Shading Batch 2 ornate walls, stained glass, reliefs, flats, liquids & storm skybox...")
    hammer = periodic_fbm(S, S, base_freq=12, octaves=5, seed=301)

    def stone_micro(seed_off=0, crack_amt=0.18):
        f = periodic_fbm(S, S, base_freq=9, octaves=6, seed=400 + seed_off)
        c = ridged_fbm(S, S, base_freq=6, octaves=5, seed=450 + seed_off)
        fis = np.clip(c - 0.68, 0.0, 1.0) * 3.0
        pit = np.clip((f - 0.5) * 0.24 - fis * crack_amt, -0.28, 0.22)
        return f, fis, pit

    # 13 & 14. Banners (crimson & cobalt)
    weave = periodic_fbm(S, S, base_freq=32, octaves=3, seed=310, aniso_x=1.0, aniso_y=2.5)
    for idx, bname in enumerate(["wall_banner_crimson", "wall_banner_cobalt"]):
        alb, _ = load_rgba_float(os.path.join(TMP_DIR, f"{bname}_a.png"))
        vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, f"{bname}_h.png")), sigma=2.0, mode='wrap')
        bmask = load_gray_float(os.path.join(TMP_DIR, f"{bname}_m.png"))
        f, fis, pit = stone_micro(13 + idx, 0.18)
        stone_c = alb * (0.74 + 0.44 * f[..., None]) * (1.0 - 0.24 * fis[..., None])
        cloth_c = alb * (0.84 + 0.30 * weave[..., None])
        alb_mix = stone_c * (1.0 - bmask[..., None]) + cloth_c * bmask[..., None]
        micro = pit * (1.0 - bmask) + (weave - 0.5) * 0.08 * bmask
        h_full = np.clip(vh * 0.82 + 0.12 + micro, 0.0, 1.0)
        lit = shade_pbr_painterly(alb_mix, h_full, normal_strength=6.5, ao_strength=0.78,
                                  spec_intensity=0.34, spec_power=32.0, edge_wear_strength=0.18,
                                  painterly_seed=315 + idx, saturation_boost=1.24)
        save_512_texture(lit, os.path.join(OUT_DIR, f"{bname}.png"))

    # 15 & 16. Luminous Stained Glass Windows (glass waviness + cathedral backlit bloom!)
    glass_rip = periodic_fbm(S, S, base_freq=14, octaves=5, seed=320)
    for idx, gname in enumerate(["wall_stained_glass_arch", "wall_stained_glass_eye"]):
        alb, _ = load_rgba_float(os.path.join(TMP_DIR, f"{gname}_a.png"))
        vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, f"{gname}_h.png")), sigma=1.6, mode='wrap')
        gmask = load_gray_float(os.path.join(TMP_DIR, f"{gname}_m.png"))
        # Glass internal luminous mottle (authentic hand-blown antique cathedral glass!)
        mottle = periodic_fbm(S, S, base_freq=10, octaves=5, seed=322 + idx)
        glass_lit = alb * (0.82 + 0.42 * mottle[..., None])
        # Lead cames are dark pixels inside gmask; only brightly colored glass emits backlight!
        luma = 0.299 * alb[..., 0] + 0.587 * alb[..., 1] + 0.114 * alb[..., 2]
        is_glass = gmask * np.clip((luma - 0.12) * 5.0, 0.0, 1.0)
        em = glass_lit * is_glass[..., None] * 0.58
        h_full = np.clip(vh * 0.80 + 0.14 + (glass_rip - 0.5) * 0.08, 0.0, 1.0)
        lit = shade_pbr_painterly(glass_lit, h_full, normal_strength=4.5, ao_strength=0.55,
                                  spec_power=48.0, spec_intensity=0.50, emissive_rgb=em,
                                  edge_wear_strength=0.10, painterly_seed=325 + idx, saturation_boost=1.26)
        save_512_texture(lit, os.path.join(OUT_DIR, f"{gname}.png"))

    # 17. wall_green_temple
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_green_temple_a.png"))
    vh = load_gray_float(os.path.join(TMP_DIR, "wall_green_temple_h.png"))
    em_rgb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_green_temple_m.png"))
    alb, vh = chip_stone_pair(alb, vh, strength=5.0, freq=10, seed=330)
    vh = gaussian_filter(vh, sigma=2.0, mode='wrap')
    f, fis, pit = stone_micro(17, 0.20)
    alb = alb * (0.74 + 0.46 * f[..., None]) * (1.0 - 0.24 * fis[..., None])
    h_full = np.clip(vh * 0.80 + 0.14 + pit, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.4, ao_strength=0.80,
                              spec_intensity=0.24, emissive_rgb=em_rgb * 0.55,
                              edge_wear_strength=0.22, painterly_seed=331, saturation_boost=1.20)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_green_temple.png"))

    # 18. wall_obsidian_skull
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_obsidian_skull_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_obsidian_skull_h.png")), sigma=1.8, mode='wrap')
    em_rgb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_obsidian_skull_m.png"))
    f, fis, pit = stone_micro(18, 0.16)
    alb = alb * (0.76 + 0.40 * f[..., None])
    h_full = np.clip(vh * 0.82 + 0.12 + pit * 0.7, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.4, ao_strength=0.82,
                              spec_power=36.0, spec_intensity=0.42, emissive_rgb=em_rgb * 0.95,
                              edge_wear_strength=0.26, painterly_seed=340, saturation_boost=1.22)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_obsidian_skull.png"))

    # 19. wall_gargoyle_relief
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_gargoyle_relief_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_gargoyle_relief_h.png")), sigma=2.2, mode='wrap')
    em_rgb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_gargoyle_relief_m.png"))
    f, fis, pit = stone_micro(19, 0.18)
    alb = alb * (0.78 + 0.38 * f[..., None]) * (1.0 - 0.22 * fis[..., None])
    h_full = np.clip(vh * 0.82 + 0.12 + pit * 0.75, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.8, ao_strength=0.82,
                              spec_intensity=0.22, emissive_rgb=em_rgb * 1.15,
                              edge_wear_strength=0.22, painterly_seed=345, saturation_boost=1.12)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_gargoyle_relief.png"))

    # 20. wall_guardian_statue
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_guardian_statue_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_guardian_statue_h.png")), sigma=2.4, mode='wrap')
    f, fis, pit = stone_micro(20, 0.16)
    alb = alb * (0.76 + 0.42 * f[..., None]) * (1.0 - 0.18 * fis[..., None])
    h_full = np.clip(vh * 0.84 + 0.12 + pit * 0.65, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.6, ao_strength=0.84,
                              spec_intensity=0.24, edge_wear_strength=0.24, painterly_seed=350)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_guardian_statue.png"))

    # 21. wall_knights_relief
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_knights_relief_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_knights_relief_h.png")), sigma=2.2, mode='wrap')
    em_rgb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_knights_relief_m.png"))
    f, fis, pit = stone_micro(21, 0.18)
    alb = alb * (0.76 + 0.42 * f[..., None]) * (1.0 - 0.22 * fis[..., None])
    h_full = np.clip(vh * 0.82 + 0.14 + pit * 0.7, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.8, ao_strength=0.82,
                              spec_intensity=0.26, emissive_rgb=em_rgb * 0.72,
                              edge_wear_strength=0.24, painterly_seed=355, saturation_boost=1.18)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_knights_relief.png"))

    # 22. wall_celtic_knot_wood
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_celtic_knot_wood_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_celtic_knot_wood_h.png")), sigma=2.2, mode='wrap')
    wf = wood_fiber_field(S, S, vertical=True, seed=360)
    alb = alb * (0.72 + 0.52 * wf[..., None])
    h_full = np.clip(vh * 0.84 + 0.10 + (wf - 0.5) * 0.12, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.5, ao_strength=0.82,
                              spec_intensity=0.34, spec_power=32.0, edge_wear_strength=0.26,
                              painterly_seed=361, saturation_boost=1.20)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_celtic_knot_wood.png"))

    # 23. wall_wood_planks
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "wall_wood_planks_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_wood_planks_h.png")), sigma=1.8, mode='wrap')
    wf = wood_fiber_field(S, S, vertical=True, seed=365)
    alb = alb * (0.68 + 0.58 * wf[..., None])
    h_full = np.clip(vh * 0.80 + 0.14 + (wf - 0.5) * 0.18, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=6.5, ao_strength=0.78,
                              spec_intensity=0.22, edge_wear_strength=0.20, painterly_seed=366, saturation_boost=1.18)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_wood_planks.png"))

    # 24. wall_iron_portcullis (RGBA with clean alpha!)
    alb, alpha = load_rgba_float(os.path.join(TMP_DIR, "wall_iron_portcullis_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "wall_iron_portcullis_h.png")), sigma=1.5, mode='wrap')
    rust = np.clip(periodic_fbm(S, S, base_freq=8, octaves=4, seed=370) - 0.60, 0.0, 1.0) * 2.0
    rust_col = np.array([0.48, 0.22, 0.09], dtype=np.float32)[None, None, :]
    alb = alb * (0.76 + 0.42 * hammer[..., None])
    alb = alb * (1.0 - 0.42 * rust[..., None]) + rust_col * (0.42 * rust[..., None])
    h_full = np.clip(vh * 0.86 + 0.10 + (hammer - 0.5) * 0.08, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.5, ao_strength=0.65,
                              spec_power=42.0, spec_intensity=0.58, edge_wear_strength=0.26, painterly_seed=371)
    save_512_texture(lit, os.path.join(OUT_DIR, "wall_iron_portcullis.png"), alpha_float=alpha)

    # 25. flat_chaos_star
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_chaos_star_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "flat_chaos_star_h.png")), sigma=1.8, mode='wrap')
    cmask = load_gray_float(os.path.join(TMP_DIR, "flat_chaos_star_m.png"))
    marble = periodic_fbm(S, S, base_freq=6, octaves=5, seed=380)
    velvet = domain_warp(marble, strength=22.0, freq=5, seed=381)
    alb = alb * (0.72 + 0.50 * velvet[..., None])
    h_full = np.clip(vh * 0.84 + 0.10 + (velvet - 0.5) * 0.10, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.4, ao_strength=0.78,
                              spec_power=38.0, spec_intensity=0.42, edge_wear_strength=0.24,
                              painterly_seed=382, saturation_boost=1.26)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_chaos_star.png"))

    # 26. flat_crimson_carpet (pure procedural painterly blood-crimson velvet/stone flat!)
    c_macro = domain_warp(periodic_fbm(S, S, base_freq=5, octaves=6, seed=385), strength=24.0, freq=4, seed=386)
    c_weave = periodic_fbm(S, S, base_freq=28, octaves=4, seed=387)
    alb = np.stack([
        0.42 + 0.42 * c_macro,
        0.02 + 0.07 * (c_macro ** 1.6),
        0.03 + 0.08 * (c_macro ** 1.6),
    ], axis=-1) * (0.86 + 0.24 * c_weave[..., None])
    h_full = np.clip(0.5 + (c_macro - 0.5) * 0.28 + (c_weave - 0.5) * 0.14, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=4.5, ao_strength=0.60,
                              spec_intensity=0.18, edge_wear_strength=0.08, painterly_seed=388, saturation_boost=1.26)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_crimson_carpet.png"))

    # 27. flat_trident_tile
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_trident_tile_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "flat_trident_tile_h.png")), sigma=2.0, mode='wrap')
    em_rgb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_trident_tile_m.png"))
    f, fis, pit = stone_micro(27, 0.16)
    alb = alb * (0.76 + 0.42 * f[..., None]) * (1.0 - 0.20 * fis[..., None])
    h_full = np.clip(vh * 0.82 + 0.12 + pit * 0.7, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.2, ao_strength=0.78,
                              spec_power=38.0, spec_intensity=0.40, emissive_rgb=em_rgb * 0.70,
                              edge_wear_strength=0.22, painterly_seed=390, saturation_boost=1.22)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_trident_tile.png"))

    # 28. flat_green_marble
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_green_marble_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "flat_green_marble_h.png")), sigma=1.8, mode='wrap')
    vein = domain_warp(ridged_fbm(S, S, base_freq=5, octaves=5, seed=395), strength=30.0, freq=4, seed=396)
    m_base = periodic_fbm(S, S, base_freq=6, octaves=5, seed=397)
    alb = alb * (0.72 + 0.42 * m_base[..., None]) + np.clip(vein - 0.62, 0.0, 1.0)[..., None] * np.array([0.22, 0.34, 0.20], dtype=np.float32)
    h_full = np.clip(vh * 0.84 + 0.10 + (m_base - 0.5) * 0.08, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=5.2, ao_strength=0.68,
                              spec_power=48.0, spec_intensity=0.44, edge_wear_strength=0.14,
                              painterly_seed=398, saturation_boost=1.20)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_green_marble.png"))

    # 29. flat_moss_stone (cracked dungeon slab floor overgrown with organic lush emerald moss)
    _, _, w_edge, w_id = periodic_worley(S, S, 5, 5, seed=401)
    stone_slab = np.clip(w_edge * 5.2, 0.0, 1.0)
    stone_slab = gaussian_filter(stone_slab, sigma=2.2, mode='wrap')
    f, fis, pit = stone_micro(29, 0.22)
    cell_var = ((w_id * 37) % 11) / 11.0 * 0.14
    s_rgb = np.stack([0.26 + cell_var, 0.28 + cell_var, 0.29 + cell_var], axis=-1) * (0.72 + 0.48 * f[..., None])
    moss_n = domain_warp(periodic_fbm(S, S, base_freq=5, octaves=6, seed=402) + (1.0 - stone_slab) * 0.45, strength=28.0, freq=5, seed=403)
    mmask = np.clip((moss_n - 0.64) * 5.8, 0.0, 1.0)
    m_leaf = periodic_fbm(S, S, base_freq=22, octaves=4, seed=404)
    m_rgb = np.stack([0.08 + 0.22 * m_leaf, 0.28 + 0.42 * m_leaf, 0.04 + 0.09 * m_leaf], axis=-1)
    alb = s_rgb * (1.0 - mmask[..., None]) + m_rgb * mmask[..., None]
    h_full = np.clip((stone_slab * 0.72 + 0.18 + pit) * (1.0 - mmask) + (0.58 + 0.34 * m_leaf) * mmask, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.2, ao_strength=0.80,
                              spec_intensity=0.22, edge_wear_strength=0.18, painterly_seed=405, saturation_boost=1.24)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_moss_stone.png"))

    # 30. flat_wood_planks
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_wood_planks_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "flat_wood_planks_h.png")), sigma=1.8, mode='wrap')
    wf = wood_fiber_field(S, S, vertical=False, seed=410)
    alb = alb * (0.68 + 0.56 * wf[..., None])
    h_full = np.clip(vh * 0.80 + 0.14 + (wf - 0.5) * 0.16, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=6.5, ao_strength=0.78,
                              spec_intensity=0.22, edge_wear_strength=0.18, painterly_seed=411, saturation_boost=1.18)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_wood_planks.png"))

    # 31. flat_obsidian_panel
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_obsidian_panel_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "flat_obsidian_panel_h.png")), sigma=2.0, mode='wrap')
    f, fis, pit = stone_micro(31, 0.14)
    alb = alb * (0.76 + 0.42 * f[..., None]) * (1.0 - 0.18 * fis[..., None])
    h_full = np.clip(vh * 0.84 + 0.10 + pit * 0.6, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=6.8, ao_strength=0.80,
                              spec_power=44.0, spec_intensity=0.40, edge_wear_strength=0.24, painterly_seed=415)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_obsidian_panel.png"))

    # 32. flat_stone_bronze_inlay
    alb, _ = load_rgba_float(os.path.join(TMP_DIR, "flat_stone_bronze_inlay_a.png"))
    vh = gaussian_filter(load_gray_float(os.path.join(TMP_DIR, "flat_stone_bronze_inlay_h.png")), sigma=2.0, mode='wrap')
    bmask = load_gray_float(os.path.join(TMP_DIR, "flat_stone_bronze_inlay_m.png"))
    f, fis, pit = stone_micro(32, 0.16)
    bronze_m = domain_warp(periodic_fbm(S, S, base_freq=7, octaves=5, seed=420), strength=16.0, freq=5, seed=421)
    alb_s = alb * (0.76 + 0.42 * f[..., None]) * (1.0 - 0.22 * fis[..., None])
    alb_b = alb * (0.62 + 0.72 * bronze_m[..., None])
    alb_mix = alb_s * (1.0 - bmask[..., None]) + alb_b * bmask[..., None]
    h_full = np.clip(vh * 0.82 + 0.12 + pit * (1.0 - bmask) + (bronze_m - 0.5) * 0.14 * bmask, 0.0, 1.0)
    lit = shade_pbr_painterly(alb_mix, h_full, normal_strength=7.0, ao_strength=0.78,
                              spec_power=42.0, spec_intensity=0.50, spec_mask=0.3 + 0.7 * bmask,
                              edge_wear_strength=0.24, painterly_seed=422, saturation_boost=1.20)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_stone_bronze_inlay.png"))

    # 33. flat_cobalt_runestone (deep fractured sapphire obsidian paving - flats.png Sec 1 Row 1 Col 12)
    _, _, edge, cid = periodic_worley(S, S, 7, 7, seed=430, jitter=0.92)
    slab = gaussian_filter(np.clip(edge * 6.0, 0.0, 1.0), sigma=1.8, mode='wrap')
    f = periodic_fbm(S, S, base_freq=8, octaves=5, seed=431)
    cvar = ((cid * 29) % 9) / 9.0 * 0.12
    alb = np.stack([
        0.04 + 0.06 * f + cvar * 0.2,
        0.09 + 0.14 * f + cvar * 0.4,
        0.34 + 0.34 * f + cvar,
    ], axis=-1) * (0.45 + 0.55 * slab[..., None])
    # Subtle glowing azure rune-lines inside deep fractures
    crack_glow = np.clip(1.0 - edge * 9.0, 0.0, 1.0) * np.clip(f - 0.35, 0.0, 1.0)
    em = np.stack([crack_glow * 0.05, crack_glow * 0.22, crack_glow * 0.78], axis=-1)
    h_full = np.clip(slab * 0.82 + 0.10 + (f - 0.5) * 0.16, 0.0, 1.0)
    lit = shade_pbr_painterly(alb, h_full, normal_strength=7.2, ao_strength=0.76,
                              spec_power=48.0, spec_intensity=0.48, emissive_rgb=em,
                              edge_wear_strength=0.22, painterly_seed=432, saturation_boost=1.24)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_cobalt_runestone.png"))

    # 34. flat_cobalt_water — Vibrant electric cobalt rippling water & luminous caustics!
    # (Matching flats.png Sec 1 Row 2 Col 12-14 & Sec 1 Row 3 Col 12-14!)
    ys = np.linspace(0, 1, S, endpoint=False, dtype=np.float32)[:, None]
    xs = np.linspace(0, 1, S, endpoint=False, dtype=np.float32)[None, :]
    w_warp = periodic_fbm(S, S, base_freq=4, octaves=5, seed=440)
    rip1 = 0.5 + 0.5 * np.sin((xs * 6.0 + ys * 2.0 + w_warp * 1.45) * np.pi * 2.0)
    rip2 = 0.5 + 0.5 * np.sin((xs * 12.0 - ys * 4.0 + w_warp * 2.1) * np.pi * 2.0)
    f1, f2, _, _ = periodic_worley(S, S, 8, 8, seed=441)
    caustics = np.clip((f2 - f1) ** 0.5, 0.0, 1.0)
    caustics = np.clip(1.0 - caustics * 2.2, 0.0, 1.0) ** 1.6
    wave = np.clip(0.56 * rip1 + 0.24 * rip2 + 0.36 * caustics, 0.0, 1.0)
    alb = np.stack([
        0.06 + 0.42 * (wave ** 2.2),
        0.14 + 0.52 * (wave ** 1.7),
        0.62 + 0.38 * (wave ** 0.8),
    ], axis=-1)
    em = np.stack([
        0.04 * (wave ** 3.0),
        0.16 * (wave ** 2.4),
        0.38 * (wave ** 1.8),
    ], axis=-1)
    lit = shade_pbr_painterly(alb, wave, normal_strength=5.2, ao_strength=0.35,
                              spec_power=64.0, spec_intensity=0.72, emissive_rgb=em,
                              edge_wear_strength=0.0, painterly_seed=442, saturation_boost=1.24)
    save_512_texture(lit, os.path.join(OUT_DIR, "flat_cobalt_water.png"))

    # 35. flat_lava_magma — Incandescent molten volcanic lava & black basalt crust!
    # (Matching flats.png Sec 2 Row 2 Col 4-7!)
    f1, f2, edge, _ = periodic_worley(S, S, 6, 6, seed=450, jitter=0.9)
    l_warp = domain_warp(edge, strength=34.0, freq=4, seed=451)
    l_fbm = periodic_fbm(S, S, base_freq=6, octaves=6, seed=452)
    # Magma channels exist where Voronoi edges are small, modulated by turbulent flow
    heat = np.clip(1.0 - l_warp * 3.1 + (l_fbm - 0.46) * 0.72, 0.0, 1.0)
    heat = np.clip(heat ** 1.15, 0.0, 1.0)
    # Cooled jet-black volcanic crust islands + glowing red -> blazing orange -> white-hot gold channels!
    crust_r = 0.07 + 0.14 * l_fbm
    crust_g = 0.03 + 0.04 * l_fbm
    crust_b = 0.03 + 0.04 * l_fbm
    r = np.clip(crust_r + np.clip(heat * 2.4, 0.0, 1.0) * 0.96, 0.0, 1.0)
    g = np.clip(crust_g + np.clip((heat - 0.28) * 1.9, 0.0, 1.0) * 0.94, 0.0, 1.0)
    b = np.clip(crust_b + np.clip((heat - 0.66) * 2.8, 0.0, 1.0) * 0.92, 0.0, 1.0)
    lava_rgb = np.stack([r, g, b], axis=-1)
    # Bloom glow around hot fissures
    em_bloom = np.stack([
        gaussian_filter(r * heat, sigma=10.0, mode='wrap'),
        gaussian_filter(g * heat, sigma=8.0, mode='wrap'),
        gaussian_filter(b * heat, sigma=6.0, mode='wrap'),
    ], axis=-1)
    lava_final = np.clip(lava_rgb * 0.88 + em_bloom * 0.52, 0.0, 1.0)
    # Add normal-shaded crust relief only on the dark rock crust
    crust_h = np.clip((1.0 - heat) * (0.55 + 0.45 * l_fbm), 0.0, 1.0)
    lit_crust = shade_pbr_painterly(lava_final, crust_h, normal_strength=6.0, ao_strength=0.45,
                                    spec_intensity=0.18, emissive_rgb=lava_rgb * (heat[..., None] ** 1.4) * 0.75,
                                    edge_wear_strength=0.0, painterly_seed=453, saturation_boost=1.22)
    save_512_texture(lit_crust, os.path.join(OUT_DIR, "flat_lava_magma.png"))

    # 36. sky_storm_panorama.png (2048x1024 seamless horizontal Doom2/Heretic tempest storm skybox!)
    # Faithfully capturing sky.png ("Episodes 1, 4, & 6"): brooding charcoal storm clouds,
    # silvery backlit thunderheads, piercing pale horizon moonlight break!
    SH, SW = 1024, 2048
    c1 = periodic_fbm(SH, SW, base_freq=4, octaves=7, persistence=0.58, seed=501, aniso_x=1.0, aniso_y=1.6)
    c2 = periodic_fbm(SH, SW, base_freq=8, octaves=6, persistence=0.55, seed=502, aniso_x=1.2, aniso_y=2.0)
    # Toroidal swirl warping for dramatic windswept painterly storm clouds
    c_cloud = domain_warp(0.62 * c1 + 0.38 * c2, strength=48.0, freq=4, seed=503)
    c_detail = periodic_fbm(SH, SW, base_freq=18, octaves=5, persistence=0.52, seed=504, aniso_x=1.0, aniso_y=1.8)
    ys = np.linspace(0.0, 1.0, SH, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, SW, endpoint=False, dtype=np.float32)[None, :]

    # Dramatic storm structure: darker heavy zenith clouds, glowing silver break near lower-mid horizon
    horizon_glow = np.exp(-((ys - 0.72) ** 2) / 0.048)
    # Secondary moonlit cloud break window around 62% azimuth (just like sky.png!)
    az_glow = 0.45 + 0.55 * (0.5 + 0.5 * np.cos((xs - 0.62) * 2.0 * np.pi))
    break_field = horizon_glow * (0.55 + 0.85 * az_glow)

    # Cloud thickness & backlit silver-rim highlights
    cloud_density = np.clip(c_cloud * 1.15 - 0.14 + (1.0 - ys) * 0.25, 0.0, 1.0)
    # Dark thunderhead undersides vs silver-white sunlit/moonlit breaks
    lum = (
        0.10
        + 0.24 * (1.0 - cloud_density)
        + 0.62 * break_field * np.clip(1.18 - cloud_density * 1.05, 0.0, 1.0)
        + 0.22 * np.clip(c_detail - 0.45, 0.0, 1.0) * (0.35 + 0.65 * break_field)
    )
    # Add brooding dark lower horizon storm-bank silhouettes (classic Heretic/Doom2 look)
    low_bank = np.clip((ys - 0.80) * 5.0, 0.0, 1.0) * np.clip(c_cloud * 1.4, 0.0, 1.0)
    lum = np.clip(lum * (1.0 - 0.52 * low_bank), 0.04, 0.98)
    # Subtle silver-slate cool atmospheric tint matching sky.png & MBSE night palette
    sky_rgb = np.stack([
        np.clip(lum * 0.93 + 0.015 * break_field, 0.0, 1.0),
        np.clip(lum * 0.96 + 0.012 * break_field, 0.0, 1.0),
        np.clip(lum * 1.05 + 0.035 * (1.0 - ys), 0.0, 1.0),
    ], axis=-1)
    # Contrast curve for dramatic cloud billows
    sky_rgb = np.clip((sky_rgb - 0.45) * 1.18 + 0.45, 0.0, 1.0)
    save_512_texture(sky_rgb, os.path.join(OUT_DIR, "sky_storm_panorama.png"), size=(2048, 1024), sharpen=0.55)

    # Render Contact Sheet 02 (Ornate Walls, Banners, Stained Glass & Sculptural Reliefs)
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
        ("wall_celtic_knot_wood", os.path.join(OUT_DIR, "wall_celtic_knot_wood.png")),
        ("wall_wood_planks", os.path.join(OUT_DIR, "wall_wood_planks.png")),
        ("wall_iron_portcullis", os.path.join(OUT_DIR, "wall_iron_portcullis.png")),
    ]
    make_contact_sheet(
        walls2,
        os.path.join(PREV_DIR, "02_ornate_walls_catalog.png"),
        cols=4, thumb=256,
        title="FORSAKEN KINGDOM | MBSE CG TEXTURE FOUNDRY - BATCH 2A (BANNERS, STAINED GLASS & RELIEFS, 512x512)"
    )

    # Render Contact Sheet 03 (Imperial Flats, Liquids + Panoramic Skybox Preview)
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
    print("Batch 2 complete & contact sheets 02 and 03 rendered!")


if __name__ == "__main__":
    jobs = build_batch2_svgs()
    rasterize_jobs(jobs)
    shade_batch2()
