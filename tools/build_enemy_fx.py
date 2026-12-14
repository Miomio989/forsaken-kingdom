"""
MBSE CG Foundry - enemy VFX, vitality-gauge UI asset, dev model exports and bestiary preview sheets (v0.00.00.00.5).
  assets/sprites/fx/fx_enemy_<proj>.png / _hit.png + enemy_fx.json  (HDR layered VFX: flames, rings, starbursts, motes; axe = 3D bake)
  assets/ui/ui_vitality_frame.png                                     (pre-rendered gothic gauge: bevelled iron, gold filigree, gems)
  dev_assets/models/enemy_<name>.obj.gz                               (3D base mesh dev exports)
  visual-preview/23_enemy_turnarounds.png, 24_enemy_animation_strips.png, 25_enemy_fx_and_ui.png
"""
from __future__ import annotations
import sys, os, json, math, gzip, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from rigkit import *
import vfx2d as fx
import model_enemies as ME
import enemy_biped

ROOT = ME.ROOT
FX_DIR = os.path.join(ROOT, "assets", "sprites", "fx")
UI_DIR = os.path.join(ROOT, "assets", "ui")
S = 160


def tone(L, gain=1.0):
    rgb = 1.0 - np.exp(-np.maximum(L, 0) * gain * 1.15)
    a = np.clip(rgb.max(axis=2) * 1.5, 0, 1)
    col = np.where(a[..., None] > 1e-4, rgb / np.maximum(a[..., None], 1e-4), 0)
    return np.dstack([np.clip(col, 0, 1), a]).__mul__(255).astype(np.uint8)


def orb(t, hit=None, S=S):
    h = w = S; c = S / 2
    L = np.zeros((h, w, 3), np.float32)
    if hit is None:
        L += fx.glow_disc(h, w, c, c, 44, (0.55, 0.22, 1.0), 0.9)
        L += fx.glow_disc(h, w, c, c, 22, (0.85, 0.6, 1.0), 1.5)
        L += fx.glow_disc(h, w, c, c, 9, (1.0, 0.95, 1.0), 2.4)
        for j in range(2):
            a = t * 2 * math.pi + j * 1.6
            L += fx.ring(h, w, c + 3 * math.cos(a), c + 3 * math.sin(a), 30 + 5 * j, 1.6, (0.8, 0.5, 1.0), 0.75)
        L += fx.motes(h, w, int(t * 8) + 3, 12, (c - 44, c - 44, c + 44, c + 44), (0.8, 0.55, 1.0), 1.0, t=t)
        L += fx.sparks(h, w, (c, c), 6, 1.0, (6, 24), (math.cos(t * 6), math.sin(t * 6)), (0.8, 0.5, 1.0), seed=int(t * 8), i=1.3, cone=2.5)
    else:
        e = hit / 6.0
        L += fx.glow_disc(h, w, c, c, 30 + 40 * e, (0.6, 0.25, 1.0), 1.4 * (1 - e) + 0.1)
        L += fx.ring(h, w, c, c, 18 + 62 * e, 3.0 * (1 - e) + 1, (0.85, 0.6, 1.0), 1.3 * (1 - e))
        L += fx.starburst(h, w, c, c, 30 + 50 * e, 10, (0.8, 0.5, 1.0), 1.6 * (1 - e), rot=0.3, seed=4)
        L += fx.motes(h, w, 9, 18, (c - 70, c - 70, c + 70, c + 70), (0.85, 0.6, 1.0), 1.2 * (1 - e * 0.6), t=e)
    return tone(L)


def ember(t, hit=None, S=S):
    h = w = S; c = S / 2
    L = np.zeros((h, w, 3), np.float32)
    if hit is None:
        L += fx.glow_disc(h, w, c, c, 46, (1.0, 0.38, 0.08), 0.8)
        L += fx.flame(h, w, c, c + 6, 34, 62, t=t * 3, seed=int(t * 8) + 1, intensity=1.9, lean=0.55)
        L += fx.flame(h, w, c, c + 4, 24, 44, t=t * 5, seed=int(t * 8) + 9, intensity=1.5, lean=-0.35)
        L += fx.glow_disc(h, w, c, c, 17, (1.0, 0.85, 0.45), 2.4)
        L += fx.glow_disc(h, w, c, c, 7, (1.0, 1.0, 0.9), 3.0)
        L += fx.sparks(h, w, (c, c), 10, 1.0, (8, 36), (0.4, 1.0), (1.0, 0.7, 0.25), seed=int(t * 8) + 4, i=1.5, cone=2.2)
    else:
        e = hit / 6.0
        L += fx.glow_disc(h, w, c, c, 26 + 44 * e, (1.0, 0.45, 0.1), 1.5 * (1 - e) + 0.1)
        L += fx.starburst(h, w, c, c, 34 + 46 * e, 9, (1.0, 0.65, 0.2), 1.9 * (1 - e), rot=0.4, seed=8)
        L += fx.flame(h, w, c, c + 8, 50 * (1 - e * 0.4), 74 * (1 - e * 0.5), t=e * 4, seed=3, intensity=1.8 * (1 - e * 0.6))
        L += fx.sparks(h, w, (c, c), 18, 1.4, (8, 46), (0, -1), (1.0, 0.75, 0.3), seed=hit + 2, i=1.6, cone=3.0)
    return tone(L)


def venom(t, hit=None, S=S):
    h = w = S; c = S / 2
    L = np.zeros((h, w, 3), np.float32)
    if hit is None:
        wob = 1 + 0.12 * math.sin(t * 2 * math.pi * 2)
        L += fx.glow_disc(h, w, c, c, 38 * wob, (0.25, 0.9, 0.18), 0.85)
        L += fx.glow_disc(h, w, c - 2, c - 3, 20 * wob, (0.55, 1.0, 0.35), 1.5)
        L += fx.glow_disc(h, w, c - 6, c - 8, 7, (0.95, 1.0, 0.8), 2.2)
        L += fx.motes(h, w, int(t * 8) + 40, 14, (c - 50, c - 40, c + 50, c + 60), (0.4, 1.0, 0.3), 1.1, size=(1.6, 3.6), t=t)
        L += fx.sparks(h, w, (c, c + 8), 7, 1.0, (6, 26), (0, 1), (0.4, 1.0, 0.3), seed=int(t * 8) + 3, i=1.2, cone=1.6)
    else:
        e = hit / 6.0
        L += fx.glow_disc(h, w, c, c, 24 + 48 * e, (0.3, 1.0, 0.2), 1.2 * (1 - e) + 0.08)
        L += fx.ring(h, w, c, c, 12 + 56 * e, 2.6 * (1 - e) + 1, (0.5, 1.0, 0.35), 1.1 * (1 - e))
        L += fx.motes(h, w, 77, 26, (c - 72, c - 72, c + 72, c + 50), (0.45, 1.0, 0.3), 1.3 * (1 - e * 0.5), size=(1.8, 4.2), t=e * 2)
    return tone(L)


def axe(frame, n=8, hit=None, crimson=False):
    if hit is not None:
        h = w = S; c = S / 2; e = hit / 6.0
        L = np.zeros((h, w, 3), np.float32)
        L += fx.starburst(h, w, c, c, 26 + 44 * e, 9, (1.0, 0.28, 0.14) if crimson else (1.0, 0.85, 0.55), 1.8 * (1 - e), rot=0.2, seed=2)
        L += fx.sparks(h, w, (c, c), 22, 1.4, (6, 40), (0, -1), (1.0, 0.8, 0.45), seed=hit + 5, i=1.6, cone=3.2)
        L += fx.glow_disc(h, w, c, c, 22 + 20 * e, (1.0, 0.7, 0.35), 0.9 * (1 - e) + 0.05)
        return tone(L)
    m = enemy_biped.crimson_mats() if crimson else enemy_biped.mats()
    ms = enemy_biped.axe_meshes(v3(0, 0, 0), (0, 1, 0), (1, 0, 0), m, length=0.95)
    a = 2 * math.pi * frame / n
    ms = [mm.transformed(xf(mat_rz(a), mat_t(0, -0.55, 0))) for mm in ms]
    cam = dict(eye=(0, 0, 6.0), target=(0, 0, 0), fov=2 * math.degrees(math.atan(0.5 / 6.0 * 1.0)) * 1.0)
    cam["fov"] = math.degrees(2 * math.atan(0.95 / 6.0))
    pm, g = render(ms, cam, [dict(l) for l in ME.LIGHTS], S, S, ss=2, env=ME.ENV, ssao=0.5, exposure=0.95)
    return np.asarray(to_image(add_light(pm, bloom_layer(g, 0.9, 0.7))))


def afrit_fire(t, hit=None, S=S):
    """molten basalt fireball: white-hot core, two counter-leaning flame tongues, shed cinders"""
    h = w = S; c = S / 2
    L = np.zeros((h, w, 3), np.float32)
    if hit is None:
        L += fx.glow_disc(h, w, c, c, 56, (0.85, 0.20, 0.04), 0.75)
        L += fx.flame(h, w, c, c + 12, 44, 76, t=t * 4, seed=int(t * 8) + 2, intensity=1.9, lean=0.55)
        L += fx.flame(h, w, c, c + 10, 30, 56, t=t * 6, seed=int(t * 8) + 13, intensity=1.5, lean=-0.45)
        L += fx.glow_disc(h, w, c, c, 24, (1.0, 0.58, 0.14), 1.9)
        L += fx.glow_disc(h, w, c, c, 11, (1.0, 0.96, 0.72), 2.8)
        L += fx.ring(h, w, c, c, 30 + 3 * math.sin(t * 6.28), 1.6, (1.0, 0.5, 0.12), 0.7)
        L += fx.sparks(h, w, (c, c), 10, 1.0, (8, 30), (math.cos(t * 6), math.sin(t * 6)), (1.0, 0.6, 0.15), seed=int(t * 8) + 5, i=1.4, cone=3.0)
    else:
        e = hit / 6.0
        L += fx.glow_disc(h, w, c, c + 10, 34 + 46 * e, (1.0, 0.45, 0.08), 1.5 * (1 - e) + 0.1)
        for j, dx in enumerate((-26, 0, 26)):
            L += fx.flame(h, w, c + dx * (0.4 + e), c + 36, 26 + 10 * e, (46 + 36 * e) * (1 - 0.4 * e), t=e * 3 + j, seed=40 + j, intensity=1.8 * (1 - e) + 0.2, lean=0.3 * (j - 1))
        L += fx.ring(h, w, c, c + 10, 14 + 66 * e, 3.2 * (1 - e) + 1, (1.0, 0.7, 0.3), 1.2 * (1 - e))
        L += fx.sparks(h, w, (c, c + 8), 18, 1.4, (10, 44), (0, -1), (1.0, 0.65, 0.2), seed=hit + 3, i=1.5, cone=2.4)
    return tone(L)


def wyvern_fire(t, hit=None, S=S):
    """dragon-fire gout: elongated streak of overlapping flame bodies, hot head, tapering tail of cinders"""
    h = w = S; c = S / 2
    L = np.zeros((h, w, 3), np.float32)
    if hit is None:
        rg = np.random.RandomState(int(t * 8) + 4)
        for j in range(9):
            u = j / 8.0; x = c + 40 - 80 * u + rg.normal(0, 2); y = c + rg.normal(0, 4) * (0.5 + u) - 8 * u
            col = (1.0, 0.9, 0.5) if u < 0.2 else (1.0, 0.55, 0.14) if u < 0.6 else (0.85, 0.25, 0.06)
            L += fx.glow_disc(h, w, x, y, 10 + 20 * u, col, 1.5 * (1.2 - u))
        L += fx.flame(h, w, c - 14, c + 20, 40, 64, t=t * 5, seed=int(t * 8) + 21, intensity=1.5, lean=-0.95)
        L += fx.flame(h, w, c + 6, c + 14, 26, 44, t=t * 7, seed=int(t * 8) + 31, intensity=1.3, lean=-0.7)
        L += fx.glow_disc(h, w, c + 38, c, 13, (1.0, 0.97, 0.8), 2.6)
        L += fx.sparks(h, w, (c + 20, c), 9, 0.6, (10, 40), (-1, 0), (1.0, 0.7, 0.25), seed=int(t * 8) + 6, i=1.3, cone=1.2)
    else:
        e = hit / 6.0
        L += fx.glow_disc(h, w, c, c + 14, 30 + 52 * e, (1.0, 0.5, 0.1), 1.3 * (1 - e) + 0.1)
        for j, dx in enumerate((-34, -12, 12, 34)):
            L += fx.flame(h, w, c + dx * (0.5 + e), c + 40, 22 + 8 * e, (40 + 40 * e) * (1 - 0.35 * e), t=e * 3 + j * 0.7, seed=70 + j, intensity=1.7 * (1 - e) + 0.2, lean=0.25 * (j - 1.5))
        L += fx.ring(h, w, c, c + 14, 12 + 70 * e, 3.4 * (1 - e) + 1, (1.0, 0.72, 0.32), 1.1 * (1 - e))
        L += fx.sparks(h, w, (c, c + 10), 20, 1.5, (10, 46), (0, -1), (1.0, 0.65, 0.2), seed=hit + 9, i=1.5, cone=2.6)
    return tone(L)


def make_fx(only=None):
    os.makedirs(FX_DIR, exist_ok=True)
    jp = os.path.join(FX_DIR, "enemy_fx.json")
    meta = json.load(open(jp)) if (only and os.path.exists(jp)) else {}
    for name, fn in (("cantor_orb", orb), ("ember_bolt", ember), ("naga_venom", venom), ("reaver_axe", None), ("crimson_axe", "crimson"), ("afrit_fireball", afrit_fire), ("wyvern_flame", wyvern_fire)):
        if only and name not in only:
            continue
        if fn is None:
            fl = [axe(i) for i in range(8)]; ht = [axe(0, hit=i) for i in range(6)]
        elif fn == "crimson":
            fl = [axe(i, crimson=True) for i in range(8)]; ht = [axe(0, hit=i, crimson=True) for i in range(6)]
        else:
            fl = [fn(i / 8.0) for i in range(8)]; ht = [fn(0.0, hit=i) for i in range(6)]
        Image.fromarray(np.concatenate(fl, 1), "RGBA").save(os.path.join(FX_DIR, f"fx_enemy_{name}.png"), optimize=True)
        Image.fromarray(np.concatenate(ht, 1), "RGBA").save(os.path.join(FX_DIR, f"fx_enemy_{name}_hit.png"), optimize=True)
        meta[name] = dict(file=f"fx_enemy_{name}.png", frames=8, size=S, hit_file=f"fx_enemy_{name}_hit.png", hit_frames=6)
    json.dump(meta, open(os.path.join(FX_DIR, "enemy_fx.json"), "w"), indent=1)
    return meta


def make_vitality_frame():
    """Pre-rendered gothic vitality gauge, 4x supersampled: bevelled black iron, gold double rule, ruby gem cap, filigree finial."""
    W, H = 460, 78; ss = 4
    im = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    def rr(box, r, fill=None, outline=None, width=1):
        d.rounded_rectangle([v * ss for v in box], radius=r * ss, fill=fill, outline=outline, width=width * ss)
    # iron body with vertical gradient
    body = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0)); bd = ImageDraw.Draw(body)
    for y in range(H * ss):
        t = y / (H * ss); v = int(26 + 36 * (1 - abs(t - 0.28) * 1.6)); v = max(14, min(70, v))
        bd.line([(0, y), (W * ss, y)], fill=(v, v - 2, v + 6, 255))
    mask = Image.new("L", (W * ss, H * ss), 0); ImageDraw.Draw(mask).rounded_rectangle([6 * ss, 8 * ss, (W - 4) * ss, (H - 8) * ss], radius=12 * ss, fill=255)
    im.paste(body, (0, 0), mask)
    # window cut-out (bar area) leaves transparency; inner bevel
    wx0, wy0, wx1, wy1 = int(W * 0.115), int(H * 0.30), int(W * 0.955), int(H * 0.70)
    d.rectangle([(wx0 - 5) * ss, (wy0 - 5) * ss, (wx1 + 5) * ss, (wy1 + 5) * ss], fill=(8, 7, 11, 255))
    d.rectangle([wx0 * ss, wy0 * ss, wx1 * ss, wy1 * ss], fill=(0, 0, 0, 0))
    d.line([(wx0 - 5) * ss, (wy0 - 5) * ss, (wx1 + 5) * ss, (wy0 - 5) * ss], fill=(0, 0, 0, 255), width=2 * ss)
    d.line([(wx0 - 5) * ss, (wy1 + 5) * ss, (wx1 + 5) * ss, (wy1 + 5) * ss], fill=(96, 92, 110, 255), width=2 * ss)
    # gold double rule + studs
    rr((6, 8, W - 4, H - 8), 12, outline=(214, 164, 70, 255), width=3)
    rr((10, 12, W - 8, H - 12), 9, outline=(120, 82, 30, 255), width=1)
    d.line([(14 * ss, 13 * ss), ((W - 14) * ss, 13 * ss)], fill=(255, 226, 150, 200), width=ss)
    for x in range(int(W * 0.2), int(W * 0.95), 46):
        for y in (14, H - 14):
            d.ellipse([(x - 2.2) * ss, (y - 2.2) * ss, (x + 2.2) * ss, (y + 2.2) * ss], fill=(230, 184, 90, 255), outline=(90, 60, 20, 255))
    # left ruby cap
    cx, cy = 30, H / 2
    d.ellipse([(cx - 25) * ss, (cy - 25) * ss, (cx + 25) * ss, (cy + 25) * ss], fill=(40, 30, 20, 255), outline=(232, 184, 88, 255), width=3 * ss)
    d.ellipse([(cx - 19) * ss, (cy - 19) * ss, (cx + 19) * ss, (cy + 19) * ss], fill=(120, 10, 20, 255), outline=(70, 6, 12, 255), width=2 * ss)
    d.ellipse([(cx - 13) * ss, (cy - 14) * ss, (cx + 8) * ss, (cy + 4) * ss], fill=(214, 40, 50, 255))
    d.ellipse([(cx - 10) * ss, (cy - 12) * ss, (cx - 1) * ss, (cy - 4) * ss], fill=(255, 150, 140, 230))
    for a in range(8):
        ang = a * math.pi / 4
        d.polygon([((cx + 26 * math.cos(ang)) * ss, (cy + 26 * math.sin(ang)) * ss), ((cx + 33 * math.cos(ang)) * ss, (cy + 33 * math.sin(ang)) * ss),
                   ((cx + 26 * math.cos(ang + 0.18)) * ss, (cy + 26 * math.sin(ang + 0.18)) * ss)], fill=(222, 170, 78, 255))
    # right finial: gold spike
    d.polygon([((W - 4) * ss, (H / 2) * ss), ((W - 18) * ss, (H / 2 - 12) * ss), ((W - 18) * ss, (H / 2 + 12) * ss)], fill=(220, 168, 74, 255), outline=(100, 66, 22, 255))
    im = im.resize((W, H), Image.LANCZOS)
    sh = im.filter(ImageFilter.GaussianBlur(2.2)); sa = np.asarray(sh)[..., 3].astype(np.float32) * 0.0
    os.makedirs(UI_DIR, exist_ok=True)
    im.save(os.path.join(UI_DIR, "ui_vitality_frame.png"), optimize=True)
    return im


def export_models():
    os.makedirs(ME.OBJ, exist_ok=True)
    for name, s in ME.SPEC.items():
        ms, _ = ME.BUILDERS[s["key"]]("walk", 2, 8)
        buf = io.StringIO()
        tmp = os.path.join(ME.OBJ, f"enemy_{name}.obj")
        export_obj(ms, tmp, name=name)
        with open(tmp, "rb") as f, gzip.open(tmp + ".gz", "wb", 6) as g:
            g.write(f.read())
        os.remove(tmp)


def crop_alpha(im, pad=4):
    bb = im.getbbox()
    return im.crop((max(0, bb[0] - pad), max(0, bb[1] - pad), min(im.width, bb[2] + pad), min(im.height, bb[3] + pad))) if bb else im


def sheets():
    meta = json.load(open(os.path.join(ME.OUT, "enemies.json")))
    names = list(ME.SPEC)
    def frame(name, anim, row, col):
        m = meta[name]; am = m["anims"][anim]; W, H = m["frame_w"], m["frame_h"]
        sheet = Image.open(os.path.join(ME.OUT, am["file"])).convert("RGBA")
        return sheet.crop((col * W, row * H, (col + 1) * W, (row + 1) * H))
    # 23: turnarounds (8 view angles) per enemy
    cell = 190; hgt = 230
    sh = Image.new("RGB", (cell * 8 + 170, hgt * len(names) + 36), (24, 22, 34)); d = ImageDraw.Draw(sh)
    d.text((12, 10), "FORSAKEN KINGDOM (v0.00.00.00.6) | MBSE CG FOUNDRY - Bestiary: 8-direction PBR sprite turnarounds (16-frame walk, frame 4)", fill=(244, 214, 142))
    for r, n in enumerate(names):
        d.text((10, 36 + r * hgt + 6), meta[n]["title"], fill=(244, 214, 142)); d.text((10, 36 + r * hgt + 22), f"HP {meta[n]['hp']}  {meta[n]['kind']}", fill=(170, 160, 150))
        for a in range(8):
            im = frame(n, "walk", 4, a); bg = Image.new("RGBA", im.size, (46, 42, 62, 255)); bg.alpha_composite(im)
            sc = min((cell - 8) / im.width, (hgt - 8) / im.height)
            bg = bg.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
            sh.paste(bg.convert("RGB"), (170 + a * cell + (cell - bg.width) // 2, 36 + r * hgt + (hgt - bg.height) // 2))
    sh.save(os.path.join(ME.PREV, "23_enemy_turnarounds.png"), optimize=True)
    # 24: animation strips: walk(8) @ angle 1, attack(4), pain, death(6)
    cw, chh = 104, 150
    cols = 16 + 12 + 4 + 12
    sh = Image.new("RGB", (cw * cols, chh * len(names) + 36), (24, 22, 34)); d = ImageDraw.Draw(sh)
    d.text((12, 10), "Animation strips (v0.6): walk x16 | attack x12 | pain x4 | death x12   (angle 1 = front-left three-quarter, death = side view)", fill=(244, 214, 142))
    for r, n in enumerate(names):
        ims = [frame(n, "walk", k, 1) for k in range(16)] + [frame(n, "attack", k, 1) for k in range(12)] + [frame(n, "pain", k, 1) for k in range(4)] + [frame(n, "death", 0, k) for k in range(12)]
        for c, im in enumerate(ims):
            bg = Image.new("RGBA", im.size, (46, 42, 62, 255)); bg.alpha_composite(im)
            sc = min((cw - 4) / im.width, (chh - 4) / im.height)
            bg = bg.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
            sh.paste(bg.convert("RGB"), (c * cw + (cw - bg.width) // 2, 36 + r * chh + (chh - bg.height) // 2))
    sh.save(os.path.join(ME.PREV, "24_enemy_animation_strips.png"), optimize=True)
    # 25: fx + UI
    fxm = json.load(open(os.path.join(FX_DIR, "enemy_fx.json")))
    sh = Image.new("RGB", (160 * 14, 160 * len(fxm) + 150), (24, 22, 34)); d = ImageDraw.Draw(sh)
    for r, (n, m_) in enumerate(fxm.items()):
        a = Image.open(os.path.join(FX_DIR, m_["file"])).convert("RGBA"); b = Image.open(os.path.join(FX_DIR, m_["hit_file"])).convert("RGBA")
        bg = Image.new("RGBA", (160 * 14, 160), (30, 26, 40, 255)); bg.alpha_composite(a, (0, 0)); bg.alpha_composite(b, (160 * 8, 0))
        sh.paste(bg.convert("RGB"), (0, r * 160))
        d.text((6, r * 160 + 4), n, fill=(244, 214, 142))
    ui = Image.open(os.path.join(UI_DIR, "ui_vitality_frame.png")).convert("RGBA")
    pane = Image.new("RGBA", ui.size, (150, 18, 26, 255)); pane.alpha_composite(ui)
    sh.paste(pane.convert("RGB"), (20, 160 * len(fxm) + 40)); d.text((20, 160 * len(fxm) + 14), "ui_vitality_frame.png (gauge shown at 100% over crimson fill)", fill=(244, 214, 142))
    sh.save(os.path.join(ME.PREV, "25_enemy_fx_and_ui.png"), optimize=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fx":          # python tools/build_enemy_fx.py fx afrit_fireball wyvern_flame
        make_fx(sys.argv[2:] or None)
    else:
        make_fx(); make_vitality_frame(); sheets()
    print("done")
