"""
MBSE CG Foundry - Enemy bestiary bake (v0.00.00.00.5).
Five original enemies, modelled from scratch as welded 3D meshes (rigkit skeletons, IK, secondary motion), posed per
animation frame and baked with the gfx3d PBR rasteriser into 8-direction Doom-style sprite sheets:

  hollow_cantor  - floating hooded arcane caster (tattered robe, rune halo, orbiting orb)       [enemy_flyers.py]
  ember_gargoyle - winged cinder-skinned flier with ember-vein membranes                          [enemy_flyers.py]
  chasm_naga     - cobra-hooded serpent warden with trident, one continuous serpent body          [enemy_naga.py]
  iron_reaver    - armoured axe-hurling brute (contralateral gait, heavy secondary motion)        [enemy_biped.py]
  cobalt_revenant- caped frost-blade knight with kite shield and cloth simulation                [enemy_biped.py]

Outputs: assets/sprites/enemies/<name>_<anim>.png (rows = frames, cols = 8 view angles; death = 1 row, side view),
         assets/sprites/enemies/enemies.json, assets/sprites/fx/fx_enemy_*.png,
         dev_assets/models/enemy_*.obj.gz and visual-preview/23_*.png .. 25_*.png
Usage: python tools/model_enemies.py bake [names...] | test <name> <anim> <k> [angles]
"""
from __future__ import annotations
import sys, os, json, math, time, gzip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from PIL import Image, ImageDraw
from rigkit import *
import vfx2d as fx
import enemy_biped, enemy_flyers, enemy_naga

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "assets", "sprites", "enemies")
OBJ = os.path.join(ROOT, "dev_assets", "models")
PREV = os.path.join(ROOT, "visual-preview")
PPM = 150.0
D = 16.0
ANGLES = 8

BUILDERS = {}
BUILDERS.update(enemy_biped.BUILDERS); BUILDERS.update(enemy_flyers.BUILDERS); BUILDERS.update(enemy_naga.BUILDERS)

# name: (title, anim frame counts, view width m, y0, y1, elevation deg, gameplay stats)
ANIMS = dict(walk=(8, True, 9), attack=(4, False, 7), pain=(1, False, 1), death=(6, False, 8))
SPEC = {
    "iron_reaver": dict(key="reaver", title="Iron Reaver", wm=2.25, y0=-0.05, y1=2.40, hp=120, speed=2.6, radius=0.55, height=2.2, kind="walker",
                        attack="throw", proj="reaver_axe", dmg=(14, 22), melee=(8, 14), range=14.0, pain=0.35, eye=1.95),
    "cobalt_revenant": dict(key="revenant", title="Cobalt Revenant", wm=2.2, y0=-0.05, y1=2.25, hp=90, speed=3.4, radius=0.45, height=2.0, kind="walker",
                            attack="melee", proj=None, dmg=(16, 26), melee=(16, 26), range=2.6, pain=0.5, eye=1.75),
    "hollow_cantor": dict(key="cantor", title="Hollow Cantor", wm=2.1, y0=-0.05, y1=2.55, hp=55, speed=1.8, radius=0.42, height=1.9, kind="floater",
                          attack="cast", proj="cantor_orb", dmg=(9, 15), melee=None, range=18.0, pain=0.6, eye=1.55, hover=0.35),
    "ember_gargoyle": dict(key="gargoyle", title="Ember Gargoyle", wm=3.3, y0=-0.05, y1=2.55, hp=40, speed=4.2, radius=0.4, height=1.4, kind="flier",
                           attack="spit", proj="ember_bolt", dmg=(6, 11), melee=(5, 9), range=16.0, pain=0.7, eye=1.4, hover=1.1),
    "chasm_naga": dict(key="naga", title="Chasm Naga", wm=2.8, y0=-0.05, y1=2.90, hp=75, speed=2.2, radius=0.55, height=1.9, kind="walker",
                       attack="spit", proj="naga_venom", dmg=(8, 13), melee=(12, 20), range=12.0, pain=0.45, eye=1.55),
}
LIGHTS = [dict(type="dir", dir=(0.50, -0.55, -0.66), color=(1.0, 0.84, 0.66), i=1.80, shadow=True),
          dict(type="dir", dir=(-0.62, -0.18, 0.76), color=(0.40, 0.58, 1.0), i=1.55),
          dict(type="dir", dir=(0.0, 0.85, -0.35), color=(0.95, 0.52, 0.28), i=0.50)]
ENV = dict(sky=(0.24, 0.27, 0.40), ground=(0.11, 0.09, 0.09), amb=1.0, rim=(0.50, 0.70, 1.0),
           boxes=[((-0.5, 0.72, 0.55), (1.0, 0.84, 0.64), 0.30, 2.2), ((0.85, 0.25, 0.5), (0.45, 0.64, 1.0), 0.35, 1.45)])


def camera(name):
    s = SPEC[name]
    W = int(math.ceil(s["wm"] * PPM)); H = int(math.ceil((s["y1"] - s["y0"]) * PPM))
    e = math.radians(3.5); tgt = np.array([0, (s["y0"] + s["y1"]) / 2, 0.0])
    eye = tgt + D * np.array([0, math.sin(e), math.cos(e)])
    fov = math.degrees(2 * math.atan((H / PPM / 2) / D))
    cam = dict(eye=tuple(eye), target=tuple(tgt), fov=fov)
    f = (H / 2) / math.tan(math.radians(fov) / 2)
    fwd = nz(tgt - eye); right = nz(np.cross(fwd, (0, 1, 0))); up = np.cross(right, fwd)
    def P(p):
        r = np.asarray(p, float) - eye; z = r @ fwd
        return W / 2 + (r @ right) / z * f, H / 2 - (r @ up) / z * f
    return cam, W, H, P


def render_frame(args):
    name, anim, k, n, ang = args
    s = SPEC[name]
    cam, W, H, P = camera(name)
    ms, fxl = BUILDERS[s["key"]](anim, k, n)
    a = ang * math.pi / 4
    Rm = mat_ry(a)
    ms = [m.transformed(Rm) for m in ms]
    pm, g = render(ms, cam, [dict(l) for l in LIGHTS], W, H, ss=2, env=ENV, ssao=0.8, ao_radius=0.12, exposure=0.95)
    L = bloom_layer(g, 0.95, 0.72)
    for f in fxl:
        kind = f[0]
        pos = (Rm[:3, :3] @ np.asarray(f[1], float))
        x, y = P(pos)
        if kind == "glow":
            _, _, r, col, inten = f
            L += fx.glow_disc(H, W, x, y, r * PPM, col, inten)
        elif kind == "motes":
            _, _, r, col, inten, seed = f
            L += fx.motes(H, W, seed, 14, (x - r * PPM, y - r * PPM, x + r * PPM, y + r * PPM), col, inten, t=seed * 0.13)
        elif kind == "flame":
            _, _, fw, fh, t, seed, inten = f
            L += fx.flame(H, W, x, y, max(2, fw * PPM), max(4, fh * PPM), t=t, seed=seed, intensity=inten)
        elif kind == "sparks":
            _, _, cnt, col, seed = f
            L += fx.sparks(H, W, (x, y), cnt, 0.8, (4, 22), (0, -1), col, seed=seed, i=1.4, cone=1.0)
    out = add_light(pm, L)
    return name, anim, k, ang, np.asarray(to_image(out))


def jobs_for(name):
    j = []
    for anim, (n, loop, _) in ANIMS.items():
        for k in range(n):
            if anim == "death":
                j.append((name, anim, k, n, 2))
            else:
                for ang in range(ANGLES):
                    j.append((name, anim, k, n, ang))
    return j


def bake(names):
    os.makedirs(OUT, exist_ok=True)
    meta_p = os.path.join(OUT, "enemies.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    for name in names:
        t0 = time.time()
        js = jobs_for(name)
        res = {}
        with Pool(3) as pool:
            for nm, anim, k, ang, arr in pool.imap_unordered(render_frame, js, chunksize=2):
                res[(anim, k, ang)] = arr
        cam, W, H, P = camera(name); s = SPEC[name]
        entry = dict(title=s["title"], ppm=PPM, frame_w=W, frame_h=H, ref_px=round(float(P((0, 0, 0))[1]), 2), anims={},
                     **{k_: v for k_, v in s.items() if k_ not in ("key", "title", "wm", "y0", "y1")})
        for anim, (n, loop, fps) in ANIMS.items():
            cols = 1 if anim == "death" else ANGLES
            if anim == "death":
                sheet = np.concatenate([res[(anim, k, 2)] for k in range(n)], axis=1)
                dims = (n, 1)
            else:
                rows = [np.concatenate([res[(anim, k, a)] for a in range(ANGLES)], axis=1) for k in range(n)]
                sheet = np.concatenate(rows, axis=0)
            fn = f"{name}_{anim}.png"
            Image.fromarray(sheet, "RGBA").save(os.path.join(OUT, fn), optimize=True)
            entry["anims"][anim] = dict(file=fn, frames=n, angles=1 if anim == "death" else ANGLES, loop=loop, fps=fps,
                                        layout="strip" if anim == "death" else "grid")
        meta[name] = entry
        json.dump(meta, open(meta_p, "w"), indent=1)
        print(f"baked {name}: {len(js)} frames in {time.time() - t0:.0f}s", flush=True)


def test(name, anim, ks, angles, out_path):
    n = ANIMS[anim][0]
    jobs = [(name, anim, k, n, a) for k in ks for a in angles]
    with Pool(3) as pool:
        rs = pool.map(render_frame, jobs)
    cam, W, H, P = camera(name)
    sc = 0.62
    sh = Image.new("RGBA", (int(W * sc) * len(angles), int(H * sc) * len(ks)), (40, 38, 54, 255))
    for i, (nm, an, k, ang, arr) in enumerate(rs):
        im = Image.fromarray(arr, "RGBA").resize((int(W * sc), int(H * sc)), Image.LANCZOS)
        r, c = divmod(i, len(angles))
        sh.alpha_composite(im, (c * int(W * sc), r * int(H * sc)))
    sh.convert("RGB").save(out_path)
    print(out_path, sh.size)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bake":
        bake(sys.argv[2:] or list(SPEC))
    elif cmd == "test":
        name, anim = sys.argv[2], sys.argv[3]
        ks = [int(x) for x in sys.argv[4].split(",")]
        angs = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 1, 2]
        test(name, anim, ks, angs, sys.argv[6] if len(sys.argv) > 6 else "/app/.scratch/test.png")
