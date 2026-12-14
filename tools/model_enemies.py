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
import enemy_biped, enemy_flyers, enemy_naga, enemy_infernals

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "assets", "sprites", "enemies")
OBJ = os.path.join(ROOT, "dev_assets", "models")
PREV = os.path.join(ROOT, "visual-preview")
PPM = 150.0
D = 16.0
ANGLES = 8

BUILDERS = {}
BUILDERS.update(enemy_biped.BUILDERS); BUILDERS.update(enemy_flyers.BUILDERS); BUILDERS.update(enemy_naga.BUILDERS); BUILDERS.update(enemy_infernals.BUILDERS)


def scaled(fn, sc):
    """Whole-model scale (about the feet origin) incl. FX parameters - used for the elite / boss size classes."""
    def b(anim, k, n):
        ms, fxl = fn(anim, k, n); T = mat_s(sc)
        ms = [m.transformed(T) for m in ms]; out = []
        for f in fxl:
            f = list(f); f[1] = tuple(np.asarray(f[1], float) * sc)
            if f[0] in ("glow", "motes"): f[2] *= sc
            elif f[0] == "flame": f[2] *= sc; f[3] *= sc
            elif f[0] == "jet": f[2] *= sc; f[4] *= sc
            out.append(tuple(f))
        return ms, out
    return b


BUILDERS["crimson"] = scaled(BUILDERS["crimson"], 1.12)
BUILDERS["wyvern"] = scaled(BUILDERS["wyvern"], 1.25)

# name: (title, anim frame counts, view width m, y0, y1, elevation deg, gameplay stats)
ANIMS = dict(walk=(16, True, 18), attack=(12, False, 16), pain=(4, False, 12), death=(12, False, 12), wake=(12, False, 12))   # v0.6: 16-frame loops
STRIPS = ("death", "wake")      # single-view strips (death = side view, wake = front view)
SPEC = {
    "iron_reaver": dict(key="reaver", title="Iron Reaver", wm=3.15, y0=-0.17, y1=2.72, hp=120, speed=2.6, radius=0.55, height=2.2, kind="walker",
                        attack="throw", proj="reaver_axe", dmg=(14, 22), melee=(8, 14), range=14.0, pain=0.35, eye=1.95),
    "cobalt_revenant": dict(key="revenant", title="Cobalt Revenant", wm=4.20, y0=-0.15, y1=2.85, hp=90, speed=3.4, radius=0.45, height=2.0, kind="walker",
                            attack="melee", proj=None, dmg=(16, 26), melee=(16, 26), range=2.6, pain=0.5, eye=1.75),
    "hollow_cantor": dict(key="cantor", title="Hollow Cantor", wm=3.00, y0=-0.12, y1=2.65, hp=55, speed=1.8, radius=0.42, height=1.9, kind="floater",
                          attack="cast", proj="cantor_orb", dmg=(9, 15), melee=None, range=18.0, pain=0.6, eye=1.55, hover=0.35),
    "ember_gargoyle": dict(key="gargoyle", title="Ember Gargoyle", wm=3.90, y0=-0.25, y1=2.60, hp=40, speed=4.2, radius=0.4, height=1.4, kind="flier",
                           attack="spit", proj="ember_bolt", dmg=(6, 11), melee=(5, 9), range=16.0, pain=0.7, eye=1.4, hover=1.1, dormant=True),
    "chasm_naga": dict(key="naga", title="Chasm Naga", wm=4.50, y0=-0.36, y1=2.90, hp=75, speed=2.2, radius=0.55, height=1.9, kind="walker",
                       attack="spit", proj="naga_venom", dmg=(8, 13), melee=(12, 20), range=12.0, pain=0.45, eye=1.55),
    "crimson_reaver": dict(key="crimson", title="Crimson Reaver", wm=3.70, y0=-0.19, y1=3.10, hp=240, speed=3.1, radius=0.62, height=2.45, kind="walker",
                           attack="throw", proj="crimson_axe", burst=2, dmg=(16, 26), melee=(12, 20), range=17.0, pain=0.18, eye=2.2),
    "basalt_afrit": dict(key="afrit", title="Basalt Afrit", wm=4.30, y0=-0.20, y1=3.05, ppm=135, hp=110, speed=3.4, radius=0.5, height=1.9, kind="flier",
                         attack="cast", proj="afrit_fireball", dmg=(10, 16), melee=(9, 15), range=17.0, pain=0.5, eye=1.5, hover=0.9, dormant=True, burst=1, ground_death=True),
    "death_wyvern": dict(key="wyvern", title="Death Wyvern", wm=9.00, y0=-0.42, y1=4.00, ppm=100, hp=190, speed=3.0, radius=0.9, height=2.3, kind="flier",
                         attack="breath", proj="wyvern_flame", dmg=(6, 10), melee=(14, 22), range=20.0, pain=0.25, eye=1.5, hover=1.3, burst=3, ground_death=True),
}
LIGHTS = [dict(type="dir", dir=(0.50, -0.55, -0.66), color=(1.0, 0.84, 0.66), i=1.80, shadow=True),
          dict(type="dir", dir=(-0.62, -0.18, 0.76), color=(0.40, 0.58, 1.0), i=1.55),
          dict(type="dir", dir=(0.0, 0.85, -0.35), color=(0.95, 0.52, 0.28), i=0.50)]
ENV = dict(sky=(0.24, 0.27, 0.40), ground=(0.11, 0.09, 0.09), amb=1.0, rim=(0.50, 0.70, 1.0),
           boxes=[((-0.5, 0.72, 0.55), (1.0, 0.84, 0.64), 0.30, 2.2), ((0.85, 0.25, 0.5), (0.45, 0.64, 1.0), 0.35, 1.45)])


def anims_for(name):
    return [a for a in ANIMS if a != "wake" or SPEC[name].get("dormant")]


def camera(name):
    s = SPEC[name]; PPM = s.get("ppm", globals()["PPM"])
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
    s = SPEC[name]; PPM = s.get("ppm", globals()["PPM"])
    cam, W, H, P = camera(name)
    ms, fxl = BUILDERS[s["key"]](anim, k, n)
    a = ang * math.pi / 4
    Rm = mat_ry(a)
    if anim == "pain":      # hit recoil: the whole body snaps back about the pelvis and settles (generic across the bestiary)
        rc = float(kf(k / max(1, n - 1), [(0.0, 0.35), (0.34, 1.0), (0.7, 0.55), (1.0, 0.15)]))
        piv = np.array([0.0, (s["y0"] + s["y1"]) * 0.38, 0.0])
        Tr = mat_t(*(piv + np.array([0.0, -0.03 * rc, -0.10 * rc]))) @ mat_rx(-0.16 * rc) @ mat_t(*(-piv))
        ms = [m.transformed(Tr) for m in ms]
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
        elif kind == "jet":
            _, _, ln, dv, wd, seed, inten = f
            dv = Rm[:3, :3] @ np.asarray(dv, float); dv = dv / (np.linalg.norm(dv) + 1e-9)
            x1, y1 = P(pos + dv * ln); rg = np.random.RandomState(int(seed))
            NJ = 26
            for q in range(NJ):
                t = q / (NJ - 1)
                jx = x + (x1 - x) * t + rg.normal(0, 3.0 + 6 * t); jy = y + (y1 - y) * t + rg.normal(0, 3.0 + 6 * t) - 10 * t * t
                col = (1.0, 0.92, 0.55) if t < 0.22 else (1.0, 0.56, 0.14) if t < 0.62 else (0.85, 0.24, 0.06)
                L += fx.glow_disc(H, W, jx, jy, (0.12 + 0.95 * t) * wd * PPM, col, inten * (1.15 - 0.85 * t))
                L += fx.glow_disc(H, W, jx + rg.normal(0, 4), jy + rg.normal(0, 4), (0.08 + 0.5 * t) * wd * PPM, (1.0, 0.75, 0.3), 0.7 * inten * (1.0 - t))
        elif kind == "sparks":
            _, _, cnt, col, seed = f
            L += fx.sparks(H, W, (x, y), cnt, 0.8, (4, 22), (0, -1), col, seed=seed, i=1.4, cone=1.0)
    out = add_light(pm, L)
    arr = np.asarray(to_image(out))
    if anim == "death" and s.get("ground_death") and k >= n // 2:      # corpses lie ON the floor (bottom margin 3 px)
        rows = np.where(arr[..., 3].max(axis=1) > 8)[0]
        if len(rows):
            gap = (H - 3) - int(rows.max())
            if gap > 0:
                arr = np.roll(arr, gap, axis=0); arr[:gap] = 0
    return name, anim, k, ang, arr


def jobs_for(name):
    j = []
    for anim in anims_for(name):
        n = ANIMS[anim][0]
        for k in range(n):
            if anim == "death":
                j.append((name, anim, k, n, 2))
            elif anim == "wake":
                j.append((name, anim, k, n, 0))
            else:
                for ang in range(5):          # Doom/Build mirroring: views 5,6,7 are the flipped renders of 3,2,1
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
                al = arr[..., 3] > 8
                if al[0].any() or al[-1].any() or al[:, 0].any() or al[:, -1].any():
                    print(f"  CLIP {nm} {anim} k{k} a{ang}", flush=True)
        for (an_, k_, a_), arr_ in list(res.items()):
            if an_ not in STRIPS and a_ in (1, 2, 3):
                res[(an_, k_, 8 - a_)] = np.ascontiguousarray(arr_[:, ::-1])
        cam, W, H, P = camera(name); s = SPEC[name]
        entry = dict(title=s["title"], ppm=s.get("ppm", PPM), frame_w=W, frame_h=H, ref_px=round(float(P((0, 0, 0))[1]), 2), anims={},
                     **{k_: v for k_, v in s.items() if k_ not in ("key", "title", "wm", "y0", "y1", "ppm")})
        for anim in anims_for(name):
            n, loop, fps = ANIMS[anim]
            if anim in STRIPS:
                sheet = np.concatenate([res[(anim, k, 2 if anim == "death" else 0)] for k in range(n)], axis=1)
                dims = (n, 1)
            else:
                rows = [np.concatenate([res[(anim, k, a)] for a in range(ANGLES)], axis=1) for k in range(n)]
                sheet = np.concatenate(rows, axis=0)
            fn = f"{name}_{anim}.png"
            Image.fromarray(sheet, "RGBA").save(os.path.join(OUT, fn), optimize=True)
            entry["anims"][anim] = dict(file=fn, frames=n, angles=1 if anim in STRIPS else ANGLES, loop=loop, fps=fps,
                                        layout="strip" if anim in STRIPS else "grid", **({"release": 0.34} if anim == "attack" else {}))
        meta[name] = entry
        json.dump(meta, open(meta_p, "w"), indent=1)
        print(f"baked {name}: {len(js)} frames in {time.time() - t0:.0f}s", flush=True)


def fit(names):
    """Measure the true alpha extents (metres) over a representative set of frames in a roomy camera -> suggested wm / y0 / y1."""
    for name in names:
        s = SPEC[name]; keep = dict(s)
        s["wm"] = keep["wm"] * 1.5; s["y0"] = keep["y0"] - 0.3; s["y1"] = keep["y1"] + 0.9
        PPMn = s.get("ppm", PPM); cam, W, H, P = camera(name)
        jobs = [(name, "walk", k, 16, a) for k in (0, 4, 8, 12) for a in (0, 2, 4)] + [(name, "attack", k, 12, a) for k in (2, 4, 7, 10) for a in (0, 1, 2)] + [(name, "death", k, 12, 2) for k in (0, 3)]
        with Pool(3) as pool:
            rs = pool.map(render_frame, jobs)
        xs0 = W; xs1 = 0; ys0 = H; ys1 = 0
        for _, _, _, _, arr in rs:
            al = arr[..., 3] > 10; cols = np.where(al.any(0))[0]; rws = np.where(al.any(1))[0]
            if len(cols): xs0 = min(xs0, cols[0]); xs1 = max(xs1, cols[-1]); ys0 = min(ys0, rws[0]); ys1 = max(ys1, rws[-1])
        ym = (s["y0"] + s["y1"]) / 2
        hw = max(abs(xs0 - W / 2), abs(xs1 - W / 2)) / PPMn
        print(f"{name}: wm {2 * hw:.2f} (cur {keep['wm']})  y0 {ym - (ys1 - H / 2) / PPMn:.2f} (cur {keep['y0']})  y1 {ym - (ys0 - H / 2) / PPMn:.2f} (cur {keep['y1']})", flush=True)
        SPEC[name] = keep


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
    elif cmd == "fit":
        fit(sys.argv[2:] or list(SPEC))
    elif cmd == "test":
        name, anim = sys.argv[2], sys.argv[3]
        ks = [int(x) for x in sys.argv[4].split(",")]
        angs = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 1, 2]
        test(name, anim, ks, angs, sys.argv[6] if len(sys.argv) > 6 else "/tmp/t/test.png")
