"""
Enemy module: CHASM NAGA - cobra-hooded serpent warden with a bronze-and-gold trident (the kingdom's trident crest).
* ONE continuous serpent body (tail tip -> coils -> waist -> chest -> neck) skinned as a single welded tube with a procedural
  shingled scale + belly-plate texture (belly faces forward on the torso thanks to the parallel-transport frame).
* Slither = travelling lateral wave from the head toward the tail (wave amplitude damped near the waist) - no gliding.
* Attack = coil back, lunge + thrust the trident, recover; death = the torso topples forward off the coils.
build(anim, k, n) -> (meshes, fx)
"""
from __future__ import annotations
from rigkit import *

_M = {}
TS = 512


def mats():
    if _M:
        return _M
    N = 22
    x = np.arange(TS)[None, :] / TS; y = np.arange(TS)[:, None] / TS
    row = np.floor(y * N)
    u = np.mod(x * N + 0.5 * (row % 2), 1.0); v = np.mod(y * N, 1.0)
    h = np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) * (0.30 + 0.70 * v ** 0.8)
    n = noise2d(TS, TS, 81, 5, (4, 4))
    back = ramp(np.clip(h * 0.75 + n * 0.4, 0, 1), [(0.0, (0.010, 0.050, 0.050)), (0.45, (0.025, 0.150, 0.120)), (0.8, (0.07, 0.30, 0.18)), (1.0, (0.20, 0.42, 0.20))])
    band = np.exp(-(np.abs((x - 0.5) / 0.17) ** 6))
    ph_ = np.mod(y * 14, 1.0)
    pl = 0.55 + 0.45 * np.sqrt(np.clip(1 - (2 * ph_ - 1) ** 2, 0, 1))
    belly = ramp(np.clip(pl * 0.9 + n * 0.2, 0, 1), [(0.0, (0.12, 0.085, 0.035)), (0.6, (0.38, 0.28, 0.12)), (1.0, (0.62, 0.50, 0.26))])
    alb = back * (1 - band[..., None]) + belly * band[..., None]
    hh = h * (1 - band) + (0.4 + 0.45 * pl) * band
    scales = Material("naga_scales", alb.astype(np.float32), rough=0.36, height=hh, nstr=2.1, uv=(1, 3), spec=1.0, wrap=0.3, rim=0.25)
    _M.update(
        scales=scales,
        bronze=ml.metal("naga_bronze", (0.55, 0.36, 0.13), rough=0.30, seed=82, dent=0.45, patina=(0.05, 0.25, 0.18)),
        gold=ml.metal("naga_gold", (0.86, 0.63, 0.19), rough=0.24, seed=83, dent=0.25),
        steel=ml.metal("naga_steel", (0.62, 0.68, 0.70), rough=0.22, seed=84, dent=0.3),
        lining=ml.cloth("naga_hood_lining", (0.36, 0.030, 0.050), seed=85, uv=(3, 3)),
        eye=ml.flame_core("naga_eye", (1.0, 0.78, 0.1), 3.4),
        venom=ml.flame_core("naga_venom", (0.35, 1.0, 0.25), 2.8),
        fang=ml.wax("naga_fang", (0.8, 0.76, 0.6)),
        claw=ml.leather("naga_glove", (0.02, 0.09, 0.07), seed=86, rough=0.45, uv=(2, 2)),
        wood=ml.oak("trident_haft", seed=87, dark=(0.05, 0.025, 0.015), light=(0.17, 0.09, 0.04)),
    )
    return _M


def trident(O, dv, m, scale=1.0):
    dv = nz(np.asarray(dv, float))
    lat = nz(np.cross((0, 1, 0), dv)) if abs(dv[1]) < 0.9 else nz(np.cross((0, 0, 1), dv))
    nm = np.cross(dv, lat)
    top = O + dv * 1.30
    out = tube([O - dv * 0.95, O, top], [0.022, 0.019, 0.019], m["bronze"], segs=10, n=18, uv=(1, 4))
    for t in (0.12, 0.62, 1.02):
        out += ring_mesh(O + dv * t, 0.024, 0.007, m["gold"], normal=dv, segs=14, tseg=6)
    out += ell(top, (0.034, 0.05, 0.034), m["gold"], R=np.stack([lat, dv, nm], 1), nu=14, nv=10)
    out += horn(top + dv * 0.03, dv, 0.40, 0.020, m["steel"], n=5, segs=8)
    for s_ in (1, -1):
        pts = [top, top + lat * s_ * 0.075 + dv * 0.04, top + lat * s_ * 0.135 + dv * 0.15, top + lat * s_ * 0.140 + dv * 0.34, top + lat * s_ * 0.115 + dv * 0.43]
        out += tube(pts, [0.020, 0.017, 0.014, 0.010, 0.004], m["steel"], segs=8, n=18, uv=(1, 2))
        out += horn(top + lat * s_ * 0.140 + dv * 0.20, nz(-dv * 0.4 + lat * s_ * 0.9), 0.06, 0.009, m["steel"], n=3, segs=6)
    return out


def build_naga(anim, k, n):
    m = mats(); fx = []
    ph = k / n if anim == "walk" else 0.0
    lean, sway, wave_amp, hood, jaw = 0.0, 0.0, 0.20, 0.62, 0.06
    head_pitch, head_yaw = 0.0, 0.0
    O = v3(-0.30, 1.02, 0.36); dv = v3(0.05, 1.0, 0.22)
    mouth = 0.0; fall = 0.0; trident_on = True; t_ground = None
    if anim == "walk":
        lean = 0.05 * math.sin(2 * PI * ph * 2); sway = 0.05 * math.sin(2 * PI * ph + 0.6); head_yaw = 0.12 * math.sin(2 * PI * ph + 1.2)
        O = v3(-0.30 + 0.015 * math.sin(2 * PI * ph), 1.02 + 0.02 * math.sin(4 * PI * ph), 0.36); dv = v3(0.06 + 0.03 * math.sin(2 * PI * ph), 1.0, 0.22)
    elif anim == "attack":
        S = ky([dict(lean=-0.30, hood=1.0, jaw=0.5, O=v3(-0.18, 1.12, -0.05), dv=v3(0, 0.12, 1.0), mouth=0.2, hp=-0.15),
             dict(lean=0.50, hood=1.0, jaw=0.95, O=v3(-0.12, 1.14, 0.62), dv=v3(0, 0.05, 1.0), mouth=1.0, hp=0.25),
             dict(lean=0.64, hood=0.9, jaw=0.7, O=v3(-0.10, 1.00, 0.95), dv=v3(0, -0.02, 1.0), mouth=0.5, hp=0.3),
             dict(lean=0.18, hood=0.75, jaw=0.25, O=v3(-0.24, 1.05, 0.40), dv=v3(0.04, 0.5, 1.0), mouth=0.0, hp=0.05)], k, n)
        lean, hood, jaw, O, dv, mouth, head_pitch = S["lean"], S["hood"], S["jaw"], S["O"], S["dv"], S["mouth"], S["hp"]
        wave_amp = ky([0.08, 0.30, 0.24, 0.16], k, n); ph = ky([0.0, 0.12, 0.25, 0.4], k, n)
    elif anim == "pain":
        lean = -0.42; hood = 1.0; jaw = 0.8; head_pitch = -0.4; O = v3(-0.36, 1.0, 0.18); dv = v3(-0.25, 1.0, -0.1); wave_amp = 0.30; ph = 0.3; sway = 0.08
    elif anim == "death":
        d = ky([0.0, 0.18, 0.40, 0.64, 0.86, 1.0], k, n)
        fall = 1.50 * d ** 1.25; lean = 0.0; hood = 1.0 - 0.9 * d; jaw = 0.8; head_pitch = 0.2 * d
        wave_amp = 0.20 * (1 - 0.7 * d); ph = 0.4 * d
        trident_on = d < 0.45
        O = v3(-0.30 - 0.5 * d, 1.0 - 0.9 * d, 0.30 + 0.5 * d); dv = v3(0.2 + d, 1.0 - 1.2 * d, 0.4)
        t_ground = d
    # ------------------------------------------------------------------ serpent ground path (tail tip -> rise point)
    base = np.array([(1.05, -1.40), (0.66, -1.20), (0.08, -1.12), (-0.58, -0.90), (-0.84, -0.44), (-0.56, -0.02), (-0.08, 0.04), (0.0, 0.10)], float)
    xz = catmull(base, 56)
    seg = np.linalg.norm(np.diff(xz, axis=0), axis=1); sig = np.concatenate([[0], np.cumsum(seg)]); sig /= sig[-1]
    tang = np.gradient(xz, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    amp = wave_amp * (1 - sig) ** 0.85 * np.clip(sig * 6, 0, 1) ** 0.5
    off = amp * np.sin(2 * PI * (2.4 * sig + ph))
    xz = xz + nrm * off[:, None]
    xz[:, 0] += sway * 0.4 * sig
    r = 0.016 + 0.178 * np.clip(sig / 0.62, 0, 1) ** 0.85 * (3 - 2 * np.clip(sig / 0.62, 0, 1)) ** 0.0
    sel = list(range(0, len(sig) - 1, 4)) + [len(sig) - 1]
    gpts = [v3(xz[i, 0], r[i] * 0.95, xz[i, 1]) for i in sel]
    grad = [(r[i], r[i]) for i in sel]
    # ------------------------------------------------------------------ torso rise (rigid upper-body transform about P0)
    P0 = v3(0.0, 0.25, 0.20)
    Rup = rot3(lean + fall, 0.0, 0.07 * math.sin(2 * PI * ph) * (anim == "walk"))
    def U(p):
        p = np.asarray(p, float); h = max(p[1] - P0[1], 0.0)
        return P0 + Rup @ (p - P0) + v3(sway * (h / 1.2) ** 2, 0, 0)
    rise = [(v3(0, 0.25, 0.20), 0.185), (v3(0, 0.58, 0.24), 0.150), (v3(0, 0.86, 0.19), 0.128), (v3(0, 1.04, 0.13), 0.122), (v3(0, 1.24, 0.11), (0.150, 0.205)), (v3(0, 1.45, 0.12), 0.072)]
    rpts = [U(p) for p, _ in rise[1:]]
    rrad = [rd for _, rd in rise[1:]]
    path = gpts[:-1] + [gpts[-1]] + rpts
    rads = grad[:-1] + [grad[-1]] + [(rd, rd) if np.isscalar(rd) else rd for rd in rrad]
    # lift whole figure when fallen so the torso rests on the flagstones
    out = tube(path, rads, m["scales"], segs=26, n=150, uv=(1, 3), up=(0, 1, 0))
    # ------------------------------------------------------------------ armour
    neck = U(v3(0, 1.45, 0.12)); chest = U(v3(0, 1.24, 0.11)); waist = U(v3(0, 1.04, 0.13))
    Ru = Rup
    out += blk(chest + Ru @ v3(0, 0.01, 0.085), (0.19, 0.17, 0.115), m["bronze"], R=Ru, r=0.4, uv=(2, 2))
    out += blk(chest + Ru @ v3(0, 0.0, -0.07), (0.185, 0.17, 0.10), m["bronze"], R=Ru, r=0.4, uv=(2, 2))
    out += ell(chest + Ru @ v3(0, 0.03, 0.195), (0.034, 0.05, 0.016), m["gold"], R=Ru, nu=14, nv=8)
    out += ring_mesh(waist + Ru @ v3(0, -0.01, 0), 0.150, 0.027, m["bronze"], normal=Ru @ v3(0, 1, 0), segs=30)
    out += ring_mesh(waist + Ru @ v3(0, 0.03, 0), 0.148, 0.011, m["gold"], normal=Ru @ v3(0, 1, 0), segs=30, tseg=8)
    out += ring_mesh(neck + Ru @ v3(0, -0.04, 0), 0.098, 0.030, m["bronze"], normal=Ru @ v3(0, 1, 0), segs=24)
    out += ring_mesh(neck + Ru @ v3(0, -0.015, 0), 0.085, 0.011, m["gold"], normal=Ru @ v3(0, 1, 0), segs=24, tseg=8)
    shoulders = {}
    for s_ in (1, -1):
        sh = chest + Ru @ v3(s_ * 0.235, 0.08, -0.005); shoulders[s_] = sh
        for i, (dy, wd) in enumerate(((0.06, 0.105), (0.02, 0.095), (-0.02, 0.085))):
            out += blk(sh + Ru @ v3(s_ * (0.02 + 0.014 * i), dy, 0), (wd, 0.030, wd * 1.05), m["bronze"], R=Ru @ rot3(0, 0, s_ * (-0.4 - 0.2 * i)), r=0.4)
        out += horn(sh + Ru @ v3(s_ * 0.04, 0.10, 0), Ru @ v3(s_ * 0.3, 1.0, -0.1), 0.12, 0.020, m["gold"], n=4, segs=8)
    # ------------------------------------------------------------------ arms holding the trident
    dvu = nz(Ru @ dv); Ou = U(O)
    grips = {-1: Ou + dvu * 0.10, 1: Ou + dvu * 0.60}
    for s_ in (1, -1):
        sh = shoulders[s_]
        elb, wr = ik2(sh, grips[s_], 0.30, 0.29, Ru @ v3(s_ * 0.6, -0.4, -0.5))
        out += tube([sh, elb, wr], [0.058, 0.050, 0.040], m["scales"], segs=14, n=22, uv=(1, 2))
        out += tube([lerp(elb, wr, 0.2), lerp(elb, wr, 0.6), lerp(elb, wr, 0.97)], [0.058, 0.052, 0.048], m["bronze"], segs=12, n=10, uv=(1, 1), round_ends=False, caps=False)
        out += sphere(elb, 0.052, m["bronze"], nu=14, nv=10)
        fw = nz(wr - elb)
        out += hand(wr, fw, dvu, m["claw"], size=1.05, curl=1.25)
    if trident_on:
        out += trident(Ou, dvu, m)
    elif t_ground is not None:
        tr = trident(v3(0, 0.03, 0), (0.7, 0.0, 0.7), m)
        out += place(tr, M4(v3(0.75, 0.0, 0.85)))
    # ------------------------------------------------------------------ head + cobra hood
    Rhd = Ru @ rot3(head_pitch, head_yaw, 0)
    hc = neck + Ru @ v3(0, 0.15, 0.04)
    out += ell(hc, (0.092, 0.108, 0.115), m["scales"], R=Rhd, uv=(1, 1), nu=26, nv=16)
    out += ell(hc + Rhd @ v3(0, -0.032, 0.105), (0.058, 0.046, 0.095), m["scales"], R=Rhd, uv=(1, 1))
    out += ell(hc + Rhd @ v3(0, -0.068 - 0.075 * jaw, 0.085), (0.050, 0.022, 0.082), m["scales"], R=Rhd @ rot3(0.45 * jaw, 0, 0), uv=(1, 1))
    out += ell(hc + Rhd @ v3(0, -0.055 - 0.02 * jaw, 0.095), (0.038, 0.008 + 0.012 * jaw, 0.066), (m["venom"].with_emis(0.3 + 2.4 * mouth)), R=Rhd)
    for s_ in (1, -1):
        out += ell(hc + Rhd @ v3(s_ * 0.058, 0.026, 0.078), (0.020, 0.009, 0.013), m["eye"], R=Rhd @ rot3(0, 0, s_ * -0.45), nu=12, nv=8)
        out += blk(hc + Rhd @ v3(s_ * 0.052, 0.052, 0.07), (0.026, 0.010, 0.026), m["scales"], R=Rhd @ rot3(0, 0, s_ * -0.4), r=0.6)
        out += horn(hc + Rhd @ v3(s_ * 0.020, -0.076 - 0.01, 0.15), Rhd @ v3(0, -1.0, 0.25), 0.045, 0.008, m["fang"], n=3, segs=6)
        out += horn(hc + Rhd @ v3(s_ * 0.075, 0.07, -0.02), Rhd @ v3(s_ * 0.5, 0.5, -0.9), 0.14, 0.016, m["gold"], bend=tuple(Rhd @ v3(0, 1, 0)), curl=0.3, n=5, segs=8)
    # hood: lining sheet in front, scale sheet behind, gold ribs
    C = hc + Rhd @ v3(0, -0.04, -0.075)
    nr, nc = 7, 25
    ang = np.linspace(-2.25, 2.25, nc)
    G1 = np.zeros((nr, nc, 3)); G2 = np.zeros((nr, nc, 3))
    for i in range(nr):
        t = 0.12 + 0.88 * i / (nr - 1)
        for j, a in enumerate(ang):
            Rr = 0.29 * (1.0 + 0.12 * math.cos(a * 1.2)) * t * (1.0 - 0.17 * math.exp(-(a / 0.30) ** 2))      # top notch
            lx = Rr * math.sin(a) * hood * (1.0 if abs(a) < 1.9 else 0.85); ly = Rr * math.cos(a) * 1.24 - 0.07            # tall teardrop fan
            lz = -0.025 + 0.07 * t * t * (0.6 + 0.4 * hood) + 0.012 * math.sin(a * 6) * t - 0.07 * t * max(0.0, math.cos(a))
            G1[i, j] = C + Rhd @ v3(lx, ly, lz + 0.004); G2[i, j] = C + Rhd @ v3(lx, ly, lz - 0.006)
    out.append(grid_mesh(G1, m["lining"], uv=(2, 2), flip=True)); out.append(grid_mesh(G2, m["scales"], uv=(1, 1)))
    for a in (-1.7, -0.85, 0.0, 0.85, 1.7):
        j = int(np.argmin(np.abs(ang - a)))
        out += tube([C + Rhd @ v3(0, -0.03, -0.01), G1[nr // 2, j], G1[-1, j]], [0.011, 0.009, 0.006], m["gold"], segs=7, n=12, uv=(1, 2))
    out += tube([G1[-1, j] for j in range(0, nc, 2)], [0.010] * len(range(0, nc, 2)), m["gold"], segs=7, n=40, uv=(1, 6))
    if mouth > 0.2:
        fx.append(("glow", hc + Rhd @ v3(0, -0.06, 0.20), 0.14 * mouth, (0.4, 1.0, 0.25), 0.8 * mouth))
    fx.append(("glow", hc + Rhd @ v3(0, 0.026, 0.13), 0.05, (1.0, 0.8, 0.2), 0.35))
    if anim == "death" and fall > 0.3:
        out = [mm.transformed(mat_t(0, 0.0, 0)) for mm in out]
    return out, fx


BUILDERS = dict(naga=build_naga)
