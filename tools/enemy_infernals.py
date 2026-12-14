"""
Enemy modules: BASALT AFRIT (dormant-cocoon fire fiend) and DEATH WYVERN (heavy bipedal fire-breather)  - v0.00.00.00.5 [3/8].
Both are original designs (derived from the *roles* in ./reference/enemy-designs.zip, not from its sprites).

Basalt Afrit : a broad-chested fiend of black basalt - chiselled facets, glowing magma fissures, ram-curl horns and a mane of living
               flame; its wings are bare bone fingers dressed in cinder membranes with fire licking along every finger.
               It spawns as a dormant cracked-basalt cocoon and the 6-frame `wake` animation bursts it open.
Death Wyvern : a bronze-scaled wyvern whose wings ARE its forelimbs (humerus / forearm / four fingers), a swan-curved neck, an
               horned crest of swept-back spikes, dorsal ridge, hind legs with raptor talons and a barbed whip tail.
               Fire breath: inhale (throat glows) -> jet -> follow-through.
build(anim, k, n) -> (meshes, fx)
"""
from __future__ import annotations
from rigkit import *
from enemy_flyers import wing_parts

_M = {}
TS = 512


def _scales(n_, seed):
    xx = np.arange(TS)[None, :] / TS; yy = np.arange(TS)[:, None] / TS
    rw = np.floor(yy * n_); su = np.mod(xx * n_ + 0.5 * (rw % 2), 1.0); sv = np.mod(yy * n_, 1.0)
    sh = np.sqrt(np.clip(1 - (2 * su - 1) ** 2, 0, 1)) * (0.25 + 0.75 * sv ** 0.8)
    return sh, noise2d(TS, TS, seed, 5, (4, 4))


def mats():
    if _M:
        return _M
    # ------------------------------------------------------------------------------- Afrit: chiselled basalt + magma fissures
    rg = ridged(TS, TS, 81, 5, (5, 5)); nn = noise2d(TS, TS, 82, 5, (3, 3))
    facet = np.clip(rg * 0.8 + nn * 0.4, 0, 1)
    alb = ramp(facet, [(0.0, (0.016, 0.017, 0.024)), (0.45, (0.042, 0.045, 0.062)), (0.80, (0.088, 0.090, 0.115)), (1.0, (0.150, 0.140, 0.158))])
    hide = Material("afrit_basalt", alb.astype(np.float32), rough=0.70, height=facet, nstr=2.8, uv=(1, 2), spec=0.35, wrap=0.1, rim=0.12)
    c1 = noise2d(TS, TS, 83, 5, (4, 4)); c2 = noise2d(TS, TS, 84, 4, (7, 7))
    crack = np.exp(-((c1 - 0.5) / 0.014) ** 2) * np.clip((noise2d(TS, TS, 85, 3, (3, 3)) - 0.30) * 2.4, 0, 1) + 0.45 * np.exp(-((c2 - 0.5) / 0.009) ** 2) * np.clip((noise2d(TS, TS, 79, 3, (2, 2)) - 0.4) * 3, 0, 1)
    hot = ramp(np.clip(crack, 0, 1), [(0.0, (0.0, 0.0, 0.0)), (0.35, (0.9, 0.18, 0.02)), (0.75, (1.0, 0.55, 0.08)), (1.0, (1.0, 0.92, 0.55))])
    hide.emis = hot.astype(np.float32); hide.emis_i = 1.5
    x = np.arange(TS)[None, :] / TS; y = np.arange(TS)[:, None] / TS
    v1 = noise2d(TS, TS, 86, 5, (3, 6)); v2 = noise2d(TS, TS, 87, 4, (6, 9))
    veins = np.exp(-((v1 - 0.5) / 0.03) ** 2) * 0.95 + np.exp(-((v2 - 0.5) / 0.024) ** 2) * 0.6
    edge = np.exp(-(x / 0.010) ** 2) + np.exp(-((1 - x) / 0.010) ** 2) + np.exp(-((1 - y) / 0.03) ** 2) * 0.6
    base = np.asarray((0.028, 0.020, 0.026), np.float32)[None, None, :] * (0.6 + 0.8 * v1)[..., None]
    em = np.clip(veins * (0.25 + 0.7 * y) * 0.8 + 0.35 * edge, 0, 1.3)[..., None] * np.asarray((1.0, 0.42, 0.07), np.float32)
    amemb = Material("afrit_cinder_membrane", base.astype(np.float32), rough=0.6, height=veins * 0.4 + v2 * 0.2, nstr=0.7, emis=em.astype(np.float32),
                     emis_i=1.1, uv=(1, 1), rim=0.6, wrap=0.4, spec=0.4)
    # ------------------------------------------------------------------------------- Wyvern: bronze scales + ivory horns + crimson membrane
    sh, sn = _scales(26, 91)
    belly = np.clip((y - 0.5) * 2.0, 0, 1)
    alb_w = ramp(np.clip(sh * 0.75 + sn * 0.45, 0, 1), [(0.0, (0.016, 0.008, 0.005)), (0.5, (0.085, 0.040, 0.018)), (1.0, (0.24, 0.125, 0.05))])
    alb_w = alb_w * (1 - 0.25 * belly[..., None]) + np.asarray((0.22, 0.15, 0.07), np.float32) * 0.25 * belly[..., None]
    scale = Material("wyvern_scale", alb_w.astype(np.float32), rough=0.42, height=sh, nstr=2.1, uv=(1, 2), spec=1.1, wrap=0.3, rim=0.35)
    w1 = noise2d(TS, TS, 92, 5, (3, 5)); w2 = noise2d(TS, TS, 93, 4, (6, 9))
    wv = np.exp(-((w1 - 0.5) / 0.025) ** 2) * 0.9 + np.exp(-((w2 - 0.5) / 0.02) ** 2) * 0.5
    wedge = np.exp(-(x / 0.014) ** 2) + np.exp(-((1 - x) / 0.014) ** 2)
    wb = np.asarray((0.20, 0.012, 0.016), np.float32)[None, None, :] * (0.45 + 0.85 * w1)[..., None]
    wb = wb * (1 - 0.7 * wv[..., None]) + np.asarray((0.09, 0.045, 0.025), np.float32) * (wv + wedge)[..., None] * 0.7
    wem = (0.55 * np.clip(1 - y, 0, 1) * (0.5 + 0.5 * w2))[..., None] * np.asarray((0.7, 0.05, 0.03), np.float32)   # backlit-membrane glow
    wmemb = Material("wyvern_membrane", wb.astype(np.float32), rough=0.5, height=wv * 0.5 + w2 * 0.15, nstr=0.8, emis=wem.astype(np.float32), emis_i=0.8,
                     uv=(1, 1), rim=0.7, wrap=0.45, spec=0.5)
    _M.update(
        hide=hide, amemb=amemb,
        a_bone=ml.metal("afrit_bone", (0.025, 0.022, 0.026), rough=0.40, seed=88, dent=0.5),
        a_horn=ml.metal("afrit_horn", (0.07, 0.05, 0.045), rough=0.30, seed=89, dent=0.4, patina=(0.35, 0.12, 0.03)),
        a_claw=ml.wax("afrit_claw", (0.16, 0.085, 0.05)),
        a_eye=ml.flame_core("afrit_eye", (1.0, 0.82, 0.25), 4.2),
        a_core=ml.flame_core("afrit_core", (1.0, 0.45, 0.07), 3.4),
        a_maw=ml.flame_core("afrit_maw", (1.0, 0.40, 0.05), 2.6),
        scale=scale, wmemb=wmemb,
        w_bone=ml.metal("wyvern_wing_bone", (0.20, 0.11, 0.06), rough=0.38, seed=94, dent=0.4),
        w_horn=ml.wax("wyvern_horn", (0.62, 0.55, 0.38)),
        w_claw=ml.wax("wyvern_claw", (0.12, 0.09, 0.07)),
        w_eye=ml.flame_core("wyvern_eye", (1.0, 0.72, 0.12), 3.8),
        w_maw=ml.flame_core("wyvern_maw", (1.0, 0.38, 0.05), 2.4),
    )
    return _M


def _finish(out, fx, y, pitch, roll):
    T = M4(v3(0, y, 0), rot3(pitch, 0, roll))
    out = [mm.transformed(T) for mm in out]
    return out, _fx_t(fx, T)


def _fx_t(fx, T):
    res = []
    for f in fx:
        if f[2] == 0.0:
            continue
        f = list(f); f[1] = (T[:3, :3] @ np.asarray(f[1], float)) + T[:3, 3]
        if f[0] == "jet":
            f[3] = T[:3, :3] @ np.asarray(f[3], float)
        res.append(tuple(f))
    return res


def _flame_along(fx, tips, ph, k, every=3, w=0.05, h=0.16, i=1.3, lo=0.45):
    """licking flames standing on the outer part of each wing finger"""
    for j, p in enumerate(tips):
        for q in range(int(len(p) * lo), len(p), every):
            fx.append(("flame", p[q], w * (1.0 - 0.45 * q / len(p)), h * (1.0 - 0.3 * q / len(p)), ph * 5 + k + q * 0.7 + j, 11 + j * 7 + q, i))


# =========================================================================================== BASALT AFRIT
def build_afrit(anim, k, n):
    if anim == "wake":
        return build_cocoon(k, n)
    m = mats(); fx = []; ph = k / n if anim == "walk" else 0.0
    out = []
    pitch, roll, y = 0.16, 0.0, 1.08
    jaw = 0.15; spread = 1.05; fold = 0.0; lagk = 1.0; wph = ph; cool = 1.0; core = 1.0
    armL = (v3(0.50, 0.14, 0.14), v3(0.42, -0.14, 0.30)); armR = (v3(-0.50, 0.14, 0.14), v3(-0.42, -0.14, 0.30))
    head_pitch = 0.0; cast = 0.0; legs_kick = 0.0
    if anim == "walk":
        y = 1.08 + 0.085 * math.cos(2 * PI * ph + 0.35)
        pitch = 0.16 + 0.05 * math.sin(2 * PI * ph + 1.0)
        legs_kick = math.sin(2 * PI * ph)
    elif anim == "attack":
        # 0: arms sweep back, fire gathers  1: both hands thrust, fireball leaves  2: follow-through  3: recover
        pitch = ky([-0.12, 0.38, 0.26, 0.14], k, n); y = ky([1.18, 1.0, 1.04, 1.08], k, n)
        jaw = ky([0.55, 0.9, 0.5, 0.2], k, n); wph = ky([0.55, 0.0, 0.2, 0.4], k, n)
        head_pitch = ky([-0.2, 0.18, 0.1, 0.0], k, n); cast = ky([0.7, 1.0, 0.4, 0.0], k, n); core = 1.0 + 1.4 * cast
        armL = ky([(v3(0.62, 0.50, -0.10), v3(0.52, 0.72, -0.18)), (v3(0.36, 0.16, 0.42), v3(0.18, 0.10, 0.70)), (v3(0.40, 0.14, 0.34), v3(0.26, 0.04, 0.58)), (v3(0.48, 0.14, 0.2), v3(0.40, -0.06, 0.38))], k, n)
        armR = (v3(-armL[0][0], armL[0][1], armL[0][2]), v3(-armL[1][0], armL[1][1], armL[1][2]))
    elif anim == "pain":
        pitch = -0.30; y = 1.1; jaw = 0.7; wph = 0.62; lagk = 0.4; head_pitch = -0.45; core = 2.0
        armL = (v3(0.62, 0.40, -0.05), v3(0.74, 0.58, -0.02)); armR = (v3(-0.62, 0.40, -0.05), v3(-0.74, 0.58, -0.02))
    elif anim == "death":
        d = ky([0.0, 0.2, 0.42, 0.62, 0.82, 1.0], k, n)
        pitch = 0.2 + 1.15 * d ** 1.3; roll = 1.5 * min(1.0, d * 1.15)
        y = 1.22 - 0.60 * d ** 1.5 + 0.05 * math.sin(d * 9) * (1 - d)
        fold = 0.9 * d; jaw = 0.8; lagk = 0.5; wph = 0.5 + 0.35 * d; spread = 1.05 - 0.15 * d; head_pitch = -0.5 * d
        cool = 1.0 - 0.85 * d; core = 1.0 + 2.0 * (1 - d) * (d > 0.15) - 0.8 * d
        armL = (v3(0.62, 0.30, 0.0), v3(0.78, 0.18, 0.05)); armR = (v3(-0.60, 0.26, 0.1), v3(-0.72, 0.10, 0.08))
    hide = m["hide"].with_emis(1.5 * cool + 0.1)
    # ---- torso: one welded sweep, broad barrel chest, narrow waist
    spine = [v3(0, -0.46, -0.04), v3(0, -0.24, 0.0), v3(0, 0.02, 0.05), v3(0, 0.30, 0.09), v3(0, 0.52, 0.10)]
    out += tube(spine, [(0.14, 0.12), (0.17, 0.14), (0.31, 0.21), (0.34, 0.23), (0.11, 0.10)], hide, segs=26, n=34, uv=(1, 1), up=(1, 0, 0))
    out += blk(v3(0, 0.14, 0.17), (0.15, 0.13, 0.08), hide, r=0.45)         # sternum plate
    out += ell(v3(0, 0.22, 0.235), (0.056 * core ** 0.3, 0.078 * core ** 0.3, 0.022), m["a_core"].with_emis(2.2 + 1.2 * core), nu=16, nv=10)  # magma core
    fx.append(("glow", v3(0, 0.22, 0.30), 0.13 * min(core, 2.2), (1.0, 0.45, 0.08), 0.85 * min(core, 2.2)))
    for i in range(3):   # ribs of rock under the core
        out += blk(v3(0, -0.02 - 0.09 * i, 0.18 - 0.01 * i), (0.22 - 0.02 * i, 0.028, 0.06), hide, r=0.4, nu=18, nv=10)
    # ---- head + neck
    Rh = rot3(head_pitch + 0.05, 0, 0); hc = v3(0, 0.74, 0.17)
    out += tube([v3(0, 0.48, 0.09), v3(0, 0.60, 0.12), hc + v3(0, -0.06, -0.02)], [(0.12, 0.11), (0.095, 0.09), (0.09, 0.09)], hide, segs=16, n=14, uv=(1, 1))
    out += ell(hc, (0.145, 0.150, 0.165), hide, R=Rh, uv=(2, 2))
    out += blk(hc + Rh @ v3(0, 0.045, 0.10), (0.15, 0.04, 0.09), hide, R=Rh, r=0.4)                       # heavy brow
    out += ell(hc + Rh @ v3(0, -0.055, 0.15), (0.088, 0.070, 0.115), hide, R=Rh)                           # muzzle
    out += ell(hc + Rh @ v3(0, -0.12 - 0.06 * jaw, 0.11), (0.07, 0.035, 0.11), hide, R=Rh @ rot3(0.35 * jaw, 0, 0))  # jaw
    out += ell(hc + Rh @ v3(0, -0.082 - 0.02 * jaw, 0.13), (0.056, 0.010 + 0.022 * jaw, 0.09), m["a_maw"].with_emis(1.0 + 2.2 * max(cast, 0.15) + 0.4 * jaw), R=Rh)
    for s_ in (1, -1):
        out += ell(hc + Rh @ v3(s_ * 0.072, 0.03, 0.125), (0.030, 0.014, 0.018), m["a_eye"], R=Rh @ rot3(0, 0, s_ * 0.42), nu=12, nv=8)
        out += horn(hc + Rh @ v3(s_ * 0.08, 0.10, 0.0), Rh @ v3(s_ * 0.45, 0.45, -0.70), 0.42, 0.058, m["a_horn"], bend=tuple(Rh @ v3(s_ * 0.55, -0.20, 0.45)), curl=0.85, n=9)   # ram curl
        out += horn(hc + Rh @ v3(s_ * 0.13, -0.02, 0.0), Rh @ v3(s_ * 1.0, 0.1, -0.2), 0.17, 0.034, hide, n=4, segs=8)          # ear fin
        for i in (-1, 1):
            out += horn(hc + Rh @ v3(s_ * (0.02 + 0.03 * (i > 0)), -0.094 - 0.03 * jaw * (i < 0), 0.185 - 0.03 * (i > 0)), Rh @ v3(0, -1.0 if i < 0 else 1.0, 0.15), 0.034, 0.008, m["a_claw"], n=3, segs=6)
    fx.append(("flame", hc + Rh @ v3(0, 0.14, -0.04), 0.13, 0.34, ph * 5 + k, 5 + k, 1.7))                       # flame mane
    fx.append(("flame", hc + Rh @ v3(0.07, 0.12, -0.08), 0.07, 0.22, ph * 6 + k, 9 + k, 1.4))
    fx.append(("flame", hc + Rh @ v3(-0.07, 0.12, -0.08), 0.07, 0.22, ph * 6 + k + 2, 15 + k, 1.4))
    fx.append(("glow", hc + Rh @ v3(0, 0.0, 0.13), 0.20, (1.0, 0.5, 0.1), 0.55 + 0.9 * cast))
    # ---- shoulders (rock pauldrons with flame), arms, claws
    for (el, wr) in (armL, armR):
        s_ = 1 if el[0] > 0 else -1
        sh = v3(s_ * 0.36, 0.40, 0.04)
        out += blk(sh + v3(s_ * 0.04, 0.06, 0), (0.17, 0.12, 0.17), hide, R=rot3(0, 0, -s_ * 0.5), r=0.5)
        out += tube([sh, el, wr], [0.095, 0.082, 0.060], hide, segs=14, n=22, uv=(1, 1))
        out += ell(el, (0.088, 0.088, 0.088), hide)
        out += hand(wr, nz(wr - el), v3(s_, 0.3, 0.0), m["a_claw"], size=1.55, curl=1.0 - 0.6 * cast)
        fx.append(("flame", sh + v3(s_ * 0.06, 0.14, -0.02), 0.08, 0.20, ph * 5 + k + s_, 21 + s_, 1.3))
        if cast > 0.0:
            fx.append(("glow", wr + nz(wr - el) * 0.12, 0.17 * cast, (1.0, 0.5, 0.1), 1.1 * cast))
    if anim == "attack" and ku(k, n, 4) <= 1.3:
        mid = (armL[1] + armR[1]) * 0.5 + v3(0, 0, 0.12)
        fx.append(("glow", mid, 0.30 + 0.12 * ku(k, n, 4), (1.0, 0.5, 0.1), 1.1))
        fx.append(("sparks", mid, 14, (1.0, 0.7, 0.2), 4 + k))
    # ---- legs: short heavy haunches, dangling; trailing embers
    for side in (1, -1):
        sw = 0.10 * legs_kick * (1 if side > 0 else -1)
        hip = v3(side * 0.13, -0.44, 0.0); kn = v3(side * 0.20, -0.66, 0.16 + 0.4 * sw); an = v3(side * 0.15, -0.98, 0.0 + 0.6 * sw)
        out += tube([hip, kn, an], [0.115, 0.082, 0.045], hide, segs=14, n=22, uv=(1, 1))
        out += ell(kn, (0.075, 0.075, 0.075), hide)
        for tx in (-0.04, 0.0, 0.04):
            out += tube([an, an + v3(tx, -0.045, 0.08), an + v3(tx * 1.5, -0.11, 0.14)], [0.020, 0.015, 0.006], m["a_claw"], segs=6, n=8, uv=(1, 1))
        out += tube([an, an + v3(0, -0.02, -0.08), an + v3(0, -0.07, -0.11)], [0.018, 0.013, 0.006], m["a_claw"], segs=6, n=8, uv=(1, 1))
        fx.append(("sparks", an + v3(0, -0.1, 0), 5, (1.0, 0.55, 0.12), 31 + k + side))
    # ---- wings: bone fingers + cinder membrane, fire licking along the fingers
    tips = []
    wm = dict(memb=m["amemb"], bonearm=m["a_bone"], claw=m["a_claw"])
    for side in (1, -1):
        out += wing_parts(side, wph, spread, wm, lagk=lagk, fold=fold, S=v3(side * 0.26, 0.40, -0.04), H=v3(side * 0.12, -0.28, -0.08), tips=tips, bone_k=1.35)
    _flame_along(fx, tips, ph, k, every=4, w=0.045, h=0.14, i=0.85 * (0.4 + 0.6 * cool), lo=0.55)
    return _finish(out, fx, y, pitch, roll)


# =========================================================================================== AFRIT COCOON (wake animation)
def build_cocoon(k, n):
    m = mats(); out = []; fx = []
    t = k / (n - 1)
    opn = float(sstep((t - 0.30) / 0.45))
    hide = m["hide"].with_emis(0.25 + 1.5 * min(1.0, t * 1.5))
    rnd = np.random.RandomState(7)
    N = 16
    for i in range(N):
        yv = 1 - 2 * (i + 0.5) / N; r_ = math.sqrt(max(0.0, 1 - yv * yv)); th = i * 2.399963
        d = v3(r_ * math.cos(th), yv, r_ * math.sin(th))
        sz = rnd.uniform(0.85, 1.15)
        c = v3(0, 0.60, 0) + d * v3(0.52, 0.56, 0.52) * (1.0 + 1.9 * opn * (0.7 + 0.5 * rnd.rand()))
        c = c + v3(0, -0.9 * opn ** 2 * (0.4 + 0.6 * rnd.rand()) * float(yv > -0.55), 0)
        c[1] = max(c[1], 0.19)
        R = rot3(rnd.uniform(-0.6, 0.6) + opn * 3.0 * rnd.uniform(-1, 1), rnd.uniform(0, 6.28), rnd.uniform(-0.6, 0.6) + opn * 2.0 * rnd.uniform(-1, 1))
        out += blk(c, (0.30 * sz, 0.22 * sz, 0.20 * sz), hide, R=R, r=0.42, nu=20, nv=12, uv=(3, 3))
    if t < 0.75:
        q = 1 - 0.6 * opn
        out += ell(v3(0, 0.6, 0), (0.44 * q, 0.50 * q, 0.44 * q), hide.with_emis(1.0 + 2.2 * t), uv=(2, 2))   # molten heart under the shell
    fx.append(("glow", v3(0, 0.6, 0.35), 0.25 + 0.55 * t, (1.0, 0.45, 0.08), 0.5 + 1.8 * t))
    fx.append(("sparks", v3(0, 0.6, 0.4), int(6 + 22 * t), (1.0, 0.6, 0.15), 100 + k))
    if t >= 0.45:
        s = 0.45 + 0.55 * float(sstep((t - 0.45) / 0.55))
        ms, f2 = build_afrit("walk", 2, 8)
        T = M4(v3(0, -(1.0 - s) * 0.9 + 0.05, 0), None, s)
        out += [mm.transformed(T) for mm in ms]
        fx += _fx_t(f2, T)
    return out, fx


# =========================================================================================== DEATH WYVERN
def build_wyvern(anim, k, n):
    m = mats(); fx = []; ph = k / n if anim == "walk" else 0.0
    out = []
    pitch, roll, y = 0.50, 0.0, 1.32
    jaw = 0.10; spread = 1.40; fold = 0.0; lagk = 1.0; wph = ph
    head_pitch = 0.0; breath = 0.0; tail_amp = 0.26; neck_s = 0.0; tail_curl = 0.0
    if anim == "walk":
        y = 1.32 + 0.10 * math.cos(2 * PI * ph + 0.35)
        pitch = 0.50 + 0.06 * math.sin(2 * PI * ph + 1.0)
        neck_s = 0.04 * math.sin(2 * PI * ph + 0.6)
    elif anim == "attack":
        pitch = ky([0.05, 0.30, 0.30, 0.40], k, n); y = ky([1.42, 1.30, 1.30, 1.32], k, n)
        jaw = ky([0.55, 1.0, 0.8, 0.25], k, n); breath = ky([0.8, 1.0, 0.45, 0.0], k, n)
        wph = ky([0.58, 0.02, 0.22, 0.42], k, n); head_pitch = ky([-0.50, -0.20, -0.12, 0.0], k, n); neck_s = ky([-0.12, 0.12, 0.08, 0.0], k, n)
    elif anim == "pain":
        pitch = 0.05; y = 1.38; jaw = 0.7; wph = 0.62; lagk = 0.4; head_pitch = -0.55; neck_s = -0.14; tail_curl = 0.4
    elif anim == "death":
        d = ky([0.0, 0.2, 0.42, 0.62, 0.82, 1.0], k, n)
        pitch = 0.5 + 0.35 * d ** 1.3; roll = 1.5 * min(1.0, d * 1.15)
        y = 1.50 - 0.98 * d ** 1.55 + 0.06 * math.sin(d * 9) * (1 - d)
        fd = min(1.0, 1.8 * d); fold = 0.95 * fd; jaw = 0.8; lagk = 0.5; wph = 0.5 + 0.3 * d; spread = 1.40 - 0.70 * fd; head_pitch = -0.4 * d; tail_curl = 0.8 * d
    hide = m["scale"]
    # ---- torso (pelvis -> chest) + swan neck: one welded sweep
    spine = [v3(0, -0.22, -0.34), v3(0, -0.08, -0.12), v3(0, 0.10, 0.12), v3(0, 0.26, 0.36), v3(0, 0.34, 0.52),
             v3(0, 0.48, 0.60 + neck_s), v3(0, 0.66, 0.66 + 2 * neck_s), v3(0, 0.78, 0.78 + 2 * neck_s)]
    rad = [(0.15, 0.13), (0.22, 0.18), (0.30, 0.245), (0.29, 0.235), (0.16, 0.15), (0.125, 0.12), (0.098, 0.095), (0.078, 0.078)]
    out += tube(spine, rad, hide, segs=26, n=46, uv=(1, 1), up=(1, 0, 0))
    # pale belly plates (lames)
    for i in range(7):
        t = i / 6
        c = lerp(v3(0, -0.10, -0.02), v3(0, 0.30, 0.46), t) + v3(0, -0.20 - 0.02 * math.sin(PI * t), 0.0) * 0.8
        out += blk(c, (0.15 - 0.03 * t, 0.018, 0.034), m["w_horn"], R=rot3(0.9 * (1 - t) - 0.2, 0, 0), r=0.4, nu=16, nv=8)
    # dorsal ridge of swept spikes
    for i in range(11):
        t = i / 10
        idx = t * (len(spine) - 1); i0 = int(min(idx, len(spine) - 2)); p = lerp(spine[i0], spine[i0 + 1], idx - i0)
        r_ = rad[i0][1] * (1 - (idx - i0)) + rad[i0 + 1][1] * (idx - i0)
        out += horn(p + v3(0, r_ * 0.9, 0), v3(0, 1.0, -0.8), 0.15 - 0.07 * abs(t - 0.4), 0.020, m["w_horn"], n=4, segs=7)
    # ---- head: long skull, hinged jaw, swept horns, cheek spikes, brow
    Rh = rot3(head_pitch + 0.42, 0, 0); hcw = spine[-1] + v3(0, 0.03, 0.06); hc = v3(0, 0, 0); n0 = len(out); HS = 1.32
    out += ell(hc, (0.095, 0.095, 0.13), hide, R=Rh, uv=(2, 2))
    out += ell(hc + Rh @ v3(0, -0.015, 0.17), (0.058, 0.054, 0.15), hide, R=Rh)                    # snout
    out += ell(hc + Rh @ v3(0, 0.030, 0.30), (0.040, 0.020, 0.040), hide, R=Rh)                    # nose bulb
    out += ell(hc + Rh @ v3(0, -0.075 - 0.07 * jaw, 0.16), (0.046, 0.022, 0.15), hide, R=Rh @ rot3(0.38 * jaw, 0, 0))   # lower jaw
    out += ell(hc + Rh @ v3(0, -0.050 - 0.02 * jaw, 0.17), (0.040, 0.008 + 0.020 * jaw, 0.13), m["w_maw"].with_emis(0.3 + 2.4 * breath + 0.3 * jaw), R=Rh)   # glowing maw
    for s_ in (1, -1):
        out += ell(hc + Rh @ v3(s_ * 0.062, 0.035, 0.07), (0.022, 0.012, 0.016), m["w_eye"], R=Rh @ rot3(0, 0, s_ * 0.5), nu=12, nv=8)
        out += blk(hc + Rh @ v3(s_ * 0.06, 0.062, 0.06), (0.05, 0.016, 0.04), hide, R=Rh @ rot3(0, 0, s_ * 0.35), r=0.5)   # brow ridge
        out += horn(hc + Rh @ v3(s_ * 0.055, 0.07, -0.02), Rh @ v3(s_ * 0.30, 0.25, -1.0), 0.40, 0.034, m["w_horn"], bend=tuple(Rh @ v3(s_ * 0.2, -0.45, 0.1)), curl=0.55, n=8)
        out += horn(hc + Rh @ v3(s_ * 0.045, 0.085, -0.07), Rh @ v3(s_ * 0.6, 0.55, -0.7), 0.16, 0.020, m["w_horn"], n=4, segs=8)
        for q in range(3):   # cheek spikes
            out += horn(hc + Rh @ v3(s_ * 0.085, -0.02 - 0.02 * q, -0.02 - 0.04 * q), Rh @ v3(s_ * 0.9, -0.1, -0.5 - 0.3 * q), 0.10 - 0.02 * q, 0.014, m["w_horn"], n=3, segs=6)
        for q in range(4):   # teeth
            out += horn(hc + Rh @ v3(s_ * 0.034, -0.052 - 0.018 * jaw * 0.2, 0.10 + 0.075 * q), Rh @ v3(0, -1.0, 0.1), 0.032, 0.0065, m["w_horn"], n=3, segs=6)
            out += horn(hc + Rh @ v3(s_ * 0.030, -0.078 - 0.07 * jaw, 0.12 + 0.07 * q), Rh @ v3(0, 1.0, 0.1), 0.028, 0.006, m["w_horn"], n=3, segs=6)
    T_h = M4(hcw, None, HS); out[n0:] = [mm.transformed(T_h) for mm in out[n0:]]
    if breath > 0.05:
        mouth = hcw + HS * (Rh @ v3(0, -0.07, 0.30))
        fx.append(("glow", mouth, 0.14 + 0.12 * breath, (1.0, 0.5, 0.1), 0.9 * breath))
        if anim == "attack" and 0.7 <= ku(k, n, 4) <= 2.3:
            jet = Rh @ v3(0, 0, 1.0)
            fx.append(("jet", mouth, 1.00 if ku(k, n, 4) < 1.6 else 0.70, jet + v3(0, -0.12, 0), 0.30, 7 + k * 3, 1.25))
            fx.append(("sparks", mouth + jet * 0.5, 22, (1.0, 0.65, 0.2), 8 + k))
    # ---- hind legs: powerful digitigrade with raptor talons (dangling in flight)
    for side in (1, -1):
        sw = 0.10 * math.sin(2 * PI * ph + (0 if side > 0 else PI)) * (1 if anim == "walk" else 0.3)
        hip = v3(side * 0.17, -0.20, -0.20); kn = v3(side * 0.30, -0.46, 0.14 + 0.5 * sw); an = v3(side * 0.22, -0.84, -0.12 + 0.7 * sw)
        out += tube([hip, kn, an], [0.125, 0.082, 0.040], hide, segs=14, n=24, uv=(1, 1))
        out += ell(kn, (0.075, 0.075, 0.075), hide)
        out += tube([an, an + v3(0, -0.12, 0.06), an + v3(0, -0.17, 0.12)], [0.032, 0.026, 0.022], hide, segs=10, n=10, uv=(1, 1))
        ft = an + v3(0, -0.17, 0.12)
        for tx in (-0.06, 0.0, 0.06):
            out += tube([ft, ft + v3(tx, -0.015, 0.09), ft + v3(tx * 1.5, -0.06, 0.16)], [0.020, 0.016, 0.007], hide, segs=7, n=10, uv=(1, 1))
            out += horn(ft + v3(tx * 1.5, -0.06, 0.16), v3(tx, -0.45, 0.8), 0.06, 0.011, m["w_claw"], bend=(0, -0.3, 0), curl=0.5, n=3, segs=6)
        out += horn(ft, v3(0, -0.2, -1.0), 0.09, 0.016, m["w_claw"], n=3, segs=6)
    # ---- tail: whip with a barbed blade
    tp = []
    for i in range(12):
        t = i / 11
        tp.append(v3(tail_amp * 0.8 * math.sin(2 * PI * (ph - 0.10 * i)) * t * (1 - 0.5 * tail_curl) + 0.5 * tail_curl * t * t,
                     -0.24 - 0.55 * t - 0.10 * math.sin(PI * t) + 0.12 * math.sin(2 * PI * ph + 1.5 * t) * t,
                     -0.38 - 0.95 * t * (1 - 0.4 * tail_curl)))
    out += tube(tp, np.linspace(0.12, 0.012, 12), hide, segs=14, n=44, uv=(1, 3))
    tl = tp[-1]; td = nz(tp[-1] - tp[-2]); ts_ = nz(np.cross(td, (1, 0, 0)))
    Rt = np.stack([np.cross(td, ts_), td, ts_], 1)
    def barb(u, v):
        w = 0.085 * math.sin(PI * min(1, u)) * (1 - u) ** 0.35
        return ((v - 0.5) * 2 * w, u * 0.20, 0.0)
    out += place(lens_plate(barb, lambda u, v: 0.005, m["w_horn"], nu=12, nv=5), M4(tl, Rt))
    for i in range(7):   # tail spines
        t = (i + 2) / 11; p = tp[min(10, int(t * 11))]
        out += horn(p + v3(0, 0.035, 0), v3(0, 1.0, -0.7), 0.08 * (1 - t) + 0.03, 0.012, m["w_horn"], n=3, segs=6)
    # ---- wings = forelimbs (thick bones, big crimson membranes)
    wm = dict(memb=m["wmemb"], bonearm=m["w_bone"], claw=m["w_claw"])
    for side in (1, -1):
        out += wing_parts(side, wph, spread, wm, lagk=lagk, fold=fold, S=v3(side * 0.24, 0.26, 0.26), H=v3(side * 0.15, -0.14, -0.30), bone_k=1.55)
    return _finish(out, fx, y, pitch, roll)


BUILDERS = dict(afrit=build_afrit, wyvern=build_wyvern)
