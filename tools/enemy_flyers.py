"""
Enemy modules: HOLLOW CANTOR (floating hooded arcane caster) and EMBER GARGOYLE (winged cinder-skinned flier).
Cantor : tattered robe grid with travelling hem waves, trumpet sleeves, bone hands cradling a rune-ringed orb, rune halo,
         death = robe collapses into a heap while the orb shatters into faceted shards and motes.
Gargoyle: wing skeleton (humerus / forearm / wrist / 4 fingers) with lagged flap kinematics - the finger tips trail the
         stroke - scalloped membranes with ember veins, S-wave tail, digitigrade legs, tumbling death spiral.
build(anim, k, n) -> (meshes, fx)
"""
from __future__ import annotations
from rigkit import *

_M = {}
TS = 512


def mats():
    if _M:
        return _M
    # ---- Cantor
    robe = ml.cloth("cantor_robe", (0.100, 0.040, 0.205), seed=51, uv=(6, 3))
    mantle = ml.cloth("cantor_mantle", (0.070, 0.030, 0.165), seed=55, uv=(5, 3))
    rope = ml.cloth("cantor_rope", (0.40, 0.30, 0.10), seed=56, uv=(10, 2))
    inner = Material("cantor_void", (0.006, 0.005, 0.01), rough=0.9)
    # ---- Gargoyle skin: obsidian-crimson hide with glowing ember fissures
    N_ = 30; xx = np.arange(TS)[None, :] / TS; yy = np.arange(TS)[:, None] / TS
    rw = np.floor(yy * N_); su = np.mod(xx * N_ + 0.5 * (rw % 2), 1.0); sv = np.mod(yy * N_, 1.0)
    sh_ = np.sqrt(np.clip(1 - (2 * su - 1) ** 2, 0, 1)) * (0.25 + 0.75 * sv ** 0.8)
    nn = noise2d(TS, TS, 66, 5, (4, 4))
    alb_h = ramp(np.clip(sh_ * 0.8 + nn * 0.35, 0, 1), [(0.0, (0.012, 0.004, 0.004)), (0.5, (0.075, 0.016, 0.014)), (1.0, (0.22, 0.05, 0.03))])
    hide = Material("gargoyle_hide", alb_h.astype(np.float32), rough=0.38, height=sh_, nstr=2.0, uv=(1, 2), spec=1.0, wrap=0.3, rim=0.3)
    cr = noise2d(TS, TS, 62, 5, (4, 4))
    crack = np.exp(-((cr - 0.5) / 0.035) ** 2) * np.clip((noise2d(TS, TS, 63, 3, (3, 3)) - 0.35) * 2.4, 0, 1)
    hide.emis = (crack[..., None] * np.array([1.0, 0.36, 0.06], np.float32)).astype(np.float32); hide.emis_i = 1.7
    # ---- membrane: dark maroon skin, ember veins, bone-lit bone line on the tile edge (= finger columns)
    x = np.arange(TS)[None, :] / TS; y = np.arange(TS)[:, None] / TS
    n1 = noise2d(TS, TS, 71, 5, (3, 5)); n2 = noise2d(TS, TS, 72, 4, (5, 8))
    veins = np.exp(-((n1 - 0.5) / 0.028) ** 2) * 0.9 + np.exp(-((n2 - 0.5) / 0.022) ** 2) * 0.55
    edge = np.exp(-(x / 0.014) ** 2) + np.exp(-((1 - x) / 0.014) ** 2)
    base = np.asarray((0.085, 0.014, 0.020), np.float32)[None, None, :] * (0.65 + 0.7 * n1)[..., None]
    base = base * (1 - 0.4 * y[..., None] * 0) + np.asarray((0.05, 0.035, 0.03), np.float32) * edge[..., None]
    em = np.clip(veins * (0.35 + 0.9 * y) + 0.15 * edge, 0, 1.5)[..., None] * np.asarray((1.0, 0.33, 0.06), np.float32)
    memb = Material("ember_membrane", base.astype(np.float32), rough=0.55, height=(veins * 0.5 + n2 * 0.2), nstr=0.8, emis=em.astype(np.float32), emis_i=1.55,
                    uv=(1, 1), rim=0.7, wrap=0.55, spec=0.5)
    _M.update(
        robe=robe, inner=inner, mantle=mantle, rope=rope,
        trim=ml.metal("cantor_gold", (0.78, 0.55, 0.17), rough=0.30, seed=52, dent=0.3),
        bone=ml.wax("cantor_bone", (0.55, 0.50, 0.38)),
        eye=ml.flame_core("cantor_eye", (0.75, 0.30, 1.0), 3.4),
        orb=ml.crystal("arcane_orb", (0.62, 0.24, 1.0), i=1.5, seed=53),
        rune=ml.crystal("rune_glow", (0.75, 0.45, 1.0), i=2.0, seed=54),
        hide=hide, memb=memb,
        horn=ml.metal("gargoyle_horn", (0.06, 0.05, 0.055), rough=0.30, seed=64, dent=0.2),
        claw=ml.wax("gargoyle_claw", (0.20, 0.16, 0.12)),
        eye_g=ml.flame_core("gargoyle_eye", (1.0, 0.55, 0.08), 3.6),
        mouth=ml.flame_core("gargoyle_maw", (1.0, 0.35, 0.05), 2.6),
        bonearm=ml.metal("wing_bone", (0.05, 0.04, 0.045), rough=0.34, seed=65, dent=0.2),
    )
    return _M


# =========================================================================================== HOLLOW CANTOR
def robe_mesh(ytop, L, d, ph, sway, m, rx=1.0, wave=1.0):
    R, C = 20, 44
    th = np.linspace(0, 2 * PI, C, endpoint=False)
    tat = np.abs(np.sin(5.3 * th + 1.1) * np.sin(11.7 * th + 0.4)) * 0.55 + np.abs(np.sin(3 * th)) * 0.45
    G = np.zeros((R, C, 3))
    for r in range(R):
        t = r / (R - 1)
        prof = float(np.interp(t, [0, 0.07, 0.30, 0.62, 1.0], [0.10, 0.215, 0.185, 0.27, 0.44]))
        hl = L * (1 + 0.20 * tat * t ** 3.0) * (1 - 0.80 * d)
        rad = prof * (1 + 0.95 * d * t) * (1 + 0.065 * t * t * wave * np.sin(5 * th - 2 * PI * ph * 2) + 0.05 * t * np.sin(9 * th + 0.7))
        y = ytop - t * hl + 0.04 * d * (1 - t) * 0
        G[r, :, 0] = rad * np.sin(th) * rx + sway * t * t * wave
        G[r, :, 1] = y
        G[r, :, 2] = rad * np.cos(th) * 0.78 - 0.03 * t * t * wave * np.sin(2 * PI * ph + 0.8)
    return grid_mesh(G, m["robe"], wrap_u=True, uv=(4, 3))


def build_cantor(anim, k, n):
    m = mats(); fx = []
    ph = k / n if anim == "walk" else 0.0
    ytop, L, d, tilt, sway = 1.50, 1.12, 0.0, 0.0, 0.0
    hover = 0.30 + 0.05 * math.sin(2 * PI * ph)
    orb_c = v3(0, 1.12, 0.46); orb_r = 0.095; orb_i = 1.0; arm_open = 0.0; head_pitch = 0.05
    wr = [v3(0.13, 1.14, 0.40), v3(-0.13, 1.14, 0.40)]
    el = [v3(0.30, 1.12, 0.14), v3(-0.30, 1.12, 0.14)]
    shards = None; wave = 1.0
    if anim == "walk":
        pulse = 0.5 + 0.5 * math.sin(2 * PI * ph * 2)
        orb_r = 0.095 + 0.008 * pulse; orb_i = 0.8 + 0.5 * pulse
        sway = 0.025 * math.sin(2 * PI * ph)
        orb_c = v3(0, 1.12 + 0.012 * math.sin(2 * PI * ph * 2), 0.46)
        wr = [orb_c + v3(0.13, 0.0, -0.05), orb_c + v3(-0.13, 0.0, -0.05)]
    elif anim == "attack":
        S = ky([(v3(0, 1.00, 0.30), 0.06, 0.8, 0.0, 0.16), (v3(0, 1.42, 0.56), 0.14, 1.6, 0.0, -0.05), (v3(0, 1.28, 1.00), 0.21, 2.6, 0.0, -0.1), (v3(0, 1.18, 0.52), 0.09, 1.0, 0.0, 0.05)], k, n)
        orb_c, orb_r, orb_i, _, head_pitch = S
        sp = ky([0.10, 0.30, 0.20, 0.13], k, n)
        wr = [orb_c + v3(sp, -0.02, -0.12), orb_c + v3(-sp, -0.02, -0.12)]
        el = [v3(0.34, ky([1.1, 1.45, 1.40, 1.15], k, n), 0.10 + 0.12 * max(0.0, 1 - abs(ku(k, n, 4) - 2))), v3(-0.34, ky([1.1, 1.45, 1.40, 1.15], k, n), 0.10 + 0.12 * max(0.0, 1 - abs(ku(k, n, 4) - 2)))]
        tilt = ky([0.12, -0.10, -0.18, 0.0], k, n); sway = 0.0
        fx.append(("glow", orb_c + v3(0, 0, 0), orb_r * 2.4, (0.65, 0.25, 1.0), 0.45 + 0.35 * max(0.0, 1 - abs(ku(k, n, 4) - 1.5) / 1.2)))
    elif anim == "pain":
        tilt = -0.30; orb_c = v3(0, 1.30, 0.30); orb_r = 0.07; orb_i = 0.5; head_pitch = -0.35
        wr = [v3(0.58, 1.25, 0.05), v3(-0.58, 1.28, 0.05)]; el = [v3(0.40, 1.1, -0.02), v3(-0.40, 1.1, -0.02)]
        sway = -0.05; wave = 2.0; hover += 0.04
    elif anim == "death":
        d = ky([0.0, 0.16, 0.40, 0.66, 0.86, 1.0], k, n)
        tilt = -0.25 * min(1, d * 3) + 0.0
        hover = 0.30 * (1 - d)
        orb_c = v3(0, 1.12 - 0.62 * d, 0.46 + 0.1 * d); orb_r = 0.095 * (1 - min(1, d * 1.6)); orb_i = 1.6 * (1 - d)
        wr = [orb_c + v3(0.2 + 0.35 * d, 0.0, -0.1), orb_c + v3(-0.2 - 0.35 * d, 0.0, -0.1)]
        el = [v3(0.34 + 0.2 * d, 1.1 - 0.4 * d, 0.1), v3(-0.34 - 0.2 * d, 1.1 - 0.4 * d, 0.1)]
        wave = 1.0 - 0.6 * d; head_pitch = -0.2 + 0.7 * d
        if d > 0.1:
            rs = np.random.RandomState(7)
            shards = []
            for i in range(14):
                dirv = nz(v3(*rs.randn(3)) + v3(0, 0.3, 0.2))
                dist = 0.25 + 0.85 * (d - 0.1) * (0.5 + rs.rand())
                pos = v3(0, 1.1, 0.5) + dirv * dist - v3(0, 0.55 * (d - 0.1) ** 2 * (0.6 + rs.rand()), 0)
                pos[1] = max(pos[1], 0.03)
                shards.append((pos, 0.028 + 0.025 * rs.rand() * (1 - d * 0.5)))
            fx.append(("motes", v3(0, 1.0, 0.5) * 1.0, 0.5 + 0.5 * d, (0.7, 0.35, 1.0), 0.9 * (1 - 0.4 * d), 5 + k))
            fx.append(("glow", v3(0, 1.1, 0.5), 0.3 * (1.2 - d), (0.65, 0.25, 1.0), 0.5 * (1 - d)))
    out = []
    ytop_h = ytop if anim != "death" else ytop - (ytop - 0.36) * min(1.0, d * 1.05)
    Lh = L
    out.append(robe_mesh(ytop_h, Lh, d if anim == "death" else 0.0, ph, sway, m, wave=wave))
    # gold hem + collar trim
    # sleeves (trumpet) + bone hands cradling the orb
    for s_, i in ((1, 0), (-1, 1)):
        sh = v3(s_ * 0.22, ytop_h - 0.10, 0.0)
        out += tube([sh, el[i], wr[i] + nz(wr[i] - el[i]) * -0.03], [0.07, 0.10, 0.155], m["robe"], segs=18, n=26, uv=(2, 2))
        out += ring_mesh(wr[i] - nz(wr[i] - el[i]) * 0.02, 0.15, 0.011, m["trim"], normal=wr[i] - el[i], segs=24, tseg=8)
        tgt = orb_c - wr[i]
        out += hand(wr[i], nz(tgt + v3(0, 0.02, 0.10)), v3(0, 1, 0) * 1.0 + v3(s_ * 0.3, 0, 0), m["bone"], size=0.95, curl=0.55)
    # shoulder mantle (draped over the robe, gold-edged) + rope girdle with knotted tassel
    mc = v3(0, ytop_h - 0.075, -0.005)
    out += ell(mc, (0.315, 0.092, 0.225), m["mantle"], R=rot3(tilt * 0.3, 0, 0), e=(0.8, 0.9), uv=(3, 2))
    out += ring_mesh(mc + v3(0, -0.070, 0), 0.285, 0.011, m["trim"], normal=(0, 1, 0), segs=44, tseg=6)
    gy = ytop_h - 0.50 * Lh
    out += ring_mesh(v3(sway * 0.12, gy, 0.0), 0.206, 0.024, m["rope"], normal=(0, 1, 0), segs=34, tseg=8)
    out += tube([v3(0.07, gy - 0.01, 0.17), v3(0.085, gy - 0.12, 0.185), v3(0.075, gy - 0.26, 0.19)], [0.022, 0.026, 0.034], m["rope"], segs=10, n=10, uv=(1, 1))
    # collar, hood, face void, eyes, halo
    hc = v3(0, ytop_h + 0.17, 0.0) + (v3(0, 0, 0) if anim != "death" else v3(0, -0.2 * d, 0.0))
    if anim == "death":
        hc = v3(0, ytop_h + 0.17 - 0.06 * d, 0.12 * d)
    Rh = rot3(head_pitch, 0, 0)
    out += ring_mesh(v3(0, ytop_h - 0.01, 0) + (hc - v3(0, ytop_h + 0.17, 0)) * 0.4, 0.13, 0.034, m["robe"], normal=(0, 1, 0), segs=26)
    out += ell(hc + Rh @ v3(0, 0.0, -0.01), (0.165, 0.215, 0.19), m["robe"], R=Rh, e=(0.85, 0.9), uv=(2, 2))
    out += tube([hc + Rh @ v3(0, 0.12, -0.10), hc + Rh @ v3(0, 0.22, -0.20), hc + Rh @ v3(0, 0.27 - 0.30 * (1 if anim == "death" else 0), -0.42)], [0.095, 0.060, 0.010], m["robe"], segs=14, n=18, uv=(1, 1))
    out += tube([hc + Rh @ v3(0, 0.10, -0.075), hc + Rh @ v3(0, 0.28, -0.09), hc + Rh @ v3(0, 0.45 - 0.28 * (1 if anim == "death" else 0), -0.20)], [0.135, 0.078, 0.008], m["robe"], segs=14, n=20, uv=(1, 1))   # pointed cowl cone
    out += ell(hc + Rh @ v3(0, -0.01, 0.075), (0.115, 0.15, 0.10), m["inner"], R=Rh)
    out += ring_mesh(hc + Rh @ v3(0, -0.005, 0.150), 0.096, 0.014, m["trim"], normal=Rh @ v3(0, 0, 1), segs=34, tseg=8)
    eye_s = 1.0 if anim != "death" else max(0.0, 1.0 - 1.6 * d)
    for s_ in (1, -1):
        if eye_s > 0.05:
            out += ell(hc + Rh @ v3(s_ * 0.042, 0.035, 0.168), (0.034 * eye_s, 0.019 * eye_s, 0.014), m["eye"], R=Rh, nu=12, nv=8)
    out += ell(hc + Rh @ v3(0, -0.075, 0.158), (0.028, 0.045, 0.012), m["bone"], R=Rh, nu=12, nv=8)   # hint of a skull jaw in the dark
    halo_c = hc + v3(0, 0.02, -0.20)
    if anim != "death" or d < 0.5:
        out += ring_mesh(halo_c, 0.36, 0.011, m["trim"], normal=(0, 0, 1), segs=48, tseg=8)
        out += ring_mesh(halo_c, 0.28, 0.006, m["trim"], normal=(0, 0, 1), segs=48, tseg=6)
        for i in range(10):
            a = 2 * PI * (i / 10 + ph * 0.25)
            out += ell(halo_c + v3(0.32 * math.cos(a), 0.32 * math.sin(a), 0.0), (0.020, 0.020, 0.012), m["rune"], nu=8, nv=6)
    # orb with orbiting rings
    if orb_r > 0.012:
        out += sphere(orb_c, orb_r, m["orb"], nu=26, nv=16)
        for j in range(2):
            a = 2 * PI * (ph * 1.0 + 0.5 * j)
            nrm = nz(v3(math.sin(a) * 0.8, 0.6 + 0.4 * j, math.cos(a)))
            out += ring_mesh(orb_c, orb_r * (1.55 + 0.25 * j), 0.0045 + 0.0016 * j, m["trim"], normal=nrm, segs=30, tseg=6)
        fx.append(("glow", orb_c, orb_r * 2.2, (0.65, 0.28, 1.0), 0.38 * orb_i))
    if shards:
        for pos, sz in shards:
            out += [mm.flat() for mm in ell(pos, (sz, sz * 1.8, sz * 0.8), m["orb"], R=rot3(pos[0] * 9, pos[1] * 7, 0), e=(0.6, 0.6), nu=6, nv=4)]
    # tilt the whole figure about the hover centre, then lift to hover height
    if abs(tilt) > 1e-4:
        pv = v3(0, 1.0, 0)
        out = [mm.transformed(xf(mat_t(*pv), mat_rx(tilt), mat_t(*-pv))) for mm in out]
    out = [mm.transformed(mat_t(0, hover, 0)) for mm in out]
    fx = [(f[0], np.asarray(f[1]) + v3(0, hover, 0)) + tuple(f[2:]) for f in fx]
    if anim != "death" or d < 0.2:
        fx.append(("glow", hc + v3(0, hover + 0.0, 0.14), 0.07, (0.75, 0.3, 1.0), 0.35))
    return out, fx


# =========================================================================================== EMBER GARGOYLE
def wing_parts(side, ph, spread, m, lagk=1.0, fold=0.0, S=None, H=None, tips=None, bone_k=1.0):
    """Return meshes of one wing (bones + scalloped membranes) in body-local space."""
    S = v3(side * 0.17, 0.30, -0.05) if S is None else S
    H = v3(side * 0.10, -0.20, -0.12) if H is None else H
    fl = math.sin(2 * PI * ph)
    fl2 = math.sin(2 * PI * ph - 0.55 * lagk)
    fl3 = math.sin(2 * PI * ph - 1.05 * lagk)
    vel = math.cos(2 * PI * ph - 0.9 * lagk)
    a1 = 0.18 + 0.62 * fl - 0.9 * fold
    d1 = nz(v3(side * math.cos(a1), math.sin(a1), -0.30))
    E = S + d1 * 0.40
    a2 = 0.10 + 0.70 * fl2 - 1.2 * fold
    d2 = nz(v3(side * math.cos(a2), math.sin(a2), 0.16 + 0.5 * fold))
    Wr = E + d2 * 0.50 * spread
    z = v3(0, 0, 1.0); zd = nz(z - d2 * float(np.dot(z, d2)))
    nrm = np.cross(d2, zd)
    if nrm[1] < 0:
        nrm = -nrm
    angs = [0.34, -0.10, -0.52, -0.92]; lens = [0.80, 0.88, 0.78, 0.60]
    paths = []
    for a, ln in zip(angs, lens):
        fd = math.cos(a * (1 - 0.7 * fold)) * d2 + math.sin(a * (1 - 0.7 * fold)) * zd
        ln = ln * spread
        tip = Wr + fd * ln - nrm * 0.22 * ln * vel * lagk + (nrm * 0.10 * ln * fl3)
        ctrl = Wr + fd * ln * 0.5 - nrm * 0.10 * ln * vel * lagk
        paths.append(bez2(Wr, ctrl, tip, 10))
    if tips is not None:
        tips.extend(paths)
    body = np.linspace(Wr, H, 10)
    body += np.linspace(0, 1, 10)[:, None] * (-nrm * 0.06 * vel)
    cols = paths + [body]
    ns = 10; sub = 7
    P = []
    for i in range(len(cols) - 1):
        for j in range(sub):
            u = j / sub
            pts = (1 - u) * cols[i] + u * cols[i + 1]
            s = np.linspace(0, 1, ns)[:, None]
            pull = (Wr - pts) * (0.20 * math.sin(PI * u) * s ** 2.2)
            P.append(pts + pull)
    P.append(cols[-1])
    G = np.stack(P, 1)
    out = [grid_mesh(G, m["memb"], uv=(len(cols) - 1, 1), flip=(side < 0))]
    # inner membrane: fan from the hip to the leading edge S-E-Wr
    lead = catmull([S, E, Wr], 14)
    G2 = np.stack([H + (lead - H) * (j / 5) for j in range(6)], 0)
    out.append(grid_mesh(G2, m["memb"], uv=(1, 1), flip=(side > 0)))
    # bones
    out += tube([S, E], [0.040 * bone_k, 0.030 * bone_k], m["bonearm"], segs=10, n=10, uv=(1, 2))
    out += tube([E, Wr], [0.030 * bone_k, 0.021 * bone_k], m["bonearm"], segs=10, n=10, uv=(1, 2))
    out += sphere(E, 0.034 * bone_k, m["bonearm"], nu=12, nv=8); out += sphere(Wr, 0.030 * bone_k, m["bonearm"], nu=12, nv=8)
    for p in paths:
        out += tube(p[::2] if len(p[::2]) >= 3 else p, np.linspace(0.016, 0.004, len(p[::2])) * bone_k, m["bonearm"], segs=7, n=16, uv=(1, 2))
    out += horn(Wr, nz(d2 * 0.6 + v3(0, 0.5, 0.7)), 0.12, 0.016, m["claw"], n=4, segs=7)
    return out


def build_gargoyle(anim, k, n, mo=None):
    m = mats(); fx = []
    if mo:
        m = dict(m, **mo)
    ph = k / n if anim == "walk" else 0.0
    out = []
    pitch, roll, y = 0.34, 0.0, 1.02
    jaw = 0.12; spread = 1.0; fold = 0.0; lagk = 1.0
    armL = (v3(0.22, 0.20, 0.30), v3(0.18, 0.05, 0.42)); armR = (v3(-0.22, 0.20, 0.30), v3(-0.18, 0.05, 0.42))   # (elbow, wrist) tucked
    tail_amp = 0.22; mouth_glow = 0.0; head_pitch = 0.0
    wph = ph
    if anim == "walk":
        y = 1.02 + 0.075 * math.cos(2 * PI * ph + 0.35)
        pitch = 0.30 + 0.07 * math.sin(2 * PI * ph + 1.0)
    elif anim == "attack":
        # 0: rear back, maw glows  1: lunge + spit  2: follow-through  3: recover
        pitch = ky([-0.10, 0.62, 0.44, 0.22], k, n)
        y = ky([1.10, 0.98, 1.0, 1.04], k, n)
        jaw = ky([0.45, 0.85, 0.55, 0.2], k, n)
        mouth_glow = ky([0.8, 1.0, 0.5, 0.0], k, n)
        wph = ky([0.55, 0.00, 0.25, 0.45], k, n)
        _a1 = max(0.0, 1 - abs(ku(k, n, 4) - 1))
        armL = (v3(0.26, 0.35, 0.25 + 0.15 * _a1), v3(0.16, 0.25 + 0.1 * _a1, 0.5 + 0.2 * _a1))
        armR = (v3(-0.26, 0.35, 0.25), v3(-0.16, 0.25, 0.5))
        head_pitch = ky([-0.2, 0.15, 0.1, 0.0], k, n)
        fx.append(("glow", v3(0, 0, 0), 0.0, (1, 0.4, 0.1), 0.0))
    elif anim == "pain":
        pitch = -0.28; y = 1.04; jaw = 0.55; wph = 0.62; lagk = 0.4; head_pitch = -0.4
        armL = (v3(0.34, 0.45, 0.05), v3(0.52, 0.55, 0.10)); armR = (v3(-0.34, 0.45, 0.05), v3(-0.52, 0.55, 0.10))
    elif anim == "death":
        d = ky([0.0, 0.2, 0.42, 0.62, 0.82, 1.0], k, n)
        pitch = 0.3 + 1.0 * d ** 1.3; roll = 1.45 * min(1.0, d * 1.2) * 0.9
        y = 1.02 - 0.82 * d ** 1.55 + 0.05 * math.sin(d * 9) * (1 - d)
        fold = min(1.0, 0.9 * d + 0.0) * 0.9; jaw = 0.7; lagk = 0.5; wph = 0.5 + 0.35 * d
        spread = 1.0 - 0.15 * d; head_pitch = -0.5 * d
        armL = (v3(0.34, 0.35, 0.05), v3(0.55, 0.25, 0.0)); armR = (v3(-0.34, 0.3, 0.1), v3(-0.5, 0.15, 0.05))
    if anim == "wake":
        # Blood-style ambush: a cracked stone statue crouched on its plinth, eyes kindling, dust sifting down -> flash -> the
        # stone shell flips to ember flesh, wings unfurl and the fiend heaves itself into the air.
        t = k / max(1, n - 1)
        ss = lambda x: (lambda q: q * q * (3 - 2 * q))(min(1.0, max(0.0, x)))
        awake = t >= 0.44
        shake = (0.020 * math.sin(k * 2.3) + 0.012 * math.sin(k * 5.1)) * (1.0 if 0.10 < t < 0.52 else 0.0)
        unf = ss((t - 0.50) / 0.42)
        pitch = 1.05 - 0.71 * unf + shake * 3.0; roll = shake; y = 0.76 + 0.26 * ss((t - 0.55) / 0.45)
        fold = 1.0 - unf; spread = 0.7 + 0.3 * unf; wph = 0.5; lagk = 0.6
        jaw = 0.05 + 0.65 * ss((t - 0.44) / 0.10) * (1.0 - ss((t - 0.66) / 0.30)); head_pitch = -0.30 * ss((t - 0.44) / 0.2) * (1.0 - unf)
        mouth_glow = 1.0 * ss((t - 0.44) / 0.1) * (1.0 - ss((t - 0.7) / 0.3))
        armL = (v3(0.24, 0.12, 0.34), v3(0.20, -0.08, 0.50)); armR = (v3(-0.24, 0.12, 0.34), v3(-0.20, -0.08, 0.50))
        if not awake:
            if "stone" not in _M:
                st = ml.rock("gargoyle_stone", seed=66, base=(0.085, 0.082, 0.095), moss=(0.05, 0.065, 0.045), uv=(2, 3))
                _M["stone"] = st
            st = _M["stone"]
            m = dict(m, hide=st, memb=st, horn=st, claw=st, mouth=st)
            fx.append(("glow", v3(0, 0.62, 0.34), 0.10 + 0.10 * ss(t / 0.44), (1.0, 0.42, 0.08), 0.35 + 1.4 * ss(t / 0.44)))
            fx.append(("motes", v3(0, 0.3, 0.1), 0.5, (0.62, 0.60, 0.58), 0.55, 11 + k))
        else:
            fl = max(0.0, 1.0 - (t - 0.44) / 0.22)
            if fl > 0:
                fx.append(("glow", v3(0, 0.30, 0.30), 0.55 + 0.7 * (1 - fl), (1.0, 0.55, 0.15), 2.4 * fl))
                fx.append(("sparks", v3(0, 0.30, 0.30), int(10 + 26 * fl), (1.0, 0.62, 0.2), 40 + k))
            fx.append(("motes", v3(0, 0.1, 0.1), 0.7, (0.62, 0.58, 0.55), 0.45 * (1 - unf), 31 + k))
    # ---- torso / pelvis / neck : one welded sweep
    spine = [v3(0, -0.30, -0.06), v3(0, -0.12, 0.0), v3(0, 0.12, 0.05), v3(0, 0.30, 0.08), v3(0, 0.44, 0.14)]
    out += tube(spine, [(0.115, 0.10), (0.17, 0.135), (0.215, 0.16), (0.17, 0.13), (0.078, 0.07)], m["hide"], segs=22, n=30, uv=(1, 1), up=(1, 0, 0))
    # ---- head
    Rh = rot3(head_pitch + 0.1, 0, 0)
    hc = v3(0, 0.57, 0.20)
    out += ell(hc, (0.138, 0.135, 0.158), m["hide"], R=Rh, uv=(2, 2))
    out += ell(hc + Rh @ v3(0, -0.04, 0.14), (0.080, 0.064, 0.125), m["hide"], R=Rh, uv=(1, 1))          # snout
    out += ell(hc + Rh @ v3(0, -0.098 - 0.08 * jaw, 0.115 + 0.0), (0.066, 0.030, 0.105), m["hide"], R=Rh @ rot3(0.35 * jaw, 0, 0), uv=(1, 1))    # jaw
    out += ell(hc + Rh @ v3(0, -0.078 - 0.03 * jaw, 0.125), (0.050, 0.010 + 0.016 * jaw, 0.088), m["mouth"].with_emis(0.2 + 2.2 * mouth_glow + 0.3 * jaw), R=Rh)  # maw glow
    for s_ in (1, -1):
        out += ell(hc + Rh @ v3(s_ * 0.075, 0.045, 0.105), (0.026, 0.015, 0.017), m["eye_g"], R=Rh @ rot3(0, 0, s_ * 0.5), nu=12, nv=8)
        out += horn(hc + Rh @ v3(s_ * 0.075, 0.09, 0.0), Rh @ v3(s_ * 0.55, 0.30, -0.80), 0.26, 0.046, m["horn"], bend=tuple(Rh @ v3(s_ * 0.2, -0.45, -0.1)), curl=0.55, n=7)
        out += horn(hc + Rh @ v3(s_ * 0.13, 0.0, -0.01), Rh @ v3(s_ * 1.0, 0.35, -0.35), 0.16, 0.030, m["hide"], n=4, segs=8)   # ear
        for i in (-1, 1):
            out += horn(hc + Rh @ v3(s_ * (0.02 + 0.026 * (i > 0)), -0.088 - 0.062 * jaw * 0.2 + (0.0 if i < 0 else -0.01), 0.17 - 0.03 * (i > 0)), Rh @ v3(0, -1.0 if i < 0 else 1.0, 0.1), 0.028, 0.006, m["claw"], n=3, segs=6)
    if mouth_glow > 0.1:
        fx.append(("glow", hc + Rh @ v3(0, -0.06, 0.19), 0.16 * mouth_glow, (1.0, 0.45, 0.1), 0.8 * mouth_glow))
    # ---- arms (clawed), legs (digitigrade, dangling), tail
    for el, wr in (armL, armR):
        side = 1 if el[0] > 0 else -1
        out += tube([v3(side * 0.18, 0.30, 0.03), el, wr], [0.060, 0.048, 0.036], m["hide"], segs=12, n=20, uv=(1, 1))
        out += hand(wr, nz(wr - el), v3(side, 0.2, 0), m["claw"], size=1.05, curl=1.1)
    for side in (1, -1):
        sw = 0.10 * math.sin(2 * PI * ph + (0 if side > 0 else PI))
        hip = v3(side * 0.11, -0.30, -0.03); kn = v3(side * 0.19, -0.44, 0.20 + 0.5 * sw); an = v3(side * 0.14, -0.66, 0.02 + 0.8 * sw)
        out += tube([hip, kn, an], [0.095, 0.064, 0.036], m["hide"], segs=12, n=20, uv=(1, 1))
        for tx in (-0.03, 0.0, 0.03):
            out += tube([an, an + v3(tx, -0.04, 0.07), an + v3(tx * 1.4, -0.10, 0.12)], [0.014, 0.011, 0.005], m["claw"], segs=6, n=8, uv=(1, 1))
        out += tube([an, an + v3(0, -0.02, -0.07), an + v3(0, -0.07, -0.10)], [0.013, 0.010, 0.005], m["claw"], segs=6, n=8, uv=(1, 1))
    tp = []
    for i in range(9):
        t = i / 8
        tp.append(v3(tail_amp * 0.6 * math.sin(2 * PI * (ph - 0.12 * i)) * t, -0.30 - 0.30 * t - 0.12 * math.sin(PI * t) * 0.0 + 0.16 * math.sin(2 * PI * ph + 1.5 * t) * t, -0.10 - 0.55 * t + 0.0))
    out += tube(tp, np.linspace(0.075, 0.010, 9), m["hide"], segs=12, n=34, uv=(1, 3))
    # spade tail-tip
    tl = tp[-1]; td = nz(tp[-1] - tp[-2]); ts_ = nz(np.cross(td, (1, 0, 0)))
    def spade(u, v):
        w = 0.07 * math.sin(PI * min(1, u * 1.0)) * (1 - u) ** 0.4
        return ((v - 0.5) * 2 * w, 0.0 + u * 0.15, 0.0)
    Rt = np.stack([np.cross(td, ts_), td, ts_], 1)
    out += place(lens_plate(spade, lambda u, v: 0.004, m["horn"], nu=12, nv=5), M4(tl, Rt))
    fx.append(("flame", tl, 0.05, 0.14, ph * 6.0 + k, 3 + k, 1.2))
    # ---- wings
    for side in (1, -1):
        out += wing_parts(side, wph, spread, m, lagk=lagk, fold=fold)
    # ---- place in the world: pitch / roll about the centre, hover height
    Rb = rot3(pitch, 0, roll)
    T = M4(v3(0, y, 0), Rb)
    out = [mm.transformed(T) for mm in out]
    fx = [(f[0], (T[:3, :3] @ np.asarray(f[1], float)) + T[:3, 3]) + tuple(f[2:]) for f in fx if f[2] != 0.0]
    return out, fx


BUILDERS = dict(cantor=build_cantor, gargoyle=build_gargoyle)
