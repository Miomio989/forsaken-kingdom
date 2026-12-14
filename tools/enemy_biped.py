"""
Enemy modules: IRON REAVER (axe-hurling armoured brute) and COBALT REVENANT (caped frost knight).
Both are driven by the rigkit Biped skeleton with IK feet / hands, contralateral gait, pelvis bob+sway, heel-strike /
toe-off foot pitch, cloth with delayed secondary motion, and 'fall about the heels' death physics.
build(anim, k, n) -> (meshes, fx)   (model faces +z, y up, feet on y=0, origin at the body centre)
"""
from __future__ import annotations
from rigkit import *

_M = {}


def mats():
    if _M:
        return _M
    iron = ml.metal("reaver_iron", (0.15, 0.155, 0.19), rough=0.40, seed=21, dent=0.95, patina=(0.26, 0.10, 0.04))
    bronze = ml.metal("reaver_bronze", (0.60, 0.40, 0.15), rough=0.33, seed=22, dent=0.5)
    steel = ml.metal("bright_steel", (0.66, 0.68, 0.74), rough=0.22, seed=23, dent=0.35)
    gold = ml.metal("revenant_gold", (0.82, 0.60, 0.20), rough=0.28, seed=24, dent=0.3)
    silver = ml.metal("revenant_plate", (0.52, 0.56, 0.66), rough=0.26, seed=25, dent=0.55, patina=(0.10, 0.16, 0.30))
    _M.update(
        iron=iron, bronze=bronze, steel=steel, gold=gold, silver=silver,
        ogre=ml.leather("ogre_hide", (0.11, 0.145, 0.095), seed=31, rough=0.62, uv=(2, 3)),
        rust=ml.leather("reaver_rust_leather", (0.055, 0.022, 0.017), seed=32, rough=0.7, uv=(2, 3)),
        boot=ml.leather("dark_boot", (0.05, 0.035, 0.03), seed=33, rough=0.55, uv=(2, 2)),
        wood=ml.oak("haft_oak", seed=34, dark=(0.07, 0.04, 0.02), light=(0.24, 0.13, 0.06), rough=0.6),
        horn=ml.wax("reaver_horn", (0.72, 0.66, 0.50)),
        eye_r=ml.flame_core("ember_eye", (1.0, 0.30, 0.06), 3.2),
        eye_c=ml.flame_core("frost_eye", (0.35, 0.85, 1.0), 3.4),
        cobalt=ml.cloth("cobalt_tabard", (0.05, 0.13, 0.46), seed=36, uv=(5, 5)),
        cape=ml.cloth("cobalt_cape", (0.035, 0.08, 0.33), seed=37, uv=(4, 4)),
        under_k=ml.cloth("revenant_gambeson", (0.045, 0.05, 0.085), seed=38, uv=(5, 5)),
        skin_k=ml.leather("revenant_gauntlet", (0.06, 0.06, 0.08), seed=39, rough=0.5, uv=(3, 3)),
        frost=ml.crystal("frost_blade", (0.38, 0.78, 1.0), i=1.7, seed=40),
        cloth_r=ml.cloth("reaver_loincloth", (0.07, 0.02, 0.017), seed=41, uv=(4, 4)),
        cape_r=ml.cloth("reaver_cape", (0.20, 0.014, 0.02), seed=42, uv=(6, 6)),
    )
    return _M


def crimson_mats():
    """CRIMSON REAVER (elite): blood-lacquered plate with gold trim, ash-grey hide, black cloak, glowing blood-edge axes."""
    if "crimson" in _M:
        return _M["crimson"]
    m = dict(mats())
    m.update(iron=ml.metal("crimson_lacquer", (0.36, 0.024, 0.034), rough=0.30, seed=51, dent=0.8, patina=(0.55, 0.12, 0.02)),
             bronze=m["gold"], ogre=ml.leather("crimson_hide", (0.34, 0.21, 0.18), seed=52, rough=0.6, uv=(2, 3)),
             steel=ml.crystal("blood_edge", (1.0, 0.14, 0.07), i=2.0, seed=53),
             eye_r=ml.flame_core("crimson_eye", (1.0, 0.10, 0.03), 4.5),
             cape_r=ml.cloth("crimson_cloak_black", (0.060, 0.012, 0.034), seed=54, uv=(6, 6)),
             horn=ml.wax("crimson_horn", (0.14, 0.11, 0.10)))
    _M["crimson"] = m
    return m


# --------------------------------------------------------------------------------------------- shared motion
def foot_track(p, stride, lift):
    """One foot over a gait cycle -> (z, y, pitch). Stance: heel-strike -> flat -> heel-off; swing: toe-off arc."""
    p = p % 1.0
    if p < 0.5:
        q = p / 0.5
        pitch = float(kf(q, [(0, -0.26), (0.14, 0.0), (0.62, 0.0), (1.0, 0.55)]))
        return stride * (1 - 2 * q), max(pitch, 0.0) * 0.10, pitch
    q = (p - 0.5) / 0.5
    s = q * q * (3 - 2 * q)
    y = lift * (math.sin(PI * q) ** 0.85) * (1.0 + 0.25 * math.sin(PI * q * 2))
    pitch = float(kf(q, [(0, 0.55), (0.30, 0.25), (0.8, -0.18), (1.0, -0.26)]))
    return -stride + 2 * stride * s, y, pitch


def walk_params(phi, B, g):
    """Contralateral gait. g: stride, lift, bob, sway, yaw, lean, width, arm."""
    zl, yl, pl = foot_track(phi, g["stride"], g["lift"])
    zr, yr, pr = foot_track(phi + 0.5, g["stride"], g["lift"])
    w = g["width"]
    bob = -g["bob"] * math.cos(4 * PI * phi)
    sway = g["sway"] * math.sin(2 * PI * phi)
    P = dict(pel=(sway, B.rest_pel - g["bob"] * 0.6 + bob, 0.0),
             pel_rot=(0.0, -g["yaw"] * math.cos(2 * PI * phi), -0.045 * math.sin(2 * PI * phi)),
             spine_rot=(g["lean"] + 0.03 * math.cos(4 * PI * phi), g["yaw"] * 1.7 * math.cos(2 * PI * phi), 0.04 * math.sin(2 * PI * phi)),
             head_rot=(-g["lean"] * 0.8, -g["yaw"] * 0.9 * math.cos(2 * PI * phi), 0.0),
             footL=(w, yl, zl), footR=(-w, yr, zr), footL_rot=(pl, 0, 0), footR_rot=(pr, 0, 0),
             kneeL=(0.25, 0.1, 1.0), kneeR=(-0.25, 0.1, 1.0))
    return P, (zl, zr)


# --------------------------------------------------------------------------------------------- IRON REAVER
def reaver_biped():
    return Biped(hip_w=0.165, sh_w=0.335, thigh=0.47, shin=0.47, ankle=0.10, spine=0.56, neck=0.10, uarm=0.34, farm=0.32, head_r=0.15)


def axe_meshes(origin, haft_dir, face_dir, m, length=0.95, scale=1.0):
    """Bearded battle axe. origin = haft butt, haft_dir = along the handle, face_dir = direction the bit faces."""
    hd = nz(np.asarray(haft_dir, float)); fd = np.asarray(face_dir, float); fd = nz(fd - hd * float(np.dot(fd, hd)))
    nrm = np.cross(hd, fd)
    R = np.stack([fd, hd, nrm], 1)
    L = length * scale
    out = tube([origin, origin + hd * L * 0.5, origin + hd * L], [0.022 * scale, 0.020 * scale, 0.021 * scale], m["wood"], segs=10, n=14, uv=(1, 3))
    top = origin + hd * L * 0.90
    # head: socket collar + bearded crescent blade (lens section, bevel to the edge)
    out += ell(origin + hd * L * 0.88, (0.036 * scale, 0.07 * scale, 0.036 * scale), m["iron"], R=R, nu=14, nv=10)
    def fn(u, v):
        e = (0.215 * math.sqrt(max(1 - (2 * u - 1) ** 2, 0.0)) + 0.015) * v * scale
        y = (u - 0.5) * (0.10 + 0.30 * v) * scale
        sag = 0.06 * (v ** 2) * (1 - (2 * u - 1) ** 2)
        return (e + 0.03 * scale, y + 0.01 * scale, 0.0)
    plate = lens_plate(fn, lambda u, v: 0.017 * scale * (1 - v ** 1.6) + 0.002, m["steel"], nu=24, nv=9)
    out += place(plate, M4(top - hd * 0.02 * scale, R))
    # spike on the poll
    out += horn(top + hd * 0.02 * scale, hd, 0.17 * scale, 0.02 * scale, m["iron"], bend=(0, 0, 0), curl=0.0, n=4, segs=8)
    return out


def reaver_pose(anim, k, n, B):
    """-> (pose kwargs, extras dict(axe_r, axe_l, fall))."""
    ex = dict(axe_r=True, axe_l=True, fall=None, dead_axes=False, hold=None)
    if anim in ("walk", "idle"):
        phi = k / n
        g = dict(stride=0.30, lift=0.15, bob=0.040, sway=0.038, yaw=0.13, lean=0.16, width=0.20, arm=0.22)
        P, (zl, zr) = walk_params(phi, B, g)
        # arms hang heavy and swing contralaterally, axes carried low
        P["handL"] = (0.46, 0.80, -0.03 - 0.45 * zr * 1.0 + 0.10)
        P["handR"] = (-0.46, 0.80, -0.03 - 0.45 * zl * 1.0 + 0.10)
        P["handL"] = (0.46, 0.86 + 0.02 * math.cos(4 * PI * phi), 0.10 - zl * 0.55)
        P["handR"] = (-0.46, 0.86 + 0.02 * math.cos(4 * PI * phi), 0.10 - zr * 0.55)
        ex["hold"] = dict(L=(0.2, 0.9, 0.35), R=(-0.2, 0.9, 0.35))
        return P, ex
    if anim == "attack":
        # 0 wind-up (axe behind the head, chest coiled), 1 release, 2 follow-through (axe gone), 3 recover
        S = ky([dict(pel=(0.0, B.rest_pel - 0.05, -0.05), pel_rot=(0, 0.35, 0), spine_rot=(-0.10, -0.75, 0.0), head_rot=(0.05, 0.45, 0), handR=(-0.36, 2.02, -0.28),
                  handL=(0.50, 1.15, 0.28), footL=(0.20, 0, 0.22), footR=(-0.24, 0, -0.30)),
             dict(pel=(0.0, B.rest_pel - 0.10, 0.12), pel_rot=(0, -0.2, 0), spine_rot=(0.30, 0.30, 0.0), head_rot=(-0.1, -0.2, 0), handR=(-0.22, 1.58, 0.80),
                  handL=(0.46, 1.0, 0.0), footL=(0.20, 0, 0.30), footR=(-0.24, 0, -0.26)),
             dict(pel=(0.0, B.rest_pel - 0.13, 0.17), pel_rot=(0, -0.35, 0), spine_rot=(0.42, 0.55, 0.0), head_rot=(-0.2, -0.3, 0), handR=(-0.05, 1.10, 0.88),
                  handL=(0.44, 0.95, -0.10), footL=(0.20, 0, 0.32), footR=(-0.24, 0, -0.22)),
             dict(pel=(0.0, B.rest_pel - 0.06, 0.04), pel_rot=(0, -0.1, 0), spine_rot=(0.20, 0.10, 0.0), head_rot=(-0.05, 0, 0), handR=(-0.40, 0.90, 0.25),
                  handL=(0.46, 0.90, 0.10), footL=(0.20, 0, 0.20), footR=(-0.22, 0, -0.18))], k, n)
        P = dict(S)
        P.setdefault("footL_rot", (0, 0, 0)); P.setdefault("footR_rot", (0, 0, 0))
        ex["axe_r"] = ku(k, n, 4) < 1.5
        ex["hold"] = dict(L=(0.2, 0.9, 0.35), R=tuple(ky([(-0.1, 1.0, -0.6), (0.0, 1.0, 0.7), (-0.2, 0.9, 0.3), (-0.2, 0.9, 0.3)], k, n)))
        return P, ex
    if anim == "pain":
        P = dict(pel=(0.0, B.rest_pel - 0.07, -0.10), pel_rot=(-0.05, 0.1, 0), spine_rot=(-0.34, 0.25, 0.1), head_rot=(-0.35, 0.2, 0),
                 handL=(0.70, 1.0, -0.10), handR=(-0.66, 1.15, -0.05), footL=(0.22, 0, 0.18), footR=(-0.24, 0, -0.22),
                 poleL=(0.5, 0.2, -0.6), poleR=(-0.5, 0.2, -0.6))
        ex["hold"] = dict(L=(0.5, 0.8, 0.3), R=(-0.5, 0.8, 0.3))
        return P, ex
    if anim == "death":
        pel_dy = ky([0.05, 0.22, 0.30, 0.34, 0.36, 0.36], k, n)
        th = ky([0.0, 0.0, 0.38, 0.95, 1.42, 1.5708], k, n)
        P = dict(pel=(0.0, B.rest_pel - pel_dy, -0.10 - 0.10 * ku(k, n, 6) * 0.4), pel_rot=(0.0, 0.0, 0), spine_rot=(-0.30 - 0.10 * min(k, 3), 0.15, 0), head_rot=(-0.4, 0.1, 0),
                 handL=(0.80, 1.05 + 0.05 * ku(k, n, 6), -0.1), handR=(-0.8, 1.0 + 0.05 * ku(k, n, 6), -0.1), footL=(0.24, 0, 0.16), footR=(-0.26, 0, -0.2),
                 poleL=(0.5, 0.2, -0.6), poleR=(-0.5, 0.2, -0.6))
        ex["fall"] = th
        ex["axe_r"] = ex["axe_l"] = ku(k, n, 6) < 1.5
        ex["dead_axes"] = ku(k, n, 6) >= 1.5
        ex["hold"] = dict(L=(0.5, 0.8, 0.3), R=(-0.5, 0.8, 0.3))
        return P, ex
    raise ValueError(anim)


def build_reaver(anim, k, n, variant=None):
    m = crimson_mats() if variant == "crimson" else mats(); B = reaver_biped()
    P, ex = reaver_pose(anim, k, n, B)
    J = B.solve(**P)
    out = skin_biped(J, B, dict(skin=m["ogre"], under=m["rust"], boot=m["boot"]), boot_s=1.35,
                     torso_r=dict(pel=(0.225, 0.150), waist=(0.215, 0.160), chest=(0.29, 0.18), neck=(0.12, 0.11)),
                     limb_r=dict(thigh=0.138, knee=0.104, ankle=0.072, uarm=0.100, elbow=0.082, wrist=0.064))
    Rc, Rp = J["Rc"], J["Rp"]
    # ---- cuirass: breastplate + backplate + banded belly lames (the belly ring follows the lower spine)
    out += tube([J["waist"] + Rc @ v3(0, -0.02, 0), J["chest"] + Rc @ v3(0, -0.04, 0), J["neckb"] + Rc @ v3(0, -0.02, 0)],
                [(0.250, 0.185), (0.350, 0.225), (0.180, 0.150)], m["iron"], segs=30, n=40, uv=(2, 2), up=tuple(Rc @ v3(1, 0, 0)))
    out += tube([J["waist"] + Rc @ v3(0, 0.0, 0.17), J["chest"] + Rc @ v3(0, 0.02, 0.222), J["chest"] + Rc @ v3(0, 0.16, 0.20)], [0.018, 0.024, 0.016], m["bronze"], segs=10, n=16, uv=(1, 3))
    out += ring_mesh(J["chest"] + Rc @ v3(0, 0.02, 0.02), 0.20, 0.022, m["bronze"], normal=Rc @ v3(0, 1, 0), segs=36)
    for i, f in enumerate((0.05, 0.32, 0.62)):
        c = lerp(J["waist"], J["pel"], f) + J["Rlow"] @ v3(0, 0.0, 0.0)
        out += ring_mesh(c, 0.205 - 0.012 * i, 0.030, m["iron"], normal=J["Rlow"] @ v3(0, 1, 0), segs=34)
    out += ell(J["chest"] + Rc @ v3(0, 0.02, 0.215), (0.045, 0.058, 0.025), m["bronze"], R=Rc, nu=16, nv=10)   # chest boss
    # ---- pauldrons with spikes, bracers, knee cops, greaves, tassets
    for s_, nm in ((1, "L"), (-1, "R")):
        sh = J["sh" + nm]
        out += ell(sh + Rc @ v3(s_ * 0.06, 0.065, 0), (0.200, 0.115, 0.185), m["iron"], R=Rc @ rot3(0, 0, s_ * -0.35), e=(0.72, 0.78), nu=32, nv=18, uv=(2, 2))
        out += ell(sh + Rc @ v3(s_ * 0.105, 0.000, 0), (0.175, 0.080, 0.165), m["iron"], R=Rc @ rot3(0, 0, s_ * -0.55), e=(0.65, 0.75), nu=28, nv=14)
        out += ring_mesh(sh + Rc @ v3(s_ * 0.06, 0.03, 0), 0.178, 0.016, m["bronze"], normal=Rc @ rot3(0, 0, s_ * -0.35) @ v3(0, 1, 0), segs=26, tseg=8)
        out += horn(sh + Rc @ v3(s_ * 0.02, 0.15, 0.06), Rc @ v3(s_ * 0.2, 1.0, 0.3), 0.14, 0.032, m["bronze"], n=4, segs=10)
        out += horn(sh + Rc @ v3(s_ * 0.06, 0.12, 0), Rc @ v3(s_ * 0.5, 1.0, -0.1), 0.19, 0.036, m["iron"], bend=(0, 0, 0.0), curl=0.0, n=4, segs=10)
        el, wr = J["el" + nm], J["wr" + nm]
        out += tube([lerp(el, wr, 0.22), lerp(el, wr, 0.6), lerp(el, wr, 0.97)], [0.092, 0.084, 0.076], m["iron"], segs=16, n=12, uv=(1, 1), round_ends=False, caps=False)
        out += sphere(el, 0.078, m["iron"])
        kn, an, hp = J["knee" + nm], J["ankle" + nm], J["hip" + nm]
        out += blk(kn + v3(0, 0.0, 0.07), (0.075, 0.085, 0.055), m["iron"], R=J["Rp"], r=0.45)
        out += horn(kn + v3(0, 0, 0.11), (0, 0.0, 1.0), 0.09, 0.022, m["bronze"], n=3, segs=8)
        out += tube([lerp(kn, an, 0.18), lerp(kn, an, 0.55), lerp(kn, an, 0.95)], [0.120, 0.104, 0.086], m["iron"], segs=18, n=10, uv=(1, 1), round_ends=False, caps=False)
        out += tube([lerp(hp, kn, 0.06), lerp(hp, kn, 0.5), lerp(hp, kn, 0.95)], [0.162, 0.142, 0.118], m["rust"], segs=20, n=12, uv=(1, 2), round_ends=False, caps=False)
        out += blk(lerp(hp, kn, 0.42) + Rp @ v3(s_ * 0.02, 0, 0.12), (0.100, 0.150, 0.040), m["iron"], R=Rp, r=0.45)
        out += ell(kn + Rp @ v3(0, 0.0, 0.065), (0.115, 0.105, 0.090), m["iron"], R=Rp, e=(0.75, 0.75), nu=24, nv=14)
    # ---- loincloth (hangs with delayed sway)
    ph = k / n if anim in ("walk", "idle") else 0.0
    for off, wdt in ((0.0, 0.17),):
        rows, cols = 7, 8
        G = np.zeros((rows, cols, 3))
        for r in range(rows):
            t = r / (rows - 1)
            for c in range(cols):
                u = c / (cols - 1) * 2 - 1
                lag = math.sin(4 * PI * ph - 1.4 * t) * 0.05 * t
                loc = v3(u * (wdt + 0.05 * t), -0.04 - 0.55 * t, 0.17 + 0.03 * t + lag + 0.05 * t * u * u)
                G[r, c] = J["pel"] + Rp @ loc
        out.append(grid_mesh(G, m["cloth_r"], uv=(2, 2)))
    out += revenant_cape(J, m, ph, 0.07 if anim in ("walk", "idle") else 0.12, mat="cape_r", w=1.12, back=0.10, drop=0.82, rag=1.0)
    # ---- helm: iron skull, brow ridge, eye slit (emissive), tusked jaw guard, two big horns
    hd, Rh = J["head"], J["Rh"]
    prof = [(0.130, -0.150), (0.175, -0.120), (0.200, -0.050), (0.205, 0.030), (0.190, 0.100), (0.150, 0.158), (0.090, 0.200), (0.0, 0.222)]
    out += place(lathe(prof, m["iron"], segs=40, uv=(2, 1)), M4(hd, Rh @ np.diag([0.95, 1.0, 1.08])))
    out += ell(hd + Rh @ v3(0, -0.05, 0.12), (0.150, 0.130, 0.100), m["iron"], R=Rh, e=(0.72, 0.85), nu=30, nv=16, uv=(2, 2))
    out += ell(hd + Rh @ v3(0, 0.07, 0.15), (0.165, 0.045, 0.070), m["bronze"], R=Rh @ rot3(-0.25, 0, 0), e=(0.7, 0.8), nu=26, nv=12)
    out += blk(hd + Rh @ v3(0, 0.020, 0.205), (0.135, 0.017, 0.030), m["eye_r"], R=Rh, r=0.5)
    out += tube([hd + Rh @ v3(-0.11, -0.04, 0.06), hd + Rh @ v3(0, -0.12, 0.13), hd + Rh @ v3(0.11, -0.04, 0.06)], [0.025, 0.028, 0.025], m["iron"], segs=10, n=14)
    for s_ in (1, -1):
        out += horn(hd + Rh @ v3(s_ * 0.14, 0.08, 0.0), Rh @ v3(s_ * 1.0, 0.10, 0.0), 0.27, 0.058, m["horn"], bend=tuple(Rh @ v3(s_ * -0.15, 1.0, 0.55)), curl=0.50, n=8)
        out += ring_mesh(hd + Rh @ v3(s_ * 0.15, 0.08, 0.0), 0.058, 0.017, m["bronze"], normal=Rh @ v3(s_ * 1.0, 0.10, 0.0), segs=18, tseg=8)
        out += horn(hd + Rh @ v3(s_ * 0.05, -0.115, 0.12), Rh @ v3(s_ * 0.35, 0.65, 0.9), 0.10, 0.017, m["horn"], n=4, segs=8)
    # ---- hands + axes
    hold = ex["hold"]
    for s_, nm, key, has in ((1, "L", "L", ex["axe_l"]), (-1, "R", "R", ex["axe_r"])):
        wr, el = J["wr" + nm], J["el" + nm]
        fwd = nz(wr - el)
        axis = nz(Rc @ v3(0.15 * s_, 0.2, 1.0)) if has else Rc @ v3(s_, 0, 0)
        out += hand(wr, fwd, axis, m["ogre"], size=1.45, curl=1.25 if has else 0.7)
        if has:
            hv = nz(v3(*hold[key]))
            c = wr + fwd * 0.115
            face = Rc @ v3(0, 0, 1.0)
            out += axe_meshes(c - hv * 0.30, hv, face, m)
    out = [mm for mm in out]
    fx = []
    if ex["dead_axes"]:
        # axes slid out of the dead hands onto the flagstones (placed in the fallen frame, after the body rotation)
        pass
    return finish_fall(out, ex, B, m), fx


def finish_fall(meshes, ex, B, m, pivot=(0.0, 0.0, -0.12), thick=0.20):
    th = ex.get("fall")
    if th is None:
        return meshes
    Rg = mat_rx(-th)
    pv = np.asarray(pivot, float)
    T = xf(mat_t(*(pv + v3(0, thick * math.sin(th) + (0.03 if th > 1.4 else 0.0), -0.05 * math.sin(th)))), Rg, mat_t(*(-pv)))
    out = [mm.transformed(T) for mm in meshes]
    # keep the corpse ON the flagstones (nothing below y=0) and ease it towards the sprite centre as it settles, so the
    # fallen body never leaves the frame (v0.00.00.00.5 [5/8])
    allp = np.vstack([mm.P for mm in out])
    w = float(np.clip((th - 0.5) / (1.5708 - 0.5), 0.0, 1.0))
    zc = 0.5 * (float(allp[:, 2].min()) + float(allp[:, 2].max()))
    dy = max(0.0, -float(allp[:, 1].min()))
    if dy > 1e-4 or w > 0.0:
        out = [mm.transformed(M4(v3(0.0, dy, -zc * w))) for mm in out]
    if ex.get("dead_axes"):
        for (x, z, a) in ((0.85, 0.30, 0.6), (-0.9, -0.1, -1.2)):
            axm = axe_meshes(v3(0, 0.03, 0), (math.sin(a), 0, math.cos(a)), (0, 1, 0), m)
            out += place(axm, M4(v3(x, 0.0, z)))
    return out


# --------------------------------------------------------------------------------------------- COBALT REVENANT
def revenant_biped():
    return Biped(hip_w=0.150, sh_w=0.300, thigh=0.43, shin=0.44, ankle=0.10, spine=0.56, neck=0.085, uarm=0.30, farm=0.29, head_r=0.14)


def sword_meshes(origin, blade_dir, flat_dir, m, L=1.05):
    bd = nz(np.asarray(blade_dir, float)); fl = np.asarray(flat_dir, float); fl = nz(fl - bd * float(np.dot(fl, bd)))
    nrm = np.cross(fl, bd)
    R = np.stack([fl, bd, nrm], 1)
    out = []
    out += tube([origin - bd * 0.20, origin - bd * 0.10, origin], [0.020, 0.019, 0.018], m["skin_k"], segs=10, n=12, uv=(1, 2))
    out += ell(origin - bd * 0.215, (0.03, 0.03, 0.03), m["gold"], nu=14, nv=10)
    out += blk(origin + bd * 0.01, (0.15, 0.018, 0.026), m["gold"], R=R, r=0.4)
    out += ell(origin + fl * 0.15 + bd * 0.01, (0.016, 0.016, 0.016), m["gold"], nu=10, nv=8)
    out += ell(origin - fl * 0.15 + bd * 0.01, (0.016, 0.016, 0.016), m["gold"], nu=10, nv=8)
    def fn(u, v):
        w = 0.040 * (1 - u ** 3.5) + 0.002
        return ((v - 0.5) * 2 * w, 0.03 + u * L, 0.0)
    out += place(lens_plate(fn, lambda u, v: 0.0065 * (1 - abs(2 * v - 1) ** 1.2) * (1 - 0.4 * u) + 0.0008, m["frost"], nu=26, nv=9), M4(origin, R))
    return out


def shield_meshes(c, R, m):
    def fn(u, v):
        y = 0.38 - u * 0.86
        w = 0.22 * (1 - u ** 2.3) * (1.0 if u > 0.0 else 1.0)
        x = (v - 0.5) * 2 * w
        return (x, y, -0.55 * x * x - 0.02 * (1 - u))
    out = place(lens_plate(fn, lambda u, v: 0.012, m["silver"], nu=22, nv=14), M4(c, R))
    out += ell(c + R @ v3(0, 0.02, 0.025), (0.055, 0.055, 0.028), m["gold"], R=R, nu=16, nv=10)
    # trident emblem (gold tubes) + rim
    for dx in (-0.065, 0.0, 0.065):
        out += tube([c + R @ v3(dx, -0.20, 0.014), c + R @ v3(dx, 0.04 + (0.05 if dx == 0 else 0), 0.014)], [0.008, 0.007], m["gold"], segs=8, n=6, uv=(1, 1))
    out += tube([c + R @ v3(-0.065, -0.09, 0.016), c + R @ v3(0.0, -0.12, 0.016), c + R @ v3(0.065, -0.09, 0.016)], [0.008, 0.008, 0.008], m["gold"], segs=8, n=10, uv=(1, 1))
    out += tube([c + R @ v3(0, -0.2, 0.014), c + R @ v3(0, -0.34, 0.01)], [0.012, 0.01], m["gold"], segs=8, n=6, uv=(1, 1))
    return out


def revenant_cape(J, m, ph, amp, mat="cape", w=1.0, back=0.0, drop=1.0, rag=0.0):
    """Cloth grid with travelling wave, layered pleats and a per-column jittered (ragged) hem."""
    rows, cols = 16, 15
    G = np.zeros((rows, cols, 3)); Rc = J["Rc"]
    top = J["chest"] + Rc @ v3(0, 0.20, -0.15 - back)
    for r in range(rows):
        t = r / (rows - 1)
        for c in range(cols):
            u = c / (cols - 1) * 2 - 1
            wave = math.sin(2 * PI * ph - 1.6 * t) * amp * (t ** 1.2)
            pleat = (0.036 * math.sin(u * 6.5 + 0.8 + t * 1.6) + 0.017 * math.sin(u * 13.0 + 2.1 - t * 2.2)) * (0.25 + t)
            jit = 0.5 + 0.5 * math.sin(c * 2.9 + 1.3) * math.cos(c * 1.7 + 0.4)
            hem = 1.0 - rag * 0.17 * jit * (t ** 6) * (1.0 + 0.5 * abs(u))
            loc = v3(u * (0.26 + 0.14 * t) * w * (1 - 0.05 * rag * jit * t ** 6), -1.12 * t * drop * hem, -0.04 - 0.07 * t - pleat - 0.06 * t * t * (1 - u * u))
            wl = loc + v3(0.04 * u * t * math.sin(2 * PI * ph - 1.0 * t) * amp * 4, 0, -wave - 0.05 * t * amp * 3 * (1 - u * u))
            blend = min(1.0, t * 1.25)
            G[r, c] = top + (Rc @ loc) * (1 - blend) + (J["Rp"] @ loc) * blend + v3(0, 0, wl[2] - loc[2]) + v3(wl[0] - loc[0], 0, 0)
    return [grid_mesh(G, m[mat], uv=(2, 3))]


def revenant_pose(anim, k, n, B):
    ex = dict(fall=None, sword=True, shield=True, hold=None, cape_amp=0.06, ph=0.0, dead_sword=False)
    if anim in ("walk", "idle"):
        phi = k / n
        g = dict(stride=0.27, lift=0.11, bob=0.030, sway=0.022, yaw=0.10, lean=0.07, width=0.13, arm=0.18)
        P, (zl, zr) = walk_params(phi, B, g)
        P["handL"] = (0.36, 1.22, 0.30 - zl * 0.20)          # shield arm: guard position, steady
        P["handR"] = (-0.30, 0.96, 0.12 - zr * 0.30)           # sword arm: low carry, light swing
        P["poleL"] = (0.8, -0.2, -0.4); P["poleR"] = (-0.6, -0.2, -0.5)
        ex.update(ph=phi, hold=dict(R=(0.0, 0.55, 0.85 - 0.0)), cape_amp=0.075)
        return P, ex
    if anim == "attack":
        S = ky([dict(pel=(0, B.rest_pel - 0.03, -0.04), pel_rot=(0, -0.28, 0), spine_rot=(-0.12, -0.45, 0.0), head_rot=(0.0, 0.3, 0), handR=(-0.18, 2.00, -0.10),
                  handL=(0.40, 1.18, 0.30), footL=(0.14, 0, 0.26), footR=(-0.14, 0, -0.26)),
             dict(pel=(0, B.rest_pel - 0.08, 0.10), pel_rot=(0, 0.1, 0), spine_rot=(0.30, 0.15, 0.0), head_rot=(0.1, -0.1, 0), handR=(-0.12, 1.40, 0.85),
                  handL=(0.40, 1.15, 0.32), footL=(0.14, 0, 0.36), footR=(-0.14, 0, -0.22)),
             dict(pel=(0, B.rest_pel - 0.11, 0.14), pel_rot=(0, 0.22, 0), spine_rot=(0.46, 0.3, 0.0), head_rot=(0.15, -0.15, 0), handR=(0.02, 0.62, 0.80),
                  handL=(0.38, 1.1, 0.30), footL=(0.14, 0, 0.40), footR=(-0.14, 0, -0.20)),
             dict(pel=(0, B.rest_pel - 0.05, 0.03), pel_rot=(0, 0.05, 0), spine_rot=(0.18, 0.1, 0.0), head_rot=(0.0, 0, 0), handR=(-0.25, 0.95, 0.35),
                  handL=(0.38, 1.15, 0.30), footL=(0.14, 0, 0.28), footR=(-0.14, 0, -0.20))], k, n)
        P = dict(S); P["poleR"] = (-0.5, 0.3, -0.5); P["poleL"] = (0.8, -0.2, -0.4)
        sw = ky([(0.0, 0.85, -0.45), (0.0, 0.25, 0.95), (0.0, -0.45, 0.9), (0.0, 0.5, 0.85)], k, n)
        ex.update(hold=dict(R=sw), ph=0.2 * ku(k, n, 4), cape_amp=ky([0.05, 0.12, 0.16, 0.09], k, n))
        return P, ex
    if anim == "pain":
        P = dict(pel=(0, B.rest_pel - 0.05, -0.08), pel_rot=(-0.04, 0.1, 0), spine_rot=(-0.30, 0.2, 0.08), head_rot=(-0.3, 0.15, 0),
                 handL=(0.50, 1.20, 0.40), handR=(-0.50, 1.05, 0.10), footL=(0.15, 0, 0.20), footR=(-0.15, 0, -0.22), poleL=(0.8, 0, -0.4), poleR=(-0.5, 0.2, -0.5))
        ex.update(hold=dict(R=(0.0, 0.6, 0.8)), cape_amp=0.12)
        return P, ex
    if anim == "death":
        th = ky([0.0, 0.0, 0.35, 0.9, 1.4, 1.5708], k, n)
        P = dict(pel=(0, B.rest_pel - ky([0.04, 0.16, 0.28, 0.36, 0.38, 0.38], k, n), -0.08 - 0.04 * ku(k, n, 6)), pel_rot=(0, 0, 0), spine_rot=(-0.25 - 0.1 * min(ku(k, n, 6), 3), 0.1, 0),
                 head_rot=(-0.3, 0, 0), handL=(0.62, 1.0 + 0.06 * ku(k, n, 6), 0.0), handR=(-0.62, 0.9 + 0.05 * ku(k, n, 6), 0.0), footL=(0.16, 0, 0.14), footR=(-0.16, 0, -0.2),
                 poleL=(0.8, 0, -0.4), poleR=(-0.5, 0.2, -0.5))
        ex.update(fall=th, sword=ku(k, n, 6) < 2.5, shield=ku(k, n, 6) < 2.5, dead_sword=ku(k, n, 6) >= 2.5, hold=dict(R=(0.0, 0.6, 0.8)), cape_amp=0.14, ph=0.1 * ku(k, n, 6))
        return P, ex
    raise ValueError(anim)


def build_revenant(anim, k, n):
    m = mats(); B = revenant_biped()
    P, ex = revenant_pose(anim, k, n, B)
    J = B.solve(**P)
    out = skin_biped(J, B, dict(skin=m["skin_k"], under=m["under_k"], boot=m["silver"]), boot_s=1.3,
                     torso_r=dict(pel=(0.205, 0.145), waist=(0.170, 0.128), chest=(0.285, 0.185), neck=(0.095, 0.095)),
                     limb_r=dict(thigh=0.118, knee=0.090, ankle=0.066, uarm=0.080, elbow=0.064, wrist=0.052))
    Rc, Rp = J["Rc"], J["Rp"]
    xs = tuple(Rc @ v3(1, 0, 0))
    # ---- cuirass: ONE lofted plate shell (V-taper: hip -> waist -> broad chest -> sloped shoulder line), gold keel + trim
    out += tube([J["pel"] + Rp @ v3(0, -0.01, 0), J["waist"], J["chest"] + Rc @ v3(0, -0.03, 0), J["neckb"] + Rc @ v3(0, -0.015, 0)],
                [(0.222, 0.160), (0.186, 0.142), (0.318, 0.206), (0.148, 0.126)], m["silver"], segs=28, n=44, uv=(2, 2), up=xs)
    out += tube([J["waist"] + Rc @ v3(0, 0.02, 0.150), J["chest"] + Rc @ v3(0, 0.02, 0.208), J["chest"] + Rc @ v3(0, 0.15, 0.188)],
                [0.017, 0.022, 0.015], m["gold"], segs=10, n=18, uv=(1, 3))
    out += ell(J["chest"] + Rc @ v3(0, 0.05, 0.210), (0.050, 0.068, 0.022), m["gold"], R=Rc, nu=16, nv=10)
    out += ring_mesh(J["neckb"] + Rc @ v3(0, -0.03, 0), 0.128, 0.034, m["silver"], normal=Rc @ v3(0, 1, 0), segs=28)
    out += ring_mesh(J["neckb"] + Rc @ v3(0, -0.055, 0), 0.150, 0.016, m["gold"], normal=Rc @ v3(0, 1, 0), segs=28, tseg=8)
    out += ring_mesh(lerp(J["waist"], J["pel"], 0.12), 0.190, 0.016, m["gold"], normal=J["Rlow"] @ v3(0, 1, 0), segs=28, tseg=8)
    out += tube([J["pel"] + Rp @ v3(-0.225, -0.015, 0.0), J["pel"] + Rp @ v3(0.0, -0.03, 0.175), J["pel"] + Rp @ v3(0.225, -0.015, 0.0)], [0.038, 0.040, 0.038], m["skin_k"], segs=12, n=26, uv=(4, 1))
    out += blk(J["pel"] + Rp @ v3(0, -0.03, 0.205), (0.058, 0.058, 0.022), m["gold"], R=Rp, r=0.55)
    # fauld lames (three overlapping curved skirts) + side tassets
    for i, (dy, wd) in enumerate(((-0.12, 0.232), (-0.20, 0.215), (-0.28, 0.195))):
        out += tube([J["pel"] + Rp @ v3(-wd, dy + 0.05, -0.02), J["pel"] + Rp @ v3(-wd * 0.62, dy, 0.165 - 0.02 * i), J["pel"] + Rp @ v3(0.0, dy - 0.01, 0.200 - 0.02 * i),
                     J["pel"] + Rp @ v3(wd * 0.62, dy, 0.165 - 0.02 * i), J["pel"] + Rp @ v3(wd, dy + 0.05, -0.02)],
                    [0.050, 0.052, 0.054, 0.052, 0.050], m["silver"], segs=12, n=34, uv=(3, 1), round_ends=True)
    for s_, nm in ((1, "L"), (-1, "R")):
        sh = J["sh" + nm]
        # domed pauldron: big shoulder cop + two lames + gold rim and a spiked finial
        out += ell(sh + Rc @ v3(s_ * 0.045, 0.060, 0.0), (0.170, 0.105, 0.150), m["silver"], R=Rc @ rot3(0, 0, s_ * -0.28), e=(0.72, 0.78), nu=32, nv=18, uv=(2, 2))
        out += ell(sh + Rc @ v3(s_ * 0.085, -0.010, 0.0), (0.150, 0.060, 0.135), m["silver"], R=Rc @ rot3(0, 0, s_ * -0.42), e=(0.6, 0.7), nu=28, nv=14)
        out += ell(sh + Rc @ v3(s_ * 0.120, -0.070, 0.0), (0.125, 0.052, 0.115), m["silver"], R=Rc @ rot3(0, 0, s_ * -0.55), e=(0.6, 0.7), nu=26, nv=12)
        out += ring_mesh(sh + Rc @ v3(s_ * 0.050, 0.020, 0.0), 0.150, 0.014, m["gold"], normal=Rc @ rot3(0, 0, s_ * -0.28) @ v3(0, 1, 0), segs=26, tseg=8)
        out += horn(sh + Rc @ v3(s_ * 0.075, 0.150, 0.0), Rc @ v3(s_ * 0.35, 1.0, 0.0), 0.10, 0.030, m["gold"], n=5, segs=10)
        el, wr = J["el" + nm], J["wr" + nm]
        # sleeves of plate: rerebrace (upper) + vambrace (lower), couter cop with spike, flared gauntlet cuff
        out += tube([lerp(J["sh" + nm], el, 0.10), lerp(J["sh" + nm], el, 0.55), lerp(J["sh" + nm], el, 0.97)], [0.096, 0.088, 0.080], m["silver"], segs=18, n=14, uv=(1, 1), round_ends=False, caps=False)
        out += tube([lerp(el, wr, 0.04), lerp(el, wr, 0.45), lerp(el, wr, 0.98)], [0.082, 0.078, 0.066], m["silver"], segs=18, n=14, uv=(1, 1), round_ends=False, caps=False)
        out += tube([lerp(el, wr, 0.82), lerp(el, wr, 0.99), wr + nz(wr - el) * 0.05], [0.066, 0.072, 0.078], m["gold"], segs=16, n=8, uv=(2, 1), round_ends=False, caps=False)
        out += ell(el, (0.092, 0.092, 0.092), m["silver"], e=(0.8, 0.8), nu=22, nv=14)
        out += horn(el + Rc @ v3(s_ * 0.0, 0.0, -0.06), Rc @ v3(s_ * 0.25, 0.0, -1.0), 0.09, 0.028, m["gold"], n=5, segs=10)
        kn, an, hp = J["knee" + nm], J["ankle" + nm], J["hip" + nm]
        out += tube([lerp(hp, kn, 0.06), lerp(hp, kn, 0.5), lerp(hp, kn, 0.96)], [0.138, 0.124, 0.104], m["silver"], segs=20, n=14, uv=(1, 1), round_ends=False, caps=False)
        out += tube([lerp(kn, an, 0.05), lerp(kn, an, 0.45), lerp(kn, an, 0.98)], [0.100, 0.088, 0.070], m["silver"], segs=20, n=14, uv=(1, 1), round_ends=False, caps=False)
        out += ell(kn + Rp @ v3(0, 0.0, 0.06), (0.112, 0.104, 0.100), m["silver"], R=Rp, e=(0.75, 0.75), nu=24, nv=14)
        out += ring_mesh(kn + Rp @ v3(0, 0.0, 0.03), 0.105, 0.013, m["gold"], normal=Rp @ v3(0, 0, 1), segs=22, tseg=8)
        out += horn(kn + Rp @ v3(0, 0.0, 0.13), Rp @ v3(0, 0.1, 1.0), 0.07, 0.026, m["gold"], n=5, segs=10)
    # tabard: cobalt front + back panels hanging from the belt (delayed sway), gold hem
    for sgn, lagk in ((1, 0.0), (-1, 1.2)):
        rows, cols = 8, 6
        G = np.zeros((rows, cols, 3))
        for r in range(rows):
            t = r / (rows - 1)
            for c in range(cols):
                u = c / (cols - 1) * 2 - 1
                lag = math.sin(2 * PI * ex["ph"] * 2 - 1.2 * t + lagk) * 0.045 * t
                G[r, c] = J["pel"] + Rp @ v3(u * (0.150 + 0.05 * t), -0.14 - 0.62 * t, sgn * (0.200 + 0.04 * t) + sgn * lag * 0 + lag * sgn)
        out.append(grid_mesh(G, m["cobalt"], uv=(1.5, 2), flip=(sgn < 0)))
        out += tube([G[-1, 0], G[-1, cols // 2] + v3(0, -0.005, 0), G[-1, -1]], [0.01, 0.01, 0.01], m["gold"], segs=8, n=14, uv=(1, 4), round_ends=True)
    out += revenant_cape(J, m, ex["ph"], ex["cape_amp"])
    # great helm: lathe-turned bascinet skull (continuous profile), swept visor snout, glowing cross slit, brow + neck bands
    hd, Rh = J["head"], J["Rh"]
    prof = [(0.118, -0.175), (0.150, -0.150), (0.172, -0.085), (0.178, 0.000), (0.170, 0.075), (0.148, 0.140), (0.108, 0.196), (0.050, 0.232), (0.0, 0.242)]
    skull = lathe(prof, m["silver"], segs=40, uv=(2, 1))
    out += place(skull, M4(hd, Rh @ np.diag([0.92, 1.0, 1.10])))
    out += ell(hd + Rh @ v3(0, -0.035, 0.115), (0.118, 0.140, 0.085), m["silver"], R=Rh, e=(0.72, 0.85), nu=30, nv=18, uv=(2, 2))
    out += ell(hd + Rh @ v3(0, 0.080, 0.122), (0.124, 0.050, 0.075), m["silver"], R=Rh @ rot3(-0.25, 0, 0), e=(0.7, 0.8), nu=26, nv=12)       # brow ridge
    out += blk(hd + Rh @ v3(0, 0.030, 0.178), (0.098, 0.012, 0.016), m["eye_c"], R=Rh, r=0.5)
    out += blk(hd + Rh @ v3(0, -0.005, 0.190), (0.012, 0.070, 0.016), m["eye_c"], R=Rh, r=0.5)
    for i in range(3):
        out += blk(hd + Rh @ v3(0.045 * (i - 1), -0.085, 0.188 - 0.004 * abs(i - 1)), (0.007, 0.034, 0.010), m["under_k"], R=Rh, r=0.5)
    out += ring_mesh(hd + Rh @ v3(0, 0.125, 0), 0.150, 0.016, m["gold"], normal=Rh @ v3(0, 1, 0), segs=28, tseg=8)
    out += ring_mesh(hd + Rh @ v3(0, -0.150, 0), 0.134, 0.015, m["gold"], normal=Rh @ v3(0, 1, 0), segs=28, tseg=8)
    ph = ex["ph"]
    crest = [hd + Rh @ v3(0, 0.15, 0.09), hd + Rh @ v3(0, 0.27, 0.0), hd + Rh @ v3(0, 0.31 - 0.03 * math.sin(2 * PI * ph * 2), -0.12), hd + Rh @ v3(0, 0.17, -0.25 - 0.03 * math.sin(2 * PI * ph * 2 - 1))]
    out += tube(crest, [0.014, 0.024, 0.027, 0.014], m["cobalt"], segs=10, n=24, uv=(1, 2))
    for s_ in (1, -1):   # swept steel horns (design #5: horned warhelm)
        out += horn(hd + Rh @ v3(s_ * 0.15, 0.07, 0.0), Rh @ v3(s_ * 1.0, 0.10, 0.12), 0.30, 0.074, m["steel"], bend=tuple(Rh @ v3(s_ * -0.35, 1.0, 0.25)), curl=0.62, n=9)
        out += ring_mesh(hd + Rh @ v3(s_ * 0.17, 0.072, 0.01), 0.072, 0.016, m["gold"], normal=Rh @ v3(s_ * 1.0, 0.10, 0.12), segs=18, tseg=8)
    # arms: shield + sword
    if ex["shield"]:
        c = lerp(J["elL"], J["wrL"], 0.45) + Rc @ v3(0.07, 0.04, 0.05)
        out += shield_meshes(c, Rc @ rot3(-0.1, 0.45, 0.0), m)
    wrR = J["wrR"]; fR = nz(wrR - J["elR"]); wl = J["wrL"]
    out += hand(wrR, fR, Rc @ v3(1, 0, 0), m["skin_k"], size=1.35, curl=1.25)
    out += hand(wl, nz(wl - J["elL"]), Rc @ v3(1, 0, 0), m["skin_k"], size=1.35, curl=1.0)
    if ex["sword"]:
        bd = nz(v3(*ex["hold"]["R"]))
        out += sword_meshes(wrR + fR * 0.10, bd, Rc @ v3(1, 0, 0), m)
    fx = [("glow", hd + Rh @ v3(0, 0.02, 0.15), 0.10, (0.35, 0.85, 1.0), 0.55)]
    out = finish_fall(out, ex, B, m, thick=0.17)
    if ex.get("dead_sword"):
        out += place(sword_meshes(v3(0, 0.02, 0), (0.15, 0, 1.0), (0, 1, 0), m), M4(v3(0.75, 0.0, 0.5)))
    return out, fx


def build_crimson(anim, k, n):
    return build_reaver(anim, k, n, "crimson")


BUILDERS = dict(reaver=build_reaver, revenant=build_revenant, crimson=build_crimson)
