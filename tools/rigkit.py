"""
MBSE CG Foundry - rigkit: skeletal posing + organic mesh helpers for the enemy bakes (v0.00.00.00.5).

* Two-bone analytic IK, keyframe curves, rotation helpers
* tube()   : continuous skinned limb along a Catmull-Rom path through joints (round ends, per-joint elliptic radii)
             -> limbs, tails, serpent bodies, horns and fingers are ONE welded surface (no detached parts)
* Biped    : parametric skeleton (pelvis / spine / neck / head / arms / legs) driven by IK foot + hand targets,
             with a shared skin builder (torso, limbs, boots, gauntlets) that the enemy modules dress with armour
* lens_plate helper for axes & swords (lens cross-section, bevelled edge)
Everything is deterministic numpy on top of tools/gfx3d.py.
"""
from __future__ import annotations
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from gfx3d import *
import matlib as ml

PI = math.pi


def v3(*a):
    return np.array(a, float)


def lerp(a, b, t):
    return a + (b - a) * t


def sstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def kf(t, keys, loop=False):
    """Smooth keyframe curve. keys=[(time, value)...] (value scalar or ndarray). loop wraps t in [0,1)."""
    keys = list(keys)
    if loop:
        t = t % 1.0
        keys = keys + [(keys[0][0] + 1.0, keys[0][1])]
        if t < keys[0][0]:
            t += 1.0
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return np.asarray(keys[0][1], float) * 1.0
    for i in range(len(keys) - 1):
        if t <= ts[i + 1]:
            f = (t - ts[i]) / max(1e-9, ts[i + 1] - ts[i])
            f = f * f * (3 - 2 * f)
            return np.asarray(keys[i][1], float) * (1 - f) + np.asarray(keys[i + 1][1], float) * f
    return np.asarray(keys[-1][1], float) * 1.0


def rot3(rx=0.0, ry=0.0, rz=0.0):
    """R = Ry(yaw) @ Rx(pitch) @ Rz(roll)."""
    return (mat_ry(ry) @ mat_rx(rx) @ mat_rz(rz))[:3, :3].astype(float)


def M4(origin, R=None, s=1.0):
    m = np.eye(4, dtype=F32)
    if R is not None:
        m[:3, :3] = np.asarray(R, float) * s
    m[:3, 3] = origin
    return m


def basis(fwd, up=(0, 1, 0)):
    """3x3 with columns (right, up, fwd) for a forward + up hint."""
    f = nz(np.asarray(fwd, float)); u = np.asarray(up, float)
    r = np.cross(u, f)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross((1.0, 0.0, 0.0), f)
    r = nz(r); u2 = np.cross(f, r)
    return np.stack([r, u2, f], 1)


def ik2(a, t, l1, l2, pole):
    a = np.asarray(a, float); t = np.asarray(t, float)
    d = t - a; dist = float(np.linalg.norm(d))
    dist = min(max(dist, 1e-4), (l1 + l2) * 0.9995); dn = nz(d)
    x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(l1 * l1 - x * x, 0.0))
    pv = np.asarray(pole, float); pv = pv - dn * float(np.dot(pv, dn))
    pv = nz(pv) if np.linalg.norm(pv) > 1e-6 else nz(np.cross(dn, (1, 0, 0)))
    return a + dn * x + pv * h, a + dn * dist


def bez2(p0, p1, p2, n=12):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(p, float) for p in (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2


# ----------------------------------------------------------------------------------------- skinning primitives
def _dome(path, rx, ry, k=5):
    """Prepend/append hemispherical end caps so a tube closes like a rounded capsule, not a flat disc."""
    T0 = nz(path[0] - path[1]); T1 = nz(path[-1] - path[-2])
    ang = np.linspace(PI / 2 * 0.97, PI / 2 * 0.12, k)
    pre = [path[0] + T0 * rx[0] * math.sin(a) for a in ang]
    prx = [rx[0] * math.cos(a) for a in ang]; pry = [ry[0] * math.cos(a) for a in ang]
    post = [path[-1] + T1 * rx[-1] * math.sin(a) for a in ang[::-1]]
    qrx = [rx[-1] * math.cos(a) for a in ang[::-1]]; qry = [ry[-1] * math.cos(a) for a in ang[::-1]]
    return (np.vstack([pre, path, post]), np.concatenate([prx, rx, qrx]), np.concatenate([pry, ry, qry]))


def tube(joints, radii, mat, segs=16, n=40, uv=(1, 2), caps=True, up=None, twist=None, round_ends=True):
    """Skinned tube through `joints` (Catmull-Rom). radii: per joint scalar or (rx, ry). One welded surface."""
    joints = np.asarray(joints, float)
    path = catmull(joints, n)
    seg = np.linalg.norm(np.diff(joints, axis=0), axis=1); tj = np.concatenate([[0], np.cumsum(seg)]); tj /= tj[-1]
    rr = np.array([(r, r) if np.isscalar(r) else r for r in radii], float)
    ts = np.linspace(0, 1, n)
    rx = np.interp(ts, tj, rr[:, 0]); ry = np.interp(ts, tj, rr[:, 1])
    k = 3
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    pad = lambda a: np.concatenate([np.full(k, a[0]), a, np.full(k, a[-1])])
    rx = np.convolve(pad(rx), ker, "valid"); ry = np.convolve(pad(ry), ker, "valid")
    if round_ends:
        path, rx, ry = _dome(path, rx, ry)
    if twist is not None:
        twist = np.interp(np.linspace(0, 1, len(path)), np.linspace(0, 1, len(twist)), twist)
    if up is None:
        up = (0, 1, 0) if abs(nz(path[-1] - path[0])[1]) < 0.9 else (0, 0, 1)
    return sweep(path, rx, ry, mat, segs=segs, uv=uv, twist=twist, caps=caps, up=up)


def ell(c, size, mat, R=None, e=(1.0, 1.0), nu=30, nv=18, uv=(1, 1)):
    return place(superq(size, mat, e=e, nu=nu, nv=nv, uv=uv), M4(c, R))


def blk(c, size, mat, R=None, r=0.30, nu=28, nv=16, uv=(1, 1)):
    """Rounded armour block (superquadric with squareness r: 1 = ellipsoid, 0.2 = near box)."""
    return ell(c, size, mat, R, e=(r, r), nu=nu, nv=nv, uv=uv)


def horn(base, dirv, length, r, mat, bend=(0, 0, 0), curl=0.4, n=7, segs=10, uv=(1, 2)):
    base = np.asarray(base, float); d = nz(np.asarray(dirv, float)); bend = np.asarray(bend, float)
    pts = [base + d * length * (i / (n - 1)) + bend * length * ((i / (n - 1)) ** 2) * curl * 2.2 for i in range(n)]
    rad = [r * (1 - 0.92 * (i / (n - 1)) ** 0.85) for i in range(n)]
    return tube(pts, rad, mat, segs=segs, n=28, uv=uv)


def lens_plate(fn, thick, mat, nu=22, nv=10, uv=(1, 1)):
    """Blade-like plate. fn(u,v)->(x,y,z) mid-surface; thick(u,v)->half-thickness along local z. Front + back skins."""
    us = np.linspace(0, 1, nu); vs = np.linspace(0, 1, nv)
    G = np.zeros((nv, nu, 3)); T = np.zeros((nv, nu))
    for j, v in enumerate(vs):
        for i, u in enumerate(us):
            G[j, i] = fn(u, v); T[j, i] = thick(u, v)
    out = []
    for sgn in (1, -1):
        P = G.copy(); P[..., 2] += sgn * T
        out.append(grid_mesh(P, mat, uv=uv, flip=(sgn < 0)))
    return out


def sphere(c, r, mat, nu=20, nv=12):
    return ell(c, (r, r, r), mat, nu=nu, nv=nv)


def ring_mesh(center, R, r, mat, normal=(0, 0, 1), segs=40, tseg=10):
    """Torus oriented along `normal` (lathe of a small circle, then axis y -> normal)."""
    prof = [(R + r * math.cos(a), r * math.sin(a)) for a in np.linspace(0, 2 * PI, tseg + 1)]
    ms = lathe(prof, mat, segs=segs, uv=(1, 1))
    n = nz(np.asarray(normal, float))
    a = nz(np.cross(n, (0.0, 1.0, 0.0001)))
    Rm = np.stack([a, n, np.cross(a, n)], 1)
    return place(ms, M4(center, Rm))


def merge(*parts):
    out = []
    for p in parts:
        if p is None:
            continue
        out.extend(p if isinstance(p, (list, tuple)) else [p])
    return out


# ----------------------------------------------------------------------------------------- biped skeleton
class Biped:
    """Parametric biped skeleton. Metres, facing +z, y up, character-left = +x."""
    def __init__(self, hip_w=0.13, sh_w=0.23, thigh=0.46, shin=0.47, ankle=0.085, spine=0.52, neck=0.09, uarm=0.29, farm=0.28,
                 head_r=0.11):
        self.hip_w, self.sh_w, self.thigh, self.shin, self.ankle = hip_w, sh_w, thigh, shin, ankle
        self.spine, self.neck, self.uarm, self.farm, self.head_r = spine, neck, uarm, farm, head_r
        self.leg = thigh + shin
        self.rest_pel = ankle + self.leg * 0.985

    def solve(self, pel=(0, None, 0), pel_rot=(0, 0, 0), spine_rot=(0, 0, 0), head_rot=(0, 0, 0),
              footL=(0.0, 0.0, 0.0), footR=(0.0, 0.0, 0.0), footL_rot=(0, 0, 0), footR_rot=(0, 0, 0),
              handL=(0.3, 0.9, 0.1), handR=(-0.3, 0.9, 0.1), poleL=(0.5, -0.3, -0.6), poleR=(-0.5, -0.3, -0.6),
              kneeL=(0.25, 0.1, 1.0), kneeR=(-0.25, 0.1, 1.0)):
        s = self; J = {}
        py = s.rest_pel if pel[1] is None else pel[1]
        J["pel"] = v3(pel[0], py, pel[2])
        Rp = rot3(*pel_rot); J["Rp"] = Rp
        Rs = rot3(*spine_rot)
        J["Rlow"] = Rp @ rot3(spine_rot[0] * 0.45, spine_rot[1] * 0.45, spine_rot[2] * 0.45)
        Rc = Rp @ Rs; J["Rc"] = Rc
        up = lambda R: R @ v3(0, 1, 0)
        J["waist"] = J["pel"] + up(J["Rlow"]) * s.spine * 0.42
        J["chest"] = J["waist"] + up(Rc) * s.spine * 0.58
        J["neckb"] = J["chest"] + up(Rc) * s.spine * 0.22
        Rh = Rc @ rot3(*head_rot); J["Rh"] = Rh
        J["head"] = J["neckb"] + up(Rc @ rot3(head_rot[0] * 0.4, head_rot[1] * 0.4, 0)) * (s.neck + s.head_r * 0.85)
        for side, name in ((1, "L"), (-1, "R")):
            hip = J["pel"] + Rp @ v3(side * s.hip_w, -0.05, 0)
            J["hip" + name] = hip
            ank = v3(*(footL if side > 0 else footR)) + v3(0, s.ankle, 0)
            J["Rf" + name] = rot3(*(footL_rot if side > 0 else footR_rot))
            knee, ank2 = ik2(hip, ank, s.thigh, s.shin, v3(*(kneeL if side > 0 else kneeR)))
            J["knee" + name] = knee; J["ankle" + name] = ank2
            sh = J["waist"] + up(Rc) * s.spine * 0.58 * 0.92 + Rc @ v3(side * s.sh_w, 0, -0.01)
            J["sh" + name] = sh
            hand = v3(*(handL if side > 0 else handR))
            el, wr = ik2(sh, hand, s.uarm, s.farm, v3(*(poleL if side > 0 else poleR)))
            J["el" + name] = el; J["wr" + name] = wr
        return J


def skin_biped(J, B, m, torso_r=None, limb_r=None, boot=True, boot_s=1.0):
    """Welded skin: torso (one sweep pelvis->neck), arms, legs, boots. m: materials 'skin','under','boot'."""
    out = []
    tr = torso_r or dict(pel=(0.165, 0.115), waist=(0.145, 0.105), chest=(0.215, 0.14), neck=(0.07, 0.07))
    pts = [J["pel"] + J["Rp"] @ v3(0, -0.10, 0), J["pel"], J["waist"], J["chest"], J["neckb"]]
    rr = [(tr["pel"][0] * 0.75, tr["pel"][1] * 0.8), tr["pel"], tr["waist"], tr["chest"], tr["neck"]]
    out += tube(pts, rr, m["under"], segs=22, n=36, uv=(1, 2), up=tuple(J["Rc"] @ v3(1, 0, 0)))
    lr = limb_r or dict(thigh=0.095, knee=0.07, ankle=0.050, uarm=0.058, elbow=0.050, wrist=0.040)
    for name in "LR":
        out += tube([J["hip" + name], J["knee" + name], J["ankle" + name]], [lr["thigh"], lr["knee"], lr["ankle"]], m["under"], segs=16, n=30, uv=(1, 2))
        out += tube([J["sh" + name], J["el" + name], J["wr" + name]], [lr["uarm"], lr["elbow"], lr["wrist"]], m["skin"], segs=14, n=26, uv=(1, 2))
        if boot:
            Rf = J["Rf" + name]; a = J["ankle" + name]
            q = boot_s
            hl = [a + Rf @ v3(0, -B.ankle + 0.04 * q, -0.075 * q), a + Rf @ v3(0, -B.ankle + 0.045 * q, 0.02 * q), a + Rf @ v3(0, -B.ankle + 0.04 * q, 0.14 * q),
                  a + Rf @ v3(0, -B.ankle + 0.028 * q, 0.235 * q)]
            out += tube(hl, [(0.052 * q, 0.048 * q), (0.050 * q, 0.060 * q), (0.036 * q, 0.056 * q), (0.026 * q, 0.042 * q)], m["boot"], segs=14, n=22, uv=(1, 1), up=(0, 1, 0))
    return out


def hand(wr, fwd, outward, mat, size=1.0, curl=0.8):
    """Gloved hand: palm + 4 curled fingers + thumb (tubes welded at the knuckles). fwd: wrist->hand, outward: thumb side."""
    f = nz(np.asarray(fwd, float)); o = np.asarray(outward, float); o = nz(o - f * float(np.dot(o, f))); p = np.cross(f, o)
    out = []
    out += ell(wr + f * 0.055 * size, (0.042 * size, 0.030 * size, 0.056 * size), mat, R=np.stack([o, p, f], 1), nu=18, nv=10)
    for i in range(4):
        j0 = wr + f * 0.098 * size + o * (-0.030 + i * 0.020) * size
        ln = (0.036, 0.040, 0.037, 0.030)[i] * size
        j1 = j0 + f * ln * math.cos(curl * 0.55) - p * ln * math.sin(curl * 0.55)
        j2 = j1 + f * ln * math.cos(curl * 1.3) * 0.7 - p * ln * math.sin(curl * 1.3)
        j3 = j2 - f * ln * 0.35 - p * ln * 0.75
        out += tube([j0, j1, j2, j3], [0.0125 * size, 0.0115 * size, 0.0100 * size, 0.0085 * size], mat, segs=8, n=12, uv=(1, 1))
    t0 = wr + f * 0.040 * size + o * 0.034 * size
    out += tube([t0, t0 + o * 0.026 * size + f * 0.022 * size, t0 + o * 0.020 * size + f * 0.060 * size - p * 0.020 * size * curl],
                [0.0165 * size, 0.0135 * size, 0.0105 * size], mat, segs=8, n=12, uv=(1, 1))
    return out


def _ky_interp(keys, i, f):
    k0 = keys[0]
    if isinstance(k0, dict):
        return {a: _ky_interp([kk[a] for kk in keys], i, f) for a in k0}
    if isinstance(k0, (tuple, list)) and not (len(k0) and isinstance(k0[0], (int, float)) and False):
        return type(k0)(_ky_interp([kk[j] for kk in keys], i, f) for j in range(len(k0)))
    if k0 is None or isinstance(k0, (bool, str)):
        return keys[i] if f < 0.5 else keys[i + 1]
    a = np.asarray(keys, float)
    N = len(a)
    p0, p1, p2, p3 = a[max(i - 1, 0)], a[i], a[i + 1], a[min(i + 2, N - 1)]
    m1 = 0.5 * (p2 - p0); m2 = 0.5 * (p3 - p1)
    f2, f3 = f * f, f * f * f
    v = (2 * f3 - 3 * f2 + 1) * p1 + (f3 - 2 * f2 + f) * m1 + (-2 * f3 + 3 * f2) * p2 + (f3 - f2) * m2
    v = np.clip(v, a.min(axis=0), a.max(axis=0))
    return float(v) if v.ndim == 0 else v


def ku(k, n, nk):
    """Key-space position of frame k (0..n-1) over nk evenly spaced keys (0..nk-1)."""
    return 0.0 if n <= 1 else k / (n - 1) * (nk - 1)


def ky(keys, k, n):
    """Smooth (Catmull-Rom, overshoot-clamped) sampling of a list of key poses over an n-frame animation.
    Works on scalars, ndarrays, tuples, lists and dicts of those (recursive); frame 0 = first key, frame n-1 = last key."""
    keys = list(keys); N = len(keys)
    if N == 1 or n <= 1:
        return _ky_interp(keys + keys, 0, 0.0)
    u = ku(k, n, N)
    i = min(int(math.floor(u + 1e-9)), N - 2); f = min(max(u - i, 0.0), 1.0)
    return _ky_interp(keys, i, f)
