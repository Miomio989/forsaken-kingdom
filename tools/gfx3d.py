"""
MBSE CG Foundry - gfx3d: software PBR mesh baker used to produce the 2D sprites of
Forsaken Kingdom from high-poly 3D base models (Build-Engine-era workflow).

Features
  * Procedural mesh kit  : lathe, sweep (variable section, twist), superquadric, flat-faceted gems
  * PBR materials        : albedo / roughness / metalness / height->normal map / emission / AO maps
  * Deferred rasteriser  : supersampled z-buffer + barycentric G-buffer, perspective-correct
  * Lighting             : Cook-Torrance GGX + Smith + Schlick Fresnel, wrap diffuse, hemispheric IBL-lite
                           with soft-box reflections, shadow-mapped key light with PCF, SSAO, rim light
  * Post                 : ACES filmic tone map, painterly vibrance grade, multi-radius HDR bloom
Everything is deterministic numpy - no GPU or external renderer required.
"""
from __future__ import annotations
import math, os
import numpy as np
from scipy import ndimage as ndi
from PIL import Image

F32 = np.float32


# ------------------------------------------------------------------ matrices
def mat_t(x, y, z):
    m = np.eye(4, dtype=F32); m[:3, 3] = (x, y, z); return m

def mat_s(x, y=None, z=None):
    y = x if y is None else y; z = x if z is None else z
    return np.diag([x, y, z, 1.0]).astype(F32)

def mat_rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], F32)

def mat_ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], F32)

def mat_rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], F32)

def xf(*ms):
    """xf(T, R, S) == T @ R @ S  (S is applied to the geometry first)."""
    out = np.eye(4, dtype=F32)
    for m in ms:
        out = out @ m
    return out

def nz(a):
    a = np.asarray(a, dtype=np.float64)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


# ------------------------------------------------------------ procedural maps
def norm01(a):
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1).astype(F32)

def noise2d(h, w, seed=0, octaves=5, base=(4, 4), pers=0.5):
    """Tileable fractal value-noise (bicubic, wrap)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    for o in range(octaves):
        gh = max(2, int(base[0] * 2 ** o)); gw = max(2, int(base[1] * 2 ** o))
        if gh > h * 2 and gw > w * 2:
            break
        n = rng.random((gh, gw)).astype(np.float32)
        n = ndi.zoom(n, (h / gh, w / gw), order=3, mode="grid-wrap", grid_mode=True)
        out += n[:h, :w] * amp; tot += amp; amp *= pers
    return norm01(out / tot)

def ridged(h, w, seed=0, octaves=5, base=(4, 4)):
    n = noise2d(h, w, seed, octaves, base)
    return norm01(1.0 - np.abs(n * 2 - 1))

def cellular(h, w, cells=24, seed=0):
    """Tileable Worley-like cell field (distance to nearest feature point), used for pebbled leather & hammered metal."""
    rng = np.random.default_rng(seed)
    pts = rng.random((cells * cells, 2))
    ys, xs = (np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w
    best = np.full((h, w), 9.0, np.float32)
    # grid-accelerated: jittered grid for uniform coverage
    jit = (np.stack(np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij"), -1).reshape(-1, 2)
           + rng.random((cells * cells, 2))) / cells
    for px, py in jit[:, ::-1]:
        dx = np.abs(xs[None, :] - px); dx = np.minimum(dx, 1 - dx)
        dy = np.abs(ys[:, None] - py); dy = np.minimum(dy, 1 - dy)
        best = np.minimum(best, dx * dx + dy * dy)
    return norm01(np.sqrt(best) * cells)

def height_to_normal(hm, strength=2.0):
    hm = hm.astype(np.float32)
    k = strength * hm.shape[1] / 128.0
    gx = (np.roll(hm, -1, 1) - np.roll(hm, 1, 1)) * 0.5 * k
    gy = (np.roll(hm, -1, 0) - np.roll(hm, 1, 0)) * 0.5 * k
    n = np.stack([-gx, gy, np.ones_like(hm)], -1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)

def lerp_color(t, c0, c1):
    t = np.asarray(t, np.float32)[..., None]
    return np.asarray(c0, np.float32) * (1 - t) + np.asarray(c1, np.float32) * t

def ramp(t, stops):
    """Multi-stop colour ramp: stops = [(pos, (r,g,b)), ...]."""
    t = np.clip(np.asarray(t, np.float32), 0, 1)
    pos = np.array([s[0] for s in stops], np.float32); col = np.array([s[1] for s in stops], np.float32)
    out = np.stack([np.interp(t, pos, col[:, i]) for i in range(3)], -1)
    return out.astype(np.float32)


def _bilinear(tex, u, v):
    H, W = tex.shape[:2]
    x = (u % 1.0) * W - 0.5; y = (v % 1.0) * H - 0.5
    x0 = np.floor(x).astype(np.int32); y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32); fy = (y - y0).astype(np.float32)
    x0 %= W; y0 %= H; x1 = (x0 + 1) % W; y1 = (y0 + 1) % H
    if tex.ndim == 3:
        fx = fx[:, None]; fy = fy[:, None]
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy)
            + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)

def _samp(tex, u, v, ch):
    n = len(u)
    if isinstance(tex, (int, float)):
        return np.full(n, tex, np.float32) if ch == 1 else np.full((n, ch), tex, np.float32)
    if isinstance(tex, (tuple, list)):
        return np.tile(np.asarray(tex, np.float32), (n, 1))
    return _bilinear(tex, u, v)


class Material:
    """PBR material. albedo/emis: tuple or HxWx3; rough/metal/ao: float or HxW; height -> tangent-space normal map."""
    def __init__(self, name, albedo=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, height=None, nstr=1.6,
                 emis=None, emis_i=0.0, uv=(1.0, 1.0), ao=None, rim=0.0, wrap=0.15, spec=1.0):
        self.name = name; self.albedo = albedo; self.rough = rough; self.metal = metal
        self.height = height
        self.normal = None if height is None else height_to_normal(height, nstr)
        self.emis = emis; self.emis_i = emis_i; self.uv = uv; self.ao = ao
        self.rim = rim; self.wrap = wrap; self.spec = spec

    def sample(self, u, v):
        u = u * self.uv[0]; v = v * self.uv[1]
        alb = _samp(self.albedo, u, v, 3)
        rough = np.clip(_samp(self.rough, u, v, 1), 0.04, 1.0)
        metal = np.clip(_samp(self.metal, u, v, 1), 0.0, 1.0)
        ao = _samp(1.0 if self.ao is None else self.ao, u, v, 1)
        emis = None
        if self.emis is not None and self.emis_i > 0:
            emis = _samp(self.emis, u, v, 3) * self.emis_i
        nmap = None if self.normal is None else _bilinear(self.normal, u, v)
        return alb, rough, metal, ao, emis, nmap

    def with_emis(self, i):
        import copy
        m = copy.copy(self); m.emis_i = i; return m


# ------------------------------------------------------------------ meshes
class Mesh:
    def __init__(self, P, N, UV, T, F, mat):
        self.P = np.asarray(P, F32); self.N = np.asarray(N, F32); self.UV = np.asarray(UV, F32)
        self.T = np.asarray(T, F32); self.F = np.asarray(F, np.int32); self.mat = mat

    def transformed(self, M):
        M = np.asarray(M, np.float64)
        R = M[:3, :3]
        nm = np.linalg.inv(R).T
        P = self.P @ R.T + M[:3, 3]
        N = nz(self.N @ nm.T); T = nz(self.T @ R.T)
        return Mesh(P, N, self.UV, T, self.F, self.mat)

    def flat(self):
        """Un-weld into faceted (flat-shaded) triangles - used for gems, bolts, plates."""
        F = self.F
        P = self.P[F].reshape(-1, 3)
        fn = nz(np.cross(self.P[F[:, 1]] - self.P[F[:, 0]], self.P[F[:, 2]] - self.P[F[:, 0]]))
        N = np.repeat(fn, 3, axis=0)
        UV = self.UV[F].reshape(-1, 2)
        T = nz(np.cross(N, np.array([0.0, 0.0, 1.0]) + 1e-3 * N[:, ::-1]))
        return Mesh(P, N, UV, T, np.arange(len(P), dtype=np.int32).reshape(-1, 3), self.mat)

    @property
    def tri_count(self):
        return len(self.F)


def grid_mesh(P, mat, wrap_u=False, uv=(1, 1), flip=False):
    """Quad-grid -> Mesh. P: (R,C,3); rows run along v, columns along u. Smooth analytic-ish normals."""
    P = np.asarray(P, np.float64)
    R, C, _ = P.shape
    du = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) if wrap_u else np.gradient(P, axis=1)
    dv = np.gradient(P, axis=0)
    N = np.cross(du, dv)
    ln = np.linalg.norm(N, axis=-1)
    bad = ln < 1e-12
    if bad.any():
        for r in range(R):
            if bad[r].any():
                src = r + 1 if (r + 1 < R and not bad[r + 1].all()) else r - 1
                N[r][bad[r]] = N[src][bad[r]]
    N = nz(N)
    if flip:
        N = -N
    tl = np.linalg.norm(du, axis=-1, keepdims=True)
    T = np.where(tl > 1e-10, du / (tl + 1e-12), nz(np.cross(N, [0.0, 0.0, 1.0001])))
    if wrap_u:
        P = np.concatenate([P, P[:, :1]], 1); N = np.concatenate([N, N[:, :1]], 1); T = np.concatenate([T, T[:, :1]], 1)
        C += 1
        us = np.arange(C) / (C - 1)
    else:
        us = np.arange(C) / max(1, C - 1)
    vs = np.arange(R) / max(1, R - 1)
    UVg = np.stack(np.meshgrid(us * uv[0], vs * uv[1]), -1)
    idx = np.arange(R * C).reshape(R, C)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, :-1].ravel(); d = idx[1:, 1:].ravel()
    F = np.concatenate([np.stack([a, c, d], 1), np.stack([a, d, b], 1)], 0)
    return Mesh(P.reshape(-1, 3), N.reshape(-1, 3), UVg.reshape(-1, 2), T.reshape(-1, 3), F, mat)


def catmull(pts, n=64, closed=False):
    pts = np.asarray(pts, np.float64); K = len(pts)
    if closed:
        ext = np.vstack([pts[-1:], pts, pts[:2]]); segs = K
    else:
        ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]]); segs = K - 1
    ts = np.linspace(0, segs, n, endpoint=not closed)
    i = np.minimum(np.floor(ts).astype(int), segs - 1); f = (ts - i)[:, None]
    p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)


def lathe(profile, mat, segs=48, uv=(1, 1), flip=False):
    """Revolve (r, y) profile(s) around Y. Use None in the list to split into separate hard-edged strips."""
    strips, cur = [], []
    for p in profile:
        if p is None:
            if cur: strips.append(cur); cur = []
        else:
            cur.append(p)
    if cur: strips.append(cur)
    th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    out = []
    for s in strips:
        s = np.asarray(s, np.float64)
        if len(s) < 2: continue
        r, y = s[:, 0:1], s[:, 1:2]
        P = np.stack([r * np.cos(th)[None, :], y * np.ones((1, segs)), r * np.sin(th)[None, :]], -1)
        out.append(grid_mesh(P, mat, wrap_u=True, uv=uv, flip=flip))
    return out


def sweep(path, rx, ry, mat, segs=16, uv=(1, 1), twist=None, caps=True, up=(0, 1, 0), flip=False):
    path = np.asarray(path, np.float64); K = len(path)
    rx = np.broadcast_to(np.asarray(rx, np.float64), (K,)).copy(); ry = np.broadcast_to(np.asarray(ry, np.float64), (K,)).copy()
    T = nz(np.gradient(path, axis=0))
    up = np.asarray(up, np.float64)
    n0 = up - T[0] * np.dot(T[0], up)
    if np.linalg.norm(n0) < 1e-3:
        n0 = np.array([1.0, 0, 0]) - T[0] * T[0][0]
    N = np.zeros_like(path); N[0] = nz(n0)
    for k in range(1, K):
        n = N[k - 1] - T[k] * np.dot(N[k - 1], T[k]); N[k] = nz(n)
    B = np.cross(T, N)
    a0 = np.linspace(0, 2 * math.pi, segs, endpoint=False)[None, :]
    a = a0 + (0.0 if twist is None else np.asarray(twist, np.float64)[:, None])
    P = (path[:, None, :] + N[:, None, :] * (rx[:, None] * np.cos(a))[..., None]
         + B[:, None, :] * (ry[:, None] * np.sin(a))[..., None])
    meshes = [grid_mesh(P, mat, wrap_u=True, uv=uv, flip=flip)]
    if caps:
        for k in (0, K - 1):
            c = np.broadcast_to(path[k], (segs, 3))
            cap = np.stack([c, P[k]], 0)
            meshes.append(grid_mesh(cap, mat, wrap_u=True, uv=(1, 1), flip=flip))
    return meshes


def superq(size, mat, e=(0.25, 0.25), nu=48, nv=28, uv=(1, 1)):
    a, b, c = size
    u = np.linspace(-math.pi, math.pi, nu, endpoint=False); v = np.linspace(-math.pi / 2, math.pi / 2, nv)
    cv, sv = np.cos(v)[:, None], np.sin(v)[:, None]; cu, su = np.cos(u)[None, :], np.sin(u)[None, :]
    sp = lambda x, p: np.sign(x) * np.abs(x) ** p
    x = a * sp(cv, e[0]) * sp(cu, e[1]); y = b * sp(sv, e[0]) * np.ones_like(cu); z = c * sp(cv, e[0]) * sp(su, e[1])
    return [grid_mesh(np.stack([x, y, z], -1), mat, wrap_u=True, uv=uv)]


def place(meshes, M):
    return [m.transformed(M) for m in meshes]


def export_obj(meshes, path, name="model"):
    """Dev-resource export (Wavefront OBJ with per-material groups)."""
    lines = [f"# MBSE CG Foundry export: {name}", f"o {name}"]
    off = 1
    by_mat = {}
    for m in meshes:
        by_mat.setdefault(m.mat.name if m.mat else "default", []).append(m)
    for mname, ms in by_mat.items():
        lines.append(f"g {mname}"); lines.append(f"usemtl {mname}")
        for m in ms:
            lines += [f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" for p in m.P]
            lines += [f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}" for n in m.N]
            lines += [f"vt {t[0]:.4f} {t[1]:.4f}" for t in m.UV]
            lines += [f"f {a + off}/{a + off}/{a + off} {b + off}/{b + off}/{b + off} {c + off}/{c + off}/{c + off}" for a, b, c in m.F]
            off += len(m.P)
    data = "\n".join(lines)
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "wt") as f:
            f.write(data)
    else:
        with open(path, "w") as f:
            f.write(data)


# --------------------------------------------------------------- rasteriser
def _raster(sx, sy, sz, F, W, H, depth, fid=None, b0=None, b1=None, ortho=False):
    x = sx[F]; y = sy[F]; z = sz[F]
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    minx = np.maximum(np.floor(x.min(1)).astype(np.int32), 0); maxx = np.minimum(np.ceil(x.max(1)).astype(np.int32), W - 1)
    miny = np.maximum(np.floor(y.min(1)).astype(np.int32), 0); maxy = np.minimum(np.ceil(y.max(1)).astype(np.int32), H - 1)
    ok = (np.abs(area) > 1e-9) & (minx <= maxx) & (miny <= maxy) & (z.min(1) > 1e-4 if not ortho else True)
    for f in np.nonzero(ok)[0]:
        x0, x1, x2 = x[f]; y0, y1, y2 = y[f]; z0, z1, z2 = z[f]
        mx, Mx, my, My = minx[f], maxx[f], miny[f], maxy[f]
        xs = np.arange(mx, Mx + 1, dtype=np.float32) + 0.5; ys = np.arange(my, My + 1, dtype=np.float32) + 0.5
        ia = 1.0 / area[f]
        w0 = (((x1 * y2 - x2 * y1) + xs[None, :] * (y1 - y2) + ys[:, None] * (x2 - x1)) * ia)
        w1 = (((x2 * y0 - x0 * y2) + xs[None, :] * (y2 - y0) + ys[:, None] * (x0 - x2)) * ia)
        w2 = 1.0 - w0 - w1
        eps = -1e-5
        m = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not m.any():
            continue
        if ortho:
            zp = w0 * z0 + w1 * z1 + w2 * z2
            q0, q1 = w0, w1
        else:
            iz = w0 / z0 + w1 / z1 + w2 / z2
            zp = 1.0 / np.maximum(iz, 1e-12)
            q0 = w0 / z0 * zp; q1 = w1 / z1 * zp
        sub = depth[my:My + 1, mx:Mx + 1]
        pas = m & (zp < sub)
        if not pas.any():
            continue
        sub[pas] = zp[pas]
        if fid is not None:
            fid[my:My + 1, mx:Mx + 1][pas] = f
            b0[my:My + 1, mx:Mx + 1][pas] = q0[pas]
            b1[my:My + 1, mx:Mx + 1][pas] = q1[pas]


def _aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def default_env():
    return dict(sky=(0.30, 0.34, 0.46), ground=(0.10, 0.08, 0.08), amb=1.0,
                boxes=[((-0.5, 0.7, 0.5), (1.0, 0.86, 0.7), 0.30, 3.0), ((0.8, 0.3, 0.5), (0.5, 0.65, 1.0), 0.35, 1.6)])


def _env(d, env):
    t = np.clip(d[:, 1] * 0.5 + 0.5, 0, 1)[:, None]
    c = np.asarray(env["ground"], np.float32) * (1 - t) + np.asarray(env["sky"], np.float32) * t
    for dirv, col, size, inten in env.get("boxes", []):
        dv = nz(np.asarray(dirv, np.float64)).astype(np.float32)
        cs = d @ dv
        k = np.clip((cs - (1 - size)) / size, 0, 1) ** 2
        c = c + k[:, None] * np.asarray(col, np.float32) * inten
    return c


def render(meshes, cam, lights, W, H, ss=2, env=None, shadow=True, shadow_res=1024, exposure=1.0,
           bloom=0.9, sat=1.14, ssao=0.75, ao_radius=0.14, bg_alpha=True):
    """Bake meshes -> (premultiplied float RGBA HxWx4, hdr glow HxWx3 at final res)."""
    env = env or default_env()
    Wss, Hss = W * ss, H * ss
    mats = []; P_l, N_l, UV_l, T_l, F_l, fm_l = [], [], [], [], [], []
    off = 0
    for m in meshes:
        if m.mat not in mats: mats.append(m.mat)
        P_l.append(m.P); N_l.append(m.N); UV_l.append(m.UV); T_l.append(m.T); F_l.append(m.F + off)
        fm_l.append(np.full(len(m.F), mats.index(m.mat), np.int32)); off += len(m.P)
    P = np.concatenate(P_l).astype(np.float64); N = np.concatenate(N_l); UV = np.concatenate(UV_l)
    T = np.concatenate(T_l); F = np.concatenate(F_l); fm = np.concatenate(fm_l)

    eye = np.asarray(cam["eye"], np.float64); target = np.asarray(cam["target"], np.float64)
    fwd = nz(target - eye); right = nz(np.cross(fwd, cam.get("up", (0, 1, 0)))); upv = np.cross(right, fwd)
    rel = P - eye
    xc, yc, zc = rel @ right, rel @ upv, rel @ fwd
    f_px = (Hss * 0.5) / math.tan(math.radians(cam.get("fov", 40.0)) * 0.5)
    sx = (Wss * 0.5 + xc / zc * f_px + cam.get("shift", (0, 0))[0] * Wss).astype(np.float32)
    sy = (Hss * 0.5 - yc / zc * f_px + cam.get("shift", (0, 0))[1] * Hss).astype(np.float32)
    depth = np.full((Hss, Wss), 1e9, np.float32); fid = np.full((Hss, Wss), -1, np.int32)
    b0 = np.zeros((Hss, Wss), np.float32); b1 = np.zeros((Hss, Wss), np.float32)
    _raster(sx, sy, zc.astype(np.float32), F, Wss, Hss, depth, fid, b0, b1)

    cov = fid >= 0
    ys, xs = np.nonzero(cov)
    fi = fid[ys, xs]; q0 = b0[ys, xs]; q1 = b1[ys, xs]; q2 = 1.0 - q0 - q1
    i0, i1, i2 = F[fi, 0], F[fi, 1], F[fi, 2]
    def interp(A):
        return A[i0] * q0[:, None] + A[i1] * q1[:, None] + A[i2] * q2[:, None]
    pos = interp(P.astype(np.float32)); nrm = interp(N); tan = interp(T); uvp = interp(UV)
    matid = fm[fi]
    nrm = (nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    view = (eye.astype(np.float32) - pos); view /= (np.linalg.norm(view, axis=1, keepdims=True) + 1e-9)
    flipn = np.sum(nrm * view, 1) < 0
    nrm[flipn] *= -1
    tan = tan - nrm * np.sum(tan * nrm, 1, keepdims=True); tan /= (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9)
    bit = np.cross(nrm, tan)

    # shadow map for first shadowing directional light
    sm = None
    radius = float(np.linalg.norm(P - P.mean(0), axis=1).max()) + 1e-3
    center = (P.min(0) + P.max(0)) * 0.5
    key = next((l for l in lights if l["type"] == "dir" and l.get("shadow", False)), None) if shadow else None
    if key is not None:
        ldir = nz(np.asarray(key["dir"], np.float64))   # light travel direction
        lup = np.array([0, 1.0, 0]) if abs(ldir[1]) < 0.95 else np.array([1.0, 0, 0])
        lr = nz(np.cross(ldir, lup)); lu = np.cross(lr, ldir)
        relc = P - center
        lx, ly, lz = relc @ lr, relc @ lu, relc @ ldir
        S = shadow_res
        lsx = ((lx / (2 * radius) + 0.5) * S).astype(np.float32); lsy = ((-ly / (2 * radius) + 0.5) * S).astype(np.float32)
        smap = np.full((S, S), 1e9, np.float32)
        _raster(lsx, lsy, (lz + radius).astype(np.float32), F, S, S, smap, ortho=True)
        sm = (smap, lr, lu, ldir, S)

    # SSAO on the supersampled depth buffer
    ao_s = np.ones(len(ys), np.float32)
    if ssao > 0:
        D = np.where(cov, depth, 1e9).astype(np.float32)
        rpx = ao_radius * Hss * 0.18
        offs = []
        for ring, rr in enumerate((0.45, 1.0)):
            for k in range(8):
                a = (k + 0.5 * ring) / 8 * 2 * math.pi
                offs.append((int(round(math.sin(a) * rpx * rr)), int(round(math.cos(a) * rpx * rr))))
        occ = np.zeros(len(ys), np.float32)
        for dy_, dx_ in offs:
            Ds = np.roll(D, (dy_, dx_), (0, 1))[ys, xs]
            diff = depth[ys, xs] - Ds
            occ += np.clip((diff - 0.006 * radius) / (0.10 * radius), 0, 1) * (diff < 0.6 * radius)
        ao_s = 1.0 - ssao * occ / len(offs)

    hdr = np.zeros((len(ys), 3), np.float32); glow = np.zeros((len(ys), 3), np.float32)
    amb_c = np.asarray(env["sky"], np.float32)
    for k, mat in enumerate(mats):
        sel = np.nonzero(matid == k)[0]
        if len(sel) == 0: continue
        alb, rough, metal, mao, emis, nmap = mat.sample(uvp[sel, 0], uvp[sel, 1])
        Nn, Tn, Bn = nrm[sel], tan[sel], bit[sel]
        if nmap is not None:
            Nn = Tn * nmap[:, 0:1] + Bn * nmap[:, 1:2] + Nn * nmap[:, 2:3]
            Nn /= (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9)
        V = view[sel]; Pp = pos[sel]
        NdV = np.clip(np.sum(Nn * V, 1), 1e-3, 1)
        F0 = 0.04 * (1 - metal)[:, None] + alb * metal[:, None]
        diff_c = alb * (1 - metal)[:, None]
        ao = mao * ao_s[sel]
        # ambient (hemispheric irradiance + glossy env reflection)
        irr = _env(Nn, dict(env, boxes=[(b[0], b[1], b[2] * 1.8, b[3] * 0.10) for b in env.get("boxes", [])]))
        col = diff_c * irr * env.get("amb", 1.0) * ao[:, None]
        R = 2 * np.sum(Nn * V, 1, keepdims=True) * Nn - V
        envR = _env(R, env)
        envR = envR * (1 - rough[:, None] ** 0.8) + irr * rough[:, None] ** 0.8
        fres = F0 + (np.maximum(1 - rough[:, None], F0) - F0) * ((1 - NdV) ** 5)[:, None]
        col += envR * fres * (ao[:, None] ** 1.5) * mat.spec * 0.9
        a2 = (rough ** 2) ** 2
        kk = (rough + 1) ** 2 / 8
        for lt in lights:
            lc = np.asarray(lt["color"], np.float32) * lt.get("i", 1.0)
            if lt["type"] == "dir":
                L = nz(np.asarray(lt["dir"], np.float64)).astype(np.float32)
                L = np.broadcast_to(-L, Nn.shape)  # dir = light travel direction; L points to light
                att = np.ones(len(sel), np.float32)
            else:
                lv = np.asarray(lt["pos"], np.float32) - Pp
                dist = np.linalg.norm(lv, axis=1) + 1e-6
                L = lv / dist[:, None]
                rad = lt.get("radius", 2.0)
                att = np.clip(1 - (dist / rad) ** 2, 0, 1) ** 2
            NdL = np.sum(Nn * L, 1)
            dl = np.clip((NdL + mat.wrap) / (1 + mat.wrap), 0, 1)
            sh = np.ones(len(sel), np.float32)
            if sm is not None and lt is key:
                smap, lr, lu, ldr, S = sm
                pp = Pp.astype(np.float64) + Nn * 0.012 * radius
                rl = pp - center
                lxp = rl @ lr; lyp = rl @ lu; lzp = rl @ ldr + radius
                px_ = ((lxp / (2 * radius) + 0.5) * S); py_ = ((-lyp / (2 * radius) + 0.5) * S)
                acc = np.zeros(len(sel), np.float32)
                for ox in (-1.5, 0.0, 1.5):
                    for oy in (-1.5, 0.0, 1.5):
                        ix = np.clip((px_ + ox).astype(np.int32), 0, S - 1); iy = np.clip((py_ + oy).astype(np.int32), 0, S - 1)
                        acc += (lzp - 0.008 * radius <= smap[iy, ix])
                sh = acc / 9.0
                sh = 0.12 + 0.88 * sh
            Hh = L + V; Hh /= (np.linalg.norm(Hh, axis=1, keepdims=True) + 1e-9)
            NdH = np.clip(np.sum(Nn * Hh, 1), 0, 1); VdH = np.clip(np.sum(V * Hh, 1), 0, 1)
            dd = NdH ** 2 * (a2 - 1) + 1
            D = a2 / (math.pi * dd * dd + 1e-9)
            G = (NdV / (NdV * (1 - kk) + kk)) * (np.clip(NdL, 0, 1) / (np.clip(NdL, 0, 1) * (1 - kk) + kk + 1e-6))
            Fr = F0 + (1 - F0) * ((1 - VdH) ** 5)[:, None]
            spec = (D * G / (4 * NdV * np.clip(NdL, 1e-3, 1) + 1e-4))[:, None] * Fr * np.clip(NdL, 0, 1)[:, None]
            col += (diff_c / math.pi * math.pi * dl[:, None] + spec * mat.spec) * lc * (att * sh)[:, None]
        if mat.rim > 0:
            rimc = np.asarray(env.get("rim", (0.5, 0.7, 1.0)), np.float32)
            col += ((1 - NdV) ** 3 * mat.rim)[:, None] * rimc * ao[:, None]
        if emis is not None:
            col += emis; glow[sel] = emis
        hdr[sel] = col

    # ---- tone map + painterly grade at supersampled res, then resolve
    c = _aces(hdr * exposure)
    lum = (c * np.array([0.3, 0.59, 0.11], np.float32)).sum(1, keepdims=True)
    c = np.clip(lum + (c - lum) * sat, 0, 1)
    c = c ** (1 / 2.2)
    c = np.clip(c * c * (3 - 2 * c) * 0.35 + c * 0.65, 0, 1)
    buf = np.zeros((Hss, Wss, 4), np.float32); gbuf = np.zeros((Hss, Wss, 3), np.float32)
    buf[ys, xs, :3] = c; buf[ys, xs, 3] = 1.0; gbuf[ys, xs] = glow
    buf[..., :3] *= buf[..., 3:4]
    out = buf.reshape(H, ss, W, ss, 4).mean((1, 3)); g = gbuf.reshape(H, ss, W, ss, 3).mean((1, 3))
    return out, g


def blur(img, sigma):
    if sigma < 5:
        return ndi.gaussian_filter(img, (sigma, sigma, 0))
    k = max(2, int(sigma / 2.5))
    h, w = img.shape[:2]
    small = ndi.zoom(img, (1.0 / k, 1.0 / k, 1), order=1)
    small = ndi.gaussian_filter(small, (sigma / k, sigma / k, 0))
    out = ndi.zoom(small, (h / small.shape[0], w / small.shape[1], 1), order=1)
    return out[:h, :w]


def bloom_layer(glow, strength=1.0, scale=1.0):
    g = np.maximum(glow - 0.55, 0)
    L = blur(g, 2.5 * scale) * 0.55 + blur(g, 7 * scale) * 0.55 + blur(g, 18 * scale) * 0.5 + blur(g, 42 * scale) * 0.4
    return L * strength


def add_light(pm, L):
    """Composite additive light L (HxWx3, linear-ish 0..n) over premultiplied RGBA pm."""
    rgb = np.clip(pm[..., :3] + (1 - np.exp(-L * 1.4)) * 1.0, 0, 1)
    a = np.clip(np.maximum(pm[..., 3], rgb.max(-1) * np.clip(L.max(-1) * 1.6, 0, 1)), 0, 1)
    rgb = np.minimum(rgb, a[..., None] + 1e-4)
    return np.concatenate([rgb, a[..., None]], -1)


def to_image(pm):
    a = pm[..., 3:4]
    rgb = np.where(a > 1e-4, pm[..., :3] / np.maximum(a, 1e-4), 0)
    out = np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)], -1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def over(bg, fg):
    """Premultiplied 'over'."""
    return fg + bg * (1 - fg[..., 3:4])
