"""
Forsaken Kingdom - MBSE Sector-Light System (heritage: Duke Nukem 3D / Shadow Warrior / Blood).

Build-engine lighting is a *shade* number per sector/wall plus animated "light effects" (flicker, strobe, pulse, faulty
tube ...), distance depth-cue and brief dynamic flashes (weapon fire / explosions).  This module re-creates that model
for full 3D geometry in a way that is cheap at run time:

  OFFLINE (tools / level compiler)  ->  `bake_vertices()`
      every vertex gets six RGB light *channels* with real ray-cast occlusion against the AABB colliders:
          0 static   hemisphere ambient + steady lamps + emissive floor
          1 flame    torches, braziers, chandeliers .. (fast irregular flicker, Quake/Build style strings)
          2 candle   second flicker pattern so neighbouring flames never pulse in unison
          3 pulse    ether crystals, lava glow, water temple (slow breathing)
          4 fault    dying lamps of the dungeon (Blood-style flicker on/off)
          5 sky      storm-sky + sun term, scaled by sky visibility (outdoor surfaces only) - driven by lightning
  RUN TIME (renderer / software previews)  ->  `LightClock.weights(t)` gives the 6 channel weights of the moment,
      so the final light of a vertex is   sum_k weight_k * channel_k   (+ per-pixel dynamic lights),   tone-mapped.
      `DynamicLights` manages muzzle flashes / impact flashes, `LightField` samples the same data for sprites.

Pure numpy - no GL dependency, so it is shared by engine/renderer.py, tools/render_previews.py and the QA suite.
"""
from __future__ import annotations
import math, random
import numpy as np

CHANNELS = ("static", "flame", "candle", "pulse", "fault", "sky")
NCH = len(CHANNELS)
CH_STATIC, CH_FLAME, CH_CANDLE, CH_PULSE, CH_FAULT, CH_SKY = range(NCH)
LIGHT_RANGE = 2.0            # channel colours are stored /2 in uint8 -> 0..2.0 linear range
SKY_FLASH_GAIN = 2.8         # sky channel multiplier at the peak of a lightning strike
MAX_DYN = 8                  # dynamic lights evaluated per pixel

# Build / Quake style light strings: 'a' = dark, 'm' = normal, 'z' = double bright; 10 Hz, linearly interpolated
PATTERNS = {
    "flame":  "mmnmmommommnonmmonqnmmo",
    "candle": "nmonqnmomnmomomno",
    "pulse":  "abcdefghijklmnopqrstuvwxyzyxwvutsrqponmlkjihgfedcb",
    "fault":  "mmmmmmmmaaammmmmmmmmmmmmmaaamamaaammmmmmmmmmmmmmmmmmmmmmmaaaaammmmmm",
}
_PAT = {k: np.array([(ord(c) - 97) / 12.0 for c in v], np.float32) for k, v in PATTERNS.items()}
STYLE_TO_CH = {"storm": CH_SKY, "steady": CH_STATIC, "flame": CH_FLAME, "candle": CH_CANDLE, "pulse": CH_PULSE, "glow": CH_PULSE,
               "fault": CH_FAULT}
_FPS = {"flame": 10.0, "candle": 8.0, "pulse": 5.0, "fault": 7.0}


def pattern_value(name: str, t: float, phase: float = 0.0) -> float:
    p = _PAT[name]
    x = (t * _FPS[name] + phase * len(p)) % len(p)
    i = int(x); f = x - i
    return float(p[i] * (1.0 - f) + p[(i + 1) % len(p)] * f)


class Lightning:
    """Blood-style thunderstorm: deterministic schedule of double-pulse strikes (value 0..1)."""

    def __init__(self, seed: int = 7, horizon: float = 3600.0):
        rnd = random.Random(seed); t = 4.0; self.strikes: list[tuple[float, float]] = []
        while t < horizon:
            self.strikes.append((t, rnd.uniform(0.7, 1.0)))
            t += rnd.uniform(6.0, 17.0)
        self.starts = np.array([s[0] for s in self.strikes])

    def flash(self, t: float) -> float:
        i = int(np.searchsorted(self.starts, t, side="right")) - 1
        v = 0.0
        for j in (i - 1, i):
            if j < 0:
                continue
            s, a = self.strikes[j]; dt = t - s
            if dt < 0:
                continue
            v = max(v, a * math.exp(-dt * 9.0) if dt < 0.9 else 0.0)                       # main stroke
            d2 = dt - 0.17
            if d2 >= 0:
                v = max(v, 0.62 * a * math.exp(-d2 * 6.5) if d2 < 0.9 else 0.0)            # return stroke
        return float(min(1.0, v))


class LightClock:
    """Maps game time -> weights of the six light channels."""

    def __init__(self, seed: int = 7):
        self.lightning = Lightning(seed)
        self.override_flash: float | None = None   # previews / tests can pin the lightning value

    def flash(self, t: float) -> float:
        return self.override_flash if self.override_flash is not None else self.lightning.flash(t)

    def weights(self, t: float) -> np.ndarray:
        w = np.ones(NCH, np.float32)
        w[CH_FLAME] = 0.55 + 0.9 * pattern_value("flame", t)
        w[CH_CANDLE] = 0.55 + 0.9 * pattern_value("candle", t, 0.37)
        w[CH_PULSE] = 0.40 + 1.05 * pattern_value("pulse", t, 0.0)
        w[CH_FAULT] = min(1.0, pattern_value("fault", t, 0.21) * 1.05)
        w[CH_SKY] = 1.0 + SKY_FLASH_GAIN * self.flash(t)
        return w


def tonemap(c):
    """Soft filmic shoulder shared by GLSL and the software previews (keeps vibrant highlights)."""
    return np.clip(c / (1.0 + c * 0.22) * 1.18, 0.035, 1.35)


# --------------------------------------------------------------------------------------------- light styles
def assign_styles(lights: list[dict]) -> None:
    """Deterministically give every compiled lamp a Build-style light effect (in place)."""
    for i, l in enumerate(lights):
        if "style" in l:
            continue
        r, g, b = l["color"]; x, y, z = l["pos"]
        h = (int(abs(x) * 7.3 + abs(z) * 3.1 + abs(y) * 5.7) + i) % 10
        if y < -0.9 and h < 4:
            st = "fault"                                          # dying dungeon tubes
        elif b > r + 0.25:
            st = "pulse"                                          # ether / water glow
        elif g > r + 0.15:
            st = "pulse"
        elif r > 0.9 and g < 0.5:
            st = "pulse"                                          # lava crucible breathing glow
        elif h < 5:
            st = "flame"
        elif h < 8:
            st = "candle"
        else:
            st = "steady"
        l["style"] = st


# --------------------------------------------------------------------------------------------- occlusion
def _boxes(colliders) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(colliders, np.float32).reshape(-1, 6)
    e = 0.025
    return b[:, :3] + e, b[:, 3:] - e


def ray_blocked(P: np.ndarray, Q: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, budget: int = 1_500_000) -> np.ndarray:
    """Segment P[i]->Q[i] vs. AABB set (slab test). Boxes that contain the start point are ignored. -> bool (n,)"""
    n, m = len(P), len(bmin)
    out = np.zeros(n, bool)
    if n == 0 or m == 0:
        return out
    step = max(1, budget // m)
    for s in range(0, n, step):
        p = P[s:s + step]; q = Q[s:s + step]
        d = q - p
        d = np.where(np.abs(d) < 1e-7, 1e-7, d)
        inv = 1.0 / d
        t0 = (bmin[None] - p[:, None]) * inv[:, None]
        t1 = (bmax[None] - p[:, None]) * inv[:, None]
        tmin = np.minimum(t0, t1).max(axis=2); tmax = np.maximum(t0, t1).min(axis=2)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin < 1.0)
        inside = ((p[:, None] > bmin[None]) & (p[:, None] < bmax[None])).all(axis=2)
        out[s:s + step] = (hit & ~inside).any(axis=1)
    return out


def raycast(origin, direction, colliders, max_dist: float = 60.0):
    """First solid hit along a ray -> (distance, normal) or (None, None).  Used for impact flashes."""
    o = np.asarray(origin, np.float32); d = np.asarray(direction, np.float32); d = d / (np.linalg.norm(d) + 1e-9)
    b = np.asarray(colliders, np.float32).reshape(-1, 6)
    if not len(b):
        return None, None
    dd = np.where(np.abs(d) < 1e-7, 1e-7, d)
    t0 = (b[:, :3] - o) / dd; t1 = (b[:, 3:] - o) / dd
    tn = np.minimum(t0, t1); tf = np.maximum(t0, t1)
    tmin = tn.max(axis=1); tmax = tf.min(axis=1)
    ok = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.02) & (tmin < max_dist)
    if not ok.any():
        return None, None
    k = int(np.argmin(np.where(ok, tmin, 1e9)))
    axis = int(np.argmax(tn[k])); nrm = np.zeros(3, np.float32); nrm[axis] = -np.sign(d[axis]) if d[axis] != 0 else 1.0
    return float(tmin[k]), nrm


# --------------------------------------------------------------------------------------------- the bake
_SKY_TILT = math.radians(35.0)
_SKY_DIRS = np.array([(0, 1, 0), (math.sin(_SKY_TILT), math.cos(_SKY_TILT), 0), (-math.sin(_SKY_TILT), math.cos(_SKY_TILT), 0),
                      (0, math.cos(_SKY_TILT), math.sin(_SKY_TILT)), (0, math.cos(_SKY_TILT), -math.sin(_SKY_TILT))], np.float32)
_SKY_W = np.array([0.36, 0.16, 0.16, 0.16, 0.16], np.float32)
SUN_DIR = np.array([-0.42, 0.80, -0.42], np.float32); SUN_DIR /= np.linalg.norm(SUN_DIR)
SKY_TINT = np.array([0.62, 0.70, 0.95], np.float32)       # cool storm zenith
SUN_TINT = np.array([0.70, 0.76, 0.98], np.float32)       # pale moon/storm key
AMBIENT = np.array([0.125, 0.130, 0.175], np.float32)     # indoor shade-floor, cool
EMISSIVE_TEX = {"flat_lava_magma": (0.80, 0.52, 0.30), "flat_cobalt_water": (0.50, 0.66, 0.90),
                "wall_stained_glass_arch": (0.88, 0.88, 0.90), "wall_stained_glass_eye": (0.88, 0.88, 0.90)}


def sky_visibility(pos: np.ndarray, nrm: np.ndarray, colliders, ray_len: float = 46.0, raw_boxes=None) -> np.ndarray:
    """Fraction (0..1) of the sky dome (5 sample rays) visible from every point."""
    n = len(pos); vis = np.zeros(n, np.float32)
    bmin, bmax = raw_boxes if raw_boxes is not None else _boxes(colliders)
    start = pos + nrm * 0.07
    cell = np.floor(start[:, [0, 2]] / 8.0).astype(np.int32)
    key = cell[:, 0] * 4096 + cell[:, 1]
    order = np.argsort(key, kind="stable"); ks = key[order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    for grp in np.split(order, bounds):
        if not len(grp):
            continue
        pg = start[grp]
        lo = pg.min(axis=0) - np.array([27.0, 0.0, 27.0]); hi = pg.max(axis=0) + np.array([27.0, 0.0, 27.0])
        sel = (bmax[:, 0] >= lo[0]) & (bmin[:, 0] <= hi[0]) & (bmax[:, 2] >= lo[2]) & (bmin[:, 2] <= hi[2]) & (bmax[:, 1] >= lo[1])
        bn, bx = bmin[sel], bmax[sel]
        acc = np.zeros(len(grp), np.float32)
        for d, w in zip(_SKY_DIRS, _SKY_W):
            blocked = ray_blocked(pg, pg + d * ray_len, bn, bx)
            acc += w * (~blocked)
        vis[grp] = acc
    return vis


def bake_vertices(pos: np.ndarray, nrm: np.ndarray, ao: np.ndarray, lights: list[dict], colliders, tex: str = "") -> np.ndarray:
    """-> float32 (NCH, N, 3) linear channel colours with ray-cast occlusion."""
    n = len(pos)
    ch = np.zeros((NCH, n, 3), np.float32)
    bmin, bmax = _boxes(colliders)
    start = pos + nrm * 0.06

    # --- static: indoor shade floor (hemisphere) ; sky: storm ambient + key, gated by sky visibility
    up = np.clip(nrm[:, 1] * 0.5 + 0.5, 0, 1)[:, None]
    chasm = np.clip((pos[:, 1] + 28.0) / 26.0, 0.14, 1.0)[:, None]
    ch[CH_STATIC] = AMBIENT[None] * (0.75 + 0.55 * up) * ao[:, None] * chasm
    sv = sky_visibility(pos, nrm, colliders)[:, None]
    ndl = np.clip(nrm @ SUN_DIR, 0, 1)[:, None]
    ch[CH_SKY] = (SKY_TINT[None] * (0.30 + 0.20 * up) + SUN_TINT[None] * 0.50 * ndl) * sv * ao[:, None] * chasm

    # --- point lamps, per style channel, with occlusion
    for l in lights:
        lp = np.asarray(l["pos"], np.float32); rad = float(l["radius"]); inten = float(l["intensity"])
        col = np.asarray(l["color"], np.float32); k = STYLE_TO_CH[l.get("style", "steady")]
        near = np.flatnonzero(((pos - lp) ** 2).sum(axis=1) < rad * rad)
        if not len(near):
            continue
        diff = lp - pos[near]; dist = np.sqrt((diff ** 2).sum(axis=1) + 0.25); ldir = diff / dist[:, None]
        nd = np.clip((nrm[near] * ldir).sum(axis=1) * 0.80 + 0.20, 0.0, 1.0)
        att = np.clip(1.0 - dist / rad, 0.0, 1.0) ** 2 * inten * nd
        keep = att > 0.004
        near, att, ldir = near[keep], att[keep], ldir[keep]
        if not len(near):
            continue
        sel = (bmax >= lp - rad).all(axis=1) & (bmin <= lp + rad).all(axis=1) & ~((lp > bmin) & (lp < bmax)).all(axis=1)
        P = start[near]; Q = lp[None] - ldir * 0.30
        blocked = ray_blocked(P, Q.astype(np.float32), bmin[sel], bmax[sel])
        vis = np.where(blocked, 0.0, 1.0).astype(np.float32)
        ch[k][near] += (att * vis)[:, None] * col[None]

    # --- Build/Doom-style directional face shade ("fake contrast"): N/S-facing walls sit a shade darker, E/W-facing walls a shade
    # lighter, ceilings / undersides fall off - gives every box, tower and arch a readable lit/shadow side even in flat storm light
    fc = 1.0 + 0.085 * np.abs(nrm[:, 0]) - 0.10 * np.abs(nrm[:, 2]) - 0.10 * np.clip(-nrm[:, 1], 0.0, 1.0)
    ch *= fc[None, :, None].astype(np.float32)

    # --- emissive surfaces: lava / water / stained glass glow on their own (pulse channel carries the breathing)
    if tex in EMISSIVE_TEX:
        e = np.asarray(EMISSIVE_TEX[tex], np.float32)
        ch[CH_STATIC] = np.maximum(ch[CH_STATIC], e[None] * 0.55)
        ch[CH_PULSE] += e[None] * 0.32
    return ch


def pack_u8(ch: np.ndarray, emissive: np.ndarray | None = None) -> np.ndarray:
    """(NCH,N,3) float -> (N,NCH,4) uint8 (rgb/2.0, alpha = emissive flag on the static channel)."""
    q = np.clip(ch / LIGHT_RANGE, 0, 1) * 255.0 + 0.5
    out = np.zeros((ch.shape[1], NCH, 4), np.uint8)
    out[:, :, :3] = q.transpose(1, 0, 2).astype(np.uint8)
    if emissive is not None:
        out[:, CH_STATIC, 3] = (np.clip(emissive, 0, 1) * 255).astype(np.uint8)
    return out


def unpack_u8(lc: np.ndarray) -> np.ndarray:
    """(N,NCH,4) uint8 -> (NCH,N,3) float32 linear."""
    return lc[:, :, :3].astype(np.float32).transpose(1, 0, 2) / 255.0 * LIGHT_RANGE


def mix_vertices(ch: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Final static+animated light of every vertex for the given channel weights -> (N,3) linear."""
    return np.tensordot(weights.astype(np.float32), ch, axes=(0, 0))


# --------------------------------------------------------------------------------------------- dynamic lights
class DynamicLights:
    """Short-lived flashes (muzzle blasts, bolt impacts, ether bursts) - the Duke 3D 'weapon flash' idea, per pixel."""

    def __init__(self):
        self.items: list[dict] = []

    def flash(self, pos, color, radius=11.0, intensity=2.2, duration=0.28, delay=0.0, flicker=0.25, follow=None):
        self.items.append(dict(pos=np.asarray(pos, np.float32), color=np.asarray(color, np.float32), radius=radius,
                               intensity=intensity, dur=duration, age=-delay, flicker=flicker, follow=follow,
                               seed=random.random() * 10))

    def update(self, dt: float, eye=None, fwd=None):
        for it in self.items:
            it["age"] += dt
            if it["follow"] is not None and eye is not None:
                it["pos"] = np.asarray(eye, np.float32) + np.asarray(fwd, np.float32) * it["follow"]
        self.items = [it for it in self.items if it["age"] < it["dur"]]

    def _strength(self, it) -> float:
        if it["age"] < 0:
            return 0.0
        u = it["age"] / it["dur"]
        env = (1.0 - u) ** 1.7 * min(1.0, it["age"] / 0.018 + 0.2)
        jit = 1.0 + it["flicker"] * math.sin(it["age"] * 83.0 + it["seed"]) * (1.0 - u)
        return max(0.0, env * jit)

    def gather(self, eye, n: int = MAX_DYN):
        """-> (pos (n,4: xyz+radius), colour (n,4: rgb*strength*intensity)) padded with zeros, nearest/brightest first."""
        pos = np.zeros((n, 4), np.float32); col = np.zeros((n, 4), np.float32)
        act = [(self._strength(it) * it["intensity"], it) for it in self.items if it["age"] >= 0]
        act.sort(key=lambda a: -a[0] / (1.0 + float(np.sum((a[1]["pos"] - np.asarray(eye)) ** 2)) * 0.01))
        for i, (s, it) in enumerate(act[:n]):
            pos[i, :3] = it["pos"]; pos[i, 3] = it["radius"]; col[i, :3] = it["color"] * s
        return pos, col

    def total_at(self, p, nrm=None) -> np.ndarray:
        """CPU evaluation (software previews, sprite lighting) of the dynamic term at point(s) p (N,3) -> (N,3)."""
        p = np.atleast_2d(np.asarray(p, np.float32)); out = np.zeros((len(p), 3), np.float32)
        for it in self.items:
            s = self._strength(it) * it["intensity"]
            if s <= 0:
                continue
            diff = it["pos"][None] - p; dist = np.sqrt((diff ** 2).sum(axis=1) + 0.25)
            att = np.clip(1.0 - dist / it["radius"], 0, 1) ** 2
            nd = 1.0 if nrm is None else np.clip((np.atleast_2d(nrm) * diff / dist[:, None]).sum(axis=1) * 0.8 + 0.2, 0, 1)
            out += (att * nd * s)[:, None] * it["color"][None]
        return out


# --------------------------------------------------------------------------------------------- sprite light sampling
class LightField:
    """Samples the same lamp data for sprites (weapon view, props): ambient + sky visibility + occluded lamps."""

    def __init__(self, lights: list[dict], colliders, clock: LightClock | None = None):
        assign_styles(lights)
        self.lights = lights; self.clock = clock or LightClock()
        self.lpos = np.array([l["pos"] for l in lights], np.float32).reshape(-1, 3)
        self.lrad = np.array([l["radius"] for l in lights], np.float32)
        self.lint = np.array([l["intensity"] for l in lights], np.float32)
        self.lcol = np.array([l["color"] for l in lights], np.float32).reshape(-1, 3)
        self.lch = np.array([STYLE_TO_CH[l.get("style", "steady")] for l in lights], np.int32)
        self.bmin, self.bmax = _boxes(colliders)

    def channels_at(self, p, occlude: bool = True) -> np.ndarray:
        """-> (NCH,3) channel colours at world point p (omni-directional, as for a billboard sprite)."""
        p = np.asarray(p, np.float32); ch = np.zeros((NCH, 3), np.float32)
        ch[CH_STATIC] = AMBIENT * 1.1
        near = np.flatnonzero(((self.lpos - p) ** 2).sum(axis=1) < self.lrad ** 2)
        for i in near:
            diff = self.lpos[i] - p; dist = math.sqrt(float(diff @ diff) + 0.25)
            att = max(0.0, 1.0 - dist / self.lrad[i]) ** 2 * self.lint[i] * 0.85
            if att < 0.004:
                continue
            if occlude:
                lp = self.lpos[i]
                sel = (self.bmax >= lp - self.lrad[i]).all(axis=1) & (self.bmin <= lp + self.lrad[i]).all(axis=1) & ~((lp > self.bmin) & (lp < self.bmax)).all(axis=1)
                q = lp - diff / dist * 0.3
                if ray_blocked(p[None] + np.array([0, 0.1, 0], np.float32), q[None].astype(np.float32), self.bmin[sel], self.bmax[sel])[0]:
                    continue
            ch[self.lch[i]] += att * self.lcol[i]
        sv = 0.0
        if occlude:
            pp = (p + np.array([0, 0.3, 0], np.float32))[None]
            sv = float(sky_visibility(pp, np.array([[0, 1, 0]], np.float32), None, raw_boxes=(self.bmin, self.bmax))[0])
        ch[CH_SKY] = (SKY_TINT * 0.40 + SUN_TINT * 0.28) * sv
        return ch

    def sample(self, p, t: float, dyn: DynamicLights | None = None, occlude: bool = True) -> np.ndarray:
        ch = self.channels_at(p, occlude=occlude)
        c = mix_vertices(ch[:, None, :], self.clock.weights(t))[0]
        if dyn is not None:
            c = c + dyn.total_at(np.asarray(p, np.float32)[None] + np.array([0, 1.0, 0], np.float32))[0]
        return tonemap(c)
