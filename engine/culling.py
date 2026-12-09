"""
Forsaken Kingdom - spatial chunking & frustum / distance culling for the static level mesh (pure numpy, GL-free).

The compiled level is ~40k triangles in 36 texture batches.  Drawing every batch every frame wastes the GPU on the
~80 % of the Citadel that is behind the camera, behind a tower or lost in the chasm fog.  `ChunkedBatch` re-orders
the triangles of a batch into compact 3D grid cells (so every cell is one contiguous vertex range) and
`visible_ranges()` returns - after a vectorised sphere/frustum + fog-distance test of all cells - the merged
(first, count) ranges to hand to glMultiDrawArrays.  One cell ~ 12 m, so chunk counts stay in the low hundreds.
"""
from __future__ import annotations
import math
import numpy as np

CELL = 12.0


class ChunkedBatch:
    def __init__(self, verts: np.ndarray, extra: list[np.ndarray] | None = None, cell: float = CELL):
        """verts (N,3) float32 with N % 3 == 0.  `extra` arrays (N,...) are re-ordered identically (uv, light ...)."""
        n = len(verts)
        tri = verts.reshape(-1, 3, 3)
        cen = tri.mean(axis=1)
        cid = np.floor(cen / cell).astype(np.int64)
        key = (cid[:, 0] + 512) * 1_000_000 + (cid[:, 1] + 512) * 1_000 + (cid[:, 2] + 512)
        order = np.argsort(key, kind="stable")
        self.tri_order = order
        ks = key[order]
        cut = np.flatnonzero(np.diff(ks)) + 1
        starts = np.concatenate([[0], cut]); ends = np.concatenate([cut, [len(ks)]])
        vo = np.repeat(order * 3, 3) + np.tile(np.arange(3), len(order))       # vertex permutation
        self.vert_order = vo
        sv = verts[vo].reshape(-1, 3, 3)
        self.verts = verts[vo]
        self.extra = [e[vo] for e in (extra or [])]
        c = len(starts)
        self.cmin = np.zeros((c, 3), np.float32); self.cmax = np.zeros((c, 3), np.float32)
        for i, (s, e) in enumerate(zip(starts, ends)):
            pts = sv[s:e].reshape(-1, 3)
            self.cmin[i] = pts.min(axis=0); self.cmax[i] = pts.max(axis=0)
        self.first = (starts * 3).astype(np.int32); self.count = ((ends - starts) * 3).astype(np.int32)
        self.center = (self.cmin + self.cmax) * 0.5
        self.radius = np.linalg.norm(self.cmax - self.cmin, axis=1) * 0.5
        self.n_chunks = c

    @staticmethod
    def frustum_planes(fwd, right, up, vfov_deg: float, aspect: float, margin_deg: float = 3.0):
        """Inward-pointing normalised side planes (4,3) for a symmetric perspective frustum through the eye."""
        ty = math.tan(math.radians(vfov_deg * 0.5 + margin_deg)); tx = ty * aspect
        f = np.asarray(fwd, np.float32); r = np.asarray(right, np.float32); u = np.asarray(up, np.float32)
        pl = np.stack([f * tx - r, f * tx + r, f * ty - u, f * ty + u]).astype(np.float32)
        return pl / np.linalg.norm(pl, axis=1, keepdims=True)

    def visible_mask(self, eye, fwd, planes, far: float) -> np.ndarray:
        rel = self.center - np.asarray(eye, np.float32)
        ok = (rel @ np.asarray(fwd, np.float32)) > -self.radius
        ok &= (rel @ planes.T >= -self.radius[:, None]).all(axis=1)
        # nearest-point distance for the fog / far cut-off
        d2 = (np.maximum(np.maximum(self.cmin - eye, 0.0), np.maximum(np.asarray(eye, np.float32) - self.cmax, 0.0)) ** 2).sum(axis=1)
        ok &= d2 < far * far
        return ok

    def visible_ranges(self, eye, fwd, planes, far: float):
        """-> (first int32[], count int32[]) merged ranges of the visible chunks."""
        m = self.visible_mask(eye, fwd, planes, far)
        idx = np.flatnonzero(m)
        if not len(idx):
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        f = self.first[idx]; c = self.count[idx]
        brk = np.flatnonzero(f[1:] != f[:-1] + c[:-1]) + 1
        s = np.concatenate([[0], brk]); e = np.concatenate([brk, [len(idx)]])
        first = f[s]; count = np.array([c[a:b].sum() for a, b in zip(s, e)], np.int32)
        return first.astype(np.int32), count
