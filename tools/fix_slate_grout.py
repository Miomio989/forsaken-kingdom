"""v0.6 texture fix: flat_diamond_slate had pure-black, ink-thick grout lines (read as a glitchy black grid in-engine and
moire'd at grazing angles).  Re-paints the joints as deep blue-slate mortar with an anti-aliased edge, a lit chamfer on the
upper-left arris and a contact shadow on the lower-right (wrap-safe: the tile stays seamless)."""
import os, numpy as np
from PIL import Image
from scipy import ndimage as ndi
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P = os.path.join(ROOT, "assets", "textures", "flat_diamond_slate.png")
a = np.asarray(Image.open(P).convert("RGB"), np.float32)
lum = a.max(axis=2)
m = np.clip((78.0 - lum) / 50.0, 0, 1)
m = ndi.gaussian_filter(m, 0.9, mode="wrap")
m = np.clip(m * 1.15, 0, 1)
rng = np.random.RandomState(5)
noise = ndi.gaussian_filter(rng.rand(*lum.shape), 1.4, mode="wrap"); noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
grout = np.stack([44 + 16 * noise, 47 + 16 * noise, 66 + 20 * noise], -1)
out = a * (1 - m[..., None] * 0.92) + grout * (m[..., None] * 0.92)
hl = np.clip(np.roll(m, (-2, -2), (0, 1)) - m, 0, 1)         # slab pixels whose lower-right neighbour is grout -> lit arris
sh = np.clip(np.roll(m, (2, 2), (0, 1)) - m, 0, 1)            # slab pixels in the shadow of the upper-left slab edge
out = out + hl[..., None] * np.array([40, 42, 52], np.float32) - sh[..., None] * 26
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").save(P, optimize=True)
print("flat_diamond_slate grout repainted; dark fraction", float((np.clip(out, 0, 255).max(2) < 30).mean()))
