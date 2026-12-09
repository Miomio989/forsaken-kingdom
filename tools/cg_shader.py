"""
MBSE Procedural Painterly CG Shader & Surface Foundry Core.
Combines 2x-supersampled SVG 2.0 vector geometry & heightmaps with mathematically
seamless multi-octave fBm, Voronoi fracture fields, wood fibers, hammered metal,
normal-map directional studio/torch shading, Blinn-Phong specular, multi-radius AO,
and painterly brushwork to produce crisp 512x512 AAA dark-fantasy textures.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel, maximum_filter, minimum_filter
from PIL import Image, ImageFilter, ImageEnhance


def periodic_value_noise(h: int, w: int, freq_y: int, freq_x: int, seed: int) -> np.ndarray:
    """Mathematically 100% seamless tileable bicubic-like smooth noise."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)

    ys = np.linspace(0, freq_y, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, freq_x, w, endpoint=False, dtype=np.float32)
    yi = np.floor(ys).astype(np.int32)
    xi = np.floor(xs).astype(np.int32)
    yf = ys - yi
    xf = xs - xi

    # Quintic Hermite smoothstep for artifact-free derivatives
    u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
    v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)

    y0 = yi % freq_y
    y1 = (yi + 1) % freq_y
    x0 = xi % freq_x
    x1 = (xi + 1) % freq_x

    c00 = grid[y0[:, None], x0[None, :]]
    c10 = grid[y0[:, None], x1[None, :]]
    c01 = grid[y1[:, None], x0[None, :]]
    c11 = grid[y1[:, None], x1[None, :]]

    nx0 = c00 + (c10 - c00) * u[None, :]
    nx1 = c01 + (c11 - c01) * u[None, :]
    return nx0 + (nx1 - nx0) * v[:, None]


def periodic_fbm(h: int, w: int, base_freq: int = 4, octaves: int = 6,
                 persistence: float = 0.54, seed: int = 42,
                 aniso_x: float = 1.0, aniso_y: float = 1.0) -> np.ndarray:
    """Seamless multi-octave fractal Brownian motion in [0, 1]."""
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for i in range(octaves):
        fx = max(2, int(round(base_freq * (2 ** i) * aniso_x)))
        fy = max(2, int(round(base_freq * (2 ** i) * aniso_y)))
        fx = min(fx, w // 2)
        fy = min(fy, h // 2)
        total += periodic_value_noise(h, w, fy, fx, seed + i * 97) * amp
        amp_sum += amp
        amp *= persistence
    out = total / max(amp_sum, 1e-6)
    return np.clip((out - out.min()) / max(out.max() - out.min(), 1e-6), 0.0, 1.0)


def periodic_worley(h: int, w: int, cells_y: int, cells_x: int, seed: int = 101,
                    jitter: float = 0.85):
    """Seamless toroidal Worley / Voronoi distance fields (f1, f2, edge = f2 - f1)."""
    rng = np.random.default_rng(seed)
    pts_y = (np.arange(cells_y)[:, None] + 0.5 + (rng.random((cells_y, cells_x)) - 0.5) * jitter)
    pts_x = (np.arange(cells_x)[None, :] + 0.5 + (rng.random((cells_y, cells_x)) - 0.5) * jitter)

    ys = np.linspace(0, cells_y, h, endpoint=False, dtype=np.float32)[:, None]
    xs = np.linspace(0, cells_x, w, endpoint=False, dtype=np.float32)[None, :]

    # Vectorized periodic cell search over 3x3 neighborhood
    cy = np.floor(ys).astype(np.int32)
    cx = np.floor(xs).astype(np.int32)

    f1 = np.full((h, w), 1e6, dtype=np.float32)
    f2 = np.full((h, w), 1e6, dtype=np.float32)
    cell_id = np.zeros((h, w), dtype=np.int32)

    for dy in (-1, 0, 1):
        ny = (cy + dy) % cells_y
        off_y = np.where((cy + dy) < 0, -cells_y, np.where((cy + dy) >= cells_y, cells_y, 0))
        for dx in (-1, 0, 1):
            nx = (cx + dx) % cells_x
            off_x = np.where((cx + dx) < 0, -cells_x, np.where((cx + dx) >= cells_x, cells_x, 0))

            py = pts_y[ny, nx] + off_y
            px = pts_x[ny, nx] + off_x
            dist = np.sqrt((ys - py) ** 2 + (xs - px) ** 2)

            mask1 = dist < f1
            f2 = np.where(mask1, f1, np.minimum(f2, dist))
            f1 = np.where(mask1, dist, f1)
            cell_id = np.where(mask1, ny * cells_x + nx, cell_id)

    edge = np.clip(f2 - f1, 0.0, 1.0)
    return f1, f2, edge, cell_id


def ridged_fbm(h: int, w: int, base_freq: int = 4, octaves: int = 5, seed: int = 77) -> np.ndarray:
    """Ridged multifractal for stone veins, lightning cracks, magma fissures."""
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for i in range(octaves):
        f = min(base_freq * (2 ** i), min(h, w) // 2)
        n = periodic_value_noise(h, w, f, f, seed + i * 131)
        r = 1.0 - np.abs(n * 2.0 - 1.0)
        r = r * r
        total += r * amp
        amp_sum += amp
        amp *= 0.52
    return np.clip(total / max(amp_sum, 1e-6), 0.0, 1.0)


def wood_fiber_field(h: int, w: int, vertical: bool = True, seed: int = 33) -> np.ndarray:
    """Seamless rich organic wood grain with rings and fibrous streaks."""
    if vertical:
        warp = periodic_fbm(h, w, base_freq=3, octaves=4, seed=seed, aniso_x=1.5, aniso_y=0.5)
        streaks = periodic_fbm(h, w, base_freq=8, octaves=5, seed=seed + 19, aniso_x=4.0, aniso_y=0.5)
        xs = np.linspace(0, 1, w, endpoint=False, dtype=np.float32)[None, :]
        rings = 0.5 + 0.5 * np.sin((xs * 22.0 + warp * 4.5) * np.pi * 2.0)
    else:
        warp = periodic_fbm(h, w, base_freq=3, octaves=4, seed=seed, aniso_x=0.5, aniso_y=1.5)
        streaks = periodic_fbm(h, w, base_freq=8, octaves=5, seed=seed + 19, aniso_x=0.5, aniso_y=4.0)
        ys = np.linspace(0, 1, h, endpoint=False, dtype=np.float32)[:, None]
        rings = 0.5 + 0.5 * np.sin((ys * 22.0 + warp * 4.5) * np.pi * 2.0)
    return np.clip(0.55 * streaks + 0.45 * rings, 0.0, 1.0)


def domain_warp(field: np.ndarray, strength: float = 12.0, freq: int = 4, seed: int = 55) -> np.ndarray:
    """Seamless toroidal domain warping for organic painterly flow."""
    h, w = field.shape[:2]
    dx = (periodic_fbm(h, w, base_freq=freq, octaves=4, seed=seed) - 0.5) * 2.0 * strength
    dy = (periodic_fbm(h, w, base_freq=freq, octaves=4, seed=seed + 71) - 0.5) * 2.0 * strength
    ys = (np.arange(h, dtype=np.float32)[:, None] + dy) % h
    xs = (np.arange(w, dtype=np.float32)[None, :] + dx) % w
    y0 = np.floor(ys).astype(np.int32) % ys.shape[0]
    x0 = np.floor(xs).astype(np.int32) % xs.shape[1]
    y1 = (y0 + 1) % h
    x1 = (x0 + 1) % w
    fy = ys - y0
    fx = xs - x0
    if field.ndim == 2:
        c00 = field[y0, x0]; c10 = field[y0, x1]
        c01 = field[y1, x0]; c11 = field[y1, x1]
        return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy
    else:
        fx = fx[..., None]; fy = fy[..., None]
        c00 = field[y0, x0]; c10 = field[y0, x1]
        c01 = field[y1, x0]; c11 = field[y1, x1]
        return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def compute_normals(height: np.ndarray, strength: float = 5.5):
    """Compute seamless Sobel normal map (nx, ny, nz) from heightfield [0..1]."""
    gx = sobel(height, axis=1, mode='wrap') * strength
    gy = sobel(height, axis=0, mode='wrap') * strength
    nz = np.ones_like(height, dtype=np.float32)
    length = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    return -gx / length, -gy / length, nz / length


def compute_ao(height: np.ndarray, radii=(4, 12, 28), weights=(0.45, 0.35, 0.20),
               strength: float = 0.65) -> np.ndarray:
    """Multi-scale horizon/cavity Ambient Occlusion from heightfield."""
    ao = np.ones_like(height, dtype=np.float32)
    for r, wt in zip(radii, weights):
        blur = gaussian_filter(height, sigma=r, mode='wrap')
        # Crevices where local height is lower than surrounding average get darkened
        cavity = np.clip(blur - height, 0.0, 1.0)
        ao -= cavity * wt * strength * 3.2
    return np.clip(ao, 0.22, 1.0)


def compute_edge_wear(height: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """Detect raised bevel edges/crests for hand-painted edge highlight chipping."""
    blur = gaussian_filter(height, sigma=radius, mode='wrap')
    crest = np.clip(height - blur, 0.0, 1.0)
    return np.clip(crest * 4.2, 0.0, 1.0)


def shade_pbr_painterly(
    albedo_rgb: np.ndarray,
    height: np.ndarray,
    normal_strength: float = 5.5,
    ao_strength: float = 0.68,
    spec_power: float = 28.0,
    spec_intensity: float = 0.28,
    spec_mask: np.ndarray | None = None,
    emissive_rgb: np.ndarray | None = None,
    key_dir=(-0.55, -0.62, 0.56),
    key_color=(1.14, 1.07, 0.96),
    fill_dir=(0.48, 0.52, 0.70),
    fill_color=(0.34, 0.40, 0.52),
    ambient_color=(0.24, 0.25, 0.30),
    edge_wear_strength: float = 0.18,
    painterly_seed: int = 13,
    saturation_boost: float = 1.12,
) -> np.ndarray:
    """
    Full MBSE CG Painterly Lighting Pipeline:
    - Seamless Sobel normal shading (warm 3/4 upper-left key + cool shadow fill)
    - Multi-radius Ambient Occlusion
    - Blinn-Phong metallic/stone specular highlights
    - Painterly warm/cool pigment modulation & beveled edge-wear highlights
    - Emissive glow bloom addition (for stained glass, lava, glowing runes)
    """
    h, w = height.shape
    albedo = np.clip(albedo_rgb.astype(np.float32), 0.0, 1.0)

    # Subtle painterly pigment temperature drift (hand-painted brush feel)
    p_warm = periodic_fbm(h, w, base_freq=6, octaves=4, seed=painterly_seed)
    p_cool = periodic_fbm(h, w, base_freq=9, octaves=4, seed=painterly_seed + 41)
    albedo[..., 0] = np.clip(albedo[..., 0] * (0.93 + 0.14 * p_warm), 0.0, 1.0)
    albedo[..., 1] = np.clip(albedo[..., 1] * (0.95 + 0.10 * (0.5 * p_warm + 0.5 * p_cool)), 0.0, 1.0)
    albedo[..., 2] = np.clip(albedo[..., 2] * (0.93 + 0.14 * p_cool), 0.0, 1.0)

    nx, ny, nz = compute_normals(height, strength=normal_strength)
    ao = compute_ao(height, strength=ao_strength)
    edge = compute_edge_wear(height, radius=3.5)

    # Normalize lights
    kd = np.array(key_dir, dtype=np.float32)
    kd /= np.linalg.norm(kd)
    fd = np.array(fill_dir, dtype=np.float32)
    fd /= np.linalg.norm(fd)

    # Wrapped diffuse for soft painterly roll-off (classic Blizzard/ArtStation/MBSE look)
    ndotl_key = np.clip((nx * kd[0] + ny * kd[1] + nz * kd[2] + 0.25) / 1.25, 0.0, 1.0)
    ndotl_fill = np.clip(nx * fd[0] + ny * fd[1] + nz * fd[2], 0.0, 1.0)

    # Blinn-Phong specular (view vector straight out = (0, 0, 1))
    hv = kd + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    hv /= np.linalg.norm(hv)
    ndoth = np.clip(nx * hv[0] + ny * hv[1] + nz * hv[2], 0.0, 1.0)
    spec = (ndoth ** spec_power) * spec_intensity
    if spec_mask is not None:
        spec = spec * spec_mask

    kc = np.array(key_color, dtype=np.float32)[None, None, :]
    fc = np.array(fill_color, dtype=np.float32)[None, None, :]
    ac = np.array(ambient_color, dtype=np.float32)[None, None, :]

    light = ac * ao[..., None] + kc * (ndotl_key[..., None] * (0.35 + 0.65 * ao[..., None])) + fc * (ndotl_fill[..., None] * ao[..., None])
    lit = albedo * light

    # Add warm-gold edge-wear chipping on stone/metal crests
    wear_noise = periodic_fbm(h, w, base_freq=16, octaves=3, seed=painterly_seed + 88)
    edge_hl = edge * (0.45 + 0.55 * wear_noise) * edge_wear_strength
    lit = lit + edge_hl[..., None] * np.array([1.0, 0.96, 0.88], dtype=np.float32)[None, None, :] * (0.4 + 0.6 * albedo)

    # Add specular highlight
    lit = lit + spec[..., None] * kc * (0.35 + 0.65 * albedo)

    # Optional emissive + soft bloom
    if emissive_rgb is not None:
        em = np.clip(emissive_rgb.astype(np.float32), 0.0, 2.0)
        bloom = np.stack([
            gaussian_filter(em[..., c], sigma=9.0, mode='wrap') for c in range(3)
        ], axis=-1)
        lit = lit + em + bloom * 0.42

    # Saturation vibrance curve (MBSE signature vividness without clipping)
    lit = np.clip(lit, 0.0, 1.0)
    if saturation_boost != 1.0:
        luma = (0.299 * lit[..., 0] + 0.587 * lit[..., 1] + 0.114 * lit[..., 2])[..., None]
        lit = np.clip(luma + (lit - luma) * saturation_boost, 0.0, 1.0)

    # Gentle S-curve tonal contrast for crisp readability at distance
    lit = np.clip((lit - 0.5) * 1.06 + 0.5, 0.0, 1.0)
    return lit


def load_rgba_float(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load PNG as float32 (rgb [0..1], alpha [0..1])."""
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr[..., :3], arr[..., 3]


def load_gray_float(path: str) -> np.ndarray:
    """Load PNG height/mask as float32 [0..1]."""
    im = Image.open(path).convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def save_512_texture(rgb_float: np.ndarray, out_path: str, alpha_float: np.ndarray | None = None,
                     size: tuple[int, int] = (512, 512), sharpen: float = 0.85):
    """Downsample 2x supersampled CG output to crisp 512x512 PNG with gentle detail polish."""
    rgb8 = np.clip(np.round(rgb_float * 255.0), 0, 255).astype(np.uint8)
    if alpha_float is not None:
        a8 = np.clip(np.round(alpha_float * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(np.dstack([rgb8, a8]), mode="RGBA")
    else:
        im = Image.fromarray(rgb8, mode="RGB")

    if im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)

    if sharpen > 0:
        if im.mode == "RGBA":
            r, g, b, a = im.split()
            rgb_im = Image.merge("RGB", (r, g, b)).filter(
                ImageFilter.UnsharpMask(radius=1.1, percent=int(65 * sharpen), threshold=2)
            )
            r2, g2, b2 = rgb_im.split()
            im = Image.merge("RGBA", (r2, g2, b2, a))
        else:
            im = im.filter(ImageFilter.UnsharpMask(radius=1.1, percent=int(65 * sharpen), threshold=2))

    im.save(out_path, "PNG", optimize=True)


def make_contact_sheet(image_paths: list[tuple[str, str]], out_path: str,
                       cols: int = 4, thumb: int = 256, title: str = ""):
    """Build a crisp MBSE studio inspection contact sheet for ./visual-preview/."""
    from PIL import ImageDraw
    rows = (len(image_paths) + cols - 1) // cols
    pad = 16
    header_h = 54 if title else 12
    label_h = 26
    sheet_w = pad + cols * (thumb + pad)
    sheet_h = header_h + pad + rows * (thumb + label_h + pad)
    canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 15, 22))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.rectangle([0, 0, sheet_w, header_h - 4], fill=(24, 22, 34))
        draw.line([0, header_h - 4, sheet_w, header_h - 4], fill=(184, 142, 62), width=2)
        draw.text((18, 16), title, fill=(238, 212, 148))
    for idx, (label, path) in enumerate(image_paths):
        r, c = divmod(idx, cols)
        x = pad + c * (thumb + pad)
        y = header_h + pad + r * (thumb + label_h + pad)
        im = Image.open(path).convert("RGBA")
        # Checkerboard backdrop for alpha textures
        bg = Image.new("RGBA", (thumb, thumb), (22, 24, 34, 255))
        im_resized = im.resize((thumb, thumb), Image.Resampling.LANCZOS)
        bg.alpha_composite(im_resized)
        canvas.paste(bg.convert("RGB"), (x, y))
        draw.rectangle([x - 1, y - 1, x + thumb, y + thumb], outline=(82, 74, 96), width=1)
        draw.text((x + 4, y + thumb + 5), label, fill=(210, 206, 220))
    canvas.save(out_path, "PNG", optimize=True)
