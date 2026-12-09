"""
Forsaken Kingdom - Exact-Parity Perspective-Correct 3D Preview Renderer.
Renders 1366x768 first-person vistas directly from data/level_01.json and
assets/textures/*.png with exact camera projection, Doom2-style panoramic
storm skybox, perspective-correct UV & baked-light interpolation, alpha cutout,
and exponential chasm fog, writing dev preview screenshots to ./visual-preview/.
"""
from __future__ import annotations
import json, math, os, time
from multiprocessing import Pool
from scipy import ndimage as ndi
import numpy as np
from PIL import Image, ImageDraw
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from engine import lighting as LT

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "level_01.json")
TEX_DIR = os.path.join(ROOT, "assets", "textures")
PREV_DIR = os.path.join(ROOT, "visual-preview")
SPR_DIR = os.path.join(ROOT, "assets", "sprites")


def load_textures(batches: dict, sky_name: str):
    tex = {}
    for name in batches.keys():
        im = Image.open(os.path.join(TEX_DIR, f"{name}.png")).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        tex[name] = arr
    sky = np.asarray(Image.open(os.path.join(TEX_DIR, f"{sky_name}.png")).convert("RGB"), dtype=np.float32) / 255.0
    return tex, sky


def load_sprites():
    with open(os.path.join(SPR_DIR, "props", "props.json"), "r", encoding="utf-8") as f:
        pm = json.load(f)
    arrs = {n: np.asarray(Image.open(os.path.join(SPR_DIR, "props", m["file"])).convert("RGBA"), np.float32) / 255.0 for n, m in pm.items()}
    with open(os.path.join(SPR_DIR, "weapons", "weapons.json"), "r", encoding="utf-8") as f:
        wm = json.load(f)
    wimgs = {n: Image.open(os.path.join(SPR_DIR, "weapons", m["file"])).convert("RGBA") for n, m in wm.items()}
    return pm, arrs, wm, wimgs


def clip_tri_near(v0, v1, v2, z_near=0.18):
    """Clip a single view-space triangle (z_cam < -z_near is in front) against near plane."""
    # Each vertex is array of 8 floats: [x, y, z_fwd, u, v, r, g, b], where z_fwd > 0 is in front!
    vs = [v0, v1, v2]
    inside = [v for v in vs if v[2] >= z_near]
    if len(inside) == 3:
        return [(v0, v1, v2)]
    if len(inside) == 0:
        return []

    def interp(a, b):
        t = (z_near - a[2]) / (b[2] - a[2] + 1e-9)
        return a + t * (b - a)

    out = []
    for i in range(3):
        a = vs[i]
        b = vs[(i + 1) % 3]
        a_in = a[2] >= z_near
        b_in = b[2] >= z_near
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            out.append(interp(a, b))
        elif not a_in and b_in:
            out.append(interp(a, b))
            out.append(b)
    if len(out) == 3:
        return [(out[0], out[1], out[2])]
    if len(out) == 4:
        return [(out[0], out[1], out[2]), (out[0], out[2], out[3])]
    return []


def render_vista(level: dict, textures: dict, sky: np.ndarray,
                 eye: tuple[float, float, float], yaw: float, pitch: float,
                 out_path: str, title: str, W: int = 1366, H: int = 768, props=None, sprites=None, weapon=None, light=None):
    """light = dict(t=game time, flash=lightning 0..1, dyn=[flash defs]) -> engine/lighting.py channels, as the GL shader."""
    t0 = time.time()
    light = light or {}
    clock = LT.LightClock(); clock.override_flash = float(light.get("flash", 0.0))
    tnow = float(light.get("t", 1.0)); wts = clock.weights(tnow); flash_v = clock.override_flash
    dyn = LT.DynamicLights()
    for d in light.get("dyn", []):
        d = dict(d); age = d.pop("age", 0.08)
        dyn.flash(**d)
        dyn.items[-1]["age"] = age
    lit = _G.get("lit")
    fov_y = math.radians(74.0)
    fy = (H * 0.5) / math.tan(fov_y * 0.5)
    fx = fy
    cx, cy = W * 0.5, H * 0.5

    # Build camera basis (OpenGL convention: yaw=0 -> forward (0, 0, -1), right (+1, 0, 0), up (0, +1, 0))
    cyw, syw = math.cos(yaw), math.sin(yaw)
    cpt, spt = math.cos(pitch), math.sin(pitch)
    # Forward vector in world space
    fwd = np.array([syw * cpt, spt, -cyw * cpt], dtype=np.float32)
    right = np.array([cyw, 0.0, syw], dtype=np.float32)
    up = np.cross(right, fwd).astype(np.float32)
    up /= np.linalg.norm(up)
    eye_v = np.array(eye, dtype=np.float32)

    # 1. Render seamless Doom2-style panoramic storm skybox directly for every pixel!
    px_x = (np.arange(W, dtype=np.float32) + 0.5 - cx) / fx
    px_y = (cy - (np.arange(H, dtype=np.float32) + 0.5)) / fy
    # World ray direction for every screen pixel
    rx = fwd[0] + right[0] * px_x[None, :] + up[0] * px_y[:, None]
    ry = fwd[1] + right[1] * px_x[None, :] + up[1] * px_y[:, None]
    rz = fwd[2] + right[2] * px_x[None, :] + up[2] * px_y[:, None]
    rlen = np.sqrt(rx * rx + ry * ry + rz * rz) + 1e-8
    dx, dy, dz = rx / rlen, ry / rlen, rz / rlen

    # Spherical/cylindrical sky mapping: horizon around v=0.72, zenith v=0, abyss nadir fades dark!
    az = (np.arctan2(dx, -dz) / math.tau) % 1.0
    elev = np.arcsin(np.clip(dy, -1.0, 1.0))  # -pi/2 .. +pi/2
    sh, sw = sky.shape[:2]
    su = (az * sw).astype(np.int32) % sw
    # Map elevation [+pi/2 .. -0.15] onto sky image [0 .. sh-1], below horizon fade into chasm storm mist!
    sv_f = np.clip((0.55 - elev / (math.pi * 0.5) * 0.65), 0.0, 0.999)
    sv = (sv_f * (sh - 1)).astype(np.int32)
    fb = sky[sv, su].copy()
    # Dramatic abyssal blue-black chasm haze below horizon (elev < 0)
    abyss_t = np.clip((-elev) / 0.55, 0.0, 1.0)
    fog_col = np.array([0.085, 0.105, 0.155], dtype=np.float32)
    chasm_void = np.array([0.035, 0.045, 0.072], dtype=np.float32)
    fb = fb * (1.0 - abyss_t[..., None]) + chasm_void[None, None, :] * abyss_t[..., None]

    if flash_v > 0.02:                      # lightning: additive sky flash + whitened mist (as renderer.py)
        fb = np.clip(fb + np.array([0.80, 0.88, 1.0], np.float32)[None, None, :] * fb * flash_v * 0.85 + 0.05 * flash_v, 0, 1)
        fog_col = fog_col * (1 + 1.5 * flash_v)
    zbuf = np.full((H, W), 1e9, dtype=np.float32)
    fog_density = 0.0112

    # 2. Rasterize opaque batches first, then alpha-cutout batches (portcullis)
    batch_items = sorted(level["batches"].items(), key=lambda kv: 1 if kv[1].get("alpha") else 0)
    z_near = 0.18

    for tex_name, b in batch_items:
        tex_arr = textures[tex_name]
        th, tw = tex_arr.shape[:2]
        is_alpha = bool(b.get("alpha", False))

        verts = np.asarray(b["vertices"], dtype=np.float32).reshape(-1, 3)
        uvs = np.asarray(b["uvs"], dtype=np.float32).reshape(-1, 2)
        cols = np.asarray(b["colors"], dtype=np.float32).reshape(-1, 3)
        if lit is not None and (tex_name + "|lc") in lit:
            lcb = lit[tex_name + "|lc"]
            L = LT.mix_vertices(LT.unpack_u8(lcb), wts)
            if dyn.items:
                L = L + dyn.total_at(verts, lit[tex_name + "|nrm"].astype(np.float32) / 127.0)
            cols = LT.tonemap(L)
            cols = np.maximum(cols, lcb[:, 0, 3:4].astype(np.float32) / 255.0 * 0.88)

        # Transform all vertices in this batch to camera space (x_cam, y_cam, z_fwd)
        rel = verts - eye_v[None, :]
        xc = rel @ right
        yc = rel @ up
        zc = rel @ fwd

        # Reshape into triangles (T, 3, ...)
        ntri = verts.shape[0] // 3
        cam_v = np.stack([xc, yc, zc, uvs[:, 0], uvs[:, 1], cols[:, 0], cols[:, 1], cols[:, 2]], axis=-1).reshape(ntri, 3, 8)

        # Quick reject triangles wholly behind near plane
        max_z = np.max(cam_v[:, :, 2], axis=1)
        vis_idx = np.where(max_z > z_near)[0]

        for ti in vis_idx:
            tri = cam_v[ti]
            # Clip against near plane
            clipped = clip_tri_near(tri[0], tri[1], tri[2], z_near)
            for va, vb, vc in clipped:
                # Project to screen
                za, zb, zc_ = va[2], vb[2], vc[2]
                sxa, sya = cx + (va[0] / za) * fx, cy - (va[1] / za) * fy
                sxb, syb = cx + (vb[0] / zb) * fx, cy - (vb[1] / zb) * fy
                sxc, syc = cx + (vc[0] / zc_) * fx, cy - (vc[1] / zc_) * fy

                # Signed 2D area (backface cull for opaque meshes; alpha cutout double-sided)
                area = (sxb - sxa) * (syc - sya) - (sxc - sxa) * (syb - sya)
                if not is_alpha:
                    # In screen space (Y down), CCW in 3D projects to negative signed area!
                    if area >= -0.25:
                        continue
                else:
                    if abs(area) < 0.25:
                        continue

                x0 = max(0, int(math.floor(min(sxa, sxb, sxc))))
                x1 = min(W - 1, int(math.ceil(max(sxa, sxb, sxc))))
                y0 = max(0, int(math.floor(min(sya, syb, syc))))
                y1 = min(H - 1, int(math.ceil(max(sya, syb, syc))))
                if x0 > x1 or y0 > y1:
                    continue

                # Vectorized barycentric rasterization over triangle bounding box
                xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
                ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5

                w0 = (sxb - xs) * (syc - ys) - (sxc - xs) * (syb - ys)
                w1 = (sxc - xs) * (sya - ys) - (sxa - xs) * (syc - ys)
                w2 = (sxa - xs) * (syb - ys) - (sxb - xs) * (sya - ys)

                if area < 0:
                    mask = (w0 <= 0.0) & (w1 <= 0.0) & (w2 <= 0.0)
                else:
                    mask = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
                if not np.any(mask):
                    continue

                inv_a = 1.0 / area
                l0 = w0[mask] * inv_a
                l1 = w1[mask] * inv_a
                l2 = w2[mask] * inv_a

                # Perspective-correct interpolation via 1/z!
                iza, izb, izc = 1.0 / za, 1.0 / zb, 1.0 / zc_
                inv_z = l0 * iza + l1 * izb + l2 * izc
                z_pix = 1.0 / (inv_z + 1e-9)

                z_sub = zbuf[y0:y1 + 1, x0:x1 + 1]
                z_pass = z_pix < z_sub[mask]
                if not np.any(z_pass):
                    continue

                # Refine to pixels passing Z-test
                my, mx = np.where(mask)
                my = my[z_pass]
                mx = mx[z_pass]
                l0 = l0[z_pass] * iza
                l1 = l1[z_pass] * izb
                l2 = l2[z_pass] * izc
                z_pix = z_pix[z_pass]

                u = (l0 * va[3] + l1 * vb[3] + l2 * vc[3]) * z_pix
                v = (l0 * va[4] + l1 * vb[4] + l2 * vc[4]) * z_pix
                cr = (l0 * va[5] + l1 * vb[5] + l2 * vc[5]) * z_pix
                cg = (l0 * va[6] + l1 * vb[6] + l2 * vc[6]) * z_pix
                cb = (l0 * va[7] + l1 * vb[7] + l2 * vc[7]) * z_pix

                # Bilinear texture lookup (zero blocky pixelation!)
                uf = (u % 1.0) * (tw - 1)
                vf = (v % 1.0) * (th - 1)
                u0 = np.floor(uf).astype(np.int32) % tw
                v0 = np.floor(vf).astype(np.int32) % th
                u1 = (u0 + 1) % tw
                v1 = (v0 + 1) % th
                fu = (uf - np.floor(uf))[..., None]
                fv = (vf - np.floor(vf))[..., None]

                sample = (
                    (tex_arr[v0, u0] * (1.0 - fu) + tex_arr[v0, u1] * fu) * (1.0 - fv)
                    + (tex_arr[v1, u0] * (1.0 - fu) + tex_arr[v1, u1] * fu) * fv
                )
                if is_alpha:
                    keep = sample[:, 3] > 0.45
                    if not np.any(keep):
                        continue
                    my, mx, z_pix = my[keep], mx[keep], z_pix[keep]
                    cr, cg, cb = cr[keep], cg[keep], cb[keep]
                    sample = sample[keep]

                # Multiply texture by baked sector lighting + Build-Engine distance depth-cueing & chasm storm fog
                is_em = tex_name in LT.EMISSIVE_TEX
                if not is_em:
                    dt_s = np.clip((z_pix - 10.0) / 56.0, 0.0, 1.0)
                    d_shade = 1.0 - 0.38 * (dt_s * dt_s * (3.0 - 2.0 * dt_s))
                    cr, cg, cb = cr * d_shade, cg * d_shade, cb * d_shade
                lit = sample[:, :3] * np.stack([cr, cg, cb], axis=-1)
                fog_f = np.exp(-((fog_density * z_pix) ** 2))
                final_c = lit * fog_f[:, None] + fog_col[None, :] * (1.0 - fog_f[:, None])

                gy = y0 + my
                gx = x0 + mx
                zbuf[gy, gx] = z_pix
                fb[gy, gx] = final_c

    # 3. Prop sprites: Doom-style screen-aligned billboards (same placement / tint / fog as the GL renderer)
    if props and sprites:
        pmeta, parrs = sprites[0], sprites[1]
        items = []
        for pr in props:
            if pr["type"] not in pmeta:
                continue
            zc0 = float((np.array([pr["x"], pr["y"], pr["z"]], np.float32) - eye_v) @ fwd)
            if 0.6 < zc0 < 110.0:
                items.append((zc0, pr))
        items.sort(key=lambda t: -t[0])

        def proj(px, py, pz):
            r = np.array([px, py, pz], np.float32) - eye_v
            z = float(r @ fwd)
            return cx + float(r @ right) / z * fx, cy - float(r @ up) / z * fy

        for zc0, pr in items:
            m = pmeta[pr["type"]]; ppm = m["ppm"]
            w_m, h_m = m["frame_w"] / ppm, m["frame_h"] / ppm
            top = pr["y"] + m["ref_px"] / ppm; bot = top - h_m
            xt, yt = proj(pr["x"], top, pr["z"]); xb, yb = proj(pr["x"], bot, pr["z"])
            half = w_m * 0.5 * fx / zc0
            x0 = int(max(0, math.floor(xb - half))); x1 = int(min(W - 1, math.ceil(xb + half)))
            y0 = int(max(0, math.floor(min(yt, yb)))); y1 = int(min(H - 1, math.ceil(max(yt, yb))))
            if x0 >= x1 or y0 >= y1 or abs(yb - yt) < 2:
                continue
            xs_ = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
            ys_ = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5
            u = (xs_ - (xb - half)) / (2 * half); v = (ys_ - yt) / (yb - yt + 1e-6)
            shp = (y1 - y0 + 1, x1 - x0 + 1)
            ok = (np.broadcast_to(u, shp) >= 0) & (np.broadcast_to(u, shp) < 1) & (np.broadcast_to(v, shp) >= 0) & (np.broadcast_to(v, shp) < 1) & (zc0 < zbuf[y0:y1 + 1, x0:x1 + 1])
            if not ok.any():
                continue
            U = np.broadcast_to(u, shp)[ok]; V = np.broadcast_to(v, shp)[ok]
            n = m["frames"]; fr = int(pr.get("phase", 0.0) * n) % n
            sxp = fr * m["frame_w"] + U * (m["frame_w"] - 1); syp = V * (m["frame_h"] - 1)
            arr = parrs[pr["type"]]
            smp = np.stack([ndi.map_coordinates(arr[..., c], [syp, sxp], order=1, mode="nearest") for c in range(4)], -1)
            a = smp[:, 3]
            tint = np.array(pr.get("tint", [1, 1, 1]), np.float32)
            if "_ch" not in pr:
                pr["_ch"] = _G["field"].channels_at(np.array([pr["x"], pr["y"] + 0.5 * h_m, pr["z"]], np.float32))
            lcol = LT.mix_vertices(pr["_ch"][:, None, :], wts)[0]
            if dyn.items:
                lcol = lcol + dyn.total_at(np.array([[pr["x"], pr["y"] + 0.5 * h_m, pr["z"]]], np.float32))[0]
            lcol = np.maximum(LT.tonemap(lcol), 0.82 if any(k in pr["type"] for k in ("torch", "brazier", "censer", "chandelier", "cage", "arcane")) else 0.16)
            col = smp[:, :3] * tint[None, :] * lcol[None, :]
            ff = math.exp(-((fog_density * zc0) ** 2))
            col = col * ff + fog_col[None, :] * (1 - ff)
            gy, gx = np.nonzero(ok)
            gy = gy + y0; gx = gx + x0
            fb[gy, gx] = fb[gy, gx] * (1 - a[:, None]) + col * a[:, None]

    # Tone-polish + save 1366x768 crisp PNG with subtle MBSE studio caption bar at bottom-left
    img_u8 = np.clip(np.round(fb * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(img_u8, mode="RGB")
    if weapon and sprites:                      # first-person weapon sprite exactly as composited by the HUD
        wn, wi = weapon; wmeta = sprites[2][wn]; fw, fh = wmeta["frame_w"], wmeta["frame_h"]
        rr, cc = divmod(wi, wmeta["cols"])
        frm = sprites[3][wn].crop((cc * fw, rr * fh, (cc + 1) * fw, (rr + 1) * fh)).resize((int(H * fw / fh), H), Image.LANCZOS)
        wl = _G["field"].sample(eye_v + np.array([0, -0.75, 0], np.float32), tnow); lum = float(np.clip(wl.mean(), 0, 1.2))
        shade = float(np.clip(0.42 + 0.78 * lum, 0.42, 1.0)); colb = np.clip(wl / max(lum, 1e-3) * 0.5 + 0.5, 0.75, 1.15)
        fa = np.asarray(frm, np.float32) / 255.0; fa[..., :3] *= np.clip(shade * colb, 0, 1)[None, None, :]
        fl = float(light.get("weapon_flash", 0.0))
        if fl > 0:
            fa[..., :3] = np.clip(fa[..., :3] + fa[..., 3:4] * np.asarray(light.get("flash_col", (1, 1, 1)), np.float32) * fl * 0.30, 0, 1)
        frm = Image.fromarray(np.clip(fa * 255 + 0.5, 0, 255).astype(np.uint8), "RGBA")
        im = im.convert("RGBA"); im.alpha_composite(frm, (int(wmeta.get("screen_cx", 0.5) * W - frm.width / 2), 0)); im = im.convert("RGB")
    # Composite MBSE pre-rendered Gothic crosshair & sculpted top-left plaque
    ui_dir = os.path.join(ROOT, "assets", "ui")
    im_rgba = im.convert("RGBA")
    xh_p = os.path.join(ui_dir, "ui_crosshair.png")
    if weapon and os.path.exists(xh_p):
        xh = Image.open(xh_p).convert("RGBA")
        im_rgba.alpha_composite(xh, ((W - xh.width) // 2, (H - xh.height) // 2))
    pl_p = os.path.join(ui_dir, "ui_zone_plaque.png")
    if os.path.exists(pl_p):
        pl = Image.open(pl_p).convert("RGBA").resize((660, 56), Image.Resampling.LANCZOS)
        im_rgba.alpha_composite(pl, (12, 10))
        draw = ImageDraw.Draw(im_rgba, "RGBA")
        draw.text((36, 30), f"FORSAKEN KINGDOM (v0.00.00.00.4) | {title}", fill=(246, 218, 146, 255))
    else:
        draw = ImageDraw.Draw(im_rgba, "RGBA")
        draw.rectangle([18, 16, 620, 56], fill=(12, 14, 22, 185), outline=(188, 144, 62, 220), width=2)
        draw.text((32, 28), f"FORSAKEN KINGDOM (v0.00.00.00.4) | {title}", fill=(244, 214, 142, 255))
    im = im_rgba.convert("RGB")
    im.save(out_path, "PNG", optimize=True)
    print(f"Rendered {os.path.basename(out_path)} ({W}x{H}) in {time.time() - t0:.2f}s")


_G = {}


def _init():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        lv = json.load(f)
    tx, sky = load_textures(lv["batches"], lv["meta"]["skybox"])
    lit = None
    lm = lv["meta"].get("lighting")
    if lm and os.path.exists(os.path.join(ROOT, "data", lm["file"])):
        z = np.load(os.path.join(ROOT, "data", lm["file"])); lit = {k: z[k] for k in z.files}
    _G.update(level=lv, tex=tx, sky=sky, spr=load_sprites(), lit=lit,
              field=LT.LightField(lv["lights"], lv["colliders"]))


def _job(a):
    fname, title, eye, yaw, pitch, weapon = a[:6]
    light = a[6] if len(a) > 6 else None
    render_vista(_G["level"], _G["tex"], _G["sky"], eye, yaw, pitch, os.path.join(PREV_DIR, fname), title,
                 props=_G["level"].get("props"), sprites=_G["spr"], weapon=weapon, light=light)
    return fname


def _fwd(yaw, pitch):
    return np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)], np.float32)


BLUE, AMBER, GREEN = (0.35, 0.65, 1.0), (1.0, 0.62, 0.2), (0.3, 1.0, 0.45)


def _shot(eye, yaw, pitch, col, impact_dist=None, age=0.07, radius=13.0, impact_age=None):
    """Dynamic-light definition of one weapon shot: muzzle flash in front of the eye (+ optional impact flash)."""
    e = np.array(eye, np.float32); f = _fwd(yaw, pitch)
    d = [dict(pos=e + f * 1.3, color=col, radius=radius, intensity=2.5, duration=0.30, age=age)]
    if impact_dist:
        d.append(dict(pos=e + f * impact_dist - f * 0.7, color=col, radius=10.0, intensity=2.8, duration=0.55, age=impact_age if impact_age is not None else 0.12))
    return d


def main():
    V = []
    eye, yaw, pit = (0.0, 2.0, 12.2), 0.0, 0.08
    V.append(("05_vista_citadel_courtyard.png", "Citadel Inner Yard: braziers, flickering flame light | Staff strike (dynamic flash)",
              eye, yaw, pit, ("staff", 6), dict(t=2.6, flash=0.0, dyn=_shot(eye, yaw, pit, BLUE, 16.0, 0.06, 15.0), weapon_flash=0.9, flash_col=BLUE)))
    eye, yaw, pit = (0.0, 3.6, -32.0), 0.0, 0.11
    V.append(("06_vista_crimson_cathedral.png", "Temple I: Grand Cathedral of the Crimson Star | chandeliers & braziers | Wand",
              eye, yaw, pit, ("wand", 0), dict(t=2.3, flash=0.0)))
    eye, yaw, pit = (34.5, 2.2, 0.0), math.pi / 2.0, 0.06
    V.append(("07_vista_molten_temple.png", "Temple III: Temple of the Molten Maw | pulsing lava glow | Crossbow",
              eye, yaw, pit, ("crossbow", 0), dict(t=4.1, flash=0.0)))
    eye, yaw, pit = (-34.8, 2.4, 3.5), -math.pi * 0.56, 0.06
    V.append(("08_vista_azure_sanctum.png", "Temple II: Sanctum of the Azure Tide | ether pulse light | Staff",
              eye, yaw, pit, ("staff", 0), dict(t=3.4, flash=0.0)))
    eye, yaw, pit = (-39.0, 10.2, -31.5), 1.05, -0.09
    V.append(("09_vista_chasm_viaducts_towers.png", "Bastion Parapet -> Sky-Bridge & Bottomless Chasm | LIGHTNING STRIKE | Wand fire",
              eye, yaw, pit, ("wand", 5), dict(t=5.0, flash=0.95, dyn=_shot(eye, yaw, pit, AMBER, 28.0, 0.05), weapon_flash=0.8, flash_col=AMBER)))
    eye, yaw, pit = (12.2, -3.1, 46.0), math.pi / 2.0, 0.06
    V.append(("10_vista_dungeon_and_crypt.png", "Temple V: Crypt-Temple of the Twin Knights | skull cages & braziers | Crossbow release",
              eye, yaw, pit, ("crossbow", 4), dict(t=6.3, flash=0.0, dyn=_shot(eye, yaw, pit, GREEN, 14.0, 0.05, 12.0), weapon_flash=0.9, flash_col=GREEN)))
    eye, yaw, pit = (-22.0, 2.0, 36.2), math.pi, 0.05
    V.append(("11_vista_cloister_yard.png", "Temple IV: Cloister of the Overgrown Vault | Staff",
              eye, yaw, pit, ("staff", 1), dict(t=1.7, flash=0.0)))
    eye, yaw, pit = (0.0, -3.1, 29.8), math.pi, 0.03
    V.append(("12_vista_dungeon_corridor.png", "Vaulted Dungeon Corridors | torch flicker, dark shade levels | Wand",
              eye, yaw, pit, ("wand", 1), dict(t=0.9, flash=0.0)))
    V.append(("13_vista_obsidian_tower_and_viaduct.png", "Obsidian Obelisk Belfry: round buttress turrets & viaduct arches",
              (24.0, 9.0, 14.0), 3 * math.pi / 4, 0.05, None, dict(t=3.0, flash=0.0)))
    eye, yaw, pit = (43.0, 2.0, -21.5), -math.pi / 2, 0.16
    V.append(("18_vista_thunder_spire_belvedere.png", "NEW | Thunder Spire Belvedere: lightning rod surges on every strike | Crossbow",
              eye, yaw, pit, ("crossbow", 0), dict(t=7.2, flash=0.85)))
    eye, yaw, pit = (-42.0, 2.0, -21.5), math.pi / 2, 0.10
    V.append(("19_vista_reliquary_pavilion.png", "NEW | Reliquary Pavilion of the Drowned Saint: candle light, stained glass | Wand",
              eye, yaw, pit, ("wand", 0), dict(t=2.0, flash=0.0)))
    eye, yaw, pit = (24.5, 2.0, -21.5), math.pi / 2, 0.02
    V.append(("20_vista_belvedere_chasm_view.png", "Thunder Spire: arcane pedestals, parapets over the abyss | Staff strike",
              eye, yaw, pit, ("staff", 6), dict(t=9.4, flash=0.0, dyn=_shot(eye, yaw, pit, BLUE, 12.0, 0.08, 14.0), weapon_flash=0.8, flash_col=BLUE)))
    eye, yaw, pit = (0.0, -3.1, 50.8), math.pi, 0.05
    V.append(("21_vista_abyssal_catacomb_balcony.png", "NEW | Abyssal Catacomb Balcony: winged guardians, skull cages & storm chasm | Crossbow",
              eye, yaw, pit, ("crossbow", 0), dict(t=5.1, flash=0.55)))
    vistas = V
    with Pool(2, initializer=_init) as pool:
        for name in pool.imap_unordered(_job, vistas):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
