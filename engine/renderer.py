"""
Forsaken Kingdom - Hardware-Accelerated PyOpenGL VBO World Renderer & Storm Skybox.
Features:
  - Batched VBO static geometry grouped by 512x512 texture (36 draw calls total -> locked high FPS)
  - Mipmapped trilinear filtering + anisotropic filtering (zero pixel mosaic or aliasing)
  - Doom2-style panoramic 360-degree Storm Skybox dome (`sky_storm_panorama.png`)
  - Dynamic chasm storm fog that deepens when peering or plunging into the abyss
  - Alpha cutout for spiked gothic portcullises & subtle animated liquid drift (lava/water)
"""
from __future__ import annotations
import ctypes, json, math, os
import numpy as np
from PIL import Image
from OpenGL.GL import *
from OpenGL.GLU import gluPerspective


class WorldRenderer:
    def __init__(self, level_data: dict, textures_dir: str, width: int = 1366, height: int = 768, sprite_dir: str | None = None):
        self.sprite_dir = sprite_dir
        self.prop_tex: dict[str, int] = {}
        self.prop_meta: dict[str, dict] = {}
        self.props: list[dict] = []
        self.level = level_data
        self.textures_dir = textures_dir
        self.width = width
        self.height = height
        self.tex_ids: dict[str, int] = {}
        self.opaque_batches: list[dict] = []
        self.alpha_batches: list[dict] = []
        self.sky_tex_id: int = 0
        self.sky_vbo: int = 0
        self.sky_vert_count: int = 0
        self.hud_tex_id: int = 0
        self.elapsed: float = 0.0

    def init_gl(self):
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)
        glFrontFace(GL_CCW)
        glEnable(GL_TEXTURE_2D)
        glShadeModel(GL_SMOOTH)
        glHint(GL_PERSPECTIVE_CORRECTION_HINT, GL_NICEST)

        # Atmospheric stormy chasm mist fog
        glEnable(GL_FOG)
        glFogi(GL_FOG_MODE, GL_EXP2)
        glFogfv(GL_FOG_COLOR, (GLfloat * 4)(0.09, 0.11, 0.16, 1.0))
        glFogf(GL_FOG_DENSITY, 0.0115)

        self.resize(self.width, self.height)
        self._load_all_textures()
        self._upload_world_vbos()
        self._build_skybox_vbo()
        self._init_props()
        self.hud_tex_id = glGenTextures(1)

    def resize(self, width: int, height: int):
        self.width = max(1, width)
        self.height = max(1, height)
        glViewport(0, 0, self.width, self.height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(74.0, self.width / float(self.height), 0.12, 260.0)
        glMatrixMode(GL_MODELVIEW)

    def _upload_texture(self, path: str, clamp_v: bool = False) -> int:
        im = Image.open(path).convert("RGBA")
        w, h = im.size
        raw = im.tobytes("raw", "RGBA", 0, 1)
        tid = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE if clamp_v else GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        try:
            glGenerateMipmap(GL_TEXTURE_2D)
        except Exception:
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        # Optional hardware anisotropic filtering for crisp oblique stone/floors
        try:
            GL_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE
            GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF
            max_aniso = glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT)
            glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, min(8.0, float(max_aniso)))
        except Exception:
            pass
        return tid

    def _load_all_textures(self):
        sky_name = self.level["meta"].get("skybox", "sky_storm_panorama")
        sky_path = os.path.join(self.textures_dir, f"{sky_name}.png")
        if os.path.exists(sky_path):
            self.sky_tex_id = self._upload_texture(sky_path, clamp_v=True)

        for tex_name in self.level["batches"].keys():
            tpath = os.path.join(self.textures_dir, f"{tex_name}.png")
            if os.path.exists(tpath):
                self.tex_ids[tex_name] = self._upload_texture(tpath, clamp_v=False)

    def _upload_world_vbos(self):
        for tex_name, b in self.level["batches"].items():
            verts = np.asarray(b["vertices"], dtype=np.float32).reshape(-1, 3)
            uvs = np.asarray(b["uvs"], dtype=np.float32).reshape(-1, 2)
            cols = np.asarray(b["colors"], dtype=np.float32).reshape(-1, 3)
            count = verts.shape[0]
            # Interleaved VBO: [x, y, z, u, v, r, g, b] (8 floats = 32 bytes stride)
            interleaved = np.hstack([verts, uvs, cols]).astype(np.float32)
            vbo = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, vbo)
            glBufferData(GL_ARRAY_BUFFER, interleaved.nbytes, interleaved, GL_STATIC_DRAW)
            entry = {
                "name": tex_name,
                "tex_id": self.tex_ids.get(tex_name, 0),
                "vbo": vbo,
                "count": count,
                "alpha": bool(b.get("alpha", False)),
                "scroll": (0.018, 0.012) if tex_name == "flat_cobalt_water" else
                          ((0.008, -0.006) if tex_name == "flat_lava_magma" else None),
            }
            if entry["alpha"]:
                self.alpha_batches.append(entry)
            else:
                self.opaque_batches.append(entry)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def _build_skybox_vbo(self):
        """Build a seamless Doom2-style cylindrical storm sky dome + dark chasm nadir cap."""
        segs = 48
        rad = 150.0
        y_top = 115.0
        y_bot = -95.0
        data = []
        for i in range(segs):
            u0 = i / float(segs)
            u1 = (i + 1) / float(segs)
            a0 = u0 * math.tau
            a1 = u1 * math.tau
            x0, z0 = rad * math.sin(a0), -rad * math.cos(a0)
            x1, z1 = rad * math.sin(a1), -rad * math.cos(a1)
            # Inward-facing quad around player (CCW seen from inside)
            p00 = (x0, y_bot, z0, u0, 1.0, 0.62, 0.66, 0.74)
            p10 = (x1, y_bot, z1, u1, 1.0, 0.62, 0.66, 0.74)
            p11 = (x1, y_top, z1, u1, 0.0, 0.96, 0.97, 1.00)
            p01 = (x0, y_top, z0, u0, 0.0, 0.96, 0.97, 1.00)
            data.extend([p00, p01, p11, p00, p11, p10])
            # Zenith cap triangles so looking straight up shows overcast storm clouds seamlessly
            zc = (0.0, y_top + 18.0, 0.0, (u0 + u1) * 0.5, 0.02, 0.34, 0.37, 0.44)
            data.extend([p01, zc, p11])
            # Abyssal chasm nadir cap below (deep brooding blue-black storm void)
            nc = (0.0, y_bot - 18.0, 0.0, (u0 + u1) * 0.5, 0.98, 0.04, 0.05, 0.08)
            data.extend([p00, p10, nc])

        arr = np.asarray(data, dtype=np.float32)
        self.sky_vert_count = arr.shape[0]
        self.sky_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.sky_vbo)
        glBufferData(GL_ARRAY_BUFFER, arr.nbytes, arr, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def _draw_vbo(self, vbo: int, count: int):
        stride = 32
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glVertexPointer(3, GL_FLOAT, stride, ctypes.c_void_p(0))
        glTexCoordPointer(2, GL_FLOAT, stride, ctypes.c_void_p(12))
        glColorPointer(3, GL_FLOAT, stride, ctypes.c_void_p(20))
        glDrawArrays(GL_TRIANGLES, 0, count)

    def render_world(self, player, dt: float):
        self.elapsed += dt
        eye_x = player.x
        eye_y = player.y + player.eye_offset + math.sin(player.bob_phase) * player.bob_amp
        eye_z = player.z

        # Deepen storm chasm fog smoothly if player descends into the abyss
        fog_density = 0.0112 + player.chasm_fade * 0.036
        fog_r = 0.09 + (0.20 if player.dead else 0.0) * player.chasm_fade
        fog_g = 0.11 * (1.0 - 0.65 * (1.0 if player.dead else 0.0) * player.chasm_fade)
        fog_b = 0.16 * (1.0 - 0.65 * (1.0 if player.dead else 0.0) * player.chasm_fade)
        glClearColor(fog_r, fog_g, fog_b, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glFogfv(GL_FOG_COLOR, (GLfloat * 4)(fog_r, fog_g, fog_b, 1.0))
        glFogf(GL_FOG_DENSITY, fog_density)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        # Camera rotation: pitch around X, then yaw around Y (yaw=0 looks along -Z)
        glRotatef(-math.degrees(player.pitch), 1.0, 0.0, 0.0)
        glRotatef(math.degrees(player.yaw), 0.0, 1.0, 0.0)

        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_TEXTURE_COORD_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)

        # 1. Doom2-style panoramic storm skybox (centered on camera, depth write disabled)
        if self.sky_tex_id and self.sky_vbo:
            glDisable(GL_FOG)
            glDisable(GL_CULL_FACE)
            glDepthMask(GL_FALSE)
            glBindTexture(GL_TEXTURE_2D, self.sky_tex_id)
            glMatrixMode(GL_TEXTURE)
            glPushMatrix()
            glLoadIdentity()
            glTranslatef((self.elapsed * 0.0025) % 1.0, 0.0, 0.0)
            glMatrixMode(GL_MODELVIEW)
            self._draw_vbo(self.sky_vbo, self.sky_vert_count)
            glMatrixMode(GL_TEXTURE)
            glPopMatrix()
            glMatrixMode(GL_MODELVIEW)
            glDepthMask(GL_TRUE)
            glEnable(GL_CULL_FACE)
            glEnable(GL_FOG)

        # 2. World translation
        glTranslatef(-eye_x, -eye_y, -eye_z)

        # 3. Opaque static geometry batched by texture
        for b in self.opaque_batches:
            glBindTexture(GL_TEXTURE_2D, b["tex_id"])
            if b["scroll"] is not None:
                sx, sy = b["scroll"]
                glMatrixMode(GL_TEXTURE)
                glPushMatrix()
                glLoadIdentity()
                glTranslatef((self.elapsed * sx) % 1.0, (self.elapsed * sy) % 1.0, 0.0)
                glMatrixMode(GL_MODELVIEW)
                self._draw_vbo(b["vbo"], b["count"])
                glMatrixMode(GL_TEXTURE)
                glPopMatrix()
                glMatrixMode(GL_MODELVIEW)
            else:
                self._draw_vbo(b["vbo"], b["count"])

        # 4. Alpha cutout geometry (wrought-iron spiked portcullis gates)
        if self.alpha_batches:
            glDisable(GL_CULL_FACE)
            glEnable(GL_ALPHA_TEST)
            glAlphaFunc(GL_GREATER, 0.45)
            for b in self.alpha_batches:
                glBindTexture(GL_TEXTURE_2D, b["tex_id"])
                self._draw_vbo(b["vbo"], b["count"])
            glDisable(GL_ALPHA_TEST)
            glEnable(GL_CULL_FACE)

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_TEXTURE_COORD_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

        # 4. Static prop sprites (Doom-style screen-aligned billboards, baked from 3D PBR models)
        self._draw_props(player, eye_x, eye_y, eye_z)

    # ------------------------------------------------------------------ prop sprites
    def _upload_sprite(self, path: str) -> int:
        im = Image.open(path).convert("RGBA")
        w, h = im.size
        raw = im.tobytes("raw", "RGBA", 0, 1)
        tid = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        try:
            glGenerateMipmap(GL_TEXTURE_2D)
        except Exception:
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        return tid

    def _init_props(self):
        if not self.sprite_dir:
            return
        jp = os.path.join(self.sprite_dir, "props", "props.json")
        if not os.path.exists(jp):
            return
        with open(jp, "r", encoding="utf-8") as f:
            self.prop_meta = json.load(f)
        used = {p["type"] for p in self.level.get("props", [])}
        for name in used:
            m = self.prop_meta.get(name)
            if m:
                self.prop_tex[name] = self._upload_sprite(os.path.join(self.sprite_dir, "props", m["file"]))
        self.props = [p for p in self.level.get("props", []) if p["type"] in self.prop_tex]

    def _draw_props(self, player, ex: float, ey: float, ez: float):
        if not self.props:
            return
        fx_, fz_ = math.sin(player.yaw), -math.cos(player.yaw)
        rx, rz = math.cos(player.yaw), math.sin(player.yaw)
        vis = []
        for p in self.props:
            dx, dz = p["x"] - ex, p["z"] - ez
            d2 = dx * dx + dz * dz
            if d2 > 95.0 * 95.0:
                continue
            if dx * fx_ + dz * fz_ < -3.0:      # behind the camera (keep a margin for wide sprites)
                continue
            vis.append((d2, p))
        vis.sort(key=lambda t: -t[0])
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_ALPHA_TEST)
        glAlphaFunc(GL_GREATER, 0.015)
        glDisable(GL_CULL_FACE)
        glDepthMask(GL_FALSE)
        last = None
        for d2, p in vis:
            m = self.prop_meta[p["type"]]
            tex = self.prop_tex[p["type"]]
            if tex != last:
                glBindTexture(GL_TEXTURE_2D, tex)
                last = tex
            ppm = m["ppm"]
            w = m["frame_w"] / ppm
            h = m["frame_h"] / ppm
            top = p["y"] + m["ref_px"] / ppm
            bot = top - h
            n = m["frames"]
            fr = int(self.elapsed * m["fps"] + p.get("phase", 0.0) * n) % n if n > 1 else 0
            u0, u1 = fr / n, (fr + 1) / n
            t = p.get("tint", (1.0, 1.0, 1.0))
            glColor3f(t[0], t[1], t[2])
            hx, hz = rx * w * 0.5, rz * w * 0.5
            x, z = p["x"], p["z"]
            glBegin(GL_QUADS)
            glTexCoord2f(u0, 0.0); glVertex3f(x - hx, bot, z - hz)
            glTexCoord2f(u1, 0.0); glVertex3f(x + hx, bot, z + hz)
            glTexCoord2f(u1, 1.0); glVertex3f(x + hx, top, z + hz)
            glTexCoord2f(u0, 1.0); glVertex3f(x - hx, top, z - hz)
            glEnd()
        glDepthMask(GL_TRUE)
        glDisable(GL_ALPHA_TEST)
        glEnable(GL_CULL_FACE)
        glDisable(GL_BLEND)
        glColor3f(1.0, 1.0, 1.0)

    def render_hud_surface(self, pg_surface):
        """Composite an RGBA PyGame HUD surface crisply over the 3D viewport."""
        import pygame
        w, h = pg_surface.get_size()
        raw = pygame.image.tostring(pg_surface, "RGBA", True)
        glBindTexture(GL_TEXTURE_2D, self.hud_tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)

        glDisable(GL_DEPTH_TEST)
        glDisable(GL_FOG)
        glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, self.width, 0, self.height, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glColor4f(1.0, 1.0, 1.0, 1.0)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(0.0, 0.0)
        glTexCoord2f(1.0, 0.0); glVertex2f(self.width, 0.0)
        glTexCoord2f(1.0, 1.0); glVertex2f(self.width, self.height)
        glTexCoord2f(0.0, 1.0); glVertex2f(0.0, self.height)
        glEnd()

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        glDisable(GL_BLEND)
        glEnable(GL_CULL_FACE)
        glEnable(GL_FOG)
        glEnable(GL_DEPTH_TEST)

    def capture_screenshot(self, out_path: str):
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        buf = glReadPixels(0, 0, self.width, self.height, GL_RGB, GL_UNSIGNED_BYTE)
        im = Image.frombytes("RGB", (self.width, self.height), buf)
        im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        im.save(out_path, "PNG", optimize=True)
