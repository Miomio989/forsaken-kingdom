"""
Forsaken Kingdom - Hardware-Accelerated PyOpenGL World Renderer (v0.00.00.00.3).

  * Sector-light shading (engine/lighting.py): six baked light channels per vertex (static / flame / candle / pulse /
    fault / sky) animated by a Build-style light clock, Blood-style lightning, + up to 8 per-pixel dynamic lights
    (muzzle / impact flashes) in a GLSL 1.20 shader. Automatic fixed-function fallback (CPU-mixed vertex colours).
  * Spatial chunking + frustum / fog-distance culling of the static mesh (engine/culling.py), merged
    glMultiDrawArrays ranges per texture, one interleaved 48-byte-per-vertex VBO per texture.
  * Doom2-style storm skybox dome with lightning flashes, chasm fog, animated lava / water, alpha-cut portcullises.
  * Billboard props lit from the same lamp data; first-person weapons drawn as GL quads (Duke 3D style, right of
    centre, shaded by the sector light, additive muzzle flash) so the HUD texture only carries text & plaques.
"""
from __future__ import annotations
import ctypes, json, math, os
import numpy as np
from PIL import Image
from OpenGL.GL import *
from OpenGL.GLU import gluPerspective
from engine import lighting as LT
from engine.culling import ChunkedBatch

VFOV = 74.0
FAR = 260.0
CULL_FAR = 190.0
STRIDE = 48            # pos3f | uv2f | 6 x rgba8 light channels | normal4 (snorm8)
LC_OFF = 20
N_OFF = 44

VERT_SRC = """
#version 120
attribute vec4 aS; attribute vec4 aF; attribute vec4 aC; attribute vec4 aP; attribute vec4 aX; attribute vec4 aK; attribute vec4 aN;
uniform vec4 uWA;        // flame, candle, pulse, fault weights
uniform float uSkyW;     // sky channel weight (lightning)
uniform vec2 uScroll;
varying vec3 vLight; varying vec3 vPos; varying vec3 vN; varying vec2 vUV; varying float vEmis; varying float vDist;
void main() {
    vec3 L = aS.rgb + aF.rgb * uWA.x + aC.rgb * uWA.y + aP.rgb * uWA.z + aX.rgb * uWA.w + aK.rgb * uSkyW;
    vLight = L * 2.0;
    vEmis = aS.a;
    vN = aN.xyz;
    vPos = gl_Vertex.xyz;
    vUV = gl_MultiTexCoord0.xy + uScroll;
    vec4 ev = gl_ModelViewMatrix * gl_Vertex;
    vDist = length(ev.xyz);
    gl_Position = gl_ProjectionMatrix * ev;
}
"""

FRAG_SRC = """
#version 120
uniform sampler2D uTex;
uniform vec4 uDynPos[8];     // xyz, radius
uniform vec4 uDynCol[8];     // rgb * strength
uniform vec3 uEyePos;
uniform float uAlphaCut;
uniform vec3 uFogCol;
uniform float uFogDens;
varying vec3 vLight; varying vec3 vPos; varying vec3 vN; varying vec2 vUV; varying float vEmis; varying float vDist;
void main() {
    vec4 t = texture2D(uTex, vUV);
    if (t.a < uAlphaCut) discard;
    vec3 n = normalize(vN + vec3(0.0001));
    vec3 vdir = normalize(uEyePos - vPos + vec3(0.0001));
    vec3 L = vLight;
    vec3 spec = vec3(0.0);
    for (int i = 0; i < 8; i++) {
        vec3 d = uDynPos[i].xyz - vPos;
        float dist = sqrt(dot(d, d) + 0.25);
        float att = clamp(1.0 - dist / max(uDynPos[i].w, 0.01), 0.0, 1.0);
        att *= att;
        vec3 ldir = d / dist;
        float nd = clamp(dot(n, ldir) * 0.8 + 0.2, 0.0, 1.0);
        L += uDynCol[i].rgb * (att * nd);
        vec3 h = normalize(ldir + vdir);
        float sp = pow(max(dot(n, h), 0.0), 22.0) * att * 0.26;
        spec += uDynCol[i].rgb * sp;
    }
    // Build-Engine (Duke 3D / Blood) distance visibility depth-cueing into moody gothic shadow
    float depthShade = mix(1.0, 0.62, smoothstep(10.0, 66.0, vDist));
    L *= mix(depthShade, 1.0, clamp(vEmis, 0.0, 1.0));
    L = clamp(L / (1.0 + L * 0.22) * 1.18, vec3(0.035), vec3(1.35));
    L = max(L, vec3(vEmis * 0.90));
    vec3 c = t.rgb * L + spec * (0.35 + 0.65 * dot(t.rgb, vec3(0.3, 0.59, 0.11)));
    float f = clamp(exp(-uFogDens * uFogDens * vDist * vDist), 0.0, 1.0);
    c = mix(uFogCol, c, f);
    gl_FragColor = vec4(c, t.a);
}
"""

FLAME_PROPS = ("torch", "brazier", "censer", "chandelier", "cage", "arcane")


class WorldRenderer:
    def __init__(self, level_data: dict, textures_dir: str, width: int = 1366, height: int = 768,
                 sprite_dir: str | None = None, data_dir: str | None = None, use_shader: bool = True):
        self.sprite_dir = sprite_dir
        self.data_dir = data_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        self.use_shader = use_shader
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
        self.sky_tex_id = 0; self.sky_vbo = 0; self.sky_vert_count = 0
        self.hud_tex_id = 0
        self._hud_tex_size = (0, 0)
        self.elapsed = 0.0
        self.program = 0
        self.loc: dict[str, int] = {}
        self.clock = LT.LightClock()
        self.dyn = LT.DynamicLights()
        self.enemy_mgr = None; self.enemy_tex: dict = {}; self.enemy_tiles: dict = {}; self.enemy_tex_bytes = 0; self.enemy_fx: dict = {}
        self.field: LT.LightField | None = None
        self.weapon_tex: dict[str, int] = {}
        self.weapon_meta: dict[str, dict] = {}
        self.weapon_light = np.array([0.7, 0.7, 0.7], np.float32)
        self._weapon_light_t = -1.0
        self.flash_now = 0.0
        self.stats = {"chunks": 0, "chunks_drawn": 0, "calls": 0, "tris_drawn": 0, "tris_total": 0}
        self._hud_dirty_t = 0.0

    # ------------------------------------------------------------------------------------------ setup
    def init_gl(self):
        glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL)
        glEnable(GL_CULL_FACE); glCullFace(GL_BACK); glFrontFace(GL_CCW)
        glEnable(GL_TEXTURE_2D); glShadeModel(GL_SMOOTH)
        glHint(GL_PERSPECTIVE_CORRECTION_HINT, GL_NICEST)
        glEnable(GL_FOG); glFogi(GL_FOG_MODE, GL_EXP2)
        glFogfv(GL_FOG_COLOR, (GLfloat * 4)(0.09, 0.11, 0.16, 1.0)); glFogf(GL_FOG_DENSITY, 0.0115)

        self.resize(self.width, self.height)
        self.program = self._build_program() if self.use_shader else 0
        self.shader_ok = bool(self.program)
        self._load_all_textures()
        self._upload_world_vbos()
        self._build_skybox_vbo()
        self._init_lightfield()
        self._init_props()
        self._init_weapon_textures()
        self.hud_tex_id = glGenTextures(1)
        print(f"[renderer] lighting: {'GLSL per-pixel' if self.shader_ok else 'fixed-function fallback'} | "
              f"{self.stats['chunks']} culling chunks | {len(self.level['lights'])} lamps")

    def resize(self, width: int, height: int):
        self.width = max(1, width); self.height = max(1, height)
        glViewport(0, 0, self.width, self.height)
        glMatrixMode(GL_PROJECTION); glLoadIdentity()
        gluPerspective(VFOV, self.width / float(self.height), 0.12, FAR)
        glMatrixMode(GL_MODELVIEW)

    def _build_program(self) -> int:
        try:
            def comp(kind, src):
                sh = glCreateShader(kind); glShaderSource(sh, src); glCompileShader(sh)
                if not glGetShaderiv(sh, GL_COMPILE_STATUS):
                    raise RuntimeError(glGetShaderInfoLog(sh))
                return sh
            vs = comp(GL_VERTEX_SHADER, VERT_SRC); fs = comp(GL_FRAGMENT_SHADER, FRAG_SRC)
            prog = glCreateProgram(); glAttachShader(prog, vs); glAttachShader(prog, fs)
            for i, nm in enumerate(("aS", "aF", "aC", "aP", "aX", "aK", "aN")):
                glBindAttribLocation(prog, 1 + i, nm)
            glLinkProgram(prog)
            if not glGetProgramiv(prog, GL_LINK_STATUS):
                raise RuntimeError(glGetProgramInfoLog(prog))
            for nm in ("uWA", "uSkyW", "uScroll", "uTex", "uDynPos", "uDynCol", "uEyePos", "uAlphaCut", "uFogCol", "uFogDens"):
                self.loc[nm] = glGetUniformLocation(prog, nm)
            return prog
        except Exception as ex:      # driver without GLSL 1.20 -> fixed-function path
            print("[renderer] GLSL unavailable, using fixed-function lighting:", str(ex)[:200])
            return 0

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
        try:
            max_aniso = glGetFloatv(0x84FF)
            glTexParameterf(GL_TEXTURE_2D, 0x84FE, min(8.0, float(max_aniso)))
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

    # ------------------------------------------------------------------------------------------ world mesh
    def _load_light_arrays(self):
        meta = self.level["meta"].get("lighting")
        if not meta:
            return None
        p = os.path.join(self.data_dir, meta["file"])
        return np.load(p) if os.path.exists(p) else None

    def _upload_world_vbos(self):
        lit = self._load_light_arrays()
        for tex_name, b in self.level["batches"].items():
            verts = np.asarray(b["vertices"], dtype=np.float32).reshape(-1, 3)
            uvs = np.asarray(b["uvs"], dtype=np.float32).reshape(-1, 2)
            cols = np.asarray(b["colors"], dtype=np.float32).reshape(-1, 3)
            n = len(verts)
            if lit is not None and (tex_name + "|lc") in lit.files:
                lc = lit[tex_name + "|lc"]                              # (N, 6, 4) uint8
                nr = lit[tex_name + "|nrm"].astype(np.int8)             # (N, 3)
            else:                                                       # legacy level: everything static
                lc = np.zeros((n, LT.NCH, 4), np.uint8)
                lc[:, 0, :3] = np.clip(cols / LT.LIGHT_RANGE * 255.0, 0, 255).astype(np.uint8)
                nr = np.zeros((n, 3), np.int8); nr[:, 1] = 127
            ch = ChunkedBatch(verts, [uvs, lc, nr, cols])
            verts, (uvs, lc, nr, cols) = ch.verts, ch.extra
            buf = np.zeros(n, dtype=[("p", "<f4", 3), ("uv", "<f4", 2), ("lc", "u1", (LT.NCH, 4)), ("n", "i1", 4)])
            buf["p"] = verts; buf["uv"] = uvs; buf["lc"] = lc; buf["n"][:, :3] = nr
            assert buf.dtype.itemsize == STRIDE
            vbo = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, vbo)
            glBufferData(GL_ARRAY_BUFFER, buf.nbytes, buf, GL_STATIC_DRAW)
            entry = {
                "name": tex_name, "tex_id": self.tex_ids.get(tex_name, 0), "vbo": vbo, "count": n, "chunks": ch,
                "alpha": bool(b.get("alpha", False)),
                "scroll": (0.018, 0.012) if tex_name == "flat_cobalt_water" else ((0.008, -0.006) if tex_name == "flat_lava_magma" else None),
            }
            if not self.shader_ok:                                     # fixed-function fallback: CPU-mixed vertex colours
                entry["chan"] = LT.unpack_u8(lc)                       # (6,N,3)
                entry["cvbo"] = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, entry["cvbo"])
                glBufferData(GL_ARRAY_BUFFER, cols.astype(np.float32).nbytes, cols.astype(np.float32), GL_DYNAMIC_DRAW)
            (self.alpha_batches if entry["alpha"] else self.opaque_batches).append(entry)
            self.stats["chunks"] += ch.n_chunks; self.stats["tris_total"] += n // 3
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        self._fallback_t = -1.0

    def _build_skybox_vbo(self):
        """Seamless Doom2-style cylindrical storm sky dome + dark chasm nadir cap."""
        segs = 48; rad = 150.0; y_top = 115.0; y_bot = -95.0
        data = []
        for i in range(segs):
            u0 = i / float(segs); u1 = (i + 1) / float(segs)
            a0 = u0 * math.tau; a1 = u1 * math.tau
            x0, z0 = rad * math.sin(a0), -rad * math.cos(a0)
            x1, z1 = rad * math.sin(a1), -rad * math.cos(a1)
            p00 = (x0, y_bot, z0, u0, 1.0, 0.62, 0.66, 0.74)
            p10 = (x1, y_bot, z1, u1, 1.0, 0.62, 0.66, 0.74)
            p11 = (x1, y_top, z1, u1, 0.0, 0.96, 0.97, 1.00)
            p01 = (x0, y_top, z0, u0, 0.0, 0.96, 0.97, 1.00)
            data.extend([p00, p01, p11, p00, p11, p10])
            zc = (0.0, y_top + 18.0, 0.0, (u0 + u1) * 0.5, 0.02, 0.34, 0.37, 0.44)
            data.extend([p01, zc, p11])
            nc = (0.0, y_bot - 18.0, 0.0, (u0 + u1) * 0.5, 0.98, 0.04, 0.05, 0.08)
            data.extend([p00, p10, nc])
        arr = np.asarray(data, dtype=np.float32)
        self.sky_vert_count = arr.shape[0]
        self.sky_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.sky_vbo)
        glBufferData(GL_ARRAY_BUFFER, arr.nbytes, arr, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def _draw_sky_vbo(self):
        glBindBuffer(GL_ARRAY_BUFFER, self.sky_vbo)
        glVertexPointer(3, GL_FLOAT, 32, ctypes.c_void_p(0))
        glTexCoordPointer(2, GL_FLOAT, 32, ctypes.c_void_p(12))
        glColorPointer(3, GL_FLOAT, 32, ctypes.c_void_p(20))
        glDrawArrays(GL_TRIANGLES, 0, self.sky_vert_count)

    # ------------------------------------------------------------------------------------------ frame
    def _view_basis(self, player):
        cp, sp = math.cos(player.pitch), math.sin(player.pitch)
        fwd = np.array([math.sin(player.yaw) * cp, sp, -math.cos(player.yaw) * cp], np.float32)
        right = np.array([math.cos(player.yaw), 0.0, math.sin(player.yaw)], np.float32)
        up = np.cross(right, fwd).astype(np.float32)
        return fwd, right, up

    def _bind_world_attribs(self, b):
        glBindBuffer(GL_ARRAY_BUFFER, b["vbo"])
        glVertexPointer(3, GL_FLOAT, STRIDE, ctypes.c_void_p(0))
        glTexCoordPointer(2, GL_FLOAT, STRIDE, ctypes.c_void_p(12))
        if self.shader_ok:
            for i in range(LT.NCH):
                glVertexAttribPointer(1 + i, 4, GL_UNSIGNED_BYTE, GL_TRUE, STRIDE, ctypes.c_void_p(LC_OFF + 4 * i))
            glVertexAttribPointer(7, 4, GL_BYTE, GL_TRUE, STRIDE, ctypes.c_void_p(N_OFF))
        else:
            glBindBuffer(GL_ARRAY_BUFFER, b["cvbo"])
            glColorPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))

    def _draw_batch(self, b, eye, fwd, planes):
        first, count = b["chunks"].visible_ranges(eye, fwd, planes, CULL_FAR)
        if not len(first):
            return
        self._bind_world_attribs(b)
        glBindTexture(GL_TEXTURE_2D, b["tex_id"])
        scroll = b["scroll"]
        if self.shader_ok:
            sx, sy = ((self.elapsed * scroll[0]) % 1.0, (self.elapsed * scroll[1]) % 1.0) if scroll else (0.0, 0.0)
            glUniform2f(self.loc["uScroll"], sx, sy)
            glUniform1f(self.loc["uAlphaCut"], 0.45 if b["alpha"] else -1.0)
        elif scroll:
            glMatrixMode(GL_TEXTURE); glPushMatrix(); glLoadIdentity()
            glTranslatef((self.elapsed * scroll[0]) % 1.0, (self.elapsed * scroll[1]) % 1.0, 0.0)
            glMatrixMode(GL_MODELVIEW)
        try:
            glMultiDrawArrays(GL_TRIANGLES, first, count, len(first))
        except Exception:
            for f, c in zip(first, count):
                glDrawArrays(GL_TRIANGLES, int(f), int(c))
        if not self.shader_ok and scroll:
            glMatrixMode(GL_TEXTURE); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
        self.stats["calls"] += 1
        self.stats["tris_drawn"] += int(count.sum()) // 3

    def _fallback_mix(self, w):
        for b in self.opaque_batches + self.alpha_batches:
            col = LT.tonemap(LT.mix_vertices(b["chan"], w)).astype(np.float32)
            glBindBuffer(GL_ARRAY_BUFFER, b["cvbo"])
            glBufferSubData(GL_ARRAY_BUFFER, 0, col.nbytes, col)

    def render_world(self, player, dt: float):
        self.elapsed += dt
        t = self.elapsed
        w = self.clock.weights(t)
        flash = self.flash_now = self.clock.flash(t)
        eye = np.array([player.x, player.y + player.eye_offset + math.sin(player.bob_phase) * player.bob_amp, player.z], np.float32)
        fwd, right, up = self._view_basis(player)
        self.dyn.update(dt, eye, fwd)
        self.stats.update(calls=0, chunks_drawn=0, tris_drawn=0)

        # Chasm storm fog (deepens when plunging); lightning whitens the mist for a few frames
        dead = 1.0 if player.dead else 0.0
        fog_density = 0.0112 + player.chasm_fade * 0.036
        fr = 0.09 + 0.20 * dead * player.chasm_fade
        fg = 0.11 * (1.0 - 0.65 * dead * player.chasm_fade)
        fb = 0.16 * (1.0 - 0.65 * dead * player.chasm_fade)
        fr, fg, fb = fr * (1 + 1.5 * flash), fg * (1 + 1.5 * flash), fb * (1 + 1.4 * flash)
        glClearColor(fr, fg, fb, 1.0); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glFogfv(GL_FOG_COLOR, (GLfloat * 4)(fr, fg, fb, 1.0)); glFogf(GL_FOG_DENSITY, fog_density)

        glMatrixMode(GL_MODELVIEW); glLoadIdentity()
        glRotatef(-math.degrees(player.pitch), 1.0, 0.0, 0.0)
        glRotatef(math.degrees(player.yaw), 0.0, 1.0, 0.0)
        glEnableClientState(GL_VERTEX_ARRAY); glEnableClientState(GL_TEXTURE_COORD_ARRAY); glEnableClientState(GL_COLOR_ARRAY)

        # 1. skybox (camera-centred, no depth write) + additive lightning flash layer
        if self.sky_tex_id and self.sky_vbo:
            glDisable(GL_FOG); glDisable(GL_CULL_FACE); glDepthMask(GL_FALSE)
            glBindTexture(GL_TEXTURE_2D, self.sky_tex_id)
            glMatrixMode(GL_TEXTURE); glPushMatrix(); glLoadIdentity()
            glTranslatef((self.elapsed * 0.0025) % 1.0, 0.0, 0.0); glMatrixMode(GL_MODELVIEW)
            self._draw_sky_vbo()
            if flash > 0.02:
                glDisableClientState(GL_COLOR_ARRAY)
                glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE); glColor4f(0.80, 0.88, 1.0, min(1.0, flash * 0.85))
                self._draw_sky_vbo()
                glDisable(GL_BLEND); glColor4f(1, 1, 1, 1); glEnableClientState(GL_COLOR_ARRAY)
            glMatrixMode(GL_TEXTURE); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
            glDepthMask(GL_TRUE); glEnable(GL_CULL_FACE); glEnable(GL_FOG)

        # 2. world
        glTranslatef(-float(eye[0]), -float(eye[1]), -float(eye[2]))
        planes = ChunkedBatch.frustum_planes(fwd, right, up, VFOV, self.width / float(self.height))
        if self.shader_ok:
            glUseProgram(self.program)
            glUniform4f(self.loc["uWA"], float(w[LT.CH_FLAME]), float(w[LT.CH_CANDLE]), float(w[LT.CH_PULSE]), float(w[LT.CH_FAULT]))
            glUniform1f(self.loc["uSkyW"], float(w[LT.CH_SKY]))
            glUniform1i(self.loc["uTex"], 0)
            glUniform3f(self.loc["uFogCol"], fr, fg, fb); glUniform1f(self.loc["uFogDens"], fog_density)
            glUniform3f(self.loc["uEyePos"], float(eye[0]), float(eye[1]), float(eye[2]))
            dpos, dcol = self.dyn.gather(eye)
            glUniform4fv(self.loc["uDynPos"], LT.MAX_DYN, dpos); glUniform4fv(self.loc["uDynCol"], LT.MAX_DYN, dcol)
            glDisableClientState(GL_COLOR_ARRAY)
            for i in range(1, 8):
                glEnableVertexAttribArray(i)
            glDisable(GL_FOG)                                  # fog is evaluated per pixel in the shader
        else:
            if t - self._fallback_t > 0.08:
                self._fallback_t = t; self._fallback_mix(w)
        for b in self.opaque_batches:
            self._draw_batch(b, eye, fwd, planes)
        if self.alpha_batches:                                 # wrought-iron portcullises (alpha cut-out)
            glDisable(GL_CULL_FACE)
            if not self.shader_ok:
                glEnable(GL_ALPHA_TEST); glAlphaFunc(GL_GREATER, 0.45)
            for b in self.alpha_batches:
                self._draw_batch(b, eye, fwd, planes)
            if not self.shader_ok:
                glDisable(GL_ALPHA_TEST)
            glEnable(GL_CULL_FACE)
        if self.shader_ok:
            for i in range(1, 8):
                glDisableVertexAttribArray(i)
            glUseProgram(0)
            glEnable(GL_FOG)
            glEnableClientState(GL_COLOR_ARRAY)

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glDisableClientState(GL_COLOR_ARRAY); glDisableClientState(GL_TEXTURE_COORD_ARRAY); glDisableClientState(GL_VERTEX_ARRAY)

        # 3. lit billboard props
        self._draw_props(player, eye, fwd, w)
        self._draw_enemies(player, eye, fwd, w)
        self._update_weapon_light(player, eye)

    # ------------------------------------------------------------------------------------------ light sampling
    def _init_lightfield(self):
        self.field = LT.LightField(self.level["lights"], self.level["colliders"], self.clock)

    def _update_weapon_light(self, player, eye):
        """Sample the sector light at the player (10 Hz, smoothed) -> shade of the first-person weapon (Build 'shade')."""
        if self.elapsed - self._weapon_light_t >= 0.1 and self.field is not None:
            self._weapon_light_t = self.elapsed
            tgt = self.field.sample(np.array([player.x, player.y + 1.0, player.z], np.float32), self.elapsed)
            self._weapon_light_tgt = tgt
        tgt = getattr(self, "_weapon_light_tgt", None)
        if tgt is not None:
            self.weapon_light += (tgt - self.weapon_light) * 0.18

    # ------------------------------------------------------------------------------------------ props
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

    # ------------------------------------------------------------------------------------------ enemies
    def set_enemies(self, mgr):
        self.enemy_mgr = mgr
        jp = os.path.join(self.sprite_dir, "fx", "enemy_fx.json") if self.sprite_dir else ""
        if jp and os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                self.enemy_fx = json.load(f)

    def _tex_scaled(self, path: str, scale: float = 1.0) -> int:
        tid = self.enemy_tex.get(path)
        if tid is None:
            im = Image.open(path).convert("RGBA")
            if scale < 1.0:
                im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
            raw = im.tobytes("raw", "RGBA", 0, 1)
            tid = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, tid)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, im.width, im.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
            try:
                glGenerateMipmap(GL_TEXTURE_2D)
            except Exception:
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            self.enemy_tex[path] = tid
        return tid

    ENEMY_TEX_BUDGET = 700 * 1024 * 1024          # VRAM budget for enemy frame tiles (least-recently-used sheets are evicted)

    def _upload_rgba(self, im) -> int:
        raw = im.tobytes("raw", "RGBA", 0, 1)
        tid = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, im.width, im.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        try:
            glGenerateMipmap(GL_TEXTURE_2D)
        except Exception:
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        return tid

    def _enemy_tiles(self, path: str, rows: int, cols: int, scale: float = 0.7) -> dict:
        """Sheets are sliced into one texture per frame (no 4096-px sheet limit, no frame bleeding) and cached LRU."""
        ent = self.enemy_tiles.pop(path, None)
        if ent is None:
            im = Image.open(path).convert("RGBA")
            fw, fh = im.width // cols, im.height // rows
            tw, th = max(1, int(fw * scale)), max(1, int(fh * scale))
            tiles = {}
            for r in range(rows):
                for c in range(cols):
                    tile = im.crop((c * fw, r * fh, (c + 1) * fw, (r + 1) * fh))
                    tiles[(r, c)] = self._upload_rgba(tile.resize((tw, th), Image.LANCZOS) if scale < 1.0 else tile)
            im.close()
            nbytes = rows * cols * tw * th * 4 * 4 // 3
            ent = (tiles, nbytes); self.enemy_tex_bytes += nbytes
            while self.enemy_tex_bytes > self.ENEMY_TEX_BUDGET and self.enemy_tiles:
                old = next(iter(self.enemy_tiles)); tl, nb = self.enemy_tiles.pop(old)
                glDeleteTextures(list(tl.values())); self.enemy_tex_bytes -= nb
        self.enemy_tiles[path] = ent
        return ent[0]

    def _draw_enemies(self, player, eye, fwd, w):
        mgr = self.enemy_mgr
        if mgr is None or not self.sprite_dir:
            return
        from engine.enemies import PROJ
        ex, ey, ez = (float(eye[0]), float(eye[1]), float(eye[2]))
        rx, rz = math.cos(player.yaw), math.sin(player.yaw)
        fx_, fz_ = float(fwd[0]), float(fwd[2])
        vis = []
        for e in mgr.enemies:
            dx, dz = e.x - ex, e.z - ez
            d2 = dx * dx + dz * dz
            if d2 > 90.0 * 90.0 or dx * fx_ + dz * fz_ < -2.5:
                continue
            vis.append((d2, 0, e))
        for pr in mgr.projectiles:
            dx, dz = float(pr.p[0]) - ex, float(pr.p[2]) - ez
            vis.append((dx * dx + dz * dz, 1, pr))
        vis.sort(key=lambda a: -a[0])
        glMatrixMode(GL_MODELVIEW)
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_ALPHA_TEST); glAlphaFunc(GL_GREATER, 0.02)
        glDisable(GL_CULL_FACE); glDepthMask(GL_FALSE)
        for d2, kind, o in vis:
            if kind == 0:
                e = o; m = e.m
                fn, row, col, rows, cols = mgr.sprite_rect(e, ex, ez)
                tex = self._enemy_tiles(os.path.join(self.sprite_dir, "enemies", fn), rows, cols, 0.7)[(row, col)]
                glBindTexture(GL_TEXTURE_2D, tex)
                ppm = m["ppm"]; wd = m["frame_w"] / ppm; hh = m["frame_h"] / ppm
                top = e.y + m["ref_px"] / ppm; bot = top - hh
                u0, u1, v0, v1 = 0.0, 1.0, 0.0, 1.0
                e.light_t -= 0.016
                if e.ch is None or e.light_t <= 0.0:
                    e.ch = self.field.channels_at(np.array([e.x, e.y + 1.1, e.z], np.float32)); e.light_t = 0.2
                lc = LT.mix_vertices(e.ch[:, None, :], w)[0]
                if self.dyn.items:
                    lc = lc + self.dyn.total_at(np.array([[e.x, e.y + 1.1, e.z]], np.float32))[0]
                lc = np.maximum(LT.tonemap(lc), 0.30) * 1.18
                hf = e.hurt_flash * 3.0
                glColor3f(min(1.4, float(lc[0]) + hf), float(lc[1]) * (1 - 0.4 * hf), float(lc[2]) * (1 - 0.4 * hf))
                hx, hz = rx * wd * 0.5, rz * wd * 0.5
                glBegin(GL_QUADS)
                glTexCoord2f(u0, v0); glVertex3f(e.x - hx, bot, e.z - hz)
                glTexCoord2f(u1, v0); glVertex3f(e.x + hx, bot, e.z + hz)
                glTexCoord2f(u1, v1); glVertex3f(e.x + hx, top, e.z + hz)
                glTexCoord2f(u0, v1); glVertex3f(e.x - hx, top, e.z - hz)
                glEnd()
            else:
                pr = o; fm = self.enemy_fx.get(pr.kind)
                if not fm:
                    continue
                P = PROJ[pr.kind]
                if pr.hit_t >= 0.0:
                    fn, n = fm["hit_file"], fm["hit_frames"]; fr = min(n - 1, int(pr.hit_t * 18)); sz = P["size"] * 1.6
                else:
                    fn, n = fm["file"], fm["frames"]; fr = int(pr.age * 16) % n; sz = P["size"]
                glBindTexture(GL_TEXTURE_2D, self._tex_scaled(os.path.join(self.sprite_dir, "fx", fn)))
                glBlendFunc(GL_SRC_ALPHA, GL_ONE if P["add"] else GL_ONE_MINUS_SRC_ALPHA)
                glColor3f(1.0, 1.0, 1.0)
                x, y, z = float(pr.p[0]), float(pr.p[1]), float(pr.p[2])
                hx, hz = rx * sz * 0.5, rz * sz * 0.5; hy = sz * 0.5
                u0, u1 = fr / n, (fr + 1) / n
                glBegin(GL_QUADS)
                glTexCoord2f(u0, 0.0); glVertex3f(x - hx, y - hy, z - hz)
                glTexCoord2f(u1, 0.0); glVertex3f(x + hx, y - hy, z + hz)
                glTexCoord2f(u1, 1.0); glVertex3f(x + hx, y + hy, z + hz)
                glTexCoord2f(u0, 1.0); glVertex3f(x - hx, y + hy, z - hz)
                glEnd()
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_TRUE); glDisable(GL_ALPHA_TEST); glEnable(GL_CULL_FACE); glDisable(GL_BLEND)
        glColor3f(1.0, 1.0, 1.0)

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
        self.props = [dict(p) for p in self.level.get("props", []) if p["type"] in self.prop_tex]
        for p in self.props:           # per-prop light channels sampled once from the lamp data (with occlusion)
            m = self.prop_meta[p["type"]]
            p["ch"] = self.field.channels_at(np.array([p["x"], p["y"] + 0.5 * m["frame_h"] / m["ppm"], p["z"]], np.float32))
            p["flame"] = any(k in p["type"] for k in FLAME_PROPS)

    def _draw_props(self, player, eye, fwd, w):
        if not self.props:
            return
        ex, ey, ez = (float(eye[0]), float(eye[1]), float(eye[2]))
        rx, rz = math.cos(player.yaw), math.sin(player.yaw)
        fx_, fz_ = float(fwd[0]), float(fwd[2])
        vis = []
        for p in self.props:
            dx, dz = p["x"] - ex, p["z"] - ez
            d2 = dx * dx + dz * dz
            if d2 > 95.0 * 95.0 or dx * fx_ + dz * fz_ < -3.0:
                continue
            vis.append((d2, p))
        vis.sort(key=lambda a: -a[0])
        dpos, dcol = self.dyn.gather(eye)
        glMatrixMode(GL_MODELVIEW)
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_ALPHA_TEST); glAlphaFunc(GL_GREATER, 0.015)
        glDisable(GL_CULL_FACE); glDepthMask(GL_FALSE)
        last = None
        for d2, p in vis:
            m = self.prop_meta[p["type"]]; tex = self.prop_tex[p["type"]]
            if tex != last:
                glBindTexture(GL_TEXTURE_2D, tex); last = tex
            ppm = m["ppm"]; wd = m["frame_w"] / ppm; hh = m["frame_h"] / ppm
            top = p["y"] + m["ref_px"] / ppm; bot = top - hh
            n = m["frames"]
            fr = int(self.elapsed * m["fps"] + p.get("phase", 0.0) * n) % n if n > 1 else 0
            u0, u1 = fr / n, (fr + 1) / n
            # sector light of the prop: baked channels * light clock + dynamic flashes, flame props stay self-lit
            lc = LT.mix_vertices(p["ch"][:, None, :], w)[0]
            if self.dyn.items:
                lc = lc + self.dyn.total_at(np.array([[p["x"], p["y"] + 0.5 * hh, p["z"]]], np.float32))[0]
            lc = LT.tonemap(lc)
            if p["flame"]:
                lc = np.maximum(lc, 0.80)
            else:
                lc = np.maximum(lc, 0.16)
            t = p.get("tint", (1.0, 1.0, 1.0))
            glColor3f(float(lc[0]) * t[0], float(lc[1]) * t[1], float(lc[2]) * t[2])
            hx, hz = rx * wd * 0.5, rz * wd * 0.5
            x, z = p["x"], p["z"]
            glBegin(GL_QUADS)
            glTexCoord2f(u0, 0.0); glVertex3f(x - hx, bot, z - hz)
            glTexCoord2f(u1, 0.0); glVertex3f(x + hx, bot, z + hz)
            glTexCoord2f(u1, 1.0); glVertex3f(x + hx, top, z + hz)
            glTexCoord2f(u0, 1.0); glVertex3f(x - hx, top, z - hz)
            glEnd()
        glDepthMask(GL_TRUE); glDisable(GL_ALPHA_TEST); glEnable(GL_CULL_FACE); glDisable(GL_BLEND)
        glColor3f(1.0, 1.0, 1.0)

    # ------------------------------------------------------------------------------------------ first-person weapon
    def _init_weapon_textures(self):
        if not self.sprite_dir:
            return
        d = os.path.join(self.sprite_dir, "weapons")
        jp = os.path.join(d, "weapons.json")
        if not os.path.exists(jp):
            return
        with open(jp, "r", encoding="utf-8") as f:
            self.weapon_meta = json.load(f)
        for name, m in self.weapon_meta.items():
            im = Image.open(os.path.join(d, m["file"])).convert("RGBA")
            tid = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, tid)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, im.width, im.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, im.tobytes("raw", "RGBA", 0, 1))
            self.weapon_tex[name] = tid
            m["_sheet"] = (im.width, im.height)

    def draw_weapon(self, placement, dim: float = 1.0, flash: float = 0.0, flash_col=(1.0, 1.0, 1.0)):
        """placement = WeaponView.placement(...) -> (name, frame, x, y, w, h) in top-left screen pixels."""
        if placement is None or placement[0] not in self.weapon_tex:
            return
        name, fi, x, y, sw, sh = placement
        m = self.weapon_meta[name]; shw, shh = m["_sheet"]
        fw, fh = m["frame_w"], m["frame_h"]
        r, c = divmod(fi, m["cols"])
        u0, u1 = c * fw / shw, (c + 1) * fw / shw
        v1, v0 = 1.0 - r * fh / shh, 1.0 - (r + 1) * fh / shh      # texture rows are stored bottom-up
        # sector shade: Build-style brightness of the weapon from the light the player stands in
        lum = float(np.clip(self.weapon_light.mean(), 0.0, 1.2))
        shade = float(np.clip(0.42 + 0.78 * lum, 0.42, 1.0))
        col = np.clip(self.weapon_light / max(lum, 1e-3) * 0.5 + 0.5, 0.75, 1.15)       # keep a hint of the lamp colour
        tint = np.clip(shade * col * dim, 0.0, 1.0)
        yb = self.height - y - sh
        glDisable(GL_DEPTH_TEST); glDisable(GL_FOG); glDisable(GL_CULL_FACE)
        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); glOrtho(0, self.width, 0, self.height, -1, 1)
        glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
        glEnable(GL_TEXTURE_2D); glBindTexture(GL_TEXTURE_2D, self.weapon_tex[name]); glEnable(GL_BLEND)

        def quad():
            glBegin(GL_QUADS)
            glTexCoord2f(u0, v0); glVertex2f(x, yb)
            glTexCoord2f(u1, v0); glVertex2f(x + sw, yb)
            glTexCoord2f(u1, v1); glVertex2f(x + sw, yb + sh)
            glTexCoord2f(u0, v1); glVertex2f(x, yb + sh)
            glEnd()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(float(tint[0]), float(tint[1]), float(tint[2]), 1.0)
        quad()
        if flash > 0.01:                           # fullbright muzzle flash: additive pass tinted with the bolt colour
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glColor4f(flash_col[0] * flash * 0.30, flash_col[1] * flash * 0.30, flash_col[2] * flash * 0.30, 1.0)
            quad()
        glColor4f(1, 1, 1, 1); glDisable(GL_BLEND)
        glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
        glEnable(GL_CULL_FACE); glEnable(GL_FOG); glEnable(GL_DEPTH_TEST)

    # ------------------------------------------------------------------------------------------ HUD & capture
    def render_hud_surface(self, pg_surface, upload: bool = True):
        """Composite an RGBA PyGame HUD surface crisply over the 3D viewport (re-uploaded only when `upload`)."""
        import pygame
        w, h = pg_surface.get_size()
        glBindTexture(GL_TEXTURE_2D, self.hud_tex_id)
        if upload:
            raw = pygame.image.tostring(pg_surface, "RGBA", True)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            if self._hud_tex_size != (w, h):
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
                self._hud_tex_size = (w, h)
            else:
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        glDisable(GL_DEPTH_TEST); glDisable(GL_FOG); glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); glOrtho(0, self.width, 0, self.height, -1, 1)
        glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
        glColor4f(1.0, 1.0, 1.0, 1.0)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(0.0, 0.0)
        glTexCoord2f(1.0, 0.0); glVertex2f(self.width, 0.0)
        glTexCoord2f(1.0, 1.0); glVertex2f(self.width, self.height)
        glTexCoord2f(0.0, 1.0); glVertex2f(0.0, self.height)
        glEnd()
        glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
        glDisable(GL_BLEND); glEnable(GL_CULL_FACE); glEnable(GL_FOG); glEnable(GL_DEPTH_TEST)

    def capture_screenshot(self, out_path: str):
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        buf = glReadPixels(0, 0, self.width, self.height, GL_RGB, GL_UNSIGNED_BYTE)
        im = Image.frombytes("RGB", (self.width, self.height), buf)
        im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        im.save(out_path, "PNG", optimize=True)
