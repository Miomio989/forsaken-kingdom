"""
Forsaken Kingdom - First-Person Player Controller, AABB Collision & Chasm Physics.
Handles smooth WASD movement, mouse look, sprint, jump, crouch, stair step-up,
head-bob, landmark zone tracking, and bottomless chasm fall-to-death state.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field


@dataclass
class PlayerState:
    x: float = 0.0
    y: float = 0.0       # Feet elevation
    z: float = 10.5
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw: float = 0.0     # Radians; 0 looks along -Z (North toward Grand Cathedral)
    pitch: float = 0.04  # Radians; positive looks up
    on_ground: bool = True
    crouching: bool = False
    eye_offset: float = 1.75
    bob_phase: float = 0.0
    bob_amp: float = 0.0
    # Bottomless chasm fall / death state
    dead: bool = False
    death_timer: float = 0.0
    chasm_fade: float = 0.0
    current_zone: str = "Citadel Inner Yard"
    current_subtitle: str = "Central Flagstone Courtyard & Chasm Gatehouse"
    spawn_pos: tuple[float, float, float] = (0.0, 0.0, 10.5)
    spawn_yaw: float = 0.0
    spawn_pitch: float = 0.04
    # Doom-style momentum (map units / tic), tic clock & view bob
    mx: float = 0.0
    mz: float = 0.0
    tic_acc: float = 0.0
    tics: int = 0
    bob_units: float = 0.0
    health: float = 100.0
    slain: bool = False


class PhysicsWorld:
    PLAYER_RADIUS = 0.44
    STAND_HEIGHT = 1.88
    CROUCH_HEIGHT = 1.25
    STAND_EYE = 1.72
    CROUCH_EYE = 1.12
    STEP_HEIGHT = 0.58
    GRAVITY = -21.0
    JUMP_VEL = 8.4
    # --- Doom II movement model (35 Hz tics, original command magnitudes & friction) ---
    TICRATE = 35.0
    TIC = 1.0 / 35.0
    UNIT = 0.0245          # metres per Doom map unit (walk ~7.1 m/s, run ~14.3 m/s)
    WALK_FWD, RUN_FWD = 25.0, 50.0
    WALK_SIDE, RUN_SIDE = 24.0, 40.0
    FRICTION = 0.90625     # 0xE800 / 0x10000
    STOPSPEED = 0.0625
    MAXMOVE = 30.0

    def __init__(self, level_data: dict):
        self.meta = level_data["meta"]
        self.zones = level_data.get("zones", [])
        self.colliders = level_data.get("colliders", [])
        self.chasm_kill_y = float(self.meta.get("chasm_kill_y", -20.0))
        self.chasm_fog_start_y = float(self.meta.get("chasm_fog_start_y", -6.0))

        # Spatial hash grid (cell size 8m) for O(1) collision queries -> zero lag!
        self.cell_size = 8.0
        self.grid: dict[tuple[int, int], list[list[float]]] = {}
        for box in self.colliders:
            gx0 = int(math.floor(box[0] / self.cell_size))
            gx1 = int(math.floor(box[3] / self.cell_size))
            gz0 = int(math.floor(box[2] / self.cell_size))
            gz1 = int(math.floor(box[5] / self.cell_size))
            for gx in range(gx0, gx1 + 1):
                for gz in range(gz0, gz1 + 1):
                    self.grid.setdefault((gx, gz), []).append(box)

        sp = self.meta.get("spawn", {})
        spos = sp.get("pos", [0.0, 1.75, 10.5])
        self.spawn_feet = (float(spos[0]), float(spos[1]) - self.STAND_EYE, float(spos[2]))
        self.spawn_yaw = float(sp.get("yaw", 0.0))
        self.spawn_pitch = float(sp.get("pitch", 0.04))

    def create_player(self) -> PlayerState:
        p = PlayerState(
            x=self.spawn_feet[0],
            y=self.spawn_feet[1],
            z=self.spawn_feet[2],
            yaw=self.spawn_yaw,
            pitch=self.spawn_pitch,
            eye_offset=self.STAND_EYE,
            spawn_pos=self.spawn_feet,
            spawn_yaw=self.spawn_yaw,
            spawn_pitch=self.spawn_pitch,
        )
        self.update_zone(p)
        return p

    def respawn(self, player: PlayerState):
        player.x, player.y, player.z = player.spawn_pos
        player.vx = player.vy = player.vz = 0.0; player.mx = player.mz = 0.0
        player.yaw = player.spawn_yaw
        player.pitch = player.spawn_pitch
        player.on_ground = True
        player.dead = False
        player.death_timer = 0.0
        player.chasm_fade = 0.0
        player.health = 100.0
        player.slain = False
        player.eye_offset = self.STAND_EYE
        self.update_zone(player)

    def teleport_to_zone(self, player: PlayerState, index: int):
        if 0 <= index < len(self.zones):
            z = self.zones[index]
            vp = z["view_pos"]
            player.x = float(vp[0])
            player.y = float(vp[1]) - self.STAND_EYE
            player.z = float(vp[2])
            player.yaw = float(z.get("view_yaw", 0.0))
            player.pitch = float(z.get("view_pitch", 0.0))
            player.vx = player.vy = player.vz = 0.0; player.mx = player.mz = 0.0
            player.dead = False
            player.death_timer = 0.0
            player.chasm_fade = 0.0
            self.update_zone(player)

    def _query_boxes(self, x0: float, z0: float, x1: float, z1: float) -> list[list[float]]:
        gx0 = int(math.floor(x0 / self.cell_size))
        gx1 = int(math.floor(x1 / self.cell_size))
        gz0 = int(math.floor(z0 / self.cell_size))
        gz1 = int(math.floor(z1 / self.cell_size))
        seen = set()
        out = []
        for gx in range(gx0, gx1 + 1):
            for gz in range(gz0, gz1 + 1):
                for box in self.grid.get((gx, gz), ()):
                    bid = id(box)
                    if bid not in seen:
                        seen.add(bid)
                        out.append(box)
        return out

    def _collides_at(self, x: float, y: float, z: float, height: float, boxes: list[list[float]]) -> bool:
        r = self.PLAYER_RADIUS
        px0, px1 = x - r, x + r
        py0, py1 = y + 0.02, y + height
        pz0, pz1 = z - r, z + r
        for b in boxes:
            if px1 > b[0] and px0 < b[3] and py1 > b[1] and py0 < b[4] and pz1 > b[2] and pz0 < b[5]:
                return True
        return False

    def update_zone(self, player: PlayerState):
        # Prefer specific landmarks (tower/temple/dungeon/courtyard) before overarching bridge zone
        eye_y = player.y + player.eye_offset
        fallback = None
        for z in self.zones:
            b = z["bounds"]
            if b[0] <= player.x <= b[3] and b[1] <= eye_y <= b[4] and b[2] <= player.z <= b[5]:
                if z["kind"] != "bridge":
                    player.current_zone = z["name"]
                    player.current_subtitle = z["subtitle"]
                    return
                fallback = z
        if fallback is not None:
            player.current_zone = fallback["name"]
            player.current_subtitle = fallback["subtitle"]
        else:
            player.current_zone = "The Forsaken Chasm"
            player.current_subtitle = "Bottomless Storm Abyss"

    def step(self, player: PlayerState, dt: float,
             move_fwd: float = 0.0, move_right: float = 0.0,
             sprint: bool = False, jump: bool = False, crouch: bool = False):
        dt = min(max(dt, 0.0005), 0.05)

        # Handle bottomless chasm death countdown & auto-respawn
        if player.dead:
            player.death_timer += dt
            player.chasm_fade = min(1.0, player.chasm_fade + dt * 1.8)
            player.vy = max(player.vy + self.GRAVITY * 0.45 * dt, -30.0)
            player.y += player.vy * dt
            if player.death_timer >= 2.2:
                self.respawn(player)
            return

        # --- Doom II movement: no jump / crouch; momentum thrust + friction evaluated per 35 Hz tic ---
        player.crouching = False
        player.eye_offset = self.STAND_EYE
        p_height = self.STAND_HEIGHT
        fwd_x, fwd_z = math.sin(player.yaw), -math.cos(player.yaw)
        right_x, right_z = math.cos(player.yaw), math.sin(player.yaw)
        fm = move_fwd * (self.RUN_FWD if sprint else self.WALK_FWD)
        sm = move_right * (self.RUN_SIDE if sprint else self.WALK_SIDE)
        player.tic_acc += dt
        while player.tic_acc >= self.TIC:
            player.tic_acc -= self.TIC
            player.tics += 1
            if player.on_ground:
                # friction then P_Thrust (momentum += cmd * 2048 / 65536)
                player.mx = player.mx * self.FRICTION + (fwd_x * fm + right_x * sm) / 32.0
                player.mz = player.mz * self.FRICTION + (fwd_z * fm + right_z * sm) / 32.0
                if fm == 0.0 and sm == 0.0 and abs(player.mx) < self.STOPSPEED and abs(player.mz) < self.STOPSPEED:
                    player.mx = player.mz = 0.0
                sp = math.hypot(player.mx, player.mz)
                if sp > self.MAXMOVE:
                    player.mx *= self.MAXMOVE / sp
                    player.mz *= self.MAXMOVE / sp
        player.vx = player.mx * self.UNIT * self.TICRATE
        player.vz = player.mz * self.UNIT * self.TICRATE

        # Gravity
        player.vy = max(player.vy + self.GRAVITY * dt, -36.0)

        # Query nearby boxes once per frame
        r = self.PLAYER_RADIUS
        pad = 2.0
        boxes = self._query_boxes(player.x - pad, player.z - pad, player.x + pad, player.z + pad)

        # --- Horizontal Move X with smooth stair step-up ---
        nx = player.x + player.vx * dt
        if not self._collides_at(nx, player.y, player.z, p_height, boxes):
            player.x = nx
        else:
            # Attempt smooth stair step-up (up to STEP_HEIGHT)
            stepped = False
            if player.on_ground or player.vy >= -2.0:
                for sh in (0.22, 0.42, self.STEP_HEIGHT):
                    if not self._collides_at(nx, player.y + sh, player.z, p_height, boxes):
                        player.x = nx
                        player.y += sh
                        stepped = True
                        break
            if not stepped:
                player.vx = 0.0; player.mx = 0.0

        # --- Horizontal Move Z with smooth stair step-up ---
        nz = player.z + player.vz * dt
        if not self._collides_at(player.x, player.y, nz, p_height, boxes):
            player.z = nz
        else:
            stepped = False
            if player.on_ground or player.vy >= -2.0:
                for sh in (0.22, 0.42, self.STEP_HEIGHT):
                    if not self._collides_at(player.x, player.y + sh, nz, p_height, boxes):
                        player.z = nz
                        player.y += sh
                        stepped = True
                        break
            if not stepped:
                player.vz = 0.0; player.mz = 0.0

        # --- Vertical Move Y (floor landing & ceiling clamp) ---
        ny = player.y + player.vy * dt
        px0, px1 = player.x - r, player.x + r
        pz0, pz1 = player.z - r, player.z + r
        player.on_ground = False

        if player.vy <= 0.0:
            best_floor = -1e9
            for b in boxes:
                if px1 > b[0] and px0 < b[3] and pz1 > b[2] and pz0 < b[5]:
                    top = b[4]
                    if top <= player.y + 0.16 and top >= ny - 0.08:
                        if top > best_floor:
                            best_floor = top
            if best_floor > -1e8:
                player.y = best_floor
                player.vy = 0.0
                player.on_ground = True
            else:
                player.y = ny
        else:
            # Ascending: check ceiling hit
            hit_ceil = 1e9
            for b in boxes:
                if px1 > b[0] and px0 < b[3] and pz1 > b[2] and pz0 < b[5]:
                    bot = b[1]
                    if bot >= player.y + p_height - 0.12 and bot <= ny + p_height:
                        if bot < hit_ceil:
                            hit_ceil = bot
            if hit_ceil < 1e8:
                player.y = hit_ceil - p_height - 0.01
                player.vy = 0.0
            else:
                player.y = ny

        # Doom view bob: bob = min(16, |momentum|^2 / 4) map units; view offset = bob/2 * sin(2*pi*tic/20)
        m2 = player.mx * player.mx + player.mz * player.mz
        bob_u = min(16.0, m2 / 4.0) if player.on_ground else 0.0
        player.bob_units += (bob_u - player.bob_units) * min(1.0, dt * 14.0)
        player.bob_phase = (player.tics + player.tic_acc / self.TIC) * (2.0 * math.pi / 20.0)
        player.bob_amp = player.bob_units * 0.5 * self.UNIT

        # Bottomless chasm mist fade & lethal fall detection!
        if player.y < self.chasm_fog_start_y:
            depth = (self.chasm_fog_start_y - player.y) / max(1.0, (self.chasm_fog_start_y - self.chasm_kill_y))
            player.chasm_fade = min(0.85, max(0.0, depth * 0.72))
        else:
            player.chasm_fade = max(0.0, player.chasm_fade - dt * 2.5)

        if player.y < self.chasm_kill_y:
            player.dead = True
            player.death_timer = 0.0
            player.current_zone = "The Forsaken Chasm"
            player.current_subtitle = "Claimed by the Bottomless Abyss"
        else:
            self.update_zone(player)
