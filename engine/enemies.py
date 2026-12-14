"""
Forsaken Kingdom - enemy runtime (v0.00.00.00.5).
Doom-style actors driven by the baked 8-direction sprite sheets (assets/sprites/enemies/enemies.json):

  idle -> (sight: ray-cast line of sight, 4 Hz) -> chase -> attack (4-frame wind-up/release) -> pain -> death
  walkers   : Doom-style chase with box collision, ledge refusal and stair step-up
  floaters  : the Hollow Cantor keeps its casting range and drifts sideways
  fliers    : the Ember Gargoyle strafes around the player at hover height
  dormant   : the Basalt Afrit sleeps in a basalt cocoon (wake anim) until the player comes within 8.5 m or shoots it
  projectiles: arcane orb, ember bolt, naga venom, spinning reaver axe (gravity), afrit fireball, wyvern flame fan with ray-cast wall impacts

The manager is renderer-agnostic: `events` collects ('impact', pos, kind) / ('hurt', amount) for lights & HUD.
"""
from __future__ import annotations
import json, math, os, random
import numpy as np
from engine import lighting as LT

ANGLES = 8
PROJ = {   # speed m/s, gravity m/s^2, hit radius, light colour, visual size (m), spin fps
    "cantor_orb": dict(speed=11.0, grav=0.0, rad=0.55, col=(0.65, 0.28, 1.0), size=0.85, add=True),
    "ember_bolt": dict(speed=15.0, grav=0.0, rad=0.5, col=(1.0, 0.45, 0.12), size=0.75, add=True),
    "naga_venom": dict(speed=12.5, grav=2.0, rad=0.5, col=(0.40, 1.0, 0.28), size=0.7, add=True),
    "reaver_axe": dict(speed=13.0, grav=3.2, rad=0.6, col=(0.9, 0.85, 0.7), size=0.95, add=False),
    "crimson_axe": dict(speed=10.5, grav=0.0, rad=0.62, col=(1.0, 0.18, 0.10), size=1.10, add=False, homing=True, turn=2.1),   # elite: steers onto the player
    "afrit_fireball": dict(speed=13.0, grav=0.0, rad=0.65, col=(1.0, 0.42, 0.08), size=1.15, add=True),
    "wyvern_flame": dict(speed=17.0, grav=0.6, rad=0.6, col=(1.0, 0.5, 0.12), size=0.95, add=True),
}
STATE_IDLE, STATE_CHASE, STATE_ATTACK, STATE_PAIN, STATE_DEAD = "idle", "chase", "attack", "pain", "dead"
STATE_DORMANT, STATE_WAKE = "dormant", "wake"       # Basalt Afrit: sleeps inside its cocoon until the player is near or hurts it
WAKE_FRAME_T = 0.14


class Enemy:
    def __init__(self, kind, meta, x, y, z, yaw, rnd):
        self.kind = kind; self.m = meta
        self.x, self.y, self.z, self.yaw = x, y, z, yaw
        self.hp = float(meta["hp"]); self.state = STATE_IDLE; self.lift = 1.0
        self.anim = "walk"; self.frame = 0; self.t = 0.0
        if meta.get("dormant"):
            self.state = STATE_DORMANT; self.anim = "wake"; self.lift = 0.0       # sleeps on the ground, rises as it wakes
        self.cool = rnd.uniform(0.6, 2.0); self.sight_t = rnd.random() * 0.25; self.sees = False
        self.alert = False; self.fired = False; self.phase = rnd.random() * 8.0
        self.strafe = rnd.choice((-1.0, 1.0)); self.strafe_t = rnd.uniform(1.0, 3.0)
        self.spawn = (x, y, z); self.light_t = 0.0; self.ch = None; self.hurt_flash = 0.0

    @property
    def dead(self):
        return self.state == STATE_DEAD

    @property
    def y0(self):
        if self.state in (STATE_DORMANT, STATE_WAKE):
            return self.y
        return self.y + self.m.get("hover", 0.0) * (0.5 if self.m["kind"] == "flier" else 0.35 if self.m["kind"] == "floater" else 0.0) * self.lift


class Projectile:
    def __init__(self, kind, pos, vel, dmg, tex_kind):
        self.kind = kind; self.p = np.array(pos, np.float64); self.v = np.array(vel, np.float64)
        self.dmg = dmg; self.age = 0.0; self.dead = False; self.hit_t = -1.0


class EnemyManager:
    def __init__(self, level: dict, sprite_dir: str, spawns: list[dict] | None = None, seed: int = 11):
        with open(os.path.join(sprite_dir, "enemies", "enemies.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        b = np.asarray(level["colliders"], np.float32).reshape(-1, 6)
        self.cmin, self.cmax = b[:, :3], b[:, 3:]
        self.colliders = level["colliders"]
        self.rnd = random.Random(seed)
        spawns = level.get("enemies", []) if spawns is None else spawns
        self.enemies = [Enemy(s["type"], self.meta[s["type"]], s["x"], s["y"], s["z"], s.get("yaw", 0.0), self.rnd) for s in spawns if s["type"] in self.meta]
        self.projectiles: list[Projectile] = []
        self.events: list[tuple] = []
        self.kills = 0
        self.t_now = 0.0

    # ------------------------------------------------------------------ geometry helpers
    def _blocked(self, a, b):
        return bool(LT.ray_blocked(np.asarray([a], np.float32), np.asarray([b], np.float32), self.cmin + 0.02, self.cmax - 0.02)[0])

    def _free(self, x, y, z, r, h, step=0.0):
        lo = np.array([x - r, y + 0.04 + step, z - r], np.float32); hi = np.array([x + r, y + h, z + r], np.float32)
        hit = (self.cmin[:, 0] < hi[0]) & (self.cmax[:, 0] > lo[0]) & (self.cmin[:, 1] < hi[1]) & (self.cmax[:, 1] > lo[1]) & (self.cmin[:, 2] < hi[2]) & (self.cmax[:, 2] > lo[2])
        return not bool(hit.any())

    def _floor(self, x, y, z, up=0.62, down=0.9):
        sel = (self.cmin[:, 0] < x) & (self.cmax[:, 0] > x) & (self.cmin[:, 2] < z) & (self.cmax[:, 2] > z) & (self.cmax[:, 1] <= y + up) & (self.cmax[:, 1] >= y - down)
        return float(self.cmax[sel, 1].max()) if sel.any() else None

    # ------------------------------------------------------------------ gameplay API
    def shoot(self, origin, direction, damage, max_dist=60.0, pierce=False):
        """Player hit-scan. Returns the list of enemies hit (nearest first); stops at walls."""
        o = np.asarray(origin, np.float64); d = np.asarray(direction, np.float64); d = d / (np.linalg.norm(d) + 1e-9)
        wall, _ = LT.raycast(o.astype(np.float32), d.astype(np.float32), self.colliders, max_dist)
        lim = wall if wall is not None else max_dist
        hits = []
        for e in self.enemies:
            if e.dead:
                continue
            r = e.m["radius"] * 0.85; y0 = e.y0; y1 = y0 + e.m["height"]
            dx, dz = e.x - o[0], e.z - o[2]
            dh = d[0] * d[0] + d[2] * d[2]
            if dh < 1e-8:
                continue
            t = (dx * d[0] + dz * d[2]) / dh
            if t <= 0.2 or t > lim:
                continue
            cx, cz = o[0] + d[0] * t - e.x, o[2] + d[2] * t - e.z
            yy = o[1] + d[1] * t
            if cx * cx + cz * cz <= r * r and y0 - 0.1 <= yy <= y1 + 0.1:
                hits.append((t, e))
        hits.sort(key=lambda a: a[0])
        out = []
        for t, e in (hits if pierce else hits[:1]):
            self.damage(e, damage); out.append(e)
        return out

    def damage(self, e: Enemy, dmg: float):
        if e.dead:
            return
        if e.state in (STATE_DORMANT, STATE_WAKE):
            dmg *= 0.3                                   # the cocoon shell soaks most of the damage and cracks open
        e.hp -= dmg; e.alert = True; e.hurt_flash = 0.18
        if e.hp <= 0:
            e.state = STATE_DEAD; e.anim = "death"; e.t = 0.0; e.frame = 0; self.kills += 1
            self.events.append(("kill", (e.x, e.y + 1.0, e.z), e.kind))
        elif self.rnd.random() < e.m["pain"] and e.state not in (STATE_ATTACK, STATE_DORMANT, STATE_WAKE):
            e.state = STATE_PAIN; e.anim = "pain"; e.t = 0.0; e.frame = 0

    def _hurt_player(self, player, amount, src=None):
        if player.dead:
            return
        player.health = getattr(player, "health", 100.0) - amount
        self.events.append(("hurt", amount, src))
        if player.health <= 0:
            player.health = 0.0; player.dead = True; player.slain = True; player.death_timer = 0.0

    # ------------------------------------------------------------------ update
    def update(self, player, dt: float):
        self.t_now += dt
        pe = np.array([player.x, player.y + 1.45, player.z], np.float32)
        for e in self.enemies:
            e.hurt_flash = max(0.0, e.hurt_flash - dt)
            if e.state not in (STATE_DORMANT, STATE_WAKE):
                e.lift = min(1.0, e.lift + dt * 2.2)
            if e.dead:
                e.t += dt
                am = e.m["anims"]["death"]; e.frame = min(am["frames"] - 1, int(e.t * am["fps"]))
                continue
            dx, dz = player.x - e.x, player.z - e.z
            dist = math.hypot(dx, dz)
            if e.state in (STATE_DORMANT, STATE_WAKE):
                e.t += dt
                if e.state == STATE_DORMANT:
                    e.frame = 0
                    if (dist < 8.5 and not player.dead and abs(player.y - e.y) < 4.0) or e.alert:
                        e.state = STATE_WAKE; e.t = 0.0; self.events.append(("wake", (e.x, e.y + 0.8, e.z), e.kind))
                else:
                    wm_ = e.m["anims"]["wake"]; nfr = wm_["frames"]
                    e.frame = min(nfr - 1, int(e.t * wm_["fps"]))
                    if e.t > nfr / wm_["fps"] + 0.15:
                        e.state = STATE_CHASE; e.anim = "walk"; e.alert = True; e.t = 0.0; e.cool = 0.6
                continue
            e.sight_t -= dt
            if e.sight_t <= 0.0:
                e.sight_t = 0.25
                ee = np.array([e.x, e.y0 + e.m["eye"] * 0.7 if e.m["kind"] != "walker" else e.y + e.m["eye"], e.z], np.float32)
                e.sees = (not player.dead) and dist < e.m["range"] * 1.5 and abs(player.y - e.y) < 9.0 and not self._blocked(ee, pe)
                if e.sees:
                    e.alert = True
            e.t += dt
            if e.state == STATE_IDLE:
                wk = e.m["anims"]["walk"]; nw = wk["frames"]
                if e.m["kind"] != "walker":
                    e.frame = int((self.t_now + e.phase) * wk["fps"]) % nw
                else:
                    e.frame = nw // 4 if e.m["title"] != "Chasm Naga" else int(self.t_now * wk["fps"] * 0.5 + e.phase) % nw
                if e.alert:
                    e.state = STATE_CHASE; e.t = 0.0
            elif e.state == STATE_CHASE:
                e.anim = "walk"
                self._chase(e, player, dx, dz, dist, dt)
                e.cool -= dt
                if e.cool <= 0.0 and e.sees and dist < e.m["range"] and not player.dead:
                    e.state = STATE_ATTACK; e.anim = "attack"; e.t = 0.0; e.fired = False
                if not e.sees and dist > e.m["range"] * 2.5:
                    e.alert = False; e.state = STATE_IDLE
            elif e.state == STATE_ATTACK:
                at = e.m["anims"]["attack"]; nfa = at["frames"]; fps_a = at["fps"]
                e.frame = min(nfa - 1, int(e.t * fps_a))
                e.yaw = self._turn(e.yaw, math.atan2(dx, -dz), 9.0 * dt)
                if e.frame >= max(1, int(nfa * at.get("release", 0.34))) and not e.fired:
                    e.fired = True
                    self._attack(e, player, dist, pe)
                if e.t >= nfa / fps_a + 0.05:
                    e.state = STATE_CHASE; e.anim = "walk"; e.cool = self.rnd.uniform(1.1, 2.6)
            elif e.state == STATE_PAIN:
                pa = e.m["anims"]["pain"]; e.frame = min(pa["frames"] - 1, int(e.t * pa["fps"]))
                if e.t > pa["frames"] / pa["fps"] + 0.08:
                    e.state = STATE_CHASE; e.anim = "walk"
        self._update_projectiles(player, dt)

    def meta_frames(self, e, anim):
        return e.m["anims"][anim]["frames"]

    @staticmethod
    def _turn(cur, target, maxstep):
        d = (target - cur + math.pi) % (2 * math.pi) - math.pi
        return cur + max(-maxstep, min(maxstep, d))

    def _chase(self, e, player, dx, dz, dist, dt):
        e.yaw = self._turn(e.yaw, math.atan2(dx, -dz), 6.0 * dt)
        kind = e.m["kind"]
        want = 0.0; side = 0.0
        if kind == "walker":
            stop = 2.2 if e.m["attack"] == "melee" else (7.5 if e.kind == "iron_reaver" else 5.5)
            want = 1.0 if dist > stop else (-0.4 if dist < stop * 0.5 else 0.0)
        elif kind == "floater":
            want = 1.0 if dist > 11.0 else (-0.7 if dist < 7.0 else 0.0)
            side = 0.5 * e.strafe
        else:
            want = 1.0 if dist > 8.0 else (-0.6 if dist < 4.5 else 0.0)
            side = 0.9 * e.strafe
        e.strafe_t -= dt
        if e.strafe_t <= 0.0:
            e.strafe = -e.strafe; e.strafe_t = self.rnd.uniform(1.2, 3.2)
        if dist < 1e-3:
            return
        ux, uz = dx / dist, dz / dist
        vx = (ux * want - uz * side) * e.m["speed"]; vz = (uz * want + ux * side) * e.m["speed"]
        moved = False
        r = e.m["radius"] * 0.75; h = e.m["height"] if kind == "walker" else 1.2
        for ax, az in ((vx * dt, vz * dt), (vx * dt, 0.0), (0.0, vz * dt)):
            if ax == 0.0 and az == 0.0:
                continue
            nx, nz_ = e.x + ax, e.z + az
            if kind == "walker":
                fl = self._floor(nx, e.y, nz_)
                if fl is None or not self._free(nx, fl, nz_, r, h, step=0.55):
                    continue
                e.y += (fl - e.y) * min(1.0, dt * 12.0)
            else:
                if not self._free(nx, e.y + 0.6, nz_, r, 1.4):
                    continue
                if self._floor(nx, e.y, nz_, up=2.0, down=3.0) is None and kind == "flier" and False:
                    continue
            e.x, e.z = nx, nz_; moved = True
            break
        e.frame = int((self.t_now * e.m["anims"]["walk"]["fps"] * (0.6 if kind == "walker" else 1.0) + e.phase)) % e.m["anims"]["walk"]["frames"] if (moved or kind != "walker") else e.m["anims"]["walk"]["frames"] // 4

    def _attack(self, e, player, dist, pe):
        m = e.m
        dmg = self.rnd.uniform(*m["dmg"])
        if m["attack"] == "melee" or (m.get("melee") and dist < 3.2):
            if dist < 3.4:
                lo, hi = m["melee"]
                ang = abs((math.atan2(player.x - e.x, -(player.z - e.z)) - e.yaw + math.pi) % (2 * math.pi) - math.pi)
                if ang < 1.0:
                    self._hurt_player(player, self.rnd.uniform(lo, hi), e.kind)
            return
        if m["proj"]:
            origin = np.array([e.x, e.y0 + m["eye"] * (0.8 if m["kind"] != "walker" else 0.85), e.z]) + np.array([math.sin(e.yaw), 0.0, -math.cos(e.yaw)]) * 0.6
            tgt = pe.astype(np.float64) + np.array([0.0, -0.25, 0.0])
            P = PROJ[m["proj"]]
            nb = int(m.get("burst", 1))
            for bi in range(nb):                                   # fan of projectiles (Death Wyvern breath = 3-flame spread)
                ang = (bi - (nb - 1) / 2.0) * 0.17
                d = tgt - origin; L = np.linalg.norm(d) + 1e-6
                ca, sa = math.cos(ang), math.sin(ang)
                d = np.array([d[0] * ca - d[2] * sa, d[1] + (0.0 if nb == 1 else 0.05 * (bi - 1) * L * 0.2), d[0] * sa + d[2] * ca])
                vel = d / (np.linalg.norm(d) + 1e-6) * P["speed"]
                vel[1] += 0.5 * P["grav"] * (L / P["speed"])          # lob so the arc lands on the target
                self.projectiles.append(Projectile(m["proj"], origin, vel, dmg * (0.8 if nb > 1 else 1.0), m["proj"]))
            self.events.append(("shot", tuple(origin), m["proj"]))

    def _update_projectiles(self, player, dt):
        pe = np.array([player.x, player.y + 1.1, player.z])
        for pr in self.projectiles:
            P = PROJ[pr.kind]
            if pr.hit_t >= 0.0:
                pr.hit_t += dt
                if pr.hit_t > 0.4:
                    pr.dead = True
                continue
            pr.age += dt
            pr.v[1] -= P["grav"] * dt
            if P.get("homing") and pr.age < 3.6 and not player.dead:         # Crimson Reaver axes steer onto the player
                dh = pe - pr.p; Lh = float(np.linalg.norm(dh))
                if Lh > 0.7:
                    pr.v += (dh / Lh * P["speed"] - pr.v) * min(1.0, P["turn"] * dt)
            step = pr.v * dt; ln = float(np.linalg.norm(step))
            if ln > 0:
                dist, nrm = LT.raycast(pr.p.astype(np.float32), (step / ln).astype(np.float32), self.colliders, ln + 0.05)
                if dist is not None:
                    pr.p = pr.p + step / ln * max(0.0, dist - 0.05); pr.hit_t = 0.0
                    self.events.append(("impact", tuple(pr.p), pr.kind)); continue
            pr.p = pr.p + step
            if not player.dead:
                d = pr.p - pe
                if d[0] * d[0] + d[2] * d[2] < P["rad"] ** 2 and -0.9 < d[1] < 1.0:
                    self._hurt_player(player, pr.dmg, pr.kind)
                    pr.hit_t = 0.0; self.events.append(("impact", tuple(pr.p), pr.kind))
            if pr.age > 6.0:
                pr.dead = True
        self.projectiles = [p for p in self.projectiles if not p.dead]

    # ------------------------------------------------------------------ rendering helpers
    @staticmethod
    def view_index(e: Enemy, cam_x: float, cam_z: float) -> int:
        psi = math.atan2(e.x - cam_x, -(e.z - cam_z))
        a = (math.pi - (e.yaw - psi)) % (2 * math.pi)
        return int(round(a / (math.pi / 4))) % ANGLES

    def sprite_rect(self, e: Enemy, cam_x: float, cam_z: float):
        """-> (file, row, col, rows, cols) for the current anim/frame/view angle."""
        am = e.m["anims"][e.anim]
        frame = min(e.frame, am["frames"] - 1)
        if am["layout"] == "strip":
            return am["file"], 0, frame, 1, am["frames"]
        return am["file"], frame, self.view_index(e, cam_x, cam_z), am["frames"], am["angles"]
