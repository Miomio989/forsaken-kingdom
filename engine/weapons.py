"""
Forsaken Kingdom - On-screen first-person weapon view (Staff / Wand / Ethereal Crossbow).
Presentation only (no damage / ammo / projectiles yet): Doom II style weapon state machine - ready (idle loop + movement
sway), fire (tic-timed attack frames, auto-refire while held), lower / raise on weapon change.
Sprites are baked from the 3D PBR models by tools/model_weapons.py -> assets/sprites/weapons/*.png (768x576 frames).
"""
from __future__ import annotations
import json, math, os
import pygame

TIC = 1.0 / 35.0
WEAPON_TOP, WEAPON_BOTTOM, SWITCH_SPEED = 32.0, 128.0, 6.0   # Doom constants (map-units on a 200px high screen)
ORDER = ("staff", "wand", "crossbow")
LABEL = {"staff": "Runed Aether Staff", "wand": "Elven Ember Wand", "crossbow": "Ethereal Crossbow"}


class WeaponView:
    def __init__(self, sprite_dir: str):
        self.dir = sprite_dir
        self.meta = {}
        self.sheets: dict[str, pygame.Surface] = {}
        self._scaled: dict[tuple, pygame.Surface] = {}
        jp = os.path.join(sprite_dir, "weapons.json")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
            for name, m in self.meta.items():
                self.sheets[name] = pygame.image.load(os.path.join(sprite_dir, m["file"])).convert_alpha()
        self.current = ORDER[0]
        self.pending: str | None = None
        self.state = "raise"          # ready | fire | lower | raise
        self.sy = WEAPON_BOTTOM       # Doom weapon sprite y (32 = raised, 128 = lowered)
        self.anim = "idle"; self.idx = 0; self.tics_left = 1
        self.acc = 0.0; self.tics = 0
        self.fire_count = 0

    @property
    def available(self):
        return bool(self.sheets)

    def select(self, name: str):
        if name not in self.sheets or name == self.current or self.pending == name:
            return False
        self.pending = name
        if self.state in ("ready", "fire"):
            self.state = "lower"
        return True

    def cycle(self, step: int):
        base = self.pending or self.current
        names = [n for n in ORDER if n in self.sheets]
        if base in names:
            self.select(names[(names.index(base) + step) % len(names)])

    def _start_anim(self, anim: str):
        self.anim = anim; self.idx = 0
        self.tics_left = self.meta[self.current]["anims"][anim]["tics"][0]

    def _advance_anim(self, loop: bool):
        a = self.meta[self.current]["anims"][self.anim]
        self.idx += 1
        if self.idx >= len(a["frames"]):
            if loop:
                self.idx = 0
            else:
                return False
        self.tics_left = a["tics"][self.idx]
        return True

    def update(self, dt: float, fire_held: bool):
        if not self.available:
            return
        self.acc += min(dt, 0.1)
        while self.acc >= TIC:
            self.acc -= TIC; self.tics += 1
            if self.state == "lower":
                self.sy += SWITCH_SPEED
                if self.sy >= WEAPON_BOTTOM:
                    self.sy = WEAPON_BOTTOM
                    if self.pending:
                        self.current, self.pending = self.pending, None
                    self.state = "raise"; self._start_anim("idle")
            elif self.state == "raise":
                self.sy -= SWITCH_SPEED
                if self.sy <= WEAPON_TOP:
                    self.sy = WEAPON_TOP; self.state = "ready"; self._start_anim("idle")
            else:
                self.tics_left -= 1
                if self.state == "ready":
                    if fire_held:
                        self.state = "fire"; self.fire_count += 1; self._start_anim("attack")
                    elif self.tics_left <= 0:
                        self._advance_anim(loop=True)
                elif self.state == "fire" and self.tics_left <= 0:
                    if not self._advance_anim(loop=False):
                        self.state = "ready"; self._start_anim("idle")
                        if self.pending:
                            self.state = "lower"

    def placement(self, W: int, H: int, bob_units: float):
        """Screen rectangle of the current frame for the GL weapon pass -> (name, frame, x, y, w, h) or None.
        Duke 3D style: the sprite is NOT centred (Doom II) - the frame centre sits at `screen_cx` (~60 %) of the width."""
        if not self.available:
            return None
        m = self.meta[self.current]
        fi = m["anims"][self.anim]["frames"][self.idx]
        sh = H; sw = int(sh * m["frame_w"] / m["frame_h"]); unit = H / 200.0
        ox = oy = 0.0
        if self.state == "ready":          # Doom weapon sway (x = bob*cos a, y = bob*sin 2a), only while ready
            ang = (128 * self.tics) & 8191
            ox = bob_units * math.cos(2 * math.pi * ang / 8192.0) * unit * 0.55
            oy = bob_units * math.sin(2 * math.pi * (ang & 4095) / 8192.0) * unit * 0.55
        drop = (self.sy - WEAPON_TOP) / (WEAPON_BOTTOM - WEAPON_TOP) * sh * 0.95
        x = int(m.get("screen_cx", 0.5) * W - sw / 2) + int(ox)
        y = H - sh + int(drop + oy)
        return (self.current, fi, x, y, sw, sh)

    def _frame_surface(self, W: int, H: int, size: tuple[int, int]) -> pygame.Surface:
        m = self.meta[self.current]
        fi = m["anims"][self.anim]["frames"][self.idx]
        key = (self.current, fi, size)
        s = self._scaled.get(key)
        if s is None:
            fw, fh = m["frame_w"], m["frame_h"]
            r, c = divmod(fi, m["cols"])
            sub = self.sheets[self.current].subsurface(pygame.Rect(c * fw, r * fh, fw, fh))
            s = pygame.transform.smoothscale(sub, size)
            if len(self._scaled) > 160:
                self._scaled.clear()
            self._scaled[key] = s
        return s

    def draw(self, surface: pygame.Surface, W: int, H: int, bob_units: float, dim: float = 1.0):
        if not self.available:
            return
        m = self.meta[self.current]
        sh = H                                     # sprite is authored for full-height compositing
        sw = int(sh * m["frame_w"] / m["frame_h"])
        spr = self._frame_surface(W, H, (sw, sh))
        unit = H / 200.0
        # Doom weapon sway: x = bob*cos(a), y = bob*sin(2a) (half-cycle), only while the weapon is ready
        ox = oy = 0.0
        if self.state == "ready":
            ang = (128 * self.tics) & 8191
            ox = bob_units * math.cos(2 * math.pi * ang / 8192.0) * unit * 0.55
            oy = bob_units * math.sin(2 * math.pi * (ang & 4095) / 8192.0) * unit * 0.55
        drop = (self.sy - WEAPON_TOP) / (WEAPON_BOTTOM - WEAPON_TOP) * sh * 0.95
        x = int(m.get("screen_cx", 0.5) * W - sw / 2) + int(ox)
        y = H - sh + int(drop + oy)
        if dim < 0.999:
            spr = spr.copy(); v = int(255 * max(0.0, dim)); spr.fill((v, v, v, 255), special_flags=pygame.BLEND_RGBA_MULT)
        surface.blit(spr, (x, y))
