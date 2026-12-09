"""
Forsaken Kingdom - Doom II style controls.

Classic Doom II layout (plus the modern WASD + mouse scheme every source port ships with):
  Forward / back ........ UP / DOWN arrows  or  W / S
  Turn .................. LEFT / RIGHT arrows (Doom turn acceleration: slow for the first 6 tics) or mouse X
  Strafe ................ A / D  or  , / .  or  ALT + LEFT / RIGHT
  Run ................... SHIFT (hold)   |  CAPS LOCK toggles always-run
  Fire .................. CTRL  or  left mouse button
  Use ................... SPACE  (reserved - no interactions yet)
  Weapons ............... 1 Staff, 2 Wand, 3 Crossbow, mouse wheel / [ ] cycle
  Free-look ............. mouse Y, PAGE UP / PAGE DOWN, HOME centres the view
  Automap ............... TAB (or M)       Dev: F1-F10 viewpoints, F11 fullscreen, F12 screenshot, H HUD
There is no jump or crouch, exactly like Doom II.
"""
from __future__ import annotations
import math
import pygame

# Doom turning: angleturn = {640 (walk), 1280 (run), 320 (slow start)} << 16 per tic, 360 deg = 65536 << 16
TURN_WALK = 640 / 65536.0 * math.tau
TURN_RUN = 1280 / 65536.0 * math.tau
TURN_SLOW = 320 / 65536.0 * math.tau
SLOWTURNTICS = 6
TIC = 1.0 / 35.0


class DoomInput:
    def __init__(self, mouse_sens: float = 0.0024):
        self.turn_held_tics = 0.0
        self.always_run = False
        self.sens = mouse_sens
        self.freelook = True

    def toggle_always_run(self):
        self.always_run = not self.always_run
        return self.always_run

    def poll(self, player, dt: float):
        """Return (forward, side, run, fire) and apply keyboard turning / look keys to the player."""
        k = pygame.key.get_pressed()
        mods = pygame.key.get_mods()
        alt = bool(mods & pygame.KMOD_ALT)
        run = bool(k[pygame.K_LSHIFT] or k[pygame.K_RSHIFT]) ^ self.always_run
        fwd = (1.0 if (k[pygame.K_UP] or k[pygame.K_w]) else 0.0) - (1.0 if (k[pygame.K_DOWN] or k[pygame.K_s]) else 0.0)
        side = (1.0 if (k[pygame.K_d] or k[pygame.K_PERIOD]) else 0.0) - (1.0 if (k[pygame.K_a] or k[pygame.K_COMMA]) else 0.0)
        turn = (1.0 if k[pygame.K_RIGHT] else 0.0) - (1.0 if k[pygame.K_LEFT] else 0.0)
        if alt:                       # Doom: ALT + arrows = strafe
            side += turn; turn = 0.0
        side = max(-1.0, min(1.0, side))
        if turn != 0.0 and not player.dead:
            self.turn_held_tics += dt / TIC
            rate = TURN_SLOW if self.turn_held_tics < SLOWTURNTICS else (TURN_RUN if run else TURN_WALK)
            player.yaw += turn * rate * dt / TIC
        else:
            self.turn_held_tics = 0.0
        look = (1.0 if k[pygame.K_PAGEUP] else 0.0) - (1.0 if k[pygame.K_PAGEDOWN] else 0.0)
        if look and not player.dead:
            player.pitch = max(-1.1, min(1.1, player.pitch + look * 1.6 * dt))
        if k[pygame.K_HOME]:
            player.pitch += (0.0 - player.pitch) * min(1.0, dt * 9.0)
        fire = bool(k[pygame.K_LCTRL] or k[pygame.K_RCTRL] or pygame.mouse.get_pressed()[0])
        return fwd, side, run, fire

    def mouse_look(self, player, dx: int, dy: int):
        player.yaw += dx * self.sens
        if self.freelook:
            player.pitch = max(-1.1, min(1.1, player.pitch - dy * self.sens))
