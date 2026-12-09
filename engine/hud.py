"""
Forsaken Kingdom - MBSE Dark-Fantasy Exploration HUD, Minimap & Chasm Death Overlay.
No gameplay mechanics yet; weapons are on-screen presentation only. Clean studio-grade navigation HUD.
"""
from __future__ import annotations
import math
import pygame


class ExplorationHUD:
    def __init__(self, width: int, height: int, level_data: dict):
        self.width = width
        self.height = height
        self.zones = level_data.get("zones", [])
        self.surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self.font_title = pygame.font.SysFont("georgia,serif", 22, bold=True)
        self.font_sub = pygame.font.SysFont("consolas,monospace", 14)
        self.font_big = pygame.font.SysFont("georgia,serif", 42, bold=True)
        self.show_hud = True
        self.show_minimap = False
        self.toast_text = ""
        self.toast_timer = 0.0
        self.weapons = None

    def resize(self, width: int, height: int):
        self.width = max(1, width)
        self.height = max(1, height)
        self.surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

    def toast(self, msg: str, duration: float = 2.5):
        self.toast_text = msg
        self.toast_timer = duration

    def render(self, player, fps: float, mouse_locked: bool, dt: float) -> pygame.Surface:
        self.surface.fill((0, 0, 0, 0))
        if self.toast_timer > 0.0:
            self.toast_timer = max(0.0, self.toast_timer - dt)

        # Chasm plummet vignette / Death screen ALWAYS renders even if HUD is hidden
        if player.chasm_fade > 0.02 or player.dead:
            alpha = int(min(220, player.chasm_fade * 215))
            tint = (92, 10, 14, alpha) if player.dead else (16, 20, 32, int(alpha * 0.65))
            self.surface.fill(tint)
            if player.dead:
                t1 = self.font_big.render("CLAIMED BY THE FORSAKEN CHASM", True, (245, 192, 112))
                t2 = self.font_sub.render("Press [R] or [SPACE] to return to the Citadel Inner Yard...", True, (220, 212, 205))
                cx, cy = self.width // 2, self.height // 2
                self.surface.blit(t1, (cx - t1.get_width() // 2, cy - 36))
                self.surface.blit(t2, (cx - t2.get_width() // 2, cy + 20))
                return self.surface

        # First-person weapon (always visible, even with the HUD hidden)
        if self.weapons is not None and not player.dead:
            dim = max(0.25, 1.0 - player.chasm_fade * 0.9)
            self.weapons.draw(self.surface, self.width, self.height, player.bob_units, dim)

        if not self.show_hud:
            return self.surface

        # Subtle center crosshair dot for orientation
        cx, cy = self.width // 2, self.height // 2
        pygame.draw.circle(self.surface, (238, 204, 130, 150), (cx, cy), 3, 1)

        # Top-Left MBSE Gilded Landmark Plaque
        panel = pygame.Rect(20, 18, 430, 66)
        pygame.draw.rect(self.surface, (14, 15, 22, 190), panel, border_radius=6)
        pygame.draw.rect(self.surface, (186, 142, 62, 220), panel, width=2, border_radius=6)
        zt = self.font_title.render(player.current_zone, True, (244, 214, 142))
        zs = self.font_sub.render(player.current_subtitle[:52], True, (186, 192, 210))
        self.surface.blit(zt, (34, 26))
        self.surface.blit(zs, (34, 56))

        # Top-Right Telemetry (Compass, Elevation, FPS)
        deg = int((math.degrees(player.yaw) % 360 + 360) % 360)
        dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        cardinal = dirs[((deg + 22) // 45) % 8]
        info = f"{cardinal} ({deg:03d}°) | XYZ {player.x:+.1f}, {player.y:+.1f}, {player.z:+.1f} | {fps:4.0f} FPS"
        rt = self.font_sub.render(info, True, (212, 216, 228))
        rbox = pygame.Rect(self.width - rt.get_width() - 40, 18, rt.get_width() + 24, 34)
        pygame.draw.rect(self.surface, (14, 15, 22, 180), rbox, border_radius=5)
        pygame.draw.rect(self.surface, (124, 102, 64, 180), rbox, width=1, border_radius=5)
        self.surface.blit(rt, (rbox.x + 12, rbox.y + 9))

        # Bottom Controls Bar
        hint = (
            "[ARROWS/WASD] Move+Turn  [SHIFT] Run  [ALT/,/.] Strafe  [CTRL/LMB] Fire  [1-3] Weapon  "
            "[SPACE] Use  [TAB] Map  [PgUp/PgDn/Home] Look  [F1-F10] Warp  [H] HUD  [ESC] Release Mouse"
        )
        if not mouse_locked:
            hint = "CLICK VIEWPORT TO LOCK MOUSE LOOK   |   " + hint
        ht = self.font_sub.render(hint, True, (206, 208, 220))
        hbox = pygame.Rect(20, self.height - 38, min(self.width - 40, ht.get_width() + 24), 26)
        pygame.draw.rect(self.surface, (12, 13, 20, 175), hbox, border_radius=4)
        self.surface.blit(ht, (hbox.x + 12, hbox.y + 5))

        # Toast message (e.g., screenshot saved / viewpoint jumped)
        if self.toast_timer > 0.0 and self.toast_text:
            tt = self.font_sub.render(self.toast_text, True, (250, 220, 140))
            tbox = pygame.Rect(cx - tt.get_width() // 2 - 14, 96, tt.get_width() + 28, 30)
            pygame.draw.rect(self.surface, (20, 18, 28, 215), tbox, border_radius=5)
            pygame.draw.rect(self.surface, (198, 154, 68, 220), tbox, width=1, border_radius=5)
            self.surface.blit(tt, (tbox.x + 14, tbox.y + 7))

        # Optional Architectural Minimap Overlay [M] / [TAB]
        if self.show_minimap:
            msz = 240
            mx, my = self.width - msz - 20, 64
            pygame.draw.rect(self.surface, (11, 13, 22, 215), (mx, my, msz, msz), border_radius=6)
            pygame.draw.rect(self.surface, (186, 142, 62, 220), (mx, my, msz, msz), width=2, border_radius=6)
            kcols = {
                "tower": (90, 165, 250, 200),
                "temple": (235, 168, 68, 200),
                "courtyard": (125, 210, 145, 200),
                "dungeon": (195, 115, 240, 200),
            }
            for z in self.zones:
                if z["kind"] == "bridge":
                    continue
                b = z["bounds"]
                x0 = mx + int((b[0] + 64) / 128.0 * (msz - 16) + 8)
                z0 = my + int((b[2] + 72) / 136.0 * (msz - 16) + 8)
                x1 = mx + int((b[3] + 64) / 128.0 * (msz - 16) + 8)
                z1 = my + int((b[5] + 72) / 136.0 * (msz - 16) + 8)
                pygame.draw.rect(self.surface, kcols.get(z["kind"], (160, 160, 180, 180)),
                                 (x0, z0, max(4, x1 - x0), max(4, z1 - z0)), width=2)
            px = mx + int((player.x + 64) / 128.0 * (msz - 16) + 8)
            pz = my + int((player.z + 72) / 136.0 * (msz - 16) + 8)
            lx = px + int(math.sin(player.yaw) * 14)
            lz = pz - int(math.cos(player.yaw) * 14)
            pygame.draw.line(self.surface, (120, 255, 160, 255), (px, pz), (lx, lz), 2)
            pygame.draw.circle(self.surface, (255, 240, 120, 255), (px, pz), 4)

        return self.surface
