"""
Forsaken Kingdom - MBSE Dark-Fantasy Exploration HUD, Minimap & Chasm Death Overlay (v0.00.00.00.4).
Uses pre-rendered sculpted PBR Gothic UI assets (`assets/ui/*.png`: beveled obsidian & antique-gold
filigree plaques, compass telemetry bezel, minimap frame, notification banner & Gothic crosshair reticle).
"""
from __future__ import annotations
import math, os
import pygame

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UI_DIR = os.path.join(ROOT, "assets", "ui")


class ExplorationHUD:
    def __init__(self, width: int, height: int, level_data: dict, ui_dir: str | None = None):
        self.width = width
        self.height = height
        self.zones = level_data.get("zones", [])
        self.surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self.font_title = pygame.font.SysFont("georgia,serif", 21, bold=True)
        self.font_sub = pygame.font.SysFont("consolas,monospace", 13)
        self.font_big = pygame.font.SysFont("georgia,serif", 42, bold=True)
        self.show_hud = True
        self.show_minimap = False
        self.toast_text = ""
        self.toast_timer = 0.0
        self.weapons = None
        self.ui: dict[str, pygame.Surface] = {}
        self._load_ui_assets(ui_dir or UI_DIR)

    def _load_ui_assets(self, d: str):
        for key in ("ui_zone_plaque", "ui_telemetry_bar", "ui_controls_strip",
                    "ui_minimap_frame", "ui_toast_banner", "ui_crosshair", "ui_vitality_frame"):
            p = os.path.join(d, f"{key}.png")
            if os.path.exists(p):
                try:
                    self.ui[key] = pygame.image.load(p).convert_alpha()
                except Exception:
                    self.ui[key] = pygame.image.load(p)

    def resize(self, width: int, height: int):
        self.width = max(1, width)
        self.height = max(1, height)
        self.surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

    hurt = 0.0
    hit = 0.0

    def _draw_vitality(self, player):
        """Gothic vitality gauge: crimson liquid behind the pre-rendered ornate frame (assets/ui/ui_vitality_frame.png)."""
        hp = max(0.0, min(100.0, getattr(player, "health", 100.0))) / 100.0
        fr = self.ui.get("ui_vitality_frame")
        if self.hurt > 0.0:
            a = int(min(120, self.hurt * 260))
            v = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            for i in range(10):
                pygame.draw.rect(v, (150, 8, 12, int(a * (1 - i / 10) * 0.55)), (i * 6, i * 6, self.width - i * 12, self.height - i * 12), width=6)
            self.surface.blit(v, (0, 0))
        if fr is None:
            return
        x, y = 18, self.height - fr.get_height() - 16
        fw, fh = fr.get_size()
        wx0, wy0, wx1, wy1 = int(fw * 0.115), int(fh * 0.30), int(fw * 0.955), int(fh * 0.70)
        bar = pygame.Rect(x + wx0, y + wy0, int((wx1 - wx0) * hp), wy1 - wy0)
        pygame.draw.rect(self.surface, (24, 6, 8, 235), (x + wx0, y + wy0, wx1 - wx0, wy1 - wy0))
        if bar.width > 0:
            col = (176, 22, 30) if hp > 0.3 else (226, 60, 22)
            pygame.draw.rect(self.surface, col + (245,), bar)
            pygame.draw.rect(self.surface, (255, 120, 96, 120), (bar.x, bar.y, bar.width, max(2, bar.height // 3)))
        self.surface.blit(fr, (x, y))
        if self.hit > 0.0:
            cx, cy = self.width // 2, self.height // 2
            for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                pygame.draw.line(self.surface, (255, 232, 150, 235), (cx + dx * 8, cy + dy * 8), (cx + dx * 16, cy + dy * 16), 3)

    def toast(self, msg: str, duration: float = 2.5):
        self.toast_text = msg
        self.toast_timer = duration

    def _blit_shadow_text(self, font, text: str, col, x: int, y: int):
        sh = font.render(text, True, (8, 8, 12))
        fg = font.render(text, True, col)
        self.surface.blit(sh, (x + 1, y + 2))
        self.surface.blit(fg, (x, y))
        return fg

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
                cx, cy = self.width // 2, self.height // 2
                title_txt = "SLAIN BY THE FORSAKEN" if getattr(player, "slain", False) else "CLAIMED BY THE FORSAKEN CHASM"
                t1 = self.font_big.render(title_txt, True, (245, 192, 112))
                t2 = self.font_sub.render("Press [R] or [SPACE] to return to the Citadel Inner Yard...", True, (220, 212, 205))
                self.surface.blit(self.font_big.render(title_txt, True, (18, 6, 8)), (cx - t1.get_width() // 2 + 2, cy - 34))
                self.surface.blit(t1, (cx - t1.get_width() // 2, cy - 36))
                self.surface.blit(t2, (cx - t2.get_width() // 2, cy + 20))
                return self.surface

        # First-person weapon (when HUD-drawn; GL path draws weapon separately via WorldRenderer.draw_weapon)
        if self.weapons is not None and not player.dead:
            dim = max(0.25, 1.0 - player.chasm_fade * 0.9)
            self.weapons.draw(self.surface, self.width, self.height, player.bob_units, dim)

        if not self.show_hud:
            return self.surface

        # Sculpted Gothic Golden Crosshair Reticle
        cx, cy = self.width // 2, self.height // 2
        if "ui_crosshair" in self.ui:
            xh = self.ui["ui_crosshair"]
            self.surface.blit(xh, (cx - xh.get_width() // 2, cy - xh.get_height() // 2))
        else:
            pygame.draw.circle(self.surface, (238, 204, 130, 150), (cx, cy), 3, 1)

        # Top-Left MBSE Sculpted Obsidian & Gold Landmark Plaque
        if "ui_zone_plaque" in self.ui:
            self.surface.blit(self.ui["ui_zone_plaque"], (14, 12))
        else:
            panel = pygame.Rect(20, 18, 430, 66)
            pygame.draw.rect(self.surface, (14, 15, 22, 190), panel, border_radius=6)
            pygame.draw.rect(self.surface, (186, 142, 62, 220), panel, width=2, border_radius=6)
        self._blit_shadow_text(self.font_title, player.current_zone[:36], (246, 216, 142), 38, 28)
        self._blit_shadow_text(self.font_sub, player.current_subtitle[:50], (192, 198, 218), 38, 57)

        # Top-Right Forged Telemetry Bezel (Compass, Coordinates, FPS)
        deg = int((math.degrees(player.yaw) % 360 + 360) % 360)
        dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        cardinal = dirs[((deg + 22) // 45) % 8]
        info = f"{cardinal} ({deg:03d}°) | XYZ {player.x:+.1f},{player.y:+.1f},{player.z:+.1f} | {fps:4.0f} FPS"
        if "ui_telemetry_bar" in self.ui:
            tb = self.ui["ui_telemetry_bar"]
            tx = self.width - tb.get_width() - 14
            self.surface.blit(tb, (tx, 14))
            rt = self.font_sub.render(info, True, (226, 228, 238))
            self._blit_shadow_text(self.font_sub, info, (226, 228, 238), tx + (tb.get_width() - rt.get_width()) // 2, 33)
        else:
            rt = self.font_sub.render(info, True, (212, 216, 228))
            rbox = pygame.Rect(self.width - rt.get_width() - 40, 18, rt.get_width() + 24, 34)
            pygame.draw.rect(self.surface, (14, 15, 22, 180), rbox, border_radius=5)
            self.surface.blit(rt, (rbox.x + 12, rbox.y + 9))

        # Bottom Ornate Gothic Controls Ribbon
        hint = (
            "[ARROWS/WASD] Move+Turn  [SHIFT] Run  [ALT/,/.] Strafe  [CTRL/LMB] Fire  [1-3] Weapon  "
            "[SPACE] Use  [TAB] Map  [PgUp/PgDn] Look  [F1-F10] Warp  [H] HUD  [ESC] Mouse"
        )
        if not mouse_locked:
            hint = "CLICK VIEWPORT TO LOCK MOUSE   |   " + hint
        if "ui_controls_strip" in self.ui:
            cs = self.ui["ui_controls_strip"]
            sw = min(self.width - 28, cs.get_width())
            bar = cs if sw == cs.get_width() else pygame.transform.smoothscale(cs, (sw, cs.get_height()))
            bx = (self.width - bar.get_width()) // 2
            by = self.height - bar.get_height() - 10
            self.surface.blit(bar, (bx, by))
            ht = self.font_sub.render(hint, True, (214, 216, 228))
            self._blit_shadow_text(self.font_sub, hint, (214, 216, 228), max(bx + 18, (self.width - ht.get_width()) // 2), by + 13)
        else:
            ht = self.font_sub.render(hint, True, (206, 208, 220))
            hbox = pygame.Rect(20, self.height - 38, min(self.width - 40, ht.get_width() + 24), 26)
            pygame.draw.rect(self.surface, (12, 13, 20, 175), hbox, border_radius=4)
            self.surface.blit(ht, (hbox.x + 12, hbox.y + 5))

        # Toast notification banner
        if self.toast_timer > 0.0 and self.toast_text:
            if "ui_toast_banner" in self.ui:
                bn = self.ui["ui_toast_banner"]
                bx = cx - bn.get_width() // 2
                self.surface.blit(bn, (bx, 96))
                tt = self.font_sub.render(self.toast_text, True, (250, 224, 146))
                self._blit_shadow_text(self.font_sub, self.toast_text, (250, 224, 146), cx - tt.get_width() // 2, 115)
            else:
                tt = self.font_sub.render(self.toast_text, True, (250, 220, 140))
                tbox = pygame.Rect(cx - tt.get_width() // 2 - 14, 96, tt.get_width() + 28, 30)
                pygame.draw.rect(self.surface, (20, 18, 28, 215), tbox, border_radius=5)
                self.surface.blit(tt, (tbox.x + 14, tbox.y + 7))

        self._draw_vitality(player)
        # Sculpted Gothic Architectural Minimap Overlay [M] / [TAB]
        if self.show_minimap:
            if "ui_minimap_frame" in self.ui:
                mf = self.ui["ui_minimap_frame"]
                msz = mf.get_width()
                mx, my = self.width - msz - 14, 70
                self.surface.blit(mf, (mx, my))
                pad = 24
            else:
                msz = 240
                mx, my = self.width - msz - 20, 64
                pygame.draw.rect(self.surface, (11, 13, 22, 215), (mx, my, msz, msz), border_radius=6)
                pygame.draw.rect(self.surface, (186, 142, 62, 220), (mx, my, msz, msz), width=2, border_radius=6)
                pad = 10
            inner = msz - pad * 2
            kcols = {
                "tower": (90, 165, 250, 210),
                "temple": (235, 168, 68, 210),
                "courtyard": (125, 210, 145, 210),
                "dungeon": (195, 115, 240, 210),
            }
            for z in self.zones:
                if z["kind"] == "bridge":
                    continue
                b = z["bounds"]
                x0 = mx + pad + int((b[0] + 64) / 128.0 * inner)
                z0 = my + pad + int((b[2] + 72) / 146.0 * inner)
                x1 = mx + pad + int((b[3] + 64) / 128.0 * inner)
                z1 = my + pad + int((b[5] + 72) / 146.0 * inner)
                pygame.draw.rect(self.surface, kcols.get(z["kind"], (160, 160, 180, 180)),
                                 (x0, z0, max(4, x1 - x0), max(4, z1 - z0)), width=2)
            px = mx + pad + int((player.x + 64) / 128.0 * inner)
            pz = my + pad + int((player.z + 72) / 146.0 * inner)
            lx = px + int(math.sin(player.yaw) * 14)
            lz = pz - int(math.cos(player.yaw) * 14)
            pygame.draw.line(self.surface, (120, 255, 160, 255), (px, pz), (lx, lz), 2)
            pygame.draw.circle(self.surface, (255, 240, 120, 255), (px, pz), 4)

        return self.surface
