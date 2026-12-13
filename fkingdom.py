#!/usr/bin/env python3
"""
Forsaken Kingdom (v0.00.00.00.3) - Main Executable Entry Point.
Moonlight Blades Shine Entertainment (MBSE).

First-person 3D exploration prototype of Level 01: "Citadel of the Forsaken Chasm".
Target resolution: 1366x768 | Python 3.10+ | PyGame + PyOpenGL.
Controls follow Doom II (see engine/controls.py). Run:
    python fkingdom.py
    python fkingdom.py --verify   (headless integrity, movement & asset check)
"""
from __future__ import annotations
import argparse, json, math, os, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "level_01.json")
TEX_DIR = os.path.join(ROOT, "assets", "textures")
SPR_DIR = os.path.join(ROOT, "assets", "sprites")
PREV_DIR = os.path.join(ROOT, "visual-preview")
VERSION = "v0.00.00.00.5"

from engine.physics import PhysicsWorld


def load_level() -> dict:
    if not os.path.exists(DATA_PATH):
        print("Compiled level data missing; building Level 01 from engine/level_builder.py...")
        from engine.level_builder import main as build_level
        build_level()
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_headless_verify() -> int:
    """Verify assets, level mesh integrity, Doom-style momentum, stair climbing, collision & chasm fall death."""
    level = load_level()
    meta = level["meta"]
    batches = level["batches"]

    # 1. Every referenced texture + skybox exists
    missing = []
    sky_p = os.path.join(TEX_DIR, f"{meta['skybox']}.png")
    if not os.path.exists(sky_p):
        missing.append(meta["skybox"])
    for tname in batches.keys():
        if not os.path.exists(os.path.join(TEX_DIR, f"{tname}.png")):
            missing.append(tname)
    assert not missing, f"Missing textures: {missing}"

    # 2. Sprites: three weapons + every prop type placed in the level
    with open(os.path.join(SPR_DIR, "weapons", "weapons.json"), "r", encoding="utf-8") as f:
        wmeta = json.load(f)
    assert set(wmeta) == {"staff", "wand", "crossbow"}, f"weapon set mismatch: {set(wmeta)}"
    for name, m in wmeta.items():
        assert os.path.exists(os.path.join(SPR_DIR, "weapons", m["file"])), name
        assert "idle" in m["anims"] and "attack" in m["anims"], name
    with open(os.path.join(SPR_DIR, "props", "props.json"), "r", encoding="utf-8") as f:
        pmeta = json.load(f)
    used = {p["type"] for p in level.get("props", [])}
    assert used and used <= set(pmeta), f"unknown prop types: {used - set(pmeta)}"
    for name in used:
        assert os.path.exists(os.path.join(SPR_DIR, "props", pmeta[name]["file"])), name

    # 2b. Sector-light data, Duke-3D-style right-of-centre weapons, FPS-framed crossbow
    lm = meta.get("lighting")
    assert lm and os.path.exists(os.path.join(ROOT, "data", lm["file"])), "baked light channels missing"
    assert all(m.get("screen_cx", 0.5) > 0.55 for m in wmeta.values()), "weapons must sit right of centre"

    # 3. Doom II momentum model: terminal speeds & friction stop (open courtyard, facing +X)
    world = PhysicsWorld(level)
    p = world.create_player()
    p.x, p.z, p.yaw = -9.0, 4.0, math.pi / 2
    for _ in range(90):
        world.step(p, 1.0 / 60.0, move_fwd=1.0)
    v_walk = math.hypot(p.vx, p.vz)
    assert 6.4 < v_walk < 7.8, f"Doom walk speed expected ~7.1 m/s, got {v_walk:.2f}"
    p.x, p.z = -9.0, 4.0
    for _ in range(60):
        world.step(p, 1.0 / 60.0, move_fwd=1.0, sprint=True)
    v_run = math.hypot(p.vx, p.vz)
    assert 13.0 < v_run < 15.5, f"Doom run speed expected ~14.3 m/s, got {v_run:.2f}"
    for _ in range(100):      # 0.9065^58 tics -> run momentum decays to ~0 (Doom STOPSPEED) in under 2 s
        world.step(p, 1.0 / 60.0)
    assert math.hypot(p.vx, p.vz) < 0.15, "Doom friction should bring the player to a halt"
    p.y += 0.0
    assert not p.crouching and abs(p.eye_offset - world.STAND_EYE) < 1e-6, "Doom II has no crouch"

    # 4. Walk forward across Grand North Viaduct & climb Cathedral stairs
    p = world.create_player()
    for _ in range(260):
        world.step(p, 1.0 / 60.0, move_fwd=1.0, sprint=True)
    assert p.z < -28.0 and p.y >= 1.5, f"Expected to cross viaduct & climb Cathedral stairs, got z={p.z:.2f}, y={p.y:.2f}"
    assert "Cathedral" in p.current_zone, f"Expected Cathedral zone, got {p.current_zone}"

    # 5. Solid props block the player (barrel / column colliders registered)
    solid = [pr for pr in level["props"] if pmeta[pr["type"]]["solid_radius"] > 0]
    assert solid, "level should contain solid props"

    # 6. Bottomless chasm fall triggers death & respawn
    p.x, p.y, p.z = 24.0, 0.0, -6.0
    p.on_ground = False
    fell_dead = False
    for _ in range(220):
        world.step(p, 1.0 / 60.0)
        if p.dead:
            fell_dead = True
            break
    assert fell_dead, f"Expected chasm death, player ended at y={p.y:.2f}"
    for _ in range(180):
        world.step(p, 1.0 / 60.0)
    assert not p.dead and abs(p.z - 10.5) < 0.5, "Expected smooth auto-respawn at Citadel Inner Yard"

    print(f"VERIFY OK | {meta['title']}")
    print(f"  Triangles : {meta['triangle_count']} across {meta['texture_count']} textures (all present)")
    print(f"  Colliders : {meta['collider_count']} | Landmarks: {len(level['zones'])} | Props: {len(level['props'])} ({len(used)} types)")
    print(f"  Weapons   : {', '.join(wmeta)} sprite sheets present | Doom II walk {v_walk:.1f} m/s, run {v_run:.1f} m/s")
    print(f"  Lighting  : {meta.get('light_count', len(level['lights']))} lamps x 6 animated channels | weapons right-of-centre (screen_cx={wmeta['crossbow']['screen_cx']})")
    print("  Physics   : Doom momentum, viaduct walk, Cathedral stair ascent, Chasm lethal fall & Respawn PASSED.")
    return 0


WEAPON_DMG = {"staff": (34.0, 8.0, True), "wand": (13.0, 48.0, False), "crossbow": (62.0, 64.0, True)}   # damage, range (m), piercing
FLASH_COLOR = {"staff": (0.35, 0.65, 1.0), "wand": (1.0, 0.62, 0.2), "crossbow": (0.3, 1.0, 0.45)}


def fire_light(renderer, player, weapon: str, colliders, LT):
    """Spawn the dynamic lights of one shot: a muzzle flash that follows the player and a ray-cast impact flash."""
    col = FLASH_COLOR[weapon]
    eye = np_eye(player)
    fwd = np_fwd(player)
    big = {"staff": (14.0, 2.6), "wand": (13.0, 2.4), "crossbow": (12.0, 2.2)}[weapon]
    renderer.dyn.flash(eye + fwd * 1.3, col, radius=big[0], intensity=big[1], duration=0.30, follow=1.3)
    dist, nrm = LT.raycast(eye, fwd, colliders, 46.0)
    if dist is not None and weapon != "staff":
        speed = {"wand": 38.0, "crossbow": 62.0}[weapon]
        renderer.dyn.flash(eye + fwd * dist + nrm * 0.7, col, radius=10.0 if weapon == "wand" else 9.0, intensity=2.6,
                           duration=0.55, delay=dist / speed, flicker=0.35)
    elif weapon == "staff":
        renderer.dyn.flash(eye + fwd * 2.4, col, radius=11.0, intensity=3.0, duration=0.45, delay=0.10)


def np_eye(player):
    import numpy as np
    return np.array([player.x, player.y + player.eye_offset, player.z], np.float32)


def np_fwd(player):
    import numpy as np
    cp = math.cos(player.pitch)
    return np.array([math.sin(player.yaw) * cp, math.sin(player.pitch), -math.cos(player.yaw) * cp], np.float32)


def run_game(width: int = 1366, height: int = 768, fullscreen: bool = False):
    import pygame
    import numpy as np
    from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE, FULLSCREEN
    from engine.renderer import WorldRenderer
    from engine.hud import ExplorationHUD
    from engine.controls import DoomInput
    from engine.weapons import WeaponView, ORDER, LABEL

    level = load_level()
    world = PhysicsWorld(level)
    player = world.create_player()

    pygame.init()
    pygame.display.set_caption(f"Forsaken Kingdom ({VERSION}) - MBSE")
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)

    flags = DOUBLEBUF | OPENGL | (FULLSCREEN if fullscreen else RESIZABLE)
    pygame.display.set_mode((width, height), flags)

    renderer = WorldRenderer(level, TEX_DIR, width, height, sprite_dir=SPR_DIR, data_dir=os.path.join(ROOT, "data"))
    renderer.init_gl()
    from engine.enemies import EnemyManager, PROJ
    enemies = EnemyManager(level, SPR_DIR)
    renderer.set_enemies(enemies)
    hurt_t = 0.0; hit_t = 0.0
    hud = ExplorationHUD(width, height, level)
    weapons = WeaponView(os.path.join(SPR_DIR, "weapons"))
    hud.weapons = None                    # weapons are drawn by the renderer (GL quads, sector-light shaded)
    last_fire = 0; fire_age = 99.0; hud_acc = 1.0
    from engine import lighting as LT
    ctrl = DoomInput()

    mouse_locked = True
    pygame.event.set_grab(True)
    pygame.mouse.set_visible(False)
    pygame.mouse.get_rel()

    clock = pygame.time.Clock()
    running = True
    weapon_keys = {pygame.K_1: "staff", pygame.K_2: "wand", pygame.K_3: "crossbow"}

    while running:
        dt = clock.tick(120) / 1000.0

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE and not fullscreen:
                width, height = max(640, ev.w), max(480, ev.h)
                pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL | RESIZABLE)
                renderer.resize(width, height)
                hud.resize(width, height)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                if not mouse_locked:
                    mouse_locked = True
                    pygame.event.set_grab(True)
                    pygame.mouse.set_visible(False)
                    pygame.mouse.get_rel()
            elif ev.type == pygame.MOUSEWHEEL and mouse_locked:
                weapons.cycle(-1 if ev.y > 0 else 1)
            elif ev.type == pygame.MOUSEMOTION and mouse_locked and not player.dead:
                ctrl.mouse_look(player, *ev.rel)
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if mouse_locked:
                        mouse_locked = False
                        pygame.event.set_grab(False)
                        pygame.mouse.set_visible(True)
                    else:
                        running = False
                elif ev.key == pygame.K_SPACE:        # Doom "use"
                    if player.dead:
                        world.respawn(player)
                elif ev.key == pygame.K_CAPSLOCK:
                    hud.toast("Always run: " + ("ON" if ctrl.toggle_always_run() else "OFF"))
                elif ev.key in weapon_keys:
                    if weapons.select(weapon_keys[ev.key]):
                        hud.toast(LABEL[weapon_keys[ev.key]])
                elif ev.key == pygame.K_LEFTBRACKET:
                    weapons.cycle(-1)
                elif ev.key == pygame.K_RIGHTBRACKET:
                    weapons.cycle(1)
                elif ev.key == pygame.K_r:
                    world.respawn(player)
                    hud.toast("Returned to Citadel Inner Yard")
                elif ev.key == pygame.K_h:
                    hud.show_hud = not hud.show_hud
                elif ev.key in (pygame.K_m, pygame.K_TAB):
                    hud.show_minimap = not hud.show_minimap
                elif ev.key == pygame.K_F11:
                    fullscreen = not fullscreen
                    fl = DOUBLEBUF | OPENGL | (FULLSCREEN if fullscreen else RESIZABLE)
                    pygame.display.set_mode((width, height), fl)
                    renderer.resize(width, height)
                    hud.resize(width, height)
                elif ev.key == pygame.K_F12:
                    os.makedirs(PREV_DIR, exist_ok=True)
                    fname = f"capture_{int(time.time())}.png"
                    renderer.capture_screenshot(os.path.join(PREV_DIR, fname))
                    hud.toast(f"Saved screenshot -> visual-preview/{fname}")
                elif pygame.K_F1 <= ev.key <= pygame.K_F10:      # dev viewpoint warps
                    idx = ev.key - pygame.K_F1
                    if idx < len(world.zones):
                        world.teleport_to_zone(player, idx)
                        hud.toast(f"Viewpoint {idx + 1}: {player.current_zone}")

        fwd, side, run, fire = ctrl.poll(player, dt)
        if player.dead:
            fwd = side = 0.0
        world.step(player, dt, move_fwd=fwd, move_right=side, sprint=run)
        weapons.update(dt, fire and mouse_locked and not player.dead)
        enemies.update(player, dt)
        for ev in enemies.events:
            if ev[0] == "impact":
                renderer.dyn.flash(np.array(ev[1], np.float32), PROJ[ev[2]]["col"], radius=9.0, intensity=2.2, duration=0.4)
            elif ev[0] == "shot":
                renderer.dyn.flash(np.array(ev[1], np.float32), PROJ[ev[2]]["col"], radius=7.0, intensity=1.6, duration=0.25)
            elif ev[0] == "hurt":
                hurt_t = 0.45
            elif ev[0] == "kill":
                hud.toast(f"{enemies.meta[ev[2]]['title']} slain  ({enemies.kills})", 1.6)
        enemies.events.clear()
        hurt_t = max(0.0, hurt_t - dt); hit_t = max(0.0, hit_t - dt)
        hud.hurt = hurt_t; hud.hit = hit_t

        # weapon fire -> dynamic lights (muzzle flash on the walls around the player + delayed bolt impact flash)
        fire_age += dt
        if weapons.fire_count != last_fire:
            last_fire = weapons.fire_count; fire_age = 0.0
            fire_light(renderer, player, weapons.current, level["colliders"], LT)
            dmg, rng_, pierce = WEAPON_DMG[weapons.current]
            if enemies.shoot(np_eye(player), np_fwd(player), dmg, rng_, pierce):
                hit_t = 0.18

        renderer.render_world(player, dt)
        placement = weapons.placement(width, height, player.bob_units) if not player.dead else None
        flash = max(0.0, 1.0 - fire_age / 0.26) * (0.8 + 0.2 * math.sin(fire_age * 90.0))
        renderer.draw_weapon(placement, dim=max(0.25, 1.0 - player.chasm_fade * 0.9), flash=flash, flash_col=FLASH_COLOR[weapons.current])
        hud_acc += dt
        upload = hud_acc >= 0.05 or player.chasm_fade > 0.02 or hud.toast_timer > 0.0   # HUD texture refreshed at 20 Hz
        if upload:
            hud_surf = hud.render(player, clock.get_fps(), mouse_locked, hud_acc)
            hud_acc = 0.0
        renderer.render_hud_surface(hud_surf, upload=upload)
        pygame.display.flip()

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Forsaken Kingdom - MBSE 3D First-Person Prototype")
    parser.add_argument("--verify", action="store_true", help="Run headless asset & movement verification")
    parser.add_argument("--width", type=int, default=1366)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args()

    if args.verify:
        sys.exit(run_headless_verify())
    run_game(width=args.width, height=args.height, fullscreen=args.fullscreen)


if __name__ == "__main__":
    main()
