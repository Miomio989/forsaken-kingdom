#!/usr/bin/env python3
"""
Forsaken Kingdom (v0.00.00.00.1) - Main Executable Entry Point.
Moonlight Blades Shine Entertainment (MBSE).

First-person 3D exploration prototype of Level 01: "Citadel of the Forsaken Chasm".
Target resolution: 1366x768 | Python 3.10+ | PyGame + PyOpenGL.
Run:
    python fkingdom.py
    python fkingdom.py --verify   (headless integrity & physics check)
"""
from __future__ import annotations
import argparse, json, math, os, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "level_01.json")
TEX_DIR = os.path.join(ROOT, "assets", "textures")
PREV_DIR = os.path.join(ROOT, "visual-preview")

from engine.physics import PhysicsWorld


def load_level() -> dict:
    if not os.path.exists(DATA_PATH):
        print("Compiled level data missing; building Level 01 from engine/level_builder.py...")
        from engine.level_builder import main as build_level
        build_level()
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_headless_verify() -> int:
    """Verify assets, level mesh integrity, stair climbing, collision & chasm fall death."""
    level = load_level()
    meta = level["meta"]
    batches = level["batches"]

    # 1. Verify every referenced texture + skybox exists on disk
    missing = []
    sky_p = os.path.join(TEX_DIR, f"{meta['skybox']}.png")
    if not os.path.exists(sky_p):
        missing.append(meta["skybox"])
    for tname in batches.keys():
        if not os.path.exists(os.path.join(TEX_DIR, f"{tname}.png")):
            missing.append(tname)
    assert not missing, f"Missing textures: {missing}"

    # 2. Verify physics world: walk forward across Grand North Viaduct & climb Cathedral stairs
    world = PhysicsWorld(level)
    p = world.create_player()
    assert p.current_zone == "Citadel Inner Yard", f"Unexpected spawn zone: {p.current_zone}"
    for _ in range(260):
        world.step(p, 1.0 / 60.0, move_fwd=1.0, sprint=True)
    assert p.z < -28.0 and p.y >= 1.5, f"Expected to cross viaduct & climb Cathedral stairs, got z={p.z:.2f}, y={p.y:.2f}"
    assert "Cathedral" in p.current_zone, f"Expected Cathedral zone, got {p.current_zone}"

    # 3. Verify bottomless chasm fall triggers death & respawn
    p.x, p.y, p.z = 26.0, 0.0, -18.0  # Open abyss between Courtyard and Tower 2
    p.on_ground = False
    fell_dead = False
    for _ in range(220):
        world.step(p, 1.0 / 60.0)
        if p.dead:
            fell_dead = True
            break
    assert fell_dead, f"Expected chasm death, player ended at y={p.y:.2f}"
    # Verify automatic respawn after death timer
    for _ in range(180):
        world.step(p, 1.0 / 60.0)
    assert not p.dead and abs(p.z - 10.5) < 0.5, "Expected smooth auto-respawn at Citadel Inner Yard"

    print(f"VERIFY OK | {meta['title']}")
    print(f"  Triangles : {meta['triangle_count']} across {meta['texture_count']} textures (all present)")
    print(f"  Colliders : {meta['collider_count']} | Landmarks: {len(level['zones'])}")
    print("  Physics   : Viaduct walk, Cathedral stair ascent, Chasm lethal fall & Respawn PASSED.")
    return 0


def run_game(width: int = 1366, height: int = 768, fullscreen: bool = False):
    import pygame
    from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE, FULLSCREEN
    from engine.renderer import WorldRenderer
    from engine.hud import ExplorationHUD

    level = load_level()
    world = PhysicsWorld(level)
    player = world.create_player()

    pygame.init()
    pygame.display.set_caption("Forsaken Kingdom (v0.00.00.00.1) - MBSE")
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)

    flags = DOUBLEBUF | OPENGL | (FULLSCREEN if fullscreen else RESIZABLE)
    pygame.display.set_mode((width, height), flags)

    renderer = WorldRenderer(level, TEX_DIR, width, height)
    renderer.init_gl()
    hud = ExplorationHUD(width, height, level)

    mouse_locked = True
    pygame.event.set_grab(True)
    pygame.mouse.set_visible(False)
    pygame.mouse.get_rel()

    clock = pygame.time.Clock()
    running = True
    sensitivity = 0.0024

    while running:
        dt = clock.tick(120) / 1000.0
        jump_pressed = False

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
            elif ev.type == pygame.MOUSEMOTION and mouse_locked and not player.dead:
                dx, dy = ev.rel
                player.yaw += dx * sensitivity
                player.pitch = max(-1.38, min(1.38, player.pitch - dy * sensitivity))
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if mouse_locked:
                        mouse_locked = False
                        pygame.event.set_grab(False)
                        pygame.mouse.set_visible(True)
                    else:
                        running = False
                elif ev.key == pygame.K_SPACE:
                    if player.dead:
                        world.respawn(player)
                    else:
                        jump_pressed = True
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
                    outp = os.path.join(PREV_DIR, fname)
                    renderer.capture_screenshot(outp)
                    hud.toast(f"Saved screenshot -> visual-preview/{fname}")
                elif pygame.K_1 <= ev.key <= pygame.K_9:
                    idx = ev.key - pygame.K_1
                    if idx < len(world.zones):
                        world.teleport_to_zone(player, idx)
                        hud.toast(f"Viewpoint {idx + 1}: {player.current_zone}")
                elif ev.key == pygame.K_0:
                    if len(world.zones) >= 10:
                        world.teleport_to_zone(player, 9)
                        hud.toast(f"Viewpoint 10: {player.current_zone}")

        keys = pygame.key.get_pressed()
        move_fwd = (1.0 if keys[pygame.K_w] or keys[pygame.K_UP] else 0.0) - (1.0 if keys[pygame.K_s] or keys[pygame.K_DOWN] else 0.0)
        move_right = (1.0 if keys[pygame.K_d] else 0.0) - (1.0 if keys[pygame.K_a] else 0.0)
        # Keyboard turn fallback with Left/Right arrows or Q/E
        turn = (1.0 if keys[pygame.K_RIGHT] or keys[pygame.K_e] else 0.0) - (1.0 if keys[pygame.K_LEFT] or keys[pygame.K_q] else 0.0)
        if turn != 0.0 and not player.dead:
            player.yaw += turn * 2.0 * dt
        sprint = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
        crouch = bool(keys[pygame.K_c] or keys[pygame.K_LCTRL])

        world.step(player, dt, move_fwd=move_fwd, move_right=move_right,
                   sprint=sprint, jump=jump_pressed, crouch=crouch)

        renderer.render_world(player, dt)
        hud_surf = hud.render(player, clock.get_fps(), mouse_locked, dt)
        renderer.render_hud_surface(hud_surf)
        pygame.display.flip()

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Forsaken Kingdom - MBSE 3D First-Person Prototype")
    parser.add_argument("--verify", action="store_true", help="Run headless asset & physics verification")
    parser.add_argument("--width", type=int, default=1366)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args()

    if args.verify:
        sys.exit(run_headless_verify())
    run_game(width=args.width, height=args.height, fullscreen=args.fullscreen)


if __name__ == "__main__":
    main()
