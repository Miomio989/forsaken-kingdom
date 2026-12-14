"""QA for the v0.00.00.00.6 bestiary: sheet geometry vs metadata, frame budgets, keyframe sampler, data-driven runtime.
Run:  python tests/test_enemies.py"""
import json, math, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
from PIL import Image
from engine.enemies import EnemyManager, PROJ, Projectile, STATE_DORMANT, STATE_WAKE, STATE_CHASE, STATE_ATTACK

SPR = os.path.join(ROOT, "assets", "sprites")
META = json.load(open(os.path.join(SPR, "enemies", "enemies.json")))


def test_roster_and_frame_budget():
    assert len(META) >= 8, "bestiary must have 8 enemies"
    for name, m in META.items():
        for anim, a in m["anims"].items():
            assert a["frames"] <= 32, f"{name}/{anim} exceeds the 32-frame ceiling"
        assert m["anims"]["walk"]["frames"] == 16, f"{name} walk must be a 16-frame loop"
        assert m["anims"]["attack"]["frames"] >= 12 and m["anims"]["death"]["frames"] >= 12
        assert 0.0 < m["anims"]["attack"]["release"] < 1.0, "attack needs a release fraction"


def test_sheet_geometry():
    for name, m in META.items():
        W, H = m["frame_w"], m["frame_h"]
        for anim, a in m["anims"].items():
            im = Image.open(os.path.join(SPR, "enemies", a["file"]))
            cols = a["frames"] if a["layout"] == "strip" else a["angles"]
            rows = 1 if a["layout"] == "strip" else a["frames"]
            assert im.size == (W * cols, H * rows), f"{name}/{anim}: sheet {im.size} != {(W * cols, H * rows)}"
            assert max(W, H) <= 1200, "single frame must stay within every GPU texture limit"


def test_no_hard_clipping():
    """A hard cut shows as (near-)opaque pixels on the canvas border; faint bloom is fine."""
    for name, m in META.items():
        W, H = m["frame_w"], m["frame_h"]
        a = m["anims"]["walk"]; im = np.asarray(Image.open(os.path.join(SPR, "enemies", a["file"])).convert("RGBA"))
        for k in (0, 5, 10, 15):
            for ang in (0, 2, 4):
                fr = im[k * H:(k + 1) * H, ang * W:(ang + 1) * W, 3]
                border = np.concatenate([fr[0], fr[-1], fr[:, 0], fr[:, -1]])
                assert border.max() < 200, f"{name} walk k{k} a{ang}: opaque pixels on the canvas border (clipped)"


def test_mirrored_views():
    for name, m in META.items():
        a = m["anims"]["walk"]; W, H = m["frame_w"], m["frame_h"]
        im = np.asarray(Image.open(os.path.join(SPR, "enemies", a["file"])).convert("RGBA"))
        f = lambda ang: im[3 * H:4 * H, ang * W:(ang + 1) * W]
        assert np.array_equal(f(7), f(1)[:, ::-1]) and np.array_equal(f(5), f(3)[:, ::-1]), f"{name}: views 5-7 must mirror 3-1"


def test_keyframe_sampler():
    from rigkit import ky, ku
    keys = [0.0, 1.0, 0.5, 0.25]
    v = [ky(keys, k, 12) for k in range(12)]
    assert abs(v[0] - 0.0) < 1e-9 and abs(v[-1] - 0.25) < 1e-9 and max(v) <= 1.0 + 1e-9 and min(v) >= -1e-9, "overshoot must be clamped"
    d = ky([dict(a=(0.0, 1.0), b=np.zeros(3)), dict(a=(1.0, 3.0), b=np.ones(3))], 6, 13)
    assert abs(d["a"][1] - 2.0) < 1e-9 and np.allclose(d["b"], 0.5), "dict / tuple / ndarray keys interpolate recursively"
    assert abs(ku(11, 12, 4) - 3.0) < 1e-9


class _P:
    x = z = 0.0; y = 0.0; dead = False; health = 100.0; yaw = 0.0


def _mgr(kind, dist=6.0):
    lvl = dict(colliders=[[-80, -2.0, -80, 80, 0.0, 80]], enemies=[])
    mgr = EnemyManager(lvl, SPR, spawns=[dict(type=kind, x=0.0, y=0.0, z=-dist, yaw=0.0)])
    return mgr, _P()


def test_runtime_frames_follow_metadata():
    mgr, pl = _mgr("iron_reaver", 9.0)
    e = mgr.enemies[0]
    for _ in range(400):
        mgr.update(pl, 1 / 35)
        assert 0 <= e.frame < e.m["anims"][e.anim]["frames"], (e.anim, e.frame)
    e.state = STATE_ATTACK; e.anim = "attack"; e.t = 0.0; e.fired = False
    at = e.m["anims"]["attack"]; rel_t = int(at["frames"] * at["release"]) / at["fps"]
    t = 0.0; fired_at = None
    while t < 2.0:
        mgr.update(pl, 1 / 35); t += 1 / 35
        if e.fired and fired_at is None:
            fired_at = t
    assert fired_at is not None and abs(fired_at - rel_t) < 0.12, (fired_at, rel_t)


def test_crimson_axe_homes_on_player():
    assert PROJ["crimson_axe"]["homing"]
    mgr, pl = _mgr("crimson_reaver", 12.0)
    mgr.projectiles.clear()
    mgr.projectiles.append(Projectile("crimson_axe", np.array([0.0, 1.5, -10.0]), np.array([8.0, 0.0, 0.0]), 20.0, "crimson_axe"))
    best = 1e9
    for _ in range(35 * 3):
        mgr._update_projectiles(pl, 1 / 35)
        if not mgr.projectiles:
            break
        d = mgr.projectiles[0].p - np.array([0.0, 1.1, 0.0]); best = min(best, float(np.hypot(d[0], d[2])))
    assert pl.health < 100.0 or best < 2.5, f"homing axe must curve onto the player (closest {best:.2f} m)"
    assert META["crimson_reaver"].get("burst", 1) == 2, "elite throws a pair of axes"


def test_dormant_gargoyle_wakes_and_rises():
    mgr, pl = _mgr("ember_gargoyle", 30.0)
    e = mgr.enemies[0]
    assert e.m.get("dormant") and e.state == STATE_DORMANT and e.lift == 0.0 and abs(e.y0 - e.y) < 1e-9
    for _ in range(35):
        mgr.update(pl, 1 / 35)
    assert e.state == STATE_DORMANT, "statue must stay asleep while the player is far away"
    e.z = -4.0
    for _ in range(3):
        mgr.update(pl, 1 / 35)
    assert e.state == STATE_WAKE
    nf = e.m["anims"]["wake"]["frames"]; seen = set()
    for _ in range(35 * 3):
        mgr.update(pl, 1 / 35); seen.add(e.frame)
    assert e.state != STATE_WAKE and nf - 1 in seen, "wake strip must play to its last frame"
    for _ in range(35):
        mgr.update(pl, 1 / 35)
    assert e.lift >= 0.99 and e.y0 > e.y + 0.3, "flier rises to hover height after waking"


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            try:
                f(); print("PASS", n)
            except Exception as ex:
                fails += 1; print("FAIL", n, "->", repr(ex)[:300])
    print("ALL PASSED" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
