"""QA for the v0.00.00.00.3 systems: sector lights, occlusion bake, culling, weapon framing, belvedere access.
Run:  python tests/test_lighting.py"""
import json, math, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from PIL import Image
from engine import lighting as LT
from engine.culling import ChunkedBatch
from engine.physics import PhysicsWorld


def test_styles_and_lightning():
    for name in LT.PATTERNS:
        v = [LT.pattern_value(name, t / 7.0) for t in range(400)]
        assert 0.0 <= min(v) and max(v) <= 2.2, name
        assert max(v) - min(v) > 0.2, f"{name} must animate"
    lt = LT.Lightning(7)
    f = [lt.flash(t / 20.0) for t in range(20 * 120)]
    assert max(f) > 0.6 and min(f) == 0.0 and sum(1 for x in f if x > 0.3) > 20, "storm needs several strikes per 2 minutes"


def test_occlusion_bake():
    pos = np.array([[4.0, 1.0, 0.0]], np.float32); nrm = np.array([[-1.0, 0, 0]], np.float32); ao = np.ones(1, np.float32)
    lamp = [{"pos": [0.0, 1.0, 0.0], "color": [1, 1, 1], "radius": 12.0, "intensity": 1.0, "style": "flame"}]
    open_ch = LT.bake_vertices(pos, nrm, ao, lamp, [[-30, -3, -30, -29, -2, -29]])
    wall = LT.bake_vertices(pos, nrm, ao, lamp, [[1.5, -3, -5, 2.0, 6, 5]])
    assert open_ch[LT.CH_FLAME].sum() > 0.2, "lamp must light an unobstructed vertex"
    assert wall[LT.CH_FLAME].sum() == 0.0, "a wall between lamp and vertex must cast a shadow"


def test_level_light_data():
    lv = json.load(open(os.path.join(ROOT, "data", "level_01.json")))
    lit = np.load(os.path.join(ROOT, "data", lv["meta"]["lighting"]["file"]))
    for tex, b in lv["batches"].items():
        n = len(b["vertices"]) // 3
        lc = lit[tex + "|lc"]
        assert lc.shape == (n, LT.NCH, 4), tex
        assert lit[tex + "|nrm"].shape == (n, 3), tex
    styles = {l["style"] for l in lv["lights"]}
    assert {"flame", "candle", "pulse", "storm"} <= styles, styles
    tot = {k: 0.0 for k in LT.CHANNELS}
    for tex in lv["batches"]:
        ch = LT.unpack_u8(lit[tex + "|lc"])
        for i, k in enumerate(LT.CHANNELS):
            tot[k] += float(ch[i].sum())
    assert all(v > 0 for v in tot.values()), tot


def test_culling_and_budget():
    lv = json.load(open(os.path.join(ROOT, "data", "level_01.json")))
    b = lv["batches"]["wall_stone_ashlar"]
    v = np.array(b["vertices"], np.float32).reshape(-1, 3)
    ch = ChunkedBatch(v)
    assert ch.count.sum() == len(v)
    eye = np.array([0, 1.75, 10.5], np.float32); up = np.array([0, 1, 0], np.float32)
    f, r = np.array([0, 0, -1], np.float32), np.array([1, 0, 0], np.float32)
    ahead = ch.visible_ranges(eye, f, ChunkedBatch.frustum_planes(f, r, up, 74, 16 / 9), 190)[1].sum()
    behind = ch.visible_ranges(eye, -f, ChunkedBatch.frustum_planes(-f, -r, up, 74, 16 / 9), 190)[1].sum()
    assert behind < 0.25 * len(v) and ahead < len(v), (ahead, behind, len(v))
    size = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(ROOT) if ".git" not in dp for fn in fns) / 2 ** 20
    assert size < 300, f"game folder {size:.1f} MB exceeds 300 MB"


def test_weapon_framing():
    meta = json.load(open(os.path.join(ROOT, "assets", "sprites", "weapons", "weapons.json")))
    for name, m in meta.items():
        assert m["screen_cx"] > 0.55, f"{name}: weapons must be right of centre like Duke 3D"
    m = meta["crossbow"]
    im = Image.open(os.path.join(ROOT, "assets", "sprites", "weapons", m["file"])).convert("RGBA")
    fw, fh = m["frame_w"], m["frame_h"]
    for fi in m["anims"]["idle"]["frames"]:
        r, c = divmod(fi, m["cols"])
        a = np.asarray(im.crop((c * fw, r * fh, (c + 1) * fw, (r + 1) * fh)))[..., 3].astype(np.float32) / 255.0
        ys = np.arange(fh)[:, None]
        cy = float((a * ys).sum() / a.sum()) / fh
        assert cy > 0.52, f"crossbow frame {fi}: mass centre at {cy:.2f} of the frame height - weapon sits too high"
        assert a[-4:].sum() > 5, "the hand / stock must reach the bottom edge of the screen"


def test_belvedere_access():
    lv = json.load(open(os.path.join(ROOT, "data", "level_01.json"))); w = PhysicsWorld(lv)
    for sgn, name in ((1, "Thunder Spire"), (-1, "Reliquary")):
        p = w.create_player(); p.x, p.y, p.z, p.yaw, p.on_ground = sgn * 46.0, 0.0, -15.5, 0.0, True
        for _ in range(150):
            w.step(p, 1 / 60, move_fwd=1.0, sprint=True)
        assert p.z < -30.0, f"causeway {sgn} blocked at z={p.z:.2f}"
        p = w.create_player(); p.x, p.y, p.z, p.yaw, p.on_ground = sgn * 44.6, 0.0, -21.5, -sgn * math.pi / 2, True
        for _ in range(240):
            w.step(p, 1 / 60, move_fwd=1.0, sprint=True)
        assert abs(p.x) < 34.0 and not p.dead and name.split()[0] in p.current_zone, (p.x, p.current_zone)


def test_dynamic_lights():
    d = LT.DynamicLights(); d.flash((0, 1, 0), (1, 0.5, 0.2), radius=10, intensity=2.0, duration=0.3)
    d.update(0.05); pos, col = d.gather((0, 1, 0))
    assert pos.shape == (LT.MAX_DYN, 4) and col[0].sum() > 0 and col[1:].sum() == 0
    d.update(0.4)
    assert not d.items, "flash must expire"


def test_v4_props_ui_and_catacomb_balcony():
    lv = json.load(open(os.path.join(ROOT, "data", "level_01.json")))
    pmeta = json.load(open(os.path.join(ROOT, "assets", "sprites", "props", "props.json")))
    used = {p["type"] for p in lv["props"]}
    assert {"gargoyle_statue", "iron_cage_skull", "arcane_pedestal"} <= used and len(used) >= 12, used
    ui_dir = os.path.join(ROOT, "assets", "ui")
    for fn in ("ui_zone_plaque.png", "ui_telemetry_bar.png", "ui_controls_strip.png",
               "ui_minimap_frame.png", "ui_toast_banner.png", "ui_crosshair.png"):
        assert os.path.exists(os.path.join(ui_dir, fn)), f"missing UI asset {fn}"
    # Walk south through the Vaulted Dungeon Corridors straight into the new Abyssal Catacomb Balcony
    w = PhysicsWorld(lv); p = w.create_player()
    p.x, p.y, p.z, p.yaw, p.on_ground = 0.0, -5.0, 32.0, math.pi, True
    for _ in range(260):
        w.step(p, 1 / 60, move_fwd=1.0, sprint=True)
    assert p.z > 52.0 and not p.dead and "Abyssal" in p.current_zone, (p.z, p.y, p.current_zone)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("LIGHTING / WEAPON / LEVEL QA PASSED")
