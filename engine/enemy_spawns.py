"""Zone-based enemy placement for Level 01 (collision-validated; writes level['enemies'] into data/level_01.json)."""
from __future__ import annotations
import json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from engine.enemies import EnemyManager

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPR_DIR = os.path.join(ROOT, "assets", "sprites")
QUOTAS = {
    "Citadel Inner Yard": [("iron_reaver", 1), ("cobalt_revenant", 1)],
    "Grand Cathedral of the Crimson Star": [("hollow_cantor", 2), ("cobalt_revenant", 2), ("ember_gargoyle", 1), ("basalt_afrit", 1)],
    "Bastion of the Iron Trident": [("iron_reaver", 1), ("crimson_reaver", 1)],
    "Spire of the Weeping Gargoyle": [("ember_gargoyle", 2), ("death_wyvern", 1)],
    "Watchtower of Moss & Timber": [("chasm_naga", 1), ("cobalt_revenant", 1)],
    "Obsidian Obelisk Belfry": [("hollow_cantor", 1), ("ember_gargoyle", 1)],
    "Sanctum of the Azure Tide": [("chasm_naga", 3), ("hollow_cantor", 1)],
    "Temple of the Molten Maw": [("iron_reaver", 1), ("crimson_reaver", 1), ("ember_gargoyle", 1), ("basalt_afrit", 2), ("death_wyvern", 1)],
    "Cloister of the Overgrown Vault": [("chasm_naga", 2), ("cobalt_revenant", 1)],
    "Vaulted Dungeon Corridors": [("iron_reaver", 1), ("cobalt_revenant", 2), ("basalt_afrit", 1)],
    "Crypt-Temple of the Twin Knights": [("cobalt_revenant", 3), ("hollow_cantor", 1), ("basalt_afrit", 1)],
    "Thunder Spire Belvedere": [("ember_gargoyle", 1)],
    "Reliquary Pavilion of the Drowned Saint": [("hollow_cantor", 1)],
    "Abyssal Catacomb Balcony": [("cobalt_revenant", 1), ("crimson_reaver", 1), ("death_wyvern", 1)],
}


def build(level: dict, seed: int = 3) -> list[dict]:
    mgr = EnemyManager(level, SPR_DIR, spawns=[])
    rnd = random.Random(seed)
    out: list[dict] = []; taken = []
    for z in level["zones"]:
        for kind, cnt in QUOTAS.get(z["name"], []):
            m = mgr.meta[kind]; b = z["bounds"]; placed = tries = 0
            while placed < cnt and tries < 600:
                tries += 1
                x = rnd.uniform(b[0] + 2.5, b[3] - 2.5); zz = rnd.uniform(b[2] + 2.5, b[5] - 2.5)
                fl = mgr._floor(x, b[1] + 0.2, zz, up=1.2, down=1.6)
                if fl is None:
                    continue
                if not mgr._free(x, fl, zz, m["radius"] * 1.15, m["height"] + (1.2 if m["kind"] != "walker" else 0.35)):
                    continue
                if x * x + (zz - 10.5) ** 2 < 13.0 ** 2 or any((x - tx) ** 2 + (zz - tz) ** 2 < 5.5 ** 2 for tx, tz in taken):
                    continue
                out.append(dict(type=kind, x=round(x, 2), y=round(fl, 2), z=round(zz, 2), yaw=round(rnd.uniform(-math.pi, math.pi), 2)))
                taken.append((x, zz)); placed += 1
    return out


def inject(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        level = json.load(f)
    level["enemies"] = build(level)
    level["meta"]["enemy_count"] = len(level["enemies"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(level, f, separators=(",", ":"))
    return len(level["enemies"])


if __name__ == "__main__":
    n = inject(os.path.join(ROOT, "data", "level_01.json"))
    print("enemies placed:", n)
