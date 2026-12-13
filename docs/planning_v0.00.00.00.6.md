# MBSE Session Plan — v0.00.00.00.6 (Bestiary Remaster & Citadel Polish)

Producer / senior CG artist working notes. Read with the MBSE guidelines in README.md.

## Audit of v0.00.00.00.5 (critical)

Studied: reference/enemy-designs.zip (Blood-era design sheets: axe-zombie walker w/ green+red axes, flesh gargoyle
w/ statue->wake and bone throw + gib, floating robed caster, slithering naga, afrit, death wyvern), the baked
turnarounds (23), animation strips (24), FX/UI sheet (25), texture catalogs (01-03) and all 13 vistas.

Findings (quality gaps, ranked):
1. **Basalt Afrit is unreadable** — basalt albedo tops out at 0.055 linear; under the bake key light the body
   vanishes and only magma fissures + finger flames survive -> reads as a debris cloud, not a fiend.
   The anatomy (barrel chest, ram horns, haunches, wings) is actually all there. FIX: raise basalt to a
   readable cool blue-grey (0.10-0.38), keep fissure emission, tame flame clutter.
2. **Hollow Cantor reads as a chess pawn** — robe albedo 0.045 is near-black, shoulders wider than the hood,
   no cowl tip, sleeves/hands hidden inside the robe silhouette from most angles. FIX: brighter violet weave,
   pointed cowl with back-curved tip, shoulder mantle, trumpet sleeves that exit the robe, rope girdle.
3. **Death Wyvern is small in frame and paper-thin** — wm 5.9 shrinks the body; neck too short; jaws never open.
   FIX: tighter framing, longer swan neck, opening jaw with teeth on breath, brighter bronze scales.
4. **Chasm Naga hood reads as an orange disc hat** from the front. FIX: tall cobra fan with top notch, deep
   crimson lining, sculpted dark hair coils, slimmer feminine cuirass.
5. **Iron Reaver / Cobalt Revenant capes are flat slabs** at rest; iron too dark. FIX: ragged hem with per-column
   length jitter + deeper fold waves, brighter iron/ogre hide, glowing axe edge (green per reference).
6. **Reference behaviours missing**: gargoyle statue->wake (Blood's signature ambush), the red homing axe elite
   axe-zombie. FIX: Ember Gargoyle gains dormant statue + 6-frame wake; new **Crimson Reaver** elite with red
   homing axes; both wired into spawns.
7. Textures: painterly pass v1 is good but grime/glaze strokes are uniform; hero tiles need a second, more
   deliberate APainty pass ( directional wear, chipped arris light, material-specific glazes ).
8. Level: geometry is strong Q3A-style; lighting needs Build-style per-face directional shade (N/S walls darker)
   and a couple of set-piece dressing fixes; vistas must be re-rendered after any asset change.

## Juxtapositions (generic vs creative, cheap vs high-quality)
- Generic: darken everything and call it "dark fantasy". Professional: readable mid-value bodies with selective
  emission accents — the eye must parse the silhouette at 20 m in a storm-lit courtyard.
- Generic: add more shards/flames to hide weak anatomy. Professional: fix the anatomy read first, then season VFX.
- Generic: one cape rectangle. Professional: cloth grid with travelling folds, ragged hem, delayed secondary motion.
- Generic: wake = fade in. Professional: stone shell cracks, shards burst, ember veins ignite, wings unfurl.

## Work order (push after each step)
1. Plan + audit (this file).
2. Bestiary remaster A: infernals (Afrit readability, Wyvern presence) + material pass.
3. Bestiary remaster B: Cantor cowl/sleeves + Ember Gargoyle statue/wake.
4. Bestiary remaster C: Naga hood/hair + Reaver/Revenant cloth & axe edge + Crimson Reaver elite.
5. Bake all sheets, engine wiring (homing axe, gargoyle dormant), spawns, FX, previews 23-25.
6. APainty texture pass v2 on hero tiles + catalog rebuild.
7. Build-style directional wall shade + level dressing polish, recompile, rebake light, re-render vistas.
8. QA (tests + --verify), README changelog, final push.
