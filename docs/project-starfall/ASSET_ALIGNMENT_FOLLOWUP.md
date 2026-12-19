# Starfall horizontal alignment follow-up

## Enemy motion across the full cast

All 44 original designs were reviewed on fixed guides through idle, movement, preparation, attack, projectile, buff, hit and defeat. The four Bandit Cutter compatibility sheets inherit the same corrections. The [registration test](../../tests/project-starfall/project-starfall-enemy-registration.test.js) checks the shipped pixels independently of the anchor settings. It fits the selected anatomical patch in each pose against the first drawing of that loop, allowing vertical motion. Settled attack, projectile, buff and hit poses are compared against neutral idle. The acceptance limit for unintended horizontal travel is **2 pixels in a 160-pixel cell**.

| Example | Landmark and scope | Before | After |
| --- | --- | ---: | ---: |
| Clockwork Titan | Chest clock, last attack and hit poses relative to idle | 13 px | 0 px |
| Cinder Spitter | Head and torso, settled projectile relative to idle | 12 px | 0 px |
| Bandit Cutter | Hood and torso, settled hit relative to idle | 10 px | 0 px |
| Rift Aberration | Eye and surrounding rim, idle range | 9 px | 0 px |
| Stormbreak Roc | Breastplate jewel, idle range | 10 px | 0 px |
| Cracked Mimic | Lock and chest, movement range | 11 px | 1 px |
| Rust Ratchet | Rear axle, idle through preparation and bite | 21 px | 2 px |
| Glowcap Healer | Planted stem base, idle through preparation and first action poses | 14 px | 2 px |

The measured idle range exceeded 2 pixels on 22 identities before this pass. The settled recovery range exceeded it on 31. Both now pass across all 44. Comparing every decoded cell to a pre-import copy confirmed that 633 integer horizontal shifts and 24 reordered interior cells account for the changes across 38 original designs. Some cells have both changes. All original pixels, Y positions, identity scales, portraits and draw origins were preserved.

### Poses and transitions

Bandit Cutter now raises its blade once and returns to guard once during a throw. Cinder Spitter stays low before rising to release. Clockbug keeps its bite and casting poses together. Rust Ratchet and Vine Snapper close their jaws once. Briar Stag lands after both airborne poses. These eight strips retain all six drawings, the original opening and closing poses and the existing contact schedules.

The test samples movement, preparation, commitment, contact and recovery in the production animation selector at 30, 60 and 120 Hz. It checks attack, projectile and hit playback for all 51 gameplay IDs, plus boss buffs and healer casts. Boss buffs finish inside their action locks. Healers retain the 350 ms reveal in a 650 ms cast. The tests exercise the selector at action boundaries without simulating an entire battle.

### Deliberate motion and limits

- Movement uses its own reference so a run can lean forward. Glowcap Healer changes from a planted base to a walking face and stem reference. Quarry Colossus uses its helmet while its arms cross the chest.
- Slimelet and Dew Slime use ground contact during takeoff and landing. Their airborne stretch remains free. Ember Wisp's surge is measured at loop entry and exit. These three exceptions preserve authored motion in the middle of a stride.
- Bristle Boar retains its approved preparation and recovery holds. Frostling Scout, Snowglare Wisp and Stormbound Archer retain their cross-action pose reuse. Flight, recoil, extensions and one-way defeat collapses were visually screened without imposing a fixed X coordinate on moving limbs.
- The result covers registration and the identified pose-order breaks. Differences in linework, apparent proportions, blinking, vertical breathing and secondary motion remain possible. A passing patch fit alone cannot assess every drawing.

### Rechecking an enemy

1. Adjust reviewed anchors or pose order in the identity's `source.json`. Run `node build/process-project-starfall-overhaul-enemies.js --enemy <file-id>` and inspect the candidate before approving it.
2. Run the same command with `--import` for the original identity. Run `node build/integrate-project-starfall-overhaul-enemies.js` to refresh registration and sprite-derived combat masks, then `node build/refresh-project-starfall-enemy-validation.js`.
3. Run `node tests/project-starfall/project-starfall-enemy-registration.test.js`, `npm run test:starfall:hitboxes` and `npm run validate:project-starfall-assets`. The [validation report](../../asset-sources/project-starfall/overhaul-v1/enemies/validation-report.json) covers 51 sheets, including the three original Starfall Verge designs and the four bandit compatibility copies.

## Historical idle review

The following notes describe the earlier, narrower review. Its local comparison files under `output/` are optional, untracked artifacts.

The Lava Tick report was correct: its body shifted horizontally in the idle preview. The earlier migration completed asset replacement and checked dimensions, alpha, scale and coverage, but those checks did not establish consistent anatomical registration. Review the correction in the [before/after animation viewer](../../output/starfall-alignment-review/index.html).

### Cause and correction

The importer detected complete actors from transparent source gutters, then used equal column centers as horizontal roots. Generated bodies were not evenly centered in those columns. That mismatch moved otherwise similar bodies between runtime cells. The correction records explicit source-space anatomical X anchors and preserves the existing shared identity scale, vertical placement and authored pixels. It does not redraw the art or manufacture motion through per-frame resizing.

| Identity | Corrected scope |
| --- | --- |
| Lava Tick | All 48 horizontal anchors across idle, move, telegraph, attack, projectile, buff, hit and defeat |
| Eclipse Sovereign | Six idle horizontal anchors |
| Cinder Spitter | Six idle horizontal anchors |
| Cracked Mimic | Six idle horizontal anchors |
| Bandit Cutter | Six idle horizontal anchors; its four compatibility copies inherit the same sheet |
| Clockbug | Six idle horizontal anchors |
| Briar Stag | Six idle horizontal anchors |
| Clockwork Titan | Six idle horizontal anchors |
| Rimewarden | Six idle horizontal anchors |
| Dew Slime | Six idle horizontal anchors |
| Brambleking | Six idle horizontal anchors |
| Index Scribe | Six idle horizontal anchors |

These are 12 canonical identities, not 12 fully re-reviewed animation sets. The other 42 frame slots remain pixel-identical for each of the eleven idle-only corrections. Before sheets/configs/reports are retained under [enemy-idle-alignment](../../output/enemy-idle-alignment/); Lava Tick has its own [evidence folder](../../output/lava-tick-alignment/). Raw sources and approved session references remain unchanged.

### Evidence and limits

Lava Tick's independently measured rigid-shell horizontal range fell from **12 px to 1 px**, and its last-to-first horizontal jump fell from **9 px to 0 px**, measured at the 160px runtime-cell scale. This RGB/alpha patch check is separate from the shell-contour landmark used to choose its anchors. [The evidence](../../output/lava-tick-alignment/evidence.json) also verifies all 48 output poses differ only by their intended horizontal translations, with the original scale and vertical placement intact.

The [44-identity idle screen](../../output/starfall-overhaul-validation/enemy-idle-drift-review.md) found the other eleven visually confirmed relocation cases. Their [six-identity evidence](../../output/enemy-idle-alignment/confirmed-idle-corrections.json) and [five-identity evidence](../../output/enemy-idle-alignment/five-verification-summary.json) record preservation checks and before/after comparisons. Correlation scores are review signals: a turning body, flexible plant, deforming slime, weapon or wing can bias a translation fit. They are not a reason to erase intended motion.

Remaining limits are explicit. Lava Tick's original 1–2 px vertical idle differences, fissure/highlight changes and shell/head shape variations remain. Its posture-changing actions were reviewed for horizontal carapace placement, not certified as anatomically identical. The other eleven corrections cover horizontal idle registration only; their other actions and action transitions need separate review. The remaining cast is not certified by this pass, including candidates whose apparent translation may be intended articulation. A stable root does not guarantee consistent faces, proportions or seamless drawing transitions.

The [asset guide](ASSET_GENERATION_GUIDE.md#anatomical-registration-and-scoped-motion-review) and [reusable briefs](../../asset-sources/project-starfall/prompts/README.md) now require anatomical X anchors, independent packed-pixel/landmark checks for each accepted action and seam, and a precise review scope. Production output hashes, transparent-pixel fractions and cell-edge counts are refreshed in the [enemy validation report](../../asset-sources/project-starfall/overhaul-v1/enemies/validation-report.json). These measurements establish file/packing integrity; they do not replace animation review.

After a reviewed import, run `node build/refresh-project-starfall-enemy-validation.js` to refresh that report. The command rejects production/candidate mismatches and changed source hashes before recording imported evidence; it does not import or alter artwork.
