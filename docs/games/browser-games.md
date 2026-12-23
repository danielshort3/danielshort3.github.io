# Browser games

## Focused checks

Run `npm run build` before the browser checks so the public routes and the shared Wayfarers bundle match the sources. The browser scripts use Playwright Chromium.

| Game | Commands | What to check |
| --- | --- | --- |
| Stellar Dogfight | `node tests/games/stellar-dogfight-gameplay.browser.cjs` | Branch choices, flagship phases, drills, mission completion and repeatable Daily Sectors |
| Stormbreak | `node tests/games/stormbreak-blessings.browser.cjs` | Existing saves, purchases, switching at wave boundaries, combat effects, fullscreen and reset |
| Wayfarers' Guild | `npm run test:wayfarers-guild:stations:browser` | [Construction stages and return summaries](wayfarers-stations.md), retained saves and explicit actions |
| Probability Engine | `node tests/games/probability-engine.test.js` and `node tests/games/probability-engine.browser.cjs` | Deck trials, net results, effects and balance recovery |
| Ocean Wave Simulator | `node tests/games/ocean-scenes.browser.cjs` | Tide controls, manual overrides, saved views, the wildlife layer and reduced motion in the built site |
| Double-Zero Roulette | `node tests/games/roulette-rules.test.js` and `node tests/games/roulette-interaction.browser.cjs` | All pockets, paired trials, session isolation, wheel motion and settlement |

## Ocean Wave Simulator

Open **Tides** from open water to face the beach in Quiet cove. In an existing cove view, **Shore view** returns to the same beach camera. Drag the curve or pick a phase to hold the water level. Choose a cycle to animate it in one, four or twelve minutes. The tide is a simulated ±0.9 m change relative to mean water, independent of wave height. The Canvas fallback supports open water only.

The simulator's visible clock advances both the water and the tide. The `tide` share parameter is a phase from 0 to 100, with low water at either end and high water at 50. `tidePeriod` is the cycle length in seconds, or zero for manual control. Old cove links open at mean water. Reduced motion disables the automatic cycle and preserves the selected level.

With WebGL, open **Settings** to choose the light from Dawn through Moon and set **Sky** independently of the wind and swell. **Changing skies & sea life** offers a four-minute light cycle, a three-minute weather cycle and optional wildlife. Rain and surf follow the scene when sound is enabled.

Choose **Camera → Cinematic** for a slow glide or **Underwater** to dive. **Explore** takes over a glide and lets you swim while submerged. Pinch or use Q and E to change depth. **Surface** returns above the water at the current position. **Hide controls** clears the view until a tap or keypress. Reduced motion disables gliding, floating, wildlife and automatic cycles.

Favorites and shared links include `sky` (fair, clouds, fog or storm), `view` (surface, cinematic or dive) and underwater `depth` in meters. A glide starts from the saved camera position. Depth stays within 0.35 to 7 meters and adjusts to clear the sloping seabed. A fresh visit starts on the surface.

On touch devices with WebGL, Auto starts at 30 fps and can reach 60 fps after a second of steady display callbacks. Repeated missed refreshes return it to 30 fps before the existing quality adjustments take effect. Each frame advances both wave fields. The two transforms combine adjacent FFT stages and write the completed field on the final pass. Medium uses 19 draws for waves and foam plus one for the visible scene.

- Run `node --test tests/tools/ocean-wave-*.test.js` to check the simulation clock, camera bounds, adaptive rendering, Canvas fallback, HDR worker, audio and timer.
- Run `node tests/tools/ocean-wave-water.test.js --gpu` to compare WebGL outputs at low, mean and high water and check foam movement. The standard shader skips Ultra-only paths. Both programs must produce matching images at the three shared quality levels.
- Run `node tests/games/ocean-scenes.browser.cjs` to check tide controls, weather, diving, hiding controls and restoring favorites on desktop and mobile layouts. To profile on a phone, start a one-minute tide cycle, enter Explore and pan across the beach. Compare frame intervals at the same stage size and check that `data-ocean-detail`, `data-ocean-resolution` and `data-ocean-foam-resolution` stay constant during the comparison.
- In the built page, compare low and high water with the animation paused. The sand, foam and waterline should change together while distant waves stay still. Save and restore a favorite and try a copied link in a new tab.

## Library previews

The library uses 640 × 360 WebP gameplay captures in `img/home-previews/games/<id>.webp`. Capture the active board or scene, keeping controls and labels readable at card size. Keep the small icons separate. Edit library summaries in `content/pages/games.json` and regenerate the pages with the site build. The build verifies preview parity between the source and public directories.

## Game art

The built-in image generator produced the original illustrations below. The production files use WebP. Probability Engine uses 15 separate symbol crops from one sheet, indexed by the IDs in `js/games/probability-engine/symbols.js`. Stormbreak keeps the two new backgrounds separate from the transparent 4 × 2 guardian sheet. The original Temple of Ash art stays in its own files.

<details>
<summary>Generation prompts</summary>

### `img/games/probability-engine/symbols/`

Create one original game sprite atlas, wide landscape 5:3 ratio. EXACT REGULAR 5 COLUMNS x 3 ROWS, FIFTEEN illustrations. Imaginary equal square cells, centers at 10,30,50,70,90 percent width and 16.67,50,83.33 percent height. Single continuous solid dark midnight navy #111622 background. No gridlines or frames. Each symbol isolated with generous space, same visual weight, fits 72% of cell at its center. Bold chunky silhouettes and dimensional hand illustrated retro fantasy arcade icons, vivid color, tight highlights, high readability at 36px. Top row left to right: black coal cluster with icy blue highlights; round gleaming gold coin embossed star; cute fluffy white sheep head; pair of green sprout leaves in soil; bronze cog gear. Middle row: glowing green cylindrical charged battery; silver gray wolf head; red horseshoe magnet; smiling farmer bust in straw hat; cartoon black orb with sparkling fuse. Bottom row: faceted sky blue diamond; futuristic turquoise glowing energy reactor core in metal shell; magical golden hourglass; purple crystal ball on ornate gold stand; pink-violet swirling galaxy black hole. NO text, letters, borders, lines, numbers or decorations in between icons. Every item completely visible.

### `img/games/stormbreak/cyclops-cliffs.webp`

Generate a new standalone WIDE 16:9 original game arena background, 1536x864. Dense richly shaded polished 16-bit mythic Greek pixel-art environment with atmospheric perspective, deliberate clusters of crisp pixels. A side view fantasy RPG battle scene without any characters. IMPORTANT entire lower 45% is a huge unobstructed empty dark level flagstone courtyard extending to bottom edge where actors will stand. No characters, HUD, writing, watermarks or frames. Detailed scenery confined to upper half and very extreme left/right, restrained luminous accents, cinematic depth and contrast. Cliffs of the Cyclops. Rugged layered obsidian cliffs looming over an indigo Aegean sea. A colossal ancient weathered stone face with one glowing violet eye is carved into a distant mountain in upper right. Purple moonlight, jagged peaks and sea mist. Small violet crystals far along edges of cracked slate floor.

### `img/games/stormbreak/elysian-fields.webp`

Generate a new standalone WIDE 16:9 original game arena background, 1536x864. Dense richly shaded polished 16-bit mythic Greek pixel-art environment with atmospheric perspective, deliberate clusters of crisp pixels. A side view fantasy RPG battle scene without any characters. IMPORTANT entire lower 45% is a huge unobstructed empty dark level flagstone courtyard extending to bottom edge where actors will stand. No characters, HUD, writing, watermarks or frames. Detailed scenery confined to upper half and very extreme left/right, restrained luminous accents, cinematic depth and contrast. Fields of Elysium, serene floating mountain islands among pale golden sunlit clouds, white Greek marble colonnades, distant waterfalls falling into the clouds, warm light through golden-leaf trees, luminous turquoise accents and verdant meadows on sides. Dark mossy green flagstones in foreground with grass and scattered gold leaves only at outer edges.

### `img/games/stormbreak/guardians.webp`

One original pixel art video game character sprite sheet on TRANSPARENT background. Landscape 2:1 ratio. STRICT grid FOUR equal square columns, TWO equal rows, eight separate mythic monsters, each fits its own invisible square. Each full body stands grounded, facing LEFT in 3/4 side view, seen head to toe with feet just above bottom of each cell. Consistent high-end vintage 16-bit arcade pixel art with strong dark pixel outline and controlled bright rim lights, broad readable silhouettes, warm/cool contrast. All are stylized fantasy creatures. Top row, violet rocky cliffs monsters: a squat violet stone troll; a shaggy purple-brown one-eyed cave ogre; a winged obsidian gargoyle; a massive muscular one-eyed cyclops king with violet crystalline shoulders. Bottom row, celestial garden monsters in gold and turquoise: a small crouching golden mechanical lion; a jade stag with gilded antlers; a white marble winged sphinx with turquoise feathers; a gigantic faceless humanoid golden automaton giant with bright teal glowing chest. Keep each in a neutral idle standing pose, centered in its own cell with a safe 8% margin around each side. No overlap, no scenery, no ground, no letters, no UI, no grid lines, no numbers or shading outside each figure. Transparent negative space.

</details>
