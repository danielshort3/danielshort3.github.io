'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const sharp = require('sharp');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createMapRuntime } = require('../../js/games/project-starfall/engine/map-runtime.js');
const { getPlatformSurfaceY } = require('../../js/games/project-starfall/core/geometry.js');
const root = path.resolve(__dirname, '../..');

function checkLandings(runtime) {
  const { id, platforms, rampConnections, platformGraph } = runtime;
  for (const { rampPlatformIndex, upperPlatformIndex, lowerPlatformIndex } of rampConnections) {
    const ramp = platforms[rampPlatformIndex];
    const left = ramp.x;
    const right = left + ramp.w;
    for (const [index, x] of [[upperPlatformIndex, ramp.y < ramp.y2 ? left : right], [lowerPlatformIndex, ramp.y < ramp.y2 ? right : left]]) {
      const landing = platforms[index];
      assert(x >= landing.x && x <= landing.x + landing.w, id + ': landing covers ramp endpoint');
      assert.strictEqual(getPlatformSurfaceY(ramp, x), getPlatformSurfaceY(landing, x), id + ': entry height matches');
    }
  }
  for (const a of platforms) {
    for (const link of platformGraph[a.index]) {
      if (link.type !== 'walk') continue;
      const b = platforms[link.to];
      assert(!a.y2 && !b.y2 && a.y === b.y, id + ': walk links use level seams');
    }
    for (const b of platforms) {
      if (a === b) continue;
      const gap = b.x - a.x - a.w;
      if (!a.y2 && !b.y2 && a.y === b.y) assert(gap <= 0 || gap >= 64, id + ': no narrow gaps in level paths');
      const left = Math.max(a.x, b.x);
      const right = Math.min(a.x + a.w, b.x + b.w);
      if (left >= right || b.index < a.index) continue;
      const offset = x => getPlatformSurfaceY(a, x) - getPlatformSurfaceY(b, x);
      assert(offset(left) * offset(right) >= 0, id + ': surfaces do not cut across one another');
    }
  }
}

// Sample the shared Canvas/Pixi compositor in world coordinates, including
// downsampled ramp textures and fractional zoom at platform boundaries.
async function sampleMap({ runtime, asset, url }) {
  const scene = ProjectStarfallEngineModules.sceneryPlacement;
  const { platforms, climbables } = runtime;
  const image = new Image();
  image.src = url;
  await image.decode();
  const errors = [];
  const canvas = document.createElement('canvas');
  const scale = 1.32;
  const height = Math.max(...platforms.map(p => Math.max(p.y, p.y2 || 0))) + 64;
  canvas.width = Math.ceil(runtime.worldWidth * scale);
  canvas.height = Math.ceil(height * scale);
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  const materials = new Map();
  const draw = (key, x, y, make) => {
    if (!materials.has(key)) materials.set(key, make());
    const art = materials.get(key);
    ctx.drawImage(art.canvas, x, y, art.width, art.height);
  };
  scene.forEachTerrainPlatform(platforms, p => {
    if (!scene.drawTerrainSections(runtime, p, runtime.environment.terrainStyle || {}, asset, image, null, draw)) errors.push(p.id);
  });
  // Scrolling to a partial viewport must reuse the same uncut sections.
  scene.forEachTerrainPlatform(platforms, p => {
    scene.drawTerrainSections(runtime, p, runtime.environment.terrainStyle || {}, asset, image, { left: 415, right: 1695 },
      key => { if (!materials.has(key)) errors.push([p.id, 'scrolled material cache miss']); });
  });
  if (runtime.id === 'starfallCrossing' || runtime.id === 'greenrootMeadow') {
    // Test the raster itself at native resolution. The old wall repeated its
    // two atlas cells exactly every 128px along the entire walkable lane.
    for (const art of materials.values()) {
      if (art.width < 512 || art.height > 80) continue;
      const row = art.canvas.getContext('2d').getImageData(0, Math.floor(art.height * 0.58), 512, 1).data;
      let varied = 0;
      for (let x = 0; x < 384; x++) {
        if (Math.abs(row[4 * x] - row[4 * (x + 128)]) > 8) varied++;
      }
      if (varied < 96) errors.push([art.width, art.height, 'short texture repeat']);
    }
  }
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  let columns = 0;
  for (const p of platforms) {
    for (let i = 0; i < p.w; i++) {
      const x = Math.floor((p.x + i + 0.5) * scale);
      const y = p.y + (p.y2 ? (p.y2 - p.y) * (i + 0.5) / p.w : 0);
      const alpha = pixels[(Math.floor((y + 1.5) * scale) * canvas.width + x) * 4 + 3];
      if (alpha < 96 && errors.length < 5) errors.push([p.id, i, y, alpha]);
      const body = pixels[(Math.floor((y + 7.5) * scale) * canvas.width + x) * 4 + 3];
      if (i > 1 && i < p.w - 2 && body < 160 && errors.length < 5) errors.push([p.id, i, 'transparent seam', body]);
      columns++;
    }
  }
  canvas.width = canvas.height = 1;
  for (const l of climbables) {
    scene.drawClimbableSection(runtime, runtime, l, (key, left, top, make) => {
      const { canvas, width, height } = make();
      const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
      const solid = (x, y) => data[(Math.round(y * canvas.height / height) * canvas.width + Math.round(x * canvas.width / width)) * 4 + 3] >= 96;
      for (let y = l.y - top; y <= l.y + l.h - top; y++) {
        if (!solid(12, y) || !solid(width - 12, y)) { errors.push([l.id, 'rail', y]); break; }
      }
      const x = l.x + l.w / 2;
      for (const p of platforms) {
        if (x < p.x || x > p.x + p.w) continue;
        const y = p.y + (p.y2 ? (p.y2 - p.y) * (x - p.x) / p.w : 0);
        if (y < l.y - 1 || y > l.y + l.h + 1) continue;
        if (!solid(x - left, y - top + 1)) errors.push([l.id, 'missing attachment', y]);
      }
    });
  }
  return { columns, errors };
}

(async () => {
  // Pixi skips the fallback sky after the full-screen map has loaded.
  for (const asset of new Set(data.MAPS.map(map => map.asset))) {
    const { hasAlpha } = await sharp(path.join(root, asset)).metadata();
    assert(!hasAlpha, asset + ' must cover the viewport without a second background layer');
  }
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage();
    for (const file of ['core/math.js', 'core/geometry.js', 'engine/scenery-placement.js']) {
      await page.addScriptTag({ path: path.join(root, 'js/games/project-starfall', file) });
    }
    let cases = 0;
    let columns = 0;
    for (const asset of Object.values(data.ENVIRONMENT_ASSETS.ramps)) {
      const url = 'data:image/png;base64,' + fs.readFileSync(path.join(root, asset.path)).toString('base64');
      const result = await page.evaluate(async ({ url, asset }) => {
        const image = new Image();
        image.src = url;
        await image.decode();
        const failures = [];
        let columns = 0;
        for (let cell = 0; cell < 4; cell += 1) {
          const rise = cell % 2 ? 160 : -160;
          const surface = ProjectStarfallEngineModules.sceneryPlacement.createRampSurface(image, asset, cell, 300, rise, 28);
          if (!surface) { failures.push(`cell ${cell}: missing surface`); continue; }
          const canvas = surface.canvas;
          const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
          for (let x = 1; x < canvas.width - 1; x += 1) {
            let top = -1;
            for (let y = 0; y < canvas.height; y += 1) {
              if (pixels[(y * canvas.width + x) * 4 + 3] >= 64) { top = y; break; }
            }
            const actualWorldY = top + surface.topOffset;
            const collisionY = rise * x / 300;
            if (top < 0 || Math.abs(actualWorldY - collisionY) > 2) failures.push(`cell ${cell} x${x}: visible edge ${actualWorldY}, collision ${collisionY}`);
            columns += 1;
          }
        }
        return { failures: failures.slice(0, 5), columns };
      }, { url, asset });
      assert.deepStrictEqual(result.failures, [], `${asset.path}: painted contact follows collision`);
      cases += 4;
      columns += result.columns;
    }
    console.log(`Starfall ramp art: ${cases} source cells, ${columns} independently sampled pixel columns within 2px of collision surface.`);
    let worldColumns = 0;
    let ramps = 0;
    let ladders = 0;
    for (const map of data.MAPS) {
      const runtime = createMapRuntime(map, null, { maps: data.MAPS });
      checkLandings(runtime);
      const { id, environment, worldWidth, platforms, climbables } = runtime;
      const asset = data.ENVIRONMENT_ASSETS.terrain[environment.terrain];
      const url = 'data:image/png;base64,' + fs.readFileSync(path.join(root, asset.path)).toString('base64');
      const result = await page.evaluate(sampleMap, { runtime: { id, environment, worldWidth, platforms, climbables }, asset, url });
      assert.deepStrictEqual(result.errors, [], id + ': visible floors and continuous anchored rails');
      worldColumns += result.columns;
      ladders += climbables.length;
      ramps += runtime.rampConnections.length;
    }
    console.log(`Starfall scenery: ${data.MAPS.length} maps, ${ramps} ramps, ${ladders} climbs, ${worldColumns} floor columns.`);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
