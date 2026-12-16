'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { createRenderer } = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');
const scenery = require('../../js/games/project-starfall/engine/scenery-placement.js');

const engine = createProjectStarfallEngine(null, data);
const renderer = createRenderer({ PIXI: {}, data });
engine.chooseClass('fighter');

const ramp = { x: 304, w: 180, y: 120, y2: 210, shape: 'slope' };
const lane = { x: 100, w: 204, y: 120 };
const floor = { x: 0, w: 600, y: 210 };
const runtime = { worldWidth: 600, platforms: [floor, lane, ramp] };
assert.deepEqual(scenery.getTerrainEdges(runtime, lane), { exposedLeft: true, exposedRight: false });
assert.deepEqual(scenery.getTerrainEdges(runtime, floor), { exposedLeft: false, exposedRight: false });
const tiles = [];
scenery.forEachTerrainCell(100, 204, 64, scenery.getTerrainEdges(runtime, lane), (...args) => tiles.push(args));
assert.deepEqual(tiles.map(([side]) => side), ['left', 'mid', 'mid']);
assert.equal(tiles[0][1], 100);
assert.equal(tiles.at(-1)[1] + tiles.at(-1)[2], 304);
for (let i = 1; i < tiles.length; i += 1) {
  assert.equal(tiles[i - 1][1] + tiles[i - 1][2] - tiles[i][1], 2, 'internal seams overlap by two pixels');
}

const canvas = [];
const pixi = [];
const canvasCtx = {
  save() {}, restore() {},
  fillRect(x, y, w, h) { canvas.push(['edge', x, y, w, h]); }
};
renderer.mapGraphics = {
  rect(x, y, w, h) { pixi.push(['edge', x, y, w, h]); return this; },
  fill() { return this; }
};
engine.drawEnvironmentCell = (ctx, asset, image, cell, x, y, w, h) => canvas.push([cell, x, y, w, h]);
renderer.drawEnvironmentCell = (kind, profile, cell, x, y, w, h) => pixi.push([cell, x, y, w, h]);
let surfaces = 0;
for (const map of data.MAPS) {
  engine.changeMap(map.id, { silent: true });
  const profile = engine.getEnvironmentProfile(map);
  const asset = engine.getEnvironmentAsset('terrain', profile);
  if (!asset) continue;
  const style = engine.getEnvironmentTerrainStyle(profile);
  for (const platform of engine.runtime.platforms) {
    if (platform.shape === 'slope') continue;
    canvas.length = pixi.length = 0;
    const ground = platform === engine.runtime.platforms[0];
    const args = [data.ENVIRONMENT_TERRAIN_CELLS, ground, platform, platform.y, 42, map.id, style];
    engine.drawTerrainSurface(canvasCtx, asset, {}, ...args);
    renderer.drawTerrainSurface({ runtime: engine.runtime }, profile, ...args);
    assert.deepEqual(pixi, canvas, map.id + ' uses identical tiles and end highlights in both renderers');
    const strip = canvas.filter(([cell]) => cell !== 'edge');
    assert.equal(strip[0][1], platform.x);
    assert.equal(strip.at(-1)[1] + strip.at(-1)[3], platform.x + platform.w);
    assert(Math.max(...strip.map((tile) => tile[3])) - Math.min(...strip.map((tile) => tile[3])) <= 3);
    surfaces += 1;
  }
}
assert(surfaces > 100);

const body = { x: 334, y: 88, w: 20, h: 52 };
const grounded = scenery.getActorShadow(body, runtime.platforms);
const jumping = scenery.getActorShadow({ ...body, y: 38 }, runtime.platforms);
assert.equal(grounded.y, 141);
assert.equal(grounded.angle, Math.atan2(90, 180));
assert.equal(jumping.y, grounded.y, 'a jump leaves its shadow on the ramp');
assert(jumping.rx < grounded.rx && jumping.alpha < grounded.alpha);
assert.equal(scenery.getActorShadow({ ...body, y: -50 }, runtime.platforms), null);
assert.equal(scenery.getActorShadow(body, []), null);

const box = (x, y, reduced) => scenery.getPanoramaBox(1280, 640, 1280, 640, { x, y }, 1280, 5000, reduced);
const start = box(0, 0);
const end = box(3720, 1500);
assert(start.x > end.x && start.y > end.y);
assert(end.x + end.w >= 1280 && end.y + end.h >= 640, 'panorama covers the whole viewport');
assert.equal(end.h, start.h, 'no image stretching during vertical movement');
assert.deepEqual(box(0, 0, true), box(3720, 1500, true));
function motes(time, reduced) {
  const points = [];
  scenery.visitAtmosphere(1280, 640, 'greenrootMeadow', { x: 25, y: 10 }, time, reduced, (...args) => points.push(args));
  return points;
}
assert(motes(2).length > 0 && motes(2).length <= 20);
assert.deepEqual(motes(2), motes(2));
assert.notDeepEqual(motes(2), motes(3));
assert.equal(motes(2, true).length, 0);
assert.equal(scenery.getPortalPulse(lane, 1, true), scenery.getPortalPulse(lane, 2, true));
assert.notEqual(scenery.getPortalPulse(lane, 1), scenery.getPortalPulse(lane, 2));
const lights = [];
scenery.collectSceneryLights(lights, 'lanternArch', 60, 20, 200, 180);
scenery.collectSceneryLights(lights, 'crystal', 1000, 20, 40, 36);
assert.equal(lights.length, 3);
const draws = [];
scenery.visitSceneryLights(lights, 0, 400, 1, false, (...args) => draws.push(args));
assert.equal(draws.length, 4, 'two glows per visible lamp, none for the distant crystal');
scenery.visitSceneryLights(lights, 0, 1400, 2, true, () => assert.fail('reduced effects suppress decorative glows'));
let gradients = 0;
const glowPaint = {
  createRadialGradient() {
    gradients += 1;
    return { addColorStop() {} };
  },
  fillRect() {}
};
engine.createRenderLayerCanvas = () => ({ getContext: () => glowPaint });
const glowCtx = { drawImage() {} };
for (let frame = 0; frame < 60; frame += 1) {
  scenery.visitSceneryLights(lights, 0, 400, frame / 60, false, (...args) => engine.drawSceneryGlow(glowCtx, ...args));
}
assert.equal(gradients, 1, 'all lantern frames share a single feathered texture');
const atmosphere = { width: 1280, playfieldHeight: 640, camera: {}, map: { id: 'greenrootMeadow' }, nowSec: 2 };
assert.doesNotThrow(() => renderer.renderAtmosphere({ width: 1280, playfieldHeight: 640 }),
  'viewport-only frames should not request textures before a map is present');
const dotCalls = [];
renderer.drawShape = (layer, kind, x, y, width, height, style) => dotCalls.push([x, y, width / 2, style.tint, style.alpha]);
renderer.renderAtmosphere(atmosphere);
const pixiDots = dotCalls.splice(0);
engine.getPoseTime = () => atmosphere.nowSec;
engine.camera = atmosphere.camera;
engine.drawSceneryDot = (ctx, ...args) => dotCalls.push(args);
engine.drawAtmosphere(canvasCtx, atmosphere.width, atmosphere.playfieldHeight, atmosphere.map);
assert.deepEqual(dotCalls, pixiDots, 'drifting particles have identical positions and opacity');
dotCalls.length = 0;
engine.visualQuality = atmosphere.visualQuality = { level: 'reduced', reduceEffects: true };
renderer.renderAtmosphere(atmosphere);
engine.drawAtmosphere(canvasCtx, atmosphere.width, atmosphere.playfieldHeight, atmosphere.map);
assert.equal(dotCalls.length, 0, 'both renderers suppress particle drawing in reduced mode');
console.log('Starfall environment checks passed across ' + surfaces + ' walkable surfaces.');
