'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const assets = require('../../js/games/project-starfall/core/assets.js');
const rendering = require('../../js/games/project-starfall/ui/asset-rendering.js');
const preview = require('../../js/games/project-starfall/ui/asset-preview.js');
const Data = require('../../js/games/project-starfall/project-starfall-data.js');
const { ProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { createRenderer } = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');

const revision = '?v=stride-20261215';
const classic = '?v=illustrated-v1-maps-20260919';
const portrait = Data.GENERIC_PLAYER_ASSET;
const sheet = Data.GENERIC_PLAYER_ANIMATION_ASSET.sheet;

async function checkMissingTextures() {
  const primary = Object.keys(Data.ASSET_BACKUP_PATHS).find(key => key.endsWith('/combat-fx/enemies/brambleking-sheet.png'));
  assert(primary);
  const backup = Data.ASSET_BACKUP_PATHS[primary];
  const requests = [];
  let time = 0;
  let resolveBackup;
  let online = false;
  let released;
  const texture = {};
  const renderer = createRenderer({ data: Data, PIXI: {
    Texture: { from: image => image },
    Assets: {
      load(url) {
        requests.push(url);
        if (online) return texture;
        if (url.startsWith(backup)) return new Promise(resolve => { resolveBackup = resolve; });
        throw Error('missing primary');
      },
      unload(url) { released = url; }
    }
  } });
  const clock = Object.getOwnPropertyDescriptor(global, 'performance');
  try {
    Object.defineProperty(global, 'performance', { configurable: true, value: { now: () => time } });
    const first = renderer.loadTexture(primary);
    await new Promise(setImmediate);
    assert.strictEqual(typeof resolveBackup, 'function');
    assert.strictEqual(renderer.loadTexture(primary), first, 'hold a single request until the backup also settles');
    resolveBackup(null);
    assert.strictEqual(await first, null);
    assert.strictEqual(renderer.loadingTextures.size, 0);
    for (time = 0; time < 5000; time += 16) {
      assert.strictEqual(renderer.getTexture(primary), null);
      if (renderer.loadingTextures.size) {
        await new Promise(setImmediate);
        resolveBackup(null);
        await renderer.loadTexture(primary);
      }
    }
    assert.deepStrictEqual(requests, [primary, backup, primary, backup].map(url => assets.getAssetRequestUrl(url)));
    online = true;
    const engine = Object.create(ProjectStarfallEngine.prototype);
    Object.assign(engine, { rendererBackend: renderer, getMapCriticalAssetSet: () => [] });
    engine.retryMapArt('brambleDepths');
    assert.strictEqual(await renderer.loadTexture(primary), texture);
    assert.strictEqual(requests.length, 5);
    assert(requests[4].startsWith(assets.getAssetRequestUrl(primary) + '&retry='));
    assert.strictEqual(renderer.getTexture(primary), texture);
    renderer.deleteBaseTexture(primary);
    assert.strictEqual(released, requests[4], 'unload the exact retried URL');

    online = false;
    time += 40000;
    const pending = renderer.loadTexture(primary);
    await new Promise(setImmediate);
    const image = {};
    const fallback = renderer.loadTexture(backup);
    renderer.acceptRecoveredImage(primary, image);
    const other = {};
    resolveBackup(other);
    assert.strictEqual(await pending, image, 'a recovered critical image can satisfy a stalled backup');
    assert.strictEqual(await fallback, other);
    assert.strictEqual(renderer.getTexture(primary), image);
    renderer.deleteBaseTexture(primary);
    renderer.deleteBaseTexture(backup);

    const late = renderer.loadTexture(primary);
    await new Promise(setImmediate);
    assert.strictEqual(renderer.loadingTextures.size, 2);
    renderer.destroy();
    resolveBackup({});
    assert.strictEqual(await late, null);
    assert.strictEqual(renderer.textures.size + renderer.loadingTextures.size, 0, 'no late cache writes after teardown');
  } finally {
    if (clock) Object.defineProperty(global, 'performance', clock);
    else delete global.performance;
  }
}

async function main() {
  const restored = [
    ...require('../../js/games/project-starfall/engine/assets.js').collectAssetPaths(Data),
    ...Object.values(Data.CLASS_ASSETS),
    ...Object.values(Data.PLAYER_ANIMATION_ASSETS).map((animation) => animation.sheet),
    ...Object.values(Data.EQUIPMENT_VISUALS).map((item) => item.atlas && item.atlas.sheet).filter(Boolean),
    Data.MAP_ASSETS.starfallCrossing,
    Data.MAP_ASSETS.greenrootMeadow,
    Data.MAP_ASSETS.eclipseThrone,
    Data.ENVIRONMENT_STRUCTURE_ASSETS.townLandmarks.path,
    'img/project-starfall/ui/start-screen.png',
    'img/project-starfall/ui/start-screen.webp',
    'img/project-starfall/ui/start-screen.avif'
  ];
  for (const assetPath of restored) {
    assert(!assetPath.includes('?'), 'canonical data paths must remain usable as cache keys and filesystem paths');
    const aligned = /\/enemies\/(slimelet|ember-wisp)\.png$/.test(assetPath) ||
      /\/equipment-atlases\/[^/]*(bow|recurve|repeater)-atlas(-v2)?\.png$/.test(assetPath);
    const expected = [sheet, portrait].includes(assetPath) ? revision : assetPath.includes('/animations/enemies/') ? '?v=motion-20261215'
      : assetPath.endsWith('/players/class-actions-v1.png') ? '?v=grip-20261215'
      : assetPath.endsWith('/players/signature-actions-v1.png') ? '?v=carry-20261215'
      : aligned ? '?v=aligned-20261214' : classic;
    assert.strictEqual(assets.getAssetRequestUrl(assetPath), assetPath + expected);
    assert.strictEqual(assets.getAssetRequestUrl(assetPath + expected), assetPath + expected,
      'request revision should be idempotent');
  }
  for (const prefix of ['class', 'signature']) {
    const path = 'img/project-starfall/animations/players/' + prefix + '-actions-v1.png';
    assert.strictEqual(assets.getAssetRequestUrl(path + '?v=old'), path + (prefix === 'class' ? '?v=grip-20261215' : '?v=carry-20261215'));
  }
  for (const name of ['simple-bow', 'oak-longbow', 'ranger-recurve', 'ratchet-repeater']) {
    const atlas = 'img/project-starfall/equipment-atlases/' + name + '-atlas-v2.png';
    assert.strictEqual(assets.getAssetRequestUrl(atlas + revision), atlas + '?v=aligned-20261214');
  }
  for (const id of ['ember-wisp', 'slimelet', 'index-scribe', 'snowglare-wisp', 'eclipse-sovereign']) {
    const path = `img/project-starfall/animations/enemies/${id}-sheet.png`;
    assert.strictEqual(assets.getAssetRequestUrl(path + revision + '#frame=0,0,96,96'),
      path + '?v=motion-20261215#frame=0,0,96,96');
  }
  for (const untouched of [
    '', 'img/games/icons/project-starfall.webp',
    'img/project-starfall/maps/source/old-source.png',
    'https://example.com/img/project-starfall/characters/generic-player.png'
  ]) {
    assert.strictEqual(assets.getAssetRequestUrl(untouched), untouched,
      'other assets and remote URLs should retain their request identity');
  }
  const framePath = `${sheet}#frame=160,320,160,160,960,1600`;
  const before = assets.parseAssetFrame(framePath);
  const revisedFrame = assets.parseAssetFrame(assets.getAssetRequestUrl(framePath));
  assert.deepStrictEqual(revisedFrame, Object.assign({}, before, { path: sheet + revision }),
    'cache revision must preserve sprite crop coordinates and sheet dimensions');
  assert.strictEqual(assets.getAssetRequestUrl(`${sheet}?preview=1&v=old#frame=0,0,160,160`),
    `${sheet}?preview=1&v=stride-20261215#frame=0,0,160,160`);
  assert(rendering.renderAssetImage(portrait, 'Player', 'portrait').includes(`src="${portrait}${revision}"`));
  assert(rendering.renderAssetImage(framePath, 'Player', 'portrait').includes(`${sheet}${revision}`));
  const animationStyle = preview.getAssetPreviewAnimationStyle({
    path: sheet,
    animation: { frameWidth: 160, frameHeight: 160, states: [{ id: 'idle', frames: 6, fps: 5, row: 0 }] }
  });
  assert(animationStyle.includes(sheet + revision));

  const originalImage = global.Image;
  try {
    global.Image = class TestImage {
      constructor() { this.complete = true; this.naturalWidth = 160; }
    };
    const engine = Object.create(ProjectStarfallEngine.prototype);
    Object.assign(engine, {
      state: {}, assets: {}, failedAssets: {},
      getMapCriticalAssetSet: () => [portrait],
      emitAssetLoadProgress() {}, scheduleAssetRefresh() {}, recordAssetLoadResult() {},
      decodeAssetImage: () => Promise.resolve()
    });
    engine.loadAssets();
    assert.strictEqual(engine.assets[portrait].src, portrait + revision);
    const result = await engine.ensureAssetReady(framePath);
    assert.strictEqual(result.path, sheet, 'load results must retain the canonical sheet path');
    assert.strictEqual(engine.assets[sheet].src, sheet + revision);
  } finally {
    if (originalImage === undefined) delete global.Image;
    else global.Image = originalImage;
  }

  const requests = [];
  const texture = {};
  const renderer = createRenderer({ PIXI: { Assets: {
    load: async (url) => { requests.push(['load', url]); return texture; },
    unload: (url) => { requests.push(['unload', url]); }
  } } });
  assert.strictEqual(await renderer.loadTexture(sheet), texture);
  assert.strictEqual(await renderer.loadTexture(sheet), texture);
  assert(renderer.textures.has(sheet), 'Pixi local cache keys must remain canonical');
  renderer.releaseBaseTexture(sheet, texture);
  assert.deepStrictEqual(requests, [['load', sheet + revision], ['unload', sheet + revision]],
    'Pixi load/unload must use the same revised URL without duplicate network loads');
  const image = {};
  let released = false;
  const sharedRenderer = createRenderer({
    getPreviewImage: () => image,
    PIXI: {
      Texture: { from: (source, skipCache) => {
        assert.equal(source, image);
        assert(skipCache);
        return { destroy: () => { released = true; } };
      } },
      Assets: { load: () => { throw Error('duplicate request'); } }
    }
  });
  assert(await sharedRenderer.loadTexture(Data.CLASS_ACTION_SHEET));
  sharedRenderer.deleteBaseTexture(Data.CLASS_ACTION_SHEET);
  assert(released, 'the renderer should release only its private preview texture');
  const fallbackRenderer = createRenderer({ PIXI: { Texture: {
    from: (url) => { assert.strictEqual(url, portrait + revision); return texture; }
  } } });
  assert.strictEqual(await fallbackRenderer.loadTexture(portrait), texture);
  await checkMissingTextures();

  const css = fs.readFileSync(path.join(__dirname, '../../css/games/project-starfall/loading.css'), 'utf8');
  for (const extension of ['png', 'webp', 'avif']) {
    assert(css.includes(`start-screen.${extension}${classic}`), 'title artwork must use the same restored-art revision');
  }
  console.log('Project Starfall restored asset request URL checks passed.');
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
