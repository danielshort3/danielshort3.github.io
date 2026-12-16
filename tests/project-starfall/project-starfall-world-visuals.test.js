'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { createRenderer } = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');

const originalNow = Date.now;
let clock = 1800000000000;

function world(mapId) {
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass('fighter');
  engine.state.party.members = ['archer', 'mage'].map((classId, slot) => ({ id: 'ally-' + classId, slot, classId, level: 4 }));
  engine.changeMap(mapId, { silent: true });
  engine.enemies = [];
  engine.camera.x = engine.camera.y = 0;
  return engine;
}

function partyDefeat() {
  for (const state of ['run', 'basic', 'climb']) {
    const engine = world('greenrootMeadow');
    const member = engine.getActivePrototypePartyMembers()[0];
    const started = clock;
    member.climbing = state === 'climb';
    engine.setActorAnimation(member, state, 8, { force: true, lock: true, loop: state !== 'basic' });
    engine.damagePartyMember(member, member.hp, 'test');
    const position = [member.x, member.y];
    const row = engine.getClassPlayerAnimation(member.classId).states.defeat;
    assert.equal(member.actionLockUntil, 0);
    for (const elapsed of [0, 200, 1000, 3900]) {
      clock = started + elapsed;
      engine.updatePartyMemberAi(member, 0, 1 / 60, clock / 1000, { liveEnemies: [] });
      const snapshot = engine.getPartyRenderSnapshots()[0];
      assert.equal(snapshot.animationFrame.row, row.row);
      assert.equal(snapshot.animationFrame.frameIndex, engine.getWeightedAnimationFrameIndex(row, elapsed / 1000));
      if (elapsed >= 1000) assert.equal(snapshot.animationFrame.frameIndex, row.frames - 1);
      assert.deepEqual([member.x, member.y], position);
      assert(snapshot.indicator.text.endsWith('Down ' + Math.ceil(4 - elapsed / 1000) + 's'));
      assert.equal(snapshot.indicator.fill, 0);
    }
    const down = engine.getPartyRenderSnapshots()[0];
    const canvas = [];
    const pixi = [];
    engine.getAsset = () => ({});
    engine.drawEquipmentRenderLayer = () => {};
    engine.drawAnimationFrame = (ctx, image, frame) => {
      canvas.push([frame.row, frame.frameIndex]);
      return true;
    };
    engine.drawPartyMember({
      save() {}, restore() {}, fillRect() {}, strokeText() {},
      fillText(...args) { canvas.push(args); }
    }, member);
    const renderer = createRenderer({ PIXI: {}, data });
    renderer.renderActorAtlasLayers = () => {};
    renderer.renderActorComposite = actor => {
      pixi.push([actor.animationFrame.row, actor.animationFrame.frameIndex]);
      return true;
    };
    renderer.drawText = (pool, text, x, y) => pixi.push([text, x, y]);
    renderer.drawSolidRect = (pool, x, y, w) => assert(w > 0, 'do not paint a zero-HP sliver');
    renderer.renderParty({ partyMembers: [down] });
    assert.deepEqual(canvas, pixi);
    member.animationState = 'idle';
    engine.normalizePartyMemberRuntime(member, 0);
    assert.equal(engine.getPartyRenderSnapshots()[0].animationFrame.frameIndex, row.frames - 1, 'restored downed member holds the last pose');
    clock = started + 4000;
    engine.updatePartyMemberAi(member, 0, 1 / 60, clock / 1000, { liveEnemies: [] });
    assert.equal(member.hp, member.maxHp);
    assert.notEqual(member.animationState, 'defeat');
    assert(!engine.getPartyRenderSnapshots()[0].indicator.text.includes('Down'));
  }
}

function crowdedEnemies() {
  const engine = world('greenrootMeadow');
  const quest = { active: true, targetEnemyIds: ['slimelet'] };
  const source = data.ENEMIES.find(enemy => enemy.id === 'slimelet');
  const group = [200, 220, 240].map(x => Object.assign(engine.createEnemy(source, engine.runtime.spawnPoints[0]),
    { x, y: 160, hpBarUntil: clock / 1000 + 2, marked: 1 }));
  engine.enemies = group;
  engine.lastCombatTarget = group[0];
  engine.getQuestGuidanceSnapshot = () => quest;
  const width = engine.getWorldViewWidth(1280);
  const height = engine.getWorldViewHeight(640);
  const layout = engine.layoutEnemyCombatIndicators(group, quest, width, height);
  assert.equal(layout.size, 3, 'all three marked quest enemies fit');
  assert.deepEqual(layout, engine.layoutEnemyCombatIndicators([...group].reverse(), quest, width, height));
  const snapshot = engine.buildRendererSnapshot(1280, 720, 640, engine.runtime, {});
  assert.equal(snapshot.enemies.length, 3);
  for (const enemy of group) {
    const item = snapshot.enemies.find(item => item.x === enemy.x);
    assert.deepEqual(item.indicators, layout.get(enemy), 'Pixi consumes the same packed layout as Canvas');
    assert.equal(!!item.indicators.bar.text, enemy === group[0]);
  }
  for (const [x, y] of [[200, 160], [1, 160], [width - 44, 160], [200, 1], [1, 1]]) {
    group.forEach((enemy, index) => Object.assign(enemy, { x: x + index * 20, y }));
    const packed = engine.layoutEnemyCombatIndicators(group, quest, width, height);
    assert(packed.get(group[0])?.bar.text, 'the primary name and HP always retain priority');
    const pieces = [];
    for (const { bar, mark, quest: diamond } of packed.values()) {
      pieces.push(bar,
        { x: mark.x - 8, y: mark.y - 8, w: 16, h: 16 },
        { x: diamond.x - diamond.size, y: diamond.y - diamond.size, w: diamond.size * 2, h: diamond.size * 2 });
    }
    for (const [index, piece] of pieces.entries()) {
      assert(piece.x >= 0 && piece.x + piece.w <= width && piece.y >= 0 && piece.y + piece.h <= height);
      for (const other of pieces.slice(index + 1)) {
        assert(piece.x >= other.x + other.w || other.x >= piece.x + piece.w ||
          piece.y >= other.y + other.h || other.y >= piece.y + piece.h, 'no meter or status overlaps');
      }
    }
  }
}

function portals() {
  const sheets = Object.values(data.PORTAL_ANIMATION_ASSETS).map(animation => animation.sheet);
  const title = createProjectStarfallEngine(null, data);
  assert(!title.getMapCriticalAssetSet('cinderHollow').some(path => sheets.includes(path)));
  const engine = world('cinderHollow');
  for (const paths of [engine.getMapCriticalAssetSet(engine.state.mapId), engine.getCurrentPixiAssetSet()]) {
    for (const sheet of sheets) assert(paths.includes(sheet), 'locked and newly unlocked variants must be ready on this map');
  }
  function portalSnapshot() {
    return engine.buildRendererSnapshot(1280, 720, 640, engine.runtime, {}).runtime.portals;
  }
  const initial = portalSnapshot();
  assert.equal(initial.find(p => p.returnPortal).animationDraw.frame.sheet, data.PORTAL_ANIMATION_ASSETS.standard.sheet);
  assert.equal(initial.find(p => p.bossPortal).animationDraw.frame.sheet, data.PORTAL_ANIMATION_ASSETS.locked.sheet);
  engine.getPortalBlockReason = () => '';
  const unlocked = portalSnapshot().find(p => p.bossPortal);
  assert.equal(unlocked.animationDraw.frame.sheet, data.PORTAL_ANIMATION_ASSETS.boss.sheet);
  const seen = new Set();
  for (let i = 0; i < 16; i += 1) {
    clock += 143;
    seen.add(engine.getPortalAnimationDrawState(unlocked, false).frame.frameIndex);
  }
  assert.equal(seen.size, 6);
  engine.visualQuality = { reduceEffects: true };
  const frozen = engine.getPortalAnimationDrawState(unlocked, false);
  clock += 500;
  assert.deepEqual(engine.getPortalAnimationDrawState(unlocked, false), frozen);
  assert.equal(frozen.frame.frameIndex, 0);
  assert.equal(frozen.blur, 0);
  engine.visualQuality = {};
  const renderer = createRenderer({ PIXI: {}, data });
  renderer.drawShape = renderer.drawSolidRect = renderer.renderPortalLabel = () => {};
  const snapshot = { bounds: { left: 0, right: 10000, top: 0, bottom: 2000 } };
  engine.drawPortalLabel = engine.drawPortalBaseShadow = () => {};
  for (const portal of [...initial, unlocked]) {
    const canvas = [];
    const pixi = [];
    engine.getPortalBlockReason = () => portal.locked ? 'test' : '';
    engine.getAsset = path => ({ path });
    engine.drawAnimationFrame = (ctx, image, frame, x, y, w, h) => {
      canvas.push([image.path, frame.frameIndex, x + w / 2, y + h / 2, w, h, ctx.globalAlpha]);
      assert(Math.abs(y + h * 150 / 160 - portal.y - portal.h) < 0.001, 'art baseline meets the platform');
      return true;
    };
    renderer.getFrameTexture = frame => frame;
    renderer.drawTexture = (pool, frame, x, y, w, h, options) => {
      pixi.push([frame.sheet, frame.frameIndex, x, y, w, h, options.alpha]);
      return true;
    };
    engine.drawPortal({ save() {}, restore() {} }, portal);
    const current = portalSnapshot().find(item => item.id === portal.id);
    renderer.renderPortals({}, { portals: [current] }, snapshot);
    assert.equal(canvas.length, 1);
    assert.deepEqual(canvas, pixi);
  }
  let fallbacks = 0;
  engine.getAsset = renderer.getFrameTexture = () => null;
  engine.drawProceduralPortal = () => { fallbacks += 1; };
  engine.drawPortal({}, unlocked);
  const graphics = {
    ellipse() { fallbacks += 1; return this; }, stroke() {}, rect() { return this; }, fill() {}
  };
  renderer.renderPortals(graphics, { portals: [unlocked] }, snapshot);
  assert.equal(fallbacks, 3, 'Canvas fallback and both Pixi rings remain visible on load failure');
  const town = world('starfallCrossing');
  assert(!town.getCurrentPixiAssetSet().some(path => sheets.includes(path)), 'Starstone gates and shop facades use their own art');
  const gate = town.runtime.portals.find(portal => /starstone/.test(portal.portalStyle));
  assert.equal(town.getPortalAnimationDrawState(gate, false), null);
  const core = [];
  const path = { moveTo() { return this; }, lineTo() { return this; }, closePath() { return this; },
    fill() { return this; }, stroke() { return this; }, ellipse() { return this; }, rect() { return this; },
    save() {}, restore() {}, beginPath() {}, fillRect() {},
    arc(x, y, r) { core.push([x, y, r]); }, circle(x, y, r) { core.push([x, y, r]); return this; } };
  town.drawStarstoneGate(path, gate, false);
  renderer.renderPortals(path, { portals: [gate] }, { ...snapshot, nowSec: town.getPoseTime() });
  assert.equal(core.length, 2);
  assert.deepEqual(core[0], core[1]);
}

function townDoorsAndLadders() {
  const engine = world('starfallCrossing');
  const order = [];
  engine.drawMapStations = () => order.push('stations');
  engine.drawQuestNpc = (ctx, npc) => order.push(npc.servicePanelId);
  engine.drawStaticMapGeometry({}, engine.runtime, 'actors');
  assert(order.indexOf('plinko') > order.indexOf('stations'), 'the machine must not cover the Plinko Host');
  const renderer = createRenderer({ PIXI: {}, data });
  const ui = Object.create(ProjectStarfallUi.prototype);
  ui.engine = engine;
  ui.getPortalTransitionTarget = () => assert.fail('Up should catch the ladder before entering a nearby door');
  const canvas = [];
  const pixi = [];
  const ctx = { save() {}, restore() {}, strokeText() {}, fillText: (...args) => canvas.push(args) };
  renderer.drawText = (pool, text, x, y) => pixi.push([text, x, y]);
  for (const map of data.MAPS.filter(map => map.portals?.some(p => p.shopDoor))) {
    engine.changeMap(map.id, { silent: true });
    const { portals, climbables } = engine.runtime;
    const player = engine.state.player;
    for (const ladder of climbables) {
      for (const offset of [0, -20, 20, -40, 40, -50, 50]) {
        for (const depth of [6, ladder.h / 2, ladder.h - 6, ladder.h]) {
          Object.assign(player, {
            x: ladder.x + (ladder.w - player.w) / 2 + offset,
            y: ladder.y + depth - player.h, grounded: depth === ladder.h,
            groundedPlatformId: ladder.bottomPlatformId, groundedPlatformIndex: ladder.bottomPlatformIndex
          });
          if (!engine.getOverlappingClimbable(player, -1)) continue;
          const { portalId } = engine.updateActiveStation();
          if (Math.abs(offset) <= 20 || player.grounded) {
            assert.equal(portalId, '', ladder.id + ' must have an unobstructed climbing lane');
          } else if (portalId) {
            assert.equal(ui.startPortalTransition(), false, ladder.id + ' airborne grab');
          }
        }
      }
    }
    const shops = portals.filter(p => p.shopDoor);
    for (const door of shops) {
      const center = door.x + door.w / 2;
      player.grounded = true;
      player.x = center - player.w / 2;
      player.y = door.y + door.h - player.h;
      assert.equal(engine.updateActiveStation().portalId, door.id, 'Up opens ' + door.id);
      for (const other of shops) {
        if (door === other || door.y !== other.y) continue;
        assert(Math.abs(door.x - other.x) >= (door.facadeWidth + other.facadeWidth) / 2,
          door.id + ' overlaps ' + other.id);
      }
      const width = engine.getWorldViewWidth();
      for (const left of [center - width - 30, center - width / 2, center - 48, center + 20]) {
        engine.camera.x = left;
        engine.drawPortalLabel(ctx, door, false);
        renderer.renderPortalLabel({}, door, engine.runtime, { camera: { x: left, w: width } }, false);
        assert.deepEqual(canvas, pixi, door.id + ' label parity');
        const visible = center > left && center < left + width;
        assert.equal(canvas.length, visible ? 1 : 0, 'offscreen shops must not stack over visible buildings');
        if (visible) assert.equal(canvas[0][1], center, 'label tracks its own door through camera motion');
        canvas.length = pixi.length = 0;
      }
    }
  }
}

function stationLabels() {
  const engine = world('starfallCrossing');
  const player = engine.state.player;
  const shop = engine.runtime.stations.find(station => station.id === 'shop');
  const labels = [];
  const ctx = { globalAlpha: 1, save() {}, restore() {}, strokeText() {}, fillText(label) { labels.push(label); } };
  Object.assign(player, { x: shop.x - 138, y: shop.y + shop.h - player.h, activeStation: '' });
  engine.drawStationLabels(ctx);
  assert(labels.includes(shop.name), 'the service name stays readable on approach');
  player.activeStation = shop.id;
  engine.drawStationLabels(ctx);
  assert.equal(labels.filter(label => label === shop.name).length, 1, 'no duplicate label under the action prompt');
  player.activeStation = '';
  player.y -= 128;
  engine.drawStationLabels(ctx);
  assert.equal(labels.filter(label => label === shop.name).length, 1, 'do not label other tiers');
}

function npcLabels() {
  const engine = world('greenrootMeadow');
  const player = engine.state.player;
  const labels = [];
  const ids = ['near', 'distant', 'target', 'active'];
  engine.runtime.questNpcs = ids.map((id, index) => ({ id, x: player.x + 200 * index, y: player.y, w: 40, h: 70 }));
  engine.drawQuestNpcLabel = (ctx, npc) => labels.push(npc.id);
  engine.drawQuestNpcLabels({}, {});
  assert.deepEqual(labels.splice(0), ids);
  engine.enemies = [{ hp: 1, aggroUntil: clock / 1000 + 1 }];
  player.activeQuestNpcId = 'active';
  engine.drawQuestNpcLabels({}, { active: true, targetNpcId: 'target' });
  assert.deepEqual(labels.splice(0), ['near', 'target', 'active']);
  clock += 1100;
  engine.drawQuestNpcLabels({}, {});
  assert.deepEqual(labels, ids);
}

try {
  Date.now = () => clock;
  partyDefeat();
  crowdedEnemies();
  portals();
  townDoorsAndLadders();
  stationLabels();
  npcLabels();
} finally {
  Date.now = originalNow;
}

console.log('Starfall party defeat, crowded indicators, portal frames and NPC labels passed.');
