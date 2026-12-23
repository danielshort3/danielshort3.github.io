'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { getMapSpawnPopulation, getMapEnemyPopulationWeights, createMapBalanceReport } = require('./project-starfall-balance-harness.js');
const { createTrainingController, continueTrainingDrop, tryTrainingCleave, TRAINING_PROTOCOL, getPublicTrainingMaps, getTrainingCohorts, getEligibleTrainingClasses, prepareTrainingPlayer, useTrainingConsumables, assessTrainingLoot, classifyTrainingPhase, selectTrainingRoute, getTrainingLinkLandingX, getTrainingRampDirection, isTrainingDropTraversable, prepareTrainingDropLink, findTrainingRoute, runTrainingScenario } = require('./project-starfall-training-harness.js');
const { compareTrainingReports, compareTrainingRouteScopes, toCsv } = require('../../build/compare-project-starfall-training.js');

assert.strictEqual(TRAINING_PROTOCOL.warmupSeconds, 60);
assert.strictEqual(TRAINING_PROTOCOL.measuredSeconds, 300);
assert.strictEqual(new Set(TRAINING_PROTOCOL.seeds).size, 3);
const vacantPocket = { hasRoute: true, atCombatPocket: true, localEnemyAlive: false, pendingLocalRespawn: true, moving: false, navigationInput: false };
assert.strictEqual(classifyTrainingPhase(vacantPocket), 'respawnWaiting', 'a stationary cleared pocket with a pending local replacement is waiting even when remote enemies live');
assert.strictEqual(classifyTrainingPhase({ ...vacantPocket, navigationInput: true }), 'travel', 'walking toward another pocket remains travel even if the whole map is empty');
assert.strictEqual(classifyTrainingPhase({ ...vacantPocket, moving: true }), 'travel', 'continued physical movement cannot count as stationary respawn waiting');
assert.strictEqual(classifyTrainingPhase({ ...vacantPocket, pendingLocalRespawn: false }), 'travel', 'an unrelated distant replacement is not evidence of local respawn waiting');
assert.strictEqual(classifyTrainingPhase({ ...vacantPocket, localEnemyAlive: true }), 'travel', 'a nearby live target means the pocket is not awaiting respawns');
assert.strictEqual(classifyTrainingPhase({ ...vacantPocket, combat: true }), 'combat');
assert.strictEqual(classifyTrainingPhase({ ...vacantPocket, recovery: true }), 'recovery');
const routeFixture = { platforms: [{ id: 'a' }, { id: 'b' }, { id: 'c' }], trainingRoute: { routePlatformIds: ['a', 'b', 'c'] } };
const authoredRoute = { trainingRoute: { mainPlatformIds: ['a', 'b'], optionalPlatformIds: ['c'] } };
assert.deepStrictEqual(selectTrainingRoute(authoredRoute, routeFixture, {}).platformIds, ['a', 'b']);
assert.deepStrictEqual(selectTrainingRoute(authoredRoute, routeFixture, { routeScope: 'optional' }).platformIds, ['c']);
assert.deepStrictEqual(selectTrainingRoute(authoredRoute, routeFixture, { routeScope: 'full' }).platformIds, ['a', 'b', 'c']);
assert.strictEqual(selectTrainingRoute({}, routeFixture, {}).fallback, true, 'missing authored circuits remain explicitly diagnostic');
assert.deepStrictEqual(selectTrainingRoute({}, routeFixture, { routePlan: { mainPlatformIds: ['a', 'missing'] } }).missingPlatformIds, ['missing'], 'shared before/after circuit cannot silently drop unavailable terrain');
assert.throws(() => selectTrainingRoute(authoredRoute, routeFixture, { routeScope: 'invented' }), /route/);
const routePlatforms = [{ x: 0, w: 1000, y: 200 }, { x: 1000, w: 1000, y: 400 }, { x: 0, w: 2000, y: 500 }];
const wideFlat = { x: 1460, w: 820, y: 960 };
const risingRamp = { x: 1460, w: 280, y: 960, y2: 780, shape: 'slope' };
assert.strictEqual(getTrainingRampDirection({ type: 'ramp-up' }, wideFlat, risingRamp), 1, 'ascending direction follows the actual slope even when the broad flat center is to its right');
assert.strictEqual(getTrainingRampDirection({ type: 'ramp-down' }, risingRamp, wideFlat), -1);
const directDrop = { from: 0, to: 1, type: 'drop', exitX: 970, entryX: 990 };
assert.strictEqual(getTrainingLinkLandingX(directDrop, routePlatforms, 40), 1022, 'drop destination lies inside actual landing terrain');
assert.strictEqual(isTrainingDropTraversable(directDrop, routePlatforms, { speed: 240, bodyWidth: 40 }), true);
assert.strictEqual(isTrainingDropTraversable({ ...directDrop, exitX: 800 }, routePlatforms, { speed: 240, bodyWidth: 40 }), false, 'ordinary fall cannot cross a large gap before passing the floor');
const ladderDrop = { from: 0, to: 2, type: 'drop', exitX: 500, entryX: 500 };
const clearDrop = prepareTrainingDropLink(ladderDrop, routePlatforms, [{ x: 488, y: 200, w: 24, h: 300 }], { speed: 240, bodyWidth: 40 });
assert(Math.abs(clearDrop.exitX - 500) >= 90 && clearDrop.type === 'drop', 'step clear of ladder auto-mount before issuing real down+jump');
const physicalGraph = [[directDrop, { from: 0, to: 2, type: 'ladder-down', exitX: 200, entryX: 200 }], [], [{ from: 2, to: 1, type: 'ladder-up', exitX: 1700, entryX: 1700 }]];
assert.strictEqual(findTrainingRoute(physicalGraph, routePlatforms, 0, 1, 950, 1300, { speed: 240, bodyWidth: 40 }).link, directDrop, 'actual walking and climbing duration beats a long ladder detour with fewer topology penalties');
for (const classId of ['fighter', 'archer', 'mage']) {
  const engine = createProjectStarfallEngine(null, data);
  const loadout = prepareTrainingPlayer(data, engine, classId, 28);
  engine.state.player.mp = 0;
  engine.state.player.resource = engine.getStats().secondaryResourceMax;
  useTrainingConsumables(engine, loadout);
  assert(engine.state.player.mp > 0, `${classId}: full secondary meter must not prevent the real tonic from restoring depleted MP`);
  assert.strictEqual(engine.state.consumables[loadout.potionIds[1]], 98, `${classId}: tonic consumes real inventory`);
  assert(loadout.attackMpReserve > 0 && loadout.mobilitySkills.every((skill) => skill.mpCost > 0 && skill.movementEffect.mode !== 'leap'), 'travel skills retain a real attack-cost reserve and exclude unverified leap arcs');
  const usable = data.SHOP_ITEMS.find((item) => item.slot === 'weapon' && item.level <= 28 && item.classId === classId);
  const coinsBefore = engine.state.player.currency;
  const assessed = assessTrainingLoot(engine, { kind: 'equipment', quantity: 1 }, usable);
  assert.strictEqual(assessed.equippableEquipment, 1, 'usefulness uses production class and level requirements');
  assert.strictEqual(assessed.potentialEquipmentResale, engine.getItemSellValue(usable));
  assert.strictEqual(assessTrainingLoot(engine, { kind: 'equipment', quantity: 1 }, { ...usable, level: 99 }).equippableEquipment, 0, 'high-level drops cannot be counted as currently equippable');
  assert.strictEqual(engine.state.player.currency, coinsBefore, 'appraisal never sells loot or fabricates earned currency');
}
// A quote needs a real vendor and the same delivered base stats used by
// purchase. The catalog control deliberately keeps the unadjusted numbers.
const shopping = { mapId: 'frostfenOutskirts', equipmentProfile: 'receipts-v1', supplyProfile: 'realistic' };
{
  const engine = createProjectStarfallEngine(null, data);
  const report = prepareTrainingPlayer(data, engine, 'guardian', 45, shopping);
  const { player } = engine.state;
  const { purchases, displaced, offers } = report.equipmentPlan;
  assert(report.mapReachable && purchases.length > 0);
  assert(displaced.some(entry => entry.id === 'guardian_tower_shield' && entry.remaining < entry.cost));
  assert(offers.some(entry => entry.id === 'frostfen_silver_saber' && entry.available && entry.classEligible && entry.affordable));
  assert.strictEqual(offers.length, data.SHOP_ITEMS.length);
  const projected = engine.getStats();
  const unspent = { base: player.baseSkillPoints, advanced: player.advancedSkillPoints };
  engine.state.equipment = {};
  engine.state.inventory = [];
  player.currency = report.equipmentBudget;
  for (const offer of purchases) {
    engine.changeMap(offer.shopMapId, { silent: true });
    const npc = engine.getQuestNpcById(offer.vendorId);
    player.x = npc.x;
    player.y = npc.y;
    engine.updateActiveStation();
    assert(engine.talkToNpc());
    const before = player.currency;
    assert(engine.buyShopVendorEntry(offer.entryId));
    assert.strictEqual(before - player.currency, offer.cost);
    const item = engine.state.inventory.at(-1);
    assert.strictEqual(item.id, offer.id);
    assert(engine.equipItem(item.uid));
  }
  engine.changeMap(shopping.mapId, { silent: true });
  engine.invalidateStatsCache();
  assert.deepStrictEqual(engine.getStats(), projected);
  assert.deepStrictEqual(report.unspent, unspent);
  assert.strictEqual(report.equipmentBudget - report.equipmentSpent, player.currency);
}
{
  const base = prepareTrainingPlayer(data, createProjectStarfallEngine(null, data), 'fighter', 45, shopping);
  const saber = base.equipmentPlan.offers.find(entry => entry.id === 'frostfen_silver_saber');
  assert(saber.classEligible && saber.levelEligible && saber.affordable && saber.listed && !saber.available);
  assert(!base.mapReachable && !base.equipmentIds.includes(saber.id));
  const legacy = prepareTrainingPlayer(data, createProjectStarfallEngine(null, data), 'fighter', 45);
  assert.strictEqual(legacy.equipmentProfile, 'catalog-v1');
  assert(legacy.equipmentIds.includes(saber.id));
}
assert.throws(() => prepareTrainingPlayer(data, null, 'mage', 45, { equipmentProfile: 'typo' }), /equipment profile/);
for (const [rankProfile, base, branch, cleave, held] of [
  ['tiers-v1', 10, 10, 14, 0], ['bank-v1', 15, 5, 14, 5], ['spend-v1', 15, 5, 15, 0]
]) {
  const build = prepareTrainingPlayer(data, createProjectStarfallEngine(null, data), 'berserker', 45, { rankProfile });
  assert.strictEqual(build.skills.fighter_damage_mastery, base);
  assert.strictEqual(build.skills.berserker_damage_mastery, branch);
  assert.strictEqual(build.skills.berserker_blood_cleave, cleave);
  assert.strictEqual(build.unspent.advanced, held);
}
assert.throws(() => prepareTrainingPlayer(data, null, 'mage', 45, { rankProfile: 'typo' }), /rank profile/);
assert.throws(() => prepareTrainingPlayer(data, null, 'mage', 45, { driverProfile: 'typo' }), /driver profile/);
// Recreate the foot of the fourth Bramble ramp with the boss on the
// continuing floor. Freeze its AI to isolate pursuit from knockback.
function checkBossDescent(driverProfile, fps) {
  const originalNow = Date.now;
  let frame = 0;
  try {
    Date.now = () => Date.UTC(2026, 11, 19) + frame * 1000 / fps;
    const engine = createProjectStarfallEngine(null, data);
    const loadout = prepareTrainingPlayer(data, engine, 'berserker', 29, {
      driverProfile, rankProfile: 'spend-v1', equipmentProfile: 'receipts-v1',
      skillProfile: 'competent', supplyProfile: 'realistic', difficulty: 'veteran', mapId: 'banditRidgeCamp'
    });
    engine.changeMap('brambleDepths', { silent: true });
    const boss = engine.enemies.find(enemy => enemy.id === 'brambleking');
    const lane = engine.getPlatformById('bramble_depths_solid_lane_04');
    const player = engine.state.player;
    engine.enemies = [boss];
    const stand = (actor, x) => Object.assign(actor, {
      x, y: lane.y - actor.h, vx: 0, vy: 0, grounded: true, groundedPlatformId: lane.id, groundedPlatformIndex: lane.index
    });
    stand(player, 2391);
    stand(boss, 2610);
    const driver = createTrainingController(engine, 'berserker', loadout, null, { platformIds: [lane.id] }, boss);
    let dropAt = null;
    let reached = false;
    for (; frame < 14 * fps; frame += 1) {
      const step = driver.drive(frame / fps, 1 / fps);
      if (engine.input.down && engine.input.jump && dropAt == null) dropAt = frame / fps;
      if (!step.outsideWeaponRange) {
        reached = true;
        break;
      }
      engine.frameId += 1;
      engine.invalidateFrameStatsCache();
      engine.updatePlayer(1 / fps);
    }
    return { reached, dropAt, ...driver.summary() };
  } finally {
    Date.now = originalNow;
  }
}
for (const fps of [30, 60, 120]) {
  const old = checkBossDescent('commit-v1', fps);
  assert(!old.reached && old.dropAt == null && old.diagnostics.stalledReversals >= 2);
  const next = checkBossDescent('commit-v2', fps);
  assert(next.reached, `Brambleking must be in weapon range at ${fps} Hz`);
  assert(next.dropAt >= 8 && next.dropAt < 10, 'retry via a real down+jump after the first failed approach');
  assert.strictEqual(next.diagnostics.retries, 1);
  assert(next.stuckSeconds < old.stuckSeconds);
}
// Returning to Rustcoil after hunting on Thornpath crosses the first
// ramp on the way to a different branch. Do it without a mobility skill.
for (const fps of [30, 60, 120]) {
  const originalNow = Date.now;
  let frame = 0;
  try {
    Date.now = () => Date.UTC(2026, 11, 19) + frame * 1000 / fps;
    const engine = createProjectStarfallEngine(null, data);
    const loadout = prepareTrainingPlayer(data, engine, 'sniper', 25, {
      driverProfile: 'commit-v2', skillProfile: 'competent', supplyProfile: 'realistic', difficulty: 'ascendant'
    });
    engine.state.routeProgress.forest.killsByMap.thornpathThicket = 24;
    engine.changeMap('thornpathThicket', { silent: true });
    const hero = engine.state.player;
    hero.mp = 3;
    engine.state.consumables.standard_resource_tonic = 0;
    const gate = engine.runtime.portals.find(portal => portal.id === 'thornpath_rustcoil_outpost');
    const driver = createTrainingController(engine, 'sniper', { ...loadout, mobilitySkills: [] }, gate);
    let dropped = false;
    for (; frame < 22 * fps && hero.activePortalId !== gate.id; frame += 1) {
      driver.drive(frame / fps, 1 / fps);
      if (engine.input.down && engine.input.jump) dropped = true;
      engine.frameId += 1;
      engine.invalidateFrameStatsCache();
      engine.updatePlayer(1 / fps);
      engine.updateActiveStation();
    }
    assert.strictEqual(hero.activePortalId, gate.id, `reach the upper branch at ${fps} Hz`);
    assert(dropped, 'walk past the first ramp using a real drop through it');
    assert.strictEqual(driver.summary().stuckSeconds, 0);
    assert(engine.tryEnterActivePortal());
    assert.strictEqual(engine.state.mapId, 'rustcoilOutpost');
  } finally {
    Date.now = originalNow;
  }
}
// The portal is on the original floor past a rising one-way ramp.
for (const fps of [30, 60, 120]) {
  const initialTime = Date.UTC(2026, 11, 19);
  const originalNow = Date.now;
  let frame = 0;
  try {
    Date.now = () => initialTime + frame * 1000 / fps;
    const engine = createProjectStarfallEngine(null, data);
    const loadout = prepareTrainingPlayer(data, engine, 'mage', 6, {
      driverProfile: 'commit-v1', rankProfile: 'spend-v1', equipmentProfile: 'receipts-v1',
      skillProfile: 'competent', supplyProfile: 'realistic', difficulty: 'ascendant'
    });
    engine.changeMap('starfallCrossing', { silent: true });
    const hero = engine.state.player;
    hero.hp = engine.getStats().maxHp * 0.45;
    hero.mp = Math.floor(engine.getStats().maxMp * 0.35);
    const gate = engine.runtime.portals.find((portal) => portal.id === 'crossing_greenroot');
    const driver = createTrainingController(engine, 'mage', { ...loadout, mobilitySkills: [] }, gate);
    for (; frame < 12 * fps && hero.activePortalId !== gate.id; frame += 1) {
      driver.drive(frame / fps, 1 / fps);
      engine.frameId += 1;
      engine.invalidateFrameStatsCache();
      engine.update(1 / fps);
    }
    assert.strictEqual(hero.activePortalId, gate.id, `the Mage must walk back to the portal at ${fps} Hz`);
    assert.strictEqual(driver.summary().stuckSeconds, 0);
    assert(engine.usePortal(gate.id));
    assert.strictEqual(engine.state.mapId, 'greenrootMeadow');
  } finally {
    Date.now = originalNow;
  }
}
{
  const slope = { shape: 'slope', x: 2720, w: 280 };
  const original = { from: 13, to: 12, type: 'drop', exitX: 2777, goal: 'lower' };
  const back = { from: 22, to: 13, type: 'ramp-down' };
  const direct = { from: 22, to: 12, type: 'drop', exitX: 2787 };
  const ontoFloor = { from: 22, to: 13, type: 'drop', exitX: 2860 };
  const floor = { index: 13, id: 'underneath' };
  const foot = { ...back, entryX: 2720 };
  assert.strictEqual(continueTrainingDrop(null, slope, floor, foot, [ontoFloor], 2820), ontoFloor,
    'pursuing a target under the slope must not return to the same ramp entrance');
  assert.strictEqual(continueTrainingDrop(null, slope, floor, foot, [ontoFloor], 2650), foot);
  assert.strictEqual(continueTrainingDrop(null, slope, floor, { ...foot, entryX: 3000 }, [ontoFloor], 2820), ontoFloor);
  assert.strictEqual(continueTrainingDrop(null, slope, floor, foot, [], 2820), foot);
  assert.strictEqual(continueTrainingDrop(original, slope, { id: 'lower' }, back, [back, ontoFloor, direct]), direct);
  assert.strictEqual(continueTrainingDrop(original, slope, { id: 'lower' }, back, [back, ontoFloor]), ontoFloor,
    'drop through the ramp onto the floor under it if the destination requires two drops');
  assert.strictEqual(continueTrainingDrop(original, slope, { id: 'other' }, back, [direct]), back);
  assert.strictEqual(continueTrainingDrop(original, slope, { id: 'lower' }, back, [back]), back);
  assert.strictEqual(continueTrainingDrop({ ...original, exitX: 2610 }, slope, { id: 'lower' }, back, [direct]), back);
}
{
  const engine = createProjectStarfallEngine(null, data);
  const profile = prepareTrainingPlayer(data, engine, 'berserker', 45, {
    driverProfile: 'commit-v1', rankProfile: 'spend-v1', supplyProfile: 'realistic'
  });
  assert.strictEqual(profile.driverProfile, 'commit-v1');
  engine.changeMap('frostfenOutskirts', { silent: true });
  const player = engine.state.player;
  const skill = data.SKILLS.find(entry => entry.id === 'berserker_blood_cleave');
  const wisp = engine.createEnemy(data.ENEMIES.find(entry => entry.id === 'snowglareWisp'), { x: 200, platformIndex: 0 });
  Object.assign(player, { x: 200, y: 300, facing: -1, grounded: true, mp: 4 });
  Object.assign(wisp, { x: 235, y: 394, hp: 9999, maxHp: 9999 });
  engine.enemies = [wisp];
  engine.invalidateStatsCache();
  const tryCleave = () => tryTrainingCleave(engine, skill, wisp);
  assert(!engine.isPlayerMeleeAligned(wisp));
  for (const mp of [1, 3]) {
    player.mp = mp;
    assert(!tryCleave());
    assert.strictEqual(player.mp, mp);
    assert.strictEqual(player.facing, -1);
  }
  player.mp = 4;
  player.skillCooldowns[skill.id] = Date.now() / 1000 + 10;
  assert(!tryCleave());
  delete player.skillCooldowns[skill.id];
  player.y += 350;
  assert(!tryCleave(), 'a nearby x coordinate does not guarantee a hit');
  player.y -= 350;
  assert(tryCleave(), 'four MP buys a real wind-up');
  assert.strictEqual(player.mp, 0);
  assert.strictEqual(player.facing, 1);
  assert.strictEqual(engine.pendingSkillActions.length, 1);
  assert.strictEqual(wisp.hp, 9999, 'no early contact');
}
assert.strictEqual(getPublicTrainingMaps(data).length, 13);
assert.strictEqual(getEligibleTrainingClasses(data, 24).length, 3);
assert.strictEqual(getEligibleTrainingClasses(data, 25).length, 12);
const maps = getPublicTrainingMaps(data);
const cohorts = getTrainingCohorts(data);
maps.forEach((map) => assert(cohorts.some((cohort) => cohort.mapIds.includes(map.id)), `${map.id}: covered by comparison or explicit standalone cohort`));
cohorts.forEach((cohort) => cohort.mapIds.forEach((id) => {
  const map = maps.find((candidate) => candidate.id === id);
  assert(cohort.level >= map.levelRange[0] && cohort.level <= map.levelRange[1], `${id}: comparison level is inside authored range`);
}));

const weightedMap = { enemies: ['glassback'], waveMax: 500, waveDelay: 999, spawnGroups: [
  { id: 'a', population: 2, maxPopulation: 4, partyBonusPerMember: 1, partyScaling: 'section-count', respawnSeconds: 3, enemyWeights: [{ enemyId: 'glassback', weight: 1 }] },
  { id: 'b', population: 6, respawnSeconds: 7, enemyWeights: [{ enemyId: 'faultSkitter', weight: 3 }, { enemyId: 'riftLantern', weight: 1 }] }
] };
assert.deepStrictEqual(getMapSpawnPopulation(weightedMap).population, 8, 'ignore obsolete map-wide cap when authored groups exist');
assert.strictEqual(getMapSpawnPopulation(weightedMap).respawnSeconds, 6, 'cadence weighted by real population');
assert.strictEqual(getMapSpawnPopulation(weightedMap, 3).population, 10, 'party population respects group-specific cap');
assert.strictEqual(getMapSpawnPopulation({ spawnGroups: [{ population: 5, maxPopulation: 9, partyBonusPerMember: 2, partyScaling: 'none' }] }, 3).population, 5, 'groups without authored party scaling remain fixed');
const weights = Object.fromEntries(getMapEnemyPopulationWeights(data, weightedMap).map((entry) => [entry.enemy.id, entry.weight]));
assert.deepStrictEqual(weights, { glassback: 0.25, faultSkitter: 0.5625, riftLantern: 0.1875 });
const cappedMap = { spawnGroups: [{ id: 'support', population: 10, maxPopulation: 14, partyScaling: 'section-count', partyBonusPerMember: 2, enemyMaxAlive: { glowcapHealer: 1 }, enemyWeights: [{ enemyId: 'glowcapHealer', weight: 8 }, { enemyId: 'orebackBeetle', weight: 2 }] }] };
assert.strictEqual(getMapEnemyPopulationWeights(data, cappedMap).find((entry) => entry.enemy.id === 'glowcapHealer').weight, 0.1, 'formula composition respects the authored single-healer cap');
assert.strictEqual(getMapEnemyPopulationWeights(data, cappedMap, 3).find((entry) => entry.enemy.id === 'glowcapHealer').weight, 1 / 14, 'party expansion never expands a single-healer cap');
const report = createMapBalanceReport(data, createProjectStarfallEngine, { classIds: ['fighter'] });
const field = report.maps.find((map) => map.id === 'greenrootMeadow');
const tuning = report.mapTuning.maps.find((map) => map.mapId === field.id);
assert.strictEqual(field.evidenceKind, 'formula-estimate');
assert.strictEqual(report.maps.find((map) => map.id === 'cinderHollow').trainingXpMultiplier, 0.93, 'formula estimates disclose the same authored multiplier as measured kills');
assert(Math.abs(tuning.metrics.routeCycleSeconds - field.waveMax / tuning.metrics.killsPerMinute * 60) < 0.3, 'route cycle converts kills/minute to seconds');
{
  const engine = createProjectStarfallEngine(null, data);
  engine.changeMap(field.id, { silent: true });
  const { rampConnections, climbables, trainingRoute } = engine.runtime;
  const links = trainingRoute.traversalMix.links;
  assert(rampConnections.length > 0 && climbables.length > 0, 'Greenroot must exercise both ramp and ladder travel');
  assert.strictEqual(links['ramp-up'] + links['ramp-down'], rampConnections.length * 4, 'routing retains both legs in each direction');
  const verticalTrips = (rampConnections.length + climbables.length) * 2;
  const allTrips = verticalTrips + (links.walk || 0) + links.jump + links.drop;
  assert.strictEqual(tuning.metrics.nonCombatTraversalPercent, Math.round(1000 * verticalTrips / allTrips) / 10,
    'Greenroot travel counts one traversal per ramp or ladder direction, including each ramp exactly once');
}

const originalRandom = Math.random;
const originalNow = Date.now;
const originalPerformanceNow = performance.now;
const options = { mapId: 'orebackQuarry', level: 28, classId: 'fighter', seed: 137, warmupSeconds: 5, measuredSeconds: 20 };
const first = runTrainingScenario(data, createProjectStarfallEngine, options);
const second = runTrainingScenario(data, createProjectStarfallEngine, options);
assert.deepStrictEqual(first, second, 'same clock and seed replay exact real-engine rewards, inputs and movement');
assert.strictEqual(Math.random, originalRandom, 'restore random after run');
assert.strictEqual(Date.now, originalNow, 'restore clock after run');
assert.strictEqual(performance.now, originalPerformanceNow, 'restore monotonic clock after run');
assert.strictEqual(first.evidenceKind, 'observed-engine');
assert(first.totals.kill > 0 && first.totals.xp > 0 && first.totals.damage > 0, 'real attacks kill enemies and produce actual awards');
assert.strictEqual(first.invalidCoordinates, 0);
assert.strictEqual(first.partyDownMemberSeconds, 0, 'solo runs have no companion recovery time');
assert(Math.abs(Object.values(first.phases).reduce((sum, value) => sum + value, 0) - 20) < 0.01, 'phases account for measured window only');
assert.strictEqual(first.leaderXpPerMinute, Math.round(first.totals.xp * 3 * 1000) / 1000, 'XP/min uses awarded measured XP');
assert(first.loadout.equipmentSpent <= first.loadout.equipmentBudget, 'legal shop-budget control');
assert.strictEqual(Math.round(first.route.stuckSeconds * first.fps), first.route.diagnostics.stallFrames);
assert(first.route.diagnostics.turns.length <= 12);
assert(first.route.visitedPlatformIds.length > 0, 'player moves to real hunting terrain');
assert(first.loadout.skills.fighter_heavy_strike <= 20, 'skill caps respected');
// A recovered ally can take a lethal hit later in that same update.
{
  let tick = 0;
  const create = (...args) => {
    const engine = createProjectStarfallEngine(...args);
    const update = engine.update.bind(engine);
    engine.update = delta => {
      tick += 1;
      const member = engine.state.party.members[0];
      if (tick === 3) member.defeatedUntil = Date.now() / 1000;
      update(delta);
      if (tick === 1 || tick === 3) {
        assert(member.hp > 0);
        assert(engine.damagePartyMember(member, member.hp, 'test'));
        assert(!engine.damagePartyMember(member, 1, 'test'));
      }
    };
    return engine;
  };
  const result = runTrainingScenario(data, create, {
    mapId: 'greenrootMeadow', level: 5, classId: 'fighter', seed: 137,
    party: true, fps: 30, warmupSeconds: 1 / 30, measuredSeconds: 3 / 30
  });
  assert.strictEqual(tick, 4);
  assert.strictEqual(result.partyDeaths, 1, 'exclude the warmup hit and count the second defeat');
  assert.deepStrictEqual(Object.values(result.partyDownsByMember), [1]);
  assert.strictEqual(result.partyDownMemberSeconds, 0.1, 'all three samples still show recovery');
}
const party = runTrainingScenario(data, createProjectStarfallEngine, { ...options, party: true });
const activity = party.companionCombat;
assert.strictEqual(first.companionCombat, null);
assert(activity.starts > 0 && activity.releases > 0 && activity.hits > 0, 'real offensive contacts, separate from support');
assert.strictEqual(activity.attempts, activity.rejected + activity.supportSkills + activity.starts);
assert.strictEqual(activity.starts + activity.carriedIn, activity.interrupted + activity.missedAtRelease + activity.releases + activity.pending);
assert(activity.shots <= activity.releases);
assert(party.population.population >= first.population.population, 'runtime companion mode uses group party scaling');
assert(party.limitations.some((text) => text.includes('companions use authored AI')), 'do not misrepresent companion party as three human budgets');
assert(party.partyDownMemberSeconds >= 0 && party.partyDownMemberSeconds <= 2 * options.measuredSeconds, 'two companions contribute at most two down member-seconds per measured second');
assert(Math.abs(Object.values(party.partyDownSecondsByMember).reduce((sum, value) => sum + value, 0) - party.partyDownMemberSeconds) <= 0.002, 'per-companion recovery durations reconcile with the measured party total');
assert.strictEqual(Object.values(party.partyDownsByMember).reduce((sum, value) => sum + value, 0), party.partyDeaths, 'per-companion down transitions reconcile without counting each recovery frame as a new down');
assert.throws(() => runTrainingScenario(data, createProjectStarfallEngine, { ...options, level: 2 }), /outside/);
assert.throws(() => runTrainingScenario(data, createProjectStarfallEngine, { ...options, classId: 'guardian', level: 24 }), /Ineligible/);
assert.throws(() => runTrainingScenario(data, createProjectStarfallEngine, { ...options, measuredSeconds: 0 }), /positive/);
assert.throws(() => runTrainingScenario(data, createProjectStarfallEngine, { ...options, fps: 1 }), /FPS/);
// Synthetic report fixtures exercise acceptance arithmetic, not game balance.
const acceptedFixture = (mapId, xp) => TRAINING_PROTOCOL.seeds.map((seed) => ({ ...first, mapId, seed, warmupSeconds: 60, measuredSeconds: 300, leaderXpPerMinute: xp, travelPercent: 20, respawnWaitingPercent: 1,
  route: { ...first.route, visitedPlatformIds: Array.from({ length: 9 }, (_, index) => `lane-${index}`), routePlatformCount: 9, stuckSeconds: 0 } }));
const fixture = { runtimeSourceHash: 'same-runtime', runtimeDependencySourceHash: 'same-dependencies', harnessSourceHash: 'same-controller', runnerSourceHash: 'same-runner', balanceHarnessSourceHash: 'same-rotations', routePlanSourceHash: 'same-route-plan', runs: [...acceptedFixture('cinderHollow', 1000), ...acceptedFixture('banditRidgeCamp', 1110), ...acceptedFixture('orebackQuarry', 1400)] };
const comparison = compareTrainingReports(fixture, fixture);
assert.strictEqual(comparison.dominance.length, 0, 'a single tested class cannot establish dominance across every eligible class');
assert.strictEqual(comparison.comparableProtocol, true);
assert.strictEqual(comparison.rows.find((row) => row.mapId === 'banditRidgeCamp').status, 'within-numerical-targets', 'danger route gets moderate10–20% reward advantage');
assert.strictEqual(comparison.rows.find((row) => row.mapId === 'orebackQuarry').status, 'requires-tuning', '40% danger advantage cannot silently pass');
const duplicateSeeds = { ...fixture, runs: [fixture.runs[0], fixture.runs[0], fixture.runs[0]] };
assert.strictEqual(compareTrainingReports(duplicateSeeds).rows[0].eligibleForAcceptance, false, 'three duplicates are not three fixed seeds');
const invalidReference = { ...fixture, runs: fixture.runs.map((run) => run.mapId === 'cinderHollow' ? { ...run, route: { ...run.route, visitedPlatformIds: [] } } : run) };
assert.strictEqual(compareTrainingReports(invalidReference).rows.find((row) => row.mapId === 'banditRidgeCamp').status, 'diagnostic-comparison-cohort', 'an incomplete reference cannot make another route pass');
const specialRoutes = compareTrainingReports({ ...fixture, runs: [...acceptedFixture('eclipseFrontier', 1000), ...acceptedFixture('endlessRift', 5000)].map((run) => ({ ...run, level: 100 })) });
assert.strictEqual(specialRoutes.rows.find((row) => row.mapId === 'endlessRift').status, 'special-route-review', 'endless mechanics use a separate purpose review');
assert.strictEqual(specialRoutes.rows.find((row) => row.mapId === 'eclipseFrontier').status, 'standalone-review', 'endless rewards cannot become the ordinary-field cohort reference');
assert.strictEqual(compareTrainingReports(fixture, { ...fixture, harnessSourceHash: 'different-controller' }).comparableProtocol, false, 'different controllers do not count as matched before/after evidence');
const differentRoute = { ...fixture, runs: fixture.runs.map((run) => ({ ...run, route: { ...run.route, plannedPlatformIds: ['different-loop'] } })) };
assert.strictEqual(compareTrainingReports(fixture, differentRoute).rows[0].comparisonEligibleForAcceptance, false, 'different chosen circuits cannot become paired before/after evidence');
for (const [field, value] of [['fps', 60], ['warmupSeconds', 30], ['measuredSeconds', 240]]) {
  const changedSampling = compareTrainingReports(fixture, { ...fixture, runs: fixture.runs.map((run) => ({ ...run, [field]: value })) });
  assert.strictEqual(changedSampling.comparableProtocol, false, `${field}: actual sampling mismatch cannot count as a matched comparison`);
  assert(changedSampling.rows.every((row) => row.pairedChangePercent === null && !row.comparisonEligibleForAcceptance), `${field}: mismatched sampling suppresses paired conclusions`);
}
assert.strictEqual(compareTrainingReports(fixture, { ...fixture, runnerSourceHash: undefined }).comparableProtocol, false, 'missing source provenance cannot establish a matched comparison');
const mainFixture = { ...fixture, spawnProfileSourceHash: 'same-spawns', layoutSourceHash: 'same-layout', runs: fixture.runs.map((run) => ({ ...run, routeScope: 'main' })) };
const optionalFixture = { ...mainFixture, runs: mainFixture.runs.map((run) => ({ ...run, routeScope: 'optional', leaderXpPerMinute: run.leaderXpPerMinute * 1.15, damageTakenPerMinute: run.damageTakenPerMinute * 1.2 })) };
const otherBuyer = { ...mainFixture, runs: mainFixture.runs.map(run => ({
  ...run, loadout: { ...run.loadout, equipmentProfile: 'receipts-v1' }
})) };
assert.throws(() => compareTrainingReports(mainFixture, otherBuyer), /quipment profiles differ/);
assert.throws(() => compareTrainingRouteScopes(mainFixture, otherBuyer), /quipment profiles differ/);
assert.throws(() => compareTrainingReports({ ...mainFixture, runs: [...mainFixture.runs, otherBuyer.runs[0]] }), /one loadout/);
const varyBuyer = { vary: 'equipmentProfile' };
assert(compareTrainingReports(otherBuyer, mainFixture, varyBuyer).comparableProtocol);
assert(!compareTrainingReports(otherBuyer, { ...mainFixture, layoutSourceHash: 'other' }, varyBuyer).comparableProtocol);
assert.throws(() => compareTrainingReports(otherBuyer, otherBuyer, varyBuyer), /two different/);
const otherRanks = { ...mainFixture, runs: mainFixture.runs.map(run => ({
  ...run, loadout: { ...run.loadout, rankProfile: 'spend-v1' }
})) };
assert.throws(() => compareTrainingReports(otherRanks, mainFixture), /Rank profiles differ/);
assert(compareTrainingReports(otherRanks, mainFixture, { vary: 'rankProfile' }).comparableProtocol);
assert.throws(() => compareTrainingReports(otherRanks, otherBuyer, varyBuyer), /Rank profiles differ/);
const otherDriver = { ...mainFixture, runs: mainFixture.runs.map(run => ({
  ...run, loadout: { ...run.loadout, driverProfile: 'commit-v1' }
})) };
assert.throws(() => compareTrainingReports(mainFixture, otherDriver), /Driver profiles differ/);
assert(compareTrainingReports(otherDriver, mainFixture, { vary: 'driverProfile' }).comparableProtocol);
const unreachable = compareTrainingReports({ ...fixture, runs: acceptedFixture('astralArchive', 2000).map(run => ({
  ...run, loadout: { ...run.loadout, mapReachable: false }
})) }).rows[0];
assert(unreachable.controllerEligible && !unreachable.eligibleForAcceptance);
const branchComparison = compareTrainingRouteScopes(mainFixture, optionalFixture);
assert(branchComparison.rows.every((row) => row.eligibleForComparison && row.moderateRewardPremium), 'same-runtime main/optional routes report actual paired risk and reward separately');
const partyMainFixture = { ...mainFixture, runs: mainFixture.runs.map((run) => ({ ...run, party: true, partyDeaths: 1, partyDownMemberSeconds: 8 })) };
const partyOptionalFixture = { ...partyMainFixture, runs: partyMainFixture.runs.map((run) => ({ ...run, routeScope: 'optional', partyDeaths: 2, partyDownMemberSeconds: 16 })) };
const twoLeaders = report => ({ ...report, runs: [
  ...report.runs, ...report.runs.map(run => ({ ...run, classId: 'mage', leaderXpPerMinute: 2 * run.leaderXpPerMinute }))
] });
const partyPremium = { ...optionalFixture, runs: optionalFixture.runs.map(run => ({ ...run, party: true })) };
const byLeader = compareTrainingRouteScopes(twoLeaders(partyMainFixture), twoLeaders(partyPremium));
assert(byLeader.rows.every(row => row.matchedSeeds && row.optionalXpAdvantagePercent === 15), 'pair each party leader separately');
const tenOptional = { ...optionalFixture, runs: require('./project-starfall-combat-profiles.js').COMBAT_SEEDS
  .map(seed => ({ ...optionalFixture.runs[0], seed })) };
const mismatchedSeeds = compareTrainingRouteScopes(mainFixture, tenOptional).rows[0];
assert(!mismatchedSeeds.matchedSeeds && !mismatchedSeeds.eligibleForComparison && mismatchedSeeds.optionalXpAdvantagePercent === null);
const partyBranch = compareTrainingRouteScopes(partyMainFixture, partyOptionalFixture).rows[0];
assert.strictEqual(partyBranch.mainCompanionDowns, 3, 'companion downs sum distinct measured transitions across the three seed runs');
assert.strictEqual(partyBranch.optionalCompanionDownMemberSeconds, 16, 'combined companion recovery time is reported as mean member-seconds per run');
assert(partyBranch.higherCompanionRecoveryBurden && partyBranch.higherMeasuredPressure, 'more companion recoveries indicate party pressure even if leader damage is unchanged');
assert.strictEqual(compareTrainingRouteScopes(mainFixture, { ...optionalFixture, spawnProfileSourceHash: 'different-spawns' }).comparableProtocol, false, 'branch comparison cannot silently mix authored populations');
assert(toCsv([{ mapId: 'a', pairedChangePercent: null }, { mapId: 'b', pairedChangePercent: 12 }]).includes('pairedChangePercent'), 'nullable before columns survive CSV export');
assert(toCsv(comparison.rows).includes('catalog-v1'), 'CSV keeps the loadout version');
const runCli = (workers) => {
  const result = require('child_process').spawnSync(process.execPath, [require.resolve('../../build/analyze-project-starfall-training.js'), '--maps=rustcoilRuins', '--level=17', '--classes=fighter,mage', '--seeds=137', '--no-party', '--warmup=2', '--seconds=8', `--workers=${workers}`, '--json'], { encoding: 'utf8', windowsHide: true });
  assert.strictEqual(result.status, 0, result.stderr);
  return JSON.parse(result.stdout).runs;
};
assert.deepStrictEqual(runCli(1), runCli(2), 'fresh scenario processes and virtual wall/monotonic clocks make results independent of worker count and order');
process.stdout.write('Starfall training measurement tests passed: deterministic real combat, rewards, population weights, units, cohorts and controls.\n');
