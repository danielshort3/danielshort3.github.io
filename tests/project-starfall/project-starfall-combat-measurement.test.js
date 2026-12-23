'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine: create } = require('../../js/games/project-starfall/project-starfall-engine.js');
const skills = require('../../js/games/project-starfall/engine/skills.js');
const { COMBAT_SEEDS, shouldCast } = require('./project-starfall-combat-profiles.js');
const { prepareTrainingPlayer, getEligibleTrainingClasses, runTrainingScenario, summarizeTrainingRuns, summarizeClassBalance } = require('./project-starfall-training-harness.js');

const { runBalanceScenario, BALANCE_SCENARIOS, estimateClassMapSurvivability } = require('./project-starfall-balance-harness.js');

{
  const control = create(null, data);
  let published = 0;
  control.setChangeHandler(() => { published += 1; });
  assert(control.chooseClass('fighter'));
  assert(published > 0, 'ordinary class selection still publishes character state');
  const report = runBalanceScenario(data, (...args) => {
    const engine = create(...args);
    engine.snapshot = () => assert.fail('formula setup requested a UI snapshot');
    engine.queueCurrentAssetPreload = () => assert.fail('formula setup queued art');
    return engine;
  }, 'fighter', BALANCE_SCENARIOS[0]);
  assert.equal(report.evidenceKind, 'formula-estimate');
  assert(report.damage > 0);
}

function testFieldContact() {
  const engine = create(null, data);
  assert(engine.chooseClass('fighter'));
  const player = engine.state.player;
  const map = { ...data.MAPS.find(m => m.id === 'endlessRift'), level: 100 };
  const stats = { ...engine.getStats(), maxHp: 350, defense: 27, damageReductionPercent: 0, avoid: 0, block: 0 };
  engine.getStats = () => stats;
  const estimate = () => estimateClassMapSurvivability(data, (...args) => {
    const model = create(...args);
    model.getStats = () => stats;
    return model;
  }, 'fighter', map, { threat: 0.5 }, [], { killsPerHour: 1000, currencyPerHour: 50000 }, 1);
  let previous;
  for (const [avoid, block, reduction] of [[0, 0, 0], [55, 0, 0], [0, 25, 0], [55, 25, 18], [55, 25, 25], [55, 25, 45]]) {
    Object.assign(stats, { avoid, block, damageReductionPercent: reduction });
    const model = estimate();
    player.hp = stats.maxHp;
    player.invulnerableUntil = 0;
    engine.damagePlayer(model.avgRawHit, null);
    const lost = stats.maxHp - player.hp;
    if (previous && (reduction === 0 || reduction === 45)) {
      assert.equal(lost, previous.lost);
      assert.equal(model.damageTakenPerHour, previous.model.damageTakenPerHour);
      assert.equal(model.deathRiskPerHour, previous.model.deathRiskPerHour);
    }
    previous = { lost, model };
    assert.equal(model.hitAfterReduction, lost);
    assert.equal(model.damageTakenPerHour, Math.round(model.exposureIndex * lost * 1000));
  }
}

testFieldContact();
assert.equal(new Set(COMBAT_SEEDS).size, 10);
for (const id of ['fighter', 'mage', 'archer']) {
  const fresh = create(null, data);
  fresh.chooseClass(id);
  const test = create(null, data);
  const opening = prepareTrainingPlayer(data, test, id, 1, { starter: true });
  assert.deepEqual(opening.skills, fresh.state.skills);
  assert.equal(test.state.player.baseSkillPoints, fresh.state.player.baseSkillPoints);
  assert.deepEqual(opening.equipmentIds, [fresh.state.equipment.weapon.id]);
  for (const potion of opening.potionIds) assert.equal(opening.supplies.counts[potion], fresh.state.consumables[potion]);
}
assert.throws(() => prepareTrainingPlayer(data, create(null, data), 'fighter', 25, { starter: true }), /level-one/);
const openingRun = runTrainingScenario(data, create, { starter: true, level: 1, classId: 'fighter',
  mapId: 'greenrootMeadow', seed: COMBAT_SEEDS[0], measuredSeconds: 1 });
assert.equal(openingRun.warmupSeconds, 0);
assert.equal(openingRun.firstLevelSeconds, null);
assert.deepEqual(summarizeTrainingRuns([openingRun, { ...openingRun, firstLevelSeconds: 120 }])[0].firstLevel,
  { reached: 1, medianSeconds: null }, 'an unfinished run must count toward the median');
const comparison = ['greenrootMeadow', 'thornpathThicket'].flatMap((mapId, index) =>
  ['archer', 'fighter', 'mage'].map((classId, i) => ({ classId, level: index ? 10 : 3, mapId, tenSeeds: true,
    eligibleForAcceptance: true, leaderXpPerMinute: index ? [1800, 2000, 2400][i] : [75, 100, 110][i] })));
assert.equal(summarizeClassBalance(data, comparison)[0].deviationPercent, -17.5);
assert.equal(summarizeClassBalance(data, comparison)[0].status, 'review');
assert.equal(summarizeClassBalance(data, comparison.slice(1))[0].status, 'diagnostic');
assert.deepEqual(summarizeClassBalance(data, comparison.map((row) => ({ ...row, tenSeeds: false }))), []);
for (const id of getEligibleTrainingClasses(data, 50)) {
  const engine = create(null, data);
  const build = prepareTrainingPlayer(data, engine, id, 50);
  const state = engine.state;
  for (const pool of ['base', 'advanced']) {
    const key = pool + 'SkillPoints';
    assert.equal(skills.getSkillPointPoolSpent(state, key, { data }) + state.player[key], build.skillBudget[pool]);
  }
  for (const skill of skills.getClassSkills(state, { data })) {
    if (state.skills[skill.id]) assert(skills.skillUnlocked(state, skill), skill.id);
    assert(state.skills[skill.id] <= skill.maxRank);
  }
  if (id === 'fireMage' || id === 'runeMage') {
    assert.equal(state.skills.mage_energy_release, 10);
    assert(state.skills[id === 'fireMage' ? 'fire_mage_inferno_burst' : 'rune_mage_grand_inscription'] > 0);
  }
  const target = { hp: 100, maxHp: 100, weakPoint: 0, marked: 0 };
  if (id === 'sniper') {
    assert(!shouldCast(engine, build, 'sniper_execution_shot', target));
    target.hp = 35;
    assert(shouldCast(engine, build, 'sniper_execution_shot', target));
  }
  if (id === 'berserker') assert(!shouldCast(engine, build, 'berserker_crimson_recovery', target));
  if (id === 'trapper') assert(!shouldCast(engine, build, 'trapper_detonate', target));
}
// Classify real public targets for the controller and combat separately
// from arena physics. A generic elite can't satisfy a boss-only setup.
{
  const engine = create(null, data);
  const build = prepareTrainingPlayer(data, engine, 'guardian', 70);
  const verdict = target => shouldCast(engine, build, 'guardian_verdict', target);
  const player = engine.state.player;
  const check = (target, expected, arena = false) => {
    assert.equal(target.isEncounterBoss, arena);
    assert.equal(engine.isBossSkillTarget(target), expected);
    player.resource = 50;
    assert.equal(verdict(target), !expected);
    player.resource = 90;
    assert(verdict(target));
    const stats = engine.getStats();
    const getStats = engine.getStats;
    const random = Math.random;
    try {
      Math.random = () => 0.8;
      const roll = bonus => {
        engine.getStats = () => ({ ...stats, bossDamagePercent: bonus });
        return engine.rollDamageResult(10000, target).amount;
      };
      const normal = roll(0);
      const boosted = roll(2);
      assert.equal(boosted > normal, expected);
    } finally {
      Math.random = random;
      engine.getStats = getStats;
    }
  };
  for (const dungeon of data.DUNGEONS) {
    assert(engine.startDungeon(dungeon.id));
    for (const id of dungeon.bossIds || [dungeon.bossId]) {
      check(engine.enemies.find(enemy => enemy.id === id), true);
    }
    const add = engine.enemies.find(enemy => !engine.isBossSpecies(enemy));
    if (add) check({ ...add, elite: true }, false);
    assert(engine.enterBossEncounter(dungeon.bossId));
    check(engine.getActiveBossEncounterEnemy(), true, true);
    for (const add of engine.enemies.filter(enemy => enemy.encounterMinion)) check(add, false);
  }
}

const powers = [];
for (const [gearProfile, skillProfile, difficulty] of [
  ['ordinary', 'beginner', 'adventure'], ['upgraded', 'competent', 'veteran'], ['optimized', 'optimized', 'ascendant']
]) {
  const engine = create(null, data);
  const loadout = prepareTrainingPlayer(data, engine, 'sniper', 50, { gearProfile, skillProfile, difficulty, supplyProfile: 'realistic' });
  assert.equal(engine.getDifficultyId(), difficulty);
  assert.equal(engine.state.equipment.weapon.upgrade, loadout.upgrade);
  powers.push(engine.getStats().power);
  assert.equal(loadout.rotation.length === 1, skillProfile === 'beginner');
  assert(loadout.potionIds.reduce((sum, id, index) => sum + loadout.supplies.counts[id] * loadout.supplies.unitCosts[index], 0) <= loadout.supplies.budget);
}
assert(powers[0] < powers[1] && powers[1] < powers[2], 'Upgrade profiles must change combat stats');

{
  const engine = create(null, data);
  prepareTrainingPlayer(data, engine, 'runeMage', 50);
  const mob = { uid: 'pulse', hp: 10000, maxHp: 10000 };
  const light = { type: 'field', runeField: true, ttl: 5, damage: 100, pulseInterval: 1 };
  const strong = { ...light, damage: 200 };
  engine.effects = [light, strong];
  engine.findRuneFieldPulseTargets = () => [mob];
  engine.isEnemyInsideRuneField = () => true;
  engine.damageEnemy = (enemy, damage) => { enemy.hp -= damage; };
  const pulse = (field) => engine.resolveRuneFieldDamagePulse(field, field.damage, 2, 80, {});
  assert.equal(pulse(light).damage, 35, 'secondary field contributes reduced damage where the two overlap');
  assert.equal(pulse(strong).damage, 200);
  engine.isEnemyInsideRuneField = () => false;
  assert.equal(pulse(light).damage, 100, 'separate placements keep full damage');
}

{
  const engine = create(null, data);
  prepareTrainingPlayer(data, engine, 'duelist', 65);
  assert(engine.enterBossEncounter('quarryColossus', { silent: true }));
  const boss = engine.getActiveBossEncounterEnemy();
  assert(boss.level >= 60 && boss.level <= 70, 'encounter uses the room level range');
  boss.bossPendingAction = { profile: { shape: 'lane' } };
  boss.telegraph = 0.5;
  engine.applyEnemyControl(boss, { stagger: 0.8 });
  assert(!boss.staggered, 'repeatable attacks cannot indefinitely cancel boss telegraphs');
  engine.applyEnemyControl(boss, { stagger: 3.2 });
  assert(boss.staggered > 0 && boss.interruptRecovery > 0);
  boss.staggered = 0;
  engine.applyEnemyControl(boss, { stagger: 3.2 });
  assert(!boss.staggered, 'the boss can commit another attack after the interruption');
  const healer = engine.enemies.find((enemy) => enemy !== boss);
  Object.assign(healer, { x: boss.x, y: boss.y, telegraph: 0, pendingAttack: { kind: 'heal', windup: 0.35, recipients: [boss] } });
  const before = boss.hp = Math.floor(boss.maxHp / 2);
  engine.resolveEnemyPendingAttack(healer, []);
  assert.equal(boss.hp - before, Math.round(boss.maxHp / boss.encounterHpScale * 0.12));
  const adds = { ...data.BOSS_ENCOUNTERS.find((entry) => entry.id === 'rimewarden') };
  for (let i = 0; i < 20; i++) engine.spawnBossEncounterAdd(adds, 2, { quiet: true });
  const survivors = engine.enemies.filter((enemy) => enemy.encounterMinion && enemy.hp > 0);
  assert.equal(survivors.length, 6);
  assert.equal(survivors.filter((enemy) => enemy.data.behavior === 'healer').length, 1);
}

const options = { bossId: 'stormbreakRoc', level: 81, classId: 'sniper', gearProfile: 'upgraded',
  supplyProfile: 'realistic', measuredSeconds: 25, seed: COMBAT_SEEDS[0] };
const solo = runTrainingScenario(data, create, options);
assert(solo.encounter.firstBossContact > 0 && solo.encounter.remainingHp < solo.encounter.maxHp, 'bow users must approach a boss above a ramp');
assert.equal(solo.encounter.outcome, 'timeout');
assert.equal(solo.encounter.clearSeconds, null);
const party = runTrainingScenario(data, create, { ...options, party: true });
assert.equal(party.encounter.maxHp, solo.encounter.maxHp, 'AI companions do not use hypothetical human co-op scaling');
const rows = summarizeTrainingRuns([solo, party]);
assert.equal(rows.length, 2);
assert(rows.every((row) => !row.eligibleForAcceptance && row.boss.timeouts === 1 && row.boss.medianClearSeconds === null));
console.log('Starfall legal builds, skill choices, supply and gear profiles, boss approach, interruption and healing passed.');
