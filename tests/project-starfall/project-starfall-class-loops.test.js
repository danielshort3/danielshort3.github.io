'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const skill = id => data.SKILLS.find(entry => entry.id === id);

function encounter(id, range = 80) {
  const engine = createProjectStarfallEngine(null, data);
  const player = engine.state.player;
  const advanced = data.ADVANCED_CLASSES[id];
  Object.assign(player, {
    classId: advanced?.baseClass || id, advancedClassId: advanced ? id : '', level: 45,
    x: 200, y: 300, w: 40, h: 74, grounded: true, facing: 1, hp: 280, mp: 200, resource: 0
  });
  for (const entry of data.SKILLS) {
    if (entry.owner === player.classId || entry.owner === player.advancedClassId) engine.state.skills[entry.id] = 5;
  }
  function addEnemy(x) {
    const mob = engine.createEnemy(data.ENEMIES.find(entry => entry.id === 'slimelet'), { x, platformIndex: 0 });
    Object.assign(mob, { x, y: 338, hp: 100000, maxHp: 100000, defense: 0, vx: 0, vy: 0 });
    engine.enemies.push(mob);
    return mob;
  }
  const enemy = addEnemy(player.x + range);
  const stats = engine.getStats();
  function cast(skillId) {
    const entry = skill(skillId);
    const chain = entry.targeting?.mode === 'chain' ? engine.getChainSkillPlan(entry, 5, stats) : null;
    engine.resolvePreparedSkill(entry, 5, stats, null, chain);
  }
  function shoot(skillId) {
    cast(skillId);
    const projectile = engine.projectiles.pop();
    assert.equal(projectile.sourceSkillId, skillId);
    const point = engine.enemyCenter(enemy);
    projectile.x = point.x - projectile.w / 2;
    projectile.y = point.y - projectile.h / 2;
    engine.handleSkillProjectileHit(projectile, enemy);
  }
  return { engine, player, enemy, stats, addEnemy, cast, shoot };
}

// Compare the power of each contact before randomized rolls and critical hits.
function captureStrikePower(engine) {
  const hits = [];
  const hit = engine.hitRoleTarget.bind(engine);
  engine.hitRoleTarget = (target, entry, amount, options) => {
    hits.push({ target, amount });
    return hit(target, entry, amount, options);
  };
  return hits;
}

// Match the same contact geometry across training, a registered dungeon
// boss and the arena role. A boss template alone isn't a live encounter.
function registerDungeonTarget(engine, enemy) {
  engine.state.mapId = 'brambleDepths';
  enemy.id = 'brambleking';
  enemy.data = { ...enemy.data, behavior: 'boss' };
  enemy.isEncounterBoss = false;
  engine.beginBossAttempt(enemy);
  assert(engine.isBossSkillTarget(enemy));
}

for (const role of ['unregistered', 'dungeon', 'arena']) {
  const { engine, enemy, player, stats, cast } = encounter('fighter');
  enemy.isEncounterBoss = role === 'arena';
  enemy.data = { ...enemy.data, behavior: 'boss' };
  if (role === 'dungeon') registerDungeonTarget(engine, enemy);
  const base = engine.getSkillBasePower(skill('fighter_heavy_strike'), 5, stats);
  const hits = captureStrikePower(engine);
  for (let stack = 1; stack <= 3; stack += 1) {
    cast('fighter_heavy_strike');
    assert.equal(player.classMechanics.fighterComboStacks, stack);
  }
  player.classMechanics.fighterComboExpiresAt = 0;
  cast('fighter_heavy_strike');
  assert.deepEqual(hits.map(hit => Math.round(hit.amount / base * 100)),
    [94, 102, role === 'unregistered' ? 110 : 135, 94],
    'only the full combo against an encounter boss earns the extra 25% of base power');
}

for (const [health, falloff] of [[1, 0.52], [0.75, 0.62], [0.5, 0.72], [0.25, 0.72]]) {
  const { engine, enemy, addEnemy, cast, player, stats } = encounter('berserker', 20);
  player.hp = stats.maxHp * health;
  const center = engine.getRoleAreaCenter(104, 0);
  enemy.elite = false;
  const boss = addEnemy(center.x + 50);
  boss.data = { ...boss.data, behavior: 'boss' };
  const nearest = addEnemy(center.x - enemy.w / 2);
  const hits = captureStrikePower(engine);
  cast('berserker_blood_cleave');
  const power = new Map(hits.map(hit => [hit.target, hit.amount]));
  assert.equal(power.size, 3);
  assert(power.get(nearest) > 0);
  assert(Math.abs(power.get(enemy) / power.get(nearest) - falloff) < 1e-8,
    'Cleave favors the nearest foe even when spawned last and rewards low HP on secondary targets');
  assert.equal(power.get(boss), power.get(nearest), 'a secondary boss still receives full Cleave power');
}

{
  const { engine, player, enemy, addEnemy, cast } = encounter('duelist');
  enemy.elite = false;
  assert(engine.usePartySkill());
  for (const tempo of [3, 4, 5, 5]) {
    cast('duelist_quick_cut');
    assert.equal(player.classMechanics.duelistTempo, tempo, 'Quick Cut continues Rallying Flourish up to five Tempo');
  }
  enemy.hp = 1;
  cast('duelist_quick_cut');
  assert(enemy.hp <= 0);
  assert.equal(player.classMechanics.duelistTempo, 2, 'a finishing cut carries at most two Tempo');
  const next = addEnemy(280);
  cast('duelist_quick_cut');
  assert.equal(player.classMechanics.duelistTargetUid, next.uid);
  assert.equal(player.classMechanics.duelistTempo, 3);
}

{
  const { engine, player, cast } = encounter('fighter');
  cast('fighter_heavy_strike');
  cast('fighter_heavy_strike');
  assert.equal(player.classMechanics.fighterComboStacks, 2);
  assert(player.resource > 0);
  const original = engine.enemies;
  engine.enemies = [];
  const stored = player.resource;
  cast('fighter_momentum_burst');
  assert.equal(player.resource, stored, 'a missed burst keeps Momentum');
  engine.enemies = original;
  cast('fighter_momentum_burst');
  assert.equal(player.resource, 0);
}

{
  const { engine, player, enemy, shoot, cast } = encounter('mage', 310);
  shoot('mage_spell_mark');
  const hp = enemy.hp;
  assert(player.resource && enemy.marked);
  cast('mage_energy_release');
  assert(enemy.hp < hp && player.resource === 0);
  cast('mage_mana_shield');
  player.invulnerableUntil = 0;
  player.shield = 0;
  const mp = player.mp;
  engine.damagePlayer(80, 'contact');
  assert(player.mp < mp && player.hp > 0, 'Mana Shield converts incoming damage into MP cost');
}

{
  const { engine, player, enemy, addEnemy, shoot, cast } = encounter('archer', 480);
  shoot('archer_marked_shot');
  const near = addEnemy(320);
  near.elite = true;
  const hp = enemy.hp;
  cast('archer_focused_volley');
  assert(enemy.hp < hp && near.hp === near.maxHp, 'an unmarked elite cannot steal a prepared volley');
  assert.equal(player.resource, 0);
  assert.equal(engine.projectiles.length, 0);
}

{
  const { engine, player, cast } = encounter('guardian');
  cast('guardian_shield_bash');
  const stored = player.resource;
  assert(stored > 0 && player.classMechanics.guardianImpact === stored);
  player.shield = 100;
  engine.damagePlayer(40, 'blocked');
  assert(player.resource > stored && player.hp === 280);
  player.resource = 70;
  cast('guardian_retaliation_wave');
  assert.equal(player.resource, 25);
  player.shield = 0;
  cast('guardian_verdict');
  assert.equal(player.classMechanics.guardianImpact, 0);
  assert(player.shield > 0 && player.resource === 0);
  assert(engine.usePartySkill());
  const until = player.buffs.shieldWall;
  const duration = player.buffDurations.shieldWall;
  cast('guardian_impact_guard');
  assert.equal(player.buffs.shieldWall, until, 'Impact Guard cannot shorten an active Shield Wall');
  assert.equal(player.buffDurations.shieldWall, duration);
}

{
  const { engine, player, stats, cast } = encounter('guardian');
  const bash = skill('guardian_shield_bash');
  engine.state.skills[bash.id] = bash.maxRank;
  engine.resolvePreparedSkill(bash, bash.maxRank, stats);
  assert(player.resource >= 20 && player.resource < 45, 'a max-rank Bash builds part of a Wave');
  const stored = player.resource;
  engine.enemies = [];
  cast('guardian_shield_bash');
  cast('guardian_retaliation_wave');
  assert.equal(player.resource, stored, 'missing cannot generate or spend Impact');
  cast('guardian_impact_guard');
  assert(player.resource >= 45 && player.shield > 0, 'guarding can fund the next Wave');
}

for (const [id, offset] of [['guardian_retaliation_wave', 132], ['guardian_verdict', 84]]) {
  const { engine, player, enemy, addEnemy, cast } = encounter('guardian', 10);
  const center = player.x + player.w / 2 + offset;
  // Spawn the nearest target last, below the target cap, to exercise the
  // spatial query's usual unsorted fast path. All four are inside the blast.
  const elite = addEnemy(center + 40);
  elite.elite = true;
  const boss = addEnemy(center + 80);
  boss.data = { ...boss.data, behavior: 'boss' };
  const nearest = addEnemy(center - enemy.w / 2);
  const power = new Map();
  const roll = engine.rollDamageResult.bind(engine);
  engine.rollDamageResult = (amount, target, settings) => {
    power.set(target, (power.get(target) || 0) + amount);
    return roll(amount, target, settings);
  };
  player.resource = 100;
  cast(id);
  assert.equal(power.size, 4);
  assert(power.get(nearest) > 0);
  assert.equal(power.get(enemy), power.get(nearest) * 0.5, id + ' focuses power at the center');
  assert.equal(power.get(boss), power.get(nearest), id + ' preserves boss damage');
  assert.equal(power.get(elite), power.get(nearest), id + ' preserves elite damage');
  assert(enemy.cracked && nearest.cracked && enemy.staggered === 2.6 && nearest.staggered === 2.6);
  assert.equal(player.resource, id === 'guardian_verdict' ? 0 : 55, 'one spend per cast');
}

{
  const { engine, player, cast } = encounter('berserker');
  cast('berserker_blood_cleave');
  assert(player.resource > 0);
  player.resource = 70;
  cast('berserker_crimson_recovery');
  assert(player.hp > 280 && player.resource === 30);
  cast('berserker_last_stand');
  player.invulnerableUntil = 0;
  engine.damagePlayer(10000, 'lethal');
  assert.equal(player.hp, 1);
  assert(!engine.hasBuff('berserker_last_stand'), 'lethal protection is consumed once');
}

{
  const { engine, player, enemy, addEnemy, cast } = encounter('duelist');
  cast('duelist_quick_cut');
  const near = addEnemy(249);
  near.elite = true;
  cast('duelist_quick_cut');
  assert.equal(player.classMechanics.duelistTargetUid, enemy.uid);
  assert.equal(player.classMechanics.duelistTempo, 2);
  cast('fighter_momentum_burst');
  assert.equal(player.classMechanics.duelistTempo, 0);
  cast('duelist_quick_cut');
  player.facing = -1;
  cast('duelist_quick_cut');
  assert.equal(player.classMechanics.duelistTempo, 0, 'a whiff breaks the active chain');
  assert.equal(engine.projectiles.length, 0);
}

{
  const { player, enemy, shoot, cast } = encounter('fireMage');
  shoot('fire_mage_burning_mark');
  assert(enemy.burning && player.resource);
  player.resource = 60;
  cast('fire_mage_heat_vent');
  assert.equal(player.resource, 35);
  cast('fire_mage_inferno_burst');
  assert.equal(player.resource, 0);
}

{
  const { player, enemy, shoot, cast } = encounter('runeMage');
  shoot('rune_mage_rune_mark');
  assert(enemy.runeLinked && enemy.marked);
  player.resource = 65;
  cast('rune_mage_rune_detonation');
  assert.equal(player.resource, 25);
  assert(!enemy.runeLinked && !enemy.marked && !player.classMechanics.runeLinkIds.includes(enemy.uid));
}

for (const arena of [false, true]) {
  const { engine, player, enemy, shoot, stats } = encounter('mage');
  const powers = [];
  const hit = engine.damageEnemyWithSkillLines.bind(engine);
  engine.damageEnemyWithSkillLines = (target, power, ...rest) => {
    powers.push(power);
    return hit(target, power, ...rest);
  };
  player.mp = 0;
  shoot('mage_magic_bolt');
  enemy.marked = 4;
  shoot('mage_magic_bolt');
  assert(powers[1] > powers[0]);
  assert.equal(player.mp, 0, 'ordinary marks grant damage only');
  if (arena) enemy.isEncounterBoss = true;
  else registerDungeonTarget(engine, enemy);
  enemy.marked = 0;
  shoot('mage_magic_bolt');
  assert.equal(player.mp, 0);
  enemy.marked = 4;
  shoot('mage_magic_bolt');
  assert(Math.abs(powers[3] / powers[2] - 1.4) < 1e-8);
  assert.equal(player.mp, 3, 'Magic Bolt recovers MP on marked boss contact');
  player.mp = stats.maxMp - 1;
  shoot('mage_magic_bolt');
  assert.equal(player.mp, stats.maxMp);
}

{
  const { engine, enemy, addEnemy, cast, shoot } = encounter('runeMage');
  const neighbor = addEnemy(enemy.x + 26);
  cast('rune_mage_ground_glyph');
  const power = [];
  const hit = engine.damageEnemyWithSkillLines.bind(engine);
  engine.damageEnemyWithSkillLines = (target, amount, ...rest) => {
    power.push({ target, amount });
    return hit(target, amount, ...rest);
  };
  shoot('rune_mage_rune_mark');
  const [direct, repeat] = power.filter(x => x.target === enemy);
  const splash = power.find(x => x.target === neighbor);
  assert(direct.amount > splash.amount && splash.amount > repeat.amount && repeat.amount > 0,
    'the field rewards catching another target while preserving the direct hit');
}

{
  function bolt(boss, marked, add) {
    const { engine, enemy, player, cast, addEnemy } = encounter('stormMage');
    if (boss === 'dungeon') registerDungeonTarget(engine, enemy);
    else enemy.isEncounterBoss = boss;
    enemy.marked = marked ? 5 : 0;
    player.mp = 0;
    if (add) addEnemy(enemy.x + 120);
    const hits = [];
    engine.damageEnemyWithSkillLines = (_, power) => hits.push(power);
    cast('storm_mage_chain_bolt');
    engine.updateChainPulses(1);
    assert.equal(player.mp, 0, 'no MP recovery during flight');
    engine.updateChainPulses(1);
    return { hits, mp: player.mp };
  }
  const lone = bolt(true, true, false);
  const pack = bolt(true, true, true);
  const normal = bolt(false, true, false);
  assert.deepEqual(bolt('dungeon', true, false), lone);
  assert.deepEqual(bolt('dungeon', true, true), pack);
  assert.equal(bolt('dungeon', false, false).mp, 0);
  assert.equal(lone.hits.length, 1);
  assert.equal(lone.mp, 3);
  assert.equal(bolt(true, false, false).mp, 0);
  assert.equal(normal.mp + pack.mp, 0);
  assert.equal(pack.hits.length, 2);
  assert(lone.hits[0] > pack.hits[0] && pack.hits[0] > normal.hits[0] && pack.hits[1] < pack.hits[0]);
}

for (const charge of [39, 40]) {
  const { engine, player, enemy, addEnemy, cast } = encounter('stormMage');
  const outside = addEnemy(enemy.x + 202);
  cast('storm_mage_chain_bolt');
  engine.updateChainPulses(1);
  engine.updateChainPulses(1);
  assert(player.resource >= 10, 'each chain contact builds Charge');
  const hp = outside.hp;
  player.resource = charge;
  cast('mage_energy_release');
  assert.equal(player.resource, 0);
  assert.equal(outside.hp, hp, 'the bonus arc must travel before impact');
  assert.equal(engine.chainPulses.length, charge === 40 ? 1 : 0);
  engine.updateChainPulses(1);
  assert.equal(outside.hp < hp, charge === 40);
}

{
  const { player, enemy, shoot } = encounter('sniper', 470);
  shoot('sniper_aimed_shot');
  assert(player.resource >= 10);
  shoot('sniper_weak_point_mark');
  assert(enemy.weakPoint);
  shoot('sniper_one_perfect_shot');
  assert.equal(enemy.weakPoint, 0);
  assert.equal(player.resource, 0);
}

{
  const { player, enemy, cast } = encounter('trapper');
  cast('trapper_snare_trap');
  assert(player.resource && player.activeSkillObjects.length);
  const [trap] = player.activeSkillObjects;
  enemy.x = trap.x - enemy.w / 2;
  enemy.y = trap.y - enemy.h;
  player.resource = 70;
  cast('trapper_detonate');
  assert(enemy.hp < enemy.maxHp && player.resource === 30);
  assert.equal(player.activeSkillObjects.length, 0);
}

{
  const { engine, player, enemy, stats, shoot } = encounter('beastArcher');
  shoot('beast_archer_companion_strike');
  const first = player.resource;
  shoot('beast_archer_companion_strike');
  assert(enemy.packMarked && player.resource > first * 2, 'coordinated hits earn extra Bond');
  player.resource = 70;
  const hp = player.hp;
  assert(engine.usePartySkill());
  assert.equal(player.resource, 30);
  assert.equal(player.hp - hp, Math.round(stats.maxHp * 0.12));
}

{
  // Compare the input to the roll, separating shot-specific effects from
  // the shared damage bonuses for marks, weak points and pack marks.
  function arrow(id, shot, kind, { range = 140, marked = false, wounded = false } = {}) {
    const { engine, enemy, player, shoot } = encounter(id, range);
    enemy.elite = kind === 'elite';
    enemy.isEncounterBoss = kind === 'boss';
    if (enemy.isEncounterBoss) enemy.data = { ...enemy.data, behavior: 'boss' };
    enemy.marked = marked ? 5 : 0;
    if (wounded) enemy.hp *= 0.6;
    player.mp = 10;
    let power = 0;
    const roll = engine.rollDamageResult.bind(engine);
    engine.rollDamageResult = (amount, ...args) => {
      power += amount;
      return roll(amount, ...args);
    };
    shoot(shot);
    assert(power > 0 && enemy.hp < enemy.maxHp * (wounded ? 0.6 : 1));
    return { power, mp: player.mp, aim: player.resource };
  }

  const precision = {};
  for (const kind of ['field', 'elite', 'boss']) {
    const plain = arrow('archer', 'archer_quick_shot', kind);
    const marked = arrow('archer', 'archer_quick_shot', kind, { marked: true });
    assert(marked.power > plain.power, 'Quick Shot rewards an existing mark');
    assert.equal(marked.mp, plain.mp, 'Quick Shot builds Focus without refunding MP');

    const near = arrow('sniper', 'sniper_aimed_shot', kind, { wounded: true });
    const far = arrow('sniper', 'sniper_aimed_shot', kind, { wounded: true, range: 470 });
    assert(far.power > near.power && far.aim > near.aim, 'precision still works on a wounded ' + kind);
    precision[kind] = far.power / near.power;

  }
  assert(precision.field > precision.elite);
  assert.equal(precision.elite, precision.boss);
}

{
  const { engine, enemy, cast } = encounter('beastArcher', 210);
  cast('beast_archer_companion_strike');
  const arrow = engine.projectiles.pop();
  const aim = engine.enemyCenter(enemy);
  const candidates = [{ enemy, index: 0 }];
  const target = distance => {
    arrow.y = aim.y + distance - arrow.h / 2;
    return engine.findProjectileHomingTarget(arrow, null, null, null, candidates);
  };
  enemy.h = 160;
  const vertical = engine.enemyCenter(enemy).y - aim.y + arrow.homingVerticalTolerance;
  assert.equal(target(vertical + 12), null, 'regular foes retain the original arrow cone');
  enemy.isEncounterBoss = true;
  assert.equal(target(vertical + 12), enemy, 'a tall boss can draw a shot toward its upper body');
  assert.equal(target(vertical + 26), null, 'steering cannot reach a distant lane');
  arrow.homing = false;
  assert.equal(target(vertical + 12), null, 'steering opt-out still applies');
}

{
  const { engine, enemy } = encounter('sniper');
  // Fix damage spread and critical chance only for this comparison so the
  // real role multipliers run for ordinary, elite and boss targets.
  const random = Math.random;
  try {
    Math.random = () => 0.95;
    for (const id of ['sniper_aimed_shot', 'sniper_execution_shot', 'sniper_one_perfect_shot']) {
      const damage = (kind, weakPoint) => engine.rollDamageResult(1000, {
        ...enemy, marked: 5, weakPoint, elite: kind === 'elite', isEncounterBoss: kind === 'boss',
        data: { ...enemy.data, behavior: kind === 'boss' ? 'boss' : 'melee' }
      }, { skill: skill(id) }).amount;
      for (const kind of ['elite', 'boss']) {
        assert(damage(kind, 0) > damage('field', 0), id + ' retains its normal bonus against ' + kind);
        assert(damage(kind, 5) > damage(kind, 0));
        assert.equal(damage(kind, 5), damage('field', 5), id + ' replaces the normal bonus at a weak point');
      }
    }
  } finally {
    Math.random = random;
  }
}

{
  const { engine, player } = encounter('trapper');
  const spike = () => {
    engine.resolvePreparedSkill(skill('trapper_spike_trap'), 5, engine.getStats());
    return player.activeSkillObjects.at(-1).damage;
  };
  const base = spike();
  const originalStat = engine.getStats().trapDamage;
  assert(engine.usePartySkill());
  const boostedStat = engine.getStats().trapDamage;
  assert(boostedStat > originalStat);
  const expectedRatio = (100 + boostedStat) / (100 + originalStat);
  assert(Math.abs(spike() / base - expectedRatio) < 1e-8, 'Tactical Field applies the trap damage stat exactly once');

  function detonation(boss, preparation) {
    const { engine, player, enemy, cast } = encounter('trapper');
    if (boss === 'dungeon') registerDungeonTarget(engine, enemy);
    else enemy.isEncounterBoss = boss;
    if (boss) enemy.data = { ...enemy.data, behavior: 'boss' };
    cast('trapper_snare_trap');
    const [trap] = player.activeSkillObjects;
    enemy.x = trap.x - enemy.w / 2;
    enemy.y = trap.y - enemy.h;
    player.resource = preparation;
    const hits = captureStrikePower(engine);
    cast('trapper_detonate');
    assert.equal(hits.length, 1);
    assert(hits[0].amount > 0 && player.resource === 0);
    return hits[0].amount;
  }
  assert.equal(detonation(true, 0), detonation(false, 0), 'an empty detonation has no special boss payoff');
  assert(detonation(true, 40) > detonation(false, 40), 'arena tuning stays local');
  assert.equal(detonation('dungeon', 40), detonation(false, 40));
  assert(detonation('dungeon', 40) > detonation('dungeon', 0));
}

// Check sustained boss pressure independently of the existing low-HP
// and burning bonuses. Identical rolls make each comparison deterministic.
{
  const random = Math.random;
  try {
    Math.random = () => 0.5;
    for (const [id, action] of [['berserker', 'berserker_blood_cleave'], ['fireMage', 'fire_mage_fireball']]) {
      const { engine, player, enemy } = encounter(id);
      const roll = (boss, prepared) => {
        player.resource = prepared ? 100 : 0;
        enemy.burning = prepared ? 5 : 0;
        if (boss === 'dungeon') registerDungeonTarget(engine, enemy);
        else enemy.isEncounterBoss = boss;
        enemy.data = { ...enemy.data, behavior: boss ? 'boss' : 'melee' };
        return engine.rollDamageResult(1000, enemy, { skill: skill(action) }).amount;
      };
      assert.equal(roll(false, true), roll(false, false), action + ' leaves ordinary single-hit damage intact');
      assert(roll(true, true) > roll(true, false), action + ' rewards preparation against a boss');
      assert(roll('dungeon', true) > roll('dungeon', false));
      if (id === 'berserker') {
        const capped = roll(true, true);
        assert.equal(roll('dungeon', true), capped);
        player.resource = 120;
        assert.equal(engine.rollDamageResult(1000, enemy, { skill: skill(action) }).amount, capped);
      } else {
        assert(roll('dungeon', true) < roll(true, true), 'the larger Fireball multiplier is arena only');
      }
    }
  } finally {
    Math.random = random;
  }
}

// Compare the power passed into the random damage roll at two meter levels.
// Spending a resource should improve the result beyond changing the HUD.
for (const [id, finisher] of [
  ['fighter', 'fighter_momentum_burst'], ['mage', 'mage_energy_release'],
  ['archer', 'archer_focused_volley'], ['guardian', 'guardian_retaliation_wave'],
  ['berserker', 'berserker_last_stand'], ['fireMage', 'fire_mage_inferno_burst'],
  ['runeMage', 'rune_mage_rune_detonation'], ['sniper', 'sniper_one_perfect_shot'],
  ['trapper', 'trapper_detonate']
]) {
  function measure(full) {
    const { engine, player, enemy, stats, cast, shoot } = encounter(id);
    if (id === 'trapper') {
      cast('trapper_snare_trap');
      const [trap] = player.activeSkillObjects;
      enemy.x = trap.x - enemy.w / 2;
      enemy.y = trap.y - enemy.h;
    }
    enemy.marked = 5;
    player.resource = full ? stats.secondaryResourceMax : 0;
    let power = 0;
    const roll = engine.rollDamageResult.bind(engine);
    engine.rollDamageResult = (amount, ...args) => {
      power += amount;
      return roll(amount, ...args);
    };
    if (id === 'sniper') shoot(finisher);
    else cast(finisher);
    return power;
  }
  const empty = measure(false);
  assert(empty > 0 && measure(true) > empty, finisher + ' works empty and improves with stored resource');
}

{
  const { engine, player, enemy, cast } = encounter('runeMage');
  const glyph = 'rune_mage_ground_glyph';
  const grand = 'rune_mage_grand_inscription';
  cast(glyph);
  cast(grand);
  const [older, inscription] = engine.getActiveRuneFields();
  player.skillCooldowns[grand] = Date.now() / 1000 + 24;
  assert(engine.useSkill(glyph));
  const ready = player.skillCooldowns[glyph];
  engine.applyRuneFieldKillRewards(enemy);
  assert.equal(player.skillCooldowns[glyph], ready, 'the old field cannot refund a recast during windup');
  assert(older.fieldExtension > 0 && inscription.cooldownRefundApplied > 0, 'old fields still extend and other skills refund independently');
  engine.updatePendingSkillActions(1 / 6);
  const newest = engine.getActiveRuneFields()[2];
  for (let i = 0; i < 10; i += 1) engine.applyRuneFieldKillRewards(enemy);
  assert.equal(older.cooldownRefundApplied, 0);
  assert.equal(newest.cooldownRefundApplied, 9 * 0.35);
  assert(Math.abs(ready - player.skillCooldowns[glyph] - 9 * 0.35) < 0.00001, 'one refund budget per cooldown');
  newest.ttl = 0;
  engine.applyRuneFieldKillRewards(enemy);
  assert.equal(older.cooldownRefundApplied, 0, 'expiring the newest field does not reactivate an earlier cast');
}

{
  const { engine, enemy, cast } = encounter('runeMage');
  cast('rune_mage_ground_glyph');
  cast('rune_mage_grand_inscription');
  const [glyph, grand] = engine.getActiveRuneFields();
  const scale = () => engine.getSkillModifierDamageScale(skill('rune_mage_rune_mark'), enemy);
  const realNow = Date.now;
  let time = realNow();
  try {
    Date.now = () => time;
    engine.applyRuneFieldEnemyDebuff(enemy, grand);
    time += 500;
    engine.applyRuneFieldEnemyDebuff(enemy, glyph);
    assert.equal(scale(), 1.16, 'a weaker pulse cannot overwrite a live Grand Inscription');
    time += 9000;
    engine.holdMenuClocks(9000);
    assert.equal(scale(), 1.16, 'menu time does not expire the stronger pulse');
    time += 400;
    assert.equal(scale(), 1.08, 'Ground Glyph cannot prolong the stronger pulse');
    time += 400;
    assert.equal(scale(), 1);
    engine.applyRuneFieldEnemyDebuff(enemy, grand);
    time += 1000;
    engine.applyRuneFieldEnemyDebuff(enemy, glyph);
    assert.equal(scale(), 1.08, 'new pulses cannot revive an expired Grand Inscription');
  } finally {
    Date.now = realNow;
  }
}

{
  const { engine, player, enemy, addEnemy, cast } = encounter('fireMage');
  player.resource = 75;
  engine.enemies = [];
  cast('fire_mage_heat_vent');
  assert.equal(player.resource, 75, 'a missed Heat Vent keeps Heat');
  engine.enemies.push(enemy);
  const nearby = addEnemy(enemy.x + 30);
  cast('fire_mage_heat_vent');
  assert(enemy.burning && nearby.burning);
  assert.equal(player.resource, 50, 'a group hit spends Heat once');
  player.resource = 12;
  cast('fire_mage_heat_vent');
  assert.equal(player.resource, 0, 'a partial vent spends only the available Heat');
}

console.log('Starfall class setup, targeting, resource spending and follow-up checks passed for all 12 classes.');
