'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const practice = require('../../js/games/project-starfall/ui/practice.js');
const { getSkillBar } = require('../../js/games/project-starfall/ui/skill-state.js');
const create = () => createProjectStarfallEngine(null, data);
const map = id => data.MAPS.find(entry => entry.id === id);
const meadow = map('greenrootMeadow');
const spawn = { platformIndex: 0, x: 700 };
const ordinary = data.ENEMIES.find(entry => entry.id === 'glassback');
const engine = create();
const sent = [];
global.gaEvent = (id, fields) => sent.push({ id, ...fields });
engine.chooseClass('fighter', { name: 'PrivateHero' });
assert.equal(engine.getDifficultyId(), 'veteran');
assert.equal(engine.setDifficulty('constructor'), false);
assert.equal(engine.getDifficultyOptions().filter(item => item.selected).length, 1);
const monsters = {};
for (const id of ['adventure', 'veteran', 'ascendant']) {
  assert(engine.setDifficulty(id));
  const restored = create();
  assert(restored.restore(engine.serialize()));
  assert.equal(restored.getDifficultyId(), id);
  const random = Math.random;
  try {
    Math.random = () => 0.5;
    monsters[id] = restored.createEnemy(ordinary, spawn);
  } finally {
    Math.random = random;
  }
  restored.changeMap(meadow.id, { silent: true });
  assert.equal(restored.setDifficulty(id === 'veteran' ? 'adventure' : 'veteran'), false);
  assert.equal(restored.getDifficultyId(), id);
  const target = restored.createEnemy(data.ENEMIES.find(entry => entry.id === 'crackedMimic'), spawn);
  if (id === 'ascendant') assert.equal(new Set(target.eliteAffixIds).size, 2);
}
assert(monsters.adventure.maxHp < monsters.veteran.maxHp && monsters.ascendant.maxHp > monsters.veteran.maxHp);
assert(monsters.adventure.damage < monsters.veteran.damage && monsters.ascendant.damage > monsters.veteran.damage);
const legacy = engine.serialize();
delete legacy.state.player.difficulty;
delete legacy.state.playtest;
const returning = create();
assert(returning.restore(legacy));
assert.equal(returning.getDifficultyId(), 'veteran');
assert(returning.state.playtest.returning);
assert.equal(engine.getFieldProgressionScale(monsters.veteran), 1);
engine.setDifficulty('veteran');
engine.changeMap(meadow.id, { silent: true });
assert.equal(engine.getFieldProgressionScale({ level: 32, data: ordinary }), 0.18);
assert.equal(engine.getFieldProgressionScale({ level: 32, data: { behavior: 'boss' } }), 1);
assert(!engine.isOpenField(map('bramblekingCourt')));
assert(!engine.isOpenField(map('endlessRift')));
assert(!engine.isOpenField(map('starfallCrossing')));
const thicket = create();
thicket.chooseClass('mage');
thicket.state.player.level = 6;
thicket.changeMap('thornpathThicket', { silent: true });
const stag = data.ENEMIES.find(enemy => enemy.id === 'briarStag');
assert.equal(thicket.createEnemy(stag, spawn).level, 7);
thicket.state.player.level = 12;
assert(thicket.createEnemy(stag, spawn).level >= 12);
const hero = engine.state.player;
const mobs = engine.enemies;
hero.grounded = true;
engine.enemies = [];
const feel = {};
const stats = { speed: 200 };
const move = (dir, blocked = false) => engine.getFieldRunSpeed(stats, feel, dir, 0.1, blocked);
assert.equal(move(1).speed, 200);
for (let n = 0; n < 12; n++) assert.equal(move(1).speed, 200, 'walking never engages sprint');
engine.setInput('sprint', true);
const ramp = [move(1).speed, move(1).speed, move(1).speed];
assert(200 < ramp[0] && ramp[0] < ramp[1] && ramp[1] < ramp[2] && ramp[2] < 340);
assert.equal(Math.round(move(1).speed), 340);
assert.equal(move(-1).speed, ramp[0], 'reverse direction starts a fresh run');
for (let n = 0; n < 6; n++) move(1);
engine.enemies = [{ x: hero.x + 70, y: hero.y, hp: 20, w: 40, h: 50 }];
assert.equal(move(1).speed, 340, 'nearby enemies do not cause sudden changes of speed');
engine.setInput('sprint', false);
assert.equal(move(1).speed, 200);
assert.equal(move(1, true).speed, 200);
assert.equal(stats.speed, 200);
engine.enemies = mobs;
const huntEnemy = () => engine.createEnemy(ordinary, engine.getFieldHuntSpawn({ ...spawn, spawnGroupId: meadow.spawnGroups[0].id }, meadow.spawnGroups[0]));
for (let i = 0; i < 11; i++) engine.recordFieldHunt(mobs[0]);
assert.equal(huntEnemy().fieldEvent, '');
engine.recordFieldHunt(mobs[0]);
const carrier = huntEnemy();
assert.equal(carrier.fieldEvent, 'treasure');
assert.deepEqual(carrier.eliteAffixIds, ['marked']);
assert.equal(huntEnemy().fieldEvent, '');
engine.enemies.push(carrier);
assert.match(engine.getFirstHuntTip().title, /Optional carrier · 2 Upgrade Dust/);
assert.ok(engine.getFirstHuntTip().detail.includes(meadow.spawnGroups[0].label));
engine.state.onboarding.hidden = true;
assert.equal(engine.getFirstHuntTip(), null);
engine.state.onboarding.hidden = false;
carrier.weakPoint = 0;
assert.equal(engine.getFirstHuntTip(), null);
engine.enemies.pop();
const dust = engine.state.materials.upgradeDust;
engine.defeatEnemy(carrier);
engine.defeatEnemy(carrier);
assert.equal(engine.state.materials.upgradeDust, dust + 2);
assert.equal(engine.getFirstHuntTip(), null);
for (let i = 0; i < 11; i++) engine.recordFieldHunt(mobs[0]);
assert.equal(huntEnemy().fieldEvent, 'ambush');
assert.equal(huntEnemy().fieldEvent, 'ambush');
assert.equal(huntEnemy().fieldEvent, '');
engine.changeMap('starfallCrossing', { silent: true });
assert.equal(engine.fieldHunt, null);
engine.update(0.1);
assert(engine.state.playtest.activeSeconds > 0);
assert.equal(sent.filter(item => item.milestone_id === 'kill').length, 1);
assert(!JSON.stringify(sent).includes('PrivateHero'));
assert(sent.every(item => item.id === 'game_milestone' && item.game_id === 'project-starfall'));
const live = JSON.stringify(engine.serialize().state);
const count = sent.length;
const trial = practice.createPracticeEngine(null, engine);
for (const id of Object.keys({ ...data.BASE_CLASSES, ...data.ADVANCED_CLASSES })) {
  for (const [mode, size] of Object.entries({ target: 1, moving: 1, pack: 4, boss: 1 })) {
    const bar = practice.startRound(trial, id, mode, getSkillBar);
    assert.equal(trial.state.player.advancedClassId || trial.state.player.classId, id);
    assert.equal(trial.enemies.length, size);
    assert.equal(trial.enemies[0].isEncounterBoss, mode === 'boss');
    if (mode === 'moving') {
      const target = trial.enemies[0];
      const start = trial.getEnemySpatialIndex().entries[0].centerX;
      for (let i = 0; i < 30; i += 1) trial.update(1 / 30);
      const current = trial.getEnemySpatialIndex().entries[0].centerX;
      assert(current - start > 110 && Math.abs(current - (target.x + target.w / 2)) < 8,
        'practice targeting follows the moving enemy across spatial buckets');
    }
    assert.equal(new Set(bar.map(x => x.skillId)).size, 4);
    assert(trial.useSkill(bar[0].skillId), id + ' primary should be usable');
    trial.update(1 / 60);
    if (mode === 'target') {
      const target = trial.enemies[0];
      // Trap arming uses the game clock while projectile motion uses delta.
      const realNow = Date.now;
      let time = realNow();
      try {
        Date.now = () => time;
        for (let i = 0; i < 90 && target.hp === target.maxHp; i += 1) {
          time += 1000 / 60;
          trial.update(1 / 60);
        }
      } finally {
        Date.now = realNow;
      }
      assert(target.hp < target.maxHp, id + ' opening skill should connect from the practice spawn');
    }
    trial.defeatEnemy(trial.enemies[0]);
    assert.equal(trial.state.defeated, 0);
    assert.equal(trial.saveGame(), false);
  }
}
// A slow frame can expire a real-time cooldown while the simulation is
// still playing the windup. Held input must not overwrite a paid cast.
{
  const realNow = Date.now;
  let time = realNow();
  try {
    Date.now = () => time;
    assert.equal(practice.startRound(trial, 'guardian', 'tempo', getSkillBar), null);
    for (const early of [false, true]) {
      const bar = practice.startRound(trial, 'duelist', 'tempo', getSkillBar);
      const hero = trial.state.player;
      const cast = key => {
        assert(trial.useSkill(bar[key - 1].skillId));
        for (let frame = 0; frame < 50; frame += 1) {
          time += 1000 / 60;
          trial.update(1 / 60);
        }
      };
      assert.deepEqual(trial.tempoLesson, {});
      assert.equal(trial.enemies.length, 2);
      cast(1);
      cast(1);
      if (!early) cast(1);
      cast(2);
      assert(trial.tempoLesson.stepped);
      assert.equal(hero.classMechanics.duelistTempo, early ? 2 : 3);
      if (early) cast(1);
      assert.equal(trial.tempoLesson.switched, early ? 2 : undefined);
      const hp = trial.enemies[1].hp;
      const mp = hero.mp;
      cast(4);
      assert(trial.enemies[1].hp < hp && hero.mp < mp);
      assert.equal(hero.classMechanics.duelistTempo, 0);
      assert.equal(trial.tempoLesson.spent, early ? 1 : 3);
    }
    for (const id of Object.keys({ ...data.BASE_CLASSES, ...data.ADVANCED_CLASSES })) {
      const [primary] = practice.startRound(trial, id, 'target', getSkillBar);
      const target = trial.enemies[0];
      trial.setHeldSkill(primary.skillId, true);
      assert(trial.useSkill(primary.skillId));
      const serial = trial.state.player.skillCastSerial;
      for (let frame = 0; frame < 40 && target.hp === target.maxHp; frame += 1) {
        time += 120;
        trial.update(1 / 25);
        if (frame < 5) assert.equal(trial.state.player.skillCastSerial, serial, id + ' must finish the first windup');
      }
      trial.setHeldSkill(primary.skillId, false);
      assert(target.hp < target.maxHp, id + ' held skill must connect on a slow display');
    }
  } finally {
    Date.now = realNow;
  }
}
assert.equal(JSON.stringify(engine.serialize().state), live);
assert.equal(sent.length, count);
engine.grantPrototypeLevel(10);
assert.equal(sent.length, count);
// A public run starts on a real entry. Restoring it, entering a cooling
// room, or defeating the optional Titan cannot stand in for a new clear.
{
  const vault = create();
  vault.chooseClass('fighter');
  Object.assign(vault.state.player, { level: 45, advancedClassId: 'guardian' });
  const bosses = () => sent.map(event => event.milestone_id).filter(id => id.startsWith('boss_'));
  assert(vault.startDungeon('gearworks_vault'));
  assert.deepEqual(bosses(), ['boss_start']);
  const resumed = create();
  assert(resumed.restore(vault.serialize()));
  resumed.defeatEnemy(resumed.enemies.find(enemy => enemy.id === 'clockworkTitan'));
  assert.deepEqual(bosses(), ['boss_start']);
  resumed.defeatEnemy(resumed.enemies.find(enemy => enemy.id === 'quarryColossus'));
  assert.deepEqual(bosses(), ['boss_start', 'boss_clear']);
  assert(resumed.startDungeon('gearworks_vault'));
  assert.deepEqual(bosses(), ['boss_start', 'boss_clear']);
  assert(resumed.startDungeon('bramble_depths'));
  resumed.defeatEnemy(resumed.enemies.find(enemy => enemy.id === 'brambleking'));
  assert.deepEqual(bosses(), ['boss_start', 'boss_clear', 'boss_replay']);
  for (const excluded of ['assisted', 'practice', 'admin']) {
    const sim = create();
    sim.chooseClass('fighter');
    Object.assign(sim.state.player, { level: 45, advancedClassId: 'guardian' });
    if (excluded === 'practice') sim.practiceMode = 'target';
    if (excluded === 'assisted') sim.state.playtest.assisted = true;
    assert(excluded === 'admin' ? sim.enterBossEncounter('brambleking', { admin: true }) : sim.startDungeon('bramble_depths'));
    sim.defeatEnemy(sim.enemies.find(enemy => enemy.id === 'brambleking'));
    assert.deepEqual(bosses(), ['boss_start', 'boss_clear', 'boss_replay']);
  }
}
delete global.gaEvent;
console.log('Adventure checks passed for difficulty, field hunts, travel, milestones and 50 practice scenarios.');
