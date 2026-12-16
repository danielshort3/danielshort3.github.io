'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');

const buffs = {
  guardian: 'shieldWall', berserker: 'warCry', duelist: 'rallyingFlourish',
  fireMage: 'ignitionAura', runeMage: 'runeCircle', stormMage: 'stormfront',
  sniper: 'eagleEye', trapper: 'tacticalField', beastArcher: 'packCall'
};
const getSkill = (id) => data.SKILLS.find((skill) => skill.id === id);
let clock = 1800000000000;

function character(branch, rank = 1) {
  const engine = createProjectStarfallEngine(null, data);
  const player = engine.state.player;
  const advanced = data.ADVANCED_CLASSES[branch];
  Object.assign(player, { classId: advanced.baseClass, advancedClassId: branch, level: 60, grounded: true });
  const skill = getSkill(advanced.partySkillId);
  for (const requirement of skill.prerequisites) engine.state.skills[requirement.skillId] = requirement.rank;
  engine.state.skills[skill.id] = rank;
  player.mp = engine.getStats().maxMp;
  player.hp = engine.getStats().maxHp - 50;
  const ui = Object.create(ProjectStarfallUi.prototype);
  Object.assign(ui, { engine, snapshot: engine.snapshot(), focusCanvas() {} });
  return { engine, player, skill, ui };
}

function checkPartySkills() {
  for (const [branch, buff] of Object.entries(buffs)) {
    for (const cardFirst of [true, false]) {
      const { engine, player, skill, ui } = character(branch);
      const fromCard = () => ui.activateSkillSelection(skill.id);
      const fromParty = () => engine.usePartySkill();
      const before = ui.getPartySkillState();
      const mp = player.mp;
      const hp = player.hp;
      assert(before.ready);
      assert((cardFirst ? fromCard : fromParty)(), skill.id);
      assert.equal(player.animationState, 'party');
      assert.equal(player.buffs[skill.id], player.buffs[buff]);
      assert.equal(player.buffs[buff] - clock / 1000, branch === 'trapper' ? 18 : branch === 'runeMage' ? 20 : 15);
      assert.equal(player.mp, mp - before.mpCost + (branch === 'beastArcher' ? Math.round(mp * 0.08) : 0));
      if (branch === 'beastArcher') assert(player.hp > hp);
      if (branch === 'duelist') assert.equal(player.classMechanics.duelistTempo, 2);
      if (branch === 'guardian') assert(player.shield > 0);
      assert.deepEqual(engine.effects.filter(effect => effect.type === 'partyBuff').map(effect => effect.buffId), [buff]);
      assert(!engine.effects.some(effect => effect.type === 'field' || effect.type === 'skillArea'));
      assert.equal(player.partyTimer, player.skillCooldowns[skill.id]);
      assert.equal(engine.getActiveCooldowns().length, 1);
      assert.equal(engine.getActiveCooldowns()[0].remaining, before.cooldown);
      const mpAfter = player.mp;
      clock += 1500;
      assert(!(cardFirst ? fromParty : fromCard)(), 'the other binding cannot bypass the same cooldown');
      engine.setHeldSkill(skill.id, true);
      engine.updateHeldSkills();
      assert.equal(player.mp, mpAfter);
      ui.snapshot = engine.snapshot();
      const after = ui.getPartySkillState();
      assert(!after.ready);
      assert.equal(after.remaining, before.cooldown - 1.5);
      const overlay = [];
      ui.drawSkillIcon = () => {};
      ui.drawCanvasSkillCooldownOverlay = (ctx, x, y, size, entry) => overlay.push(entry.remaining);
      ui.drawActionIcon({}, { id: 'party', type: 'action' }, 0, 0, 32);
      ui.drawActionIcon({}, { type: 'skill', skillId: skill.id }, 0, 0, 32);
      assert.deepEqual(overlay, [after.remaining, after.remaining]);
      clock = player.partyTimer * 1000 + 1;
      assert((cardFirst ? fromParty : fromCard)(), 'the shared deadline expires on both routes');
    }
  }
  const { engine, skill, player, ui } = character('fireMage', 0);
  assert(!ui.getPartySkillState().ready && !engine.usePartySkill() && !engine.useSkill(skill.id));
  engine.state.skills[skill.id] = 1;
  const ordinaryStats = engine.getStats();
  engine.getStats = () => ({ ...ordinaryStats, cooldownRecoveryPercent: 20, resourceCostReductionPercent: 20 });
  ui.snapshot = engine.snapshot();
  const timing = ui.getPartySkillState();
  assert.equal(timing.cooldown, 60);
  assert(ui.getSkillSnapshotParts(skill).includes('CD 60s'));
  assert(ui.getSkillDetailLines(skill).some(line => line.includes('MP ' + timing.mpCost) && line.includes('60s')));
  player.mp = timing.mpCost - 1;
  assert(!engine.usePartySkill() && !engine.useSkill(skill.id), 'MP is checked before starting either cooldown');
  player.mp += 1;
  engine.setHeldSkill(skill.id, true);
  engine.updateHeldSkills();
  assert.equal(player.mp, 0);
  assert.equal(engine.getActiveCooldowns()[0].progress, 1);
  clock += 2000;
  player.partyTimer = 0;
  assert(!engine.usePartySkill(), 'respect old card-only cooldowns');
  player.partyTimer = player.skillCooldowns[skill.id];
  delete player.skillCooldowns[skill.id];
  assert(!engine.useSkill(skill.id), 'respect old party-only cooldowns');
}

function placeTrap(engine) {
  engine.resolvePreparedSkill(getSkill('trapper_tripwire'), 1, engine.getStats());
  return engine.state.player.activeSkillObjects.at(-1);
}

function addEnemy(engine, trap, offset = 0) {
  const enemy = engine.createEnemy(data.ENEMIES.find(entry => entry.id === 'slimelet'), { x: trap.x, platformIndex: 0 });
  Object.assign(enemy, { x: trap.x - 10 + offset, y: trap.y - 30, hp: 10000, maxHp: 10000, defense: 0 });
  engine.enemies.push(enemy);
  return enemy;
}

function checkTriggers() {
  for (const fps of [30, 60, 120, 240]) {
    const { engine, player } = character('trapper');
    const trap = placeTrap(engine);
    const enemy = addEnemy(engine, trap);
    const tick = () => {
      clock += 1000 / fps;
      engine.updateSkillObjects(1 / fps);
    };
    tick();
    assert.equal(enemy.hp, 10000);
    assert(!engine.getActiveTrapVisuals()[0].armed);
    clock = trap.armedAt * 1000 + 1;
    tick();
    const hp = enemy.hp;
    assert(hp < 10000);
    for (let i = 0; i < fps; i += 1) tick();
    assert.equal(enemy.hp, hp, fps + ' Hz must not spend charges on a stationary enemy');
    assert.equal(player.activeSkillObjects[0].charges, 3);
    enemy.x += 500;
    tick();
    enemy.x -= 500;
    tick();
    assert(enemy.hp < hp);
    assert.equal(player.activeSkillObjects[0].charges, 2);
    const before = enemy.hp;
    engine.resolvePreparedSkill(getSkill('trapper_detonate'), 1, engine.getStats());
    assert(enemy.hp < before, 'manual detonation can hit an occupant again');
    assert.equal(engine.getActiveTrapVisuals().length, 0);
    assert.equal(player.activeSkillObjects.length, 0);
  }
  const { engine, player } = character('trapper');
  const first = placeTrap(engine);
  clock += 1;
  const second = placeTrap(engine);
  first.charges = 1;
  const far = addEnemy(engine, first, 92);
  const near = addEnemy(engine, first);
  clock += 200;
  engine.updateSkillObjects(1 / 60);
  assert(near.hp < 10000 && far.hp < 10000);
  assert.deepEqual(player.activeSkillObjects.map(trap => [trap.uid, trap.charges]), [[second.uid, 2]]);
  engine.updateSkillObjects(1 / 60);
  assert.equal(player.activeSkillObjects[0].charges, 2, 'occupancy survives combat normalization across overlapping traps');
  clock += 16000;
  assert.equal(engine.getActiveTrapVisuals().length, 0);
  engine.effects = [];
  engine.resolvePreparedSkill(getSkill('trapper_detonate'), 1, engine.getStats());
  assert(!engine.effects.some(effect => effect.type === 'skillArea' && effect.r === second.r + 60), 'expired traps cannot detonate');
}

function checkTravel() {
  const { engine, player } = character('trapper');
  const transition = (change) => {
    placeTrap(engine);
    assert.equal(engine.getActiveTrapVisuals().length, 1);
    assert(change());
    assert.equal(engine.state.player.activeSkillObjects.length, 0);
    assert.equal(engine.getActiveTrapVisuals().length, 0);
    assert(!engine.effects.some(effect => effect.type === 'field'));
  };
  transition(() => engine.travelToMap('greenrootMeadow'));
  transition(() => engine.changeChannel('ch2'));
  transition(() => engine.enterBossEncounter('brambleking'));
  transition(() => engine.enterClassTrialInstance(data.CLASS_TRIALS[0], { silent: true }));
  transition(() => engine.returnFromClassTrialInstance({ silent: true }));
  transition(() => {
    const payload = engine.serialize();
    assert.deepEqual(payload.state.player.activeSkillObjects, []);
    assert.equal(player.activeSkillObjects.length, 1, 'serializing leaves the live encounter alone');
    payload.state.player.activeSkillObjects = player.activeSkillObjects.slice();
    return engine.restore(payload);
  });
}

const realNow = Date.now;
try {
  Date.now = () => clock;
  checkPartySkills();
  checkTriggers();
  checkTravel();
} finally {
  Date.now = realNow;
}
console.log('Starfall party skills, shared timers, trap entry and encounter cleanup passed.');
