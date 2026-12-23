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
  const warnings = [];
  engine.onToast = value => warnings.push(value);
  const log = engine.state.log.slice();
  player.mp = timing.mpCost - 1;
  assert(!engine.useSkill(skill.id, { silent: true }));
  assert.equal(warnings.length, 0);
  assert(!engine.usePartySkill() && !engine.useSkill(skill.id), 'MP is checked before starting either cooldown');
  assert.equal(warnings.length, 1, 'both actions share one throttled explanation');
  assert.equal(warnings[0].message, `This skill costs ${timing.mpCost} MP. Attack uses none.`);
  assert.equal(warnings[0].kind, 'skillCost');
  assert.deepEqual(engine.state.log, log);
  assert.equal(player.mp, timing.mpCost - 1);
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

function checkHeldCombat() {
  const strike = 'berserker_blood_cleave';
  function fighter() {
    const e = createProjectStarfallEngine(null, data);
    e.chooseClass('fighter');
    const p = e.state.player;
    Object.assign(p, { advancedClassId: 'berserker', level: 100 });
    Object.assign(e.state.skills, { [strike]: 20, fighter_heavy_strike: 3, fighter_guard: 1 });
    e.invalidateStatsCache();
    p.mp = e.getStats().maxMp;
    return e;
  }
  const tick = (e, delta) => {
    e.frameId++;
    e.invalidateFrameStatsCache();
    e.update(delta);
  };
  for (const hz of [30, 60, 120, 240]) {
    for (const first of ['attack', 'skill']) {
      const e = fighter();
      const p = e.state.player;
      const start = clock;
      const casts = [];
      let paid = 0;
      for (const method of ['basicAttack', 'useSkill']) {
        const launch = e[method].bind(e);
        e[method] = (...args) => {
          const before = p.mp;
          const ok = launch(...args);
          if (ok) {
            const previous = casts.at(-1);
            if (previous) assert(clock - previous.at >= 350, 'keep the shared commitment');
            casts.push({ method, at: clock });
            if (method === 'useSkill') paid += before - p.mp;
          } else assert.equal(p.mp, before, 'refused actions cost nothing');
          return ok;
        };
      }
      const attack = () => {
        e.setInput('attack', true);
        e.basicAttack({ silent: true });
      };
      const cast = () => {
        e.setHeldSkill(strike, true);
        e.useSkill(strike);
      };
      if (first === 'attack') { attack(); cast(); }
      else { cast(); attack(); }
      assert.deepEqual(casts, [{ method: first === 'attack' ? 'basicAttack' : 'useSkill', at: start }]);
      for (let i = 1; i <= hz * 3; i++) {
        clock = start + Math.round(i * 1000 / hz);
        tick(e, 1 / hz);
      }
      assert(casts.length >= 8);
      for (let i = 1; i < casts.length; i++) {
        assert.notEqual(casts[i].method, casts[i - 1].method, `both legal holds take turns at ${hz} Hz`);
      }
      assert.equal(paid, 4 * casts.filter(x => x.method === 'useSkill').length);
      const total = casts.length;
      e.setHeldSkill(strike, false);
      e.setInput('attack', false);
      clock += 800;
      tick(e, 1 / hz);
      assert.equal(casts.length, total);
    }
  }

  // A lone Heavy Strike cools in 340 ms, just before shared recovery.
  // Changing its retry interval would also increase unopposed damage.
  const solo = fighter();
  solo.setHeldSkill('fighter_heavy_strike', true);
  solo.updateHeldSkills();
  const soloMp = solo.state.player.mp;
  for (let i = 0; i < 40; i++) {
    clock += 8;
    tick(solo, 0.008);
  }
  clock += 22;
  tick(solo, 0.022);
  clock += 12;
  solo.updateHeldSkills();
  assert.equal(solo.state.player.mp, soloMp);
  clock += 120;
  solo.updateHeldSkills();
  assert(solo.state.player.mp < soloMp);

  // Competing held controls, including a blocked first press during windup.
  const e = fighter();
  const p = e.state.player;
  e.setInput('attack', true);
  assert(e.basicAttack());
  e.setHeldSkill(strike, true);
  e.setHeldSkill('fighter_guard', true);
  assert(!e.useSkill('fighter_guard'));
  clock += 400;
  tick(e, 1 / 30);
  assert(p.skillCooldowns.fighter_guard, 'new guard takes the first opening');
  assert(!p.skillCooldowns[strike]);
  e.setHeldSkill('fighter_guard', false);
  e.setHeldSkill(strike, false);
  clock += 410;
  tick(e, 1 / 30);
  assert(!p.skillCooldowns[strike], 'release discards the turn');
  assert(p.attackTimer > clock / 1000);
  p.mp = 0;
  e.setHeldSkill(strike, true);
  clock += 400;
  tick(e, 1 / 30);
  assert(!p.skillCooldowns[strike] && p.attackTimer > clock / 1000, 'failed skill lets the basic proceed');
  e.setHeldSkill('fighter_heavy_strike', true);
  p.mp = 150;
  for (let i = 0; i < 50; i++) {
    clock += 33;
    tick(e, 1 / 30);
  }
  assert(p.skillCooldowns[strike] && p.skillCooldowns.fighter_heavy_strike, 'both bound skills rotate');
  e.changeMap('greenrootMeadow', { silent: true });
  assert(!e.input.attack && !e.heldSkillIds.size);
  const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), { engine: e });
  ui.handleAttackKey('KeyJ', true, { repeat: true });
  ui.handleSkillKey({ skillId: strike }, 'Digit1', true, { repeat: true });
  assert(!e.input.attack && !e.heldSkillIds.size, 'OS repeats cannot resurrect cleared inputs');
}

const realNow = Date.now;
try {
  Date.now = () => clock;
  checkPartySkills();
  checkTriggers();
  checkTravel();
  checkHeldCombat();
} finally {
  Date.now = realNow;
}
console.log('Starfall party skills, shared timers, trap entry and encounter cleanup passed.');
