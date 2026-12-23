'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { getPlatformSurfaceY } = require('../../js/games/project-starfall/core/geometry.js');
const { getHorizontalMovementStepPlan, getVerticalMovementStepPlan } = require('../../js/games/project-starfall/engine/movement.js');

let clock = 1_800_000_000_000;
const original = Date.now;
function setup() {
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass('fighter');
  return engine;
}

function testParty(fps, classId, interrupt) {
  const engine = setup();
  const target = engine.createEnemy(data.ENEMIES.find(entry => entry.id === 'slimelet'), { x: 420, platformIndex: 0 });
  target.maxHp = target.hp = 10000;
  engine.enemies = [target];
  const member = engine.createGeneratedPartyMember(classId, 0);
  engine.state.party.members = [member];
  engine.normalizePartyMemberRuntime(member, 0);
  const ranged = classId === 'fireMage';
  Object.assign(member, {
    x: target.x - (ranged ? 165 : 45), y: target.y + target.h - member.h,
    hp: member.maxHp, grounded: true, facing: 1, nextSkillAt: 0, nextAttackAt: 0, nextBuffAt: Infinity
  });
  const start = clock;
  assert(engine.usePartyMemberSkill(member, target, clock / 1000, target.x - member.x));
  const release = ranged ? 1 / 6 : 0.09;
  const state = ranged ? 'skill' : 'basic';
  assert.strictEqual(member.animationState, state);
  assert.strictEqual(target.hp, 10000);
  if (interrupt) engine.damagePartyMember(member, 1, 'interrupt');
  let firstContact = 0;
  for (let frame = 1; frame <= fps; frame += 1) {
    clock = start + frame * 1000 / fps;
    engine.updatePrototypeParty(1 / fps);
    if (!interrupt && frame / fps < 0.3) assert.strictEqual(member.animationState, state, 'AI must not overwrite the action');
    if (frame / fps < release - 0.000001) {
      assert.strictEqual(target.hp, 10000);
      assert(!engine.projectiles.length, 'no projectile before release');
    }
    if (!interrupt && ranged && frame === Math.ceil(release * fps)) {
      assert.strictEqual(engine.projectiles.length, 1);
      assert.strictEqual(target.hp, 10000, 'an airborne projectile is not a hit');
    }
    engine.updateProjectiles(1 / fps);
    if (target.hp < 10000 && !firstContact) firstContact = frame;
  }
  if (interrupt) assert.strictEqual(firstContact, 0, 'reaction cancels pending skill');
  else if (ranged) assert(firstContact > Math.ceil(release * fps), 'projectile must travel before impact');
  else assert.strictEqual(firstContact, Math.ceil(release * fps), 'melee damage starts on the strike frame');
}

function testPartyLifetime(classId, mode) {
  const engine = setup();
  engine.state.player.level = 45;
  engine.changeMap('greenrootMeadow');
  const target = engine.createEnemy(data.ENEMIES.find(enemy => enemy.id === 'glassback'), { x: 420, platformIndex: 0 });
  target.maxHp = target.hp = 50000;
  engine.enemies = [target];
  const member = engine.createGeneratedPartyMember(classId, 0);
  engine.state.party.members = [member];
  engine.normalizePartyMemberRuntime(member, 0);
  const distance = classId === 'guardian' ? 50 : 165;
  Object.assign(member, {
    x: target.x - distance, y: target.y + target.h - member.h, hp: member.maxHp,
    grounded: true, groundedPlatformIndex: 0, groundedPlatformId: engine.runtime.platforms[0].id,
    facing: 1, nextSkillAt: 0, nextAttackAt: 0, nextBuffAt: clock / 1000 + 100
  });
  const drop = engine.dropLootItem({ name: 'Dust', uid: 'party_drop', materialId: 'upgradeDust', quantity: 1 }, target);
  drop.mapId = mode === 'local' ? engine.state.mapId : 'orebackQuarry';
  engine.invalidateLootDropCaches();
  engine.updateEnemies = () => {};
  let contacts = 0;
  const apply = engine.applyPartySkillContact.bind(engine);
  engine.applyPartySkillContact = (...args) => {
    contacts += 1;
    return apply(...args);
  };
  assert(engine.usePartyMemberSkill(member, target, clock / 1000, distance));
  assert(engine.pendingPartySkills.has(member));
  assert.strictEqual(target.hp, 50000);
  const saved = engine.serialize();
  assert(!saved.state.party.members[0].targetEnemyUid);
  assert(!saved.state.party.members[0].animationState);
  if (mode === 'reload') {
    saved.state.party.__projectStarfallPartyStateNormalized = true;
    assert(engine.restore(saved));
    assert(!engine.pendingPartySkills.has(member));
    assert.strictEqual(engine.state.party.members[0].hp, member.hp);
    assert(!Object.keys(engine.state.party).includes('__projectStarfallPartyStateNormalized'));
    return;
  }
  if (mode === 'replace') {
    engine.getActivePrototypePartyMembers();
    const replacement = { ...member };
    engine.state.party.members[0] = replacement;
    assert.strictEqual(engine.getActivePrototypePartyMembers()[0], replacement);
    assert(!engine.advancePartySkill(member, 1));
    assert(!engine.pendingPartySkills.has(replacement));
    assert.strictEqual(target.hp, 50000);
    return;
  }
  if (mode === 'travel') {
    assert(engine.changeMap('starfallCrossing'));
    assert(!engine.pendingPartySkills.has(member));
    return;
  }
  if (mode === 'lost') engine.enemies = [];
  if (mode === 'dodge') target.x += 700;
  if (mode === 'climb') member.climbing = true;
  if (mode === 'death') engine.damagePartyMember(member, member.hp * 100, 'lethal');
  if (mode === 'interrupt') engine.damagePartyMember(member, 1, 'hit');
  const hit = ['moving', 'local'].includes(mode);
  if (!hit) {
    engine.advancePartySkill(member, 0.3);
    engine.updateProjectiles(0.3);
    assert(!engine.pendingPartySkills.has(member));
    assert.strictEqual(target.hp, 50000);
    assert.strictEqual(contacts, 0);
    assert(!engine.projectiles.length);
    return;
  }
  for (let index = 0; index < 22; index += 1) {
    clock += 1000 / 30;
    if (mode === 'moving') target.x += 0.25;
    engine.getQuestNpcSnapshot();
    engine.update(1 / 30);
    assert.strictEqual(engine.getActivePrototypePartyMembers()[0], member);
    if (index < 2) assert.strictEqual(target.hp, 50000);
  }
  assert.strictEqual(contacts, 1);
  assert(target.hp < 50000);
  assert(!engine.pendingPartySkills.has(member));
  assert(member.nextSkillAt > 0);
  if (classId === 'fireMage') assert(target.burning > 0);
  if (classId === 'sniper') assert(target.marked > 0);
}

function playerFixture(classId, facing) {
  const engine = createProjectStarfallEngine(null, data);
  const branch = data.ADVANCED_CLASSES[classId];
  const family = branch?.baseClass || classId;
  engine.chooseClass(family);
  const player = engine.state.player;
  const ground = engine.runtime.platforms[0];
  Object.assign(player, {
    level: 80, advancedClassId: branch ? classId : '', x: 500, y: ground.y - player.h,
    grounded: true, groundedPlatformIndex: 0, groundedPlatformId: ground.id,
    hp: 10000, mp: 10000, facing, attackTimer: 0, combatLockUntil: 0, skillCooldowns: {}
  });
  const skill = data.SKILLS.find((entry) => entry.owner === classId);
  engine.state.skills[skill.id] = 1;
  const x = player.x + facing * (family === 'fighter' ? 52 : 165);
  const target = engine.createEnemy(data.ENEMIES.find((entry) => entry.id === 'slimelet'), { x, platformIndex: 0 });
  Object.assign(target, { x, y: ground.y - target.h, hp: 10000, maxHp: 10000 });
  engine.enemies = [target];
  engine.updateEnemies = () => {};
  engine.updateWaveSpawns = () => {};
  engine.getAsset = (path) => path === data.CLASS_ACTION_SHEET ? {} : null;
  return { engine, player, skill, family, target };
}

function testPlayerRelease(classId, fps, basic, held) {
  const facing = held ? -1 : 1;
  const { engine, player, skill, family, target } = playerFixture(classId, facing);
  const method = basic ? 'releaseBasicAttack' : 'resolvePreparedSkill';
  const release = engine[method].bind(engine);
  const seconds = basic ? (family === 'fighter' ? 0.09 : 0.13) : 1 / 6;
  const contact = family === 'fighter' ? 3 : 4;
  const eventTick = Math.ceil(seconds * fps);
  const description = [classId, fps, method, held ? 'held' : 'pressed'].join(' ');
  const frames = [];
  const capture = () => {
    const snapshot = engine.getPlayerRenderSnapshot();
    assert.strictEqual(snapshot.animationFrame.actionFamily, family, description);
    assert.strictEqual(snapshot.facing, facing, description);
    return snapshot.animationFrame.frameIndex;
  };
  engine[method] = (...args) => {
    frames.push(capture());
    return release(...args);
  };
  const start = clock;
  if (held) {
    if (basic) engine.setInput('attack', true);
    else engine.setHeldSkill(skill.id, true);
    engine.update(1 / fps);
    if (basic) engine.setInput('attack', false);
    else engine.setHeldSkill(skill.id, false);
  } else {
    assert(basic ? engine.basicAttack() : engine.useSkill(skill.id), description);
  }
  assert.strictEqual(capture(), 0, description);
  engine.setInput(facing > 0 ? 'left' : 'right', true);
  for (let tick = 1; tick <= eventTick; tick += 1) {
    clock = start + tick * 1000 / fps;
    engine.update(1 / fps);
    if (tick < eventTick) {
      assert(capture() < contact, description + ' reached impact before the event');
      assert.strictEqual(target.hp, 10000);
      assert.strictEqual(engine.projectiles.length, 0);
      assert.strictEqual(frames.length, 0, description);
      if (!basic) assert(engine.effects.some((effect) => effect.playerCastSerial), description + ' missing preparation');
    }
  }
  assert.deepStrictEqual(frames, [contact], description);
  assert.strictEqual(capture(), contact, description + ' display and release poses disagree');
  assert(!engine.effects.some((effect) => effect.playerCastSerial), description + ' stale preparation');
  if (family === 'fighter') assert(target.hp < 10000, description + ' missing melee damage');
  if (family !== 'fighter' && (basic || skill.targeting?.mode === 'projectile')) {
    assert(engine.projectiles.length > 0, description + ' missing projectile');
    assert.strictEqual(Math.sign(engine.projectiles[0].vx), facing, description + ' projectile facing');
  }
  if (basic && fps === 30) {
    const before = player.x;
    clock = start + 500 / 3;
    engine.updatePlayer(1 / fps);
    assert((player.x - before) * facing < 0, description + ' movement should resume before recovery');
    assert.strictEqual(player.facing, facing, description + ' contact pose should not reverse');
    clock = start + 300;
    engine.updatePlayer(1 / fps);
    assert.strictEqual(player.facing, -facing, description + ' recovery should accept a new direction');
  }
  clock = start + 1000;
}

function testInterruptedCast() {
  const { engine, player, skill } = playerFixture('mage', 1);
  assert(engine.useSkill(skill.id));
  engine.updateEffects(0.1);
  player.invulnerableUntil = 0;
  engine.damagePlayer(50, 'interrupt');
  assert(!engine.pendingSkillActions.length);
  assert(!engine.effects.some((effect) => effect.playerCastSerial));
  engine.updateEffects(0.25);
  assert.strictEqual(engine.projectiles.length, 0);

  const next = playerFixture('mage', 1);
  next.engine.state.skills.mage_magic_bolt = 3;
  next.engine.state.skills.mage_blink = 1;
  assert(next.engine.basicAttack());
  clock += 70;
  assert(next.engine.useSkill('mage_blink'));
  assert.strictEqual(next.player.animationState, 'basic', 'instant movement preserves the attack pose');
  clock += 60;
  assert(next.engine.advancePendingBasicAttack());
  assert.strictEqual(next.engine.getPlayerRenderSnapshot().animationFrame.frameIndex, 4);
}

function testRamps(fps) {
  const engine = setup();
  engine.changeMap('greenrootMeadow', { silent: true });
  const player = engine.state.player;
  for (const link of engine.runtime.rampConnections) {
    for (const descending of [true, false]) {
      const source = descending ? link.upperPlatformIndex : link.lowerPlatformIndex;
      const destination = descending ? link.lowerPlatformIndex : link.upperPlatformIndex;
      const seam = descending ? link.upperX : link.lowerX;
      const direction = Math.sign((descending ? link.lowerX : link.upperX) - seam);
      engine.placePlayerOnRuntimePlatform(source, seam - direction * 30 - player.w / 2);
      const key = direction > 0 ? 'right' : 'left';
      engine.setInput(key, true);
      let entered = false;
      for (let tick = 0; tick < fps * 4; tick += 1) {
        clock += 1000 / fps;
        engine.updatePlayer(1 / fps);
        const platform = engine.runtime.platforms[player.groundedPlatformIndex];
        assert(player.grounded, `${link.id} at ${fps}Hz lost ground`);
        assert(Math.abs(player.y + player.h - getPlatformSurfaceY(platform, player.x + player.w / 2)) < 0.01);
        if (platform.index === link.rampPlatformIndex) entered = true;
        if (entered && platform.index === destination) break;
      }
      assert(entered && player.groundedPlatformIndex === destination, `${link.id} at ${fps}Hz missed destination`);
      engine.setInput(key, false);
    }
  }
}

function travel(fps) {
  const body = { vx: 0, vy: -510, x: 0, y: 300, grounded: true };
  for (let tick = 0; tick < fps / 2; tick += 1) {
    const step = getHorizontalMovementStepPlan(body, { speed: 220 }, tick < fps / 5 ? 1 : 0, 1 / fps, false, null, {
      groundAcceleration: 8.4, groundFrictionActive: 0.94, groundFrictionIdle: 0.76
    });
    body.vx = step.vx;
    body.x += step.xDelta;
    const vertical = getVerticalMovementStepPlan(body, 1 / fps, { gravity: 1600 });
    body.vy = vertical.vy;
    body.y = vertical.y;
  }
  return body;
}

function testRenderClock() {
  const engine = setup();
  const basic = data.GENERIC_PLAYER_ANIMATION_ASSET.states.basic;
  assert.strictEqual(engine.getWeightedAnimationFrameIndex(basic, 0.09), 3);
  assert.strictEqual(engine.getWeightedAnimationFrameIndex(basic, 0.13), 4);
  const epoch = 1_800_000_000;
  assert.strictEqual(engine.getWeightedAnimationFrameIndex(basic, epoch + 0.09 - epoch), 3);
  engine.state.pet.unlocked = true;
  const runtime = engine.ensurePetRuntimePosition(engine.petRuntime);
  Object.assign(runtime, { vx: 80, animationState: 'run' });
  const before = JSON.stringify(runtime);
  engine.running = true;
  engine.update = () => {};
  engine.draw = () => {
    const snapshot = engine.getPetRenderSnapshot();
    clock += 150;
    assert.deepStrictEqual(engine.getPetRenderSnapshot(), snapshot);
    assert.strictEqual(JSON.stringify(runtime), before, 'drawing must not write to pet state');
  };
  engine.frame(16);
  engine.setActorAnimation(engine.state.player, 'basic', 0.38, { lock: true, force: true });
  engine.stop();
  const initial = engine.getPlayerRenderSnapshot().animationFrame;
  clock += 2000;
  assert.deepStrictEqual(engine.getPlayerRenderSnapshot().animationFrame, initial);
  engine.start();
  assert.deepStrictEqual(engine.getPlayerRenderSnapshot().animationFrame, initial);
}

try {
  Date.now = () => clock;
  testRenderClock();
  for (const family of ['guardian', 'fireMage', 'sniper']) {
    for (const mode of ['moving', 'local', 'reload', 'replace', 'travel', 'lost', 'dodge', 'climb', 'death', 'interrupt']) {
      testPartyLifetime(family, mode);
    }
  }
  testInterruptedCast();
  for (const fps of [30, 60, 100, 120, 144, 240]) {
    for (const id of Object.keys(data.PLAYER_ANIMATION_ASSETS)) {
      for (const basic of [true, false]) {
        testPlayerRelease(id, fps, basic, false);
        if (data.BASE_CLASSES[id]) testPlayerRelease(id, fps, basic, true);
      }
    }
  }
  const reference = travel(60);
  for (const fps of [30, 60, 120, 240]) {
    const body = travel(fps);
    assert(Math.abs(reference.x - body.x) < 0.1 && Math.abs(reference.y - body.y) < 0.01);
    testRamps(fps);
    for (const classId of ['fireMage', 'guardian']) {
      testParty(fps, classId, false);
      testParty(fps, classId, true);
    }
  }
  console.log('Starfall player release poses passed at 30/60/100/120/144/240 Hz, plus party, interruption and movement checks.');
} finally {
  Date.now = original;
}
