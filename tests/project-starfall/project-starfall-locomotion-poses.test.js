'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { advanceLocomotionPose } = require('../../js/games/project-starfall/engine/visuals.js');
const { normalizeKeybinds } = require('../../js/games/project-starfall/ui/keybindings.js');

let clock = 1_800_000_000_000;
const originalNow = Date.now;
const allFrames = Array.from({ length: 8 }, (_, index) => index);

function setup(classId) {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass(classId));
  return engine;
}

function tick(engine, fps) {
  clock += 1000 / fps;
  engine.updatePlayer(1 / fps);
  const player = engine.state.player;
  return engine.getAnimationFrame(engine.getPlayerAnimation(), player.animationState, player).frameIndex;
}

function checkJump(classId, fps, interrupt = '') {
  const engine = setup(classId);
  const player = engine.state.player;
  const rows = { jump: [], fall: [] };
  let contact = null;
  engine.setInput('jump', true);
  for (let step = 0; step < fps; step += 1) {
    const frame = tick(engine, fps);
    engine.setInput('jump', false);
    const state = player.animationState;
    if (state === 'idle') {
      assert(contact != null, 'stand only after landing');
      assert(Math.abs((step - contact) / fps - 0.1) < 1e-6);
      break;
    }
    const row = rows[state];
    if (row.at(-1) !== frame) {
      row.push(frame);
      const pose = engine.getPlayerRenderSnapshot().animationFrame;
      assert.strictEqual(pose.frameIndex, frame, 'snapshot and Canvas must agree');
      assert.strictEqual(engine.getPlayerRenderSnapshot().animationFrame.frameIndex, frame, 'drawing is read-only');
      const rig = { animationStates: engine.getPlayerAnimation().states };
      assert.strictEqual(engine.getRigRenderFrame(rig, state, player).frameIndex, frame);
    }
    assert.strictEqual(player.grounded, state === 'fall' && frame >= 5, 'boots plant only on the ground');
    if (player.grounded && contact == null) {
      contact = step;
      assert.strictEqual(frame, 5);
      if (interrupt) {
        if (interrupt === 'hit') engine.setActorAnimation(player, 'hit', 0.2, { force: true, lock: true });
        else engine.setInput(interrupt, true);
        tick(engine, fps);
        assert.strictEqual(player.animationState, interrupt === 'right' ? 'run' : interrupt);
        return;
      }
    }
  }
  assert.strictEqual(player.animationState, 'idle');
  assert.deepStrictEqual(rows, { jump: allFrames, fall: allFrames }, classId + ' at ' + fps + ' Hz');
}

function checkStride(fps) {
  for (const speed of [132, 264]) {
    const actor = { grounded: true, x: 0, y: 0 };
    let pose;
    for (let step = 1; step <= fps; step += 1) {
      const x = actor.x;
      actor.x = step * speed / fps;
      pose = advanceLocomotionPose(actor, pose, { x, y: 0 }, 1 / fps, 520);
      assert.strictEqual(pose.frame, Math.floor(actor.x / 16.5 + 1e-9) % 8, 'stride follows distance');
    }
    actor.vx = 200;
    assert.strictEqual(advanceLocomotionPose(actor, pose, actor, 1 / fps, 520).state, 'idle', 'pushing against a wall');
  }
}

function combatSetup(classId) {
  const engine = setup(classId);
  engine.updateEnemies = () => {};
  engine.updateWaveSpawns = () => {};
  engine.getAsset = (path) => path === data.CLASS_ACTION_SHEET ? {} : null;
  return engine;
}

function checkMovingAttack(classId, fps) {
  const engine = combatSetup(classId);
  const player = engine.state.player;
  const start = clock;
  engine.setInput('right', true);
  engine.setInput('attack', true);
  assert(engine.basicAttack());
  const firstStrike = player.animationStartedAt;
  const stride = new Set();
  for (let step = 1; step <= fps * 0.6; step += 1) {
    clock = start + step * 1000 / fps;
    engine.update(1 / fps);
    const { animationState, animationFrame } = engine.getPlayerDisplayPose(player);
    if (player.animationStartedAt !== firstStrike) {
      assert.strictEqual(animationState, 'basic', 'a new windup replaces the previous stride');
      assert.strictEqual(animationFrame.frameIndex, 0);
      assert(stride.size >= 3, 'recovery uses several distinct steps before the next strike');
      return;
    }
    if (step === Math.ceil((classId === 'fighter' ? 0.09 : 0.13) * fps)) {
      assert.strictEqual(animationState, 'basic');
      assert.strictEqual(animationFrame.frameIndex, classId === 'fighter' ? 3 : 4);
    }
    if (animationState === 'run') {
      assert.strictEqual(player.animationState, 'basic', 'display poses leave the attack clock alone');
      assert(player.actionLockUntil > clock / 1000 && !engine.pendingPlayerAttack);
      assert.strictEqual(animationFrame.sheet, engine.getPlayerAnimation().sheet);
      if (!stride.size) assert.strictEqual(animationFrame.frameIndex, 0);
      stride.add(animationFrame.frameIndex);
    }
  }
  assert.fail('held attack should repeat');
}

function checkAttackLanding(fps, interrupt = '') {
  const engine = combatSetup('archer');
  const player = engine.state.player;
  const start = clock;
  const landing = new Set();
  let aerialRecovery = false;
  let touchdown = false;
  let firstPlant = 0;
  engine.setInput('jump', true);
  for (let step = 1; step <= fps; step += 1) {
    clock = start + step * 1000 / fps;
    if (step === 2) engine.setInput('jump', false);
    if (step === Math.round(fps / 12)) engine.setInput('attack', true);
    if (step === Math.round(fps * 0.67)) engine.setInput('attack', false);
    engine.update(1 / fps);
    const { animationState, animationFrame } = engine.getPlayerDisplayPose(player);
    if (!player.grounded) {
      if (player.animationState === 'basic' && animationState === 'fall') aerialRecovery = true;
      continue;
    }
    if (!touchdown) {
      assert(aerialRecovery, 'descent resumes after the first release');
      assert.strictEqual(animationState, 'basic', 'touchdown does not skip the second release');
      touchdown = true;
    }
    if (animationState === 'idle') {
      assert.deepStrictEqual([...landing], [5, 6, 7]);
      assert.strictEqual(step - firstPlant, fps / 10, '100 ms of visible landing');
      return;
    }
    if (animationState !== 'fall') continue;
    if (!firstPlant) firstPlant = step;
    landing.add(animationFrame.frameIndex);
    if (interrupt) {
      if (interrupt === 'hit') engine.setActorAnimation(player, 'hit', 0.2, { force: true, lock: true });
      else engine.setInput(interrupt, true);
      tick(engine, fps);
      assert.strictEqual(engine.getPlayerDisplayPose(player).animationState, interrupt === 'right' ? 'run' : interrupt);
      return;
    }
  }
  assert.fail('expected landing after the second attack');
}

function checkSkillRecovery(party) {
  const engine = combatSetup(party ? 'fighter' : 'archer');
  const player = engine.state.player;
  Object.assign(player, { advancedClassId: party ? 'guardian' : '', level: 80, mp: 10000 });
  for (const skill of data.SKILLS.filter(skill => [player.classId, player.advancedClassId].includes(skill.owner))) {
    engine.state.skills[skill.id] = skill.maxRank;
  }
  assert(party ? engine.usePartySkill() : engine.useSkill('archer_quick_shot'));
  const state = party ? 'party' : 'skill';
  assert.strictEqual(engine.getPlayerDisplayPose(player).animationState, state);
  engine.setInput('right', true);
  const sequence = [state];
  const start = clock;
  for (let step = 1; step <= 50; step += 1) {
    clock = start + step * 1000 / 60;
    if (step === 24) engine.setInput('right', false);
    engine.update(1 / 60);
    const { animationState } = engine.getPlayerDisplayPose(player);
    if (sequence.at(-1) !== animationState) {
      if (animationState === 'run') assert.strictEqual(player.animationState, state);
      sequence.push(animationState);
    }
  }
  assert.deepStrictEqual(sequence, [state, 'run', 'idle'], 'stopping does not show the old action again');
  assert(!engine.actionSkillIds.has(player));
}

function checkActorRendering() {
  const engine = combatSetup('fighter');
  const player = engine.state.player;
  Object.assign(player, { advancedClassId: 'guardian', level: 80, mp: 10000 });
  for (const skill of data.SKILLS.filter(skill => ['fighter', 'guardian'].includes(skill.owner))) {
    engine.state.skills[skill.id] = skill.maxRank;
  }
  assert(engine.useSkill('guardian_shield_bash'));
  assert.strictEqual(engine.actionSkillIds.get(player), 'guardian_shield_bash');

  const target = engine.createEnemy(data.ENEMIES.find(entry => entry.id === 'slimelet'), { x: 420, platformIndex: 0 });
  engine.enemies = [target];
  const member = engine.createGeneratedPartyMember('fireMage', 0);
  engine.state.party.members = [member];
  engine.normalizePartyMemberRuntime(member, 0);
  Object.assign(member, {
    x: target.x - 165, y: target.y + target.h - member.h, hp: member.maxHp,
    grounded: true, facing: 1, nextSkillAt: 0, nextAttackAt: 0, nextBuffAt: Infinity
  });
  engine.updatePlayerAnimationState(1 / 60, { x: member.x - 4, y: member.y }, 520, member);
  assert.strictEqual(member.animationState, 'run');
  assert(engine.usePartyMemberSkill(member, target, clock / 1000, 165));
  assert.strictEqual(engine.actionSkillIds.get(member), engine.pendingPartySkills.get(member).skill.id);
  clock += 1000 / 60;
  engine.updatePrototypeParty(1 / 60);
  assert(!engine.locomotionPoses.has(member), 'a stationary companion cast resets the stride');

  const select = engine.getClassActionFrame.bind(engine);
  const ctx = { save() {}, restore() {}, fillRect() {}, fillText() {}, strokeText() {} };
  engine.getAsset = () => ({});
  for (const actor of [player, member]) {
    let frame;
    const layers = [];
    const before = JSON.stringify(actor);
    engine.getClassActionFrame = (classId, state, source, sourceActor) => {
      assert.strictEqual(sourceActor, actor);
      assert.strictEqual(classId, actor.advancedClassId || actor.classId);
      return select(classId, state, source, sourceActor);
    };
    engine.drawAnimationFrame = (context, image, source) => { frame = source; return true; };
    engine.drawEquipmentRenderLayer = (context, layer) => layers.push(layer);
    if (actor === player) engine.drawPlayer(ctx);
    else engine.drawPartyMember(ctx, member);
    const snapshot = actor === player ? engine.getPlayerRenderSnapshot() : engine.getPartyRenderSnapshots()[0];
    assert.deepStrictEqual(frame, snapshot.animationFrame);
    assert.deepStrictEqual(layers, snapshot.equipmentLayers);
    assert.strictEqual(JSON.stringify(actor), before, 'neither renderer advances or saves the display pose');
  }
  engine.setActorAnimation(player, 'hit', 0.2, { force: true, lock: true });
  engine.damagePartyMember(member, 1, 'interrupt');
  assert(!engine.actionSkillIds.has(player) && !engine.actionSkillIds.has(member));
}

function checkJumpGrab(fps) {
  const engine = setup('fighter');
  engine.changeMap('greenrootMeadow', { silent: true });
  const ladder = engine.runtime.climbables[0];
  const from = engine.runtime.platforms[ladder.bottomPlatformIndex];
  const player = engine.state.player;
  Object.assign(player, {
    grounded: true, groundedPlatformId: from.id, groundedPlatformIndex: from.index,
    x: ladder.x + ladder.w / 2 - player.w / 2, y: from.y - player.h
  });
  engine.setInput('jump', true);
  tick(engine, fps);
  engine.setInput('jump', false);
  while (player.y + player.h > from.y - 30 && player.vy < 0) tick(engine, fps);
  const before = player.y;
  engine.setInput('up', true);
  tick(engine, fps);
  assert(player.climbing && player.groundedPlatformId === '' && player.groundedPlatformIndex === -1);
  assert(Math.abs(before - player.y - 230 / fps) < 1e-6, 'jump-grab keeps height despite a stale takeoff platform');
  for (let i = 0; player.climbing && i < fps; i++) {
    const y = player.y;
    tick(engine, fps);
    assert(y - player.y <= 230 / fps + 1e-6, 'no last-rung snap');
  }
  assert(player.grounded && player.groundedPlatformId === ladder.topPlatformId);
}

function checkSprintAndInterruptions() {
  assert.deepStrictEqual(normalizeKeybinds({}).sprint, ['KeyX']);
  assert.deepStrictEqual(normalizeKeybinds({ sprint: ['KeyB'] }).sprint, ['KeyB']);
  for (const id of ['skill:archer_quick_shot', 'item:potion', 'jump']) {
    const legacy = normalizeKeybinds({ [id]: ['KeyX'] });
    assert.deepStrictEqual(legacy[id], ['KeyX']);
    assert.deepStrictEqual(legacy.sprint, [], 'saved X bindings keep ownership');
  }
  const engine = setup('fighter');
  for (const map of ['starfallCrossing', 'greenrootMeadow']) {
    engine.changeMap(map, { silent: true });
    const player = engine.state.player;
    const floor = engine.runtime.platforms[0];
    Object.assign(player, { x: 25, y: floor.y - player.h, grounded: true,
      groundedPlatformId: floor.id, groundedPlatformIndex: floor.index });
    const speed = engine.getStats().speed;
    engine.setInput('right', true);
    for (let frame = 0; frame < 45; frame++) tick(engine, 60);
    assert.strictEqual(player.vx, speed);
    engine.setInput('sprint', true);
    for (let frame = 0; frame < 30; frame++) tick(engine, 60);
    assert.strictEqual(player.vx, speed * 1.7);
    engine.setInput('right', false);
    assert(engine.input.sprint && !engine.playerFeel.runSeconds, 'neutral resets speed without releasing Sprint');
    for (let frame = 0; frame < 30; frame++) tick(engine, 60);
    assert.strictEqual(player.vx, 0);
    engine.setInput('right', true);
    for (let frame = 0; frame < 30; frame++) tick(engine, 60);
    assert.strictEqual(player.vx, speed * 1.7, 'resume with the same hold');
    engine.setInput('right', false);
    engine.setInput('sprint', false);
  }
  engine.setInput('sprint', true);
  assert(engine.basicAttack());
  assert(engine.input.sprint && !engine.playerFeel.runSeconds);
  engine.setInput('right', true);
  engine.setInput('right', false);
  engine.setInput('jump', true);
  engine.setInput('jump', false);
  assert(engine.playerFeel.queuedDirection && engine.playerFeel.jumpBufferUntil);
  engine.state.player.invulnerableUntil = 0;
  engine.damagePlayer(100, 'hit');
  assert(!engine.playerFeel.queuedDirection && !engine.playerFeel.jumpBufferUntil);
  engine.setInput('sprint', true);
  engine.changeMap('starfallCrossing', { silent: true });
  assert(!engine.input.sprint);
}

function checkSprintRecovery(fps, release) {
  const engine = setup('fighter');
  const player = engine.state.player;
  const speed = engine.getStats().speed;
  engine.setInput('right', true);
  engine.setInput('sprint', true);
  for (let i = 0; i < fps / 2; i++) tick(engine, fps);
  assert.strictEqual(player.vx, speed * 1.7);
  assert(engine.basicAttack());
  assert.strictEqual(engine.playerFeel.runSeconds, 0);
  if (release) engine.setInput('sprint', false);
  for (let i = 0; i < fps; i++) {
    tick(engine, fps);
    engine.advancePendingBasicAttack();
    if (engine.isMovementLocked() || release) assert.strictEqual(engine.playerFeel.runSeconds, 0);
  }
  assert.strictEqual(player.vx, speed * (release ? 1 : 1.7));
  engine.clearMovementQueue();
  assert(!engine.input.sprint && !engine.playerFeel.runSeconds);
}

function setupJob(job) {
  const engine = combatSetup(job.baseClass || job.id);
  if (job.baseClass) {
    engine.state.player.level = job.levelRequirement;
    engine.getProgressState().completedTrials[job.id] = true;
    assert(engine.chooseAdvancedClass(job.id), job.id);
  }
  return engine;
}

function checkClassReversals() {
  for (const job of Object.values({ ...data.BASE_CLASSES, ...data.ADVANCED_CLASSES })) {
    const primary = data.SKILLS.find(s => s.owner === job.id && (s.primaryTraining || s.type === 'Basic attack'));
    assert(primary, job.id);
    for (const skill of [null, primary]) {
      const engine = setupJob(job);
      const player = engine.state.player;
      const context = job.id + '/' + (skill?.id || 'basic');
      const target = engine.createEnemy(data.ENEMIES.find(e => e.id === 'slimelet'), { x: 300, platformIndex: 0 });
      Object.assign(target, { x: player.x + 65, y: player.y + player.h - target.h, hp: 100000, maxHp: 100000 });
      engine.enemies = [target];
      const x = player.x;
      if (skill) engine.state.skills[skill.id] = 1;
      assert(skill ? engine.useSkill(skill.id) : engine.basicAttack(), context);
      engine.setInput('left', true);
      engine.setInput('left', false);
      for (let i = 0; i < 60; i++) {
        clock += 1000 / 60;
        engine.update(1 / 60);
        if (engine.isPlayerStrikePose(player)) assert.strictEqual(player.facing, 1, context + ' turned before release');
      }
      assert(target.hp < target.maxHp, context + ' missed the committed target');
      assert(player.x < x && player.x > x - 20 && player.vx === 0, context + ' takes exactly one short step');
      assert.strictEqual(player.facing, -1, context + ' must turn even when the tap ends before recovery');
      assert(engine.basicAttack());
      assert.strictEqual(engine.pendingPlayerAttack.facing, -1, context + ' next strike faces the new side');
    }
  }
}

function checkMageJumpQueue(job, skillId, fps) {
  const context = [job.id, skillId || 'basic', fps].join('/');
  const engine = setupJob(job);
  const player = engine.state.player;
  const target = engine.createEnemy(data.ENEMIES.find(e => e.id === 'slimelet'), { x: 300, platformIndex: 0 });
  Object.assign(target, { x: player.x + 85, y: player.y + player.h - target.h, hp: 100000, maxHp: 100000 });
  engine.enemies = [target];
  const hold = down => skillId ? engine.setHeldSkill(skillId, down) : engine.setInput('attack', down);
  const startCast = () => skillId ? engine.useSkill(skillId) : engine.basicAttack();
  const step = () => {
    clock += 1000 / fps;
    engine.update(1 / fps);
  };
  const jump = () => {
    engine.setInput('jump', true);
    engine.setInput('jump', false);
  };
  if (skillId) engine.state.skills[skillId] = 1;
  hold(true);
  assert(startCast(), context);
  const started = player.animationStartedAt;
  step();
  jump();
  for (let frame = 0; frame < fps && player.grounded; frame++) {
    const casting = player.actionLockUntil > (clock + 1000 / fps) / 1000;
    step();
    if (!casting) continue;
    assert(player.grounded, context + ' cannot jump out of a cast');
    assert.strictEqual(engine.getPlayerDisplayPose(player).animationState, skillId ? 'skill' : 'basic', context);
  }
  assert(!player.grounded && player.vy < 0, context + ' jump takes priority over automatic recast');
  assert(target.hp < target.maxHp, context + ' committed hit resolves');
  for (let frame = 0; frame < fps && !player.grounded; frame++) step();
  assert(player.grounded && player.animationStartedAt > started, context);
  assert(skillId ? engine.pendingSkillActions.length : engine.pendingPlayerAttack, context + ' resumes on landing');
  hold(false);
  for (let frame = 0; frame < fps; frame++) step();

  // Start the next jump and press Attack within the same simulation tick.
  // Releasing in the air must revoke the hold before the next touchdown.
  jump();
  hold(true);
  assert(!startCast(), context + ' takeoff owns the first frame');
  step();
  assert(!player.grounded, context);
  hold(false);
  for (let frame = 0; frame < fps; frame++) {
    step();
    assert(!engine.pendingPlayerAttack && !engine.pendingSkillActions?.length, context + ' release revokes the hold');
  }
  assert(player.grounded && player.animationState === 'idle', context);
}

function checkEnemyPoseIsolation() {
  const first = setup('fighter');
  const second = setup('fighter');
  const definition = data.ENEMIES.find(e => e.id === 'orebackBeetle');
  const spawn = engine => engine.createEnemy(definition, { x: 320, platformIndex: 0 });
  const a = spawn(first);
  const b = spawn(first);
  const replay = spawn(second);
  assert.strictEqual(new Set([a.uid, b.uid, replay.uid]).size, 3, 'enemy identities stay unique across games');
  assert.notStrictEqual(a.animationPhaseOffset, b.animationPhaseOffset, 'nearby enemies have distinct poses');
  assert.strictEqual(a.animationPhaseOffset, replay.animationPhaseOffset, 'a fresh game repeats its own spawn phases');
}

function checkMobilityDirection() {
  for (const skill of data.SKILLS.filter(s => s.movementEffect)) {
    const job = data.ADVANCED_CLASSES[skill.owner] || data.BASE_CLASSES[skill.owner];
    for (const heading of [-1, 1]) {
      const engine = setupJob(job);
      const player = engine.state.player;
      player.level = 80;
      for (const s of data.SKILLS.filter(s => s.owner === job.id || s.owner === job.baseClass)) {
        engine.state.skills[s.id] = s.maxRank;
      }
      engine.recalculateVitals();
      engine.placePlayerOnRuntimePlatform(0, 500);
      player.facing = -heading;
      const key = heading > 0 ? 'right' : 'left';
      const x = player.x;
      engine.setInput(key, true);
      assert(engine.useSkill(skill.id), skill.id);
      engine.setInput(key, false);
      const forward = ['dash', 'leap'].includes(skill.movementEffect.mode);
      assert.strictEqual(player.facing, forward ? heading : -heading, skill.id + ' heading');
      const reverse = heading > 0 ? 'left' : 'right';
      engine.setInput(reverse, true);
      for (let i = 0; player.mobility && i < 60; i++) {
        assert.strictEqual(player.mobility.direction, heading, skill.id + ' must not turn during the dash');
        tick(engine, 60);
      }
      assert(!player.mobility && (player.x - x) * heading > 0, skill.id + ' moves in the intended direction');
    }
  }
}

function checkBufferedDrop(fps) {
  const engine = setup('fighter');
  const player = engine.state.player;
  const ladder = engine.runtime.climbables.find(l => engine.runtime.platforms[l.topPlatformIndex].dropThrough);
  engine.placePlayerOnRuntimePlatform(ladder.topPlatformIndex, ladder.x + ladder.w / 2 - player.w / 2);
  const y = player.y;
  assert(engine.basicAttack());
  engine.setInput('down', true);
  engine.setInput('jump', true);
  engine.setInput('jump', false);
  engine.setInput('down', false);
  for (let i = 0; engine.isMovementLocked() && i < fps; i++) {
    assert.strictEqual(player.y, y);
    tick(engine, fps);
  }
  assert(player.vy > 0 && player.y > y && !player.climbing, 'released Down + Jump must drop, not jump up');
  assert.strictEqual(player.dropThroughPlatformId, ladder.topPlatformId);
  assert(!engine.input.down && !engine.input.jump && !engine.playerFeel.bufferedDrop);
}

function checkRampChains(fps) {
  const engine = setup('mage');
  const player = engine.state.player;
  for (const mapId of ['titanFoundry', 'astralStacks', 'eclipseThrone']) {
    engine.changeMap(mapId, { silent: true });
    const { rampConnections } = engine.runtime;
    const upper = rampConnections.find(b => rampConnections.some(a =>
      a.upperPlatformIndex === b.lowerPlatformIndex && Math.abs(a.upperX - b.lowerX) < 10));
    const lower = rampConnections.find(a => a.upperPlatformIndex === upper.lowerPlatformIndex);
    for (const uphill of [true, false]) {
      const direction = uphill ? 'right' : 'left';
      const startX = uphill ? lower.lowerX - 22 : upper.upperX + 26;
      const endIndex = uphill ? upper.upperPlatformIndex : lower.lowerPlatformIndex;
      engine.placePlayerOnRuntimePlatform(uphill ? lower.lowerPlatformIndex : upper.upperPlatformIndex, startX - player.w / 2);
      engine.setInput(direction, true);
      engine.setInput('sprint', true);
      const visited = new Set();
      for (let i = 0; i < fps * 3 && player.groundedPlatformIndex !== endIndex; i++) {
        tick(engine, fps);
        assert(player.grounded, mapId + ' lost footing at a ramp join');
        visited.add(player.groundedPlatformIndex);
      }
      assert(visited.has(lower.rampPlatformIndex) && visited.has(upper.rampPlatformIndex), mapId + ' skipped a ramp');
      assert.strictEqual(player.groundedPlatformIndex, endIndex, mapId + ' failed to reach the landing');
      engine.setInput(direction, false);
      engine.setInput('sprint', false);
    }
  }
}

function checkCrossings() {
  const engine = setup('fighter');
  const player = engine.state.player;
  let crossings = 0;
  for (const map of data.MAPS) {
    engine.changeMap(map.id, { silent: true });
    const { platforms, climbables } = engine.runtime;
    for (const ladder of climbables) {
      const center = ladder.x + ladder.w / 2;
      const midY = ladder.y + ladder.h / 2 - player.h;
      for (const input of ['up', 'down']) {
        Object.assign(player, {
          grounded: false, groundedPlatformId: ladder.bottomPlatformId, groundedPlatformIndex: ladder.bottomPlatformIndex,
          x: center - player.w / 2, y: midY, climbing: false, climbableId: '', climbLockUntil: 0
        });
        engine.setInput(input, true);
        tick(engine, 60);
        engine.setInput(input, false);
        assert.strictEqual(player.climbableId, ladder.id);
        assert(Math.abs(player.y - midY - (input === 'up' ? -1 : 1) * 230 / 60) < 1e-6);
      }
      for (const platform of platforms) {
        if (center < platform.x || center > platform.x + platform.w) continue;
        const y = platform.shape === 'slope'
          ? platform.y + (platform.y2 - platform.y) * (center - platform.x) / platform.w : platform.y;
        if (y <= ladder.y || y >= ladder.y + ladder.h) continue;
        crossings++;
        const side = center + 1 < platform.x + platform.w ? 'right' : 'left';
        Object.assign(player, { y: y - player.h, grounded: false, climbing: true, climbableId: ladder.id });
        engine.setInput(side, true);
        tick(engine, 60);
        engine.setInput(side, false);
        assert(player.grounded && !player.climbing && player.groundedPlatformId === platform.id, ladder.id);
        assert(Math.abs(player.y + player.h - y) < 1e-6, 'step off at the supported height');
        clock += 200;
        engine.setInput('up', true);
        tick(engine, 60);
        engine.setInput('up', false);
        assert(player.climbing || player.groundedPlatformId === ladder.topPlatformId, 'remount from crossing');
      }
    }
  }
  assert(crossings > 0);
}

function checkMovementQueue(fps, skill, mode) {
  const engine = setup('fighter');
  const player = engine.state.player;
  engine.state.skills.fighter_heavy_strike = 1;
  const x = player.x;
  const attack = skill ? engine.useSkill('fighter_heavy_strike') : engine.basicAttack();
  assert(attack);
  tick(engine, fps);
  engine.setInput('left', true);
  if (mode !== 'hold') engine.setInput('left', false);
  engine.setInput('right', true);
  engine.setInput('right', false);
  if (mode === 'jump') {
    engine.setInput('jump', true);
    engine.setInput('jump', false);
  }
  if (mode === 'cancel') engine.clearMovementQueue();
  for (let step = 0; step < fps * 0.6; step++) {
    tick(engine, fps);
    engine.advancePendingBasicAttack();
    if (engine.isMovementLocked()) assert.strictEqual(player.x, x);
  }
  if (mode === 'jump') assert(!player.grounded);
  if (mode === 'cancel') assert.strictEqual(player.x, x);
  if (mode === 'hold') assert(player.x < x, 'held direction beats an opposite tap');
  if (mode === 'step') {
    assert(player.x > x && player.vx === 0 && !engine.input.right, 'last tap wins and stops');
    return player.x - x;
  }
}

function checkLadders(fps) {
  const engine = setup('fighter');
  engine.changeMap('rustcoilRuins', { silent: true });
  const link = engine.runtime.platformGraph.flat().find(entry => entry.type === 'ladder-up');
  const ladder = engine.runtime.climbables.find(entry => entry.id === link.climbableId);
  const from = engine.runtime.platforms[link.from];
  const to = engine.runtime.platforms[link.to];
  const player = engine.state.player;
  Object.assign(player, {
    grounded: true, groundedPlatformId: from.id, groundedPlatformIndex: from.index,
    x: ladder.x + ladder.w / 2 - player.w / 2, y: from.y - player.h
  });
  engine.setInput('up', true);
  const ascent = [];
  for (let step = 0; step < Math.round(fps * 0.3); step += 1) ascent.push(tick(engine, fps));
  engine.setInput('up', false);
  assert(player.climbing && ascent.at(-1) > 0);
  for (let step = 0; step < fps; step += 1) assert.strictEqual(tick(engine, fps), ascent.at(-1), 'keep the current grip');
  engine.setInput('down', true);
  for (let step = ascent.length - 2; step >= -1 && player.climbing; step -= 1) {
    const frame = tick(engine, fps);
    if (player.climbing) assert.strictEqual(frame, ascent[step], 'reverse the same grip sequence on descent');
    if (step >= 0) assert(player.climbing, 'do not snap to the endpoint before reaching the final rung');
  }
  assert(player.grounded && !player.climbing && !player.climbMoving);

  const member = engine.createGeneratedPartyMember('fireMage', 0);
  engine.state.party.members = [member];
  engine.normalizePartyMemberRuntime(member, 0);
  Object.assign(member, { x: ladder.x + ladder.w / 2 - member.w / 2, y: from.y - member.h });
  assert(engine.beginCompanionClimb(member, link));
  const frames = new Set();
  for (let step = 0; member.climbing && step < fps * 3; step += 1) {
    clock += 1000 / fps;
    engine.movePartyMemberToward(member, { x: member.x, y: to.y - member.h }, 220, 1 / fps);
    if (!member.climbing) break;
    assert(member.climbMoving);
    assert.strictEqual(member.animationState, 'climb');
    const frame = engine.getAnimationFrame(engine.getClassPlayerAnimation(member.classId), 'climb', member).frameIndex;
    if (!frames.has(frame)) assert.strictEqual(engine.getPartyRenderSnapshots()[0].animationFrame.frameIndex, frame);
    frames.add(frame);
  }
  assert.deepStrictEqual([...frames], allFrames);
  assert(member.grounded && !member.climbing && !member.climbMoving);
  assert.strictEqual(member.groundedPlatformIndex, to.index);
  assert(engine.beginCompanionJump(member, to, 220, member.x + member.w / 2));
  const airStates = new Set();
  for (let step = 0; !member.grounded && step < fps * 2; step += 1) {
    clock += 1000 / fps;
    engine.movePartyMemberToward(member, { x: member.x, y: to.y - member.h }, 220, 1 / fps);
    if (!member.grounded) airStates.add(member.animationState);
  }
  assert.deepStrictEqual([...airStates], ['jump', 'fall']);
  assert(member.grounded);
}

try {
  Date.now = () => clock;
  checkSprintAndInterruptions();
  for (const fps of [30, 60, 120, 240]) {
    checkSprintRecovery(fps, false);
    checkSprintRecovery(fps, true);
  }
  checkCrossings();
  checkClassReversals();
  for (const job of Object.values({ ...data.BASE_CLASSES, ...data.ADVANCED_CLASSES })) {
    if ((job.baseClass || job.id) !== 'mage') continue;
    const primary = data.SKILLS.find(skill => skill.owner === job.id && (skill.primaryTraining || skill.type === 'Basic attack'));
    for (const fps of [30, 60, 120]) {
      checkMageJumpQueue(job, null, fps);
      checkMageJumpQueue(job, primary.id, fps);
    }
  }
  checkEnemyPoseIsolation();
  checkMobilityDirection();
  let referenceStep;
  for (const fps of [30, 60, 120, 240]) {
    checkBufferedDrop(fps);
    checkRampChains(fps);
    checkJumpGrab(fps);
    for (const skill of [false, true]) {
      for (const mode of ['hold', 'cancel', 'jump']) checkMovementQueue(fps, skill, mode);
      const step = checkMovementQueue(fps, skill, 'step');
      if (!referenceStep) referenceStep = step;
      assert(Math.abs(step - referenceStep) < 1e-6, '80ms tap distance stays independent of frame rate');
    }
    for (const classId of ['fighter', 'mage', 'archer']) {
      checkJump(classId, fps);
      checkMovingAttack(classId, fps);
    }
    checkAttackLanding(fps);
    for (const input of ['jump', 'right', 'hit']) checkJump('fighter', fps, input);
    checkStride(fps);
    checkLadders(fps);
  }
  for (const input of ['jump', 'right', 'hit']) checkAttackLanding(60, input);
  checkSkillRecovery(true);
  checkSkillRecovery(false);
  checkActorRendering();
  console.log('Starfall all-class attack reversals passed. Jump arcs, buffered drops, recovery, stride, ramps and ladders passed at 30/60/120/240 Hz.');
} finally {
  Date.now = originalNow;
}
