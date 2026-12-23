'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const geometry = require('../../js/games/project-starfall/engine/combat-geometry.js');
const masks = require('../../js/games/project-starfall/engine/enemy-hurtboxes.js');
const visuals = require('../../js/games/project-starfall/engine/visuals.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const pixi = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');

function fixture(classId = 'fighter') {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass(classId));
  Object.assign(engine.state.player, {
    x: 300, y: 400, grounded: true, attackTimer: 0, combatLockUntil: 0, invulnerableUntil: 0
  });
  engine.enemies = [];
  engine.projectiles = [];
  engine.effects = [];
  engine.playAudioCue = () => {};
  return engine;
}

function enemy(engine, id, x) {
  const actor = engine.createEnemy(data.ENEMIES.find(entry => entry.id === id), engine.runtime.spawnPoints[0]);
  Object.assign(actor, { x, y: 474 - actor.h, hp: 10000, maxHp: 10000, vx: 0, vy: 0, facing: -1 });
  engine.enemies.push(actor);
  return actor;
}

for (const hit of [false, true]) {
  const engine = fixture();
  const player = engine.state.player;
  const target = enemy(engine, 'slimelet', hit ? 358 : 600);
  assert.equal(engine.attackHitboxOverlay, null);
  engine.combatGeometryDebug = true;
  const overlay = engine.attackHitboxOverlay;
  let now = 100;
  overlay.now = () => now;
  player.facing = 1;
  assert(engine.basicAttack());
  assert.equal(overlay.traces.length, 0, 'Windup is not a resolved attack');
  const reach = geometry.meleeReach(player, 1, engine.pendingPlayerAttack.stats.range);
  engine.advancePendingBasicAttack(engine.pendingPlayerAttack.releaseAt);
  assert.equal(target.hp < target.maxHp, hit);
  const hp = target.hp;
  player.x += 200;
  target.x = 358;
  engine.updateEffects(0.5);
  assert(!engine.effects.some(effect => effect.type === 'slash'));
  const boxes = [];
  const labels = [];
  const ctx = new Proxy({
    rect: (...args) => boxes.push(args),
    fillText: text => labels.push(text)
  }, { get: (o, key) => o[key] ?? (() => {}) });
  now += 999;
  engine.drawCombatGeometry(ctx, [], []);
  assert.deepEqual(boxes, [[reach.x, reach.y, reach.w, reach.h]], 'The recorded reach stays at release after movement');
  assert.deepEqual(labels, [hit ? 'HIT' : 'MISS']);
  now += 1;
  engine.drawCombatGeometry(ctx, [], []);
  assert.equal(boxes.length, 1, 'The outline expires exactly one second after release');
  assert.equal(overlay.traces.length, 0);
  assert.equal(target.hp, hp, 'A lingering outline cannot deal damage');
  engine.areaHit(300, 400, 125, 1);
  assert.equal(overlay.traces[0].r, 125);
  engine.changeMap('greenrootMeadow');
  assert.equal(overlay.traces.length, 0, 'Attacks cannot follow the player to another map');
  overlay.record(reach);
  engine.combatGeometryDebug = false;
  engine.combatGeometryDebug = true;
  assert.equal(engine.attackHitboxOverlay.traces.length, 0, 'Disabling the overlay clears the previous attack');
}

const meleeSkills = {
  fighter_heavy_strike: 54, fighter_power_break: 72, guardian_shield_bash: 78,
  berserker_crimson_recovery: 110, berserker_last_stand: 110, duelist_quick_cut: 90
};

for (const [id, extraReach] of Object.entries(meleeSkills)) {
  const skill = data.SKILLS.find(entry => entry.id === id);
  for (const facing of [-1, 1]) {
    const engine = fixture();
    engine.combatGeometryDebug = true;
    const p = engine.state.player;
    Object.assign(p, { facing, advancedClassId: skill.owner === 'fighter' ? '' : skill.owner, level: 80 });
    const stats = engine.getStats();
    const center = p.x + p.w / 2;
    const edge = center + facing * (stats.range + extraReach);
    const target = enemy(engine, 'slimelet', edge);
    const mask = engine.getEnemyHurtbox(target).bounds;
    target.x += edge - (facing > 0 ? mask.x : mask.x + mask.w) + facing * 2;
    const behind = enemy(engine, 'slimelet', p.x - facing * 105);
    behind.marked = 5;
    const high = enemy(engine, 'slimelet', p.x + facing * 62);
    high.y -= 98;
    const cast = () => engine.resolvePreparedSkill(skill, 1, stats);
    cast();
    assert(engine.enemies.every(actor => actor.hp === actor.maxHp), id + ' missed, including the other platform and rear');
    const sweep = engine.effects.find(effect => effect.type === 'slash');
    assert.equal(sweep.footprint.x + (facing > 0 ? sweep.footprint.w : 0), edge);
    assert.equal(engine.attackHitboxOverlay.traces.at(-1).hit, false);
    target.x -= facing * 15;
    assert(engine.enemyIntersectsRect(target, sweep.footprint));
    cast();
    assert(target.hp < target.maxHp && behind.hp === behind.maxHp && high.hp === high.maxHp, id + ' must strike inside its visible sweep');
    const trace = engine.attackHitboxOverlay.traces.at(-1);
    assert(trace.hit);
    const contact = engine.effects.find(effect => effect.type === 'impact');
    assert(contact && contact.x >= trace.x && contact.x <= trace.x + trace.w &&
      contact.y >= trace.y && contact.y <= trace.y + trace.h, id + ' contact stays inside the sweep');
  }
}

for (const facing of [-1, 1]) {
  const engine = fixture('mage');
  const p = engine.state.player;
  p.facing = facing;
  engine.state.equipment.weapon = { id: 'apprentice_staff', slot: 'weapon' };
  const tip = engine.getRangedReleasePoint();
  assert(Math.abs((tip.x - p.x - p.w / 2) * facing - 61.3) < 0.1);
  const target = enemy(engine, 'slimelet', 300);
  target.x = p.x + (p.w - target.w) / 2;
  engine.combatGeometryDebug = true;
  assert(engine.basicAttack());
  engine.advancePendingBasicAttack(engine.pendingPlayerAttack.releaseAt);
  const shot = engine.projectiles[0];
  assert((tip.x - (shot.x + shot.w / 2)) * facing > 0, 'The staff is obstructed by a point-blank target');
  engine.updateProjectiles(1 / 60);
  assert(target.hp < target.maxHp);
  const hit = engine.attackHitboxOverlay.traces.at(-1);
  const impact = engine.effects.find(effect => effect.type === 'impact');
  assert(hit.hit && Math.abs(impact.x - hit.x - hit.w / 2) <= hit.w / 2 + 1e-6);
  assert(Math.abs(impact.y - hit.y - hit.h / 2) <= hit.h / 2 + 1e-6);
}

for (const facing of [-1, 1]) {
  const engine = fixture('mage');
  const p = engine.state.player;
  Object.assign(p, { facing, advancedClassId: 'stormMage', level: 80 });
  const target = enemy(engine, 'slimelet', p.x + facing * 180);
  const skill = data.SKILLS.find(entry => entry.id === 'storm_mage_chain_bolt');
  const stats = engine.getStats();
  const plan = engine.getChainSkillPlan(skill, 1, stats);
  p.y += 12;
  engine.executeChainSkill(skill, 1, stats, plan);
  engine.updateChainPulses(0.1);
  const arc = engine.effects.find(effect => effect.type === 'chainLine');
  assert.deepEqual({ x: arc.x, y: arc.y }, engine.getRangedReleasePoint());
  engine.updateChainPulses(0.12);
  assert(visuals.createChainLineEffectDrawState(arc).head < 1);
  assert.equal(target.hp, target.maxHp);
  target.x += 35;
  const point = engine.enemyCenter(target);
  engine.updateChainPulses(0.061);
  const head = visuals.createChainLineEffectDrawState(arc).points.at(-1);
  assert(Math.hypot(head.x - point.x, head.y - point.y) < 1e-6, 'Chain Bolt reaches the moving target at damage time');
  assert(target.hp < target.maxHp);
}

for (const classId of ['archer', 'mage']) {
  for (const facing of [-1, 1]) {
    const engine = fixture(classId);
    const player = engine.state.player;
    player.facing = facing;
    assert(engine.basicAttack());
    engine.advancePendingBasicAttack(engine.pendingPlayerAttack.releaseAt);
    const hp = player.hp;
    const release = engine.effects.find(effect => effect.type === (classId === 'archer' ? 'arrowRelease' : 'cast'));
    const origin = (release.x - player.x - player.w / 2) * facing;
    assert(Math.abs(origin - (classId === 'archer' ? 25.4 : 51.3)) < 0.2, 'Use the drawn grip or crystal, mirrored around the actor');
    const initial = engine.projectiles[0];
    assert.equal(initial.x + initial.w / 2, release.x);
    assert.equal(initial.y + initial.h / 2, release.y);
    assert(Math.abs(origin + initial.ttl * Math.abs(initial.vx) - initial.w / 2 - 1.2 * Math.abs(initial.vx)) < 1e-6,
      'The new visual origin cannot extend the original range');
    engine.updateProjectiles(1 / 60);
    assert.equal(player.hp, hp, 'An empty map cannot redirect a player shot into its owner');
    assert.equal(engine.projectiles.length, 1);
    const shot = engine.projectiles[0];
    const distance = (shot.x + shot.w / 2 - player.x - player.w / 2) * facing;
    assert(Math.abs(distance - origin - Math.abs(shot.vx / 60)) < 1e-6);
    engine.projectiles = [{ ...shot, owner: 'party', x: player.x + 10, vx: 0 }];
    engine.damageCombatCharacter = () => assert.fail('Friendly projectiles cannot hit the party');
    engine.updateProjectiles(1 / 60);
  }
}

{
  const engine = fixture();
  const player = engine.state.player;
  const body = engine.playerHitbox();
  assert.deepEqual(body, { x: 304, y: 414, w: 32, h: 60 });
  const companion = { x: 140, y: 404, w: 38, h: 70, hp: 10 };
  assert.deepEqual(geometry.characterBody(companion), { x: 143, y: 414, w: 32, h: 60 });
  const right = geometry.meleeReach(player, 1, 90);
  const left = geometry.meleeReach(player, -1, 90);
  assert.equal(player.x - left.x, right.x + right.w - (player.x + player.w));
  const hits = [];
  engine.getCombatCharacters = () => [
    { kind: 'player', actor: player }, { kind: 'party', actor: companion }
  ];
  engine.damageCombatCharacter = character => hits.push(character.kind);
  const shot = { owner: 'enemy', x: 20, y: 418, w: 4, h: 4, vx: 1600, vy: 0, ttl: 1 };
  engine.combatGeometryDebug = true;
  engine.projectiles = [{ ...shot, ttl: 0 }, { ...shot, ttl: 0.025 }, { ...shot, y: 410 }, shot];
  engine.updateProjectiles(0.3);
  assert.deepEqual(hits, ['party'], 'The nearest body intercepts a fast shot, expiry and a grazing edge miss');
  assert.equal(shot.x + shot.w, 143);
  const impact = engine.attackHitboxOverlay.traces.at(-1);
  assert(impact.hostile && impact.hit);
  assert.equal(impact.x, shot.x);
}

for (const facing of [-1, 1]) {
  const engine = fixture('archer');
  engine.combatGeometryDebug = true;
  const second = enemy(engine, 'slimelet', facing > 0 ? 650 : 350);
  const first = enemy(engine, 'slimelet', 500);
  first.facing = second.facing = facing;
  const point = engine.enemyCenter(first);
  const hits = [];
  engine.damageEnemy = target => hits.push(target.uid);
  const shot = {
    owner: 'player', type: 'arrow', homing: false, x: point.x - facing * 100, y: point.y - 1,
    w: 2, h: 2, vx: facing * 1000, vy: 0, damage: 20, ttl: 2, pierce: 1
  };
  engine.projectiles = [shot];
  engine.updateProjectiles(0.1);
  const firstImpact = engine.attackHitboxOverlay.traces[0].x;
  engine.updateProjectiles(0.001);
  assert.deepEqual(hits, [first.uid], 'Piercing shots cannot hit an overlapping actor again');
  engine.updateProjectiles(0.4);
  assert.deepEqual(hits, [first.uid, second.uid], 'Long steps must sweep through the next registered silhouette');
  assert.equal(engine.projectiles.length, 0);
  const traces = engine.attackHitboxOverlay.traces;
  assert.deepEqual(traces.map(trace => trace.hit), [true, true], 'Each piercing contact has one trace and no trailing miss');
  assert.equal(traces[0].x, firstImpact);
  assert((traces[1].x - firstImpact) * facing > 100, 'Contacts stay in world space after a projectile moves on');
  assert.equal(traces[1].x, shot.x);
  engine.projectiles = [{ ...shot, x: 80, vx: 100, ttl: 0.1, hitEnemies: [] }];
  engine.updateProjectiles(0.3);
  assert.equal(traces.at(-1).hit, false);
  assert.equal(traces.at(-1).x, 90, 'A shot that misses leaves its final position at expiry');
  const mask = engine.getEnemyHurtbox(first);
  const diagonal = { x: point.x - 100, y: point.y - 100, w: 1, h: 1 };
  const t = masks.sweepRect(mask, diagonal, 200, 200);
  assert(t > 0 && t < 0.5);
  assert(masks.intersectsRect(mask, { ...diagonal, x: diagonal.x + 200 * t + 0.01, y: diagonal.y + 200 * t + 0.01 }));
  assert.equal(masks.sweepRect(mask, { ...diagonal, y: point.y }, 200, -200), Infinity,
    'The swept bounding rectangle alone must not cause diagonal false positives');
}

{
  const engine = fixture();
  const actor = enemy(engine, 'slimelet', 346);
  const player = engine.getCombatCharacterByTarget('player', 'player');
  assert(engine.enemyMelee(actor, player));
  const warning = engine.effects.at(-1);
  assert(engine.isEnemyMeleeImpactTarget(actor, actor.pendingAttack, player));
  player.actor.x = warning.x - 36;
  assert(!engine.isEnemyMeleeImpactTarget(actor, actor.pendingAttack, player));
  player.actor.x += 1;
  actor.x += 100;
  assert(engine.isEnemyMeleeImpactTarget(actor, actor.pendingAttack, player), 'Melee stays locked to the warning');
  engine.updateEffects(0.03);
  assert.equal(warning.ttl, actor.telegraph, 'A warning cannot lose a tick on creation');
  const ready = { ...warning, ttl: 0.001 };
  const initialState = visuals.createTelegraphEffectDrawState(warning);
  const committed = visuals.createTelegraphEffectDrawState(ready);
  assert(committed.alpha > initialState.alpha && committed.thickness > initialState.thickness);
  let outlineAlpha;
  const ctx = {
    save() {}, restore() {}, fillRect() {},
    strokeRect() { outlineAlpha = this.globalAlpha; }
  };
  engine.drawEffect(ctx, ready);
  assert.equal(outlineAlpha, 1, 'Canvas must not multiply the final warning by its nearly expired lifetime');
  const renderer = pixi.createRenderer({ data });
  const outlines = [];
  renderer.drawSolidRect = () => {};
  renderer.drawRectOutline = (...args) => outlines.push(args);
  renderer.renderWorldEffects({ visualQuality: { reduceEffects: true }, worldEffects: [ready] });
  assert.deepEqual(outlines[0].slice(0, 5), ['damage', ready.x, ready.y, ready.w, ready.h],
    'Reduced mode keeps the melee boundary above actor sprites');
  engine.cancelEnemyPendingAttack(actor);
  assert(!engine.effects.includes(warning));
}

{
  const engine = fixture();
  const player = engine.state.player;
  engine.changeMap('greenrootMeadow');
  engine.enemies = [];
  const platform = engine.runtime.platforms[0];
  const actor = enemy(engine, 'bristleBoar', 1000);
  Object.assign(player, { x: 1300, y: platform.y - player.h, hp: 100000, level: 50 });
  Object.assign(actor, { facing: 1, y: platform.y - actor.h, level: 50, attackCd: 0, telegraph: 0 });
  engine.setEnemyAggro(actor, engine.getCombatCharacterByTarget('player', 'player'), 'test', 30);
  const step = () => { engine.updateEnemies(0.016); engine.updateEffects(0.016); };
  step();
  const warning = actor.chargeWarning;
  assert(warning && engine.effects.includes(warning));
  const initial = visuals.createTelegraphEffectDrawState(warning);
  assert(initial.lines.every(line => line.x2 > line.x));
  for (let i = 0; i < 46; i += 1) step();
  assert.equal(actor.x, 1000);
  assert(warning.ttl > 0 && warning.ttl < 0.016);
  step();
  assert(actor.x > 1000 && warning.active && engine.effects.includes(warning));
  const active = visuals.createTelegraphEffectDrawState(warning);
  assert(active.w < initial.w && active.x + active.w === initial.x + initial.w);
  engine.stopEnemyCharge(actor);
  assert(!engine.effects.includes(warning));
  assert.equal(actor.chargeWarning, null);
  assert.equal(actor.actionLockUntil, 0);
  assert.equal(engine.combatGeometryDebug, false);
  const rectangles = [];
  const ctx = new Proxy({ strokeRect: (...args) => rectangles.push(args) }, { get: (target, key) => target[key] ?? (() => {}) });
  engine.drawCombatGeometry(ctx, [actor], []);
  const body = engine.playerHitbox();
  assert.deepEqual(rectangles[0], [body.x, body.y, 32, 60]);
}

function verifyBoundary(engine, effect, spent = false) {
  const renderer = pixi.createRenderer({ data });
  const operations = [];
  for (const method of ['drawShape', 'drawLine', 'drawSolidRect', 'drawRectOutline', 'drawText']) {
    renderer[method] = (...args) => operations.push([method, ...args]);
  }
  renderer.renderWorldEffects({ visualQuality: { reduceEffects: true }, worldEffects: [effect] });
  let x = 0;
  let y = 0;
  const canvas = [];
  const marks = [];
  const ctx = new Proxy({
    fillRect(...args) { marks.push(args); },
    translate(dx, dy) { x += dx; y += dy; },
    ellipse(cx, cy, rx, ry) { canvas.push([x + cx, y + cy, rx * 2, ry * 2]); },
    strokeRect(...args) { canvas.push(args); }
  }, { get: (target, key) => target[key] ?? (() => {}) });
  engine.drawBossHazardEffect(ctx, effect);
  if (spent) {
    assert(effect.spent);
    assert.equal(canvas.length, 0, 'The one-shot has no remaining dangerous or safe boundary');
    assert(marks.length && marks.every(mark => mark[2] <= 22 && mark[3] === 3));
    assert(operations.every(op => op[0] === 'drawSolidRect'), 'No label or boundary on the spent footprint');
    assert.deepEqual(operations.map(op => op.slice(2, 6)), marks);
    return;
  }
  const { x: left, y: top, r, w, h } = effect;
  const expected = [left, top, r ? r * 2 : w, r ? r * 2 : h];
  const pixiBoundary = r
    ? operations.find(op => op[2] === 'boundary').slice(3, 7)
    : operations.find(op => op[0] === 'drawRectOutline').slice(2, 6);
  assert.deepEqual(pixiBoundary, expected, 'Reduced Pixi must retain exact bounds');
  assert.deepEqual(canvas[0], expected, 'Canvas must retain exact bounds');
}

for (const [map, id, action] of [
  ['rimewardenVault', 'rimewarden', 'iceWall'],
  ['rimewardenVault', 'rimewarden', 'iceShockwave'],
  ['bramblekingCourt', 'brambleking', 'rootWave'],
  ['eclipseThrone', 'eclipseSovereign', 'eclipseSigils']
]) {
  const engine = fixture();
  assert(engine.changeMap(map));
  engine.enemies = [];
  const boss = enemy(engine, id, 800);
  const encounter = data.BOSS_ENCOUNTERS.find(entry => entry.id === id);
  const player = engine.state.player;
  const target = engine.getCombatCharacterByTarget('player', 'player');
  engine.beginBossEncounterAction(boss, encounter, encounter.phases[0], action, target);
  const pending = boss.bossPendingAction;
  const warning = engine.effects.at(-1);
  verifyBoundary(engine, warning);
  boss.x += 280;
  const { x, y, r, w, h, safe } = pending.footprint;
  engine.damageCombatCharacter = () => {};
  for (const side of [-1, 1]) {
    const boundary = r ? x + side * r : side > 0 ? x + w + 16 : x - 16;
    for (const offset of [-1, 1]) {
      player.x = boundary + side * offset - player.w / 2;
      player.y = y - player.h + (r ? 30 : h);
      const hit = engine.applyBossHazardDamage(boss, pending, pending.profile).some(entry => entry.actor === player);
      assert.equal(hit, safe ? offset > 0 : offset < 0, action + ' must honor both edges of its original warning');
    }
  }
  engine.resolveBossEncounterAction(boss, encounter, pending);
  const impact = engine.effects.find(effect => effect.actionId === action && !effect.telegraph);
  assert(!engine.effects.includes(warning));
  for (const key of Object.keys(pending.footprint)) assert.equal(impact[key], warning[key]);
  verifyBoundary(engine, impact, true);
  // A live effect that can still do damage must retain its full geometry.
  verifyBoundary(engine, { ...impact, spent: false });
}

console.log('Starfall swept collision, damage bodies, locked aim and Canvas/Pixi boundaries passed.');
