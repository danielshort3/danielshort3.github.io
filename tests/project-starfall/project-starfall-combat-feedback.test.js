'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const feedback = require('../../js/games/project-starfall/engine/combat-feedback.js');
const visuals = require('../../js/games/project-starfall/engine/visuals.js');
const { createRenderer } = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');

const normalProfile = feedback.getBasicHitFeedbackProfile({ reducedEffects: false });
assert.strictEqual(normalProfile.hitstopMs, 45, 'a standard basic hit should hold its contact frame for 45ms');
assert(normalProfile.impulseStrengthPx > 0 && normalProfile.impulseStrengthPx <= 4,
  'the normal camera impulse should remain restrained');

const reducedProfile = feedback.getBasicHitFeedbackProfile({ reducedEffects: true });
assert(reducedProfile.hitstopMs < normalProfile.hitstopMs,
  'reduced effects should substantially shorten hitstop');
assert.strictEqual(reducedProfile.impulseStrengthPx, 0,
  'reduced effects should remove camera movement');

let state = feedback.triggerBasicHitFeedback(feedback.createCombatFeedbackState(), { direction: 1 });
state = feedback.triggerBasicHitFeedback(state, { direction: 1 });
assert.strictEqual(state.hitstopRemainingMs, 45,
  'multi-target contact in one swing should coalesce rather than stack hitstop');

const firstFrame = feedback.advanceCombatFeedback(state, 16);
assert.strictEqual(firstFrame.simulationScale, 0, 'simulation should hold while hitstop covers the full frame');
const secondFrame = feedback.advanceCombatFeedback(firstFrame.state, 16);
const contactReleaseFrame = feedback.advanceCombatFeedback(secondFrame.state, 16);
assert(contactReleaseFrame.simulationScale > 0 && contactReleaseFrame.simulationScale < 1,
  'the release frame should preserve the fraction of time left after the 45ms hold');
assert.strictEqual(contactReleaseFrame.state.hitstopRemainingMs, 0,
  'hitstop should be fully consumed after the release frame');

const initialImpulse = feedback.getCameraImpulseOffset(state);
assert(Math.abs(initialImpulse.x) <= feedback.CAMERA_IMPULSE_STRENGTH_PX,
  'camera impulse should never exceed its authored pixel cap');
const settledImpulse = feedback.getCameraImpulseOffset(
  feedback.advanceCombatFeedback(state, feedback.BASIC_HITSTOP_MS + feedback.CAMERA_IMPULSE_DURATION_MS + 1).state
);
assert.deepStrictEqual(settledImpulse, { x: 0, y: 0 }, 'camera impulse should settle completely');

const reaction = feedback.createEnemyHitReaction({ startedAtMs: 100, direction: 1 });
const contactReaction = feedback.getEnemyHitReactionState(reaction, 100);
assert(contactReaction.translateX < 0, 'an enemy should recoil away from a right-facing hit');
assert(contactReaction.scaleY < 1 && contactReaction.scaleX > 1,
  'contact should briefly squash the enemy while preserving its foot baseline');
const transformedBox = feedback.applyEnemyHitReactionToBox({ x: 20, y: 40, w: 80, h: 80 }, contactReaction);
assert.strictEqual(Math.round(transformedBox.y + transformedBox.h), 120,
  'squash should keep the enemy planted on its original foot baseline');

const reducedReaction = feedback.getEnemyHitReactionState(
  feedback.createEnemyHitReaction({ startedAtMs: 100, direction: 1, reducedEffects: true }),
  100
);
assert.strictEqual(reducedReaction.translateX, 0, 'reduced effects should remove enemy recoil');
assert.strictEqual(reducedReaction.scaleX, 1, 'reduced effects should remove enemy horizontal squash');
assert.strictEqual(reducedReaction.scaleY, 1, 'reduced effects should remove enemy vertical squash');
assert(reducedReaction.flashAlpha > 0 && reducedReaction.flashAlpha < contactReaction.flashAlpha,
  'reduced effects should retain a quieter non-motion hit confirmation');

function createBasicAttackEngine(reducedEffects) {
  const engine = createProjectStarfallEngine(null, data);
  Object.assign(engine.state.player, {
    classId: 'fighter',
    advancedClassId: '',
    x: 140,
    y: 360,
    w: 40,
    h: 74,
    facing: 1,
    grounded: true,
    vx: 0,
    vy: 0,
    attackTimer: 0,
    combatLockUntil: 0
  });
  engine.userSettings.accessibility.reducedEffects = !!reducedEffects;
  const enemyData = data.ENEMIES[0];
  const enemy = {
    id: enemyData.id,
    name: enemyData.name,
    data: enemyData,
    x: 176,
    y: 372,
    w: 46,
    h: 46,
    hp: 100,
    maxHp: 100,
    defense: 0,
    level: 1,
    vx: 0,
    vy: 0,
    attackCd: 0,
    telegraph: 0,
    marked: 0,
    burning: 0,
    slowed: 0,
    staggered: 0,
    weakPoint: 0,
    packMarked: 0,
    runeLinked: 0,
    affixIds: [],
    facing: -1
  };
  engine.enemies = [enemy];
  return { engine, enemy };
}

const normalCombat = createBasicAttackEngine(false);
const originalRandom = Math.random;
try {
  Math.random = () => 0.99;
  assert.strictEqual(normalCombat.engine.basicAttack(), true, 'the focused melee fixture should execute a basic attack');
  assert(normalCombat.engine.pendingPlayerAttack, 'the focused melee fixture should stage its contact frame');
  assert.strictEqual(normalCombat.engine.advancePendingBasicAttack(normalCombat.engine.pendingPlayerAttack.releaseAt), true,
    'the focused melee fixture should release at its authored contact frame');
} finally {
  Math.random = originalRandom;
}
assert(normalCombat.enemy.hp < normalCombat.enemy.maxHp, 'the basic attack should make contact');
assert.strictEqual(normalCombat.engine.combatFeedback.hitstopRemainingMs, 45,
  'engine basic-hit contact should trigger the authored hitstop');
assert(normalCombat.enemy.basicHitReaction, 'engine basic-hit contact should register an enemy reaction');
const reactionStart = normalCombat.enemy.basicHitReaction.startedAtMs;
const animationStart = normalCombat.enemy.animationStartedAt;
const heldFrame = normalCombat.engine.advanceCombatFeedback(16);
assert.strictEqual(heldFrame.simulationScale, 0, 'the engine should hold simulation on the contact frame');
assert.strictEqual(normalCombat.enemy.basicHitReaction.startedAtMs, reactionStart + 16,
  'enemy reaction timing should stay pinned to contact while simulation is held');
assert.strictEqual(normalCombat.enemy.animationStartedAt, animationStart + 0.016,
  'the authored enemy hit frame should stay pinned during hitstop');

const reducedCombat = createBasicAttackEngine(true);
try {
  Math.random = () => 0.99;
  assert.strictEqual(reducedCombat.engine.basicAttack(), true, 'reduced-effects combat should still execute normally');
  assert(reducedCombat.engine.pendingPlayerAttack, 'reduced-effects combat should stage its contact frame');
  assert.strictEqual(reducedCombat.engine.advancePendingBasicAttack(reducedCombat.engine.pendingPlayerAttack.releaseAt), true,
    'reduced-effects combat should release at its authored contact frame');
} finally {
  Math.random = originalRandom;
}
assert.strictEqual(reducedCombat.engine.combatFeedback.hitstopRemainingMs, feedback.REDUCED_BASIC_HITSTOP_MS,
  'the engine should honor the reduced-effects hitstop profile');
assert.deepStrictEqual(reducedCombat.engine.getCombatFeedbackCameraOffset(), { x: 0, y: 0 },
  'the engine should expose no camera motion in reduced-effects mode');

const strong = feedback.triggerBasicHitFeedback(null, { critical: true, visualOnly: true });
const finishing = feedback.triggerBasicHitFeedback(strong, { finisher: true, visualOnly: true });
assert(strong.impulseStrengthPx > normalProfile.impulseStrengthPx);
assert(finishing.impulseStrengthPx > strong.impulseStrengthPx && finishing.impulseStrengthPx <= 4);
assert.strictEqual(feedback.advanceCombatFeedback(finishing, 16).simulationScale, 1,
  'skill criticals and finishers must never add simulation holds');
assert.strictEqual(feedback.triggerBasicHitFeedback(finishing, { reducedEffects: true }).impulseStrengthPx, 0,
  'enabling reduced motion cancels the current kick');

const { engine, enemy } = createBasicAttackEngine(false);
engine.damageEnemy(enemy, 5, 'skill', { critical: true });
const critical = engine.effects.find(effect => effect.type === 'impact');
assert(critical.contact && critical.critical && !critical.finisher);
assert.strictEqual(engine.combatFeedback.hitstopRemainingMs, 0);
assert.strictEqual(visuals.createContactAccent(critical, false).lines.length, 7);
assert.strictEqual(visuals.createContactAccent(critical, true).lines.length, 0);
assert.deepStrictEqual(visuals.createContactAccent(critical, false),
  visuals.createContactAccent({ ...critical, ttl: critical.ttl - 0.03 }, false),
  'a critical holds the contact accent briefly without delaying the scene');
assert.strictEqual(visuals.createContactAccent({ ...critical, ttl: 0 }, false), null);
enemy.elite = true;
engine.defeatEnemy = () => {};
engine.damageEnemy(enemy, 999, 'skill');
const finisher = engine.effects.find(effect => effect.type === 'impact' && effect.finisher);
assert(finisher && visuals.createContactAccent(finisher, false).lines.length > 7);
assert.strictEqual(engine.combatFeedback.hitstopRemainingMs, 0);

const canvas = [];
const pixi = [];
const ctx = {
  save() {}, restore() {}, beginPath() {}, fill() {}, stroke() {},
  arc(x, y, r) { canvas.push(['circle', x, y, r * 2]); },
  fillText(value, x, y) { canvas.push(['text', value, x, y]); },
  fillRect(x, y, w, h) { canvas.push(['rect', x, y, w, h]); },
  moveTo(x, y) { this.start = [x, y]; },
  lineTo(x, y) { canvas.push(['line', ...this.start, x, y, this.lineWidth]); },
  closePath() {}
};
const renderer = createRenderer({ PIXI: {}, data });
renderer.drawShape = (layer, kind, x, y, w) => { if (layer === 'damage') pixi.push([kind, x, y, w]); };
renderer.drawLine = (layer, x, y, x2, y2, w) => { if (layer === 'damage') pixi.push(['line', x, y, x2, y2, w]); };
renderer.drawText = (layer, value, x, y) => pixi.push(['text', value, x, y]);
renderer.drawSolidRect = (layer, x, y, w, h) => pixi.push(['rect', x, y, w, h]);
renderer.renderActorSprite = () => true;
const bounds = { left: 0, top: 0, bottom: 600, right: 900 };
const shot = { owner: 'enemy', x: 130, y: 300, w: 18, h: 12, vx: -100, vy: 100 };
let fallbackAngle;
engine.drawEnemyProjectile({ ...ctx, translate() {}, rotate(angle) { fallbackAngle = angle; } }, shot);
assert.strictEqual(fallbackAngle, Math.atan2(shot.vy, shot.vx));
for (const reduced of [false, true]) {
  const visualQuality = { reduceEffects: reduced };
  pixi.length = canvas.length = 0;
  engine.drawHostileCore(ctx, shot);
  renderer.renderProjectiles({ bounds, visualQuality, projectiles: [shot] });
  assert.strictEqual(pixi.length, 3);
  assert.deepStrictEqual(pixi, canvas, 'high-contrast enemy cores stay above actors at the actual shot center');
  const trail = visuals.createProjectileTrail(shot, shot.vx, shot.vy, reduced);
  assert.strictEqual(trail.length, reduced ? 1 : 3);
  assert(trail.every(line => line.x2 > line.x && line.y2 < line.y), 'hostile trail follows velocity');
  pixi.length = canvas.length = 0;
  engine.drawContactAccent(ctx, critical, reduced);
  renderer.renderWorldEffects({ bounds, visualQuality, worldEffects: [critical] });
  assert.deepStrictEqual(pixi, canvas, 'both backends draw the same contact mark above painted effects');
}

const focus = createBasicAttackEngine(false);
focus.engine.damageEnemy(focus.enemy, 5, 'skill');
focus.enemy.marked = 1;
const quest = { active: true, targetEnemyIds: [focus.enemy.id] };
const snapshot = focus.engine.getEnemyRenderSnapshot(focus.enemy, quest);
const { bar, mark, quest: diamond } = snapshot.indicators;
assert(bar.text.includes(focus.enemy.name) && bar.text.includes('95/100'));
assert(diamond.y + diamond.size < bar.y && mark.y + 6 < bar.y && mark.x - diamond.x > diamond.size + 6);
const neighbor = focus.engine.getEnemyCombatIndicators({ ...focus.enemy, x: focus.enemy.x + 30 }, quest);
assert.strictEqual(neighbor.bar.text, '', 'secondary enemies use compact meters');
assert(neighbor.bar.y + neighbor.bar.h < diamond.y - diamond.size, 'nearby meters stay clear of the focused indicators');
pixi.length = canvas.length = 0;
focus.engine.drawEnemyCombatHud(ctx, focus.enemy, quest);
renderer.renderEnemies({ bounds, enemies: [snapshot] });
const labelAndBar = ops => ops.filter(op => op[0] === 'text' || op[0] === 'rect');
assert.deepStrictEqual(labelAndBar(pixi), labelAndBar(canvas));
for (const source of data.ENEMIES) {
  const actor = focus.engine.createEnemy(source, { x: 420, platformIndex: 0 });
  actor.hp -= 1;
  const visible = focus.engine.getEnemyHurtbox(actor)?.bounds;
  const meter = focus.engine.getEnemyCombatIndicators(actor, null)?.bar;
  assert(visible && meter && meter.y + meter.h <= visible.y - 7, source.id + ' meter must clear visible art');
}
const splat = focus.engine.effects.find(effect => effect.type === 'damageSplat');
assert(splat.y < diamond.y - diamond.size);
const stacked = visuals.layoutDamageSplats([splat, { ...splat }, { ...splat }], 0);
assert.strictEqual(new Set(stacked.map(entry => entry.y)).size, 3);
assert.strictEqual(stacked[2].y, splat.y, 'layout never mutates simulation positions');
const delayedLine = { ...splat, lineIndex: 1, stacked: true, age: 0.06, y: splat.y - 17 };
const lines = visuals.layoutDamageSplats([{ ...splat, age: 0.12, y: splat.y - 2.5 }, delayedLine], 0);
assert(lines[0].y - lines[1].y >= 21, 'delayed damage lines remain in order and clear one another');
const normal = createBasicAttackEngine(false).engine;
const reduced = createBasicAttackEngine(true).engine;
for (const subject of [normal, reduced]) {
  subject.effects = [{ ...splat }];
  subject.updateEffects(0.2);
}
assert.strictEqual(normal.effects[0].ttl, reduced.effects[0].ttl);
assert(Math.abs(splat.y - reduced.effects[0].y) < Math.abs(splat.y - normal.effects[0].y) * 0.3);

console.log('Project Starfall combat feedback, foreground FX and shared combat indicators passed.');
