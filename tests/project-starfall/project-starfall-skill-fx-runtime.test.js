'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const visuals = require('../../js/games/project-starfall/engine/visuals.js');
const movement = require('../../js/games/project-starfall/engine/movement.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { createRenderer } = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');
const geometry = require('../../js/games/project-starfall/engine/combat-geometry.js');

function getSkill(skillId) {
  return data.SKILLS.find((skill) => skill.id === skillId);
}

function getSkillSheet(skillId) {
  return data.SKILL_FX_ANIMATION_ASSETS[skillId].sheet;
}

function createEngine() {
  const engine = createProjectStarfallEngine(null, data);
  Object.assign(engine.state.player, {
    classId: 'fighter',
    advancedClassId: 'guardian',
    x: 140,
    y: 320,
    w: 40,
    h: 74,
    facing: 1,
    grounded: true,
    vx: 0,
    vy: 0
  });
  engine.runtime.worldWidth = Math.max(1280, Number(engine.runtime.worldWidth || 0));
  return engine;
}

const groundSlamAnimation = data.SKILL_FX_ANIMATION_ASSETS.fighter_ground_slam;
assert.strictEqual(groundSlamAnimation.states.cast.loop, false, 'skill casts should be one-shot animations');
assert.strictEqual(groundSlamAnimation.states.impact.loop, false, 'skill impacts should be one-shot animations');
assert.strictEqual(groundSlamAnimation.states.projectile.loop, true, 'in-flight projectile effects should keep looping');
assert(groundSlamAnimation.states.projectile.loopDelay > 0, 'looping projectile effects should keep a loop delay');

const duration = 0.3;
const impactFrames = Array.from({ length: 6 }, (_, frameIndex) => {
  const progress = (frameIndex + 0.5) / 6;
  const ttl = duration * (1 - progress);
  return visuals.createTimedCombatFxAnimationFrame(groundSlamAnimation, 'impact', ttl, duration).frameIndex;
});
assert.deepStrictEqual(impactFrames, [0, 1, 2, 3, 4, 5], 'one-shot timing should visit every authored frame exactly once');

const finalFrameStart = visuals.createEffectCombatFxDrawState({
  type: 'skillImpact',
  ttl: duration / 6,
  duration
}, 'impact', { frameDef: groundSlamAnimation.states.impact });
assert.strictEqual(finalFrameStart.oneShot, true, 'impact draw state should identify one-shot playback');
assert(finalFrameStart.alpha >= 0.99, 'the final one-shot frame should begin fully visible before its fade');
assert.strictEqual(visuals.getEffectCombatFxState({ type: 'partyBuff' }), 'cast', 'party buffs should resolve the cast row in every renderer');

const blinkSkill = getSkill('mage_blink');
const blinkPlayer = { x: 80, y: 260, w: 40, h: 74, facing: 1, grounded: true, vx: 0, vy: 0 };
const blinkApplication = movement.getSkillMovementApplicationPlan(blinkSkill, 1, blinkPlayer);
const blinkStart = movement.getSkillMovementBlinkStartEffectPlan(blinkApplication);
const blinkAction = movement.getSkillMovementActionEffectPlan(blinkSkill, blinkApplication);
assert.strictEqual(blinkStart.skillId, blinkSkill.id, 'blink start effects should retain their source skill sheet id');
assert.strictEqual(blinkStart.combatFxState, 'cast', 'blink start effects should use the cast row');
assert.strictEqual(blinkAction.options.skillId, blinkSkill.id, 'mobility action effects should retain their source skill sheet id');
assert.strictEqual(blinkAction.options.combatFxState, 'cast', 'blink action effects should use the cast row');

const engine = createEngine();
engine.getActivePrototypePartyMembers = () => [{ classId: 'stormMage' }];
const selectedPaths = [];
engine.collectCurrentSkillFxAssetPaths(selectedPaths);
assert(selectedPaths.includes(getSkillSheet('fighter_ground_slam')), 'current base-class skill FX should be selected for preload');
assert(selectedPaths.includes(getSkillSheet('guardian_shield_wall')), 'current advanced-class party FX should be selected for preload');
assert(selectedPaths.includes(getSkillSheet('storm_mage_stormfront')), 'active party-member advanced skill FX should be selected for preload');
assert(selectedPaths.includes(getSkillSheet('mage_magic_bolt')), 'active party-member base skill FX should be selected for preload');
assert(!selectedPaths.includes(getSkillSheet('archer_quick_shot')), 'unrelated class skill FX should stay out of the preload set');

const mapPaths = engine.getMapAssetSet(engine.state.mapId);
const pixiPaths = engine.getCurrentPixiAssetSet();
[mapPaths, pixiPaths].forEach((paths) => {
  assert(paths.includes(getSkillSheet('fighter_ground_slam')), 'Canvas and Pixi asset sets should include current class skill FX');
  assert(paths.includes(getSkillSheet('storm_mage_stormfront')), 'Canvas and Pixi asset sets should include active party skill FX');
  assert(!paths.includes(getSkillSheet('archer_quick_shot')), 'Canvas and Pixi asset sets should exclude unrelated class skill FX');
});

engine.effects = [];
const groundSlamSkill = getSkill('fighter_ground_slam');
engine.pushSkillImpactEffect(220, 330, groundSlamSkill, { ttl: duration, duration });
const delayedImpact = engine.effects[0];
assert.strictEqual(delayedImpact.activationDelay, 0, 'contact resolution owns preparation; the impact itself renders immediately with HP change');
const initialTtl = delayedImpact.ttl;
assert(engine.getWorldEffectRenderSnapshot(delayedImpact), 'a resolved contact must render on the same frame');
engine.updateEffects(0.01);
assert(delayedImpact.ttl < initialTtl, 'resolved contact FX should start advancing immediately');
const impactSnapshot = engine.getWorldEffectRenderSnapshot(delayedImpact);
assert(impactSnapshot.animationFrame && impactSnapshot.combatFxDrawState, 'renderer snapshots should share frame and draw-state data');
assert.strictEqual(impactSnapshot.combatFxDrawState.size, visuals.createEffectCombatFxDrawState(
  delayedImpact,
  'impact',
  { frameDef: groundSlamAnimation.states.impact }
).size, 'Canvas and Pixi should consume the same combat FX sizing state');

engine.effects = [];
engine.pushBuffCastEffect(getSkill('guardian_shield_wall'), 'shieldWall', { ttl: 0.6, duration: 0.6 });
const buffEffect = engine.effects[0];
const buffSnapshot = engine.getWorldEffectRenderSnapshot(buffEffect);
assert.strictEqual(buffEffect.combatFxState, 'cast', 'party buff effects should explicitly carry the cast state');
assert.strictEqual(buffSnapshot.animationFrame.row, groundSlamAnimation.states.cast.row, 'party buffs should select the cast sheet row');

// Compare actual renderer calls, including the painted cell's offset, against
// the point and radius queried by combat. A sprite may be loading on contact.
function checkZone(subject, effect, expected, loaded = true) {
  const canvas = [];
  const pixi = [];
  const ctx = {
    save() {}, restore() {}, beginPath() {}, fill() {}, stroke() {}, scale() {},
    arc(x, y, r) { canvas.push(['circle', x, y, r]); },
    rect(x, y, w, h) { canvas.push(['rect', x, y, w, h]); },
    strokeRect(x, y, w, h) { canvas.push(['rect', x, y, w, h]); },
    translate(x, y) { this.origin = [x, y]; },
    drawImage(asset, sx, sy, sw, sh, dx, dy, w, h) {
      assert.strictEqual(sy, 480);
      canvas.push(['sprite', ...this.origin, w, h]);
    }
  };
  subject.getAsset = () => loaded ? {} : null;
  const renderer = createRenderer({ PIXI: {}, data });
  renderer.getFrameTexture = () => loaded ? {} : null;
  renderer.drawTexture = (layer, texture, x, y, w, h) => pixi.push(['sprite', x, y, w, h]);
  renderer.drawShape = (layer, kind, x, y, w, h) => {
    if (kind === 'boundary') {
      assert.strictEqual(w, h);
      pixi.push(['circle', x, y, w / 2]);
    }
  };
  renderer.drawRectOutline = (layer, x, y, w, h) => pixi.push(['rect', x, y, w, h]);
  renderer.drawSolidRect = () => {};
  renderer.renderRuneFieldTimerBar = () => {};
  subject.drawRuneFieldTimerBar = () => {};
  subject.drawEffect(ctx, effect);
  const snapshot = subject.getWorldEffectRenderSnapshot(effect);
  renderer.renderWorldEffects({ worldEffects: [snapshot], visualQuality: subject.visualQuality });
  assert.deepStrictEqual(canvas[0], expected);
  assert.deepStrictEqual(pixi, canvas);
  return canvas;
}

for (const facing of [-1, 1]) {
  for (const id of [
    'fighter_ground_slam', 'mage_energy_release', 'guardian_verdict',
    'berserker_blood_cleave', 'fire_mage_inferno_burst', 'rune_mage_ground_glyph'
  ]) {
    const subject = createEngine();
    subject.state.player.facing = facing;
    const queries = [];
    subject.findEnemiesNear = (x, y, r) => { queries.push(['circle', x, y, r]); return []; };
    subject.resolvePreparedSkill(getSkill(id), 3, subject.getStats(), null, null);
    const area = subject.effects.find(effect => effect.type === 'skillArea');
    const calls = checkZone(subject, area, queries[0]);
    const [, x, y, size] = calls[1];
    assert.strictEqual(x, area.x);
    assert(Math.abs(y + size * 21 / 160 - area.y) < 0.01, `${id} aligns the center of the painted crest`);
    checkZone(subject, area, queries[0], false);
    const field = subject.effects.find(effect => effect.type === 'field');
    if (field) {
      const b = geometry.fieldBounds(field, field.verticalTolerance);
      const boundary = ['rect', b.x, b.y, b.w, b.h];
      field.pulseProgress = 0.5;
      subject.visualQuality = { reduceEffects: false };
      const full = checkZone(subject, field, boundary);
      assert.deepStrictEqual(full.at(-1), ['rect', b.x + b.w / 4, b.y + b.h / 4, b.w / 2, b.h / 2]);
      subject.visualQuality = { reduceEffects: true };
      const reduced = checkZone(subject, field, boundary);
      assert.strictEqual(reduced.length, full.length - 1, 'reduced effects hides the moving pulse, keeping the steady boundary');
      field.ttl = 0.01;
      assert(subject.getSkillZoneDrawState(field).edgeAlpha > 0, 'field remains readable until its final tick');
    }
  }
}

const traps = createEngine();
const tripwire = getSkill('trapper_tripwire');
traps.resolvePreparedSkill(tripwire, 3, traps.getStats(), null, null);
const trap = traps.state.player.activeSkillObjects[0];
const slow = traps.effects.find(effect => effect.type === 'field');
const bounds = geometry.fieldBounds(slow, traps.getFieldVerticalTolerance(slow));
checkZone(traps, slow, ['rect', bounds.x, bounds.y, bounds.w, bounds.h]);
checkZone(traps, traps.getActiveTrapVisuals()[0], ['circle', trap.x, trap.y, trap.r]);
traps.effects = [];
trap.armedAt = 0;
const visibleTrap = traps.prepareVisualDrawLists(1280, 720).worldEffects.find(effect => effect.type === 'trapZone');
assert(visibleTrap.armed, 'the trigger stays visible after its separate slow field expires');
assert.strictEqual(traps.effects.length, 0, 'render-only trap cues never enter the gameplay effect list');
traps.resolvePreparedSkill(getSkill('trapper_detonate'), 3, traps.getStats(), null, null);
const detonation = traps.effects.find(effect => effect.skillId === 'trapper_detonate' && effect.type === 'skillArea');
checkZone(traps, detonation, ['circle', trap.x, trap.y, trap.r + 60]);
assert.strictEqual(traps.getActiveTrapVisuals().length, 0, 'consumed triggers leave no lingering active cue');

console.log('Project Starfall skill FX runtime, area registration, field and trap tests passed.');
