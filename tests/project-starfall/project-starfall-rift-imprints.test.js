'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const modifierSystem = require('../../js/games/project-starfall/engine/skill-modifiers.js');
const skillUi = require('../../js/games/project-starfall/ui/skill-state.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const { getDomClickTarget } = require('../../js/games/project-starfall/ui/input.js');
const { RIFT_FIRST_CLEAR_REWARD } = require('../../js/games/project-starfall/engine/map-mechanics.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { createRetentionHealthReport } = require('./project-starfall-balance-harness.js');

const advancedClassIds = Object.keys(data.ADVANCED_CLASSES || {}).sort();
assert.strictEqual(advancedClassIds.length, 9, 'the Rift Imprint matrix should cover all nine advanced classes');

const choicesByClass = new Map();
advancedClassIds.forEach((classId) => {
  const signatureSkill = (data.SKILLS || []).find((skill) => skill && skill.owner === classId && skill.primaryTraining);
  assert(signatureSkill, `${classId} should have one primary-training signature skill`);
  const modifiers = (data.SKILL_MODIFIERS || []).filter((modifier) => modifier && modifier.skillId === signatureSkill.id);
  const baseline = modifiers.filter((modifier) => modifier.unlockSource !== 'rift');
  const rift = modifiers.filter((modifier) => modifier.unlockSource === 'rift');
  assert.strictEqual(baseline.length, 1, `${classId} should have one automatic signature baseline`);
  assert.strictEqual(rift.length, 1, `${classId} should have one paid horizontal Rift alternative`);
  assert.deepStrictEqual(rift[0].unlockCost, { materialId: 'riftSplinter', amount: 24 }, `${classId} should use the authored Rift Splinter price`);
  assert.strictEqual(rift[0].unlockLevel, 100, `${classId} should unlock Rift shaping at level 100`);
  choicesByClass.set(classId, { signatureSkill, baseline: baseline[0], rift: rift[0] });
});

const pristineModifierState = modifierSystem.createSkillModifierState(null, { data });
const automaticIds = modifierSystem.createUnlockedSkillModifierIds(pristineModifierState, {
  level: 100,
  advancedClassId: 'guardian'
}, {
  data,
  getSkillRank: () => 10
});
assert.strictEqual((data.SKILL_MODIFIERS || []).filter((modifier) => modifier.unlockSource === 'rift' && automaticIds.includes(modifier.id)).length, 0,
  'paid Rift Imprints should never auto-unlock from level or skill rank');
assert(automaticIds.includes(choicesByClass.get('berserker').baseline.id), 'Berserker should receive a sensible automatic baseline');
assert(automaticIds.includes(choicesByClass.get('duelist').baseline.id), 'Duelist should receive a sensible automatic baseline');

function createAdvancedEngine(classId) {
  const advanced = data.ADVANCED_CLASSES[classId];
  const choice = choicesByClass.get(classId);
  const engine = createProjectStarfallEngine(null, data);
  if (!engine.state.player.classId) engine.chooseClass(advanced.baseClass);
  engine.state.player.level = 100;
  engine.state.player.advancedClassId = classId;
  engine.state.skills[choice.signatureSkill.id] = 1;
  engine.state.mapId = 'starfallCrossing';
  engine.state.rift.active = false;
  return engine;
}

for (const [id, { signatureSkill, baseline, rift }] of choicesByClass) {
  const engine = createAdvancedEngine(id);
  const { state } = engine;
  const ui = Object.create(ProjectStarfallUi.prototype);
  state.skills[signatureSkill.id] = 20;
  ui.engine = engine;
  ui.snapshot = engine.snapshot();
  ui.showToast = () => {};
  let review;
  ui.openReviewDialog = options => { review = options; return true; };
  state.materials.riftSplinter = 23;
  assert(!ui.reviewRiftImprint(rift.id));
  assert(!engine.unlockSkillModifier(rift.id));
  assert.strictEqual(state.materials.riftSplinter, 23);
  state.materials.riftSplinter = 33;
  assert(ui.reviewRiftImprint(rift.id));
  assert.strictEqual(review.confirmLabel, 'Spend 24 Splinters');
  assert.match(review.message, /33 → 9/);
  for (const [index, path] of [baseline, rift].entries()) {
    const { label } = review.rows[index];
    assert(label.includes(path.name) && label.includes(path.summary));
    const price = engine.getSkillCastPreview(signatureSkill, 20, path);
    assert(label.includes('MP ' + price.mpCost) && label.includes('CD ' + Number(price.cooldown.toFixed(3)) + 's'));
  }
  assert.strictEqual(state.materials.riftSplinter, 33, 'opening a review costs nothing');
  state.materials.riftSplinter = 32;
  review.onConfirm();
  assert.strictEqual(state.materials.riftSplinter, 32, 'a different remaining balance requires a new review');
  assert(ui.reviewRiftImprint(rift.id));
  ui.rosterIssue = 'conflict';
  review.onConfirm();
  assert.strictEqual(state.materials.riftSplinter, 32, 'no purchase after losing the save slot');
  ui.rosterIssue = '';
  assert(ui.reviewRiftImprint(rift.id));
  review.onConfirm();
  review.onConfirm();
  assert.strictEqual(state.materials.riftSplinter, 8);
  assert.strictEqual(engine.getSkillModifierForSkill(signatureSkill).id, rift.id);
  const restored = createProjectStarfallEngine(null, data);
  assert(restored.restore(engine.serialize()));
  assert.strictEqual(restored.getSkillModifierForSkill(signatureSkill).id, rift.id);
  assert(restored.selectSkillModifier(baseline.id));
  assert(restored.selectSkillModifier(rift.id));
  assert.strictEqual(restored.state.materials.riftSplinter, 8);
}
const guardianChoice = choicesByClass.get('guardian');
const purchaseEngine = createAdvancedEngine('guardian');
purchaseEngine.state.materials.riftSplinter = 23;
assert.strictEqual(purchaseEngine.unlockSkillModifier(guardianChoice.rift.id), false, 'an unaffordable Imprint purchase should fail');
assert.strictEqual(purchaseEngine.state.materials.riftSplinter, 23, 'a failed purchase should not spend any material');
assert(!purchaseEngine.state.skillModifiers.unlockedModifierIds.includes(guardianChoice.rift.id), 'a failed purchase should not unlock the Imprint');

purchaseEngine.state.materials.riftSplinter = 24;
assert.strictEqual(purchaseEngine.unlockSkillModifier(guardianChoice.rift.id), true, 'an eligible player should be able to shape a Rift Imprint');
assert.strictEqual(purchaseEngine.state.materials.riftSplinter, 0, 'a successful purchase should spend exactly 24 Rift Splinters once');
assert(purchaseEngine.state.skillModifiers.unlockedModifierIds.includes(guardianChoice.rift.id), 'a successful purchase should persist the paid unlock');
assert.strictEqual(purchaseEngine.state.skillModifiers.activeBySkillId[guardianChoice.signatureSkill.id], guardianChoice.rift.id,
  'a newly shaped Rift Imprint should equip atomically');
assert.strictEqual(purchaseEngine.unlockSkillModifier(guardianChoice.rift.id), false, 'a duplicate purchase should be rejected');
assert.strictEqual(purchaseEngine.state.materials.riftSplinter, 0, 'a duplicate purchase should never double-spend');

assert.strictEqual(purchaseEngine.selectSkillModifier(guardianChoice.baseline.id), true, 'unlocked Imprints should switch freely in a safe zone');
assert.strictEqual(purchaseEngine.state.materials.riftSplinter, 0, 'free switching should not spend Rift Splinters');
assert.strictEqual(purchaseEngine.state.skillModifiers.activeBySkillId[guardianChoice.signatureSkill.id], guardianChoice.baseline.id,
  'the selected baseline should become active');
assert.strictEqual(purchaseEngine.selectSkillModifier(guardianChoice.rift.id), true, 'the paid path should remain freely selectable after purchase');

const fieldMap = (data.MAPS || []).find((map) => map && !map.safeZone && !map.adminOnly);
assert(fieldMap, 'the field-lock test requires one combat map');
purchaseEngine.state.mapId = fieldMap.id;
assert.strictEqual(purchaseEngine.selectSkillModifier(guardianChoice.baseline.id), false, 'Imprint switching should be blocked outside safe zones');
assert.strictEqual(purchaseEngine.state.skillModifiers.activeBySkillId[guardianChoice.signatureSkill.id], guardianChoice.rift.id,
  'a blocked field switch should preserve the active path');

const activeRiftEngine = createAdvancedEngine('guardian');
activeRiftEngine.state.materials.riftSplinter = 24;
activeRiftEngine.state.rift.active = true;
assert.strictEqual(activeRiftEngine.unlockSkillModifier(guardianChoice.rift.id), false, 'an active Rift run should block shaping even in a safe-zone save state');
assert.strictEqual(activeRiftEngine.state.materials.riftSplinter, 24, 'the active-Rift lock should remain atomic');

const wrongClassEngine = createAdvancedEngine('berserker');
wrongClassEngine.state.materials.riftSplinter = 24;
assert.strictEqual(wrongClassEngine.unlockSkillModifier(guardianChoice.rift.id), false, 'a different advanced class should not unlock another class path');
assert.strictEqual(wrongClassEngine.state.materials.riftSplinter, 24, 'wrong-class validation should happen before spending');

const restoredEngine = createProjectStarfallEngine(null, data);
assert.strictEqual(restoredEngine.restore(JSON.parse(JSON.stringify(purchaseEngine.serialize()))), true, 'an Imprint save should restore successfully');
assert(restoredEngine.state.skillModifiers.unlockedModifierIds.includes(guardianChoice.rift.id), 'paid unlocks should survive save restoration without a new schema field');
assert.strictEqual(restoredEngine.state.skillModifiers.activeBySkillId[guardianChoice.signatureSkill.id], guardianChoice.rift.id,
  'the selected path should survive save restoration');

function getGuardianPaidSnapshot(engine) {
  return engine.getSkillModifierSnapshot().modifiers.find((modifier) => modifier.id === guardianChoice.rift.id);
}

const snapshotEngine = createAdvancedEngine('guardian');
snapshotEngine.state.materials.riftSplinter = 23;
let paidSnapshot = getGuardianPaidSnapshot(snapshotEngine);
assert.strictEqual(paidSnapshot.affordable, false, 'the snapshot should expose insufficient Rift Splinters');
assert.strictEqual(paidSnapshot.actionState, 'locked', 'an unaffordable paid path should expose a locked action state');
assert(/Requires 24 Rift Splinters/.test(paidSnapshot.lockedReason), 'the locked snapshot should explain its material requirement');

snapshotEngine.state.materials.riftSplinter = 24;
paidSnapshot = getGuardianPaidSnapshot(snapshotEngine);
assert.strictEqual(paidSnapshot.affordable, true, 'the snapshot should refresh when the material balance changes');
assert.strictEqual(paidSnapshot.actionState, 'unlock', 'an affordable eligible path should expose the unlock action');
assert.strictEqual(paidSnapshot.canUnlock, true, 'the snapshot should explicitly expose unlock availability');

snapshotEngine.state.mapId = fieldMap.id;
paidSnapshot = getGuardianPaidSnapshot(snapshotEngine);
assert.strictEqual(paidSnapshot.actionState, 'locked', 'field maps should replace the purchase action with a lock');
assert(/safe zone/i.test(paidSnapshot.lockedReason), 'the field lock should tell the player where shaping is available');

function fakeTarget(attributes) {
  // Exercise the same delegated selector that runs before the skill router.
  const button = {
    getAttribute: (name) => attributes[name] || null,
    closest: (selector) => Object.keys(attributes).some(name => selector.includes('[' + name + ']')) ? button : null
  };
  return getDomClickTarget(button);
}

assert.deepStrictEqual(skillUi.getSkillPanelDomAction(fakeTarget({
  'data-starfall-skill-modifier-unlock': guardianChoice.rift.id
})), {
  handled: true,
  type: 'unlockSkillModifier',
  modifierId: guardianChoice.rift.id
}, 'the DOM action router should identify Rift Imprint unlock buttons');
assert.deepStrictEqual(skillUi.getSkillPanelDomAction(fakeTarget({
  'data-starfall-skill-modifier-select': guardianChoice.baseline.id
})), {
  handled: true,
  type: 'selectSkillModifier',
  modifierId: guardianChoice.baseline.id
}, 'the DOM action router should identify free switching buttons');
assert.deepStrictEqual(skillUi.getSkillPanelRegionAction({
  type: 'skill-modifier-unlock',
  modifierId: guardianChoice.rift.id
}), {
  handled: true,
  type: 'unlockSkillModifier',
  modifierId: guardianChoice.rift.id
}, 'the canvas router should identify Rift Imprint unlock regions');
assert.deepStrictEqual(skillUi.getSkillPanelRegionAction({
  type: 'skill-modifier-select',
  modifierId: guardianChoice.baseline.id
}), {
  handled: true,
  type: 'selectSkillModifier',
  modifierId: guardianChoice.baseline.id
}, 'the canvas router should identify Imprint selection regions');

const uiSource = fs.readFileSync(path.join(__dirname, '../../js/games/project-starfall/project-starfall-ui.js'), 'utf8');
assert(uiSource.includes('aria-labelledby="project-starfall-imprints-title"') && uiSource.includes('aria-describedby="'),
  'the DOM Imprint surface should have a named section and described controls');
assert(uiSource.includes("type: 'skill-modifier-unlock'") && uiSource.includes("type: 'skill-modifier-select'"),
  'the canvas Imprint surface should expose unlock and select hit regions');

assert.strictEqual(RIFT_FIRST_CLEAR_REWARD.materials.riftSplinter, 12, 'one weekly Rift clear should visibly fund half an Imprint');
assert.strictEqual(RIFT_FIRST_CLEAR_REWARD.materials.riftSplinter * 2, guardianChoice.rift.unlockCost.amount,
  'two first-clear reward amounts should map cleanly to one authored Imprint cost');

const retention = createRetentionHealthReport(data);
assert.strictEqual(retention.advancedBuildChoiceCoverageCount, 9, 'retention analysis should require a real horizontal choice for every advanced class');
assert.deepStrictEqual(retention.missingAdvancedBuildChoiceClassIds, [], 'the advanced build-choice matrix should have no uncovered class');
assert.strictEqual(retention.riftImprintSinkCount, 9, 'retention analysis should count every Rift Splinter build sink');
assert.deepStrictEqual(retention.orphanRewardMaterialIds, [], 'Rift reward materials should not be orphaned from long-term sinks');

function measureRuntimeThroughput(engine, choice, modifier, flags) {
  engine.state.skillModifiers.unlockedModifierIds = Array.from(new Set(engine.state.skillModifiers.unlockedModifierIds.concat(modifier.id)));
  engine.state.skillModifiers.activeBySkillId[choice.signatureSkill.id] = modifier.id;
  const enemy = {
    brokenUntil: flags.broken ? Number.POSITIVE_INFINITY : 0,
    marked: flags.marked ? 1 : 0,
    weakPoint: 0
  };
  const damageScale = engine.getSkillModifierDamageScale(choice.signatureSkill, enemy);
  const cooldown = engine.getSkillCooldownDuration(choice.signatureSkill, modifier, {
    cooldownRecoveryPercent: 0,
    mobilityCooldownPercent: 0
  });
  return damageScale / cooldown;
}

const scenarioWeights = [
  { marked: false, broken: false, weight: 0.44 },
  { marked: true, broken: false, weight: 0.36 },
  { marked: false, broken: true, weight: 0.11 },
  { marked: true, broken: true, weight: 0.09 }
];

advancedClassIds.forEach((classId) => {
  const choice = choicesByClass.get(classId);
  const engine = createAdvancedEngine(classId);
  const average = (modifier) => scenarioWeights.reduce((sum, scenario) =>
    sum + measureRuntimeThroughput(engine, choice, modifier, scenario) * scenario.weight, 0);
  const baselineAverage = average(choice.baseline);
  const riftAverage = average(choice.rift);
  const baselineBest = measureRuntimeThroughput(engine, choice, choice.baseline, { marked: true, broken: true });
  const riftBest = measureRuntimeThroughput(engine, choice, choice.rift, { marked: true, broken: true });
  const averageDelta = riftAverage / baselineAverage - 1;
  const bestDelta = riftBest / baselineBest - 1;
  assert(Math.abs(averageDelta) <= 0.050001,
    `${classId} Rift path average runtime throughput should remain within 5% of baseline (actual ${(averageDelta * 100).toFixed(2)}%)`);
  assert(Math.abs(bestDelta) <= 0.100001,
    `${classId} Rift path best-case runtime throughput should remain within 10% of baseline (actual ${(bestDelta * 100).toFixed(2)}%)`);
});

function checkCastPreviews() {
  const engine = createAdvancedEngine('stormMage');
  const { state } = engine;
  const ui = Object.create(ProjectStarfallUi.prototype);
  ui.engine = engine;
  ui.snapshot = engine.snapshot();
  const stats = { ...engine.getStats(), cooldownRecoveryPercent: 22, mobilityCooldownPercent: 12 };
  engine.getStats = () => stats;
  const { signatureSkill: bolt, rift } = choicesByClass.get('stormMage');
  state.skills[bolt.id] = 0;
  state.skillModifiers = modifierSystem.createSkillModifierState(null, { data });
  const before = JSON.stringify(state);
  assert.match(ui.getSkillSnapshotParts(bolt, 1).join(' '), /4 lines.*MP 5/);
  assert.match(ui.skillCastLabel(bolt, rift), /MP 6.*3 lines/);
  const free = engine.getSkillCastPreview({ ...bolt, resourceCost: 0 }, 1);
  assert.strictEqual(free.mpCost, 0);
  assert.strictEqual(JSON.stringify(state), before, 'A preview cannot unlock an imprint, train or cast');
  let checked = 0;
  for (const skill of data.SKILLS.filter(skill => skill.resourceCost)) {
    const modifiers = data.SKILL_MODIFIERS.filter(m => m.skillId === skill.id);
    const party = data.ADVANCED_CLASSES[skill.owner]?.partySkillId === skill.id;
    for (const modifier of modifiers.length ? modifiers : [null]) {
      for (let rank = 1; rank <= skill.maxRank; rank++) {
        for (const reduction of [0, 1, 2, 5, 10, 20, 35]) {
          stats.resourceCostReductionPercent = reduction;
          const cost = engine.getRuntimeSkillResourceCost(skill, rank, modifier, stats);
          const timing = engine.getSkillCastPreview(skill, rank, modifier);
          assert.strictEqual(timing.mpCost, cost);
          assert.strictEqual(timing.cooldown, Math.max(party ? 20 : 0.25, engine.getSkillCooldownDuration(skill, modifier, stats)));
          const label = ui.getSkillSnapshotParts(skill, rank, modifier).join(' · ');
          assert(label.includes('MP ' + cost + ' · CD '), skill.id + ' ' + label);
          if (timing.lines > 1) assert(label.includes(timing.lines + ' lines'));
          checked++;
        }
      }
    }
  }
  assert.strictEqual(checked, 6965);
  stats.resourceCostReductionPercent = 5;
  const release = data.SKILLS.find(skill => skill.id === 'mage_energy_release');
  assert.strictEqual(engine.getSkillCastPreview(release, 5).mpCost, 53);
  state.mapId = 'endlessRift';
  state.rift.mutationIds = ['volatile'];
  const priorRift = state.rift;
  assert.strictEqual(engine.getSkillCastPreview(release, 5).mpCost, 57);
  assert.strictEqual(state.rift, priorRift);
  state.mapId = 'starfallCrossing';
  stats.resourceCostReductionPercent = 0;
  const rune = choicesByClass.get('runeMage');
  const mark = rune.signatureSkill;
  const paid = engine.getSkillCastPreview(mark, 20, rune.rift);
  assert.strictEqual(paid.mpCost, 4);
  assert.strictEqual(engine.getSkillCastPreview(mark, 20, rune.baseline).mpCost, 3);
  const player = state.player;
  engine.effects.push({ type: 'field', runeField: true, ttl: 2, r: 220, x: player.x, y: player.y + player.h });
  assert(engine.getSkillCastPreview(mark, 20, rune.rift).cooldown < paid.cooldown);
  engine.effects.length = 0;
  assert.strictEqual(engine.getSkillCastPreview(mark, 20, rune.rift).cooldown, paid.cooldown);
}

checkCastPreviews();

function measureSummedRuntimeLines(modifier) {
  const choice = choicesByClass.get('stormMage');
  const engine = createAdvancedEngine('stormMage');
  let total = 0;
  let lineCalls = 0;
  engine.getSkillModifierForSkill = () => modifier;
  engine.getStats = () => ({ skillEffectPercent: 0 });
  engine.rollDamageResult = (amount) => ({ amount, critical: false });
  engine.damageEnemy = (enemy, amount) => {
    total += amount;
    lineCalls += 1;
  };
  engine.pushSkillImpactEffect = () => {};
  engine.applySkillHitEffects = () => {};
  engine.applySkillModifierHitEffects = () => {};
  engine.applyBossBreakProgress = () => {};
  engine.damageEnemyWithSkillLines({ x: 0, y: 0, w: 40, h: 40, uid: 'line-test' }, 100, choice.signatureSkill);
  return { total, lineCalls };
}

const conductorLines = measureSummedRuntimeLines(choicesByClass.get('stormMage').baseline);
const stormglassLines = measureSummedRuntimeLines(choicesByClass.get('stormMage').rift);
assert.strictEqual(conductorLines.lineCalls, 4, 'Conductor should retain its authored fourth presentation line');
assert.strictEqual(stormglassLines.lineCalls, 3, 'Stormglass should trade the presentation line for a heavier direct hit');
assert(Math.abs(conductorLines.total - 58) < 0.0001, 'extra lines should divide, rather than multiply, the same runtime damage total');
assert(Math.abs(stormglassLines.total - 58 * 1.035) < 0.0001, 'Stormglass runtime damage should apply its measured 3.5% tradeoff');

console.log('Project Starfall Rift Imprints tests passed.');
