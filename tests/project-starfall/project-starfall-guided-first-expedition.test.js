'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');

const steps = data.ONBOARDING_STEPS;
assert.strictEqual(steps.length, 6, 'the first expedition guide should contain six focused beats');
assert.strictEqual(new Set(steps.map((step) => step.id)).size, steps.length,
  'first expedition guide step ids should be unique');
assert.deepStrictEqual(steps.map((step) => step.event), [
  'move',
  'attack',
  'travel',
  'defeat',
  'loot',
  'questClaim'
]);

const travelStep = steps.find((step) => step.id === 'travel_greenroot');
const defeatStep = steps.find((step) => step.id === 'defeat_enemy');
const lootStep = steps.find((step) => step.id === 'loot_drop');
const claimStep = steps.find((step) => step.id === 'claim_first_steps');
{
  const game = createProjectStarfallEngine(null, data);
  game.chooseClass('fighter');
  const ui = Object.create(ProjectStarfallUi.prototype);
  const player = game.state.player;
  const gate = game.runtime.portals.find(portal => portal.destinationMapId === travelStep.mapId);
  ui.snapshot = { state: game.state, portals: [gate] };
  ui.getPrimaryKeyLabel = id => ({ moveDown: 'Down', jump: 'C', moveUp: 'Up' })[id];
  ui.usesTouchControls = () => false;
  assert.match(ui.getGuideInstruction(travelStep), /Go right/);
  player.x = gate.x + (gate.w - player.w) / 2;
  player.y = game.runtime.platforms[5].y - player.h;
  player.grounded = true;
  assert.match(ui.getGuideInstruction(travelStep), /Hold Down and press C/);
  ui.usesTouchControls = () => true;
  assert.match(ui.getGuideInstruction(travelStep), /Hold Down and tap Jump/);
  const hint = {};
  ui.elements = { touchControls: {
    querySelector: selector => selector === '[data-starfall-touch-hint]' ? hint : null,
    querySelectorAll: () => []
  } };
  ui.snapshot.onboarding = { nextStep: travelStep };
  ui.syncTouchControlState(ui.snapshot);
  assert.match(hint.textContent, /Hold Down and tap Jump/);
  player.y = gate.y + gate.h - player.h;
  game.updateActiveStation();
  ui.syncTouchControlState(ui.snapshot);
  assert.match(hint.textContent, /Tap Up to travel/, 'same step, new position, updated touch instruction');
  game.changeMap(travelStep.mapId, { silent: true });
  player.grounded = true;
  player.y = game.runtime.platforms[0].y - player.h;
  ui.snapshot.questGuidance = { navigationTarget: { active: true, kind: 'enemy', onCurrentMap: true, x: player.x + 100, y: player.y - 12 } };
  assert.match(ui.getGuideInstruction(defeatStep), /Tap Jump/);
  ui.usesTouchControls = () => false;
  assert.match(ui.getGuideInstruction(defeatStep), /Press C/);
  player.y = game.runtime.platforms[1].y - player.h;
  assert.doesNotMatch(ui.getGuideInstruction(defeatStep), /reach the ledge/);
}
for (const id of ['fighter', 'mage', 'archer']) {
  const game = createProjectStarfallEngine(null, data);
  game.chooseClass(id);
  const skill = data.SKILLS.find(move => game.state.skills[move.id] > 0);
  const cost = game.getSkillCastPreview(skill, game.state.skills[skill.id]).mpCost;
  const ui = Object.create(ProjectStarfallUi.prototype);
  ui.engine = game;
  ui.snapshot = { state: game.state };
  ui.usesTouchControls = () => false;
  ui.getPrimaryKeyLabel = key => key === 'attack' ? 'T' : '1';
  const hint = (progress = 0) => ui.getGuideInstruction({ ...defeatStep, progress });
  game.state.player.mp = cost - 1;
  assert.match(hint(), /T saves MP/);
  game.state.player.mp = cost;
  assert.ok(hint().includes(skill.name));
  assert.match(hint(1), /T saves MP/);
  assert.ok(hint(2).includes(skill.name));
  ui.getPrimaryKeyLabel = () => 'Unbound';
  assert.match(hint(), /Bind Attack/);
  ui.usesTouchControls = () => true;
  ui.getTouchControlSkillActions = () => [{ id: 'skill:' + skill.id }];
  assert.ok(hint().includes(skill.name));
  game.state.player.mp = 0;
  assert.match(hint(), /Attack saves MP/);
}
assert.strictEqual(travelStep.mapId, 'greenrootMeadow', 'travel should require Starfall Verge');
assert.strictEqual(defeatStep.mapId, 'greenrootMeadow', 'the first defeat should happen in Starfall Verge');
assert.strictEqual(defeatStep.enemyId, 'glassback', 'the first defeat should require a Glassback');
assert.strictEqual(defeatStep.count, 3, 'the guided Glassback target should match the quest objective');
assert.strictEqual(lootStep.mapId, 'greenrootMeadow', 'the first field drop should come from Starfall Verge');
assert.strictEqual(claimStep.questId, 'first_steps', 'the report step should require the First Expedition claim');

const engine = createProjectStarfallEngine(null, data);
assert.strictEqual(engine.chooseClass('fighter'), true, 'a valid new character should be created');
assert.strictEqual(engine.state.progress.activeQuestId, 'first_steps',
  'a new character should automatically start First Expedition');
assert.deepStrictEqual(engine.state.session.questGuide, { type: 'quest', id: 'first_steps' },
  'First Expedition should be the pinned quest guidance target');

function expectNextStep(id) {
  const snapshot = engine.getOnboardingSnapshot();
  assert.strictEqual(snapshot.nextStep && snapshot.nextStep.id, id);
}

expectNextStep('learn_move');
assert.strictEqual(engine.recordOnboardingEvent('defeat', {
  enemyId: 'riftLantern',
  mapId: 'greenrootMeadow'
}, { silent: true }), false, 'another opening enemy should not satisfy the Glassback beat');
assert.strictEqual(engine.recordOnboardingEvent('travel', {
  mapId: 'thornpathThicket'
}, { silent: true }), false, 'travel to another map should not satisfy the Verge beat');
assert.strictEqual(engine.recordOnboardingEvent('loot', {
  mapId: 'starfallCrossing',
  kind: 'material'
}, { silent: true }), false, 'town inventory changes should not satisfy the field-drop beat');
assert.strictEqual(engine.recordOnboardingEvent('questClaim', {
  questId: 'field_scout'
}, { silent: true }), false, 'another quest claim should not satisfy the Quartermaster report');

assert.strictEqual(engine.recordOnboardingEvent('move', { input: 'right' }, { silent: true }), true);
expectNextStep('learn_attack');
assert.strictEqual(engine.recordOnboardingEvent('attack', { action: 'attack' }, { silent: true }), true);
expectNextStep('travel_greenroot');
assert.strictEqual(engine.recordOnboardingEvent('travel', { mapId: 'greenrootMeadow' }, { silent: true }), true);
expectNextStep('defeat_enemy');
assert.strictEqual(engine.recordOnboardingEvent('defeat', {
  enemyId: 'glassback',
  mapId: 'greenrootMeadow'
}, { silent: true }), true);
expectNextStep('defeat_enemy');
assert.strictEqual(engine.getOnboardingSnapshot().nextStep.progress, 1);
assert.strictEqual(engine.getOnboardingSnapshot().nextStep.goal, 3);
assert.strictEqual(engine.recordOnboardingEvent('defeat', {
  enemyId: 'glassback',
  mapId: 'greenrootMeadow'
}, { silent: true }), true);
expectNextStep('defeat_enemy');
assert.strictEqual(engine.getOnboardingSnapshot().nextStep.progress, 2);
assert.strictEqual(engine.recordOnboardingEvent('defeat', {
  enemyId: 'glassback',
  mapId: 'greenrootMeadow'
}, { silent: true }), true);
expectNextStep('loot_drop');
assert.strictEqual(engine.recordOnboardingEvent('loot', {
  mapId: 'greenrootMeadow',
  kind: 'material',
  materialId: 'starGlassChip'
}, { silent: true }), true);
expectNextStep('claim_first_steps');

engine.recordProgressEvent('travel', { mapId: 'greenrootMeadow' }, { noEmit: true });
for (let index = 0; index < 3; index += 1) {
  engine.recordProgressEvent('defeat', {
    enemyId: 'glassback',
    mapId: 'greenrootMeadow',
    count: 1
  }, { noEmit: true });
}
engine.recordProgressEvent('loot', {
  kind: 'material',
  materialId: 'starGlassChip',
  itemId: 'starGlassChip',
  mapId: 'greenrootMeadow',
  count: 1
}, { noEmit: true });
assert(engine.state.progress.completedQuestIds.includes('first_steps'),
  'normal travel, defeat, and loot events should complete First Expedition');

assert.strictEqual(engine.claimQuestReward('first_steps'), true,
  'the completed First Expedition reward should be claimable once');
const claimedCurrency = engine.state.player.currency;
assert.strictEqual(engine.getOnboardingSnapshot().nextStep, null,
  'claiming First Expedition should complete the final guide beat');
assert.strictEqual(engine.getOnboardingSnapshot().completeCount, 6);
assert.strictEqual(engine.claimQuestReward('first_steps'), false,
  'a duplicate First Expedition reward claim should remain blocked');
assert.strictEqual(engine.state.player.currency, claimedCurrency,
  'a blocked duplicate claim should not award currency again');
assert.strictEqual(engine.state.progress.claimedQuestIds.filter((id) => id === 'first_steps').length, 1,
  'First Expedition should have one claimed-reward record');

const legacyEngine = createProjectStarfallEngine(null, data);
legacyEngine.chooseClass('mage');
legacyEngine.state.onboarding = {
  hidden: true,
  completedIds: ['learn_move', 'open_worldmap']
};
legacyEngine.state.progress.activeQuestId = '';
legacyEngine.state.progress.completedQuestIds = ['first_steps'];
legacyEngine.state.progress.claimedQuestIds = ['first_steps'];
const legacySnapshot = legacyEngine.getOnboardingSnapshot();
assert.strictEqual(legacySnapshot.hidden, true, 'an existing hidden-guide preference should be preserved');
assert.strictEqual(legacySnapshot.completeCount, 6,
  'an existing First Expedition claim should backfill every new guide beat without another reward claim');
assert.deepStrictEqual(new Set(legacySnapshot.completedIds), new Set(steps.map((step) => step.id)),
  'claimed existing saves should not regress to movement or combat tutorial prompts');
assert.strictEqual(legacySnapshot.nextStep, null);
legacyEngine.state.onboarding.hidden = false;
assert.strictEqual(legacyEngine.getOnboardingSnapshot().contextStep, null,
  'existing saves should not be opted into new character tips');

assert.strictEqual(engine.getHudSnapshot().onboarding.contextStep.id, 'first_skill_rank');
const points = engine.state.player.skillPoints;
const mageSkill = data.SKILLS.find((skill) => skill.owner === 'mage' && !skill.prerequisites?.length);
assert.strictEqual(engine.rankSkill(mageSkill.id), false, 'a Fighter cannot rank a Mage skill');
assert.strictEqual(engine.state.player.skillPoints, points);
assert.strictEqual(engine.getHudSnapshot().onboarding.contextStep.id, 'first_skill_rank');
assert.strictEqual(engine.rankSkill('fighter_heavy_strike'), true);
assert.strictEqual(engine.getHudSnapshot().onboarding.contextStep, null,
  'do not suggest an equipment change until there is a usable item');
for (const [job, id] of [['fighter', 'copper_sword'], ['mage', 'birch_wand'], ['archer', 'simple_bow']]) {
  const next = createProjectStarfallEngine(null, data);
  assert(next.chooseClass(job));
  const state = next.state;
  Object.assign(state.player, { level: 2, currency: 215 });
  state.onboarding.pendingSkillTip = false;
  state.progress.claimedQuestIds.push('first_steps');
  const route = next.getRouteState().forest;
  route.killsByMap.greenrootMeadow = 17;
  assert.strictEqual(next.getOnboardingContextStep(), null);
  route.killsByMap.greenrootMeadow++;
  assert.strictEqual(next.getOnboardingContextStep().id, 'first_shop_comparison');
  const { vendor, entry } = next.getOpeningGearOffer();
  const offer = next.createShopEntrySnapshot(entry, vendor);
  assert.strictEqual(offer.item.id, id);
  assert.strictEqual(offer.cost, 215);
  assert(!next.canUseItem(offer.item));
  assert.strictEqual(state.player.currency, 215);
  state.player.currency = 164;
  assert.strictEqual(next.getOnboardingContextStep(), null);
  state.player.currency = 175;
  assert.strictEqual(next.getOpeningGearOffer().entry.itemId, 'stitched_vest');
  state.onboarding.hidden = true;
  assert.strictEqual(next.getOpeningGearOffer(), null);
}

const starter = engine.state.equipment.weapon;
const drop = engine.dropLootItem({ ...starter, uid: 'first_gear' }, engine.state.player);
drop.airborne = false;
drop.x = drop.landX;
drop.y = drop.landY;
assert.strictEqual(engine.lootItem(drop.uid), true);
assert.strictEqual(engine.lootItem(drop.uid), false, 'a field drop can only be collected once');
assert.strictEqual(engine.getHudSnapshot().onboarding.contextStep.id, 'first_gear_change');
assert.strictEqual(engine.equipItem('first_gear'), true);
assert.strictEqual(engine.state.equipment.weapon.uid, 'first_gear');
assert.strictEqual(engine.state.inventory.filter((item) => item.uid === starter.uid).length, 1);
assert.strictEqual(engine.getHudSnapshot().onboarding.contextStep, null);
const restored = createProjectStarfallEngine(null, data);
restored.restore(engine.serialize());
assert.strictEqual(restored.getOnboardingSnapshot().contextStep, null,
  'completed tips stay dismissed when the starter weapon is still in the bag');
assert.strictEqual(restored.getOnboardingSnapshot().total, 6);

const early = createProjectStarfallEngine(null, data);
early.chooseClass('fighter');
assert.strictEqual(early.getOnboardingSnapshot().contextStep, null);
assert.strictEqual(early.rankSkill('fighter_heavy_strike'), true);
const earlyStarter = early.state.equipment.weapon;
assert.strictEqual(early.unequipItem(earlyStarter.uid), true);
assert.strictEqual(early.equipItem(earlyStarter.uid), true);
early.state.inventory.push({ ...earlyStarter, uid: 'extra_gear' });
early.state.progress.claimedQuestIds.push('first_steps');
assert.strictEqual(early.getOnboardingSnapshot().contextStep, null,
  'players who already ranked and equipped before reporting need neither tip');

console.log('Project Starfall guided First Expedition tests passed.');
