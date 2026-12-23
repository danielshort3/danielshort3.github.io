'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');

function createProgressionEngine(level, base = 'fighter') {
  const engine = createProjectStarfallEngine(null, data);
  assert.strictEqual(engine.chooseClass(base), true, 'the test character should initialize');
  engine.state.player.level = level;
  engine.state.progress.activeQuestId = '';
  engine.state.progress.completedQuestIds = ['first_steps', 'field_scout'];
  engine.state.progress.claimedQuestIds = ['first_steps', 'field_scout'];
  return engine;
}

function placeAtQuestNpc(engine, npcId) {
  const npc = engine.getQuestNpcById(npcId);
  assert(npc, `${npcId} should exist on the current map`);
  engine.state.player.x = npc.x;
  engine.state.player.y = npc.y;
  return npc;
}

{
  const quest = data.QUESTS.find((item) => item.id === 'emberjaw_lair');
  const room = data.DUNGEONS.find((item) => item.id === quest.id);
  const hero = createProgressionEngine(25);
  const progress = hero.getProgressState();
  progress.completedTrials.guardian = true;
  progress.completedQuestIds.push('trial_ready');
  assert.match(hero.getQuestAvailability(quest.id).lockedReason, /Claim Ready for Advancement/);
  progress.claimedQuestIds.push('trial_ready');
  assert(hero.changeMap('cinderHollow'));
  placeAtQuestNpc(hero, 'cinder_pathfinder');
  assert(hero.acceptQuestFromNpc('cinder_pathfinder', quest.id));
  assert(!hero.startDungeon(room.id));
  const blocked = hero.getQuestGuidanceSnapshot();
  assert.strictEqual(blocked.lockedReason, hero.getDungeonStartBlockReason(room));
  assert.match(blocked.hint, /advanced class/);
  assert(!blocked.navigationTarget, 'unavailable dungeons should not guide toward field kills');
  assert(hero.chooseAdvancedClass('guardian'));
  const ready = hero.getQuestGuidanceSnapshot();
  assert.match(ready.lockedReason, /Route kills 0\/30/);
  assert(ready.navigationTarget && ready.routeGoal, 'the field gate still has a requirement');
  assert(hero.startDungeon(quest.id), 'direct dungeon entry needs level and advancement only');

  const early = createProgressionEngine(24);
  early.state.progress.completedTrials.guardian = true;
  assert.match(early.getDungeonStartBlockReason(room), /Level 25/);
  assert(!early.chooseAdvancedClass('guardian'));
  early.state.player.level = 25;
  assert(early.chooseAdvancedClass('guardian'));
  assert(early.startDungeon(room.id), 'the quest is optional for entry');
  assert(early.completeDungeon(room));
  early.state.progress.completedQuestIds.push('trial_ready');
  early.state.progress.claimedQuestIds.push('trial_ready');
  const restored = createProgressionEngine(25);
  assert(restored.restore(early.serialize()));
  assert(restored.startQuest(quest.id));
  assert(restored.getQuestSummary(quest).claimable, 'earlier clear still counts');
  assert(!/vertical slice/i.test(quest.title));
  assert(/Ready for Advancement/.test(quest.summary) && /Level 25/.test(quest.summary) &&
    /advanced class/.test(quest.summary) && !/first dungeon/i.test(quest.summary));
}

const advancementQuest = data.QUESTS.find((quest) => quest.id === 'trial_ready');
assert(advancementQuest, 'Ready for Advancement should exist');
assert.strictEqual(advancementQuest.requiredLevel, 20,
  'Ready for Advancement should be unavailable before the trial level');

const gatedEngine = createProgressionEngine(1);
for (let level = 1; level < 20; level += 1) {
  gatedEngine.state.player.level = level;
  const availability = gatedEngine.getQuestAvailability('trial_ready');
  assert.strictEqual(availability.available, false, `level ${level} should not unlock the advancement quest`);
  assert.strictEqual(availability.locked, true, `level ${level} should report the advancement quest as locked`);
  assert.strictEqual(availability.lockedReason, 'Reach Level 20 first.');
  assert.strictEqual(gatedEngine.startQuest('trial_ready'), false,
    `level ${level} should not start an unavailable advancement quest`);
  assert.strictEqual(gatedEngine.state.progress.activeQuestId, '',
    `level ${level} should leave the active quest slot open`);
}
placeAtQuestNpc(gatedEngine, 'crossing_class_master');
assert.strictEqual(gatedEngine.acceptQuestFromNpc('crossing_class_master', 'trial_ready'), false,
  'the Class Master should not accept the advancement quest below level 20');
assert.strictEqual(gatedEngine.state.progress.activeQuestId, '');

const levelTwentyEngine = createProgressionEngine(20);
placeAtQuestNpc(levelTwentyEngine, 'crossing_class_master');
assert.strictEqual(levelTwentyEngine.getQuestAvailability('trial_ready').available, true,
  'level 20 should unlock the advancement quest');
assert.strictEqual(levelTwentyEngine.acceptQuestFromNpc('crossing_class_master', 'trial_ready'), true,
  'the Class Master should accept the advancement quest at level 20');
assert.strictEqual(levelTwentyEngine.state.progress.activeQuestId, 'trial_ready');
assert(!levelTwentyEngine.state.progress.activeTrialId);
assert.strictEqual(levelTwentyEngine.getTrialInstanceSnapshot().active, false);
assert.strictEqual(levelTwentyEngine.state.session.questTab, 'trials');

for (const base of Object.keys(data.BASE_CLASSES)) {
  const engine = createProgressionEngine(20, base);
  placeAtQuestNpc(engine, 'crossing_class_master');
  engine.ensureRuntimeState();
  const progress = engine.state.progress;
  const trials = data.CLASS_TRIALS.filter(t => t.baseClass === base);
  assert.strictEqual(trials.length, 3);
  const before = JSON.stringify([engine.state.player, engine.state.skills, progress.trialProgress]);
  assert(engine.acceptQuestFromNpc('crossing_class_master', 'trial_ready'));
  assert.strictEqual(JSON.stringify([engine.state.player, engine.state.skills, engine.state.progress.trialProgress]), before);
  assert(!engine.getTrialInstanceSnapshot().active);
  assert(engine.startClassTrial(trials[2].id));
  assert.strictEqual(engine.getTrialInstanceSnapshot().active, true);
  assert.strictEqual(engine.state.progress.activeTrialId, trials[2].id);
  assert(!engine.state.player.advancedClassId);
}

const legacySource = createProgressionEngine(8);
legacySource.state.progress.activeQuestId = 'trial_ready';
legacySource.state.progress.questProgress = {
  trial_ready: {
    objectiveValues: { reach_20: 8, complete_trial: 0 },
    completedAt: 0
  },
  greenroot_samples: {
    objectiveValues: { defeat_glassbacks: 2, collect_star_glass: 1 },
    completedAt: 0
  }
};
legacySource.state.session.questGuide = { type: 'quest', id: 'trial_ready' };
const legacyPayload = legacySource.serialize();
const legacyCompleted = legacyPayload.state.progress.completedQuestIds.slice();
const legacyClaimed = legacyPayload.state.progress.claimedQuestIds.slice();
const legacyQuestProgress = JSON.parse(JSON.stringify(legacyPayload.state.progress.questProgress));

const migratedEngine = createProjectStarfallEngine(null, data);
assert.strictEqual(migratedEngine.restore(legacyPayload), true, 'the legacy save should restore');
assert.strictEqual(migratedEngine.state.progress.activeQuestId, '',
  'an under-level legacy advancement quest should return to its locked-at-20 state');
assert.deepStrictEqual(migratedEngine.state.progress.completedQuestIds, legacyCompleted,
  'legacy completed quest records should be preserved');
assert.deepStrictEqual(migratedEngine.state.progress.claimedQuestIds, legacyClaimed,
  'legacy claimed quest records should be preserved');
Object.entries(legacyQuestProgress).forEach(([questId, entry]) => {
  assert.deepStrictEqual(migratedEngine.state.progress.questProgress[questId], entry,
    `${questId} legacy objective progress should be preserved`);
});
assert.strictEqual(migratedEngine.getQuestAvailability('trial_ready').lockedReason, 'Reach Level 20 first.');
assert.strictEqual(migratedEngine.getQuestAvailability('greenroot_samples').available, true,
  'repairing the invalid active quest should unblock eligible regional quests');
migratedEngine.state.player.level = 20;
assert.strictEqual(migratedEngine.getQuestAvailability('trial_ready').available, true,
  'the repaired legacy quest should become normally available at level 20');
assert.strictEqual(migratedEngine.state.progress.activeQuestId, '',
  'reaching level 20 should not silently reactivate or auto-claim the repaired quest');

const handoffEngine = createProjectStarfallEngine(null, data);
assert.strictEqual(handoffEngine.chooseClass('fighter'), true);
assert.strictEqual(handoffEngine.travelToMap('greenrootMeadow'), true,
  'Starfall Verge should be reachable for the first quest handoff');
handoffEngine.state.progress.activeQuestId = '';
handoffEngine.state.progress.completedQuestIds = ['first_steps'];
handoffEngine.state.progress.claimedQuestIds = [];
placeAtQuestNpc(handoffEngine, 'greenroot_guide');
const quote = handoffEngine.getQuestNpcPrompt('greenroot_guide', 'claim', 'first_steps');
assert.strictEqual(quote.earnedSummary, '1 Stat Upgrade Point');
assert(!quote.rewardSummary.includes('Stat Upgrade Point') && quote.rewardSummary.includes('coins'));
assert.strictEqual(handoffEngine.getStatUpgradeSnapshot().budget.quests, 1);
assert.strictEqual(handoffEngine.claimQuestReward('first_steps'), true,
  'First Expedition should award its completed reward');
assert.strictEqual(handoffEngine.getStatUpgradeSnapshot().budget.quests, 1);
assert.deepStrictEqual(handoffEngine.state.session.questGuide, { type: 'quest', id: 'greenroot_samples' },
  'claiming First Expedition should pin the immediately actionable Verge follow-up');

const guidance = handoffEngine.getQuestGuidanceSnapshot();
assert.strictEqual(guidance.active, true);
assert.strictEqual(guidance.targetType, 'quest');
assert.strictEqual(guidance.targetId, 'greenroot_samples');
assert.strictEqual(guidance.objectiveType, 'talk',
  'an unaccepted quest should guide the player to its quest giver');
assert.strictEqual(guidance.targetNpcId, 'greenroot_guide');
assert.strictEqual(guidance.recommendedMapId, 'greenrootMeadow');
assert(guidance.navigationTarget && guidance.navigationTarget.kind === 'npc',
  'the handoff should resolve to a real NPC navigation target');

const handoffPayload = handoffEngine.serialize();
const restoredHandoffEngine = createProjectStarfallEngine(null, data);
assert.strictEqual(restoredHandoffEngine.restore(handoffPayload), true,
  'the corrected handoff save should restore');
assert.deepStrictEqual(restoredHandoffEngine.state.session.questGuide, { type: 'quest', id: 'greenroot_samples' },
  'the actionable handoff should persist through save and restore');
const restoredGuidance = restoredHandoffEngine.getQuestGuidanceSnapshot();
assert.strictEqual(restoredGuidance.targetNpcId, 'greenroot_guide');
assert.strictEqual(restoredGuidance.recommendedMapId, 'greenrootMeadow');
assert(restoredGuidance.navigationTarget && restoredGuidance.navigationTarget.kind === 'npc',
  'restored guidance should still resolve to the quest giver');

const fieldScoutEngine = createProjectStarfallEngine(null, data);
assert.strictEqual(fieldScoutEngine.chooseClass('fighter'), true);
assert.strictEqual(fieldScoutEngine.changeMap('thornpathThicket'), true,
  'the regression character should stand beside the Thornpath quest giver');
fieldScoutEngine.state.player.level = 8;
fieldScoutEngine.state.progress.activeQuestId = '';
fieldScoutEngine.state.progress.completedQuestIds = ['first_steps', 'field_scout'];
fieldScoutEngine.state.progress.claimedQuestIds = ['first_steps'];
const fieldScoutToasts = [];
fieldScoutEngine.setToastHandler((message) => {
  fieldScoutToasts.push(typeof message === 'string' ? message : message && message.message || '');
});
assert.strictEqual(fieldScoutEngine.claimQuestReward('field_scout'), true,
  'the level-8 field scout reward should be claimable');
assert.strictEqual(fieldScoutEngine.getQuestAvailability('trial_ready').lockedReason, 'Reach Level 20 first.',
  'the advancement quest should remain locked after the level-8 field scout claim');
assert(!fieldScoutToasts.some((message) => message.includes('Ready for Advancement is available')),
  'the reward toast should not advertise a locked advancement quest');
assert(fieldScoutToasts.some((message) => message.includes('Courier to the Ridge is available from Thornpath Scout.')),
  'the reward toast should advertise the live regional handoff');
assert.deepStrictEqual(fieldScoutEngine.state.session.questGuide, { type: 'quest', id: 'ridge_courier' },
  'the level-8 handoff should pin an available regional quest');
const fieldScoutGuidance = fieldScoutEngine.getQuestGuidanceSnapshot();
assert.strictEqual(fieldScoutGuidance.active, true);
assert.strictEqual(fieldScoutGuidance.targetId, 'ridge_courier');
assert.strictEqual(fieldScoutGuidance.objectiveType, 'talk');
assert.strictEqual(fieldScoutGuidance.targetNpcId, 'thornpath_scout');
assert.strictEqual(fieldScoutGuidance.recommendedMapId, 'thornpathThicket');
assert(fieldScoutGuidance.navigationTarget && fieldScoutGuidance.navigationTarget.kind === 'npc',
  'the field scout handoff should resolve to the real Thornpath Scout NPC');

function proofQuest(questId, classId = 'fighter') {
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass(classId);
  engine.state.player.level = 105;
  const progress = engine.state.progress;
  const quest = data.QUESTS.find(q => q.id === questId);
  progress.activeQuestId = '';
  progress.claimedQuestIds = [...new Set(['first_steps', ...engine.getQuestRequiredIds(quest)])];
  progress.completedQuestIds = progress.claimedQuestIds.slice();
  assert(engine.startQuest(questId), questId);
  return engine;
}

function checkQuestProof() {
  const stories = data.QUESTS.filter(quest => quest.objectives.some(goal => goal.materialId));
  assert.strictEqual(stories.length, 11);
  const value = (engine, quest) => engine.getQuestSummary(quest).objectives.find(goal => goal.materialId).value;
  const settle = drop => Object.assign(drop, { airborne: false, settledAt: 1 });
  for (const [id, key, quantity] of [['ridge_cleanup', 'upgradeDust', 431], ['ridge_cleanup', 'upgradeDust', 2],
    ['stormbreak_rods', 'cubeFragment', 2], ['rift_watch', 'refinementCore', 1]]) {
    const engine = proofQuest(id);
    engine.state.materials[key] = quantity;
    const points = engine.getStatUpgradeQuestBudget();
    const runner = () => engine.state.accomplishments.accomplishmentProgress.material_runner?.objectiveValues.upgrade_dust_50 || 0;
    engine.recordCombatLootPickup = () => assert.fail('Reclaiming a player drop is not a new pickup');
    assert(engine.dropInventoryMaterial(key, quantity));
    const drop = settle(engine.state.lootDrops.at(-1));
    assert(drop.playerDropped && engine.lootItem(drop.uid));
    assert.strictEqual(engine.state.materials[key], quantity);
    assert.strictEqual(value(engine, engine.getActiveQuest()), 0);
    assert.strictEqual(runner(), 0);
    assert.strictEqual(engine.getStatUpgradeQuestBudget(), points);
  }
  for (const quest of stories) {
    const proof = quest.objectives.find(goal => goal.materialId);
    const hunts = quest.objectives.filter(goal => goal.type === 'defeat');
    for (const classId of ['fighter', 'mage']) {
      const engine = proofQuest(quest.id, classId);
      assert(engine.changeMap(hunts[0].mapId));
      if (classId === 'mage') engine.state.materials[proof.materialId] = 999;
      const before = engine.state.materials[proof.materialId];
      engine.generateMonsterLootDrops = () => ({ items: [], rollCount: 0 });
      for (const goal of hunts) {
        for (let n = 0; n < goal.count; n++) {
          const foe = engine.createEnemy(data.ENEMIES.find(enemy => enemy.id === goal.enemyId), engine.chooseSpawnPoint(0));
          if (classId === 'mage') engine.damageEnemy(foe, 9999999, 'partyAI', { attackerKind: 'party', attackerId: 'test-ally' });
          else engine.defeatEnemy(foe);
          assert(foe.defeatedAt);
          engine.defeatEnemy(foe);
        }
      }
      assert.strictEqual(value(engine, quest), proof.count, quest.id);
      assert.strictEqual(engine.state.materials[proof.materialId], before, 'proof must never mint crafting items');
      const next = createProjectStarfallEngine(null, data);
      assert(next.restore(engine.serialize()));
      assert.strictEqual(value(next, quest), proof.count);
    }
  }
  const rods = stories.find(q => q.id === 'stormbreak_rods');
  for (const mode of ['leave', 'manual', 'pet', 'full']) {
    const engine = proofQuest(rods.id);
    if (mode === 'full') engine.state.materials.cubeFragment = engine.getStackableInventoryAddCapacity('etc', 'cubeFragment');
    const drop = settle(engine.dropLootItem({
      kind: 'material', materialId: 'cubeFragment', uid: 'shard', id: 'cube_fragment', name: 'Shard', quantity: 1
    }, { id: 'voidMote', x: 240, y: 230, w: 50, h: 36 }));
    assert.strictEqual(value(engine, rods), 1, mode);
    if (mode !== 'leave') assert.strictEqual(engine.lootItem(drop.uid, { source: mode }), mode !== 'full');
    const saved = createProjectStarfallEngine(null, data);
    assert(saved.restore(engine.serialize()));
    assert.strictEqual(value(saved, rods), 1);
    if (mode === 'leave') assert(saved.lootItem(drop.uid));
    assert.strictEqual(value(saved, rods), 1, 'manual or pet collection must not count a fresh drop twice');
  }
  const legacy = proofQuest('ridge_cleanup');
  legacy.state.progress.questProgress.ridge_cleanup.objectiveValues = {
    defeat_cutters: 6, defeat_throwers: 4, recover_upgrade_dust: 1
  };
  const resumed = createProjectStarfallEngine(null, data);
  assert(resumed.restore(legacy.serialize()));
  assert.strictEqual(value(resumed, resumed.getActiveQuest()), 1);
  assert(resumed.changeMap('banditRidgeCamp'));
  resumed.generateMonsterLootDrops = () => ({ items: [], rollCount: 0 });
  resumed.defeatEnemy(resumed.createEnemy(data.ENEMIES.find(enemy => enemy.id === 'banditThrower'), resumed.chooseSpawnPoint(0)));
  assert(resumed.state.progress.completedQuestIds.includes('ridge_cleanup'));
  assert(resumed.claimQuestReward('ridge_cleanup'));
  const budget = resumed.getStatUpgradeQuestBudget();
  assert(!resumed.claimQuestReward('ridge_cleanup'));
  assert.strictEqual(resumed.getStatUpgradeQuestBudget(), budget);

  const watch = proofQuest('rift_watch');
  const story = watch.getActiveQuest();
  const sanctum = data.DUNGEONS.find(d => d.id === 'rimewarden_sanctum');
  watch.state.player.advancedClassId = 'guardian';
  assert(watch.startDungeon(sanctum.id));
  assert(watch.completeDungeon(sanctum));
  assert.strictEqual(value(watch, story), 1, 'fresh Sanctum win also counts');
  const waiting = proofQuest('rustcoil_reclamation');
  assert(waiting.startClassTrial('guardian_trial'), 'a stalled story cannot block a trial');
}

checkQuestProof();
{
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass('archer');
  engine.changeMap('greenrootMeadow');
  const { state } = engine;
  const guide = () => engine.getQuestGuidanceSnapshot();
  state.progress.questProgress.first_steps.objectiveValues = { travel_greenroot: 1, defeat_glassbacks_intro: 3 };
  const drop = engine.dropLootItem({ name: 'Sample', uid: 'guide_sample', materialId: 'starGlassChip', quantity: 1 }, engine.enemies[0]);
  engine.questGuidanceSnapshotCache = null;
  assert.strictEqual(guide().navigationTarget.kind, 'loot');
  drop.playerDropped = true;
  engine.invalidateLootDropCaches();
  assert.strictEqual(guide().navigationTarget.kind, 'enemy');
  assert(engine.startMapKillQuest(state.mapId));
  assert.strictEqual(guide().targetId, 'first_steps');
  assert(engine.setQuestGuideTarget('mapKill', state.mapId));
  const restored = createProjectStarfallEngine(null, data);
  assert(restored.restore(engine.serialize()));
  assert(restored.getQuestGuidanceSnapshot().pinned);
  assert(restored.setQuestGuideTarget('mapKill', state.mapId, { toggle: true }));
  assert.strictEqual(restored.getQuestGuidanceSnapshot().targetId, 'first_steps');
  state.routeProgress.forest.killsByMap.greenrootMeadow = 17;
  assert(restored.completeQuest(data.QUESTS.find(q => q.id === 'first_steps')));
  assert.strictEqual(restored.getQuestGuidanceSnapshot().navigationTarget.kind, 'npc');
  assert(restored.claimQuestReward('first_steps'));
  assert(restored.startQuest('greenroot_samples'));
  restored.state.routeProgress.forest.killsByMap.greenrootMeadow = 17;
  assert(restored.completeQuest(data.QUESTS.find(q => q.id === 'greenroot_samples')));
  assert(restored.claimQuestReward('greenroot_samples'));
  const gate = restored.getQuestGuidanceSnapshot();
  assert.strictEqual(gate.targetId, 'field_scout');
  assert.match(gate.lockedReason, /Route kills 17\/18/);
  assert.strictEqual(gate.navigationTarget.kind, 'enemy');
  restored.recordRouteDefeat(restored.enemies[0]);
  assert.strictEqual(restored.getQuestGuidanceSnapshot().navigationTarget.destinationMapId, 'thornpathThicket');
}
{
  const engine = createProgressionEngine(100);
  const { state } = engine;
  state.player.advancedClassId = 'berserker';
  const { getCampaignMapIds } = require('../../js/games/project-starfall/engine/world-map.js');
  const places = getCampaignMapIds(data);
  const stories = data.QUESTS.filter(q => places.has(engine.getQuestOwnerForQuest(q.id).mapId));
  const echoes = data.QUESTS.filter(q => !stories.includes(q));
  assert.strictEqual(stories.length, 27);
  assert.strictEqual(echoes.length, 8);
  const watch = stories.find(q => q.id === 'rift_watch');
  const prior = stories.filter(q => q !== watch).map(q => q.id);
  state.progress.completedQuestIds = prior.slice();
  state.progress.claimedQuestIds = prior.slice();
  assert(engine.changeMap('eclipseFrontier'));
  assert.strictEqual(engine.getQuestGuidanceSnapshot().targetId, watch.id);
  for (const from of ['eclipseFrontier', 'endlessRift']) {
    assert(engine.changeMap(from));
    const atlas = engine.getWorldMapSnapshot();
    for (const q of echoes) {
      const mapId = engine.getQuestOwnerForQuest(q.id).mapId;
      const node = atlas.nodes.find(n => n.mapId === mapId);
      assert(node.unavailable && node.locked && !node.available && node.lockedReason);
      assert(!engine.getQuestAvailability(q.id).available);
      assert(!engine.setWorldMapGuideTarget(mapId));
      assert(!engine.setQuestGuideTarget('quest', q.id));
    }
  }
  assert(engine.startQuest(watch.id));
  const live = engine.enemies;
  engine.enemies = live.filter(actor => actor.id !== 'riftAberration');
  const spawn = engine.getQuestGuidanceSnapshot().navigationTarget;
  assert.strictEqual(spawn.kind, 'spawn');
  assert.strictEqual(spawn.label, 'Optional Rift Surge');
  engine.enemies = live;
  assert(engine.completeQuest(watch));
  assert.strictEqual(engine.getQuestGuidanceSnapshot().navigationTarget.kind, 'npc');
  assert(engine.usePortal('rift_eclipse'));
  assert(engine.changeMap('starfallCrossing'));
  const restored = createProjectStarfallEngine(null, data);
  assert(restored.restore(engine.serialize()));
  const guide = restored.getQuestGuidanceSnapshot();
  assert.strictEqual(guide.targetNpcName, 'Rift Watcher');
  assert.match(guide.hint, /timed/);
  assert.strictEqual(guide.navigationTarget.destinationMapId, 'greenrootMeadow');
  assert(engine.changeMap('endlessRift'));
  assert(engine.claimQuestReward(watch.id));
  assert(!engine.claimQuestReward(watch.id));
  assert(!engine.getQuestGuidanceSnapshot().active);
  assert.strictEqual(engine.getProgressSnapshot().availableQuests.length, 0);
  assert(!engine.getAccomplishmentSnapshot().accomplishments.some(entry => entry.id === 'horizon_cartographer'));
  assert(restored.restore(engine.serialize()));
  assert(!restored.getQuestGuidanceSnapshot().active);
  assert.strictEqual(restored.getProgressSnapshot().claimedQuestIds.length, 27);
}
for (const dungeon of data.DUNGEONS) {
  const engine = createProgressionEngine(61);
  const { state } = engine;
  const origin = data.MAPS.find(map => map.portals.some(portal => portal.dungeonId === dungeon.id));
  assert(engine.changeMap(origin.id));
  const gate = engine.runtime.portals.find(portal => portal.dungeonId === dungeon.id);
  assert(engine.getPortalBlockReason(gate));
  state.player.advancedClassId = 'berserker';
  assert(engine.getPortalBlockReason(gate));
  assert(!engine.getDungeonSummary(dungeon).lockedReason);
  state.dungeons.completedDungeonIds.push(dungeon.id);
  state.dungeons.completionCounts[dungeon.id] = 21;
  const atlas = engine.getWorldMapSnapshot().nodes.find(node => node.id === dungeon.mapId);
  assert(!atlas.locked && atlas.completed);
  assert(engine.usePortal(gate.id));
  assert.strictEqual(state.mapId, dungeon.mapId);
  assert(engine.usePortal(engine.runtime.portals.find(portal => portal.returnPortal).id));
  assert(engine.startDungeon(dungeon.id));
}
console.log('Project Starfall story pins, entrances, replay and quest handoffs passed.');
