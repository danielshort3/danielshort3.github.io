'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');

const ui = Object.create(ProjectStarfallUi.prototype);
for (const key of ['isCommandOpen', 'isModalOpen', 'questPrompt', 'itemContextMenu',
  'upgradePromptOpen', 'potentialPromptOpen', 'shardCraftPromptOpen', 'gearPickerContext']) {
  ui[key] = true;
  assert.equal(ui.isGameInputBlocked(), false, key + ' keeps the controls live');
  ui[key] = null;
}
ui.openWindows = ['inventory', 'skills'];
ui.isModalOpen = true;
assert.equal(ui.isGameInputBlocked(), false, 'stacked windows do not own movement keys');
for (const key of ['confirmPrompt', 'adminNumberPrompt', 'dropQuantityPrompt', 'rebindingAction', 'practiceArena']) {
  ui[key] = true;
  assert.equal(ui.isGameInputBlocked(), true, key + ' owns input without stopping the world');
  ui[key] = null;
}
ui.openWindows = [];
ui.isModalOpen = false;
for (const fps of [30, 60, 120, 240]) {
  const engine = createProjectStarfallEngine(null, data);
  const player = engine.state.player;
  Object.assign(player, {
    attackTimer: 10, partyTimer: 30, animationStartedAt: 8,
    skillCooldowns: { spell: 30 }, buffs: { shield: 15 },
    activeSkillObjects: [{ armedAt: 9, expiresAt: 14 }]
  });
  engine.pendingPlayerAttack = { releaseAt: 10 };
  engine.enemies = [{ x: 77, actionLockUntil: 10, bossSpatialDamageResponse: { expiresAt: 17 } }];
  engine.state.party = { members: [{ defeatedUntil: 13 }], groupBuffs: [{ expiresAt: 22 }] };
  let updates = 0;
  let draws = 0;
  let hidden = true;
  Object.assign(engine, {
    running: true, lastFrame: 1000, shouldPauseCombat: () => hidden,
    update: () => { updates += 1; }, draw: () => { draws += 1; },
    getTargetFrameIntervalMs: () => 0, scheduleNextFrame() {}
  });
  for (let i = 1; i <= fps; i += 1) engine.frame(1000 + i * 1000 / fps);
  engine.frame(4000);
  hidden = false;
  engine.frame(5000);
  assert.equal(updates, 0);
  assert.equal(draws, fps + 2, 'background frames do not advance the simulation');
  const near = (value, expected) => assert(Math.abs(value - expected) < 0.001, value + ' vs ' + expected);
  near(player.attackTimer, 14);
  near(player.animationStartedAt, 12);
  near(engine.pendingPlayerAttack.releaseAt, 14);
  near(player.partyTimer, 34);
  near(player.skillCooldowns.spell, 34);
  near(player.buffs.shield, 19);
  near(player.activeSkillObjects[0].expiresAt, 18);
  near(engine.enemies[0].bossSpatialDamageResponse.expiresAt, 21);
  near(engine.state.party.members[0].defeatedUntil, 17);
  near(engine.state.party.groupBuffs[0].expiresAt, 26);
  engine.frame(5000 + 1000 / fps);
  assert.equal(updates, 1, 'resume exactly once without catch-up');
  engine.frame(5000 + 2000 / fps);
  assert.equal(updates, 2, 'active play advances normally');
}
console.log('Starfall live menu input and background combat deadlines passed at 30/60/120/240 Hz.');
