'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const {
  getQuestTrackerEntries, getQuestTrackerNaturalHeight, getCanvasBossEncounterOverlayMetadata, getHudStatusAnnouncement
} = require('../../js/games/project-starfall/ui/hud.js');
const { shiftDailyLoginDateKey } = require('../../js/games/project-starfall/core/time.js');

function character() {
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass('fighter');
  engine.state.player.level = 105;
  engine.state.player.advancedClassId = 'guardian';
  return engine;
}

function resume(engine, elapsedMs) {
  const before = engine.serialize();
  const result = character();
  const savedAt = before.savedAt;
  clock += elapsedMs;
  assert(result.restore(before));
  assert.strictEqual(before.savedAt, savedAt);
  assert.notStrictEqual(result.state, before.state);
  return result;
}

function testDungeonHover(engine, dungeon) {
  const journal = Object.create(ProjectStarfallUi.prototype);
  const text = [];
  const ctx = {
    save() {}, restore() {},
    measureText: value => ({ width: value.length * 5 }),
    fillText: value => text.push(value)
  };
  journal.engine = engine;
  journal.openWindows = ['quests'];
  journal.currentCanvasPanelId = 'quests';
  journal.drawRoundRect = journal.drawCanvasButton = () => {};
  journal.drawCachedTooltipCanvas = (canvas, key, x, y, w, h, draw) => draw(canvas, x, y);
  function read() {
    journal.snapshot = { state: engine.state, dungeon: engine.getDungeonSnapshot() };
    journal.canvasHitRegions = [];
    journal.drawQuestDungeonsCanvas(ctx, 0, 0, 400);
    const row = journal.canvasHitRegions.find(region => region.dungeonId === dungeon.id);
    journal.canvasPointer ||= { x: 15, y: row.y + 12 };
    journal.refreshCanvasHoverTargetForDraw();
    text.length = 0;
    journal.drawInfoHoverTooltip(ctx, 1280, 720, 690);
    return text.join(' ');
  }
  const before = read();
  const { objectives } = engine.getDungeonSnapshot().activeDungeon;
  for (const goal of objectives) assert(before.includes(goal.name), goal.name);
  assert(before.includes(dungeon.summary));
  assert(before.includes('Clears 0'));
  assert(before.includes('In play · Keep the Party Up'));
  assert(before.includes('Solo counts'));
  const timer = before.match(/\d+:\d\d left/);
  assert(timer);
  clock += 2100;
  const later = read();
  assert(later.includes(' left') && !later.includes(timer[0]), 'the timer advances under a stationary pointer');
  engine.defeatEnemy(engine.enemies.find(enemy => enemy.id === dungeon.bossId));
  const after = read();
  assert(after.includes('Clears 1'));
  assert(after.includes('Earned · Keep the Party Up'));
  assert(!after.includes('In play'));
  for (const goal of objectives) assert(after.includes(goal.name), goal.name);
}

function testJournalScroll() {
  const engine = character();
  assert(engine.findPrototypeParty());
  assert(engine.startDungeon('bramble_depths'));
  engine.state.session.questTab = 'dungeons';
  const body = {
    classList: { toggle() {} },
    querySelectorAll: () => [],
    set innerHTML(html) {
      // A live WebKit sheet can lose its offset when the article is replaced.
      this.html = html;
      this.scrollTop = 0;
    }
  };
  const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), {
    engine, activePanel: 'quests', elements: { panelBody: body }
  });
  function redraw() {
    ui.snapshot = { state: engine.state, dungeon: engine.getDungeonSnapshot() };
    ui.renderPanel();
  }
  redraw();
  assert(body.html.includes('In play · Keep the Party Up'));
  body.scrollTop = 205;
  const member = engine.state.party.members[0];
  engine.damagePartyMember(member, member.hp, 'test');
  redraw();
  assert(body.html.includes('Missed · Keep the Party Up'));
  assert.strictEqual(body.scrollTop, 205);
  engine.defeatEnemy(engine.enemies.find(enemy => enemy.id === 'brambleking'));
  redraw();
  assert(body.html.includes('Clears 1'));
  assert.strictEqual(body.scrollTop, 205);
}

function testSurvivalReset() {
  const engine = character();
  assert(engine.findPrototypeParty());
  assert(engine.startDungeon('bramble_depths'));
  const state = engine.state.dungeons;
  const clear = () => engine.defeatEnemy(engine.enemies.find(enemy => enemy.id === 'brambleking' && enemy.hp > 0));
  const down = member => engine.damagePartyMember(member, member.hp, 'test');
  const [first, second] = engine.state.party.members;
  clear();
  clock = state.bossRespawnAt.bramble_depths - 500;
  down(first);
  clock += 501;
  engine.updateDungeonBossRespawns();
  assert.equal(first.hp, 0);
  assert.equal(state.currentRun.partyDefeats, 0);
  clear();
  assert(state.currentRun.objectives.party_survival.claimed, 'a fall between attempts does not forfeit the new bonus');
  clock = state.bossRespawnAt.bramble_depths + 1;
  engine.updateDungeonBossRespawns();
  down(second);
  clear();
  assert(!state.currentRun.objectives.party_survival.claimed, 'a new fall forfeits the bonus');
}

function testHiddenWrites() {
  const original = Object.getOwnPropertyDescriptor(performance, 'now');
  const before = clock;
  // Include a fractional second that crossed a displayed countdown boundary.
  clock += 5;
  let frameTime = 1000;
  Object.defineProperty(performance, 'now', { configurable: true, value: () => frameTime });
  try {
    for (const kind of ['fight', 'survivor', 'complete', 'rift']) {
      const room = character();
      if (kind === 'rift') room.changeMap('endlessRift');
      else {
        assert(room.startDungeon('gearworks_vault'));
        const titan = room.enemies.find(enemy => enemy.id === 'clockworkTitan');
        titan.hp -= 173;
        assert(room.applyBossBreakProgress(titan, titan.maxHp * 3));
        if (kind !== 'fight') room.defeatEnemy(room.enemies.find(enemy => enemy.id === 'quarryColossus'));
        if (kind === 'complete') room.defeatEnemy(titan);
      }
      const advance = ms => {
        clock += ms;
        frameTime += ms;
      };
      advance(9000);
      room.draw = () => {};
      room.running = true;
      room.lastFrame = frameTime;
      room.combatPaused = true;
      const remaining = room.state.rift?.endsAt - clock;
      const first = room.serialize();
      for (const ms of [71000, 649000, 0]) {
        advance(ms);
        const next = room.serialize();
        assert.strictEqual(next.savedAt, clock);
        assert.strictEqual(next.state.expeditions?.checkpoint?.elapsedMs,
          first.state.expeditions?.checkpoint?.elapsedMs, 'hidden saves cannot age an encounter');
      }
      // A clean hidden page can enter the back/forward cache without
      // saving again. Resume that same in-memory run with a writer lock.
      const player = room.state.player;
      player.actionLockUntil = player.skillTimer = clock / 1000 + 2;
      const coins = player.currency;
      advance(70003);
      room.stop();
      advance(649997);
      room.start();
      assert(room.running);
      assert.strictEqual(player.currency, coins);
      for (const timer of [player.skillTimer, player.actionLockUntil]) {
        assert(Math.abs(timer - clock / 1000 - 2) < 0.001, 'resume must settle the entire hidden interval once');
      }
      if (kind === 'survivor') assert(room.getVaultStatus().includes('Reset in 21s'));
      if (kind === 'rift') assert.strictEqual(room.state.rift.endsAt - clock, remaining);
      if (kind === 'fight') assert.strictEqual(clock - room.state.dungeons.currentRun.startedAt, 9000);
      room.lastFrame = frameTime;
      const loaded = resume(room, 12000);
      frameTime += 12000;
      room.frame(frameTime);
      for (const game of [loaded, room]) {
        if (kind === 'rift') {
          assert.strictEqual(game.state.rift.endsAt - clock, remaining);
          continue;
        }
        if (kind === 'fight') assert.strictEqual(clock - game.state.dungeons.currentRun.startedAt, 9000);
        if (kind === 'survivor') assert(game.getVaultStatus().includes('Reset in 21s'));
        if (kind === 'complete') {
          game.updateDungeonBossRespawns();
          assert.strictEqual(game.enemies.filter(enemy => enemy.data.behavior === 'boss' && enemy.hp > 0).length, 2);
          assert.strictEqual(game.state.dungeons.completionCounts.gearworks_vault, 1);
        } else {
          const titan = game.enemies.find(enemy => enemy.id === 'clockworkTitan');
          assert(titan.breakRewardClaimed && titan.hp === titan.maxHp - 173);
        }
      }
    }
  } finally {
    clock = before;
    if (original) Object.defineProperty(performance, 'now', original);
    else delete performance.now;
  }
}

const realNow = Date.now;
const originalZone = process.env.TZ;
let clock = Date.UTC(2026, 10, 1, 15);
try {
  Date.now = () => clock;
  process.env.TZ = 'America/Denver';
  assert.strictEqual(shiftDailyLoginDateKey('2026-11-01', 1), '2026-11-02');
  assert.strictEqual(shiftDailyLoginDateKey('2026-03-09', -1), '2026-03-08');
  const daily = character();
  assert(daily.claimDailyLoginReward({ nowMs: clock }));
  assert.strictEqual(daily.getDailyLoginClaimBundle(clock).nextClaimDateKey, '2026-11-02');
  assert(!daily.claimDailyLoginReward({ nowMs: clock }));
  assert(daily.claimDailyLoginReward({ nowMs: clock + 4 * 86400000 }));
  assert.strictEqual(daily.getDailyLoginState().totalClaimedDays, 2);
  assert.strictEqual(daily.getPartyMemberSnapshot({ hp: 0, maxHp: 100 }).hpPercent, 0);
  assert.strictEqual(daily.getPartyMemberSnapshot({ hp: 1, maxHp: 1000 }).hpPercent, 1);

  testHiddenWrites();
  const background = character();
  background.changeMap('endlessRift', { silent: true });
  const coins = background.state.player.currency;
  background.draw = () => {};
  background.running = true;
  background.lastFrame = 1000;
  clock += 361000;
  background.frame(362000);
  assert.strictEqual(background.state.mapId, 'endlessRift', 'a suspended tab must not auto-clear the Rift');
  assert.strictEqual(background.state.player.currency, coins);
  assert(!background.state.rift.weekly.rewardClaimed);
  const remaining = background.state.rift.endsAt - clock;
  assert(remaining >= 359950);
  const reloaded = resume(background, 720000);
  assert(Math.abs(reloaded.state.rift.endsAt - clock - remaining) < 1);
  assert.strictEqual(reloaded.state.rift.active, true);

  const focusTypes = new Set();
  for (const dungeon of data.DUNGEONS) {
    const engine = character();
    assert(engine.startDungeon(dungeon.id, { silent: true }));
    const active = engine.getDungeonSnapshot().activeDungeon;
    const focus = active.objectives[0];
    assert(focus.featured && focus.id === dungeon.focus.id);
    const entries = getQuestTrackerEntries({ progress: {}, dungeon: engine.getDungeonSnapshot() });
    assert.strictEqual(entries[0].objectives[1].label, focus.type === 'timedClear' ? focus.summary : focus.name);
    const prize = { clear_adds: '3 Dust', spatial_control: '60 coins · 2 Dust', break_boss: '2 Dust', swift_clear: '150 coins' }[focus.id];
    assert(entries[0].bonus.includes(prize + ' on clear'));
    assert.strictEqual(getQuestTrackerNaturalHeight(entries),
      getQuestTrackerNaturalHeight([{ ...entries[0], bonus: '' }]) + 16);
    const journal = Object.create(ProjectStarfallUi.prototype);
    journal.engine = engine;
    engine.state.session.questTab = 'dungeons';
    journal.snapshot = { state: engine.state, dungeon: engine.getDungeonSnapshot() };
    const html = journal.renderQuestsPanel();
    assert(!html.includes('undefined'));
    for (const room of data.DUNGEONS) assert(html.includes(room.focus.summary));
    for (const goal of active.objectives) assert(html.includes(goal.name));
    assert(html.includes(prize));
    assert(html.includes('Solo counts'));
    focusTypes.add(focus.type);
    testDungeonHover(resume(engine, 0), dungeon);
    const pause = 500000;
    clock += pause;
    engine.holdMenuClocks(pause);
    const continued = resume(engine, 600000);
    clock += 15000;
    if (focus.type !== 'timedClear') {
      continued.recordDungeonObjectiveProgress(focus.type, focus.goal - 1);
      assert(!continued.state.dungeons.currentRun.objectives[focus.id].complete, 'the featured goal is still one short');
      continued.recordDungeonObjectiveProgress(focus.type, 1);
    }
    continued.finalizeDungeonTimedObjectives(continued.state.dungeons.currentRun);
    const objectives = continued.state.dungeons.currentRun.objectives;
    assert(objectives.swift_clear.complete, 'only active time counts towards the bonus');
    assert(objectives[focus.id].complete);
  }
  assert.strictEqual(focusTypes.size, data.DUNGEONS.length);
  testSurvivalReset();
  testJournalScroll();

  const beforeTimer = clock;
  const timed = character();
  assert(timed.startDungeon('rimewarden_sanctum'));
  // A queued panel draw must not replace the full journal with the closed
  // HUD snapshot when travel finishes before the browser's idle callback.
  const journal = Object.create(ProjectStarfallUi.prototype);
  timed.state.session.questTab = 'dungeons';
  journal.snapshot = { state: timed.state, dungeon: timed.getDungeonSnapshot() };
  journal.getCanvasPanelSnapshotRevision = () => 'same revision';
  journal.getCanvasAssetReadyCacheKey = () => 'ready';
  journal.openWindows = ['quests'];
  const queued = { panelId: 'quests', bodyW: 400, bodyH: 410, scrollOffset: 0 };
  const journalKey = () => journal.getCanvasPanelCacheKey('quests', 400, 410, 0);
  queued.cacheKey = journalKey();
  assert(queued.cacheKey);
  journal.createPerformanceDebugOverlayCanvas = () => assert.fail('built a stale panel');
  journal.openWindows = [];
  journal.snapshot.dungeon = timed.getDungeonTrackerSnapshot();
  assert.strictEqual(journal.buildDeferredCanvasPanelBodyCache(queued), false);
  journal.openWindows.push('quests');
  journal.snapshot.dungeon = timed.getDungeonSnapshot();
  timed.state.session.questTab = 'trials';
  assert.strictEqual(journal.buildDeferredCanvasPanelBodyCache(queued), false);
  timed.state.session.questTab = 'dungeons';
  const timer = engine => getQuestTrackerEntries({ progress: {}, dungeon: engine.getDungeonTrackerSnapshot() })[0];
  clock += 57000;
  const resumed = resume(timed, 720000);
  clock += 500000;
  resumed.holdMenuClocks(500000);
  assert.strictEqual(timer(resumed).objectives[1].status, '3:03 left');
  journal.snapshot.dungeon = resumed.getDungeonSnapshot();
  const activeKey = journalKey();
  const clocks = [];
  const body = journal.renderQuestsPanel(clocks);
  assert.strictEqual(clocks.length, 1);
  const line = { textContent: '' };
  const list = { querySelectorAll: () => [line] };
  journal.patchDungeonClocks(list, clocks);
  assert(line.textContent.includes('3:03 left'));
  assert.notStrictEqual(activeKey, queued.cacheKey, 'the visible clock must invalidate cached tooltips');
  assert(journal.renderQuestsPanel().includes('3:03 left'));
  const seconds = clock;
  clock += 400;
  journal.snapshot.dungeon = resumed.getDungeonSnapshot();
  assert.strictEqual(journalKey(), activeKey, 'no rebuild within the same displayed second');
  clock = seconds;
  clock += 183000;
  assert.strictEqual(timer(resumed).objectives[1].status, '0:00 left');
  journal.snapshot.dungeon = resumed.getDungeonSnapshot();
  const lastSecond = journalKey();
  assert(timer(resumed).bonus.includes('150 coins on clear'));
  clock++;
  assert.strictEqual(timer(resumed).objectives[1].status, 'Time up');
  assert(timer(resumed).bonus.includes('150 coins missed'));
  journal.snapshot.dungeon = resumed.getDungeonSnapshot();
  assert.notStrictEqual(journalKey(), lastSecond);
  assert(journal.renderQuestsPanel().includes('Time up'));
  const expired = [];
  assert.strictEqual(journal.renderQuestsPanel(expired), body);
  journal.patchDungeonClocks(list, expired);
  assert(line.textContent.includes('Time up'));
  clock = beforeTimer;

  // A previous full-bag award must not leak into the clear receipt.
  for (const canopy of [false, true]) {
    const game = character();
    assert(game.startDungeon('bramble_depths'));
    const room = game.enemies.filter(enemy => enemy.data.behavior !== 'boss');
    for (const enemy of room.slice(0, canopy ? 5 : 1)) game.defeatEnemy(enemy);
    if (canopy) {
      for (let n = 0; n < 3; n++) game.completeBossSpatialResponse({ status: 'pending', type: 'avoidHazard' });
    }
    const dust = game.getStackCap('etc', 'upgradeDust');
    const bag = game.state.materials;
    bag.upgradeDust = dust;
    bag.starGlassChip = (game.getInventoryCapacity('etc') - game.getInventoryUsedSlots('etc')) *
      game.getStackCap('etc', 'starGlassChip');
    game.awardProgressReward({ materials: { upgradeDust: 19 } }, 'Earlier');
    game.defeatEnemy(game.enemies.find(enemy => enemy.id === 'brambleking'));
    const boss = game.getBossEncounterSnapshot();
    const { receipt, xp, coins } = boss.clear;
    assert.strictEqual(receipt.room.materials.upgradeDust, 5);
    assert.strictEqual(receipt.goalRewards.materials.upgradeDust || 0, canopy ? 5 : 0);
    assert.strictEqual(receipt.room.currency + receipt.goalRewards.currency, canopy ? 470 : 410);
    assert.strictEqual(receipt.held.materials.upgradeDust, canopy ? 10 : 5);
    const overlay = getCanvasBossEncounterOverlayMetadata(boss, 1280, 806);
    assert.strictEqual(overlay.detailText.value, `Kill · +${xp} XP · +${coins} coins`);
    assert.deepStrictEqual(overlay.awardTexts.map(row => row.value.split(' · ')[0]),
      ['Room', canopy ? 'Goals (5)' : 'Goals (3)', 'Of these, collect in Bag']);
    const announcement = getHudStatusAnnouncement({ state: game.state, bossEncounter: boss });
    assert(announcement.message.includes(overlay.awardTexts[2].value));
    const line = game.state.log.find(entry => entry.startsWith(boss.clear.recap.text));
    assert(line, 'find the boss receipt after the short overlay expires');
    assert(line.includes(`Kill · ${xp} XP, ${coins} coins`));
    assert(line.includes(`Room · ${game.formatRewardSummary(receipt.room)}`));
    assert(line.includes(`Goals (${receipt.goals.length}) · ${game.formatRewardSummary(receipt.goalRewards)}`));
    assert(line.endsWith(`Of these, ${game.formatRewardSummary(receipt.held)} held at clear.`));
    assert(!line.includes('19 Upgrade Dust'));
    assert(line.includes(`\nKill · `) && line.includes(`\nRoom · `));
    const back = resume(game, 0);
    assert.strictEqual(back.collectEarnedMaterials(), 0);
    back.state.inventorySections.etc++;
    assert(back.collectEarnedMaterials() > 0);
    assert.strictEqual(back.collectEarnedMaterials(), 0);
    assert.strictEqual(back.state.materials.upgradeDust, dust + 19 + (canopy ? 10 : 5));
    assert(back.state.log.includes(line), 'collection does not change a historical receipt');
    for (let i = 0; i < 10; i++) back.toast('Travel ' + i, { noEmit: true });
    assert.strictEqual(back.state.log.length, 10);
    assert(!back.state.log.includes(line));
  }

  // The checkpoint belongs to the actual room, not just the recap counters.
  for (const room of [...data.DUNGEONS, ...data.BOSS_ENCOUNTERS]) {
    const fight = character();
    const dungeon = data.DUNGEONS.includes(room);
    assert(dungeon ? fight.startDungeon(room.id) : fight.enterBossEncounter(room.id));
    const live = game => game.enemies.filter(actor => actor.hp > 0 && game.bossAttempt.pending.has(actor.uid));
    const boss = live(fight).find(actor => actor.id === room.bossId);
    const encounter = fight.getBossEncounterForEnemy(boss);
    fight.damageEnemy(boss, Math.floor(boss.maxHp * 0.60), 'fixture');
    const phase = fight.updateBossEncounterPhase(boss, encounter);
    fight.beginBossEncounterAction(boss, encounter, phase, phase.actions[0], fight.getCombatCharacterByTarget('player', 'player'));
    const footprint = structuredClone(boss.bossPendingAction.footprint);
    boss.telegraph = 0.01;
    fight.state.player.skillCooldowns.fixture = clock / 1000 + 4;
    const before = live(fight).map(t => [t.id, t.level, t.hp, t.maxHp, t.damage, t.defense, t.eliteAffixIds,
      t.bossPhaseIndex, t.bossPhaseId, t.bossActionIndex, t.breakGauge, t.attackCd, t.x, t.y]);
    const resumed = resume(fight, 720000);
    assert.deepStrictEqual(live(resumed).map(t => [t.id, t.level, t.hp, t.maxHp, t.damage, t.defense, t.eliteAffixIds,
      t.bossPhaseIndex, t.bossPhaseId, t.bossActionIndex, t.breakGauge, t.attackCd, t.x, t.y]), before, room.id);
    const target = live(resumed).find(actor => actor.id === room.bossId);
    assert.strictEqual(resumed.state.player.skillCooldowns.fixture, clock / 1000 + 4);
    assert(target.telegraph >= 0.4, 'a late save needs a visible warning');
    assert.deepStrictEqual(target.bossPendingAction.footprint, footprint);
    assert(resumed.effects.some(fx => fx.telegraph && fx.sourceEnemyUid === target.uid));
    const totals = (game = resumed) => JSON.stringify([game.state.materials, game.state.player.currency]);
    const initial = totals();
    assert(resumed.applyBossBreakProgress(target, target.maxHp * 3));
    assert.notStrictEqual(totals(), initial);
    const paid = totals();
    const recovered = resume(resumed, 720000);
    const again = live(recovered).find(t => t.id === room.bossId);
    assert(again.brokenUntil > clock / 1000 && again.breakRewardClaimed);
    assert(!recovered.applyBossBreakProgress(again, again.maxHp * 3), 'offline time cannot expire an active break');
    clock += 11000;
    assert(recovered.applyBossBreakProgress(again, again.maxHp * 3));
    assert.strictEqual(totals(recovered), paid);
    assert(recovered.changeChannel('ch2'));
    clock += 11000;
    const same = live(recovered).find(t => t.id === room.bossId);
    assert.strictEqual(same.hp, boss.hp);
    assert(recovered.applyBossBreakProgress(same, same.maxHp * 3));
    assert.strictEqual(totals(recovered), paid);
    assert.strictEqual(recovered.bossAttempt.breaks, 3);
    assert(JSON.stringify(recovered.serialize().state.expeditions.checkpoint).length < 32768);
    assert(recovered.changeMap('starfallCrossing'));
    assert(!recovered.serialize().state.expeditions?.checkpoint);
  }

  const flight = character();
  assert(flight.enterBossEncounter('stormbreakRoc'));
  const roc = flight.getActiveBossEncounterEnemy();
  const aerie = flight.getBossEncounterForEnemy(roc);
  flight.beginBossEncounterAction(roc, aerie, aerie.phases[0], 'windBolt', flight.getCombatCharacterByTarget('player', 'player'));
  flight.resolveBossEncounterAction(roc, aerie, roc.bossPendingAction);
  assert.strictEqual(flight.projectiles.length, 3);
  const projectiles = resume(flight, 720000);
  assert.strictEqual(projectiles.projectiles.length, 3);
  assert.strictEqual(projectiles.bossSpatialProjectileResponses.size, 1);
  const flightTime = projectiles.projectiles[0].ttl;
  projectiles.updateProjectiles(0.1);
  assert.strictEqual(projectiles.projectiles[0].ttl, flightTime, 'restored shots warn before moving');
  for (const shot of projectiles.projectiles) Object.assign(shot, { x: 200, y: 50, vx: 0, vy: 0, ttl: 0.01 });
  for (let frame = 0; frame < 40; frame++) projectiles.updateProjectiles(1 / 60);
  assert.strictEqual(projectiles.bossAttempt.dodges, 1);
  assert.strictEqual(projectiles.bossSpatialProjectileResponses.size, 0);
  assert.strictEqual(resume(projectiles, 720000).projectiles.length, 0);

  const summoned = character();
  assert(summoned.startDungeon('gearworks_vault'));
  const quarry = summoned.enemies.find(t => t.id === 'quarryColossus');
  const foundry = summoned.getBossEncounterForEnemy(quarry);
  for (const action of ['addWave', 'plateExpose']) {
    summoned.beginBossEncounterAction(quarry, foundry, foundry.phases[0], action, summoned.getCombatCharacterByTarget('player', 'player'));
    summoned.resolveBossEncounterAction(quarry, foundry, quarry.bossPendingAction);
  }
  const adds = summoned.enemies.filter(t => t.bossSpatialResponse);
  assert.strictEqual(adds.length, 2);
  summoned.defeatEnemy(adds[0]);
  const recoveredAdds = resume(summoned, 720000);
  const remainingAdds = recoveredAdds.enemies.filter(t => t.bossSpatialResponse);
  assert.strictEqual(remainingAdds.length, 1);
  assert.strictEqual(remainingAdds[0].id, adds[1].id);
  assert.strictEqual(recoveredAdds.bossAttempt.responses, 0);
  recoveredAdds.defeatEnemy(remainingAdds[0]);
  assert.strictEqual(recoveredAdds.bossAttempt.responses, 1);
  const responseWindow = recoveredAdds.enemies.find(t => t.id === quarry.id).bossSpatialDamageResponse;
  assert(responseWindow.expiresAt > clock / 1000 && responseWindow.status === 'pending');

  const vault = character();
  assert(vault.startDungeon('gearworks_vault'));
  const titan = vault.enemies.find(t => t.id === 'clockworkTitan');
  const ore = vault.state.materials.oreChunks;
  assert(vault.applyBossBreakProgress(titan, titan.maxHp * 3));
  vault.defeatEnemy(titan);
  assert(!vault.getBossEncounterSnapshot().clear.receipt.room);
  assert(vault.getBossEncounterSnapshot().clear.recap.text.includes('Vault totals'));
  const split = resume(vault, 720000);
  assert(!split.enemies.some(t => t.id === 'clockworkTitan' && t.hp > 0));
  const primary = split.enemies.find(t => t.id === 'quarryColossus');
  assert(split.applyBossBreakProgress(primary, primary.maxHp * 3));
  assert.strictEqual(split.state.materials.oreChunks, ore + 3);
  assert.strictEqual(split.bossAttempt.breaks, 2);
  split.defeatEnemy(primary);
  assert(split.getBossEncounterSnapshot().clear.receipt.goals.includes('break_boss'));
  const vaultSummary = split.getBossEncounterSnapshot();
  assert.strictEqual(vaultSummary.clear.recap.breaks, 2);
  const sharedStats = getCanvasBossEncounterOverlayMetadata(vaultSummary, 960, 600).bodyText.value;
  assert(sharedStats.includes('Vault totals') && sharedStats.includes('2 breaks'));
  const logbook = Object.create(ProjectStarfallUi.prototype);
  logbook.engine = split;
  assert(logbook.renderBossEncounterHud({ bossEncounter: vaultSummary }).includes('Vault totals'));
  assert(getHudStatusAnnouncement({ state: split.state, bossEncounter: vaultSummary }).message.includes('Vault totals'));
  const records = logbook.getExpeditionRows(split.getExpeditionOverview());
  assert(records.some(entry => entry.body.includes('up to each kill')));
  assert(records.find(entry => entry.title.startsWith('Clockwork Titan')).body.endsWith('1 break'));
  assert(records.find(entry => entry.title.startsWith('Quarry Colossus')).body.endsWith('2 breaks'));
  const settled = resume(split, 500);
  assert.strictEqual(settled.getDungeonState().completionCounts.gearworks_vault, 1);
  const payouts = settled.state.log.filter(entry => entry.includes('Vault totals'));
  assert.strictEqual(payouts.length, 2);
  assert(payouts[0].includes('Quarry Colossus') && payouts[0].includes('Room ·'));
  assert(payouts[1].includes('Clockwork Titan') && !payouts[1].includes('Room ·'));
  assert(!settled.enemies.some(t => t.data.behavior === 'boss' && t.hp > 0));
  assert(!settled.serialize().state.expeditions?.checkpoint);
  const beforeVaultChecks = clock;
  // An overlay read can cross the deadline before the next simulation step.
  // A player standing still should still get one update for the phone HUD.
  for (const arena of [false, true]) {
    const idle = character();
    assert(arena ? idle.enterBossEncounter('brambleking') : idle.startDungeon('bramble_depths'));
    idle.defeatEnemy(idle.enemies.find(enemy => enemy.id === 'brambleking'));
    const clear = idle.getBossEncounterSnapshot().clear;
    clock = Math.round(clear.expiresAt * 1000);
    assert(idle.getBossEncounterSnapshot().clear);
    const updates = [];
    idle.setChangeHandler(snapshot => {
      if (snapshot.domains?.includes('hud')) updates.push(snapshot);
    });
    clock++;
    assert(!idle.getBossEncounterSnapshot().clear);
    idle.update(1 / 60);
    idle.update(1 / 60);
    assert.strictEqual(updates.length, 1, 'retire the touch receipt once, even after a render read');
    assert.strictEqual(updates[0].persist, false, 'receipt expiry does not save the character');
    assert.strictEqual(idle.bossClearSummary, null);
    clock = beforeVaultChecks;
  }
  const livingVaultBosses = game => game.enemies.filter(enemy => enemy.data.behavior === 'boss' && enemy.hp > 0);
  assert.strictEqual(livingVaultBosses(resume(settled, 31000)).length, 2, 'ordinary resets keep wall time');
  for (const offline of [0, 720000]) {
    const room = character();
    assert(room.startDungeon('gearworks_vault'));
    assert(room.setQuestGuideTarget('dungeon', 'gearworks_vault'));
    assert.deepStrictEqual(room.getQuestGuidanceSnapshot().targetEnemyIds, ['quarryColossus']);
    assert(room.getVaultStatus().includes('Titan optional'));
    const second = room.enemies.find(enemy => enemy.id === 'clockworkTitan');
    second.hp -= 173;
    assert(room.applyBossBreakProgress(second, second.maxHp * 3));
    room.defeatEnemy(room.enemies.find(enemy => enemy.id === 'quarryColossus'));
    assert(room.getVaultStatus().includes('Reset in 30s'));
    clock += 29000;
    const attempt = offline ? resume(room, offline) : room;
    assert(attempt.getVaultStatus().includes('Reset in 1s'));
    const remaining = livingVaultBosses(attempt);
    assert.strictEqual(remaining.length, 1);
    const old = remaining[0];
    assert(old.id === 'clockworkTitan' && old.hp === old.maxHp - 173 && old.breakRewardClaimed);
    const resources = () => [attempt.state.player.xp, attempt.state.player.currency,
      attempt.state.materials.oreChunks, attempt.state.dungeons.completionCounts.gearworks_vault];
    const beforeReset = resources();
    attempt.projectiles.push({ owner: 'enemy', sourceEnemyId: old.id, ttl: 5 });
    clock += 2000;
    attempt.updateDungeonBossRespawns();
    attempt.updateDungeonBossRespawns();
    assert(!attempt.projectiles.some(shot => shot.sourceEnemyId === old.id));
    attempt.defeatEnemy(old);
    assert.deepStrictEqual(resources(), beforeReset);
    assert.strictEqual(attempt.bossAttempt.breaks, 0);
    const newBosses = livingVaultBosses(attempt);
    assert.strictEqual(newBosses.length, 2);
    assert(newBosses.every(enemy => enemy !== old && enemy.hp === enemy.maxHp && !enemy.breakRewardClaimed));
    assert.strictEqual(attempt.getDungeonState().completionCounts.gearworks_vault, 1);
  }
  const leaving = character();
  assert(leaving.startDungeon('gearworks_vault'));
  leaving.defeatEnemy(leaving.enemies.find(enemy => enemy.id === 'quarryColossus'));
  assert(leaving.changeMap('starfallCrossing'));
  assert(!leaving.getVaultStatus());
  assert(leaving.startDungeon('gearworks_vault'));
  assert.strictEqual(livingVaultBosses(leaving).length, 0, 'leaving retires the old Titan');
  assert.strictEqual(livingVaultBosses(resume(leaving, 31000)).length, 2);
  clock = beforeVaultChecks;


  const challenger = character();
  assert(challenger.setExpeditionChoice('boss'));
  assert(challenger.enterBossEncounter('brambleking'));
  assert.strictEqual(challenger.setExpeditionChoice('boss'), false, 'challenge must lock during the fight');
  challenger.completeBossSpatialResponse({ status: 'pending', type: 'avoidHazard' });
  challenger.failBossSpatialResponse({ status: 'pending', type: 'reachSection' });
  challenger.state.player.invulnerableUntil = 0;
  challenger.damagePlayer(50, 'boss');
  clock += 19000;
  const continued = resume(challenger, 3600000);
  const boss = continued.getActiveBossEncounterEnemy();
  assert(boss && boss.id === 'brambleking');
  continued.defeatEnemy(boss);
  const recap = continued.getBossEncounterSnapshot().clear.recap;
  assert.strictEqual(recap.seconds, 19);
  assert.strictEqual(recap.dodges, 1);
  assert.strictEqual(recap.missed, 1);
  assert(recap.damage > 0);
  assert(recap.bonus && !recap.flawless);
  assert(recap.text.includes('1 answered · 0 breaks · Challenge +2 Dust'));
  assert(!recap.text.includes('Vault totals'));
  assert(!continued.getBossEncounterSnapshot().clear.receipt.room);
  assert(!continued.buyCosmetic('crown_breaker_splat'));
  assert(!continued.state.cosmetics.unlockedIds.includes('crown_breaker_splat'));
  assert(continued.enterBossEncounter('brambleking'));
  continued.completeBossSpatialResponse({ status: 'pending', type: 'dodgeProjectiles' });
  clock += 12000;
  const second = continued.getActiveBossEncounterEnemy();
  continued.defeatEnemy(second);
  const record = continued.getExpeditionOverview().bosses[0].record;
  assert.strictEqual(record.clears, 2);
  assert.strictEqual(record.best, 12);
  assert(record.clean);
  assert(continued.state.cosmetics.unlockedIds.includes('crown_breaker_splat'));
  assert.strictEqual(continued.recordBossMastery(second, data.BOSS_ENCOUNTERS[0]), null);
  assert.strictEqual(continued.state.log.filter(entry => entry.includes('Challenge +2 Dust')).length, 2);
  assert(continued.bossClearSummary.recap.text.includes('Crown Breaker'));
  assert(continued.clearCosmetic('crown_breaker_splat'));
  const nextFight = resume(continued, 5000);
  assert(nextFight.enterBossEncounter('emberjawGolem'));
  nextFight.completeBossSpatialResponse({ status: 'pending', type: 'avoidHazard' });
  nextFight.defeatEnemy(nextFight.getActiveBossEncounterEnemy());
  assert(!nextFight.getCosmeticState().equippedBySlot.damageSplat,
    'a new boss record must respect previously removed damage numbers');
  const nextResult = nextFight.bossClearSummary.recap;
  assert(nextResult.flawless && nextResult.text.includes('Challenge +2 Dust'));
  assert(!nextResult.text.includes('Crown Breaker'), 'only the first unlock belongs on the receipt');
  assert.strictEqual(nextFight.getCosmeticState().unlockedIds.filter(id => id === 'crown_breaker_splat').length, 1);
  assert(continued.enterBossEncounter('rimewarden', { admin: true }));
  continued.defeatEnemy(continued.getActiveBossEncounterEnemy());
  assert(!continued.getExpeditionOverview().bosses.find((row) => row.name === 'Rimewarden').record);
  assert(!continued.state.log.some(entry => entry.startsWith('Rimewarden ·') && entry.includes('Kill ·')));

  {
    let run = character();
    run.setExpeditionChoice('burning');
    run.changeMap('endlessRift');
    const hud = Object.create(ProjectStarfallUi.prototype);
    const status = (touch = false) => hud.getRiftReadout(run.getOverlaySnapshot({ openPanels: [] }), touch);
    const credit = (i) => {
      const section = data.MAP_MECHANIC_DEFINITIONS.endlessRift.sections[i];
      const enemy = run.enemies.find((item) => item.spawnSectionId === section.id);
      assert(enemy && run.recordMapMechanicDefeat(enemy));
    };
    assert(status().title.includes('0 stacks') && status().title.includes('100%'));
    const player = run.state.player;
    for (let n = 0; n < 12; n += 1) credit(0);
    assert(status().title.includes('5 stacks') && status().title.includes('50%'));
    assert(status(true).detail.includes('NW') && status(true).detail.includes('12/12') && status(true).detail.includes('1/4'));
    player.x = 4451;
    assert(status().detail.includes('NW'), 'the spawn group stays credited when the player moves');
    credit(3);
    assert(status().detail.includes('SW') && status().detail.includes('2/4'));
    assert(status().title.includes('4 stacks') && status().title.includes('52%'));
    run = resume(run, 0);
    credit(4);
    assert(status().detail.includes('Core') && status().detail.includes('3/4'));
    assert(status().title.includes('3 stacks') && status().title.includes('64%'));
    credit(1);
    assert.strictEqual(run.getMapMechanicSnapshot().completedCycles, 1);
    assert(status().detail.includes('NE') && status().detail.includes('0/12') && status().detail.includes('0/4'));
    assert(status().title.includes('1 stack') && status().title.includes('88%'));
    assert(status().detail.includes('Surge'));
  }

  const engine = character();
  const choices = engine.getExpeditionOverview().choices;
  assert.strictEqual(choices.length, 3);
  assert.strictEqual(new Set(choices.map((choice) => choice.unit)).size, 3);
  assert.strictEqual(new Set(choices.map((choice) => choice.shape)).size, 3);
  for (const choice of choices) {
    const run = character();
    assert(run.setExpeditionChoice(choice.id));
    run.changeMap('endlessRift', { silent: true });
    let hits = 0;
    run.damageCombatCharacter = (target, amount) => {
      assert(amount > 0 && Number.isFinite(amount));
      hits += 1;
    };
    const player = run.state.player;
    const x = player.x;
    for (const dodge of [true, false]) {
      player.x = x;
      run.updateRiftSurge(30);
      const { cue, action } = run.riftSurge.pending;
      assert(cue.telegraph && cue.shape === choice.shape);
      for (const openPanels of [[], ['skills'], [], ['inventory'], []]) {
        const rift = run.getOverlaySnapshot({ openPanels }).mapModifiers.rift;
        assert(rift.active);
        assert.strictEqual(rift.runId, run.state.rift.runId);
        assert.strictEqual(rift.endsAt, run.state.rift.endsAt);
        assert.strictEqual(rift.warning, choice.warning);
        assert.strictEqual(rift.contract.goal, choice.goal);
        if (!openPanels.length) assert(!rift.mutations && !rift.personalBest, 'no guide model for a combat frame');
      }
      for (const key of Object.keys(action.footprint)) assert.strictEqual(cue[key], action.footprint[key]);
      run.updateEffects(1.5);
      run.updateRiftSurge(1.5);
      assert.strictEqual(hits, 0, 'the warning cannot deal damage');
      if (dodge) player.x += 500;
      run.updateEffects(0.11);
      run.updateRiftSurge(0.11);
      assert.strictEqual(hits, dodge ? 0 : 1, 'the locked warning must match contact');
      assert.strictEqual(run.getOverlaySnapshot().mapModifiers.rift.warning, '', 'no stale cue after contact');
    }
    run.updateRiftSurge(30);
    const pendingCue = run.riftSurge.pending.cue;
    run.effects = run.effects.filter((effect) => effect !== pendingCue);
    assert.strictEqual(run.getOverlaySnapshot().mapModifiers.rift.warning, '', 'cancelling the cue cancels the warning');
    run.updateRiftSurge(0.01);
    assert.strictEqual(hits, 1);
  }
  {
    const run = character();
    run.setExpeditionChoice('burning');
    run.changeMap('endlessRift');
    run.addRiftOperationScore(1270, { kills: 7 });
    const start = clock;
    const end = run.state.rift.endsAt;
    const read = () => run.getOverlaySnapshot({ openPanels: [] }).mapModifiers.rift;
    assert.strictEqual(read().contract.value, 1270, 'a score goal includes previous tiers');
    const entry = run.state.rift.mapMechanics.byMapId.endlessRift;
    entry.antiCampStacks = 6;
    entry.rewardScale = 0.5;
    assert.strictEqual(read().rewardScale, 0.5);
    run.riftCounterplayState.activeUntil.rotate_hazards = run.getRiftCounterplayNow() + 3;
    const hud = Object.create(ProjectStarfallUi.prototype);
    hud.engine = run;
    const status = () => hud.getRiftReadout({ mapModifiers: { rift: read() } }, false);
    assert(status().title.includes('6:00') && status().title.includes('6 stacks') && status().title.includes('50% score'));
    assert(status().detail.includes('Rotate the Heat'));
    clock += 20000;
    run.holdMenuClocks(20000);
    assert.strictEqual(read().endsAt, end + 20000);
    assert(status().title.includes('6:00') && status().detail.includes('Rotate the Heat'));
    clock += 3000;
    assert.strictEqual(read().counterplay.active.length, 0);
    assert(!status().detail.includes('Rotate the Heat') && status().title.includes('5:57'));
    clock = read().endsAt;
    assert(run.updateRiftOperation());
    assert.strictEqual(run.state.mapId, 'starfallCrossing');
    assert(!read().active);
    assert(status().title.includes('Rift cleared') && status().detail.includes('+4 dust'));
    clock += 8000;
    assert.strictEqual(status(), null);
    clock = start;
  }
  assert(engine.setExpeditionChoice('guarded'));
  engine.changeMap('endlessRift', { silent: true });
  assert(!engine.setExpeditionChoice('burning'));
  const mutations = engine.getRiftMutationIds();
  assert.deepStrictEqual(mutations, ['guarded', choices[0].mutation]);
  engine.addRiftOperationScore(3000, { kills: 21 });
  assert.deepStrictEqual(engine.getRiftMutationIds(), mutations, 'tier changes retain the chosen contract');
  const saved = resume(engine, 450000);
  const prizes = [];
  const award = saved.awardProgressReward.bind(saved);
  saved.awardProgressReward = (reward) => { prizes.push(reward); award(reward); };
  assert.strictEqual(saved.getRiftSnapshot().contract.value, 21);
  clock = saved.state.rift.endsAt;
  saved.updateRiftOperation({ nowMs: clock, silent: true });
  const best = saved.getExpeditionOverview().riftBest;
  assert.strictEqual(best.score, 3000);
  assert.strictEqual(best.contracts, 1);
  assert(!saved.finishRiftOperation('timeout').changed);
  assert.strictEqual(prizes.filter((reward) => reward.materials?.upgradeDust === choices[0].dust).length, 1);
  assert.notStrictEqual(saved.getExpeditionOverview().choices[0].enemy, choices[0].enemy);
  saved.state.player.difficulty = 'ascendant';
  assert(!saved.getExpeditionOverview().riftBest, 'difficulty records stay separate');
  saved.state.player.difficulty = 'veteran';
  saved.state.player.advancedClassId = 'duelist';
  assert(!saved.getExpeditionOverview().riftBest, 'class records stay separate');
  saved.state.player.advancedClassId = 'guardian';
  assert.strictEqual(saved.getExpeditionOverview().riftBest.score, 3000);
  saved.changeMap('endlessRift', { silent: true });
  saved.addRiftOperationScore(5200, { kills: 50 });
  saved.finishRiftOperation('death', { silent: true });
  assert.strictEqual(saved.getExpeditionOverview().riftBest.contracts, 1, 'no objective prize on death');

  const weekly = character();
  for (const route of data.WORLD_ROUTES) {
    for (const field of route.fieldGoals || []) {
      weekly.state.routeProgress[route.id].killsByMap[field.mapId] = field.count;
    }
  }
  assert(weekly.selectSeasonDirective('frostfen_beacons'));
  weekly.changeMap('ashglassPass', { silent: true });
  weekly.recordProgressEvent('defeat', { mapId: 'ashglassPass', count: 45 });
  const next = resume(weekly, 1800000);
  assert(next.getSeasonSnapshot().objectives.slice(0, 2).every((objective) => objective.complete));
  assert(!next.selectSeasonDirective('rustcoil_salvage'), 'a started route survives breaks and stays locked');
  for (const mapId of ['frostfenOutskirts', 'glacierSpine']) {
    next.changeMap(mapId, { silent: true });
    next.recordProgressEvent('defeat', { mapId, count: 45 });
  }
  next.recordProgressEvent('dungeonComplete', { dungeonId: 'rimewarden_sanctum', mapId: 'rimewardenSanctum' });
  assert(next.getSeasonSnapshot().complete);
  assert(next.claimSeasonReward());
  assert(!next.claimSeasonReward());
  assert.strictEqual(next.state.season.stabilizationByAreaId.frostfen, 1);

  // Navigation must invalidate both the panel bitmap and its cached hit regions,
  // even when neither progress nor the engine snapshot revision changes.
  const ops = Object.create(ProjectStarfallUi.prototype);
  const client = character();
  ops.engine = client;
  ops.snapshot = { state: client.state, season: client.getSeasonSnapshot() };
  ops.getCanvasPanelSnapshotRevision = () => 'unchanged';
  ops.queueUiRefresh = ops.renderPanel = ops.openPanel = () => {};
  const key = () => ops.getCanvasPanelCacheStateKey('beta');
  const baseKey = key();
  const firstView = ops.renderFractureOpsPanel();
  assert(firstView.includes('data-starfall-expedition="market"'));
  assert(firstView.includes('data-starfall-expedition="specializations"'));
  for (let i = 0; i < 20; i += 1) {
    ops.handleExpeditionAction('open');
    const runsKey = key();
    assert.notStrictEqual(runsKey, baseKey);
    ops.pendingRiftPortal = { id: 'eclipse_rift' };
    assert.notStrictEqual(key(), runsKey);
    assert(ops.renderFractureOpsPanel().includes('data-starfall-expedition="cancel"'));
    ops.pendingRiftPortal = null;
    ops.handleExpeditionAction('weekly');
    assert.strictEqual(key(), baseKey);
  }
  ops.handleExpeditionAction('open');
  const initialChoice = key();
  assert(ops.handleExpeditionAction('guarded'));
  assert.notStrictEqual(key(), initialChoice);
  const guarded = key();
  assert(ops.handleExpeditionAction('boss'));
  assert.notStrictEqual(key(), guarded);
  ops.handleExpeditionAction('weekly');
  const buyer = client.state.player;
  buyer.level = 59;
  ops.handleExpeditionAction('specializations');
  assert(ops.renderFractureOpsPanel().includes('Level 60 required.'));
  assert(!ops.handleExpeditionAction('specialize:guardian_aegis_captain'));
  buyer.level = 60;
  const eligible = key();
  assert(ops.handleExpeditionAction('specialize:guardian_aegis_captain'));
  assert.notStrictEqual(key(), eligible);
  assert(ops.renderFractureOpsPanel().includes('Active Aegis Captain'));
  buyer.currency = 10000;
  assert(!ops.handleExpeditionAction('buy:dust_cache'));
  ops.handleExpeditionAction('weekly');
  ops.handleExpeditionAction('market');
  const offers = ops.renderFractureOpsPanel();
  assert(offers.includes('42 coins in town.'));
  for (const rate of ['1.2', '1.5', '2.0']) assert.equal(offers.split(rate + '× for 1h').length, 3);
  assert.equal(offers.split('Time runs offline.').length, 7);
  const materials = client.state.materials;
  const cap = client.getStackCap('etc', 'starGlassChip');
  materials.upgradeDust = client.getStackCap('etc', 'upgradeDust');
  materials.starGlassChip = 0;
  materials.starGlassChip = (client.getInventoryCapacity('etc') - client.getInventoryUsedSlots('etc')) * cap;
  assert(ops.renderFractureOpsPanel().includes('Etc inventory is full.'));
  assert(!ops.handleExpeditionAction('buy:dust_cache'));
  assert.strictEqual(buyer.currency, 10000);
  client.state.materials.starGlassChip -= cap;
  assert(ops.handleExpeditionAction('buy:dust_cache'));
  assert.strictEqual(buyer.currency, 9820);
  assert(ops.handleExpeditionAction('buy:equipment_slot_coupon_offer'));
  assert(!ops.handleExpeditionAction('buy:equipment_slot_coupon_offer'));
  assert.strictEqual(buyer.currency, 9170);
  assert.strictEqual(client.state.consumables.equipment_slot_coupon, 1);
  assert(ops.renderFractureOpsPanel().includes('Owned Equipment Coupon Offer'));

  const ui = Object.create(ProjectStarfallUi.prototype);
  ui.engine = next;
  ui.snapshot = { state: next.state };
  ui.expeditionView = true;
  const html = ui.renderFractureOpsPanel();
  assert(html.includes('12 regular') && html.includes('4 groups') && html.includes('Core'));
  assert(html.includes('50%') && html.includes('spawn') && html.includes('stack'));
  for (const choice of choices) assert(html.includes(`data-starfall-expedition="${choice.id}"`));
  const actions = [];
  ui.drawCanvasButton = (ctx, label, x, y, w, h, region) => {
    assert(x >= 0 && x + w <= 290 && h >= 36);
    actions.push(region.action);
  };
  ui.drawRoundRect = () => {};
  ui.drawCanvasText = (ctx, value, x, y, options) => {
    assert(options.maxWidth > 100 && options.maxWidth + x < 290);
    return y + options.lineHeight;
  };
  assert(ui.drawBetaCanvas({}, 0, 0, 290) > 200);
  assert.deepStrictEqual(actions, ['weekly', ...choices.map((choice) => choice.id), 'standard', 'boss']);
  ui.showExpeditionView = () => {};
  ui.getPortalTransitionTarget = () => ({ mapId: 'endlessRift', label: 'Rift', portal: { id: 'test' } });
  ui.closePanel = () => { ui.pendingRiftPortal = null; };
  ui.recordControlOnboardingEvent = () => {};
  ui.runMapTransition = (mapId, label, travel) => travel();
  let entered = 0;
  ui.engine.usePortal = () => { entered += 1; return true; };
  assert(ui.startPortalTransition('test'));
  assert.strictEqual(entered, 0, 'entry waits for a risk choice');
  assert(ui.handleExpeditionAction('volatile'));
  assert.strictEqual(entered, 1);
  assert.strictEqual(ui.engine.getExpeditionOverview().choice, 'volatile');
} finally {
  Date.now = realNow;
  if (originalZone == null) delete process.env.TZ;
  else process.env.TZ = originalZone;
}

console.log('Starfall expedition timers, checkpoints, challenges, rewards and touch controls passed.');
