'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const { getQuestTrackerEntries } = require('../../js/games/project-starfall/ui/hud.js');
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
    focusTypes.add(focus.type);
    const pause = 500000;
    clock += pause;
    engine.holdMenuClocks(pause);
    const continued = resume(engine, 600000);
    clock += 15000;
    if (focus.type !== 'timedClear') continued.recordDungeonObjectiveProgress(focus.type, focus.goal);
    continued.finalizeDungeonTimedObjectives(continued.state.dungeons.currentRun);
    const objectives = continued.state.dungeons.currentRun.objectives;
    assert(objectives.swift_clear.complete, 'only active time counts towards the bonus');
    assert(objectives[focus.id].complete);
  }
  assert.strictEqual(focusTypes.size, data.DUNGEONS.length);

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
  assert(continued.enterBossEncounter('rimewarden', { admin: true }));
  continued.defeatEnemy(continued.getActiveBossEncounterEnemy());
  assert(!continued.getExpeditionOverview().bosses.find((row) => row.name === 'Rimewarden').record);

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
      for (const key of Object.keys(action.footprint)) assert.strictEqual(cue[key], action.footprint[key]);
      run.updateEffects(1.5);
      run.updateRiftSurge(1.5);
      assert.strictEqual(hits, 0, 'the warning cannot deal damage');
      if (dodge) player.x += 500;
      run.updateEffects(0.11);
      run.updateRiftSurge(0.11);
      assert.strictEqual(hits, dodge ? 0 : 1, 'the locked warning must match contact');
    }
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

  const ui = Object.create(ProjectStarfallUi.prototype);
  ui.engine = next;
  ui.snapshot = { state: next.state };
  ui.expeditionView = true;
  const html = ui.renderFractureOpsPanel();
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
