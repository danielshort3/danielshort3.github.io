'use strict';

const assert = require('assert/strict');
const fs = require('fs');
const Module = require('module');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const party = require('../../js/games/project-starfall/engine/party.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { prepareTrainingPlayer } = require('./project-starfall-training-harness.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');

{
  const previous = global.document;
  try {
    global.document = { body: {} };
    const canvas = {};
    const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), {
      elements: { hud: {}, canvas }, activePanel: 'partyPanel', openWindows: ['partyPanel'],
      clearHoldInputs() {}, focusPanelAction() {}, requestCanvasDraw() {},
      syncTouchPanel() { this.opened = true; }
    });
    Object.defineProperty(ui, 'isModalOpen', { value: true });
    assert(ui.focusMenuControls({ target: canvas, preventDefault() {} }));
    assert(ui.opened && ui.keyboardPanel === 'partyPanel');
    let inSheet = true;
    let casts = 0;
    let resets = 0;
    const target = {
      closest: selector => selector.includes('[data-starfall-action]') ? target : null,
      dataset: { starfallAction: 'party' },
      getAttribute: key => key === 'data-starfall-action' ? 'party' : null,
      hasAttribute: key => key === 'data-starfall-action'
    };
    Object.assign(ui, {
      root: { contains: () => true }, handleItemContextMenuDomClick: () => false,
      getForegroundDomPromptElement: () => null, focusCanvas: () => { resets += 1; },
      handleAction(action) { assert.equal(action, 'party'); casts += 1; }
    });
    ui.elements.touchSheet = { contains: node => inSheet && node === target };
    ui.handleClick({ target });
    assert.equal(casts, 1);
    assert.equal(resets, 0, 'Let the party sheet retain focus when Use goes on cooldown.');
    inSheet = false;
    ui.handleClick({ target });
    assert.equal(casts, 2);
    assert.equal(resets, 1, 'Keep the HUD shortcut returning to the canvas.');
  } finally {
    if (previous === undefined) delete global.document;
    else global.document = previous;
  }
}

function checkPartyReturn(createEngine, fps) {
  const engine = createEngine(null, data);
  prepareTrainingPlayer(data, engine, 'guardian', 31);
  assert(engine.findPrototypeParty());
  assert(engine.startDungeon('emberjaw_lair'));
  const player = engine.state.player;
  const [member] = engine.getActivePrototypePartyMembers();
  const enemy = engine.createEnemy(data.ENEMIES.find(item => item.id === 'ashCrawler'), { x: 120, y: 0 });
  engine.enemies = [enemy];
  const place = (actor, x) => {
    actor.x = x;
    engine.snapGroundBodyToPlatform(actor, engine.runtime.platforms[0]);
  };
  // A skill can begin up to 28 units beyond ordinary reach. At the limit
  // of pursuit, one more unit must make this particular target ineligible.
  place(enemy, 120);
  const aim = engine.enemyCenter(enemy);
  for (const classId of ['fighter', 'archer']) {
    const probe = { ...member, classId, targetEnemyUid: '' };
    const reach = engine.getPartyMemberAttackRange(probe) + 28;
    probe.x = aim.x + reach - probe.w / 2;
    probe.y = aim.y - probe.h / 2;
    player.x = probe.x + 2400;
    player.y = probe.y;
    assert.equal(engine.findPartyMemberTarget(probe, 0), enemy, 'retain reachable targets at the edge');
    player.x += 1;
    assert.equal(engine.findPartyMemberTarget(probe, 0), null, 'skip a foe beyond the maximum skill reach');
  }
  // A single western target and a straight floor isolate the turn at 2,400.
  place(player, 3301);
  place(member, 900);
  member.mode = 'engage';
  const hp = member.hp;
  const advance = () => {
    clock += 1000 / fps;
    engine.updatePartyMemberAi(member, 0, 1 / fps, clock / 1000);
  };
  for (let i = 0; i < 5 * fps; i += 1) {
    const x = member.x;
    advance();
    assert(member.x > x, 'a returning ally must not run back toward the western enemy at the leash boundary');
    assert(member.x - x < 400 / fps, 'rejoining uses normal movement');
  }
  assert.equal(member.hp, hp);
  // With a viable target further east, start fighting on the way back.
  place(member, 900);
  const nearby = engine.createEnemy(data.ENEMIES.find(item => item.id === 'ashCrawler'), { x: 3110, y: 0 });
  place(nearby, 3110);
  engine.enemies.push(nearby);
  for (let i = 0; i < 2 * fps; i += 1) advance();
  assert.equal(member.targetEnemyUid, engine.getEnemyRuntimeId(nearby), 'rejoin combat before reaching formation');
  assert.equal(member.mode, 'engage');
}

// Exercise the standalone engine's embedded party-state fallback as well.
const enginePath = require.resolve('../../js/games/project-starfall/project-starfall-engine.js');
const fallbackModule = new Module(enginePath, module);
fallbackModule.filename = enginePath;
fallbackModule.paths = Module._nodeModulePaths(require('path').dirname(enginePath));
const localRequire = Module.createRequire(enginePath);
fallbackModule.require = (id) => id === './engine/party.js' ? {} : localRequire(id);
fallbackModule._compile(fs.readFileSync(enginePath, 'utf8'), enginePath);

let cases = 0;
const originalNow = Date.now;
let clock = 1700000000000;
Date.now = () => clock;
try {
  {
    const view = createProjectStarfallEngine(null, data);
    assert(view.chooseClass('fighter'));
    Object.assign(view.state.player, { level: 65, advancedClassId: 'guardian' });
    Object.assign(view.state.skills, { guardian_impact_guard: 3, guardian_shield_wall: 5 });
    view.invalidateStatsCache();
    view.state.player.mp = view.getStats().maxMp;
    assert(view.findPrototypeParty());
    const panel = Object.assign(Object.create(ProjectStarfallUi.prototype), { engine: view });
    const read = () => {
      panel.snapshot = view.getOverlaySnapshot({ openPanels: ['partyPanel'], activePanel: 'partyPanel' });
      return panel.getCanvasPanelCacheStateKey('partyPanel');
    };
    const previous = Object.getOwnPropertyDescriptor(performance, 'now');
    try {
      Object.defineProperty(performance, 'now', { configurable: true, value: () => clock });
      view.running = true;
      clock += 6000;
      const key = read();
      const member = view.state.party.members[0];
      const hp = member.hp;
      member.hp -= 7;
      clock += 250;
      assert.notEqual(read(), key, 'a hit changes the visible roster without a party revision');
      const ally = panel.snapshot.party.activeMembers[0];
      assert.equal(ally.hp, hp - 7);
      assert.match(panel.renderPartyPanel(), /nearby combat/);
      assert(view.usePartySkill());
      read();
      assert(panel.snapshot.party.activeMembers[0].attack > ally.attack);
      clock += 13000;
      const cooldown = read();
      assert.equal(panel.snapshot.party.activeMembers[0].attack, ally.attack);
      assert.equal(panel.snapshot.party.groupBuffs.length, 0);
      assert(!panel.getPartySkillState().ready);
      clock += 60000;
      assert.notEqual(read(), cooldown);
      assert(panel.getPartySkillState().ready);
      assert.equal(view.getOverlaySnapshot({ openPanels: [] }).party.activeMembers.length, 0);
    view.damagePartyMember(member, member.hp, 'test');
    const down = read();
    assert.match(panel.renderPartyPanel(), /Down 4s/);
    assert(!panel.renderPartyPanel().includes('Down · HP'));
    clock += 1000;
    assert.notEqual(read(), down, 'a visible recovery second must invalidate the party card');
    assert.match(panel.renderPartyPanel(), /Down 3s/);
    assert(view.getPartyMemberIndicator(member).text.includes('Down 3s'));
    clock += 3000;
    view.updatePrototypeParty(1 / 60);
    read();
    assert(!panel.renderPartyPanel().includes('Down '));
    assert.equal(member.hp, member.maxHp);
    } finally {
      view.running = false;
      if (previous) Object.defineProperty(performance, 'now', previous);
      else delete performance.now;
    }
  }
  for (const classId of ['archer', 'mage']) {
    for (const level of [3, 6]) {
      const fresh = party.createPartyMemberState({ id: 'new-' + classId, classId, level }, 0, { data });
      assert(fresh.maxHp > 1 && fresh.hp === fresh.maxHp, 'new companions begin healthy at their class and level');
      for (const hp of [0, 1, 37]) {
        const copy = party.createPartyMemberState({ ...fresh, hp, mode: hp ? 'follow' : 'down', defeatedUntil: 1700000008 }, 0, { data });
        assert.equal(copy.hp, hp, 'party state restoration preserves explicit HP including defeated zero');
        assert.equal(copy.defeatedUntil, 1700000008, 'state restoration preserves recovery deadline');
      }
      assert.equal(party.createPartyMemberState({ ...fresh, hp: 55, maxHp: 75 }, 0, { data }).maxHp, 75, 'explicit stored maximum is preserved until runtime class normalization');
      for (const hp of [undefined, null, NaN, Infinity]) {
        const copy = party.createPartyMemberState({ ...fresh, hp }, 0, { data });
        assert.equal(copy.hp, copy.maxHp, 'missing or nonfinite HP initializes fully');
      }
      cases += 1;
    }
  }
  for (const createEngine of [createProjectStarfallEngine, fallbackModule.exports.createProjectStarfallEngine]) {
    for (const fps of [30, 60, 120]) checkPartyReturn(createEngine, fps);
    clock = 1700000000000;
    const game = createEngine(null, data);
    prepareTrainingPlayer(data, game, 'guardian', 25);
    assert(game.findPrototypeParty());
    const initial = game.getActivePrototypePartyMembers();
    assert.equal(initial.length, 3);
    assert(initial.every(member => member.maxHp > 1 && member.hp === member.maxHp));
    const random = Math.random;
    try {
      Math.random = () => assert.fail('viewing command values cannot spend combat rolls');
      const snapshot = game.getPartySnapshot();
      assert.deepEqual(Array.from(snapshot.recruitLevels), [23, 27]);
      assert(snapshot.activeMembers.every((member) => member.attack > 0));
      const before = snapshot.activeMembers.map((entry) => entry.attack);
      assert(game.setPartyCommand('burst_window'));
      const boosted = game.getPartySnapshot();
      assert(boosted.activeMembers.every((entry, i) => entry.attack > before[i]));
      assert(game.setPartyCommand('balanced'));
    } finally {
      Math.random = random;
    }
    const partyUi = Object.assign(Object.create(ProjectStarfallUi.prototype), { engine: game });
    for (const command of data.PARTY_COMMANDS) {
      game.setPartyCommand(command.id);
      partyUi.snapshot = game.snapshot();
      const html = partyUi.renderPartyPanel().replace(/<[^>]+>/g, ' ');
      assert(html.includes(command.summary), command.name);
      assert(html.includes('Lv 23–27') && html.includes('Reroll replaces'));
      assert(html.includes('AI') && html.includes('ATK'));
      for (const actor of initial) assert(html.includes('HP ' + actor.hp + '/' + actor.maxHp));
    }
    assert.match(data.PARTY_COMMANDS.find((item) => item.id === 'burst_window').summary, /8%/);
    assert.doesNotMatch(data.PARTY_COMMANDS.find((item) => item.id === 'focus_boss').summary, /mark|break/);
    assert(game.setPartyCommand('balanced'));
    assert(!game.rerollPrototypeParty() && !game.findPrototypeParty());
    const wait = game.getPartyState().finderReadyAt;
    assert(game.clearPrototypeParty());
    assert.equal(game.getPartyState().finderReadyAt, wait);
    assert(!game.findPrototypeParty());
    const panel = Object.assign(Object.create(ProjectStarfallUi.prototype), {
      engine: game, snapshot: game.snapshot(), getCanvasPanelSnapshotRevision: () => 1
    });
    const key = () => panel.getCanvasPanelCacheStateKey('partyPanel');
    const disabled = key();
    clock += 5000;
    assert.notEqual(key(), disabled, 'a warm party panel restores its button after the finder delay');
    assert(game.findPrototypeParty());
    const wounded = game.state.party.members[0];
    game.damagePartyMember(wounded, wounded.hp - 1, 'test');
    const resumed = createEngine(null, data);
    assert(resumed.restore(game.serialize()));
    assert.equal(resumed.state.party.members[0].hp, 1);
    assert(!resumed.rerollPrototypeParty());
    clock += 5000;
    assert(resumed.rerollPrototypeParty());
    assert(resumed.startDungeon('bramble_depths'));
    clock += 5000;
    const boss = resumed.enemies.find(enemy => enemy.id === 'brambleking');
    boss.hp -= 1;
    const team = resumed.state.party.members;
    assert(!resumed.rerollPrototypeParty() && !resumed.clearPrototypeParty() && !resumed.findPrototypeParty());
    assert.equal(resumed.state.party.members, team);
    resumed.damagePartyMember(team[0], team[0].maxHp, 'test');
    resumed.damagePartyMember(team[1], team[1].maxHp, 'test');
    assert.equal(resumed.state.log.filter(line => line.includes('Keep the Party Up lost')).length, 1);
    const afterLoss = createEngine(null, data);
    assert(afterLoss.restore(resumed.serialize()));
    assert(!afterLoss.rerollPrototypeParty() && !afterLoss.clearPrototypeParty());
    const run = afterLoss.state.dungeons.currentRun;
    assert.equal(run.partyDefeats, 2);
    assert(run.objectives.party_survival.failed);
    afterLoss.finalizeDungeonTimedObjectives(run);
    assert(!run.objectives.party_survival.complete);
    assert(afterLoss.changeMap('starfallCrossing'));
    assert(afterLoss.state.party.members[0].hp < afterLoss.state.party.members[0].maxHp);
    assert(!afterLoss.findPrototypeParty(), 'moving cannot refill a downed ally while it is recovering');

    for (const fps of [30, 60, 120]) {
      for (const level of [3, 6]) {
        clock = 1700000000000;
        const engine = createEngine(null, data);
        prepareTrainingPlayer(data, engine, 'fighter', level);
        engine.state.party.members = ['archer', 'mage'].map((classId, slot) => ({ id: 'training-' + classId, classId, level, slot }));
        engine.changeMap('greenrootMeadow', { silent: true });
        engine.enemies = [];
        const members = engine.getActivePrototypePartyMembers();
        assert(members.every((member) => member.level === level && member.hp === member.maxHp), 'real training setup preserves levels and starts companions healthy');
        assert.equal(engine.getSpawnGroupPartySize(), 3);
        const group = { population: 4, partyScaling: 'section-count', partyBonusPerMember: 1, maxPopulation: 6 };
        assert.equal(engine.getSpawnGroupPopulationTarget(group), 6);
        const member = members[0];
        engine.damagePartyMember(member, member.hp + 5, 'recovery-regression');
        const deadline = member.defeatedUntil;
        assert.equal(member.hp, 0, 'real damage defeats companion');
        assert(deadline > clock / 1000, 'defeat establishes future recovery time');
        assert.equal(engine.getSpawnGroupPartySize(), 2, 'dead member does not count toward living population');
        assert.equal(engine.getSpawnGroupPopulationTarget(group), 5);
        // A corpse below the world must also remain down until recovery.
        member.y = engine.runtime.worldHeight + 200;
        member.grounded = false;
        member.groundedPlatformId = '';
        member.groundedPlatformIndex = -1;
        const x = member.x;
        const y = member.y;
        const start = clock;
        for (let frame = 1; start + frame * 1000 / fps < deadline * 1000 - 0.001; frame += 1) {
          clock = start + frame * 1000 / fps;
          engine.normalizePartyMemberRuntime(member, 0);
          engine.updatePartyMemberAi(member, 0, 1 / fps, clock / 1000, { liveEnemies: [] });
          assert.equal(member.hp, 0, 'AI must not revive before deadline');
          assert.equal(member.mode, 'down');
          assert.equal(member.defeatedUntil, deadline);
          assert.equal(member.x, x, 'defeated companion cannot move');
          assert.equal(member.y, y, 'defeated companion cannot move');
        }
        clock = deadline * 1000;
        engine.updatePartyMemberAi(member, 0, 1 / fps, clock / 1000, { liveEnemies: [] });
        assert.equal(member.hp, member.maxHp, 'recovery restores HP at deadline');
        assert.notEqual(member.mode, 'down');
        assert.equal(member.defeatedUntil, 0, 'recovery consumes deadline');
        assert.equal(engine.getSpawnGroupPartySize(), 3);
        assert.equal(engine.getSpawnGroupPopulationTarget(group), 6);
        engine.damagePartyMember(member, 7, 'after-recovery');
        const woundedHp = member.hp;
        clock += 1000 / fps;
        engine.updatePartyMemberAi(member, 0, 1 / fps, clock / 1000, { liveEnemies: [] });
        assert.equal(member.hp, woundedHp, 'next AI update cannot repeat the recovery heal');
        cases += 1;
      }
    }
  }
} finally {
  Date.now = originalNow;
}
console.log('Starfall party recovery: ' + cases + ' creation and real knockout/recovery cases pass across 30/60/120 FPS.');
