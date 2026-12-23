'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi, KEYBIND_STORAGE_KEY } = require('../../js/games/project-starfall/project-starfall-ui.js');
const { createDefaultKeybinds, normalizeKeybinds } = require('../../js/games/project-starfall/ui/keybindings.js');
const { createUpgradeUiHelpers } = require('../../js/games/project-starfall/ui/upgrades.js');

function createUi() {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass('fighter'));
  const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), {
    engine,
    keybinds: createDefaultKeybinds(),
    snapshot: engine.snapshot(),
    elements: { canvas: null },
    canvasHitRegions: [],
    selectedCharacterSlotId: 'slot_1',
    characterCreateDraft: { active: false },
    openWindows: [],
    messages: [],
    showToast(message) { this.messages.push(message); },
    render() {},
    renderCommandPanel() {},
    queueUiRefresh() {},
    requestCanvasDraw() {},
    focusCanvas() {}
  });
  return ui;
}

function testQuestChoice() {
  const ui = createUi();
  const game = ui.engine;
  const { player, progress } = game.state;
  player.level = 85;
  const visit = (map, quest) => {
    const required = game.getQuestRequiredIds(data.QUESTS.find(entry => entry.id === quest));
    Object.assign(progress, { activeQuestId: '', completedQuestIds: [...required], claimedQuestIds: [...required] });
    game.changeMap(map);
    assert(game.setQuestGuideTarget('quest', quest));
  };
  let zones = 0;
  for (const map of data.MAPS) {
    const plinko = map.questNpcs?.find(npc => npc.servicePanelId === 'plinko');
    const keeper = plinko && map.questNpcs.find(npc => npc.questIds?.length && Math.abs(npc.x - plinko.x) === 120);
    if (!keeper) continue;
    zones++;
    visit(map.id, keeper.questIds[0]);
    const npc = game.getQuestNpcById(keeper.id);
    const offsets = [0, 7, 8, 22, 59, 60, 61, 98, 112, 113, 120];
    for (const dx of [...offsets, ...offsets.reverse()]) {
      game.placePlayerOnRuntimePlatform(npc.platformIndex, npc.x + dx + (npc.w - player.w) / 2);
      const expected = dx <= 60 ? npc.id : plinko.id;
      assert.equal(game.updateActiveStation().questNpcId, expected);
      assert(game.talkToNpc({ silent: true }));
      const prompt = game.consumeQuestNpcPrompt();
      if (dx >= 113) {
        assert.equal(game.lastInteractionPanelId, 'plinko');
        continue;
      }
      assert.equal(prompt.npcId, expected);
      assert(!game.lastInteractionOpenedPanel);
      if (dx >= 8) {
        assert(ui.setQuestPrompt(prompt));
        const other = expected === npc.id ? plinko.id : npc.id;
        assert(ui.switchQuestConversation(1));
        assert.equal(ui.questPrompt.npcId, other);
        assert(ui.switchQuestConversation(-1));
        assert.equal(ui.questPrompt.npcId, expected);
        assert(!progress.activeQuestId);
        ui.declineQuestPrompt();
      }
    }
  }
  assert.equal(zones, 6);
  const story = 'astral_indexing';
  const hunt = 'mapKill:astralArchive';
  visit('astralArchive', story);
  const npc = game.getQuestNpcById('astral_scribe');
  game.placePlayerOnRuntimePlatform(npc.platformIndex, npc.x);
  assert(game.acceptQuestFromNpc(npc.id, hunt));
  assert(game.setQuestGuideTarget('quest', story));
  assert(game.talkToNpc());
  assert(ui.setQuestPrompt(game.consumeQuestNpcPrompt()));
  assert.equal(ui.questPrompt.questId, story);
  assert(game.setQuestGuideTarget('mapKill', 'astralArchive'));
  assert.equal(ui.questPrompt.questId, story, 'a guidance change cannot retarget a visible offer');
  assert(ui.switchQuestConversation(1));
  assert.equal(ui.questPrompt.questId, hunt);
  player.x += 600;
  assert(!ui.switchQuestConversation(1));
  assert(!ui.holdsQuestConversation());
  player.x -= 600;
  assert(game.acceptQuestFromNpc(npc.id, story));
  for (let i = 0; i < 38; i++) {
    const monster = data.ENEMIES.find(entry => entry.id === (i % 2 ? 'indexScribe' : 'lumenSentinel'));
    game.defeatEnemy(game.createEnemy(monster, { x: 850, platformIndex: 0 }));
  }
  assert.equal(game.getQuestNpcPrompt(npc.id, 'claim', story).title, 'Astral Indexing');
  assert.equal(game.getQuestNpcPrompt(npc.id, 'claim', hunt).action, 'claim');
  assert(game.claimQuestRewardFromNpc(npc.id, story));
  assert(game.claimQuestRewardFromNpc(npc.id, hunt));
  assert(!game.getQuestNpcPrompt(npc.id, 'claim', story, { silent: true }));
}

function testQuestReading() {
  function field() {
    const ui = createUi();
    const game = ui.engine;
    game.changeMap('greenrootMeadow');
    const npc = game.getQuestNpcById('greenroot_guide');
    game.placePlayerOnRuntimePlatform(npc.platformIndex, npc.x);
    const hunt = 'mapKill:greenrootMeadow';
    const open = () => ui.openQuestNpcPrompt(npc.id, hunt, 'accept');
    return { ui, game, npc, hunt, open };
  }
  const { ui, game, npc, hunt, open } = field();
  const player = game.state.player;
  const key = code => ui.handleKeyboard({ code, preventDefault() {} }, true);
  player.x = npc.x + 600;
  assert(!game.acceptQuestFromNpc(npc.id, hunt), 'a local Hunt also requires proximity');
  assert(!open() && !ui.holdsQuestConversation());
  player.x = npc.x;
  key('ArrowRight');
  assert(game.input.right);
  assert(open() && ui.holdsQuestConversation());
  assert(!game.input.right);
  key('ArrowLeft');
  key('ControlLeft');
  assert(!game.input.left && !game.input.attack && !ui.dispatchTouchControlAction('moveRight', true));
  assert(!ui.handleAction('attack'), 'a direct hotbar action cannot attack during reading');
  const buff = game.setTimedBuff('guardTonic', 8);
  game.state.party.nextAssistAt = buff;
  player.hp = 50;
  const enemy = game.enemies[0];
  const x = enemy.x;
  let updates = 0;
  let hidden = false;
  Object.assign(game, {
    lastFrame: 100, running: true,
    shouldPauseCombat: () => ui.holdsQuestConversation() || hidden,
    draw() {}, scheduleNextFrame() {}, update() { updates += 1; }
  });
  game.frame(15100);
  assert.equal(updates, 0);
  assert.equal(player.buffs.guardTonic, buff + 15);
  assert.equal(game.state.party.nextAssistAt, buff + 15);
  assert.equal(player.hp, 50);
  assert.equal(enemy.x, x);
  key('Escape');
  assert(!ui.questPrompt && !ui.holdsQuestConversation() && !game.input.right && !game.input.attack);
  hidden = true;
  game.frame(30100);
  hidden = false;
  game.frame(60100);
  assert.equal(updates, 0, 'discard the return interval exactly once');
  assert.equal(player.buffs.guardTonic, buff + 60);
  game.frame(60150);
  assert.equal(updates, 1);
  game.running = false;
  assert(open());
  key('KeyY');
  assert(!ui.questPrompt && game.getMapKillQuestSnapshot('greenrootMeadow').active);
  assert(!ui.confirmQuestPrompt());
  assert(ui.openQuestNpcPrompt(npc.id, 'first_steps', 'active'));
  key('KeyN');
  assert(!ui.questPrompt && !ui.holdsQuestConversation());
  for (const change of ['map', 'slot', 'reload', 'conflict', 'moved', 'already taken']) {
    const row = field();
    assert(row.open());
    if (change === 'map') row.game.changeMap('starfallCrossing');
    if (change === 'slot') row.ui.selectedCharacterSlotId = 'slot_2';
    if (change === 'reload') assert(row.game.restore(row.game.serialize()));
    if (change === 'conflict') row.ui.setRosterIssue('conflict');
    if (change === 'moved') row.game.state.player.x += 500;
    if (change === 'already taken') assert(row.game.startMapKillQuest('greenrootMeadow'));
    assert(!row.ui.confirmQuestPrompt(), change);
    assert(!row.ui.questPrompt && !row.ui.holdsQuestConversation(), change);
    assert.equal(row.game.getMapKillQuestSnapshot('greenrootMeadow').active, change === 'already taken', change);
  }
  ui.setQuestPrompt({ action: 'active', title: 'Preview' });
  assert(!ui.holdsQuestConversation() && !ui.isGameInputBlocked());
}

function testSlotDropFallback() {
  const { getDomSlotPayloadDropAction } = require('../../js/games/project-starfall/ui/inventory-drag-drop.js');
  const slot = { isInventorySlot: true, inventorySlotTab: 'cards' };
  assert.equal(getDomSlotPayloadDropAction(slot, {}).tab, 'cards');
  assert.equal(getDomSlotPayloadDropAction({ isStorageSlot: true, storageSlotTab: 'unknown' }, null).tab, 'equipment');
  assert.equal(getDomSlotPayloadDropAction(slot, {}, { normalizeInventoryTab: () => 'usable' }).tab, 'usable');
}

function testInputOwnership() {
  const ui = createUi();
  const { engine } = ui;
  const key = (code, down = true, options) => ui.handleKeyboard({ code, preventDefault() {}, ...options }, down);
  ui.isStartScreenOpen = true;
  key('KeyD');
  key('Escape');
  assert(!engine.input.right && !ui.isCommandOpen, 'the title owns input until the character enters play');
  ui.isStartScreenOpen = false;
  key('ArrowRight');
  key('KeyD');
  key('ArrowRight', false);
  assert(engine.input.right, 'D still holds Right');
  ui.dispatchTouchControlAction('moveRight', true);
  key('KeyD', false, { target: { closest: () => ({}) } });
  assert(engine.input.right, 'touch still holds Right after a keyboard release in a text field');
  ui.dispatchTouchControlAction('moveRight', false);
  assert(!engine.input.right);

  engine.changeMap('greenrootMeadow');
  const npc = engine.getQuestNpcSnapshot('greenrootMeadow').npcs.find((entry) => entry.id === 'greenroot_guide');
  engine.state.player.x = npc.x;
  engine.state.player.y = npc.y - engine.state.player.h + npc.h;
  key('ArrowRight');
  key('KeyY');
  assert.equal(ui.questPrompt.questId, 'first_steps');
  assert(!engine.input.right && ui.holdsQuestConversation(), 'reading releases movement before the encounter pauses');
  key('ArrowRight', false);
  assert(!engine.input.right, 'release reaches the game while talking');
  key('KeyY', true, { repeat: true });
  assert(ui.questPrompt, 'holding the Talk key cannot also accept a dialogue choice');
  assert(!ui.dispatchTouchControlAction('attack', true), 'reading cannot queue a touch attack');
  assert(!engine.input.attack && ui.questPrompt && !engine.pendingPlayerAttack);
  ui.dispatchTouchControlAction('attack', false);
  engine.advancePendingBasicAttack(Infinity);
  engine.state.player.combatLockUntil = 0;
  key('Escape');
  assert(!ui.questPrompt && !ui.isCommandOpen, 'Escape dismisses only the foreground prompt');
  key('ArrowRight', true, { repeat: true });
  assert(!engine.input.right, 'keyboard repeat does not restart cleared movement');
  ui.isCommandOpen = true;
  assert(ui.dispatchTouchControlAction('moveLeft', true));
  assert(engine.input.left);
  ui.dispatchTouchControlAction('moveLeft', false);
  ui.isCommandOpen = false;
  const drop = engine.dropLootItem({ ...engine.state.equipment.weapon, uid: 'tap_loot' }, engine.state.player);
  drop.airborne = false;
  // This checks the input edge, independent of randomized loot scatter.
  drop.x = engine.state.player.x + engine.state.player.w / 2;
  drop.y = engine.state.player.y + engine.state.player.h - 18;
  for (const [id, input] of [['moveUp', 'up'], ['moveDown', 'down'], ['loot', 'loot']]) {
    assert(ui.dispatchTouchControlAction(id, true));
    assert(engine.input[input]);
    ui.dispatchTouchControlAction(id, false);
    assert(!engine.input[input]);
  }
  assert(engine.state.inventory.some((item) => item.uid === 'tap_loot'),
    'a Loot press and release between simulation ticks collects a nearby item');
  assert(ui.dispatchTouchControlAction('interact', true));
  assert(ui.questPrompt);
  key('Escape');
  key('F3', true, { altKey: true });
  key('F3', true, { altKey: true, repeat: true });
  assert.equal(engine.combatGeometryDebug, true);
  key('F3', true, { altKey: true });
  assert.equal(engine.combatGeometryDebug, false);

  engine.canvasPointToWorld = () => ({ x: npc.x, y: npc.y });
  const touch = { pointerType: 'touch', pointerId: 7, clientX: 64, clientY: 64, preventDefault() {}, stopPropagation() {} };
  ui.handleCanvasPointerDown(touch);
  ui.handleCanvasPointerUp(touch);
  assert.equal(ui.questPrompt.questId, 'first_steps', 'a direct touch invokes the same nearby NPC interaction');
  key('Escape');
  engine.canvasPointToWorld = () => ({ x: -900, y: -900 });
  engine.state.player.activePortalId = 'nearby';
  engine.usePortal = () => assert.fail('an empty tap cannot travel through a nearby portal');
  ui.handleCanvasPointerDown(touch);
  ui.handleCanvasPointerUp(touch);
  key('KeyJ');
  ui.handlePointerCancel({ pointerId: 72 });
  assert(engine.input.attack, 'an unrelated pointer cannot release a key');
  key('KeyJ', false, { target: { closest: () => ({}) } });
  assert(!engine.input.attack);
}

function testCanvasPressOwnership() {
  const ui = createUi();
  ui.windowDragStats = {};
  const press = (pointerId = 7, button = 0, extra = {}) => ({
    pointerId, button, pointerType: 'mouse', isPrimary: true,
    clientX: 25, clientY: 25, preventDefault() {}, ...extra
  });
  ui.getCanvasPoint = event => ({ x: event.clientX, y: event.clientY });
  const run = [];
  ui.executeCanvasRegion = region => run.push(region.type);
  for (const type of ['skill-modifier-unlock', 'shop-sell-bulk', 'shop-buy-entry', 'stat-upgrade',
    'card-upgrade', 'season-claim', 'waiting-rewards', 'upgrade-prompt-confirm', 'confirm-prompt-confirm']) {
    const region = { type, x: 20, y: 20, w: 40, h: 30 };
    ui.findCanvasRegion = () => region;
    const down = (...args) => ui.handleCanvasPointerDown(press(...args));
    const up = (...args) => ui.handleCanvasPointerUp(press(...args));
    const count = run.length;
    for (const button of [1, 2]) {
      down(7, button);
      up(7, button);
      down();
      up(7, button);
    }
    down();
    up(8);
    ui.handleCanvasPointerCancel(press());
    up();
    down();
    up(7, 0, { clientX: 200 });
    down();
    ui.handleCanvasPointerCancel(press(7, 0, { type: 'lostpointercapture' }));
    up();
    down();
    ui.clearHoldInputs();
    up();
    down();
    down(8, 0, { pointerType: 'touch', isPrimary: false });
    up(8);
    up();
    assert.equal(run.length, count, type + ' should ignore auxiliary buttons, foreign pointers, blur, and cancellation');
    down();
    up();
    up();
    assert.equal(run.length, count + 1, type + ' should commit exactly once');
  }
}

function testDesktopShortcuts() {
  const ui = createUi();
  const { engine } = ui;
  const dispatch = (code, modifiers = {}, down = true) => {
    let consumed = false;
    ui.handleKeyboard({ code, ...modifiers, preventDefault() { consumed = true; } }, down);
    return consumed;
  };
  const modifiers = [{ ctrlKey: true }, { metaKey: true }, { altKey: true }];
  for (const modifier of modifiers) {
    for (const code of ['KeyS', 'KeyJ', 'KeyD', 'ArrowLeft']) {
      assert(!dispatch(code, modifier));
      assert(!engine.input.down && !engine.input.attack && !engine.input.right && !engine.input.left);
    }
  }
  dispatch('KeyD');
  assert(engine.input.right);
  dispatch('KeyD', { ctrlKey: true }, false);
  assert(!engine.input.right, 'a modifier pressed later cannot strand an existing hold');
  dispatch('ShiftLeft', { shiftKey: true });
  assert(engine.input.attack);
  dispatch('ShiftLeft', {}, false);
  assert(!dispatch('F3', { ctrlKey: true, altKey: true }));
  assert(!engine.combatGeometryDebug);
  assert(dispatch('F3', { altKey: true }));
  assert(engine.combatGeometryDebug);

  ui.refreshConfirmPromptUi = () => {};
  let accepted = 0;
  for (const code of ['KeyY', 'Enter']) {
    ui.openConfirmPrompt({ onConfirm() { accepted += 1; return true; } });
    for (const modifier of modifiers) {
      assert(!dispatch(code, modifier));
      assert(!dispatch('KeyN', modifier));
      assert(ui.confirmPrompt, 'browser commands must leave the pending decision untouched');
    }
    assert(dispatch(code));
    assert(!ui.confirmPrompt);
  }
  assert.equal(accepted, 2);
  ui.rebindingAction = 'attack';
  ui.captureRebind = () => assert.fail('a browser shortcut cannot replace a binding');
  assert(!dispatch('KeyR', { ctrlKey: true }));
}

function testJumpChords() {
  for (const jump of ['ControlLeft', 'ControlRight', 'Space']) {
    const ui = createUi();
    const { engine } = ui;
    ui.keybinds.jump = [jump];
    const press = (code, extra = {}) => {
      let consumed = false;
      ui.handleKeyboard({ code, ctrlKey: jump !== 'Space', ...extra, preventDefault() { consumed = true; } }, true);
      return consumed;
    };
    const release = code => ui.handleKeyboard({ code }, false);
    assert(press(jump) && engine.input.jump, jump);
    if (jump !== 'Space') {
      const field = { closest: selector => selector.includes('textarea') ? field : null };
      assert(!press('KeyD', { target: field }), 'text fields retain shortcuts');
      assert(!press('KeyD', { metaKey: true }));
      assert(!press('KeyD', { altKey: true }));
      assert(!press('KeyR'), 'unrelated browser shortcuts remain available');
      assert(!press('KeyI'), 'Ctrl cannot toggle a panel');
      assert(press('KeyD') && engine.input.right, 'Ctrl+D steers right while Ctrl is bound to jump');
      release('KeyD');
    }
    assert(press('ArrowLeft') && press('KeyJ'));
    assert(engine.input.left && engine.input.jump && engine.input.attack);
    const { player } = engine.state;
    const x = player.x;
    engine.update(1 / 60);
    assert(player.vy < 0 && !player.grounded && player.x < x, 'take off and move on the first tick');
    assert.equal(engine.pendingPlayerAttack?.facing, -1, 'same-frame attack aims into the jump');
    release(jump);
    assert(!engine.input.jump && engine.input.left && engine.input.attack);
    release('KeyJ');
    release('ArrowLeft');
    assert(!engine.input.left && !engine.input.attack);
  }
}

function testGuideAndLogControls() {
  const ui = createUi();
  const before = global.document;
  try {
    global.document = { body: {} };
    const canvas = ui.elements.canvas = {};
    ui.elements.hud = {};
    ui.focusPanelAction = () => {};
    ui.syncTouchPanel = () => {};
    ui.isModalOpen = true;
    ui.clearHoldInputs = () => {};
    for (const id of ['guide', 'log']) {
      ui.activePanel = id;
      ui.snapshot = ui.engine.getOverlaySnapshot({ openPanels: [id] });
      assert(ui.focusMenuControls({ target: canvas, preventDefault() {} }), id);
      assert.equal(ui.keyboardPanel, id);
    }
    ui.snapshot.state.log = ['A&B', '<img>'];
    const log = ui.renderLogPanel();
    assert.match(log, /data-starfall-log[^>]*tabindex="0"/);
    assert.match(log, /A&amp;B<\/li><li>&lt;img&gt;/);
    assert(!log.includes('aria-live'));
    ui.snapshot.state.log = ['Boss <tag>\nKill · 200 XP\nRoom · ' + 'coins '.repeat(8), 'Travel'];
    assert(ui.renderLogPanel().includes('&lt;tag&gt;<br>Kill · 200 XP<br>Room · '));
    const ctx = { save() {}, restore() {}, measureText: text => ({ width: text.length * 6 }) };
    const cards = [];
    ui.drawRoundRect = (context, x, y, width, height) => { cards.push({ y, height, lines: [] }); };
    ctx.fillText = (text, x, y) => { cards.at(-1).lines.push({ text, y }); };
    const height = ui.drawLogCanvas(ctx, 0, 5, 170);
    assert(cards[0].lines.length > 3);
    assert(cards[0].lines[1].text === 'Kill · 200 XP');
    assert(cards[0].lines.at(-1).y + 14 <= cards[0].y + cards[0].height);
    assert(cards[1].y > cards[0].y + cards[0].height);
    assert.equal(cards[1].height, 34);
    assert(height + 5 >= cards[1].y + cards[1].height);
    ui.snapshot = ui.engine.getOverlaySnapshot({ openPanels: ['guide'] });
    const guide = ui.renderGuidePanel();
    assert(!guide.includes('data-starfall-open-panel="guide"'));
    assert(!guide.includes('data-starfall-open-panel="beta"'));
    assert.equal((guide.match(/data-starfall-open-panel="monsters"/g) || []).length, 4);
    assert(guide.includes('data-starfall-open-panel="quests"'));
    assert(guide.includes('Open Monster Guide for Target Farming'));
    assert(guide.includes('Review Stars') && guide.includes('Reopen Plinko'));
    ui.snapshot.guide = { entries: [{ panelId: 'admin', title: '<test>', detail: '<img>' }] };
    const other = ui.renderGuidePanel();
    assert(other.includes('&lt;test&gt;') && other.includes('&lt;img&gt;'));
    assert(!other.includes('data-starfall-open-panel'));
  } finally {
    global.document = before;
  }
}

function testGrowthTraits() {
  const ui = createUi();
  const game = ui.engine;
  const panel = (...openPanels) => game.getOverlaySnapshot({ openPanels });
  const view = () => {
    ui.snapshot = panel('character');
    return ui.renderCharacterPanel();
  };
  game.state.player.advancedClassId = 'guardian';
  game.state.dungeons.completedDungeonIds = ['emberjaw_lair', 'gearworks_vault'];
  game.recalculateVitals();
  ui.openWindows = ['character'];
  ui.activePanel = 'character';
  ui.characterPanelTab = 'growth';
  ui.renderPanel = () => {};
  ui.root = { contains: () => true };
  const click = id => ui.handleClick({
    target: {
      closest() { return this; },
      dataset: { starfallTrait: id },
      getAttribute: attr => attr === 'data-starfall-trait' ? id : null,
      hasAttribute: attr => attr === 'data-starfall-trait'
    }
  });
  const original = game.getStats().maxHp;
  assert.equal(panel('inventory').roster.traits.length, 0);
  assert.equal(panel('character').roster.slots, data.ROSTER_TRAIT_SLOTS);
  assert.equal(panel('character').roster.traits.length, data.ROSTER_TRAITS.length);
  assert.deepEqual(panel('character').roster, panel('beta', 'character').roster);
  assert.equal(panel('character').market.listings.length, 0);
  const initial = view();
  assert(initial.includes('Use Guardian Bulwark'));
  assert(!initial.includes('data-starfall-trait="berserker_fervor"'));
  click('berserker_fervor');
  assert.deepEqual(game.getRosterState().activeTraitIds, []);
  click('guardian_bulwark');
  assert(view().includes('Remove Guardian Bulwark'));
  assert.equal(game.getStats().maxHp, original + 60);
  click('dungeon_veteran');
  assert(view().includes('replaces Guardian Bulwark'));
  click('vaultbreaker');
  assert.deepEqual(panel('character').roster.activeTraitIds, ['dungeon_veteran', 'vaultbreaker']);
  assert(view().includes('Dungeon Vanguard'));
  assert.deepEqual(game.getRosterSynergyBonuses(), { defense: 2, armorBreak: 3 });
  click('vaultbreaker');
  assert.deepEqual(game.getRosterSynergyBonuses(), {});
  assert.deepEqual(panel('character').roster.activeTraitIds, ['dungeon_veteran']);
  assert.equal(panel('equipment', 'quests').roster.traits.length, 0);
}

function testPanelReturn() {
  const ui = createUi();
  const before = global.document;
  const sheet = ui.elements.touchSheet = { dataset: {}, contains: () => true };
  let focused;
  const make = topic => ({
    dataset: { starfallOpenPanel: 'monsters', guideTopic: topic },
    focus() { focused = topic; }
  });
  const body = ui.elements.panelBody = { scrollTop: 0, querySelectorAll: () => [make('other'), make('target')] };
  ui.windowState = {};
  ui.windowZ = 0;
  ui.getFullscreenHost = () => ({ appendChild() {} });
  ui.renderPanel = () => {};
  ui.renderCommandPanel = () => ui.syncTouchPanel();
  ui.refreshUiChangeDerivedSnapshot = () => {};
  ui.isNarrowCommandDeckMode = () => true;
  ui.focusPanelAction = () => { focused = 'first'; };
  ui.focusCanvas = () => { focused = 'canvas'; };
  try {
    global.document = { body: {} };
    ui.keyboardDeck = true;
    ui.openPanel('guide');
    body.scrollTop = 1600;
    ui.togglePanel('monsters', make('target'));
    assert.equal(body.scrollTop, 0);
    ui.closePanel();
    assert.equal(focused, 'target', 'same destination, different topic');
    assert.equal(body.scrollTop, 1600);
    ui.togglePanel('monsters', make('gone'));
    ui.closePanel();
    assert.equal(focused, 'first', 'missing origin falls back to a real action');
    ui.closePanel();
    ui.openPanel('guide');
    assert.equal(body.scrollTop, 0);
    body.scrollTop = 950;
    ui.togglePanel('monsters', make('other'));
    ui.closePanel();
    assert.equal(focused, 'canvas', 'touch does not open the keyboard');
    assert.equal(body.scrollTop, 950);
  } finally {
    if (before === undefined) delete global.document;
    else global.document = before;
  }
}

function clickPanelControl(ui, attrs) {
  // Route actual attributes through getDomClickTarget rather than bypassing the click selector.
  return ui.handleClick({
    target: {
      closest(selector) {
        return Object.keys(attrs).some(key => selector.includes('[' + key + ']')) ? this : null;
      },
      dataset: {},
      setAttribute: (name, value) => { attrs[name] = value; },
      getAttribute: name => attrs[name] ?? null,
      hasAttribute: name => Object.hasOwn(attrs, name)
    }
  });
}

function testCardDeckBadges() {
  const ui = createUi();
  const game = ui.engine;
  const { uid } = game.addCardToInventory('clockwork_patience', { quantity: 4, silent: true });
  game.setInventoryTab('cards');
  const check = (...badges) => {
    ui.snapshot = game.snapshot();
    const stack = ui.getInventorySlotEntries('cards').find(entry => entry?.uid === uid);
    assert(stack);
    const markup = ui.renderCardInventoryItem(stack, 0);
    assert.deepEqual(Array.from(markup.matchAll(/<span>(Active|Deck|Locked)<\/span>/g), m => m[1]), badges);
    assert.equal(!!stack.equipped, badges.includes('Active'));
    assert.equal(!!stack.inDeck, badges.includes('Active') || badges.includes('Deck'));
  };
  check();
  assert(game.equipCard(uid, 0));
  check('Active');
  assert(game.toggleCardLock(uid));
  check('Active', 'Locked');
  assert(game.setActiveCardDeck('deck_2'));
  check('Deck', 'Locked');
  assert(game.setActiveCardDeck('deck_1'));
  assert(game.unequipCard(0));
  check('Locked');
}

function testCardSlots() {
  const ui = createUi();
  ui.root = { contains: () => true };
  const game = ui.engine;
  const ids = data.CARD_DEFINITIONS.slice(0, 7).map(card => game.addCardToInventory(card.id, { silent: true }).uid);
  const slots = () => game.getActiveCardDeckState().slots.slice();
  const add = index => clickPanelControl(ui, { 'data-starfall-card-equip': ids[index] });
  const choice = ui.getInventoryActivationRegion({ type: 'card-item', uid: ids[0], slotIndex: 5 });
  assert.deepEqual(choice, { type: 'card', id: ids[0] });
  assert(ui.activateInventorySelection(choice));
  assert.equal(slots()[0], ids[0], 'bag position is independent of deck slot');
  assert(game.unequipCard(0));
  add(0);
  add(1);
  assert.deepEqual(slots().slice(0, 2), ids.slice(0, 2), 'a missing target slot means the next free one');
  assert(game.unequipCard(0), 'canvas slot zero');
  assert(!game.unequipCard(0));
  assert.equal(slots()[1], ids[1]);
  add(0);
  clickPanelControl(ui, { 'data-starfall-card-unequip': '0' });
  assert.equal(slots()[0], '');
  assert(game.equipCard(ids[0], ''));
  for (let i = 2; i < 6; i++) add(i);
  assert.deepEqual(slots(), ids.slice(0, 6));
  add(6);
  assert.deepEqual(slots(), ids.slice(0, 6), 'a full deck keeps every slot');
  assert(game.equipCard(ids[6], 0));
  assert.equal(slots()[0], ids[6], 'an explicit choice of slot zero still works');
  assert(game.unequipCard(ids[6]));
  assert(game.equipCard(ids[0], '0'));
  assert.deepEqual(slots(), ids.slice(0, 6));
}

function testLinkedPanels() {
  const ui = createUi();
  const focus = [];
  const sheet = { hidden: false, contains: () => true };
  ui.elements.touchSheet = sheet;
  ui.root = sheet;
  ui.windowState = {};
  ui.windowZ = 0;
  ui.renderPanel = () => {};
  ui.focusPanelAction = () => focus.push(ui.activePanel);
  ui.refreshUiChangeDerivedSnapshot = () => {};
  const click = attrs => clickPanelControl(ui, attrs);
  const link = id => click({ 'data-starfall-open-panel': id });
  ui.openPanel('worldmap');
  assert(!ui.keyboardPanel, 'ordinary canvas windows keep their pointer behavior');
  ui.keyboardPanel = 'worldmap';
  click({ 'data-starfall-world-map-monsters': 'slimelet', 'data-starfall-world-map-name': 'Starfall Verge' });
  assert.equal(ui.monsterGuideSearchQuery, 'Starfall Verge');
  assert.equal(ui.keyboardPanel, 'monsters');
  assert.equal(focus.at(-1), 'monsters');
  ui.closePanel();
  assert.equal(ui.keyboardPanel, 'worldmap');
  link('beta');
  link('cashShop');
  assert.equal(ui.keyboardPanel, 'cashShop');
  assert.deepEqual(ui.openWindows, ['worldmap', 'beta', 'cashShop']);
  ui.closeTopWindow();
  assert.equal(ui.keyboardPanel, 'beta');
  ui.closeTopWindow();
  assert.equal(ui.keyboardPanel, 'worldmap');
  const canvas = ui.elements.canvas;
  const restore = ui.focusCanvas;
  ui.elements.canvas = { focus() {} };
  ui.focusCanvas = () => focus.push('canvas');
  ui.closeTopWindow();
  assert(!ui.keyboardPanel && !ui.isModalOpen);
  assert.equal(focus.at(-1), 'canvas', 'the next key can arrive before the next frame');
  ui.elements.canvas = canvas;
  ui.focusCanvas = restore;

  ui.openPanel('equipment');
  ui.openPanel('character');
  ui.keyboardPanel = 'character';
  link('equipment');
  assert.equal(ui.getTopWindowId(), 'equipment', 'a link raises its existing destination');
  assert.deepEqual(ui.openWindows, ['character', 'equipment']);
  assert.equal(ui.keyboardPanel, 'equipment');
  ui.closeTopWindow();
  assert.equal(ui.keyboardPanel, 'character');
  ui.closeTopWindow();
  assert.equal(ui.togglePanel('character'), true);
  assert.equal(ui.togglePanel('character'), false, 'the original shortcut still toggles the window');
  const settings = { video: { frameRateLimit: 60 } };
  ui.openPanel('settings');
  ui.updateUserSettings = fn => fn(settings);
  for (const value of [120, 240, 0, 60]) {
    click({ 'data-starfall-setting-frame-rate': String(value) });
    assert.equal(settings.video.frameRateLimit, value);
  }
  ui.openPanel('inventory');
  ui.elements.panelBody = { scrollTop: 701 };
  const tools = { 'data-starfall-card-tools': '', 'aria-expanded': 'false' };
  click(tools);
  assert.equal(tools['aria-expanded'], 'true');
  assert.equal(ui.elements.panelBody.scrollTop, 0);
  click(tools);
  assert.equal(tools['aria-expanded'], 'false');
}

function testForgeControls() {
  const ui = createUi();
  const before = global.document;
  try {
    global.document = { body: {} };
    const canvas = ui.elements.canvas = {};
    let dialog;
    let handled = 0;
    ui.elements.hud = {};
    ui.openReviewDialog = config => { dialog = config; return true; };
    ui.clearHoldInputs = () => {};
    ui.isNarrowCommandDeckMode = () => false;
    const gear = ui.engine.state.equipment.weapon;
    gear.upgrade = 11;
    ui.engine.state.materials.upgradeDust = 20;
    ui.snapshot = ui.engine.snapshot();
    ui.openUpgradePrompt('');
    assert(!dialog, 'desktop pointer keeps the canvas forge');
    const tab = { target: canvas, preventDefault() { handled++; } };
    assert(!ui.focusMenuControls({ ...tab, shiftKey: true }));
    assert(!ui.focusMenuControls({ ...tab, target: {} }));
    assert(ui.focusMenuControls(tab));
    assert.equal(handled, 1);
    assert.equal(dialog.title, 'Choose gear');
    dialog.rows.find(row => row.label.includes(gear.name)).select();
    assert.equal(dialog.title, 'Standard upgrade');
    dialog.rows.find(row => row.label === 'High risk').select();
    assert.equal(dialog.title, 'High risk');
    dialog.onConfirm();
    assert.equal(dialog.title, 'Confirm high risk');
    assert.equal(dialog.armDelay, 450);
    dialog.onCancel();
    assert(!ui.upgradePromptOpen && !ui.keyboardForge && !ui.upgradeHighRisk);
    assert.equal(ui.engine.state.materials.upgradeDust, 20);
    assert.equal(gear.upgrade, 11);
    dialog = null;
    ui.openUpgradePrompt(gear.uid);
    assert(!dialog, 'keyboard mode ends on cancel');
    ui.closeUpgradePrompt();
    ui.keyboardDeck = ui.isCommandOpen = true;
    ui.openUpgradePrompt('');
    assert.equal(dialog.title, 'Choose gear');
    assert(!ui.keyboardDeck && !ui.isCommandOpen);
    dialog.onCancel();
  } finally {
    if (before === undefined) delete global.document;
    else global.document = before;
  }
}

function testUpgradeReview() {
  for (const rank of [5, 10, 11, 15, 16, 19, 20]) {
    for (const ward of [true, false]) {
      const ui = createUi();
      const { engine } = ui;
      const gear = engine.state.equipment.weapon;
      Object.assign(engine.state.materials, { upgradeDust: 99, wardingScroll: 1, upgradeCatalyst: 1, refinementCore: 1 });
      Object.assign(gear, { upgrade: rank, locked: true });
      ui.snapshot = engine.snapshot();
      let review;
      let rolls = 0;
      ui.openReviewDialog = opts => { review = opts; return true; };
      engine.rollUpgradeOutcome = () => { rolls++; return { id: 'destroy' }; };
      ui.openUpgradePrompt(gear.uid);
      if (rank <= 10 || rank === 20) {
        assert(!ui.toggleUpgradeAide('highRisk'));
        assert(!ui.toggleUpgradeAide('wardingScroll'));
        assert.equal(ui.confirmUpgradePrompt(gear.uid), rank !== 20);
        assert.equal(rolls, rank === 20 ? 0 : 1);
        continue;
      }
      assert(ui.toggleUpgradeAide('highRisk'));
      if (ward) assert(ui.toggleUpgradeAide('wardingScroll'));
      assert(ui.confirmUpgradePrompt(gear.uid));
      assert.equal(rolls, 0);
      assert.equal(engine.state.materials.upgradeDust, 99);
      const preview = createUpgradeUiHelpers({ data }).getUpgradePreview(gear, ward ? ['wardingScroll'] : [], { highRisk: true });
      assert(review.message.includes(gear.name));
      assert(review.message.includes(preview.cost + ' dust'));
      assert(review.message.includes(ward ? 'Warding Scroll' : 'permanently'));
      review.onConfirm();
      review.onConfirm();
      assert.equal(rolls, 1);
      assert(!ui.upgradeHighRisk);
      assert.equal(engine.state.materials.wardingScroll, ward ? 0 : 1);
      assert.equal(engine.state.materials.upgradeDust, 99 - preview.cost + (ward ? preview.salvageDust : 0));
      assert.equal(engine.findItem(gear.uid)?.upgrade, ward ? (rank === 15 ? 15 : rank - 1) : undefined);
    }
  }
  for (const change of ['aides', 'rank', 'lock', 'item', 'missing', 'mode', 'target', 'cancel', 'reload']) {
    const ui = createUi();
    const { engine } = ui;
    const { materials, equipment } = engine.state;
    const gear = equipment.weapon;
    Object.assign(materials, { upgradeDust: 99, wardingScroll: 1 });
    gear.upgrade = 11;
    ui.snapshot = engine.snapshot();
    let review;
    ui.openReviewDialog = opts => { review = opts; return true; };
    engine.rollUpgradeOutcome = () => assert.fail('Stale ' + change + ' review must never roll');
    ui.openUpgradePrompt(gear.uid);
    ui.toggleUpgradeAide('highRisk');
    ui.toggleUpgradeAide('wardingScroll');
    assert(ui.confirmUpgradePrompt(gear.uid));
    if (change === 'aides') ui.toggleUpgradeAide('wardingScroll');
    if (change === 'rank') gear.upgrade++;
    if (change === 'lock') gear.locked = !gear.locked;
    if (change === 'item') engine.state.equipment.weapon = { ...gear, name: 'Changed' };
    if (change === 'missing') engine.state.materials.wardingScroll = 0;
    if (change === 'mode') ui.toggleUpgradeAide('highRisk');
    if (change === 'target') ui.upgradePromptUid = 'other';
    if (change === 'cancel') review.onCancel();
    if (change === 'reload') engine.restore(engine.serialize());
    review.onConfirm();
    assert.equal(engine.state.materials.upgradeDust, 99);
  }
}

function testUpgradeOutcomes() {
  const ui = createUi();
  const { engine } = ui;
  const gear = engine.state.equipment.weapon;
  const upgrades = createUpgradeUiHelpers({ data });
  const aides = ['wardingScroll', 'upgradeCatalyst', 'refinementCore'];
  gear.upgrade = 15;
  const baseline = upgrades.getUpgradePreview(gear, []);
  const preview = upgrades.getUpgradePreview(gear, aides);
  const successChance = (value) => value.outcomes.find((outcome) => outcome.id === 'success').chance;
  assert(Math.abs(successChance(preview) - successChance(baseline) - 10) < 0.001);
  assert(!preview.outcomes.some((outcome) => outcome.id === 'destroy'));
  const risky = upgrades.getUpgradePreview(gear, aides, { highRisk: true });
  assert.equal(risky.outcomes.find((outcome) => outcome.id === 'destroy').label, 'Protected');
  assert.equal(preview.successLevels, 2);
  gear.upgrade = data.MAX_GEAR_UPGRADE - 1;
  assert.equal(upgrades.getUpgradePreview(gear, aides).successLevels, 1);
  const materials = engine.state.materials;
  delete materials.upgradeDust;
  engine.rollUpgradeOutcome = () => assert.fail('missing dust must block the roll');
  assert(!engine.upgradeItem(gear.uid));
  materials.upgradeDust = 99;
  materials.refinementCore = 2;
  ui.snapshot = engine.snapshot();
  assert(ui.getUpgradeAideOptions(gear).find((aide) => aide.id === 'refinementCore').disabled);
  engine.rollUpgradeOutcome = () => ({ id: 'success' });
  assert(engine.upgradeItem(gear.uid, { aideIds: ['refinementCore'] }));
  assert.equal(gear.upgrade, data.MAX_GEAR_UPGRADE);
  assert.equal(upgrades.getUpgradePreview(gear, []).maxed, true);
  const dust = materials.upgradeDust;
  engine.rollUpgradeOutcome = () => assert.fail('capped gear must never roll');
  assert(!engine.upgradeItem(gear.uid, { aideIds: ['refinementCore'], skipCooldown: true }));
  assert.equal(materials.upgradeDust, dust);
  assert.equal(materials.refinementCore, 2, 'a core is never consumed when its bonus level cannot apply');
}

function testReservedKeyDrops() {
  const ui = createUi();
  ui.openWindows = ['keybinds'];
  ui.activePanel = 'keybinds';
  const before = structuredClone(ui.keybinds);
  const { getVirtualKeyMetadata, getAssignActionToKeyMetadata } = require('../../js/games/project-starfall/ui/keybindings.js');
  for (const code of ['Escape', 'Tab', 'CapsLock', 'Backspace']) {
    assert.equal(ui.moveOrAssignActionToKey('jump', 'Space', code), false, code);
    assert(getVirtualKeyMetadata({ code }).disabled);
    assert.equal(getAssignActionToKeyMetadata({ id: 'jump' }, code).ok, false);
    assert(!ui.keybindDraft);
    assert.deepEqual(ui.keybinds, before);
  }
  assert(ui.moveOrAssignActionToKey('jump', 'Space', 'ControlLeft'));
  assert.deepEqual(ui.keybindDraft.jump, ['ControlLeft']);
  assert(!ui.moveOrAssignActionToKey('jump', 'ControlLeft', 'Escape'));
  assert.deepEqual(ui.keybindDraft.jump, ['ControlLeft']);
  assert.deepEqual(ui.keybinds.menu, ['Escape']);
  const legacy = { ...before, jump: ['Tab'] };
  assert.deepEqual(normalizeKeybinds(legacy), legacy, 'editor protection must not rewrite an existing layout');
}

function testGuidePageKeys() {
  const ui = createUi();
  ui.activePanel = 'monsters';
  ui.shouldIgnoreGameKey = () => false;
  const pages = [];
  ui.changeMonsterGuidePage = step => pages.push(step);
  for (const code of ['PageDown', 'PageUp']) {
    let blocked = 0;
    const event = { code, preventDefault: () => { blocked += 1; } };
    ui.isModalOpen = false;
    ui.openWindows = [];
    assert.equal(ui.handleMonsterGuideSearchKey(event, true), false, 'closed guide cannot intercept ' + code);
    assert.equal(blocked, 0);
    ui.isModalOpen = true;
    ui.openWindows = ['monsters'];
    assert(ui.handleMonsterGuideSearchKey(event, true));
    assert.equal(blocked, 1);
  }
  assert.deepEqual(pages, [1, -1]);
}

function testKeybindLayoutReload() {
  const stored = new Map();
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: {
      getItem: key => stored.get(key) ?? null,
      setItem: (key, value) => stored.set(key, value),
      removeItem: key => stored.delete(key)
    }
  });
  const ui = createUi();
  const layout = {
    ...createDefaultKeybinds(),
    jump: [], sprint: [], moveLeft: [], attack: ['KeyJ'], keybinds: ['Slash'],
    'skill:fighter_heavy_strike': ['Space'], 'item:minor_health_potion': ['ArrowLeft']
  };
  ui.keybinds = layout;
  ui.saveKeybinds();
  assert.deepEqual(ui.loadKeybinds(), layout, 'browser reload keeps cleared keys and reassigned defaults');
  ui.engine.setSaveDataProvider(() => ({ keybinds: ui.keybinds }));
  const restored = createUi();
  assert(restored.engine.restore(JSON.parse(JSON.stringify(ui.engine.serialize()))));
  assert(restored.applyLoadedSaveData());
  assert.deepEqual(restored.keybinds, layout, 'character reload preserves the exact controls');
  for (const attack of [[], ['ShiftLeft'], ['KeyJ', 'ShiftLeft']]) {
    const edited = { ...layout, attack };
    assert.deepEqual(normalizeKeybinds(edited), edited);
  }
  const legacy = normalizeKeybinds({ attack: ['KeyJ'], keybinds: ['Slash'], 'item:minor_health_potion': ['KeyX'] });
  assert.deepEqual(legacy.attack, ['KeyJ', 'ShiftLeft']);
  assert.deepEqual(legacy.keybinds, ['Backslash']);
  assert.deepEqual(legacy.jump, ['Space']);
  assert.deepEqual(legacy.sprint, [], 'old item bindings keep priority over the new Sprint default');
  assert.deepEqual(normalizeKeybinds(legacy), legacy, 'legacy migration runs only once');
}

function storageAtCrossing() {
  const ui = createUi();
  const game = ui.engine;
  let raw = null;
  Object.defineProperty(globalThis, 'localStorage', {
    value: {
      getItem: key => key === data.CHARACTER_ROSTER_KEY ? raw : null,
      setItem(key, value) { if (key === data.CHARACTER_ROSTER_KEY) raw = value; }
    },
    configurable: true
  });
  ui.characterRoster = ui.loadCharacterRoster();
  game.state.player.x = 360;
  game.updateActiveStation();
  assert.equal(ui.getActiveStationPanelId(), 'storage');
  const id = 'minor_health_potion';
  const payload = { source: 'inventory', id, tab: 'usable' };
  game.state.consumables[id] = 8;
  ui.isModalOpen = true;
  ui.activePanel = 'storage';
  ui.openWindows = ['storage'];
  ui.clearHoldInputs = () => {};
  ui.storageTab = 'usable';
  ui.snapshot = game.getOverlaySnapshot({ openPanels: ui.openWindows });
  assert(ui.saveActiveCharacter({ force: true }));
  const counts = () => [game.state.consumables[id], ui.getSharedStorage().consumables[id] || 0];
  return { ui, game, id, payload, counts, saved: () => JSON.parse(raw) };
}

function testStorageControls() {
  const { ui, game, id, counts, saved } = storageAtCrossing();
  const { player, equipment } = game.state;
  const equippedId = equipment.weapon.uid;
  const sheet = ui.root = ui.elements.touchSheet = { hidden: false, contains: () => true };
  ui.keyboardPanel = 'storage';
  let dialog;
  ui.openReviewDialog = config => { dialog = config; return true; };
  ui.renderPanel = () => {};
  const pick = (source, item = id) => {
    dialog = null;
    const html = ui.renderStoragePanel();
    assert(!html.includes('Drag items'));
    assert(html.includes(`data-starfall-transfer="${source}" data-transfer-id="${item}"`), item);
    ui.handleClick({
      target: {
        closest() { return this; },
        dataset: { starfallTransfer: source, transferId: item },
        getAttribute: attr => attr === 'data-starfall-transfer' ? source : null,
        hasAttribute: attr => attr === 'data-starfall-transfer'
      }
    });
    assert(dialog);
    assert.equal(sheet.hidden, false);
    return dialog;
  };
  let quote = pick('inventory');
  for (const n of [0, -1, 1.5, 9, NaN, Infinity]) {
    quote.rows[0].onQuantity(n);
    assert(quote.confirmation().disabled);
  }
  quote.rows[0].onQuantity(3);
  assert(!quote.confirmation().disabled);
  quote.onConfirm();
  quote.onConfirm();
  assert.deepEqual(counts(), [5, 3], 'commit once');
  assert.equal(saved().sharedStorage.consumables[id], 3);
  assert.equal(saved().slots[0].character.payload.state.consumables[id], 5);
  const order = game.state.inventorySlotOrder.usable.slice();
  quote = pick('storage');
  quote.rows[0].onQuantity(2);
  quote.onConfirm();
  assert.deepEqual(counts(), [7, 1]);
  assert.deepEqual(game.state.inventorySlotOrder.usable, order, 'merge without moving another stack');
  quote = pick('storage');
  player.x = 150;
  game.updateActiveStation();
  quote.onConfirm();
  assert.deepEqual(counts(), [7, 1]);
  player.x = 360;
  game.updateActiveStation();
  quote = pick('inventory');
  game.state.consumables[id]--;
  quote.onConfirm();
  assert.deepEqual(counts(), [6, 1]);
  quote = pick('storage');
  const canAdd = game.canAddStackableInventoryItem;
  game.canAddStackableInventoryItem = () => false;
  quote.onConfirm();
  assert.deepEqual(counts(), [6, 1]);
  game.canAddStackableInventoryItem = canAdd;
  ui.storageTab = 'etc';
  quote = pick('inventory', 'upgradeDust');
  quote.rows[0].onQuantity(2);
  quote.onConfirm();
  assert.equal(ui.getSharedStorage().materials.upgradeDust, 2);
  ui.storageTab = 'equipment';
  assert(!ui.renderStoragePanel().includes(equipment.weapon.uid), 'equipped items stay equipped');
  const gear = { ...equipment.weapon, name: 'Safe <test>', locked: true, uid: 'chest_gear' };
  game.state.inventory.push(gear);
  game.emitChange();
  ui.readEngineSnapshot();
  assert(ui.renderStoragePanel().includes('Safe &lt;test&gt;'));
  quote = pick('inventory', gear.uid);
  game.state.inventory[0] = { ...gear, upgrade: 6 };
  quote.onConfirm();
  assert.equal(ui.getSharedStorage().inventory.length, 0, 'a replacement with the same id needs a new review');
  pick('inventory', gear.uid).onConfirm();
  assert.equal(ui.getSharedStorage().inventory[0].uid, gear.uid);
  assert(!game.state.inventory.length);
  quote = pick('storage', gear.uid);
  ui.selectedCharacterSlotId = 'slot_2';
  quote.onConfirm();
  assert(!game.state.inventory.length);
  ui.selectedCharacterSlotId = 'slot_1';
  pick('storage', gear.uid).onConfirm();
  assert(!ui.getSharedStorage().inventory.length);
  assert.equal(game.state.inventory[0].upgrade, 6);
  assert(game.state.inventory[0].locked);
  assert.equal(equippedId, game.state.equipment.weapon.uid);
}

function testStorageIntegrity() {
  const { ui, game, id, counts, saved } = storageAtCrossing();
  ui.elements.touchSheet = { hidden: false };
  let dialog;
  ui.openReviewDialog = config => { dialog = config; return true; };
  ui.renderPanel = () => {};
  game.state.consumables[id] = 125;
  ui.getSharedStorage().consumables[id] = 401;
  game.emitChange();
  ui.readEngineSnapshot();
  const panel = ui.renderStoragePanel();
  assert.equal((panel.match(/Withdraw Minor Health Potion/g) || []).length, 1);
  assert(panel.includes('×401') && panel.includes('×125'));
  ui.reviewStorageTransfer('inventory', id);
  dialog.rows[0].onQuantity(24);
  dialog.onConfirm();
  assert.deepEqual(counts(), [101, 425]);
  ui.reviewStorageTransfer('storage', id);
  dialog.rows[0].onQuantity(425);
  dialog.onConfirm();
  assert.deepEqual(counts(), [526, 0]);

  // Do not merge, renumber or discard old records with an ambiguous gear identity.
  const uid = 'repeated';
  const item = { ...game.state.equipment.weapon, uid, name: 'One' };
  const other = { ...item, name: 'Two', upgrade: 7 };
  game.state.inventory.push(item);
  ui.getSharedStorage().inventory.push(other);
  assert(ui.saveActiveCharacter({ force: true }));
  const before = saved();
  const store = () => ui.transferInventoryPayloadToStorage({ tab: 'equipment', id: uid, source: 'inventory' }, 0, 1);
  const withdraw = () => ui.transferStoragePayloadToInventory({ tab: 'equipment', id: uid, source: 'storage' }, 0, 1);
  assert(!withdraw());
  assert(!store());
  assert.deepEqual(saved(), before);
  assert.equal(game.state.inventory[0].name, 'One');
  assert.equal(ui.getSharedStorage().inventory[0].name, 'Two');
  ui.getSharedStorage().inventory = [];
  game.state.inventory.push(other);
  assert(!store());
  assert.equal(game.state.inventory.length, 2);
}

function testStoragePrompt() {
  const { ui, game, id, payload, counts } = storageAtCrossing();
  const open = () => {
    assert(ui.openStorageTransferQuantityPrompt(payload, 'storage', 0));
    return ui.dropQuantityPrompt;
  };
  open();
  game.state.consumables[id] = 5;
  assert(!ui.confirmDropQuantityPrompt(), 'do not silently change eight into five');
  assert.deepEqual(counts(), [5, 0]);
  const canceled = open();
  assert(ui.cancelDropQuantityPrompt());
  const next = open();
  assert(!ui.confirmStorageTransferPrompt(canceled));
  assert.equal(ui.dropQuantityPrompt, next);
  ui.setDropQuantityPromptValue(2);
  assert(ui.confirmDropQuantityPrompt());
  assert.deepEqual(counts(), [3, 2]);
  assert(!ui.confirmStorageTransferPrompt(next));
  open();
  game.state.player.x = 150;
  game.updateActiveStation();
  assert(!ui.confirmDropQuantityPrompt());
  game.state.player.x = 360;
  game.updateActiveStation();
  open();
  ui.openWindows = [];
  assert(!ui.confirmDropQuantityPrompt());
  assert.deepEqual(counts(), [3, 2]);
}

function testRoster() {
  const ui = createUi();
  const { engine } = ui;
  const id = 'minor_health_potion';
  const gearId = engine.state.equipment.weapon.uid;
  const writes = [];
  let fail = false;
  let raw = null;
  const storage = {
    getItem(key) { return key === data.CHARACTER_ROSTER_KEY ? raw : null; },
    setItem(key, value) {
      if (fail) throw new Error('Quota exceeded');
      if (key !== data.CHARACTER_ROSTER_KEY) return;
      raw = value;
      writes.push(JSON.parse(raw));
    }
  };
  Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
  ui.characterRoster = ui.loadCharacterRoster();
  engine.state.consumables[id] = 5;
  ui.snapshot = engine.snapshot();
  assert(ui.saveActiveCharacter({ force: true }));
  const inventory = { tab: 'usable', source: 'inventory', id };
  const stash = { ...inventory, source: 'storage' };
  assert(ui.transferInventoryPayloadToStorage(inventory, 0, 2));
  assert(ui.transferStoragePayloadToInventory(stash, 0, 1));
  assert(ui.transferInventoryPayloadToStorage({ tab: 'equipment', source: 'equipped', id: gearId }, 0, 1));
  assert(ui.transferStoragePayloadToInventory({ tab: 'equipment', source: 'storage', id: gearId }, 0, 1));
  assert.equal(writes.length, 5);
  for (const roster of writes) {
    const state = roster.slots[0].character.payload.state;
    const shared = roster.sharedStorage;
    assert.equal(state.consumables[id] + (shared.consumables[id] || 0), 5, 'each save conserves stacks');
    const gear = [...Object.values(state.equipment), ...state.inventory, ...shared.inventory];
    assert.equal(gear.filter((item) => item && item.uid === gearId).length, 1, 'gear is saved in exactly one location');
  }

  fail = true;
  engine.state.player.level = 12;
  assert.equal(ui.openCharacterSelect(), false, 'a failed save cannot switch to an older character record');
  assert(!ui.isCharacterSelectOpen && ui.characterAutoSaveDirty);
  assert.equal(ui.rosterIssue, 'write');
  assert.equal(writes.length, 5);
  fail = false;
  assert(ui.retryCharacterStorage());
  assert(!ui.characterAutoSaveDirty && !ui.rosterIssue);
  assert.equal(ui.loadCharacterRoster().slots[0].character.level, 12);

  engine.state.player.level = 13;
  ui.characterAutoSaveDirty = true;
  ui.suspendInputsAndSave();
  assert.equal(ui.loadCharacterRoster().slots[0].character.level, 13);
  assert(ui.openCharacterSelect());
  ui.pendingDeleteCharacterSlotId = 'slot_1';
  fail = true;
  assert.equal(ui.confirmDeleteSelectedCharacter(), false);
  assert(ui.characterRoster.slots[0].character);
  assert(!ui.messages.includes('Character deleted.'));
  fail = false;
  assert(ui.retryCharacterStorage());
  assert.equal(ui.loadCharacterRoster().slots[0].character, null);

  raw = '{broken';
  ui.isStartScreenOpen = true;
  ui.isCharacterSelectOpen = false;
  assert.equal(ui.openCharacterSelect(), false);
  assert.equal(ui.rosterIssue, 'read');
  assert.equal(ui.persistCharacterRoster(), false);
  assert.equal(raw, '{broken');
  raw = JSON.stringify(writes[0]);
  assert(ui.retryCharacterStorage());
  assert(ui.characterRoster.slots[0].character);
}

function useMemoryStorage() {
  const storage = {
    raw: null,
    writes: 0,
    getItem(key) { return key === data.CHARACTER_ROSTER_KEY ? this.raw : null; },
    setItem(key, value) {
      if (key !== data.CHARACTER_ROSTER_KEY) return;
      this.raw = value;
      this.writes += 1;
    }
  };
  Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
  return storage;
}

function createTab(slot = 'slot_1') {
  const ui = createUi();
  ui.selectedCharacterSlotId = slot;
  ui.characterRoster = ui.loadCharacterRoster();
  ui.refreshConfirmPromptUi = () => {};
  return ui;
}

function loadPartialEngine(script, helper) {
  // Simulate a partial script host without changing the process module cache.
  const file = require.resolve('../../js/games/project-starfall/project-starfall-engine.js');
  const localRequire = require('node:module').createRequire(file);
  const context = {
    module: { exports: {} }, console, performance, setTimeout, clearTimeout,
    require(id) {
      const loaded = localRequire(id);
      return id === script ? { ...loaded, [helper]: null } : loaded;
    }
  };
  require('node:vm').runInNewContext(require('node:fs').readFileSync(file, 'utf8'), context, { filename: file });
  return context.module.exports.createProjectStarfallEngine(null, data);
}

function testSkillBookActions() {
  const ui = createUi();
  ui.activePanel = 'skills';
  ui.root = ui.elements.touchSheet = { contains: () => true };
  const guard = 'fighter_guard';
  const action = 'skill:' + guard;
  const click = attrs => clickPanelControl(ui, attrs);
  ui.getSkillBarModel = () => ({ available: [{ skillId: guard }] });
  click({ 'data-starfall-skill-use': guard, 'data-starfall-bind-action': action });
  assert.equal(ui.selectedBindActionId, action);
  click({ 'data-starfall-skill-bar': guard });
  assert.equal(ui.selectedBindActionId, '');
  assert.equal(ui.skillBarEdit, guard, 'one press opens Set slot after selecting a skill');

  const buttons = id => ui.renderSelectedSkillActions(data.SKILLS.find(skill => skill.id === id));
  const ranks = ui.snapshot.state.skills;
  ranks.fighter_heavy_strike = 20;
  ranks.fighter_guard = 0;
  ranks.fighter_damage_mastery = 1;
  assert.doesNotMatch(buttons(guard), /data-starfall-use-skill/);
  assert.doesNotMatch(buttons('fighter_damage_mastery'), /data-starfall-use-skill/);
  ranks.fighter_guard = 1;
  assert.match(buttons(guard), /data-starfall-use-skill="fighter_guard".*aria-label="Use Guard"/);
  let casts = 0;
  ui.engine.useSkill = id => {
    assert.equal(id, guard);
    casts += 1;
    return true;
  };
  ui.skillBarEdit = '';
  ui.keyboardPanel = 'skills';
  ui.focusCanvas = () => assert.fail('keyboard activation must stay in the skill book');
  click({ 'data-starfall-use-skill': guard });
  assert.equal(casts, 1);
}

function testInventoryActivation() {
  const ui = Object.create(ProjectStarfallUi.prototype);
  ui.elements = { touchSheet: { contains: node => !node.outside } };
  const press = (node, timeStamp, detail = 1) => ui.getPanelClickCount({ timeStamp, detail }, node);
  for (const key of ['starfallSelectConsumable', 'starfallEquip', 'starfallUnequip', 'starfallSelectEtc', 'starfallSkillUse']) {
    const a = { dataset: { [key]: key === 'starfallSelectEtc' ? 'cubeFragment' : 'first' } };
    const b = { dataset: { ...a.dataset } };
    assert.equal(press(a, 100), 1);
    assert.equal(press(b, 120, 2), 1, 'a replacement button must start a new pair');
    assert.equal(press(b, 200), 2, 'touch clicks can both report detail 1');
    assert.equal(press(b, 220, 3), 1, 'a third click cannot activate again');
    assert.equal(press(b, 801), 1);
    assert.equal(press(a, 900), 1);
    assert.equal(press(a, 990, 0), 2, 'native keyboard activation');
    assert.equal(press(a, 999), 1, 'key activation clears a pending tap');
    assert.equal(press({ ...a, outside: true }, 1000, 2), 2);
  }
  const other = { dataset: { starfallShopBuyEntry: 'supply' } };
  assert.equal(press(other, 10), 1);
  assert.equal(press(other, 20), 1);
}

function testPanelFeedback() {
  const ui = Object.create(ProjectStarfallUi.prototype);
  let message = '';
  let announcements = 0;
  const panelFeedback = {
    set textContent(text) { message = text; announcements++; },
    get textContent() { return message; }
  };
  ui.elements = { panelFeedback, touchSheet: { hidden: false } };
  ui.activePanel = 'inventory';
  ui.canvasToasts = [
    { placement: 'top', message: 'Locked <Sword>.', expiresAt: 12 },
    { placement: 'bottom-left', message: '3 coins', expiresAt: 14 }
  ];
  assert(ui.syncPanelFeedback(10));
  assert(ui.syncPanelFeedback(11));
  assert.equal(message, 'Locked <Sword>.');
  assert.equal(announcements, 1, 'one announcement across repeated draws');
  assert(!ui.syncPanelFeedback(12));
  assert.equal(message, '', 'loot stays on the canvas after the action notice expires');
  assert.equal(ui.canvasToasts.length, 2);
  ui.canvasToasts = [
    { placement: 'top', message: 'Old action.', expiresAt: 18 },
    { placement: 'center', message: 'Wrong class.', expiresAt: 20 }
  ];
  assert(ui.syncPanelFeedback(13));
  assert.equal(message, 'Wrong class.');
  ui.elements.touchSheet.hidden = true;
  assert(!ui.syncPanelFeedback(14));
  assert.equal(message, '');
  ui.elements.touchSheet.hidden = false;
  ui.activePanel = 'quests';
  assert(!ui.syncPanelFeedback(14), 'quest guidance has its own live region');
  ui.elements.touchSheet = null;
  ui.touchBagNotice = { textContent: '' };
  ui.canvasToasts = [{ kind: 'supply', message: 'Last tonic', bagNotice: 'Last 90 MP', expiresAt: 19 }];
  assert(ui.syncPanelFeedback(15), 'a shortcut can run out before opening the Bag');
  assert.equal(message, 'Last tonic');
  assert.equal(ui.touchBagNotice.textContent, '');
  ui.activePanel = 'inventory';
  ui.elements.touchSheet = { hidden: false };
  assert(ui.syncPanelFeedback(15));
  assert.equal(message, 'Last tonic', 'keep the complete announcement');
  assert.equal(ui.touchBagNotice.textContent, 'Last 90 MP');
  ui.elements.touchSheet = null;
  ui.activePanel = 'quests';
  assert(ui.syncPanelFeedback(15));
  assert.equal(ui.touchBagNotice.textContent, '', 'never carry a summary into another panel');
  const [supply] = ui.canvasToasts;
  ui.canvasToasts = [{ kind: 'level', message: 'Level 2.', expiresAt: 19 }];
  assert(ui.syncPanelFeedback(15));
  assert.equal(message, 'Level 2.');
  ui.canvasToasts = [{ kind: 'skillCost', message: 'Need 7 MP', expiresAt: 19 }];
  assert(ui.syncPanelFeedback(15));
  assert.equal(message, 'Need 7 MP');
  ui.activePanel = 'skills';
  ui.elements.touchSheet = { hidden: false };
  ui.isModalOpen = true;
  assert(ui.syncPanelFeedback(15), 'show the same cost after Use in Skills');
  assert.equal(message, 'Need 7 MP');
  ui.canvasToasts = [supply];
  assert(!ui.syncPanelFeedback(15), 'Skills does not need unrelated notices');
  ui.activePanel = 'quests';
  ui.elements.touchSheet = null;
  ui.isModalOpen = true;
  assert(!ui.syncPanelFeedback(15), 'the quest panel stays clear');
  ui.activePanel = 'inventory';
  assert(ui.syncPanelFeedback(15), 'a mouse double click also needs room for both shops');
  assert.equal(message, 'Last tonic');
  ui.isCommandOpen = true;
  assert(!ui.syncPanelFeedback(15));
  assert.equal(message, '');
}

function testHudMessageDependencies() {
  const file = require.resolve('../../js/games/project-starfall/project-starfall-ui.js');
  const localRequire = require('node:module').createRequire(file);
  const hud = localRequire('./ui/hud.js');
  const { Script } = require('node:vm');
  const source = new Script(require('node:fs').readFileSync(file, 'utf8'), { filename: file });
  // Both supported entry points provide the same functions. Accidentally
  // dropping one used to select a third, incompatible queue or painter.
  const load = missing => source.runInNewContext({
    ProjectStarfallData: data, module: { exports: {} }, console, performance, setTimeout, clearTimeout,
    require(id) {
      if (id !== './ui/hud.js') return localRequire(id);
      return { ...hud, createHudToastRewardUiHelpers: null, [missing]: null };
    }
  });
  load('none');
  for (const method of [
    'getCanvasToastQueueUpdate', 'getCanvasToastDisplayEntries', 'getCanvasRewardToastDisplayEntries',
    'getCanvasRewardPopupQueueUpdate', 'getRewardPopupDisplayState'
  ]) {
    assert.throws(() => load(method), new RegExp('HUD.*' + method));
  }
}

function testModuleDependencies() {
  testHudMessageDependencies();
  for (const method of [
    'createDungeonObjectiveRunState', 'getDungeonObjectiveDefinitions', 'ensureDungeonRunObjectives',
    'recordDungeonObjectiveRunProgress', 'failDungeonObjectiveRun', 'finalizeDungeonObjectiveRunState',
    'awardDungeonObjectiveRunRewards'
  ]) {
    assert.throws(() => loadPartialEngine('./engine/dungeons.js', method), new RegExp('dungeon.*' + method));
  }
  for (const method of [
    'createLootInventoryAdmissionContext', 'getLootAdmissionContextCapacity', 'getLootAdmissionContextUsedSlots',
    'getStackableInventoryAddCapacityForAdmission', 'createLootDropInventoryAdmission',
    'createLootDropCacheContext', 'lootDropCacheMatches', 'createCurrentMapLootDropCaches',
    'createLootDropUidMapCache', 'removeLootDropByUid', 'isLootCollectible', 'createLootDrawBox',
    'lootDrawBoxOverlapsBox', 'lootDropCouldOverlapBox'
  ]) {
    assert.throws(() => loadPartialEngine('./engine/loot.js', method), new RegExp('loot.*' + method));
  }
  for (const method of [
    'createInventorySellRules', 'createShopEntrySnapshot', 'createShopSellInventoryItems', 'createShopSellPreview',
    'createShopSellItemSnapshot', 'createShopSellItemSnapshots', 'createShopVendorSnapshot'
  ]) {
    assert.throws(() => loadPartialEngine('./engine/inventory.js', method), new RegExp('inventory.*' + method));
  }
  for (const method of [
    'getMonsterGuideProgressEntry', 'getMonsterGuideBossSetDropRows', 'createMonsterGuideDropInfo',
    'applyMonsterGuideDropProgress', 'createMonsterGuideEntrySnapshot'
  ]) {
    assert.throws(() => loadPartialEngine('./engine/monster-guide.js', method), new RegExp('monster-guide.*' + method));
  }
}

function testIncompleteMapMechanics() {
  for (const helper of ['createMapModifierState', 'getMapModifierSnapshotCacheKey', 'createMapModifierSnapshot']) {
    assert.throws(() => loadPartialEngine('./engine/map-modifiers.js', helper), new RegExp('map-modifiers.*' + helper));
  }
  const engine = createUi().engine;
  Object.assign(engine.state.player, { advancedClassId: 'guardian', level: 100 });
  assert(engine.changeMap('endlessRift'));
  const before = engine.getMapModifierSnapshot();
  assert(before.rift.active);
  engine.state.rift.endsAt -= 17000;
  assert.equal(engine.getMapModifierSnapshot().rift.endsAt, before.rift.endsAt - 17000, 'time changes invalidate the map cache');
  for (const helper of ['createRiftState', 'finishRiftOperation', 'createMapMechanicSnapshot']) {
    assert.throws(() => loadPartialEngine('./engine/map-mechanics.js', helper), new RegExp('map-mechanics.*' + helper));
  }
}

function testIncompleteBenchmark() {
  const engine = loadPartialEngine('./engine/performance.js', 'createPerformanceBenchmarkRestoreState');
  assert(engine.chooseClass('fighter'));
  const hero = engine.state.player;
  engine.beforePerformanceBenchmark = () => assert.fail('a partial scene must be rejected before autosave');
  assert.equal(engine.startPerformanceBenchmark(), false);
  assert.equal(engine.state.player, hero);
  assert.equal(engine.getPerformanceBenchmarkSnapshot().active, false);
  assert.match(engine.getPerformanceBenchmarkReport(), /unavailable/);
}

function testBenchmarkPersistence() {
  const storage = useMemoryStorage();
  const ui = createTab();
  ui.connectCharacterSaves();
  const engine = ui.engine;
  engine.chooseClass('mage');
  const live = engine.state.player;
  live.name = 'Lyra';
  live.currency = 321;
  ui.getSharedStorage().materials.gelDrop = 6;
  assert(ui.saveActiveCharacter({ force: true }));
  const original = storage.raw;
  live.currency += 123;
  ui.characterAutoSaveDirty = true;
  const write = storage.setItem.bind(storage);
  storage.setItem = () => { throw new Error('quota'); };
  assert.equal(ui.handlePerformanceBenchmarkAction('start'), false, 'refuse to swap a live character after a failed save');
  assert.equal(storage.raw, original);
  assert.equal(engine.state.player, live);
  assert.equal(live.currency, 444);
  assert(ui.characterAutoSaveDirty && !engine.performanceBenchmark);
  storage.setItem = write;
  assert(ui.retryCharacterStorage());
  for (const finish of ['cancel', 'complete']) {
    engine.state.player.currency += 1;
    const amount = engine.state.player.currency;
    engine.setInput('right', true);
    engine.setInput('attack', true);
    engine.setHeldSkill('mage_magic_bolt', true);
    assert(finish === 'cancel' ? engine.startPerformanceBenchmark() : ui.handlePerformanceBenchmarkAction('start'));
    const before = storage.raw;
    const payload = JSON.parse(before).slots[0].character.payload;
    assert.equal(payload.state.player.currency, amount, 'persist progress even before the autosave timer fires');
    assert.equal(engine.state.player.name, 'Benchmark Echo');
    engine.setInput('right', false);
    engine.setInput('attack', false);
    engine.setHeldSkill('mage_magic_bolt', false);
    engine.setInput('jump', true);
    engine.setHeldSkill('fighter_guard', true);
    ui.getSharedStorage().materials.gelDrop = 81;
    assert.equal(ui.characterRoster.sharedStorage.materials.gelDrop, 6);
    assert.equal(engine.serialize(), null);
    assert.equal(engine.saveGame(), false);
    assert.equal(engine.restore(payload), false);
    assert.equal(ui.saveActiveCharacter({ manual: true }), false);
    assert.equal(ui.saveActiveCharacter({ immediate: true }), false);
    assert.equal(ui.saveActiveCharacter({ force: true }), false);
    assert.equal(ui.persistCharacterRoster(), false);
    assert.equal(ui.getCharacterSlot('slot_1').character.name, 'Lyra');
    assert.equal(storage.raw, before, 'no temporary actor, item or rate reaches disk');
    if (finish === 'cancel') assert(ui.handlePerformanceBenchmarkAction('cancel'));
    else {
      assert(engine.completePerformanceBenchmark());
      assert(engine.lastPerformanceBenchmark?.dedicatedScene);
      assert(engine.getPerformanceBenchmarkReport().includes('Benchmark Echo'));
    }
    assert.equal(engine.state.player.name, 'Lyra');
    assert.equal(engine.state.player.currency, amount);
    assert(!Object.values(engine.input).some(Boolean), 'released keys must stay released after ' + finish);
    assert.equal(engine.heldSkillIds.size, 0);
    assert(!engine.heldSkillFirst);
    assert.equal(engine.playerFeel.jumpBufferUntil, 0);
    engine.setInput('right', true);
    assert(engine.input.right);
    engine.setInput('right', false);
    assert.equal(ui.getSharedStorage().materials.gelDrop, 6);
    assert(ui.saveActiveCharacter({ force: true }));
  }
}

function testKeybindPrompt() {
  const storage = useMemoryStorage();
  let browserBindings;
  const write = storage.setItem.bind(storage);
  storage.setItem = (key, value) => {
    if (key === KEYBIND_STORAGE_KEY) browserBindings = JSON.parse(value);
    else write(key, value);
  };
  const ui = createTab();
  ui.engine.setSaveDataProvider(() => ({ keybinds: ui.keybinds }));
  const open = () => {
    ui.openWindows = ['keybinds'];
    ui.activePanel = 'keybinds';
    ui.isModalOpen = true;
  };
  const press = code => ui.handleKeyboard({ code, preventDefault() {} }, true);
  const saved = () => JSON.parse(storage.raw).slots[0].character.payload.ui.keybinds;
  open();
  ui.closePanel();
  assert(!ui.confirmPrompt && !ui.isModalOpen, 'unchanged layouts close without a prompt');
  open();
  ui.moveOrAssignActionToKey('jump', 'Space', 'ControlLeft');
  assert.equal(ui.getEditorKeyOwner('ControlLeft'), 'jump');
  assert.equal(ui.getKeyOwner('Space'), 'jump');
  assert(ui.saveActiveCharacter({ force: true }));
  assert.deepEqual(saved().jump, ['Space'], 'character saves cannot leak pending changes');
  assert.equal(browserBindings, undefined);
  ui.moveOrAssignActionToKey('jump', 'ControlLeft', 'Space');
  assert(!ui.keybindDraft, 'reverting the edit removes the prompt');
  ui.clearKeyBinding('Space');
  ui.closePanel();
  assert.equal(ui.confirmPrompt.id, 'save-keybinds');
  press('Escape');
  assert(ui.isModalOpen && ui.keybindDraft && !ui.confirmPrompt);
  ui.closePanel();
  press('KeyN');
  assert(!ui.isModalOpen && !ui.keybindDraft);
  assert.deepEqual(ui.keybinds.jump, ['Space']);
  assert.equal(browserBindings, undefined);

  open();
  ui.assignActionToKey('jump', 'ControlLeft');
  ui.closePanel();
  const persist = ui.persistCharacterRoster;
  ui.persistCharacterRoster = () => false;
  assert.equal(ui.confirmInGamePrompt(), false);
  assert.deepEqual(ui.keybinds.jump, ['Space']);
  assert.deepEqual(ui.getSelectedCharacterSlot().character.payload.ui.keybinds.jump, ['Space']);
  assert(ui.isModalOpen && ui.keybindDraft, 'a failed save keeps the edits available to retry');
  assert.equal(browserBindings, undefined);
  ui.persistCharacterRoster = persist;
  ui.closePanel();
  press('Enter');
  assert(!ui.isModalOpen && !ui.keybindDraft);
  assert.deepEqual(ui.keybinds.jump, ['ControlLeft']);
  assert.deepEqual(saved().jump, ['ControlLeft']);
  assert.deepEqual(browserBindings.jump, ['ControlLeft']);
  open();
  ui.restoreDefaultKeybinds();
  ui.handleAction('title');
  assert(ui.confirmPrompt && !ui.isStartScreenOpen);
  press('KeyN');
  assert(ui.isStartScreenOpen && !ui.keybindDraft);
  assert.deepEqual(saved().jump, ['ControlLeft']);
  assert.deepEqual(browserBindings.jump, ['ControlLeft']);
}

function createRecoveryStorage() {
  const key = data.CHARACTER_ROSTER_KEY;
  const records = new Map();
  let duringWrite = null;
  const storage = {
    get length() { return records.size; },
    key(i) { return Array.from(records.keys())[i] ?? null; },
    getItem(id) { return records.get(id) ?? null; },
    setItem(id, raw) {
      if (id === key && duringWrite) {
        const other = duringWrite;
        duringWrite = null;
        other();
      }
      records.set(id, raw);
    },
    removeItem(id) { records.delete(id); }
  };
  Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
  return { records, storage, beforeCommit(callback) { duringWrite = callback; } };
}

function conflictingSaves() {
  const store = createRecoveryStorage();
  const first = createTab();
  const other = createTab('slot_2');
  first.engine.state.player.name = 'Nova';
  other.engine.state.player.name = 'Iris';
  first.characterRoster.sharedStorage.materials.gelDrop = 9;
  other.characterRoster.sharedStorage.materials.gelDrop = 7;
  store.beforeCommit(() => assert(other.saveActiveCharacter({ manual: true })));
  assert(first.saveActiveCharacter({ manual: true }));
  return store;
}

function openRecovery() {
  const tab = createTab();
  tab.isStartScreenOpen = true;
  return tab;
}

function testInvalidRecovery() {
  const { records } = conflictingSaves();
  const key = data.CHARACTER_ROSTER_KEY;
  const initial = openRecovery();
  const other = initial.rosterOverlap;
  for (const change of [
    save => { delete save.previousRoster; },
    save => { save.previousRoster = 12; },
    save => { save.revision = [save.revision]; },
    save => { save.version = 99; }
  ]) {
    const save = JSON.parse(other.raw);
    change(save);
    records.set(other.key, JSON.stringify(save));
    const before = new Map(records);
    const tab = openRecovery();
    assert.equal(tab.rosterIssue, 'read', 'an unreadable recovery cannot replace a good primary');
    assert.equal(tab.rosterReadFailure, 'format');
    let review;
    tab.openReviewDialog = options => { review = options; };
    tab.inspectRosterReadFailure();
    assert(review.copies.some(copy => copy.raw === records.get(other.key) && copy.inspect));
    assert(!tab.resolveRosterOverlap(true));
    assert(!tab.persistCharacterRoster());
    assert.deepEqual(records, before);
  }

  // A damaged recovery under the primary's own revision must not be
  // mistaken for an identical backup and skipped during review.
  records.delete(other.key);
  const primary = records.get(key);
  const currentKey = initial.getRosterRevisionKey(JSON.parse(primary).revision);
  records.set(currentKey, '{');
  assert.equal(openRecovery().rosterIssue, 'read');
  assert.equal(records.get(key), primary);
  records.set(currentKey, primary);
  const edited = JSON.parse(primary);
  const hero = edited.slots.find(slot => slot.character).character;
  hero.level = hero.payload.state.player.level = 14;
  records.set(key, JSON.stringify(edited));
  const before = new Map(records);
  const refused = openRecovery();
  assert.equal(refused.rosterIssue, 'read', 'a different valid character with the same revision is ambiguous');
  assert(!refused.persistCharacterRoster());
  assert.deepEqual(records, before);
  records.set(key, primary);
  assert(!openRecovery().rosterIssue);
}

function testRevisionCleanup() {
  const key = data.CHARACTER_ROSTER_KEY;
  for (const method of ['removeItem', 'getItem']) {
    for (const action of ['save', 'delete', 'choose']) {
      const selecting = action === 'choose';
      const { storage, records } = selecting ? conflictingSaves() : createRecoveryStorage();
      const tab = selecting ? openRecovery() : createTab();
      if (!selecting) {
        tab.engine.state.player.name = 'Nova';
        assert(tab.saveActiveCharacter({ manual: true }));
      }
      const primary = records.get(key);
      const oldKey = tab.getRosterRevisionKey(JSON.parse(primary).revision);
      const original = storage[method];
      storage[method] = (id, ...args) => {
        if (id === oldKey) throw new Error('Cleanup unavailable');
        return original(id, ...args);
      };
      if (action === 'delete') {
        tab.isCharacterSelectOpen = true;
        tab.pendingDeleteCharacterSlotId = 'slot_1';
        assert(tab.confirmDeleteSelectedCharacter());
        assert(!tab.characterRoster.slots[0].character);
        assert(!tab.pendingDeleteCharacterSlotId);
      } else if (selecting) {
        assert(tab.resolveRosterOverlap(true));
        assert.equal(tab.characterRoster.slots[1].character.name, 'Iris');
        assert.equal(tab.characterRoster.sharedStorage.materials.gelDrop, 7);
      } else {
        tab.engine.state.player.level = 14;
        assert(tab.saveActiveCharacter({ manual: true }));
        assert(!tab.characterAutoSaveDirty);
      }
      const committed = records.get(key);
      assert.notEqual(committed, primary);
      assert.equal(tab.rosterIssue, 'cleanup');
      const afterCommit = new Map(records);
      assert(!tab.retryCharacterStorage());
      assert.deepEqual(records, afterCommit, 'a blocked retry must not write another version');
      assert.equal(openRecovery().rosterIssue, method === 'removeItem' ? 'overlap' : 'read');
      storage[method] = original;
      assert(tab.retryCharacterStorage());
      assert(!tab.rosterIssue);
      assert.equal(records.size, 2);
      assert.equal(records.get(key), committed, 'cleanup never repeats the action');
      const reopened = openRecovery();
      assert(!reopened.rosterIssue);
      assert.deepEqual(reopened.characterRoster.slots.map(slot => slot.character?.name),
        tab.characterRoster.slots.map(slot => slot.character?.name));
    }
  }

  // A later failed save can change the in-memory character before the
  // storage permission returns. Retry must preserve that later progress.
  {
    const { storage, records } = createRecoveryStorage();
    const ui = createTab();
    assert(ui.saveActiveCharacter({ manual: true }));
    const remove = storage.removeItem;
    storage.removeItem = () => { throw new Error('Blocked removal'); };
    ui.engine.state.player.level = 14;
    assert(ui.saveActiveCharacter({ manual: true }));
    const saved = new Map(records);
    ui.engine.state.player.level = 15;
    assert(!ui.saveActiveCharacter({ manual: true }));
    assert.equal(ui.rosterIssue, 'cleanup');
    assert(ui.characterAutoSaveDirty);
    assert.deepEqual(records, saved);
    storage.removeItem = remove;
    assert(ui.retryCharacterStorage());
    assert(!ui.characterAutoSaveDirty && !ui.rosterIssue);
    assert.equal(records.size, 2);
    assert.equal(openRecovery().characterRoster.slots[0].character.level, 15);
  }

  // A later writer takes precedence over an old pending cleanup.
  const { storage, records } = createRecoveryStorage();
  const tab = createTab();
  assert(tab.saveActiveCharacter({ manual: true }));
  const prior = records.get(key);
  const remove = storage.removeItem;
  storage.removeItem = () => { throw new Error('Blocked removal'); };
  tab.engine.state.player.level = 20;
  assert(tab.saveActiveCharacter({ manual: true }));
  storage.removeItem = remove;
  records.set(key, prior);
  const before = new Map(records);
  assert(!tab.retryCharacterStorage());
  assert.equal(tab.rosterIssue, 'conflict');
  assert.deepEqual(records, before);
}

function testRewardRecovery() {
  const { records } = conflictingSaves();
  const key = data.CHARACTER_ROSTER_KEY;
  const pair = openRecovery();
  const other = pair.rosterOverlap;
  const primary = records.get(key);
  const mirror = pair.getRosterRevisionKey(JSON.parse(primary).revision);
  const intact = new Map(records);
  for (const damage of [
    state => { state.rewardInbox = { version: 9, sequence: 0, entries: [] }; },
    state => { state.rewardInbox = { version: 1, sequence: 1,
      entries: [{ id: 1, source: 'Dungeon', materials: { unknownItem: 1 } }] }; },
    state => { state.season.waitingWeeks = [{}]; }
  ]) {
    for (const fromRecovery of [true, false]) {
      const record = JSON.parse(fromRecovery ? other.raw : primary);
      const payload = record.slots.find(slot => slot.character).character.payload;
      damage(payload.state);
      assert(!pair.engine.restore(payload));
      const raw = JSON.stringify(record);
      for (const id of fromRecovery ? [other.key] : [key, mirror]) records.set(id, raw);
      const before = new Map(records);
      const tab = openRecovery();
      assert.equal(tab.rosterIssue, 'read', 'an unreadable reward must not replace the playable roster');
      assert.equal(tab.rosterReadFailure, 'format');
      assert(!tab.resolveRosterOverlap(true));
      assert(!tab.persistCharacterRoster());
      let review;
      tab.openReviewDialog = options => { review = options; };
      tab.inspectRosterReadFailure();
      assert(review.copies.some(copy => copy.raw === raw && copy.inspect));
      assert.deepEqual(records, before);
      for (const [id, value] of intact) records.set(id, value);
    }
  }

  const healthy = JSON.parse(other.raw);
  healthy.slots.find(slot => slot.character).character.payload.state.rewardInbox = {
    version: 1, sequence: 1, entries: [{ id: 1, source: 'Dungeon', materials: { gelDrop: 2 } }]
  };
  records.set(other.key, JSON.stringify(healthy));
  assert(openRecovery().resolveRosterOverlap(true));
  const restored = openRecovery();
  assert(!restored.rosterIssue);
  assert(restored.engine.restore(restored.characterRoster.slots[1].character.payload));
  assert.equal(restored.engine.state.rewardInbox.entries[0].materials.gelDrop, 2);
}

function testOverlappingChoices() {
  for (const takeOther of [true, false]) {
    const { records, beforeCommit } = conflictingSaves();
    const a = openRecovery();
    const b = openRecovery();
    beforeCommit(() => assert(b.resolveRosterOverlap(!takeOther)));
    assert(a.resolveRosterOverlap(takeOther));
    const next = openRecovery();
    assert.equal(next.rosterIssue, 'overlap', 'opposite decisions must leave both saves recoverable');
    assert.equal(records.size, 3, 'two competing decisions replace the two inputs');
    const summary = roster => [
      roster.slots.find(slot => slot.character).character.name,
      roster.sharedStorage.materials.gelDrop
    ];
    const choices = [summary(next.characterRoster), summary(JSON.parse(next.rosterOverlap.raw))];
    assert.deepEqual(choices.sort(), [['Iris', 7], ['Nova', 9]]);
    assert(next.resolveRosterOverlap(takeOther));
    assert(!openRecovery().rosterIssue);
    assert.equal(records.size, 2);
  }

  const { records, storage } = conflictingSaves();
  const tab = openRecovery();
  const before = new Map(records);
  const write = storage.setItem;
  for (const primary of [false, true]) {
    const message = { textContent: '' };
    tab.rosterNotice = { firstElementChild: message };
    storage.setItem = (key, value) => {
      if ((key === data.CHARACTER_ROSTER_KEY) === primary) throw Object.assign(new Error('Quota'), { name: 'QuotaExceededError' });
      write(key, value);
    };
    assert(!tab.resolveRosterOverlap(true));
    assert.equal(tab.rosterIssue, 'overlap');
    assert.deepEqual(records, before);
    assert.match(message.textContent, /storage/i, 'use the visible save notice on the character screen');
  }
  storage.setItem = write;
  assert(tab.resolveRosterOverlap(true));
  assert.equal(openRecovery().characterRoster.sharedStorage.materials.gelDrop, 7);
}

function testInterruptedFirstSave() {
  for (const legacy of [false, true]) {
    for (const recover of [false, true]) {
      const { records } = conflictingSaves();
      const key = data.CHARACTER_ROSTER_KEY;
      const prior = JSON.parse(records.get(key));
      const old = JSON.stringify({ version: 1, slots: prior.slots, sharedStorage: prior.sharedStorage });
      const tab = openRecovery();
      records.delete(tab.getRosterRevisionKey(prior.revision));
      records.delete(key);
      if (legacy) records.set(tab.getPreviousRosterKey(), old);
      const session = openRecovery();
      let dialog;
      session.openReviewDialog = options => { dialog = options; };
      session.retryCharacterStorage();
      assert.equal(dialog.copies[0].raw, legacy ? old : null);
      if (!legacy) assert.match(dialog.confirmLabel, /empty/i);
      assert(recover ? dialog.onOther() : dialog.onConfirm());
      const selected = openRecovery();
      assert(!selected.rosterIssue);
      const hero = selected.characterRoster.slots.find(slot => slot.character)?.character;
      assert.equal(hero?.name, recover ? 'Iris' : legacy ? 'Nova' : undefined);
      assert.equal(records.get(tab.getPreviousRosterKey()), legacy ? old : undefined);
    }
  }
}

function testReviewedCopies() {
  const { records } = conflictingSaves();
  const tab = openRecovery();
  let dialog;
  tab.openReviewDialog = options => { dialog = options; };
  tab.retryCharacterStorage();
  const other = tab.rosterOverlap;
  const replacement = JSON.parse(other.raw);
  replacement.sharedStorage.materials.gelDrop = 16;
  records.set(other.key, JSON.stringify(replacement));
  tab.characterRoster = tab.loadCharacterRoster();
  const updated = new Map(records);
  dialog.onOther();
  assert.deepEqual(records, updated, 'a dialog must act on the exact copies it displayed');

  // An older build changed a different key after the recovered save.
  // Acknowledge it in the comparison, never overwrite that key.
  const oldKey = tab.getPreviousRosterKey();
  const old = JSON.stringify({ ...replacement, version: 1 });
  records.set(oldKey, old);
  const review = openRecovery();
  assert.equal(review.rosterReadFailure, 'older');
  assert(review.keepCurrentRoster());
  review.openReviewDialog = options => { dialog = options; };
  review.retryCharacterStorage();
  assert(dialog.copies.some(copy => copy.raw === old && copy.inspect));
  assert(dialog.onOther());
  assert.equal(records.get(oldKey), old);
  const later = openRecovery();
  assert(!later.rosterIssue);
  assert.equal(later.characterRoster.sharedStorage.materials.gelDrop, 16);
}

async function testOverlappingWriters() {
  for (const locked of ['neither', 'first', 'last']) {
    checkOverlappingWriters(locked);
    await settleTestEngines();
  }
}

function checkOverlappingWriters(locked) {
  const key = data.CHARACTER_ROSTER_KEY;
  for (const target of ['slot_1', 'slot_2']) {
    for (const reverse of [true, false]) {
      const { records, storage, beforeCommit } = createRecoveryStorage();
      const pair = [createTab(), createTab(target)];
      if (reverse) pair.reverse();
      // b commits while a is between its final comparison and setItem.
      // Only one browser context has an exclusive Web Lock in a mixed pair.
      const [a, b] = pair;
      if (locked !== 'neither') {
        const owner = locked === 'first' ? b : a;
        owner.rosterLocks = {};
        owner.rosterWriterRelease = () => {};
      }
      a.engine.state.player.name = 'Nova';
      b.engine.state.player.name = 'Iris';
      a.characterRoster.sharedStorage.materials.gelDrop = 9;
      b.characterRoster.sharedStorage.materials.gelDrop = 7;
      beforeCommit(() => assert(b.saveActiveCharacter({ manual: true })));
      assert(a.saveActiveCharacter({ manual: true }));
      const reopened = createTab();
      reopened.isStartScreenOpen = true;
      assert.equal(reopened.rosterIssue, 'overlap', 'writer with lock: ' + locked);
      assert.equal(reopened.characterRoster.sharedStorage.materials.gelDrop, 9);
      assert(!reopened.persistCharacterRoster());
      const before = new Map(records);
      assert(reopened.retryCharacterStorage());
      assert(reopened.cancelConfirmPrompt());
      assert.deepEqual(records, before, 'cancel preserves both copies');
      assert(reopened.resolveRosterOverlap(reverse));
      const selected = createTab();
      assert(!selected.rosterIssue);
      const slot = selected.characterRoster.slots.find(entry => entry.character);
      assert.equal(slot.character.name, reverse ? 'Iris' : 'Nova');
      assert.equal(slot.slotId, (reverse ? b : a).selectedCharacterSlotId);
      assert.equal(selected.characterRoster.sharedStorage.materials.gelDrop, reverse ? 7 : 9);
      if (locked !== 'neither') {
        selected.rosterLocks = {};
        selected.rosterWriterRelease = () => {};
      }
      for (let i = 0; i < 4; i++) assert(selected.persistCharacterRoster());
      assert.equal(records.size, 2, 'a single save has one current recovery copy');
      const saved = records.get(key);
      const write = storage.setItem.bind(storage);
      const beforeFailure = new Map(records);
      storage.setItem = (id, value) => {
        if (id !== key) throw Object.assign(new Error('Quota'), { name: 'QuotaExceededError' });
        write(id, value);
      };
      assert(!selected.saveActiveCharacter({ manual: true }));
      assert.deepEqual(records, beforeFailure, 'do not replace the primary if recovery cannot be staged');
      assert(selected.characterAutoSaveDirty && selected.rosterQuotaExceeded);
      storage.setItem = (id, value) => {
        if (id === key) throw Object.assign(new Error('Quota'), { name: 'QuotaExceededError' });
        write(id, value);
      };
      assert(!selected.saveActiveCharacter({ manual: true }));
      assert.equal(records.get(key), saved);
      assert.equal(records.size, 2, 'a failed commit must not strand a partial save');
      storage.setItem = write;
      assert(selected.retryCharacterStorage());
    }
  }
}

function testRosterGenerations() {
  const store = useMemoryStorage();
  const oldKey = 'projectStarfallCharacterRoster.v1';
  assert.notEqual(data.CHARACTER_ROSTER_KEY, oldKey);
  const get = store.getItem.bind(store);
  const set = store.setItem.bind(store);
  let previous = null;
  let full = false;
  store.getItem = key => key === oldKey ? previous : get(key);
  store.setItem = (key, text) => {
    assert.notEqual(key, oldKey);
    if (full && key === data.CHARACTER_ROSTER_KEY) throw new Error('Quota exceeded');
    set(key, text);
  };
  const initial = createTab('slot_3');
  initial.engine.state.player.name = 'Iris';
  initial.characterRoster.sharedStorage.materials = { gelDrop: 27 };
  assert(initial.saveActiveCharacter({ force: true }));
  const source = JSON.parse(store.raw);
  const legacy = JSON.stringify({
    version: 1, slots: [source.slots[2]], activeSlotId: 'slot_3', sharedStorage: source.sharedStorage
  });
  store.raw = null;
  previous = legacy;
  const tab = createTab('slot_3');
  assert.equal(store.raw, null, 'preview never writes');
  assert.equal(tab.characterRoster.slots[2].character.name, 'Iris');
  full = true;
  assert(!tab.persistCharacterRoster());
  assert.equal(store.raw, null);
  assert.equal(previous, legacy);
  full = false;
  assert(tab.persistCharacterRoster());
  assert.equal(JSON.parse(store.raw).version, 2);
  assert.equal(previous, legacy);
  assert.equal(createTab().characterRoster.sharedStorage.materials.gelDrop, 27);
  const next = store.raw;
  previous = legacy.replace('"gelDrop":27', '"gelDrop":29');
  assert.notEqual(previous, legacy);
  assert(!tab.persistCharacterRoster());
  const later = createTab();
  assert.equal(later.rosterIssue, 'read');
  assert.equal(later.rosterReadFailure, 'older');
  assert(!later.persistCharacterRoster());
  assert.equal(store.raw, next);
  const changed = previous;
  later.isStartScreenOpen = true;
  assert(later.keepCurrentRoster());
  assert.equal(later.characterRoster.sharedStorage.materials.gelDrop, 27);
  assert(later.persistCharacterRoster());
  assert.equal(previous, changed);
  assert(!createTab().rosterIssue);
  const current = store.raw;
  store.raw = null;
  previous = current;
  assert.equal(createTab().rosterIssue, 'read', 'a future version under the v1 key must stay untouched');
  assert.equal(store.raw, null);
  assert.equal(previous, current);
}

async function testRosterShape() {
  const store = useMemoryStorage();
  const original = createTab('slot_3');
  original.engine.state.player.name = 'Iris';
  original.characterRoster.sharedStorage.materials = { gelDrop: 19 };
  assert(original.saveActiveCharacter({ force: true }));
  const full = JSON.parse(store.raw);
  for (const slots of [[full.slots[2]], [null, null, full.slots[2]], [...full.slots].reverse()]) {
    store.raw = JSON.stringify({ ...full, slots });
    for (let repeat = 0; repeat < 2; repeat++) {
      const tab = createTab('slot_3');
      assert(!tab.rosterIssue);
      assert.deepEqual(tab.characterRoster.slots.filter(slot => slot.character).map(slot => slot.slotId), ['slot_3']);
      assert.equal(tab.characterRoster.activeSlotId, 'slot_3');
      assert.equal(tab.characterRoster.slots[2].character.name, 'Iris');
      assert.equal(tab.characterRoster.sharedStorage.materials.gelDrop, 19);
      assert(tab.persistCharacterRoster());
    }
  }
  for (const mutate of [
    roster => { roster.version = 99; },
    roster => { roster.slots.push({ slotId: 'slot_9', character: null }); },
    roster => { roster.slots[0].slotId = 'slot_3'; },
    roster => { roster.slots[2].character.slotId = 'slot_1'; },
    roster => { delete roster.slots[2].slotId; },
    roster => { roster.slots[2].character.payload.version = 99; },
    roster => { roster.slots[2].character.payload.state.player.classId = 'unknown'; },
    roster => { delete roster.slots[2].character.payload.state.player; },
    roster => { delete roster.slots[2].character.payload.state.inventory; },
    roster => { roster.slots[2].character.payload.state.expeditions = { checkpoint: { version: 9, mapId: 'starfallCrossing' } }; },
    roster => { roster.sharedStorage.version = 99; },
    roster => { roster.sharedStorage.materials.gelDrop = -2; },
    roster => { roster.sharedStorage.inventory = [{}]; },
    roster => { delete roster.sharedStorage; }
  ]) {
    await settleTestEngines();
    const malformed = structuredClone(full);
    mutate(malformed);
    const raw = store.raw = JSON.stringify(malformed);
    const before = store.writes;
    const tab = createTab('slot_3');
    assert.equal(tab.rosterIssue, 'read', String(mutate));
    assert(!tab.saveActiveCharacter({ manual: true }));
    assert(!tab.persistCharacterRoster({ deleting: true }));
    tab.isStartScreenOpen = true;
    assert(!tab.openCharacterSelect());
    assert(!tab.retryCharacterStorage());
    assert.equal(store.raw, raw);
    assert.equal(store.writes, before);
  }
  store.raw = JSON.stringify(full);
  const tab = createTab('slot_3');
  const old = store.raw;
  tab.characterRoster.slots[2].character.payload.version = 99;
  assert(!tab.persistCharacterRoster(), 'reject a damaged in-memory payload before writing');
  assert.equal(store.raw, old);
  const save = tab.engine.serialize();
  save.version = 99;
  save.state.player.level = 33;
  assert(!tab.engine.restore(save));
  assert.equal(tab.engine.state.player.level, 1);
}

function testStaleRoster() {
  const storage = useMemoryStorage();
  const first = createTab();
  const second = createTab('slot_2');
  first.engine.state.player.level = 14;
  assert(first.saveActiveCharacter({ force: true }));
  second.engine.state.player.level = 7;
  assert(!second.saveActiveCharacter({ manual: true }));
  assert.equal(second.rosterIssue, 'conflict');
  assert(second.characterAutoSaveDirty);
  second.suspendInputsAndSave();
  assert(!second.openCharacterSelect(), 'a stale logout cannot overwrite a newer roster');
  assert.equal(storage.writes, 1);
  assert.equal(JSON.parse(storage.raw).slots[0].character.level, 14);
  assert(second.retryCharacterStorage());
  assert(second.cancelConfirmPrompt());
  assert.equal(second.engine.state.player.level, 7);
  assert(second.characterAutoSaveDirty, 'cancelling reload retains the unsaved character');

  const latest = storage.raw;
  storage.raw = '{broken';
  assert(second.retryCharacterStorage());
  assert(!second.confirmInGamePrompt(), 'unreadable data cannot replace live progress');
  assert(second.characterAutoSaveDirty);
  assert.equal(second.engine.state.player.level, 7);
  storage.raw = latest;
  assert(second.retryCharacterStorage());
  assert(second.confirmInGamePrompt());
  assert(second.isCharacterSelectOpen && !second.rosterIssue && !second.characterAutoSaveDirty);
  assert.equal(second.characterRoster.slots[0].character.level, 14);
  assert.equal(second.characterRoster.slots[1].character, null);

  const stale = createTab();
  const gear = stale.engine.state.equipment.weapon;
  first.engine.state.player.level = 15;
  assert(first.saveActiveCharacter({ force: true }));
  assert(!stale.transferInventoryPayloadToStorage({ tab: 'equipment', source: 'equipped', id: gear.uid }, 0, 1));
  assert.equal(stale.engine.state.equipment.weapon, gear);
  assert.equal(stale.characterRoster.sharedStorage.inventory.length, 0);
  second.pendingDeleteCharacterSlotId = 'slot_1';
  assert(!second.confirmDeleteSelectedCharacter());
  assert(!second.startSelectedCharacter());
  assert(second.retryCharacterStorage());
  assert.equal(second.pendingDeleteCharacterSlotId, '');
  assert.equal(second.characterRoster.slots[0].character.level, 15);
  assert.equal(storage.writes, 2, 'stale transfers, deletes and character selection never persist');
  storage.raw = null;
  assert(!first.saveActiveCharacter({ force: true }), 'external clearing cannot be undone by an old tab');
  assert.equal(storage.raw, null);
}

async function testRosterWriter() {
  const storage = useMemoryStorage();
  let owner = null;
  const locks = {
    async query() { return { held: owner ? [owner] : [] }; },
    async request(name, options, callback) {
      assert.equal(name, data.CHARACTER_ROSTER_KEY);
      assert.deepEqual(options, { mode: 'exclusive', ifAvailable: true });
      await Promise.resolve();
      if (owner) return callback(null);
      owner = { name };
      try {
        return await callback(owner);
      } finally {
        owner = null;
      }
    }
  };
  const first = createTab();
  first.isStartScreenOpen = true;
  first.setupRosterWriter(locks);
  const start = first.openCharacterSelect();
  assert.equal(start, first.openCharacterSelect(), 'rapid Start presses share a single request');
  assert(await start);
  first.isCharacterSelectOpen = false;
  const second = createTab();
  second.isStartScreenOpen = true;
  second.setupRosterWriter(locks);
  await Promise.resolve();
  assert.equal(second.rosterIssue, 'busy', 'the second tab warns at the title');
  assert(!await second.openCharacterSelect());
  assert(second.isStartScreenOpen);
  first.engine.state.player.level = 21;
  assert(first.saveActiveCharacter({ force: true }));
  first.releaseRosterWriter();
  assert(!first.saveActiveCharacter({ force: true }), 'a suspended tab has no writer');
  assert(await second.retryCharacterStorage());
  assert(!second.rosterIssue && second.isCharacterSelectOpen);
  assert.equal(second.characterRoster.slots[0].character.level, 21);
  second.isCharacterSelectOpen = false;
  second.engine.state.player.level = 22;
  assert(second.saveActiveCharacter({ force: true }));
  second.releaseRosterWriter();
  first.engine.start = () => {};
  assert(await first.claimRosterWriter());
  assert.equal(first.rosterIssue, 'conflict', 'a restored tab must recheck changes made during suspension');
  assert(!first.saveActiveCharacter({ force: true }));
  first.releaseRosterWriter();
  assert.equal(JSON.parse(storage.raw).slots[0].character.level, 22);
  assert.equal(storage.writes, 2);
  const abandoned = createTab();
  abandoned.isStartScreenOpen = true;
  abandoned.setupRosterWriter(locks);
  const pending = abandoned.openCharacterSelect();
  abandoned.releaseRosterWriter();
  assert(!await pending, 'an abandoned page must not retain an in-flight writer');
  await Promise.resolve();
  assert(!owner);

  assert(await abandoned.openCharacterSelect());
  assert(abandoned.handleAction('title'));
  await Promise.resolve();
  assert(abandoned.isStartScreenOpen && !owner, 'returning to title frees the roster');

  const denied = createTab();
  denied.isStartScreenOpen = true;
  denied.setupRosterWriter({ request: async () => { throw new Error('Web Locks disabled'); } });
  assert(await denied.openCharacterSelect());
  assert(!denied.rosterLocks);
  storage.raw = null;
  assert(!denied.startSelectedCharacter(), 'unavailable Web Locks still require source checks');
  assert.equal(denied.rosterIssue, 'conflict');
}

// Let deferred engine work release the previous fixtures before creating
// more characters. Keep each overlapping write itself synchronous.
async function settleTestEngines() {
  await new Promise(setImmediate);
  await new Promise(setImmediate);
}

async function run() {
  const originalStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  try {
    for (const check of [
      testSlotDropFallback, testInputOwnership, testQuestReading, testQuestChoice,
      testCanvasPressOwnership, testDesktopShortcuts, testJumpChords, testUpgradeOutcomes,
      testGuideAndLogControls, testGrowthTraits, testCardSlots, testCardDeckBadges, testLinkedPanels, testPanelReturn, testForgeControls,
      testUpgradeReview, testReservedKeyDrops, testGuidePageKeys, testKeybindLayoutReload,
      testSkillBookActions, testInventoryActivation, testPanelFeedback, testModuleDependencies, testIncompleteMapMechanics, testIncompleteBenchmark,
      testBenchmarkPersistence, testKeybindPrompt, testStorageControls, testStorageIntegrity,
      testStoragePrompt, testRoster, testRosterShape, testRosterGenerations, testInvalidRecovery,
      testRewardRecovery, testRevisionCleanup, testOverlappingChoices, testReviewedCopies,
      testInterruptedFirstSave, testOverlappingWriters, testStaleRoster, testRosterWriter
    ]) {
      await check();
      await settleTestEngines();
    }
  } finally {
    if (originalStorage) Object.defineProperty(globalThis, 'localStorage', originalStorage);
    else delete globalThis.localStorage;
  }
  console.log('Starfall input ownership, shortcuts, touch, cross-tab saves and recovery passed.');
}

run().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
