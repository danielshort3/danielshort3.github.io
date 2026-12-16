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
  assert(engine.input.right, 'opening a conversation preserves held movement');
  key('ArrowRight', false);
  assert(!engine.input.right, 'release reaches the game while talking');
  key('KeyY', true, { repeat: true });
  assert(ui.questPrompt, 'holding the Talk key cannot also accept a dialogue choice');
  assert(ui.dispatchTouchControlAction('attack', true), 'touch attacks remain available in dialogue');
  assert(engine.input.attack && ui.questPrompt);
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

async function run() {
  const originalStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  try {
    testInputOwnership();
    testDesktopShortcuts();
    testJumpChords();
    testUpgradeOutcomes();
    testKeybindLayoutReload();
    testKeybindPrompt();
    testRoster();
    testStaleRoster();
    await testRosterWriter();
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
