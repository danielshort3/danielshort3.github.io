'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..', '..');
const data = require(path.join(ROOT, 'js/games/project-starfall/project-starfall-data.js'));
const { createProjectStarfallEngine } = require(path.join(ROOT, 'js/games/project-starfall/project-starfall-engine.js'));
const { getClassPreview } = require(path.join(ROOT, 'js/games/project-starfall/ui/character-roster.js'));
const { ProjectStarfallUi } = require(path.join(ROOT, 'js/games/project-starfall/project-starfall-ui.js'));

const starterCatalog = new Map((data.SHOP_ITEMS || []).map((item) => [item.id, item]));
Object.values(data.BASE_CLASSES || {}).forEach((classData) => {
  const starterId = data.STARTER_ITEMS && data.STARTER_ITEMS[classData.id] && data.STARTER_ITEMS[classData.id][0];
  const starterWeapon = starterCatalog.get(starterId);
  assert(classData.roleProfile && classData.roleProfile.primary && classData.roleProfile.specialty && classData.roleProfile.summary,
    `${classData.name} should expose its real role, specialty, and combat summary to the class picker`);
  assert(classData.resourceName && classData.weaponType && classData.description,
    `${classData.name} should expose its resource, combat type, and description to the class picker`);
  assert(starterWeapon && starterWeapon.slot === 'weapon' && starterWeapon.classId === classData.id,
    `${classData.name} should resolve a real class-compatible starter weapon`);
});
const baseClassRoles = Object.values(data.BASE_CLASSES || {}).map((classData) => classData.roleProfile.primary);
assert.strictEqual(new Set(baseClassRoles).size, baseClassRoles.length,
  'base classes should advertise distinct field roles in the creation decision');
assert(!baseClassRoles.includes('Hybrid'),
  'the creation decision should not flatten every base class into the same Hybrid role');

let renderCalls = 0;
let createCalls = 0;
let focusedClassId = '';
const ui = Object.create(ProjectStarfallUi.prototype);
Object.assign(ui, {
  characterCreateDraft: {
    active: true,
    slotId: 'slot_1',
    name: 'Nova',
    classId: '',
    lookId: data.CHARACTER_LOOKS[0].id,
    step: 'class',
    error: ''
  },
  renderClassSelect() {
    renderCalls += 1;
  },
  focusCharacterCreateClassChoice(classId) {
    focusedClassId = classId;
    return true;
  },
  createCharacterFromDraft() {
    createCalls += 1;
    return true;
  }
});

assert.strictEqual(ui.chooseCharacterCreateClass('mage'), true,
  'choosing a valid base class should update the review draft');
assert.strictEqual(ui.characterCreateDraft.classId, 'mage',
  'the selected base class should remain in the draft until confirmation');
assert.strictEqual(ui.characterCreateDraft.error, '',
  'a valid selection should clear stale class errors');
assert.strictEqual(renderCalls, 1,
  'choosing a class should rerender the review state once');
assert.strictEqual(focusedClassId, 'mage',
  'the selected class control should regain focus after the review rerender');
assert.strictEqual(createCalls, 0,
  'choosing a class must not create, save, or enter the character');

let forcedSerializeCalls = 0;
let forcedPersistCalls = 0;
const emptyDraftSlot = { slotId: 'slot_1', character: null };
const saveGuardUi = Object.create(ProjectStarfallUi.prototype);
Object.assign(saveGuardUi, {
  engine: {
    state: { player: { classId: 'fighter' } },
    serialize() {
      forcedSerializeCalls += 1;
      return { state: { player: { classId: 'fighter' } } };
    }
  },
  snapshot: { state: { player: { classId: 'fighter' } } },
  selectedCharacterSlotId: 'slot_1',
  isCharacterSelectOpen: true,
  characterAutoSaveDirty: true,
  getCharacterSlot() {
    return emptyDraftSlot;
  },
  persistCharacterRoster() {
    forcedPersistCalls += 1;
    return true;
  }
});
assert.strictEqual(saveGuardUi.saveActiveCharacter({ force: true, silent: true }), false,
  'even a forced unload save should remain blocked while character selection is open');
assert.strictEqual(forcedSerializeCalls, 0,
  'a creation draft must not serialize the previously active engine character');
assert.strictEqual(forcedPersistCalls, 0,
  'a creation draft must not write an empty slot before explicit confirmation');
assert.strictEqual(emptyDraftSlot.character, null,
  'the selected empty slot should remain untouched throughout draft review');

assert.strictEqual(ui.confirmCharacterCreateStep(), true,
  'the class review confirmation should invoke final character creation');
assert.strictEqual(createCalls, 1,
  'final character creation should run exactly once after explicit confirmation');

ui.characterCreateDraft.classId = '';
assert.strictEqual(ui.chooseCharacterCreateClass('not_a_class'), false,
  'unknown class ids should be rejected');
assert.strictEqual(ui.characterCreateDraft.error, 'Choose a starting class.',
  'an invalid class selection should provide an accessible error');
assert.strictEqual(createCalls, 1,
  'invalid selections must not reach character creation');

let nameAdvanceCalls = 0;
ui.characterCreateDraft.step = 'name';
ui.advanceCharacterCreateName = () => {
  nameAdvanceCalls += 1;
  return true;
};
assert.strictEqual(ui.confirmCharacterCreateStep(), true,
  'the shared confirmation control should retain the name-step behavior');
assert.strictEqual(nameAdvanceCalls, 1,
  'name confirmation should advance to class selection without creating a character');

ui.characterCreateDraft = {
  active: true,
  slotId: 'slot_1',
  name: 'Nova',
  classId: 'fighter',
  lookId: data.CHARACTER_LOOKS[0].id,
  step: 'class',
  error: ''
};
const selectedMarkup = ui.renderCharacterCreateModal();
const fighter = data.BASE_CLASSES.fighter;
const fighterStarter = starterCatalog.get(data.STARTER_ITEMS.fighter[0]);
assert.strictEqual((selectedMarkup.match(/data-starfall-character-class=/g) || []).length, Object.keys(data.BASE_CLASSES).length,
  'the class rail should render every real base class exactly once');
assert(selectedMarkup.includes('aria-pressed="true"') && selectedMarkup.includes('project-starfall-character-choice-state') && selectedMarkup.includes('Selected'),
  'the chosen class should have an explicit visual and semantic selected state');
assert(selectedMarkup.includes('data-starfall-character-create-preview="fighter"') && selectedMarkup.includes('width="260" height="260"'),
  'the review should expose a substantially larger authored animation canvas');
assert(selectedMarkup.includes(fighter.roleProfile.primary) && selectedMarkup.includes(fighter.roleProfile.specialty) &&
  selectedMarkup.includes(fighter.resourceName) && selectedMarkup.includes(fighter.description) && selectedMarkup.includes(fighterStarter.name),
  'the dossier should render role, specialty, resource, description, and starter weapon from existing game data');
assert(selectedMarkup.includes('Create Nova as Fighter') && selectedMarkup.includes('data-starfall-character-create-confirm'),
  'the selected class should require a clearly labelled explicit confirmation');
assert(selectedMarkup.includes('Your character is not created until you confirm.'),
  'the class review should explain its non-persistent draft semantics');
assert(selectedMarkup.includes('data-starfall-character-create-modal') && selectedMarkup.includes('tabindex="-1"') && selectedMarkup.includes('aria-modal="true"'),
  'the class review should expose a programmatically focusable aria-modal boundary');

ui.characterCreateDraft.classId = '';
const emptyMarkup = ui.renderCharacterCreateModal();
assert(emptyMarkup.includes('Select a class to review') &&
  /data-starfall-character-create-confirm\s+disabled/.test(emptyMarkup),
  'the unselected review state should disable final creation and explain the next action');
ui.characterCreateDraft.step = 'name';
ui.characterRoster = { slots: [{ slotId: 'slot_1', index: 0, character: null }] };
const nameMarkup = ui.renderCharacterCreateModal();
assert(nameMarkup.includes('data-starfall-character-create-modal') && nameMarkup.includes('data-starfall-character-name'),
  'the name step should share the managed modal boundary and expose its primary field');
ui.characterCreateDraft.step = 'class';

const previewCanvas = {
  getAttribute(name) {
    if (name === 'data-starfall-character-create-preview') return 'archer';
    if (name === 'data-starfall-character-preview-state') return 'run';
    return '';
  },
  getContext() {
    return {};
  }
};
ui.isCharacterSelectOpen = true;
ui.elements = {
  classSelect: {
    querySelector() {
      return null;
    },
    querySelectorAll(selector) {
      assert(selector.includes('[data-starfall-character-create-preview]'),
        'the preview lifecycle should query the class-review animation canvas');
      return [previewCanvas];
    }
  }
};
const previewContexts = ui.getCharacterSelectPreviewContexts();
assert.strictEqual(previewContexts.length, 1,
  'the class review should join the existing character-select animation lifecycle');
assert.strictEqual(previewContexts[0].classData, data.BASE_CLASSES.archer,
  'the preview should resolve the selected class data');
assert.strictEqual(previewContexts[0].animation, data.BASE_CLASSES.archer.animation,
  'the preview should use the selected class authored runtime animation');
assert.strictEqual(previewContexts[0].state, 'run',
  'the large class review should use a visibly animated movement state');

let preloadCalls = 0;
let preloadedPaths = [];
let preloadLabel = '';
const preloadUi = Object.create(ProjectStarfallUi.prototype);
Object.assign(preloadUi, {
  engine: {
    preloadAssetPaths(paths, options) {
      preloadCalls += 1;
      preloadedPaths = paths.slice();
      preloadLabel = options && options.label;
      return Promise.resolve({ complete: true, loaded: paths.length });
    }
  },
  isCharacterSelectOpen: false
});
const firstPreload = preloadUi.preloadCharacterSelectPreviewAssets();
const secondPreload = preloadUi.preloadCharacterSelectPreviewAssets();
const expectedPreviewSheets = Array.from(new Set(Object.values(data.BASE_CLASSES)
  .map((classData) => classData.animation && classData.animation.sheet)
  .filter(Boolean))).sort();
assert.strictEqual(preloadCalls, 1,
  'repeated picker renders should share one asset-manager preload request');
assert.strictEqual(firstPreload, secondPreload,
  'the picker should return the in-flight or completed preload promise for the same class sheets');
assert.deepStrictEqual(preloadedPaths, expectedPreviewSheets,
  'the picker should actively preload every distinct base-class animation sheet');
assert.deepStrictEqual(preloadedPaths, [data.GENERIC_PLAYER_ANIMATION_ASSET.sheet],
  'fresh-load previews should reuse the restored shared player animation sheet');
assert.strictEqual(preloadLabel, 'character-select:base-class-previews',
  'the asset-manager request should be identifiable in loading diagnostics');

// Site navigation can release the route after the roster's asynchronous
// lock request has started a preview outside the route's frame tracker.
{
  const actions = [];
  const view = Object.create(ProjectStarfallUi.prototype);
  const listener = () => {};
  Object.assign(view, {
    isCharacterSelectOpen: true,
    previewMotionListener: listener,
    reducedMotionQuery: { removeEventListener(type, fn) {
      assert.strictEqual(type, 'change');
      assert.strictEqual(fn, listener);
      actions.push('listener');
    } },
    characterSelectPreviewFrame: 83,
    rosterWriterRelease: () => actions.push('writer'),
    mapTransition: { cancel: () => actions.push('travel') },
    engine: {
      stop: () => actions.push('engine'),
      destroyAudio: () => actions.push('audio'),
      rendererBackend: { destroy: () => actions.push('renderer') }
    }
  });
  const previous = global.window;
  try {
    global.window = { cancelAnimationFrame: id => actions.push(id) };
    view.leaveGameRoute();
    assert.deepStrictEqual(actions.sort(), [83, 'audio', 'engine', 'listener', 'renderer', 'travel', 'writer']);
    assert(!view.isCharacterSelectOpen && !view.previewMotionListener && !view.characterSelectPreviewFrame);
    assert.strictEqual(view.syncCharacterSelectPreviewLoop(), false, 'late preview art cannot restart a closed route');
  } finally {
    if (previous === undefined) delete global.window;
    else global.window = previous;
  }
}

function createFocusableControl(attributes) {
  return {
    attributes: Object.assign({}, attributes || {}),
    hidden: false,
    focusCalls: 0,
    focusOptions: null,
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null;
    },
    hasAttribute(name) {
      return Object.prototype.hasOwnProperty.call(this.attributes, name);
    },
    focus(options) {
      this.focusCalls += 1;
      this.focusOptions = options || null;
    }
  };
}

const firstClassControl = createFocusableControl({ 'data-starfall-character-class': 'fighter' });
const selectedClassControl = createFocusableControl({ 'data-starfall-character-class': 'mage' });
const finalModalControl = createFocusableControl({ 'data-starfall-character-create-cancel': '' });
const nameControl = createFocusableControl({ 'data-starfall-character-name': '' });
const modalControls = [firstClassControl, selectedClassControl, finalModalControl];
const modal = {
  focusCalls: 0,
  querySelector(selector) {
    return selector === '[data-starfall-character-name]' ? nameControl : null;
  },
  querySelectorAll() {
    return modalControls;
  },
  contains(control) {
    return modalControls.includes(control) || control === nameControl;
  },
  focus() {
    this.focusCalls += 1;
  }
};
const keyboardUi = Object.create(ProjectStarfallUi.prototype);
Object.assign(keyboardUi, {
  characterCreateDraft: { active: true, classId: '', step: 'name' },
  elements: {
    classSelect: {
      querySelector() {
        return modal;
      }
    }
  }
});
assert.strictEqual(keyboardUi.focusCharacterCreatePrimaryControl(), true,
  'a freshly rendered name step should focus its primary field');
assert.strictEqual(nameControl.focusCalls, 1,
  'the name field should receive initial modal focus');
keyboardUi.characterCreateDraft = { active: true, classId: 'mage', step: 'class' };
assert.strictEqual(keyboardUi.focusCharacterCreatePrimaryControl(), true,
  'a freshly rendered class step should focus the relevant class control');
assert.strictEqual(selectedClassControl.focusCalls, 1,
  'the selected class should receive focus after the review rerenders');

let tabPrevented = 0;
assert.strictEqual(keyboardUi.handleCharacterCreateModalKey({
  code: 'Tab',
  target: finalModalControl,
  shiftKey: false,
  preventDefault() { tabPrevented += 1; }
}, true), true, 'Tab from the last control should wrap inside the aria-modal dialog');
assert.strictEqual(firstClassControl.focusCalls, 1,
  'forward Tab should wrap to the first modal control');
assert.strictEqual(tabPrevented, 1,
  'wrapping Tab should prevent focus from escaping to the page');
assert.strictEqual(keyboardUi.handleCharacterCreateModalKey({
  code: 'Tab',
  target: firstClassControl,
  shiftKey: true,
  preventDefault() { tabPrevented += 1; }
}, true), true, 'Shift+Tab from the first control should wrap inside the aria-modal dialog');
assert.strictEqual(finalModalControl.focusCalls, 1,
  'reverse Tab should wrap to the last modal control');

let enterConfirmCalls = 0;
keyboardUi.characterCreateDraft = { active: true, classId: '', step: 'name' };
keyboardUi.confirmCharacterCreateStep = () => {
  enterConfirmCalls += 1;
  return true;
};
assert.strictEqual(keyboardUi.handleCharacterCreateModalKey({
  code: 'Enter',
  target: nameControl,
  repeat: false,
  preventDefault() {}
}, true), true, 'Enter in the name field should safely invoke the current step confirmation');
assert.strictEqual(enterConfirmCalls, 1,
  'name-field Enter should advance once without bypassing class review');
assert.strictEqual(keyboardUi.handleCharacterCreateModalKey({
  code: 'Enter',
  target: selectedClassControl,
  repeat: false,
  preventDefault() {}
}, true), false, 'Enter on a class button should retain its native select-only click behavior');
assert.strictEqual(enterConfirmCalls, 1,
  'class-button Enter must not create or confirm a character');

const detachedCreateTrigger = createFocusableControl({ 'data-starfall-character-create-open': 'slot_1' });
detachedCreateTrigger.isConnected = false;
const returnSlotControl = createFocusableControl({ 'data-starfall-character-slot': 'slot_1' });
returnSlotControl.isConnected = true;
const escapeModal = {
  contains() { return true; },
  querySelectorAll() { return [nameControl, finalModalControl]; }
};
const escapeUi = Object.create(ProjectStarfallUi.prototype);
Object.assign(escapeUi, {
  characterCreateDraft: { active: true, slotId: 'slot_1', step: 'name', error: '' },
  characterCreateReturnFocus: { element: detachedCreateTrigger, slotId: 'slot_1' },
  characterSelectPopover: { active: false },
  elements: {
    classSelect: {
      querySelector() { return escapeModal; },
      querySelectorAll() { return [returnSlotControl]; }
    }
  },
  renderClassSelect() {},
  closeCharacterSelectPopover() { return false; }
});
let escapePrevented = 0;
assert.strictEqual(escapeUi.handleCharacterCreateModalKey({
  code: 'Escape',
  target: nameControl,
  preventDefault() { escapePrevented += 1; }
}, true), true, 'Escape should cancel the aria-modal creation flow');
assert.strictEqual(escapeUi.characterCreateDraft.active, false,
  'Escape cancellation should close the draft without creating a character');
assert.strictEqual(returnSlotControl.focusCalls, 1,
  'closing the modal should restore focus to the initiating empty slot when its create button was replaced');
assert.strictEqual(detachedCreateTrigger.focusCalls, 0,
  'focus restoration should not target a detached create trigger');
assert.strictEqual(escapePrevented, 1,
  'Escape cancellation should suppress the browser default');

const uiSource = fs.readFileSync(path.join(ROOT, 'js/games/project-starfall/project-starfall-ui.js'), 'utf8');
assert(uiSource.includes('this.preloadCharacterSelectPreviewAssets();') && uiSource.includes('this.focusCharacterCreatePrimaryControl();'),
  'each real picker render should start asset readiness and apply step-appropriate focus');
assert(uiSource.includes('openCharacterCreate(characterSelectAction.slotId, target)') && uiSource.includes('openCharacterCreate(createSlotId, target)'),
  'both roster click paths should preserve the initiating create trigger for focus restoration');

const css = fs.readFileSync(path.join(ROOT, 'css/games/project-starfall/character-select.css'), 'utf8');
assert(css.includes('.project-starfall-character-class-picker') &&
  css.includes('.project-starfall-character-class-review') &&
  css.includes('.project-starfall-character-create-preview'),
  'the class picker should have dedicated rail, dossier, and large-preview styling');
assert(css.includes('button.is-selected') && css.includes('inset 4px 0 0 var(--starfall-class-accent'),
  'the selected class should be materially clearer than an unselected option');
assert(css.includes('@media (max-width: 720px)') &&
  css.includes('.project-starfall-character-create-modal.is-class-step > .project-starfall-character-actions') &&
  css.includes('.project-starfall-canvas-wrap:has(.project-starfall-class-select:not([hidden]))'),
  'the two-step class review should expand the mobile game surface and adapt its confirmation controls');
assert(css.includes('button:focus-visible'),
  'class controls should retain a high-contrast keyboard focus treatment');

function clickPath(panel, id, trialId) {
  const attributes = { 'data-starfall-advanced': id, 'data-starfall-advanced-trial': trialId };
  const target = {
    closest(selector) { return selector.includes('data-starfall-advanced') ? target : null; },
    getAttribute(key) { return attributes[key] || null; },
    hasAttribute(key) { return !!attributes[key]; }
  };
  panel.handleClick({ target });
}

function testPath(branch) {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass(branch.baseClass));
  const player = engine.state.player;
  const base = getClassPreview(branch.baseClass, { data });
  const path = getClassPreview(branch.id, { data });
  const trial = data.CLASS_TRIALS.find((entry) => entry.advancedId === branch.id);
  const labels = [];
  const buttons = [];
  const panel = Object.assign(Object.create(ProjectStarfallUi.prototype), {
    engine, elements: {}, root: { contains: () => true }, openWindows: [],
    characterCreateDraft: { active: true, name: 'Nova', step: 'class', classId: branch.baseClass },
    refreshConfirmPromptUi() {}, requestCanvasDraw() {}, queueUiRefresh() {}, renderCommandPanel() {},
    drawRoundRect() {}, drawIconBadge() {}, addCanvasRegion() {},
    drawCanvasText(ctx, text, x, y) { labels.push(text); return y + 14; },
    drawCanvasButton(ctx, label, x, y, w, h, region, disabled) { buttons.push({ label, region, disabled }); }
  });
  const refresh = () => {
    panel.snapshot = engine.snapshot();
    labels.length = 0;
    buttons.length = 0;
    const context = panel.getCharacterPanelContext();
    panel.drawCharacterAdvancedCanvas({}, 0, 0, 486, context);
    return panel.renderCharacterAdvancedPanel(context);
  };
  const picker = panel.renderCharacterCreateModal();
  assert(picker.includes(base.style) && picker.includes(base.tip) && picker.includes(base.starter.name));
  assert(picker.includes(branch.name) && picker.includes('level ' + branch.levelRequirement));
  assert.equal(engine.state.skills[base.starter.id], 1);
  const locked = refresh();
  assert(locked.includes('Trial at level ' + trial.levelRequirement) && locked.includes(path.tip));
  assert(labels.some((line) => line.includes(path.starter.name) && line.includes(path.tip)));
  assert(path.mobility && path.inherited);
  const lesson = panel.classPathLesson(path);
  assert(lesson.includes(path.mobility) && lesson.includes(path.inherited));
  assert(labels.includes(lesson) && locked.includes(lesson));
  assert(!buttons.length && !panel.reviewAdvancedClass(branch.id));
  player.level = trial.levelRequirement;
  const available = refresh();
  assert(available.includes('data-starfall-advanced-trial="' + trial.id + '"'));
  assert(buttons.some(({ region }) => region.type === 'start-trial' && region.trialId === trial.id));
  if (branch.id === 'guardian') {
    clickPath(panel, branch.id, trial.id);
    assert.equal(engine.getProgressState().activeTrialId, trial.id);
    assert(!player.advancedClassId, 'trying a class cannot commit the character');
    refresh();
    assert(buttons.some(button => button.label === 'Trial options' && button.region.trialId === trial.id));
    panel.executeCanvasRegion(buttons.find(button => button.region.trialId !== trial.id).region);
    assert(panel.confirmPrompt && panel.cancelConfirmPrompt(), 'switching trials requires a decision');
    assert.equal(engine.getProgressState().activeTrialId, trial.id);
    engine.defeatEnemy(engine.enemies[0]);
    engine.returnFromClassTrialInstance({ silent: true });
    assert(refresh().includes('Resume'));
    panel.beginClassTrial(trial.id);
    assert.equal(engine.getTrialSummary(trial).objectives[0].value, 1);
    engine.returnFromClassTrialInstance({ silent: true });
  }
  const progress = engine.getProgressState();
  progress.activeTrialId = '';
  progress.completedTrials[branch.id] = true;
  assert(refresh().includes('Choose at level ' + branch.levelRequirement));
  assert(!panel.reviewAdvancedClass(branch.id));
  player.level = branch.levelRequirement;
  const ready = refresh();
  assert(ready.includes('permanent') && ready.includes('Review'));
  clickPath(panel, branch.id);
  assert(panel.confirmPrompt.title.includes(branch.name) && panel.confirmPrompt.message.includes('permanent'));
  assert(panel.confirmPrompt.message.includes(path.starter.name) && panel.confirmPrompt.message.includes(branch.resourceName));
  assert(panel.cancelConfirmPrompt() && !player.advancedClassId);
  labels.length = 0;
  buttons.length = 0;
  panel.drawQuestTrialsCanvas({}, 0, 0, 460, panel.snapshot.progress);
  const choose = buttons.find(({ region }) => region.type === 'advanced' && region.advancedId === branch.id);
  assert(choose && choose.label === 'Review');
  panel.executeCanvasRegion(choose.region);
  assert(!player.advancedClassId, 'the Trials tab must also wait for confirmation');
  assert(panel.confirmInGamePrompt());
  assert(!panel.confirmInGamePrompt(), 'a second confirmation cannot repeat advancement');
  assert.equal(player.advancedClassId, branch.id);
  assert.equal(engine.state.skills[base.starter.id], 1);
  assert.equal(engine.state.skills[path.starter.id], 1);
  assert(refresh().includes('Chosen'));
  const spec = data.SPECIALIZATIONS.find(entry => entry.advancedId === branch.id);
  const onlySpecialization = (label, disabled) => {
    assert.deepStrictEqual(buttons, [{
      label, disabled, region: { type: 'specialization', specializationId: spec.id }
    }], 'the chosen class cannot be replaced through any path button');
    const html = panel.renderCharacterClassPanel(panel.getCharacterPanelContext());
    assert(html.includes(label + ' ' + spec.name));
    assert.strictEqual(html.includes('data-starfall-expedition="specialize:' + spec.id + '"'), true);
  };
  onlySpecialization('Unlock', true);
  player.level = spec.levelRequirement - 1;
  assert(!engine.chooseSpecialization(spec.id));
  player.xp = engine.getLevelXp(player.level);
  const messages = [];
  engine.setToastHandler(message => messages.push(message));
  engine.checkLevelUp();
  const notice = messages.find(message => message.kind === 'specialization');
  assert(notice.message.includes(spec.name) && notice.message.includes('Character → Class'));
  refresh();
  onlySpecialization('Unlock', false);
  panel.executeCanvasRegion(buttons[0].region);
  refresh();
  onlySpecialization('Active', true);
  const restored = createProjectStarfallEngine(null, data);
  assert(restored.restore(engine.serialize()));
  assert.strictEqual(restored.getSpecializationSnapshot().selectedId, spec.id);
  assert.deepStrictEqual(restored.getSpecializationBonuses(), spec.statBonuses);
}

// A routine level needs a readable field message as well as a log entry.
for (const id of ['fighter', 'archer', 'mage']) {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass(id));
  const messages = [];
  engine.setToastHandler(message => messages.push(message));
  engine.state.player.xp = engine.getLevelXp(1);
  engine.checkLevelUp();
  const notice = messages.find(value => value.kind === 'level');
  assert(notice && notice.message === `Level 2. ${engine.snapshot().skillTraining.available} SP to spend`);
  assert(engine.state.log.includes(notice.message));
}

for (const branch of Object.values(data.ADVANCED_CLASSES)) testPath(branch);
// Both jobs buy the same damage floor. Check both orders including older
// characters that paid too much and modern manuals above the level budget.
const skills = require(path.join(ROOT, 'js/games/project-starfall/engine/skills.js'));
function masteryEngine(branch) {
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass(branch.baseClass);
  Object.assign(engine.state.player, { level: 105, advancedClassId: branch.id });
  Object.assign(engine.state.skills, skills.createDefaultRanks(branch.id, { data }));
  engine.runtimeStateShapeCache = null;
  engine.ensureRuntimeState();
  return engine;
}
const earned = engine => ['baseSkillPoints', 'advancedSkillPoints'].map(pool =>
  skills.getSkillPointPoolEarned(engine.state, pool, { data }));
const mastery = owner => data.SKILLS.find(skill => skill.owner === owner && skill.passiveStats?.damageFloor);
for (const branch of Object.values(data.ADVANCED_CLASSES)) {
  const base = mastery(branch.baseClass);
  const advanced = mastery(branch.id);
  for (const [first, last] of [[base, advanced], [advanced, base]]) {
    const engine = masteryEngine(branch);
    const { state } = engine;
    const pool = skills.getSkillPoolId(state, last);
    for (const prior of [0, 10, 19, 20]) {
      state.skills[first.id] = prior;
      state.skills[last.id] = Math.max(0, 19 - prior);
      state.player.baseSkillPoints = 75 - state.skills[base.id];
      state.player.advancedSkillPoints = skills.getSkillPointTargetForOwner(branch.id, { data }) - state.skills[advanced.id];
      engine.invalidateStatsCache();
      if (prior < 20) {
        assert.strictEqual(engine.getStats().damageFloor, 88);
        assert(engine.rankSkill(last.id));
      }
      assert.strictEqual(engine.getStats().damageFloor, 90);
      const before = state.player[pool];
      assert.strictEqual(engine.rankSkill(last.id), false);
      assert.strictEqual(state.player[pool], before);
    }
    state.skills[first.id] = 16;
    state.skills[last.id] = 9;
    state.player.baseSkillPoints = 89 - state.skills[base.id];
    state.player.advancedSkillPoints = skills.getSkillPointTargetForOwner(branch.id, { data }) - state.skills[advanced.id];
    engine.invalidateStatsCache();
    const before = earned(engine);
    const offer = engine.getMasteryReturn(last.id);
    assert.strictEqual(offer.refund, 5);
    assert(offer.alternatives.length);
    assert(!engine.returnMasteryRanks({ ...offer, refund: 10 }));
    assert(engine.returnMasteryRanks(offer));
    assert(!engine.returnMasteryRanks(offer));
    assert.strictEqual(state.skills[first.id], 16);
    assert.strictEqual(state.skills[last.id], 4);
    assert.strictEqual(engine.getStats().damageFloor, 90);
    let restored = engine;
    for (let n = 0; n < 2; n += 1) {
      const next = createProjectStarfallEngine(null, data);
      assert(next.restore(restored.serialize()));
      assert.deepStrictEqual(earned(next), before);
      assert(!next.getMasteryReturn(last.id));
      restored = next;
    }
    restored.state.consumables.skill_reset_scroll = 1;
    assert(restored.useConsumable('skill_reset_scroll'));
    assert.deepStrictEqual(earned(restored), before);
    assert.strictEqual(restored.getStats().damageFloor, 50);
    assert.strictEqual(restored.snapshot().skillTraining.byPool[pool].bank, 0);
  }
}
{
  const engine = masteryEngine(data.ADVANCED_CLASSES.guardian);
  const { state } = engine;
  state.skills.fighter_damage_mastery = 18;
  state.equipment.weapon.stats.damageFloor = 3;
  engine.invalidateStatsCache();
  assert.strictEqual(engine.getStats().damageFloor, 89);
  assert(engine.rankSkill('guardian_damage_mastery'));
  assert.strictEqual(engine.getStats().damageFloor, 90);
  assert(engine.rankSkill('guardian_damage_mastery'));
  delete state.equipment.weapon.stats.damageFloor;
  engine.invalidateStatsCache();
  assert.strictEqual(engine.getStats().damageFloor, 90);
  state.consumables.base_skill_manual = 5;
  state.player.baseSkillPoints = 68;
  assert(engine.useConsumable('base_skill_manual'));
  assert(!engine.useConsumable('base_skill_manual'));
  assert.strictEqual(state.consumables.base_skill_manual, 4);
  for (const skill of data.SKILLS.filter(skill => ['fighter', 'guardian'].includes(skill.owner))) {
    state.skills[skill.id] = skill.maxRank;
  }
  state.player.baseSkillPoints = state.player.advancedSkillPoints = 0;
  const offer = engine.getMasteryReturn('guardian_damage_mastery');
  assert.deepStrictEqual(offer.alternatives, []);
  assert.strictEqual(offer.bank, 20);
  assert(engine.returnMasteryRanks(offer));
  assert.strictEqual(engine.snapshot().skillTraining.available, 0);
  assert.strictEqual(state.player.advancedSkillPoints, 20);
}
// A legacy L45 Duelist can move 15 points into the Advanced bank. The
// identical damage floor leaves more useful Base ranks in the other tree.
{
  const engine = masteryEngine(data.ADVANCED_CLASSES.duelist);
  const { state } = engine;
  Object.assign(state.player, { level: 45, baseSkillPoints: 0, advancedSkillPoints: 19, skillPoints: 19 });
  Object.assign(state.skills, {
    fighter_heavy_strike: 15, fighter_dash_slash: 5, fighter_guard: 5, fighter_ground_slam: 16,
    fighter_power_break: 10, fighter_momentum_burst: 10, fighter_damage_mastery: 15,
    duelist_quick_cut: 20, duelist_damage_mastery: 20, duelist_flash_step: 5, duelist_rallying_flourish: 5
  });
  engine.invalidateStatsCache();
  const wisp = data.ENEMIES.find(enemy => enemy.id === 'snowglareWisp');
  const drops = () => engine.getMonsterGuideDropInfo(wisp);
  const hasBook = info => info.successfulDropEntries.some(row => row.consumableId === 'base_skill_manual');
  state.consumables.base_skill_manual = 1;
  const first = drops();
  assert(!hasBook(first));
  assert(!engine.useConsumable('base_skill_manual'));
  assert.deepStrictEqual(earned(engine), [75, 68]);
  const floor = engine.getStats().damageFloor;
  const offer = engine.getMasteryReturn('duelist_damage_mastery');
  assert.strictEqual(offer.refund, 15);
  assert(engine.returnMasteryRanks(offer));
  const next = drops();
  assert(hasBook(next));
  assert.strictEqual(next.globalRareExpectedDropsPerKill, first.globalRareExpectedDropsPerKill);
  assert.strictEqual(engine.getStats().damageFloor, floor);
  assert.deepStrictEqual(earned(engine), [75, 68]);
  assert(engine.useConsumable('base_skill_manual'));
  assert.deepStrictEqual(earned(engine), [76, 68]);
}

// Spending from one pool must consume the shared mastery room only once.
for (const branch of Object.values(data.ADVANCED_CLASSES)) {
  const engine = masteryEngine(branch);
  const { player, skills: ranks, progress } = engine.state;
  player.level = 30;
  const target = owner => skills.getSkillPointTargetForOwner(owner, { data });
  player.baseSkillPoints = target(branch.baseClass);
  player.advancedSkillPoints = target(branch.id);
  player.skillPoints = player.baseSkillPoints + player.advancedSkillPoints;
  const training = engine.snapshot().skillTraining;
  assert.strictEqual(training.overlap, 20);
  assert.strictEqual(training.available, player.skillPoints - 20);
  for (const skill of data.SKILLS.filter(item => item.owner === branch.baseClass)) ranks[skill.id] = skill.maxRank;
  player.baseSkillPoints = 0;
  player.advancedSkillPoints = 20;
  player.skillPoints = 20;
  const quest = data.QUESTS.find(item => item.id === 'bramble_crown_report');
  const book = 'advanced_skill_manual';
  progress.completedQuestIds.push(quest.id);
  assert.strictEqual(engine.getQuestRewards(quest).consumables[book], 1);
  assert(engine.claimQuestReward(quest.id));
  assert(engine.useConsumable(book));
  assert(!engine.claimQuestReward(quest.id));
  assert.strictEqual(quest.rewards.consumables.base_skill_manual, 1);
  // XP on this very hand-in could fill the last point. Keep the original
  // reward for storage if the substitute would already be unusable.
  player.advancedSkillPoints = target(branch.id) - 21;
  player.xp = engine.getLevelXp(player.level) - 1;
  assert.strictEqual(engine.getQuestRewards(quest).consumables.base_skill_manual, 1);
  player.advancedSkillPoints++;
  engine.state.consumables[book] = 6;
  assert(!engine.useConsumable(book));
  assert.strictEqual(engine.state.consumables[book], 6);
  for (const skill of data.SKILLS.filter(item => item.owner === branch.id)) {
    ranks[skill.id] = skill.passiveStats?.damageFloor ? 0 : skill.maxRank;
  }
  player.advancedSkillPoints = 0;
  player.skillPoints = 0;
  player.xp++;
  engine.checkLevelUp();
  assert.strictEqual(engine.snapshot().skillTraining.available, 0);
  assert(engine.state.log.some(line => line.includes('Level ' + player.level + '. ') && line.includes('at level 60')));
}
console.log('Project Starfall classes, nine trial paths, specialization, shared mastery and capped manuals passed.');
