(function initProjectStarfallUiCharacterRoster(global) {
  'use strict';

  const Data = global.ProjectStarfallData || {};
  const CHARACTER_ROSTER_KEY = 'projectStarfallCharacterRoster.v2';
  const CHARACTER_SLOT_COUNT = 8;
  const CHARACTER_SELECT_PAGE_SIZE = 4;
  const DOM_CHARACTER_CREATE_CONFIRM_ATTRIBUTES = Object.freeze([
    'data-starfall-character-create-confirm'
  ]);
  const DOM_CHARACTER_CREATE_CONFIRM_SELECTOR = DOM_CHARACTER_CREATE_CONFIRM_ATTRIBUTES
    .map((attribute) => `[${attribute}]`)
    .join(', ');

  const CLASS_PLAYSTYLES = Object.freeze({
    fighter: ['Close combat', 'Stay close and hit the same foe again within four seconds for more damage and stagger.'],
    mage: ['Grounded spells', 'Cast from the ground. Learn Blink to escape when enemies close in.'],
    archer: ['Mobile archery', 'Jump over an attack and shoot in midair to keep your distance.'],
    guardian: ['Defense', 'Stagger enemies and store power for a counter.'],
    berserker: ['Risk and reward', 'Deal more damage as your health falls.'],
    duelist: ['Combos', 'Keep hitting one enemy to build Tempo.'],
    fireMage: ['Burn damage', 'Explode on impact and spread burns through a group.'],
    runeMage: ['Setup', 'Link enemies with marks for a later detonation.'],
    stormMage: ['Crowd clearing', 'Chain lightning between nearby enemies.'],
    sniper: ['Precision', 'Keep your distance and strike weak points.'],
    trapper: ['Area control', 'Slow enemies as they cross your traps.'],
    beastArcher: ['Companion', 'Mark prey for your companion and recover health.']
  });

  const INHERITED_TIPS = Object.freeze({
    guardian: 'Guard turns absorbed hits into Stored Impact.',
    berserker: 'Use Power Break before Blood Cleave to cut defense.',
    duelist: 'Momentum Burst spends Tempo for range and damage.',
    fireMage: 'Spell Mark strengthens your next Fireball hit.',
    runeMage: 'Rune Mark draws Energy Release to that target.',
    stormMage: 'At 40 Charge, Energy Release can arc beyond its blast.',
    sniper: 'Marked Shot adds damage to Aimed Shot.',
    trapper: 'Fire Piercing Arrow through a line of snared foes.',
    beastArcher: 'Focused Volley favors your companion’s marked prey.'
  });

  function getClassPreview(classId, options) {
    const data = options && options.data || Data;
    const definition = data.BASE_CLASSES?.[classId] || data.ADVANCED_CLASSES?.[classId];
    if (!definition) return null;
    const [style, tip] = CLASS_PLAYSTYLES[classId] || [definition.roleProfile?.primary, definition.description];
    const starter = (data.SKILLS || []).find((skill) => skill.owner === classId &&
      (skill.defaultRank != null ? skill.defaultRank > 0 : !skill.prerequisites?.length));
    const mobility = (data.SKILLS || []).find(skill => skill.owner === classId && skill.movementEffect);
    return { style, tip, starter, mobility: mobility?.name, inherited: INHERITED_TIPS[classId] };
  }

  function getCharacterLooks(options) {
    const data = options && options.data || Data;
    return Array.isArray(data.CHARACTER_LOOKS) && data.CHARACTER_LOOKS.length
      ? data.CHARACTER_LOOKS
      : [{ id: 'sunlit', name: 'Sunlit', shirt: '#526f86', shirtLight: '#8caabd', pants: '#33495b', hair: '#3b2725', skin: '#d99a6c' }];
  }

  function getDefaultCharacterLookId(options) {
    const first = getCharacterLooks(options)[0];
    return first && first.id || 'sunlit';
  }

  function getCharacterLook(lookId, options) {
    const id = String(lookId || '').trim();
    const looks = getCharacterLooks(options);
    return looks.find((look) => look && look.id === id) || looks[0];
  }

  function normalizeCharacterName(name) {
    return String(name || '').trim().replace(/\s+/g, ' ').slice(0, 18);
  }

  function getCharacterSlotId(index) {
    return `slot_${Math.max(1, Math.floor(Number(index || 0) || 0) + 1)}`;
  }

  function createEmptyCharacterSlot(index) {
    return { slotId: getCharacterSlotId(index), index, character: null };
  }

  function getClassLabel(classId, options) {
    const data = options && options.data || Data;
    const advancedClasses = data.ADVANCED_CLASSES || {};
    const baseClasses = data.BASE_CLASSES || {};
    const classData = advancedClasses[classId] || baseClasses[classId];
    return classData ? classData.name : 'Unchosen';
  }

  function getMapLabel(mapId, options) {
    const data = options && options.data || Data;
    const map = (data.MAPS || []).find((candidate) => candidate && candidate.id === mapId);
    return map ? map.name : 'Unknown Map';
  }

  function formatCharacterSavedAt(value, options) {
    const settings = options || {};
    const formatMetricEta = settings.formatMetricEta || ((seconds) => `${Math.ceil(Number(seconds) || 0)}s`);
    const nowMs = typeof settings.nowMs === 'function' ? settings.nowMs() : Date.now();
    const savedAt = Number(value || 0);
    if (!savedAt || !Number.isFinite(savedAt)) return 'Unknown';
    const elapsed = Math.max(0, (nowMs - savedAt) / 1000);
    if (elapsed < 60) return 'Just now';
    if (elapsed < 60 * 60 * 24 * 30) return `${formatMetricEta(elapsed)} ago`;
    const date = new Date(savedAt);
    if (!Number.isFinite(date.getTime())) return 'Unknown';
    return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  }

  function getCharacterCreateConfirmButton(panel, selector) {
    const source = panel || null;
    const querySelector = selector || DOM_CHARACTER_CREATE_CONFIRM_SELECTOR;
    return source && typeof source.querySelector === 'function'
      ? source.querySelector(querySelector)
      : null;
  }

  function getCharacterRosterStorageKey(options) {
    const data = options && options.data || Data;
    return data.CHARACTER_ROSTER_KEY || CHARACTER_ROSTER_KEY;
  }

  function getCharacterSlotCount(options) {
    const data = options && options.data || Data;
    return Math.max(1, Math.floor(Number(data.CHARACTER_SLOT_COUNT || CHARACTER_SLOT_COUNT) || CHARACTER_SLOT_COUNT));
  }

  function getCharacterSelectPageSize(value) {
    return Math.max(1, Math.floor(Number(value || CHARACTER_SELECT_PAGE_SIZE) || CHARACTER_SELECT_PAGE_SIZE));
  }

  function getCharacterSelectDomAction(target) {
    const source = target || null;
    const getAttribute = source && typeof source.getAttribute === 'function'
      ? (name) => source.getAttribute(name)
      : () => null;
    const hasAttribute = source && typeof source.hasAttribute === 'function'
      ? (name) => source.hasAttribute(name)
      : () => false;
    const pageAction = getAttribute('data-starfall-character-page');
    if (pageAction) return { handled: true, type: 'page', direction: pageAction };
    const slotId = getAttribute('data-starfall-character-slot');
    if (slotId) return { handled: true, type: 'selectSlot', slotId };
    if (hasAttribute('data-starfall-character-start')) return { handled: true, type: 'start' };
    const createSlotId = getAttribute('data-starfall-character-create-open');
    if (createSlotId) return { handled: true, type: 'openCreate', slotId: createSlotId };
    if (hasAttribute('data-starfall-character-create-confirm')) return { handled: true, type: 'confirmCreate' };
    if (hasAttribute('data-starfall-character-create-cancel')) return { handled: true, type: 'cancelCreate' };
    if (hasAttribute('data-starfall-character-delete-cancel')) return { handled: true, type: 'cancelDelete' };
    if (hasAttribute('data-starfall-character-delete')) return { handled: true, type: 'delete' };
    const classId = getAttribute('data-starfall-character-class');
    if (classId) return { handled: true, type: 'chooseClass', classId };
    const lookId = getAttribute('data-starfall-character-look');
    if (lookId) return { handled: true, type: 'chooseLook', lookId };
    return { handled: false, type: '' };
  }

  function getBaseClassSelectDomAction(target) {
    const source = target || null;
    const getAttribute = source && typeof source.getAttribute === 'function'
      ? (name) => source.getAttribute(name)
      : () => null;
    const classId = getAttribute('data-starfall-class');
    if (classId) return { handled: true, type: 'chooseBaseClass', classId };
    return { handled: false, type: '' };
  }

  function getCharacterNameInputDomAction(target) {
    const source = target || null;
    const hasAttribute = source && typeof source.hasAttribute === 'function'
      ? (name) => source.hasAttribute(name)
      : () => false;
    if (!hasAttribute('data-starfall-character-name')) return { handled: false, type: '' };
    return {
      handled: true,
      type: 'setCharacterNameDraft',
      value: source && source.value
    };
  }

  function getCharacterRosterRegionAction(region) {
    const source = region || {};
    if (source.type === 'roster-trait') return { handled: true, type: 'toggleRosterTrait', traitId: source.traitId };
    return { handled: false, type: '' };
  }

  function createCharacterRosterUiHelpers(options) {
    const settings = options || {};
    return Object.freeze({
      getClassPreview: (classId) => getClassPreview(classId, settings),
      getCharacterLooks: () => getCharacterLooks(settings),
      getDefaultCharacterLookId: () => getDefaultCharacterLookId(settings),
      getCharacterLook: (lookId) => getCharacterLook(lookId, settings),
      normalizeCharacterName,
      getCharacterSlotId,
      createEmptyCharacterSlot,
      getClassLabel: (classId) => getClassLabel(classId, settings),
      getMapLabel: (mapId) => getMapLabel(mapId, settings),
      formatCharacterSavedAt: (value) => formatCharacterSavedAt(value, settings),
      getCharacterCreateConfirmButton,
      getCharacterRosterStorageKey: () => getCharacterRosterStorageKey(settings),
      getCharacterSlotCount: () => getCharacterSlotCount(settings),
      getCharacterSelectPageSize,
      getCharacterSelectDomAction,
      getBaseClassSelectDomAction,
      getCharacterNameInputDomAction,
      getCharacterRosterRegionAction
    });
  }

  function createCharacterRosterDomSelectorUiHelpers() {
    return Object.freeze({
      DOM_CHARACTER_CREATE_CONFIRM_ATTRIBUTES,
      DOM_CHARACTER_CREATE_CONFIRM_SELECTOR
    });
  }

  const api = {
    CHARACTER_ROSTER_KEY,
    CHARACTER_SLOT_COUNT,
    CHARACTER_SELECT_PAGE_SIZE,
    DOM_CHARACTER_CREATE_CONFIRM_ATTRIBUTES,
    DOM_CHARACTER_CREATE_CONFIRM_SELECTOR,
    getClassPreview,
    getCharacterLooks,
    getDefaultCharacterLookId,
    getCharacterLook,
    normalizeCharacterName,
    getCharacterSlotId,
    createEmptyCharacterSlot,
    getClassLabel,
    getMapLabel,
    formatCharacterSavedAt,
    getCharacterCreateConfirmButton,
    getCharacterRosterStorageKey,
    getCharacterSlotCount,
    getCharacterSelectPageSize,
    getCharacterSelectDomAction,
    getBaseClassSelectDomAction,
    getCharacterNameInputDomAction,
    getCharacterRosterRegionAction,
    createCharacterRosterUiHelpers,
    createCharacterRosterDomSelectorUiHelpers
  };

  const modules = global.ProjectStarfallUiModules || {};
  modules.characterRoster = Object.assign({}, modules.characterRoster || {}, api);
  global.ProjectStarfallUiModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
