(function initProjectStarfallUiSharedStorage(global) {
  'use strict';

  const SHARED_STORAGE_NORMALIZED_KEY = '__projectStarfallSharedStorageNormalized';

  function clonePlainFallback(value) {
    return value == null ? value : JSON.parse(JSON.stringify(value));
  }

  function normalizeIdFallback(value) {
    return String(value || '').trim();
  }

  function normalizeInventorySectionCountFallback(value) {
    return Math.max(1, Math.floor(Number(value || 1) || 1));
  }

  function getOptions(options) {
    const settings = options || {};
    return {
      characterSlotCount: Math.max(1, Math.floor(Number(settings.characterSlotCount || 8) || 8)),
      clonePlain: settings.clonePlain || clonePlainFallback,
      createCharacterRecord: settings.createCharacterRecord || ((slotId, payload) => payload || null),
      createEmptyCharacterSlot: settings.createEmptyCharacterSlot || ((index) => ({ slotId: `slot_${index + 1}`, index, character: null })),
      normalizeId: settings.normalizeId || normalizeIdFallback,
      normalizeInventorySectionCount: settings.normalizeInventorySectionCount || normalizeInventorySectionCountFallback
    };
  }

  function createSharedStorageSections(value, options) {
    const settings = getOptions(options);
    const source = value && typeof value === 'object' ? value : {};
    return {
      equipment: settings.normalizeInventorySectionCount(source.equipment),
      usable: settings.normalizeInventorySectionCount(source.usable),
      etc: settings.normalizeInventorySectionCount(source.etc)
    };
  }

  function createSharedStorageSlotOrder(value, options) {
    const settings = getOptions(options);
    const source = value && typeof value === 'object' ? value : {};
    return {
      equipment: Array.isArray(source.equipment) ? source.equipment.map(settings.normalizeId).filter(Boolean) : [],
      usable: Array.isArray(source.usable) ? source.usable.map(settings.normalizeId).filter(Boolean) : [],
      etc: Array.isArray(source.etc) ? source.etc.map(settings.normalizeId).filter(Boolean) : []
    };
  }

  function normalizeSharedStorageCounts(value, options) {
    const settings = getOptions(options);
    const source = value && typeof value === 'object' ? value : {};
    return Object.keys(source).reduce((counts, key) => {
      const id = settings.normalizeId(key);
      const count = Math.max(0, Math.floor(Number(source[key]) || 0));
      if (id && count > 0) counts[id] = count;
      return counts;
    }, {});
  }

  function createEmptySharedStorage(options) {
    return {
      version: 1,
      inventory: [],
      consumables: {},
      materials: {},
      inventorySections: createSharedStorageSections(null, options),
      inventorySlotOrder: createSharedStorageSlotOrder(null, options)
    };
  }

  function markSharedStorageNormalized(storage) {
    if (!storage || typeof storage !== 'object') return storage;
    try {
      Object.defineProperty(storage, SHARED_STORAGE_NORMALIZED_KEY, {
        value: true,
        configurable: true
      });
    } catch (err) {
      storage[SHARED_STORAGE_NORMALIZED_KEY] = true;
    }
    return storage;
  }

  function isSharedStorageNormalized(storage) {
    return !!(storage &&
      typeof storage === 'object' &&
      storage[SHARED_STORAGE_NORMALIZED_KEY] === true &&
      Array.isArray(storage.inventory) &&
      storage.consumables && typeof storage.consumables === 'object' &&
      storage.materials && typeof storage.materials === 'object' &&
      storage.inventorySections && typeof storage.inventorySections === 'object' &&
      storage.inventorySlotOrder && typeof storage.inventorySlotOrder === 'object');
  }

  function normalizeSharedStorage(source, options) {
    const settings = getOptions(options);
    const storage = createEmptySharedStorage(settings);
    const data = source && typeof source === 'object' ? source : {};
    storage.version = Math.max(1, Math.floor(Number(data.version || 1) || 1));
    storage.inventory = Array.isArray(data.inventory)
      ? data.inventory.filter((item) => item && typeof item === 'object' && settings.normalizeId(item.uid)).map((item) => settings.clonePlain(item))
      : [];
    storage.consumables = normalizeSharedStorageCounts(data.consumables, settings);
    storage.materials = normalizeSharedStorageCounts(data.materials, settings);
    storage.inventorySections = createSharedStorageSections(data.inventorySections, settings);
    storage.inventorySlotOrder = createSharedStorageSlotOrder(data.inventorySlotOrder, settings);
    return markSharedStorageNormalized(storage);
  }

  function createEmptyCharacterRoster(options) {
    const settings = getOptions(options);
    return {
      version: 2,
      activeSlotId: '',
      sharedStorage: createEmptySharedStorage(settings),
      slots: Array.from({ length: settings.characterSlotCount }, (_, index) => settings.createEmptyCharacterSlot(index))
    };
  }

  // Check the persisted shape before normalization. Normalizers fill defaults
  // for gameplay, so running them first can hide a missing hero or chest.
  function validateCharacterRoster(source, options) {
    const settings = getOptions(options);
    const data = options?.data;
    const record = value => !!value && typeof value === 'object' && !Array.isArray(value);
    const counts = value => record(value) && Object.entries(value).every(([key, count]) =>
      !!key && key === key.trim() && Number.isSafeInteger(count) && count >= 0);
    const gear = item => record(item) && typeof item.uid === 'string' && !!item.uid.trim();
    const inventory = value => Array.isArray(value) && value.every(gear);
    if (!record(source) || source.version !== (options?.version ?? 2) || !Array.isArray(source.slots) ||
        source.slots.length > settings.characterSlotCount) return false;
    const chest = source.sharedStorage;
    if (!record(chest) || chest.version !== 1 || !inventory(chest.inventory) ||
        !counts(chest.materials) || !counts(chest.consumables)) return false;
    const available = new Set(Array.from({ length: settings.characterSlotCount },
      (_, index) => settings.createEmptyCharacterSlot(index).slotId));
    for (const slot of source.slots) {
      if (slot === null) continue;
      if (!record(slot) || !available.delete(slot.slotId)) return false;
      const hero = slot.character;
      if (hero === null) continue;
      if (!record(hero) || (hero.slotId !== undefined && hero.slotId !== slot.slotId)) return false;
      const payload = hero.payload || hero;
      const state = payload.state;
      const player = state?.player;
      if (payload.version !== 1 || !record(state) || state.version !== 1 || !record(player) ||
          !Number.isSafeInteger(player.level) || player.level < 1 || !player.classId ||
          !inventory(state.inventory) || !record(state.equipment) ||
          !Object.values(state.equipment).every(item => item === null || gear(item)) ||
          !counts(state.materials) || !counts(state.consumables) || !record(state.progress)) return false;
      if (!global.ProjectStarfallEngine?.acceptsSavePayload?.(payload)) return false;
      if (data && (!Object.prototype.hasOwnProperty.call(data.BASE_CLASSES, player.classId) ||
          (player.advancedClassId && data.ADVANCED_CLASSES[player.advancedClassId]?.baseClass !== player.classId) ||
          !data.MAPS.some(map => map.id === state.mapId))) return false;
    }
    return true;
  }

  function normalizeCharacterRoster(source, options) {
    const settings = getOptions(options);
    const roster = createEmptyCharacterRoster(settings);
    if (!source || typeof source !== 'object') return roster;
    roster.activeSlotId = String(source.activeSlotId || '');
    roster.sharedStorage = normalizeSharedStorage(source.sharedStorage, settings);
    const sourceSlots = Array.isArray(source.slots) ? source.slots : [];
    roster.slots = roster.slots.map((emptySlot, index) => {
      const sourceSlot = sourceSlots.find((slot) => slot && slot.slotId === emptySlot.slotId) || null;
      if (!sourceSlot || !sourceSlot.character) return emptySlot;
      return {
        slotId: emptySlot.slotId,
        index,
        character: settings.createCharacterRecord(emptySlot.slotId, sourceSlot.character.payload || sourceSlot.character)
      };
    });
    if (!roster.slots.some((slot) => slot.slotId === roster.activeSlotId && slot.character)) roster.activeSlotId = '';
    return roster;
  }

  function getCanvasPanelCacheStorageKey(tabId, options) {
    const settings = options || {};
    const normalizeInventoryTab = settings.normalizeInventoryTab || function normalizeInventoryTabFallback(value) {
      return String(value || '').trim() || 'equipment';
    };
    const getRevisionKey = typeof settings.getCanvasPanelSnapshotRevision === 'function'
      ? settings.getCanvasPanelSnapshotRevision
      : () => '';
    const getUsedSlots = typeof settings.getSharedStorageUsedSlots === 'function'
      ? settings.getSharedStorageUsedSlots
      : () => 0;
    const tab = normalizeInventoryTab(tabId || settings.storageTab);
    const storage = settings.storage && typeof settings.storage === 'object' ? settings.storage : {};
    return [
      getRevisionKey('storage'),
      tab,
      getUsedSlots(tab),
      storage.inventorySections && storage.inventorySections[tab] || 0,
      storage.inventorySlotOrder && storage.inventorySlotOrder[tab] && storage.inventorySlotOrder[tab].length || 0,
      Math.round(Number(settings.storageCanvasScrollByTab && settings.storageCanvasScrollByTab[tab] || 0))
    ].join('|');
  }

  function describeRoster(raw, slotId) {
    if (raw === null) return 'No saved characters';
    try {
      const slots = JSON.parse(raw).slots;
      const heroes = slots.filter(slot => slot?.character);
      const slot = heroes.find(entry => entry.slotId === slotId) || heroes[0];
      if (!slot) return 'No saved characters';
      const hero = slot.character;
      const savedAt = Number(hero.payload?.savedAt || hero.updatedAt);
      const time = savedAt > 0 ? new Date(savedAt).toLocaleString() : 'Time unknown';
      return `${heroes.length} saved · Slot ${String(slot.slotId).replace('slot_', '')} · ${hero.name} · Lv ${hero.level} · ${time}`;
    } catch (_) {
      return 'Unreadable character data';
    }
  }

  function openReviewDialog(stage, options) {
    const doc = stage.ownerDocument;
    const anchor = doc.activeElement;
    const dialog = doc.createElement('dialog');
    dialog.className = 'project-starfall-roster-dialog';
    if (options.variant) dialog.dataset.review = options.variant;
    dialog.setAttribute('aria-label', options.title);
    const add = (tag, text, parent = dialog) => {
      const node = doc.createElement(tag);
      node.textContent = text;
      parent.append(node);
      return node;
    };
    add('h2', options.title);
    add('p', options.message);
    for (const { label, raw, inspect } of options.copies || []) {
      add('p', `${label} · ${describeRoster(raw, options.slotId)}`);
      if (inspect && typeof raw === 'string') {
        const details = add('details', '');
        add('summary', `Inspect ${label} data`, details);
        const field = add('textarea', '', details);
        field.setAttribute('aria-label', `${label} data`);
        field.readOnly = true;
        field.value = raw;
      }
    }
    if (options.rows?.length) {
      const list = add('div', '');
      list.className = 'project-starfall-review-rows';
      list.tabIndex = 0;
      list.setAttribute('role', 'region');
      list.setAttribute('aria-label', options.listLabel || options.title);
      for (const row of options.rows) {
        if (row.onQuantity) {
          const label = add('label', '', list);
          add('span', row.label, label);
          const input = add('input', '', label);
          input.type = 'text';
          input.inputMode = 'numeric';
          input.autocomplete = 'off';
          input.placeholder = '0';
          input.value = row.quantity || '';
          input.addEventListener('input', () => {
            row.onQuantity(/^\d*$/.test(input.value) ? Number(input.value) : NaN);
            updateConfirmation();
          });
          continue;
        }
        if (row.onChange) {
          const label = add('label', '', list);
          const check = add('input', '', label);
          check.type = 'checkbox';
          check.checked = row.checked;
          check.addEventListener('change', () => {
            row.onChange(check.checked);
            updateConfirmation();
          });
          add('span', row.label, label);
          continue;
        }
        const item = add(row.select ? 'button' : 'p', row.label, list);
        if (row.select) {
          item.type = 'button';
          item.disabled = !!row.disabled;
          if (row.selected !== undefined) item.setAttribute('aria-pressed', String(row.selected));
          item.addEventListener('click', () => finish(row));
        }
      }
    }
    const total = options.total ? add('p', '') : null;
    if (total) total.setAttribute('aria-live', 'polite');
    const footer = add('footer', '');
    const keep = add('button', options.cancelLabel, footer);
    const accept = add('button', options.confirmLabel, footer);
    if (options.dismissOnly) accept.remove();
    const other = options.otherLabel && add('button', options.otherLabel, footer);
    keep.type = accept.type = 'button';
    let armed = !options.armDelay;
    const updateConfirmation = () => {
      if (total) total.textContent = options.total();
      if (!armed || !options.confirmation) {
        accept.disabled = !armed;
        return;
      }
      const { label, disabled } = options.confirmation();
      accept.textContent = label;
      accept.disabled = disabled;
      accept.setAttribute('aria-live', 'polite');
    };
    updateConfirmation();
    const timer = armed ? null : doc.defaultView.setTimeout(() => {
      armed = true;
      updateConfirmation();
    }, options.armDelay);
    const cancel = () => finish(false);
    const finish = (confirmed) => {
      if (!dialog.open) return;
      if (timer != null) doc.defaultView.clearTimeout(timer);
      if (options.cancelOnBlur) {
        doc.defaultView.removeEventListener('blur', cancel);
        doc.defaultView.removeEventListener('resize', cancel);
        doc.removeEventListener('visibilitychange', cancel);
      }
      dialog.close();
      dialog.remove();
      anchor?.focus?.({ preventScroll: true });
      options.onClose(confirmed);
    };
    if (options.cancelOnBlur) {
      doc.defaultView.addEventListener('blur', cancel);
      doc.defaultView.addEventListener('resize', cancel);
      doc.addEventListener('visibilitychange', cancel);
    }
    keep.addEventListener('click', cancel);
    accept.addEventListener('click', () => { if (armed && !accept.disabled) finish(true); });
    // Keep keyboard and assistive clicks. A second finger, context press
    // or cancelled pointer invalidates the entire current gesture.
    let interrupted = false;
    dialog.addEventListener('pointerdown', event => {
      interrupted = event.button !== 0 || !event.isPrimary;
    });
    dialog.addEventListener('pointercancel', () => { interrupted = true; });
    dialog.addEventListener('contextmenu', () => { interrupted = true; });
    dialog.addEventListener('click', event => {
      if (event.button > 0 || (interrupted && event.detail)) {
        event.preventDefault();
        event.stopImmediatePropagation();
      }
    }, true);
    if (other) {
      other.type = 'button';
      other.addEventListener('click', () => finish('other'));
    }
    dialog.addEventListener('cancel', event => {
      event.preventDefault();
      finish(false);
    });
    dialog.addEventListener('keydown', event => {
      event.stopPropagation();
      if (event.code === 'Escape') {
        event.preventDefault();
        finish(false);
      } else if (event.code === 'Tab') {
        const controls = [...dialog.querySelectorAll('button:enabled,input:enabled,summary,details[open] textarea,[tabindex="0"]')];
        const next = controls.indexOf(doc.activeElement) + (event.shiftKey ? -1 : 1);
        event.preventDefault();
        controls[(next + controls.length) % controls.length].focus();
      } else if (event.code === 'KeyY' || event.code === 'KeyN' ||
          (event.repeat && ['Enter', 'NumpadEnter', 'Space'].includes(event.code))) {
        event.preventDefault();
      }
    });
    stage.append(dialog);
    dialog.showModal();
    keep.focus();
    return dialog;
  }

  function createSharedStorageUiHelpers(options) {
    const settings = options || {};
    const normalizedOptions = getOptions(settings);
    return Object.freeze({
      createSharedStorageSections: (value) => createSharedStorageSections(value, normalizedOptions),
      createSharedStorageSlotOrder: (value) => createSharedStorageSlotOrder(value, normalizedOptions),
      normalizeSharedStorageCounts: (value) => normalizeSharedStorageCounts(value, normalizedOptions),
      createEmptySharedStorage: () => createEmptySharedStorage(normalizedOptions),
      markSharedStorageNormalized,
      isSharedStorageNormalized,
      normalizeSharedStorage: (source) => normalizeSharedStorage(source, normalizedOptions),
      createEmptyCharacterRoster: () => createEmptyCharacterRoster(normalizedOptions),
      normalizeCharacterRoster: (source) => normalizeCharacterRoster(source, normalizedOptions),
      getCanvasPanelCacheStorageKey: (tabId, overrides) => getCanvasPanelCacheStorageKey(tabId, Object.assign({}, settings, overrides || {}))
    });
  }

  const api = {
    SHARED_STORAGE_NORMALIZED_KEY,
    createSharedStorageSections,
    createSharedStorageSlotOrder,
    normalizeSharedStorageCounts,
    createEmptySharedStorage,
    markSharedStorageNormalized,
    isSharedStorageNormalized,
    normalizeSharedStorage,
    createEmptyCharacterRoster,
    normalizeCharacterRoster,
    validateCharacterRoster,
    openReviewDialog,
    getCanvasPanelCacheStorageKey,
    createSharedStorageUiHelpers
  };

  const modules = global.ProjectStarfallUiModules || {};
  modules.sharedStorage = Object.assign({}, modules.sharedStorage || {}, api);
  global.ProjectStarfallUiModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
