(() => {
  'use strict';

  const TOGGLE_SELECTOR = '#privacy-preferences-form .pref-toggle[data-pref]';

  const preferenceView = {
    label: (pressed, locked) => locked ? 'Always on' : (pressed ? 'On' : 'Off')
  };

  const updateToggleUI = (button, value) => {
    if (!button) return;
    const locked = button.dataset.locked === 'true';
    const pressed = locked ? true : Boolean(value);
    button.setAttribute('aria-pressed', pressed ? 'true' : 'false');
    const stateEl = button.querySelector('.pref-state');
    if (stateEl) stateEl.textContent = preferenceView.label(pressed, locked);
  };

  const getCurrentPrefs = () => {
    const prefs = { analytics: false, functional: false, advertising: false };
    document.querySelectorAll(TOGGLE_SELECTOR).forEach((button) => {
      const pref = button.dataset.pref;
      if (!pref || pref === 'necessary') return;
      prefs[pref] = button.getAttribute('aria-pressed') === 'true';
    });
    return prefs;
  };

  const syncForm = () => {
    const form = document.getElementById('privacy-preferences-form');
    if (!form) return;
    if (!window.consentAPI || typeof window.consentAPI.get !== 'function') {
      setTimeout(syncForm, 120);
      return;
    }
    const prefs = window.consentAPI.get() || {};
    const restrictions = preferenceView.syncRestrictions?.(form);
    document.querySelectorAll(TOGGLE_SELECTOR).forEach((button) => {
      const pref = button.dataset.pref;
      const value = pref === 'necessary' || (!restrictions?.[pref] && Boolean(prefs[pref]));
      updateToggleUI(button, value);
    });
  };

  const bindToggleEvents = () => {
    document.querySelectorAll(TOGGLE_SELECTOR).forEach((button) => {
      if (button.dataset.prefBound === 'true') return;
      button.dataset.prefBound = 'true';
      button.addEventListener('click', () => {
        if (button.disabled || button.dataset.locked === 'true') return;
        const current = button.getAttribute('aria-pressed') === 'true';
        updateToggleUI(button, !current);
      });
    });
  };

  const bindSaveButton = () => {
    const saveBtn = document.getElementById('save-privacy-preferences');
    if (!saveBtn || saveBtn.dataset.prefSaveBound === 'true') return;
    saveBtn.dataset.prefSaveBound = 'true';
    saveBtn.addEventListener('click', () => {
      if (!window.consentAPI || typeof window.consentAPI.set !== 'function') return;
      const newPrefs = getCurrentPrefs();
      const saved = window.consentAPI.set(newPrefs);
      const statusEl = document.getElementById('privacy-preferences-status');
      if (statusEl) statusEl.textContent = saved
        ? 'Your preferences have been saved.'
        : 'Your preferences could not be saved. Optional services are off in this tab.';
    });
  };

  const initializePreferences = () => {
    if (!document.getElementById('privacy-preferences-form')) return;
    bindToggleEvents();
    preferenceView.bindInfoButtons?.();
    bindSaveButton();
    syncForm();
  };

  window.addEventListener('consent-changed', () => {
    const statusEl = document.getElementById('privacy-preferences-status');
    if (statusEl) statusEl.textContent = '';
    syncForm();
  });
  document.addEventListener('DOMContentLoaded', initializePreferences);
  document.addEventListener('site:route-mounted', initializePreferences);
  if (document.readyState !== 'loading') initializePreferences();
})();
