/*
 * consent_manager.js
 *
 * A lightweight, privacy‑focused consent management implementation for
 * static websites. It displays an accessible banner and preferences
 * modal, persists the user’s choices, integrates with Google Consent
 * Mode v2 and optional IAB TCF v2.2 generation, and honors
 * Global Privacy Control (GPC) signals for California residents.
 *
 * Google Tag Manager is loaded only after analytics consent is granted.
 * TCF generation is disabled by default and requires both @iabtcf/core
 * and explicit registered CMP metadata in PrivacyConfig.
 */

(function () {
  'use strict';

  window.dataLayer = window.dataLayer || [];
  window.gtag = window.gtag || function(){ (window.dataLayer = window.dataLayer || []).push(arguments); };
  try {
    window.gtag('consent', 'default', {
      ad_storage: 'denied',
      analytics_storage: 'denied',
      ad_user_data: 'denied',
      ad_personalization: 'denied',
      wait_for_update: 500
    });
  } catch (err) {}

  const STYLE_ID = 'pcz-consent-styles';
  const CRITICAL_STYLE_ID = 'pcz-consent-critical-styles';
/* @site-config:consent-theme */

  function loadStyles() {
    if (!document.getElementById(CRITICAL_STYLE_ID)) {
      const critical = document.createElement('style');
      critical.id = CRITICAL_STYLE_ID;
      critical.textContent = criticalStyles;
      document.head.appendChild(critical);
    }
    if (document.getElementById(STYLE_ID) || document.querySelector('link[href$="privacy.css"]')) return;
    const link = document.createElement('link');
    link.id = STYLE_ID;
    link.rel = 'stylesheet';
    link.href = 'css/privacy.css' + (CSS_VERSION ? ('?v=' + CSS_VERSION) : '');
    document.head.appendChild(link);
  }

  /**
   * Configuration for the CMP. You can extend this object with
   * additional languages or categories as needed. Titles and
   * descriptions should be plain language with no dark patterns.
   */
  const CONFIG = {
    version: 1,
    languages,
    vendors: {
      gtm: { enabled: false }
    }
  };

  const GLOBAL_CONF = window.PrivacyConfig || {};
  if (GLOBAL_CONF.vendors) {
    Object.keys(GLOBAL_CONF.vendors).forEach(function (v) {
      CONFIG.vendors[v] = Object.assign(CONFIG.vendors[v] || {}, GLOBAL_CONF.vendors[v]);
    });
  }
  const STORAGE_KEY = GLOBAL_CONF.storageKey || 'consent';
  let useEssentialFallback = false;
  let appliedState = null;
  let dismissActiveBanner = null;

  /**
   * Retrieve the user’s locale. We fall back to English if no
   * supported language is detected.
   */
  function getLocale() {
    const langs = navigator.languages || [navigator.language || 'en'];
    const code = (langs[0] || 'en').split('-')[0].toLowerCase();
    return CONFIG.languages[code] ? code : 'en';
  }

  /**
   * Check if the browser has Global Privacy Control (GPC) enabled.
   */
  function hasGPC() {
    try {
      return navigator.globalPrivacyControl === true;
    } catch (err) {
      return false;
    }
  }

  function hasDNT() {
    try {
      const value = navigator.doNotTrack || window.doNotTrack || navigator.msDoNotTrack;
      return value === '1' || value === 1 || String(value || '').toLowerCase() === 'yes';
    } catch (err) {
      return false;
    }
  }

  function isEmbeddedSameOrigin() {
    try {
      if (window.self === window.top) return false;
      return window.top.location.origin === window.location.origin;
    } catch (err) {
      return false;
    }
  }

  /**
   * Simple region detection. For proper enforcement you should integrate
   * a server‑side IP geolocation service that returns the visitor’s region.
   * This stub always returns 'US'.
   */
  function normalizeRegion(value) {
    if (!value) return '';
    return String(value).trim().toUpperCase();
  }

  function getRegion() {
    const configured = normalizeRegion(GLOBAL_CONF.region || (typeof window !== 'undefined' ? window.PrivacyRegion : ''));
    if (configured) return configured;
    try {
      const nav = navigator || {};
      const lang = (nav.languages && nav.languages[0]) || nav.language || '';
      const lower = String(lang).toLowerCase();
      if (!lower) return 'US';
      if (lower.startsWith('en-gb')) return 'UK';
      const euPrefixes = ['de', 'fr', 'es', 'it', 'pt', 'pl', 'cs', 'da', 'nl', 'sv', 'fi', 'no', 'sk', 'sl', 'ro', 'hu', 'bg', 'hr', 'lt', 'lv', 'et', 'el', 'ga', 'mt'];
      if (euPrefixes.some(code => lower.startsWith(code))) return 'EU';
    } catch {}
    return 'US';
  }

  function getUSState() {
    const configured = normalizeRegion(GLOBAL_CONF.usState || (typeof window !== 'undefined' ? window.PrivacyUSState : ''));
    if (configured.startsWith('US-')) return configured.replace('US-', '');
    if (configured.length === 2) return configured;
    return '';
  }

  function regionRequiresOptIn(region, stateCode) {
    const regionsCfg = GLOBAL_CONF.regions || {};
    const ccpaStates = new Set((regionsCfg.usStatesWithCCPA || []).map(function (code) {
      return String(code || '').trim().toUpperCase();
    }));
    const upperRegion = normalizeRegion(region);
    if (upperRegion === 'EU' || upperRegion === 'EEA') return regionsCfg.eea !== false;
    if (upperRegion === 'UK' || upperRegion === 'UNITED KINGDOM') return regionsCfg.uk !== false;
    if (upperRegion.startsWith('US-')) {
      const state = upperRegion.slice(3);
      if (ccpaStates.has(state)) return true;
      return false;
    }
    if (upperRegion === 'US') {
      return !!(stateCode && ccpaStates.has(stateCode));
    }
    return false;
  }

  function enforcePrivacySignals(state) {
    const result = Object.assign(
      { necessary: true, analytics: false, functional: false, advertising: false },
      state || {},
      { necessary: true }
    );
    if (GLOBAL_CONF.respectDNT !== false && hasDNT()) {
      result.analytics = false;
      result.advertising = false;
    }
    if (GLOBAL_CONF.respectGPC !== false && hasGPC()) result.advertising = false;
    return result;
  }

  function getDefaultState() {
    const strictState = { necessary: true, analytics: false, functional: false, advertising: false };
    return enforcePrivacySignals(strictState);
  }

  function setBannerUiState(isOpen) {
    try {
      if (!document.body) return;
      if (isOpen) {
        document.body.setAttribute('data-consent-banner', 'open');
        return;
      }
      document.body.removeAttribute('data-consent-banner');
    } catch (err) {}
  }

  function releaseReservedBannerSpace() {
    document.documentElement?.removeAttribute?.('data-consent-reserve');
  }

  function isolateModalBackground(modal) {
    const backgroundState = new Map();
    if (!modal || !document.body) return function () {};
    Array.from(document.body.children).forEach(function (sibling) {
      if (sibling === modal || backgroundState.has(sibling)) return;
      backgroundState.set(sibling, {
        ariaHidden: sibling.getAttribute('aria-hidden'),
        hadInert: sibling.hasAttribute('inert')
      });
      sibling.inert = true;
      sibling.setAttribute('inert', '');
      sibling.setAttribute('aria-hidden', 'true');
    });
    return function restoreModalBackground() {
      backgroundState.forEach(function (state, element) {
        element.inert = state.hadInert;
        element.toggleAttribute('inert', state.hadInert);
        if (state.ariaHidden === null) element.removeAttribute('aria-hidden');
        else element.setAttribute('aria-hidden', state.ariaHidden);
      });
      backgroundState.clear();
    };
  }

  const isOnline = () => {
    try {
      if (navigator?.onLine === false) return false;
    } catch (err) {}
    return true;
  };

  function getEnabledTcfConfig() {
    const tcfConfig = GLOBAL_CONF.tcf || {};
    const cmpId = Number(tcfConfig.cmpId);
    const cmpVersion = Number(tcfConfig.cmpVersion);
    if (tcfConfig.enabled !== true) return null;
    if (!Number.isInteger(cmpId) || cmpId <= 0) return null;
    if (!Number.isInteger(cmpVersion) || cmpVersion <= 0) return null;
    return { cmpId, cmpVersion };
  }

  function showStorageNotice() {
    const strings = CONFIG.languages[getLocale()];
    const notice = document.createElement('div');
    notice.id = 'pcz-storage-notice';
    const message = document.createElement('span');
    message.setAttribute('role', 'status');
    const close = document.createElement('button');
    close.type = 'button';
    close.textContent = strings.closePrefs;
    close.addEventListener('click', () => notice.remove());
    notice.append(message, close);
    document.body.appendChild(notice);
    message.textContent = strings.storageUnavailable;
  }

  // Store the choice before starting optional services. A delayed TCF result
  // must never replace a newer choice made in this document or another tab.
  function saveConsent(state) {
    const effectiveState = enforcePrivacySignals(state);
    const record = {
      version: CONFIG.version,
      timestamp: Date.now(),
      region: getRegion(),
      gpc: hasGPC(),
      dnt: hasDNT(),
      categories: effectiveState,
      tcString: ''
    };
    const serialized = JSON.stringify(record);
    document.getElementById('pcz-storage-notice')?.remove();
    try {
      localStorage.setItem(STORAGE_KEY, serialized);
      useEssentialFallback = false;
    } catch (err) {
      // Quota exhaustion can leave a previous grant readable. Clear it when
      // possible and never fall back to that grant while this tab is open.
      useEssentialFallback = true;
      try { localStorage.removeItem(STORAGE_KEY); } catch {}
      applyConsent(getDefaultState());
      showStorageNotice();
      return false;
    }
    applyConsent(effectiveState);
    if (record.region === 'EU' && getEnabledTcfConfig() && window.__iabtcf) {
      getTcString(effectiveState).then(tc => {
        if (localStorage.getItem(STORAGE_KEY) === serialized) {
          localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...record, tcString: tc }));
        }
      }).catch(() => {}); // The categories were already saved.
    }
    return true;
  }

  /**
   * Load a previously saved consent record from localStorage.
   */
  function loadConsent() {
    if (useEssentialFallback) return { categories: getDefaultState() };
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const record = raw ? JSON.parse(raw) : null;
      if (!record?.categories || typeof record.categories !== 'object') return null;
      record.categories = enforcePrivacySignals(record.categories);
      return record;
    } catch (err) {
      return null;
    }
  }

  /**
   * Apply the chosen consent state by updating Google Consent Mode
   * and enabling or disabling vendors.
   */
  function applyConsent(state) {
    state = enforcePrivacySignals(state);
    appliedState = state;
    const update = {
      analytics_storage: state.analytics ? 'granted' : 'denied',
      ad_storage: state.advertising ? 'granted' : 'denied',
      ad_user_data: state.advertising ? 'granted' : 'denied',
      ad_personalization: state.advertising ? 'granted' : 'denied'
    };
    if (typeof window.gtag === 'function') {
      window.gtag('consent', 'update', update);
    } else {
      window.dataLayer = window.dataLayer || [];
      window.dataLayer.push(function () {
        window.gtag('consent', 'update', update);
      });
    }
    // Seed consent-aware page context before GTM processes its startup event.
    window.dispatchEvent(new CustomEvent('consent-changed', { detail: state }));
    enableVendor('gtm', state.analytics);
  }

  // Read the current record rather than replaying potentially stale events.
  // Synchronizing never writes back or enables analytics inside a demo frame.
  function syncConsent() {
    if (!appliedState || isEmbeddedSameOrigin()) return;
    const saved = loadConsent();
    const state = saved?.categories || getDefaultState();
    if (saved) dismissActiveBanner?.();
    if (['analytics', 'functional', 'advertising'].every(key => state[key] === appliedState[key])) return;
    applyConsent(state);
    const strings = CONFIG.languages[getLocale()];
    const modal = document.getElementById('pcz-modal');
    modal?.querySelectorAll('.pref-toggle[data-pref]').forEach(button => {
      if (button.dataset.pref === 'necessary') return;
      const on = state[button.dataset.pref] === true;
      button.setAttribute('aria-pressed', String(on));
      button.querySelector('.pref-state').textContent = on ? strings.stateOn : strings.stateOff;
    });
    if (!saved && !modal) showBanner(strings);
  }

  window.addEventListener('storage', event => {
    if (event.key === STORAGE_KEY || event.key === null) syncConsent();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) syncConsent();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') syncConsent();
  });

  /**
   * Google connection hints share the vendor's consent and environment gate.
   */
  function setAnalyticsConnectionHints(enabled) {
    ['https://www.googletagmanager.com', 'https://www.google-analytics.com'].forEach(function (origin, index) {
      ['preconnect', 'dns-prefetch'].forEach(function (rel) {
        const id = 'pcz-analytics-' + rel + '-' + index;
        const existing = document.getElementById(id);
        if (!enabled) {
          if (existing) existing.remove();
          return;
        }
        if (existing) return;
        const link = document.createElement('link');
        link.id = id;
        link.rel = rel;
        link.href = origin;
        if (rel === 'preconnect') link.crossOrigin = 'anonymous';
        document.head.appendChild(link);
      });
    });
  }

  /**
   * Dynamically load or unload a vendor script based on consent.
   */
  function enableVendor(vendorKey, enabled) {
    const vendor = CONFIG.vendors[vendorKey];
    if (!vendor) return;
    if (vendorKey === 'gtm' && window.SiteAnalyticsEnvironment?.enabled === false) enabled = false;
    if (vendorKey === 'gtm' && !enabled) setAnalyticsConnectionHints(false);
    vendor._consentGranted = !!enabled;
    if (enabled && !vendor.enabled) {
      if (vendorKey === 'gtm') {
        const containerId = String(vendor.id || '').trim();
        if (!/^GTM-[A-Z0-9]+$/i.test(containerId)) {
          console.warn('Google Tag Manager container ID is missing or invalid.');
          return;
        }
        const scriptId = 'gtm-src';
        const loadGtm = () => {
          setAnalyticsConnectionHints(true);
          if (document.getElementById(scriptId)) return;
          window.dataLayer = window.dataLayer || [];
          window.dataLayer.push({
            'gtm.start': Date.now(),
            event: 'gtm.js'
          });
          const s = document.createElement('script');
          s.id = scriptId;
          s.async = true;
          s.src = 'https://www.googletagmanager.com/gtm.js?id=' + encodeURIComponent(containerId);
          s.onerror = function(){
            vendor.enabled = false;
          };
          document.head.appendChild(s);
        };
        if (!isOnline()) {
          if (!vendor._pendingOnline) {
            vendor._pendingOnline = true;
            window.addEventListener('online', function handleOnline(){
              vendor._pendingOnline = false;
              window.removeEventListener('online', handleOnline);
              if (vendor._consentGranted && loadConsent()?.categories.analytics) enableVendor(vendorKey, true);
            });
          }
          return;
        }
        loadGtm();
      }
      vendor.enabled = true;
    }
    if (!enabled && vendor.enabled) {
      // GTM cannot be fully unloaded after consent is revoked. Consent Mode
      // blocks Google tags, and event helpers independently enforce consent.
      vendor.enabled = false;
    }
  }

  /**
   * Generate a TCF v2.2 compliant string using the @iabtcf/core library.
   */
  async function getTcString(state) {
    const tcfConfig = getEnabledTcfConfig();
    if (!tcfConfig) return '';
    const api = window.__iabtcf;
    if (!api) return '';
    const { TCModel, TCString, GVL } = api;
    const gvl = new GVL();
    await gvl.readyPromise;
    const tcModel = new TCModel(gvl);
    tcModel.cmpId = tcfConfig.cmpId;
    tcModel.cmpVersion = tcfConfig.cmpVersion;
    tcModel.tcStringVersion = 3;
    tcModel.policyVersion = gvl.tcfPolicyVersion;
    tcModel.purposeConsents.set(1, true);
    tcModel.purposeConsents.set(7, state.analytics);
    tcModel.purposeConsents.set(2, state.advertising);
    tcModel.purposeConsents.set(4, state.advertising);
    const allowGoogle = state.analytics || state.advertising;
    tcModel.vendorConsents.set(755, allowGoogle);
    return TCString.encode(tcModel);
  }

/* @site-config:consent-controls */

  /**
   * Show the consent banner.
   */
  function showBanner(localeStrings) {
    const existingBanner = document.getElementById('pcz-banner');
    if (existingBanner && existingBanner.dataset.state !== 'closing') {
      releaseReservedBannerSpace();
      setBannerUiState(true);
      return;
    }
    if (existingBanner) {
      window.SiteMotion?.cancel(existingBanner);
      existingBanner.remove();
    }
    const saved = loadConsent();
    const initialState = saved ? saved.categories : getDefaultState();
    const banner = createBanner(localeStrings, Boolean(saved));
    // Keep first-visit choices early in the keyboard order on every route.
    const shellHeader = document.querySelector('[data-site-shell-header]');
    if (shellHeader && shellHeader.parentElement === document.body) {
      shellHeader.after(banner);
    } else {
      const main = document.querySelector('main');
      let content = main;
      while (content && content.parentElement !== document.body) content = content.parentElement;
      if (content) content.before(banner);
      else document.body.appendChild(banner);
    }
    const footerObserver = consentView.observeBanner?.(banner);
    releaseReservedBannerSpace();
    setBannerUiState(true);
    if (window.SiteMotion) window.SiteMotion.presence(banner, true, { className: 'pcz-visible', enter: '--motion-slow', exit: '--motion-base', hidden: false });
    else banner.classList.add('pcz-visible');
    // Banner is non-blocking; ensure the page isn't stuck in a blocked state.
    try { document.body.classList.remove('consent-blocked'); } catch (err) {}

    const closeBtn = banner.querySelector('#pcz-close');
    const acceptBtn = banner.querySelector('#pcz-accept');
    const rejectBtn = banner.querySelector('#pcz-reject');
    const manageBtn = banner.querySelector('#pcz-manage');

    const dismissBanner = () => {
      if (!banner || banner.dataset.state === 'closing') return;
      dismissActiveBanner = null;
      banner.dataset.state = 'closing';
      footerObserver?.disconnect();
      setBannerUiState(false);
      const cleanup = () => {
        banner.remove();
        window.dispatchEvent(new CustomEvent('consent-ui-closed'));
      };
      if (window.SiteMotion) window.SiteMotion.presence(banner, false, { className: 'pcz-visible', enter: '--motion-slow', exit: '--motion-base', hidden: false, onFinish: cleanup });
      else cleanup();
      try { document.body.classList.remove('consent-blocked'); } catch (err) {}
    };

    dismissActiveBanner = dismissBanner;

    function acceptAll() {
      const newState = {
        necessary: true,
        analytics: true,
        functional: true,
        advertising: hasGPC() ? false : true
      };
      saveConsent(newState);
      dismissBanner();
    }

    function useEssentialOnly() {
      const newState = { necessary: true, analytics: false, functional: false, advertising: false };
      saveConsent(newState);
      dismissBanner();
    }

    acceptBtn.addEventListener('click', acceptAll);
    if (closeBtn) consentView.bindBannerClose(closeBtn, useEssentialOnly, dismissBanner);
    rejectBtn.addEventListener('click', useEssentialOnly);
    manageBtn.addEventListener('click', function (event) {
      event.preventDefault();
      dismissBanner();
      openPreferences(localeStrings, initialState, true, manageBtn);
    });
  }

  /**
   * Show the preferences modal and handle focus and save logic.
   */
  function openPreferences(localeStrings, currentState, blocking, opener) {
    const existingModal = document.getElementById('pcz-modal');
    if (existingModal) {
      if (existingModal.dataset.state === 'closing' && window.SiteMotion) {
        existingModal.dataset.state = 'open';
        window.SiteMotion.presence(existingModal, true, { className: 'pcz-visible', enter: '--motion-slow', exit: '--motion-base', hidden: false });
        existingModal.querySelector('button')?.focus({ preventScroll: true });
      }
      return;
    }
    // Safari does not focus buttons on pointer activation. Keep the actual
    // opener so closing still returns to the control that opened preferences.
    const returnFocus = opener || (document.activeElement && document.activeElement !== document.body
      ? document.activeElement
      : null);
    if (blocking) {
      try { document.body.classList.add('consent-blocked'); } catch (err) {}
    }
    const modal = createModal(localeStrings, currentState);
    document.body.appendChild(modal);
    modal._pczReturnFocus = returnFocus;
    modal._pczRestoreBackground = isolateModalBackground(modal);
    if (window.SiteMotion) window.SiteMotion.presence(modal, true, { className: 'pcz-visible', enter: '--motion-slow', exit: '--motion-base', hidden: false });
    else modal.classList.add('pcz-visible');
    const stateOnLabel = localeStrings.stateOn || 'On';
    const stateOffLabel = localeStrings.stateOff || 'Off';
    const focusable = modal.querySelectorAll(consentView.focusSelector);
    const firstFocusable = focusable[0];
    const lastFocusable = focusable[focusable.length - 1];
    const dismissPreferences = () => consentView.dismiss(modal, blocking, localeStrings);
    modal.addEventListener('click', function (event) {
      if (event.target === modal) dismissPreferences();
    });
    modal.addEventListener('keydown', function (e) {
      if (e.key === 'Tab') {
        if (e.shiftKey) {
          if (document.activeElement === firstFocusable) {
            e.preventDefault();
            lastFocusable.focus();
          }
        } else {
          if (document.activeElement === lastFocusable) {
            e.preventDefault();
            firstFocusable.focus();
          }
        }
      } else if (e.key === 'Escape') {
        dismissPreferences();
      }
    });
    modal.querySelector('#pcz-close-modal').addEventListener('click', dismissPreferences);
    consentView.bindHelp?.(modal);

    modal.querySelectorAll('.pref-toggle[data-pref]').forEach(function (button) {
      button.addEventListener('click', function () {
        if (button.disabled || button.dataset.locked === 'true') return;
        const current = button.getAttribute('aria-pressed') === 'true';
        button.setAttribute('aria-pressed', current ? 'false' : 'true');
        const stateEl = button.querySelector('.pref-state');
        if (stateEl) stateEl.textContent = current ? stateOffLabel : stateOnLabel;
      });
    });
    modal.querySelector('#pcz-save').addEventListener('click', function () {
      const newState = {
        necessary: true,
        analytics: false,
        functional: false,
        advertising: false
      };
      modal.querySelectorAll('.pref-toggle[data-pref]').forEach(function (button) {
        const key = String(button.dataset.pref || '').trim();
        if (!key || key === 'necessary') return;
        newState[key] = button.getAttribute('aria-pressed') === 'true';
      });
      if (hasGPC()) newState.advertising = false;
      saveConsent(newState);
      closePreferences(modal);
      document.body.classList.remove('consent-blocked');
    });
    if (firstFocusable) firstFocusable.focus({ preventScroll: true });
  }

  /**
   * Remove the preferences modal from the DOM.
   */
  function closePreferences(modal, reopenBanner) {
    if (!modal || modal.dataset.state === 'closing') return;
    const returnFocus = modal._pczReturnFocus;
    modal.dataset.state = 'closing';
    const cleanup = () => {
      if (typeof modal._pczRestoreBackground === 'function') {
        modal._pczRestoreBackground();
        modal._pczRestoreBackground = null;
      }
      consentView.restoreFocus(modal, returnFocus, reopenBanner);
      window.dispatchEvent(new CustomEvent('consent-ui-closed'));
    };
    if (window.SiteMotion) window.SiteMotion.presence(modal, false, { className: 'pcz-visible', enter: '--motion-slow', exit: '--motion-base', hidden: false, onFinish: cleanup });
    else cleanup();
  }

  /**
   * Initialize the CMP. Apply saved consent or show banner.
   */
  function init() {
    if (isEmbeddedSameOrigin()) {
      releaseReservedBannerSpace();
      setBannerUiState(false);
      const saved = loadConsent();
      const embeddedState = Object.assign(
        {},
        saved && saved.categories ? saved.categories : getDefaultState(),
        { analytics: false, advertising: false }
      );
      applyConsent(embeddedState);
      return;
    }
    loadStyles();
    const locale = getLocale();
    const localeStrings = CONFIG.languages[locale];
    if (GLOBAL_CONF.ui && GLOBAL_CONF.ui.persistLinkSelector) {
      const persistLinks = document.querySelectorAll(GLOBAL_CONF.ui.persistLinkSelector);
      persistLinks.forEach(function (link) {
        if (!link || link.dataset.prefNavBound === 'true') return;
        link.dataset.prefNavBound = 'true';
        consentView.prepareLink(link);
        link.addEventListener('click', function (event) {
          if (consentView.allowModifiedLinks && (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)) return;
          event.preventDefault();
          const saved = loadConsent();
          const currentState = saved && saved.categories ? saved.categories : getDefaultState();
          openPreferences(localeStrings, currentState, false, event.currentTarget);
        });
      });
    }
    // Dev/testing aids via URL parameters
    try {
      const q = new URLSearchParams(location.search);
      if (q.get('reset_consent') === '1') {
        localStorage.removeItem(STORAGE_KEY);
      }
      if (q.get('show_consent') === '1') {
        showBanner(localeStrings);
        return;
      }
    } catch (e) {}
    const saved = loadConsent();
    if (saved) {
      releaseReservedBannerSpace();
      setBannerUiState(false);
      applyConsent(saved.categories);
    } else {
      setBannerUiState(false);
      const defaultState = getDefaultState();
      applyConsent(defaultState);
      showBanner(localeStrings);
    }
  }

  // Expose a simple public API
  window.consentAPI = {
    ...consentView.api,
    open: function () {
      loadStyles();
      const locale = getLocale();
      const localeStrings = CONFIG.languages[locale];
      const saved = loadConsent();
      const currentState = saved && saved.categories ? saved.categories : getDefaultState();
      openPreferences(localeStrings, currentState, false);
    },
    get: function () {
      const saved = loadConsent();
      return saved ? saved.categories : null;
    },
    set: function (prefs) {
      const state = Object.assign({ necessary: true, analytics: false, functional: false, advertising: false }, prefs);
      return saveConsent(state);
    },
    reset: function () {
      try {
        localStorage.removeItem(STORAGE_KEY);
        useEssentialFallback = false;
      } catch {
        useEssentialFallback = true;
        showStorageNotice();
      }
      init();
    }
  };

  // Initialise when DOM is ready
  if (document.readyState === 'loading' || (document.readyState === 'interactive' && document.currentScript?.defer)) {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
