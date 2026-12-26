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

  const GLOBAL_CONF = window.PrivacyConfig || {};
  const tagManager = GLOBAL_CONF.vendors?.gtm || {};
  const measurementId = String(tagManager.measurementId || '').trim();

  // An already loaded Google tag can respond immediately to consent updates.
  // Stop collection before sending a denial, including on withdrawal.
  function setAnalyticsEnabled(enabled) {
    if (measurementId) window['ga-disable-' + measurementId] = !enabled;
  }

  setAnalyticsEnabled(false);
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
  const CSS_VERSION = 'v16';

  const criticalStyles = [
    '#pcz-modal{background:var(--modal-backdrop,rgba(9,31,59,.58));-webkit-backdrop-filter:var(--modal-backdrop-filter,blur(4px));backdrop-filter:var(--modal-backdrop-filter,blur(4px));}',
    'body.consent-blocked:has(#pcz-modal.pcz-visible):before{opacity:0!important;pointer-events:none!important;-webkit-backdrop-filter:none;backdrop-filter:none;}',
    '#pcz-banner .pcz-card{background:#fff;color:#091f3b;border:1px solid rgba(9,31,59,.14);box-shadow:0 10px 26px rgba(9,31,59,.1);border-radius:10px;}',
    '#pcz-modal .pcz-panel{--pcz-panel-radius:var(--modal-radius,12px);position:relative;background:var(--modal-surface,#fff);color:#091f3b;border:4px solid var(--modal-border,#091f3b);box-shadow:var(--modal-shadow,0 24px 56px rgba(9,31,59,.16));border-radius:var(--pcz-panel-radius);}',
    '@media(max-width:640px){#pcz-modal .pcz-panel{--pcz-panel-radius:var(--modal-radius-mobile,12px);}}',
    '#pcz-modal .pcz-panel:before{display:none;}',
    '#pcz-banner .pcz-body,#pcz-modal .policy-lead,#pcz-modal .pref-description{color:#334155;}',
    '#pcz-modal .pcz-save-preferences{background:#091f3b;color:#fff;border-color:#091f3b;border-radius:10px;min-height:44px;}',
    '#pcz-banner .pcz-primary,#pcz-banner .pcz-secondary{background:#fff;color:#091f3b;border-color:#091f3b;border-radius:10px;min-height:44px;box-shadow:none;}',
    '#pcz-banner .pcz-link{color:#091f3b!important;}',
    '#pcz-banner .pcz-close{background:#fff;color:#334155;border-color:rgba(9,31,59,.16);}',
    '#pcz-modal .pcz-panel-close{width:44px;height:44px;border-radius:12px;background:var(--surface-accent,#eef2f7);color:#334155;border-color:var(--border-1,#cbd5e1);font-size:28px;line-height:1;}',
    // Match the banner's geometry before its optional stylesheet arrives.
    // Mobile replaces the space reserved by no-js.js in the same frame.
    '#pcz-banner,#pcz-modal{--modal-accent:#091f3b;--modal-radius:12px;--modal-radius-mobile:12px;--modal-border:#091f3b;--modal-surface:#fff;--pcz-accent:#091f3b;--pcz-link:#091f3b;--cta-blue:#091f3b;--cta-blue-shadow:none;--cta-blue-shadow-hover:none;font:16px/1.5 var(--font-sans,"Inter","Segoe UI",Arial,sans-serif);color:#091f3b;}',
    '#pcz-banner *,#pcz-modal *{box-sizing:border-box;}#pcz-banner :is(button,a),#pcz-modal :is(button,a){font:inherit;}',
    '.pcz-hidden{display:none!important;}',
    '#pcz-banner{position:fixed;inset-inline:0;bottom:0;z-index:99999;padding:10px max(16px,env(safe-area-inset-right)) max(10px,env(safe-area-inset-bottom)) max(16px,env(safe-area-inset-left));background:transparent;transform:translateY(140%);opacity:0;pointer-events:none;}',
    '#pcz-banner.pcz-visible{transform:translateY(0);opacity:1;}#pcz-banner.pcz-exit{opacity:0;transform:translateY(140%);}',
    '#pcz-banner .pcz-card{position:relative;width:min(920px,100%);margin-inline:auto;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:10px 16px;align-items:center;padding:10px 52px 10px 14px;pointer-events:auto;}',
    '#pcz-banner .pcz-copy{min-width:0;}#pcz-banner .pcz-body{margin:0;max-width:66ch;font-size:.86rem;line-height:1.36;}',
    '#pcz-banner .pcz-actions{display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;align-items:center;}',
    '#pcz-banner :is(.pcz-btn,.pcz-close,.pcz-link){appearance:none;border:1px solid transparent;cursor:pointer;}#pcz-banner .pcz-btn{min-height:44px;padding:8px 12px;border-radius:10px;font-size:.92rem;font-weight:600;line-height:1.2;text-decoration:none;white-space:normal;}',
    '#pcz-banner .pcz-link{padding:0;border:0;background:transparent;text-decoration:underline;}#pcz-banner .pcz-inline-link{display:inline;max-width:100%;font-weight:600;white-space:normal;}',
    '#pcz-banner .pcz-close{position:absolute;top:50%;right:14px;width:32px;height:32px;display:grid;place-items:center;border-radius:999px;transform:translateY(-50%);}',
    '#pcz-modal{position:fixed;inset:0;z-index:100000;display:flex;align-items:center;justify-content:center;padding:max(18px,env(safe-area-inset-top)) max(18px,env(safe-area-inset-right)) max(18px,env(safe-area-inset-bottom)) max(18px,env(safe-area-inset-left));opacity:0;pointer-events:none;}#pcz-modal.pcz-visible{opacity:1;pointer-events:auto;}',
    '#pcz-modal .pcz-panel{width:min(640px,100%);max-height:calc(100svh - 36px);display:grid;grid-template-rows:auto minmax(0,1fr) auto;gap:16px;overflow:hidden;margin:0;padding:20px;}',
    '#pcz-modal .pcz-panel-head{position:relative;min-height:44px;margin:0;padding-right:56px;}#pcz-modal .pcz-panel-head h2{margin:0;font-size:clamp(1.35rem,2.5vw,1.75rem);line-height:1.2;}#pcz-modal .pcz-panel-close{position:absolute;top:0;right:0;}#pcz-modal .pcz-panel-body{min-height:0;overflow-y:auto;overscroll-behavior:contain;scrollbar-gutter:stable;padding:3px;}#pcz-modal .pcz-panel-actions{padding-top:12px;border-top:1px solid #cbd5e1;}#pcz-modal .pcz-save-preferences{width:100%;margin:0;padding:12px 16px;}',
    '#pcz-modal .policy-lead{margin:0 0 14px;font-size:.97rem;line-height:1.6;}#pcz-modal .pref-grid{display:grid;gap:12px;}#pcz-modal .pref-option{display:grid;gap:6px;padding:12px;border:1px solid #cbd5e1;border-radius:10px;background:#eef2f7;}#pcz-modal .pref-toggle,#pcz-modal .pref-status-row{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:12px;width:100%;min-height:44px;padding:6px 8px;border:1px solid transparent;border-radius:10px;background:transparent;color:#091f3b;text-align:left;}#pcz-modal .pref-label-group{display:grid;gap:4px;min-width:0;}#pcz-modal .pref-label{font-size:1rem;font-weight:600;line-height:1.35;overflow-wrap:anywhere;}#pcz-modal .pref-helper{font-size:.82rem;line-height:1.45;}#pcz-modal .pref-description{margin:0;padding:0 8px;font-size:.92rem;line-height:1.55;}#pcz-modal .pref-state{padding:4px 10px;font-size:.76rem;font-weight:700;}#pcz-modal .pref-toggle[aria-pressed="true"]{background:#091f3b;color:#fff;}',
    '#pcz-modal .pref-status-row{display:flex;flex-wrap:wrap;}#pcz-modal .pref-status-row .pref-label-group{flex:1 1 8rem;}#pcz-modal .pref-status-row .pref-state{flex:0 0 auto;}',
    '@media(max-width:900px){#pcz-banner .pcz-card{grid-template-columns:1fr;align-items:start;gap:8px;padding:10px 46px 10px 12px;}#pcz-banner .pcz-actions{justify-content:flex-start;}#pcz-banner .pcz-btn{min-height:44px;}}',
    '@media(max-width:640px){#pcz-banner{padding:6px max(8px,env(safe-area-inset-right)) max(6px,env(safe-area-inset-bottom)) max(8px,env(safe-area-inset-left));}#pcz-banner .pcz-card{border-radius:8px;gap:8px;padding:10px;}#pcz-banner .pcz-body{max-width:none;font-size:.8rem;line-height:1.32;}#pcz-banner .pcz-actions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));width:100%;gap:6px;}#pcz-banner .pcz-btn{width:100%;min-height:44px;padding:6px 8px;font-size:.8rem;justify-content:center;text-align:center;}#pcz-banner .pcz-close{right:8px;}#pcz-modal{align-items:center;padding:max(16px,env(safe-area-inset-top)) max(16px,env(safe-area-inset-right)) max(16px,env(safe-area-inset-bottom)) max(16px,env(safe-area-inset-left));}#pcz-modal .pcz-panel{max-height:calc(100svh - max(16px,env(safe-area-inset-top)) - max(16px,env(safe-area-inset-bottom)));gap:12px;padding:16px;}}',
    '@media(max-width:768px),(max-width:959px) and (max-height:619px){body.has-mobile-site-masthead #pcz-banner{--consent-bottom:calc(max(env(safe-area-inset-bottom,0px),var(--consent-footer-height,var(--personal-footer-block-size,76px))) + 8px);position:fixed;inset:auto max(8px,env(safe-area-inset-right)) var(--consent-bottom) max(8px,env(safe-area-inset-left));padding:0;width:auto;}body.has-mobile-site-masthead #pcz-banner .pcz-card{width:min(100%,430px);max-height:calc(100dvh - var(--consent-bottom) - var(--mobile-site-masthead-height,62px) - 8px);overflow-y:auto;overscroll-behavior:contain;}}',
    '@media(max-width:768px),(pointer:coarse){#pcz-banner .pcz-card{padding:10px;}#pcz-banner .pcz-copy{padding-right:52px;}#pcz-banner .pcz-btn,body.has-mobile-site-dock #pcz-banner .pcz-btn,#pcz-banner .pcz-inline-link{min-height:44px;}#pcz-banner .pcz-inline-link{display:inline-flex;align-items:center;}#pcz-banner .pcz-close{top:8px;right:8px;width:44px;height:44px;transform:none;}}',
    '@media(min-width:941px){body[data-page="home"].home-pattern-page #pcz-banner{padding-right:calc(300px + max(16px,env(safe-area-inset-right)));}body[data-page="home"].home-pattern-page #pcz-banner .pcz-card{width:min(760px,100%);}}'
  ].join('\n');

  const languages = {
    en: {
      bannerTitle: 'I value your privacy.',
      bannerDesc: 'Optional cookies help me improve this site. You choose what to allow.',
      acceptAll: 'Accept optional',
      rejectAll: 'Reject optional',
      managePrefs: 'Manage preferences',
      privacyPolicy: 'Privacy Policy',
      close: 'Close banner and use essential cookies only',
      modalTitle: 'Manage your privacy settings',
      modalLead: 'Choose optional services, then save. Necessary storage stays on.',
      shortLinkLocation: 'Short-link location settings on dshort.me',
      savePrefs: 'Save preferences',
      cancel: 'Cancel',
      closePrefs: 'Close',
      storageUnavailable: 'This browser could not save your choice. Optional services are off in this tab. Check your preferences when you return.',
      stateOn: 'On',
      stateOff: 'Off',
      stateAlwaysOn: 'Always on',
      categories: {
        necessary: {
          label: 'Strictly necessary',
          description: 'Saves your privacy choice. Core tool storage works independently of optional choices.'
        },
        analytics: {
          label: 'Analytics',
          description: 'Google Analytics measures visits, interactions and page performance to help improve the site.'
        },
        functional: {
          label: 'Functional',
          description: 'No extra service is enabled today. Core tool settings and drafts work when this is off.'
        },
        advertising: {
          label: 'Advertising',
          description: 'Allows Google ad storage, data use and personalization when Analytics is on. No separate ad service is loaded.'
        }
      },
      doNotSell: 'Do Not Sell/Share My Personal Information',
      gpcHonoured: 'Your browser sent a Global Privacy Control signal so we\'ve applied your opt‑out. You can adjust other preferences below.'
    },
    es: {
      bannerTitle: 'Valoro tu privacidad',
      bannerDesc: 'Utilizo cookies opcionales para entender el tráfico y mejorar el sitio. Elige el nivel con el que te sientas cómodo.',
      acceptAll: 'Aceptar opcionales',
      rejectAll: 'Rechazar opcionales',
      managePrefs: 'Administrar preferencias',
      privacyPolicy: 'Política de privacidad',
      close: 'Cerrar y usar solo cookies esenciales',
      modalTitle: 'Preferencias de privacidad',
      modalLead: 'Elige los servicios opcionales y guarda. El almacenamiento necesario sigue activo.',
      shortLinkLocation: 'Preferencias de ubicación de enlaces cortos en dshort.me',
      savePrefs: 'Guardar preferencias',
      cancel: 'Cancelar',
      closePrefs: 'Cerrar',
      storageUnavailable: 'El navegador no pudo guardar tu elección. Los servicios opcionales están desactivados en esta pestaña. Revisa tus preferencias cuando vuelvas.',
      stateOn: 'Sí',
      stateOff: 'No',
      stateAlwaysOn: 'Siempre activas',
      categories: {
        necessary: {
          label: 'Estrictamente necesarias',
          description: 'Guarda tu elección de privacidad. El almacenamiento básico de las herramientas es independiente de las opciones siguientes.'
        },
        analytics: {
          label: 'Analíticas',
          description: 'Google Analytics mide visitas, interacciones y el rendimiento de las páginas para ayudar a mejorar el sitio.'
        },
        functional: {
          label: 'Funcionales',
          description: 'Actualmente no activa ningún servicio adicional. Los ajustes y borradores de las herramientas funcionan aunque esté desactivada.'
        },
        advertising: {
          label: 'Publicidad',
          description: 'Permite el almacenamiento publicitario, uso de datos y personalización de Google si Analíticas está activada. No carga otro servicio publicitario.'
        }
      },
      doNotSell: 'No vender/compartir mi información personal',
      gpcHonoured: 'Su navegador envió una señal Global Privacy Control, así que hemos aplicado su exclusión. Puede ajustar otras preferencias a continuación.'
    }
  };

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
    languages
  };

  const STORAGE_KEY = GLOBAL_CONF.storageKey || 'consent';
  let useEssentialFallback = false;
  let appliedState = null;
  let dismissActiveBanner = null;
  let tagManagerStartQueued = false;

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
    const result = {
      necessary: true,
      analytics: state?.analytics === true,
      functional: state?.functional === true,
      advertising: state?.advertising === true
    };
    if (isEmbeddedSameOrigin() || (GLOBAL_CONF.respectDNT !== false && hasDNT())) {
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
    if (isEmbeddedSameOrigin()) return false;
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

  function analyticsAllowed(state) {
    return state?.analytics === true && window.SiteAnalyticsEnvironment?.enabled !== false;
  }

  /**
   * Apply the chosen consent state by updating Google Consent Mode
   * and enabling or disabling vendors.
   */
  function applyConsent(state) {
    state = enforcePrivacySignals(state);
    appliedState = state;
    const analytics = analyticsAllowed(state);
    const adConsent = analytics && state.advertising ? 'granted' : 'denied';
    setAnalyticsEnabled(analytics);
    const update = {
      analytics_storage: analytics ? 'granted' : 'denied',
      ad_storage: adConsent,
      ad_user_data: adConsent,
      ad_personalization: adConsent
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
    updateTagManager(analytics);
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

  function updateTagManager(enabled) {
    if (!enabled) {
      setAnalyticsConnectionHints(false);
      return;
    }
    const containerId = String(tagManager.id || '').trim();
    if (!/^GTM-[A-Z0-9]+$/i.test(containerId)) {
      console.warn('Google Tag Manager container ID is missing or invalid.');
      return;
    }
    if (!isOnline()) return;
    setAnalyticsConnectionHints(true);
    const scriptId = 'gtm-src';
    if (document.getElementById(scriptId)) return;
    // A failed download leaves its startup event in the queue. Retry only
    // the script on reconnection or a new grant, never the page-load event.
    if (!tagManagerStartQueued) {
      tagManagerStartQueued = true;
      window.dataLayer.push({ 'gtm.start': Date.now(), event: 'gtm.js' });
    }
    const s = document.createElement('script');
    s.id = scriptId;
    s.async = true;
    s.src = 'https://www.googletagmanager.com/gtm.js?id=' + encodeURIComponent(containerId);
    s.onerror = () => s.remove();
    document.head.appendChild(s);
  }

  window.addEventListener('online', () => {
    if (analyticsAllowed(appliedState) && loadConsent()?.categories.analytics === true) updateTagManager(true);
  });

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

  function beginDismissal(surface) {
    surface.dataset.state = 'closing';
    // A second Enter can still activate the focused button before the browser
    // processes inert. Release it now and keep focus out during the fade.
    const focused = document.activeElement;
    if (surface.contains(focused)) focused.blur();
    surface.inert = true;
  }

  /**
   * Create the consent banner element.
   */
  function createBanner(localeStrings) {
    const banner = document.createElement('div');
    banner.id = 'pcz-banner';
    banner.setAttribute('role', 'region');
    banner.setAttribute('aria-live', 'polite');
    banner.setAttribute('aria-label', localeStrings.bannerTitle);
    banner.innerHTML =
      '<div class="pcz-card">' +
        '<div class="pcz-copy">' +
          '<p class="pcz-body">' +
            localeStrings.bannerDesc +
            ' <button id="pcz-manage" type="button" class="pcz-link pcz-inline-link">' + localeStrings.managePrefs + '</button>' +
          '</p>' +
        '</div>' +
        '<div class="pcz-actions">' +
          '<button id="pcz-reject" type="button" class="pcz-btn pcz-secondary">' + localeStrings.rejectAll + '</button>' +
          '<button id="pcz-accept" type="button" class="pcz-btn pcz-primary">' + localeStrings.acceptAll + '</button>' +
        '</div>' +
        '<button id="pcz-close" type="button" class="pcz-close" aria-label="' + localeStrings.close + '"><span aria-hidden="true">&times;</span></button>' +
      '</div>';
    return banner;
  }

  /**
   * Create the preferences modal overlay.
   */
  function createModal(localeStrings, initialState) {
    const overlay = document.createElement('div');
    overlay.id = 'pcz-modal';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-labelledby', 'pcz-modal-title');
    overlay.setAttribute('aria-describedby', 'pcz-modal-lead');
    const panel = document.createElement('div');
    panel.className = 'pcz-panel policy-card';
    panel.setAttribute('tabindex', '-1');
    let categoriesHTML = '';
    const stateOnLabel = localeStrings.stateOn || 'On';
    const stateOffLabel = localeStrings.stateOff || 'Off';
    const stateAlwaysOnLabel = localeStrings.stateAlwaysOn || 'Always on';
    ['necessary','analytics','functional','advertising'].forEach(function (key) {
      const cat = localeStrings.categories[key];
      const descId = 'pcz-pref-desc-' + key;
      const isDisabled = key === 'necessary';
      const checked = initialState[key] || isDisabled;
      const isOn = checked ? 'true' : 'false';
      const stateLabel = checked ? stateOnLabel : stateOffLabel;
      categoriesHTML +=
        '<div class="pref-option' + (isDisabled ? ' pref-option-locked' : '') + '" data-pref="' + key + '" role="listitem">' +
          '<div class="pref-option-head">' +
            (isDisabled
              ? '<div class="pref-status-row" data-locked="true" aria-disabled="true">' +
                  '<span class="pref-label-group">' +
                    '<span class="pref-label">' + cat.label + '</span>' +
                  '</span>' +
                  '<span class="pref-state" aria-hidden="true">' + stateAlwaysOnLabel + '</span>' +
                '</div>'
              : '<button type="button" class="pref-toggle" data-pref="' + key + '" aria-pressed="' + isOn + '" aria-label="' + cat.label + '" aria-describedby="' + descId + '">' +
                  '<span class="pref-label-group">' +
                    '<span class="pref-label">' + cat.label + '</span>' +
                  '</span>' +
                  '<span class="pref-state" aria-hidden="true">' + stateLabel + '</span>' +
                '</button>') +
          '</div>' +
          '<p id="' + descId + '" class="pref-description">' + cat.description + '</p>' +
        '</div>';
    });
    const lead = '<p class="policy-lead" id="pcz-modal-lead">' + localeStrings.modalLead + '</p>';
    const gpcNotice = hasGPC() ? '<p class="policy-lead pcz-gpc-notice">' + localeStrings.gpcHonoured + '</p>' : '';
    panel.innerHTML =
      '<div class="pcz-panel-head">' +
        '<h2 id="pcz-modal-title">' + localeStrings.modalTitle + '</h2>' +
        '<button type="button" class="pcz-panel-close" id="pcz-close-modal" aria-label="' + localeStrings.closePrefs + '">' +
          '<span aria-hidden="true">&times;</span>' +
        '</button>' +
      '</div>' +
      '<div class="pcz-panel-body">' + lead + gpcNotice +
        '<div class="pref-grid" role="list">' + categoriesHTML + '</div>' +
        '<p><a href="https://dshort.me/go/_location" target="_blank" rel="noopener noreferrer">' + localeStrings.shortLinkLocation + '</a></p>' +
      '</div>' +
      '<div class="pcz-panel-actions">' +
        '<button type="button" id="pcz-save" class="pcz-save-preferences">' + localeStrings.savePrefs + '</button>' +
      '</div>';
    overlay.appendChild(panel);
    return overlay;
  }

  /**
   * Keep keyboard focus out from under the banner. Tabs, footer links and the
   * last link on a page cannot always scroll clear, so move the banner to the
   * other edge of the screen instead.
   */
  function keepFocusClear(banner) {
    const card = banner.querySelector('.pcz-card');
    let atTop = false;
    let timer = 0;
    const covered = function (control) {
      const a = control.getBoundingClientRect();
      const b = card.getBoundingClientRect();
      const across = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      return across > 0 ? Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top)) : 0;
    };
    const dock = function (top) {
      atTop = top;
      if (top) {
        banner.style.setProperty('top', 'max(8px, env(safe-area-inset-top))', 'important');
        banner.style.setProperty('bottom', 'auto', 'important');
      } else {
        banner.style.removeProperty('top');
        banner.style.removeProperty('bottom');
      }
    };
    const check = function () {
      const control = document.activeElement;
      if (!control || control === document.body || banner.contains(control) || !control.matches(':focus-visible')) return;
      if (getComputedStyle(banner).position !== 'fixed') return;
      const before = covered(control);
      if (!before) return;
      dock(!atTop);
      if (covered(control) >= before) dock(!atTop);
    };
    // Look again once scrolling and the banner's own entrance have finished.
    const onFocus = function () {
      requestAnimationFrame(check);
      clearTimeout(timer);
      timer = setTimeout(check, 350);
    };
    document.addEventListener('focusin', onFocus);
    return function () {
      clearTimeout(timer);
      document.removeEventListener('focusin', onFocus);
    };
  }

  const consentView = {
    focusSelector: 'input, button',
    allowModifiedLinks: true,
    observeBanner(banner) {
      const footer = document.querySelector('[data-site-shell-footer]');
      const sizeFooter = () => banner.style.setProperty('--consent-footer-height', Math.ceil(footer.getBoundingClientRect().height) + 'px');
      const footerObserver = footer && typeof ResizeObserver === 'function' ? new ResizeObserver(sizeFooter) : null;
      if (footer) {
        sizeFooter();
        footerObserver?.observe(footer);
      }
      const releaseFocus = keepFocusClear(banner);
      return { disconnect() { footerObserver?.disconnect(); releaseFocus(); } };
    },
    releaseBanner(banner) {
      // A pointer click can leave Page Down inside the mobile card until it
      // detaches. Let the document take over as soon as the choice is made.
      const card = banner.querySelector('.pcz-card');
      if (card) card.style.overscrollBehavior = 'auto';
    },
    bindBannerClose(closeBtn, useEssentialOnly) {
      closeBtn.addEventListener('click', useEssentialOnly);
    },
    dismiss(modal, blocking, localeStrings) {
      closePreferences(modal);
      if (blocking && !loadConsent()) showBanner(localeStrings);
    },
    restoreFocus(modal, returnFocus) {
      const fallback = document.getElementById('pcz-manage');
      const target = returnFocus && returnFocus.isConnected ? returnFocus : fallback;
      if (target && typeof target.focus === 'function') target.focus({ preventScroll: true });
      try { modal.remove(); } catch (err) {}
    },
    prepareLink(link) {
      link.setAttribute('aria-haspopup', 'dialog');
    }
  };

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
      beginDismissal(banner);
      consentView.releaseBanner?.(banner);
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
        existingModal.inert = false;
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
    beginDismissal(modal);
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
      applyConsent(loadConsent()?.categories || getDefaultState());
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
      if (isEmbeddedSameOrigin()) return;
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
