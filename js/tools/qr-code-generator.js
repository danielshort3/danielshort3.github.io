(() => {
  'use strict';

  const $ = (sel) => document.querySelector(sel);

  const form = $('#qrtool-form');
  const dataInput = $('#qrtool-data');
  const urlError = $('#qrtool-url-error');
  const exampleBtn = $('#qrtool-example');
  const clearBtn = $('#qrtool-clear');
  const linkModeSelect = $('#qrtool-link-mode');
  const linkTitleInput = $('#qrtool-link-title');
  const linkedContext = $('[data-qrtool-linked-context]');
  const linkHelp = $('[data-qrtool-link-help]');
  const managedCreate = $('[data-qrtool-managed-create]');
  const createManagedLinkButton = $('[data-qrtool-create-link]');
  const linkStatus = $('[data-qrtool-link-status]');
  const linkAccess = $('[data-qrtool-link-access]');
  const accessTokenInput = $('#qrtool-access-token');
  const designSave = $('[data-qrtool-design-save]');
  const saveDesignButton = $('[data-qrtool-save-design]');
  const designStatus = $('[data-qrtool-design-status]');
  let linkedLink = null;
  let pendingLinkedSlug = '';
  let managedMode = false;
  let linkedLoading = false;
  let linkedRequestId = 0;
  let linkedDesignSaved = '';

  const destinationPickerOpen = document.querySelector('[data-qrtool="destination-picker-open"]');
  const destinationModal = document.querySelector('[data-qrtool="destination-modal"]');
  const destinationModalClose = destinationModal
    ? destinationModal.querySelector('[data-qrtool="destination-modal-close"]')
    : null;
  const destinationSearch = destinationModal
    ? destinationModal.querySelector('[data-qrtool="destination-search"]')
    : null;
  const destinationResults = destinationModal
    ? destinationModal.querySelector('[data-qrtool="destination-results"]')
    : null;

  const shortlinksPickerOpen = document.querySelector('[data-qrtool="shortlinks-picker-open"]');
  const shortlinksModal = document.querySelector('[data-qrtool="shortlinks-modal"]');
  const shortlinksModalClose = shortlinksModal
    ? shortlinksModal.querySelector('[data-qrtool="shortlinks-modal-close"]')
    : null;
  const shortlinksSearch = shortlinksModal
    ? shortlinksModal.querySelector('[data-qrtool="shortlinks-search"]')
    : null;
  const shortlinksResults = shortlinksModal
    ? shortlinksModal.querySelector('[data-qrtool="shortlinks-results"]')
    : null;
  const shortlinksStatusEl = shortlinksModal
    ? shortlinksModal.querySelector('[data-qrtool="shortlinks-status"]')
    : null;

  const canvas = $('#qrtool-canvas');
  const stage = $('#qrtool-stage');
  const emptyOverlay = $('#qrtool-empty');
  const emptyTitle = $('[data-qrtool-empty-title]');
  const emptyDescription = $('[data-qrtool-empty-description]');
  const metaEl = $('#qrtool-meta');
  const technicalDetails = $('[data-qrtool-details]');
  const logoHint = $('[data-qrtool-logo-hint]');
  const qualityEl = $('#qrtool-quality');
  const verifyEl = $('#qrtool-verify');
  const warningsRootEl = $('#qrtool-warnings');
  const warningListEl = $('#qrtool-warning-list');
  const autofixBtn = $('#qrtool-autofix');
  const fixStatusEl = $('#qrtool-fix-status');

  const advancedOptions = document.querySelector('[data-qrtool-advanced-options]');
  const settingsStyleSummary = $('#qrtool-summary-style');
  const settingsExportSummary = $('#qrtool-summary-export');

  const dotStyleSelect = $('#qrtool-dot-style');
  const cornerStyleSelect = $('#qrtool-corner-style');
  const eccSelect = $('#qrtool-ecc');
  const marginInput = $('#qrtool-margin');
  const marginValue = $('#qrtool-margin-value');

  const payloadModeSelect = $('#qrtool-payload-mode');
  const payloadPaneEls = Array.from(document.querySelectorAll('[data-qrtool-payload-pane]'));
  const payloadTextInput = $('#qrtool-payload-text');
  const wifiSsidInput = $('#qrtool-wifi-ssid');
  const wifiAuthSelect = $('#qrtool-wifi-auth');
  const wifiPasswordInput = $('#qrtool-wifi-password');
  const wifiHiddenInput = $('#qrtool-wifi-hidden');
  const vcardFirstInput = $('#qrtool-vcard-first');
  const vcardLastInput = $('#qrtool-vcard-last');
  const vcardOrgInput = $('#qrtool-vcard-org');
  const vcardTitleInput = $('#qrtool-vcard-title');
  const vcardPhoneInput = $('#qrtool-vcard-phone');
  const vcardEmailInput = $('#qrtool-vcard-email');
  const vcardWebsiteInput = $('#qrtool-vcard-website');
  const vcardAddressInput = $('#qrtool-vcard-address');
  const vcardNoteInput = $('#qrtool-vcard-note');
  const payloadPreviewInput = $('#qrtool-payload-preview');
  const payloadCopyBtn = $('#qrtool-payload-copy');
  const basicLogoToggleInput = $('#qrtool-basic-logo-enabled');

  const fgInput = $('#qrtool-fg');
  const bgInput = $('#qrtool-bg');
  const fgLabel = $('#qrtool-fg-label');
  const bgLabel = $('#qrtool-bg-label');
  const transparentInput = $('#qrtool-transparent');

  const logoInput = $('#qrtool-logo');
  const logoRemoveBtn = $('#qrtool-logo-remove');
  const logoPreviewWrap = $('#qrtool-logo-preview-wrap');
  const logoPreview = $('#qrtool-logo-preview');
  const logoSizeInput = $('#qrtool-logo-size');
  const logoSizeValue = $('#qrtool-logo-size-value');
  const logoPaddingInput = $('#qrtool-logo-padding');
  const logoPaddingValue = $('#qrtool-logo-padding-value');
  const logoShapeSelect = $('#qrtool-logo-shape');
  const logoPlateStyleSelect = $('#qrtool-logo-plate-style');
  const logoPlateColorInput = $('#qrtool-logo-plate-color');
  const logoPlateColorLabel = $('#qrtool-logo-plate-color-label');
  const logoBorderStyleSelect = $('#qrtool-logo-border-style');
  const logoBorderSizeInput = $('#qrtool-logo-border-size');
  const logoBorderSizeValue = $('#qrtool-logo-border-size-value');
  const logoBorderColorInput = $('#qrtool-logo-border-color');
  const logoBorderColorLabel = $('#qrtool-logo-border-color-label');

  const centerModeSelect = $('#qrtool-center-mode');
  const centerImageWrap = document.querySelector('[data-qrtool-center="image"]');
  const centerTextWrap = document.querySelector('[data-qrtool-center="text"]');
  const centerTextInput = $('#qrtool-center-text');
  const centerTextClearBtn = document.querySelector('[data-qrtool="center-text-clear"]');
  const centerTextWeightSelect = $('#qrtool-center-text-weight');
  const centerTextColorStyleSelect = $('#qrtool-center-text-color-style');
  const centerTextColorInput = $('#qrtool-center-text-color');
  const centerTextColorLabel = $('#qrtool-center-text-color-label');

  const filenameInput = $('#qrtool-filename');
  const imageSizeSelect = $('#qrtool-image-size');

  const captionEnabledInput = $('#qrtool-caption-enabled');
  const captionTextInput = $('#qrtool-caption-text');
  const captionSizeInput = $('#qrtool-caption-size');
  const captionSizeValue = $('#qrtool-caption-size-value');
  const captionAlignSelect = $('#qrtool-caption-align');
  const captionColorStyleSelect = $('#qrtool-caption-color-style');
  const captionBgStyleSelect = $('#qrtool-caption-bg-style');
  const captionColorInput = $('#qrtool-caption-color');
  const captionColorLabel = $('#qrtool-caption-color-label');
  const captionBgColorInput = $('#qrtool-caption-bg-color');
  const captionBgColorLabel = $('#qrtool-caption-bg-color-label');

  const downloadPngBtn = $('#qrtool-download-png');
  const downloadButton = $('[data-qrtool-download]');
  const formatSelect = $('#qrtool-format');
  const printLayoutSelect = $('#qrtool-print-layout');
  const printSizeSelect = $('#qrtool-print-size');
  const printTestButton = $('[data-qrtool-print-test]');
  const copyPngBtn = $('#qrtool-copy-png');
  const copySvgBtn = $('#qrtool-copy-svg');
  const exportStatusEl = $('#qrtool-export-status');

  const configNameInput = $('#qrtool-config-name');
  const configListSelect = $('#qrtool-config-list');
  const configSaveBtn = $('#qrtool-config-save');
  const configApplyBtn = $('#qrtool-config-apply');
  const configDeleteBtn = $('#qrtool-config-delete');
  const configExportBtn = $('#qrtool-config-export');
  const configImportBtn = $('#qrtool-config-import');
  const configShareBtn = $('#qrtool-config-share');
  const configImportFileInput = $('#qrtool-config-import-file');
  const configStatusEl = $('#qrtool-config-status');

  const templateButtons = Array.from(document.querySelectorAll('.qrtool-template'));

  if (!form || !dataInput || !canvas || !stage) return;

  const TOOL_ID = 'qr-code-generator';
  const QrUtils = window.QrToolUtils || {};
  const encodeConfigToken = typeof QrUtils.encodeConfig === 'function'
    ? QrUtils.encodeConfig
    : (value) => {
      try {
        return btoa(unescape(encodeURIComponent(JSON.stringify(value || {}))))
          .replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
      } catch {
        return '';
      }
    };
  const decodeConfigToken = typeof QrUtils.decodeConfig === 'function'
    ? QrUtils.decodeConfig
    : (token) => {
      try {
        const safe = String(token || '');
        if (!safe) return null;
        const b64 = safe.replace(/-/g, '+').replace(/_/g, '/').padEnd(Math.ceil(safe.length / 4) * 4, '=');
        return JSON.parse(decodeURIComponent(escape(atob(b64))));
      } catch {
        return null;
      }
    };
  const buildWifiPayload = typeof QrUtils.buildWifiPayload === 'function'
    ? QrUtils.buildWifiPayload
    : ({ ssid, password, auth, hidden } = {}) => {
      const esc = (v) => String(v || '')
        .replace(/\\/g, '\\\\')
        .replace(/;/g, '\\;')
        .replace(/,/g, '\\,')
        .replace(/:/g, '\\:');
      const safeSsid = esc(ssid);
      if (!safeSsid) return '';
      const modeRaw = String(auth || 'WPA').trim().toUpperCase();
      const mode = ['WPA', 'WEP', 'NOPASS'].includes(modeRaw) ? modeRaw : 'WPA';
      const open = mode === 'NOPASS';
      const parts = [`WIFI:T:${open ? 'nopass' : mode};S:${safeSsid};`];
      if (!open && password) parts.push(`P:${esc(password)};`);
      if (hidden) parts.push('H:true;');
      parts.push(';');
      return parts.join('');
    };
  const buildVcardPayload = typeof QrUtils.buildVcardPayload === 'function'
    ? QrUtils.buildVcardPayload
    : ({ firstName, lastName, org, title, phone, email, website, address, note } = {}) => {
      const esc = (v) => String(v || '')
        .replace(/\\/g, '\\\\')
        .replace(/\n/g, '\\n')
        .replace(/;/g, '\\;')
        .replace(/,/g, '\\,');
      const fn = [String(firstName || '').trim(), String(lastName || '').trim()].filter(Boolean).join(' ');
      const lines = ['BEGIN:VCARD', 'VERSION:3.0', `N:${esc(lastName)};${esc(firstName)};;;`];
      if (fn) lines.push(`FN:${esc(fn)}`);
      if (org) lines.push(`ORG:${esc(org)}`);
      if (title) lines.push(`TITLE:${esc(title)}`);
      if (phone) lines.push(`TEL;TYPE=CELL:${esc(phone)}`);
      if (email) lines.push(`EMAIL;TYPE=INTERNET:${esc(email)}`);
      if (website) lines.push(`URL:${esc(website)}`);
      if (address) lines.push(`ADR;TYPE=WORK:;;${esc(address)};;;;`);
      if (note) lines.push(`NOTE:${esc(note)}`);
      lines.push('END:VCARD');
      return lines.join('\n');
    };
  const buildZipBytes = typeof QrUtils.buildZip === 'function'
    ? QrUtils.buildZip
    : null;

  const QR_PRESETS_STORAGE_KEY = 'qrtool_presets_v1';
  const QR_LAST_CONFIG_STORAGE_KEY = 'qrtool_last_config_v1';
  const QR_SIGN_IN_DRAFT_KEY = 'qrtool-sign-in';
  const sanitizeConfigSnapshot = (input) => {
    if (!input || typeof input !== 'object' || Array.isArray(input)) return null;
    const safe = { ...input };
    delete safe.wifiPassword;

    const payloadMode = String(safe.payloadMode || '').trim().toLowerCase();
    const data = String(safe.data || '').trim();
    if (payloadMode === 'wifi' || /^WIFI:/i.test(data)) {
      delete safe.data;
    }
    return safe;
  };
  const EXPORT_SIZE_BY_PRESET = Object.freeze({
    sticker: 512,
    web: 1024,
    print: 2048,
    poster: 4096
  });

  const markSessionDirty = () => {
    try {
      document.dispatchEvent(new CustomEvent('tools:session-dirty', { detail: { toolId: TOOL_ID } }));
    } catch {}
  };

  const dispatchValueEvents = (el) => {
    if (!el) return;
    try { el.dispatchEvent(new Event('input', { bubbles: true })); } catch {}
    try { el.dispatchEvent(new Event('change', { bubbles: true })); } catch {}
  };

  const ctx = canvas.getContext('2d', { alpha: true, desynchronized: true });
  if (!ctx) return;

  const tabs = {
    buttons: Array.from(document.querySelectorAll('[data-qrtool-tab]')),
    panels: Array.from(document.querySelectorAll('[data-qrtool-panel]')),
    panelWrap: document.querySelector('[data-qrtool-panel-wrap]'),
  };

  const DEFAULTS = Object.freeze({
    uiMode: 'basic',
    payloadMode: 'url',
    payloadText: '',
    wifiSsid: '',
    wifiAuth: 'WPA',
    wifiPassword: '',
    wifiHidden: false,
    vcardFirst: '',
    vcardLast: '',
    vcardOrg: '',
    vcardTitle: '',
    vcardPhone: '',
    vcardEmail: '',
    vcardWebsite: '',
    vcardAddress: '',
    vcardNote: '',
    data: '',
    dotStyle: 'square',
    cornerStyle: 'square',
    ecc: 'H',
    marginModules: 4,
    fg: '#102C46',
    bg: '#FFFFFF',
    transparent: false,
    centerMode: 'none',
    logoDataUrl: 'img/ui/logo-512.png',
    logoSizePct: 30,
    logoPaddingPct: 6,
    logoShape: 'circle',
    logoPlateStyle: 'auto',
    logoPlateColor: '#FFFFFF',
    logoBorderStyle: 'none',
    logoBorderPct: 5,
    logoBorderColor: '#3095AA',
    centerText: '',
    centerTextWeight: '700',
    centerTextColorStyle: 'auto',
    centerTextColor: '#3095AA',
    captionEnabled: false,
    captionText: '',
    captionSizePct: 5,
    captionAlign: 'center',
    captionColorStyle: 'auto',
    captionColor: '#3095AA',
    captionBgStyle: 'auto',
    captionBgColor: '#131B22',
  });

  const TEMPLATES = Object.freeze({
    'minimal-light': {
      dotStyle: 'square',
      cornerStyle: 'square',
      ecc: 'M',
      fg: '#0B0F14',
      bg: '#FFFFFF',
      transparent: false,
    },
    'modern-navy': {
      dotStyle: 'rounded',
      cornerStyle: 'rounded',
      ecc: 'M',
      fg: '#0B2D4A',
      bg: '#F5F7FA',
      transparent: false,
    },
    'rounded-teal': {
      dotStyle: 'rounded',
      cornerStyle: 'extra-rounded',
      ecc: 'M',
      fg: '#0F6D77',
      bg: '#FFFFFF',
      transparent: false,
    },
    'bold-black': {
      dotStyle: 'square',
      cornerStyle: 'square',
      ecc: 'Q',
      fg: '#000000',
      bg: '#FFFFFF',
      transparent: false,
    },
    'high-contrast': {
      dotStyle: 'square',
      cornerStyle: 'square',
      ecc: 'H',
      fg: '#000000',
      bg: '#FFFFFF',
      transparent: false,
    },
    'dark-premium': {
      dotStyle: 'rounded',
      cornerStyle: 'rounded',
      ecc: 'H',
      fg: '#EAF2FF',
      bg: '#091F3B',
      transparent: false,
    },
  });

  const state = {
    ...DEFAULTS,
    logoImage: null,
    qr: null,
    moduleCount: 0,
    darkModules: null,
    warnings: [],
    verification: { tone: '', text: '' },
  };

  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const toInt = (value, fallback) => {
    const parsed = parseInt(value, 10);
    return Number.isFinite(parsed) ? parsed : fallback;
  };

  const normalizeHex = (hex) => {
    if (!hex) return '#000000';
    const v = hex.trim().toUpperCase();
    if (/^#[0-9A-F]{6}$/.test(v)) return v;
    if (/^#[0-9A-F]{3}$/.test(v)) {
      return `#${v[1]}${v[1]}${v[2]}${v[2]}${v[3]}${v[3]}`;
    }
    return '#000000';
  };

  const hexToRgb = (hex) => {
    const v = normalizeHex(hex).slice(1);
    return {
      r: parseInt(v.slice(0, 2), 16),
      g: parseInt(v.slice(2, 4), 16),
      b: parseInt(v.slice(4, 6), 16),
    };
  };

  const rgbToCss = ({ r, g, b }) => `rgb(${r} ${g} ${b})`;

  const rgbToHex = ({ r, g, b }) => `#${[r, g, b]
    .map((v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0'))
    .join('')
    .toUpperCase()}`;

  const mixRgb = (a, b, t) => ({
    r: Math.round(a.r + (b.r - a.r) * t),
    g: Math.round(a.g + (b.g - a.g) * t),
    b: Math.round(a.b + (b.b - a.b) * t),
  });

  const srgbToLinear = (c) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };

  const relativeLuminance = (rgb) => {
    const r = srgbToLinear(rgb.r);
    const g = srgbToLinear(rgb.g);
    const b = srgbToLinear(rgb.b);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };

  const contrastRatio = (fg, bg) => {
    const l1 = relativeLuminance(fg);
    const l2 = relativeLuminance(bg);
    const hi = Math.max(l1, l2);
    const lo = Math.min(l1, l2);
    return (hi + 0.05) / (lo + 0.05);
  };

  const debounce = (fn, waitMs) => {
    let t = 0;
    return (...args) => {
      window.clearTimeout(t);
      t = window.setTimeout(() => fn(...args), waitMs);
    };
  };

  const fileNameSafe = (name) => (name || 'qr-code')
    .trim()
    .replace(/\s+/g, '-')
    .replace(/[^a-z0-9._-]+/gi, '')
    .replace(/^-+|-+$/g, '')
    .slice(0, 80) || 'qr-code';

  const downloadBlob = (blob, filename) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  const setStatus = (el, msg, tone) => {
    if (!el) return;
    el.textContent = msg || '';
    if (tone) el.dataset.tone = tone;
    else delete el.dataset.tone;
  };

  const setInlineStatus = (el, msg, tone) => {
    setStatus(el, msg, tone);
    if (!el) return;
    el.hidden = !msg;
  };

  const DESTINATIONS_MANIFEST_PATH = 'dist/shortlinks-destinations.json';
  const FALLBACK_DESTINATIONS = [
    { path: '/', label: 'Home', group: 'Pages' },
    { path: '/portfolio', label: 'Portfolio', group: 'Portfolio' },
    { path: '/contact', label: 'Contact', group: 'Pages' },
    { path: '/tools', label: 'Tools', group: 'Tools' },
  ];

  let destinationsManifest = null;
  let destinationModalPrevFocus = null;

  const SHORTLINKS_TOKEN_STORAGE_KEY = 'shortlinks_admin_token';

  let shortlinksManifest = null;
  let shortlinksModalPrevFocus = null;

  const getStorage = (preferLocal) => {
    const candidate = preferLocal ? window.localStorage : window.sessionStorage;
    try {
      if (!candidate) return null;
      const key = '__qrtool_storage_test__';
      candidate.setItem(key, '1');
      candidate.removeItem(key);
      return candidate;
    } catch {
      return null;
    }
  };

  const storage = getStorage(true) || getStorage(false);

  const updateShortlinksPickerVisibility = () => {
    if (!shortlinksPickerOpen) return;
    shortlinksPickerOpen.hidden = false;
  };

  const getCanonicalSiteOrigin = () => {
    const origin = destinationsManifest && destinationsManifest.origin ? String(destinationsManifest.origin) : '';
    return origin || 'https://www.danielshort.me';
  };

  const joinOriginAndPath = (origin, pathname) => {
    const base = String(origin || '').replace(/\/+$/g, '');
    const path = String(pathname || '');
    if (!base) return path;
    if (!path) return base;
    if (path.startsWith('/')) return `${base}${path}`;
    return `${base}/${path}`;
  };

  const getPayloadMode = () => {
    const mode = payloadModeSelect ? String(payloadModeSelect.value || '').trim().toLowerCase() : DEFAULTS.payloadMode;
    return ['url', 'text', 'wifi', 'vcard'].includes(mode) ? mode : DEFAULTS.payloadMode;
  };

  const setPayloadMode = (mode, { dispatch = false } = {}) => {
    if (!payloadModeSelect) return;
    const safe = ['url', 'text', 'wifi', 'vcard'].includes(String(mode || '').toLowerCase())
      ? String(mode).toLowerCase()
      : DEFAULTS.payloadMode;
    if (payloadModeSelect.value !== safe) payloadModeSelect.value = safe;
    payloadPaneEls.forEach((pane) => {
      const paneMode = String(pane.dataset.qrtoolPayloadPane || '').trim().toLowerCase();
      pane.hidden = paneMode !== safe;
    });
    if (dispatch) dispatchValueEvents(payloadModeSelect);
  };

  const getPayloadFromControls = () => {
    const mode = getPayloadMode();
    if (mode === 'text') return String(payloadTextInput?.value || '');
    if (mode === 'wifi') {
      return buildWifiPayload({
        ssid: wifiSsidInput?.value || '',
        password: wifiPasswordInput?.value || '',
        auth: wifiAuthSelect?.value || 'WPA',
        hidden: !!wifiHiddenInput?.checked,
      });
    }
    if (mode === 'vcard') {
      return buildVcardPayload({
        firstName: vcardFirstInput?.value || '',
        lastName: vcardLastInput?.value || '',
        org: vcardOrgInput?.value || '',
        title: vcardTitleInput?.value || '',
        phone: vcardPhoneInput?.value || '',
        email: vcardEmailInput?.value || '',
        website: vcardWebsiteInput?.value || '',
        address: vcardAddressInput?.value || '',
        note: vcardNoteInput?.value || '',
      });
    }
    if (managedMode) {
      return !linkedLoading && linkedLink
        ? window.ShortLinksClient?.publicUrl(linkedLink.slug, { qr: true, placement: selectedPlacement()?.id }) || ''
        : '';
    }
    return String(dataInput?.value || '');
  };

  const selectedPlacement = () => {
    if (!linkedLink) return null;
    const params = new URL(window.location.href).searchParams;
    if (params.get('link') !== linkedLink.slug) return null;
    return linkedLink.placements?.find(item => item.id === params.get('placement')) || null;
  };

  const applyDataValue = (value, { forceUrlMode = true } = {}) => {
    if (!dataInput) return;
    if (managedMode && linkedLink) return;
    if (forceUrlMode) setPayloadMode('url');
    dataInput.value = value;
    let dispatched = false;
    try {
      dataInput.dispatchEvent(new Event('input', { bubbles: true }));
      dispatched = true;
    } catch {}
    try { dataInput.dispatchEvent(new Event('change', { bubbles: true })); } catch {}
    if (!dispatched) {
      readStateFromControls();
      scheduleRender();
    }
  };

  const syncModalOpenState = () => {
    if (!document || !document.body) return;
    if (!document.querySelector('.modal.active')) {
      document.body.classList.remove('modal-open');
    }
  };

  const closeDestinationPicker = () => {
    if (!destinationModal) return;
    destinationModal.classList.remove('active');
    destinationModal.setAttribute('aria-hidden', 'true');
    syncModalOpenState();
    if (destinationSearch) destinationSearch.value = '';
    if (destinationResults) destinationResults.replaceChildren();
    if (destinationModalPrevFocus && document.contains(destinationModalPrevFocus)) {
      destinationModalPrevFocus.focus();
    }
    destinationModalPrevFocus = null;
  };

  const loadDestinationsManifest = async () => {
    if (destinationsManifest) return destinationsManifest;
    const fallback = { origin: 'https://www.danielshort.me', pages: FALLBACK_DESTINATIONS };
    try {
      const resp = await fetch(DESTINATIONS_MANIFEST_PATH, { method: 'GET', cache: 'no-store' });
      if (!resp.ok) throw new Error(`Manifest request failed (${resp.status})`);
      const data = await resp.json().catch(() => null);
      if (!data || typeof data !== 'object' || !Array.isArray(data.pages)) throw new Error('Invalid manifest');
      destinationsManifest = data;
      return destinationsManifest;
    } catch {
      destinationsManifest = fallback;
      return destinationsManifest;
    }
  };

  const getDestinationQuery = () => {
    if (!destinationSearch) return '';
    return String(destinationSearch.value || '').trim().toLowerCase();
  };

  const getFilteredDestinations = () => {
    const manifest = destinationsManifest;
    if (!manifest || !Array.isArray(manifest.pages)) return [];
    const query = getDestinationQuery();
    const pages = manifest.pages.filter(item => item && typeof item.path === 'string' && typeof item.label === 'string');
    if (!query) return pages;
    return pages.filter(item => {
      const hay = `${item.label} ${item.path}`.toLowerCase();
      return hay.includes(query);
    });
  };

  const renderDestinations = () => {
    if (!destinationResults) return;
    destinationResults.replaceChildren();

    const pages = getFilteredDestinations();
    const query = getDestinationQuery();
    if (!pages.length) {
      const empty = document.createElement('p');
      empty.className = 'shortlinks-picker-empty';
      empty.textContent = query ? `No matches for "${query}".` : 'No destinations found.';
      destinationResults.appendChild(empty);
      return;
    }

    const groupOrder = ['Pages', 'Tools', 'Portfolio', 'Demos'];
    const grouped = new Map();
    pages.forEach(item => {
      const group = item.group && groupOrder.includes(item.group) ? item.group : 'Pages';
      if (!grouped.has(group)) grouped.set(group, []);
      grouped.get(group).push(item);
    });

    groupOrder.forEach(group => {
      const items = grouped.get(group);
      if (!items || !items.length) return;

      const section = document.createElement('section');
      section.className = 'shortlinks-picker-group';

      const title = document.createElement('h4');
      title.className = 'shortlinks-picker-group-title';
      title.textContent = group;
      section.appendChild(title);

      const list = document.createElement('div');
      list.className = 'shortlinks-picker-group-list';

      items.forEach(item => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'shortlinks-picker-item';

        const label = document.createElement('span');
        label.className = 'shortlinks-picker-item-label';
        label.textContent = item.label || item.path;

        const pathCode = document.createElement('code');
        pathCode.className = 'shortlinks-picker-item-path';
        pathCode.textContent = item.path;

        button.appendChild(label);
        button.appendChild(pathCode);

        button.addEventListener('click', () => {
          const origin = getCanonicalSiteOrigin();
          applyDataValue(joinOriginAndPath(origin, item.path));
          closeDestinationPicker();
          dataInput.focus();
          dataInput.setSelectionRange(dataInput.value.length, dataInput.value.length);
        });

        list.appendChild(button);
      });

      section.appendChild(list);
      destinationResults.appendChild(section);
    });
  };

  const openDestinationPicker = async () => {
    if (!destinationModal) return;
    destinationModalPrevFocus = document.activeElement;
    destinationModal.classList.add('active');
    destinationModal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');

    await loadDestinationsManifest();
    renderDestinations();

    if (destinationSearch) destinationSearch.focus({ preventScroll: true });
  };

  const closeShortlinksPicker = () => {
    if (!shortlinksModal) return;
    shortlinksModal.classList.remove('active');
    shortlinksModal.setAttribute('aria-hidden', 'true');
    syncModalOpenState();
    if (shortlinksSearch) shortlinksSearch.value = '';
    if (shortlinksResults) shortlinksResults.replaceChildren();
    setStatus(shortlinksStatusEl, '');
    if (shortlinksModalPrevFocus && document.contains(shortlinksModalPrevFocus)) {
      shortlinksModalPrevFocus.focus();
    }
    shortlinksModalPrevFocus = null;
  };

  const loadShortlinksManifest = async () => {
    if (!window.ShortLinksClient) throw new Error('Link management is unavailable. Reload this page to try again.');
    const data = await window.ShortLinksClient.list();
    shortlinksManifest = data;
    return shortlinksManifest;
  };

  const getShortlinksQuery = () => {
    if (!shortlinksSearch) return '';
    return String(shortlinksSearch.value || '').trim().toLowerCase();
  };

  const getActiveShortlinks = (links) => {
    const nowSeconds = Math.floor(Date.now() / 1000);
    return (Array.isArray(links) ? links : [])
      .filter(link => link && typeof link.slug === 'string' && link.slug.trim())
      .filter(link => !link.disabled)
      .filter(link => {
        const expiresAt = Number.isFinite(Number(link.expiresAt)) ? Number(link.expiresAt) : 0;
        return !expiresAt || expiresAt > nowSeconds;
      });
  };

  const renderShortlinks = () => {
    if (!shortlinksResults) return;
    shortlinksResults.replaceChildren();

    const manifest = shortlinksManifest;
    const hasManifest = !!(manifest && Array.isArray(manifest.links));
    const links = manifest && Array.isArray(manifest.links) ? manifest.links : [];

    const query = getShortlinksQuery();
    const active = getActiveShortlinks(links);
    const filtered = query
      ? active.filter(link => `${link.slug} ${link.destination || ''}`.toLowerCase().includes(query))
      : active;

    if (!filtered.length) {
      const empty = document.createElement('p');
      empty.className = 'shortlinks-picker-empty';
      empty.textContent = query ? `No matches for "${query}".` : 'No active short links found.';
      shortlinksResults.appendChild(empty);
      if (hasManifest) setStatus(shortlinksStatusEl, '');
      return;
    }

    const section = document.createElement('section');
    section.className = 'shortlinks-picker-group';

    const title = document.createElement('h4');
    title.className = 'shortlinks-picker-group-title';
    title.textContent = 'Short Links';
    section.appendChild(title);

    const list = document.createElement('div');
    list.className = 'shortlinks-picker-group-list';

    filtered
      .slice()
      .sort((a, b) => String(a.slug || '').localeCompare(String(b.slug || '')))
      .forEach(link => {
        const slug = String(link.slug || '').trim();
        if (!slug) return;

        const path = window.ShortLinksClient.publicUrl(slug);
        const destination = typeof link.destination === 'string' ? link.destination.trim() : '';

        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'shortlinks-picker-item';
        if (destination) button.title = destination;

        const label = document.createElement('span');
        label.className = 'shortlinks-picker-item-label';
        label.textContent = link.label || slug;

        const pathCode = document.createElement('code');
        pathCode.className = 'shortlinks-picker-item-path';
        pathCode.textContent = path;

        button.appendChild(label);
        button.appendChild(pathCode);

        button.addEventListener('click', () => {
          closeShortlinksPicker();
          loadLinkedLink(slug);
        });

        list.appendChild(button);
      });

    section.appendChild(list);
    shortlinksResults.appendChild(section);
    setStatus(shortlinksStatusEl, `Showing ${filtered.length} active short links.`, '');
  };

  const openShortlinksPicker = async () => {
    if (!shortlinksModal) return;
    shortlinksModalPrevFocus = document.activeElement;
    shortlinksModal.classList.add('active');
    shortlinksModal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');

    setStatus(shortlinksStatusEl, 'Loading short links…');
    if (shortlinksResults) shortlinksResults.replaceChildren();

    try {
      await loadShortlinksManifest();
      renderShortlinks();
    } catch (err) {
      showLinkError(err, shortlinksStatusEl);
    }

    if (shortlinksSearch) shortlinksSearch.focus({ preventScroll: true });
  };

  const getVisibleTabButtons = () => tabs.buttons.filter(button => !button.hidden);

  // Keep a single canvas and a single set of download actions across all views.
  const placePreview = (view) => {
    const card = $('.qrtool-preview-card');
    if (!card) return;
    const inline = view === 'generate' && window.matchMedia('(max-width: 1000px)').matches;
    const parent = inline ? $('[data-qrtool-inline-preview]') : $('.qrtool-workspace');
    if (card.parentElement !== parent) parent.appendChild(card);
    if (view === 'export') {
      const target = $('[data-qrtool-download-preview]');
      if (stage.parentElement !== target) target.append(stage, qualityEl);
    } else if (stage.parentElement !== card) {
      const info = $('.qrtool-preview-info');
      card.insertBefore(stage, info);
      info.prepend(qualityEl);
    }
  };

  const activateTab = (name, shouldFocus = false) => {
    if (!tabs.buttons.length || !tabs.panels.length) return;
    const visibleButtons = getVisibleTabButtons();
    if (!visibleButtons.length) return;
    const requestedName = { content: 'generate', style: 'customize', templates: 'customize', logo: 'customize' }[name] || name;
    const safeName = visibleButtons.some(button => button.dataset.qrtoolTab === requestedName)
      ? requestedName
      : visibleButtons[0].dataset.qrtoolTab;
    tabs.buttons.forEach((button) => {
      const selected = !button.hidden && button.dataset.qrtoolTab === safeName;
      button.setAttribute('aria-selected', selected ? 'true' : 'false');
      button.tabIndex = selected ? 0 : -1;
    });
    tabs.panels.forEach((panel) => {
      panel.hidden = panel.dataset.qrtoolPanel !== safeName;
    });
    const previous = document.body.dataset.qrtoolView;
    document.body.dataset.qrtoolView = safeName;
    const exportView = safeName === 'export';
    if (exportView && previous && previous !== 'export') document.body.dataset.qrtoolReturnTab = previous;
    placePreview(safeName);
    if (shouldFocus && window.history?.replaceState) {
      const url = new URL(window.location.href);
      url.hash = safeName === 'generate' ? 'content' : safeName;
      window.history.replaceState(window.history.state, '', url);
    }
    if (name === 'templates' || name === 'logo') {
      const disclosure = $(`#qrtool-panel-${name}`);
      if (disclosure) disclosure.open = true;
    }
    if (tabs.panelWrap) tabs.panelWrap.scrollTop = 0;
    if (shouldFocus) {
      const activeButton = visibleButtons.find(button => button.dataset.qrtoolTab === safeName);
      const target = exportView ? $('#qrtool-download-heading') || activeButton : activeButton;
      if (target) target.focus();
    }
  };

  const initTabs = () => {
    if (!tabs.buttons.length || !tabs.panels.length) return;
    const visibleButtons = getVisibleTabButtons();
    if (!visibleButtons.length) return;
    const defaultTab = visibleButtons.find(button => button.getAttribute('aria-selected') === 'true')?.dataset.qrtoolTab
      || visibleButtons[0].dataset.qrtoolTab;
    const hash = window.location && window.location.hash
      ? window.location.hash.replace('#', '')
      : '';
    const initial = ['content', 'style', 'templates', 'logo'].includes(hash)
      || visibleButtons.some(button => button.dataset.qrtoolTab === hash) ? hash : defaultTab;
    activateTab(initial);
    tabs.buttons.forEach((button) => {
      button.addEventListener('click', () => activateTab(button.dataset.qrtoolTab, true));
      button.addEventListener('keydown', (event) => {
        const activeTabs = getVisibleTabButtons();
        const currentIndex = activeTabs.findIndex(tab => tab === button);
        if (currentIndex === -1 || !activeTabs.length) return;
        if (event.key === 'ArrowRight') {
          event.preventDefault();
          const next = (currentIndex + 1) % activeTabs.length;
          activateTab(activeTabs[next].dataset.qrtoolTab, true);
        } else if (event.key === 'ArrowLeft') {
          event.preventDefault();
          const prev = (currentIndex - 1 + activeTabs.length) % activeTabs.length;
          activateTab(activeTabs[prev].dataset.qrtoolTab, true);
        } else if (event.key === 'Home') {
          event.preventDefault();
          activateTab(activeTabs[0].dataset.qrtoolTab, true);
        } else if (event.key === 'End') {
          event.preventDefault();
          activateTab(activeTabs[activeTabs.length - 1].dataset.qrtoolTab, true);
        }
      });
    });
  };

  const setUiMode = (mode, { markDirty: shouldMarkDirty = false } = {}) => {
    const safeMode = mode === 'advanced' ? 'advanced' : 'basic';
    state.uiMode = safeMode;
    if (document?.body) document.body.dataset.qrtoolUiMode = safeMode;
    if (advancedOptions) advancedOptions.open = safeMode === 'advanced';
    if (shouldMarkDirty) markSessionDirty();
  };

  const setVerification = (text, tone = '') => {
    state.verification = { text: text || '', tone: tone || '' };
    qualityEl.hidden = !text;
    verifyEl.textContent = text;
    if (tone) verifyEl.dataset.tone = tone;
    else delete verifyEl.dataset.tone;
  };

  const setWarnings = (warnings) => {
    const items = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
    state.warnings = items;
    if (warningsRootEl) warningsRootEl.hidden = items.length === 0;
    if (warningListEl) {
      warningListEl.replaceChildren();
      items.forEach((item) => {
        const li = document.createElement('li');
        li.className = 'qrtool-warning-item';
        li.dataset.level = item.level || 'info';
        li.textContent = String(item.text || '');
        warningListEl.appendChild(li);
      });
    }
  };

  const setWarning = (text) => {
    const msg = String(text || '').trim();
    setWarnings(msg ? [{ level: 'info', text: msg }] : []);
  };

  const tryOpenNativeColorPicker = (input) => {
    if (!input || input.disabled) return false;
    try {
      if (typeof input.showPicker === 'function') {
        input.showPicker();
        return true;
      }
    } catch {}
    return false;
  };

  const openColorPicker = (input) => {
    if (!input || input.disabled) return false;
    if (tryOpenNativeColorPicker(input)) return true;
    try {
      input.click();
      return true;
    } catch {
      return false;
    }
  };

  const initColorControl = ({ input, chipEl, label, enable } = {}) => {
    if (!input || !chipEl) return;

    const open = () => {
      if (typeof enable === 'function') enable();
      if (!input.disabled) {
        openColorPicker(input);
        return;
      }
      setInlineStatus(fixStatusEl, `${label || 'Color'} is locked. Choose "Custom" to edit.`, 'warning');
      window.setTimeout(() => setInlineStatus(fixStatusEl, ''), 2400);
    };

    chipEl.setAttribute('role', 'button');
    chipEl.tabIndex = 0;
    chipEl.title = 'Click to choose a color';

    chipEl.addEventListener('click', open);
    chipEl.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      open();
    });

    input.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      if (typeof enable === 'function') enable();
    });
    input.addEventListener('click', () => {
      if (typeof enable === 'function') enable();
    });
  };

  const isFinderArea = (row, col, size) => {
    const top = row < 7;
    const left = col < 7;
    const right = col >= size - 7;
    const bottom = row >= size - 7;
    return (top && left) || (top && right) || (bottom && left);
  };

  const pathRoundedRect = (targetCtx, x, y, w, h, r) => {
    const radius = clamp(r, 0, Math.min(w, h) / 2);
    if (!radius) {
      targetCtx.rect(x, y, w, h);
      return;
    }
    const xr = x + w;
    const yb = y + h;
    targetCtx.moveTo(x + radius, y);
    targetCtx.arcTo(xr, y, xr, yb, radius);
    targetCtx.arcTo(xr, yb, x, yb, radius);
    targetCtx.arcTo(x, yb, x, y, radius);
    targetCtx.arcTo(x, y, xr, y, radius);
    targetCtx.closePath();
  };

  const pointInRoundedRect = (x, y, rectX, rectY, rectW, rectH, r) => {
    if (x < rectX || x > rectX + rectW || y < rectY || y > rectY + rectH) return false;
    const radius = clamp(r, 0, Math.min(rectW, rectH) / 2);
    if (!radius) return true;

    const innerX0 = rectX + radius;
    const innerX1 = rectX + rectW - radius;
    const innerY0 = rectY + radius;
    const innerY1 = rectY + rectH - radius;

    if (x >= innerX0 && x <= innerX1) return true;
    if (y >= innerY0 && y <= innerY1) return true;

    const cx = x < innerX0 ? innerX0 : innerX1;
    const cy = y < innerY0 ? innerY0 : innerY1;
    const dx = x - cx;
    const dy = y - cy;
    return dx * dx + dy * dy <= radius * radius;
  };

  const pointInCircle = (x, y, cx, cy, r) => {
    const dx = x - cx;
    const dy = y - cy;
    return dx * dx + dy * dy <= r * r;
  };

  const drawFinderPattern = (targetCtx, x, y, moduleSize, cornerStyle, fgCss, bgCss) => {
    const outer = moduleSize * 7;
    const mid = moduleSize * 5;
    const inner = moduleSize * 3;

    let outerRadius = 0;
    if (cornerStyle === 'rounded') outerRadius = moduleSize * 2.1;
    if (cornerStyle === 'extra-rounded') outerRadius = moduleSize * 3;
    outerRadius = clamp(outerRadius, 0, outer / 2);

    const innerRadius = clamp(outerRadius * 0.65, 0, inner / 2);
    const midRadius = clamp(outerRadius * 0.75, 0, mid / 2);

    targetCtx.fillStyle = fgCss;
    targetCtx.beginPath();
    pathRoundedRect(targetCtx, x, y, outer, outer, outerRadius);
    targetCtx.fill();

    targetCtx.fillStyle = bgCss;
    targetCtx.beginPath();
    pathRoundedRect(targetCtx, x + moduleSize, y + moduleSize, mid, mid, midRadius);
    targetCtx.fill();

    targetCtx.fillStyle = fgCss;
    targetCtx.beginPath();
    pathRoundedRect(targetCtx, x + moduleSize * 2, y + moduleSize * 2, inner, inner, innerRadius);
    targetCtx.fill();
  };

  const computeLogoBox = (moduleCount, logoSizePct, logoPaddingPct) => {
    const sizeModules = clamp(Math.round((moduleCount * logoSizePct) / 100), 6, Math.floor(moduleCount * 0.3));
    const sizeAligned = (sizeModules % 2 === moduleCount % 2) ? sizeModules : sizeModules + 1;
    const paddingModules = clamp(Math.round((sizeAligned * logoPaddingPct) / 100), 1, 10);
    const boxModules = sizeAligned + paddingModules * 2;
    return { sizeModules: sizeAligned, paddingModules, boxModules };
  };

  const FONT_STACK = "'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";
  const CENTER_TEXT_LINE_HEIGHT = 1.12;
  const CAPTION_TEXT_LINE_HEIGHT = 1.22;
  const CAPTION_MAX_LINES = 3;
  const CENTER_TEXT_MAX_LINES = 3;

  let measureCtx = null;
  const getMeasureCtx = () => {
    if (measureCtx) return measureCtx;
    try {
      const c = document.createElement('canvas');
      measureCtx = c.getContext('2d');
      return measureCtx;
    } catch {
      return null;
    }
  };

  const normalizeFontWeight = (value, fallback) => {
    const v = String(value || '').trim();
    if (['500', '600', '700'].includes(v)) return v;
    return fallback || '600';
  };

  const splitLines = (value, maxLines) => {
    const raw = String(value || '').replace(/\r/g, '');
    const lines = raw
      .split('\n')
      .map(line => line.trim())
      .filter(Boolean);
    if (!lines.length) return [];
    if (Number.isFinite(Number(maxLines)) && maxLines > 0) return lines.slice(0, maxLines);
    return lines;
  };

  const wrapText = (ctx, text, maxWidthPx, { weight, fontPx, maxLines } = {}) => {
    const clean = String(text || '').replace(/\r/g, '').trim();
    if (!clean) return [];

    const paragraphs = clean.split('\n').map(p => p.trim()).filter(Boolean);
    const lines = [];
    const safeMax = Number.isFinite(Number(maxLines)) && maxLines > 0 ? Math.floor(maxLines) : 0;
    const maxWidth = Math.max(1, maxWidthPx || 1);

    const setFont = () => {
      if (!ctx) return;
      const w = normalizeFontWeight(weight, '600');
      const size = Math.max(8, Number.isFinite(Number(fontPx)) ? Number(fontPx) : 14);
      ctx.font = `${w} ${size}px ${FONT_STACK}`;
    };

    setFont();

    const pushLine = (line) => {
      if (!line) return;
      lines.push(line);
      if (safeMax && lines.length >= safeMax) return true;
      return false;
    };

    const measure = (candidate) => {
      if (!ctx) return String(candidate || '').length * 8;
      return ctx.measureText(candidate).width;
    };

    for (const paragraph of paragraphs) {
      const words = paragraph.split(/\s+/g).filter(Boolean);
      let current = '';
      for (const word of words) {
        const next = current ? `${current} ${word}` : word;
        if (!current) {
          current = word;
          continue;
        }
        if (measure(next) <= maxWidth) {
          current = next;
          continue;
        }
        if (pushLine(current)) return lines;
        current = word;
      }
      if (current) {
        if (pushLine(current)) return lines;
      }
    }

    return lines;
  };

  const fitTextInBox = (lines, maxWidthPx, maxHeightPx, { weight, lineHeightFactor } = {}) => {
    const ctx = getMeasureCtx();
    const safeLines = Array.isArray(lines) ? lines.filter(Boolean).slice(0, CENTER_TEXT_MAX_LINES) : [];
    if (!safeLines.length) return null;

    const maxWidth = Math.max(1, maxWidthPx || 1);
    const maxHeight = Math.max(1, maxHeightPx || 1);
    const lh = Number.isFinite(Number(lineHeightFactor)) ? Number(lineHeightFactor) : CENTER_TEXT_LINE_HEIGHT;

    let fontPx = Math.max(10, Math.floor(maxHeight / (safeLines.length * lh)));
    fontPx = Math.min(fontPx, Math.floor(maxHeight));

    const measureAt = (size) => {
      if (!ctx) return safeLines.map(line => String(line).length * size * 0.6);
      ctx.font = `${normalizeFontWeight(weight, '700')} ${size}px ${FONT_STACK}`;
      return safeLines.map(line => ctx.measureText(line).width);
    };

    let widths = measureAt(fontPx);
    let widest = Math.max(...widths, 1);
    if (widest > maxWidth) {
      fontPx = Math.floor(fontPx * (maxWidth / widest));
      widths = measureAt(fontPx);
      widest = Math.max(...widths, 1);
    }

    const totalHeight = safeLines.length * fontPx * lh;
    if (totalHeight > maxHeight) {
      fontPx = Math.floor(fontPx * (maxHeight / totalHeight));
    }

    fontPx = clamp(fontPx, 8, Math.floor(maxHeight));
    return {
      lines: safeLines,
      fontPx,
      lineHeightPx: fontPx * lh,
      maxWidthPx: widest,
    };
  };

  const buildCaptionLayout = (sizePx, options) => {
    const enabled = !!(options && options.captionEnabled);
    const text = options && typeof options.captionText === 'string' ? options.captionText : '';
    if (!enabled || !String(text || '').trim()) return { enabled: false, bandPx: 0 };

    const fontPct = clamp(toInt(options.captionSizePct, DEFAULTS.captionSizePct), 3, 10);
    let fontPx = clamp(Math.round((sizePx * fontPct) / 100), 10, Math.floor(sizePx / 6));
    const ctx = getMeasureCtx();
    const weight = normalizeFontWeight(options.captionWeight, '600');

    const layoutForSize = (candidatePx) => {
      const padX = Math.round(candidatePx * 0.9);
      const padY = Math.round(candidatePx * 0.75);
      const maxWidth = Math.max(1, sizePx - padX * 2);
      const lines = wrapText(ctx, text, maxWidth, { weight, fontPx: candidatePx, maxLines: CAPTION_MAX_LINES });
      const lineHeight = candidatePx * CAPTION_TEXT_LINE_HEIGHT;
      const band = Math.round(lines.length * lineHeight + padY * 2);
      return {
        enabled: lines.length > 0,
        lines,
        fontPx: candidatePx,
        lineHeightPx: lineHeight,
        padX,
        padY,
        bandPx: band,
      };
    };

    let layout = layoutForSize(fontPx);
    const maxBand = Math.floor(sizePx * 0.38);
    if (layout.bandPx > maxBand && layout.bandPx > 0) {
      const scale = maxBand / layout.bandPx;
      fontPx = clamp(Math.floor(fontPx * scale), 8, fontPx);
      layout = layoutForSize(fontPx);
      if (layout.bandPx > maxBand && layout.bandPx > 0) {
        layout.bandPx = maxBand;
      }
    }

    if (layout.bandPx >= sizePx) {
      layout.bandPx = Math.max(0, sizePx - 32);
    }

    return layout;
  };

  const renderQrToCanvas = (targetCanvas, qrData, options) => {
    const { darkModules, moduleCount } = qrData;
    const stageRect = stage.getBoundingClientRect();
    const targetRect = targetCanvas === canvas ? stageRect : { width: targetCanvas.width, height: targetCanvas.height };
    const dpr = targetCanvas === canvas ? Math.min(2, window.devicePixelRatio || 1) : 1;

    const targetCtx = targetCanvas.getContext('2d', { alpha: true, desynchronized: true });
    if (!targetCtx) return;

    const qrSizePx = Math.max(240, Math.round(Math.min(targetRect.width, targetRect.height) * dpr));
    const captionLayout = buildCaptionLayout(qrSizePx, options);
    const captionBandPx = captionLayout.enabled ? clamp(toInt(captionLayout.bandPx, 0), 0, qrSizePx) : 0;
    const totalHeightPx = qrSizePx + captionBandPx;

    if (targetCanvas.width !== qrSizePx || targetCanvas.height !== totalHeightPx) {
      targetCanvas.width = qrSizePx;
      targetCanvas.height = totalHeightPx;
    }

    if (targetCanvas === canvas && stage) {
      const ratio = captionBandPx ? qrSizePx / totalHeightPx : 1;
      stage.style.setProperty('--qrtool-stage-ratio', ratio.toFixed(4));
    }

    const qrRegionPx = qrSizePx;

    const quiet = clamp(options.marginModules, 2, 10);
    const totalModules = moduleCount + quiet * 2;
    const moduleSize = Math.max(1, Math.floor(qrRegionPx / totalModules));
    const codeSize = moduleSize * totalModules;
    const regionOffsetInner = Math.floor((qrRegionPx - codeSize) / 2);
    const offsetX = regionOffsetInner;
    const offsetY = regionOffsetInner;
    const qrOriginX = offsetX + quiet * moduleSize;
    const qrOriginY = offsetY + quiet * moduleSize;

    const fgRgb = hexToRgb(options.fg);
    const bgRgb = hexToRgb(options.bg);
    const fgCss = rgbToCss(fgRgb);
    const bgCss = rgbToCss(bgRgb);
    const transparent = !!options.transparent;

    targetCtx.setTransform(1, 0, 0, 1, 0, 0);
    targetCtx.clearRect(0, 0, qrSizePx, totalHeightPx);
    if (!transparent) {
      targetCtx.fillStyle = bgCss;
      targetCtx.fillRect(0, 0, qrSizePx, totalHeightPx);
    }

    const drawBackground = transparent ? '#FFFFFF' : bgCss;

    const centerMode = ['image', 'text', 'none'].includes(options.centerMode) ? options.centerMode : DEFAULTS.centerMode;
    const centerTextRaw = typeof options.centerText === 'string' ? options.centerText : '';
    const centerText = String(centerTextRaw || '').trim();
    const hasCenterImage = centerMode === 'image' && !!options.logoImage;
    const hasCenterText = centerMode === 'text' && !!centerText;
    const hasCenterContent = hasCenterImage || hasCenterText;

    const logoShape = options.logoShape || 'rounded';
    const logoBorderStyle = ['auto', 'custom', 'none'].includes(options.logoBorderStyle)
      ? options.logoBorderStyle
      : DEFAULTS.logoBorderStyle;
    const logoBorderPct = clamp(toInt(options.logoBorderPct, DEFAULTS.logoBorderPct), 0, 12);
    const logoPlateStyle = options.logoPlateStyle || 'auto';
    const logoPlateHex = (() => {
      const base = transparent ? '#FFFFFF' : options.bg;
      if (logoPlateStyle === 'white') return '#FFFFFF';
      if (logoPlateStyle === 'custom' && options.logoPlateColor) return options.logoPlateColor;
      return base;
    })();
    const logoPlateRgb = hexToRgb(logoPlateHex);
    const logoPlateCss = rgbToCss(logoPlateRgb);
    const autoBorderCss = rgbToCss(mixRgb(logoPlateRgb, fgRgb, 0.18));
    const logoBorderHex = normalizeHex(options.logoBorderColor);
    const customBorderCss = rgbToCss(hexToRgb(logoBorderHex));
    const logoBorderCss = logoBorderStyle === 'custom' ? customBorderCss : autoBorderCss;

    let logoBox = null;
    let inLogoCutout = null;
    if (hasCenterContent) {
      const { sizeModules, paddingModules } = computeLogoBox(moduleCount, options.logoSizePct, options.logoPaddingPct);
      const plateModules = sizeModules + paddingModules * 2;
      const logoStart = Math.floor((moduleCount - plateModules) / 2);
      const plateRadiusModules = logoShape === 'circle' ? plateModules / 2 : (logoShape === 'rounded' ? 2.1 : 0);
      const cutoutBleed = 0.6;
      const cutoutX = logoStart - cutoutBleed;
      const cutoutY = logoStart - cutoutBleed;
      const cutoutSize = plateModules + cutoutBleed * 2;
      const cutoutRadius = plateRadiusModules + cutoutBleed;
      const center = logoStart + plateModules / 2;

      inLogoCutout = (row, col) => {
        const cx = col + 0.5;
        const cy = row + 0.5;
        if (logoShape === 'circle') return pointInCircle(cx, cy, center, center, cutoutRadius);
        return pointInRoundedRect(cx, cy, cutoutX, cutoutY, cutoutSize, cutoutSize, cutoutRadius);
      };

      const plateX = qrOriginX + logoStart * moduleSize;
      const plateY = qrOriginY + logoStart * moduleSize;
      const plateSize = plateModules * moduleSize;
      const plateRadiusPx = logoShape === 'circle'
        ? plateSize / 2
        : (logoShape === 'rounded' ? moduleSize * 2.1 : 0);

      logoBox = {
        sizeModules,
        paddingModules,
        plateX,
        plateY,
        plateSize,
        plateRadiusPx,
      };
    }

    targetCtx.imageSmoothingEnabled = false;

    const drawSquareModules = () => {
      const useRuns = options.dotStyle === 'square';
      if (!useRuns) return;

      targetCtx.fillStyle = fgCss;
      for (let row = 0; row < moduleCount; row++) {
        let runStart = -1;
        for (let col = 0; col <= moduleCount; col++) {
          const idx = row * moduleCount + col;
          const isDark = col < moduleCount
            && darkModules[idx] === 1
            && !isFinderArea(row, col, moduleCount)
            && !(inLogoCutout && inLogoCutout(row, col));
          if (isDark) {
            if (runStart === -1) runStart = col;
            continue;
          }
          if (runStart !== -1) {
            const runLen = col - runStart;
            const x = qrOriginX + runStart * moduleSize;
            const y = qrOriginY + row * moduleSize;
            targetCtx.fillRect(x, y, runLen * moduleSize, moduleSize);
            runStart = -1;
          }
        }
      }
    };

    const drawStyledModules = () => {
      const style = options.dotStyle;
      if (style === 'square') {
        drawSquareModules();
        return;
      }

      const radius = style === 'rounded' ? moduleSize * 0.38 : 0;
      const dotRadius = moduleSize * 0.46;

      targetCtx.fillStyle = fgCss;
      targetCtx.beginPath();
      for (let row = 0; row < moduleCount; row++) {
        for (let col = 0; col < moduleCount; col++) {
          if (isFinderArea(row, col, moduleCount)) continue;
          if (inLogoCutout && inLogoCutout(row, col)) continue;
          const idx = row * moduleCount + col;
          if (darkModules[idx] !== 1) continue;
          const x = qrOriginX + col * moduleSize;
          const y = qrOriginY + row * moduleSize;
          if (style === 'dots') {
            targetCtx.moveTo(x + moduleSize / 2 + dotRadius, y + moduleSize / 2);
            targetCtx.arc(x + moduleSize / 2, y + moduleSize / 2, dotRadius, 0, Math.PI * 2);
          } else {
            pathRoundedRect(targetCtx, x, y, moduleSize, moduleSize, radius);
          }
        }
      }
      targetCtx.fill();
    };

    drawStyledModules();

    const finders = [
      { col: 0, row: 0 },
      { col: moduleCount - 7, row: 0 },
      { col: 0, row: moduleCount - 7 },
    ];
    finders.forEach(({ col, row }) => {
      const x = qrOriginX + col * moduleSize;
      const y = qrOriginY + row * moduleSize;
      drawFinderPattern(targetCtx, x, y, moduleSize, options.cornerStyle, fgCss, drawBackground);
    });

    if (hasCenterContent && logoBox) {
      const { sizeModules, paddingModules, plateX, plateY, plateSize, plateRadiusPx } = logoBox;
      const borderPx = clamp((plateSize * logoBorderPct) / 100, 0, plateSize / 2);
      const hasBorder = logoBorderStyle !== 'none' && borderPx > 0;

      const paintPlate = (fillCss, insetPx) => {
        const x = plateX + insetPx;
        const y = plateY + insetPx;
        const size = plateSize - insetPx * 2;
        if (size <= 0) return;
        targetCtx.fillStyle = fillCss;
        targetCtx.beginPath();
        if (logoShape === 'circle') {
          const cx = x + size / 2;
          const cy = y + size / 2;
          targetCtx.arc(cx, cy, size / 2, 0, Math.PI * 2);
        } else {
          const r = clamp(plateRadiusPx - insetPx, 0, size / 2);
          pathRoundedRect(targetCtx, x, y, size, size, r);
        }
        targetCtx.fill();
      };

      if (hasBorder) {
        paintPlate(logoBorderCss, 0);
        paintPlate(logoPlateCss, borderPx);
      } else {
        paintPlate(logoPlateCss, 0);
      }

      const logoSizePx = sizeModules * moduleSize;
      const logoX = plateX + paddingModules * moduleSize;
      const logoY = plateY + paddingModules * moduleSize;

      if (hasCenterImage) {
        targetCtx.imageSmoothingEnabled = true;
        targetCtx.imageSmoothingQuality = 'high';

        const img = options.logoImage;
        const scale = Math.min(logoSizePx / img.naturalWidth, logoSizePx / img.naturalHeight);
        const drawW = img.naturalWidth * scale;
        const drawH = img.naturalHeight * scale;
        const dx = logoX + (logoSizePx - drawW) / 2;
        const dy = logoY + (logoSizePx - drawH) / 2;
        targetCtx.drawImage(img, dx, dy, drawW, drawH);
      } else if (hasCenterText) {
        const lines = splitLines(centerText, CENTER_TEXT_MAX_LINES);
        const layout = fitTextInBox(lines, logoSizePx * 0.94, logoSizePx * 0.94, {
          weight: options.centerTextWeight || DEFAULTS.centerTextWeight,
          lineHeightFactor: CENTER_TEXT_LINE_HEIGHT,
        });
        if (layout) {
          const textWeight = normalizeFontWeight(options.centerTextWeight, DEFAULTS.centerTextWeight);
          const textColorStyle = String(options.centerTextColorStyle || DEFAULTS.centerTextColorStyle);
          const textHex = textColorStyle === 'custom' ? normalizeHex(options.centerTextColor) : options.fg;
          const textCss = rgbToCss(hexToRgb(textHex));
          targetCtx.fillStyle = textCss;
          targetCtx.textAlign = 'center';
          targetCtx.textBaseline = 'middle';
          targetCtx.font = `${textWeight} ${layout.fontPx}px ${FONT_STACK}`;

          const cx = logoX + logoSizePx / 2;
          const cy = logoY + logoSizePx / 2;
          const first = cy - ((layout.lines.length - 1) * layout.lineHeightPx) / 2;
          layout.lines.forEach((line, idx) => {
            targetCtx.fillText(line, cx, first + idx * layout.lineHeightPx);
          });
        }
      }
    }

    if (captionLayout.enabled && captionBandPx > 0 && Array.isArray(captionLayout.lines) && captionLayout.lines.length) {
      const bgStyle = String(options.captionBgStyle || DEFAULTS.captionBgStyle);
      const bgHex = (() => {
        if (bgStyle === 'none') return '';
        if (bgStyle === 'white') return '#FFFFFF';
        if (bgStyle === 'custom') return normalizeHex(options.captionBgColor);
        if (transparent) return '#FFFFFF';
        return options.bg;
      })();
      if (bgHex) {
        targetCtx.fillStyle = rgbToCss(hexToRgb(bgHex));
        targetCtx.fillRect(0, qrSizePx, qrSizePx, captionBandPx);
      }

      const textStyle = String(options.captionColorStyle || DEFAULTS.captionColorStyle);
      const textHex = textStyle === 'custom' ? normalizeHex(options.captionColor) : options.fg;
      targetCtx.fillStyle = rgbToCss(hexToRgb(textHex));
      targetCtx.textBaseline = 'middle';
      const align = String(options.captionAlign || DEFAULTS.captionAlign);
      const padX = clamp(toInt(captionLayout.padX, 0), 0, Math.floor(qrSizePx / 2));
      const x = align === 'left' ? padX : (align === 'right' ? qrSizePx - padX : qrSizePx / 2);
      targetCtx.textAlign = align === 'left' ? 'left' : (align === 'right' ? 'right' : 'center');
      targetCtx.font = `${normalizeFontWeight(options.captionWeight, '600')} ${captionLayout.fontPx}px ${FONT_STACK}`;

      const bandY = qrSizePx;
      const centerY = bandY + captionBandPx / 2;
      const first = centerY - ((captionLayout.lines.length - 1) * captionLayout.lineHeightPx) / 2;
      captionLayout.lines.forEach((line, idx) => {
        targetCtx.fillText(line, x, first + idx * captionLayout.lineHeightPx);
      });
    }
  };

  const buildDarkModules = (qrInstance) => {
    const moduleCount = qrInstance.getModuleCount();
    const dark = new Uint8Array(moduleCount * moduleCount);
    for (let r = 0; r < moduleCount; r++) {
      for (let c = 0; c < moduleCount; c++) {
        dark[r * moduleCount + c] = qrInstance.isDark(r, c) ? 1 : 0;
      }
    }
    return { moduleCount, darkModules: dark };
  };

  const svgEsc = (s) => String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');

  const svgRoundedRect = (x, y, w, h, r) => {
    const rr = clamp(r, 0, Math.min(w, h) / 2);
    if (!rr) return `M${x} ${y}h${w}v${h}h${-w}Z`;
    const xr = x + w;
    const yb = y + h;
    return [
      `M${x + rr} ${y}`,
      `L${xr - rr} ${y}`,
      `Q${xr} ${y} ${xr} ${y + rr}`,
      `L${xr} ${yb - rr}`,
      `Q${xr} ${yb} ${xr - rr} ${yb}`,
      `L${x + rr} ${yb}`,
      `Q${x} ${yb} ${x} ${yb - rr}`,
      `L${x} ${y + rr}`,
      `Q${x} ${y} ${x + rr} ${y}`,
      'Z',
    ].join('');
  };

  const buildSvg = (qrData, options, exportPx) => {
    const { darkModules, moduleCount } = qrData;
    const quiet = clamp(options.marginModules, 2, 10);
    const totalModules = moduleCount + quiet * 2;
    const sizePx = clamp(exportPx, 128, 8192);

    const fg = normalizeHex(options.fg);
    const bg = normalizeHex(options.bg);
    const transparent = !!options.transparent;
    const bgFill = transparent ? 'none' : bg;
    const finderBg = transparent ? '#FFFFFF' : bg;

    const captionLayout = buildCaptionLayout(sizePx, options);
    const captionBandPx = captionLayout.enabled ? clamp(toInt(captionLayout.bandPx, 0), 0, sizePx) : 0;
    const captionBandModules = captionBandPx ? (captionBandPx / sizePx) * totalModules : 0;
    const modulePx = sizePx / totalModules;
    const heightPx = sizePx + captionBandPx;
    const viewHeightModules = captionBandModules ? (totalModules + captionBandModules) : totalModules;

    const centerMode = ['image', 'text', 'none'].includes(options.centerMode) ? options.centerMode : DEFAULTS.centerMode;
    const centerText = typeof options.centerText === 'string' ? options.centerText.trim() : '';
    const hasCenterImage = centerMode === 'image' && !!options.logoDataUrl;
    const hasCenterText = centerMode === 'text' && !!centerText;
    const hasCenterContent = hasCenterImage || hasCenterText;

    const logoShape = options.logoShape || 'rounded';
    const logoBorderStyle = ['auto', 'custom', 'none'].includes(options.logoBorderStyle)
      ? options.logoBorderStyle
      : DEFAULTS.logoBorderStyle;
    const logoBorderPct = clamp(toInt(options.logoBorderPct, DEFAULTS.logoBorderPct), 0, 12);
    const logoPlateStyle = options.logoPlateStyle || 'auto';
    const logoPlateBg = (() => {
      const base = finderBg;
      if (logoPlateStyle === 'white') return '#FFFFFF';
      if (logoPlateStyle === 'custom' && options.logoPlateColor) return normalizeHex(options.logoPlateColor);
      return base;
    })();
    const autoBorderBg = rgbToHex(mixRgb(hexToRgb(logoPlateBg), hexToRgb(fg), 0.18));
    const customBorderBg = normalizeHex(options.logoBorderColor);
    const logoBorderBg = logoBorderStyle === 'custom' ? customBorderBg : autoBorderBg;

    const parts = [];
    parts.push('<?xml version="1.0" encoding="UTF-8"?>');
    parts.push(
      `<svg xmlns="http://www.w3.org/2000/svg" width="${sizePx}" height="${heightPx}" viewBox="0 0 ${totalModules} ${viewHeightModules.toFixed(4)}" role="img" aria-label="QR code">`
    );
    parts.push(`<rect width="100%" height="100%" fill="${bgFill}"/>`);
    parts.push('<g>');

    const finderPositions = [
      { x: quiet, y: quiet },
      { x: quiet + moduleCount - 7, y: quiet },
      { x: quiet, y: quiet + moduleCount - 7 },
    ];

    const isFinderModule = (r, c) => isFinderArea(r, c, moduleCount);

    let inLogoCutout = null;
    if (hasCenterContent) {
      const { sizeModules, paddingModules } = computeLogoBox(moduleCount, options.logoSizePct, options.logoPaddingPct);
      const plateModules = sizeModules + paddingModules * 2;
      const logoStart = Math.floor((moduleCount - plateModules) / 2);
      const plateRadiusModules = logoShape === 'circle' ? plateModules / 2 : (logoShape === 'rounded' ? 2.1 : 0);
      const cutoutBleed = 0.6;
      const cutoutX = logoStart - cutoutBleed;
      const cutoutY = logoStart - cutoutBleed;
      const cutoutSize = plateModules + cutoutBleed * 2;
      const cutoutRadius = plateRadiusModules + cutoutBleed;
      const center = logoStart + plateModules / 2;

      inLogoCutout = (row, col) => {
        const cx = col + 0.5;
        const cy = row + 0.5;
        if (logoShape === 'circle') return pointInCircle(cx, cy, center, center, cutoutRadius);
        return pointInRoundedRect(cx, cy, cutoutX, cutoutY, cutoutSize, cutoutSize, cutoutRadius);
      };
    }

    const dotStyle = options.dotStyle;
    if (dotStyle === 'square') {
      const path = [];
      for (let row = 0; row < moduleCount; row++) {
        let runStart = -1;
        for (let col = 0; col <= moduleCount; col++) {
          const idx = row * moduleCount + col;
          const draw = col < moduleCount
            && darkModules[idx] === 1
            && !isFinderModule(row, col)
            && !(inLogoCutout && inLogoCutout(row, col));
          if (draw) {
            if (runStart === -1) runStart = col;
            continue;
          }
          if (runStart !== -1) {
            const runLen = col - runStart;
            const x = quiet + runStart;
            const y = quiet + row;
            path.push(`M${x} ${y}h${runLen}v1h${-runLen}Z`);
            runStart = -1;
          }
        }
      }
      parts.push(`<path d="${path.join('')}" fill="${fg}" shape-rendering="crispEdges"/>`);
    } else if (dotStyle === 'dots') {
      const circles = [];
      const r = 0.46;
      for (let row = 0; row < moduleCount; row++) {
        for (let col = 0; col < moduleCount; col++) {
          if (isFinderModule(row, col)) continue;
          if (inLogoCutout && inLogoCutout(row, col)) continue;
          const idx = row * moduleCount + col;
          if (darkModules[idx] !== 1) continue;
          const cx = quiet + col + 0.5;
          const cy = quiet + row + 0.5;
          circles.push(`<circle cx="${cx}" cy="${cy}" r="${r}"/>`);
        }
      }
      parts.push(`<g fill="${fg}">${circles.join('')}</g>`);
    } else {
      const rects = [];
      const rr = 0.38;
      for (let row = 0; row < moduleCount; row++) {
        for (let col = 0; col < moduleCount; col++) {
          if (isFinderModule(row, col)) continue;
          if (inLogoCutout && inLogoCutout(row, col)) continue;
          const idx = row * moduleCount + col;
          if (darkModules[idx] !== 1) continue;
          rects.push(`<rect x="${quiet + col}" y="${quiet + row}" width="1" height="1" rx="${rr}" ry="${rr}"/>`);
        }
      }
      parts.push(`<g fill="${fg}">${rects.join('')}</g>`);
    }

    let outerR = 0;
    if (options.cornerStyle === 'rounded') outerR = 2.1;
    if (options.cornerStyle === 'extra-rounded') outerR = 3;
    outerR = clamp(outerR, 0, 3.5);
    const midR = clamp(outerR * 0.75, 0, 2.5);
    const innerR = clamp(outerR * 0.65, 0, 1.5);

    finderPositions.forEach(({ x, y }) => {
      parts.push(`<path d="${svgRoundedRect(x, y, 7, 7, outerR)}" fill="${fg}"/>`);
      parts.push(`<path d="${svgRoundedRect(x + 1, y + 1, 5, 5, midR)}" fill="${finderBg}"/>`);
      parts.push(`<path d="${svgRoundedRect(x + 2, y + 2, 3, 3, innerR)}" fill="${fg}"/>`);
    });

    if (hasCenterContent) {
      const { sizeModules, paddingModules } = computeLogoBox(moduleCount, options.logoSizePct, options.logoPaddingPct);
      const plateModules = sizeModules + paddingModules * 2;
      const start = quiet + Math.floor((moduleCount - plateModules) / 2);
      const borderModules = clamp((plateModules * logoBorderPct) / 100, 0, plateModules / 2);
      const outerR = logoShape === 'circle' ? plateModules / 2 : (logoShape === 'rounded' ? 2.1 : 0);
      const hasBorder = logoBorderStyle !== 'none' && borderModules > 0;

      if (hasBorder) {
        if (logoShape === 'circle') {
          const cx = start + plateModules / 2;
          parts.push(`<circle cx="${cx}" cy="${cx}" r="${(plateModules / 2).toFixed(4)}" fill="${logoBorderBg}"/>`);
          const innerR = plateModules / 2 - borderModules;
          if (innerR > 0) {
            parts.push(`<circle cx="${cx}" cy="${cx}" r="${innerR.toFixed(4)}" fill="${logoPlateBg}"/>`);
          }
        } else {
          parts.push(`<path d="${svgRoundedRect(start, start, plateModules, plateModules, outerR)}" fill="${logoBorderBg}"/>`);
          const innerSize = plateModules - borderModules * 2;
          if (innerSize > 0) {
            const innerR = clamp(outerR - borderModules, 0, innerSize / 2);
            const innerStart = start + borderModules;
            parts.push(`<path d="${svgRoundedRect(innerStart, innerStart, innerSize, innerSize, innerR)}" fill="${logoPlateBg}"/>`);
          }
        }
      } else if (logoShape === 'circle') {
        const cx = start + plateModules / 2;
        parts.push(`<circle cx="${cx}" cy="${cx}" r="${(plateModules / 2).toFixed(4)}" fill="${logoPlateBg}"/>`);
      } else {
        parts.push(`<path d="${svgRoundedRect(start, start, plateModules, plateModules, outerR)}" fill="${logoPlateBg}"/>`);
      }

      const contentX = start + paddingModules;
      const contentY = start + paddingModules;
      const contentSize = sizeModules;

      if (hasCenterImage) {
        const href = svgEsc(options.logoDataUrl);
        parts.push(
          `<image href="${href}" x="${contentX}" y="${contentY}" width="${contentSize}" height="${contentSize}" preserveAspectRatio="xMidYMid meet"/>`
        );
      } else if (hasCenterText) {
        const lines = splitLines(centerText, CENTER_TEXT_MAX_LINES);
        const contentPx = contentSize * modulePx;
        const layout = fitTextInBox(lines, contentPx * 0.94, contentPx * 0.94, {
          weight: options.centerTextWeight || DEFAULTS.centerTextWeight,
          lineHeightFactor: CENTER_TEXT_LINE_HEIGHT,
        });
        if (layout) {
          const textWeight = normalizeFontWeight(options.centerTextWeight, DEFAULTS.centerTextWeight);
          const textColorStyle = String(options.centerTextColorStyle || DEFAULTS.centerTextColorStyle);
          const textHex = textColorStyle === 'custom' ? normalizeHex(options.centerTextColor) : fg;
          const fontUnits = layout.fontPx / modulePx;
          const lineUnits = layout.lineHeightPx / modulePx;
          const cx = contentX + contentSize / 2;
          const cy = contentY + contentSize / 2;
          const firstY = cy - ((layout.lines.length - 1) * lineUnits) / 2;
          const tspans = layout.lines
            .map((line, idx) => `<tspan x="${cx.toFixed(4)}" y="${(firstY + idx * lineUnits).toFixed(4)}">${svgEsc(line)}</tspan>`)
            .join('');
          parts.push(
            `<text font-family="${svgEsc(FONT_STACK)}" font-weight="${textWeight}" font-size="${fontUnits.toFixed(4)}" fill="${textHex}" text-anchor="middle" dominant-baseline="middle">${tspans}</text>`
          );
        }
      }
    }

    parts.push('</g>');

    if (captionLayout.enabled && captionBandModules > 0 && Array.isArray(captionLayout.lines) && captionLayout.lines.length) {
      const bandY = totalModules;
      const bgStyle = String(options.captionBgStyle || DEFAULTS.captionBgStyle);
      const bgHex = (() => {
        if (bgStyle === 'none') return '';
        if (bgStyle === 'white') return '#FFFFFF';
        if (bgStyle === 'custom') return normalizeHex(options.captionBgColor);
        if (transparent) return '#FFFFFF';
        return bg;
      })();

      if (bgHex) {
        parts.push(`<rect x="0" y="${bandY.toFixed(4)}" width="${totalModules}" height="${captionBandModules.toFixed(4)}" fill="${bgHex}"/>`);
      }

      const align = String(options.captionAlign || DEFAULTS.captionAlign);
      const textAnchor = align === 'left' ? 'start' : (align === 'right' ? 'end' : 'middle');
      const padUnits = (captionLayout.padX * totalModules) / sizePx;
      const x = align === 'left'
        ? padUnits
        : (align === 'right' ? totalModules - padUnits : totalModules / 2);
      const fontUnits = (captionLayout.fontPx * totalModules) / sizePx;
      const lineUnits = (captionLayout.lineHeightPx * totalModules) / sizePx;
      const centerY = bandY + captionBandModules / 2;
      const firstY = centerY - ((captionLayout.lines.length - 1) * lineUnits) / 2;
      const textStyle = String(options.captionColorStyle || DEFAULTS.captionColorStyle);
      const textHex = textStyle === 'custom' ? normalizeHex(options.captionColor) : fg;
      const tspans = captionLayout.lines
        .map((line, idx) => `<tspan x="${x.toFixed(4)}" y="${(firstY + idx * lineUnits).toFixed(4)}">${svgEsc(line)}</tspan>`)
        .join('');
      parts.push(
        `<text font-family="${svgEsc(FONT_STACK)}" font-weight="600" font-size="${fontUnits.toFixed(4)}" fill="${textHex}" text-anchor="${textAnchor}" dominant-baseline="middle">${tspans}</text>`
      );
    }

    parts.push('</svg>');
    return parts.join('\n');
  };

  const pdfColor = (hex) => {
    const rgb = hexToRgb(hex);
    return {
      r: (rgb.r / 255).toFixed(4),
      g: (rgb.g / 255).toFixed(4),
      b: (rgb.b / 255).toFixed(4),
    };
  };

  const pdfCirclePath = (cx, cy, r) => {
    const k = 0.552284749831;
    const ox = r * k;
    const oy = r * k;
    const x0 = cx - r;
    const x1 = cx - r + ox;
    const x2 = cx - ox;
    const x3 = cx;
    const x4 = cx + ox;
    const x5 = cx + r - ox;
    const x6 = cx + r;
    const y0 = cy - r;
    const y1 = cy - r + oy;
    const y2 = cy - oy;
    const y3 = cy;
    const y4 = cy + oy;
    const y5 = cy + r - oy;
    const y6 = cy + r;
    return [
      `${x3} ${y6} m`,
      `${x4} ${y6} ${x6} ${y4} ${x6} ${y3} c`,
      `${x6} ${y2} ${x4} ${y0} ${x3} ${y0} c`,
      `${x2} ${y0} ${x0} ${y2} ${x0} ${y3} c`,
      `${x0} ${y4} ${x2} ${y6} ${x3} ${y6} c`,
      'h',
    ].join('\n');
  };

  const pdfRoundedRectPath = (x, y, w, h, r) => {
    const rr = clamp(r, 0, Math.min(w, h) / 2);
    if (!rr) return `${x} ${y} ${w} ${h} re`;
    const k = 0.552284749831;
    const ox = rr * k;
    const oy = rr * k;
    const x0 = x;
    const x1 = x + rr;
    const x2 = x + w - rr;
    const x3 = x + w;
    const y0 = y;
    const y1 = y + rr;
    const y2 = y + h - rr;
    const y3 = y + h;
    return [
      `${x1} ${y0} m`,
      `${x2} ${y0} l`,
      `${x2 + ox} ${y0} ${x3} ${y1 - oy} ${x3} ${y1} c`,
      `${x3} ${y2} l`,
      `${x3} ${y2 + oy} ${x2 + ox} ${y3} ${x2} ${y3} c`,
      `${x1} ${y3} l`,
      `${x1 - ox} ${y3} ${x0} ${y2 + oy} ${x0} ${y2} c`,
      `${x0} ${y1} l`,
      `${x0} ${y1 - oy} ${x1 - ox} ${y0} ${x1} ${y0} c`,
      'h',
    ].join('\n');
  };

  const base64ToBytes = (b64) => {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  };

  const pdfEscapeString = (value) => String(value || '')
    .replace(/\\/g, '\\\\')
    .replace(/\(/g, '\\(')
    .replace(/\)/g, '\\)')
    .replace(/[\u0000-\u001F\u007F]/g, ' ');

  const pdfApproxTextWidth = (text, fontPt, weight) => {
    const str = String(text || '');
    const size = Number.isFinite(Number(fontPt)) ? Number(fontPt) : 12;
    const w = normalizeFontWeight(weight, '600');
    const factor = w === '700' ? 0.58 : (w === '600' ? 0.56 : 0.54);
    return str.length * size * factor;
  };

  const buildPdf = (qrData, options, exportPx, layout = 'artwork', inches = 2) => {
    const { darkModules, moduleCount } = qrData;
    const quiet = clamp(options.marginModules, 2, 10);
    const totalModules = moduleCount + quiet * 2;
    const qrPt = clamp(exportPx, 128, 8192);
    const captionLayout = buildCaptionLayout(qrPt, options);
    const captionBandPt = captionLayout.enabled ? clamp(toInt(captionLayout.bandPx, 0), 0, qrPt) : 0;
    const pageWidthPt = qrPt;
    const pageHeightPt = qrPt + captionBandPt;
    const qrRegionPt = qrPt;
    const cell = qrRegionPt / totalModules;
    const qrOffsetX = 0;
    const qrOffsetY = captionBandPt;

    const fgHex = normalizeHex(options.fg);
    const bgHex = normalizeHex(options.bg);
    const fg = pdfColor(fgHex);
    const bg = pdfColor(bgHex);
    const transparent = !!options.transparent;

    const finderBgHex = transparent ? '#FFFFFF' : bgHex;
    const finderBg = pdfColor(finderBgHex);

    const centerMode = ['image', 'text', 'none'].includes(options.centerMode) ? options.centerMode : DEFAULTS.centerMode;
    const centerText = typeof options.centerText === 'string' ? options.centerText.trim() : '';
    const hasCenterImage = centerMode === 'image' && !!options.logoImage;
    const hasCenterText = centerMode === 'text' && !!centerText;
    const hasCenterContent = hasCenterImage || hasCenterText;

    const logoShape = options.logoShape || 'rounded';
    const logoBorderStyle = ['auto', 'custom', 'none'].includes(options.logoBorderStyle)
      ? options.logoBorderStyle
      : DEFAULTS.logoBorderStyle;
    const logoBorderPct = clamp(toInt(options.logoBorderPct, DEFAULTS.logoBorderPct), 0, 12);
    const logoPlateStyle = options.logoPlateStyle || 'auto';
    const logoPlateBgHex = (() => {
      const base = finderBgHex;
      if (logoPlateStyle === 'white') return '#FFFFFF';
      if (logoPlateStyle === 'custom' && options.logoPlateColor) return normalizeHex(options.logoPlateColor);
      return base;
    })();
    const logoPlateBg = pdfColor(logoPlateBgHex);
    const autoBorderBgHex = rgbToHex(mixRgb(hexToRgb(logoPlateBgHex), hexToRgb(fgHex), 0.18));
    const customBorderBgHex = normalizeHex(options.logoBorderColor);
    const logoBorderBgHex = logoBorderStyle === 'custom' ? customBorderBgHex : autoBorderBgHex;
    const logoBorderBg = pdfColor(logoBorderBgHex);

    const resources = [];
    let imgObj = null;
    let imgWidth = 0;
    let imgHeight = 0;
    let imgBytes = null;

    const needsFonts = hasCenterText || (captionLayout.enabled && Array.isArray(captionLayout.lines) && captionLayout.lines.length > 0);
    if (needsFonts) {
      resources.push('/Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> /F2 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >>');
    }

    if (hasCenterImage) {
      const tmp = document.createElement('canvas');
      tmp.width = 512;
      tmp.height = 512;
      const tctx = tmp.getContext('2d');
      if (tctx) {
        tctx.fillStyle = normalizeHex(logoPlateBgHex);
        tctx.fillRect(0, 0, tmp.width, tmp.height);
        tctx.imageSmoothingEnabled = true;
        tctx.imageSmoothingQuality = 'high';
        const img = options.logoImage;
        const scale = Math.min(tmp.width / img.naturalWidth, tmp.height / img.naturalHeight);
        const dw = img.naturalWidth * scale;
        const dh = img.naturalHeight * scale;
        tctx.drawImage(img, (tmp.width - dw) / 2, (tmp.height - dh) / 2, dw, dh);
        const dataUrl = tmp.toDataURL('image/jpeg', 0.92);
        const b64 = dataUrl.split(',')[1] || '';
        imgBytes = base64ToBytes(b64);
        imgWidth = tmp.width;
        imgHeight = tmp.height;
      }
    }

    const content = [];
    content.push('q');
    content.push('1 0 0 1 0 0 cm');
    if (!transparent) {
      content.push(`${bg.r} ${bg.g} ${bg.b} rg`);
      content.push(`0 0 ${pageWidthPt.toFixed(3)} ${pageHeightPt.toFixed(3)} re f`);
    }

    content.push(`${fg.r} ${fg.g} ${fg.b} rg`);

    const finderOrigins = [
      { col: 0, row: 0 },
      { col: moduleCount - 7, row: 0 },
      { col: 0, row: moduleCount - 7 },
    ];

    const isFinderModule = (r, c) => isFinderArea(r, c, moduleCount);

    let inLogoCutout = null;
    if (hasCenterContent) {
      const { sizeModules, paddingModules } = computeLogoBox(moduleCount, options.logoSizePct, options.logoPaddingPct);
      const plateModules = sizeModules + paddingModules * 2;
      const logoStart = Math.floor((moduleCount - plateModules) / 2);
      const plateRadiusModules = logoShape === 'circle' ? plateModules / 2 : (logoShape === 'rounded' ? 2.1 : 0);
      const cutoutBleed = 0.6;
      const cutoutX = logoStart - cutoutBleed;
      const cutoutY = logoStart - cutoutBleed;
      const cutoutSize = plateModules + cutoutBleed * 2;
      const cutoutRadius = plateRadiusModules + cutoutBleed;
      const center = logoStart + plateModules / 2;

      inLogoCutout = (row, col) => {
        const cx = col + 0.5;
        const cy = row + 0.5;
        if (logoShape === 'circle') return pointInCircle(cx, cy, center, center, cutoutRadius);
        return pointInRoundedRect(cx, cy, cutoutX, cutoutY, cutoutSize, cutoutSize, cutoutRadius);
      };
    }

    const moduleToPdfX = (col) => qrOffsetX + (col + quiet) * cell;
    const moduleToPdfY = (row) => qrOffsetY + (qrRegionPt - (row + quiet + 1) * cell);

    const dotStyle = options.dotStyle;
    if (dotStyle === 'square') {
      for (let row = 0; row < moduleCount; row++) {
        let runStart = -1;
        for (let col = 0; col <= moduleCount; col++) {
          const idx = row * moduleCount + col;
          const draw = col < moduleCount
            && darkModules[idx] === 1
            && !isFinderModule(row, col)
            && !(inLogoCutout && inLogoCutout(row, col));
          if (draw) {
            if (runStart === -1) runStart = col;
            continue;
          }
          if (runStart !== -1) {
            const runLen = col - runStart;
            const x = moduleToPdfX(runStart);
            const y = moduleToPdfY(row);
            const w = runLen * cell;
            content.push(`${x.toFixed(3)} ${y.toFixed(3)} ${w.toFixed(3)} ${cell.toFixed(3)} re`);
            runStart = -1;
          }
        }
      }
      content.push('f');
    } else if (dotStyle === 'dots') {
      const r = cell * 0.46;
      for (let row = 0; row < moduleCount; row++) {
        for (let col = 0; col < moduleCount; col++) {
          if (isFinderModule(row, col)) continue;
          if (inLogoCutout && inLogoCutout(row, col)) continue;
          const idx = row * moduleCount + col;
          if (darkModules[idx] !== 1) continue;
          const cx = moduleToPdfX(col) + cell / 2;
          const cy = moduleToPdfY(row) + cell / 2;
          content.push(pdfCirclePath(cx, cy, r));
          content.push('f');
        }
      }
    } else {
      const rr = cell * 0.38;
      for (let row = 0; row < moduleCount; row++) {
        for (let col = 0; col < moduleCount; col++) {
          if (isFinderModule(row, col)) continue;
          if (inLogoCutout && inLogoCutout(row, col)) continue;
          const idx = row * moduleCount + col;
          if (darkModules[idx] !== 1) continue;
          const x = moduleToPdfX(col);
          const y = moduleToPdfY(row);
          content.push(pdfRoundedRectPath(x, y, cell, cell, rr));
          content.push('f');
        }
      }
    }

    const cornerStyle = options.cornerStyle;
    let outerR = 0;
    if (cornerStyle === 'rounded') outerR = cell * 2.1;
    if (cornerStyle === 'extra-rounded') outerR = cell * 3;
    outerR = clamp(outerR, 0, cell * 3.5);
    const midR = clamp(outerR * 0.75, 0, cell * 2.5);
    const innerR = clamp(outerR * 0.65, 0, cell * 1.5);

    finderOrigins.forEach(({ row, col }) => {
      const x = moduleToPdfX(col);
      const y = moduleToPdfY(row + 6);
      const outerSize = cell * 7;
      const midSize = cell * 5;
      const innerSize = cell * 3;

      content.push(`${fg.r} ${fg.g} ${fg.b} rg`);
      content.push(pdfRoundedRectPath(x, y, outerSize, outerSize, outerR));
      content.push('f');

      content.push(`${finderBg.r} ${finderBg.g} ${finderBg.b} rg`);
      content.push(pdfRoundedRectPath(x + cell, y + cell, midSize, midSize, midR));
      content.push('f');

      content.push(`${fg.r} ${fg.g} ${fg.b} rg`);
      content.push(pdfRoundedRectPath(x + cell * 2, y + cell * 2, innerSize, innerSize, innerR));
      content.push('f');
    });

    if (hasCenterContent) {
      const { sizeModules, paddingModules } = computeLogoBox(moduleCount, options.logoSizePct, options.logoPaddingPct);
      const plateModules = sizeModules + paddingModules * 2;
      const start = Math.floor((moduleCount - plateModules) / 2);
      const x = moduleToPdfX(start);
      const y = moduleToPdfY(start + plateModules - 1);
      const plateSize = plateModules * cell;
      const borderPt = clamp((plateSize * logoBorderPct) / 100, 0, plateSize / 2);
      const hasBorder = logoBorderStyle !== 'none' && borderPt > 0;

      const paintPlate = (plateColor, insetPt, paintShape) => {
        const inset = insetPt || 0;
        const size = plateSize - inset * 2;
        if (size <= 0) return;
        content.push(`${plateColor.r} ${plateColor.g} ${plateColor.b} rg`);
        paintShape(x + inset, y + inset, size);
        content.push('f');
      };

      if (logoShape === 'circle') {
        const cx = x + plateSize / 2;
        const cy = y + plateSize / 2;
        if (hasBorder) {
          paintPlate(logoBorderBg, 0, (_x, _y, size) => content.push(pdfCirclePath(cx, cy, size / 2)));
          paintPlate(logoPlateBg, borderPt, (_x, _y, size) => content.push(pdfCirclePath(cx, cy, size / 2)));
        } else {
          paintPlate(logoPlateBg, 0, (_x, _y, size) => content.push(pdfCirclePath(cx, cy, size / 2)));
        }
      } else {
        const outerR = logoShape === 'rounded' ? cell * 2.1 : 0;
        if (hasBorder) {
          paintPlate(logoBorderBg, 0, (_x, _y, size) => content.push(pdfRoundedRectPath(_x, _y, size, size, outerR)));
          paintPlate(logoPlateBg, borderPt, (_x, _y, size) => {
            const innerR = clamp(outerR - borderPt, 0, size / 2);
            content.push(pdfRoundedRectPath(_x, _y, size, size, innerR));
          });
        } else {
          paintPlate(logoPlateBg, 0, (_x, _y, size) => content.push(pdfRoundedRectPath(_x, _y, size, size, outerR)));
        }
      }

      if (hasCenterImage && imgBytes && imgBytes.length) {
        const logoX = moduleToPdfX(start + paddingModules);
        const logoY = moduleToPdfY(start + paddingModules + sizeModules - 1);
        const logoSize = sizeModules * cell;
        imgObj = 'Im0';
        resources.push(`/XObject << /${imgObj} 5 0 R >>`);
        content.push('q');
        content.push(`${logoSize.toFixed(3)} 0 0 ${logoSize.toFixed(3)} ${logoX.toFixed(3)} ${logoY.toFixed(3)} cm`);
        content.push(`/${imgObj} Do`);
        content.push('Q');
      } else if (hasCenterText) {
        const logoX = moduleToPdfX(start + paddingModules);
        const logoY = moduleToPdfY(start + paddingModules + sizeModules - 1);
        const logoSize = sizeModules * cell;

        const lines = splitLines(centerText, CENTER_TEXT_MAX_LINES);
        const layout = fitTextInBox(lines, logoSize * 0.94, logoSize * 0.94, {
          weight: options.centerTextWeight || DEFAULTS.centerTextWeight,
          lineHeightFactor: CENTER_TEXT_LINE_HEIGHT,
        });
        if (layout) {
          const weight = normalizeFontWeight(options.centerTextWeight, DEFAULTS.centerTextWeight);
          const fontRef = weight === '500' ? 'F1' : 'F2';
          const textColorStyle = String(options.centerTextColorStyle || DEFAULTS.centerTextColorStyle);
          const textHex = textColorStyle === 'custom' ? normalizeHex(options.centerTextColor) : fgHex;
          const text = pdfColor(textHex);
          content.push(`${text.r} ${text.g} ${text.b} rg`);

          const cx = logoX + logoSize / 2;
          const cy = logoY + logoSize / 2;
          const firstMid = cy - ((layout.lines.length - 1) * layout.lineHeightPx) / 2;
          const baselineAdjust = layout.fontPx * 0.35;

          layout.lines.forEach((line, idx) => {
            const midY = firstMid + idx * layout.lineHeightPx;
            const baselineY = midY - baselineAdjust;
            const textWidth = pdfApproxTextWidth(line, layout.fontPx, weight);
            const tx = cx - textWidth / 2;
            content.push('BT');
            content.push(`/${fontRef} ${layout.fontPx.toFixed(2)} Tf`);
            content.push(`1 0 0 1 ${tx.toFixed(3)} ${baselineY.toFixed(3)} Tm`);
            content.push(`(${pdfEscapeString(line)}) Tj`);
            content.push('ET');
          });
        }
      }
    }

    if (captionLayout.enabled && captionBandPt > 0 && Array.isArray(captionLayout.lines) && captionLayout.lines.length) {
      const bgStyle = String(options.captionBgStyle || DEFAULTS.captionBgStyle);
      const bandBgHex = (() => {
        if (bgStyle === 'none') return '';
        if (bgStyle === 'white') return '#FFFFFF';
        if (bgStyle === 'custom') return normalizeHex(options.captionBgColor);
        if (transparent) return '#FFFFFF';
        return bgHex;
      })();

      if (bandBgHex) {
        const bandBg = pdfColor(bandBgHex);
        content.push(`${bandBg.r} ${bandBg.g} ${bandBg.b} rg`);
        content.push(`0 0 ${pageWidthPt.toFixed(3)} ${captionBandPt.toFixed(3)} re f`);
      }

      const textStyle = String(options.captionColorStyle || DEFAULTS.captionColorStyle);
      const captionHex = textStyle === 'custom' ? normalizeHex(options.captionColor) : fgHex;
      const captionColor = pdfColor(captionHex);
      content.push(`${captionColor.r} ${captionColor.g} ${captionColor.b} rg`);

      const align = String(options.captionAlign || DEFAULTS.captionAlign);
      const padX = clamp(toInt(captionLayout.padX, 0), 0, Math.floor(pageWidthPt / 2));
      const cx = pageWidthPt / 2;
      const baselineAdjust = captionLayout.fontPx * 0.35;
      const firstMid = captionBandPt / 2 - ((captionLayout.lines.length - 1) * captionLayout.lineHeightPx) / 2;

      captionLayout.lines.forEach((line, idx) => {
        const midY = firstMid + idx * captionLayout.lineHeightPx;
        const baselineY = midY - baselineAdjust;
        const textWidth = pdfApproxTextWidth(line, captionLayout.fontPx, '600');
        const tx = align === 'left'
          ? padX
          : (align === 'right' ? pageWidthPt - padX - textWidth : cx - textWidth / 2);

        content.push('BT');
        content.push(`/F2 ${captionLayout.fontPx.toFixed(2)} Tf`);
        content.push(`1 0 0 1 ${tx.toFixed(3)} ${baselineY.toFixed(3)} Tm`);
        content.push(`(${pdfEscapeString(line)}) Tj`);
        content.push('ET');
      });
    }

    content.push('Q');
    const contentStr = content.join('\n') + '\n';

    const encoder = new TextEncoder();
    const parts = [];
    let offset = 0;
    const offsets = [0];

    const pushBytes = (bytes) => {
      parts.push(bytes);
      offset += bytes.length;
    };

    const pushStr = (str) => pushBytes(encoder.encode(str));

    const pushHeader = () => {
      pushStr('%PDF-1.4\n');
      pushBytes(new Uint8Array([0x25, 0xE2, 0xE3, 0xCF, 0xD3, 0x0A]));
    };

    const startObj = (id) => {
      offsets[id] = offset;
      pushStr(`${id} 0 obj\n`);
    };

    const endObj = () => pushStr('endobj\n');

    pushHeader();

    startObj(1);
    pushStr('<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>\n');
    endObj();

    startObj(2);
    pushStr('<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n');
    endObj();

    startObj(3);
    const resourceDict = resources.length ? `<< ${resources.join(' ')} >>` : '<< >>';
    const page = QrUtils.getPrintLayout(layout, inches, pageWidthPt, pageHeightPt);
    const artworkId = imgBytes?.length ? 6 : 5;
    pushStr(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${page.width} ${page.height}] /Resources << /XObject << /QR ${artworkId} 0 R >> >> /Contents 4 0 R >>\n`);
    endObj();

    startObj(4);
    const commands = page.placements.map(({ scale, x, y }) =>
      `q ${scale.toFixed(8)} 0 0 ${scale.toFixed(8)} ${x.toFixed(4)} ${y.toFixed(4)} cm /QR Do Q\n`
    ).join('');
    const pageBytes = encoder.encode(commands);
    pushStr(`<< /Length ${pageBytes.length} >>\nstream\n`);
    pushBytes(pageBytes);
    pushStr('endstream\n');
    endObj();

    if (imgBytes && imgBytes.length) {
      startObj(5);
      pushStr(`<< /Type /XObject /Subtype /Image /Width ${imgWidth} /Height ${imgHeight} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${imgBytes.length} >>\nstream\n`);
      pushBytes(imgBytes);
      pushStr('\nendstream\n');
      endObj();
    }

    startObj(artworkId);
    const artBytes = encoder.encode(contentStr);
    pushStr(`<< /Type /XObject /Subtype /Form /BBox [0 0 ${pageWidthPt} ${pageHeightPt}] /Resources ${resourceDict} /Length ${artBytes.length} >>\nstream\n`);
    pushBytes(artBytes);
    pushStr('endstream\n');
    endObj();

    const objCount = artworkId;
    const xrefStart = offset;
    pushStr(`xref\n0 ${objCount + 1}\n`);
    pushStr('0000000000 65535 f \n');
    for (let i = 1; i <= objCount; i++) {
      const off = String(offsets[i] || 0).padStart(10, '0');
      pushStr(`${off} 00000 n \n`);
    }
    pushStr(`trailer\n<< /Size ${objCount + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`);

    const totalLen = parts.reduce((sum, p) => sum + p.length, 0);
    const out = new Uint8Array(totalLen);
    let ptr = 0;
    parts.forEach((p) => {
      out.set(p, ptr);
      ptr += p.length;
    });
    return out;
  };

  const updateControlsFromState = () => {
    setUiMode(state.uiMode || DEFAULTS.uiMode);
    setPayloadMode(state.payloadMode || DEFAULTS.payloadMode);
    if (payloadTextInput) payloadTextInput.value = state.payloadText || '';
    if (wifiSsidInput) wifiSsidInput.value = state.wifiSsid || '';
    if (wifiAuthSelect) {
      const auth = String(state.wifiAuth || DEFAULTS.wifiAuth);
      wifiAuthSelect.value = auth.toLowerCase() === 'nopass' ? 'nopass' : auth.toUpperCase();
    }
    if (wifiPasswordInput) wifiPasswordInput.value = state.wifiPassword || '';
    if (wifiHiddenInput) wifiHiddenInput.checked = !!state.wifiHidden;
    if (vcardFirstInput) vcardFirstInput.value = state.vcardFirst || '';
    if (vcardLastInput) vcardLastInput.value = state.vcardLast || '';
    if (vcardOrgInput) vcardOrgInput.value = state.vcardOrg || '';
    if (vcardTitleInput) vcardTitleInput.value = state.vcardTitle || '';
    if (vcardPhoneInput) vcardPhoneInput.value = state.vcardPhone || '';
    if (vcardEmailInput) vcardEmailInput.value = state.vcardEmail || '';
    if (vcardWebsiteInput) vcardWebsiteInput.value = state.vcardWebsite || '';
    if (vcardAddressInput) vcardAddressInput.value = state.vcardAddress || '';
    if (vcardNoteInput) vcardNoteInput.value = state.vcardNote || '';
    if (payloadPreviewInput) payloadPreviewInput.value = state.data || '';
    if (basicLogoToggleInput) basicLogoToggleInput.checked = state.centerMode === 'image';

    if (wifiPasswordInput) {
      const isOpenNetwork = String(state.wifiAuth || '').toLowerCase() === 'nopass';
      wifiPasswordInput.disabled = isOpenNetwork;
      wifiPasswordInput.placeholder = isOpenNetwork ? 'Not required for open networks' : 'Enter Wi-Fi password';
    }

    dotStyleSelect.value = state.dotStyle;
    cornerStyleSelect.value = state.cornerStyle;
    eccSelect.value = state.ecc;
    marginInput.value = state.marginModules;
    marginValue.textContent = String(state.marginModules);

    fgInput.value = state.fg.toLowerCase();
    bgInput.value = state.bg.toLowerCase();
    fgLabel.textContent = normalizeHex(state.fg);
    bgLabel.textContent = normalizeHex(state.bg);
    transparentInput.checked = state.transparent;

    if (centerModeSelect) centerModeSelect.value = state.centerMode;
    if (centerImageWrap) centerImageWrap.hidden = state.centerMode !== 'image';
    if (centerTextWrap) centerTextWrap.hidden = state.centerMode !== 'text';

    if (centerTextInput) centerTextInput.value = state.centerText;
    if (centerTextClearBtn) centerTextClearBtn.disabled = !String(state.centerText || '').trim();
    if (centerTextWeightSelect) centerTextWeightSelect.value = state.centerTextWeight;
    if (centerTextColorStyleSelect) centerTextColorStyleSelect.value = state.centerTextColorStyle;
    if (centerTextColorInput) centerTextColorInput.value = state.centerTextColor.toLowerCase();
    if (centerTextColorLabel) centerTextColorLabel.textContent = normalizeHex(state.centerTextColor);

    logoSizeInput.value = String(state.logoSizePct);
    logoSizeValue.textContent = `${state.logoSizePct}%`;
    logoPaddingInput.value = String(state.logoPaddingPct);
    logoPaddingValue.textContent = `${state.logoPaddingPct}%`;

    logoShapeSelect.value = state.logoShape;
    logoPlateStyleSelect.value = state.logoPlateStyle;
    logoPlateColorInput.value = state.logoPlateColor.toLowerCase();
    logoPlateColorLabel.textContent = normalizeHex(state.logoPlateColor);
    logoBorderStyleSelect.value = state.logoBorderStyle;
    logoBorderSizeInput.value = String(state.logoBorderPct);
    logoBorderSizeValue.textContent = `${state.logoBorderPct}%`;

    const plateBase = state.transparent ? '#FFFFFF' : state.bg;
    const plateHex = (() => {
      if (state.logoPlateStyle === 'white') return '#FFFFFF';
      if (state.logoPlateStyle === 'custom') return state.logoPlateColor;
      return plateBase;
    })();
    const autoBorderHex = rgbToHex(mixRgb(hexToRgb(plateHex), hexToRgb(state.fg), 0.18));
    const displayBorderHex = state.logoBorderStyle === 'custom' ? state.logoBorderColor : autoBorderHex;
    logoBorderColorInput.value = displayBorderHex.toLowerCase();
    logoBorderColorLabel.textContent = normalizeHex(displayBorderHex);

    const centerHasText = state.centerMode === 'text' && !!String(state.centerText || '').trim();
    const centerHasImage = state.centerMode === 'image' && !!state.logoDataUrl && !!state.logoImage;
    const imageMode = state.centerMode === 'image';

    if (centerModeSelect) centerModeSelect.disabled = false;

    if (state.centerMode === 'text') {
      if (centerTextWeightSelect) centerTextWeightSelect.disabled = false;
      if (centerTextColorStyleSelect) centerTextColorStyleSelect.disabled = false;
      if (centerTextColorInput) centerTextColorInput.disabled = false;
    } else {
      if (centerTextWeightSelect) centerTextWeightSelect.disabled = true;
      if (centerTextColorStyleSelect) centerTextColorStyleSelect.disabled = true;
      if (centerTextColorInput) centerTextColorInput.disabled = true;
    }

    if (imageMode && state.logoDataUrl && state.logoImage && logoPreview) {
      logoPreview.src = state.logoDataUrl;
      logoPreviewWrap?.classList.remove('hide');
      logoPreviewWrap?.setAttribute('aria-hidden', 'false');
      logoRemoveBtn.disabled = false;
      logoSizeInput.disabled = !imageMode;
      logoPaddingInput.disabled = !imageMode;
      logoShapeSelect.disabled = !imageMode;
      logoPlateStyleSelect.disabled = !imageMode;
      logoPlateColorInput.disabled = !imageMode;
      logoBorderStyleSelect.disabled = !imageMode;
      logoBorderSizeInput.disabled = !imageMode || state.logoBorderStyle === 'none';
      logoBorderColorInput.disabled = !imageMode;
    } else {
      logoPreviewWrap?.classList.add('hide');
      logoPreviewWrap?.setAttribute('aria-hidden', 'true');
      logoRemoveBtn.disabled = true;
      logoSizeInput.disabled = !imageMode;
      logoPaddingInput.disabled = !imageMode;
      logoShapeSelect.disabled = !imageMode;
      logoPlateStyleSelect.disabled = !imageMode;
      logoPlateColorInput.disabled = !imageMode;
      logoBorderStyleSelect.disabled = !imageMode;
      logoBorderSizeInput.disabled = !imageMode || state.logoBorderStyle === 'none';
      logoBorderColorInput.disabled = !imageMode;
    }

    if (captionEnabledInput) captionEnabledInput.checked = !!state.captionEnabled;
    if (captionTextInput) captionTextInput.value = state.captionText;
    if (captionSizeInput) captionSizeInput.value = String(state.captionSizePct);
    if (captionSizeValue) captionSizeValue.textContent = `${state.captionSizePct}%`;
    if (captionAlignSelect) captionAlignSelect.value = state.captionAlign;
    if (captionColorStyleSelect) captionColorStyleSelect.value = state.captionColorStyle;
    if (captionBgStyleSelect) captionBgStyleSelect.value = state.captionBgStyle;
    if (captionColorInput) captionColorInput.value = state.captionColor.toLowerCase();
    if (captionColorLabel) captionColorLabel.textContent = normalizeHex(state.captionColor);
    if (captionBgColorInput) captionBgColorInput.value = state.captionBgColor.toLowerCase();
    if (captionBgColorLabel) captionBgColorLabel.textContent = normalizeHex(state.captionBgColor);

    const captionEnabled = !!state.captionEnabled;
    if (captionTextInput) captionTextInput.disabled = !captionEnabled;
    if (captionSizeInput) captionSizeInput.disabled = !captionEnabled;
    if (captionAlignSelect) captionAlignSelect.disabled = !captionEnabled;
    if (captionColorStyleSelect) captionColorStyleSelect.disabled = !captionEnabled;
    if (captionBgStyleSelect) captionBgStyleSelect.disabled = !captionEnabled;
    if (captionColorInput) captionColorInput.disabled = false;
    if (captionBgColorInput) captionBgColorInput.disabled = false;

    if (settingsStyleSummary) {
      const payloadLabel = { url: 'URL', text: 'Text', wifi: 'Wi-Fi', vcard: 'vCard' }[state.payloadMode] || 'URL';
      settingsStyleSummary.textContent = `${payloadLabel} · ${normalizeHex(state.fg)} on ${state.transparent ? 'transparent' : normalizeHex(state.bg)}`;
    }
    if (settingsExportSummary) {
      const centerLabel = state.centerMode === 'text' ? 'Center text' : state.centerMode === 'image' ? 'Logo on' : 'Logo off';
      settingsExportSummary.textContent = `${centerLabel} · ${imageSizeSelect?.value || '1024'} px export`;
    }
  };

  initColorControl({
    input: fgInput,
    chipEl: fgLabel,
    label: 'Foreground color',
  });
  initColorControl({
    input: bgInput,
    chipEl: bgLabel,
    label: 'Background color',
  });
  initColorControl({
    input: centerTextColorInput,
    chipEl: centerTextColorLabel,
    label: 'Center text color',
    enable: () => {
      if (!centerTextColorStyleSelect) return;
      if (centerTextColorStyleSelect.value === 'custom') return;
      centerTextColorStyleSelect.value = 'custom';
      dispatchValueEvents(centerTextColorStyleSelect);
    }
  });
  initColorControl({
    input: logoPlateColorInput,
    chipEl: logoPlateColorLabel,
    label: 'Logo plate color',
    enable: () => {
      if (!logoPlateStyleSelect) return;
      if (logoPlateStyleSelect.value === 'custom') return;
      logoPlateStyleSelect.value = 'custom';
      dispatchValueEvents(logoPlateStyleSelect);
    }
  });
  initColorControl({
    input: logoBorderColorInput,
    chipEl: logoBorderColorLabel,
    label: 'Logo border color',
    enable: () => {
      if (!logoBorderStyleSelect) return;
      if (logoBorderStyleSelect.value === 'custom') return;
      logoBorderStyleSelect.value = 'custom';
      dispatchValueEvents(logoBorderStyleSelect);
    }
  });
  initColorControl({
    input: captionColorInput,
    chipEl: captionColorLabel,
    label: 'Caption text color',
    enable: () => {
      if (captionEnabledInput && !captionEnabledInput.checked) {
        captionEnabledInput.checked = true;
        dispatchValueEvents(captionEnabledInput);
      }
      if (!captionColorStyleSelect) return;
      if (captionColorStyleSelect.value === 'custom') return;
      captionColorStyleSelect.value = 'custom';
      dispatchValueEvents(captionColorStyleSelect);
    }
  });
  initColorControl({
    input: captionBgColorInput,
    chipEl: captionBgColorLabel,
    label: 'Caption background color',
    enable: () => {
      if (captionEnabledInput && !captionEnabledInput.checked) {
        captionEnabledInput.checked = true;
        dispatchValueEvents(captionEnabledInput);
      }
      if (!captionBgStyleSelect) return;
      if (captionBgStyleSelect.value === 'custom') return;
      captionBgStyleSelect.value = 'custom';
      dispatchValueEvents(captionBgStyleSelect);
    }
  });

  const getRenderOptions = ({ forceSolidBackground = false } = {}) => ({
    dotStyle: state.dotStyle,
    cornerStyle: state.cornerStyle,
    ecc: state.ecc,
    marginModules: state.marginModules,
    fg: state.fg,
    bg: state.bg,
    transparent: forceSolidBackground ? false : state.transparent,
    centerMode: state.centerMode,
    logoImage: state.logoImage,
    logoDataUrl: state.logoDataUrl,
    logoSizePct: state.logoSizePct,
    logoPaddingPct: state.logoPaddingPct,
    logoShape: state.logoShape,
    logoPlateStyle: state.logoPlateStyle,
    logoPlateColor: state.logoPlateColor,
    logoBorderStyle: state.logoBorderStyle,
    logoBorderPct: state.logoBorderPct,
    logoBorderColor: state.logoBorderColor,
    centerText: state.centerText,
    centerTextWeight: state.centerTextWeight,
    centerTextColorStyle: state.centerTextColorStyle,
    centerTextColor: state.centerTextColor,
    captionEnabled: state.captionEnabled,
    captionText: state.captionText,
    captionSizePct: state.captionSizePct,
    captionAlign: state.captionAlign,
    captionColorStyle: state.captionColorStyle,
    captionColor: state.captionColor,
    captionBgStyle: state.captionBgStyle,
    captionBgColor: state.captionBgColor,
  });

  const analyzeReliability = (moduleCount) => {
    const warnings = [];
    const fgRgb = hexToRgb(state.fg);
    const bgRgb = hexToRgb(state.transparent ? '#FFFFFF' : state.bg);
    const ratio = contrastRatio(fgRgb, bgRgb);

    if (ratio < 3) {
      warnings.push({ level: 'high', text: `Very low contrast (≈${ratio.toFixed(1)}:1). Scanners may fail.` });
    } else if (ratio < 4.5) {
      warnings.push({ level: 'medium', text: `Low contrast (≈${ratio.toFixed(1)}:1). Improve contrast for reliability.` });
    }
    if (state.transparent) {
      warnings.push({ level: 'info', text: 'Transparent backgrounds are best for digital overlays. Use a solid background for print.' });
    }
    if (state.marginModules < 4) {
      warnings.push({ level: 'medium', text: `Quiet zone is ${state.marginModules}. Use at least 4 for safer scanning.` });
    }

    const centerHasText = state.centerMode === 'text' && !!String(state.centerText || '').trim();
    const centerHasImage = state.centerMode === 'image' && !!state.logoImage;
    let centerCoveragePct = 0;
    if (centerHasImage || centerHasText) {
      const { boxModules } = computeLogoBox(moduleCount, state.logoSizePct, state.logoPaddingPct);
      const cover = (boxModules * boxModules) / (moduleCount * moduleCount);
      centerCoveragePct = Math.round(cover * 100);
      if (state.ecc !== 'H' && centerCoveragePct >= 12) {
        warnings.push({ level: 'medium', text: `Center coverage is ~${centerCoveragePct}%. Use ECC H to protect hidden modules.` });
      }
      if (centerCoveragePct >= 18) {
        warnings.push({ level: 'high', text: `Center coverage is ~${centerCoveragePct}%. Reduce center size for safer scanning.` });
      } else if (centerCoveragePct >= 14) {
        warnings.push({ level: 'medium', text: `Center coverage is ~${centerCoveragePct}%. Consider reducing center size.` });
      }
    }

    if (moduleCount >= 69) {
      warnings.push({ level: 'info', text: `Dense QR (${moduleCount}×${moduleCount}) may need larger print size for reliable scans.` });
    }

    const worst = warnings.some(item => item.level === 'high')
      ? 'high'
      : (warnings.some(item => item.level === 'medium') ? 'medium' : (warnings.length ? 'info' : 'ok'));
    return {
      warnings,
      worst,
      contrastRatio: ratio,
      centerCoveragePct,
    };
  };

  const applyReliabilityFixes = () => {
    if (!state.moduleCount) return;
    const changes = [];
    const analysis = analyzeReliability(state.moduleCount);

    if (state.transparent) {
      state.transparent = false;
      changes.push('Set background to solid');
    }
    if (state.marginModules < 4) {
      state.marginModules = 4;
      changes.push('Set quiet zone to 4');
    }
    if (state.ecc !== 'H') {
      state.ecc = 'H';
      changes.push('Set ECC to H');
    }
    if (analysis.contrastRatio < 4.5) {
      const bgLum = relativeLuminance(hexToRgb(state.bg));
      state.fg = bgLum > 0.5 ? '#000000' : '#FFFFFF';
      if (contrastRatio(hexToRgb(state.fg), hexToRgb(state.bg)) < 4.5) {
        state.bg = state.fg === '#000000' ? '#FFFFFF' : '#000000';
      }
      changes.push('Adjusted foreground/background contrast');
    }
    if (analysis.centerCoveragePct >= 14 && (state.centerMode === 'image' || state.centerMode === 'text')) {
      const nextSize = Math.min(state.logoSizePct, 22);
      const nextPadding = Math.max(state.logoPaddingPct, 8);
      if (nextSize !== state.logoSizePct) {
        state.logoSizePct = nextSize;
        changes.push(`Reduced center size to ${nextSize}%`);
      }
      if (nextPadding !== state.logoPaddingPct) {
        state.logoPaddingPct = nextPadding;
        changes.push(`Increased center padding to ${nextPadding}%`);
      }
    }

    if (!changes.length) {
      setInlineStatus(fixStatusEl, 'No reliability fixes were needed.');
      return;
    }

    updateControlsFromState();
    scheduleRender();
    markSessionDirty();
    setInlineStatus(fixStatusEl, `Applied ${changes.length} fix${changes.length === 1 ? '' : 'es'}: ${changes.join(', ')}.`, 'success');
  };

  let verifyRunSeq = 0;
  const runScanVerification = async () => {
    const payload = String(state.data || '').trim();
    if (!payload || !state.darkModules) {
      setVerification('');
      return;
    }
    if (typeof window.BarcodeDetector !== 'function') {
      setVerification('This browser can’t check the QR code. Test it with your phone.', 'warn');
      return;
    }

    const thisRun = ++verifyRunSeq;
    setVerification('Verifying scan…', '');
    try {
      const size = 720;
      const probe = document.createElement('canvas');
      probe.width = size;
      probe.height = size;
      const pctx = probe.getContext('2d', { alpha: false });
      if (!pctx) throw new Error('verification-canvas');
      pctx.fillStyle = '#FFFFFF';
      pctx.fillRect(0, 0, size, size);
      const sourceSize = Math.min(canvas.width || 0, canvas.height || 0);
      if (!sourceSize) throw new Error('verification-source');
      pctx.drawImage(canvas, 0, 0, sourceSize, sourceSize, 0, 0, size, size);

      const detector = new window.BarcodeDetector({ formats: ['qr_code'] });
      const results = await detector.detect(probe);
      if (thisRun !== verifyRunSeq) return;
      if (!Array.isArray(results) || !results.length) {
        setVerification('Could not verify scan in-browser. Test with a phone camera before publishing.', 'warn');
        return;
      }
      const raw = String(results[0]?.rawValue || '').trim();
      if (raw === payload) {
        const risk = state.warnings.some(item => item.level === 'high' || item.level === 'medium');
        setVerification(risk ? 'Browser scan matched. Review scan risks before printing.' : 'Browser scan matched the content.', risk ? 'warn' : 'ok');
      } else {
        setVerification('Scanner detected a payload mismatch. Review styling/settings before export.', 'error');
      }
    } catch {
      if (thisRun !== verifyRunSeq) return;
      setVerification('Could not verify scan in-browser. Test with a phone camera before publishing.', 'warn');
    }
  };
  const scheduleScanVerification = debounce((revision) => {
    if (revision === verifyRunSeq) runScanVerification();
  }, 220);

  const updateEmptyPreviewCopy = () => {
    if (emptyTitle) emptyTitle.textContent = managedMode && linkedLoading
      ? 'Loading your saved QR…'
      : 'Your QR code will appear here';
    if (emptyDescription) emptyDescription.textContent = managedMode && !linkedLink
      ? (linkedLoading ? 'Your preview will be ready shortly.' : 'Create or select a link to preview its QR code.')
      : ({
        url: 'Enter a destination URL to see a preview.',
        text: 'Enter text to see a preview.',
        wifi: 'Enter your Wi-Fi network details to see a preview.',
        vcard: 'Enter contact details to see a preview.',
      }[getPayloadMode()]);
  };

  const setPreviewState = (value) => {
    if (stage) stage.dataset.previewState = value;
    const ready = value === 'ready';
    [downloadPngBtn, downloadButton, printTestButton, copyPngBtn, copySvgBtn].forEach(control => { control.disabled = !ready; });
    const identity = $('[data-qrtool-download-identity]');
    identity.hidden = !ready;
    if (ready) {
      const names = { url: 'Website link', text: 'Text', wifi: 'Wi-Fi network', vcard: 'Contact card' };
      $('[data-qrtool-download-title]').textContent = selectedPlacement()?.name || linkedLink?.label || names[getPayloadMode()];
      const address = $('[data-qrtool-download-url]');
      address.textContent = getPayloadMode() === 'url' ? state.data.replace(/^https?:\/\//i, '') : '';
      address.hidden = !address.textContent;
    }
    emptyOverlay?.classList.toggle('hide', value === 'ready');
    canvas.setAttribute('aria-hidden', value === 'ready' ? 'false' : 'true');
    technicalDetails.hidden = !ready;
    logoHint.hidden = !ready || state.centerMode !== 'image' || !state.logoImage;
    if (value === 'empty') updateEmptyPreviewCopy();
  };

  const previewError = (err, mode) => {
    const message = String(err?.message || err);
    if (message.includes('QR encoder missing')) return ['QR encoder unavailable', 'Refresh the page and try again.'];
    if (!/code length overflow/i.test(message)) return ['Preview unavailable', 'Could not create the QR code. Check your content and try again.'];
    return {
      url: ['URL too long', 'Shorten the destination URL and try again.'],
      text: ['Text too long', 'Use less text or link to a page with the full text.'],
      wifi: ['Wi-Fi details too long', 'Check the network name and password for extra text.'],
      vcard: ['Contact details too long', 'Remove optional fields or shorten the note.'],
    }[mode];
  };

  const websiteDestination = (value) => {
    const address = String(value || '').trim();
    if (!/^https?:\/\/[^/\\?#\s]/i.test(address) || /[\s\\]/.test(address)) return null;
    try { return new URL(address); } catch { return null; }
  };

  const invalidDirectUrl = (data) => (
    state.payloadMode === 'url' && !managedMode && !!data && !websiteDestination(data)
  );

  const render = () => {
    ++verifyRunSeq;
    const data = (state.data || '').trim();
    const invalid = invalidDirectUrl(data);
    const error = invalid ? 'Enter a full address starting with https:// or http://. For plain text, choose Text.' : '';
    if (invalid) dataInput.setAttribute('aria-invalid', 'true');
    else dataInput.removeAttribute('aria-invalid');
    if (urlError?.textContent !== error) setInlineStatus(urlError, error, 'error');
    if (!data || invalid) {
      state.qr = null;
      state.darkModules = null;
      state.moduleCount = 0;
      try {
        stage?.style?.setProperty('--qrtool-stage-ratio', '1');
      } catch {}
      setPreviewState(invalid ? 'error' : 'empty');
      if (invalid) {
        if (emptyTitle) emptyTitle.textContent = 'Check the destination URL';
        if (emptyDescription) emptyDescription.textContent = error;
      }
      metaEl.textContent = '';
      setWarnings([]);
      setVerification('');
      setInlineStatus(fixStatusEl, '');
      setInlineStatus($('#qrtool-quick-status'), '');
      setInlineStatus(exportStatusEl, '');

      if (autofixBtn) autofixBtn.disabled = true;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    let qrInstance;
    try {
      const encoder = window.qrcode;
      if (typeof encoder !== 'function') throw new Error('QR encoder missing');
      if (encoder.stringToBytesFuncs && encoder.stringToBytesFuncs['UTF-8']) {
        encoder.stringToBytes = encoder.stringToBytesFuncs['UTF-8'];
      }
      qrInstance = encoder(0, state.ecc);
      qrInstance.addData(data);
      qrInstance.make();
    } catch (err) {
      state.qr = null;
      state.darkModules = null;
      state.moduleCount = 0;
      setPreviewState('error');
      const [title, description] = previewError(err, getPayloadMode());
      emptyTitle.textContent = title;
      emptyDescription.textContent = description;
      metaEl.textContent = '';
      setWarnings([]);
      setVerification('');
      setInlineStatus(fixStatusEl, '');
      setInlineStatus($('#qrtool-quick-status'), '');
      setInlineStatus(exportStatusEl, '');
      if (autofixBtn) autofixBtn.disabled = true;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    const { moduleCount, darkModules } = buildDarkModules(qrInstance);
    state.qr = qrInstance;
    state.moduleCount = moduleCount;
    state.darkModules = darkModules;

    setPreviewState('ready');
    const version = Math.max(1, Math.round((moduleCount - 17) / 4));
    metaEl.textContent = `Version ${version} • ${moduleCount}×${moduleCount} modules • ECC ${state.ecc} • Quiet zone ${state.marginModules}`;

    const analysis = analyzeReliability(moduleCount);
    setWarnings(analysis.warnings);
    if (autofixBtn) autofixBtn.disabled = analysis.warnings.length === 0;

    renderQrToCanvas(canvas, { moduleCount, darkModules }, getRenderOptions());

    setVerification('Checking scan…');
    scheduleScanVerification(verifyRunSeq);
    schedulePersistLastConfig();
    scheduleSyncShareUrl();
  };

  const renderAfterEdit = debounce(render, 140);
  const scheduleRender = () => {
    ++verifyRunSeq;
    setVerification('');
    // Clear an old code immediately when its replacement cannot be exported.
    const data = (state.data || '').trim();
    if (!data || invalidDirectUrl(data)) render();
    else renderAfterEdit();
  };

  const applyTemplate = (name) => {
    const preset = TEMPLATES[name];
    if (!preset) return;
    state.dotStyle = preset.dotStyle;
    state.cornerStyle = preset.cornerStyle;
    state.ecc = preset.ecc;
    state.fg = preset.fg;
    state.bg = preset.bg;
    state.transparent = preset.transparent;
    updateControlsFromState();
    scheduleRender();
    markSessionDirty();
  };

  templateButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const name = btn.getAttribute('data-template');
      if (!name) return;
      templateButtons.forEach((b) => b.classList.toggle('is-active', b === btn));
      applyTemplate(name);
    });
  });

  const readStateFromControls = () => {
    state.uiMode = advancedOptions?.open
      ? 'advanced'
      : 'basic';

    state.payloadMode = getPayloadMode();
    state.payloadText = String(payloadTextInput?.value || '');
    state.wifiSsid = String(wifiSsidInput?.value || '');
    state.wifiAuth = String(wifiAuthSelect?.value || DEFAULTS.wifiAuth).toUpperCase();
    state.wifiPassword = String(wifiPasswordInput?.value || '');
    state.wifiHidden = !!wifiHiddenInput?.checked;
    state.vcardFirst = String(vcardFirstInput?.value || '');
    state.vcardLast = String(vcardLastInput?.value || '');
    state.vcardOrg = String(vcardOrgInput?.value || '');
    state.vcardTitle = String(vcardTitleInput?.value || '');
    state.vcardPhone = String(vcardPhoneInput?.value || '');
    state.vcardEmail = String(vcardEmailInput?.value || '');
    state.vcardWebsite = String(vcardWebsiteInput?.value || '');
    state.vcardAddress = String(vcardAddressInput?.value || '');
    state.vcardNote = String(vcardNoteInput?.value || '');
    state.data = getPayloadFromControls();
    if (payloadPreviewInput) payloadPreviewInput.value = state.data;

    state.dotStyle = dotStyleSelect.value;
    state.cornerStyle = cornerStyleSelect.value;
    state.ecc = eccSelect.value;
    state.marginModules = clamp(toInt(marginInput.value, DEFAULTS.marginModules), 2, 10);
    marginValue.textContent = String(state.marginModules);

    state.fg = normalizeHex(fgInput.value);
    state.bg = normalizeHex(bgInput.value);
    state.transparent = !!transparentInput.checked;
    fgLabel.textContent = normalizeHex(state.fg);
    bgLabel.textContent = normalizeHex(state.bg);

    const centerMode = centerModeSelect ? centerModeSelect.value : state.centerMode;
    state.centerMode = ['image', 'text', 'none'].includes(centerMode) ? centerMode : DEFAULTS.centerMode;
    if (basicLogoToggleInput && state.uiMode === 'basic') {
      const wantsLogo = !!basicLogoToggleInput.checked;
      if (wantsLogo && state.centerMode === 'none') state.centerMode = 'image';
      if (!wantsLogo) state.centerMode = 'none';
    }
    state.centerText = centerTextInput ? String(centerTextInput.value || '') : '';
    state.centerTextWeight = normalizeFontWeight(centerTextWeightSelect ? centerTextWeightSelect.value : state.centerTextWeight, DEFAULTS.centerTextWeight);
    state.centerTextColorStyle = centerTextColorStyleSelect && ['auto', 'custom'].includes(centerTextColorStyleSelect.value)
      ? centerTextColorStyleSelect.value
      : DEFAULTS.centerTextColorStyle;
    state.centerTextColor = normalizeHex(centerTextColorInput ? centerTextColorInput.value : state.centerTextColor);
    if (centerTextColorLabel) centerTextColorLabel.textContent = normalizeHex(state.centerTextColor);

    state.captionEnabled = !!(captionEnabledInput && captionEnabledInput.checked);
    state.captionText = captionTextInput ? String(captionTextInput.value || '') : '';
    state.captionSizePct = clamp(toInt(captionSizeInput ? captionSizeInput.value : state.captionSizePct, DEFAULTS.captionSizePct), 3, 10);
    if (captionSizeValue) captionSizeValue.textContent = `${state.captionSizePct}%`;
    const captionAlign = captionAlignSelect ? captionAlignSelect.value : state.captionAlign;
    state.captionAlign = ['left', 'center', 'right'].includes(captionAlign) ? captionAlign : DEFAULTS.captionAlign;
    const captionColorStyle = captionColorStyleSelect ? captionColorStyleSelect.value : state.captionColorStyle;
    state.captionColorStyle = ['auto', 'custom'].includes(captionColorStyle) ? captionColorStyle : DEFAULTS.captionColorStyle;
    const captionBgStyle = captionBgStyleSelect ? captionBgStyleSelect.value : state.captionBgStyle;
    state.captionBgStyle = ['auto', 'white', 'custom', 'none'].includes(captionBgStyle) ? captionBgStyle : DEFAULTS.captionBgStyle;
    state.captionColor = normalizeHex(captionColorInput ? captionColorInput.value : state.captionColor);
    if (captionColorLabel) captionColorLabel.textContent = normalizeHex(state.captionColor);
    state.captionBgColor = normalizeHex(captionBgColorInput ? captionBgColorInput.value : state.captionBgColor);
    if (captionBgColorLabel) captionBgColorLabel.textContent = normalizeHex(state.captionBgColor);

    state.logoSizePct = clamp(toInt(logoSizeInput.value, DEFAULTS.logoSizePct), 10, 30);
    logoSizeValue.textContent = `${state.logoSizePct}%`;
    state.logoPaddingPct = clamp(toInt(logoPaddingInput.value, DEFAULTS.logoPaddingPct), 6, 22);
    logoPaddingValue.textContent = `${state.logoPaddingPct}%`;

    const shape = logoShapeSelect.value;
    state.logoShape = ['rounded', 'square', 'circle'].includes(shape) ? shape : DEFAULTS.logoShape;

    const plateStyle = logoPlateStyleSelect.value;
    state.logoPlateStyle = ['auto', 'white', 'custom'].includes(plateStyle) ? plateStyle : DEFAULTS.logoPlateStyle;

    state.logoPlateColor = normalizeHex(logoPlateColorInput.value);
    logoPlateColorLabel.textContent = normalizeHex(state.logoPlateColor);

    const prevBorderStyle = state.logoBorderStyle;
    const borderStyle = logoBorderStyleSelect.value;
    state.logoBorderStyle = ['auto', 'custom', 'none'].includes(borderStyle) ? borderStyle : DEFAULTS.logoBorderStyle;
    state.logoBorderPct = clamp(toInt(logoBorderSizeInput.value, DEFAULTS.logoBorderPct), 0, 12);
    logoBorderSizeValue.textContent = `${state.logoBorderPct}%`;

    const plateBase = state.transparent ? '#FFFFFF' : state.bg;
    const plateHex = (() => {
      if (state.logoPlateStyle === 'white') return '#FFFFFF';
      if (state.logoPlateStyle === 'custom') return state.logoPlateColor;
      return plateBase;
    })();
    const autoBorderHex = rgbToHex(mixRgb(hexToRgb(plateHex), hexToRgb(state.fg), 0.18));

    if (prevBorderStyle === 'custom' && state.logoBorderStyle !== 'custom') {
      state.logoBorderColor = normalizeHex(logoBorderColorInput.value);
    }

    if (state.logoBorderStyle === 'custom') {
      if (prevBorderStyle === 'custom') {
        state.logoBorderColor = normalizeHex(logoBorderColorInput.value);
      } else if (state.logoBorderColor === DEFAULTS.logoBorderColor) {
        state.logoBorderColor = autoBorderHex;
      }
      logoBorderColorInput.value = state.logoBorderColor.toLowerCase();
      logoBorderColorLabel.textContent = normalizeHex(state.logoBorderColor);
    } else {
      logoBorderColorInput.value = autoBorderHex.toLowerCase();
      logoBorderColorLabel.textContent = normalizeHex(autoBorderHex);
    }
  };

  const clearLogo = () => {
    state.logoDataUrl = null;
    state.logoImage = null;
    if (logoInput) logoInput.value = '';
    updateControlsFromState();
    schedulePersistLastConfig();
    scheduleSyncShareUrl();
    markSessionDirty();
  };

  const blobToDataUrl = (blob) => new Promise((resolve, reject) => {
    if (!blob) {
      reject(new Error('No blob'));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Failed to read blob.'));
    reader.readAsDataURL(blob);
  });

  const loadLogoFromUrl = async (url, { markDirty = false, throwOnError = false, isCurrent = () => true } = {}) => {
    const src = String(url || '').trim();
    if (!src) return;

    try {
      let dataUrl = src;
      if (!src.startsWith('data:')) {
        const resp = await fetch(src, { method: 'GET', cache: 'force-cache' });
        if (!resp.ok) throw new Error(`Logo request failed (${resp.status})`);
        const blob = await resp.blob();
        dataUrl = await blobToDataUrl(blob);
      }

      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = () => reject(new Error('Logo could not be loaded. Try a different file.'));
        img.src = dataUrl;
      });
      if (!isCurrent()) return;
      state.logoDataUrl = dataUrl;
      state.logoImage = img;
      if (state.ecc !== 'H') state.ecc = 'H';
      updateControlsFromState();
      scheduleRender();
      schedulePersistLastConfig();
      scheduleSyncShareUrl();
      if (markDirty) markSessionDirty();
    } catch (err) {
      if (!isCurrent()) return;
      setWarning(err?.message || 'Logo could not be loaded.');
      if (throwOnError) throw err;
    }
  };

  const loadLogoFromFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const url = String(reader.result || '');
      const img = new Image();
      img.onload = () => {
        state.logoDataUrl = url;
        state.logoImage = img;
        if (state.ecc !== 'H') state.ecc = 'H';
        updateControlsFromState();
        readStateFromControls();
        scheduleRender();
        schedulePersistLastConfig();
        scheduleSyncShareUrl();
        markSessionDirty();
      };
      img.onerror = () => {
        clearLogo();
        setWarning('Logo could not be loaded. Try a different file.');
      };
      img.src = url;
    };
    reader.readAsDataURL(file);
  };

  const buildConfigSnapshot = ({ forShare = false } = {}) => {
    const snapshot = {
      linkedSlug: managedMode ? linkedLink?.slug || pendingLinkedSlug : '',
      urlMode: managedMode ? 'managed' : 'direct',
      destinationUrl: managedMode ? String(dataInput?.value || '') : '',
      linkTitle: managedMode ? String(linkTitleInput?.value || '') : '',
      uiMode: state.uiMode,
      payloadMode: state.payloadMode,
      payloadText: state.payloadText,
      wifiSsid: state.wifiSsid,
      wifiAuth: state.wifiAuth,
      wifiHidden: state.wifiHidden,
      vcardFirst: state.vcardFirst,
      vcardLast: state.vcardLast,
      vcardOrg: state.vcardOrg,
      vcardTitle: state.vcardTitle,
      vcardPhone: state.vcardPhone,
      vcardEmail: state.vcardEmail,
      vcardWebsite: state.vcardWebsite,
      vcardAddress: state.vcardAddress,
      vcardNote: state.vcardNote,
      ...(state.payloadMode === 'wifi' ? {} : { data: state.data }),
      dotStyle: state.dotStyle,
      cornerStyle: state.cornerStyle,
      ecc: state.ecc,
      marginModules: state.marginModules,
      fg: state.fg,
      bg: state.bg,
      transparent: state.transparent,
      centerMode: state.centerMode,
      logoSizePct: state.logoSizePct,
      logoPaddingPct: state.logoPaddingPct,
      logoShape: state.logoShape,
      logoPlateStyle: state.logoPlateStyle,
      logoPlateColor: state.logoPlateColor,
      logoBorderStyle: state.logoBorderStyle,
      logoBorderPct: state.logoBorderPct,
      logoBorderColor: state.logoBorderColor,
      centerText: state.centerText,
      centerTextWeight: state.centerTextWeight,
      centerTextColorStyle: state.centerTextColorStyle,
      centerTextColor: state.centerTextColor,
      captionEnabled: state.captionEnabled,
      captionText: state.captionText,
      captionSizePct: state.captionSizePct,
      captionAlign: state.captionAlign,
      captionColorStyle: state.captionColorStyle,
      captionColor: state.captionColor,
      captionBgStyle: state.captionBgStyle,
      captionBgColor: state.captionBgColor,
      filename: filenameInput ? String(filenameInput.value || '') : 'qr-code',
      imageSize: imageSizeSelect ? String(imageSizeSelect.value || '1024') : '1024',
      exportPreset: Object.entries(EXPORT_SIZE_BY_PRESET).find(([, size]) => size === toInt(imageSizeSelect?.value, 1024))?.[0] || 'custom',
    };

    const logoUrl = String(state.logoDataUrl || '').trim();
    if (logoUrl && (!forShare || (logoUrl.length <= 260 && !logoUrl.startsWith('data:')))) {
      snapshot.logoDataUrl = logoUrl;
    }
    return sanitizeConfigSnapshot(snapshot);
  };

  const applyConfigSnapshot = (input, { markDirty = false, skipShareSync = false, allowWifiPassword = false, skipLogoLoad = false } = {}) => {
    const config = input && typeof input === 'object' ? input : null;
    if (!config) return false;
    if (!linkedLink && !pendingLinkedSlug && config.urlMode === 'managed') managedMode = true;

    if (typeof config.uiMode === 'string') state.uiMode = config.uiMode === 'advanced' ? 'advanced' : 'basic';
    if (typeof config.payloadMode === 'string') state.payloadMode = ['url', 'text', 'wifi', 'vcard'].includes(config.payloadMode) ? config.payloadMode : state.payloadMode;
    if (typeof config.payloadText === 'string') state.payloadText = config.payloadText;
    if (typeof config.wifiSsid === 'string') state.wifiSsid = config.wifiSsid;
    if (typeof config.wifiAuth === 'string') state.wifiAuth = ['WPA', 'WEP', 'NOPASS', 'nopass'].includes(config.wifiAuth) ? String(config.wifiAuth).toUpperCase() : state.wifiAuth;
    if (allowWifiPassword && typeof config.wifiPassword === 'string') state.wifiPassword = config.wifiPassword;
    if (typeof config.wifiHidden === 'boolean') state.wifiHidden = config.wifiHidden;
    if (typeof config.vcardFirst === 'string') state.vcardFirst = config.vcardFirst;
    if (typeof config.vcardLast === 'string') state.vcardLast = config.vcardLast;
    if (typeof config.vcardOrg === 'string') state.vcardOrg = config.vcardOrg;
    if (typeof config.vcardTitle === 'string') state.vcardTitle = config.vcardTitle;
    if (typeof config.vcardPhone === 'string') state.vcardPhone = config.vcardPhone;
    if (typeof config.vcardEmail === 'string') state.vcardEmail = config.vcardEmail;
    if (typeof config.vcardWebsite === 'string') state.vcardWebsite = config.vcardWebsite;
    if (typeof config.vcardAddress === 'string') state.vcardAddress = config.vcardAddress;
    if (typeof config.vcardNote === 'string') state.vcardNote = config.vcardNote;
    if (typeof config.data === 'string' && state.payloadMode === 'url') state.data = config.data;

    if (typeof config.dotStyle === 'string') state.dotStyle = config.dotStyle;
    if (typeof config.cornerStyle === 'string') state.cornerStyle = config.cornerStyle;
    if (typeof config.ecc === 'string') state.ecc = config.ecc;
    if (Number.isFinite(Number(config.marginModules))) state.marginModules = clamp(toInt(config.marginModules, state.marginModules), 2, 10);
    if (typeof config.fg === 'string') state.fg = normalizeHex(config.fg);
    if (typeof config.bg === 'string') state.bg = normalizeHex(config.bg);
    if (typeof config.transparent === 'boolean') state.transparent = config.transparent;
    if (typeof config.centerMode === 'string') state.centerMode = ['image', 'text', 'none'].includes(config.centerMode) ? config.centerMode : state.centerMode;
    if (Number.isFinite(Number(config.logoSizePct))) state.logoSizePct = clamp(toInt(config.logoSizePct, state.logoSizePct), 10, 30);
    if (Number.isFinite(Number(config.logoPaddingPct))) state.logoPaddingPct = clamp(toInt(config.logoPaddingPct, state.logoPaddingPct), 6, 22);
    if (typeof config.logoShape === 'string') state.logoShape = ['rounded', 'square', 'circle'].includes(config.logoShape) ? config.logoShape : state.logoShape;
    if (typeof config.logoPlateStyle === 'string') state.logoPlateStyle = ['auto', 'white', 'custom'].includes(config.logoPlateStyle) ? config.logoPlateStyle : state.logoPlateStyle;
    if (typeof config.logoPlateColor === 'string') state.logoPlateColor = normalizeHex(config.logoPlateColor);
    if (typeof config.logoBorderStyle === 'string') state.logoBorderStyle = ['auto', 'custom', 'none'].includes(config.logoBorderStyle) ? config.logoBorderStyle : state.logoBorderStyle;
    if (Number.isFinite(Number(config.logoBorderPct))) state.logoBorderPct = clamp(toInt(config.logoBorderPct, state.logoBorderPct), 0, 12);
    if (typeof config.logoBorderColor === 'string') state.logoBorderColor = normalizeHex(config.logoBorderColor);
    if (typeof config.centerText === 'string') state.centerText = config.centerText;
    if (typeof config.centerTextWeight === 'string') state.centerTextWeight = normalizeFontWeight(config.centerTextWeight, state.centerTextWeight);
    if (typeof config.centerTextColorStyle === 'string') state.centerTextColorStyle = ['auto', 'custom'].includes(config.centerTextColorStyle) ? config.centerTextColorStyle : state.centerTextColorStyle;
    if (typeof config.centerTextColor === 'string') state.centerTextColor = normalizeHex(config.centerTextColor);
    if (typeof config.captionEnabled === 'boolean') state.captionEnabled = config.captionEnabled;
    if (typeof config.captionText === 'string') state.captionText = config.captionText;
    if (Number.isFinite(Number(config.captionSizePct))) state.captionSizePct = clamp(toInt(config.captionSizePct, state.captionSizePct), 3, 10);
    if (typeof config.captionAlign === 'string') state.captionAlign = ['left', 'center', 'right'].includes(config.captionAlign) ? config.captionAlign : state.captionAlign;
    if (typeof config.captionColorStyle === 'string') state.captionColorStyle = ['auto', 'custom'].includes(config.captionColorStyle) ? config.captionColorStyle : state.captionColorStyle;
    if (typeof config.captionColor === 'string') state.captionColor = normalizeHex(config.captionColor);
    if (typeof config.captionBgStyle === 'string') state.captionBgStyle = ['auto', 'white', 'custom', 'none'].includes(config.captionBgStyle) ? config.captionBgStyle : state.captionBgStyle;
    if (typeof config.captionBgColor === 'string') state.captionBgColor = normalizeHex(config.captionBgColor);
    if (typeof config.filename === 'string' && filenameInput) filenameInput.value = config.filename;
    if (typeof config.imageSize === 'string' && imageSizeSelect) imageSizeSelect.value = config.imageSize;
    if (!config.imageSize && EXPORT_SIZE_BY_PRESET[config.exportPreset] && imageSizeSelect) imageSizeSelect.value = String(EXPORT_SIZE_BY_PRESET[config.exportPreset]);

    const incomingLogo = typeof config.logoDataUrl === 'string' ? config.logoDataUrl.trim() : '';
    if (Object.prototype.hasOwnProperty.call(config, 'logoDataUrl') && !incomingLogo) {
      state.logoDataUrl = '';
      state.logoImage = null;
    }
    if (incomingLogo) {
      state.logoDataUrl = incomingLogo;
      state.logoImage = null;
    }

    if (managedMode && (linkedLink || pendingLinkedSlug)) {
      state.payloadMode = 'url';
      state.data = linkedLink ? window.ShortLinksClient.publicUrl(linkedLink.slug, { qr: true }) : '';
    }
    if (payloadModeSelect) payloadModeSelect.value = state.payloadMode;
    if (dataInput && state.payloadMode === 'url') dataInput.value = linkedLink?.destination
      || (managedMode && typeof config.destinationUrl === 'string' ? config.destinationUrl : state.data) || '';
    if (linkTitleInput && typeof config.linkTitle === 'string') linkTitleInput.value = config.linkTitle;
    updateControlsFromState();
    readStateFromControls();
    if (!skipLogoLoad && state.centerMode === 'image' && !state.logoImage && state.logoDataUrl) {
      loadLogoFromUrl(state.logoDataUrl, { markDirty: false }).catch(() => {});
    }
    scheduleRender();
    if (!skipShareSync) syncShareUrl();
    if (markDirty) markSessionDirty();
    return true;
  };

  const QR_DESIGN_KEYS = Object.freeze([
    'uiMode', 'dotStyle', 'cornerStyle', 'ecc', 'marginModules', 'fg', 'bg', 'transparent',
    'centerMode', 'logoSizePct', 'logoPaddingPct', 'logoShape', 'logoPlateStyle', 'logoPlateColor',
    'logoBorderStyle', 'logoBorderPct', 'logoBorderColor', 'centerText', 'centerTextWeight',
    'centerTextColorStyle', 'centerTextColor', 'captionEnabled', 'captionText', 'captionSizePct',
    'captionAlign', 'captionColorStyle', 'captionColor', 'captionBgStyle', 'captionBgColor',
    'filename', 'imageSize', 'exportPreset', 'logoDataUrl'
  ]);
  const selectQrDesign = (config) => Object.fromEntries(QR_DESIGN_KEYS
    .filter(key => config && Object.prototype.hasOwnProperty.call(config, key))
    .map(key => [key, config[key]]));
  const buildLinkedQrDesign = () => {
    const design = { schemaVersion: 1, ...selectQrDesign(buildConfigSnapshot()) };
    if (state.logoImage && state.centerMode === 'image'
      && (/^data:image\/svg\+xml/i.test(design.logoDataUrl || '') || String(design.logoDataUrl || '').length > 64000)) {
      const logoCanvas = document.createElement('canvas');
      const width = state.logoImage.naturalWidth || state.logoImage.width;
      const height = state.logoImage.naturalHeight || state.logoImage.height;
      const scale = Math.min(1, 384 / Math.max(width, height));
      logoCanvas.width = Math.max(1, Math.round(width * scale));
      logoCanvas.height = Math.max(1, Math.round(height * scale));
      logoCanvas.getContext('2d').drawImage(state.logoImage, 0, 0, logoCanvas.width, logoCanvas.height);
      design.logoDataUrl = logoCanvas.toDataURL('image/png');
    }
    const preview = linkedLink && state.darkModules ? buildPreviewDataUrl(256) : null;
    if (preview?.dataUrl) design.previewDataUrl = preview.dataUrl;
    if (new TextEncoder().encode(JSON.stringify(design)).length > 128 * 1024) {
      throw new Error('This logo is too large to save with your link. Use a smaller logo image, then save again.');
    }
    return design;
  };
  const currentDesignSignature = () => JSON.stringify(selectQrDesign(buildConfigSnapshot()));
  const syncLinkedUi = () => {
    const hasLink = managedMode && !!linkedLink;
    if (linkModeSelect) linkModeSelect.value = managedMode ? 'managed' : 'direct';
    if (linkModeSelect) linkModeSelect.disabled = linkedLoading;
    if (payloadModeSelect) payloadModeSelect.disabled = linkedLoading;
    if (linkedContext) linkedContext.hidden = !hasLink;
    if (managedCreate) managedCreate.hidden = !managedMode || hasLink || !!pendingLinkedSlug;
    if (designSave) designSave.hidden = !hasLink;
    if (saveDesignButton) saveDesignButton.disabled = linkedLoading || !hasLink;
    if (createManagedLinkButton) createManagedLinkButton.disabled = linkedLoading;
    const retryButton = $('[data-qrtool-retry-link]');
    if (retryButton) retryButton.hidden = !pendingLinkedSlug || linkedLoading;
    if (dataInput) dataInput.readOnly = hasLink || !!pendingLinkedSlug;
    if (destinationPickerOpen) destinationPickerOpen.hidden = hasLink || !!pendingLinkedSlug;
    if (exampleBtn) exampleBtn.hidden = hasLink || !!pendingLinkedSlug;
    if (clearBtn) clearBtn.hidden = hasLink || !!pendingLinkedSlug;
    if (linkHelp) linkHelp.textContent = managedMode
      ? 'Change the destination later and track QR visits. Your saved short link keeps the printed QR working.'
      : 'A direct QR always opens the URL you enter. Its destination cannot change after printing.';
    if (hasLink) {
      $('[data-qrtool-linked-title]').textContent = linkedLink.label || linkedLink.slug;
      $('[data-qrtool-linked-url]').textContent = window.ShortLinksClient.publicUrl(linkedLink.slug);
      const manage = $('[data-qrtool-manage-link]');
      const returnTo = window.ShortLinksClient.suiteReturn?.(new URLSearchParams(window.location.search).get('returnTo'));
      manage.href = returnTo || '/tools/short-links?link=' + encodeURIComponent(linkedLink.slug);
      manage.textContent = returnTo ? 'Return to application' : 'Manage link and view activity';
      dataInput.value = linkedLink.destination || '';
    }
    if (stage?.dataset.previewState !== 'error') updateEmptyPreviewCopy();
  };
  const showLinkError = (error, target = linkStatus) => {
    const needsAccess = error?.status === 401 || error?.status === 403;
    const message = error?.message || 'Unable to load this link. Please try again.';
    setInlineStatus(target, message, 'error');
    if (target === linkStatus) setInlineStatus($('#qrtool-export-status'), message, 'error');
    if (linkAccess && needsAccess) linkAccess.hidden = false;
    const pickerSignin = $('[data-qrtool-picker-signin]');
    if (pickerSignin) pickerSignin.hidden = !needsAccess;
  };
  const syncLinkedUrl = () => {
    const url = new URL(window.location.href);
    const slug = managedMode ? linkedLink?.slug || pendingLinkedSlug : '';
    if (slug) {
      if (url.searchParams.get('link') !== slug) url.searchParams.delete('placement');
      url.searchParams.set('link', slug);
      url.searchParams.delete('cfg');
    } else {
      url.searchParams.delete('link');
      url.searchParams.delete('placement');
      url.searchParams.delete('download');
    }
    window.history.replaceState({}, '', `${url.pathname}${url.search}${url.hash}`);
  };
  const loadLinkedLink = async (slug, { download = false } = {}) => {
    const requestId = ++linkedRequestId;
    const requestedSlug = String(slug || '').trim();
    pendingLinkedSlug = requestedSlug;
    linkedLink = null;
    managedMode = true;
    linkedLoading = true;
    setPayloadMode('url');
    dataInput.value = '';
    readStateFromControls();
    syncLinkedUi();
    syncLinkedUrl();
    render();
    setInlineStatus(linkStatus, 'Loading saved link and QR design…');
    setInlineStatus($('#qrtool-export-status'), '');
    try {
      if (!window.ShortLinksClient) throw new Error('Link management is unavailable. Reload this page to try again.');
      const result = await window.ShortLinksClient.get(pendingLinkedSlug);
      if (requestId !== linkedRequestId) return;
      const link = result.link;
      if (!link?.slug || !link.destination) throw new Error('This saved link could not be found. Choose another link.');
      linkedLink = link;
      const requestedPlacement = new URL(window.location.href).searchParams.get('placement');
      if (requestedPlacement && !selectedPlacement()) throw new Error('This placement could not be found. Reopen the QR code from its link.');
      pendingLinkedSlug = '';
      const design = link.qrDesign ? selectQrDesign(link.qrDesign) : {
        dotStyle: 'square', cornerStyle: 'square', fg: '#102c46', bg: '#FFFFFF',
        marginModules: 4, ecc: 'H', centerMode: 'none', captionEnabled: false, transparent: false,
        logoDataUrl: '', filename: link.slug.replace(/\//g, '-'), imageSize: '1024'
      };
      applyConfigSnapshot({ ...design, payloadMode: 'url', data: link.destination }, { skipShareSync: true, skipLogoLoad: true });
      if (state.centerMode === 'image' && state.logoDataUrl) {
        await loadLogoFromUrl(state.logoDataUrl, { markDirty: false, throwOnError: true, isCurrent: () => requestId === linkedRequestId });
      }
      if (requestId !== linkedRequestId) return;
      linkedLoading = false;
      readStateFromControls();
      syncLinkedUi();
      render();
      linkedDesignSaved = currentDesignSignature();
      setInlineStatus(designStatus, link.qrDesign ? 'Saved QR design loaded.' : 'Save this design with your link to reuse it on any device.');
      const unavailable = link.disabled || (link.expiresAt && Number(link.expiresAt) * 1000 <= Date.now());
      setInlineStatus(linkStatus, unavailable
        ? 'This link is paused or expired. Open Manage link to activate it before sharing your QR.'
        : 'QR linked. Manage the destination and activity from Links & QR Codes.', unavailable ? 'warning' : 'success');
      if (linkAccess) linkAccess.hidden = true;
      syncLinkedUrl();
      schedulePersistLastConfig();
      if (download) {
        activateTab('export');
        const url = new URL(window.location.href);
        url.searchParams.delete('download');
        window.history.replaceState({}, '', `${url.pathname}${url.search}${url.hash}`);
        downloadPngBtn.click();
      }
    } catch (error) {
      if (requestId !== linkedRequestId) return;
      linkedLoading = false;
      // Keep managed mode and its pending identity on errors; never export a stale direct QR.
      linkedLink = null;
      pendingLinkedSlug = requestedSlug;
      readStateFromControls();
      syncLinkedUi();
      render();
      showLinkError(error);
    }
  };

  const loadStoredPresets = () => {
    if (!storage) return [];
    try {
      const raw = storage.getItem(QR_PRESETS_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      if (!Array.isArray(parsed)) return [];
      const presets = parsed
        .filter(item => item && typeof item.name === 'string' && item.config && typeof item.config === 'object')
        .map(item => ({ ...item, config: sanitizeConfigSnapshot(item.config) }))
        .filter(item => item.config);
      try {
        storage.setItem(QR_PRESETS_STORAGE_KEY, JSON.stringify(presets));
      } catch {}
      return presets;
    } catch {
      return [];
    }
  };

  const persistPresets = (presets) => {
    if (!storage) return;
    try {
      const safePresets = (Array.isArray(presets) ? presets : [])
        .map(item => {
          if (!item || typeof item !== 'object') return null;
          const config = sanitizeConfigSnapshot(item.config);
          return config ? { ...item, config } : null;
        })
        .filter(Boolean);
      storage.setItem(QR_PRESETS_STORAGE_KEY, JSON.stringify(safePresets));
    } catch {}
  };

  let configPresets = loadStoredPresets();

  const renderPresetOptions = () => {
    if (!configListSelect) return;
    configListSelect.replaceChildren();
    if (!configPresets.length) {
      const option = document.createElement('option');
      option.value = '';
      option.textContent = 'No presets saved';
      configListSelect.appendChild(option);
      configListSelect.disabled = true;
      if (configApplyBtn) configApplyBtn.disabled = true;
      if (configDeleteBtn) configDeleteBtn.disabled = true;
      return;
    }
    configListSelect.disabled = false;
    configPresets.forEach((preset, index) => {
      const option = document.createElement('option');
      option.value = String(index);
      option.textContent = preset.name;
      configListSelect.appendChild(option);
    });
    if (configApplyBtn) configApplyBtn.disabled = false;
    if (configDeleteBtn) configDeleteBtn.disabled = false;
  };

  // Remember how a code looks between visits, never what someone typed into it.
  const selectRememberedSettings = (config) => {
    const { centerText, captionText, filename, ...style } = selectQrDesign(config);
    const { linkedSlug, urlMode, payloadMode } = config || {};
    return { linkedSlug, urlMode, payloadMode, ...style };
  };
  const persistLastConfig = () => {
    if (!storage) return;
    try {
      storage.setItem(QR_LAST_CONFIG_STORAGE_KEY, JSON.stringify(selectRememberedSettings(buildConfigSnapshot())));
    } catch {}
  };
  // Earlier versions saved the typed text too. Keep the settings and drop the rest.
  const readRememberedSettings = () => {
    if (!storage) return null;
    try {
      const raw = storage.getItem(QR_LAST_CONFIG_STORAGE_KEY);
      if (!raw) return null;
      const settings = selectRememberedSettings(JSON.parse(raw));
      storage.setItem(QR_LAST_CONFIG_STORAGE_KEY, JSON.stringify(settings));
      return settings;
    } catch {
      try { storage.removeItem(QR_LAST_CONFIG_STORAGE_KEY); } catch {}
      return null;
    }
  };
  const schedulePersistLastConfig = debounce(persistLastConfig, 220);

  // Only the Share button creates a link with content in it. A link that was
  // opened keeps working, but its content leaves the address bar.
  const syncShareUrl = () => {
    if (!window?.history?.replaceState) return;
    if (managedMode && (linkedLink || pendingLinkedSlug)) {
      syncLinkedUrl();
      return;
    }
    try {
      const url = new URL(window.location.href);
      if (!url.searchParams.has('cfg')) return;
      url.searchParams.delete('cfg');
      window.history.replaceState({}, '', `${url.pathname}${url.search}${url.hash}`);
    } catch {}
  };
  const scheduleSyncShareUrl = debounce(syncShareUrl, 260);

  const loadInitialLinkedLink = (slug, options = {}) => {
    // Account scripts follow this controller so its session hooks register first.
    if (document.readyState === 'loading' && !window.ToolsAuth) {
      pendingLinkedSlug = slug;
      managedMode = true;
      linkedLoading = true;
      dataInput.value = '';
      setPayloadMode('url');
      readStateFromControls();
      document.addEventListener('DOMContentLoaded', () => {
        if (document.contains(form)) loadLinkedLink(slug, options);
      }, { once: true });
      return;
    }
    loadLinkedLink(slug, options);
  };

  const restoreInitialConfig = () => {
    let applied = false;
    const beforeSignIn = window.SiteSessionDrafts?.read(QR_SIGN_IN_DRAFT_KEY);
    window.SiteSessionDrafts?.remove(QR_SIGN_IN_DRAFT_KEY);
    const remembered = readRememberedSettings();
    const saved = beforeSignIn ? { ...remembered, ...beforeSignIn } : remembered;
    try {
      const params = new URLSearchParams(window.location.search || '');
      const linkedSlug = params.get('link');
      if (linkedSlug) {
        loadInitialLinkedLink(linkedSlug, { download: params.get('download') === 'png' });
        return;
      }
      const token = params.get('cfg');
      if (token) {
        const decoded = decodeConfigToken(token);
        if (decoded) applied = applyConfigSnapshot(decoded, { markDirty: false, skipShareSync: true });
        syncShareUrl();
      }
    } catch {}
    if (applied || !saved) return;
    try {
      if (saved.linkedSlug) {
        loadInitialLinkedLink(saved.linkedSlug);
        return;
      }
      managedMode = saved.urlMode === 'managed';
      applyConfigSnapshot(saved, { markDirty: false, skipShareSync: true });
    } catch {}
  };

  const canvasToBlob = (sourceCanvas, type) => new Promise((resolve) => {
    sourceCanvas.toBlob((blob) => resolve(blob || null), type || 'image/png');
  });

  const buildExportArtifacts = async (format) => {
    if (getPayloadMode() === 'url' && managedMode && (linkedLoading || !linkedLink)) return null;
    readStateFromControls();
    render();
    if (!state.darkModules) return null;
    const size = clamp(toInt(imageSizeSelect.value, 1024), 128, 8192);
    const qr = { moduleCount: state.moduleCount, darkModules: state.darkModules };
    const options = getRenderOptions();
    const result = { size };
    if (format === 'pdf' || format === 'test' || format === 'zip') {
      const layout = format === 'test' ? 'test' : printLayoutSelect.value;
      result.pdfBytes = buildPdf(qr, getRenderOptions({ forceSolidBackground: true }), size, layout, printSizeSelect.value);
    }
    if (format === 'svg' || format === 'zip') result.svg = buildSvg(qr, options, size);
    if (format === 'png' || format === 'zip') {
      const output = document.createElement('canvas');
      output.width = output.height = size;
      renderQrToCanvas(output, qr, options);
      result.pngBlob = await canvasToBlob(output, 'image/png');
      if (!result.pngBlob) return null;
    }
    return result;
  };

  const handleControlMutation = () => {
    setInlineStatus(fixStatusEl, '');
    readStateFromControls();
    updateControlsFromState();
    scheduleRender();
    schedulePersistLastConfig();
    scheduleSyncShareUrl();
    syncLinkedUi();
    if (linkedLink && !linkedLoading && linkedDesignSaved && linkedDesignSaved !== currentDesignSignature()) {
      setInlineStatus(designStatus, 'Design changed. Save it to update the QR in your link library.');
    }
  };

  linkModeSelect?.addEventListener('change', () => {
    ++linkedRequestId;
    const destination = linkedLink?.destination || dataInput.value;
    linkedLink = null;
    pendingLinkedSlug = '';
    linkedLoading = false;
    managedMode = linkModeSelect.value === 'managed';
    dataInput.value = destination;
    setInlineStatus(linkStatus, '');
    if (linkAccess) linkAccess.hidden = true;
    syncLinkedUrl();
    handleControlMutation();
    render();
    markSessionDirty();
  });
  createManagedLinkButton?.addEventListener('click', async () => {
    const destination = websiteDestination(dataInput.value);
    if (!destination) {
      setInlineStatus(linkStatus, 'Enter a complete website URL, starting with https://.', 'error');
      dataInput.focus();
      return;
    }
    const requestId = ++linkedRequestId;
    linkedLoading = true;
    syncLinkedUi();
    setInlineStatus(linkStatus, 'Creating your link and QR…');
    try {
      if (!window.ShortLinksClient) throw new Error('Link management is unavailable. Reload this page to try again.');
      const result = await window.ShortLinksClient.create({
        destination: destination.toString(), label: String(linkTitleInput?.value || '').trim(),
        permanent: false, expiresAt: 0, qrDesign: buildLinkedQrDesign()
      });
      if (requestId !== linkedRequestId) return;
      if (!result.link?.slug) throw new Error('The link response was incomplete. Check your link library before trying again.');
      await loadLinkedLink(result.link.slug);
      if (linkedLink?.slug === result.link.slug) {
        try {
          await window.ShortLinksClient.update(linkedLink.slug, { qrDesign: buildLinkedQrDesign() });
          setInlineStatus(designStatus, 'QR design saved with your link.', 'success');
        } catch {
          setInlineStatus(designStatus, 'Your link was created. Choose Save QR design to save its library preview.', 'warning');
        }
      }
      shortlinksManifest = null;
      markSessionDirty();
    } catch (error) {
      if (requestId !== linkedRequestId) return;
      linkedLoading = false;
      syncLinkedUi();
      showLinkError(error);
    }
  });
  saveDesignButton?.addEventListener('click', async () => {
    if (!linkedLink || linkedLoading || getPayloadMode() !== 'url') return;
    const slug = linkedLink.slug;
    saveDesignButton.disabled = true;
    setInlineStatus(designStatus, 'Saving QR design…');
    try {
      readStateFromControls();
      render();
      const qrDesign = buildLinkedQrDesign();
      const savedSignature = currentDesignSignature();
      const result = await window.ShortLinksClient.update(slug, { qrDesign });
      if (linkedLink?.slug !== slug) return;
      linkedLink = result.link || linkedLink;
      linkedDesignSaved = savedSignature;
      setInlineStatus(designStatus, savedSignature === currentDesignSignature()
        ? 'QR design saved. Your link library now uses this design.'
        : 'Previous design saved. Save again to include your latest changes.', 'success');
      markSessionDirty();
    } catch (error) {
      showLinkError(error, designStatus);
    } finally {
      syncLinkedUi();
    }
  });
  const signInForLinks = async () => {
    closeShortlinksPicker();
    if (linkAccess) linkAccess.hidden = false;
    // Signing in leaves the page. Hold the unfinished code in this tab until it returns.
    // The logo stays with the saved settings because it can exceed a tab draft's limit.
    persistLastConfig();
    const { logoDataUrl, ...draft } = buildConfigSnapshot();
    window.SiteSessionDrafts?.write(QR_SIGN_IN_DRAFT_KEY, draft);
    try {
      if (!window.ToolsAuth?.signIn) throw new Error('Account sign-in is loading. Please try again in a moment.');
      await window.ToolsAuth.signIn();
    } catch (error) {
      showLinkError(error);
    }
  };
  $('[data-qrtool-link-signin]')?.addEventListener('click', signInForLinks);
  $('[data-qrtool-picker-signin]')?.addEventListener('click', signInForLinks);
  $('[data-qrtool-retry-link]')?.addEventListener('click', () => {
    if (pendingLinkedSlug) loadLinkedLink(pendingLinkedSlug, {
      download: new URLSearchParams(window.location.search).get('download') === 'png'
    });
  });
  $('[data-qrtool-connect-access]')?.addEventListener('click', async () => {
    const token = String(accessTokenInput?.value || '').trim();
    if (!token) {
      setInlineStatus(linkStatus, 'Enter your workspace access token.', 'error');
      accessTokenInput?.focus();
      return;
    }
    window.ShortLinksClient?.setToken(token, !!$('#qrtool-remember-access')?.checked);
    accessTokenInput.value = '';
    try {
      await loadShortlinksManifest();
      if (linkAccess) linkAccess.hidden = true;
      setInlineStatus(linkStatus, 'Workspace connected. You can create or select a link.', 'success');
      if (pendingLinkedSlug) await loadLinkedLink(pendingLinkedSlug);
    } catch (error) {
      showLinkError(error);
    }
  });
  const handleLinkAccessChanged = () => {
    shortlinksManifest = null;
    updateShortlinksPickerVisibility();
  };
  window.addEventListener('shortlinks:access-changed', handleLinkAccessChanged);
  document.addEventListener('tools:auth-changed', handleLinkAccessChanged);

  dataInput.addEventListener('input', () => {
    handleControlMutation();
  });

  if (payloadModeSelect) {
    payloadModeSelect.addEventListener('change', () => {
      if (getPayloadMode() !== 'url') {
        ++linkedRequestId;
        linkedLoading = false;
        linkedLink = null;
        pendingLinkedSlug = '';
        managedMode = false;
        syncLinkedUrl();
      }
      setPayloadMode(getPayloadMode());
      handleControlMutation();
      if (payloadModeSelect.value === 'url') dataInput?.focus();
      if (payloadModeSelect.value === 'text') payloadTextInput?.focus();
      if (payloadModeSelect.value === 'wifi') wifiSsidInput?.focus();
      if (payloadModeSelect.value === 'vcard') vcardFirstInput?.focus();
    });
  }

  advancedOptions?.addEventListener('toggle', () => {
    const nextMode = advancedOptions.open ? 'advanced' : 'basic';
    if (state.uiMode === nextMode) return;
    state.uiMode = nextMode;
    if (document.body) document.body.dataset.qrtoolUiMode = nextMode;
    schedulePersistLastConfig();
    scheduleSyncShareUrl();
    markSessionDirty();
  });
  if (autofixBtn) {
    autofixBtn.addEventListener('click', () => {
      applyReliabilityFixes();
    });
  }

  if (payloadCopyBtn) {
    payloadCopyBtn.addEventListener('click', async () => {
      const payload = String(payloadPreviewInput?.value || '');
      if (!payload.trim()) return;
      try {
        await navigator.clipboard.writeText(payload);
        setInlineStatus(exportStatusEl, 'Payload copied to clipboard.', 'success');
      } catch {
        setInlineStatus(exportStatusEl, 'Clipboard unavailable. Copy from the payload box manually.', 'warning');
      }
    });
  }

  imageSizeSelect?.addEventListener('change', handleControlMutation);

  if (basicLogoToggleInput) {
    basicLogoToggleInput.addEventListener('change', () => {
      handleControlMutation();
    });
  }

  [
    payloadTextInput,
    wifiSsidInput,
    wifiAuthSelect,
    wifiPasswordInput,
    wifiHiddenInput,
    vcardFirstInput,
    vcardLastInput,
    vcardOrgInput,
    vcardTitleInput,
    vcardPhoneInput,
    vcardEmailInput,
    vcardWebsiteInput,
    vcardAddressInput,
    vcardNoteInput,
    dotStyleSelect,
    cornerStyleSelect,
    eccSelect,
    marginInput,
    fgInput,
    bgInput,
    transparentInput,
    centerModeSelect,
    logoSizeInput,
    logoPaddingInput,
    logoShapeSelect,
    logoPlateStyleSelect,
    logoPlateColorInput,
    logoBorderStyleSelect,
    logoBorderSizeInput,
    logoBorderColorInput,
    centerTextInput,
    centerTextWeightSelect,
    centerTextColorStyleSelect,
    centerTextColorInput,
    captionEnabledInput,
    captionTextInput,
    captionSizeInput,
    captionAlignSelect,
    captionColorStyleSelect,
    captionBgStyleSelect,
    captionColorInput,
    captionBgColorInput,
  ].filter(Boolean).forEach((el) => {
    el.addEventListener('input', () => {
      handleControlMutation();
    });
    el.addEventListener('change', () => {
      handleControlMutation();
    });
  });

  exampleBtn.addEventListener('click', () => {
    applyDataValue('https://example.com/campaign?utm_source=brochure&utm_medium=qr');
    dataInput.focus();
    dataInput.setSelectionRange(dataInput.value.length, dataInput.value.length);
  });

  clearBtn.addEventListener('click', () => {
    const mode = getPayloadMode();
    if (mode === 'url') {
      applyDataValue('', { forceUrlMode: false });
      dataInput.focus();
      return;
    }
    if (mode === 'text' && payloadTextInput) payloadTextInput.value = '';
    if (mode === 'wifi') {
      if (wifiSsidInput) wifiSsidInput.value = '';
      if (wifiPasswordInput) wifiPasswordInput.value = '';
      if (wifiHiddenInput) wifiHiddenInput.checked = false;
    }
    if (mode === 'vcard') {
      [vcardFirstInput, vcardLastInput, vcardOrgInput, vcardTitleInput, vcardPhoneInput, vcardEmailInput, vcardWebsiteInput, vcardAddressInput, vcardNoteInput]
        .filter(Boolean)
        .forEach((input) => {
          input.value = '';
        });
    }
    handleControlMutation();
  });

  if (centerTextClearBtn && centerTextInput) {
    centerTextClearBtn.addEventListener('click', () => {
      centerTextInput.value = '';
      readStateFromControls();
      updateControlsFromState();
      scheduleRender();
      markSessionDirty();
      centerTextInput.focus();
    });
  }

  if (destinationPickerOpen && destinationModal) {
    destinationPickerOpen.addEventListener('click', () => {
      openDestinationPicker();
    });
  }

  if (destinationModalClose) {
    destinationModalClose.addEventListener('click', () => {
      closeDestinationPicker();
    });
  }

  if (destinationModal) {
    destinationModal.addEventListener('click', (event) => {
      if (event.target === destinationModal) closeDestinationPicker();
    });
  }

  if (destinationSearch) {
    destinationSearch.addEventListener('input', () => {
      renderDestinations();
    });
  }

  if (shortlinksPickerOpen && shortlinksModal) {
    shortlinksPickerOpen.addEventListener('click', () => {
      openShortlinksPicker();
    });
  }

  if (shortlinksModalClose) {
    shortlinksModalClose.addEventListener('click', () => {
      closeShortlinksPicker();
    });
  }

  if (shortlinksModal) {
    shortlinksModal.addEventListener('click', (event) => {
      if (event.target === shortlinksModal) closeShortlinksPicker();
    });
  }

  if (shortlinksSearch) {
    shortlinksSearch.addEventListener('input', () => {
      renderShortlinks();
    });
  }

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (shortlinksModal && shortlinksModal.classList.contains('active')) {
      closeShortlinksPicker();
      return;
    }
    if (destinationModal && destinationModal.classList.contains('active')) {
      closeDestinationPicker();
    }
  });

  window.addEventListener('storage', (event) => {
    if (!event || event.storageArea !== window.localStorage) return;
    if (event.key === SHORTLINKS_TOKEN_STORAGE_KEY) {
      shortlinksManifest = null;
      updateShortlinksPickerVisibility();
      return;
    }
    if (event.key === QR_PRESETS_STORAGE_KEY) {
      configPresets = loadStoredPresets();
      renderPresetOptions();
    }
  });

  updateShortlinksPickerVisibility();

  renderPresetOptions();

  if (configSaveBtn) {
    configSaveBtn.addEventListener('click', () => {
      const name = String(configNameInput?.value || '').trim();
      if (!name) {
        setInlineStatus(configStatusEl, 'Enter a preset name first.', 'warning');
        return;
      }
      const snapshot = buildConfigSnapshot();
      const existingIdx = configPresets.findIndex(item => item.name.toLowerCase() === name.toLowerCase());
      const entry = { name, config: snapshot, savedAt: Date.now() };
      if (existingIdx >= 0) configPresets[existingIdx] = entry;
      else configPresets.unshift(entry);
      persistPresets(configPresets);
      renderPresetOptions();
      if (configListSelect) configListSelect.value = String(existingIdx >= 0 ? existingIdx : 0);
      setInlineStatus(configStatusEl, `Preset "${name}" saved.`, 'success');
    });
  }

  if (configApplyBtn) {
    configApplyBtn.addEventListener('click', () => {
      const idx = toInt(configListSelect?.value, -1);
      if (idx < 0 || idx >= configPresets.length) {
        setInlineStatus(configStatusEl, 'Choose a preset to apply.', 'warning');
        return;
      }
      const ok = applyConfigSnapshot(configPresets[idx].config, { markDirty: true });
      setInlineStatus(configStatusEl, ok ? `Applied preset "${configPresets[idx].name}".` : 'Preset could not be applied.', ok ? 'success' : 'error');
    });
  }

  if (configDeleteBtn) {
    configDeleteBtn.addEventListener('click', () => {
      const idx = toInt(configListSelect?.value, -1);
      if (idx < 0 || idx >= configPresets.length) {
        setInlineStatus(configStatusEl, 'Choose a preset to delete.', 'warning');
        return;
      }
      const removed = configPresets.splice(idx, 1)[0];
      persistPresets(configPresets);
      renderPresetOptions();
      setInlineStatus(configStatusEl, `Deleted preset "${removed?.name || 'preset'}".`, 'success');
    });
  }

  if (configExportBtn) {
    configExportBtn.addEventListener('click', () => {
      const json = JSON.stringify(buildConfigSnapshot(), null, 2);
      downloadBlob(new Blob([json], { type: 'application/json;charset=utf-8' }), `${fileNameSafe(filenameInput.value || 'qr-code')}-config.json`);
      setInlineStatus(configStatusEl, 'Exported config JSON.', 'success');
    });
  }

  if (configImportBtn && configImportFileInput) {
    configImportBtn.addEventListener('click', () => {
      configImportFileInput.value = '';
      configImportFileInput.click();
    });
    configImportFileInput.addEventListener('change', async () => {
      const file = configImportFileInput.files && configImportFileInput.files[0];
      if (!file) return;
      try {
        const text = await file.text();
        const parsed = JSON.parse(text);
        const ok = applyConfigSnapshot(parsed, { markDirty: true, allowWifiPassword: true });
        setInlineStatus(configStatusEl, ok ? `Imported "${file.name}".` : 'Config import failed.', ok ? 'success' : 'error');
      } catch {
        setInlineStatus(configStatusEl, 'Invalid config JSON file.', 'error');
      }
    });
  }

  if (configShareBtn) {
    configShareBtn.addEventListener('click', async () => {
      const token = encodeConfigToken(buildConfigSnapshot({ forShare: true }));
      if (!token) {
        setInlineStatus(configStatusEl, 'Could not generate share token.', 'error');
        return;
      }
      if (token.length > 1800) {
        setInlineStatus(configStatusEl, 'Config is too large for URL sharing. Export JSON instead.', 'warning');
        return;
      }
      const url = new URL(window.location.href);
      url.searchParams.set('cfg', token);
      const shareUrl = url.toString();
      try {
        await navigator.clipboard.writeText(shareUrl);
        setInlineStatus(configStatusEl, 'Share link copied to clipboard.', 'success');
      } catch {
        setInlineStatus(configStatusEl, shareUrl, 'warning');
      }
      scheduleSyncShareUrl();
    });
  }

  logoInput.addEventListener('change', () => {
    const file = logoInput.files && logoInput.files[0];
    loadLogoFromFile(file);
  });

  logoRemoveBtn.addEventListener('click', () => {
    clearLogo();
    scheduleRender();
  });

  window.addEventListener('resize', debounce(() => {
    if (!stage.isConnected) return;
    placePreview(document.body.dataset.qrtoolView);
    if (!state.darkModules) return;
    render();
  }, 160));

  const syncExportFormat = () => {
    const format = formatSelect.value;
    downloadButton.textContent = 'Download ' + format.toUpperCase();
    $('[data-qrtool-print-controls]').hidden = format !== 'pdf';
    $('[data-qrtool-label-size]').hidden = printLayoutSelect.value === 'artwork';
    printTestButton.hidden = printLayoutSelect.value === 'artwork';
    setInlineStatus(exportStatusEl, '');
  };

  let exportPending = false;
  const downloadFormat = async (format, status = exportStatusEl) => {
    if (exportPending || !state.darkModules) return;
    exportPending = true;
    const base = fileNameSafe(filenameInput.value);
    try {
      const artifacts = await buildExportArtifacts(format);
      if (!artifacts) throw new Error('Unable to prepare the file. Check the QR preview.');
      if (format === 'png') {
        downloadBlob(artifacts.pngBlob, base + '.png');
      } else if (format === 'svg') {
        downloadBlob(new Blob([artifacts.svg], { type: 'image/svg+xml;charset=utf-8' }), base + '.svg');
      } else if (format === 'pdf' || format === 'test') {
        downloadBlob(new Blob([artifacts.pdfBytes], { type: 'application/pdf' }), base + (format === 'test' ? '-print-test.pdf' : '.pdf'));
      } else if (format === 'zip') {
        if (!buildZipBytes) throw new Error('Could not prepare the ZIP. Individual formats remain available.');
        const zip = buildZipBytes([
          { name: base + '.png', data: new Uint8Array(await artifacts.pngBlob.arrayBuffer()) },
          { name: base + '.svg', data: artifacts.svg },
          { name: base + '.pdf', data: artifacts.pdfBytes },
        ]);
        downloadBlob(new Blob([zip], { type: 'application/zip' }), base + '-exports.zip');
      }
      const message = format === 'test' ? 'Test PDF downloaded. Print at Actual size (100%) and scan the code.'
        : format === 'pdf' ? 'PDF downloaded. Print at Actual size (100%).' : format.toUpperCase() + ' downloaded.';
      setInlineStatus(status, message, 'success');
    } catch (error) {
      setInlineStatus(status, error.message || 'The download could not be prepared.', 'error');
    } finally {
      exportPending = false;
    }
  };

  formatSelect.addEventListener('change', syncExportFormat);
  printLayoutSelect.addEventListener('change', syncExportFormat);
  $('[data-qrtool-open-download]').addEventListener('click', () => activateTab('export', true));
  $('[data-qrtool-back]').addEventListener('click', () => activateTab(document.body.dataset.qrtoolReturnTab || 'generate', true));
  downloadPngBtn.addEventListener('click', () => downloadFormat('png', document.body.dataset.qrtoolView === 'export' ? exportStatusEl : $('#qrtool-quick-status')));
  downloadButton.addEventListener('click', () => downloadFormat(formatSelect.value));
  printTestButton.addEventListener('click', () => downloadFormat('test'));

  if (copyPngBtn) {
    copyPngBtn.addEventListener('click', async () => {
      if (!state.darkModules) return;
      const artifacts = await buildExportArtifacts('png');
      if (!artifacts) {
        setInlineStatus(exportStatusEl, 'Could not create PNG copy.', 'error');
        return;
      }
      if (!navigator.clipboard || typeof window.ClipboardItem !== 'function') {
        downloadBlob(artifacts.pngBlob, `${fileNameSafe(filenameInput.value)}.png`);
        setInlineStatus(exportStatusEl, 'Clipboard API unavailable. Downloaded PNG instead.', 'warning');
        return;
      }
      try {
        await navigator.clipboard.write([new window.ClipboardItem({ 'image/png': artifacts.pngBlob })]);
        setInlineStatus(exportStatusEl, 'PNG copied to clipboard.', 'success');
      } catch {
        setInlineStatus(exportStatusEl, 'Copy failed in this browser. Use Download PNG.', 'error');
      }
    });
  }

  if (copySvgBtn) {
    copySvgBtn.addEventListener('click', async () => {
      if (!state.darkModules) return;
      const artifacts = await buildExportArtifacts('svg');
      if (!artifacts) {
        setInlineStatus(exportStatusEl, 'Could not create SVG copy.', 'error');
        return;
      }
      try {
        await navigator.clipboard.writeText(artifacts.svg);
        setInlineStatus(exportStatusEl, 'SVG markup copied to clipboard.', 'success');
      } catch {
        setInlineStatus(exportStatusEl, 'Clipboard unavailable for SVG markup.', 'error');
      }
    });
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
  });

  syncExportFormat();
  initTabs();
  setUiMode(DEFAULTS.uiMode);
  setPayloadMode(DEFAULTS.payloadMode);
  readStateFromControls();
  restoreInitialConfig();
  updateControlsFromState();
  syncLinkedUi();
  if (!linkedLoading && state.centerMode === 'image' && !state.logoImage && state.logoDataUrl) {
    loadLogoFromUrl(state.logoDataUrl, { markDirty: false }).catch(() => {});
  }
  scheduleRender();

  const captureSummary = () => {
    if (stage.dataset.previewState === 'error') return emptyTitle.textContent;
    const meta = String(metaEl?.textContent || '').trim();
    const quality = String(qualityEl?.textContent || '').trim();
    const parts = [meta, quality].filter(Boolean);
    return parts.join(' · ');
  };

  const buildPreviewDataUrl = (maxDim = 420) => {
    if (!state.darkModules) return null;
    try {
      const srcW = canvas.width || 0;
      const srcH = canvas.height || 0;
      if (!srcW || !srcH) return null;
      const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
      const w = Math.max(1, Math.round(srcW * scale));
      const h = Math.max(1, Math.round(srcH * scale));
      const preview = document.createElement('canvas');
      preview.width = w;
      preview.height = h;
      const pctx = preview.getContext('2d', { alpha: true });
      if (!pctx) return null;
      pctx.drawImage(canvas, 0, 0, w, h);
      const dataUrl = preview.toDataURL('image/png');
      if (!dataUrl.startsWith('data:image/png')) return null;
      return { dataUrl, width: w, height: h };
    } catch {
      return null;
    }
  };

  document.addEventListener('tools:session-capture', (event) => {
    const detail = event?.detail;
    if (detail?.toolId !== TOOL_ID) return;
    const payload = detail?.payload;
    if (!payload || typeof payload !== 'object') return;

    const summary = captureSummary();
    payload.outputSummary = summary || 'QR code';

    const isWifiPayload = state.payloadMode === 'wifi';
    const data = String(state.data || '').trim();
    payload.inputs = isWifiPayload
      ? {
          'Payload type': 'WI-FI',
          'Network name': String(state.wifiSsid || '').trim(),
          Security: String(state.wifiAuth || 'WPA').toUpperCase(),
          Hidden: state.wifiHidden ? 'Yes' : 'No',
          ...(captionEnabledInput?.checked ? { Caption: String(captionTextInput?.value || '').trim() } : {}),
        }
      : {
          'Payload type': String(state.payloadMode || 'url').toUpperCase(),
          Data: data,
          ...(captionEnabledInput?.checked ? { Caption: String(captionTextInput?.value || '').trim() } : {}),
        };

    if (isWifiPayload) {
      if (detail.snapshot && typeof detail.snapshot === 'object') {
        if (detail.snapshot.fields && typeof detail.snapshot.fields === 'object') {
          delete detail.snapshot.fields['qrtool-payload-preview'];
        }
        if (detail.snapshot.fieldMeta && Array.isArray(detail.snapshot.fieldMeta.outputs)) {
          detail.snapshot.fieldMeta.outputs = detail.snapshot.fieldMeta.outputs
            .filter(key => key !== 'qrtool-payload-preview');
        }
        delete detail.snapshot.output;
      }
      delete payload.output;
      return;
    }

    const preview = buildPreviewDataUrl(420);
    if (preview?.dataUrl) {
      payload.output = {
        kind: 'image',
        mime: 'image/png',
        dataUrl: preview.dataUrl,
        width: preview.width,
        height: preview.height,
        summary
      };
    }
  });

  document.addEventListener('tools:session-applied', (event) => {
    if (event?.detail?.toolId === TOOL_ID && managedMode && (linkedLink || pendingLinkedSlug)) {
      setPayloadMode('url');
      syncLinkedUi();
      readStateFromControls();
      scheduleRender();
      return;
    }
    if (event?.detail?.toolId !== TOOL_ID || getPayloadMode() !== 'wifi') return;
    if (wifiPasswordInput) wifiPasswordInput.value = '';
    state.wifiPassword = '';
    readStateFromControls();
    updateControlsFromState();
    scheduleRender();
    schedulePersistLastConfig();
    scheduleSyncShareUrl();
  });
})();
