(() => {
  'use strict';

  window.__toolsAccountBundleLoaded = true;

  const ACTIVE_SESSION_PREFIX = 'toolsActiveSession:';
  const AUTO_SAVE_MS = 20 * 1000;
  const AUTO_SAVE_DEBOUNCE_MS = 1000;

  const TOOL_CATALOG = {
    'word-frequency': { name: 'Stopword-Free Word Frequency', href: '/tools/word-frequency' },
    'text-compare': { name: 'Text Compare', href: '/tools/text-compare' },
    'point-of-view-checker': { name: 'Point of View Checker', href: '/tools/point-of-view-checker' },
    'oxford-comma-checker': { name: 'Oxford Comma Checker', href: '/tools/oxford-comma-checker' },
    'background-remover': { name: 'Background Remover', href: '/tools/background-remover' },
    'nbsp-cleaner': { name: 'Non-breaking Space Cleaner', href: '/tools/nbsp-cleaner' },
    'qr-code-generator': { name: 'QR Code Generator', href: '/tools/qr-code-generator' },
    'image-optimizer': { name: 'Image Optimizer', href: '/tools/image-optimizer' },
    'screen-recorder': { name: 'Screen Recorder', href: '/tools/screen-recorder' },
    'resume-suite': { name: 'Resume Suite', href: '/tools/resume-suite' },
    'job-application-tracker': { name: 'Job Application Tracker', href: '/tools/job-application-tracker' },
    'short-links': { name: 'Links & QR codes', href: '/tools/short-links' },
    'aws-status': { name: 'System Status', href: '/tools/system-status' },
    'utm-batch-builder': { name: 'UTM Batch Builder', href: '/tools/utm-batch-builder' },
    'campaign-creative-tracker': { name: 'Campaign Creative Tracker', href: '/tools/campaign-creative-tracker' },
    'ga4-utm-performance': { name: 'GA4 UTM Performance', href: '/tools/ga4-utm-performance' },
    'transcribe': { name: 'File Transcriber', href: '/tools/transcribe' },
    'opencode': { name: 'OpenCode', href: '/tools/opencode' },
    'watermark-remover': { name: 'Watermark Remover', href: '/tools/watermark-remover' },
    'conversation-archive': { name: 'Conversation archive', href: '/tools/conversation-archive' },
    'whisper-transcribe-monitor': { name: 'File Transcriber', href: '/tools/transcribe' }
  };

  const TOOL_ACCOUNT_CAPABILITIES = {
    'job-application-tracker': { persistence: 'custom' },
    'resume-suite': { persistence: 'custom' },
    'short-links': { persistence: 'none', embedded: true },
    'aws-status': { persistence: 'none', trackOpen: false },
    'opencode': { persistence: 'none', trackOpen: false },
    'watermark-remover': { persistence: 'none', trackOpen: false },
    'conversation-archive': { persistence: 'none', trackOpen: false },
    'transcribe': { persistence: 'custom', signInMode: 'popup' },
    'whisper-transcribe-monitor': { persistence: 'custom', signInMode: 'popup' }
  };

  const SESSION_PRIVACY_NOTES = {
    'image-optimizer': 'Settings, file names, and result summaries save automatically; image files stay on your device.',
    'screen-recorder': 'Recording settings and result summaries save automatically; the recording stays on your device.',
    'background-remover': 'Settings, file names, and a small processed-image preview save automatically to your account.',
    'qr-code-generator': 'QR content and a preview save automatically. Wi-Fi passwords and their QR preview are excluded.'
  };

  const getToolAccountCapabilities = ({ page, toolId, autosaveMode } = {}) => {
    const normalizedMode = String(autosaveMode || '').trim().toLowerCase();
    const configured = TOOL_ACCOUNT_CAPABILITIES[toolId] || {};
    let persistence = (!toolId || page === 'tools-dashboard') ? 'none' : (configured.persistence || 'autosave');

    if (!configured.persistence && ['true', 'on', '1'].includes(normalizedMode)) persistence = 'autosave';
    if (!configured.persistence && ['false', 'off', '0'].includes(normalizedMode)) persistence = 'none';

    return {
      persistence,
      savePrivacyNote: SESSION_PRIVACY_NOTES[toolId] || 'Inputs, settings, and available results save automatically to your account while signed in.',
      embedded: configured.embedded === true,
      trackOpen: configured.trackOpen !== false,
      signInMode: configured.signInMode || 'redirect',
      showToolsLink: Boolean((toolId && page !== 'short-links') || page === 'tools-dashboard')
    };
  };

  const $ = (sel, root = document) => root.querySelector(sel);

  const enhanceAccountDisclosures = (root) => {
    if (!window.SiteMotion?.height) return;
    root.querySelectorAll('details.tools-session-details, details.tools-session-advanced, details.tools-session-field, details.tools-sessions-more').forEach((details) => {
      if (details.dataset.motionDisclosure) return;
      const summary = details.querySelector(':scope > summary');
      if (!summary) return;
      const content = document.createElement('div');
      content.className = 'tools-disclosure-content';
      [...details.childNodes].filter((node) => node !== summary).forEach((node) => content.appendChild(node));
      details.appendChild(content);
      details.dataset.motionDisclosure = 'true';
      let expanded = details.open;
      content.hidden = !expanded;
      content.inert = !expanded;
      summary.setAttribute('aria-expanded', String(expanded));
      summary.addEventListener('click', (event) => {
        event.preventDefault();
        expanded = !expanded;
        if (expanded) details.open = true;
        if (!expanded && content.contains(document.activeElement)) summary.focus({ preventScroll: true });
        content.inert = !expanded;
        summary.setAttribute('aria-expanded', String(expanded));
        window.SiteMotion.height(content, expanded, {
          onFinish: () => { details.open = expanded; }
        });
      });
      // Preserve native opening (for example, browser find-in-page) as well.
      details.addEventListener('toggle', () => {
        if (details.open === expanded || content.dataset.motionState === 'closing') return;
        expanded = details.open;
        window.SiteMotion.cancel(content);
        content.hidden = !expanded;
        content.inert = !expanded;
        summary.setAttribute('aria-expanded', String(expanded));
      });
    });
  };

  const isPersonalAccordionToolsPage = () => {
    const body = document.body;
    if (!body) return false;

    const audience = cleanText(body.dataset.audience).toLowerCase();
    const page = cleanText(body.dataset.page).toLowerCase();
    const hasInlineToolsAccount = Boolean(document.querySelector(
      '[data-home-library-view="tools"] [data-tools-account="dock"]'
    ));
    if (page === 'home' && audience === 'personal' && hasInlineToolsAccount) return true;

    if (!body.classList?.contains('personal-accordion-page')) return false;

    const category = cleanText(body.dataset.personalCategory).toLowerCase();
    if (category) return category === 'tools';

    return audience === 'personal' && (page === 'tools' || body.classList.contains('tools-tool-page'));
  };

  const getToolInfo = (toolId) => {
    const known = TOOL_CATALOG[toolId];
    if (known) return known;
    return { name: toolId || 'Tool', href: toolId ? `/tools/${toolId}` : '/tools' };
  };

  const formatTime = (ts) => {
    const numeric = Number(ts) || 0;
    if (!numeric) return '';
    try {
      return new Date(numeric).toLocaleString();
    } catch {
      return '';
    }
  };

  const escapeHtml = (value) => String(value || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');

  const cleanText = (value) => String(value || '').replace(/\s+/g, ' ').trim();

  const logAsyncError = (scope, err) => {
    const label = String(scope || '').trim() || 'async';
    try {
      console.warn(`[tools-account-ui] ${label}`, err);
    } catch {}
  };

  const syncModalOpenBodyClass = () => {
    const hasActiveModal = !!document.querySelector('.modal.active, .modal[data-motion-state="closing"]');
    document.body.classList.toggle('modal-open', hasActiveModal);
  };

  const getFocusableModalElements = (root) => {
    if (!root) return [];
    const selector = [
      'a[href]',
      'button:not([disabled])',
      'input:not([disabled]):not([type="hidden"])',
      'select:not([disabled])',
      'textarea:not([disabled])',
      '[tabindex]:not([tabindex="-1"])'
    ].join(',');

    return Array.from(root.querySelectorAll(selector))
      .filter((el) => {
        if (!el || el.closest('[inert]') || el.getAttribute('aria-hidden') === 'true') return false;
        const style = window.getComputedStyle ? window.getComputedStyle(el) : null;
        if (style && (style.display === 'none' || style.visibility === 'hidden')) return false;
        return !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
      });
  };

  const createModalController = ({ modalEl, contentEl }) => {
    let restoreFocusEl = null;
    const accessibility = window.createModalAccessibility?.(modalEl);

    const isOpen = () => !!modalEl?.classList?.contains('active') || modalEl?.dataset.motionState === 'closing';

    const open = () => {
      const activeEl = document.activeElement;
      if (!modalEl.contains(activeEl)) restoreFocusEl = activeEl && activeEl !== document.body ? activeEl : null;
      accessibility?.show();
      modalEl.removeAttribute('inert');
      modalEl.classList.add('active');
      modalEl.setAttribute('aria-hidden', 'false');
      syncModalOpenBodyClass();
      try {
        contentEl?.focus();
      } catch {}
      accessibility?.isolateBackground();
    };

    const close = ({ restoreFocus = true, immediate = false, onFinish: afterClose } = {}) => {
      if (modalEl.dataset.motionState === 'closing' && !immediate && restoreFocus) return;
      const onFinish = () => {
        if (restoreFocus) {
          const target = restoreFocusEl && document.contains(restoreFocusEl) && !restoreFocusEl.closest('[hidden], [inert]')
            ? restoreFocusEl : document.querySelector('[data-tools-action="open-account"]');
          try { target?.focus({ preventScroll: true }); } catch {}
        }
        restoreFocusEl = null;
        afterClose?.();
      };
      if (accessibility) {
        accessibility.hide({ onFinish, immediate: immediate || !restoreFocus });
      } else {
        modalEl.classList.remove('active');
        onFinish();
        modalEl.setAttribute('aria-hidden', 'true');
        modalEl.setAttribute('inert', '');
        syncModalOpenBodyClass();
      }
    };

    const trapFocus = (event) => {
      if ((!isOpen() && modalEl.dataset.motionState !== 'closing') || event.key !== 'Tab') return false;
      const focusable = getFocusableModalElements(modalEl);
      if (!focusable.length) {
        event.preventDefault();
        try {
          contentEl?.focus();
        } catch {}
        return true;
      }

      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const activeEl = document.activeElement;
      if (event.shiftKey && (!activeEl || activeEl === first || !modalEl.contains(activeEl))) {
        event.preventDefault();
        last.focus();
        return true;
      }
      if (!event.shiftKey && (!activeEl || activeEl === last || !modalEl.contains(activeEl))) {
        event.preventDefault();
        first.focus();
        return true;
      }
      return false;
    };

    close({ restoreFocus: false });

    return {
      open,
      close,
      isOpen,
      trapFocus
    };
  };

  const getDocTitlePrefix = () => {
    const title = cleanText(document.title);
    if (!title) return '';
    const sep = ' | ';
    const idx = title.indexOf(sep);
    if (idx < 0) return title;
    return cleanText(title.slice(0, idx));
  };

  const getMetaDescription = () => {
    const el = document.querySelector('meta[name="description"]');
    return cleanText(el?.getAttribute?.('content'));
  };

  const firstSentence = (text, maxChars = 140) => {
    const s = cleanText(text);
    if (!s) return '';
    const m = s.match(/^(.+?[.!?])(\s|$)/);
    const sentence = m ? cleanText(m[1]) : s;
    if (sentence.length <= maxChars) return sentence;
    return `${sentence.slice(0, maxChars).trimEnd()}…`;
  };

  const formatIsoDateTime = (ts) => {
    const numeric = Number(ts) || 0;
    if (!numeric) return '';
    try {
      return new Date(numeric).toISOString();
    } catch {
      return '';
    }
  };

  const downloadTextFile = ({ filename, text, mime = 'text/plain;charset=utf-8' } = {}) => {
    const safeName = String(filename || 'download.txt').trim() || 'download.txt';
    const data = String(text ?? '');
    let blob;
    try {
      blob = new Blob([data], { type: mime });
    } catch {
      return;
    }

    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = safeName;
    link.rel = 'noopener';
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const toCsvCell = (value) => {
    const raw = String(value ?? '');
    const needsQuotes = /[",\n\r]/.test(raw);
    const escaped = raw.replace(/"/g, '""');
    return needsQuotes ? `"${escaped}"` : escaped;
  };

  const parseTagsInput = (value) => {
    const raw = Array.isArray(value) ? value : String(value || '').split(/[,\n]/g);
    const tags = [];
    const seen = new Set();
    raw.forEach((tag) => {
      const cleaned = cleanText(tag);
      if (!cleaned) return;
      const key = cleaned.toLowerCase();
      if (seen.has(key)) return;
      seen.add(key);
      tags.push(cleaned);
    });
    return tags;
  };

  const getToolsVisibilityContext = () => {
    const authApi = window.ToolsAuth || {};
    const auth = typeof authApi.getAuth === 'function' ? authApi.getAuth() : null;
    const authed = typeof authApi.authIsValid === 'function' ? authApi.authIsValid(auth) : false;
    const admin = authed && typeof authApi.isAdmin === 'function' ? authApi.isAdmin(auth) : false;
    return { authed: !!authed, admin: !!admin };
  };

  const isToolVisibleForContext = (visibilityRule, context) => {
    const rule = cleanText(visibilityRule).toLowerCase();
    if (!rule || rule === 'public') return true;
    if (rule === 'authed' || rule === 'authenticated' || rule === 'logged-in') return !!context.authed;
    if (rule === 'admin' || rule === 'admins') return !!context.admin;
    return false;
  };

  const applyToolsCatalogVisibility = () => {
    const page = cleanText(document.body?.dataset?.page);
    if (page !== 'tools') return;

    const context = getToolsVisibilityContext();
    if (document.querySelector('[data-directory-workbench="tools"]')) {
      return;
    }
    const cards = [...document.querySelectorAll('[data-tools-visibility]')];

    cards.forEach((card) => {
      const visibilityRule = card?.dataset?.toolsVisibility || '';
      const visible = isToolVisibleForContext(visibilityRule, context);
      if (visible) {
        card.removeAttribute('hidden');
        card.removeAttribute('aria-hidden');
      } else {
        card.setAttribute('hidden', '');
        card.setAttribute('aria-hidden', 'true');
      }
    });

    const categories = [...document.querySelectorAll('.tools-category')];
    const railLinks = [...document.querySelectorAll('[data-tools-category-link]')];
    let visibleToolCount = 0;
    categories.forEach((category) => {
      const toolCards = [...category.querySelectorAll('.tool-card')];
      if (!toolCards.length) return;
      const visibleCards = toolCards.filter(card => !card.hasAttribute('hidden'));
      const hasVisibleCards = visibleCards.length > 0;
      const railLink = railLinks.find(link => link.dataset.toolsCategoryLink === category.id);
      const railCount = railLink?.querySelector('[data-tools-category-count]');

      visibleToolCount += visibleCards.length;
      if (hasVisibleCards) {
        category.removeAttribute('hidden');
        railLink?.removeAttribute('hidden');
        railLink?.removeAttribute('aria-hidden');
      } else {
        category.setAttribute('hidden', '');
        railLink?.setAttribute('hidden', '');
        railLink?.setAttribute('aria-hidden', 'true');
      }
      if (railCount) {
        railCount.textContent = `${visibleCards.length} ${visibleCards.length === 1 ? 'tool' : 'tools'}`;
      }
    });

    const directoryStat = document.querySelector('[data-tools-directory-stat]');
    const directoryStatLabel = document.querySelector('[data-tools-directory-stat-label]');
    if (directoryStat) {
      const availabilityLabel = context.authed ? 'available' : 'public';
      directoryStat.textContent = String(visibleToolCount);
      if (directoryStatLabel) {
        directoryStatLabel.textContent = `${availabilityLabel} ${visibleToolCount === 1 ? 'tool' : 'tools'}`;
      }
    }
  };

  const applyToolsAuthenticatedContentVisibility = () => {
    const context = getToolsVisibilityContext();
    const gatedElements = document.querySelectorAll('[data-tools-auth-only], [data-tools-admin-only]');

    gatedElements.forEach((el) => {
      const controlledByToolScript = el.hasAttribute('data-tools-resume');
      const visible = el.hasAttribute('data-tools-admin-only') ? context.admin : context.authed;
      if (visible) {
        el.removeAttribute('aria-hidden');
        if (!controlledByToolScript) el.removeAttribute('hidden');
      } else {
        el.setAttribute('hidden', '');
        el.setAttribute('aria-hidden', 'true');
      }
    });
  };

  const ensureToolsHero = ({ pageId }) => {
    const id = cleanText(pageId);
    if (!id) return;

    const body = document.body;
    const datasetTitle = cleanText(body?.dataset?.toolsTitle);
    const datasetEyebrow = cleanText(body?.dataset?.toolsEyebrow);

    const hero = (() => {
      const existing = document.querySelector('.tools-hero');
      if (existing) return existing;

      const section = document.createElement('section');
      section.className = 'tools-hero';
      section.innerHTML = '<div class="wrapper"></div>';

      const headerHost = document.querySelector('#combined-header-nav');
      if (headerHost && headerHost.insertAdjacentElement) {
        headerHost.insertAdjacentElement('afterend', section);
        return section;
      }

      const skip = document.querySelector('.skip-link');
      if (skip && skip.insertAdjacentElement) {
        skip.insertAdjacentElement('afterend', section);
        return section;
      }

      document.body.insertBefore(section, document.body.firstChild);
      return section;
    })();

    const wrapper = (() => {
      const existing = hero.querySelector('.wrapper');
      if (existing) return existing;
      const created = document.createElement('div');
      created.className = 'wrapper';
      while (hero.firstChild) created.appendChild(hero.firstChild);
      hero.appendChild(created);
      return created;
    })();

    const titleText = datasetTitle
      || cleanText(wrapper.querySelector('h1')?.textContent)
      || cleanText(wrapper.querySelector('h1.visually-hidden')?.textContent)
      || cleanText(getDocTitlePrefix())
      || cleanText(getToolInfo(id)?.name)
      || id;

    const eyebrowText = datasetEyebrow
      || cleanText(wrapper.querySelector('.hero-eyebrow')?.textContent)
      || (() => {
        const description = firstSentence(getMetaDescription());
        if (!description) return titleText;
        if (description.toLowerCase().startsWith(titleText.toLowerCase())) return description;
        return `${titleText} - ${description}`;
      })();

    let eyebrowEl = wrapper.querySelector('.hero-eyebrow');
    if (!eyebrowEl) {
      eyebrowEl = document.createElement('p');
      eyebrowEl.className = 'hero-eyebrow';
      wrapper.insertBefore(eyebrowEl, wrapper.firstChild);
    }
    if (!cleanText(eyebrowEl.textContent)) eyebrowEl.textContent = eyebrowText;

    let titleEl = wrapper.querySelector('h1') || wrapper.querySelector('h1.visually-hidden');
    if (!titleEl) {
      titleEl = document.createElement('h1');
      titleEl.className = 'visually-hidden';
      wrapper.appendChild(titleEl);
    }
    if (!cleanText(titleEl.textContent)) titleEl.textContent = titleText;
  };

  const getSessionParam = () => {
    try {
      const url = new URL(window.location.href);
      return url.searchParams.get('session') || '';
    } catch {
      return '';
    }
  };

  const setSessionParam = (sessionId) => {
    try {
      const url = new URL(window.location.href);
      if (sessionId) {
        url.searchParams.set('session', sessionId);
      } else {
        url.searchParams.delete('session');
      }
      const query = url.searchParams.toString();
      const next = query ? `${url.pathname}?${query}${url.hash}` : `${url.pathname}${url.hash}`;
      window.history.replaceState({}, document.title, next);
    } catch {}
  };

  const activeSessionKey = (toolId) => {
    const auth = window.ToolsAuth?.getAuth?.();
    const owner = window.ToolsAuth?.authIsValid?.(auth) ? window.ToolsAuth.getUser(auth)?.sub : '';
    return owner && toolId ? `${ACTIVE_SESSION_PREFIX}${encodeURIComponent(owner)}:${toolId}` : '';
  };

  const getActiveSessionId = (toolId) => {
    const key = activeSessionKey(toolId);
    if (!key) return '';
    try {
      return (localStorage.getItem(key) || '').trim();
    } catch {
      return '';
    }
  };

  const setActiveSessionId = (toolId, sessionId) => {
    const key = activeSessionKey(toolId);
    if (!key) return;
    try {
      if (sessionId) {
        localStorage.setItem(key, sessionId);
      } else {
        localStorage.removeItem(key);
      }
    } catch {}
  };

  const clearActiveSessionIds = () => {
    const auth = window.ToolsAuth?.getAuth?.();
    const owner = window.ToolsAuth?.authIsValid?.(auth) ? window.ToolsAuth.getUser(auth)?.sub : '';
    if (!owner) return;
    const prefix = `${ACTIVE_SESSION_PREFIX}${encodeURIComponent(owner)}:`;
    const pendingPrefix = `toolsPendingDraft:${encodeURIComponent(owner)}:`;
    try {
      for (let index = localStorage.length - 1; index >= 0; index -= 1) {
        const key = String(localStorage.key(index) || '');
        if (key.startsWith(prefix) || key.startsWith(pendingPrefix)) localStorage.removeItem(key);
      }
    } catch {}
  };

  const dispatchValueEvents = (el) => {
    if (!el) return;
    try { el.dispatchEvent(new Event('input', { bubbles: true })); } catch {}
    try { el.dispatchEvent(new Event('change', { bubbles: true })); } catch {}
  };

  const serializeToolFields = (root, { draftOnly = false } = {}) => {
    const fields = {};
    if (!root) return fields;

    const elements = [...root.querySelectorAll('input, textarea, select')];
    const seenRadioNames = new Set();

    elements.forEach((el) => {
      if (!el || el.disabled) return;
      if (draftOnly && (el.readOnly || el.closest('[data-no-draft]') || /^(?:blob:|data:(?:image|audio|video|application)\/)/i.test(el.value || ''))) return;
      const tag = String(el.tagName || '').toLowerCase();
      const type = tag === 'input' ? String(el.type || '').toLowerCase() : '';

      if (tag === 'input') {
        if (['file', 'password', 'button', 'submit', 'reset', 'image', 'hidden'].includes(type)) return;
      }

      const key = (type === 'radio')
        ? String(el.name || '').trim()
        : String(el.id || el.name || '').trim();
      if (!key) return;

      if (type === 'radio') {
        if (seenRadioNames.has(key)) return;
        seenRadioNames.add(key);
        const checked = root.querySelector(`input[type="radio"][name="${CSS.escape(key)}"]:checked`);
        if (!checked) return;
        fields[key] = { kind: 'radio', value: String(checked.value || '').trim() };
        return;
      }

      if (type === 'checkbox') {
        fields[key] = { kind: 'checkbox', checked: !!el.checked, value: String(el.value || '') };
        return;
      }

      if (tag === 'select' && el.multiple) {
        const values = [...el.options].filter(opt => opt.selected).map(opt => String(opt.value || ''));
        fields[key] = { kind: 'multi', values };
        return;
      }

      fields[key] = { kind: 'value', value: String(el.value || '') };
    });

    return fields;
  };

  const classifyToolFields = (root) => {
    const meta = { inputs: [], outputs: [], settings: [] };
    if (!root) return meta;

    const elements = [...root.querySelectorAll('input, textarea, select')];
    const seenRadioNames = new Set();

    const pushUnique = (arr, value) => {
      if (!value) return;
      if (arr.includes(value)) return;
      arr.push(value);
    };

    elements.forEach((el) => {
      if (!el || el.disabled) return;
      const tag = String(el.tagName || '').toLowerCase();
      const type = tag === 'input' ? String(el.type || '').toLowerCase() : '';

      if (tag === 'input') {
        if (['file', 'password', 'button', 'submit', 'reset', 'image', 'hidden'].includes(type)) return;
      }

      const key = (type === 'radio')
        ? String(el.name || '').trim()
        : String(el.id || el.name || '').trim();
      if (!key) return;

      if (type === 'radio') {
        if (seenRadioNames.has(key)) return;
        seenRadioNames.add(key);
        pushUnique(meta.settings, key);
        return;
      }

      if (tag === 'select') {
        pushUnique(meta.settings, key);
        return;
      }

      if (type === 'checkbox') {
        pushUnique(meta.settings, key);
        return;
      }

      const readOnly = Boolean(el.readOnly || el.hasAttribute('readonly'));
      if (readOnly) {
        pushUnique(meta.outputs, key);
        return;
      }

      if (tag === 'textarea') {
        pushUnique(meta.inputs, key);
        return;
      }

      if (tag === 'input' && ['text', 'search', 'url', 'email', 'tel'].includes(type)) {
        pushUnique(meta.inputs, key);
        return;
      }

      pushUnique(meta.settings, key);
    });

    return meta;
  };

  const applyToolFields = (root, fields) => {
    if (!root || !fields || typeof fields !== 'object') return;
    Object.entries(fields).forEach(([key, payload]) => {
      if (!key || !payload || typeof payload !== 'object') return;
      const kind = String(payload.kind || '').trim();

      if (kind === 'radio') {
        const value = String(payload.value || '');
        const radios = [...root.querySelectorAll(`input[type="radio"][name="${CSS.escape(key)}"]`)];
        radios.forEach((radio) => {
          radio.checked = String(radio.value || '') === value;
          dispatchValueEvents(radio);
        });
        return;
      }

      const byId = root.querySelector(`#${CSS.escape(key)}`);
      const target = byId || root.querySelector(`[name="${CSS.escape(key)}"]`);
      if (!target) return;

      const type = String(target.type || '').toLowerCase();
      if (kind === 'checkbox' && type === 'checkbox') {
        target.checked = !!payload.checked;
        dispatchValueEvents(target);
        return;
      }

      if (kind === 'multi' && String(target.tagName || '').toLowerCase() === 'select' && target.multiple) {
        const values = Array.isArray(payload.values) ? payload.values.map(v => String(v)) : [];
        [...target.options].forEach((opt) => {
          opt.selected = values.includes(String(opt.value || ''));
        });
        dispatchValueEvents(target);
        return;
      }

      if (kind === 'value' && !['file', 'password'].includes(type)) {
        target.value = String(payload.value || '');
        dispatchValueEvents(target);
      }
    });
  };

  const buildSnapshot = ({ toolId, root, output, inputs }) => {
    const snapshot = {
      version: 3,
      toolId,
      capturedAt: Date.now(),
      fields: serializeToolFields(root),
      fieldMeta: classifyToolFields(root)
    };
    if (inputs && typeof inputs === 'object') snapshot.inputs = inputs;
    if (typeof output !== 'undefined') snapshot.output = output;
    return snapshot;
  };

  const captureToolPayload = ({ toolId, root, sessionId, snapshot }) => {
    const payload = { outputSummary: '', output: undefined, inputs: undefined };
    if (!toolId || !root) return payload;
    try {
      const detail = {
        toolId,
        root,
        sessionId: sessionId || '',
        snapshot,
        payload
      };
      root.dispatchEvent(new CustomEvent('tools:session-capture', { detail, bubbles: true }));
    } catch {}
    return payload;
  };

  const notifySessionApplied = ({ toolId, root, sessionId, snapshot }) => {
    if (!toolId || !root) return;
    try {
      const detail = { toolId, root, sessionId: sessionId || '', snapshot };
      root.dispatchEvent(new CustomEvent('tools:session-applied', { detail, bubbles: true }));
    } catch {}
  };

  const createDisclosureController = ({ rootEl, triggerEl, panelEl } = {}) => {
    const setExpanded = (nextExpanded) => {
      if (!rootEl || !triggerEl || !panelEl) return;
      triggerEl.setAttribute('aria-expanded', String(nextExpanded));
      if (!nextExpanded && panelEl.contains(document.activeElement)) triggerEl.focus({ preventScroll: true });
      panelEl.toggleAttribute('inert', !nextExpanded);
      rootEl.classList.toggle('is-open', nextExpanded);
      if (window.SiteMotion) window.SiteMotion.presence(panelEl, nextExpanded);
      else panelEl.toggleAttribute('hidden', !nextExpanded);
    };

    const isOpen = () => triggerEl?.getAttribute('aria-expanded') === 'true';
    const close = ({ restoreFocus = false } = {}) => {
      if (!isOpen()) return;
      setExpanded(false);
      if (restoreFocus && !triggerEl.hidden) triggerEl.focus({ preventScroll: true });
    };
    const open = () => setExpanded(true);
    const toggle = () => (isOpen() ? close() : open());

    const handleKeydown = (event) => {
      if (event.key !== 'Escape' || !isOpen()) return;
      event.preventDefault();
      close({ restoreFocus: true });
    };
    const handleFocusout = (event) => {
      if (!isOpen() || (event.relatedTarget && rootEl.contains(event.relatedTarget))) return;
      window.setTimeout(() => {
        if (!rootEl.contains(document.activeElement)) close();
      }, 0);
    };
    const handlePointerdown = (event) => {
      if (isOpen() && !rootEl?.contains(event.target)) close();
    };

    triggerEl?.addEventListener('click', toggle);
    rootEl?.addEventListener('keydown', handleKeydown);
    rootEl?.addEventListener('focusout', handleFocusout);
    document.addEventListener('pointerdown', handlePointerdown);

    return {
      close,
      isOpen,
      open,
      toggle,
      destroy: () => {
        close();
        window.SiteMotion?.finish(panelEl);
        triggerEl?.removeEventListener('click', toggle);
        rootEl?.removeEventListener('keydown', handleKeydown);
        rootEl?.removeEventListener('focusout', handleFocusout);
        document.removeEventListener('pointerdown', handlePointerdown);
      }
    };
  };

  const ensureAccountBarStructure = ({ barEl, capabilities } = {}) => {
    if (!barEl) return null;
    const suppressToolsContext = capabilities?.suppressToolsContext === true;
    let toolControlsEl = barEl.querySelector('[data-tools-account="tool-controls"]') ||
      barEl.parentElement?.querySelector('[data-tools-account="tool-controls"]') || null;
    let structureEl = barEl.querySelector('[data-tools-account="structure"]');

    if (!structureEl) {
      barEl.innerHTML = `
        <div class="tools-account-structure" data-tools-account="structure">
          ${suppressToolsContext ? '' : `<nav class="tools-account-context" data-tools-account="context" aria-label="Tool navigation">
            <a class="tools-account-tools-link" href="/tools"><span aria-hidden="true">←</span><span>All tools</span></a>
          </nav>`}
          <div class="tools-account-actions" data-tools-account="actions" role="group" aria-label="Account actions">
            <button type="button" class="btn-secondary" data-tools-action="sign-in">Sign in</button>
            <div class="tools-account-signed-in-actions" data-tools-account="signed-in-actions" hidden>
              <button type="button" class="btn-secondary tools-account-trigger" data-tools-action="open-account" aria-haspopup="dialog">Account</button>
              <button type="button" class="btn-secondary tools-account-signout" data-tools-action="sign-out">Sign out</button>
            </div>
            <p class="tools-account-status tools-account-feedback" data-tools-account="status" role="status" aria-live="polite" aria-atomic="true" hidden></p>
          </div>
          <div class="tools-account-extensions" data-tools-account="extensions" hidden>
          </div>
        </div>
      `.trim();
      structureEl = barEl.querySelector('[data-tools-account="structure"]');
    }

    if (suppressToolsContext) {
      structureEl?.querySelector('[data-tools-account="context"]')?.remove();
    }

    const extensionsEl = structureEl?.querySelector('[data-tools-account="extensions"]') || null;
    if (!toolControlsEl) {
      toolControlsEl = barEl.parentElement?.querySelector('[data-tools-account="tool-controls"]') || null;
    }
    if (toolControlsEl && extensionsEl && toolControlsEl.parentElement !== extensionsEl) {
      extensionsEl.appendChild(toolControlsEl);
    }
    if (toolControlsEl) {
      toolControlsEl.hidden = false;
      if (!toolControlsEl.hasAttribute('role')) toolControlsEl.setAttribute('role', 'group');
    }

    barEl.setAttribute('role', 'region');
    barEl.setAttribute('aria-label', 'Account options');
    barEl.dataset.toolsAccountEmbedded = String(capabilities?.embedded === true);

    return {
      barEl,
      structureEl,
      contextEl: structureEl?.querySelector('[data-tools-account="context"]') || null,
      actionsEl: structureEl?.querySelector('[data-tools-account="actions"]') || null,
      signInButton: structureEl?.querySelector('[data-tools-action="sign-in"]') || null,
      signedInActionsEl: structureEl?.querySelector('[data-tools-account="signed-in-actions"]') || null,
      accountTrigger: structureEl?.querySelector('[data-tools-action="open-account"]') || null,
      extensionsEl,
      statusEl: structureEl?.querySelector('[data-tools-account="status"]') || null,
      toolControlsEl
    };
  };

  const syncAccountBarState = ({ refs, capabilities, saveState, statusText } = {}) => {
    if (!refs) return;
    const auth = window.ToolsAuth.getAuth();
    const authed = window.ToolsAuth.authIsValid(auth);
    const expiredEditor = !authed && currentDraftOwner !== 'guest'
      && document.getElementById('main')?.dataset.toolsDraftOwner === currentDraftOwner;
    const activeElement = document.activeElement;
    const accountHadFocus = Boolean(refs.signedInActionsEl?.contains(activeElement));
    const signInHadFocus = activeElement === refs.signInButton;

    refs.contextEl?.toggleAttribute('hidden', !capabilities.showToolsLink);
    refs.signInButton?.toggleAttribute('hidden', authed);
    refs.signedInActionsEl?.toggleAttribute('hidden', !authed && !expiredEditor);
    refs.accountTrigger?.toggleAttribute('hidden', expiredEditor);
    const retryable = saveState === 'error';

    const hasExtensions = Boolean(refs.toolControlsEl);
    refs.extensionsEl?.toggleAttribute('hidden', !hasExtensions);
    if (refs.statusEl) {
      refs.statusEl.textContent = statusText || '';
      refs.statusEl.toggleAttribute('hidden', !statusText);
      refs.statusEl.dataset.tone = retryable ? 'error' : 'neutral';
    }
    refs.barEl.dataset.authState = authed ? 'signed-in' : 'signed-out';
    refs.barEl.dataset.persistence = capabilities.persistence;

    if (!authed && !expiredEditor && accountHadFocus && refs.signInButton && !refs.signInButton.hidden) {
      refs.signInButton.focus({ preventScroll: true });
    } else if (authed && signInHadFocus) {
      refs.accountTrigger?.focus({ preventScroll: true });
    }
  };

  const getSignInOptions = (capabilities = {}) => {
    const returnTo = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    return capabilities.signInMode === 'popup'
      ? { mode: 'popup', returnTo }
      : { returnTo };
  };

  const initSessionsPanel = ({
    hostEl,
    sessions,
    totalSessions,
    lastSyncAt,
    nextCursor,
    onViewSession,
    onStatus,
    onLoadMore,
    onSessionsAdded
  } = {}) => {
    if (!hostEl) return { destroy: () => {}, setSessions: () => {} };

    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const addListener = (target, type, handler, options = {}) => {
      if (!target?.addEventListener) return;
      const opts = { ...options };
      if (controller?.signal) opts.signal = controller.signal;
      target.addEventListener(type, handler, opts);
    };

    const state = {
      query: '',
      tool: 'all',
      sort: 'recent',
      pinnedFirst: true,
      selecting: false,
      selected: new Set(),
      from: '',
      to: '',
      busy: false
    };
    const panelId = `sessions_${Math.random().toString(36).slice(2, 10)}`;

    const normalizeSession = (session) => {
      const toolId = String(session?.toolId || '').trim();
      const sessionId = String(session?.sessionId || '').trim();
      return {
        toolId,
        sessionId,
        createdAt: Number(session?.createdAt) || 0,
        updatedAt: Number(session?.updatedAt) || 0,
        outputSummary: String(session?.outputSummary || '').trim(),
        title: String(session?.title || '').trim(),
        note: String(session?.note || '').trim(),
        tags: Array.isArray(session?.tags) ? session.tags.map(v => String(v || '').trim()).filter(Boolean) : [],
        pinned: Boolean(session?.pinned),
        version: Math.max(1, Number(session?.version) || 1),
        expiresAt: Number(session?.expiresAt) || 0
      };
    };

    let sessionsState = Array.isArray(sessions) ? sessions.map(normalizeSession).filter(s => s.toolId && s.sessionId) : [];
    let totalSessionsState = Number(totalSessions) || sessionsState.length;
    let lastSyncState = Number(lastSyncAt) || Date.now();
    let nextCursorState = String(nextCursor || '').trim();

    const buildToolOptions = () => {
      const used = new Set(sessionsState.map(s => s.toolId).filter(Boolean));
      const known = Object.entries(TOOL_CATALOG)
        .filter(([toolId]) => used.has(toolId))
        .map(([toolId, info]) => ({ toolId, name: info.name }));

      const unknown = [...used]
        .filter(toolId => !TOOL_CATALOG[toolId])
        .map(toolId => ({ toolId, name: getToolInfo(toolId).name }));

      return [...known, ...unknown].sort((a, b) => a.name.localeCompare(b.name));
    };

    const getSessionKey = (session) => `${session.toolId}:${session.sessionId}`;

    const matchesQuery = (session, query) => {
      const q = cleanText(query).toLowerCase();
      if (!q) return true;
      const info = getToolInfo(session.toolId);
      const haystack = [
        info.name,
        session.toolId,
        session.sessionId,
        session.title,
        session.outputSummary,
        session.note,
        ...(session.tags || [])
      ].join(' ').toLowerCase();
      return haystack.includes(q);
    };

    const inDateRange = (session) => {
      if (!state.from && !state.to) return true;
      const ts = Number(session.updatedAt) || Number(session.createdAt) || 0;
      if (!ts) return false;
      const dayStart = (dateString) => {
        if (!dateString) return 0;
        const [y, m, d] = dateString.split('-').map(v => Number(v));
        if (!y || !m || !d) return 0;
        return new Date(y, m - 1, d).getTime();
      };
      const start = dayStart(state.from);
      const end = (() => {
        const base = dayStart(state.to);
        if (!base) return 0;
        return base + 24 * 60 * 60 * 1000 - 1;
      })();
      if (start && ts < start) return false;
      if (end && ts > end) return false;
      return true;
    };

    const sortSessions = (items) => {
      const toolName = (toolId) => getToolInfo(toolId).name;
      const displayTitle = (s) => s.title || toolName(s.toolId);

      const baseSort = (a, b) => {
        if (state.sort === 'oldest') return (a.updatedAt || a.createdAt || 0) - (b.updatedAt || b.createdAt || 0);
        if (state.sort === 'tool') {
          const byTool = toolName(a.toolId).localeCompare(toolName(b.toolId));
          if (byTool) return byTool;
        }
        if (state.sort === 'title') {
          const byTitle = displayTitle(a).localeCompare(displayTitle(b));
          if (byTitle) return byTitle;
        }
        return (b.updatedAt || b.createdAt || 0) - (a.updatedAt || a.createdAt || 0);
      };

      return [...items].sort((a, b) => {
        if (state.pinnedFirst && a.pinned !== b.pinned) return a.pinned ? -1 : 1;
        return baseSort(a, b);
      });
    };

    const renderTags = (tags) => {
      const safe = Array.isArray(tags) ? tags.filter(Boolean) : [];
      if (!safe.length) return '';
      const shown = safe.slice(0, 4);
      const extra = safe.length - shown.length;
      const chips = shown.map(tag => `<span class="tools-session-tag">${escapeHtml(tag)}</span>`).join('');
      const more = extra > 0 ? `<span class="tools-session-tag is-more">+${extra}</span>` : '';
      return `<p class="tools-session-tags">${chips}${more}</p>`;
    };

    const renderRow = (session) => {
      const info = getToolInfo(session.toolId);
      const updated = session.updatedAt ? formatTime(session.updatedAt) : '';
      const summary = session.outputSummary || cleanText(session.note);
      const displayTitle = session.title || info.name;
      const showTool = session.title && displayTitle !== info.name;

      const metaParts = [];
      if (showTool) metaParts.push(info.name);
      if (updated) metaParts.push(`Updated ${updated}`);
      if (summary) metaParts.push(summary);
      if (!metaParts.length) metaParts.push(`Session ${session.sessionId.slice(0, 10)}…`);

      const href = `${info.href}?session=${encodeURIComponent(session.sessionId)}`;
      const selected = state.selected.has(getSessionKey(session));
      const selectingClass = state.selecting ? 'is-selecting' : '';

      return `
        <div class="tools-dashboard-item ${selectingClass}" data-session-tool="${escapeHtml(session.toolId)}" data-session-id="${escapeHtml(session.sessionId)}">
          <div class="tools-dashboard-item-main">
            <div class="tools-session-item-head">
              <label class="tools-session-select">
                <span class="visually-hidden">Select session</span>
                <input type="checkbox" data-tools-sessions-action="select-session" ${selected ? 'checked' : ''}>
              </label>
              <button type="button" class="tools-session-pin" data-tools-sessions-action="toggle-pin" aria-pressed="${session.pinned ? 'true' : 'false'}" aria-label="${session.pinned ? 'Unpin session' : 'Pin session'}">${session.pinned ? '★' : '☆'}</button>
              <p class="tools-dashboard-item-title"><a href="${escapeHtml(href)}">${escapeHtml(displayTitle)}</a></p>
            </div>
            <p class="tools-dashboard-item-meta">${escapeHtml(metaParts.join(' · '))}</p>
            ${renderTags(session.tags)}
          </div>
          <div class="tools-dashboard-item-actions">
            <a class="btn-secondary" href="${escapeHtml(href)}">Reopen</a>
            <button type="button" class="btn-secondary" data-tools-sessions-action="view-session">View</button>
            <button type="button" class="btn-ghost" data-tools-sessions-action="delete-session">Delete</button>
          </div>
        </div>
      `.trim();
    };

    hostEl.innerHTML = `
      <div class="tools-sessions-panel" data-tools-sessions="panel">
        <div class="tools-sessions-controls" data-tools-sessions="controls"></div>
        <div class="tools-sessions-bulk" data-tools-sessions="bulk" hidden>
          <p class="tools-sessions-bulk-summary" data-tools-sessions="bulk-summary"></p>
          <div class="tools-sessions-bulk-actions">
            <button type="button" class="btn-ghost" data-tools-sessions-action="clear-selection">Clear</button>
            <button type="button" class="btn-secondary" data-tools-sessions-action="export-csv">Export CSV</button>
            <button type="button" class="btn-secondary" data-tools-sessions-action="export-json">Export JSON</button>
            <button type="button" class="btn-ghost" data-tools-sessions-action="bulk-delete">Delete</button>
          </div>
        </div>
        <p class="tools-sessions-summary" data-tools-sessions="summary"></p>
        <div class="tools-dashboard-list" data-tools-sessions="list"></div>
        <div class="tools-sessions-load-more" data-tools-sessions="load-more" hidden>
          <button type="button" class="btn-secondary" data-tools-sessions-action="load-more">Load more sessions</button>
        </div>
      </div>
    `.trim();

    const panelEl = $('[data-tools-sessions="panel"]', hostEl);
    const controlsEl = $('[data-tools-sessions="controls"]', hostEl);
    const bulkEl = $('[data-tools-sessions="bulk"]', hostEl);
    const bulkSummaryEl = $('[data-tools-sessions="bulk-summary"]', hostEl);
    const summaryEl = $('[data-tools-sessions="summary"]', hostEl);
    const listEl = $('[data-tools-sessions="list"]', hostEl);
    const loadMoreEl = $('[data-tools-sessions="load-more"]', hostEl);
    const loadMoreButton = $('[data-tools-sessions-action="load-more"]', hostEl);

    const updateBulk = () => {
      const count = state.selected.size;
      if (!bulkEl || !bulkSummaryEl) return;
      if (!state.selecting) {
        bulkEl.hidden = true;
        bulkSummaryEl.textContent = '';
        return;
      }
      bulkEl.hidden = false;
      bulkSummaryEl.textContent = count ? `${count} selected` : 'Select sessions to export or delete.';
    };

    const renderControls = () => {
      if (!controlsEl) return;
      const toolOptions = buildToolOptions();
      controlsEl.innerHTML = `
        <label class="tools-sessions-control">
          <span class="tools-sessions-label">Search</span>
          <input type="search" class="tools-sessions-input" placeholder="Search sessions" value="${escapeHtml(state.query)}" data-tools-sessions-control="query">
        </label>
        <label class="tools-sessions-control">
          <span class="tools-sessions-label">Tool</span>
          <select class="tools-sessions-input" data-tools-sessions-control="tool">
            <option value="all"${state.tool === 'all' ? ' selected' : ''}>All tools</option>
            ${toolOptions.map(opt => `<option value="${escapeHtml(opt.toolId)}"${state.tool === opt.toolId ? ' selected' : ''}>${escapeHtml(opt.name)}</option>`).join('')}
          </select>
        </label>
        <label class="tools-sessions-control">
          <span class="tools-sessions-label">Sort</span>
          <select class="tools-sessions-input" data-tools-sessions-control="sort">
            <option value="recent"${state.sort === 'recent' ? ' selected' : ''}>Most recent</option>
            <option value="oldest"${state.sort === 'oldest' ? ' selected' : ''}>Oldest</option>
            <option value="tool"${state.sort === 'tool' ? ' selected' : ''}>Tool name</option>
            <option value="title"${state.sort === 'title' ? ' selected' : ''}>Title</option>
          </select>
        </label>
        <label class="tools-sessions-toggle">
          <input type="checkbox" data-tools-sessions-control="pinned-first"${state.pinnedFirst ? ' checked' : ''}>
          Pinned first
        </label>
        <details class="tools-sessions-more">
          <summary>More filters</summary>
          <div class="tools-sessions-more-grid">
            <label class="tools-sessions-control">
              <span class="tools-sessions-label">From</span>
              <input type="date" class="tools-sessions-input" value="${escapeHtml(state.from)}" data-tools-sessions-control="from">
            </label>
            <label class="tools-sessions-control">
              <span class="tools-sessions-label">To</span>
              <input type="date" class="tools-sessions-input" value="${escapeHtml(state.to)}" data-tools-sessions-control="to">
            </label>
          </div>
        </details>
        <div class="tools-sessions-buttons">
          <button type="button" class="btn-secondary" data-tools-sessions-action="toggle-select">${state.selecting ? 'Done' : 'Select'}</button>
          <button type="button" class="btn-ghost" data-tools-sessions-action="clear-filters">Clear</button>
        </div>
      `.trim();
      enhanceAccountDisclosures(controlsEl);
    };

    const updateLoadMore = () => {
      if (!loadMoreEl || !loadMoreButton) return;
      const available = Boolean(nextCursorState && typeof onLoadMore === 'function');
      loadMoreEl.hidden = !available;
      loadMoreButton.disabled = state.busy || !available;
      loadMoreButton.textContent = state.busy ? 'Loading sessions...' : 'Load more sessions';
    };

    const renderList = () => {
      if (!listEl || !summaryEl) return;
      updateLoadMore();
      if (!sessionsState.length) {
        summaryEl.textContent = 'No saved sessions yet.';
        listEl.innerHTML = '<p class="tools-dashboard-empty">No saved sessions yet.</p>';
        return;
      }
      const filtered = sessionsState
        .filter(s => s.toolId && s.sessionId)
        .filter(s => (state.tool === 'all' ? true : s.toolId === state.tool))
        .filter(s => matchesQuery(s, state.query))
        .filter(s => inDateRange(s));

      const sorted = sortSessions(filtered);

      const shownCount = sorted.length;
      const total = Math.max(totalSessionsState, sessionsState.length);
      const synced = formatTime(lastSyncState);
      summaryEl.textContent = total
        ? `Showing ${shownCount} of ${total} saved sessions${synced ? ` · Last sync ${synced}` : ''}.`
        : `Showing ${shownCount} saved sessions.`;

      if (!shownCount) {
        listEl.innerHTML = '<p class="tools-dashboard-empty">No sessions match your filters.</p>';
        return;
      }
      listEl.innerHTML = sorted.map(renderRow).join('');
    };

    const renderAll = () => {
      renderControls();
      updateBulk();
      renderList();
      if (panelEl) panelEl.classList.toggle('is-selecting', state.selecting);
    };

    const setBusy = (busy, message) => {
      state.busy = !!busy;
      if (typeof onStatus === 'function') onStatus(message || '');
      updateLoadMore();
    };

    renderAll();

    addListener(hostEl, 'input', (event) => {
      const control = event.target.closest('[data-tools-sessions-control]');
      if (!control) return;
      const key = String(control.dataset.toolsSessionsControl || '').trim();
      if (key === 'query') {
        state.query = String(control.value || '');
        renderList();
      }
    });

    addListener(hostEl, 'change', (event) => {
      const control = event.target.closest('[data-tools-sessions-control]');
      if (!control) return;
      const key = String(control.dataset.toolsSessionsControl || '').trim();
      if (key === 'tool') state.tool = String(control.value || 'all');
      if (key === 'sort') state.sort = String(control.value || 'recent');
      if (key === 'pinned-first') state.pinnedFirst = !!control.checked;
      if (key === 'from') state.from = String(control.value || '');
      if (key === 'to') state.to = String(control.value || '');
      renderList();
    });

    addListener(hostEl, 'click', async (event) => {
      const actionEl = event.target.closest('[data-tools-sessions-action]');
      if (!actionEl) return;
      const action = String(actionEl.dataset.toolsSessionsAction || '').trim();
      if (state.busy && ['bulk-delete', 'export-json'].includes(action)) return;

      const row = actionEl.closest('[data-session-tool][data-session-id]');
      const toolId = row ? String(row.dataset.sessionTool || '').trim() : '';
      const sessionId = row ? String(row.dataset.sessionId || '').trim() : '';

      if (action === 'load-more') {
        if (!nextCursorState || typeof onLoadMore !== 'function' || state.busy) return;
        setBusy(true, 'Loading more sessions...');
        let loadError = '';
        try {
          const data = await onLoadMore(nextCursorState);
          const incoming = Array.isArray(data?.sessions)
            ? data.sessions.map(normalizeSession).filter(s => s.toolId && s.sessionId)
            : [];
          const existingKeys = new Set(sessionsState.map(getSessionKey));
          const added = incoming.filter(session => !existingKeys.has(getSessionKey(session)));
          sessionsState.push(...added);
          nextCursorState = String(data?.nextCursor || '').trim();
          lastSyncState = Date.now();
          if (added.length && typeof onSessionsAdded === 'function') onSessionsAdded(added);
          renderAll();
        } catch (err) {
          loadError = err?.message || 'Unable to load more sessions.';
        } finally {
          setBusy(false, loadError);
        }
        return;
      }

      if (action === 'view-session') {
        if (!toolId || !sessionId) return;
        if (typeof onViewSession === 'function') onViewSession({ toolId, sessionId });
        return;
      }

      if (action === 'delete-session') {
        if (!toolId || !sessionId) return;
        const session = sessionsState.find(s => s.toolId === toolId && s.sessionId === sessionId);
        const ok = window.confirm('Delete this saved session? This cannot be undone.');
        if (!ok) return;
        try {
          await window.ToolsState.deleteSession({ toolId, sessionId, expectedVersion: session?.version });
          sessionsState = sessionsState.filter(s => !(s.toolId === toolId && s.sessionId === sessionId));
          state.selected.delete(`${toolId}:${sessionId}`);
          totalSessionsState = Math.max(0, totalSessionsState - 1);
          renderAll();
          try {
            document.dispatchEvent(new CustomEvent('tools:session-deleted', { detail: { source: panelId, toolId, sessionId } }));
          } catch {}
        } catch (err) {
          if (typeof onStatus === 'function') onStatus(err?.message || 'Unable to delete session.');
        }
        return;
      }

      if (action === 'toggle-pin') {
        if (!toolId || !sessionId) return;
        const idx = sessionsState.findIndex(s => s.toolId === toolId && s.sessionId === sessionId);
        if (idx < 0) return;
        const nextPinned = !sessionsState[idx].pinned;
        try {
          const res = await window.ToolsState.updateSessionMeta({
            toolId,
            sessionId,
            pinned: nextPinned,
            expectedVersion: sessionsState[idx].version
          });
          const updated = normalizeSession(res?.session || { ...sessionsState[idx], pinned: nextPinned });
          sessionsState[idx] = { ...sessionsState[idx], ...updated };
          renderList();
          try {
            document.dispatchEvent(new CustomEvent('tools:session-meta-updated', { detail: { source: panelId, toolId, sessionId, meta: updated } }));
          } catch {}
        } catch (err) {
          if (typeof onStatus === 'function') onStatus(err?.message || 'Unable to update session.');
        }
        return;
      }

      if (action === 'toggle-select') {
        state.selecting = !state.selecting;
        if (!state.selecting) state.selected.clear();
        renderAll();
        return;
      }

      if (action === 'clear-selection') {
        state.selected.clear();
        renderAll();
        return;
      }

      if (action === 'clear-filters') {
        state.query = '';
        state.tool = 'all';
        state.sort = 'recent';
        state.pinnedFirst = true;
        state.from = '';
        state.to = '';
        renderAll();
        return;
      }

      if (action === 'select-session') {
        return;
      }

      if (action === 'export-csv') {
        const selected = [...state.selected];
        if (!selected.length) return;
        const rows = selected.map((key) => {
          const [toolId, sessionId] = key.split(':');
          const session = sessionsState.find(s => s.toolId === toolId && s.sessionId === sessionId);
          if (!session) return null;
          const info = getToolInfo(toolId);
          return {
            toolId,
            toolName: info.name,
            sessionId,
            title: session.title,
            pinned: session.pinned ? 'true' : 'false',
            tags: (session.tags || []).join(', '),
            updatedAt: formatIsoDateTime(session.updatedAt),
            createdAt: formatIsoDateTime(session.createdAt),
            outputSummary: session.outputSummary,
            note: session.note
          };
        }).filter(Boolean);

        const header = ['toolId', 'toolName', 'sessionId', 'title', 'pinned', 'tags', 'updatedAt', 'createdAt', 'outputSummary', 'note'];
        const csv = [
          header.map(toCsvCell).join(','),
          ...rows.map(row => header.map(key => toCsvCell(row[key] || '')).join(','))
        ].join('\n');
        downloadTextFile({ filename: 'tools-sessions.csv', text: csv, mime: 'text/csv;charset=utf-8' });
        if (typeof window.gaEvent === 'function') {
          window.gaEvent('tool_output_export', {
            tool_id: 'tools-dashboard',
            action: 'export_csv'
          });
        }
        return;
      }

      if (action === 'export-json') {
        const selected = [...state.selected];
        if (!selected.length) return;
        const ok = selected.length > 10
          ? window.confirm(`Export ${selected.length} sessions with full inputs/outputs? This may take a moment.`)
          : true;
        if (!ok) return;

        setBusy(true, 'Exporting sessions...');
        try {
          const sessionsOut = [];
          for (const key of selected) {
            const [toolId, sessionId] = key.split(':');
            if (!toolId || !sessionId) continue;
            try {
              const res = await window.ToolsState.getSession({ toolId, sessionId });
              if (res?.session) sessionsOut.push(res.session);
            } catch (err) {
              console.error(`[tools-account-ui] Failed to fetch session for export ${toolId}:${sessionId}:`, err);
            }
          }
          downloadTextFile({
            filename: 'tools-sessions.json',
            text: JSON.stringify({ exportedAt: Date.now(), sessions: sessionsOut }, null, 2),
            mime: 'application/json;charset=utf-8'
          });
          if (typeof window.gaEvent === 'function') {
            window.gaEvent('tool_output_export', {
              tool_id: 'tools-dashboard',
              action: 'export_json'
            });
          }
        } finally {
          setBusy(false, '');
        }
        return;
      }

      if (action === 'bulk-delete') {
        const selected = [...state.selected];
        if (!selected.length) return;
        const ok = window.confirm(`Delete ${selected.length} saved sessions? This cannot be undone.`);
        if (!ok) return;

        setBusy(true, 'Deleting sessions...');
        try {
          for (const key of selected) {
            const [toolId, sessionId] = key.split(':');
            if (!toolId || !sessionId) continue;
            const session = sessionsState.find(s => s.toolId === toolId && s.sessionId === sessionId);
            try {
              await window.ToolsState.deleteSession({ toolId, sessionId, expectedVersion: session?.version });
              sessionsState = sessionsState.filter(s => !(s.toolId === toolId && s.sessionId === sessionId));
              totalSessionsState = Math.max(0, totalSessionsState - 1);
              try {
                document.dispatchEvent(new CustomEvent('tools:session-deleted', { detail: { source: panelId, toolId, sessionId } }));
              } catch {}
            } catch (err) {
              console.error(`[tools-account-ui] Failed to delete session ${toolId}:${sessionId}:`, err);
            }
          }
          state.selected.clear();
          state.selecting = false;
          renderAll();
        } finally {
          setBusy(false, '');
        }
      }
    });

    addListener(hostEl, 'change', (event) => {
      const checkbox = event.target.closest('[data-tools-sessions-action="select-session"]');
      if (!checkbox) return;
      const row = checkbox.closest('[data-session-tool][data-session-id]');
      if (!row) return;
      const toolId = String(row.dataset.sessionTool || '').trim();
      const sessionId = String(row.dataset.sessionId || '').trim();
      if (!toolId || !sessionId) return;
      const key = `${toolId}:${sessionId}`;
      if (checkbox.checked) {
        state.selected.add(key);
      } else {
        state.selected.delete(key);
      }
      updateBulk();
    });

    addListener(document, 'tools:session-meta-updated', (event) => {
      if (String(event?.detail?.source || '').trim() === panelId) return;
      const toolId = String(event?.detail?.toolId || '').trim();
      const sessionId = String(event?.detail?.sessionId || '').trim();
      if (!toolId || !sessionId) return;
      const idx = sessionsState.findIndex(s => s.toolId === toolId && s.sessionId === sessionId);
      if (idx < 0) return;
      const meta = normalizeSession(event?.detail?.meta || {});
      sessionsState[idx] = { ...sessionsState[idx], ...meta };
      renderAll();
    });

    addListener(document, 'tools:session-deleted', (event) => {
      if (String(event?.detail?.source || '').trim() === panelId) return;
      const toolId = String(event?.detail?.toolId || '').trim();
      const sessionId = String(event?.detail?.sessionId || '').trim();
      if (!toolId || !sessionId) return;
      const before = sessionsState.length;
      sessionsState = sessionsState.filter(s => !(s.toolId === toolId && s.sessionId === sessionId));
      if (sessionsState.length === before) return;
      state.selected.delete(`${toolId}:${sessionId}`);
      totalSessionsState = Math.max(0, totalSessionsState - 1);
      renderAll();
    });

    return {
      destroy: () => {
        if (controller) {
          try { controller.abort(); } catch {}
        }
      },
      setSessions: ({ sessions: nextSessions, totalSessions: nextTotal, lastSyncAt: nextLastSync, nextCursor: nextPageCursor } = {}) => {
        sessionsState = Array.isArray(nextSessions) ? nextSessions.map(normalizeSession).filter(s => s.toolId && s.sessionId) : [];
        totalSessionsState = Number(nextTotal) || sessionsState.length;
        lastSyncState = Number(nextLastSync) || Date.now();
        nextCursorState = String(nextPageCursor || '').trim();
        state.selected.clear();
        state.selecting = false;
        renderAll();
      }
    };
  };

  const getLatestSavedWork = (sessions) => {
    const latest = new Map();
    (Array.isArray(sessions) ? sessions : []).forEach((session) => {
      const toolId = String(session?.toolId || '').trim();
      const sessionId = String(session?.sessionId || '').trim();
      if (!Object.prototype.hasOwnProperty.call(TOOL_CATALOG, toolId) || !sessionId) return;
      const updatedAt = Number(session.updatedAt || session.createdAt) || 0;
      const current = latest.get(toolId);
      if (!current || updatedAt > current.updatedAt) latest.set(toolId, { toolId, sessionId, updatedAt });
    });
    return [...latest.values()].sort((a, b) => b.updatedAt - a.updatedAt);
  };

  const renderContinueWork = (sessions) => {
    const latest = getLatestSavedWork(sessions);
    if (!latest.length) return '<p class="tools-dashboard-empty">Your work saves automatically while you are signed in.</p>';
    return `<ul class="tools-account-continue-list">${latest.map((session) => {
      const info = getToolInfo(session.toolId);
      const href = `${info.href}?session=${encodeURIComponent(session.sessionId)}`;
      return `<li class="tools-account-continue-item">
        <div><p class="tools-account-continue-name">${escapeHtml(info.name)}</p></div>
        <a class="btn-secondary" href="${escapeHtml(href)}" aria-label="Continue ${escapeHtml(info.name)}">Continue</a>
      </li>`;
    }).join('')}</ul>`;
  };

  const initAccountModal = () => {
    const modalEl = document.createElement('div');
    modalEl.className = 'modal tools-account-modal';
    modalEl.id = 'tools-account-modal';
    modalEl.setAttribute('data-tools-account', 'modal');
    modalEl.setAttribute('aria-hidden', 'true');
    modalEl.innerHTML = `
      <div class="modal-content" role="dialog" aria-modal="true" tabindex="-1" aria-labelledby="tools-account-modal-title">
        <button type="button" class="modal-close" aria-label="Close dialog" data-tools-account-action="close">&times;</button>
        <div class="modal-title-strip">
          <h3 class="modal-title" id="tools-account-modal-title">Account</h3>
        </div>
        <div class="modal-body stacked">
          <div class="tools-account-modal-actions" data-tools-account="modal-actions" hidden></div>
          <div class="tools-account-modal-status" data-tools-account="modal-status" role="status" aria-live="polite" hidden></div>
          <div class="tools-account-modal-grid" data-tools-account="modal-grid"></div>
        </div>
      </div>
    `.trim();
    document.body.appendChild(modalEl);
    const contentEl = modalEl.querySelector('.modal-content');
    const actionsEl = modalEl.querySelector('[data-tools-account="modal-actions"]');
    const statusEl = modalEl.querySelector('[data-tools-account="modal-status"]');
    const gridEl = modalEl.querySelector('[data-tools-account="modal-grid"]');
    const modalController = createModalController({ modalEl, contentEl });
    let handlers = { signIn: () => {}, signOut: () => {} };
    let refreshGeneration = 0;
    const setStatus = (message) => {
      statusEl.textContent = String(message || '').trim();
      statusEl.hidden = !statusEl.textContent;
    };
    const renderIdentity = (user) => `<div class="tools-account-profile">
      ${user?.name ? `<p class="tools-account-profile-name">${escapeHtml(user.name)}</p>` : ''}
      <p class="tools-account-profile-email">${escapeHtml(user?.email || 'Signed in')}</p>
    </div>`;
    const renderSignedOut = () => {
      actionsEl.innerHTML = '<button type="button" class="btn-primary" data-tools-account-action="sign-in">Sign in</button>';
      actionsEl.hidden = false;
      gridEl.innerHTML = '<p class="tools-dashboard-empty">Sign in to continue your saved work on any device.</p>';
    };
    const renderAccount = ({ user, sessions }) => {
      const page = document.body?.dataset?.page || '';
      const capabilities = getToolAccountCapabilities({ page, toolId: page });
      actionsEl.hidden = true;
      actionsEl.innerHTML = '';
      gridEl.innerHTML = `
        ${renderIdentity(user)}
        <section class="tools-account-continue" aria-labelledby="tools-account-continue-title">
          <h2 id="tools-account-continue-title">Continue where you left off</h2>
          ${renderContinueWork(sessions)}
        </section>
        <details class="tools-account-data">
          <summary>Privacy &amp; data</summary>
          ${capabilities.persistence === 'autosave' ? `<p>${escapeHtml(capabilities.savePrivacyNote)}</p>` : ''}
          <p><a href="/privacy#stored-data">How your account data is stored</a></p>
          <button type="button" class="btn-ghost tools-account-delete" data-tools-account-action="delete-all-data">Delete saved account data</button>
        </details>
      `.trim();
    };
    const refresh = async () => {
      const generation = ++refreshGeneration;
      const auth = window.ToolsAuth?.getAuth?.();
      if (!window.ToolsAuth?.authIsValid?.(auth)) {
        setStatus('');
        renderSignedOut();
        return;
      }
      const user = window.ToolsAuth.getUser(auth);
      const isCurrent = () => generation === refreshGeneration &&
        window.ToolsAuth.authIsValid(window.ToolsAuth.getAuth()) &&
        window.ToolsAuth.getUser(window.ToolsAuth.getAuth())?.sub === user?.sub;
      actionsEl.hidden = true;
      actionsEl.innerHTML = '';
      gridEl.innerHTML = renderIdentity(user);
      setStatus('Loading saved work…');
      try {
        if (!window.ToolsState?.getDashboard) throw new Error('Saved work is unavailable on this page.');
        const data = await window.ToolsState.getDashboard({ sessionsLimit: 50, activityLimit: 1 });
        if (!isCurrent()) return;
        const sessions = Array.isArray(data?.recentSessions) ? [...data.recentSessions] : [];
        const represented = new Set(sessions.map((session) => session.toolId));
        // Older tools can fall outside the recent window. Fetch only their latest work.
        const missing = (Array.isArray(data?.tools) ? data.tools : []).filter((entry) =>
          Object.prototype.hasOwnProperty.call(TOOL_CATALOG, entry?.toolId) &&
          Number(entry?.meta?.sessionCount) > 0 && !represented.has(entry.toolId));
        const olderWork = await Promise.all(missing.map((entry) => window.ToolsState.listSessions({ toolId: entry.toolId, limit: 1 })));
        if (!isCurrent()) return;
        olderWork.forEach((result) => sessions.push(...(Array.isArray(result?.sessions) ? result.sessions : [])));
        renderAccount({ user, sessions });
        setStatus('');
      } catch (err) {
        if (!isCurrent()) return;
        setStatus(err?.message || 'Unable to load saved work.');
        actionsEl.innerHTML = '<button type="button" class="btn-secondary" data-tools-account-action="refresh">Try again</button>';
        actionsEl.hidden = false;
      }
    };
    const open = () => {
      modalController.open();
      refresh().catch((err) => logAsyncError('account-modal:refresh-open', err));
    };
    const close = (options = {}) => {
      refreshGeneration += 1;
      modalController.close({ ...options, onFinish: () => setStatus('') });
    };
    modalEl.addEventListener('click', async (event) => {
      if (event.target === modalEl) close();
      // Close before a continuation link navigates, including same-route links.
      if (event.target.closest('.tools-account-continue a')) close({ restoreFocus: false, immediate: true });
      const actionEl = event.target.closest('[data-tools-account-action]');
      if (!actionEl) return;
      const action = String(actionEl.dataset.toolsAccountAction || '').trim();
      if (action === 'close') close();
      else if (action === 'refresh') refresh().catch((err) => logAsyncError('account-modal:refresh-action', err));
      else if (action === 'sign-in') handlers.signIn();
      else if (action === 'sign-out') handlers.signOut();
      else if (action === 'delete-all-data') {
        const confirmation = typeof window.prompt === 'function'
          ? window.prompt('Permanently delete all saved tool sessions and activity? Type DELETE to continue.')
          : '';
        if (confirmation !== 'DELETE') {
          if (confirmation !== null) setStatus('Account data was not deleted.');
          return;
        }
        if (!window.ToolsState?.deleteAllAccountData) {
          setStatus('Account data deletion is unavailable on this page.');
          return;
        }
        const deletionOwner = window.ToolsAuth.getUser(window.ToolsAuth.getAuth())?.sub;
        const deletionGeneration = refreshGeneration;
        const deletionOwnerIsCurrent = () => window.ToolsAuth.authIsValid(window.ToolsAuth.getAuth()) &&
          window.ToolsAuth.getUser(window.ToolsAuth.getAuth())?.sub === deletionOwner;
        const deletionDialogIsCurrent = () => deletionOwnerIsCurrent() && deletionGeneration === refreshGeneration;
        actionEl.disabled = true;
        setStatus('Deleting saved account data…');
        try {
          await window.ToolsState.deleteAllAccountData();
          if (!deletionOwnerIsCurrent()) return;
          clearActiveSessionIds();
          setSessionParam('');
          document.dispatchEvent(new CustomEvent('tools:account-data-deleted'));
          if (!deletionDialogIsCurrent()) return;
          await refresh();
          if (window.ToolsAuth.getUser(window.ToolsAuth.getAuth())?.sub === deletionOwner && modalController.isOpen()) {
            setStatus('Saved account data deleted.');
          }
        } catch (err) {
          if (!deletionDialogIsCurrent()) return;
          setStatus(err?.message || 'Unable to delete account data.');
          actionEl.disabled = false;
        }
      }
    });
    document.addEventListener('keydown', (event) => {
      if (!modalController.isOpen()) return;
      if (event.key === 'Escape') close();
      else modalController.trapFocus(event);
    });
    return { open, close, refresh, setHandlers: (nextHandlers = {}) => { handlers = { ...handlers, ...nextHandlers }; } };
  };

  const initSessionModal = () => {
    const modalEl = document.createElement('div');
    modalEl.className = 'modal tools-session-modal';
    modalEl.id = 'tools-session-modal';
    modalEl.setAttribute('data-tools-session', 'modal');
    modalEl.setAttribute('aria-hidden', 'true');
    modalEl.innerHTML = `
      <div class="modal-content modal-wide" role="dialog" aria-modal="true" tabindex="-1" aria-labelledby="tools-session-modal-title">
        <button type="button" class="modal-close" aria-label="Close dialog" data-tools-session-action="close">&times;</button>
        <div class="modal-title-strip">
          <h3 class="modal-title" id="tools-session-modal-title">Session</h3>
          <p class="modal-subtitle" data-tools-session="subtitle"></p>
        </div>
        <div class="modal-body stacked">
          <div class="tools-session-modal-actions" data-tools-session="actions"></div>
          <div class="tools-session-modal-status" data-tools-session="status" role="status" aria-live="polite"></div>
          <div class="tools-session-modal-content" data-tools-session="content"></div>
        </div>
      </div>
    `.trim();
    document.body.appendChild(modalEl);

    const contentEl = modalEl.querySelector('.modal-content');
    const subtitleEl = modalEl.querySelector('[data-tools-session="subtitle"]');
    const actionsEl = modalEl.querySelector('[data-tools-session="actions"]');
    const statusEl = modalEl.querySelector('[data-tools-session="status"]');
    const bodyEl = modalEl.querySelector('[data-tools-session="content"]');
    const modalController = createModalController({ modalEl, contentEl });

    let currentToolId = '';
    let currentSessionId = '';
    let currentMeta = { title: '', note: '', tags: [], pinned: false, version: 1 };

    const setStatus = (message) => {
      if (!statusEl) return;
      statusEl.textContent = String(message || '').trim();
    };

    const normalizeHexColor = (value) => {
      const s = String(value || '').trim();
      if (/^#[0-9a-f]{6}$/i.test(s)) return s.toUpperCase();
      return '';
    };

    const clampText = (value, maxChars) => {
      const text = String(value || '');
      if (text.length <= maxChars) return { text, truncated: false, total: text.length };
      return { text: text.slice(0, maxChars), truncated: true, total: text.length };
    };

    const sanitizePreviewHtml = (rawHtml) => {
      const allowTags = new Set(['br', 'p', 'div', 'span', 'ins', 'del', 'pre', 'code', 'strong', 'em']);
      let template;
      try {
        template = document.createElement('template');
        template.innerHTML = String(rawHtml || '');
      } catch {
        return '';
      }

      const sanitizeNode = (node) => {
        const children = [...(node?.childNodes || [])];
        children.forEach((child) => {
          if (!child) return;
          if (child.nodeType === Node.COMMENT_NODE) {
            child.remove();
            return;
          }
          if (child.nodeType !== Node.ELEMENT_NODE) return;

          const tag = String(child.tagName || '').toLowerCase();
          if (!allowTags.has(tag)) {
            const text = document.createTextNode(child.textContent || '');
            child.replaceWith(text);
            return;
          }

          [...child.attributes].forEach((attr) => {
            const name = String(attr?.name || '').toLowerCase();
            if (name === 'class') {
              const safeClasses = String(child.className || '')
                .split(/\s+/)
                .filter(Boolean)
                .filter(cls => /^[a-z0-9_-]+$/i.test(cls));
              child.className = safeClasses.join(' ');
              return;
            }
            child.removeAttribute(name);
          });

          sanitizeNode(child);
        });
      };

      try {
        sanitizeNode(template.content);
        const wrapper = document.createElement('div');
        wrapper.appendChild(template.content);
        return wrapper.innerHTML;
      } catch {
        return '';
      }
    };

    const renderOutputPreview = ({ toolId, fields, output, outputSummary }) => {
      if (typeof output === 'string') {
        const { text, truncated, total } = clampText(output, 120_000);
        return `
          <pre class="tools-session-pre">${escapeHtml(text)}</pre>
          ${truncated ? `<p class="tools-session-truncate-note">Preview truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
        `.trim();
      }

      if (!output || typeof output !== 'object' || Array.isArray(output)) {
        if (!output) {
          return `<p class="tools-dashboard-empty">${outputSummary ? escapeHtml(outputSummary) : 'No output saved for this session yet.'}</p>`;
        }
        try {
          const json = JSON.stringify(output, null, 2);
          const { text, truncated, total } = clampText(json, 120_000);
          return `
            <pre class="tools-session-pre">${escapeHtml(text)}</pre>
            ${truncated ? `<p class="tools-session-truncate-note">Preview truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
          `.trim();
        } catch {
          return `<p class="tools-dashboard-empty">${outputSummary ? escapeHtml(outputSummary) : 'Unable to preview output.'}</p>`;
        }
      }

      const kind = String(output.kind || '').trim();
      const summary = String(output.summary || outputSummary || '').trim();
      const title = summary ? `<p class="tools-session-output-summary">${escapeHtml(summary)}</p>` : '';

      if (kind === 'html') {
        const html = sanitizePreviewHtml(output.html || '');
        const styleVars = (() => {
          if (toolId !== 'text-compare') return '';
          const mapping = {
            '--textcompare-ins-bg': 'textcompare-ins-bg',
            '--textcompare-ins-text': 'textcompare-ins-text',
            '--textcompare-del-bg': 'textcompare-del-bg',
            '--textcompare-del-text': 'textcompare-del-text',
            '--textcompare-del-strike': 'textcompare-del-strike'
          };
          const parts = [];
          Object.entries(mapping).forEach(([cssVar, fieldKey]) => {
            const value = normalizeHexColor(fields?.[fieldKey]?.value);
            if (!value) return;
            parts.push(`${cssVar}:${value}`);
          });
          return parts.length ? ` style="${parts.join(';')}"` : '';
        })();
        const classes = toolId === 'text-compare' ? 'tools-session-output textcompare-output' : 'tools-session-output';
        return `
          ${title}
          <div class="${classes}"${styleVars}>${html || '<p class="tools-dashboard-empty">No preview available.</p>'}</div>
        `.trim();
      }

      if (kind === 'image') {
        const src = String(output.dataUrl || '').trim();
        if (!src) return `<p class="tools-dashboard-empty">No preview available.</p>`;
        const alt = outputSummary ? `Saved output preview (${outputSummary})` : 'Saved output preview';
        return `
          ${title}
          <div class="tools-session-output">
            <img class="tools-session-image" src="${escapeHtml(src)}" alt="${escapeHtml(alt)}" loading="lazy">
          </div>
        `.trim();
      }

      if (kind === 'text') {
        const { text, truncated, total } = clampText(output.text || '', 120_000);
        return `
          ${title}
          <pre class="tools-session-pre">${escapeHtml(text)}</pre>
          ${truncated ? `<p class="tools-session-truncate-note">Preview truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
        `.trim();
      }

      try {
        const json = JSON.stringify(output, null, 2);
        const { text, truncated, total } = clampText(json, 120_000);
        return `
          ${title}
          <pre class="tools-session-pre">${escapeHtml(text)}</pre>
          ${truncated ? `<p class="tools-session-truncate-note">Preview truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
        `.trim();
      } catch {
        return `<p class="tools-dashboard-empty">Unable to preview output.</p>`;
      }
    };

    const renderKeyValueEntries = (entries, emptyMessage) => {
      const safeEntries = Array.isArray(entries) ? entries.filter(Boolean) : [];
      if (!safeEntries.length) return `<p class="tools-dashboard-empty">${escapeHtml(emptyMessage || 'No inputs saved for this session yet.')}</p>`;
      return `
        <div class="tools-session-fields">
          ${safeEntries.map((entry) => {
            const label = escapeHtml(entry.label || '');
            const { text, truncated, total } = clampText(entry.value || '', 80_000);
            return `
              <details class="tools-session-field">
                <summary>${label}</summary>
                <pre class="tools-session-pre">${escapeHtml(text)}</pre>
                ${truncated ? `<p class="tools-session-truncate-note">Value truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
              </details>
            `.trim();
          }).join('')}
        </div>
      `.trim();
    };

    const renderFields = (fields) => {
      const entries = fields && typeof fields === 'object' ? Object.entries(fields) : [];
      if (!entries.length) return '<p class="tools-dashboard-empty">No inputs saved for this session yet.</p>';

      const safeEntries = entries
        .filter(([key]) => Boolean(String(key || '').trim()))
        .sort(([a], [b]) => String(a).localeCompare(String(b)));

      return `
        <div class="tools-session-fields">
          ${safeEntries.map(([key, payload]) => {
            const kind = String(payload?.kind || 'value');
            const label = escapeHtml(key);

            if (kind === 'checkbox') {
              const checked = payload?.checked ? 'Checked' : 'Unchecked';
              const value = String(payload?.value || '').trim();
              return `
                <details class="tools-session-field">
                  <summary>${label}</summary>
                  <p class="tools-session-field-meta">${escapeHtml(kind)} · ${escapeHtml(checked)}${value ? ` · value ${escapeHtml(value)}` : ''}</p>
                </details>
              `.trim();
            }

            if (kind === 'radio') {
              const value = String(payload?.value || '');
              const { text, truncated, total } = clampText(value, 80_000);
              return `
                <details class="tools-session-field">
                  <summary>${label}</summary>
                  <p class="tools-session-field-meta">${escapeHtml(kind)}</p>
                  <pre class="tools-session-pre">${escapeHtml(text)}</pre>
                  ${truncated ? `<p class="tools-session-truncate-note">Value truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
                </details>
              `.trim();
            }

            if (kind === 'multi') {
              const values = Array.isArray(payload?.values) ? payload.values.map(v => String(v)) : [];
              const joined = values.join(', ');
              const { text, truncated, total } = clampText(joined, 80_000);
              return `
                <details class="tools-session-field">
                  <summary>${label}</summary>
                  <p class="tools-session-field-meta">${escapeHtml(kind)}</p>
                  <pre class="tools-session-pre">${escapeHtml(text)}</pre>
                  ${truncated ? `<p class="tools-session-truncate-note">Value truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
                </details>
              `.trim();
            }

            const value = String(payload?.value || '');
            const { text, truncated, total } = clampText(value, 80_000);
            return `
              <details class="tools-session-field">
                <summary>${label}</summary>
                <p class="tools-session-field-meta">${escapeHtml(kind)}</p>
                <pre class="tools-session-pre">${escapeHtml(text)}</pre>
                ${truncated ? `<p class="tools-session-truncate-note">Value truncated (${total.toLocaleString('en-US')} characters).</p>` : ''}
              </details>
            `.trim();
          }).join('')}
        </div>
      `.trim();
    };

    const fieldToText = (payload) => {
      if (!payload || typeof payload !== 'object') return '';
      const kind = String(payload.kind || '');
      if (kind === 'checkbox') return payload.checked ? 'Checked' : 'Unchecked';
      if (kind === 'radio') return String(payload.value || '');
      if (kind === 'multi') return Array.isArray(payload.values) ? payload.values.map(v => String(v)).join(', ') : '';
      if (kind === 'value') return String(payload.value || '');
      return '';
    };

    const pickFieldSubset = (fields, keys) => {
      const subset = {};
      if (!fields || typeof fields !== 'object') return subset;
      if (!Array.isArray(keys) || !keys.length) return subset;
      keys.forEach((key) => {
        if (!key) return;
        if (!fields[key]) return;
        subset[key] = fields[key];
      });
      return subset;
    };

    const renderSession = (record) => {
      const toolId = String(record?.toolId || '').trim();
      const sessionId = String(record?.sessionId || '').trim();
      const info = getToolInfo(toolId);
      const updated = record?.updatedAt ? formatTime(record.updatedAt) : '';
      const created = record?.createdAt ? formatTime(record.createdAt) : '';
      const outputSummary = String(record?.outputSummary || '').trim();
      const title = String(record?.title || '').trim();
      const note = String(record?.note || '').trim();
      const tags = Array.isArray(record?.tags) ? record.tags.map(v => String(v || '').trim()).filter(Boolean) : [];
      const pinned = Boolean(record?.pinned);
      const version = Math.max(1, Number(record?.version) || 1);
      const snapshot = record?.snapshot && typeof record.snapshot === 'object' ? record.snapshot : {};
      const fields = snapshot.fields && typeof snapshot.fields === 'object' ? snapshot.fields : {};
      const fieldMeta = snapshot.fieldMeta && typeof snapshot.fieldMeta === 'object' ? snapshot.fieldMeta : {};
      const inputKeys = Array.isArray(fieldMeta.inputs) ? fieldMeta.inputs.map(k => String(k || '').trim()).filter(Boolean) : [];
      const outputKeys = Array.isArray(fieldMeta.outputs) ? fieldMeta.outputs.map(k => String(k || '').trim()).filter(Boolean) : [];
      const settingKeys = Array.isArray(fieldMeta.settings) ? fieldMeta.settings.map(k => String(k || '').trim()).filter(Boolean) : [];

      let output = typeof snapshot.output === 'undefined' ? null : snapshot.output;
      if ((output === null || typeof output === 'undefined') && outputKeys.length) {
        if (outputKeys.length === 1) {
          output = { kind: 'text', text: fieldToText(fields[outputKeys[0]]), summary: outputSummary };
        } else {
          const data = {};
          outputKeys.forEach((key) => {
            data[key] = fieldToText(fields[key]);
          });
          try {
            output = { kind: 'text', text: JSON.stringify(data, null, 2), summary: outputSummary };
          } catch {
            output = { kind: 'text', text: '', summary: outputSummary };
          }
        }
      }

      const savedInputs = snapshot.inputs && typeof snapshot.inputs === 'object' ? snapshot.inputs : null;
      const inputEntries = (() => {
        if (savedInputs) {
          return Object.entries(savedInputs)
            .map(([label, value]) => ({ label: String(label || '').trim(), value: String(value ?? '') }))
            .filter((entry) => Boolean(entry.label));
        }

        if (inputKeys.length) {
          return inputKeys.map((key) => ({ label: key, value: fieldToText(fields[key]) }));
        }

        return [];
      })();

      const reopenHref = `${info.href}?session=${encodeURIComponent(sessionId)}`;

      if (subtitleEl) {
        subtitleEl.textContent = `${info.name}${updated ? ` · Updated ${updated}` : ''}${created && !updated ? ` · Created ${created}` : ''}`;
      }

      currentMeta = { title, note, tags, pinned, version };

      if (actionsEl) {
        actionsEl.innerHTML = `
          <a class="btn-secondary" href="${escapeHtml(reopenHref)}">Reopen</a>
          <button type="button" class="btn-ghost" data-tools-session-action="delete">Delete</button>
        `.trim();
      }

      if (bodyEl) {
        const advancedFields = Object.keys(pickFieldSubset(fields, settingKeys)).length
          ? renderFields(pickFieldSubset(fields, settingKeys))
          : '';

        bodyEl.innerHTML = `
          <div class="tools-session-grid">
            <section class="tools-dashboard-card" aria-labelledby="tools-session-output-title">
              <header class="tools-dashboard-card-head">
                <h2 id="tools-session-output-title">Output</h2>
                <p class="tools-dashboard-subtitle">${outputSummary ? escapeHtml(outputSummary) : 'Saved output summary (if available).'}</p>
              </header>
              ${renderOutputPreview({ toolId, fields, output, outputSummary })}
            </section>
            <section class="tools-dashboard-card" aria-labelledby="tools-session-inputs-title">
              <header class="tools-dashboard-card-head">
                <h2 id="tools-session-inputs-title">Inputs</h2>
                <p class="tools-dashboard-subtitle">Key inputs for this session.</p>
              </header>
              ${renderKeyValueEntries(inputEntries, 'No inputs saved for this session yet.')}
              ${advancedFields ? `
                <details class="tools-session-advanced">
                  <summary>Advanced settings</summary>
                  ${advancedFields}
                </details>
              `.trim() : ''}
            </section>
          </div>
          <details class="tools-session-details">
            <summary>Session details</summary>
            <div class="tools-session-details-form">
              <label class="tools-session-details-field">
                <span class="tools-session-details-label">Title</span>
                <input type="text" class="tools-sessions-input" value="${escapeHtml(title)}" data-tools-session-field="title" placeholder="Optional session title">
              </label>
              <label class="tools-session-details-field">
                <span class="tools-session-details-label">Tags</span>
                <input type="text" class="tools-sessions-input" value="${escapeHtml(tags.join(', '))}" data-tools-session-field="tags" placeholder="Comma-separated tags">
              </label>
              <label class="tools-session-details-field">
                <span class="tools-session-details-label">Note</span>
                <textarea class="tools-sessions-input tools-session-details-note" rows="3" data-tools-session-field="note" placeholder="Optional note">${escapeHtml(note)}</textarea>
              </label>
              <label class="tools-sessions-toggle tools-session-details-pin">
                <input type="checkbox" data-tools-session-field="pinned"${pinned ? ' checked' : ''}>
                Pin this session
              </label>
              <div class="tools-session-details-actions">
                <button type="button" class="btn-secondary" data-tools-session-action="reset-meta">Reset</button>
                <button type="button" class="btn-primary" data-tools-session-action="save-meta">Save details</button>
              </div>
            </div>
          </details>
        `.trim();
        enhanceAccountDisclosures(bodyEl);
      }
    };

    const open = async ({ toolId, sessionId }) => {
      const auth = window.ToolsAuth?.getAuth ? window.ToolsAuth.getAuth() : null;
      const authed = window.ToolsAuth?.authIsValid ? window.ToolsAuth.authIsValid(auth) : false;
      if (!authed) {
        setStatus('Sign in to view saved session details.');
        return;
      }

      currentToolId = String(toolId || '').trim();
      currentSessionId = String(sessionId || '').trim();
      if (!currentToolId || !currentSessionId) return;

      modalController.open();

      setStatus('Loading session...');
      if (subtitleEl) subtitleEl.textContent = '';
      if (actionsEl) actionsEl.innerHTML = '';
      if (bodyEl) bodyEl.innerHTML = '';

      let data;
      try {
        data = await window.ToolsState.getSession({ toolId: currentToolId, sessionId: currentSessionId });
      } catch (err) {
        setStatus(err?.message || 'Unable to load session.');
        return;
      }

      setStatus('');
      renderSession(data?.session);
    };

    const close = (options = {}) => {
      modalController.close({ ...options, onFinish: () => {
        setStatus('');
        if (subtitleEl) subtitleEl.textContent = '';
        if (actionsEl) actionsEl.innerHTML = '';
        if (bodyEl) bodyEl.innerHTML = '';
        currentToolId = '';
        currentSessionId = '';
      } });
    };

    modalEl.addEventListener('click', async (event) => {
      if (event.target === modalEl) close();
      const actionEl = event.target.closest('[data-tools-session-action]');
      if (!actionEl) return;
      const action = String(actionEl.dataset.toolsSessionAction || '').trim();
      if (action === 'close') {
        close();
        return;
      }
      if (action === 'reset-meta') {
        const titleEl = modalEl.querySelector('[data-tools-session-field="title"]');
        const tagsEl = modalEl.querySelector('[data-tools-session-field="tags"]');
        const noteEl = modalEl.querySelector('[data-tools-session-field="note"]');
        const pinnedEl = modalEl.querySelector('[data-tools-session-field="pinned"]');
        if (titleEl) titleEl.value = currentMeta.title || '';
        if (tagsEl) tagsEl.value = (currentMeta.tags || []).join(', ');
        if (noteEl) noteEl.value = currentMeta.note || '';
        if (pinnedEl) pinnedEl.checked = !!currentMeta.pinned;
        setStatus('');
        return;
      }
      if (action === 'save-meta') {
        if (!currentToolId || !currentSessionId) return;
        if (!window.ToolsState?.updateSessionMeta) {
          setStatus('Session update API is unavailable.');
          return;
        }

        const titleEl = modalEl.querySelector('[data-tools-session-field="title"]');
        const tagsEl = modalEl.querySelector('[data-tools-session-field="tags"]');
        const noteEl = modalEl.querySelector('[data-tools-session-field="note"]');
        const pinnedEl = modalEl.querySelector('[data-tools-session-field="pinned"]');

        const title = titleEl ? String(titleEl.value || '') : '';
        const tags = tagsEl ? parseTagsInput(tagsEl.value || '') : [];
        const note = noteEl ? String(noteEl.value || '') : '';
        const pinned = pinnedEl ? !!pinnedEl.checked : false;

        setStatus('Saving session details...');
        try {
          const res = await window.ToolsState.updateSessionMeta({
            toolId: currentToolId,
            sessionId: currentSessionId,
            title,
            note,
            tags,
            pinned,
            expectedVersion: currentMeta.version
          });
          const meta = res?.session || {};
          currentMeta = {
            title: String(meta.title || '').trim(),
            note: String(meta.note || '').trim(),
            tags: Array.isArray(meta.tags) ? meta.tags.map(v => String(v || '').trim()).filter(Boolean) : [],
            pinned: Boolean(meta.pinned),
            version: Math.max(1, Number(meta.version) || currentMeta.version || 1)
          };
          if (titleEl) titleEl.value = currentMeta.title;
          if (tagsEl) tagsEl.value = currentMeta.tags.join(', ');
          if (noteEl) noteEl.value = currentMeta.note;
          if (pinnedEl) pinnedEl.checked = !!currentMeta.pinned;
          setStatus('Saved.');
          setTimeout(() => setStatus(''), 1200);
          try {
            document.dispatchEvent(new CustomEvent('tools:session-meta-updated', { detail: { toolId: currentToolId, sessionId: currentSessionId, meta } }));
          } catch {}
        } catch (err) {
          setStatus(err?.message || 'Unable to save session details.');
        }
        return;
      }
      if (action === 'delete') {
        if (!currentToolId || !currentSessionId) return;
        const ok = window.confirm('Delete this saved session? This cannot be undone.');
        if (!ok) return;
        try {
          await window.ToolsState.deleteSession({
            toolId: currentToolId,
            sessionId: currentSessionId,
            expectedVersion: currentMeta.version
          });
          document.querySelectorAll(`[data-session-tool="${CSS.escape(currentToolId)}"][data-session-id="${CSS.escape(currentSessionId)}"]`).forEach((el) => el.remove());
          try {
            document.dispatchEvent(new CustomEvent('tools:session-deleted', { detail: { toolId: currentToolId, sessionId: currentSessionId } }));
          } catch {}
          close();
        } catch (err) {
          setStatus(err?.message || 'Unable to delete session.');
        }
      }
    });

    document.addEventListener('keydown', (event) => {
      if (!modalController.isOpen()) return;
      if (event.key === 'Escape') {
        close();
        return;
      }
      modalController.trapFocus(event);
    });

    return { open, close };
  };

  const createSignOutHandler = ({ beforeSignOut, isActive, setStatus } = {}) => {
    let pending = null;
    return () => {
      if (!isActive()) return Promise.resolve(false);
      if (pending) return pending;
      const owner = currentDraftOwner;
      pending = (async () => {
        if (!canSignOut(owner) || await beforeSignOut?.() === false || !isActive() || !canSignOut(owner)) return false;
        setStatus('Signing out…');
        const logout = window.ToolsAuth.signOut();
        document.dispatchEvent(new CustomEvent('tools:auth-changed', { detail: { source: 'tools-account-ui' } }));
        await logout;
        return true;
      })().catch((err) => {
        setStatus(err?.message || 'Unable to finish signing out.');
        return false;
      }).finally(() => { pending = null; });
      return pending;
    };
  };

  const initAccountBar = ({ toolId, capabilities, onOpenAccount, onSignOut } = {}) => {
    const barEl = (() => {
      let existing = $('[data-tools-account="bar"]');
      if (!existing) {
        existing = document.createElement('div');
        existing.className = 'tools-account-bar';
        existing.setAttribute('data-tools-account', 'bar');
      }
      if (!existing.classList.contains('tools-account-bar')) {
        existing.classList.add('tools-account-bar');
      }

      const dockHost = existing.closest('[data-tools-account="dock"]');
      if (dockHost) {
        let dockInner = dockHost.querySelector('[data-tools-account="dock-inner"]');
        if (!dockInner) {
          dockInner = document.createElement('div');
          dockInner.className = 'wrapper tools-account-dock-inner';
          dockInner.setAttribute('data-tools-account', 'dock-inner');
          dockHost.appendChild(dockInner);
        }
        if (!dockInner.contains(existing)) dockInner.appendChild(existing);
        return existing;
      }

      const headerHost = document.querySelector('#combined-header-nav');
      const main = document.querySelector('main') || document.querySelector('#main');
      let dock = document.querySelector('[data-tools-account="dock"]');
      if (!dock) {
        dock = document.createElement('div');
        dock.className = 'tools-account-dock';
        dock.setAttribute('data-tools-account', 'dock');
        dock.innerHTML = '<div class="wrapper tools-account-dock-inner" data-tools-account="dock-inner"></div>';
        const hero = document.querySelector('.tools-hero');
        if (hero && hero.insertAdjacentElement) {
          hero.insertAdjacentElement('afterend', dock);
        } else if (headerHost && headerHost.insertAdjacentElement) {
          headerHost.insertAdjacentElement('afterend', dock);
        } else if (main && main.parentNode) {
          main.parentNode.insertBefore(dock, main);
        } else {
          document.body.insertBefore(dock, document.body.firstChild);
        }
      }

      let dockInner = dock.querySelector('[data-tools-account="dock-inner"]');
      if (!dockInner) {
        dockInner = document.createElement('div');
        dockInner.className = 'wrapper tools-account-dock-inner';
        dockInner.setAttribute('data-tools-account', 'dock-inner');
        dock.appendChild(dockInner);
      }
      dockInner.appendChild(existing);

      return existing;
    })();
    if (!barEl) return {
      barEl: null,
      setStatus: () => {},
      setTransientStatus: () => {},
      setPersistenceState: () => {},
      destroy: () => {}
    };

    let sessionId = '';
    let statusText = '';
    let saveState = 'clean';
    let statusGeneration = 0;
    const refs = ensureAccountBarStructure({ barEl, capabilities });
    const sync = () => {
      syncAccountBarState({ refs, capabilities, saveState, statusText });
    };

    const setStatus = (nextStatus, nextSessionId) => {
      if (typeof nextSessionId === 'string') sessionId = nextSessionId;
      statusGeneration += 1;
      statusText = String(nextStatus || '').trim();
      if (refs?.barEl) refs.barEl.dataset.sessionState = sessionId ? 'saved' : 'new';
      sync();
    };

    const setTransientStatus = (nextStatus, delay = 1500) => {
      setStatus(nextStatus);
      const generation = statusGeneration;
      window.setTimeout(() => {
        if (statusGeneration === generation) setStatus('');
      }, delay);
    };

    const setPersistenceState = (nextState) => {
      saveState = ['clean', 'dirty', 'saving', 'saved', 'error'].includes(nextState)
        ? nextState
        : 'clean';
      sync();
    };

    sync();

    const handleBarClick = (event) => {
      const button = event.target.closest('[data-tools-action]');
      if (!button) return;
      const action = button.dataset.toolsAction;
      if (button.getAttribute('aria-disabled') === 'true') return;
      if (action === 'sign-in') {
        window.ToolsAuth.signIn(getSignInOptions(capabilities))
          .catch((err) => setStatus(err?.message || 'Unable to start sign-in.'));
      } else if (action === 'sign-out') {
        if (typeof onSignOut === 'function') onSignOut();
      } else if (action === 'new-session') {
        setActiveSessionId(toolId, '');
        setSessionParam('');
        setStatus('New session (not saved yet).', '');
        try {
          document.dispatchEvent(new CustomEvent('tools:new-session', { detail: { toolId } }));
        } catch {}
      } else if (action === 'open-account') {
        if (typeof onOpenAccount === 'function') onOpenAccount();
      }
    };

    const handleAuthChanged = (event) => {
      const source = String(event?.detail?.source || '').trim();
      if (source !== 'tools-account-ui' && !['saving', 'error'].includes(saveState)) {
        statusGeneration += 1;
        statusText = '';
      }
      sync();
    };

    barEl.addEventListener('click', handleBarClick);
    document.addEventListener('tools:auth-changed', handleAuthChanged);

    return {
      barEl,
      setStatus,
      setTransientStatus,
      setPersistenceState,
      destroy: () => {
        barEl.removeEventListener('click', handleBarClick);
        document.removeEventListener('tools:auth-changed', handleAuthChanged);
      }
    };
  };

  // Route drafts stay in memory. Unsynced account drafts also use a local retry
  // cache, with the same secret-excluding serializer as saved sessions.
  const routeDrafts = new Map();
  const draftOwner = () => String(window.ToolsAuth.getUser?.(window.ToolsAuth.getAuth())?.sub || 'guest');
  let currentDraftOwner = draftOwner();
  // An expired credential is no longer valid for writes, but its editor can
  // still finish signing out. Never carry that intent over to a new identity.
  const canSignOut = (owner) => {
    const liveOwner = draftOwner();
    return owner !== 'guest' && owner === currentDraftOwner && (liveOwner === owner || liveOwner === 'guest');
  };

  const initToolAutoSave = ({ toolId, root, setStatus, setPersistenceState, persistenceMode = 'autosave' }) => {
    if (!toolId || !root) return;

    const owner = draftOwner();
    const previousOwner = root.dataset?.toolsDraftOwner || '';
    const inheritedAccountInput = previousOwner && previousOwner !== owner && (previousOwner !== 'guest' || root.dataset?.toolsGuestInput === 'true');
    if (inheritedAccountInput) {
      // Tool modules can retain private output, files, and pending work outside
      // their form fields. Start a fresh document before a different account
      // can adopt any of that state, then restore only its own saved work.
      setSessionParam('');
      if (owner !== 'guest') {
        // Remove the old fields before reloading so browser form restoration
        // cannot carry their values into the new document.
        root.replaceChildren();
        window.location.reload();
      }
      // During hosted sign-out, leave navigation to ToolsAuth. Keep the old
      // owner marker and install no capture/dirty handlers in this interval.
      const isolatedCleanup = () => {};
      isolatedCleanup.beforeLeave = async () => true;
      isolatedCleanup.beforeSignOut = async () => false;
      return isolatedCleanup;
    }
    if (root.dataset) root.dataset.toolsDraftOwner = owner;
    // Preserve input already present when authentication finishes or this route remounts.
    const hasExistingInput = [...(root.querySelectorAll?.('input, textarea, select, [contenteditable="true"]') || [])].some((field) => {
      const type = String(field.type || '').toLowerCase();
      const tag = String(field.tagName || '').toLowerCase();
      if (['button', 'submit', 'reset', 'hidden'].includes(type)) return false;
      if (type === 'file') return Boolean(field.files?.length);
      if (type === 'color') return String(field.value || '').toLowerCase() !== String(field.defaultValue || '#000000').toLowerCase();
      if (['checkbox', 'radio'].includes(type)) return field.checked !== field.defaultChecked;
      if (tag === 'select') {
        const options = [...field.options];
        const hasDefault = options.some((option) => option.defaultSelected);
        return options.some((option, index) => option.selected !== (option.defaultSelected || (!hasDefault && !field.multiple && index === 0)));
      }
      if (field.isContentEditable) return Boolean(field.textContent?.trim());
      return String(field.value || '') !== String(field.defaultValue || '');
    });
    const sessionIdFromUrl = getSessionParam() || '';
    const sharedInput = root.dataset?.toolsSharedInput === 'true' || /(?:^|[?&])s=/i.test(window.location.search);
    const explicitContent = sharedInput || sessionIdFromUrl || /(?:^|[?&])(?:share|shared|state|data|input|text|session)=/i.test(window.location.search);
    const authed = window.ToolsAuth.authIsValid(window.ToolsAuth.getAuth());
    const autosaveEnabled = persistenceMode === 'autosave';
    const pendingDraftKey = `toolsPendingDraft:${encodeURIComponent(owner)}:${toolId}`;
    const pendingDraft = (() => {
      if (!autosaveEnabled || !authed || owner === 'guest' || hasExistingInput || sharedInput) return null;
      try {
        const draft = JSON.parse(localStorage.getItem(pendingDraftKey) || 'null');
        if (draft?.owner !== owner || !draft?.dirty || !draft?.snapshot || typeof draft.snapshot !== 'object') return null;
        if (sessionIdFromUrl && sessionIdFromUrl !== draft.sessionId) return null;
        return draft;
      } catch { return null; }
    })();
    let sessionId = sessionIdFromUrl || (authed && !sharedInput ? (pendingDraft?.sessionId || getActiveSessionId(toolId)) : '') || '';
    let sessionVersion = sessionId ? null : 0;
    let dirty = hasExistingInput;
    if (owner === 'guest' && hasExistingInput && root.dataset) root.dataset.toolsGuestInput = 'true';
    let dirtyGeneration = dirty ? 1 : 0;
    let dataGeneration = 0;
    let isFindingLatest = false;
    let sessionLoadPromise = null;
    let saveInFlight = false;
    let savePromise = null;
    let autosaveTimer = 0;
    let retryDelay = AUTO_SAVE_DEBOUNCE_MS;
    let isApplying = false;
    let statusClearTimer = 0;
    let disposed = false;
    const guestKey = `tools:${toolId}`;
    let guestTimer = 0;
    let dismissGuestNotice = null;
    let guestCleared = false;
    const originalFields = serializeToolFields(root, { draftOnly: true });
    const persistGuest = () => {
      window.clearTimeout(guestTimer);
      if (owner !== 'guest' || owner !== draftOwner() || disposed || explicitContent || guestCleared) return;
      const fields = serializeToolFields(root, { draftOnly: true });
      if (!dirty || (!hasExistingInput && JSON.stringify(fields) === JSON.stringify(originalFields))) {
        window.SiteSessionDrafts?.remove(guestKey);
        return;
      }
      window.SiteSessionDrafts?.write(guestKey, fields);
    };
    const clearGuest = () => {
      guestCleared = true;
      window.clearTimeout(guestTimer);
      window.SiteSessionDrafts?.remove(guestKey);
      routeDrafts.delete(draftKey());
      dismissGuestNotice?.();
    };
    const draftKey = () => `${toolId}:${sessionId}`;
    const captureSnapshot = () => {
      const snapshot = buildSnapshot({ toolId, root });
      const captured = captureToolPayload({ toolId, root, sessionId, snapshot });
      if (typeof captured?.output !== 'undefined') snapshot.output = captured.output;
      if (captured?.inputs && typeof captured.inputs === 'object') snapshot.inputs = captured.inputs;
      return { snapshot, outputSummary: String(captured?.outputSummary || '').trim() };
    };
    const persistPendingDraft = (captured) => {
      if (!autosaveEnabled || !dirty || disposed || owner === 'guest') return '';
      try {
        const serialized = JSON.stringify({ ...captured, dirty, sessionId, sessionVersion, owner });
        localStorage.setItem(pendingDraftKey, serialized);
        return serialized;
      } catch { return ''; }
    };
    const forgetPendingDraft = (serialized) => {
      try {
        if (!serialized || localStorage.getItem(pendingDraftKey) === serialized) localStorage.removeItem(pendingDraftKey);
      } catch {}
    };
    const rememberDraft = () => {
      if (owner === 'guest') {
        persistGuest();
        return;
      }
      // Expiry and peer logout can invalidate auth before the editor unmounts.
      // Only checkpoint the original editor, and only under its original key.
      if (owner !== draftOwner()) {
        if (dirty && root.dataset?.toolsDraftOwner === owner) persistPendingDraft(captureSnapshot());
        return;
      }
      const captured = captureSnapshot();
      routeDrafts.set(draftKey(), { ...captured, dirty, sessionVersion, owner });
      persistPendingDraft(captured);
    };

    const updateStatus = (message) => {
      if (statusClearTimer) {
        window.clearTimeout(statusClearTimer);
        statusClearTimer = 0;
      }
      if (setStatus) setStatus(message, sessionId);
    };

    const clearStatusAfter = (delay = 1200) => {
      if (statusClearTimer) window.clearTimeout(statusClearTimer);
      statusClearTimer = window.setTimeout(() => {
        statusClearTimer = 0;
        if (setStatus) setStatus('', sessionId);
      }, delay);
    };

    const updatePersistence = (nextState) => {
      if (setPersistenceState) setPersistenceState(nextState);
    };

    const scheduleAutoSave = (delay = AUTO_SAVE_DEBOUNCE_MS) => {
      if (!autosaveEnabled || disposed || owner === 'guest' || !dirty) return;
      if (autosaveTimer) window.clearTimeout(autosaveTimer);
      autosaveTimer = window.setTimeout(() => {
        autosaveTimer = 0;
        if (disposed || !dirty || isFindingLatest) return;
        saveSession({ source: 'autosave' }).catch((err) => logAsyncError('tool-autosave:scheduled-save', err));
      }, delay);
    };

    const fetchSessionState = async ({ keepLocal = false } = {}) => {
      const auth = window.ToolsAuth.getAuth();
      if (!window.ToolsAuth.authIsValid(auth) || !sessionId) return;
      const loadGeneration = dirtyGeneration;
      const loadDataGeneration = dataGeneration;
      updateStatus('Loading session...');
      try {
        const data = await window.ToolsState.getSession({ toolId, sessionId });
        if (disposed || owner !== draftOwner() || loadDataGeneration !== dataGeneration) return;
        const snapshot = data?.session?.snapshot;
        sessionVersion = Math.max(1, Number(data?.session?.version) || 1);
        if (snapshot && typeof snapshot === 'object') {
          if (keepLocal || dirtyGeneration !== loadGeneration) {
            dirty = true;
            updatePersistence('dirty');
            updateStatus('Session loaded. Your newer changes were kept.');
          } else {
            isApplying = true;
            try {
              applyToolFields(root, snapshot.fields || {});
            } finally {
              isApplying = false;
            }
            notifySessionApplied({ toolId, root, sessionId, snapshot });
            if (root.dataset) root.dataset.toolsDraftOwner = owner;
            dirty = false;
            updatePersistence('clean');
            updateStatus('Session loaded.');
          }
          clearStatusAfter(1500);
          try {
            await window.ToolsState.logActivity({ toolId, type: 'session_load', summary: `Loaded session ${sessionId}` });
          } catch (err) {
            console.error('[tools-account-ui] Failed to log session load activity:', err);
          }
        }
      } catch (err) {
        if (disposed || owner !== draftOwner() || loadDataGeneration !== dataGeneration) return;
        if (err?.status === 404 || err?.status === 410) {
          sessionId = '';
          sessionVersion = 0;
          dirty = dirty || dirtyGeneration !== loadGeneration;
          updatePersistence(dirty ? 'dirty' : 'clean');
          setActiveSessionId(toolId, '');
          setSessionParam('');
          updateStatus('That saved session is no longer available. New session started.');
          return;
        }
        updateStatus('Saved work could not be loaded. Retrying automatically…');
      } finally {
        if (!disposed && owner === draftOwner() && dirty) scheduleAutoSave();
      }
    };

    const applySession = (options = {}) => {
      if (sessionLoadPromise) return sessionLoadPromise;
      sessionLoadPromise = fetchSessionState(options).finally(() => { sessionLoadPromise = null; });
      return sessionLoadPromise;
    };

    const resumeLatestSession = async () => {
      if (sessionId || dirty || !window.ToolsState.listSessions) return;
      const loadGeneration = dirtyGeneration;
      const loadDataGeneration = dataGeneration;
      isFindingLatest = true;
      updateStatus('Checking for saved work…');
      try {
        const data = await window.ToolsState.listSessions({ toolId, limit: 1 });
        if (disposed || owner !== draftOwner() || loadDataGeneration !== dataGeneration || dirty || dirtyGeneration !== loadGeneration || sessionId) return;
        const latest = data?.sessions?.find((session) => session?.sessionId && (!session.toolId || session.toolId === toolId));
        if (!latest) {
          updateStatus('');
          return;
        }
        sessionId = String(latest.sessionId);
        sessionVersion = null;
        setActiveSessionId(toolId, sessionId);
        setSessionParam(sessionId);
        await applySession();
      } catch (err) {
        if (!disposed && owner === draftOwner() && loadDataGeneration === dataGeneration) updateStatus('Saved work could not be loaded. Open Account to retry.');
      } finally {
        isFindingLatest = false;
        if (!disposed && owner === draftOwner() && dirty && !sessionId) updateStatus('');
        if (!disposed && owner === draftOwner() && dirty) scheduleAutoSave();
      }
    };

    const performSessionSave = async ({ keepalive, source = 'autosave' } = {}) => {
      if (disposed || owner === 'guest') return false;
      if (!window.ToolsAuth.authIsValid(window.ToolsAuth.getAuth())) {
        const generation = dataGeneration;
        rememberDraft();
        retryDelay = AUTO_SAVE_MS;
        updateStatus('Reconnecting to your account…');
        await window.ToolsAuth.ensureFreshAuth();
        if (disposed || generation !== dataGeneration) return false;
        if (!window.ToolsAuth.authIsValid(window.ToolsAuth.getAuth())) {
          rememberDraft();
          updatePersistence('error');
          updateStatus('Changes are not synced. Sign in to the same account to resume.');
          return false;
        }
        if (owner !== draftOwner()) {
          document.dispatchEvent(new CustomEvent('tools:auth-changed', { detail: { source: 'tools-auth-renewal' } }));
          return false;
        }
      }
      if (owner !== draftOwner()) return false;
      if (isFindingLatest) {
        updateStatus('Checking for saved work…');
        return false;
      }
      if (sessionId && sessionVersion === null) {
        await applySession({ keepLocal: dirty });
        if (disposed || owner !== draftOwner() || (sessionId && sessionVersion === null)) return false;
      }
      const saveGeneration = dirtyGeneration;
      const saveDataGeneration = dataGeneration;
      let saveFailed = false;
      saveInFlight = true;
      updatePersistence('saving');
      updateStatus('Saving…');
      const saveAction = sessionId ? 'update' : 'create';

      const { snapshot, outputSummary } = captureSnapshot();
      const pendingWrite = persistPendingDraft({ snapshot, outputSummary });
      try {
        const res = await window.ToolsState.saveSession({
          toolId,
          sessionId: sessionId || undefined,
          snapshot,
          outputSummary: outputSummary || undefined,
          expectedVersion: sessionVersion === null ? undefined : sessionVersion,
          keepalive: !!keepalive
        });
        if (disposed || owner !== draftOwner() || saveDataGeneration !== dataGeneration) return false;
        const nextSessionId = res?.session?.sessionId ? String(res.session.sessionId) : sessionId;
        sessionVersion = Math.max(1, Number(res?.session?.version) || sessionVersion || 1);
        if (nextSessionId && nextSessionId !== sessionId) {
          routeDrafts.delete(draftKey());
          sessionId = nextSessionId;
          setActiveSessionId(toolId, sessionId);
          setSessionParam(sessionId);
        }
        dirty = dirtyGeneration !== saveGeneration;
        if (!dirty && pendingWrite) forgetPendingDraft(pendingWrite);
        else if (dirty) persistPendingDraft(captureSnapshot());
        updatePersistence(dirty ? 'dirty' : 'clean');
        updateStatus(dirty ? 'Saved. More changes are waiting.' : 'Saved.');
        clearStatusAfter();
        window.ToolsState.logActivity({
          toolId,
          type: 'session_save',
          summary: `Saved session ${sessionId}`,
          keepalive: !!keepalive
        }).catch((err) => logAsyncError('tool-autosave:log-save', err));
        if (typeof window.gaEvent === 'function') {
          window.gaEvent('tool_session_save', {
            tool_id: toolId,
            action: saveAction,
            save_source: ['manual', 'autosave', 'page_exit'].includes(source) ? source : 'autosave'
          });
        }
      } catch (err) {
        if (disposed || owner !== draftOwner() || saveDataGeneration !== dataGeneration) return false;
        saveFailed = true;
        dirty = true;
        if (autosaveEnabled && ['VERSION_CONFLICT', 'SESSION_EXPIRED'].includes(err?.data?.code)) {
          // Preserve both copies if another tab saved this record first.
          // The current draft will be saved as a new continuation automatically.
          sessionId = '';
          sessionVersion = 0;
          setActiveSessionId(toolId, '');
          setSessionParam('');
        }
        persistPendingDraft(captureSnapshot());
        updatePersistence('error');
        updateStatus(autosaveEnabled ? 'Changes are not saved yet. Retrying automatically…' : (err?.message || 'Save failed.'));
      } finally {
        saveInFlight = false;
        retryDelay = saveFailed ? AUTO_SAVE_MS : AUTO_SAVE_DEBOUNCE_MS;
        if (!disposed && !saveFailed && dirty) updatePersistence('dirty');
      }
      return !saveFailed;
    };

    const saveSession = (options = {}) => {
      if (savePromise) return savePromise;
      if (autosaveTimer) {
        window.clearTimeout(autosaveTimer);
        autosaveTimer = 0;
      }
      savePromise = performSessionSave(options).finally(() => {
        savePromise = null;
        if (dirty) scheduleAutoSave(retryDelay);
      });
      return savePromise;
    };

    const handleSaveSession = (event) => {
      if (event?.detail?.toolId && event.detail.toolId !== toolId) return;
      saveSession({ source: 'manual' }).catch((err) => logAsyncError('tools:save-session', err));
    };

    const handleNewSession = (event) => {
      if (event?.detail?.toolId && event.detail.toolId !== toolId) return;
      clearGuest();
      dataGeneration += 1;
      routeDrafts.delete(draftKey());
      forgetPendingDraft();
      sessionId = '';
      sessionVersion = 0;
      dirty = false;
      dirtyGeneration = 0;
      updatePersistence('clean');
      setActiveSessionId(toolId, '');
      updateStatus('New session (not saved yet).');
    };
    const handleAccountDataDeleted = () => {
      dataGeneration += 1;
      routeDrafts.clear();
      forgetPendingDraft();
      sessionId = '';
      sessionVersion = 0;
      dirty = false;
      dirtyGeneration = 0;
      updatePersistence('clean');
      setActiveSessionId(toolId, '');
      updateStatus('Account history deleted. New session started.');
    };
    const handleSessionMetaUpdated = (event) => {
      const detail = event?.detail || {};
      if (String(detail.toolId || '').trim() !== toolId) return;
      if (!sessionId || String(detail.sessionId || '').trim() !== sessionId) return;
      const nextVersion = Number(detail.meta?.version);
      if (Number.isInteger(nextVersion) && nextVersion > 0) sessionVersion = nextVersion;
    };
    const handleSessionDeleted = (event) => {
      const detail = event?.detail || {};
      if (String(detail.toolId || '').trim() !== toolId) return;
      if (!sessionId || String(detail.sessionId || '').trim() !== sessionId) return;
      dataGeneration += 1;
      routeDrafts.delete(draftKey());
      forgetPendingDraft();
      sessionId = '';
      sessionVersion = 0;
      dirty = false;
      dirtyGeneration = 0;
      updatePersistence('clean');
      setActiveSessionId(toolId, '');
      setSessionParam('');
      updateStatus('Saved session deleted. New session started.');
    };

    const markDirty = () => {
      if (isApplying) return;
      guestCleared = false;
      if (owner === 'guest' && root.dataset) root.dataset.toolsGuestInput = 'true';
      if (root.dataset) root.dataset.toolsDraftOwner = owner;
      dirty = true;
      dirtyGeneration += 1;
      if (!saveInFlight) updatePersistence('dirty');
      scheduleAutoSave();
      if (owner === 'guest') {
        window.clearTimeout(guestTimer);
        guestTimer = window.setTimeout(persistGuest, 500);
      }
    };

    const handleSessionDirty = (event) => {
      if (event?.detail?.toolId && event.detail.toolId !== toolId) return;
      markDirty();
    };

    document.addEventListener('tools:save-session', handleSaveSession);
    document.addEventListener('tools:new-session', handleNewSession);
    document.addEventListener('tools:account-data-deleted', handleAccountDataDeleted);
    document.addEventListener('tools:session-meta-updated', handleSessionMetaUpdated);
    document.addEventListener('tools:session-deleted', handleSessionDeleted);
    document.addEventListener('tools:session-dirty', handleSessionDirty);
    root.addEventListener('input', markDirty);
    root.addEventListener('change', markDirty);
    root.addEventListener('submit', markDirty);
    const handleClear = (event) => {
      if (event.type === 'reset' || event.target.closest?.('[data-tools-draft-clear]')) {
        // Run after the tool's own synchronous clear handler.
        queueMicrotask(clearGuest);
      }
    };
    root.addEventListener('reset', handleClear);
    root.addEventListener('click', handleClear);
    document.addEventListener('tools:session-cleared', clearGuest);

    setActiveSessionId(toolId, sessionId);
    updatePersistence(dirty ? 'dirty' : 'clean');

    const guestFields = owner === 'guest' && !authed && !hasExistingInput && !explicitContent ? window.SiteSessionDrafts?.read(guestKey) : null;
    const guestDraft = guestFields ? { owner, dirty: true, sessionVersion: 0, snapshot: { fields: guestFields } } : null;
    const localDraft = guestDraft || (!sharedInput && !hasExistingInput && (authed || !explicitContent) ? routeDrafts.get(draftKey()) : null) || pendingDraft;
    if (localDraft?.owner === owner) {
      isApplying = true;
      try {
        applyToolFields(root, localDraft.snapshot.fields || {});
        notifySessionApplied({ toolId, root, sessionId, snapshot: localDraft.snapshot });
      } finally {
        isApplying = false;
      }
      dirty = localDraft.dirty;
      dirtyGeneration = dirty ? 1 : 0;
      sessionVersion = localDraft.sessionVersion;
      if (root.dataset) root.dataset.toolsDraftOwner = owner;
      updatePersistence(dirty ? 'dirty' : 'clean');
      if (guestDraft) {
        if (root.dataset) root.dataset.toolsGuestInput = 'true';
        const summary = root.closest('[data-site-route-body]')?.querySelector('.personal-tool-header__summary')
          || document.querySelector('.personal-tool-header__summary');
        dismissGuestNotice = window.SiteSessionDrafts?.notice({ replace: summary, container: root, onDiscard: () => {
          isApplying = true;
          try {
            applyToolFields(root, originalFields);
            notifySessionApplied({ toolId, root, sessionId: '', snapshot: { fields: originalFields } });
          } finally { isApplying = false; }
          dirty = false;
          clearGuest();
          root.querySelector('textarea, input:not([type="hidden"]), select')?.focus();
        } });
      }
      if (authed && sessionId && sessionVersion === null) {
        applySession({ keepLocal: dirty }).catch((err) => logAsyncError('tool-autosave:resume-load', err));
      }
    } else if (authed) {
      updateStatus('');
      if (sessionId) applySession({ keepLocal: dirty }).catch((err) => logAsyncError('tool-autosave:apply', err));
      else if (!sharedInput) resumeLatestSession().catch((err) => logAsyncError('tool-autosave:resume-latest', err));
    } else if (sessionIdFromUrl) {
      updateStatus('Sign in to load this saved session.');
    }

    const tick = () => {
      if (dirty) saveSession({ source: 'autosave' }).catch((err) => logAsyncError('tool-autosave:tick-save', err));
      else if (sessionId && sessionVersion === null) applySession().catch((err) => logAsyncError('tool-autosave:retry-load', err));
    };
    let timer = 0;

    const flush = () => {
      if (!dirty) return;
      // Capture synchronously: a page can close before an in-flight request or
      // its follow-up finishes. The owning account retries this draft on return.
      rememberDraft();
      // A renewal started during unload can race the next document's restore
      // and submit the same version twice. Leave expired work in its retry cache.
      if (owner !== draftOwner()) return;
      saveSession({ keepalive: true, source: 'page_exit' }).catch((err) => logAsyncError('tool-autosave:flush-save', err));
    };

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'hidden') flush();
    };
    const handleOnline = () => { if (dirty) scheduleAutoSave(0); };

    if (autosaveEnabled || owner === 'guest') {
      timer = window.setInterval(tick, AUTO_SAVE_MS);
      window.addEventListener('beforeunload', flush);
      window.addEventListener('pagehide', flush);
      window.addEventListener('online', handleOnline);
      document.addEventListener('visibilitychange', handleVisibilityChange);
      if (dirty) scheduleAutoSave();
    }

    const cleanup = () => {
      if (disposed) return;
      rememberDraft();
      disposed = true;
      window.clearTimeout(guestTimer);
      dismissGuestNotice?.();
      if (statusClearTimer) window.clearTimeout(statusClearTimer);
      if (timer) window.clearInterval(timer);
      if (autosaveTimer) window.clearTimeout(autosaveTimer);
      window.removeEventListener('beforeunload', flush);
      window.removeEventListener('pagehide', flush);
      window.removeEventListener('online', handleOnline);
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      document.removeEventListener('tools:save-session', handleSaveSession);
      document.removeEventListener('tools:new-session', handleNewSession);
      document.removeEventListener('tools:account-data-deleted', handleAccountDataDeleted);
      document.removeEventListener('tools:session-meta-updated', handleSessionMetaUpdated);
      document.removeEventListener('tools:session-deleted', handleSessionDeleted);
      document.removeEventListener('tools:session-dirty', handleSessionDirty);
      root.removeEventListener('input', markDirty);
      root.removeEventListener('change', markDirty);
      root.removeEventListener('submit', markDirty);
      root.removeEventListener('reset', handleClear);
      root.removeEventListener('click', handleClear);
      document.removeEventListener('tools:session-cleared', clearGuest);
    };
    const retainExpiredDraft = () => autosaveEnabled && dirty && !disposed &&
      owner !== 'guest' && currentDraftOwner === owner && draftOwner() === 'guest' &&
      Boolean(persistPendingDraft(captureSnapshot()));
    cleanup.beforeLeave = async () => {
      rememberDraft();
      if (savePromise) {
        const saved = await savePromise;
        if (saved === false) return retainExpiredDraft();
      }
      // Editing may continue while a request is in flight. Flush every newer
      // generation before a route change or sign-out can discard this page.
      while (autosaveEnabled && owner !== 'guest' && dirty && !disposed) {
        if (await saveSession({ source: 'page_exit' }) === false) return retainExpiredDraft();
      }
      rememberDraft();
      return true;
    };
    cleanup.beforeSignOut = async () => {
      if (disposed || !canSignOut(owner)) return false;
      // Reuse the pending-save guard and existing opt-in autosave policy.
      if (await cleanup.beforeLeave() === false || disposed || !canSignOut(owner)) return false;
      if (!autosaveEnabled && dirty) {
        return typeof window.confirm === 'function' && window.confirm('Sign out and discard your unsaved changes?');
      }
      return true;
    };
    return cleanup;
  };

  let sharedServicesPromise = null;
  let activeRouteMount = null;
  let routeMountGeneration = 0;

  const initToolsAccountServices = () => {
    if (sharedServicesPromise) return sharedServicesPromise;
    sharedServicesPromise = (async () => {
      let redirectHandled = false;
      try {
        const result = await window.ToolsAuth.handleRedirect();
        redirectHandled = !!result?.redirected;
      } catch (err) {
        const statusEl = $('[data-tools-account="status"]');
        if (statusEl) {
          statusEl.textContent = err?.message || 'Sign-in failed.';
          statusEl.hidden = false;
        }
      }
      if (redirectHandled) return { redirectHandled: true };

      try {
        await window.ToolsAuth.ensureFreshAuth();
      } catch {}
      try {
        document.dispatchEvent(new CustomEvent('tools:auth-changed', {
          detail: { source: 'tools-account-bootstrap' }
        }));
      } catch {}

      const sessionModal = initSessionModal();
      const accountModal = initAccountModal({ onViewSession: sessionModal.open });
      return { redirectHandled: false, sessionModal, accountModal };
    })();
    return sharedServicesPromise;
  };

  const getRouteSnapshot = (detail = {}) => {
    const current = window.SiteRoutes?.current?.() || {};
    const body = document.body;
    return {
      id: String(detail.id || current.id || body?.dataset?.siteRouteId || body?.dataset?.page || 'page').trim(),
      root: detail.root || current.root || document.querySelector('[data-site-route-content]') || document.getElementById('main'),
      url: detail.url || current.url || window.location?.href || '',
      signal: current.signal || null
    };
  };

  const routeHasToolsAccount = () => {
    const body = document.body;
    const page = String(body?.dataset?.page || '').trim();
    const category = String(body?.dataset?.siteRouteCategory || body?.dataset?.personalCategory || '').trim();
    if (page === 'home') {
      return Boolean(document.querySelector('[data-home-library-view="tools"] [data-tools-account="dock"]'));
    }
    return category === 'tools' || page === 'tools' || page === 'tools-dashboard' ||
      Object.prototype.hasOwnProperty.call(TOOL_CATALOG, page) ||
      Boolean(document.querySelector('[data-tools-account="dock"], [data-tools-dashboard]'));
  };

  const mountToolsAccountRoute = ({ route, services }) => {
    if (activeRouteMount && activeRouteMount.id === route.id && activeRouteMount.root === route.root) return;
    activeRouteMount?.cleanup();
    if (!routeHasToolsAccount() || services.redirectHandled) return;

    let disposed = false;
    const cleanups = [];
    const registerCleanup = (callback) => {
      if (typeof callback !== 'function') return callback;
      if (disposed) {
        try { callback(); } catch {}
        return callback;
      }
      cleanups.push(callback);
      return callback;
    };
    const routeMount = {
      id: route.id,
      root: route.root,
      cleanup: () => {
        if (disposed) return;
        disposed = true;
        while (cleanups.length) {
          try { cleanups.pop()(); } catch {}
        }
        services.accountModal.close({ restoreFocus: false, immediate: true });
        services.sessionModal.close({ restoreFocus: false, immediate: true });
        services.accountModal.setHandlers({ signIn: () => {}, signOut: () => {} });
        if (activeRouteMount === routeMount) activeRouteMount = null;
      }
    };
    activeRouteMount = routeMount;

    const mount = () => {
      const page = String(document.body?.dataset?.page || '').trim();
      const toolId = Object.prototype.hasOwnProperty.call(TOOL_CATALOG, page) ? page : '';
      const root = document.getElementById('main');
      const personalToolsShell = isPersonalAccordionToolsPage();
      const autosaveMode = String(document.body?.dataset?.toolsAutosave || '').trim().toLowerCase();
      const capabilities = getToolAccountCapabilities({ page, toolId, autosaveMode });
      if (personalToolsShell) {
        capabilities.showToolsLink = false;
        capabilities.suppressToolsContext = true;
      }
      const genericPersistenceEnabled = ['manual', 'autosave'].includes(capabilities.persistence);
      const accountBar = initAccountBar({
        toolId: page === 'tools-dashboard' ? '' : toolId,
        capabilities,
        onOpenAccount: services.accountModal.open,
        onSignOut: () => signOut()
      });
      registerCleanup(accountBar.destroy);
      accountBar.barEl?.setAttribute('data-tools-account-route-id', route.id);
      const signOut = createSignOutHandler({
        beforeSignOut: () => routeMount.beforeSignOut?.(),
        isActive: () => !disposed,
        setStatus: accountBar.setStatus
      });

      services.accountModal.setHandlers({
        signIn: () => {
          window.ToolsAuth.signIn(getSignInOptions(capabilities))
            .catch((err) => accountBar.setStatus(err?.message || 'Unable to start sign-in.'));
        },
        signOut
      });

      const applyToolsAccountVisibility = () => {
        if (disposed) return;
        applyToolsCatalogVisibility();
        applyToolsAuthenticatedContentVisibility();
        try {
          document.dispatchEvent(new CustomEvent('tools:visibility-updated', { detail: { source: 'tools-account-ui' } }));
        } catch {}
      };
      applyToolsAccountVisibility();
      document.addEventListener('tools:auth-changed', applyToolsAccountVisibility);
      registerCleanup(() => document.removeEventListener('tools:auth-changed', applyToolsAccountVisibility));

      if (page !== 'tools' && !personalToolsShell) ensureToolsHero({ pageId: page });

      if (page === 'tools-dashboard') return;

      const auth = window.ToolsAuth.getAuth();
      if (toolId && capabilities.trackOpen && window.ToolsAuth.authIsValid(auth)) {
        window.ToolsState.logActivity({ toolId, type: 'tool_open', summary: 'Opened tool' })
          .catch((err) => {
            if (!disposed) logAsyncError('activity:tool_open', err);
          });
      }

      if (toolId && root && genericPersistenceEnabled) {
        const persistence = initToolAutoSave({
          toolId,
          root,
          setStatus: accountBar.setStatus,
          setPersistenceState: accountBar.setPersistenceState,
          persistenceMode: capabilities.persistence
        });
        registerCleanup(persistence);
        routeMount.beforeLeave = persistence?.beforeLeave;
        routeMount.beforeSignOut = persistence?.beforeSignOut;
      }
    };

    try {
      if (window.SiteRoutes?.runInScope && route.id) {
        window.SiteRoutes.runInScope(route.id, mount);
      } else {
        mount();
      }
      window.SiteRoutes?.addCleanup?.(routeMount.cleanup, route.id);
    } catch (err) {
      routeMount.cleanup();
      throw err;
    }
  };

  const syncToolsAccountRoute = (detail = {}) => {
    const generation = ++routeMountGeneration;
    const route = getRouteSnapshot(detail);
    initToolsAccountServices().then((services) => {
      if (generation !== routeMountGeneration) return;
      mountToolsAccountRoute({ route, services });
    }).catch((err) => logAsyncError('init', err));
  };

  const handleRouteMounted = (event) => syncToolsAccountRoute(event?.detail || {});
  const handleRouteBeforeLeave = (event) => {
    if (event?.detail?.id !== activeRouteMount?.id) return;
    if (activeRouteMount?.beforeLeave) event.detail.waitUntil?.(activeRouteMount.beforeLeave());
  };
  const handleRouteUnmounted = (event) => {
    routeMountGeneration += 1;
    if (!activeRouteMount || String(event?.detail?.id || '') !== activeRouteMount.id) return;
    activeRouteMount.cleanup();
  };

  const startToolsAccountUi = () => {
    if (window.__toolsAccountUiController) {
      window.__toolsAccountUiController.sync();
      return;
    }
    window.__toolsAccountUiInit = true;
    window.__toolsAccountUiController = Object.freeze({
      version: 2,
      sync: syncToolsAccountRoute
    });
    document.addEventListener('site:route-mounted', handleRouteMounted);
    document.addEventListener('site:route-before-leave', handleRouteBeforeLeave);
    document.addEventListener('site:route-unmounted', handleRouteUnmounted);
    document.addEventListener('tools:auth-changed', (event) => {
      const nextOwner = draftOwner();
      if (nextOwner === currentDraftOwner) return;
      const previousOwner = currentDraftOwner;
      routeDrafts.clear();
      window.SiteSessionDrafts?.removePrefix('tools:');
      currentDraftOwner = nextOwner;
      activeRouteMount?.cleanup();
      const editor = document.getElementById('main');
      if (previousOwner !== 'guest' && editor?.dataset.toolsDraftOwner === previousOwner &&
        event.detail?.source !== 'tools-account-ui') {
        // Hosted logout navigates only its initiating tab. Peers must drop
        // private fields and the tool's in-memory output themselves.
        setSessionParam('');
        editor.replaceChildren();
        window.location.reload();
        return;
      }
      syncToolsAccountRoute();
    });
    syncToolsAccountRoute();
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', startToolsAccountUi, { once: true });
  } else {
    startToolsAccountUi();
  }
})();
