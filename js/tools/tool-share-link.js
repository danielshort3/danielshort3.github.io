/* ===================================================================
   File: js/tools/tool-share-link.js
   Purpose: Shareable tool state — encode form inputs into ?s= and
            restore them after tool scripts create their controls.
   =================================================================== */
(() => {
  'use strict';

  // Keep the encoded link small enough for the request line, including Unicode.
  const MAX_LINK_LENGTH = 8192;

  function shareControls(scope) {
    // Apply the same exclusions to incoming links. Device IDs are local to this
    // browser and restoring the microphone switch could prompt for permission.
    return Array.from(scope.querySelectorAll('input, select, textarea')).filter((el) => {
      if (el.readOnly || ['file', 'password', 'hidden', 'submit', 'button', 'reset', 'image'].includes(el.type)) return false;
      if (el.closest?.('[data-tools-account], [data-tool-share-exclude]')) return false;
      return Boolean(el.id || el.name);
    });
  }

  function base64UrlEncode(str) {
    const bytes = new Uint8Array(new TextEncoder().encode(str));
    let bin = '';
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }

  function base64UrlDecode(s) {
    s = String(s || '').replace(/-/g, '+').replace(/_/g, '/');
    while (s.length % 4) s += '=';
    const bin = atob(s);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new TextDecoder().decode(bytes);
  }

  function collectState(scope) {
    const state = { v: 1, t: Date.now() };
    shareControls(scope).forEach((el) => {
      const id = el.id || el.name;
      if (!id) return;
      const type = String(el.type || '').toLowerCase();
      if (type === 'radio') {
        const group = el.name || id;
        if (el.checked) state[group] = el.value;
      } else if (type === 'checkbox') {
        const key = el.name || el.id;
        const group = Array.isArray(state[key]) ? state[key] : [];
        if (el.checked) group.push(el.value || el.id);
        state[key] = group;
      } else {
        state[id] = el.value;
      }
    });
    return state;
  }

  function buildShareUrl(scope) {
    const json = JSON.stringify(collectState(scope));
    if (json.length > MAX_LINK_LENGTH) return '';
    const url = new URL(window.location.href);
    url.search = '';
    url.hash = '';
    url.searchParams.set('s', base64UrlEncode(json));
    return url.href.length <= MAX_LINK_LENGTH ? url.href : '';
  }

  function restore(scope, params) {
    const token = params.get('s');
    if (!token) return false;
    let state;
    try { state = JSON.parse(base64UrlDecode(token)); }
    catch (e) { return false; }
    if (!state || typeof state !== 'object' || state.v !== 1) return false;

    const getStateKey = (el) => {
      const grouped = el.type === 'checkbox' || el.type === 'radio';
      return grouped && el.name && el.name in state ? el.name : el.id || el.name;
    };
    const restored = [];
    shareControls(scope).forEach((el) => {
      const key = getStateKey(el);
      if (!key || !Object.hasOwn(state, key)) return;
      const val = state[key];
      if (val == null) return;
      const type = String(el.type || '').toLowerCase();
      if (type === 'radio') {
        el.checked = (el.value === val) || (el.name === val);
      } else if (type === 'checkbox') {
        const list = Array.isArray(val) ? val : String(val).split(',').map((s) => s.trim()).filter(Boolean);
        const byValue = el.value && list.indexOf(el.value) !== -1;
        const byId = el.id && list.indexOf(el.id) !== -1;
        el.checked = byValue || byId;
      } else if (el.tagName === 'SELECT') {
        el.value = String(val);
        if (el.value !== String(val)) {
          Array.from(el.options).forEach((opt) => {
            if (opt.value === String(val) || opt.text === String(val)) el.value = opt.value;
          });
        }
      } else {
        el.value = String(val);
      }
      restored.push(el);
    });

    if (!restored.length) return false;
    scope.dataset.toolsSharedInput = 'true';
    restored.forEach((el) => {
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    });

    const url = new URL(window.location.href);
    url.searchParams.delete('s');
    try { history.replaceState(history.state, '', url.href); } catch {}
    return true;
  }

  function bindCopyButton(scope, btn) {
    btn.dataset.toolsShare = 'copy';
    btn.dataset.toolsShareBound = 'true';
    const idleLabel = btn.textContent;
    const notice = document.createElement('span');
    notice.className = 'visually-hidden';
    notice.setAttribute('role', 'status');
    btn.after(notice);
    let timer;
    const feedback = (message) => {
      clearTimeout(timer);
      btn.textContent = message;
      notice.textContent = message;
      timer = setTimeout(() => {
        btn.textContent = idleLabel;
        notice.textContent = '';
      }, 3000);
    };
    const copy = async () => {
      const url = buildShareUrl(scope);
      if (!url) return feedback('Shorten the text to share');
      try {
        await navigator.clipboard.writeText(url);
      } catch {
        if (!btn.isConnected) return;
        if (!fallbackCopy(url)) return feedback('Copy failed. Allow clipboard access.');
      }
      feedback('Link copied');
    };
    btn.addEventListener('click', copy);
    window.SiteRoutes?.addCleanup?.(() => {
      clearTimeout(timer);
      btn.removeEventListener('click', copy);
      delete btn.dataset.toolsShareBound;
      btn.textContent = idleLabel;
      notice.remove();
    });
  }

  function fallbackCopy(url) {
    const focused = document.activeElement;
    const ta = document.createElement('textarea');
    ta.value = url;
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(ta);
    focused?.focus?.({ preventScroll: true });
    return ok;
  }

  function main() {
    // Only run on tool pages (have a tools-account-dock).
    if (!document.querySelector('[data-tools-account="dock"]')) return;
    // The frame's welcome <main> precedes the active tool. Only tools with an
    // authored sharing action opt in, never account or admin forms.
    const scope = document.querySelector('#main');
    const button = scope?.querySelector('[data-tool-share-link], [data-tools-share="copy"]');
    if (!button || button.dataset.toolsShareBound === 'true') return;
    restore(scope, new URLSearchParams(window.location.search));
    bindCopyButton(scope, button);
  }

  if (document.currentScript?.dataset?.siteRouteOwnedScript) {
    // Soft routes load scripts in sequence; format inputs may not exist yet.
    document.addEventListener('site:route-mounted', main, { once: true });
  } else if (document.readyState !== 'complete') {
    // The route runtime replays document readiness early. The native event
    // bubbles to window only after all deferred tool scripts have finished.
    window.addEventListener('DOMContentLoaded', main, { once: true });
  } else {
    main();
  }
})();
