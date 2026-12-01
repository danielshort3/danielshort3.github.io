/* Shared access and saved-link URLs for Links & QR codes. */
(() => {
  'use strict';

  const TOKEN_KEY = 'shortlinks_admin_token';
  let memoryToken = '';
  const readToken = (name) => {
    try { return String(window[name].getItem(TOKEN_KEY) || '').trim(); } catch { return ''; }
  };
  const getToken = () => readToken('sessionStorage') || readToken('localStorage') || memoryToken;
  const setToken = (token, remember = false) => {
    const value = String(token || '').trim();
    memoryToken = '';
    ['sessionStorage', 'localStorage'].forEach((name) => {
      try { window[name].removeItem(TOKEN_KEY); } catch {}
    });
    if (value) {
      try {
        window[remember ? 'localStorage' : 'sessionStorage'].setItem(TOKEN_KEY, value);
      } catch {
        memoryToken = value;
      }
    }
    window.dispatchEvent(new CustomEvent('shortlinks:access-changed'));
  };

  const request = async (path, options = {}) => {
    const target = new URL(path, window.location.origin);
    if (target.origin !== window.location.origin || !target.pathname.startsWith('/api/short-links')) {
      throw new Error('Link management requests must use this workspace.');
    }
    const headers = new Headers(options.headers || {});
    const token = getToken();
    if (token) headers.set('Authorization', `Bearer ${token}`);
    else {
      if (!window.ToolsAuth && document.readyState === 'loading') {
        await new Promise(resolve => document.addEventListener('DOMContentLoaded', resolve, { once: true }));
      }
      const auth = await window.ToolsAuth?.ensureFreshAuth?.();
      if (auth?.idToken && !auth.sessionOnly) headers.set('Authorization', `Bearer ${auth.idToken}`);
    }
    let body = options.body;
    if (body && typeof body === 'object') body = JSON.stringify(body);
    if (body) headers.set('Content-Type', 'application/json');
    const response = await fetch(target.pathname + target.search, {
      ...options, body, headers, credentials: 'same-origin', cache: 'no-store'
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data || data.ok === false) {
      const error = new Error(response.status === 401 || response.status === 403
        ? 'Sign in with an authorized account or connect workspace access to manage links.'
        : data?.error || `Link request failed (${response.status}).`);
      error.status = response.status;
      error.code = data?.code || '';
      error.data = data;
      throw error;
    }
    return data;
  };

  // This endpoint verifies both the tracker owner and Short Links access.
  async function applicationRequest(path = '', options = {}) {
    const endpoint = '/api/short-links/_applications' + path;
    if (path && !['/', '?'].includes(path[0])) throw new Error('Invalid application route.');
    const headers = new Headers({ 'Content-Type': 'application/json' });
    const token = getToken();
    if (token) headers.set('x-admin-token', token);
    if (!window.ToolsAuth?.fetchWithAuth) throw new Error('Sign in to the Job Application Tracker.');
    const response = await window.ToolsAuth.fetchWithAuth(endpoint, {
      method: options.method || 'GET', credentials: 'same-origin', cache: 'no-store', requireIdToken: true,
      headers, ...(options.body ? { body: JSON.stringify(options.body) } : {})
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data || data.ok === false) {
      const error = new Error(data?.error || 'Application link data could not be loaded.');
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function suiteReturn(path) {
    if (!path) return '';
    try {
      const url = new URL(path, location.origin);
      if (url.origin !== location.origin || !['/tools/resume-suite', '/tools/job-application-tracker'].includes(url.pathname)) return '';
      const target = new URL(url.pathname, location.origin);
      for (const key of ['job', 'panel', 'resume']) {
        if (url.searchParams.has(key)) target.searchParams.set(key, url.searchParams.get(key));
      }
      return target.pathname + target.search;
    } catch { return ''; }
  }

  const publicUrl = (slug, { qr = false, placement = '' } = {}) => {
    const ending = String(slug || '').trim().replace(/^\/+|\/+$/g, '').split('/').map(encodeURIComponent).join('/');
    const url = new URL(`https://dshort.me/${ending}`);
    if (qr) url.searchParams.set('__qr', '1');
    if (placement) url.searchParams.set('__p', placement);
    return url.href;
  };
  const qrEditorUrl = (slug, { placement = '', returnTo = '' } = {}) => {
    const url = new URL('/tools/qr-code-generator', window.location.origin);
    url.searchParams.set('link', String(slug || ''));
    if (placement) url.searchParams.set('placement', placement);
    const back = suiteReturn(returnTo);
    if (back) url.searchParams.set('returnTo', back);
    return url.pathname + url.search;
  };
  function usablePage(page) {
    return Boolean(page?.slug && !page.disabled && (!page.status || page.status === 'active') &&
      !(page.expiresAt && Number(page.expiresAt) * 1000 <= Date.now()));
  }
  function drawBasicQr(canvas, link, size = 256, placement = ''){
    if (!canvas || !window.qrcode || !link?.slug) return false;
    try {
      const code = window.qrcode(0, 'H');
      code.addData(publicUrl(link.slug, { qr: true, placement }));
      code.make();
      const count = code.getModuleCount();
      const cell = Math.max(1, Math.floor(size / (count + 8)));
      canvas.width = canvas.height = (count + 8) * cell;
      const context = canvas.getContext('2d');
      context.fillStyle = '#ffffff';
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = '#102c46';
      for (let row = 0; row < count; row += 1) {
        for (let col = 0; col < count; col += 1) {
          if (code.isDark(row, col)) context.fillRect((col + 4) * cell, (row + 4) * cell, cell, cell);
        }
      }
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', `QR code for ${link.label || link.slug}`);
      return true;
    } catch {
      return false;
    }
  }

  window.ShortLinksClient = Object.freeze({
    applicationRequest, suiteReturn, drawBasicQr, usablePage,
    getToken, setToken, clearToken: () => setToken(''), request, publicUrl, qrEditorUrl,
    list: () => request('/api/short-links'),
    get: (slug) => request(`/api/short-links/${encodeURIComponent(slug)}`),
    create: (payload) => request('/api/short-links', { method: 'POST', body: { ...payload, intent: 'create' } }),
    update: (slug, payload) => request(`/api/short-links/${encodeURIComponent(slug)}`, { method: 'PATCH', body: payload })
  });
})();
