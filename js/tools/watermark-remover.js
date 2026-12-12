(() => {
  'use strict';

  const LAUNCH_API = '/api/tools/watermark-remover';
  const LAUNCH_PATH = '/home-tools/watermark/session';
  const FUNNEL_ORIGIN = 'https://daniel-pc.tail9686c5.ts.net:8443';
  const LOOPBACK_HOSTS = new Set(['127.0.0.1', '[::1]', 'localhost']);

  function launchDestination(value) {
    const url = new URL(value);
    const localDevelopment = LOOPBACK_HOSTS.has(window.location.hostname) &&
      LOOPBACK_HOSTS.has(url.hostname) && url.protocol === 'http:';
    if ((url.origin !== FUNNEL_ORIGIN && !localDevelopment) || url.pathname !== LAUNCH_PATH ||
        url.search || url.hash || url.username || url.password) {
      throw new Error('Invalid launch destination.');
    }
    return url;
  }

  function submitTicket(root, url, ticket, frame) {
    const form = document.createElement('form');
    form.method = 'POST';
    form.action = url.href;
    form.target = frame ? frame.name : '_self';
    form.autocomplete = 'off';
    form.hidden = true;
    for (const [name, value] of Object.entries(frame ? { ticket, embed: '1' } : { ticket })) {
      const field = document.createElement('input');
      field.type = 'hidden';
      field.name = name;
      field.value = value;
      form.append(field);
    }
    root.append(form);
    try {
      form.submit();
    } finally {
      form.remove();
    }
  }

  function init() {
    const root = document.querySelector('[data-watermark-launch]');
    if (!root) return;
    const panel = root.querySelector('[data-watermark-panel]');
    const open = root.querySelector('[data-watermark-open]');
    const standalone = root.querySelector('[data-watermark-standalone]');
    const status = root.querySelector('[data-watermark-status]');
    let owner = '';
    let session = null;
    let viewportUpdate = 0;

    // The frame grows to its full content height. Its sticky column needs the
    // scrollport of the surrounding tool, which can be a panel or the page.
    function reportViewport() {
      if (!session?.frame || session.frame.hidden || viewportUpdate) return;
      viewportUpdate = window.requestAnimationFrame(() => {
        viewportUpdate = 0;
        const frame = session?.frame;
        if (!frame || frame.hidden) return;
        let top = 0;
        let bottom = window.innerHeight;
        for (let node = frame.parentElement; node && node !== document.body; node = node.parentElement) {
          if (!/^(auto|scroll)$/.test(window.getComputedStyle(node).overflowY)) continue;
          const start = node.getBoundingClientRect().top + node.clientTop;
          top = Math.max(top, start);
          bottom = Math.min(bottom, start + node.clientHeight);
        }
        if (bottom <= top) return;
        frame.contentWindow.postMessage({
          type: 'watermark:viewport',
          top: Math.max(0, Math.round(top - frame.getBoundingClientRect().top)),
          height: Math.floor(bottom - top)
        }, session.origin);
      });
    }

    function access() {
      const api = window.ToolsAuth;
      const auth = api?.getAuth?.();
      const signedIn = Boolean(api?.authIsValid?.(auth));
      return { signedIn, owner: signedIn && api.isAdmin(auth) ? api.getUser(auth)?.sub || '' : '' };
    }

    function reset(revoke = false) {
      if (session) {
        clearTimeout(session.timer);
        session.controller.abort();
        const frame = session.frame;
        if (revoke && frame && !frame.hidden) {
          frame.hidden = true;
          frame.name = '';
          frame.contentWindow.postMessage({ type: 'watermark:disconnect' }, session.origin);
          setTimeout(() => frame.remove(), 1200);
        } else {
          frame?.remove();
        }
        session = null;
      }
    }

    function prompt(message, retry = false, separate = false) {
      panel.hidden = false;
      status.textContent = message;
      open.hidden = open.disabled = !retry;
      standalone.hidden = standalone.disabled = !separate;
    }

    async function launch(embedded) {
      if (!owner || owner !== access().owner || session) return;
      const attempt = { controller: new AbortController(), frame: null, origin: '', timer: 0 };
      session = attempt;
      prompt('Connecting to your Home GPU… Your browser may ask for local network access to reach Daniel_PC.');
      attempt.timer = setTimeout(() => {
        if (session !== attempt) return;
        reset();
        prompt('Couldn’t reach Daniel_PC. Check that it’s online and that your browser allows this site to access your local network, then reconnect.', true, embedded);
      }, 20000);

      try {
        const response = await window.ToolsAuth.fetchWithAuth(LAUNCH_API, {
          method: 'POST', cache: 'no-store', redirect: 'error',
          signal: attempt.controller.signal, headers: { Accept: 'application/json' }
        });
        if (session !== attempt || owner !== access().owner) return;
        if (!response.ok) {
          reset();
          const message = response.status === 401 ? 'Sign in again to open Watermark Remover.'
            : response.status === 403 ? 'This account does not have administrator access.'
            : 'Watermark Remover is unavailable. Check that Daniel_PC is online.';
          prompt(message, response.status !== 403);
          return;
        }
        const data = await response.json();
        if (session !== attempt || owner !== access().owner) return;
        if (!data.ok || typeof data.ticket !== 'string' || !/^[\w-]+\.[\w-]+$/.test(data.ticket)) {
          throw new Error('Invalid launch response.');
        }
        const destination = launchDestination(data.launchUrl);
        attempt.origin = destination.origin;
        if (embedded) {
          const frame = document.createElement('iframe');
          frame.name = 'watermark-workspace';
          frame.title = 'Watermark Remover workspace';
          frame.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-forms allow-downloads');
          frame.hidden = true;
          frame.style.width = '100%';
          frame.style.border = '0';
          frame.style.verticalAlign = 'top';
          frame.height = '560';
          attempt.frame = frame;
          root.append(frame);
        }
        submitTicket(root, destination, data.ticket, attempt.frame);
      } catch {
        if (session !== attempt) return;
        reset();
        prompt('Could not open Watermark Remover. Try again.', true, embedded);
      }
    }

    function updateAccess() {
      const current = access();
      if (owner !== current.owner) {
        reset(true);
        owner = current.owner;
        if (owner) void launch(true);
      }
      if (!owner) {
        prompt(current.signedIn ? 'This account does not have administrator access.'
          : 'Sign in with an administrator account to open Watermark Remover.');
      }
    }

    window.addEventListener('message', (event) => {
      const frame = session?.frame;
      if (!frame || event.source !== frame.contentWindow || event.origin !== session.origin ||
          owner !== access().owner) return;
      const data = event.data;
      switch (data?.type) {
        case 'watermark:ready':
          clearTimeout(session.timer);
          frame.hidden = false;
          panel.hidden = true;
          reportViewport();
          break;
        case 'watermark:resize':
          if (Number.isFinite(data.height) && data.height > 0) {
            frame.height = String(Math.min(32000, Math.ceil(data.height)));
            reportViewport();
          }
          break;
        case 'watermark:closed':
          reset();
          prompt('Home GPU session closed.', true);
          open.focus();
          break;
        case 'watermark:error':
          reset();
          prompt(typeof data.message === 'string' && data.message.length <= 300 ? data.message
            : 'The workspace couldn’t open here. Retry or open it separately.', true, true);
          break;
      }
    });
    open.addEventListener('click', () => launch(true));
    standalone.addEventListener('click', () => launch(false));
    document.addEventListener('tools:auth-changed', updateAccess);
    window.addEventListener('scroll', reportViewport, { capture: true, passive: true });
    window.addEventListener('resize', reportViewport);
    window.addEventListener('pagehide', () => {
      reset();
      owner = '';
    });
    window.addEventListener('pageshow', updateAccess);
    updateAccess();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
  else init();
})();
