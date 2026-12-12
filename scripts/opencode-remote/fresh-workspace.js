(function () {
  'use strict';

  const LAUNCH_KEY = 'opencode.website.launch.v1';
  // OpenCode v2.5.1: shell/tabs/tabs.tsx, shell/titlebar/sidebar-pins.tsx,
  // runtime/platform/pwa.ts and runtime/persistence/storage.ts. These keys
  // restore navigation/history; preferences and draft documents stay intact.
  const HISTORY_KEYS = [
    'opencode.window.browser.dat:tabs',
    'opencode.window.browser.dat:tabs.recent',
    'opencode.window.browser.dat:tabs.info',
    'opencode.window.browser.dat:tabs.closed',
    'opencode.global.dat:sidebar.recent',
    'opencode.pwa.last-route'
  ];
  const SESSION_ID = /^ses[A-Za-z0-9_-]{1,200}$/;
  const LAUNCH_ID = /^[A-Za-z0-9_-]{16,128}$/;
  const START_TIMEOUT_MS = 30000;

  // v2.5.1 runtime/server/registry.tsx stores project navigation alongside
  // unrelated server settings. The web app's own server uses the "local"
  // scope. Older clients can also leave entries under the gateway origin.
  function resetProjectHistory(storage, key, projectID) {
    const raw = storage.getItem(key) ?? (projectID ? storage.getItem('server.v3') ?? '{}' : null);
    if (!raw) return;
    let registry;
    try { registry = JSON.parse(raw); }
    catch { return; } // OpenCode ignores invalid records. Preserve them as-is.
    if (!registry || typeof registry !== 'object' || Array.isArray(registry)) return;
    for (const field of ['lastProjectID', 'usedProjectIDs', 'closedProjectIDs', 'projects']) {
      const scopes = registry[field];
      if (!scopes || typeof scopes !== 'object' || Array.isArray(scopes)) continue;
      delete scopes.local;
      delete scopes[window.location.origin];
    }
    // OpenCode groups unused records under "Other projects". Mark only the
    // launch project as current so it appears directly on Home and New session.
    if (projectID) {
      registry.lastProjectID = { ...registry.lastProjectID, local: projectID };
      registry.usedProjectIDs = { ...registry.usedProjectIDs, local: [projectID] };
    }
    const updated = JSON.stringify(registry);
    if (storage.getItem(key) === updated) return;
    storage.setItem(key, updated);
    if (storage.getItem(key) !== updated) throw new Error('Project history reset failed');
  }

  function status(message, failed) {
    let element = document.querySelector('[data-website-start-status]');
    if (!element) {
      element = document.createElement('p');
      element.setAttribute('data-website-start-status', '');
      document.body.appendChild(element);
    }
    element.textContent = message;
    element.setAttribute('role', failed ? 'alert' : 'status');
  }

  function resetHistory(launchID, projectID) {
    const storage = window.localStorage;
    if (storage.getItem(LAUNCH_KEY) === launchID) return;
    HISTORY_KEYS.forEach((key) => {
      storage.removeItem(key);
      if (storage.getItem(key) !== null) throw new Error('History reset failed');
    });
    resetProjectHistory(storage, 'opencode.global.dat:server', projectID);
    resetProjectHistory(storage, 'server.v3');
    // This is a browser-history marker, never an authentication credential.
    // Commit it last so an interrupted reset is retried on the next launch.
    storage.setItem(LAUNCH_KEY, launchID);
    if (storage.getItem(LAUNCH_KEY) !== launchID) throw new Error('History marker failed');
  }

  function serverKey(origin) {
    const bytes = new TextEncoder().encode(origin);
    const binary = Array.from(bytes, (byte) => String.fromCharCode(byte)).join('');
    return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }

  async function start() {
    let timer;
    try {
      status('Opening your workspace…', false);
      const parameters = new URLSearchParams(window.location.search);
      const requested = parameters.getAll('sessionID');
      if (requested.length > 1 || (requested.length && !SESSION_ID.test(requested[0]))) {
        throw new Error('Invalid session');
      }
      const controller = new AbortController();
      timer = setTimeout(() => controller.abort(), START_TIMEOUT_MS);
      const response = await fetch('/website-session', {
        credentials: 'same-origin',
        cache: 'no-store',
        redirect: 'error',
        signal: controller.signal
      });
      if (!response.ok) throw new Error('Session unavailable');
      const session = await response.json();
      if (!session || typeof session.launchID !== 'string' || !LAUNCH_ID.test(session.launchID) ||
          typeof session.sessionID !== 'string' || !SESSION_ID.test(session.sessionID) ||
          typeof session.projectID !== 'string' || !session.projectID.trim()) {
        throw new Error('Invalid launch');
      }
      resetHistory(session.launchID, session.projectID);
      const sessionID = requested[0] || session.sessionID;
      window.location.replace('/server/' + serverKey(window.location.origin) + '/session/' + sessionID);
    } catch (_) {
      // Never render server-provided errors or fall back to the old home/history.
      status('Could not open a fresh workspace. Return to the website and start the session again.', true);
    } finally {
      clearTimeout(timer);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start, { once: true });
  else void start();
})();
