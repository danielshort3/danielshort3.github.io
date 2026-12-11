(function () {
  'use strict';

  const LAUNCH_KEY = 'opencode.website.launch.v1';
  const LAUNCH_ID = /^[A-Za-z0-9_-]{16,128}$/;
  const SESSION_ID = /^ses[A-Za-z0-9_-]{1,200}$/;
  const CHECK_TIMEOUT_MS = 15000;
  const root = document.documentElement;
  const previousVisibility = root.style.getPropertyValue('visibility');
  const previousPriority = root.style.getPropertyPriority('visibility');
  let launchID;
  let storageFailed = false;
  let checking = false;
  let checkAgain = false;
  let stopped = false;

  try { launchID = window.localStorage.getItem(LAUNCH_KEY); }
  catch (_) { storageFailed = true; }

  function hide() {
    if (stopped) return;
    root.style.setProperty('visibility', 'hidden', 'important');
  }

  function reveal() {
    if (previousVisibility) root.style.setProperty('visibility', previousVisibility, previousPriority);
    else root.style.removeProperty('visibility');
  }

  function stop(message, redirect) {
    stopped = true;
    const status = document.createElement('p');
    status.setAttribute('role', redirect ? 'status' : 'alert');
    status.textContent = message;
    // Remove the old application's DOM before revealing anything or navigating.
    document.body.replaceChildren(status);
    reveal();
    if (redirect) window.location.replace('/website-start');
  }

  async function check() {
    if (stopped) return;
    hide();
    if (checking) { checkAgain = true; return; }
    checking = true;
    let timer;
    try {
      if (storageFailed) throw new Error('History storage unavailable');
      const controller = new AbortController();
      timer = setTimeout(() => controller.abort(), CHECK_TIMEOUT_MS);
      const response = await fetch('/website-session', {
        credentials: 'same-origin', cache: 'no-store', redirect: 'error', signal: controller.signal
      });
      if (!response.ok) throw new Error('Website session unavailable');
      const session = await response.json();
      if (!session || typeof session.launchID !== 'string' || !LAUNCH_ID.test(session.launchID) ||
          typeof session.sessionID !== 'string' || !SESSION_ID.test(session.sessionID)) {
        throw new Error('Invalid website session');
      }
      // A missing marker also needs the launch page's targeted history reset.
      // Do not replace the captured ID: a restored old document must remain old.
      if (session.launchID !== launchID) {
        stop('Opening your fresh workspace…', true);
        return;
      }
      if (!checkAgain && document.visibilityState !== 'hidden') reveal();
    } catch (_) {
      stop('This website session is unavailable. Return to the website and start the session again.', false);
    } finally {
      clearTimeout(timer);
      checking = false;
      if (checkAgain && !stopped) { checkAgain = false; void check(); }
    }
  }

  // Hide before a BFCache snapshot, and before rechecking any restored view.
  window.addEventListener('pagehide', hide);
  window.addEventListener('pageshow', (event) => { if (event.persisted) void check(); });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') hide();
    else void check();
  });
  window.addEventListener('storage', (event) => {
    if (event.key === LAUNCH_KEY && event.newValue !== launchID) void check();
  });
  hide();
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', check, { once: true });
  else void check();
})();
