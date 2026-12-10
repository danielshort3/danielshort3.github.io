(() => {
  'use strict';

  const launchUrl = 'https://daniel-pc.tail9686c5.ts.net/opencode-launch';

  function init() {
    const root = document.querySelector('[data-opencode-launch]');
    if (!root) return;
    const button = root.querySelector('[data-opencode-open]');
    const status = root.querySelector('[data-opencode-status]');
    const logout = root.querySelector('[data-opencode-logout]');
    let request = null;
    let subject = '';

    function account() {
      const api = window.ToolsAuth;
      const auth = api?.getAuth();
      const signedIn = Boolean(api?.authIsValid(auth));
      return { signedIn, sub: signedIn && api.isAdmin(auth) ? api.getUser(auth)?.sub || '' : '' };
    }

    function refresh() {
      const { signedIn, sub } = account();
      if (sub !== subject) {
        request?.abort();
        request = null;
        subject = sub;
      }
      button.hidden = logout.hidden = !subject;
      button.disabled = !subject || Boolean(request);
      status.textContent = subject
        ? 'Open a one-hour session with the Strata model on Daniel_PC.'
        : signedIn ? 'This account does not have administrator access.'
          : 'Sign in with a website administrator account to open OpenCode.';
    }

    button.addEventListener('click', async () => {
      if (request || !subject || subject !== account().sub) return;
      const attempt = new AbortController();
      request = attempt;
      button.disabled = true;
      status.textContent = 'Opening OpenCode…';
      const timeout = setTimeout(() => attempt.abort(), 15000);
      try {
        const response = await window.ToolsAuth.fetchWithAuth('/api/tools/opencode/launch', {
          method: 'POST', redirect: 'error', cache: 'no-store', signal: attempt.signal
        });
        if (request !== attempt || subject !== account().sub) return;
        if (!response.ok) {
          status.textContent = response.status === 401 ? 'Sign in again to open OpenCode.'
            : response.status === 403 ? 'Administrator access is required.'
              : 'OpenCode is unavailable. Try again shortly.';
          return;
        }
        const result = await response.json();
        if (request !== attempt || subject !== account().sub) return;
        if (result.launchUrl !== launchUrl || !result.ok || typeof result.ticket !== 'string' ||
            !/^[\w-]+\.[\w-]{43}$/.test(result.ticket)) throw new Error('Invalid launch response.');
        const form = document.createElement('form');
        form.method = 'POST';
        form.action = launchUrl;
        form.target = '_top';
        form.hidden = true;
        form.autocomplete = 'off';
        const field = document.createElement('input');
        field.type = 'hidden';
        field.name = 'ticket';
        field.value = result.ticket;
        form.append(field);
        root.append(form);
        try { form.submit(); } finally { form.remove(); }
      } catch {
        if (request === attempt) status.textContent = 'Could not open OpenCode. Please try again.';
      } finally {
        clearTimeout(timeout);
        if (request === attempt) {
          request = null;
          button.disabled = !account().sub;
        }
      }
    });
    document.addEventListener('tools:auth-changed', refresh);
    window.addEventListener('pageshow', refresh);
    window.addEventListener('pagehide', () => {
      request?.abort();
      request = null;
      subject = '';
    });
    refresh();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
  else init();
})();
