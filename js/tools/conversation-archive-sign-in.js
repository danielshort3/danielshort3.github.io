(() => {
  'use strict';

  const archivePath = '/tools/conversation-archive';
  const auth = window.ToolsAuth;
  const button = document.getElementById('sign-in');
  if (!button) return;
  const message = document.getElementById('message');
  const access = button.closest('[data-archive-access]')?.dataset.archiveAccess;
  const returnTo = archivePath + (window.location.hash || '');
  button.addEventListener('click', async () => {
    button.disabled = true;
    message.textContent = '';
    try {
      if (access === '503') { window.location.reload(); return; }
      await auth.signIn({ returnTo });
    } catch {
      message.textContent = 'Sign-in could not open. Please try again.';
      button.disabled = false;
    }
  });

  // Restore a valid account from older clients whose Cognito token predates the
  // website session cookie. Only navigate after the server recognizes the cookie.
  async function restoreSession() {
    if (access !== '401') return;
    const existing = auth?.getAuth();
    if (!existing?.idToken || !auth.authIsValid(existing)) return;
    const exchange = await fetch('/api/tools/auth/exchange', {
      method: 'POST', credentials: 'same-origin', cache: 'no-store',
      headers: { Authorization: 'Bearer ' + existing.idToken }
    });
    if (!exchange.ok) return;
    const result = await fetch(archivePath, { method: 'HEAD', credentials: 'same-origin', cache: 'no-store' });
    if (result.ok || result.status === 403) window.location.replace(returnTo);
  }
  restoreSession().catch(() => {});
})();
