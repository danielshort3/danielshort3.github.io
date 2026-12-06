(() => {
  'use strict';
  const frame = document.getElementById('archive-reader');
  const error = document.getElementById('reader-error');
  const canonical = '/tools/conversation-archive';
  let ready = false;
  let initialBookmark = '';

  function showError() {
    ready = false;
    frame.hidden = true;
    error.hidden = false;
  }

  function readBookmark() {
    const incoming = new URLSearchParams(location.hash.slice(1));
    const bookmark = new URLSearchParams();
    if (incoming.get('conversation')) {
      bookmark.set('conversation', incoming.get('conversation'));
      if (incoming.get('message')) bookmark.set('message', incoming.get('message'));
    }
    return bookmark.toString();
  }

  function forwardBookmark(bookmark) {
    if (ready && bookmark) frame.contentWindow.postMessage({ type: 'archive-open-bookmark', bookmark }, location.origin);
  }

  function bringWorkspaceIntoView() {
    const viewport = window.SiteFrame?.viewport();
    if (!viewport || frame.hidden) return;
    const compact = window.SiteFrame.root().dataset.frameCompact === 'true';
    const top = compact ? (document.querySelector('[data-site-shell-header]')?.getBoundingClientRect().bottom || 0)
      : viewport.getBoundingClientRect().top;
    const distance = frame.getBoundingClientRect().top - Math.max(0, top);
    if (distance <= 1) return;
    (compact ? window : viewport).scrollBy({
      top: distance,
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'
    });
  }

  function openReader() {
    ready = false;
    initialBookmark = readBookmark();
    error.hidden = true;
    frame.hidden = false;
    frame.src = frame.dataset.src + (initialBookmark ? '#' + initialBookmark : '');
  }

  async function checkAccess() {
    const response = await fetch(canonical, { method: 'HEAD', credentials: 'same-origin', cache: 'no-store', redirect: 'error' });
    if (response.status === 401 || response.status === 403) {
      frame.hidden = true;
      location.replace(canonical);
      return false;
    }
    return response.ok;
  }

  frame.addEventListener('load', async () => {
    try {
      if (frame.contentDocument?.documentElement.dataset.hosted === 'true') {
        ready = true;
        frame.dispatchEvent(new Event('site:reading-frame-ready', { bubbles: true }));
        const current = readBookmark();
        if (current !== initialBookmark) forwardBookmark(current);
        return;
      }
    } catch {}
    try { await checkAccess(); } catch {}
    showError();
  });
  window.addEventListener('message', event => {
    if (event.origin !== location.origin || event.source !== frame.contentWindow) return;
    if (event.data === 'archive-session-ended') {
      frame.hidden = true;
      location.replace(canonical);
    } else if (event.data === 'archive-workspace-open') {
      bringWorkspaceIntoView();
    } else if (event.data?.type === 'archive-bookmark-opened' && event.data.bookmark && event.data.bookmark === readBookmark()) {
      history.replaceState(history.state, '', location.pathname + location.search);
    }
  });
  window.addEventListener('hashchange', () => forwardBookmark(readBookmark()));
  document.addEventListener('tools:auth-changed', async event => {
    const auth = window.ToolsAuth;
    if (event.detail?.source !== 'tools-account-ui' || !auth || auth.getAuth()) return;
    // The shared account control has already begun signing out. Hide the reader while it clears the session.
    frame.hidden = true;
    try {
      const result = await auth.signOut();
      if (!result?.redirected) location.replace(canonical);
    } catch { showError(); }
  });
  window.addEventListener('pagehide', () => { frame.style.visibility = 'hidden'; });
  window.addEventListener('pageshow', async event => {
    if (!event.persisted) return;
    try {
      if (await checkAccess()) frame.style.visibility = '';
      else showError();
    } catch { showError(); }
  });
  document.getElementById('reader-retry').addEventListener('click', () => {
    frame.style.visibility = '';
    openReader();
  });
  openReader();
})();
