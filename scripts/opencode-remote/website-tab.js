(function () {
  'use strict';

  const page = document.currentScript.dataset.websitePage;
  // Switching apps, locking a phone or selecting another tab is not a close.
  // Keep this request independent of the chat's aborted fetches and event stream.
  window.addEventListener('pagehide', () => {
    fetch('/website-tab/close', {
      method: 'POST',
      credentials: 'same-origin',
      redirect: 'error',
      keepalive: true,
      headers: { 'X-OpenCode-Page': page }
    }).catch(() => { /* Strata's idle timer also covers offline and killed tabs. */ });
  }, { once: true });
})();
