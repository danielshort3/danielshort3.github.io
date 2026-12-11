(() => {
  'use strict';

  const gateway = 'https://daniel-pc.tail9686c5.ts.net';
  const embedUrl = gateway + '/opencode-embed';

  function init() {
    const root = document.querySelector('[data-opencode-launch]');
    if (!root) return;
    const button = root.querySelector('[data-opencode-open]');
    const status = root.querySelector('[data-opencode-status]');
    const close = root.querySelector('[data-opencode-close]');
    const workspace = root.querySelector('[data-opencode-workspace]');
    let request = null;
    let subject = '';
    let frame = null;
    let mobileSession = false;
    let mobileReady = false;
    let viewportObserver = null;
    let closing = false;
    let closeTimeout;
    let expiry;

    function account() {
      const api = window.ToolsAuth;
      const auth = api?.getAuth();
      const signedIn = Boolean(api?.authIsValid(auth));
      return { signedIn, sub: signedIn && api.isAdmin(auth) ? api.getUser(auth)?.sub || '' : '' };
    }

    function render(message) {
      button.hidden = !subject || Boolean(frame) || Boolean(request);
      button.disabled = button.hidden;
      close.hidden = !subject || !frame || closing;
      status.textContent = !subject
        ? (account().signedIn ? 'This account does not have administrator access.'
          : 'Sign in with a website administrator account to chat with Strata.')
        : message;
    }

    function postToFrame(url, ticket) {
      const form = document.createElement('form');
      form.method = 'POST';
      form.action = url;
      form.target = frame.name;
      form.hidden = true;
      form.autocomplete = 'off';
      if (ticket) {
        const field = document.createElement('input');
        field.type = 'hidden';
        field.name = 'ticket';
        field.value = ticket;
        form.append(field);
        if (mobileSession) {
          const view = document.createElement('input');
          view.type = 'hidden';
          view.name = 'view';
          view.value = 'mobile';
          form.append(view);
        }
      }
      root.append(form);
      try { form.submit(); } finally { form.remove(); }
    }

    function removeFrame() {
      clearTimeout(expiry);
      clearTimeout(closeTimeout);
      frame?.remove();
      frame = null;
      mobileSession = false;
      mobileReady = false;
      viewportObserver?.disconnect();
      viewportObserver = null;
      delete document.body.dataset.opencodeMobile;
      closing = false;
      window.SiteFrame?.refresh();
    }

    function updateViewport() {
      if (!frame || closing) return;
      const viewport = window.visualViewport;
      const screenHeight = viewport?.height || window.innerHeight;
      if (mobileSession) {
        const height = Math.max(1, Math.round(screenHeight));
        frame.style.height = `${height}px`;
        frame.style.width = `${viewport?.width || window.innerWidth}px`;
        frame.style.top = `${viewport?.offsetTop || 0}px`;
        frame.style.left = `${viewport?.offsetLeft || 0}px`;
        if (mobileReady) frame.contentWindow?.postMessage({ type: 'opencode:viewport', height }, gateway);
        return;
      }
      const container = frame.closest('.site-frame__viewport');
      const shell = container?.closest('.site-frame');
      const fixed = shell?.dataset.frameCompact === 'false';
      const content = fixed ? container.querySelector('[data-site-route-body]') : shell || root;
      const bounds = frame.getBoundingClientRect();
      const trailingSpace = Math.max(0, content.getBoundingClientRect().bottom - bounds.bottom);
      let bottom = screenHeight + (viewport?.offsetTop || 0);
      if (fixed) {
        bottom = Math.min(bottom, container.getBoundingClientRect().bottom);
      } else {
        const footer = document.querySelector('[data-site-shell-footer]');
        if (footer) bottom -= footer.getBoundingClientRect().height;
      }
      const scrollTop = fixed ? container.scrollTop : window.scrollY;
      const height = Math.max(1, Math.floor(bottom - bounds.top - scrollTop - trailingSpace));
      frame.style.height = `${height}px`;
    }

    function endChat() {
      if (!frame || closing) return;
      closing = true;
      frame.style.display = 'none';
      delete document.body.dataset.opencodeMobile;
      window.SiteFrame?.refresh();
      clearTimeout(expiry);
      render('Ending the OpenCode session…');
      // The PC may be offline. Always restore a way to open a fresh session.
      closeTimeout = setTimeout(() => {
        removeFrame();
        render('Chat closed. The PC could not confirm sign-out. Sessions expire after one hour.');
      }, 10000);
      postToFrame(embedUrl + '/logout');
    }

    async function openChat() {
      if (frame || request || !subject || subject !== account().sub) return;
      const attempt = new AbortController();
      request = attempt;
      render('Connecting to OpenCode on Daniel_PC…');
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
        if (result.embedUrl !== embedUrl || !result.ok || typeof result.ticket !== 'string' ||
            !/^[\w-]+\.[\w-]{43}$/.test(result.ticket)) throw new Error('Invalid launch response.');
        frame = workspace.content.querySelector('iframe').cloneNode();
        mobileSession = window.matchMedia('(max-width: 767px), (pointer: coarse) and (max-width: 1024px)').matches;
        if (mobileSession) {
          frame.dataset.opencodeMobile = 'true';
          document.body.dataset.opencodeMobile = 'true';
          document.body.append(frame);
          updateViewport();
        } else {
          root.append(frame);
          viewportObserver = new ResizeObserver(() => requestAnimationFrame(updateViewport));
          for (const element of [root, root.closest('[data-site-route-body]'), root.closest('.site-frame__viewport')]) {
            if (element) viewportObserver.observe(element);
          }
          updateViewport();
        }
        postToFrame(embedUrl, result.ticket);
        render('OpenCode on Daniel_PC');
        expiry = setTimeout(() => {
          removeFrame();
          render('Your one-hour session has ended.');
        }, 60 * 60 * 1000);
      } catch {
        if (request === attempt) {
          removeFrame();
          status.textContent = 'Could not open OpenCode. Please try again.';
        }
      } finally {
        clearTimeout(timeout);
        if (request === attempt) {
          request = null;
          render(status.textContent);
        }
      }
    }

    function refresh() {
      const { sub } = account();
      if (sub === subject) {
        if (!sub) render('');
        return;
      }
      request?.abort();
      request = null;
      subject = sub;
      if (frame) endChat();
      else if (subject) openChat();
      else render('');
    }

    button.addEventListener('click', openChat);
    close.addEventListener('click', endChat);
    window.addEventListener('message', event => {
      if (event.origin !== gateway || !frame || event.source !== frame.contentWindow) return;
      if (event.data?.type === 'opencode:closed' && closing) {
        removeFrame();
        render('Session ended.');
      } else if (mobileSession && event.data?.type === 'opencode:back') {
        window.location.assign('/tools');
      } else if (mobileSession && event.data?.type === 'opencode:end') {
        endChat();
      } else if (mobileSession && event.data?.type === 'opencode:ready') {
        mobileReady = true;
        render('Connected to OpenCode on Daniel_PC.');
        updateViewport();
      } else if (mobileSession && event.data?.type === 'opencode:error') {
        removeFrame();
        render('OpenCode could not connect. Please try again.');
      }
    });
    window.addEventListener('resize', updateViewport);
    window.visualViewport?.addEventListener('resize', updateViewport);
    window.visualViewport?.addEventListener('scroll', updateViewport);
    document.addEventListener('tools:auth-changed', refresh);
    window.addEventListener('pageshow', refresh);
    window.addEventListener('pagehide', () => {
      request?.abort();
      request = null;
      subject = '';
      removeFrame();
    });
    refresh();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
  else init();
})();
