(() => {
  'use strict';

  const gateway = 'https://daniel-pc.tail9686c5.ts.net';
  const embedUrl = gateway + '/opencode-embed';

  function sessionEndedMessage(strata) {
    switch (strata) {
      case 'unloaded': return 'Session ended. Strata unloaded and its model memory was released.';
      case 'already-unloaded': return 'Session ended. Strata was already unloaded.';
      case 'kept-in-use': return 'Session ended. Strata remains available for another active session.';
      case 'kept-busy': return 'Session ended. Running or queued work prevented an unload request.';
      case 'unavailable': return 'Session ended. Memory release could not be confirmed; normal idle unloading still applies.';
      default: return 'Session ended.';
    }
  }

  function init() {
    const root = document.querySelector('[data-opencode-launch]');
    if (!root) return;
    const button = root.querySelector('[data-opencode-open]');
    const status = root.querySelector('[data-opencode-status]');
    const close = root.querySelector('[data-opencode-close]');
    const expand = root.querySelector('[data-opencode-expand]');
    const toolbar = root.querySelector('[data-opencode-toolbar]');
    const progress = root.querySelector('[data-opencode-progress]');
    const workspace = root.querySelector('[data-opencode-workspace]');
    let request = null;
    let subject = '';
    let frame = null;
    let mobileSession = false;
    let chatReady = false;
    let viewportObserver = null;
    let closing = false;
    let expanded = false;
    let autoExpanded = false;
    const expandedAncestors = [];
    let modelPollTimer;
    let modelRequest = null;
    let desktopLoaded = false;
    let closeTimeout;
    let expiry;

    function account() {
      const api = window.ToolsAuth;
      const auth = api?.getAuth();
      const signedIn = Boolean(api?.authIsValid(auth));
      return { signedIn, sub: signedIn && api.isAdmin(auth) ? api.getUser(auth)?.sub || '' : '' };
    }

    function render(message) {
      toolbar.style.display = chatReady && !closing ? 'none' : '';
      button.hidden = !subject || Boolean(frame) || Boolean(request);
      button.disabled = button.hidden;
      close.hidden = !subject || !frame || closing;
      expand.hidden = !subject || !frame || closing || mobileSession;
      status.textContent = !subject
        ? (account().signedIn ? 'This account does not have administrator access.'
          : 'Sign in with a website administrator account to chat with Strata.')
        : message;
    }

    function showEndFeedback(message) {
      root.dataset.opencodeFeedback = 'true';
      status.tabIndex = -1;
      render(message);
      requestAnimationFrame(() => {
        if (root.dataset.opencodeFeedback !== 'true') return;
        status.focus({ preventScroll: true });
        status.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      });
    }

    function sendPanelState() {
      if (frame && chatReady && !closing) {
        frame.contentWindow?.postMessage({ type: 'opencode:panel', expanded, mobile: mobileSession || autoExpanded }, gateway);
      }
    }

    function setExpanded(value, restoreFocus = true) {
      if (value === expanded || (value && (!frame || closing || mobileSession))) return;
      expanded = value;
      expand.setAttribute('aria-expanded', String(expanded));
      expand.textContent = expanded ? 'Restore' : 'Expand';
      expand.title = expanded ? 'Restore embedded chat' : 'Expand chat to fill this window';
      if (expanded) {
        root.dataset.opencodeExpanded = 'true';
        document.body.dataset.opencodeExpanded = 'true';
        // Keep the iframe in place: moving it would reload OpenCode and lose the draft.
        for (let element = root.parentElement; element && element !== document.body; element = element.parentElement) {
          element.dataset.opencodeExpandedAncestor = 'true';
          expandedAncestors.push(element);
        }
      } else {
        delete root.dataset.opencodeExpanded;
        delete document.body.dataset.opencodeExpanded;
        for (const element of expandedAncestors.splice(0)) delete element.dataset.opencodeExpandedAncestor;
        for (const property of ['height', 'width', 'top', 'left']) root.style[property] = '';
      }
      window.SiteFrame?.refresh();
      updateViewport();
      requestAnimationFrame(updateViewport);
      sendPanelState();
      if (restoreFocus && !chatReady) expand.focus({ preventScroll: true });
    }

    function stopModelPolling() {
      clearTimeout(modelPollTimer);
      modelRequest?.abort();
      modelRequest = null;
      progress.hidden = true;
    }

    async function pollModelStatus() {
      if (!frame || closing || mobileSession || chatReady || !desktopLoaded || document.hidden || modelRequest) return;
      clearTimeout(modelPollTimer);
      const attempt = new AbortController();
      modelRequest = attempt;
      let delay = 3000;
      const timeout = setTimeout(() => attempt.abort(), 5000);
      try {
        const response = await fetch(gateway + '/website-model-status', {
          credentials: 'include', cache: 'no-store', redirect: 'error', signal: attempt.signal
        });
        if (modelRequest !== attempt || !frame || closing) return;
        if (response.status === 401 || response.status === 403) {
          desktopLoaded = false;
          stopModelPolling();
          render('Session expired · End session to reconnect');
          return;
        }
        if (!response.ok) throw new Error('Model status unavailable.');
        const result = await response.json();
        if (modelRequest !== attempt || !frame || closing || mobileSession) return;
        const loading = result.state === 'loading';
        const step = Number.isInteger(result.step) ? Math.min(4, Math.max(0, result.step)) : 0;
        const label = typeof result.label === 'string' && result.label ? result.label : 'Strata status unavailable';
        progress.hidden = !loading;
        if (loading && step > 0) {
          progress.setAttribute('aria-valuenow', String(step - 1));
          progress.setAttribute('aria-valuetext', `${label}. Step ${step} of 4.`);
        } else {
          progress.removeAttribute('aria-valuenow');
          progress.removeAttribute('aria-valuetext');
        }
        progress.querySelectorAll('[data-opencode-progress-step]').forEach((segment, index) => {
          segment.dataset.state = index + 1 < step ? 'complete' : index + 1 === step ? 'active' : 'pending';
        });
        render(loading && step > 0 ? `${label} · Step ${step} of 4` : label);
        if (loading || result.state === 'unloaded') delay = 1000;
      } catch {
        if (modelRequest === attempt && frame && !closing) {
          progress.hidden = true;
          render('Strata status unavailable · OpenCode on Daniel_PC');
        }
      } finally {
        clearTimeout(timeout);
        if (modelRequest === attempt) {
          modelRequest = null;
          if (frame && !closing && !mobileSession) modelPollTimer = setTimeout(pollModelStatus, delay);
        }
      }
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
      chatReady = false;
      autoExpanded = false;
      setExpanded(false, false);
      stopModelPolling();
      clearTimeout(expiry);
      clearTimeout(closeTimeout);
      frame?.remove();
      frame = null;
      mobileSession = false;
      toolbar.style.display = '';
      desktopLoaded = false;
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
        if (chatReady) frame.contentWindow?.postMessage({ type: 'opencode:viewport', height }, gateway);
        return;
      }
      // A landscape window can leave only a few pixels below the site header.
      // Use the existing full-window layout without moving or reloading the frame.
      if (chatReady) {
        const short = window.matchMedia('(max-height: 640px)').matches;
        if ((short && !expanded) || (!short && autoExpanded)) {
          autoExpanded = short;
          setExpanded(short, false);
          return;
        }
      }
      if (expanded) {
        root.style.height = `${screenHeight}px`;
        root.style.width = `${viewport?.width || window.innerWidth}px`;
        root.style.top = `${viewport?.offsetTop || 0}px`;
        root.style.left = `${viewport?.offsetLeft || 0}px`;
        frame.style.height = `${Math.max(1, Math.floor(screenHeight - toolbar.getBoundingClientRect().height))}px`;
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
      autoExpanded = false;
      closing = true;
      setExpanded(false, false);
      stopModelPolling();
      frame.style.display = 'none';
      delete document.body.dataset.opencodeMobile;
      window.SiteFrame?.refresh();
      clearTimeout(expiry);
      showEndFeedback('Ending the session and checking Strata…');
      // The PC may be offline. Always restore a way to open a fresh session.
      closeTimeout = setTimeout(() => {
        removeFrame();
        showEndFeedback('Chat closed. The PC could not confirm sign-out. Sessions expire after one hour.');
      }, 90000);
      postToFrame(embedUrl + '/logout');
    }

    async function openChat() {
      if (frame || request || !subject || subject !== account().sub) return;
      delete root.dataset.opencodeFeedback;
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
        const launchedFrame = frame;
        frame.addEventListener('load', () => {
          if (frame !== launchedFrame || mobileSession || chatReady || closing) return;
          desktopLoaded = true;
          pollModelStatus();
        });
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
    expand.addEventListener('click', () => setExpanded(!expanded));
    // Clicks on the surrounding website never reach the cross-origin chat.
    document.addEventListener('click', () => {
      if (frame && chatReady && !closing) {
        frame.contentWindow?.postMessage({ type: 'opencode:dismiss' }, gateway);
      }
    }, true);
    document.addEventListener('keydown', event => {
      if (event.key !== 'Escape' || !expanded || autoExpanded) return;
      event.preventDefault();
      setExpanded(false);
    });
    window.addEventListener('message', event => {
      if (event.origin !== gateway || !frame || event.source !== frame.contentWindow) return;
      if (event.data?.type === 'opencode:closed' && closing) {
        removeFrame();
        showEndFeedback(sessionEndedMessage(event.data.strata));
      } else if (closing) {
        // Requests from the old chat document can fail as logout revokes its
        // cookie. Keep its late events from removing the acknowledgement frame.
        return;
      } else if (mobileSession && event.data?.type === 'opencode:back') {
        window.location.assign('/tools');
      } else if (event.data?.type === 'opencode:end') {
        endChat();
      } else if (event.data?.type === 'opencode:ready') {
        // The unified chat supplies its own controls and loading status. Keep
        // the site's toolbar as a fallback until this frame takes ownership.
        chatReady = true;
        stopModelPolling();
        render('Connected to OpenCode on Daniel_PC.');
        sendPanelState();
        updateViewport();
      } else if (event.data?.type === 'opencode:expand' && chatReady && !mobileSession && !autoExpanded) {
        setExpanded(!expanded);
      } else if (event.data?.type === 'opencode:error') {
        removeFrame();
        render('OpenCode could not connect. Please try again.');
      }
    });
    window.addEventListener('resize', updateViewport);
    window.visualViewport?.addEventListener('resize', updateViewport);
    window.visualViewport?.addEventListener('scroll', updateViewport);
    document.addEventListener('tools:auth-changed', refresh);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stopModelPolling();
      else pollModelStatus();
    });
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
