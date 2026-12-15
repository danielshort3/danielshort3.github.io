(() => {
  'use strict';
  if (window.SiteContact) return;

  const CONTACT_CONTEXT_KEY = 'contactOrigin';
  const MAX_CONTEXT_AGE_MS = 15 * 60 * 1000;
  const SUBMISSION_DEADLINE_MS = 25000;
  const MESSAGE_LIMIT = 4000;
  const DELIVERY_UNKNOWN = 'We couldn’t confirm delivery. Your message may have been sent. Your draft is still here.';
  const ROUTE_CONTENT_SELECTOR = '[data-site-route-body], [data-site-route-content], [data-personal-detail-content]';
  let activeContact = null;

  const query = (root, selector) => root?.querySelector?.(selector) || null;
  const clearStoredContext = () => {
    try { sessionStorage.removeItem(CONTACT_CONTEXT_KEY); } catch (_) {}
  };
  const readStoredContext = () => {
    try {
      const raw = sessionStorage.getItem(CONTACT_CONTEXT_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') return null;
      const url = typeof parsed.url === 'string' ? parsed.url.trim() : '';
      const title = typeof parsed.title === 'string' ? parsed.title.trim() : '';
      const audience = typeof parsed.audience === 'string' ? parsed.audience.trim() : '';
      const ts = Number(parsed.ts || 0);
      if (!url && !title) {
        clearStoredContext();
        return null;
      }
      if (ts && Number.isFinite(ts) && Date.now() - ts > MAX_CONTEXT_AGE_MS) {
        clearStoredContext();
        return null;
      }
      return { url, title, audience };
    } catch (_) {
      clearStoredContext();
      return null;
    }
  };
  const getPageContext = () => {
    const stored = readStoredContext();
    if (stored) {
      clearStoredContext();
      return stored;
    }
    const url = window.location?.href?.trim?.() || '';
    const title = (document.title || '').trim();
    const audience = typeof window.getSiteAudience === 'function'
      ? window.getSiteAudience()
      : String(document.body?.dataset?.audience || 'personal').trim();
    return { url, title, audience };
  };
  const appendPageContext = (message = '', context = getPageContext()) => {
    if (!context || (!context.url && !context.title)) return message;
    const audienceLabel = context.audience && context.audience !== 'personal'
      ? `\nAudience: ${context.audience}`
      : '';
    const label = `${context.title ? `Page: ${context.title} - ${context.url}` : `Page: ${context.url}`}${audienceLabel}`;
    if (message.includes(label)) return message;
    // Preserve the visitor's full message when optional context would exceed the API limit.
    const attributed = message ? `${message}\n\n${label}` : label;
    return attributed.length <= MESSAGE_LIMIT ? attributed : message;
  };
  const trackContactEvent = (name, params = {}) => {
    try {
      if (typeof window.gaEvent === 'function') window.gaEvent(name, params);
    } catch (_) {}
  };

  const contactView = {
    emailLimit: 254,
    sendLabel: 'Send message',
    retryLabel: 'Retry sending',
    required: ({ label }) => `Enter your ${label}.`,
    tooLong: ({ label, limit }) => `Keep your ${label} to ${limit} characters or fewer.`,
    invalidEmail: 'Enter a valid email address, like name@example.com.',
    opener: (trigger, modal, previous) => modal.contains(document.activeElement) ? previous : document.activeElement,
    restoreFocus(previous, openButton) {
      const target = previous && previous !== document.body && document.contains(previous) ? previous : openButton;
      target?.focus({ preventScroll: true });
    }
  };

  const mountContactForm = (root = document) => {
    if (activeContact?.ownerRoot !== document && activeContact?.ownerRoot?.isConnected === false) {
      activeContact.dispose();
    }
    const modal = query(root, '[data-contact-inline]') || query(root, '#contact-modal');
    if (!modal) {
      // A route mount may run after direct-page initialization has already
      // moved its dialog out of the route scene and into the shared overlay layer.
      return activeContact && (activeContact.ownerRoot === root || root.contains?.(activeContact.ownerRoot))
        ? activeContact
        : null;
    }
    if (activeContact?.modal === modal) return activeContact;
    activeContact?.dispose();
    const inline = modal.hasAttribute('data-contact-inline');

    if (root !== document) {
      document.querySelectorAll('#contact-modal[data-contact-modal-injected="true"]').forEach((node) => {
        if (node !== modal) node.remove();
      });
    }

    const cleanups = [];
    const listen = (target, type, listener, options) => {
      if (!target?.addEventListener) return;
      target.addEventListener(type, listener, options);
      cleanups.push(() => target.removeEventListener(type, listener, options));
    };
    const content = inline ? modal : query(modal, '.modal-content');
    const openBtn = query(root, '#contact-form-toggle') || document.getElementById('contact-form-toggle');
    const ownerRoot = root === document
      ? modal.closest(ROUTE_CONTENT_SELECTOR) || document.querySelector(ROUTE_CONTENT_SELECTOR) || document
      : root;
    const placeholder = !inline && modal.parentElement !== document.body
      ? document.createComment('contact-modal')
      : null;
    if (placeholder) {
      modal.before(placeholder);
      // Escape the accordion's isolated stacking contexts without recreating
      // the form, losing entered values, or changing the no-JavaScript markup.
      document.body.appendChild(modal);
    }
    const closeBtn = query(modal, '.modal-close');
    const form = query(modal, '#contact-form');
    const statusEl = query(modal, '#contact-status');
    const altContact = query(modal, '#contact-alt');
    const submitBtn = query(form, '[type="submit"]');
    const submitLabel = query(submitBtn, '.btn-label');
    const successPanel = query(modal, '#contact-success');
    const newMessageBtn = query(successPanel, '[data-contact-new]');
    const endpoint = form?.dataset.endpoint || form?.getAttribute('action') || '';
    const nameInput = query(form, '#contact-name');
    const emailInput = query(form, '#contact-email');
    const messageInput = query(form, '#contact-message');
    const errorSummary = query(form, '#contact-errors');
    const errorList = query(errorSummary, '[data-contact-error-list]');
    const draftKey = `contact:${String(document.body?.dataset.audience || 'personal')}`;
    const draftInputs = { name: nameInput, email: emailInput, message: messageInput };
    const previousDraft = window.SiteSessionDrafts?.read(draftKey);
    const canRestore = previousDraft && Object.values(draftInputs).every((input) => !input?.value);
    if (canRestore) Object.entries(draftInputs).forEach(([key, input]) => {
      if (input && typeof previousDraft[key] === 'string') input.value = previousDraft[key];
    });
    const fieldConfigs = [
      { input: nameInput, indicator: query(modal, '#contact-name-required'), label: 'name', limit: 200 },
      { input: emailInput, indicator: query(modal, '#contact-email-required'), label: 'email address', limit: contactView.emailLimit },
      { input: messageInput, indicator: query(modal, '#contact-message-required'), label: 'message', limit: MESSAGE_LIMIT }
    ];
    fieldConfigs.forEach(config => {
      config.defaultIndicator = contactView.initialIndicator?.(config.indicator) || '';
    });
    let prevFocus = null;
    let sending = false;
    let submitController = null;
    let submissionToken = 0;
    let submissionTimer = 0;
    let draftTimer = 0;
    let hasFailure = false;
    let restoredDraft = Boolean(canRestore);
    let dismissDraftNotice = null;
    let releaseDraftNotice = null;
    let hashOpenTimer = 0;
    let pendingHashOpen = false;
    let disposed = false;
    let validationSubmitted = false;
    let stopViewport = null;
    const modalAccessibility = !inline && typeof window.createModalAccessibility === 'function'
      ? window.createModalAccessibility(modal)
      : null;
    const persistDraft = () => {
      if (draftTimer) window.clearTimeout(draftTimer);
      draftTimer = 0;
      const fields = Object.fromEntries(Object.entries(draftInputs).map(([key, input]) => [key, input?.value || '']));
      if (Object.values(fields).some((value) => value.trim())) window.SiteSessionDrafts?.write(draftKey, fields);
      else window.SiteSessionDrafts?.remove(draftKey);
    };
    const clearDraft = () => {
      if (draftTimer) window.clearTimeout(draftTimer);
      draftTimer = 0;
      restoredDraft = false;
      dismissDraftNotice?.();
      dismissDraftNotice = null;
      window.SiteSessionDrafts?.remove(draftKey);
    };
    const scheduleDraft = () => {
      if (draftTimer) window.clearTimeout(draftTimer);
      draftTimer = window.setTimeout(persistDraft, 500);
    };

    const currentPathname = () => {
      try { return String(window.location?.pathname || '').trim(); } catch (_) { return ''; }
    };
    const focusables = () => content
      ? [...content.querySelectorAll('a,button,input,textarea,select,[tabindex]:not([tabindex="-1"])')]
        .filter((node) => !node.disabled && !node.closest('[hidden], [inert], [aria-hidden="true"]'))
      : [];
    const trap = (event) => {
      if (event.key !== 'Tab') return;
      const nodes = focusables();
      if (!nodes.length) return;
      const first = nodes[0];
      const last = nodes[nodes.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    const setStatus = (message = '', tone = 'info', { focus = false } = {}) => {
      if (!statusEl) return;
      statusEl.textContent = message;
      if (message) statusEl.dataset.tone = tone;
      else delete statusEl.dataset.tone;
      statusEl.setAttribute('aria-live', tone === 'error' ? 'assertive' : 'polite');
      if (altContact) altContact.hidden = !(tone === 'error' && Boolean(message));
      if (message && focus) statusEl.focus({ preventScroll: true });
    };
    const trimmed = (input) => (input?.value || '').trim();
    const emailIsValid = () => {
      const value = trimmed(emailInput);
      const hasEmailShape = /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value);
      if (!value || (contactView.requireDomainDot && !hasEmailShape)) return false;
      return emailInput?.validity?.valid ?? hasEmailShape;
    };
    const updateSubmitState = () => {
      if (!submitBtn) return;
      submitBtn.disabled = sending || !endpoint;
      submitBtn.classList.toggle('is-busy', sending);
      if (submitLabel) submitLabel.textContent = sending ? 'Sending…' : hasFailure ? contactView.retryLabel : contactView.sendLabel;
      Object.values(draftInputs).forEach((input) => { if (input) input.readOnly = sending; });
      const discardDraft = content?.querySelector('.draft-recovery-notice button');
      if (discardDraft) discardDraft.disabled = sending;
    };
    const showFieldError = (config, message) => {
      if (!config?.input) return;
      config.input.setAttribute('aria-invalid', 'true');
      config.input.closest('.form-field')?.classList.add('has-error');
      if (config.indicator) {
        config.indicator.textContent = message;
        config.indicator.hidden = false;
      }
    };
    const clearFieldError = (config) => {
      if (!config?.input) return;
      config.input.removeAttribute('aria-invalid');
      config.input.closest('.form-field')?.classList.remove('has-error');
      if (config.indicator) {
        config.indicator.textContent = config.defaultIndicator;
        config.indicator.hidden = true;
      }
    };
    const validateField = (config) => {
      if (!config?.input) return true;
      if (!trimmed(config.input)) {
        showFieldError(config, contactView.required(config));
        return false;
      }
      if (trimmed(config.input).length > config.limit) {
        showFieldError(config, contactView.tooLong(config));
        return false;
      }
      if (config.input.type === 'email' && !emailIsValid()) {
        showFieldError(config, contactView.invalidEmail);
        return false;
      }
      clearFieldError(config);
      return true;
    };
    const updateErrorSummary = () => {
      if (!errorSummary || !errorList) return;
      errorList.replaceChildren();
      const invalid = fieldConfigs.filter(({ input }) => input?.getAttribute('aria-invalid') === 'true');
      invalid.forEach(({ input, indicator }) => {
        const item = document.createElement('li');
        const link = document.createElement('a');
        link.setAttribute('href', `#${input.id}`);
        link.textContent = indicator?.textContent || 'Check this field.';
        item.appendChild(link);
        errorList.appendChild(item);
      });
      errorSummary.hidden = !validationSubmitted || !invalid.length;
    };
    const validateForm = () => {
      let firstInvalid = null;
      fieldConfigs.forEach((config) => {
        if (!validateField(config) && !firstInvalid) firstInvalid = config.input;
      });
      validationSubmitted = true;
      updateErrorSummary();
      return firstInvalid;
    };
    const toggleSuccess = (show = false) => {
      if (!form || !successPanel) return;
      const body = query(modal, '[data-contact-form-body]') || query(modal, '.modal-body');
      const update = () => {
        form.hidden = show;
        successPanel.hidden = !show;
        form.setAttribute('aria-hidden', show ? 'true' : 'false');
        successPanel.setAttribute('aria-hidden', show ? 'false' : 'true');
        modal.classList.toggle('contact-success', show);
        if (show) {
          if (body) body.scrollTop = 0;
          if (inline || modal.classList.contains('active')) successPanel.focus();
        }
      };
      if (window.SiteMotion && modal.classList.contains('active')) window.SiteMotion.swap(body, update);
      else update();
    };
    const clearInputs = () => {
      form?.reset();
      fieldConfigs.forEach(clearFieldError);
      validationSubmitted = false;
      updateErrorSummary();
      clearDraft();
    };
    const prepareForm = () => {
      if (sending) return;
      hasFailure = false;
      form?.setAttribute('aria-busy', 'false');
      toggleSuccess(false);
      setStatus('');
      fieldConfigs.forEach(clearFieldError);
      validationSubmitted = false;
      updateErrorSummary();
      updateSubmitState();
    };
    const syncModalOpenState = () => {
      if (!document.querySelector('.modal.active')) document.body?.classList.remove('modal-open');
    };
    const focusDialog = () => {
      if (!modal.classList.contains('active') || !content || content.contains(document.activeElement)) return;
      content.focus({ preventScroll: true });
    };
    const showRecoveredDraft = () => {
      if (!restoredDraft) return;
      restoredDraft = false;
      dismissDraftNotice = window.SiteSessionDrafts?.notice({ container: query(content, '[data-contact-form-body]') || content.querySelector('.modal-body') || content, duration: 0, reserve: true, onDiscard: () => {
        if (sending) return false;
        clearInputs();
        setStatus('');
        nameInput?.focus();
      } });
      releaseDraftNotice = dismissDraftNotice?.release || null;
    };
    const open = (trigger) => {
      if (!content || disposed) return;
      pendingHashOpen = false;
      if (hashOpenTimer) window.clearTimeout(hashOpenTimer);
      hashOpenTimer = 0;
      if (inline) {
        (successPanel?.hidden === false ? successPanel : nameInput)?.focus({ preventScroll: true });
        modal.scrollIntoView?.({ block: 'start', behavior: 'auto' });
        return;
      }
      if (modal.classList.contains('active')) {
        focusDialog();
        return;
      }
      // Closing the dialog does not finish its request. Retain its pending or
      // failed state on reopen so a second request cannot accidentally be sent.
      if (!sending && !hasFailure && !modal.classList.contains('contact-success') && modal.dataset.motionState !== 'closing') prepareForm();
      trackContactEvent('contact_modal_open', { page_path: currentPathname() });
      prevFocus = contactView.opener(trigger, modal, prevFocus);
      modalAccessibility?.show();
      modal.classList.add('active');
      if (!stopViewport) stopViewport = contactView.observeViewport?.(modal);
      document.body?.classList.add('modal-open');
      content.setAttribute('tabindex', '0');
      content.focus({ preventScroll: true });
      modalAccessibility?.isolateBackground();
      content.addEventListener('keydown', trap);
      window.requestAnimationFrame(focusDialog);
      showRecoveredDraft();
    };
    const close = ({ restoreFocus = true, immediate = false } = {}) => {
      if (inline || !content || !modal.classList.contains('active')) return;
      trackContactEvent('contact_modal_close', { page_path: currentPathname() });
      persistDraft();
      dismissDraftNotice?.();
      dismissDraftNotice = null;
      const onFinish = () => {
        stopViewport?.();
        stopViewport = null;
        releaseDraftNotice?.();
        releaseDraftNotice = null;
        dismissDraftNotice = null;
        content.removeEventListener('keydown', trap);
        if (restoreFocus) contactView.restoreFocus(prevFocus, openBtn);
        syncModalOpenState();
      };
      if (modalAccessibility) modalAccessibility.hide({ onFinish, immediate });
      else {
        modal.classList.remove('active');
        onFinish();
      }
    };
    const openIfHashMatches = () => {
      if (hashOpenTimer) window.clearTimeout(hashOpenTimer);
      hashOpenTimer = 0;
      pendingHashOpen = window.location.hash === '#contact-modal';
      if (!pendingHashOpen) return;
      hashOpenTimer = window.setTimeout(() => {
        hashOpenTimer = 0;
        // Automatic deep links must not isolate an unresolved consent banner
        // or steal focus from preferences. Resume after the CMP closes its UI.
        if (document.documentElement.hasAttribute('data-consent-reserve') || document.getElementById('pcz-banner') || document.getElementById('pcz-modal')) return;
        pendingHashOpen = false;
        if (!modal.classList.contains('active')) open();
      }, 120);
    };
    const resumePendingHash = () => {
      if (pendingHashOpen) openIfHashMatches();
    };
    const handleEscape = (event) => {
      if (event.key === 'Escape' && modal.classList.contains('active')) close();
    };
    const handleModalClick = (event) => {
      if (event.target === modal || event.target.closest('[data-contact-close]')) close();
    };
    const handleSubmit = async (event) => {
      event.preventDefault();
      if (!window.fetch || sending || !endpoint) return;
      const firstInvalid = validateForm();
      if (firstInvalid) {
        trackContactEvent('contact_form_validation_error', {
          page_path: currentPathname(),
          field_id: String(firstInvalid.id || '')
        });
        setStatus('');
        (inline && errorSummary ? errorSummary : firstInvalid).focus();
        return;
      }
      trackContactEvent('contact_form_submit', { page_path: currentPathname() });
      persistDraft();
      dismissDraftNotice?.();
      dismissDraftNotice = null;
      sending = true;
      hasFailure = false;
      const token = ++submissionToken;
      form.setAttribute('aria-busy', 'true');
      setStatus('Sending message…', 'info', { focus: true });
      updateSubmitState();
      submitController = typeof AbortController === 'function' ? new AbortController() : null;
      try {
        const formData = new FormData(form);
        const pageContext = getPageContext();
        const payload = {
          name: String(formData.get('name') || '').trim(),
          email: String(formData.get('email') || '').trim(),
          message: appendPageContext(String(formData.get('message') || '').trim(), pageContext),
          audience: pageContext.audience || 'personal',
          pageUrl: pageContext.url || '',
          pageTitle: pageContext.title || '',
          company: String(formData.get('company') || '').trim()
        };
        const request = (async () => {
          const response = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            ...(submitController ? { signal: submitController.signal } : {})
          });
          const data = await response.json().catch(() => null);
          return { response, data };
        })();
        const timeout = new Promise((_, reject) => {
          submissionTimer = window.setTimeout(() => {
            reject(new Error(DELIVERY_UNKNOWN));
            submitController?.abort();
          }, SUBMISSION_DEADLINE_MS);
        });
        const { response, data } = await Promise.race([request, timeout]);
        if (disposed || token !== submissionToken) return;
        if (!response.ok || data?.ok !== true || data?.error) {
          const rejected = response.status >= 400 && response.status < 500 && data?.code !== 'CONTACT_DELIVERY_UNKNOWN';
          throw new Error(rejected ? 'Your message was not accepted. Check the form or email me directly.' : DELIVERY_UNKNOWN);
        }
        clearInputs();
        setStatus('');
        // The API also acknowledges honeypot submissions without sending them.
        if (!payload.company) trackContactEvent('contact_form_success', { page_path: currentPathname() });
        toggleSuccess(true);
      } catch (error) {
        if (disposed || token !== submissionToken) return;
        hasFailure = true;
        persistDraft();
        trackContactEvent('contact_form_error', {
          page_path: currentPathname(),
          reason: error?.message === DELIVERY_UNKNOWN ? 'delivery_unknown' : 'rejected'
        });
        const message = error?.message === 'Your message was not accepted. Check the form or email me directly.' ? error.message : DELIVERY_UNKNOWN;
        setStatus(message, 'error', { focus: inline || modal.classList.contains('active') });
      } finally {
        if (token !== submissionToken) return;
        window.clearTimeout(submissionTimer);
        submissionTimer = 0;
        submitController = null;
        sending = false;
        if (!disposed) {
          form.setAttribute('aria-busy', 'false');
          updateSubmitState();
        }
      }
    };

    listen(openBtn, 'click', () => open(openBtn));
    listen(closeBtn, 'click', close);
    listen(modal, 'click', handleModalClick);
    listen(document, 'keydown', handleEscape);
    listen(document, 'site:route-before-leave', (event) => {
      if (sending) event.preventDefault();
    });
    listen(window, 'hashchange', openIfHashMatches);
    listen(window, 'consent-changed', resumePendingHash);
    listen(window, 'consent-ui-closed', resumePendingHash);
    listen(form, 'input', () => { updateSubmitState(); scheduleDraft(); });
    listen(errorSummary, 'click', (event) => {
      const link = event.target.closest?.('a[href]');
      const field = fieldConfigs.find(({ input }) => link?.getAttribute('href') === `#${input?.id}`)?.input;
      if (!field) return;
      event.preventDefault();
      field.focus();
    });
    listen(window, 'pagehide', persistDraft);
    listen(document, 'site:route-before-leave', persistDraft);
    fieldConfigs.forEach((config) => {
      listen(config.input, 'input', () => {
        if (config.input?.getAttribute('aria-invalid') === 'true') {
          validateField(config);
          updateErrorSummary();
        }
      });
      listen(config.input, 'blur', () => {
        if (contactView.validateEmptyOnBlur || trimmed(config.input) || validationSubmitted) {
          validateField(config);
          updateErrorSummary();
        }
      });
    });
    listen(form, 'submit', handleSubmit);
    listen(newMessageBtn, 'click', () => {
      prepareForm();
      toggleSuccess(false);
      clearInputs();
      setStatus('');
      nameInput?.focus();
    });
    form?.setAttribute('aria-busy', 'false');
    updateSubmitState();

    const controller = {
      modal,
      ownerRoot,
      inline,
      open,
      close,
      get sending() { return sending; },
      dispose() {
        if (disposed) return;
        persistDraft();
        dismissDraftNotice?.();
        if (hashOpenTimer) window.clearTimeout(hashOpenTimer);
        hashOpenTimer = 0;
        pendingHashOpen = false;
        submitController?.abort();
        submitController = null;
        submissionToken += 1;
        window.clearTimeout(submissionTimer);
        submissionTimer = 0;
        close({ restoreFocus: false, immediate: true });
        stopViewport?.();
        stopViewport = null;
        releaseDraftNotice?.();
        releaseDraftNotice = null;
        modalAccessibility?.dispose();
        disposed = true;
        content?.removeEventListener('keydown', trap);
        cleanups.splice(0).reverse().forEach((cleanup) => cleanup());
        if (placeholder) {
          if (placeholder.isConnected) placeholder.replaceWith(modal);
          else {
            modal.remove();
            placeholder.remove();
          }
        } else if (modal.dataset.contactModalInjected === 'true' && ownerRoot !== document) {
          modal.remove();
        }
        if (activeContact === controller) activeContact = null;
        if (window.openContactModal === open) delete window.openContactModal;
        if (window.closeContactModal === close) delete window.closeContactModal;
        window.__contactModalReady = false;
      }
    };
    activeContact = controller;
    window.openContactModal = open;
    window.closeContactModal = close;
    window.__contactModalReady = true;
    if (inline) showRecoveredDraft();
    listen(document, 'site:route-unmounted', (event) => {
      if (event.detail?.root === ownerRoot) controller.dispose();
    });
    openIfHashMatches();
    return controller;
  };

  window.initializeContactModal = (root = document) => mountContactForm(root);
  window.SiteContact = Object.freeze({
    mount: mountContactForm,
    canLeave: () => !activeContact?.sending
  });

  if (window.SiteRoutes?.register) {
    window.SiteRoutes.register('contact:contact', {
      preload() { return Promise.resolve(); },
      mount(context) {
        window.SiteContent?.mount(context);
        const controller = mountContactForm(context.root);
        if (controller) context.cleanup(() => controller.dispose());
      },
      beforeLeave() {
        return !activeContact?.sending;
      },
      unmount() {
        activeContact?.dispose();
      }
    });
  }

  const initializeDirect = () => {
    // Loading this controller for an upcoming route must not initialize a modal
    // in the outgoing page. Explicit contact requests mount their own controller.
    const module = document.body?.dataset.siteRouteModule;
    if (window.SiteRoutes && module && module !== 'contact:contact') return;
    const modal = document.querySelector('[data-contact-inline]') || document.getElementById('contact-modal');
    if (modal && activeContact?.modal !== modal) mountContactForm(document);
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initializeDirect, { once: true });
  } else {
    initializeDirect();
  }
})();
