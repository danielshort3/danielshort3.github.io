/* ===================================================================
   File: common.js
   Purpose: Site-wide helpers and home page popups
=================================================================== */
(() => {
  'use strict';
  const $  = (s,c=document)=>c.querySelector(s);
  const $$ = (s,c=document)=>[...c.querySelectorAll(s)];
  const on = (n,e,f,o)=>n&&n.addEventListener(e,f,o);
  const run = fn=>typeof fn==='function'&&fn();
  const isPage = (...names)=>names.includes(document.body.dataset.page);
  const CONTACT_API_ENDPOINT = '/api/contact';
  const CONTACT_CONTEXT_KEY = 'contactOrigin';
  const CONTACT_MODAL_ID = 'contact-modal';
  const CONTACT_MODAL_SCRIPT = 'js/forms/contact.js';
  const initClientErrorTelemetry = () => {
    if (typeof window === 'undefined' || window.__clientErrorTelemetryInit) return;
    window.__clientErrorTelemetryInit = true;

    const sendErrorEvent = (kind, details) => {
      try {
        if (typeof window.gaEvent !== 'function') return;
        window.gaEvent('client_error', {
          kind: String(kind || 'unknown').slice(0, 32),
          page_path: String((window.location && window.location.pathname) || '').slice(0, 120),
          message: String(details || '').slice(0, 160)
        });
      } catch {}
    };

    window.addEventListener('error', (event) => {
      const message = event && (event.message || (event.error && event.error.message)) || 'error';
      sendErrorEvent('error', message);
    });

    window.addEventListener('unhandledrejection', (event) => {
      const reason = event && event.reason;
      const message = reason && reason.message ? reason.message : String(reason || 'unhandledrejection');
      sendErrorEvent('unhandledrejection', message);
    });
  };
  const contactMarkup = () => window.SiteContactMarkup?.render() || '';

  const storeContactOrigin = () => {
    try {
      const title = (document.title || '').trim();
      const url = (window.location && window.location.href) ? window.location.href.trim() : '';
      const audience = typeof window.getSiteAudience === 'function'
        ? window.getSiteAudience()
        : String(document.body?.dataset?.audience || 'personal').trim();
      sessionStorage.setItem(CONTACT_CONTEXT_KEY, JSON.stringify({ title, url, audience, ts: Date.now() }));
    } catch {}
  };

  const trackContactOrigin = () => {
    if (!document || !document.addEventListener) return;
    document.addEventListener('click', (event) => {
      const trigger = event.target.closest('[data-contact-modal-link], #contact-form-toggle');
      if (!trigger) return;
      storeContactOrigin();
    });
  };

  let jumpPanelScrollToken = 0;
  let activeJumpPanelScrollToken = 0;
  let jumpPanelScrollTimer = null;
  let activeSmoothScrollCancel = null;
  const beginJumpPanelAutoScroll = (timeoutMs) => {
    jumpPanelScrollToken += 1;
    const token = jumpPanelScrollToken;
    activeJumpPanelScrollToken = token;
    if (jumpPanelScrollTimer) {
      clearTimeout(jumpPanelScrollTimer);
      jumpPanelScrollTimer = null;
    }
    if (typeof timeoutMs === 'number' && timeoutMs > 0) {
      jumpPanelScrollTimer = setTimeout(() => {
        if (activeJumpPanelScrollToken === token) activeJumpPanelScrollToken = 0;
        jumpPanelScrollTimer = null;
      }, timeoutMs);
    }
    return token;
  };
  const endJumpPanelAutoScroll = (token) => {
    if (activeJumpPanelScrollToken === token) activeJumpPanelScrollToken = 0;
    if (jumpPanelScrollTimer) {
      clearTimeout(jumpPanelScrollTimer);
      jumpPanelScrollTimer = null;
    }
  };
  const isJumpPanelAutoScrolling = () => activeJumpPanelScrollToken !== 0;
  const normalizePagePath = (pathname) => {
    let next = String(pathname || '/');
    next = next.replace(/\/index\.html$/i, '/');
    next = next.replace(/\.html$/i, '');
    next = next.replace(/\/+$/, '');
    return next || '/';
  };
  const samePageHashFromHref = (href) => {
    const value = String(href || '').trim();
    if (!value) return '';
    let targetUrl;
    let currentUrl;
    try {
      targetUrl = new URL(value, window.location.href);
      currentUrl = new URL(window.location.href);
    } catch {
      return '';
    }
    if (!targetUrl.hash || targetUrl.hash.length < 2) return '';
    if (targetUrl.origin !== currentUrl.origin) return '';
    if (normalizePagePath(targetUrl.pathname) !== normalizePagePath(currentUrl.pathname)) return '';
    const searchWithoutRealm = (url) => {
      const params = new URLSearchParams(url.search || '');
      params.delete('mode');
      params.sort();
      return params.toString();
    };
    if (searchWithoutRealm(targetUrl) !== searchWithoutRealm(currentUrl)) return '';
    return targetUrl.hash;
  };
  const currentHashUrl = (hash) => {
    try {
      const url = new URL(window.location.href);
      url.hash = hash;
      return `${url.pathname}${url.search}${url.hash}`;
    } catch {
      return hash;
    }
  };

  const loadedScripts = new Map();
  const portfolioBundles = new Map();
  let modalsPromise = null;
  let modalsHydrated = false;

  const resetScrollLocks = () => {
    const body = document.body;
    if (!body) return;
    const menu = document.getElementById('primary-menu');
    if (!menu || !menu.classList.contains('open')) {
      body.classList.remove('menu-open');
    }
    if (!document.querySelector('.modal.active')) {
      body.classList.remove('modal-open');
    }
    if (!document.querySelector('.media-viewer.active')) {
      body.classList.remove('media-viewer-open');
    }
  };

  window.addEventListener('pageshow', resetScrollLocks);
  const sharedContentModules = new Set(['page:content', 'portfolio:workbench', 'contact:contact', 'search:search']);
  const initializeRouteContent = (root = document) => {
    initSmoothScrollLinks(root);
    initResponsiveDisclosures(root);
    if (root.querySelector('.jump-panel')) initJumpPanelSpy(root);
    if (isPage('project')) initProjectDemoTabs(root);
    initProjectEmbeds(root);
  };
  // Fragments in old shared project links never reach the server.
  function redirectArchivedChatLink() {
    const current = window.location;
    if (!current || !/^\/(?:index\.html|(?:pages\/)?portfolio(?:\.html)?)?\/?$/.test(current.pathname)) return false;
    const parameters = new URLSearchParams(current.search);
    if (current.hash !== '#chatbotLora' && parameters.get('project') !== 'chatbotLora') return false;
    parameters.delete('project');
    const query = parameters.toString();
    current.replace('/portfolio/ask-daniel' + (query ? '?' + query : ''));
    return true;
  }
  window.addEventListener('hashchange', redirectArchivedChatLink);
  document.addEventListener('DOMContentLoaded', () => {
    if (redirectArchivedChatLink()) return;
    initClientErrorTelemetry();
    resetScrollLocks();
    if (sharedContentModules.has(document.body?.dataset.siteRouteModule) && window.SiteRoutes) return;
    initializeRouteContent();
    if ((window.location && window.location.hash) === `#${CONTACT_MODAL_ID}`) {
      requestContactModal(undefined, { fromHash: true });
    }
    if (isPage('portfolio') || isPage('games') || (document.body && document.body.matches('.portfolio-workbench-page') && document.querySelector('[data-portfolio-workbench]'))) {
      ensurePortfolioScripts(document.body.dataset.page || 'portfolio').then(() => {
        run(window.buildPortfolioCarousel);
        run(window.buildPortfolio);
      }).catch(err => console.warn('Failed to initialize portfolio page', err));
    }
    if (isPage('home')) {
      initSkillPopups();
    }
    if (isPage('home') || document.querySelector('.jump-panel')) {
      initJumpPanelSpy();
    }
    if (isPage('project')) {
      initProjectDemoTabs();
    }
  });
  document.addEventListener('site:content-updated', (event) => {
    const routeRoot = event.detail?.root || document;
    if (sharedContentModules.has(document.body?.dataset.siteRouteModule)) return;
    initializeRouteContent(routeRoot);
    window.initializeContactModal?.(routeRoot);
  });
  trackContactOrigin();

  function loadScriptOnce(src){
    if (loadedScripts.has(src)) return loadedScripts.get(src);
    const promise = new Promise((resolve, reject) => {
      const tag = document.createElement('script');
      tag.src = src;
      tag.async = false;
      tag.onload = () => resolve();
      tag.onerror = () => reject(new Error(`Failed to load script: ${src}`));
      document.head.appendChild(tag);
    });
    loadedScripts.set(src, promise);
    promise.catch(() => loadedScripts.delete(src));
    return promise;
  }

  const ensureContactModal = () => {
    if (!document || !document.body || typeof document.createElement !== 'function') return null;
    const existing = document.querySelector?.('[data-contact-inline]') || document.getElementById(CONTACT_MODAL_ID);
    if (existing) return existing;
    const wrapper = document.createElement('div');
    wrapper.innerHTML = contactMarkup().trim();
    const modal = wrapper.firstElementChild;
    if (!modal) return null;
    modal.dataset.contactModalInjected = 'true';
    document.body.appendChild(modal);
    return modal;
  };

  const ensureContactScript = () => {
    const promise = loadScriptOnce(CONTACT_MODAL_SCRIPT);
    if (promise && typeof promise.catch === 'function') {
      promise.catch(err => console.warn('Failed to load contact form script', err));
    }
    return promise;
  };

  const CONTACT_SUGGESTION_KEY = 'contact-suggestion';
  const applyContactPrefill = (payload) => {
    if (!payload) return;
    const nameField = document.getElementById('contact-name');
    const emailField = document.getElementById('contact-email');
    const messageField = document.getElementById('contact-message');
    if (nameField && payload.name) nameField.value = payload.name;
    if (emailField && payload.email) emailField.value = payload.email;
    if (messageField && payload.message) {
      // A suggested opening names one project. Replace it when another project
      // is open, but only while the visitor has not changed it.
      const written = messageField.value.trim();
      const suggested = window.SiteSessionDrafts?.read(CONTACT_SUGGESTION_KEY);
      if (!payload.preserveDraft || !written || (typeof suggested === 'string' && written === suggested.trim())) {
        messageField.value = payload.message;
        window.SiteSessionDrafts?.write(CONTACT_SUGGESTION_KEY, payload.message);
      }
    }
  };

  const requestContactModal = (payload, { fromHash = false } = {}) => {
    storeContactOrigin();
    const ensured = document.querySelector?.('[data-contact-inline]') || document.getElementById(CONTACT_MODAL_ID) || ensureContactModal();
    if (!ensured) return;
    const open = () => {
      if (typeof window.initializeContactModal === 'function') {
        window.initializeContactModal(ensured.closest('[data-site-route-content], [data-personal-detail-content]') || document);
      }
      // Document-entry deep links use the controller's consent-aware hash
      // opener. Explicit visitor requests still open immediately.
      if (fromHash) return;
      if (typeof window.openContactModal === 'function') {
        window.openContactModal();
        applyContactPrefill(payload);
        return;
      }
      applyContactPrefill(payload);
      try {
        if (location.hash !== `#${CONTACT_MODAL_ID}`) {
          location.hash = `#${CONTACT_MODAL_ID}`;
        }
      } catch {}
    };
    if (typeof window.initializeContactModal === 'function') {
      window.initializeContactModal(ensured.closest('[data-site-route-content], [data-personal-detail-content]') || document);
    }
    if (window.__contactModalReady) {
      open();
      return;
    }
    const scriptPromise = ensureContactScript();
    if (scriptPromise && typeof scriptPromise.then === 'function') {
      return scriptPromise.then(open).catch(() => {
        window.location.assign('/contact');
      });
    } else {
      open();
    }
  };

  window.requestContactModal = requestContactModal;

  const PROJECT_LIBRARY_SELECTOR = '.personal-library--projects, .home-library[data-home-library-view="projects"]';
  let projectRailUpdateFrame = 0;
  const centerProjectRailLink = (rail, link) => {
    if (!window.matchMedia('(max-width: 480px)').matches) return;
    const railBounds = rail.getBoundingClientRect();
    const linkBounds = link.getBoundingClientRect();
    rail.scrollLeft += linkBounds.left + linkBounds.width / 2 - railBounds.left - railBounds.width / 2;
  };
  const setCurrentProjectGroup = (rail, currentLink) => {
    if (!currentLink) return;
    const prior = rail.querySelector('a[aria-current="location"]');
    if (prior === currentLink) return;
    rail.querySelectorAll('a[data-home-library-jump]').forEach((link) => {
      if (link === currentLink) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
    centerProjectRailLink(rail, currentLink);
  };
  const updateProjectRailLocation = () => {
    projectRailUpdateFrame = 0;
    document.querySelectorAll('.home-library__jump-links').forEach((rail) => {
      if (!rail.closest(PROJECT_LIBRARY_SELECTOR) || rail.closest('[hidden], [inert]') || !rail.getClientRects().length) return;
      const library = rail.closest('.home-library');
      const groups = [...rail.querySelectorAll('a[data-home-library-jump]')].map((link) => {
        const id = String(link.getAttribute('href') || '').slice(1);
        return { link, heading: library?.querySelector(`[id="${id}"]`) };
      }).filter((group) => group.heading);
      if (!groups.length) return;

      const frame = rail.closest('.site-frame__viewport');
      const frameScrolls = frame && /^(auto|scroll)$/.test(getComputedStyle(frame).overflowY) &&
        frame.scrollHeight > frame.clientHeight + 1;
      const scroller = frameScrolls ? frame : document.scrollingElement;
      const atEnd = scroller && (frameScrolls
        ? scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 4
        : window.scrollY + window.innerHeight >= scroller.scrollHeight - 4);
      const selectionLine = rail.getBoundingClientRect().bottom + 64;
      let current = groups[0];
      groups.forEach((group) => {
        if (group.heading.getBoundingClientRect().top <= selectionLine) current = group;
      });
      if (atEnd) {
        const railBottom = rail.getBoundingClientRect().bottom;
        const viewportBottom = frameScrolls ? frame.getBoundingClientRect().bottom : window.innerHeight;
        const focused = groups.find((group) => group.heading === document.activeElement);
        const focusedTop = focused?.heading.getBoundingClientRect().top;
        // Near the bottom, several jump targets can share one clamped scroll position.
        if (focused && focusedTop >= railBottom - 8 && focusedTop < viewportBottom) {
          current = focused;
        } else if (current.heading.getBoundingClientRect().top < railBottom - 8) {
          current = groups[groups.length - 1];
        }
      }
      setCurrentProjectGroup(rail, current.link);
    });
  };
  const scheduleProjectRailUpdate = () => {
    if (!projectRailUpdateFrame) projectRailUpdateFrame = window.requestAnimationFrame(updateProjectRailLocation);
  };
  document.addEventListener('scroll', (event) => {
    if (event.target?.closest?.('.home-library__jump-links')) return;
    scheduleProjectRailUpdate();
  }, { capture: true, passive: true });
  ['site:route-mounted', 'site:route-change', 'home:category-change', 'home:library-change', 'navheightchange']
    .forEach((name) => document.addEventListener(name, scheduleProjectRailUpdate));
  document.addEventListener('site:route-unmounted', () => {
    if (projectRailUpdateFrame) window.cancelAnimationFrame(projectRailUpdateFrame);
    projectRailUpdateFrame = 0;
  });
  window.addEventListener('resize', scheduleProjectRailUpdate);
  window.addEventListener('pageshow', scheduleProjectRailUpdate);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', scheduleProjectRailUpdate, { once: true });
  else scheduleProjectRailUpdate();

  // Category jumps stay within the active catalog without replacing its route hash.
  document.addEventListener('focusin', (event) => {
    const link = event.target.closest?.('a[data-home-library-jump]');
    const rail = link?.closest('.home-library__jump-links');
    if (!rail || !rail.closest('.personal-library--projects, .home-library[data-home-library-view="projects"]') ||
      !window.matchMedia('(max-width: 480px)').matches) return;
    const railBounds = rail.getBoundingClientRect();
    const linkBounds = link.getBoundingClientRect();
    const inset = 6;
    if (linkBounds.left < railBounds.left + inset) {
      rail.scrollLeft -= railBounds.left + inset - linkBounds.left;
    } else if (linkBounds.right > railBounds.right - inset) {
      rail.scrollLeft += linkBounds.right - railBounds.right + inset;
    }
  });

  document.addEventListener('click', (event) => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    if (typeof event.button === 'number' && event.button !== 0) return;
    const link = event.target.closest?.('a[data-home-library-jump]');
    const library = link?.closest('.home-library');
    if (!library) return;
    const headingId = String(link.getAttribute('href') || '').slice(1);
    const heading = document.getElementById(headingId);
    if (!heading || !library.contains(heading)) return;
    event.preventDefault();
    const rail = link.closest('.home-library__jump-links');
    if (rail?.closest(PROJECT_LIBRARY_SELECTOR)) setCurrentProjectGroup(rail, link);
    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    heading.scrollIntoView({ block: 'start', behavior: reducedMotion ? 'instant' : 'smooth' });
    heading.focus({ preventScroll: true });
    scheduleProjectRailUpdate();
  });

  document.addEventListener('click', (event) => {
    const trigger = event.target.closest('[data-contact-modal-link]');
    if (!trigger) return;
    event.preventDefault();
    event.__contactHandled = true;
    requestContactModal({ message: trigger.dataset.contactMessage || '', preserveDraft: true });
  });
