    if (!existing) desktopHeader.before(masthead);
    masthead.hidden = false;
    masthead.inert = false;
    document.body.classList.add('has-mobile-site-masthead');
    setupMobileScrollChrome(masthead, config);
  }

  function setupMobileScrollChrome(masthead, initialContext) {
    const media = window.matchMedia(MOBILE_CHROME_QUERY);
    const chromeSurfaces = () => [masthead, ...document.querySelectorAll('.site-frame__slot-content > .project-question-dock')];
    const scrollPositions = new WeakMap();
    const preservedAccessibility = new Map();
    let enabled = false;
    let hidden = false;
    let direction = 0;
    let distance = 0;
    let composing = false;
    let pointerInWorkspace = false;
    let keyboardNavigation = false;
    let userScrollUntil = 0;
    let readingFrame = null;
    let readingGesture = false;
    let releaseFrame = 0;
    let lastScroller = document;
    let previousY = Math.max(0, window.scrollY);
    scrollPositions.set(document, previousY);

    const activeDialog = () => [...document.querySelectorAll('.modal.active, .media-viewer.active, dialog[open], [role="dialog"][aria-modal="true"]')]
      .some(node => node.checkVisibility?.() && !node.closest('[hidden]'));
    const protectedInteraction = () => composing || pointerInWorkspace || activeDialog()
      || document.body.matches('.portfolio-filter-sheet-open, .modal-open, .media-viewer-open, .is-playing, [data-consent-banner="open"]')
      || masthead.matches('.is-search-expanded')
      || masthead.querySelector('[data-mobile-explore] > button[aria-expanded="true"]')
      || document.activeElement?.matches('input, textarea, select, [contenteditable="true"]')
      || (document.activeElement?.matches('iframe') && !(readingGesture && document.activeElement === readingFrame))
      || (keyboardNavigation && chromeSurfaces().some(bar => bar.contains(document.activeElement)))
      || window.SiteNavigation?.isNavigating?.()
      || window.SiteFrame?.root()?.matches('.site-frame--moving, .site-frame--held');

    const releaseAccessibility = () => {
      // A dialog may have isolated these same siblings while they were hidden.
      // Keep its focus boundary intact until the dialog releases the page.
      if (activeDialog()) return;
      preservedAccessibility.forEach((prior, bar) => {
        bar.inert = prior.inert;
        if (prior.ariaHidden === null) bar.removeAttribute('aria-hidden');
        else bar.setAttribute('aria-hidden', prior.ariaHidden);
      });
      preservedAccessibility.clear();
    };
    const show = () => {
      hidden = false;
      direction = 0;
      distance = 0;
      if (document.body.classList.contains('is-mobile-chrome-hidden')) document.body.classList.remove('is-mobile-chrome-hidden');
      releaseAccessibility();
    };
    const hide = () => {
      if (!enabled || hidden || protectedInteraction()) return;
      hidden = true;
      chromeSurfaces().forEach(bar => {
        if (!preservedAccessibility.has(bar)) preservedAccessibility.set(bar, { inert: bar.inert, ariaHidden: bar.getAttribute('aria-hidden') });
        bar.inert = true;
        bar.setAttribute('aria-hidden', 'true');
      });
      document.body.classList.add('is-mobile-chrome-hidden');
    };
    const resetScroll = () => {
      previousY = Math.max(0, window.scrollY);
      scrollPositions.set(document, previousY);
      lastScroller = document;
      userScrollUntil = 0;
      show();
    };
    const sync = (context = getNavigationContext()) => {
      const wasEnabled = enabled;
      enabled = media.matches && context.activeAudience.key === 'personal';
      document.body.classList.toggle('has-mobile-scroll-chrome', enabled);
      resetScroll();
      if (wasEnabled !== enabled) window.SiteFrame?.refresh?.();
    };
    const pageScroller = (target) => {
      if (target === document || target === document.documentElement || target === document.body) return document;
      // Tool editors, lists, iframes and drawing surfaces do not control chrome.
      if (target?.matches?.('.site-frame__viewport') && target.scrollHeight > target.clientHeight + 1
        && /^(auto|scroll)$/.test(getComputedStyle(target).overflowY)) return target;
      return null;
    };
    const trackScroll = (scroller) => {
      if (!enabled) return;
      if (!scroller) return;
      const y = Math.max(0, scroller === document ? window.scrollY : scroller.scrollTop);
      const prior = scrollPositions.get(scroller) ?? y;
      scrollPositions.set(scroller, y);
      const delta = y - prior;
      if (lastScroller !== scroller) { direction = 0; distance = 0; }
      lastScroller = scroller;
      previousY = y;
      if (y <= 12 || protectedInteraction()) { show(); return; }
      if (performance.now() > userScrollUntil) { direction = 0; distance = 0; return; }
      userScrollUntil = performance.now() + 500;
      if (Math.abs(delta) < 1) return;
      const nextDirection = Math.sign(delta);
      distance = nextDirection === direction ? distance + Math.abs(delta) : Math.abs(delta);
      direction = nextDirection;
      if (direction > 0 && y > 80 && distance >= 28) hide();
      else if (direction < 0 && distance >= 18) show();
    };
    const passiveCapture = { capture: true, passive: true };
    document.addEventListener('scroll', event => trackScroll(pageScroller(event.target)), passiveCapture);

    document.addEventListener('keydown', (event) => {
      // Reveal synchronously before Tab computes its next focusable control.
      keyboardNavigation = true;
      if (enabled && event.key === 'Tab') show();
      if (['ArrowDown', 'ArrowUp', 'PageDown', 'PageUp', 'Home', 'End', ' '].includes(event.key)) userScrollUntil = performance.now() + 1000;
    }, true);
    document.addEventListener('focusin', () => { if (enabled) resetScroll(); });
    document.addEventListener('compositionstart', () => { composing = true; show(); });
    document.addEventListener('compositionend', () => { composing = false; resetScroll(); });
    document.addEventListener('pointerdown', (event) => {
      keyboardNavigation = false;
      pointerInWorkspace = Boolean(event.target.closest('canvas, [data-drawing-surface], [contenteditable="true"]'));
      if (pointerInWorkspace) show();
    }, true);
    const endPointer = () => { pointerInWorkspace = false; };
    document.addEventListener('pointerup', endPointer, true);
    document.addEventListener('pointercancel', endPointer, true);
    const userScroll = () => { userScrollUntil = performance.now() + 1200; };
    document.addEventListener('site:reading-frame-ready', event => {
      const frame = event.target;
      if (!frame.matches?.('iframe[data-site-reading-frame]') || !frame.contentDocument) return;
      readingFrame = frame;
      readingGesture = false;
      const reader = frame.contentDocument;
      const gesture = event => {
        if (!enabled) return;
        const surface = event.target.closest?.('[data-site-reading-surface]');
        readingGesture = Boolean(surface && !reader.activeElement?.matches('input,textarea,select,[contenteditable="true"]'));
        if (!readingGesture) { show(); return; }
        if (!scrollPositions.has(surface)) scrollPositions.set(surface, surface.scrollTop);
        userScroll();
      };
      reader.addEventListener('wheel', gesture, passiveCapture);
      reader.addEventListener('touchmove', gesture, passiveCapture);
      reader.addEventListener('scroll', event => {
        if (readingGesture && event.target.hasAttribute?.('data-site-reading-surface')) trackScroll(event.target);
      }, passiveCapture);
      reader.addEventListener('focusin', () => { readingGesture = false; if (enabled) resetScroll(); });
      reader.addEventListener('keydown', event => {
        if (event.key === 'Tab') { readingGesture = false; if (enabled) show(); }
        else if (['ArrowDown', 'ArrowUp', 'PageDown', 'PageUp', 'Home', 'End', ' '].includes(event.key)) gesture(event);
      }, true);
    });
    document.addEventListener('wheel', userScroll, { capture: true, passive: true });
    document.addEventListener('touchmove', userScroll, { capture: true, passive: true });
    document.addEventListener(NAVIGATION_EVENT, show);
    document.addEventListener('site:route-change', () => sync());
    document.addEventListener('home:category-change', () => sync());
    window.addEventListener('pageshow', resetScroll);
    media.addEventListener('change', () => sync());
    window.visualViewport?.addEventListener('resize', () => { if (protectedInteraction()) show(); });
    new MutationObserver(() => {
      if (releaseFrame) return;
      releaseFrame = requestAnimationFrame(() => {
        releaseFrame = 0;
        if (enabled && protectedInteraction()) show();
        if (!hidden) releaseAccessibility();
      });
    }).observe(document.body, { attributes: true, attributeFilter: ['class', 'data-consent-banner'] });
    sync(initialContext);
  }

  function getNavigationContext() {
    const normalizePath = (value) => {
      if (!value) return '/';
      let next = value;
      try {
        next = new URL(next, location.href).pathname;
      } catch {
        if (!next.startsWith('/')) next = `/${next}`;
      }
      next = next.replace(/\/index\.html$/i, '/');
      next = next.replace(/\/+$/, '');
      if (!next) next = '/';
      return next;
    };

    const currentPath = normalizePath(location.pathname);
    const altCurrentPath = currentPath.startsWith('/pages/')
      ? normalizePath(currentPath.replace(/^\/pages/, '') || '/')
      : currentPath;
    const currentPathVariants = [...new Set(
      [currentPath, altCurrentPath].flatMap((path) => {
        const variants = [path];
        if (path.endsWith('.html')) {
          variants.push(normalizePath(path.replace(/\.html$/i, '') || '/'));
        }
        return variants;
      })
    )];
    return {
      activeAudience: { key: 'personal', homePath: '/', portfolioPath: '/portfolio', portfolioAllPath: '/portfolio' },
      currentPathVariants,
      entryHome: '/'
    };
  }

  function syncSearchAudience(form, audience) {
    form?.querySelector('[data-search-audience]')?.remove();
  }

  function syncHeaderContext() {
    const config = getNavigationContext();
    const host = $('#combined-header-nav');
    const masthead = $('[data-mobile-site-masthead]');
    [host, masthead].filter(Boolean).forEach((header) => {
      $$('[data-entry-home-link="true"]', header).forEach((link) => link.setAttribute('href', config.entryHome));
      syncSearchAudience(header.querySelector('form[role="search"]'), config.activeAudience);
    });
    if (host) host.dataset.siteRealmNav = config.activeAudience.key;
    if (masthead) {
      masthead.classList.toggle('mobile-site-masthead--home', config.currentPathVariants.includes('/') || document.body?.dataset?.page === 'home');
      masthead.__syncExplore?.(config);
    }
    scheduleNavHeightUpdate();
    return config;
  }
