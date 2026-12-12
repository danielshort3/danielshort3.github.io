/* @site-config:nav-layout */
  function setNavHeight(){
    const next = measureNavHeight();
    if (!Number.isFinite(next) || next <= 0) return;
    if (cachedNavHeight !== null && Math.abs(next - cachedNavHeight) < 0.5) return;
    cachedNavHeight = next;
    setCssNavHeight(next);
    emitNavHeightChange(next);
  }
  function scheduleNavHeightUpdate(){
    if (navHeightRaf !== null) return;
    const requestFrame = window.requestAnimationFrame || ((fn) => window.setTimeout(fn, 16));
    navHeightRaf = requestFrame(() => {
      navHeightRaf = null;
      setNavHeight();
    });
  }
  function setupNavHeightObservers(){
    const headers = $$('.mobile-site-masthead, #combined-header-nav .nav');
    if (!headers.length) return;

    if (navResizeObserver) {
      try { navResizeObserver.disconnect(); } catch {}
      navResizeObserver = null;
    }

    if (typeof ResizeObserver === 'function') {
      navResizeObserver = new ResizeObserver(() => {
        scheduleNavHeightUpdate();
      });
      headers.forEach((header) => navResizeObserver.observe(header));
    }

    if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === 'function') {
      document.fonts.ready
        .then(() => {
          scheduleNavHeightUpdate();
        })
        .catch(() => {});
    }
  }

/* @site-config:masthead-markup */

    let mastheadRaf = null;
    const syncMastheadSurface = () => {
      mastheadRaf = null;
      masthead.classList.toggle('is-scrolled', window.scrollY > 8);
    };
    const queueMastheadSurface = () => {
      if (mastheadRaf !== null) return;
      mastheadRaf = window.requestAnimationFrame(syncMastheadSurface);
    };

    window.addEventListener('scroll', queueMastheadSurface, { passive: true });
    syncMastheadSurface();

    const searchForm = masthead.querySelector('.mobile-site-masthead__search');
    const searchInput = masthead.querySelector('.mobile-site-masthead__search-input');
    const searchButton = masthead.querySelector('.mobile-site-masthead__search-button');
    const brand = masthead.querySelector('.mobile-site-masthead__brand');
    const explore = masthead.querySelector('[data-mobile-explore]');
    const exploreButton = explore.querySelector('button');
    const exploreLinks = explore.querySelector('nav');
    const mobileQuery = window.matchMedia(MOBILE_CHROME_QUERY);
    const setExploreExpanded = (expanded, options = {}) => {
      const nextExpanded = Boolean(expanded && mobileQuery.matches && !explore.hidden);
      exploreButton.setAttribute('aria-expanded', String(nextExpanded));
      exploreLinks.hidden = !nextExpanded;
      if (options.restoreFocus) exploreButton.focus({ preventScroll: true });
    };
    const setSearchExpanded = (expanded, options = {}) => {
      if (!searchForm || !searchInput || !searchButton) return;
      const nextExpanded = Boolean(expanded);
      if (nextExpanded) setExploreExpanded(false);
      masthead.classList.toggle('is-search-expanded', nextExpanded);
      brand.inert = nextExpanded;
      explore.inert = nextExpanded;
      searchForm.classList.toggle('is-expanded', nextExpanded);
      searchForm.dataset.mobileMastheadSearch = nextExpanded ? 'expanded' : 'collapsed';
      searchButton.setAttribute('aria-expanded', String(nextExpanded));
      searchButton.setAttribute('aria-label', nextExpanded ? 'Search site' : 'Open search');
      searchInput.tabIndex = nextExpanded ? 0 : -1;
      searchInput.setAttribute('aria-hidden', nextExpanded ? 'false' : 'true');
      if (options.focusInput && nextExpanded) {
        requestAnimationFrame(() => {
          if (searchForm.classList.contains('is-expanded')) searchInput.focus();
        });
      }
    };

    exploreButton.addEventListener('click', () => {
      setSearchExpanded(false);
      setExploreExpanded(exploreLinks.hidden);
    });
    exploreLinks.addEventListener('click', (event) => {
      const link = event.target.closest('[data-mobile-explore-category]');
      if (!link || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey || event.button > 0) return;
      setExploreExpanded(false, { restoreFocus: true });
      const request = new CustomEvent('home:category-select', { cancelable: true, detail: { category: link.dataset.mobileExploreCategory } });
      if (window.SiteFrame?.root()?.dispatchEvent(request) === false) event.preventDefault();
    });
    document.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape' || exploreLinks.hidden) return;
      event.preventDefault();
      setExploreExpanded(false, { restoreFocus: true });
    });
    document.addEventListener('pointerdown', (event) => {
      if (!exploreLinks.hidden && !explore.contains(event.target)) setExploreExpanded(false);
    }, true);
    explore.addEventListener('focusout', (event) => {
      if (event.relatedTarget && !explore.contains(event.relatedTarget)) setExploreExpanded(false);
    });
    mobileQuery.addEventListener('change', () => {
      const hadFocus = masthead.contains(document.activeElement);
      setExploreExpanded(false);
      setSearchExpanded(false);
      if (hadFocus && !mobileQuery.matches) {
        document.querySelector('#combined-header-nav .brand')?.focus({ preventScroll: true });
      }
    });
    masthead.__closeExplore = () => setExploreExpanded(false);
    masthead.__syncExplore = (context) => {
/* @site-config:explore-links */
        else link.removeAttribute('aria-current');
      });
    };
    document.addEventListener('home:category-change', () => masthead.__syncExplore(getNavigationContext()));

    if (searchForm && searchInput && searchButton) {
      searchForm.__closeSearch = () => setSearchExpanded(false);
      setSearchExpanded(false);
      searchForm.addEventListener('submit', (event) => {
        if (!searchForm.classList.contains('is-expanded')) {
          event.preventDefault();
          setSearchExpanded(true, { focusInput: true });
          return;
        }
        if (!searchInput.value.trim()) {
          event.preventDefault();
          searchInput.focus();
        }
      });
      searchForm.addEventListener('keydown', (event) => {
        if (event.key !== 'Escape' || !searchForm.classList.contains('is-expanded')) return;
        event.preventDefault();
        searchInput.value = '';
        setSearchExpanded(false);
        searchButton.focus();
      });
      document.addEventListener('pointerdown', (event) => {
        if (!searchForm.classList.contains('is-expanded') || searchForm.contains(event.target)) return;
        setSearchExpanded(false);
      }, true);
    }

    syncSearchAudience(searchForm, activeAudience);
    const desktopHeader = document.querySelector('#combined-header-nav');
/* @site-config:section-navigation */

  function initNav() {
    const host = $('#combined-header-nav');
    if (!host || !host.querySelector('.nav') || host.dataset.mastheadEnhanced === 'true') return;
    host.dataset.mastheadEnhanced = 'true';
    setupMobileSiteMasthead(getNavigationContext());
    setupHeaderSearch(host);
    syncHeaderContext();
    document.addEventListener(NAVIGATION_EVENT, () => {
      closeHeaderSearch(host);
      const mobileSearch = document.querySelector('.mobile-site-masthead__search');
      if (mobileSearch && typeof mobileSearch.__closeSearch === 'function') mobileSearch.__closeSearch();
      document.querySelector('[data-mobile-site-masthead]')?.__closeExplore?.();
    });
    document.addEventListener('site:route-change', syncHeaderContext);
  }

  function setupHeaderSearch(host) {
    const form = host && host.querySelector('.nav-search');
    if (!form || form.__navSearchReady) return;
    const input = form.querySelector('.nav-search-input');
    const button = form.querySelector('.nav-search-button');
    if (!input || !button) return;
    form.__navSearchReady = true;
    const desktopMatcher = window.matchMedia('(min-width: 769px)');

    const setExpanded = (expanded, options = {}) => {
      const { focusInput = false, restoreButtonFocus = false } = options;
      const enhanced = Boolean(desktopMatcher.matches);
      const nextExpanded = enhanced && Boolean(expanded);
      form.classList.toggle('nav-search-is-enhanced', enhanced);
      form.classList.toggle('is-expanded', nextExpanded);
      form.dataset.navSearch = enhanced ? (nextExpanded ? 'expanded' : 'collapsed') : 'full';
      button.setAttribute('aria-expanded', String(nextExpanded));
      button.setAttribute('aria-label', enhanced && !nextExpanded ? 'Open search' : 'Search site');
      input.tabIndex = enhanced && !nextExpanded ? -1 : 0;
      input.setAttribute('aria-hidden', enhanced && !nextExpanded ? 'true' : 'false');
      if (focusInput && nextExpanded) {
        requestAnimationFrame(() => {
          if (form.classList.contains('is-expanded')) input.focus();
        });
      } else if (restoreButtonFocus && enhanced) {
        button.focus();
      }
    };

    form.__closeSearch = () => setExpanded(false);
    setExpanded(false);

    form.addEventListener('submit', (event) => {
      if (!desktopMatcher.matches) return;
      if (!form.classList.contains('is-expanded')) {
        event.preventDefault();
        setExpanded(true, { focusInput: true });
        return;
      }
      if (!input.value.trim()) {
        event.preventDefault();
        input.focus();
      }
    });

    input.addEventListener('focus', () => {
      if (desktopMatcher.matches && !form.classList.contains('is-expanded')) {
        setExpanded(true);
      }
    });

    form.addEventListener('keydown', (event) => {
      if (!desktopMatcher.matches || event.key !== 'Escape') return;
      if (!form.classList.contains('is-expanded')) return;
      event.preventDefault();
      setExpanded(false, { restoreButtonFocus: true });
    });

    document.addEventListener('pointerdown', (event) => {
      if (!desktopMatcher.matches || !form.classList.contains('is-expanded')) return;
      if (form.contains(event.target)) return;
      setExpanded(false);
    }, true);

    const syncMode = () => setExpanded(false);
    if (typeof desktopMatcher.addEventListener === 'function') {
      desktopMatcher.addEventListener('change', syncMode);
    } else if (typeof desktopMatcher.addListener === 'function') {
      desktopMatcher.addListener(syncMode);
    }
  }

  function closeHeaderSearch(host) {
    const form = host && host.querySelector('.nav-search');
    if (form && typeof form.__closeSearch === 'function') {
      form.__closeSearch();
    }
  }

/* @site-config:navigation-start */
