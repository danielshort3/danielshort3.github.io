(() => {
  'use strict';

  let lastCompletedUrl = window.location.href;

  // Older history entries used the home document for the Tools directory.
  function restoreToolsDirectory(url = new URL(window.location.href)) {
    if (url.pathname.replace(/\/$/, '') !== '/tools' &&
      !(url.searchParams.get('view') === 'library' && url.hash === '#tools')) return false;
    window.location.replace('/tools');
    return true;
  }

  function createSectionArrow() {
    const arrow = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    arrow.setAttribute('class', 'site-direction-arrow');
    arrow.setAttribute('viewBox', '0 0 24 24');
    arrow.setAttribute('fill', 'currentColor');
    arrow.setAttribute('aria-hidden', 'true');
    arrow.setAttribute('focusable', 'false');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'M2.5 9h10V4l9 8-9 8v-5h-10z');
    arrow.append(path);
    return arrow;
  }

  function activateContactMap(item) {
    if (window.ContactMap) {
      window.ContactMap.refresh();
      return;
    }
    if (!item?.isConnected || item.dataset.homeAccordionItem !== 'contact') return;
    const state = window.SiteFrame?.homeState();
    if (window.SiteFrame && (!state || state.category !== 'contact' || state.view !== 'overview' ||
      state.items.get('contact') !== item)) return;
    item.querySelectorAll('[data-home-contact-map-src]').forEach((map) => {
      if (!map.isConnected || map.closest('[hidden], [inert], [aria-hidden="true"]')) return;
      const src = map.getAttribute('data-home-contact-map-src');
      if (!src) return;
      map.setAttribute('src', src);
      map.removeAttribute('data-home-contact-map-src');
    });
  }

  function appendLibraryGroups(fragment, entries, categoryId, createCard) {
    const groups = new Map();
    const shortcuts = entries.filter((entry) => entry.shortcutOrder).sort((a, b) => a.shortcutOrder - b.shortcutOrder);
    if (categoryId === 'tools' && shortcuts.length) groups.set('Start here', shortcuts);
    entries.forEach((entry) => {
      const label = entry.group || '';
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(entry);
    });
    const groupedEntries = [...groups].map(([label, items], index) => ({
      label,
      items,
      headingId: `home-library-${categoryId}-group-${index + 1}`
    }));
    const jumpGroups = groupedEntries.filter(({ label, items }) => label && items !== shortcuts &&
      items.some((item) => !item.visibility || item.visibility === 'public'));
    if (jumpGroups.length > 1) {
      const navigation = document.createElement('nav');
      navigation.className = 'home-library__jump-links';
      navigation.setAttribute('aria-label', `${categoryId.charAt(0).toUpperCase()}${categoryId.slice(1)} categories`);
      jumpGroups.forEach(({ label, headingId }) => {
        const link = document.createElement('a');
        link.href = `#${headingId}`;
        link.dataset.homeLibraryJump = '';
        link.dataset.pageTransition = 'false';
        link.textContent = label;
        navigation.append(link);
      });
      fragment.append(navigation);
    }
    groupedEntries.forEach(({ items, label, headingId }) => {
      const section = document.createElement('section');
      section.className = 'home-library__group';
      if (label) {
        section.setAttribute('aria-label', label);
        const heading = document.createElement('h3');
        heading.id = headingId;
        heading.tabIndex = -1;
        heading.textContent = label;
        section.append(heading);
      }
      const list = document.createElement('ul');
      list.className = items === shortcuts ? 'home-library__shortcuts' : 'home-library__list';
      if (items !== shortcuts) list.dataset.catalogTiles = '';
      list.setAttribute('aria-label', label || categoryId);
      items.forEach((entry) => list.append(createCard(entry, items === shortcuts)));
      section.append(list);
      fragment.append(section);
    });
  }
  function renderShortcut(item, link, media, title) {
    link.className = 'home-library__shortcut';
    media.className = 'home-library__shortcut-icon';
    media.setAttribute('aria-hidden', 'true');
    const label = document.createElement('span');
    label.textContent = title || 'Explore';
    link.append(media, label);
    item.append(link);
    return item;
  }

  function createLibraryCopy(entry) {
    const copy = document.createElement('span');
    copy.className = 'home-library__copy';
    const headline = document.createElement('span');
    headline.className = 'home-library__headline';
    const title = document.createElement('strong');
    title.textContent = entry.title || 'Explore';
    headline.append(title);
    if (entry.badge) {
      const badge = document.createElement('small');
      badge.className = 'home-library__badge';
      badge.textContent = entry.badge;
      headline.append(badge);
    }
    copy.append(headline);
    if (entry.summary) {
      const summary = document.createElement('span');
      summary.className = 'home-library__summary';
      summary.textContent = entry.summary;
      copy.append(summary);
    }
    return copy;
  }

  function appendGamePreview(link, item) {
    if (item.contentType !== 'game' || !item.image) return;
    const image = document.createElement('img');
    image.className = 'home-library__game-preview';
    image.alt = '';
    image.width = 640;
    image.height = 360;
    image.loading = 'lazy';
    image.decoding = 'async';
    image.src = item.image;
    link.append(image);
  }

  function notifyRouteComplete() {
    const url = window.location.href;
    const previousUrl = lastCompletedUrl;
    lastCompletedUrl = url;
    window.dispatchEvent(new CustomEvent('site:route-complete', {
      detail: { url, previousUrl, title: document.title, source: 'home' }
    }));
  }

  if (window.SiteFrame?.homeState()) {
    const frame = window.SiteFrame;
    const initial = frame.homeState();
    const mount = window.SiteRoutes?.current?.();
    const entryUrl = mount?.id === 'home' && ['push', 'pop'].includes(mount.navigationType) ? mount.url : new URL(window.location.href);
    const items = initial.items;
    const tabs = frame.tabs();
    const routes = { projects: '/portfolio', games: '/games' };
    const titles = {
      projects: 'Data & Machine Learning Portfolio | Daniel Short',
      games: 'Browser Games & Interactive Simulations | Daniel Short'
    };
    let operation = 0;
    let requested = { category: initial.category, view: initial.view };
    let disposed = false;
    const active = () => !disposed && !mount?.signal?.aborted && frame.homeState()?.items === items;

    function render(id) {
      const view = items.get(id)?.querySelector('[data-home-library-view]');
      if (!view || view.dataset.homeLibraryRendered === 'true') return;
      const list = view.querySelector('[data-home-library-list]');
      if (!list) return;
      const data = window.HOME_LIBRARY_DATA?.[id]?.items || [];
      const fragment = document.createDocumentFragment();
      const href = (value) => /^(?:[a-z][a-z0-9+.-]*:|\/|#)/i.test(value || '') ? value : `/${value || ''}`;
      appendLibraryGroups(fragment, data, id, (entry, shortcut) => {
        const item = document.createElement('li');
        item.className = 'home-library__item';
        const link = document.createElement('a');
        link.className = `home-library__card${entry.iconImage ? ' home-library__card--icon' : ''}`;
        link.href = href(entry.href);
        link.dataset.personalTransition = 'detail';
        if (entry.external) { link.target = '_blank'; link.rel = 'noopener noreferrer'; }
        if (entry.contentType) {
          link.dataset.contentType = entry.contentType;
          link.dataset.contentOpen = 'true';
          link.dataset.contentId = entry.contentId || entry.id || '';
          link.dataset.resourceType = entry.resourceType || entry.contentType;
          link.dataset.sourceSurface = 'home_library';
        }
        const media = document.createElement('span');
        const mediaSource = entry.iconImage || entry.image;
        const isIcon = Boolean(entry.iconImage);
        media.className = `home-library__media home-library__media--${isIcon ? 'icon' : mediaSource ? 'preview' : 'glyph'}`;
        if (mediaSource) {
          const image = document.createElement('img');
          image.alt = isIcon ? '' : entry.imageAlt || '';
          image.width = isIcon || id === 'tools' ? 256 : 640;
          image.height = isIcon || id === 'tools' ? 256 : 360;
          image.loading = 'lazy';
          image.decoding = 'async';
          const content = window.SiteCatalogIcons?.create(image, href(mediaSource));
          if (!content) image.src = href(mediaSource);
          media.append(content || image);
        } else {
          media.setAttribute('aria-hidden', 'true');
          if (entry.iconHtml) media.innerHTML = entry.iconHtml;
          else {
            const categoryIcon = tabs.get(id)?.querySelector('.home-accordion__rail-icon img, .home-accordion__rail-icon svg');
            if (categoryIcon) media.append(categoryIcon.cloneNode(true));
          }
        }
        if (shortcut) return renderShortcut(item, link, media, entry.title);
        const arrow = document.createElement('span');
        arrow.className = 'home-library__arrow';
        arrow.setAttribute('aria-hidden', 'true');
        arrow.append(createSectionArrow());
        link.append(media, createLibraryCopy(entry), arrow);
        appendGamePreview(link, entry);
        item.append(link);
        return item;
      });
      list.replaceChildren(fragment);
      const count = view.querySelector('[data-home-library-count]');
      if (count) { count.textContent = String(data.length); count.parentElement.hidden = false; }
      view.dataset.homeLibraryRendered = 'true';
    }

    function headerBottom() {
      return Math.max(0, ...[...document.querySelectorAll('[data-mobile-site-masthead], [data-site-shell-header] .nav')]
        .filter((header) => header.getClientRects().length && getComputedStyle(header).visibility !== 'hidden')
        .map((header) => header.getBoundingClientRect().bottom));
    }

    async function select(category, view = 'overview', options = {}) {
      const closed = view === 'closed';
      if (closed) category = '';
      if (!active() || (!closed && !items.has(category)) || (view === 'library' && !routes[category])) return false;
      const previous = frame.homeState();
      if (!options.initial && !options.force && (options.history !== false || options.reveal === false) && requested.category === category && requested.view === view &&
        frame.root().dataset.frameCategory === category && frame.root().dataset.frameView === view) return false;
      const sequence = ++operation;
      requested = { category, view };
      const historyAddress = options.focus === 'history' && window.location.href;
      const canFocus = window.SiteNavigation?.focusGuard?.(options.focus === 'history');
      const targetUrl = view === 'library' ? routes[category] : closed ? '/' : `/#${category}`;
      if (!options.initial && options.history !== false && window.SiteNavigation?.isNavigating?.() && !window.SiteNavigation.cancelPending()) {
        return window.SiteNavigation.navigate(new URL(targetUrl, window.location.href));
      }
      if (view === 'library') render(category);
      const complete = await frame.showHome(category, view, {
        animate: options.animate !== false,
        scroll: options.reveal === false ? null : { top: closed ? 0 : undefined, category, offset: headerBottom() }
      });
      if (!complete || !active() || sequence !== operation || (historyAddress && window.location.href !== historyAddress)) return false;
      activateContactMap(items.get(category));
      const url = new URL(targetUrl, window.location.href);
      if (options.initial && entryUrl.pathname === url.pathname) url.search = entryUrl.search;
      document.title = view === 'library' ? titles[category] : initial.title;
      const canonical = document.querySelector('link[rel="canonical"]');
      if (canonical) canonical.href = view === 'library' ? new URL(routes[category], initial.canonical || window.location.origin).href : initial.canonical;
      const state = { homePanel: category, homeView: view, personalCategory: category, personalView: view };
      if (options.history !== false) {
        if (window.SiteNavigation?.recordHome) window.SiteNavigation.recordHome(url, state, options.history === 'replace');
        else window.history[options.history === 'replace' ? 'replaceState' : 'pushState']({ ...window.history.state, ...state }, '', url);
      }
      if (options.focus !== false && (!canFocus || canFocus())) {
        const target = closed ? tabs.get(options.triggerCategory || previous.category) :
          view === 'library' ? items.get(category).querySelector('[data-home-library-heading]') : tabs.get(category);
        if (target && !target.closest('[hidden], [inert], [aria-hidden="true"]')) target.focus({ preventScroll: true });
      }
      frame.root().dispatchEvent(new CustomEvent('home:category-change', { bubbles: true, detail: { category, view } }));
      frame.root().dispatchEvent(new CustomEvent('home:library-change', { bubbles: true, detail: { category, expanded: view === 'library' } }));
      if (options.notify !== false) notifyRouteComplete();
      return true;
    }

    function click(event) {
      if (!active() || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      const state = frame.homeState();
      const open = event.target.closest('[data-home-library-open]');
      const close = event.target.closest('[data-home-library-close]');
      const tab = event.target.closest('.site-frame__tab');
      if (open && !routes[open.dataset.homeLibraryOpen]) return;
      if (open) { event.preventDefault(); select(open.dataset.homeLibraryOpen, 'library'); }
      else if (close) { event.preventDefault(); select(state.category); }
      else if (tab) {
        event.preventDefault();
        const id = tab.dataset.siteTab;
        const collapse = requested.view === 'overview' && requested.category === id;
        select(collapse ? '' : id, collapse ? 'closed' : 'overview', { triggerCategory: id, focus: event.detail?.focus !== false });
      }
    }

    function returnHome(event) {
      if (!active() || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey || event.button > 0 ||
        window.location.pathname !== '/') return;
      const link = event.target?.closest?.('a[data-entry-home-link="true"], [data-header-breadcrumb-list] a[href]');
      if (!link || link.hasAttribute('download') || (link.target && link.target !== '_self')) return;
      const url = new URL(link.href, window.location.href);
      if (url.origin !== window.location.origin || url.pathname !== '/' || url.search || url.hash) return;
      event.preventDefault();
      if (frame.homeState().view !== 'closed') select('', 'closed', { focus: false });
    }

    function keydown(event) {
      if (!active()) return;
      const tab = event.target.closest('.site-frame__tab');
      if (!tab) return;
      if (event.key === ' ') { event.preventDefault(); tab.click(); return; }
      const visible = [...tabs.values()].filter((node) => !node.hidden);
      const index = visible.indexOf(tab);
      let next;
      if (['ArrowRight', 'ArrowDown'].includes(event.key)) next = (index + 1) % visible.length;
      else if (['ArrowLeft', 'ArrowUp'].includes(event.key)) next = (index + visible.length - 1) % visible.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = visible.length - 1;
      else return;
      event.preventDefault(); visible[next]?.focus();
    }

    function explore(event) {
      const category = event.detail?.category;
      if (!active() || !items.has(category)) return;
      event.preventDefault();
      // Explore navigates to a section; only its rail toggles it closed.
      select(category, 'overview', { force: true });
    }

    function locationChanged() {
      if (!active()) return;
      const state = window.history.state;
      if (state?.siteRoute?.id && state.siteRoute.id !== 'home') return;
      if (restoreToolsDirectory()) return;
      const library = Object.keys(routes).find((id) => routes[id] === window.location.pathname);
      let hash = window.location.hash.slice(1);
      try { hash = decodeURIComponent(hash); } catch (_) {}
      const closed = !library && (!hash || hash === 'closed');
      select(closed ? '' : library || (items.has(hash) ? hash : state?.homePanel) || 'about',
        closed ? 'closed' : library ? 'library' : 'overview', { history: false, focus: 'history', reveal: false });
    }

    frame.root().addEventListener('click', click);
    frame.root().addEventListener('home:activate-tab', click);
    document.addEventListener('click', returnHome);
    frame.root().addEventListener('keydown', keydown);
    frame.root().addEventListener('home:category-select', explore);
    window.addEventListener('popstate', locationChanged);
    window.addEventListener('hashchange', locationChanged);
    window.SiteRoutes?.addCleanup(() => {
      disposed = true; operation += 1;
      frame.root().removeEventListener('click', click);
      frame.root().removeEventListener('home:activate-tab', click);
      document.removeEventListener('click', returnHome);
      frame.root().removeEventListener('keydown', keydown);
      frame.root().removeEventListener('home:category-select', explore);
      window.removeEventListener('popstate', locationChanged);
      window.removeEventListener('hashchange', locationChanged);
    }, 'home');
    if (restoreToolsDirectory(entryUrl)) return;
    const library = Object.keys(routes).find((id) => routes[id] === entryUrl.pathname);
    let hash = entryUrl.hash.slice(1);
    try { hash = decodeURIComponent(hash); } catch (_) {}
    const closed = !library && (!hash || hash === 'closed');
    select(closed ? '' : library || (items.has(hash) ? hash : 'about'),
      closed ? 'closed' : library || entryUrl.search.includes('view=library') ? 'library' : 'overview', {
      animate: false, history: 'replace', focus: false, reveal: false, notify: false, initial: true
    });
    return;
  }

  const root = document.querySelector('[data-home-accordion]');
  if (!root) return;

  const items = [...root.querySelectorAll('[data-home-accordion-item]')];
  const triggers = items
    .map((item) => item.querySelector('[data-home-accordion-trigger]'))
    .filter(Boolean);
  const panelById = new Map(items.map((item) => {
    const id = String(item.dataset.homeAccordionItem || '');
    return [id, item.querySelector('[data-home-accordion-panel]')];
  }));
  const scrollerById = new Map([...panelById].map(([id, panel]) => [
    id,
    panel?.querySelector('[data-home-accordion-scroller]') || null
  ]));
  const timelineScrollerById = new Map([...panelById].map(([id, panel]) => [
    id,
    panel?.querySelector('[data-home-timeline-scroller]') || null
  ]));
  const triggerById = new Map(triggers.map((trigger) => [
    String(trigger.dataset.homeAccordionTrigger || ''),
    trigger
  ]));
  const itemById = new Map(items.map((item) => [
    String(item.dataset.homeAccordionItem || ''),
    item
  ]));
  const libraryViewById = new Map([...root.querySelectorAll('[data-home-library-view]')].map((view) => [
    String(view.dataset.homeLibraryView || ''),
    view
  ]));
  const libraryOpenButtons = [...root.querySelectorAll('[data-home-library-open]')];
  const libraryCloseButtons = [...root.querySelectorAll('[data-home-library-close]')];
  const ids = [...itemById.keys()].filter(Boolean);
  const libraryIds = new Set([...libraryViewById.keys()].filter(Boolean));
  const railLayoutQuery = window.matchMedia('(min-width: 960px) and (min-height: 620px)');
  const compactTransitionQuery = window.matchMedia('(max-width: 959px), (max-height: 619px)');
  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const scrollPositions = new Map();
  const documentScrollPositions = new Map();
  const closeTimers = new Map();
  const panelMotions = new Map();
  const LIBRARY_ROUTES = Object.freeze({
    projects: '/portfolio',
    tools: '/tools',
    games: '/games'
  });
  const LIBRARY_DOCUMENT_TITLES = Object.freeze({
    projects: 'Data & Machine Learning Portfolio | Daniel Short',
    tools: 'Browser Tools for Writing, Images & Campaigns | Daniel Short',
    games: 'Browser Games & Interactive Simulations | Daniel Short'
  });
  const canonicalLink = document.querySelector('link[rel="canonical"]');
  const overviewDocumentMetadata = Object.freeze({
    title: document.title,
    canonicalHref: canonicalLink?.getAttribute('href') || ''
  });
  const PANEL_TRANSITION_MS = 320;
  const VIEW_EXIT_MS = 72;
  const VIEW_ENTRY_MS = 160;
  const COMPACT_VIEW_EXIT_MS = 64;
  const COMPACT_VIEW_ENTRY_MS = 140;
  const defaultPanel = ids.includes(root.dataset.defaultPanel)
    ? root.dataset.defaultPanel
    : ids[0];
  let activeId = ids.find((id) => triggerById.get(id)?.getAttribute('aria-expanded') === 'true')
    || defaultPanel;
  let isLibraryMode = false;
  let scrollerTabStopFrame = 0;
  let viewTransitionTimer = 0;
  let viewTransitionLocked = false;
  let pendingViewApply = null;
  let queuedLocationHref = '';
  let queuedLocationState = null;
  let lastHandledLocationHref = '';

  function panelIdFromHash() {
    const rawId = String(window.location.hash || '').replace(/^#/, '');
    if (!rawId) return '';
    try {
      const id = decodeURIComponent(rawId);
      return ids.includes(id) ? id : '';
    } catch (error) {
      return '';
    }
  }

  function libraryCategoryFromLocation() {
    try {
      const url = new URL(window.location.href);
      const pathname = url.pathname.replace(/\/+$/, '') || '/';
      const canonicalCategory = Object.keys(LIBRARY_ROUTES)
        .find((id) => LIBRARY_ROUTES[id] === pathname);
      if (canonicalCategory) return canonicalCategory;
      if (url.searchParams.get('view') === 'library') {
        const hashCategory = panelIdFromHash();
        return libraryIds.has(hashCategory) ? hashCategory : 'projects';
      }
    } catch (error) {
      return '';
    }
    return '';
  }
