/* The frame, category links and panel survive route changes. Only their contents change. */
(() => {
  'use strict';
  if (typeof window === 'undefined' || !document.body) return;
  if (window.SiteFrame?.adopt) return;
  const framePolicy = window.SiteFramePolicy;
  const compactQuery = window.matchMedia('(max-width: 959px), (max-height: 619px)');
  const mobileDockQuery = window.matchMedia('(max-width: 768px), (max-width: 959px) and (max-height: 619px)');
  const reducedQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const colors = { about: '#091f3b', projects: '#005fed', tools: '#087f8c', games: '#c94b0a', resume: '#087f8c', contact: '#334155' };
  const personalOrder = ['about', 'projects', 'tools', 'games', 'contact'];
  const professionalOrder = ['about', 'projects', 'resume', 'contact'];
  const tabs = new Map();
  let frame;
  let welcome;
  let stage;
  let panel;
  let slot;
  let canvas;
  let toolbar;
  let viewport;
  let questionDock;
  let questionDockOwner;
  let loading;
  let current;
  let desiredTarget;
  let held;
  let flowReservation;
  let body;
  let geometry;
  let wipeMotion;
  let wipeClosed = false;
  let resizeFrame = 0;
  let localSequence = 0;
  let lastWidth = 0;
  let geometryCompletion = Promise.resolve(true);
  const duration = (token, fallback) => reducedQuery.matches ? 0 : (window.SiteMotion?.duration(frame, token, fallback) ?? fallback);
  const make = (tag, className, attribute) => {
    const node = document.createElement(tag);
    node.className = className;
    if (attribute) node.setAttribute(attribute, '');
    return node;
  };
  const rect = (node) => {
    const value = node.getBoundingClientRect();
    return { x: value.x, y: value.y, width: value.width, height: value.height };
  };

  function describe(scope, manifest = {}) {
    const home = scope.querySelector('[data-home-accordion]');
    const shell = scope.querySelector('[data-personal-accordion-shell]');
    if (!home && !shell) throw new Error('The destination has no shared frame.');
    const audience = scope.body?.dataset.audience || 'personal';
    const source = home || shell;
    const closed = Boolean(home && manifest.view === 'closed');
    const category = closed ? '' : manifest.category || source.dataset.personalActiveCategory || source.dataset.activePanel || 'about';
    return {
      manifest,
      audience,
      category,
      view: home ? (closed ? 'closed' : 'overview') : (manifest.view || 'detail'),
      fit: framePolicy.resolveFit(home ? undefined : scope.body?.dataset.personalFit),
      presentation: framePolicy.resolvePresentation(home ? '' : scope.body?.dataset.personalItem),
      home: Boolean(home),
      source,
      title: scope.title,
      canonical: scope.querySelector('link[rel="canonical"]')?.href || '',
      tabSources: [...source.querySelectorAll('[data-site-tab], [data-home-accordion-trigger]')],
      homeWelcome: home?.querySelector('[data-site-home-welcome]') || null,
      toolbar: shell?.querySelector('[data-site-route-toolbar]'),
      content: home || shell.querySelector('[data-personal-detail-content]')
    };
  }

  function ensureTab(category, source) {
    let link = tabs.get(category);
    if (!link) {
      link = make('a', 'site-frame__tab', 'data-site-tab');
      link.dataset.siteTab = category;
      link.dataset.siteTabCategory = category;
      link.id = `home-accordion-trigger-${category}`;
      const icon = make('span', 'site-frame__tab-icon');
      icon.setAttribute('aria-hidden', 'true');
      const label = make('span', 'site-frame__tab-label');
      label.textContent = category.charAt(0).toUpperCase() + category.slice(1);
      const notch = make('span', 'site-frame__tab-notch');
      notch.setAttribute('aria-hidden', 'true');
      const toggle = make('span', 'site-frame__tab-toggle');
      toggle.setAttribute('aria-hidden', 'true');
      link.append(icon, label, notch, toggle);
      stage.insertBefore(link, panel);
      tabs.set(category, link);
    }
    if (source) {
      const icon = source.querySelector('.home-accordion__rail-icon img, .home-accordion__rail-icon svg, .personal-accordion__rail-icon img, .personal-accordion__rail-icon svg') || source.querySelector('svg');
      if (icon) {
        const copy = document.importNode(icon, true);
        // Keep icons legible while their route stylesheet is being prepared.
        if (copy.localName !== 'img') {
          [['width', '24'], ['height', '24'], ['fill', 'none'], ['stroke', 'currentColor'], ['stroke-width', '1.9']].forEach(([name, value]) => {
            if (!copy.hasAttribute(name)) copy.setAttribute(name, value);
          });
        }
        link.firstElementChild.replaceChildren(copy);
      }
      const label = source.querySelector('[class$="rail-label"]');
      if (label) link.children[1].textContent = label.textContent;
      link.href = source.getAttribute('href') || `/#${category}`;
      link.setAttribute('aria-label', source.getAttribute('aria-label') || link.children[1].textContent);
    }
    link.style.setProperty('--rail-color', colors[category] || colors.about);
    return link;
  }

  function loadContent(description, original = false) {
    const source = original ? description.source : document.importNode(description.source, true);
    const result = { ...description, source, items: null };
    const nextBody = make(description.home ? 'main' : 'div', 'site-frame__body', 'data-site-route-content');
    nextBody.setAttribute('data-site-route-body', '');
    if (!description.home) {
      nextBody.classList.add('personal-accordion__content');
      nextBody.setAttribute('data-personal-detail-content', '');
    }
    // Keep existing embedded documents connected during the initial shell
    // adoption. Ordinary DOM reparenting reloads an iframe and its assets.
    const preserveInitialState = original && source.isConnected && viewport.isConnected &&
      typeof nextBody.moveBefore === 'function';
    if (preserveInitialState) viewport.append(nextBody);
    const appendOriginal = (nodes) => {
      if (preserveInitialState) nodes.forEach((node) => nextBody.moveBefore(node, null));
      else nextBody.append(...nodes);
    };
    if (description.home) {
      nextBody.id = 'main';
      const items = new Map();
      const libraryBackButtons = new Map();
      source.querySelectorAll('[data-home-accordion-item]').forEach((item) => {
        const id = item.dataset.homeAccordionItem;
        const back = item.querySelector('[data-home-library-view] [data-home-library-close]');
        if (back) libraryBackButtons.set(id, back);
        item.querySelector('.home-accordion__heading')?.remove();
        const contentPanel = item.querySelector('[data-home-accordion-panel]');
        if (contentPanel) {
          contentPanel.hidden = false;
          contentPanel.removeAttribute('inert');
        }
        item.classList.add('is-active');
        items.set(id, item);
      });
      result.items = items;
      result.libraryBackButtons = libraryBackButtons;
      const sourceHeading = source.querySelector('#home-accordion-title');
      if (sourceHeading) {
        result.heading = make('h1', sourceHeading.className);
        result.heading.id = sourceHeading.id;
        result.heading.textContent = sourceHeading.textContent;
        nextBody.append(result.heading);
      }
      appendOriginal([items.get(result.category) || items.values().next().value]);
    } else {
      const content = source.querySelector('[data-personal-detail-content]');
      if (!content) throw new Error('The destination content is unavailable.');
      appendOriginal([...content.childNodes]);
    }
    result.body = nextBody;
    return result;
  }

  function configure(description) {
    const closed = description.home && description.view === 'closed';
    const gamePresentation = description.presentation === 'game';
    const singleSectionRail = description.audience === 'personal' && mobileDockQuery.matches &&
      (!description.home || description.view === 'library');
    // The Android WebView supplies its own native navigation after loading.
    const railFree = gamePresentation || singleSectionRail && Boolean(document.getElementById?.('android-feature-chrome'));
    description.fit = framePolicy.resolveFit(description.fit);
    frame.dataset.frameAudience = description.audience;
    frame.dataset.frameNavigation = railFree ? 'dock' : (singleSectionRail ? 'section' : 'rails');
    frame.dataset.frameView = description.view;
    frame.dataset.frameHome = String(description.home);
    frame.dataset.frameFit = description.fit;
    frame.dataset.framePresentation = gamePresentation ? 'game' : 'site';
    frame.dataset.frameCategory = description.category;
    frame.classList.toggle('home-accordion', description.home);
    frame.classList.toggle('is-library-mode', description.home && description.view === 'library');
    frame.classList.toggle('personal-accordion', !description.home);
    frame.toggleAttribute('data-home-accordion', description.home);
    frame.toggleAttribute('data-personal-accordion-shell', !description.home);
    frame.dataset.activePanel = description.category;
    frame.dataset.personalActiveCategory = description.category;
    frame.style.setProperty('--panel-color', colors[description.category] || colors.about);
    welcome.hidden = !closed;
    welcome.inert = !closed;
    welcome.id = closed ? 'main' : 'site-frame-welcome';
    panel.hidden = closed;
    panel.inert = closed;
    panel.setAttribute('aria-hidden', String(closed));
    if (description.home && body) {
      body.id = closed ? 'site-frame-home-content' : 'main';
      body.hidden = closed;
      body.inert = closed;
    }
    description.tabSources?.forEach((source) => ensureTab(source.dataset.siteTab || source.dataset.homeAccordionTrigger, source));
    const order = description.audience === 'personal' ? personalOrder : professionalOrder;
    const overview = description.home && description.view === 'overview';
    const compact = compactQuery.matches;
    const visible = railFree ? [] : (singleSectionRail ? [description.category] :
      (closed || overview || description.audience !== 'personal' || compact ? order : [description.category]));
    visible.forEach((id) => ensureTab(id));
    tabs.forEach((link, id) => {
      const active = id === description.category;
      link.classList.toggle('is-active', active);
      link.dataset.siteTabActive = String(active);
      link.setAttribute('aria-current', active ? 'page' : 'false');
      link.hidden = !visible.includes(id);
      link.inert = link.hidden;
      link.tabIndex = link.hidden ? -1 : 0;
      if (description.home) {
        link.href = `/#${id}`;
        link.dataset.homeAccordionTrigger = id;
        link.setAttribute('aria-expanded', String(active));
        if (active && !closed) link.setAttribute('aria-controls', `home-accordion-panel-${id}`);
        else link.removeAttribute('aria-controls');
      } else {
        delete link.dataset.homeAccordionTrigger;
        link.removeAttribute('aria-expanded');
        link.removeAttribute('aria-controls');
      }
    });
    frame.dataset.frameCompact = String(compact);
    const activeIndex = visible.indexOf(description.category);
    // Reorder only the lightweight rails. Moving the panel or one of its
    // ancestors would recreate the loaded Contact map's browsing context.
    const focusedTab = document.activeElement?.closest?.('.site-frame__tab');
    const contentIndex = compact && overview ? activeIndex + 1 : visible.length;
    let anchor = panel;
    visible.slice(0, contentIndex).reverse().forEach((id) => {
      const link = tabs.get(id);
      if (link.nextSibling !== anchor) stage.insertBefore(link, anchor);
      anchor = link;
    });
    anchor = panel;
    visible.slice(contentIndex).forEach((id) => {
      const link = tabs.get(id);
      if (anchor.nextSibling !== link) stage.insertBefore(link, anchor.nextSibling);
      anchor = link;
    });
    if (focusedTab?.isConnected && !focusedTab.hidden && document.activeElement !== focusedTab) {
      focusedTab.focus({ preventScroll: true });
    }
    if (closed) {
      stage.style.gridTemplateColumns = compact ? 'minmax(0, 1fr)' : `repeat(${visible.length}, minmax(0, 1fr))`;
      stage.style.gridTemplateRows = compact ? `repeat(${visible.length}, minmax(58px, auto))` : 'minmax(0, 1fr)';
      visible.forEach((id, index) => { tabs.get(id).style.gridArea = compact ? `${index + 1} / 1` : `1 / ${index + 1}`; });
      slot.style.gridArea = 'auto';
    } else if (railFree) {
      stage.style.gridTemplateColumns = 'minmax(0, 1fr)';
      stage.style.gridTemplateRows = 'auto';
      slot.style.gridArea = '1 / 1';
    } else if (singleSectionRail) {
      stage.style.gridTemplateColumns = 'minmax(0, 1fr)';
      stage.style.gridTemplateRows = 'minmax(48px, auto) auto';
      tabs.get(description.category).style.gridArea = '1 / 1';
      slot.style.gridArea = '2 / 1';
    } else if (compact && overview) {
      stage.style.gridTemplateColumns = 'minmax(0, 1fr)';
      stage.style.gridTemplateRows = visible.flatMap((id) => id === description.category ? ['minmax(54px, auto)', 'auto'] : ['minmax(48px, auto)']).join(' ');
      visible.forEach((id, index) => {
        tabs.get(id).style.gridArea = `${index + 1 + (index > activeIndex ? 1 : 0)} / 1`;
      });
      slot.style.gridArea = `${activeIndex + 2} / 1`;
    } else if (compact) {
      stage.style.gridTemplateColumns = `repeat(${visible.length}, minmax(0, 1fr))`;
      stage.style.gridTemplateRows = `minmax(${description.audience !== 'personal' ? 56 : 48}px, auto) auto`;
      visible.forEach((id, index) => { tabs.get(id).style.gridArea = `1 / ${index + 1}`; });
      slot.style.gridArea = `2 / 1 / 3 / ${visible.length + 1}`;
    } else {
      const columns = [];
      visible.forEach((id) => {
        columns.push(description.home && overview ? (id === description.category ? '68px' : '64px') : '68px');
        if (overview && id === description.category) columns.push('minmax(0, 1fr)');
      });
      if (!overview) columns.push('minmax(0, 1fr)');
      stage.style.gridTemplateColumns = columns.join(' ');
      stage.style.gridTemplateRows = 'minmax(0, 1fr)';
      visible.forEach((id, index) => {
        tabs.get(id).style.gridArea = `1 / ${index + 1 + (overview && index > activeIndex ? 1 : 0)}`;
      });
      slot.style.gridArea = `1 / ${overview ? activeIndex + 2 : visible.length + 1}`;
    }
    return visible;
  }

  function capture() {
    if (!frame) return null;
    const style = getComputedStyle(stage);
    const children = new Map();
    const tabRects = new Map();
    tabs.forEach((node, id) => {
      const bounds = rect(node);
      tabRects.set(id, bounds);
      children.set(id, [...node.querySelectorAll('.site-frame__tab-icon, .site-frame__tab-label')].map((child) => {
        const box = rect(child);
        const computed = getComputedStyle(child);
        let angle = 0;
        if (computed.transform !== 'none' && typeof DOMMatrix === 'function') {
          const matrix = new DOMMatrix(computed.transform);
          angle = Math.atan2(matrix.b, matrix.a) * 180 / Math.PI;
        }
        return { x: box.x + box.width / 2 - bounds.x, y: box.y + box.height / 2 - bounds.y,
          width: box.width, height: box.height, angle, fontSize: computed.fontSize };
      }));
    });
    const hostStyle = getComputedStyle(frame);
    return {
      category: frame.dataset.frameCategory,
      audience: frame.dataset.frameAudience,
      home: frame.dataset.frameHome === 'true',
      view: frame.dataset.frameView,
      compact: frame.dataset.frameCompact === 'true',
      scroll: { x: window.scrollX, y: window.scrollY },
      host: { ...rect(frame), paddingTop: hostStyle.paddingTop, paddingRight: hostStyle.paddingRight,
        paddingBottom: hostStyle.paddingBottom, paddingLeft: hostStyle.paddingLeft },
      frame: { ...rect(stage), radius: style.borderRadius, borderWidth: style.borderTopWidth, borderColor: style.borderTopColor, shadow: style.boxShadow },
      panel: rect(panel), slot: { ...rect(slot), padding: getComputedStyle(slot).padding }, tabs: tabRects, children
    };
  }

  function rememberStyle(records, node) {
    records.push({ node, saved: node.getAttribute('style'), hidden: node.hidden });
  }

  function restoreStyles(records) {
    records.forEach(({ node, saved, hidden }) => {
      if (saved == null) node.removeAttribute('style'); else node.setAttribute('style', saved);
      node.hidden = hidden;
    });
  }

  function pinBox(node, bounds, origin) {
    Object.assign(node.style, {
      position: 'absolute', gridArea: 'auto', margin: '0', minWidth: '0', minHeight: '0', maxWidth: 'none',
      left: `${bounds.x - origin.x}px`, top: `${bounds.y - origin.y}px`, right: 'auto', bottom: 'auto',
      width: `${bounds.width}px`, height: `${bounds.height}px`
    });
  }

  function pinSlot(bounds, origin, insets) {
    const style = insets || getComputedStyle(slot);
    const top = parseFloat(style.paddingTop || 0);
    const right = parseFloat(style.paddingRight || 0);
    const bottom = parseFloat(style.paddingBottom || 0);
    const left = parseFloat(style.paddingLeft || 0);
    const horizontal = left + right ? Math.min(1, bounds.width / (left + right)) : 1;
    const vertical = top + bottom ? Math.min(1, bounds.height / (top + bottom)) : 1;
    pinBox(slot, bounds, origin);
    // Padding must fit a closing slot too; an otherwise empty border box cannot
    // retain its combined padding outside the moving panel boundary.
    slot.style.padding = `${top * vertical}px ${right * horizontal}px ${bottom * vertical}px ${left * horizontal}px`;
    slot.style.setProperty('--frame-slot-border-width', slot.style.padding);
  }
