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

  function clearHold() {
    if (!held) return;
    restoreStyles(held.records);
    held = null;
    frame.classList.remove('site-frame--held');
  }

  function reserveFlow() {
    const root = document.documentElement;
    if (!flowReservation) {
      flowReservation = { value: root.style.getPropertyValue('min-height'), priority: root.style.getPropertyPriority('min-height') };
    }
    root.style.setProperty('min-height', `${Math.max(root.scrollHeight, window.scrollY + window.innerHeight)}px`, 'important');
    return { x: window.scrollX, y: window.scrollY };
  }

  function releaseFlow(scroll) {
    if (flowReservation) {
      const saved = flowReservation;
      flowReservation = null;
      if (saved.value) document.documentElement.style.setProperty('min-height', saved.value, saved.priority);
      else document.documentElement.style.removeProperty('min-height');
    }
    if (scroll && (window.scrollX !== scroll.x || window.scrollY !== scroll.y)) {
      window.scrollTo({ left: scroll.x, top: scroll.y, behavior: 'instant' });
    }
  }

  function guardLayout(operation) {
    let completed = false;
    try {
      const result = operation();
      completed = true;
      return result;
    } finally {
      if (!completed) {
        geometry?.finish(false);
        clearHold();
        releaseFlow();
      }
    }
  }

  // Keep the departing frame and its document-flow space intact while a mounted
  // destination is being prepared beneath the closed content wipe.
  function hold(options = {}) {
    return guardLayout(() => holdFrame(options));
  }

  function holdFrame(options) {
    if (!frame) return null;
    const from = options.from || capture();
    const contentScroll = { top: viewport.scrollTop, left: viewport.scrollLeft };
    const scroll = reserveFlow();
    geometry?.finish(false, true);
    clearHold();
    const records = [];
    [frame, stage, panel, slot, canvas].forEach((node) => rememberStyle(records, node));
    Object.assign(frame.style, {
      height: `${from.host.height}px`, minHeight: '0', flex: '0 0 auto',
      paddingTop: from.host.paddingTop, paddingRight: from.host.paddingRight,
      paddingBottom: from.host.paddingBottom, paddingLeft: from.host.paddingLeft
    });
    Object.assign(stage.style, {
      height: `${from.frame.height}px`, width: `${from.frame.width}px`, minHeight: '0', maxWidth: 'none', marginInline: '0',
      borderWidth: from.frame.borderWidth, borderColor: from.frame.borderColor, borderRadius: from.frame.radius, boxShadow: from.frame.shadow
    });
    if (from.view === 'closed' || desiredTarget?.view === 'closed') {
      Object.assign(stage.style, { position: 'absolute', gridArea: 'auto', left: `${from.frame.x - from.host.x}px`, top: `${from.frame.y - from.host.y}px`, margin: '0' });
    } else {
      stage.style.marginLeft = `${from.frame.x + (from.scroll?.x || 0) - frame.getBoundingClientRect().x - window.scrollX - parseFloat(from.host.paddingLeft || 0)}px`;
    }
    const stageBox = rect(stage);
    stage.style.transform = `translateY(${from.frame.y + (from.scroll?.y || 0) - stageBox.y - window.scrollY}px)`;
    Object.assign(panel.style, { position: 'absolute', inset: '0', display: 'block', gridArea: 'auto' });
    const origin = { x: from.frame.x + parseFloat(from.frame.borderWidth || 0), y: from.frame.y + parseFloat(from.frame.borderWidth || 0) };
    const focusedTab = from.home && document.activeElement;
    tabs.forEach((node, id) => {
      rememberStyle(records, node);
      const bounds = from.tabs.get(id);
      const keepFocus = node === focusedTab && !node.hidden && !node.inert && node.matches(':focus-visible');
      node.hidden = !bounds || ((!bounds.width || !bounds.height) && !keepFocus);
      if (node.hidden) return;
      pinBox(node, bounds, origin);
      [...node.querySelectorAll('.site-frame__tab-icon, .site-frame__tab-label')].forEach((child, index) => {
        const position = from.children?.get(id)?.[index];
        if (!position) return;
        rememberStyle(records, child);
        const icon = child.classList.contains('site-frame__tab-icon');
        Object.assign(child.style, {
          position: 'absolute', left: `${position.x}px`, top: `${position.y}px`, margin: '0', fontSize: position.fontSize,
          transform: `translate(-50%, -50%) rotate(${position.angle}deg)`,
          width: icon ? `${position.width}px` : 'max-content', height: icon ? `${position.height}px` : 'auto'
        });
      });
    });
    pinSlot(from.slot, origin);
    held = { from, records, scroll };
    frame.classList.add('site-frame--held');
    // Switching from grid to pinned geometry briefly expands the viewport and
    // clamps its scroll offset. Keep the departing content still until folded.
    viewport.scrollTop = contentScroll.top;
    viewport.scrollLeft = contentScroll.left;
    updateBoundary();
    updateLoadingPosition();
    return from;
  }

  function release(options = {}) {
    if (!frame || !desiredTarget) return Promise.resolve(false);
    const from = options.from || (held?.refreshing ? capture() : held?.from) || capture();
    clearHold();
    return transition(desiredTarget, { ...options, from });
  }

  function transition(description = current, options = {}) {
    return guardLayout(() => transitionFrame(description, options));
  }

  function collapsedTabBounds(layout, reference, id, active) {
    if (compactQuery.matches) return { x: active.x, y: active.y, width: active.width, height: 0 };
    const order = reference.audience === 'personal' ? personalOrder : professionalOrder;
    const tab = reference.tabs.get(id);
    // Professional rails are all on the left. Follow the visible placement
    // rather than assuming every category after the selection sits on the right.
    const right = !reference.compact && tab?.width > 0 && tab?.height > 0
      ? tab.x >= reference.slot.x + reference.slot.width - 1
      : order.indexOf(id) > order.indexOf(reference.category);
    const border = parseFloat(layout.frame.borderWidth || 0);
    return {
      x: right ? layout.frame.x + layout.frame.width - border : layout.frame.x + border,
      y: active.y, width: 0, height: active.height
    };
  }

  function compactStack(before, after, description) {
    if (!before.compact || !after.compact || before.audience !== 'personal' || description.audience !== 'personal' ||
      Math.abs(before.frame.width - after.frame.width) > 1 ||
      before.view === 'closed' || description.view === 'closed' ||
      !(before.home && before.view === 'overview' || description.home && description.view === 'overview') ||
      before.category === description.category && before.view === description.view) return null;
    const ids = personalOrder.filter((id) => before.tabs.get(id)?.height > 0 || after.tabs.get(id)?.height > 0);
    const endpoints = (layout) => new Map(ids.map((id) => {
      const row = layout.tabs.get(id);
      if (row?.width && row.height) return [id, row];
      return [id, { x: layout.frame.x, width: layout.frame.width, height: 0,
        y: personalOrder.indexOf(id) > personalOrder.indexOf(layout.category) ? layout.slot.y + layout.slot.height : layout.frame.y }];
    }));
    const first = endpoints(before);
    const last = endpoints(after);
    const middle = new Map();
    let top = after.frame.y + parseFloat(after.frame.borderWidth || 0);
    ids.forEach((id) => {
      const first = before.tabs.get(id);
      const last = after.tabs.get(id);
      const height = ((first?.width ? first.height : 0) + (last?.width ? last.height : 0)) / 2;
      middle.set(id, { x: after.frame.x, y: top, width: after.frame.width, height });
      top += height;
    });
    // A retarget can begin halfway through either phase. Locate its actual gap,
    // rather than assuming the previous requested category already owns it.
    const oldCategory = ids.reduce((best, id) => {
      const box = before.tabs.get(id);
      const previous = before.tabs.get(best);
      return box?.height > 0 && box.y + box.height <= before.slot.y + 1 &&
        (!previous || box.y + box.height > previous.y + previous.height) ? id : best;
    }, null) || before.category;
    const packedSlot = (id) => {
      const row = middle.get(id);
      return { x: after.frame.x, y: row ? row.y + row.height : top, width: after.frame.width, height: 0 };
    };
    return { ids, first, last, middle, closing: packedSlot(oldCategory), opening: packedSlot(description.category) };
  }

  function resolveScrollTarget(layout, requested) {
    if (!layout.compact) return null;
    const maximum = Math.max(0, document.body.getBoundingClientRect().bottom + window.scrollY - window.innerHeight);
    let target = window.scrollY;
    if (requested?.target?.isConnected) {
      const margin = parseFloat(getComputedStyle(requested.target).scrollMarginTop || 0) || 0;
      const padding = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop || 0) || 0;
      target = requested.target.getBoundingClientRect().top + window.scrollY - Math.max(requested.offset || 0, margin, padding);
    } else if (Number.isFinite(requested?.top)) target = requested.top;
    else if (requested?.category) {
      const row = layout.tabs.get(requested.category);
      if (row) target = row.y + layout.scroll.y - (requested.offset || 0);
    }
    return Math.max(0, Math.min(maximum, target));
  }

  function transitionFrame(description, options) {
    if (!frame || !description) return Promise.resolve(false);
    const before = options.from || capture();
    const scroll = reserveFlow();
    geometry?.finish(false, true);
    clearHold();
    desiredTarget = description;
    const visible = configure(description);
    // A pending mount has not established the destination's natural height.
    // Resize its rails and width while retaining the departing block size.
    const measuring = [];
    if (options.holdHeight != null) {
      rememberStyle(measuring, frame);
      rememberStyle(measuring, stage);
      frame.style.paddingTop = before.host.paddingTop;
      frame.style.paddingBottom = before.host.paddingBottom;
      stage.style.height = `${options.holdHeight}px`;
      stage.style.minHeight = '0';
    }
    const after = capture();
    restoreStyles(measuring);
    const stack = compactStack(before, after, description);
    const scrollTarget = options.holdHeight == null ? resolveScrollTarget(after, options.scroll) : null;
    const milliseconds = options.animate === false || reducedQuery.matches ? 0 :
      (typeof options.duration === 'number' ? options.duration : duration('--site-frame-geometry-duration', 320));
    if (!milliseconds || !stage.animate) {
      if (options.holdHeight != null) hold({ from: after });
      else releaseFlow(scrollTarget == null ? null : { x: scroll.x, y: scrollTarget });
      updateBoundary();
      return (geometryCompletion = Promise.resolve(true));
    }
    const records = [];
    const animations = [];
    const pin = (node, first, last, middle) => {
      rememberStyle(records, node);
      node.hidden = false;
      pinBox(node, last, { x: after.frame.x + parseFloat(after.frame.borderWidth || 0), y: after.frame.y + parseFloat(after.frame.borderWidth || 0) });
      const point = (bounds, origin) => ({
        transform: `translate(${bounds.x - origin.frame.x - parseFloat(origin.frame.borderWidth || 0) - last.x + after.frame.x + parseFloat(after.frame.borderWidth || 0)}px, ${bounds.y - origin.frame.y - parseFloat(origin.frame.borderWidth || 0) - last.y + after.frame.y + parseFloat(after.frame.borderWidth || 0)}px)`,
        width: `${bounds.width}px`, height: `${bounds.height}px`
      });
      const easing = 'cubic-bezier(.22, 1, .36, 1)';
      const keyframes = middle ? [
        { ...point(first, before), offset: 0, easing },
        { ...point(middle, after), offset: .5, easing },
        { ...point(last, after), offset: 1 }
      ] : [point(first, before), point(last, after)];
      animations.push(node.animate(keyframes, { duration: milliseconds, easing: middle ? 'linear' : easing, fill: 'both' }));
    };
    const activeTab = after.tabs.get(description.category);
    const active = activeTab?.width > 0 && activeTab?.height > 0 ? activeTab : after.slot;
    const previousTab = before.tabs.get(before.category);
    const previousActive = previousTab?.width > 0 && previousTab?.height > 0 ? previousTab : before.slot;
    const retractingRightTabs = [];
    tabs.forEach((node, id) => {
      let first = stack?.first.get(id) || before.tabs.get(id);
      if (!first || (!first.width && !first.height)) {
        first = collapsedTabBounds(before, after, id, previousActive);
      }
      const last = stack?.last.get(id) || (visible.includes(id) ? after.tabs.get(id) :
        collapsedTabBounds(after, before, id, active));
      if (!compactQuery.matches && !visible.includes(id) && first.width > 0 && first.x >= before.slot.x + before.slot.width - 1) {
        retractingRightTabs.push(node);
      }
      if (first.width || first.height || visible.includes(id)) pin(node, first, last, stack?.middle.get(id));
      const firstChildren = before.children?.get(id);
      const lastChildren = after.children?.get(id);
      if (visible.includes(id) && firstChildren && before.tabs.get(id)?.width) {
        [...node.querySelectorAll('.site-frame__tab-icon, .site-frame__tab-label')].forEach((child, index) => {
          const start = firstChildren[index];
          const end = lastChildren[index];
          if (!start || !end) return;
          const icon = child.classList.contains('site-frame__tab-icon');
          rememberStyle(records, child);
          Object.assign(child.style, {
            position: 'absolute', left: `${end.x}px`, top: `${end.y}px`, margin: '0',
            transform: `translate(-50%, -50%) rotate(${end.angle}deg)`,
            width: icon ? `${end.width}px` : 'max-content', height: icon ? `${end.height}px` : 'auto'
          });
          animations.push(child.animate([
            { left: `${start.x}px`, top: `${start.y}px`, fontSize: start.fontSize, transform: `translate(-50%, -50%) rotate(${start.angle}deg)` },
            { left: `${end.x}px`, top: `${end.y}px`, fontSize: end.fontSize, transform: `translate(-50%, -50%) rotate(${end.angle}deg)` }
          ], { duration: milliseconds, easing: 'cubic-bezier(.22, 1, .36, 1)', fill: 'both' }));
        });
      }
    });
    [frame, stage, panel, slot, canvas].forEach((node) => rememberStyle(records, node));
    // The host owns document flow; its stage owns the visible border. Animate
    // both from the same endpoints so neither can temporarily cover the footer.
    Object.assign(frame.style, {
      height: `${before.host.height}px`, minHeight: '0', flex: '0 0 auto',
      paddingTop: after.host.paddingTop, paddingBottom: after.host.paddingBottom
    });
    stage.style.height = `${before.frame.height}px`;
    stage.style.width = `${after.frame.width}px`;
    stage.style.minHeight = '0';
    stage.style.maxWidth = 'none';
    if (before.view === 'closed' || description.view === 'closed') {
      Object.assign(stage.style, { position: 'absolute', gridArea: 'auto', left: `${after.frame.x - after.host.x}px`, top: `${after.frame.y - after.host.y}px`, margin: '0' });
    } else {
      stage.style.marginInline = '0';
      stage.style.marginLeft = `${after.frame.x - frame.getBoundingClientRect().x - parseFloat(getComputedStyle(frame).paddingLeft || 0)}px`;
    }
    // The panel never retracts from the stage. Only its content slot changes,
    // leaving an uninterrupted background and border beneath crossing rails.
    Object.assign(panel.style, { position: 'absolute', inset: '0', display: 'block', gridArea: 'auto' });
    const slotStyle = getComputedStyle(slot);
    const slotInsets = { paddingTop: slotStyle.paddingTop, paddingRight: slotStyle.paddingRight,
      paddingBottom: slotStyle.paddingBottom, paddingLeft: slotStyle.paddingLeft };
    const insetLeft = parseFloat(slotStyle.paddingLeft || 0);
    const insetTop = parseFloat(slotStyle.paddingTop || 0);
    Object.assign(canvas.style, {
      position: 'absolute', left: `${insetLeft}px`, top: `${insetTop}px`,
      width: `${Math.max(0, after.slot.width - insetLeft - parseFloat(slotStyle.paddingRight || 0))}px`,
      height: `${Math.max(0, after.slot.height - insetTop - parseFloat(slotStyle.paddingBottom || 0))}px`
    });
    if (stack) {
      pinBox(slot, after.slot, { x: after.frame.x, y: after.frame.y });
      const point = (bounds, origin) => ({
        transform: `translate(${bounds.x - origin.frame.x - after.slot.x + after.frame.x}px, ${bounds.y - origin.frame.y - after.slot.y + after.frame.y}px)`,
        width: `${bounds.width}px`, height: `${bounds.height}px`
      });
      const easing = 'cubic-bezier(.22, 1, .36, 1)';
      animations.push(slot.animate([
        { ...point(before.slot, before), padding: before.slot.padding, offset: 0, easing },
        { ...point(stack.closing, after), padding: '0px', offset: .5 },
        { ...point(stack.opening, after), padding: '0px', offset: .5, easing },
        { ...point(after.slot, after), padding: after.slot.padding, offset: 1 }
      ], { duration: milliseconds, easing: 'linear', fill: 'both' }));
    }
    // Keep destination text at its measured width instead of reflowing it on
    // every frame. The outer slot clips to the space between the moving rails.
    const syncSlot = () => {
      if (description.view === 'closed') {
        pinSlot({ x: after.frame.x, y: after.frame.y, width: 0, height: 0 }, rect(panel), slotInsets);
        updateBoundary();
        return;
      }
      if (stack) {
        slot.style.setProperty('--frame-slot-border-width', getComputedStyle(slot).padding);
        updateBoundary();
        updateLoadingPosition();
        return;
      }
      const area = rect(panel);
      let left = area.x;
      let top = area.y;
      let right = area.x + area.width;
      let bottom = area.y + area.height;
      if (visible.length) {
        const boxes = visible.map((id) => rect(tabs.get(id)));
        const selected = visible.indexOf(description.category);
        const overview = description.home && description.view === 'overview';
        if (compactQuery.matches) {
          top = overview ? boxes[selected].y + boxes[selected].height : Math.max(...boxes.map((box) => box.y + box.height));
          if (overview && boxes[selected + 1]) bottom = boxes[selected + 1].y;
        } else {
          left = overview ? boxes[selected].x + boxes[selected].width : Math.max(...boxes.map((box) => box.x + box.width));
          if (overview && boxes[selected + 1]) right = boxes[selected + 1].x;
          // Let the content expand into the space the right-hand rails actually
          // release, while their left-hand counterparts retract behind the selection.
          retractingRightTabs.forEach((node) => {
            const bounds = rect(node);
            if (bounds.width > 0) right = Math.min(right, bounds.x);
          });
        }
      }
      left = Math.max(area.x, Math.min(left, area.x + area.width));
      top = Math.max(area.y, Math.min(top, area.y + area.height));
      right = Math.max(left, Math.min(right, area.x + area.width));
      bottom = Math.max(top, Math.min(bottom, area.y + area.height));
      pinSlot({ x: left, y: top, width: right - left, height: bottom - top }, area, slotInsets);
      updateBoundary();
      updateLoadingPosition();
    };
    frame.classList.add('site-frame--moving');
    const hostAnimation = frame.animate([
      { height: `${before.host.height}px` }, { height: `${after.host.height}px` }
    ], { duration: milliseconds, easing: 'cubic-bezier(.22, 1, .36, 1)', fill: 'both' });
    animations.push(hostAnimation);
    animations.push(stage.animate([{
      transform: `translate(${before.frame.x + (before.scroll?.x || 0) - after.frame.x - (after.scroll?.x || 0)}px, ${before.frame.y + (before.scroll?.y || 0) - after.frame.y - (after.scroll?.y || 0)}px)`,
      width: `${before.frame.width}px`, height: `${before.frame.height}px`, borderRadius: before.frame.radius,
      borderWidth: before.frame.borderWidth, borderColor: before.frame.borderColor, boxShadow: before.frame.shadow
    }, {
      transform: 'translate(0, 0)', width: `${after.frame.width}px`, height: `${after.frame.height}px`,
      borderRadius: after.frame.radius, borderWidth: after.frame.borderWidth, borderColor: after.frame.borderColor, boxShadow: after.frame.shadow
    }], {
      duration: milliseconds, easing: 'cubic-bezier(.22, 1, .36, 1)', fill: 'both'
    }));
    if (window.scrollX !== scroll.x || window.scrollY !== scroll.y) window.scrollTo({ left: scroll.x, top: scroll.y, behavior: 'instant' });
    syncSlot();
    const pendingHold = options.holdHeight != null ? { from: before, records: [], refreshing: true } : null;
    if (pendingHold) {
      held = pendingHold;
      frame.classList.add('site-frame--held');
    }
    return (geometryCompletion = new Promise((resolve) => {
      let timer;
      let animationFrame;
      let settled = false;
      let scrollInterrupted = false;
      const interruptScroll = (event) => {
        if (event.type === 'keydown') {
          // Leave editing, shortcuts and controls alone. Soft navigation may
          // have focused the route heading instead of the document body.
          if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey ||
              !['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' '].includes(event.key)) return;
          const target = event.target;
          if (target?.isContentEditable || (target !== document.body && target !== document.documentElement &&
              !target?.matches?.('h1, [role="heading"][aria-level="1"]'))) return;
        }
        scrollInterrupted = true;
      };
      if (scrollTarget != null) {
        window.addEventListener('touchmove', interruptScroll, { passive: true });
        window.addEventListener('wheel', interruptScroll, { passive: true });
        window.addEventListener('keydown', interruptScroll);
      }
      let openContent;
      const opening = stack ? new Promise((ready) => { openContent = ready; }) : null;
      const openingTimer = stack ? window.setTimeout(() => openContent(true), milliseconds / 2) : null;
      const finish = (completed, retainFlow = false) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        window.cancelAnimationFrame(animationFrame);
        window.clearTimeout(openingTimer);
        window.removeEventListener('touchmove', interruptScroll);
        window.removeEventListener('wheel', interruptScroll);
        window.removeEventListener('keydown', interruptScroll);
        openContent?.(completed);
        options.signal?.removeEventListener('abort', abort);
        // WebKit can clamp the document to the top as the pinned rails are
        // released. Preserve the user's new position if they took over.
        const finalScroll = scrollInterrupted ? { x: window.scrollX, y: window.scrollY }
          : completed && scrollTarget != null ? { x: scroll.x, y: scrollTarget } : null;
        const holdAfter = completed && pendingHold && held === pendingHold ? capture() : null;
        animations.forEach((animation) => animation.cancel());
        restoreStyles(records);
        frame.classList.remove('site-frame--moving');
        if (geometry?.finish === finish) geometry = null;
        if (held === pendingHold && pendingHold) clearHold();
        if (holdAfter) hold({ from: holdAfter });
        else if (!retainFlow) releaseFlow(finalScroll);
        updateBoundary();
        updateLoadingPosition();
        resolve(completed);
      };
      const tick = () => {
        if (settled) return;
        if (scrollTarget != null && !scrollInterrupted) {
          const progress = hostAnimation.effect.getComputedTiming().progress || 0;
          window.scrollTo({ left: scroll.x, top: scroll.y + (scrollTarget - scroll.y) * progress, behavior: 'instant' });
        }
        syncSlot();
        animationFrame = window.requestAnimationFrame(tick);
      };
      const abort = () => finish(false);
      geometry = { finish, target: description, opening };
      animationFrame = window.requestAnimationFrame(tick);
      Promise.all(animations.map((animation) => animation.finished)).then(() => finish(true), () => finish(false));
      timer = window.setTimeout(() => finish(true), milliseconds + 80);
      options.signal?.addEventListener('abort', abort, { once: true });
    }));
  }

  function wipe(open, options = {}) {
    if (!viewport) return Promise.resolve(true);
    if (open && current?.view === 'closed') {
      wipeMotion?.finish(false);
      viewport.inert = true;
      viewport.style.clipPath = 'inset(0% 0% 100% 0%)';
      wipeClosed = true;
      return Promise.resolve(true);
    }
    if (open && geometry?.opening && !options.geometryReady) {
      return geometry.opening.then((ready) => ready ? wipe(true, { ...options, geometryReady: true }) : false);
    }
    const first = getComputedStyle(viewport).clipPath;
    wipeMotion?.finish(false);
    wipeClosed = !open;
    const last = open ? 'inset(0% 0% 0% 0%)' : (compactQuery.matches ? 'inset(0% 0% 100% 0%)' : 'inset(0% 100% 0% 0%)');
    viewport.style.clipPath = last;
    viewport.inert = !open;
    const milliseconds = options.animate === false ? 0 : duration('--site-frame-wipe-duration', 160);
    if (!milliseconds || !viewport.animate) return Promise.resolve(true);
    const animation = viewport.animate([{ clipPath: first === 'none' ? 'inset(0% 0% 0% 0%)' : first }, { clipPath: last }], {
      duration: milliseconds, easing: 'cubic-bezier(.4, 0, .2, 1)', fill: 'both'
    });
    return new Promise((resolve) => {
      let timer;
      let settled = false;
      const finish = (completed) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        options.signal?.removeEventListener('abort', abort);
        const stopped = completed ? last : getComputedStyle(viewport).clipPath;
        animation.cancel();
        viewport.style.clipPath = stopped;
        if (wipeMotion?.finish === finish) wipeMotion = null;
        resolve(completed);
      };
      const abort = () => finish(false);
      wipeMotion = { finish };
      animation.finished.then(() => finish(true), () => finish(false));
      timer = window.setTimeout(() => finish(true), milliseconds + 80);
      options.signal?.addEventListener('abort', abort, { once: true });
    });
  }

  function setLoading(pending) {
    if (!loading) return;
    loading.hidden = !pending;
    panel.setAttribute('aria-busy', String(Boolean(pending)));
    updateLoadingPosition();
  }

  function updateLoadingPosition() {
    if (!loading || loading.hidden || !panel) return;
    // The moving content slot can briefly be below the viewport while rails
    // change orientation. The uninterrupted panel remains a visible anchor.
    const bounds = rect(panel);
    const header = document.querySelector('[data-site-shell-header]');
    const headerBottom = header ? Math.max(0, header.getBoundingClientRect().bottom) : 0;
    const screen = window.visualViewport;
    const screenLeft = screen?.offsetLeft || 0;
    const screenTop = screen?.offsetTop || 0;
    const screenRight = screenLeft + (screen?.width || window.innerWidth);
    const screenBottom = screenTop + (screen?.height || window.innerHeight);
    const top = Math.max(0, Math.max(headerBottom, screenTop) - bounds.y);
    const left = Math.max(0, screenLeft - bounds.x);
    const available = Math.max(0, Math.min(bounds.height - top, screenBottom - Math.max(bounds.y, headerBottom, screenTop) - 16));
    loading.style.top = `${top}px`;
    loading.style.left = `${left}px`;
    loading.style.width = `${Math.max(0, Math.min(bounds.width - left, screenRight - Math.max(bounds.x, screenLeft)))}px`;
    loading.style.height = `${available}px`;
  }

  function updateBoundary() {
    if (!frame || !stage) return;
    const host = rect(frame);
    const bounds = rect(stage);
    const content = rect(slot);
    const style = getComputedStyle(stage);
    const border = parseFloat(style.borderTopWidth || 0);
    frame.style.setProperty('--frame-inner-radius', `${Math.max(0, parseFloat(style.borderTopRightRadius || 0) - border)}px`);
    const rightGap = Math.max(0, bounds.x + bounds.width - border - content.x - content.width);
    const topGap = Math.max(0, content.y - bounds.y - border);
    const bottomGap = Math.max(0, bounds.y + bounds.height - border - content.y - content.height);
    // The content border stays square beside another rail, then follows the
    // rounded stage corner as that rail retracts and releases the outer edge.
    frame.style.setProperty('--frame-slot-radius-top-right', `${Math.max(0, parseFloat(style.borderTopRightRadius || 0) - border - Math.max(rightGap, topGap))}px`);
    frame.style.setProperty('--frame-slot-radius-bottom-right', `${Math.max(0, parseFloat(style.borderBottomRightRadius || 0) - border - Math.max(rightGap, bottomGap))}px`);
    const left = Math.max(host.x, bounds.x);
    const top = Math.max(host.y, bounds.y);
    const right = Math.min(host.x + host.width, bounds.x + bounds.width);
    const bottom = Math.min(host.y + host.height, bounds.y + bounds.height);
    frame.style.setProperty('--frame-clip-left', `${Math.max(0, left - host.x)}px`);
    frame.style.setProperty('--frame-clip-top', `${Math.max(0, top - host.y)}px`);
    frame.style.setProperty('--frame-clip-right', `${Math.max(0, host.x + host.width - right)}px`);
    frame.style.setProperty('--frame-clip-bottom', `${Math.max(0, host.y + host.height - bottom)}px`);
    frame.style.setProperty('--frame-clip-border-left', bounds.x < host.x - .5 ? 'var(--frame-panel-border-width, 4px)' : '0px');
    frame.style.setProperty('--frame-clip-border-top', bounds.y < host.y - .5 ? 'var(--frame-panel-border-width, 4px)' : '0px');
    frame.style.setProperty('--frame-clip-border-right', bounds.x + bounds.width > host.x + host.width + .5 ? 'var(--frame-panel-border-width, 4px)' : '0px');
    frame.style.setProperty('--frame-clip-border-bottom', bounds.y + bounds.height > host.y + host.height + .5 ? 'var(--frame-panel-border-width, 4px)' : '0px');
  }

  function updateHomeToolbar(description) {
    if (!description.home) return;
    // Integrated headers retain their real parent controls through route snapshots.
    // Older page layouts still use the separate frame toolbar.
    const back = description.view === 'library' ? description.libraryBackButtons?.get(description.category) : null;
    const toolbarBack = back?.hasAttribute?.('data-page-masthead-parent') ? null : back;
    toolbar.replaceChildren(...(toolbarBack ? [toolbarBack] : []));
    toolbar.hidden = !toolbarBack;
  }

  function syncQuestionDockPlacement() {
    if (!questionDock || !questionDockOwner) return;
    const destination = mobileDockQuery.matches ? questionDockOwner : canvas;
    if (questionDock.parentElement === destination) return;
    const focused = questionDock.contains(document.activeElement) ? document.activeElement : null;
    destination.append(questionDock);
    focused?.focus({ preventScroll: true });
  }

  function replaceRouteBody(nextBody) {
    window.ContactMap?.hide();
    // Return the desktop footer to its route before detaching so cached route
    // snapshots retain their own action.
    if (questionDock && questionDockOwner && questionDock.parentElement !== questionDockOwner) questionDockOwner.append(questionDock);
    questionDock = nextBody.querySelector('.project-question-dock');
    questionDockOwner = questionDock?.parentElement || null;
    // The loaded map stays connected while route bodies are replaced.
    [...viewport.childNodes].forEach((node) => {
      if (node !== nextBody && !node.hasAttribute?.('data-persistent-contact-map')) node.remove();
    });
    if (viewport.firstChild !== nextBody) viewport.insertBefore(nextBody, viewport.firstChild);
    syncQuestionDockPlacement();
    window.ContactMap?.refresh();
  }

  function commit(description, options = {}) {
    const initialMount = Boolean(options.original && options.animate === false && !current);
    const from = initialMount ? null : (held?.refreshing ? capture() : held?.from) || options.from || capture();
    const next = loadContent(description, Boolean(options.original));
    current = next;
    desiredTarget = next;
    body = next.body;
    if (description.homeWelcome) welcome.replaceChildren(...[...description.homeWelcome.childNodes]
      .map((node) => document.importNode(node, true)));
    replaceRouteBody(body);
    toolbar.replaceChildren(...(description.toolbar ? [...document.importNode(description.toolbar, true).childNodes] : []));
    toolbar.hidden = !description.toolbar;
    updateHomeToolbar(next);
    // The first frame has no previous geometry to animate from. Mount it
    // directly instead of measuring every rail and child twice.
    if (initialMount) {
      configure(next);
      updateBoundary();
    } else if (options.defer) prepareHeldTarget(next, from);
    else transition(next, { from, animate: options.animate !== false });
    return body;
  }

  function prepareHeldTarget(description, from) {
    return guardLayout(() => prepareHeldFrame(description, from));
  }

  function prepareHeldFrame(description, from) {
    const scroll = reserveFlow();
    geometry?.finish(false, true);
    clearHold();
    configure(description);
    const target = capture();
    hold({ from });
    const style = getComputedStyle(slot);
    Object.assign(canvas.style, {
      position: 'absolute', left: style.paddingLeft, top: style.paddingTop,
      width: `${Math.max(0, target.slot.width - parseFloat(style.paddingLeft || 0) - parseFloat(style.paddingRight || 0))}px`,
      height: `${Math.max(0, target.slot.height - parseFloat(style.paddingTop || 0) - parseFloat(style.paddingBottom || 0))}px`
    });
    if (window.scrollX !== scroll.x || window.scrollY !== scroll.y) {
      window.scrollTo({ left: scroll.x, top: scroll.y, behavior: 'instant' });
    }
  }

  function snapshot() {
    return current ? { description: current, body, toolbar: [...toolbar.childNodes] } : null;
  }

  function restore(saved, options = {}) {
    if (!saved) return;
    const from = (held?.refreshing ? capture() : held?.from) || options.from || capture();
    current = saved.description;
    desiredTarget = current;
    body = saved.body;
    if (current.homeWelcome) welcome.replaceChildren(...[...current.homeWelcome.childNodes]
      .map((node) => document.importNode(node, true)));
    replaceRouteBody(body);
    toolbar.replaceChildren(...saved.toolbar);
    toolbar.hidden = !saved.toolbar.length;
    updateHomeToolbar(current);
    if (options.defer) prepareHeldTarget(current, from);
    else transition(current, { from, animate: options.animate !== false });
    setLoading(false);
    return body;
  }

  function showHome(category, view, options = {}) {
    const closed = view === 'closed';
    if (!current?.home || (!closed && !current.items?.has(category))) return Promise.resolve(false);
    if (closed) category = '';
    const sequence = ++localSequence;
    const next = { ...current, category, view, fit: framePolicy.resolveFit(),
      manifest: { ...current.manifest, category, view } };
    desiredTarget = next;
    const mounting = Boolean(held && options.animate === false);
    if (!mounting && options.animate !== false) hold();
    const closing = options.animate === false ? Promise.resolve(true) : wipe(false);
    return closing.then(async () => {
      if (sequence !== localSequence || !current?.home) return false;
      current = next;
      const item = next.items.get(category);
      const scroller = item?.querySelector('[data-home-accordion-scroller]');
      if (scroller) [...scroller.children].forEach((child) => {
        const library = child.hasAttribute('data-home-library-view');
        child.hidden = view === 'library' ? !library : library;
        child.inert = child.hidden;
      });
      window.ContactMap?.hide();
      // Keep the current item's DOM and any user state mounted while folded.
      if (item) body.replaceChildren(...(next.heading ? [next.heading, item] : [item]));
      // Reset beneath the closed wipe so the first revealed frame is already
      // at the top. Restoring a saved offset after release produces a jump.
      viewport.scrollTop = 0;
      viewport.scrollLeft = 0;
      window.ContactMap?.refresh();
      updateHomeToolbar(next);
      if (mounting) { prepareHeldTarget(next, held.refreshing ? capture() : held.from); return true; }
      const moving = release({ animate: options.animate !== false, scroll: options.scroll });
      await Promise.all([moving, wipe(true, { animate: options.animate !== false })]);
      return sequence === localSequence;
    });
  }

  function hasFrameInteractionLayer() {
    if (document.fullscreenElement || document.pointerLockElement ||
        document.body.classList.contains('modal-open') || document.body.classList.contains('media-viewer-open') ||
        document.querySelector('dialog[open], .modal.active, .modal[data-motion-state="closing"], .nav-item.dropdown-open')) return true;
    return [...document.querySelectorAll('[aria-modal="true"], [popover], .nav-dropdown, [data-tools-account="disclosure"], [role="menu"], [role="listbox"]')]
      .some((node) => !node.closest('[hidden], [inert], [aria-hidden="true"]') &&
        node.getClientRects().length > 0 && getComputedStyle(node).visibility !== 'hidden');
  }

  function scrollFromFrameChrome(event) {
    if (event.defaultPrevented || !event.cancelable || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey ||
        !Number.isFinite(event.deltaY) || !event.deltaY || Math.abs(event.deltaX) >= Math.abs(event.deltaY) ||
        !frame?.isConnected || !viewport || current?.fit !== 'viewport' || compactQuery.matches ||
        geometry || held || wipeMotion || wipeClosed || viewport.closest('[inert], [aria-hidden="true"]')) return;
    const target = event.target?.nodeType === 1 ? event.target : event.target?.parentElement;
    // Content and embedded projects retain their native scrolling. Only the
    // fixed shell's surrounding chrome needs to forward wheel input.
    if (!target || viewport.contains(target) ||
        (target !== document.body && target !== document.documentElement && !frame.contains(target) &&
          !target.closest('[data-site-shell-header], [data-site-shell-footer]')) ||
        target.closest('[inert], input, textarea, select, [contenteditable]:not([contenteditable="false"]), [role="slider"], [role="spinbutton"]')) return;
    const maximum = viewport.scrollHeight - viewport.clientHeight;
    if (maximum <= 1 || !/^(auto|scroll)$/.test(getComputedStyle(viewport).overflowY) || hasFrameInteractionLayer()) return;
    // A toolbar or header can contain an independent scrolling area. Leave its
    // wheel behavior intact, including when it reaches its own boundary.
    for (let node = target; node && node !== document.body && node !== document.documentElement; node = node.parentElement) {
      const style = getComputedStyle(node);
      if ((node.scrollHeight > node.clientHeight + 1 && /^(auto|scroll)$/.test(style.overflowY)) ||
          (node.scrollWidth > node.clientWidth + 1 && /^(auto|scroll)$/.test(style.overflowX))) return;
    }
    const unit = event.deltaMode === 1 ? (parseFloat(getComputedStyle(viewport).lineHeight) || 16) :
      (event.deltaMode === 2 ? viewport.clientHeight : 1);
    const top = Math.max(0, Math.min(maximum, viewport.scrollTop + event.deltaY * unit));
    if (top === viewport.scrollTop) return;
    event.preventDefault();
    viewport.scrollTo({ top, behavior: 'instant' });
  }

  function adopt() {
    if (frame?.isConnected) return frame;
    const manifestNode = document.querySelector('[data-site-route-manifest]');
    let manifest = {};
    try { manifest = JSON.parse(manifestNode?.textContent || '{}'); } catch (_) {}
    // Document navigation boundaries still share the visual frame. The router
    // retains their hard lifecycle through the unchanged route manifest.
    let description;
    try { description = describe(document, manifest); } catch (_) { return null; }
    const outlet = document.querySelector('[data-site-route-content]');
    if (!outlet) return null;
    frame = make('section', 'site-frame', 'data-site-persistent-shell');
    welcome = make('main', 'site-frame__welcome');
    welcome.tabIndex = -1;
    const title = make('h1', 'site-frame__welcome-title');
    const givenName = make('span', 'site-frame__welcome-name');
    givenName.textContent = 'Daniel';
    const familyName = make('span', 'site-frame__welcome-name');
    familyName.textContent = 'Short';
    title.append(givenName, ' ', familyName);
    const summary = make('p', 'site-frame__welcome-summary');
    const config = window.getSiteAudienceConfig?.('personal')?.welcome;
    summary.textContent = config?.summary || 'I build tools, explore data, and make games.';
    const browse = make('a', 'site-frame__welcome-browse');
    browse.href = window.getSiteAudienceConfig?.('personal')?.portfolioPath || '/portfolio';
    browse.textContent = 'Browse all projects ';
    const arrow = make('span');
    arrow.setAttribute('aria-hidden', 'true');
    arrow.innerHTML = '<svg class="site-direction-arrow" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false"><path d="M2.5 9h10V4l9 8-9 8v-5h-10z"></path></svg>';
    browse.append(arrow);
    const actions = make('div', 'site-frame__welcome-actions');
    actions.append(browse);
    if (config?.reportingLink?.href && config.reportingLink.label) {
      const report = make('a', 'site-frame__welcome-report');
      report.href = config.reportingLink.href;
      report.textContent = config.reportingLink.label;
      actions.append(report);
    }
    welcome.append(title, summary, actions);
    stage = make('div', 'site-frame__stage', 'data-site-frame-stage');
    panel = make('div', 'site-frame__panel', 'data-site-route-panel');
    slot = make('div', 'site-frame__slot', 'data-site-frame-slot');
    canvas = make('div', 'site-frame__slot-content', 'data-site-frame-slot-content');
    toolbar = make('div', 'personal-accordion__toolbar site-frame__toolbar', 'data-site-route-toolbar');
    viewport = make('div', 'site-frame__viewport', 'data-site-frame-viewport');
    loading = make('div', 'site-frame__loading', 'data-site-frame-loading');
    loading.setAttribute('role', 'status');
    loading.setAttribute('aria-label', 'Loading page');
    loading.hidden = true;
    loading.append(make('span', 'site-frame__loading-bar'));
    canvas.append(toolbar, viewport);
    slot.append(canvas);
    panel.append(slot, loading);
    stage.append(panel);
    frame.append(welcome, stage);
    description.tabSources.forEach((source) => ensureTab(source.dataset.siteTab || source.dataset.homeAccordionTrigger, source));
    outlet.before(frame);
    commit(description, { original: true, animate: false });
    outlet.remove();
    lastWidth = frame.clientWidth;
    return frame;
  }

  function refresh() {
    syncQuestionDockPlacement();
    updateBoundary();
    updateLoadingPosition();
    if (!frame || !current || resizeFrame) return;
    resizeFrame = window.requestAnimationFrame(() => {
      resizeFrame = 0;
      // Browser toolbar and keyboard resizes can happen while reading. The
      // compact layout already reflows in page coordinates without a hold.
      if (compactQuery.matches && frame.dataset.frameCompact === 'true' &&
          current === desiredTarget && !held && !geometry && !wipeMotion) {
        configure(current);
        updateBoundary();
        return;
      }
      const from = capture();
      if (held) {
        // Rotation can happen during an asynchronous mount. Retarget the held
        // frame without exposing its content, then keep holding its new shape.
        transition(desiredTarget || current, { from, holdHeight: from.frame.height });
        return;
      }
      transition(desiredTarget || current, { from });
    });
  }
  window.SiteFrame = Object.freeze({
    adopt, describe, capture, transition, wipe, commit, snapshot, restore, showHome, setLoading, refresh, hold, release,
    root: () => frame,
    outlet: () => body,
    viewport: () => viewport,
    homeState: () => current?.home ? current : null,
    current: () => current,
    whenSettled: () => geometryCompletion,
    tabs: () => tabs,
    cancel: () => { localSequence += 1; geometry?.finish(false); clearHold(); releaseFlow(); wipeMotion?.finish(false); },
    finish: () => { geometry?.finish(true); wipeMotion?.finish(true); }
  });
  adopt();
  document.addEventListener('wheel', scrollFromFrameChrome, { passive: false });
  window.addEventListener('resize', refresh, { passive: true });
  window.addEventListener('scroll', updateLoadingPosition, { passive: true });
  window.visualViewport?.addEventListener('resize', refresh, { passive: true });
  window.visualViewport?.addEventListener('scroll', updateLoadingPosition, { passive: true });
  compactQuery.addEventListener?.('change', refresh);
  mobileDockQuery.addEventListener?.('change', refresh);
  reducedQuery.addEventListener?.('change', () => {
    geometry?.finish(true);
    wipeMotion?.finish(true);
    if (held && reducedQuery.matches) refresh();
  });
  if (typeof ResizeObserver === 'function' && frame) {
    new ResizeObserver(() => {
      if (frame.clientWidth !== lastWidth) { lastWidth = frame.clientWidth; refresh(); }
    }).observe(frame);
  }
})();
