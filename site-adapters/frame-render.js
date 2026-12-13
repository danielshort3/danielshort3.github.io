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
