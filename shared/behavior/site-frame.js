/* @site-config:frame-geometry */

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
/* @site-config:frame-focus */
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

/* @site-config:frame-transition */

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

/* @site-config:frame-render */
