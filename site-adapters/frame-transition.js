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
