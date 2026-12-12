/* @site-config:accordion-shell */

  function scrollPositionKey(id, libraryMode = isLibraryMode) {
    return `${libraryMode ? 'library' : 'overview'}:${id}`;
  }

  function panelScrollTarget(id) {
    if (railLayoutQuery.matches && id === 'about') {
      return timelineScrollerById.get(id) || scrollerById.get(id);
    }
    return scrollerById.get(id);
  }

  function panelScrollRegions(id) {
    return [scrollerById.get(id), timelineScrollerById.get(id)].filter(Boolean);
  }

  function saveScrollPosition(id, libraryMode = isLibraryMode) {
    if (!railLayoutQuery.matches || !id) return;
    const scroller = panelScrollTarget(id);
    if (scroller) scrollPositions.set(scrollPositionKey(id, libraryMode), scroller.scrollTop);
  }

  function restoreScrollPosition(id, libraryMode = isLibraryMode, immediate = false) {
    if (!railLayoutQuery.matches || !id) return;
    const restore = () => {
      const scroller = panelScrollTarget(id);
      if (scroller) scroller.scrollTop = scrollPositions.get(scrollPositionKey(id, libraryMode)) || 0;
      scheduleScrollerTabStopUpdate();
    };
    if (immediate) restore();
    else window.requestAnimationFrame(restore);
  }

  function saveDocumentScrollPosition(id, libraryMode = isLibraryMode) {
    if (railLayoutQuery.matches || !id) return;
    documentScrollPositions.set(scrollPositionKey(id, libraryMode), window.scrollY);
  }

  function restoreDocumentScrollPosition(id, libraryMode = isLibraryMode, fallback = null, immediate = false) {
    if (railLayoutQuery.matches || !id) return;
    const key = scrollPositionKey(id, libraryMode);
    const hasSavedPosition = documentScrollPositions.has(key);
    if (!hasSavedPosition && fallback === null) return;
    const top = hasSavedPosition ? documentScrollPositions.get(key) : fallback;
    const restore = () => {
      window.scrollTo({ top: Math.max(0, Number(top) || 0), behavior: 'auto' });
    };
    if (immediate) restore();
    else window.requestAnimationFrame(restore);
  }

  function canonicalPanelHash(id) {
    return `#${encodeURIComponent(id)}`;
  }

/* @site-config:accordion-location */

  function updateLibraryViewVisibility() {
    libraryViewById.forEach((view, id) => {
      const visible = isLibraryMode && id === activeId;
      if (visible) {
        renderLibrary(id);
        view.hidden = false;
        view.removeAttribute('inert');
        view.removeAttribute('aria-hidden');
      } else {
        view.hidden = true;
        view.setAttribute('inert', '');
        view.setAttribute('aria-hidden', 'true');
      }
    });
    libraryOpenButtons.forEach((button) => {
      const id = String(button.dataset.homeLibraryOpen || '');
      button.setAttribute('aria-expanded', String(isLibraryMode && activeId === id));
    });
  }

  function updateScrollerTabStops() {
    scrollerTabStopFrame = 0;
    scrollerById.forEach((scroller, id) => {
      const timelineScroller = timelineScrollerById.get(id);
      panelScrollRegions(id).forEach((region) => region.removeAttribute('tabindex'));
      if (id !== activeId || panelById.get(id)?.hidden) return;

      const scrollTarget = railLayoutQuery.matches
        ? panelScrollTarget(id)
        : timelineScroller;
      if (!scrollTarget) return;
      const independentlyScrollable = railLayoutQuery.matches
        ? scrollTarget.scrollHeight > scrollTarget.clientHeight + 1
        : scrollTarget.scrollWidth > scrollTarget.clientWidth + 1;
      if (independentlyScrollable) {
        scrollTarget.setAttribute('tabindex', '0');
      }
    });
  }

  function scheduleScrollerTabStopUpdate() {
    if (scrollerTabStopFrame) window.cancelAnimationFrame(scrollerTabStopFrame);
    scrollerTabStopFrame = window.requestAnimationFrame(updateScrollerTabStops);
  }

  function finishClosingPanel(id) {
    const item = itemById.get(id);
    const panel = panelById.get(id);
    if (!item || !panel || item.classList.contains('is-active')) return;
    panel.hidden = true;
    item.classList.remove('is-closing');
    closeTimers.delete(id);
  }

  function clearCloseTimer(id) {
    const timer = closeTimers.get(id);
    if (timer) window.clearTimeout(timer);
    closeTimers.delete(id);
  }

  function updateTriggerState(trigger, selected) {
    if (!trigger) return;
    const triggerId = String(trigger.dataset.homeAccordionTrigger || '');
    trigger.setAttribute('aria-expanded', String(selected));
    if (selected && triggerId === defaultPanel && !isLibraryMode) {
      trigger.setAttribute('aria-disabled', 'true');
    } else {
      trigger.removeAttribute('aria-disabled');
    }
    trigger.removeAttribute('aria-current');
  }

  function applyPanelState(id, options = {}) {
    const previousId = options.previousId || '';
    const animateOutgoing = options.animateOutgoing === true;
    const animateIncoming = options.animateIncoming === true && !reducedMotionQuery.matches;
    const compactMotion = !railLayoutQuery.matches && !isLibraryMode && Boolean(window.SiteMotion?.height);
    items.forEach((item) => {
      const itemId = String(item.dataset.homeAccordionItem || '');
      const selected = itemId === id;
      const trigger = triggerById.get(itemId);
      const panel = panelById.get(itemId);
      clearCloseTimer(itemId);
      item.classList.toggle('is-active', selected);
      item.classList.toggle('is-activating', selected && animateIncoming);
      updateTriggerState(trigger, selected);
      if (!panel) return;
      if (selected) {
        item.classList.remove('is-closing');
        panel.removeAttribute('inert');
        panel.removeAttribute('aria-hidden');
        if (compactMotion && animateIncoming) {
          panelMotions.set(itemId, window.SiteMotion.height(panel, true, { duration: '--motion-slow' }));
        } else {
          window.SiteMotion?.finish(panel);
          panel.hidden = false;
        }
        return;
      }

      panel.setAttribute('inert', '');
      panel.setAttribute('aria-hidden', 'true');
      const animateClose = animateOutgoing && !panel.hidden &&
        !isLibraryMode &&
        !reducedMotionQuery.matches;
      if (animateClose && compactMotion) {
        item.classList.add('is-closing');
        panelMotions.set(itemId, window.SiteMotion.height(panel, false, {
          duration: '--motion-slow',
          onFinish: () => {
            if (activeId !== itemId) item.classList.remove('is-closing');
          }
        }));
      } else if (animateClose && itemId === previousId && railLayoutQuery.matches) {
        item.classList.add('is-closing');
        closeTimers.set(itemId, window.setTimeout(() => {
          finishClosingPanel(itemId);
        }, window.SiteMotion?.duration(root, '--home-panel-motion', PANEL_TRANSITION_MS) ?? PANEL_TRANSITION_MS));
      } else {
        window.SiteMotion?.finish(panel);
        panel.hidden = true;
        item.classList.remove('is-closing');
      }
    });
    updateLibraryViewVisibility();
    activateContactMap(itemById.get(id));
    scheduleScrollerTabStopUpdate();
  }

  function getVisibleHeaderBottom() {
    return Math.max(0, ...[...document.querySelectorAll('.mobile-site-masthead, #combined-header-nav .nav')]
      .map((header) => header.getBoundingClientRect())
      .filter((rect) => rect.height > 0)
      .map((rect) => rect.bottom));
  }

  function revealPanelTrigger(id) {
    if (railLayoutQuery.matches || isLibraryMode || !id) return;
    Promise.resolve(panelMotions.get(id)).then(() => {
      if (activeId !== id || railLayoutQuery.matches || isLibraryMode) return;
      window.requestAnimationFrame(() => {
        if (activeId !== id) return;
        const trigger = triggerById.get(id);
        if (!trigger) return;
        // Explicit coordinates use the visible header once, without combining
        // the document's scroll padding with a rail's anchor scroll margin.
        const top = window.scrollY + trigger.getBoundingClientRect().top - getVisibleHeaderBottom();
        window.scrollTo({
          top: Math.max(0, top),
          behavior: reducedMotionQuery.matches ? 'auto' : 'smooth'
        });
      });
    });
  }

  function clearViewTransitionState(options = {}) {
    if (viewTransitionTimer) window.clearTimeout(viewTransitionTimer);
    viewTransitionTimer = 0;
    if (options.completePending === true && typeof pendingViewApply === 'function') {
      pendingViewApply();
    }
    pendingViewApply = null;
    viewTransitionLocked = false;
    root.classList.remove('is-view-changing', 'is-view-leaving', 'is-view-entering');
    [document.documentElement, document.body].filter(Boolean).forEach((node) => {
      delete node.dataset.siteTransitionMode;
      delete node.dataset.siteTransitionCategory;
      delete node.dataset.siteTransitionDirection;
    });
    if (queuedLocationHref) {
      const targetHref = queuedLocationHref;
      const targetState = queuedLocationState;
      queuedLocationHref = '';
      queuedLocationState = null;
      window.requestAnimationFrame(() => {
        if (window.location.href !== targetHref && typeof window.history?.replaceState === 'function') {
          window.history.replaceState(targetState, '', targetHref);
        }
        lastHandledLocationHref = '';
        handleLocationChange();
      });
    }
  }

  function runViewTransition(apply, animate = true, direction = 'replace') {
    if (!animate || reducedMotionQuery.matches) {
      apply();
      return true;
    }
    if (viewTransitionLocked) return false;

    viewTransitionLocked = true;
    [document.documentElement, document.body].filter(Boolean).forEach((node) => {
      node.dataset.siteTransitionMode = 'personal';
      node.dataset.siteTransitionCategory = activeId;
      node.dataset.siteTransitionDirection = direction;
    });
    root.classList.add('is-view-changing');
    let applied = false;
    const applyOnce = () => {
      if (applied) return;
      applied = true;
      if (pendingViewApply === applyOnce) pendingViewApply = null;
      apply();
    };
    pendingViewApply = applyOnce;
    const exitDuration = window.SiteMotion?.duration(root, '--site-route-exit-duration', VIEW_EXIT_MS)
      ?? (compactTransitionQuery.matches ? COMPACT_VIEW_EXIT_MS : VIEW_EXIT_MS);
    const entryDuration = window.SiteMotion?.duration(root, '--site-route-enter-duration', VIEW_ENTRY_MS)
      ?? (compactTransitionQuery.matches ? COMPACT_VIEW_ENTRY_MS : VIEW_ENTRY_MS);
    root.classList.add('is-view-leaving');
    viewTransitionTimer = window.setTimeout(() => {
      viewTransitionTimer = 0;
      root.classList.remove('is-view-leaving');
      applyOnce();
      root.classList.add('is-view-entering');
      viewTransitionTimer = window.setTimeout(clearViewTransitionState, entryDuration);
    }, exitDuration);

    return true;
  }

  function applyLibraryMode(nextLibraryMode, options = {}) {
    const next = Boolean(nextLibraryMode);
    if (next === isLibraryMode && options.force !== true) {
      updateLibraryViewVisibility();
      syncDocumentMetadata(activeId, next);
      return false;
    }

    const apply = () => {
      settleClosingPanels();
      isLibraryMode = next;
      root.classList.toggle('is-library-mode', next);
      root.dataset.homeView = next ? 'library' : 'overview';
      updateLibraryViewVisibility();
      syncDocumentMetadata(activeId, next);
      updateTriggerState(triggerById.get(activeId), true);
      scheduleScrollerTabStopUpdate();
      if (typeof options.afterApply === 'function') options.afterApply();
    };

    return runViewTransition(apply, options.animate !== false, next ? 'forward' : 'back');
  }

  function selectPanel(id, options = {}) {
    if (!ids.includes(id)) return false;
    if (id === activeId) {
      updateLibraryViewVisibility();
      return false;
    }

    const previousId = activeId;
    saveScrollPosition(previousId);
    saveDocumentScrollPosition(previousId);
    activeId = id;
    root.dataset.activePanel = id;
    applyPanelState(id, {
      previousId,
      animateOutgoing: true,
      animateIncoming: true
    });

    if (options.updateHistory !== false) {
      updateLocation(id, options.historyMode || 'push');
    }
    restoreScrollPosition(id);
    restoreDocumentScrollPosition(id, isLibraryMode, isLibraryMode ? 0 : null);
    if (options.reveal !== false) revealPanelTrigger(id);

    root.dispatchEvent(new CustomEvent('home:category-change', {
      bubbles: true,
      detail: { category: id, view: isLibraryMode ? 'library' : 'overview' }
    }));
    return true;
  }

  function resolveTriggerTarget(currentId, requestedId, fallbackId) {
    if (requestedId === currentId && requestedId !== fallbackId) return fallbackId;
    return requestedId;
  }

  function focusLibraryHeading(id) {
    window.requestAnimationFrame(() => {
      libraryViewById.get(id)?.querySelector('[data-home-library-heading]')?.focus({ preventScroll: true });
    });
  }

  function focusOverviewReturn(id) {
    window.requestAnimationFrame(() => {
      const returnTarget = root.querySelector(`[data-home-library-open="${id}"]`)
        || triggerById.get(id);
      returnTarget?.focus({ preventScroll: true });
    });
  }

  function openLibrary(id) {
    if (!libraryIds.has(id)) return false;
    if (id !== activeId) selectPanel(id, { updateHistory: false, reveal: false });
    saveScrollPosition(id, false);
    saveDocumentScrollPosition(id, false);
    renderLibrary(id);
    const changed = applyLibraryMode(true, {
      afterApply: () => {
        restoreScrollPosition(id, true, true);
        restoreDocumentScrollPosition(id, true, 0, true);
        focusLibraryHeading(id);
        if (!queuedLocationHref) {
          updateLocation(id, 'push', true);
          root.dispatchEvent(new CustomEvent('home:library-change', {
            bubbles: true,
            detail: { category: id, expanded: true }
          }));
        }
      }
    });
    return changed;
  }

  function closeLibrary(options = {}) {
    if (!isLibraryMode) return false;
    const closingId = activeId;
    saveScrollPosition(closingId, true);
    saveDocumentScrollPosition(closingId, true);
    const changed = applyLibraryMode(false, {
      afterApply: () => {
        restoreScrollPosition(closingId, false, true);
        restoreDocumentScrollPosition(closingId, false, 0, true);
        if (options.restoreFocus !== false) focusOverviewReturn(closingId);
        if (!queuedLocationHref) {
          updateLocation(closingId, options.historyMode || 'push', false);
          root.dispatchEvent(new CustomEvent('home:library-change', {
            bubbles: true,
            detail: { category: closingId, expanded: false }
          }));
          root.dispatchEvent(new CustomEvent('home:category-change', {
            bubbles: true,
            detail: { category: closingId, view: 'overview' }
          }));
        }
      }
    });
    return changed;
  }

  function activatePanelTrigger(id) {
    if (!ids.includes(id)) return false;
    if (isLibraryMode && id === activeId) {
      return closeLibrary({ restoreFocus: false });
    }
    const isCondensing = id === activeId && id !== defaultPanel;
    const nextId = resolveTriggerTarget(activeId, id, defaultPanel);
    const changed = selectPanel(nextId);
    if (changed && isCondensing) {
      window.requestAnimationFrame(() => {
        triggerById.get(defaultPanel)?.focus({ preventScroll: true });
      });
    }
    return changed;
  }

  function focusRelativeTrigger(current, direction) {
    if (isLibraryMode) {
      triggerById.get(activeId)?.focus();
      return;
    }
    const index = triggers.indexOf(current);
    if (index < 0) return;
    const nextIndex = (index + direction + triggers.length) % triggers.length;
    triggers[nextIndex]?.focus();
  }

  triggers.forEach((trigger) => {
    trigger.addEventListener('click', () => {
      activatePanelTrigger(String(trigger.dataset.homeAccordionTrigger || ''));
    });

    trigger.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowDown' || event.key === 'ArrowRight') {
        event.preventDefault();
        focusRelativeTrigger(trigger, 1);
      } else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') {
        event.preventDefault();
        focusRelativeTrigger(trigger, -1);
      } else if (event.key === 'Home') {
        event.preventDefault();
        (isLibraryMode ? triggerById.get(activeId) : triggers[0])?.focus();
      } else if (event.key === 'End') {
        event.preventDefault();
        (isLibraryMode ? triggerById.get(activeId) : triggers[triggers.length - 1])?.focus();
      } else if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        activatePanelTrigger(String(trigger.dataset.homeAccordionTrigger || ''));
      }
    });
  });

  libraryOpenButtons.forEach((control) => {
    control.addEventListener('click', (event) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      if (typeof event.button === 'number' && event.button !== 0) return;
      event.preventDefault();
      openLibrary(String(control.dataset.homeLibraryOpen || ''));
    });
  });

  libraryCloseButtons.forEach((button) => {
    button.addEventListener('click', () => closeLibrary());
  });

/* @site-config:accordion-links */

  const settleClosingPanels = () => {
    ids.forEach((id) => {
      clearCloseTimer(id);
      const panel = panelById.get(id);
      if (panel) {
        window.SiteMotion?.finish(panel);
        panel.hidden = id !== activeId;
      }
      panelMotions.delete(id);
      finishClosingPanel(id);
    });
    scheduleScrollerTabStopUpdate();
  };

/* @site-config:accordion-init */
