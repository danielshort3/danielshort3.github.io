  function listenForMediaChange(query, listener) {
    if (typeof query.addEventListener === 'function') {
      query.addEventListener('change', listener);
    } else if (typeof query.addListener === 'function') {
      query.addListener(listener);
    }
  }

  listenForMediaChange(railLayoutQuery, settleClosingPanels);
  listenForMediaChange(reducedMotionQuery, () => {
    settleClosingPanels();
    if (reducedMotionQuery.matches) clearViewTransitionState({ completePending: true });
  });
  window.addEventListener('resize', scheduleScrollerTabStopUpdate);
  root.addEventListener('load', scheduleScrollerTabStopUpdate, true);
  if (typeof window.ResizeObserver === 'function') {
    const scrollerResizeObserver = new window.ResizeObserver(scheduleScrollerTabStopUpdate);
    ids.forEach((id) => {
      panelScrollRegions(id).forEach((region) => scrollerResizeObserver.observe(region));
    });
  }

  if (!libraryIds.has('tools') && restoreToolsDirectory()) return;
  const initialLibraryCategory = libraryCategoryFromLocation();
  const initialLibraryMode = Boolean(initialLibraryCategory);
  const initialHashPanel = panelIdFromHash();
  const initialPanel = initialLibraryCategory || initialHashPanel || defaultPanel;
  activeId = initialPanel;
  root.dataset.activePanel = initialPanel;
  ids.forEach((id) => panelScrollRegions(id).forEach((region) => region.removeAttribute('tabindex')));
  applyPanelState(initialPanel);
  applyLibraryMode(initialLibraryMode, { animate: false, force: true });
  if (initialLibraryMode) {
    updateLocation(initialPanel, 'replace', true);
  } else if (initialHashPanel) {
    normalizePanelHash(initialHashPanel);
    revealPanelTrigger(initialHashPanel);
  } else if (!window.location.hash) {
    updateLocation(initialPanel, 'replace', false);
  }
  root.dataset.enhanced = 'true';
})();
