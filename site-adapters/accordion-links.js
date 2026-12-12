  function handleLocationChange() {
    if (!libraryIds.has('tools') && restoreToolsDirectory()) return;
    const currentHref = window.location.href;
    const currentPath = window.location.pathname.replace(/\/index\.html$/i, '/').replace(/\/+$/, '') || '/';
    if (currentPath !== '/' && !Object.values(LIBRARY_ROUTES).includes(currentPath)) return;
    if (viewTransitionLocked) {
      queuedLocationHref = currentHref;
      queuedLocationState = window.history?.state || null;
      return;
    }
    if (currentHref === lastHandledLocationHref) return;
    lastHandledLocationHref = currentHref;
    const nextLibraryCategory = libraryCategoryFromLocation();
    const nextLibraryMode = Boolean(nextLibraryCategory);
    const hashPanel = panelIdFromHash();
    if (!nextLibraryMode && window.location.hash && !hashPanel) return;
    const nextPanel = nextLibraryCategory || hashPanel || defaultPanel;
    const modeChanged = nextLibraryMode !== isLibraryMode;
    const panelChanged = nextPanel !== activeId;
    if (modeChanged || panelChanged) {
      saveScrollPosition(activeId, isLibraryMode);
      saveDocumentScrollPosition(activeId, isLibraryMode);
    }
    if (nextPanel !== activeId) {
      selectPanel(nextPanel, { updateHistory: false, reveal: !nextLibraryMode });
    }
    const restoreLocationState = () => {
      restoreScrollPosition(nextPanel, nextLibraryMode, true);
      restoreDocumentScrollPosition(nextPanel, nextLibraryMode, nextLibraryMode ? 0 : null, true);
      if (modeChanged) {
        if (nextLibraryMode) focusLibraryHeading(nextPanel);
        else focusOverviewReturn(nextPanel);
      }
      if (nextLibraryMode) updateLocation(nextPanel, 'replace', true);
      if (!nextLibraryMode && hashPanel) normalizePanelHash(hashPanel);
      else if (!nextLibraryMode && !window.location.hash) updateLocation(nextPanel, 'replace', false);
      notifyRouteComplete();
    };
    applyLibraryMode(nextLibraryMode, {
      animate: modeChanged,
      afterApply: modeChanged ? restoreLocationState : null
    });
    if (!modeChanged) restoreLocationState();
  }

  window.addEventListener('hashchange', handleLocationChange);
  window.addEventListener('popstate', handleLocationChange);
