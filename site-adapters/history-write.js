  function pushRouteHistory(url, manifest, targetState = null) {
    // Back followed by a push discards Forward. A veto needs the distance
    // between surviving entries, even after several branches.
    const nextIndex = committedHistoryIndex + 1;
    const captured = targetState && typeof targetState === 'object' ? targetState : {};
    const capturedState = { ...captured };
    delete capturedState.siteRouteProvisional;
    if (manifest.id !== 'tools:search') delete capturedState.siteSearch;
    if (manifest.id !== 'home') {
      delete capturedState.homePanel;
      delete capturedState.homeView;
      delete capturedState.personalCategory;
      delete capturedState.personalView;
    }
    window.history.pushState({
      ...capturedState,
      siteRoute: {
        ...(captured.siteRoute || {}),
        category: manifest.category,
        id: manifest.id,
        index: nextIndex,
        scroll: { panelLeft: 0, panelTop: 0, windowX: 0, windowY: 0 },
        url: url.href,
        view: manifest.view
      }
    }, '', url.href);
    committedHistoryIndex = nextIndex;
    committedHistoryState = window.history.state;
    committedUrl = url.href;
  }

  function beginProvisionalHistory(url, siteSearch) {
    const previousUrl = window.location.href;
    const previousState = window.history.state;
    const nextState = { ...previousState, siteRouteProvisional: true };
    delete nextState.siteSearch;
    if (siteSearch) nextState.siteSearch = siteSearch;
    window.history.replaceState(nextState, '', url.href);
    return {
      active: true,
      previousState,
      previousUrl
    };
  }
