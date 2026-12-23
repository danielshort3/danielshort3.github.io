  function focusGuard(keyboardOnly = false) {
    const eligible = !keyboardOnly || keyboardInput;
    const sequence = inputSequence;
    const origin = document.activeElement;
    return () => eligible && sequence === inputSequence &&
      (document.activeElement === origin || document.activeElement === document.body);
  }

  function focusRouteHeading(navigationType, historyState, homeKeyboard = false) {

    if (navigationType === 'pop') {
      const returnFocus = String(historyState?.siteRoute?.returnFocus || '');
      if (returnFocus) {
        const target = document.getElementById(returnFocus) ||
          document.querySelector(`[data-site-route-focus-key="${cssEscape(returnFocus)}"]`);
        if (target && !target.closest('[hidden], [inert], [aria-hidden="true"]') &&
            !(homeKeyboard && target.matches('.site-frame__tab[aria-expanded="false"]'))) {
          target.focus({ preventScroll: true });
          return;
        }
      }
    }
    if (homeKeyboard) {
      const home = window.SiteFrame.homeState();
      const tab = home && window.SiteFrame.tabs().get(home.category || 'about');
      if (tab && !tab.closest('[hidden], [inert], [aria-hidden="true"]')) {
        tab.focus({ preventScroll: true });
        return;
      }
    }
    const heading = window.SiteFrame?.current()?.view === 'closed'
      ? document.querySelector('.site-frame__welcome-title')
      : getRouteOutlet(document)?.querySelector('h1, [role="heading"][aria-level="1"]');
    if (!heading) return;
    if (!heading.matches('a[href], button, input, select, textarea, [tabindex]')) {
      heading.setAttribute('tabindex', '-1');
      heading.addEventListener('blur', () => heading.removeAttribute('tabindex'), { once: true });
    }
    heading.focus({ preventScroll: true });
  }

  function announce(message) {
    let status = document.querySelector('[data-site-route-announcer], [data-site-route-status]');
    if (!status) {
      status = document.createElement('div');
      status.className = 'site-route-status';
      status.dataset.siteRouteAnnouncer = 'true';
      status.setAttribute('role', 'status');
      status.setAttribute('aria-live', 'polite');
      document.body.appendChild(status);
    }
    status.textContent = '';
    window.requestAnimationFrame(() => { status.textContent = message; });
  }

  function getProgressElement() {
    const panel = document.querySelector('[data-site-route-panel], .personal-accordion__panel, .home-accordion__item.is-active .home-accordion__panel');
    let progress = document.querySelector('[data-site-route-progress]');
    if (progress) {
      if (panel && progress.parentElement !== panel) panel.prepend(progress);
      return progress;
    }
    if (!panel) return null;
    progress = document.createElement('div');
    progress.className = 'site-route-progress';
    progress.dataset.siteRouteProgress = 'true';
    progress.setAttribute('aria-hidden', 'true');
    progress.hidden = true;
    panel.prepend(progress);
    return progress;
  }

  function beginNavigationUi(trigger) {
    const outlet = getRouteOutlet(document);
    const previousBusy = trigger?.getAttribute?.('aria-busy');
    outlet?.setAttribute('aria-busy', 'true');
    trigger?.setAttribute?.('aria-busy', 'true');
    return () => {
      document.documentElement.classList.remove('site-route-is-loading');
      getRouteOutlet(document)?.removeAttribute('aria-busy');
      if (trigger) {
        if (previousBusy == null) trigger.removeAttribute('aria-busy');
        else trigger.setAttribute('aria-busy', previousBusy);
      }
    };
  }

  function clearRouteError() {
    document.querySelector('[data-site-route-error]')?.remove();
  }

  function showOfflineError(url, { hardRetry = false, reloadRequired = false, siteSearch } = {}) {
    clearRouteError();
    const outlet = getRouteOutlet(document);
    if (!outlet) return;
    const error = document.createElement('div');
    error.className = 'site-route-error';
    error.dataset.siteRouteError = 'true';
    error.setAttribute('role', 'status');
    const message = document.createElement('span');
    message.textContent = reloadRequired ? 'The site has been updated. Reload to open this page.' :
      (navigator.onLine === false ? 'This page is not available offline yet.' : 'This page could not be loaded. Please try again.');
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.className = 'site-route-error__retry';
    retry.textContent = reloadRequired ? 'Reload' : 'Retry';
    if (reloadRequired) retry.dataset.siteRouteReload = 'true';
    retry.addEventListener('click', async () => {
      if (reloadRequired) {
        if (retry.disabled) return;
        const sequence = navigationSequence;
        retry.disabled = true;
        try {
          const allowed = await window.SiteRoutes?.beforeLeave({ navigationType: 'reload', reason: 'site-update', url });
          // A save/confirmation can outlive this prompt or another navigation.
          if (allowed !== false && error.isConnected && sequence === navigationSequence) hardNavigate(url, siteSearch);
        } catch (_) {
          message.textContent = 'Your current page is still open. Please finish saving before reloading.';
        } finally {
          retry.disabled = false;
        }
      } else if (hardRetry) hardNavigate(url, siteSearch);
      else navigate(url, { trigger: retry, siteSearch });
    });
    error.append(message, retry);
    // Closing every tab hides the outlet and makes its panel inert.
    const welcome = outlet.hidden && document.querySelector('#main.site-frame__welcome');
    if (welcome) welcome.append(error);
    else outlet.parentElement?.insertBefore(error, outlet);
    retry.focus();
  }

  function navigationDirection(previousManifest, nextManifest, navigationType) {
    if (navigationType === 'pop') return 'back';
    const depth = { closed: 0, overview: 0, library: 1, detail: 2 };
    if (!previousManifest || previousManifest.category !== nextManifest.category) return 'cross';
    if (depth[nextManifest.view] < depth[previousManifest.view]) return 'back';
    return 'forward';
  }

  function documentDestination(url, siteSearch) {
    // A fresh document cannot share a provisional entry. Its fragment stays
    // out of HTTP requests and is consumed as soon as Search mounts.
    if (!siteSearch) return url.href;
    const destination = new URL(url.href);
    destination.hash = new URLSearchParams({ 'site-search': siteSearch.query }).toString();
    return destination.href;
  }

  function hardNavigate(url, siteSearch) {
    window.location.assign(documentDestination(url, siteSearch));
  }

  async function navigate(urlLike, options = {}) {
    const url = urlLike instanceof URL ? urlLike : resolveUrl(urlLike);
    if (!url || documentDeparture) return false;
    if (!isDocumentLikeUrl(url) || !getPersonalRouteIntent(url) || isHardBoundary(url) || !isCurrentRouteSoft()) {
      if (crossesDocumentPanel(url)) return navigateDocumentPanel(url, options.trigger, options.siteSearch);
      hardNavigate(url, options.siteSearch);
      return false;
    }

    const targetKey = `${normalizeRouteUrl(url)}${url.hash}`;
    if (activeNavigation?.key === targetKey && options.navigationType !== 'pop' && !options.siteSearch) return activeNavigation.promise;
    const preceding = activeNavigation;
    const precedingCommit = preceding?.committed ? preceding.promise : preceding?.precedingCommit;
    preceding?.controller.abort(makeAbortError());

    const controller = new AbortController();
    const sequence = ++navigationSequence;
    const finishUi = beginNavigationUi(options.trigger);
    let previousManifest = readRouteManifest(document, resolveUrl(window.location.href), { strict: false });
    const returnFocus = getReturnFocusId(options.trigger);
    const navigationType = options.navigationType || 'push';
    const previousUrl = committedUrl;
    const homepageHistoryIntent = navigationType === 'pop'
      ? getHomepageHistoryIntent(options.historyState)
      : null;
    const documentUrl = homepageHistoryIntent ? resolveUrl('/', url.href) :
      (navigationType === 'pop' && options.historyState?.siteRoute?.requestUrl ? resolveUrl(options.historyState.siteRoute.requestUrl) : url);
    const arrivingHome = normalizePathname(documentUrl.pathname) === '/' ? { tabs: [] } : null;
    const canFocusHome = arrivingHome && focusGuard();
    const restoreHomeTab = arrivingHome && navigationType === 'pop' && keyboardInput;
    clearRouteError();
    dispatch(NAVIGATION_EVENT, { href: url.href, navigationType });

    const operation = (async () => {
      let addedStyles = [];
      let committed = false;
      let provisionalHistory = null;
      let unmounted = false;
      let savedFrame = null;
      let savedDocument = null;
      let mountLoadingTimer;
      const frame = window.SiteFrame;
      const runtime = window.SiteRoutes;
      try {
        let ready = false;
        const routePromise = prepareRoute(documentUrl, { signal: controller.signal }).then((route) => { ready = true; return route; });
        routePromise.catch(() => {});
        const metadataPromise = homepageHistoryIntent && normalizeRouteUrl(documentUrl) !== normalizeRouteUrl(url)
          ? prepareRoute(url, { signal: controller.signal })
          : routePromise;
        metadataPromise.catch(() => {});
        // A cancelled mount cleans up before the next controller can own the body.
        if (precedingCommit) await precedingCommit.catch(() => false);
        throwIfAborted(controller.signal);
        const baseline = committedSnapshot;
        if (baseline) previousManifest = baseline.manifest;
        const canLeave = await runtime.beforeLeave({ navigationType, reason: 'navigate', url });
        if (canLeave === false) {
          if (navigationType === 'pop') restoreVetoedPop(options.historyState);
          if (preceding && baseline) {
            frame.restore(baseline.frame);
            await frame.wipe(true, { signal: controller.signal });
          }
          return false;
        }
        throwIfAborted(controller.signal);
        savedFrame = baseline?.frame || frame.snapshot();
        savedDocument = baseline?.document || captureDocumentMetadata();
        if (navigationType === 'push' && getRouteOutlet(document) === savedFrame.body) saveCurrentHistory(returnFocus);
        await frame.wipe(false, { signal: controller.signal });
        throwIfAborted(controller.signal);
        if (!ready) frame.setLoading(true);
        const [route, metadataRoute] = await Promise.all([routePromise, metadataPromise]);
        requireCompatibleGeneration(route.manifest);
        requireCompatibleGeneration(metadataRoute.manifest);
        addedStyles = route.styles;
        throwIfAborted(controller.signal);
        // Brief stylesheet activation or synchronous mounting should not flash
        // a loading sweep. Longer mounts still receive feedback inside the frame.
        mountLoadingTimer = window.setTimeout(() => {
          if (!controller.signal.aborted) frame.setLoading(true);
        }, 80);
        if (activeNavigation?.sequence === sequence) activeNavigation.committed = true;
        // Capture before cleanup or route-owned body styles can change the outer box.
        const outgoingGeometry = frame.hold();
        await runtime.unmount({ navigationType, reason: 'navigate', url });
        unmounted = true;
        throwIfAborted(controller.signal);

        activatePreparedStyles(addedStyles);
        await waitForStylesheetActivation(addedStyles, controller.signal);
        throwIfAborted(controller.signal);
        const outlet = replaceRouteContent(route, metadataRoute.document, { from: outgoingGeometry, defer: true });
        committed = true;
        retireOldStyles(previousManifest, route.manifest);
        const routeKey = registeredRouteKey(route.manifest);
        if (!routeKey) throw new Error(`Route ${route.manifest.id} lost its lifecycle registration.`);
        if (arrivingHome) arrivingHome.mounting = true;
        else if (navigationType === 'push') provisionalHistory = beginProvisionalHistory(documentUrl, options.siteSearch);
        await runtime.mount(routeKey, {
          manifest: route.manifest,
          navigationType,
          root: outlet,
          signal: controller.signal,
          url: arrivingHome ? url : documentUrl
        });
        throwIfAborted(controller.signal);
        window.clearTimeout(mountLoadingTimer);
        const savedScroll = navigationType === 'pop' ? options.historyState?.siteRoute?.scroll : null;
        const frameOwnsWindowScroll = Boolean(window.matchMedia?.('(max-width: 959px), (max-height: 619px)').matches);
        frame.release(frameOwnsWindowScroll ? { scroll: getFrameScrollIntent(savedScroll, url) } : {});

        const initialHome = arrivingHome?.initial;
        const displayUrl = arrivingHome ? (navigationType === 'push' && initialHome ? initialHome.url : url) :
          resolveUrl(window.location.href) || url;
        const mountedHome = arrivingHome && frame.homeState();
        const mountedManifest = mountedHome ? { ...route.manifest, category: mountedHome.category, view: mountedHome.view } : route.manifest;
        if (navigationType === 'push') {
          const targetState = initialHome ? { ...window.history.state, ...initialHome.state } : window.history.state;
          restoreProvisionalHistory(provisionalHistory);
          pushRouteHistory(displayUrl, mountedManifest, {
            ...targetState,
            siteRoute: { ...targetState?.siteRoute, requestUrl: documentUrl.href }
          });
          provisionalHistory = null;
        } else {
          acceptPoppedHistory(displayUrl, options.historyState);
        }
        if (arrivingHome) arrivingHome.mounting = false;
        rememberCommittedRoute();
        const historyState = navigationType === 'pop' ? options.historyState : window.history.state;
        frame.setLoading(false);
        const reveal = Promise.all([frame.wipe(true, { signal: controller.signal }), frame.whenSettled()]);
        if (arrivingHome) {
          // Once Home owns its history entry, its accordion can take over the
          // current animation without waiting for Overview to finish revealing.
          await Promise.race([reveal, new Promise(resolve => {
            arrivingHome.yieldToTab = resolve;
            if (arrivingHome.tabs.length) resolve();
          })]);
        } else await reveal;
        throwIfAborted(controller.signal);
        if (!arrivingHome?.tabs.length) restoreScroll(navigationType === 'pop' ? historyState?.siteRoute?.scroll : null, url, { window: !frameOwnsWindowScroll });
        window.requestAnimationFrame(() => {
          const railHasFocus = arrivingHome && document.activeElement?.matches('[data-home-accordion-trigger]');
          if (sequence === navigationSequence && !arrivingHome?.tabs.length && (!canFocusHome || canFocusHome()) &&
              (restoreHomeTab || !railHasFocus)) focusRouteHeading(navigationType, historyState, restoreHomeTab);
        });
        announce(`${document.title} loaded.`);
        const detail = {
          category: route.manifest.category,
          from: previousManifest?.id || '',
          id: route.manifest.id,
          navigationType,
          to: route.manifest.id,
          url: displayUrl.href,
          view: route.manifest.view
        };
        dispatch(CONTENT_EVENT, detail);
        dispatch(ROUTE_EVENT, detail);
        window.dispatchEvent(new CustomEvent('site:route-complete', {
          detail: { url: displayUrl.href, previousUrl, title: document.title, source: 'router' }
        }));
        return true;
      } catch (error) {
        window.clearTimeout(mountLoadingTimer);
        restoreProvisionalHistory(provisionalHistory);
        if (isAbortError(error) || controller.signal.aborted || sequence !== navigationSequence) return false;
        const failedKey = normalizeRouteUrl(documentUrl);
        preparedRoutes.delete(failedKey);
        preparedStyleRefs.delete(failedKey);
        routeCache.delete(failedKey);
        dispatch('site:route-navigation-error', { error, href: url.href });
        let rollbackFailed = false;
        if (savedFrame && savedDocument) {
          try {
            const rollbackManifest = readRouteManifest(document, resolveUrl(window.location.href), { strict: false });
            const active = runtime.current();
            const remount = unmounted || !active || active.root !== savedFrame.body || active.signal?.aborted;
            const rollbackGeometry = frame.hold();
            if (committed || remount) await runtime.unmount({ reason: 'rollback' });
            syncBody(savedDocument.body);
            syncHead(savedDocument);
            syncSkipLink(savedDocument);
            const restored = frame.restore(savedFrame, { from: rollbackGeometry, defer: true });
            if (previousManifest) retireOldStyles(rollbackManifest, previousManifest);
            const restoredStyles = (previousManifest?.styles || []).map(findStylesheet).filter(Boolean);
            activatePreparedStyles(restoredStyles);
            await waitForStylesheetActivation(restoredStyles);
            if (remount && previousManifest) {
              const key = registeredRouteKey(previousManifest);
              if (key) await runtime.mount(key, { root: restored, manifest: previousManifest, url: committedUrl, navigationType: 'restore' });
            }
            frame.release();
            await Promise.all([frame.wipe(true), frame.whenSettled()]);
            rememberCommittedRoute();
          } catch (rollbackError) {
            rollbackFailed = true;
            dispatch('site:route-rollback-error', { error: rollbackError, originalError: error, href: url.href });
            // A failed restore must still leave an accessible retry. A full load
            // bypasses the route controller that could not be recovered.
            try {
              await frame.release({ animate: false });
              await frame.wipe(true);
            } catch (releaseError) {
              dispatch('site:route-rollback-error', { error: releaseError, originalError: error, href: url.href, phase: 'release' });
            }
          }
        }
        if (navigationType === 'pop') restoreVetoedPop(options.historyState);
        frame.setLoading(false);
        const reloadRequired = error.code === 'SITE_ROUTE_GENERATION_MISMATCH';
        showOfflineError(url, { hardRetry: rollbackFailed, reloadRequired, siteSearch: options.siteSearch });
        announce(reloadRequired ? 'The site has been updated. Reload to open this page.' : 'The requested page could not be loaded.');
        return false;
      } finally {
        window.clearTimeout(mountLoadingTimer);
        if (activeNavigation?.sequence === sequence) {
          finishUi();
          frame.setLoading(false);
          activeNavigation = null;
        } else if (options.trigger) options.trigger.removeAttribute('aria-busy');
      }
    })();

    activeNavigation = { arrivingHome, committed: false, controller, key: targetKey, precedingCommit, promise: operation, sequence };
    const shown = await operation;
    if (shown && arrivingHome && sequence === navigationSequence) {
      // The router has released ownership. Use the normal rail handler for
      // focus, repeated activations, scrolling, animation and Back/Forward.
      for (const { tab, canFocus } of arrivingHome.tabs) {
        if (tab.isConnected) tab.dispatchEvent(new CustomEvent('home:activate-tab', {
          bubbles: true, cancelable: true, detail: { focus: canFocus() }
        }));
      }
    }
    return shown;
  }

  function captureArrivingHomeTab(event) {
    const arrival = activeNavigation?.arrivingHome;
    const keydown = event.type === 'keydown';
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey ||
        event.button > 0 || (keydown && ![' ', 'Enter'].includes(event.key))) return;
    const link = event.target?.closest?.('a[href]');
    if (!link || link.hasAttribute('download') || (link.target && link.target !== '_self')) return;
    const frame = window.SiteFrame;
    const rail = link.dataset.siteTab && frame?.tabs().get(link.dataset.siteTab) === link &&
      !link.hidden && !link.inert;
    if (keydown && event.repeat && rail) {
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    if (!arrival || (keydown && event.key !== ' ')) return;
    if (!activeNavigation.committed || !frame.homeState()) {
      // The outgoing detail's rail is already a Home link. Space should use
      // the same navigation as Enter while the incoming accordion is absent.
      if (keydown && rail && link.origin === location.origin && link.pathname === '/' &&
          link.hash === '#' + link.dataset.siteTab) {
        event.preventDefault();
        event.stopPropagation();
        link.click();
      }
      return;
    }
    if (!link.hasAttribute('data-home-accordion-trigger')) {
      if (event.type === 'click') arrival.tabs.length = 0;
      return;
    }
    // The rails can receive input before the accordion and its history entry
    // are ready. Let Home commit before applying the selected tab.
    event.preventDefault();
    if (event.type === 'keydown') event.stopPropagation();
    arrival.tabs.push({ tab: link, canFocus: focusGuard() });
    arrival.yieldToTab?.();
  }

  async function navigateDocumentPanel(url, trigger, siteSearch) {
    const frame = window.SiteFrame;
    const departure = new AbortController();
    documentDeparture = departure;
    const restore = () => {
      if (documentDeparture !== departure) return;
      departure.abort();
      documentDeparture = null;
      frame.setLoading(false);
      frame.wipe(true);
    };
    try {
      const preceding = activeNavigation;
      if (preceding) {
        preceding.controller.abort(makeAbortError());
        await preceding.promise;
      }
      const canLeave = await window.SiteRoutes?.beforeLeave({ navigationType: 'push', reason: 'navigate', url });
      if (canLeave === false) { restore(); return false; }
      saveCurrentHistory(getReturnFocusId(trigger));
      await frame.wipe(false, { signal: departure.signal });
      if (departure.signal.aborted) return false;
      const loading = setTimeout(() => frame.setLoading(true), 180);
      departure.signal.addEventListener('abort', () => clearTimeout(loading), { once: true });
      // A rejected native navigation (for example, choosing Stay in an unload
      // prompt) restores this panel. A slow successful request stays folded.
      // WebKit can leave a cross-document fragment navigation pending via
      // the Navigation API. Use the guarded location fallback for Search.
      if (window.navigation?.navigate && !siteSearch) {
        const result = window.navigation.navigate(url.href);
        result.committed.catch(restore);
        result.finished.catch(() => {});
      } else {
        window.addEventListener('beforeunload', event => {
          setTimeout(() => { if (event.defaultPrevented || event.returnValue) restore(); }, 0);
        }, { once: true, signal: departure.signal });
        hardNavigate(url, siteSearch);
      }
    } catch (error) {
      restore();
      if (!isAbortError(error)) showOfflineError(url, { hardRetry: true, siteSearch });
    }
    return false;
  }

  function schedulePrefetch(url) {
    if (!url) return;
    prefetchRoute(url);
  }

  function initHistory() {
    if ('scrollRestoration' in window.history) window.history.scrollRestoration = 'manual';
    const state = window.history.state && typeof window.history.state === 'object' ? window.history.state : {};
    committedHistoryIndex = Number(state.siteRoute?.index || 0);
    committedHistoryState = state;
    committedUrl = window.location.href;
    if (!state.siteRoute) saveCurrentHistory();
  }

  function initNavigation() {
    window.SiteFrame?.adopt();
    revealDocumentPanel();
    initHistory();
    rememberCommittedRoute();
    document.addEventListener('keydown', trackFocusInput, true);
    document.addEventListener('pointerdown', trackFocusInput, { capture: true, passive: true });
    document.addEventListener('click', captureArrivingHomeTab, true);
    document.addEventListener('keydown', captureArrivingHomeTab, true);

    document.addEventListener('click', (event) => {
      if (event.defaultPrevented || event.__contactHandled) return;
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      if (typeof event.button === 'number' && event.button !== 0) return;
      const link = event.target?.closest?.('a[href]');
      if (!link) return;
      const plain = getPlainLinkUrl(link);
      const url = plain && crossesDocumentPanel(plain) ? plain : getEligibleLinkUrl(link, plain);
      if (!url || hasBlockingInteractionLayer()) return;
      event.preventDefault();
      navigate(url, { trigger: link });
    });

    document.addEventListener('submit', (event) => {
      if (event.defaultPrevented) return;
      const form = event.target?.closest?.('form');
      if (!form || form.closest('[data-page-transition="false"]')) return;
      const submitter = event.submitter;
      const method = submitter?.getAttribute('formmethod') || form.method || 'get';
      const target = submitter?.getAttribute('formtarget') || form.target || '_self';
      if (method.toLowerCase() !== 'get' || target.toLowerCase() !== '_self') return;
      const action = resolveUrl(submitter?.getAttribute('formaction') || form.getAttribute('action') || window.location.href);
      if (!action) return;
      const fields = new URLSearchParams(new FormData(form, submitter));
      const options = { trigger: submitter || form };
      // Search uses a local index. Only non-query fields belong on the request.
      if (action.origin === window.location.origin && normalizePathname(action.pathname) === '/search' &&
          fields.has('q') && form.matches('.nav-search, .mobile-site-masthead__search')) {
        options.siteSearch = { query: fields.get('q'), category: 'All' };
        fields.delete('q');
      }
      action.search = fields.toString();
      if (!options.siteSearch && !crossesDocumentPanel(action) && (form.closest('[data-navigation="hard"]') ||
        !isDocumentLikeUrl(action) || !getPersonalRouteIntent(action) || !isCurrentRouteSoft())) return;
      event.preventDefault();
      navigate(action, options);
    });

    const prefetchFromEvent = (event) => {
      const link = event.target?.closest?.('a[href]');
      const url = getEligibleLinkUrl(link);
      if (url) schedulePrefetch(url);
    };
    document.addEventListener('pointerover', prefetchFromEvent, { passive: true });
    document.addEventListener('focusin', prefetchFromEvent);
    document.addEventListener('pointerdown', (event) => {
      const link = event.target?.closest?.('a[href]');
      const url = getEligibleLinkUrl(link);
      if (url) prefetchRoute(url);
    }, { passive: true });

    window.addEventListener('popstate', (event) => {
      if (activeNavigation?.arrivingHome) activeNavigation.arrivingHome.tabs.length = 0;
      if (restoringVetoedPop) {
        restoringVetoedPop = false;
        committedHistoryIndex = Number(event.state?.siteRoute?.index ?? committedHistoryIndex);
        committedHistoryState = event.state || committedHistoryState;
        committedUrl = window.location.href;
        return;
      }
      const url = resolveUrl(window.location.href);
      if (!url || !getPersonalRouteIntent(url) || isHardBoundary(url) || !isCurrentRouteSoft()) return;
      if (activeNavigation?.arrivingHome) {
        navigate(url, { historyState: event.state, navigationType: 'pop' });
        return;
      }
      const currentManifest = readRouteManifest(document, url, { strict: false });
      // The dashboard restores its own tab, resume and link from the query string.
      const withinShortLinks = currentManifest?.id === 'tools:short-links' &&
        normalizePathname(url.pathname) === normalizePathname(resolveUrl(committedUrl).pathname);
      if (withinShortLinks || (currentManifest?.id === 'home' && getHomepageHistoryIntent(event.state))) {
        acceptPoppedHistory(url, event.state);
        return;
      }
      navigate(url, { historyState: event.state, navigationType: 'pop' });
    });

    window.addEventListener('pagehide', (event) => {
      documentDeparture?.abort();
      documentDeparture = null;
      saveCurrentHistory();
      activeNavigation?.controller.abort(makeAbortError());
      window.SiteFrame?.finish();
      if (event.persisted) window.SiteFrame?.wipe(false, { animate: false });
      [...routeMotions.values()].forEach((settle) => settle(false));
    });

    window.addEventListener('pageshow', (event) => {
      if (!event.persisted) return;
      activeNavigation = null;
      window.SiteFrame?.finish();
      window.SiteFrame?.setLoading(false);
      revealDocumentPanel(true);
      document.documentElement.classList.remove('site-route-is-loading');
      getRouteOutlet(document)?.classList.remove('site-route-content--leaving', 'site-route-content--preparing', 'site-route-content--entering');
      const progress = document.querySelector('[data-site-route-progress]');
      if (progress) progress.hidden = true;
      restoreScroll(window.history.state?.siteRoute?.scroll, resolveUrl(window.location.href));
    });

    window.matchMedia?.('(prefers-reduced-motion: reduce)')?.addEventListener?.('change', (event) => {
      if (event.matches) [...routeMotions.values()].forEach((settle) => settle(true));
    });
  }

  window.SiteNavigation = Object.freeze({
    version: 1,
    hardBoundaryPaths: window.SiteFramePolicy.documentRoutes,
    focusGuard,
    navigate,
    isNavigating: () => Boolean(activeNavigation || documentDeparture),
    cancelPending: () => {
      if (!activeNavigation || activeNavigation.committed) return false;
      activeNavigation.controller.abort(makeAbortError());
      return true;
    },
    recordHome: (url, state, replace = false) => {
      const previous = readRouteManifest(document, resolveUrl(window.location.href), { strict: false });
      if (!previous || previous.id !== 'home') return;
      clearRouteError();
      const manifest = { ...previous, category: state.homePanel, view: state.homeView };
      const arrival = activeNavigation?.arrivingHome;
      if (arrival?.mounting) {
        arrival.initial = { url, state };
      } else if (replace || window.location.href === url.href) {
        window.history.replaceState({ ...window.history.state, ...state }, '', url);
      } else {
        saveCurrentHistory();
        pushRouteHistory(url, manifest, { ...window.history.state, ...state });
      }
      document.body.dataset.siteRouteCategory = state.homePanel;
      document.body.dataset.siteRouteView = state.homeView;
      const node = document.querySelector(MANIFEST_SELECTOR);
      if (node) {
        const value = JSON.parse(node.textContent || '{}');
        node.textContent = JSON.stringify({ ...value, category: state.homePanel, view: state.homeView });
      }
      if (arrival?.mounting) return;
      committedUrl = window.location.href;
      committedHistoryState = window.history.state;
      rememberCommittedRoute();
    },
    prefetch: (value) => {
      const url = resolveUrl(value);
      return url && getPersonalRouteIntent(url) ? prefetchRoute(url) : Promise.resolve(null);
    }
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initNavigation, { once: true });
  } else {
    initNavigation();
  }
})();
