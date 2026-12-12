  function readRouteManifest(scope, url, options = {}) {
    const node = scope?.querySelector?.(MANIFEST_SELECTOR);
    if (!node) return null;
    let value;
    try {
      value = JSON.parse(node.textContent || '{}');
    } catch (error) {
      if (options.strict) throw new Error('The route manifest is not valid JSON.', { cause: error });
      return null;
    }
    if (!value || typeof value !== 'object') return null;
    const base = getDocumentAssetBase(scope, url);
    const normalizeList = (items) => {
      if (!Array.isArray(items)) return [];
      const unique = new Set();
      items.forEach((item) => {
        const normalized = normalizeAssetUrl(item, base);
        if (normalized) unique.add(normalized);
      });
      return Array.from(unique);
    };
    const manifest = {
      version: Number(value.version),
      id: String(value.id || '').trim(),
      path: normalizePathname(value.path || url?.pathname || '/'),
      category: String(value.category || '').trim(),
      view: String(value.view || '').trim(),
      navigation: String(value.navigation || '').trim().toLowerCase(),
      styles: normalizeList(value.styles),
      scripts: normalizeList(value.scripts),
      module: String(value.module || '').trim()
    };
    if (!options.strict) return manifest;
    if (manifest.version !== 1 || !manifest.id) throw new Error('The route manifest has an unsupported version or no id.');
    if (manifest.navigation !== 'soft') throw new Error('The destination is not a soft-navigation route.');
    const closedHome = manifest.id === 'home' && manifest.path === '/' && manifest.view === 'closed' && !manifest.category;
    if ((!closedHome && !ROUTE_CATEGORIES.has(manifest.category)) || !ROUTE_VIEWS.has(manifest.view)) {
      throw new Error('The route manifest has an invalid category or view.');
    }
    if (!url || manifest.path !== normalizePathname(url.pathname)) {
      throw new Error('The route manifest does not match the requested path.');
    }
    if (isHardBoundary(url)) {
      throw new Error('The destination requires document navigation.');
    }
    return manifest;
  }

  function isCurrentRouteSoft() {
    const currentUrl = resolveUrl(window.location.href);
    const manifest = readRouteManifest(document, currentUrl, { strict: false });
    if (manifest) return manifest.navigation === 'soft' && !isHardBoundary(currentUrl);
    return Boolean(
      document.body?.dataset.audience === 'personal' &&
      document.querySelector(SHELL_SELECTOR) &&
      document.querySelector(CONTENT_SELECTOR)
    );
  }

  function getPlainLinkUrl(link) {
    if (!link || link.closest('[data-contact-modal-link]')) return null;
    if (link.hasAttribute('download')) return null;
    if (link.dataset.pageTransition === 'false') return null;
    const target = String(link.getAttribute('target') || '').trim().toLowerCase();
    if (target && target !== '_self') return null;
    const href = String(link.getAttribute('href') || '').trim();
    if (!href || href.startsWith('#') || /^(?:mailto:|tel:|javascript:)/i.test(href)) return null;
    const url = resolveUrl(href);
    if (!isDocumentLikeUrl(url)) return null;
    const current = resolveUrl(window.location.href);
    if (current && normalizeRouteUrl(current) === normalizeRouteUrl(url)) return null;
    return url;
  }

  function getEligibleLinkUrl(link, url = getPlainLinkUrl(link)) {
    if (link?.closest('[data-navigation="hard"]')) return null;
    return url && getPersonalRouteIntent(url) && isCurrentRouteSoft() ? url : null;
  }

  function crossesDocumentPanel(url) {
    if (!window.SiteFrame?.viewport() || !isDocumentLikeUrl(url)) return false;
    if (normalizeRouteUrl(url) === normalizeRouteUrl(window.location)) return false;
    return isHardBoundary(url) || (!isCurrentRouteSoft() && Boolean(getPersonalRouteIntent(url)));
  }

  function revealDocumentPanel(restored = false) {
    const frame = window.SiteFrame;
    const root = document.documentElement;
    if (!restored && !root.hasAttribute('data-site-panel-arrival')) return;
    if (!frame?.viewport() || frame.current()?.view === 'closed' || prefersReducedMotion()) {
      root.removeAttribute('data-site-panel-arrival');
      frame?.wipe(true, { animate: false });
      return;
    }
    frame.wipe(false, { animate: false });
    root.removeAttribute('data-site-panel-arrival');
    // The frame can open as soon as it exists. An embedded tool may still be loading.
    const sequence = navigationSequence;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      if (!documentDeparture && sequence === navigationSequence) frame.wipe(true);
    }));
  }
