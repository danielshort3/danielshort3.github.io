/* ===================================================================
   File: page-transitions.js
   Purpose: Persistent-shell navigation for personal site routes.
=================================================================== */
(() => {
  'use strict';

  if (typeof window === 'undefined' || typeof document === 'undefined') return;
  if (window.SiteNavigation?.version === 1) return;

  const CONTENT_SELECTOR = '[data-site-route-content], [data-personal-detail-content]';
  const MANIFEST_SELECTOR = 'script#site-route-manifest[data-site-route-manifest]';
  const SHELL_SELECTOR = '[data-site-persistent-shell], [data-personal-accordion-shell], [data-home-accordion]';
  const ROUTE_CACHE_LIMIT = 12;
  const ROUTE_EVENT = 'site:route-change';
  const CONTENT_EVENT = 'site:content-updated';
  const NAVIGATION_EVENT = 'site:navigation-start';
  const REQUEST_HEADER = 'X-Site-Route';
  const ROUTE_VIEWS = new Set(['closed', 'overview', 'library', 'detail']);
  const ROUTE_CATEGORIES = new Set(['about', 'projects', 'tools', 'games', 'contact']);
  let documentDeparture = null;
  const PERSISTENT_BODY_CLASSES = new Set([
    'consent-blocked',
    'has-mobile-site-dock',
    'has-mobile-site-masthead',
    'has-mobile-scroll-chrome',
    'is-mobile-chrome-hidden',
    'is-mobile-site-dock-hidden'
  ]);
  const ROUTE_DATA_PREFIXES = [
    'data-site-route-',
    'data-personal-',
    'data-tools-',
    'data-game-'
  ];
  const ROUTE_RUNTIME_BODY_ATTRIBUTES = new Set([
    'data-contact-audience',
    'data-performance-tier',
    'data-project-demo-autosize',
    'data-qrtool-ui-mode',
    'data-shortlinks-mode'
  ]);
  const PERSISTENT_SCRIPT_PATTERNS = [
    /\/js\/common\/no-js\.js$/i,
    /\/(?:dist\/)?site-(?:shell|consent|tools-account)(?:[.-]|$)/i,
    /\/js\/common\/(?:no-js|common|audience-config|site-realm|modal-accessibility|certifications-modal)(?:[.-]|$)/i,
    /\/js\/navigation\/navigation(?:[.-]|$)/i,
    /\/js\/animations\/animations(?:[.-]|$)/i,
    /\/js\/(?:analytics|privacy)\//i
  ];

  const routeCache = new Map();
  const preparedRoutes = new Map();
  const preparedStyleRefs = new Map();
  const scriptBytes = new Map();
  const styleLoads = new Map();
  const pendingFetches = new Map();
  const loadedScripts = new Set();
  const scriptLoads = new Map();
  const routeMotions = new Map();
  let activeNavigation = null;
  let keyboardInput = false;
  let inputSequence = 0;
  let navigationSequence = 0;
  let committedHistoryIndex = 0;
  let committedHistoryState = null;
  let committedUrl = window.location.href;
  let committedSnapshot = null;
  let restoringVetoedPop = false;
  const shellGeneration = Object.freeze(getShellGeneration(readRouteManifest(document, resolveUrl(window.location.href))));
  let shellStyleLink = shellGeneration.style ? findStylesheet(shellGeneration.style) : null;
  const shellStyleMedia = shellStyleLink?.getAttribute('media') || '';

  Array.from(document.scripts || []).forEach((script) => {
    if (script.src) loadedScripts.add(scriptIdentity(script.src));
  });

  function resolveUrl(value, base = document.baseURI || window.location.href) {
    try {
      return new URL(String(value || ''), base);
    } catch (_) {
      return null;
    }
  }

  function normalizePathname(value) {
    let pathname = String(value || '/');
    pathname = pathname.replace(/\/index\.html$/i, '/');
    pathname = pathname.replace(/\.html$/i, '');
    pathname = pathname.replace(/\/+$/, '');
    return pathname || '/';
  }

  function normalizeRouteUrl(url) {
    if (!url) return '';
    return `${url.origin}${normalizePathname(url.pathname)}${url.search}`;
  }

  function normalizeAssetUrl(value, base) {
    const url = resolveUrl(value, base);
    if (!url) return '';
    url.hash = '';
    return url.href;
  }

  function getShellGeneration(manifest) {
    const find = (values, pattern) => (values || []).find((value) => pattern.test(resolveUrl(value)?.pathname || '')) || '';
    return {
      style: find(manifest?.styles, /\/dist\/styles(?:\.[a-f0-9]+)?\.css$/i),
      script: find(manifest?.scripts, /\/dist\/site-shell(?:\.[a-f0-9]+)?\.js$/i)
    };
  }

  function isCompatibleGeneration(manifest) {
    const target = getShellGeneration(manifest);
    // Unbundled source documents have no generation pair to compare.
    if (!shellGeneration.style || !shellGeneration.script) return true;
    return target.style === shellGeneration.style && target.script === shellGeneration.script;
  }

  function generationMismatchError() {
    const error = new Error('The destination belongs to a different site version. Reload to continue.');
    error.code = 'SITE_ROUTE_GENERATION_MISMATCH';
    return error;
  }

  function requireCompatibleGeneration(manifest) {
    if (!isCompatibleGeneration(manifest)) throw generationMismatchError();
  }

  function pinShellStyles() {
    if (!shellGeneration.style) return;
    shellStyleLink = findStylesheet(shellGeneration.style) || shellStyleLink;
    if (!shellStyleLink) return;
    if (!shellStyleLink.isConnected) document.head.appendChild(shellStyleLink);
    shellStyleLink.disabled = false;
    if (shellStyleLink.sheet) shellStyleLink.sheet.disabled = false;
    if (shellStyleMedia) shellStyleLink.media = shellStyleMedia;
    else shellStyleLink.removeAttribute('media');
  }

  function getDocumentAssetBase(scope, routeUrl) {
    const originBase = routeUrl ? `${routeUrl.origin}/` : document.baseURI || window.location.href;
    const declared = scope?.querySelector?.('base[href]')?.getAttribute('href');
    return resolveUrl(declared || '/', originBase)?.href || originBase;
  }

  function makeAbortError() {
    try {
      return new DOMException('Navigation was superseded.', 'AbortError');
    } catch (_) {
      const error = new Error('Navigation was superseded.');
      error.name = 'AbortError';
      return error;
    }
  }

  function isAbortError(error) {
    return Boolean(error && error.name === 'AbortError');
  }

  function throwIfAborted(signal) {
    if (signal?.aborted) throw signal.reason || makeAbortError();
  }

  function dispatch(name, detail = {}, options = {}) {
    let event;
    try {
      event = new CustomEvent(name, {
        bubbles: Boolean(options.bubbles),
        cancelable: Boolean(options.cancelable),
        detail
      });
    } catch (_) {
      event = document.createEvent('CustomEvent');
      event.initCustomEvent(name, Boolean(options.bubbles), Boolean(options.cancelable), detail);
    }
    document.dispatchEvent(event);
    return event;
  }

  function prefersReducedMotion() {
    try {
      return Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
    } catch (_) {
      return false;
    }
  }

  function isHardBoundary(url) {
    return Boolean(url && window.SiteFramePolicy.isDocumentPath(normalizePathname(url.pathname)));
  }

  function getPersonalRouteIntent(url) {
    if (!url || isHardBoundary(url)) return null;
    const path = normalizePathname(url.pathname);
    if (/^\/(?:api|admin|documents|demos)(?:\/|$)/i.test(path)) return null;

    if (path === '/') {
      let category = String(url.hash || '').replace(/^#/, '') || 'closed';
      try {
        category = decodeURIComponent(category);
      } catch (_) {
        category = 'about';
      }
      if (category === 'closed') return { category: '', view: 'closed' };
      if (!ROUTE_CATEGORIES.has(category)) return null;
      const library = url.searchParams.get('view') === 'library' &&
        ['projects', 'tools', 'games'].includes(category);
      return { category, view: library ? 'library' : 'overview' };
    }

    if (/^\/[a-z0-9-]+-demo$/i.test(path)) {
      return { category: 'projects', view: 'detail' };
    }
    if (path === '/portfolio' || path.startsWith('/portfolio/')) {
      return { category: 'projects', view: path === '/portfolio' ? 'library' : 'detail' };
    }
    if (path === '/tools' || path.startsWith('/tools/')) {
      return { category: 'tools', view: path === '/tools' ? 'library' : 'detail' };
    }
    if (path === '/games' || path.startsWith('/games/')) {
      return { category: 'games', view: path === '/games' ? 'library' : 'detail' };
    }
    if (path === '/contact') return { category: 'contact', view: 'detail' };
    if (path === '/job-application-copilot' || path === '/job-application-copilot/privacy') {
      return { category: 'tools', view: 'detail' };
    }
    if (['/privacy', '/sitemap', '/sitemap-pretty'].includes(path)) {
      return { category: 'about', view: 'detail' };
    }
    if (path === '/search') return { category: 'tools', view: 'detail' };
    if (path === '/solutions') return { category: 'projects', view: 'detail' };
    if (['/dshort', '/404', '/accessibility'].includes(path)) return { category: 'about', view: 'detail' };
    return null;
  }

  function getHomepageHistoryIntent(state) {
    if (!state || typeof state !== 'object') return null;
    if (String(state.siteRoute?.id || '').trim() !== 'home') return null;
    const category = String(state.homePanel || '').trim();
    const view = String(state.homeView || '').trim();
    if (view === 'closed' && !category) return { category: '', view };
    if (!ROUTE_CATEGORIES.has(category) || !['overview', 'library'].includes(view)) return null;
    if (view === 'library' && !['projects', 'tools', 'games'].includes(category)) return null;
    return { category, view };
  }

  function isDocumentLikeUrl(url) {
    if (!url || !/^https?:$/i.test(url.protocol) || url.origin !== window.location.origin) return false;
    const segment = url.pathname.split('/').pop() || '';
    const dot = segment.lastIndexOf('.');
    const extension = dot > 0 ? segment.slice(dot + 1).toLowerCase() : '';
    return !extension || extension === 'html' || extension === 'htm';
  }

  function hasBlockingInteractionLayer() {
    return Boolean(
      document.fullscreenElement ||
      document.pointerLockElement ||
      document.body?.classList.contains('modal-open') ||
      document.body?.classList.contains('media-viewer-open') ||
      document.querySelector('dialog[open], .modal.active, [data-tools-account-modal][aria-hidden="false"]')
    );
  }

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

  function getRouteOutlet(scope) {
    if (scope === document && window.SiteFrame?.outlet()) return window.SiteFrame.outlet();
    return scope?.querySelector?.(CONTENT_SELECTOR) || null;
  }

  function putRouteCache(key, value) {
    routeCache.delete(key);
    routeCache.set(key, value);
    while (routeCache.size > ROUTE_CACHE_LIMIT) {
      routeCache.delete(routeCache.keys().next().value);
    }
  }

  function getRouteCache(key) {
    if (!routeCache.has(key)) return null;
    const value = routeCache.get(key);
    routeCache.delete(key);
    routeCache.set(key, value);
    return value;
  }

  function raceWithAbort(promise, signal) {
    if (!signal) return promise;
    throwIfAborted(signal);
    return new Promise((resolve, reject) => {
      const abort = () => reject(signal.reason || makeAbortError());
      signal.addEventListener('abort', abort, { once: true });
      promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
    });
  }

  async function fetchRouteDocument(url, options = {}) {
    const key = normalizeRouteUrl(url);
    const cached = options.cache === 'reload' ? null : getRouteCache(key);
    if (cached) {
      try {
        return parseRouteResponse(cached, url);
      } catch (error) {
        routeCache.delete(key);
        throw error;
      }
    }

    // Revalidation cannot reuse an older in-flight force-cache request.
    const pendingKey = options.cache === 'reload' ? `${key}\nreload` : key;
    let pending = pendingFetches.get(pendingKey);
    if (!pending) {
      const controller = new AbortController();
      const abortFromNavigation = () => controller.abort(options.signal?.reason || makeAbortError());
      options.signal?.addEventListener('abort', abortFromNavigation, { once: true });
      const promise = fetch(url.href, {
        cache: options.cache || (options.prefetch ? 'force-cache' : 'default'),
        credentials: 'same-origin',
        headers: { Accept: 'text/html', [REQUEST_HEADER]: '1' },
        redirect: 'follow',
        signal: controller.signal
      }).then(async (response) => {
        if (!response.ok) throw new Error(`Route request failed with ${response.status}.`);
        const responseUrl = resolveUrl(response.url || url.href);
        if (!responseUrl || responseUrl.origin !== window.location.origin) {
          throw new Error('Route request left the current origin.');
        }
        const type = String(response.headers?.get?.('content-type') || '').toLowerCase();
        if (type && !type.includes('text/html')) throw new Error('Route response was not HTML.');
        const html = await response.text();
        const payload = { html, responseUrl: responseUrl.href };
        putRouteCache(key, payload);
        return payload;
      }).finally(() => {
        options.signal?.removeEventListener('abort', abortFromNavigation);
        if (pendingFetches.get(pendingKey)?.promise === promise) pendingFetches.delete(pendingKey);
      });
      pending = { controller, promise };
      pendingFetches.set(pendingKey, pending);
    }
    let payload;
    try {
      payload = await raceWithAbort(pending.promise, options.signal);
    } catch (error) {
      const retryAbortedPending = options.retryAbortedPending !== false &&
        isAbortError(error) && !options.signal?.aborted;
      if (!retryAbortedPending) throw error;
      if (pendingFetches.get(pendingKey) === pending) pendingFetches.delete(pendingKey);
      return fetchRouteDocument(url, { ...options, retryAbortedPending: false });
    }
    try {
      return parseRouteResponse(payload, url);
    } catch (error) {
      routeCache.delete(key);
      throw error;
    }
  }

  function parseRouteResponse(payload, requestedUrl) {
    if (!payload || typeof payload.html !== 'string') throw new Error('Route response was empty.');
    if (typeof DOMParser !== 'function') throw new Error('This browser cannot parse route documents.');
    const parsed = new DOMParser().parseFromString(payload.html, 'text/html');
    if (!parsed?.documentElement || parsed.querySelector('parsererror')) {
      throw new Error('Route response could not be parsed.');
    }
    const manifest = readRouteManifest(parsed, requestedUrl, { strict: true });
    const outlet = getRouteOutlet(parsed);
    const shell = parsed.querySelector(SHELL_SELECTOR);
    if (!manifest || !outlet || !shell) throw new Error('Route response is missing its persistent-shell contract.');
    return { document: parsed, manifest, outlet, url: requestedUrl };
  }

  function prefetchRoute(url) {
    if (!url || !isCurrentRouteSoft()) return Promise.resolve(null);
    return prepareRoute(url, { prefetch: true }).catch(() => null);
  }

  function prepareRoute(url, options = {}) {
    const key = normalizeRouteUrl(url);
    pinShellStyles();
    if (options.cache === 'reload') {
      preparedRoutes.delete(key);
      preparedStyleRefs.delete(key);
      routeCache.delete(key);
    }
    let prepared = preparedRoutes.get(key);
    if (!prepared) {
      prepared = prepareRouteResources(url, options);
      preparedRoutes.set(key, prepared);
      prepared.catch(() => {
        if (preparedRoutes.get(key) === prepared) {
          preparedRoutes.delete(key);
          preparedStyleRefs.delete(key);
          routeCache.delete(key);
        }
        prunePreparedStyles();
      });
    } else {
      preparedRoutes.delete(key);
      preparedRoutes.set(key, prepared);
    }
    while (preparedRoutes.size > ROUTE_CACHE_LIMIT) {
      const oldest = preparedRoutes.keys().next().value;
      preparedRoutes.delete(oldest);
      if (!activeNavigation?.key.startsWith(oldest)) preparedStyleRefs.delete(oldest);
    }
    return raceWithAbort(prepared.then(async (route) => {
      // Cached prepared objects also need validation: a successful old CSS load
      // does not make its document compatible with the running persistent shell.
      if (!isCompatibleGeneration(route.manifest)) {
        if (options.cache === 'reload') throw generationMismatchError();
        return prepareRoute(url, { ...options, cache: 'reload' });
      }
      // A bounded cache may outlive an externally detached stylesheet node.
      const styles = await prepareRouteStyles(route, options.signal);
      return { ...route, styles };
    }), options.signal);
  }

  async function prepareRouteResources(url, options = {}) {
    const key = normalizeRouteUrl(url);
    const route = await fetchRouteDocument(url, { prefetch: options.prefetch, cache: options.cache });
    if (!isCompatibleGeneration(route.manifest)) {
      routeCache.delete(key);
      preparedStyleRefs.delete(key);
      if (options.cache === 'reload') throw generationMismatchError();
      // Keep the pending promise as the shared owner while replacing its stale
      // document. No caller can observe the incompatible prepared result.
      return prepareRouteResources(url, { ...options, cache: 'reload' });
    }
    preparedStyleRefs.set(key, new Set(route.manifest.styles));
    try {
      const [styles] = await Promise.all([prepareRouteStyles(route), prepareRouteScripts(route, undefined, options.cache)]);
      prunePreparedStyles();
      return { ...route, styles, frame: window.SiteFrame.describe(route.document, route.manifest) };
    } catch (error) {
      // A rebuild can remove assets referenced by prefetched HTML. Revalidate the
      // document once, and never keep a failed document for the Retry button.
      routeCache.delete(key);
      if (isAbortError(error) || options.cache === 'reload') throw error;
      return prepareRouteResources(url, { cache: 'reload' });
    }
  }

  function prunePreparedStyles() {
    const currentManifest = readRouteManifest(document, resolveUrl(window.location.href), { strict: false });
    const keep = new Set(currentManifest?.styles || []);
    if (shellGeneration.style) keep.add(shellGeneration.style);
    preparedStyleRefs.forEach((styles, key) => {
      if (preparedRoutes.has(key) || activeNavigation?.key.startsWith(key)) styles.forEach((href) => keep.add(href));
      else preparedStyleRefs.delete(key);
    });
    styleLoads.forEach((promise, href) => {
      if (keep.has(href)) return;
      promise.then(({ link }) => {
        const liveManifest = readRouteManifest(document, resolveUrl(window.location.href), { strict: false });
        const retained = href === shellGeneration.style || (liveManifest?.styles || []).includes(href) || [...preparedStyleRefs].some(([key, styles]) =>
          (preparedRoutes.has(key) || activeNavigation?.key.startsWith(key)) && styles.has(href)
        );
        if (!retained && styleLoads.get(href) === promise) {
          styleLoads.delete(href);
          link?.remove();
        }
      }, () => {});
    });
  }

  function isPersistentScript(src) {
    const url = resolveUrl(src);
    if (!url) return true;
    return PERSISTENT_SCRIPT_PATTERNS.some((pattern) => pattern.test(url.pathname));
  }

  function scriptIdentity(src) {
    const url = resolveUrl(src);
    if (!url) return '';
    // Persistent services belong to the open document, even after asset hashes
    // change. Reexecuting the shell would adopt and nest the existing frame.
    url.pathname = url.pathname.replace(/(\/site-(?:shell|consent|tools-account))(?:[.-][a-f0-9]+)?\.js$/i, '$1.js');
    url.hash = '';
    return url.href;
  }

  function routeScriptsFor(manifest) {
    return manifest.scripts.filter((src) => !isPersistentScript(src));
  }

  function loadScript(src, targetDocument, targetUrl, signal) {
    const normalized = normalizeAssetUrl(src);
    if (!normalized) return Promise.resolve();
    const identity = scriptIdentity(normalized);
    if (scriptLoads.has(identity)) return raceWithAbort(scriptLoads.get(identity), signal);
    const alreadyPresent = Array.from(document.scripts || []).some((script) =>
      scriptIdentity(script.getAttribute('src') || script.src) === identity
    );
    if (alreadyPresent) loadedScripts.add(identity);
    if (loadedScripts.has(identity)) return Promise.resolve();
    throwIfAborted(signal);
    const ready = new Promise((resolve, reject) => {
      const source = Array.from(targetDocument.scripts || []).find((node) =>
        normalizeAssetUrl(node.getAttribute('src') || node.src, getDocumentAssetBase(targetDocument, targetUrl)) === normalized
      );
      const script = document.createElement('script');
      if (source) {
        Array.from(source.attributes || []).forEach((attribute) => {
          if (!['src', 'defer', 'async'].includes(attribute.name.toLowerCase())) {
            script.setAttribute(attribute.name, attribute.value);
          }
        });
      }
      script.src = normalized;
      script.async = false;
      script.dataset.siteRouteScript = 'true';
      const cleanup = () => signal?.removeEventListener('abort', abort);
      const abort = () => {
        script.remove();
        cleanup();
        reject(signal.reason || makeAbortError());
      };
      script.addEventListener('load', () => {
        loadedScripts.add(identity);
        cleanup();
        resolve();
      }, { once: true });
      script.addEventListener('error', () => {
        script.remove();
        cleanup();
        reject(new Error(`Unable to load route script ${normalized}.`));
      }, { once: true });
      signal?.addEventListener('abort', abort, { once: true });
      document.head.appendChild(script);
    });
    scriptLoads.set(identity, ready);
    const cleanup = () => {
      if (scriptLoads.get(identity) === ready) scriptLoads.delete(identity);
    };
    ready.then(cleanup, cleanup);
    return ready;
  }

  async function loadScriptsInOrder(scripts, targetDocument, targetUrl, signal) {
    for (const src of scripts) await loadScript(src, targetDocument, targetUrl, signal);
  }

  async function preloadScriptBytes(scripts, signal, cache = 'force-cache') {
    await Promise.all(scripts.map(async (src) => {
      throwIfAborted(signal);
      let ready = scriptBytes.get(src);
      if (!ready) {
        ready = fetch(src, { cache, credentials: 'same-origin' }).then(async (response) => {
          if (!response.ok) throw new Error(`Unable to preload route script ${src}.`);
          await response.arrayBuffer();
        });
        scriptBytes.set(src, ready);
        ready.catch(() => scriptBytes.delete(src));
        while (scriptBytes.size > 64) scriptBytes.delete(scriptBytes.keys().next().value);
      }
      await raceWithAbort(ready, signal);
    }));
  }

  function registeredRouteKey(manifest) {
    const runtime = window.SiteRoutes;
    if (!runtime?.get) return '';
    if (manifest.module && runtime.get(manifest.module)) return manifest.module;
    if (runtime.get(manifest.id)) return manifest.id;
    return '';
  }

  async function prepareRouteScripts(route, signal, cache) {
    const runtime = window.SiteRoutes;
    if (!runtime?.mount || !runtime?.get) throw new Error('The route lifecycle runtime is unavailable.');
    const persistentScripts = route.manifest.scripts.filter((src) => isPersistentScript(src));
    const scripts = routeScriptsFor(route.manifest);
    await loadScriptsInOrder(persistentScripts, route.document, route.url, signal);
    await preloadScriptBytes(scripts, signal, cache);
    let routeKey = registeredRouteKey(route.manifest);

    if (!routeKey) {
      if (typeof runtime.ensureLegacyRoute !== 'function') {
        throw new Error(`Route ${route.manifest.id} has no lifecycle module.`);
      }
      runtime.ensureLegacyRoute(route.manifest.id, { scripts });
      routeKey = registeredRouteKey(route.manifest);
      if (!routeKey) throw new Error(`Route ${route.manifest.id} could not install a lifecycle adapter.`);
    }
    const lifecycle = runtime.get(registeredRouteKey(route.manifest) || routeKey);
    if (typeof lifecycle?.preload === 'function') {
      await lifecycle.preload({ root: route.document, document: route.document, manifest: route.manifest, url: route.url, signal });
    }
    return registeredRouteKey(route.manifest) || routeKey;
  }

  function findStylesheet(href) {
    return Array.from(document.querySelectorAll('link[rel~="stylesheet"][href]')).find((link) =>
      normalizeAssetUrl(link.href || link.getAttribute('href')) === href
    ) || null;
  }

  function loadStylesheet(href, targetDocument, signal) {
    const cached = styleLoads.get(href);
    if (cached) return raceWithAbort(cached.then((entry) => {
      if (entry.link?.isConnected) return entry;
      if (styleLoads.get(href) === cached) styleLoads.delete(href);
      return loadStylesheet(href, targetDocument, signal);
    }), signal);
    const existing = findStylesheet(href);
    if (existing?.sheet) {
      if (!('siteRouteMedia' in existing.dataset)) existing.dataset.siteRouteMedia = existing.getAttribute('media') || '';
      return Promise.resolve({ link: existing, added: false });
    }
    // A failed initial link does not emit another load event when reused.
    // Replace it so recovery observes a real, successful stylesheet request.
    if (existing) {
      existing.remove();
      if (existing === shellStyleLink) shellStyleLink = null;
    }
    throwIfAborted(signal);
    const ready = new Promise((resolve, reject) => {
      const targetLink = Array.from(targetDocument.querySelectorAll('link[rel~="stylesheet"][href]')).find((link) =>
        normalizeAssetUrl(link.getAttribute('href') || link.href, getDocumentAssetBase(targetDocument)) === href
      );
      const link = document.createElement('link');
      if (targetLink) {
        Array.from(targetLink.attributes || []).forEach((attribute) => {
          if (!['href', 'rel'].includes(attribute.name.toLowerCase())) {
            link.setAttribute(attribute.name, attribute.value);
          }
        });
      }
      link.rel = 'stylesheet';
      link.href = href;
      link.dataset.siteRouteStyle = 'true';
      const intendedMedia = targetLink?.getAttribute('media');
      link.dataset.siteRouteMedia = intendedMedia || '';
      link.media = 'not all';
      const cleanup = () => signal?.removeEventListener('abort', abort);
      const abort = () => {
        link.remove();
        cleanup();
        reject(signal.reason || makeAbortError());
      };
      link.addEventListener('load', () => {
        cleanup();
        if (href === shellGeneration.style) shellStyleLink = link;
        resolve({ link, added: true });
      }, { once: true });
      link.addEventListener('error', () => {
        link.remove();
        cleanup();
        reject(new Error(`Unable to load route stylesheet ${href}.`));
      }, { once: true });
      signal?.addEventListener('abort', abort, { once: true });
      document.head.appendChild(link);
    });
    styleLoads.set(href, ready);
    ready.catch(() => { if (styleLoads.get(href) === ready) styleLoads.delete(href); });
    return ready;
  }

  async function prepareRouteStyles(route, signal) {
    const loaded = await Promise.all(route.manifest.styles.map((href) =>
      loadStylesheet(href, route.document, signal)
    ));
    return loaded.map((entry) => entry.link).filter(Boolean);
  }

  function activatePreparedStyles(links) {
    links.forEach((link) => {
      if (!link) return;
      link.disabled = false;
      if (link.sheet) link.sheet.disabled = false;
      const media = link.dataset.siteRouteMedia || '';
      if (media) link.media = media;
      else link.removeAttribute('media');
    });
    pinShellStyles();
  }

  // A nonmatching stylesheet can finish fetching before WebKit attaches its
  // CSSStyleSheet. Measure only once the activated rules are in the document.
  function waitForStylesheetActivation(links, signal) {
    throwIfAborted(signal);
    const attached = () => links.every((link) => !link ||
      (link.isConnected && !link.disabled && link.sheet && !link.sheet.disabled &&
        Array.from(document.styleSheets).includes(link.sheet) &&
        String(link.media || '').trim() === String(link.dataset?.siteRouteMedia || '').trim()));
    if (attached()) return Promise.resolve();
    return new Promise((resolve, reject) => {
      let animationFrame;
      const cleanup = () => {
        window.cancelAnimationFrame(animationFrame);
        window.clearTimeout(timeout);
        signal?.removeEventListener('abort', abort);
      };
      const abort = () => { cleanup(); reject(signal.reason || makeAbortError()); };
      const check = () => {
        if (attached()) { cleanup(); resolve(); }
        else animationFrame = window.requestAnimationFrame(check);
      };
      const timeout = window.setTimeout(() => {
        cleanup();
        reject(new Error('The page styles could not be activated.'));
      }, 5000);
      signal?.addEventListener('abort', abort, { once: true });
      animationFrame = window.requestAnimationFrame(check);
    });
  }

  function retireOldStyles(previousManifest, nextManifest) {
    if (!previousManifest) return;
    const keep = new Set(nextManifest.styles);
    previousManifest.styles.forEach((href) => {
      if (href !== shellGeneration.style && !keep.has(href)) {
        const link = findStylesheet(href);
        if (link) {
          if (!('siteRouteMedia' in link.dataset)) link.dataset.siteRouteMedia = link.getAttribute('media') || '';
          link.media = 'not all';
        }
      }
    });
    pinShellStyles();
  }

  function syncBody(targetBody) {
    const body = document.body;
    if (!body || !targetBody) return;
    const persistentClasses = Array.from(body.classList).filter((name) => PERSISTENT_BODY_CLASSES.has(name));
    body.className = Array.from(new Set([...Array.from(targetBody.classList), ...persistentClasses])).join(' ');

    Array.from(body.attributes).forEach((attribute) => {
      const name = attribute.name.toLowerCase();
      if (name === 'class' || name === 'data-consent-banner') return;
      const routeOwned = name === 'data-page' || name === 'data-audience' || ROUTE_RUNTIME_BODY_ATTRIBUTES.has(name) ||
        ROUTE_DATA_PREFIXES.some((prefix) => name.startsWith(prefix));
      if (routeOwned && !targetBody.hasAttribute(name)) body.removeAttribute(name);
    });
    Array.from(targetBody.attributes).forEach((attribute) => {
      const name = attribute.name.toLowerCase();
      if (name !== 'class' && name !== 'data-consent-banner') body.setAttribute(attribute.name, attribute.value);
    });
  }

  function syncSingleHeadElement(targetDocument, selector) {
    const current = document.head.querySelector(selector);
    const target = targetDocument.head.querySelector(selector);
    if (!target) {
      if (selector === 'meta[name="referrer"]') {
        const policy = current || document.createElement('meta');
        policy.name = 'referrer';
        policy.content = 'strict-origin-when-cross-origin';
        if (!current) document.head.appendChild(policy);
        return;
      }
      current?.remove();
      return;
    }
    const clone = document.importNode(target, true);
    if (current) current.replaceWith(clone);
    else document.head.appendChild(clone);
  }

  function syncHead(targetDocument, manifestDocument = targetDocument) {
    document.title = targetDocument.title;
    if (targetDocument.documentElement.lang) document.documentElement.lang = targetDocument.documentElement.lang;
    [
      'link[rel="canonical"]',
      'meta[name="description"]',
      'meta[name="robots"]',
      'meta[name="referrer"]',
      'meta[name="theme-color"]'
    ].forEach((selector) => syncSingleHeadElement(targetDocument, selector));

    const multiSelector = 'meta[property^="og:"], meta[name^="twitter:"], script[type="application/ld+json"]:not([data-site-route-manifest])';
    document.head.querySelectorAll(multiSelector).forEach((node) => node.remove());
    targetDocument.head.querySelectorAll(multiSelector).forEach((node) => {
      document.head.appendChild(document.importNode(node, true));
    });

    const currentManifest = document.querySelector(MANIFEST_SELECTOR);
    const targetManifest = manifestDocument.querySelector(MANIFEST_SELECTOR);
    if (currentManifest && targetManifest) currentManifest.textContent = targetManifest.textContent;
    else if (targetManifest) document.head.appendChild(document.importNode(targetManifest, true));
  }

  function syncSkipLink(targetDocument) {
    const current = document.querySelector('[data-site-shell-skip-link], .skip-link');
    const target = targetDocument.querySelector('[data-site-shell-skip-link], .skip-link');
    if (!current || !target) return;
    ['href', 'aria-label'].forEach((name) => {
      if (target.hasAttribute(name)) current.setAttribute(name, target.getAttribute(name));
      else current.removeAttribute(name);
    });
    current.textContent = target.textContent;
  }

  function captureDocumentMetadata() {
    const snapshot = document.implementation.createHTMLDocument(document.title);
    snapshot.documentElement.lang = document.documentElement.lang;
    snapshot.head.replaceChildren(...[...document.head.querySelectorAll(
      'title, meta, link[rel="canonical"], script[type="application/ld+json"], script[data-site-route-manifest]'
    )].map((node) => node.cloneNode(true)));
    snapshot.body.replaceWith(document.body.cloneNode(false));
    const manifest = document.querySelector(MANIFEST_SELECTOR);
    if (manifest && !document.head.contains(manifest)) snapshot.head.append(manifest.cloneNode(true));
    const skip = document.querySelector('[data-site-shell-skip-link], .skip-link');
    if (skip) snapshot.body.append(skip.cloneNode(true));
    return snapshot;
  }

  function rememberCommittedRoute() {
    const savedFrame = window.SiteFrame?.snapshot();
    if (!savedFrame) return;
    committedSnapshot = {
      frame: savedFrame,
      document: captureDocumentMetadata(),
      manifest: readRouteManifest(document, resolveUrl(window.location.href), { strict: false }),
      url: committedUrl
    };
  }

  function replaceRouteContent(route, metadataDocument = route.document, options = {}) {
    syncBody(route.document.body);
    syncHead(metadataDocument, route.document);
    syncSkipLink(route.document);
    return window.SiteFrame.commit(route.frame || window.SiteFrame.describe(route.document, route.manifest), options);
  }

  function getScrollOwner(outlet = getRouteOutlet(document)) {
    if (!outlet) return null;
    const descendants = Array.from(outlet.querySelectorAll?.(
      '[data-site-route-scroll], [data-personal-detail-content], [data-home-timeline-scroller], .home-accordion__item.is-active .home-accordion__scroller'
    ) || []);
    const candidates = [window.SiteFrame?.viewport(), outlet, ...descendants].filter(Boolean);
    for (const node of candidates) {
      try {
        const style = window.getComputedStyle?.(node);
        const scrollsVertically = /(?:auto|scroll)/.test(String(style?.overflowY || '')) && node.scrollHeight > node.clientHeight;
        const scrollsHorizontally = /(?:auto|scroll)/.test(String(style?.overflowX || '')) && node.scrollWidth > node.clientWidth;
        if (scrollsVertically || scrollsHorizontally) return node;
      } catch (_) {}
    }
    return null;
  }

  function captureScroll() {
    const owner = getScrollOwner();
    return {
      panelLeft: Number(owner?.scrollLeft || 0),
      panelTop: Number(owner?.scrollTop || 0),
      windowX: Number(window.scrollX || window.pageXOffset || 0),
      windowY: Number(window.scrollY || window.pageYOffset || 0)
    };
  }

  function getRouteHashTarget(url) {
    const hash = String(url?.hash || '').replace(/^#/, '');
    if (!hash) return null;
    let id = hash;
    try { id = decodeURIComponent(hash); } catch (_) {}
    return document.getElementById(id);
  }

  function getFrameScrollIntent(value, url) {
    const header = document.querySelector('[data-site-shell-header]');
    return {
      top: Number(value?.windowY || 0),
      target: getRouteHashTarget(url),
      offset: Math.max(0, header?.getBoundingClientRect().bottom || 0)
    };
  }

  function restoreScroll(value, url, options = {}) {
    const scroll = value && typeof value === 'object' ? value : {};
    window.requestAnimationFrame(() => {
      const target = getRouteHashTarget(url);
      if (target && options.window !== false) {
        target.scrollIntoView({ block: 'start' });
        return;
      }
      const owner = getScrollOwner();
      if (owner) {
        if (target && owner.contains(target) && owner.scrollHeight > owner.clientHeight + 1) {
          const margin = parseFloat(window.getComputedStyle(target).scrollMarginTop) || 0;
          owner.scrollTop += target.getBoundingClientRect().top - owner.getBoundingClientRect().top - margin;
        } else owner.scrollTop = Number(scroll.panelTop || 0);
        owner.scrollLeft = Number(scroll.panelLeft || 0);
      }
      if (options.window !== false) window.scrollTo(Number(scroll.windowX || 0), Number(scroll.windowY || 0));
    });
  }

  function getReturnFocusId(trigger) {
    if (!trigger) return '';
    if (trigger.id) return trigger.id;
    return trigger.closest?.('[data-site-route-focus-key]')?.getAttribute('data-site-route-focus-key') || '';
  }

  function saveCurrentHistory(returnFocus = '') {
    if (typeof window.history?.replaceState !== 'function') return;
    const previous = window.history.state && typeof window.history.state === 'object' ? window.history.state : {};
    const manifest = readRouteManifest(document, resolveUrl(window.location.href), { strict: false });
    try {
      window.history.replaceState({
        ...previous,
        siteRoute: {
          ...(previous.siteRoute || {}),
          category: manifest?.category ?? previous.siteRoute?.category ?? '',
          id: manifest?.id || previous.siteRoute?.id || '',
          index: Number(previous.siteRoute?.index ?? committedHistoryIndex),
          returnFocus: returnFocus || previous.siteRoute?.returnFocus || '',
          scroll: captureScroll(),
          url: window.location.href,
          view: manifest?.view || previous.siteRoute?.view || ''
        }
      }, '', window.location.href);
      if (window.location.href === committedUrl) committedHistoryState = window.history.state;
    } catch (_) {}
  }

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

  function restoreProvisionalHistory(provisional) {
    if (!provisional?.active) return;
    provisional.active = false;
    window.history.replaceState(provisional.previousState, '', provisional.previousUrl);
  }

  function acceptPoppedHistory(url, state) {
    committedHistoryIndex = Number(state?.siteRoute?.index ?? committedHistoryIndex);
    committedHistoryState = state;
    committedUrl = url.href;
  }

  function restoreVetoedPop(targetState) {
    const targetIndex = Number(targetState?.siteRoute?.index);
    const delta = committedHistoryIndex - targetIndex;
    if (Number.isFinite(targetIndex) && delta && typeof window.history.go === 'function') {
      restoringVetoedPop = true;
      window.history.go(delta);
      return;
    }
    if (committedUrl) window.location.assign(committedUrl);
  }

  function cssEscape(value) {
    if (window.CSS?.escape) return window.CSS.escape(value);
    return String(value).replace(/[^a-zA-Z0-9_-]/g, '\\$&');
  }

  function trackFocusInput(event) {
    if (!event.isTrusted || (event.repeat && [' ', 'Enter'].includes(event.key))) return;
    keyboardInput = event.type === 'keydown';
    inputSequence += 1;
  }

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
