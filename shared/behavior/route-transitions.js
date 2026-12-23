/* @site-config:route-config */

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

/* @site-config:route-boundaries */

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

/* @site-config:route-manifest */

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

/* @site-config:scroll-intent */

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

/* @site-config:history-write */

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

/* @site-config:route-lifecycle */
