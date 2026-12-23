  function updateLocation(id, mode = 'push', libraryMode = isLibraryMode) {
    const url = new URL(window.location.href);
    if (libraryMode) {
      url.pathname = LIBRARY_ROUTES[id] || '/';
      url.searchParams.delete('view');
      url.hash = '';
    } else {
      url.pathname = '/';
      url.searchParams.delete('view');
      url.hash = id;
    }
    const nextLocation = `${url.pathname}${url.search}${url.hash}`;
    const currentLocation = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    const view = libraryMode ? 'library' : 'overview';
    const currentState = window.history?.state && typeof window.history.state === 'object'
      ? window.history.state
      : {};
    const nextState = {
      ...currentState,
      homePanel: id,
      homeView: view,
      personalCategory: id,
      personalView: view
    };
    if (nextLocation === currentLocation) {
      const stateMatches = currentState.homePanel === id &&
        currentState.homeView === view &&
        currentState.personalCategory === id &&
        currentState.personalView === view;
      if (!stateMatches && typeof window.history?.replaceState === 'function') {
        window.history.replaceState(nextState, '', url);
      }
      lastHandledLocationHref = window.location.href;
      syncDocumentMetadata(id, libraryMode);
      if (root.dataset.enhanced === 'true') notifyRouteComplete();
      return;
    }
    const historyMethod = mode === 'replace' ? 'replaceState' : 'pushState';
    if (typeof window.history?.[historyMethod] === 'function') {
      window.history[historyMethod](nextState, '', url);
      lastHandledLocationHref = window.location.href;
      syncDocumentMetadata(id, libraryMode);
      if (root.dataset.enhanced === 'true') notifyRouteComplete();
    } else {
      window.location.assign(url.toString());
    }
  }

  function normalizePanelHash(id) {
    if (!id || !window.location.hash || window.location.hash === canonicalPanelHash(id)) return;
    updateLocation(id, 'replace');
  }

  function syncDocumentMetadata(id, libraryMode = isLibraryMode) {
    document.title = libraryMode && LIBRARY_DOCUMENT_TITLES[id]
      ? LIBRARY_DOCUMENT_TITLES[id]
      : overviewDocumentMetadata.title;
    if (!canonicalLink || !overviewDocumentMetadata.canonicalHref) return;
    canonicalLink.setAttribute('href', libraryMode && LIBRARY_ROUTES[id]
      ? new URL(LIBRARY_ROUTES[id], overviewDocumentMetadata.canonicalHref).href
      : overviewDocumentMetadata.canonicalHref);
  }

  function getLibraryData(id) {
    const data = window.HOME_LIBRARY_DATA && window.HOME_LIBRARY_DATA[id];
    return data && Array.isArray(data.items) ? data : null;
  }

  function normalizeLibraryHref(value) {
    const href = String(value || '').trim();
    if (!href) return '#';
    if (/^(?:[a-z][a-z0-9+.-]*:|#)/i.test(href)) return href;
    return `/${href.replace(/^\/+/, '')}`;
  }

  function createLibraryArrow(categoryId) {
    const wrapper = document.createElement('span');
    wrapper.className = 'home-library__arrow';
    wrapper.setAttribute('aria-hidden', 'true');
    wrapper.append(createSectionArrow());
    return wrapper;
  }

  function createLibraryMedia(item, categoryId) {
    const media = document.createElement('span');
    media.className = 'home-library__media';
    const mediaSource = item.iconImage || item.image;
    const isIcon = Boolean(item.iconImage);
    if (mediaSource) {
      const image = document.createElement('img');
      image.alt = isIcon ? '' : String(item.imageAlt || '');
      image.width = isIcon || categoryId === 'tools' ? 256 : 640;
      image.height = isIcon || categoryId === 'tools' ? 256 : 360;
      image.loading = 'lazy';
      image.decoding = 'async';
      media.classList.add(isIcon ? 'home-library__media--icon' : 'home-library__media--preview');
      const content = window.SiteCatalogIcons?.create(image, normalizeLibraryHref(mediaSource));
      if (!content) image.src = normalizeLibraryHref(mediaSource);
      media.append(content || image);
    } else if (item.iconHtml) {
      media.setAttribute('aria-hidden', 'true');
      media.classList.add('home-library__media--glyph');
      media.innerHTML = String(item.iconHtml);
    } else {
      media.setAttribute('aria-hidden', 'true');
      media.classList.add('home-library__media--glyph');
      const categoryIcon = triggerById.get(categoryId)?.querySelector('.home-accordion__rail-icon img, .home-accordion__rail-icon svg');
      if (categoryIcon) media.append(categoryIcon.cloneNode(true));
    }
    return media;
  }

  function createLibraryCard(item, categoryId, shortcut) {
    const listItem = document.createElement('li');
    listItem.className = 'home-library__item';
    const link = document.createElement('a');
    link.className = `home-library__card${item.iconImage ? ' home-library__card--icon' : ''}`;
    link.href = normalizeLibraryHref(item.href);
    link.dataset.personalTransition = 'detail';
    if (item.external) {
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
    }
    if (item.contentType) link.dataset.contentType = String(item.contentType);
    if (item.contentId || item.id) link.dataset.contentId = String(item.contentId || item.id);
    if (item.resourceType || item.contentType) {
      link.dataset.resourceType = String(item.resourceType || item.contentType);
    }
    if (item.contentType && (item.contentId || item.id)) {
      link.dataset.contentOpen = 'true';
      link.dataset.sourceSurface = 'home_library';
    }

    const media = createLibraryMedia(item, categoryId);
    if (shortcut) return renderShortcut(listItem, link, media, item.title);
    link.append(media, createLibraryCopy(item), createLibraryArrow(categoryId));
    appendGamePreview(link, item);
    listItem.append(link);
    return listItem;
  }

  function renderLibrary(id) {
    const view = libraryViewById.get(id);
    if (!view || view.dataset.homeLibraryRendered === 'true') return;
    const list = view.querySelector('[data-home-library-list]');
    if (!list) return;
    const data = getLibraryData(id);
    const itemsForLibrary = data?.items || [];
    const fragment = document.createDocumentFragment();
    appendLibraryGroups(fragment, itemsForLibrary, id, (item, shortcut) => createLibraryCard(item, id, shortcut));
    list.replaceChildren(fragment);
    const count = view.querySelector('[data-home-library-count]');
    if (count) { count.textContent = String(itemsForLibrary.length); count.parentElement.hidden = false; }
    view.dataset.homeLibraryRendered = 'true';
    scheduleScrollerTabStopUpdate();
  }
