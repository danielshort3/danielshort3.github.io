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
