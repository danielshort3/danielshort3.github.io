(() => {
  'use strict';

  const labels = { about: 'About', projects: 'Projects', tools: 'Tools', games: 'Games', contact: 'Contact' };
  const colors = { about: '#091f3b', projects: '#005fed', tools: '#087f8c', games: '#c94b0a', contact: '#334155' };
  const cleanText = (value) => String(value || '').replace(/\s+/g, ' ').trim();
  const cleanPath = (value) => String(value || '/').replace(/\.html$/i, '').replace(/\/+$/, '') || '/';

  function readPage() {
    let manifest = {};
    try { manifest = JSON.parse(document.querySelector('[data-site-route-manifest]')?.textContent || '{}'); } catch (_) {}
    const data = document.body.dataset;
    const state = window.SiteFrame?.current?.();
    const shell = window.SiteFrame?.root?.() || document.querySelector('[data-personal-accordion-shell], [data-home-accordion]');
    const url = new URL(window.location.href);
    // Inline libraries retain the home document and its canonical manifest path.
    const path = cleanPath(manifest.id === 'home' ? url.pathname : (manifest.path || url.pathname));
    const category = state?.category || data.siteRouteCategory || data.personalCategory || manifest.category || 'about';
    const view = state?.view || data.siteRouteView || data.personalAccordionView || manifest.view;
    const routeBody = state?.body?.isConnected ? state.body :
      (document.querySelector('[data-site-route-body], [data-personal-detail-content]') || document);
    const heading = cleanText(routeBody.querySelector('h1')?.textContent);
    const title = cleanText(document.title).replace(/\s*[|–—-]\s*Daniel Short\s*$/i, '').trim();
    const back = routeBody.querySelector('[data-page-masthead-parent]') ||
      document.querySelector('[data-site-route-toolbar] .personal-accordion__back');
    let parent = null;
    if (data.page === 'project-demo' && back) {
      const parentUrl = new URL(back.getAttribute('href') || '/', url);
      const label = cleanText(back.getAttribute('aria-label')).replace(/^Back to\s+/i, '');
      if (parentUrl.origin === url.origin && /^\/portfolio\/[^/]+$/i.test(cleanPath(parentUrl.pathname)) && label) {
        parent = { label, href: `${parentUrl.pathname}${parentUrl.search}${parentUrl.hash}` };
      }
    }
    return {
      path, category, view, parent,
      home: manifest.id === 'home' || data.page === 'home',
      demo: data.page === 'project-demo',
      title: heading || title || cleanText(data.page).replace(/[-_]/g, ' ') || 'Page',
      hard: (data.siteRouteNavigation || manifest.navigation) === 'hard',
      accent: shell ? getComputedStyle(shell).getPropertyValue('--panel-color').trim() : ''
    };
  }

  function buildTrail(page) {
    const homePath = '/';
    if (page.view === 'overview' || (page.home && page.view !== 'library') ||
      (page.path === cleanPath(homePath) && page.view !== 'library')) return [];
    const trail = [{ label: 'Home', href: homePath }];
    if (page.path === '/search') return [...trail, { label: 'Search' }];
    if (page.path === '/contact') return [...trail, { label: 'Contact' }];
    const libraryHref = { projects: '/portfolio', tools: '/tools', games: '/games' }[page.category];
    if (libraryHref) {
      const label = labels[page.category];
      const libraryPath = cleanPath(new URL(libraryHref, window.location.href).pathname);
      if (page.view === 'library' || page.path === libraryPath || (page.category === 'projects' && page.path === '/projects')) {
        return [...trail, { label }];
      }
      trail.push({ label, href: libraryHref });
    }
    if (page.demo && page.parent) trail.push(page.parent, { label: 'Demo' });
    else trail.push({ label: page.title });
    return trail;
  }
