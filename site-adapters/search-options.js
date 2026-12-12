  const indexUrl = () => 'dist/search-index.json';
  const indexCache = 'no-cache';

  const configureSearch = () => ({
    savedSearch: window.history.state?.siteSearch,
    save(query, category, cleanUrl) {
      const state = { ...window.history.state, siteSearch: { query, category } };
      if (cleanUrl && state.siteRoute) state.siteRoute = { ...state.siteRoute, url: cleanUrl };
      window.history.replaceState(state, '', cleanUrl);
    },
    tokenize(normalized) {
      // Keep meaningful words in titles and exact keyword phrases.
      const task = normalized.replace(/^(?:i (?:need|want) to|how (?:do|can) i) /, '');
      return task.split(' ');
    },
    preparePages: pages => pages.filter(page => page?.url && page.title),
    exactKeywords: true,
    hideEmptyFilters: true,
    badge: category => category.slice(0, -1),
    hint: 'Try a tool name, project title, or a topic like SQL, OCR, or Tableau.',
    noResults: '<p class="search-result-desc">Try fewer words, or search for a tool or project name.</p><p class="search-result-desc">You can also browse the full <a class="search-result-title" href="sitemap">sitemap</a>.</p>'
  });
