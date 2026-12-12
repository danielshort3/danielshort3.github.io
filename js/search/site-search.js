(() => {
  'use strict';
  if (window.SiteSearch) return;
  const controllers = new WeakMap();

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

  const preparedIndexes = new Map();
  const readIndex = async (url, signal) => {
    if (preparedIndexes.has(url)) return preparedIndexes.get(url);
    const response = await fetch(url, { cache: indexCache, signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (!Array.isArray(data?.pages)) throw new Error('Invalid search index');
    if (!signal?.aborted) preparedIndexes.set(url, data);
    return data;
  };
  const preload = (context = {}) => readIndex(indexUrl(), context.signal);

  const mount = (context = {}) => {
    const root = context.root || document;
    if (controllers.has(root)) return controllers.get(root);
    let disposed = false;
    let searchRevision = 0;
    const abortController = new AbortController();
    const cleanups = [];
    const listen = (target, type, listener) => {
      target.addEventListener(type, listener);
      cleanups.push(() => target.removeEventListener(type, listener));
    };
    const routeUrl = new URL(context.url || window.location.href, window.location.href);
    const $ = (s, c = root) => c.querySelector(s);
    const options = configureSearch(root, routeUrl);
    const { savedSearch } = options;
    const url = new URL(routeUrl.href);
    const handoff = url.hash.startsWith('#site-search=') ? new URLSearchParams(url.hash.slice(1)) : null;
    const explicitQuery = url.searchParams.get('q') ?? handoff?.get('site-search');
    const initialQuery = explicitQuery ?? savedSearch?.query ?? '';
    let selectedCategory = explicitQuery != null ? 'All' : savedSearch?.category || 'All';

    // Save on the active entry, never while disposing after a Back or Forward
    // traversal, when history.state already belongs to the destination.
    const rememberSearch = (query, cleanUrl) => {
      if (disposed || window.location.pathname !== routeUrl.pathname) return;
      try {
        options.save(query, selectedCategory, cleanUrl);
      } catch (_) {
        // Search remains usable if the browser limits history writes.
      }
    };
    if (explicitQuery != null) {
      url.searchParams.delete('q');
      if (handoff) url.hash = '';
      rememberSearch(initialQuery, url.href);
    }

    const headerForm = $('.nav-search', document);
    const headerInput = $('.nav-search-input', document);
    const pageForm = $('#search-page-form');
    const pageInput = $('#search-page-q');
    const results = $('#search-results');
    const status = $('#search-status');
    const filters = $('#search-filters');
    const filterButtons = Array.from(filters?.querySelectorAll('[data-search-category]') || []);
    let currentSearch = { entries: [], query: '', tokens: [] };
    const activeForm = pageForm || headerForm;
    const activeInput = pageInput || headerInput;

    if (!activeForm || !activeInput || !results || !status) return;

    const INDEX_URL = indexUrl();
    const MAX_RESULTS = 50;

    const escapeHtml = (value) => String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');

    const escapeRegExp = (value) => String(value ?? '').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

    const normalizeText = (value) => String(value ?? '')
      .normalize('NFKD')
      .replace(/[\u0300-\u036f]/g, '')
      .toLowerCase()
      .replace(/[\u2019\u2018]/g, "'")
      .replace(/[^a-z0-9]+/g, ' ')
      .trim();

    const tokenize = (query) => {
      const normalized = normalizeText(query);
      if (!normalized) return [];
      return options.tokenize(normalized);
    };

    const highlight = (text, tokens) => {
      const raw = String(text ?? '');
      if (!raw || !tokens.length) return escapeHtml(raw);
      const pattern = [...new Set(tokens)].sort((a, b) => b.length - a.length).map(escapeRegExp).join('|');
      return raw.split(new RegExp(`(${pattern})`, 'ig')).map((part, index) => index % 2
        ? `<mark class="search-highlight">${escapeHtml(part)}</mark>` : escapeHtml(part)).join('');
    };

    const buildSnippet = (text, tokens) => {
      const raw = String(text ?? '').replace(/\s+/g, ' ').trim();
      if (!raw) return '';
      const maxLen = 220;
      if (!tokens.length) {
        return raw.length > maxLen ? raw.slice(0, maxLen).replace(/\s+\S*$/, '') + '…' : raw;
      }

      const lower = raw.toLowerCase();
      let firstIdx = -1;
      for (const token of tokens) {
        if (!token) continue;
        const idx = lower.indexOf(token.toLowerCase());
        if (idx === -1) continue;
        if (firstIdx === -1 || idx < firstIdx) firstIdx = idx;
      }

      if (firstIdx === -1) {
        return raw.length > maxLen ? raw.slice(0, maxLen).replace(/\s+\S*$/, '') + '…' : raw;
      }

      let start = Math.max(0, firstIdx - 60);
      let end = Math.min(raw.length, start + maxLen);
      if (start > 0) {
        const nextSpace = raw.indexOf(' ', start);
        if (nextSpace !== -1 && nextSpace < firstIdx) start = nextSpace + 1;
      }
      if (end < raw.length) {
        const prevSpace = raw.lastIndexOf(' ', end);
        if (prevSpace !== -1 && prevSpace > firstIdx) end = prevSpace;
      }

      let snippet = raw.slice(start, end).trim();
      if (start > 0) snippet = `…${snippet}`;
      if (end < raw.length) snippet = `${snippet}…`;
      return snippet;
    };

    const categoryLabel = (value) => {
      const raw = String(value || '').trim().toLowerCase();
      if (raw === 'portfolio' || raw === 'projects') return 'Projects';
      if (raw === 'games') return 'Games';
      return raw === 'tools' ? 'Tools' : 'Pages';
    };

    let indexPromise = null;
    const loadIndex = () => {
      if (indexPromise) return indexPromise;
      indexPromise = readIndex(INDEX_URL, abortController.signal)
        .then(data => options.preparePages(data.pages))
        .catch((err) => {
          indexPromise = null;
          throw err;
        });
      return indexPromise;
    };

    const scoreEntry = (entry, tokens) => {
      if (!entry || !tokens.length) return 0;
      const titles = [entry.title, ...(entry.titleAliases || [])].map(normalizeText);
      const desc = normalizeText(entry.description);
      const content = normalizeText(entry.content);
      const url = normalizeText(entry.routePath || entry.url);
      const terms = Array.isArray(entry.keywords) ? entry.keywords.map(normalizeText) : [];
      const keywords = terms.join(' ');

      let score = 0;
      for (const token of tokens) {
        const inTitle = titles.some(title => title.includes(token));
        const inDesc = desc.includes(token);
        const inKeywords = keywords.includes(token);
        const inContent = content.includes(token);
        const inUrl = url.includes(token);
        if (!(inTitle || inDesc || inKeywords || inContent || inUrl)) return 0;
        if (inTitle) score += 6;
        else if (inKeywords) score += 5;
        else if (inDesc) score += 3;
        else if (inContent) score += 2;
        else if (inUrl) score += 1;
        if (titles.some(title => title.split(' ').includes(token))) score += 2;
      }
      const phrase = tokens.join(' ');
      if (titles.includes(phrase)) score += 12;
      else if (options.exactKeywords && terms.includes(phrase)) score += 8;
      else if (titles.some(title => title.startsWith(`${phrase} `))) score += 4;
      return score;
    };

    const renderEntry = (entry, tokens) => {
      const url = String(entry.url || '').trim();
      const title = String(entry.title || '').trim();
      const desc = String(entry.description || '').trim();
      const content = String(entry.content || '').trim();
      const badge = categoryLabel(entry.category);
      const snippet = desc ? '' : buildSnippet(content, tokens);
      const download = entry.downloadName ? ' download="' + escapeHtml(entry.downloadName) + '"' : '';
      const displayUrl = options.displayUrl?.(url);

      return `
        <a class="search-result" data-site-route-focus-key="search-${escapeHtml(url)}" href="${escapeHtml(url)}"${download} data-search-result-category="${escapeHtml(badge)}">
          <div class="search-result-head">
            <span class="search-result-title">${highlight(title, tokens)}</span>
            <span class="search-badge">${escapeHtml(options.badge(badge))}</span>
          </div>
          ${displayUrl ? `<div class="search-result-url">${escapeHtml(displayUrl)}</div>` : ''}
          ${desc ? `<p class="search-result-desc">${highlight(desc, tokens)}</p>` : (snippet ? `<p class="search-result-desc">${highlight(snippet, tokens)}</p>` : '')}
        </a>
      `;
    };

    const renderResults = () => {
      const { entries: allEntries, query, tokens } = currentSearch;
      if (filters) filters.hidden = !query || !allEntries.length;
      filterButtons.forEach((button) => {
        const category = button.dataset.searchCategory;
        const count = category === 'All' ? allEntries.length : allEntries.filter((entry) => categoryLabel(entry.category) === category).length;
        if (options.hideEmptyFilters) button.hidden = !count && category !== selectedCategory && category !== 'All';
        button.setAttribute('aria-pressed', String(category === selectedCategory));
        button.setAttribute('aria-label', `${category}, ${count} result${count === 1 ? '' : 's'}`);
        button.innerHTML = `${escapeHtml(category)} <span class="search-filter-count" aria-hidden="true">${count}</span>`;
      });
      if (!query) {
        status.textContent = options.hint;
        results.innerHTML = '';
        return;
      }

      const matches = selectedCategory === 'All' ? allEntries : allEntries.filter((entry) => categoryLabel(entry.category) === selectedCategory);
      const entries = matches.slice(0, MAX_RESULTS);
      const totalMatches = matches.length;
      const scope = selectedCategory === 'All' ? '' : ` in ${selectedCategory}`;

      if (!entries.length) {
        status.textContent = `No results${scope} for “${query}”.`;
        results.innerHTML = `
          <div class="search-result" role="note">
            <div class="search-result-head">
              <span class="search-result-title">No matches</span>
            </div>
            ${allEntries.length
              ? '<p class="search-result-desc">There are matches in other categories.</p><button class="btn-secondary" type="button" data-search-reset-category>Show all results</button>'
              : options.noResults}
          </div>
        `;
        return;
      }

      const shown = entries.length;
      const isTruncated = Number.isFinite(totalMatches) && totalMatches > shown;

      status.textContent = isTruncated
        ? `Showing ${shown} of ${totalMatches} results${scope} for “${query}”.`
        : `${shown} result${shown === 1 ? '' : 's'}${scope} for “${query}”.`;

      results.innerHTML = entries.map((entry) => renderEntry(entry, tokens)).join('');
    };

    const syncInputs = (value, source) => {
      [headerInput, pageInput].forEach((input) => {
        if (!input || input === source) return;
        input.value = value;
      });
    };

    let updateTimer = null;
    const scheduleUpdate = (fn) => {
      if (updateTimer) window.clearTimeout(updateTimer);
      updateTimer = window.setTimeout(fn, 80);
    };

    const lengthBucket = (value) => {
      const length = String(value || '').trim().length;
      if (length === 0) return '0';
      if (length <= 10) return '1-10';
      if (length <= 25) return '11-25';
      if (length <= 50) return '26-50';
      return '51-plus';
    };

    const tokenBucket = (count) => {
      const numeric = Math.max(0, Number(count) || 0);
      if (numeric === 0) return '0';
      if (numeric === 1) return '1';
      if (numeric <= 3) return '2-3';
      if (numeric <= 6) return '4-6';
      return '7-plus';
    };

    const trackSearchEvent = (name, params) => {
      if (typeof window.gaEvent !== 'function') return;
      window.gaEvent(name, params);
    };

    const runSearch = async (query) => {
      window.clearTimeout(updateTimer);
      updateTimer = null;
      const revision = ++searchRevision;
      if (disposed) return null;
      const trimmed = String(query || '').trim();
      // Keep the literal input while scoring the trimmed query.
      syncInputs(query, activeInput);

      const tokens = tokenize(trimmed);
      if (!tokens.length) {
        if (!trimmed) selectedCategory = 'All';
        currentSearch = { entries: [], query: '', tokens: [] };
        results.setAttribute('aria-busy', 'false');
        renderResults();
        return { query: trimmed, tokenCount: 0, totalMatches: 0 };
      }

      status.textContent = 'Searching…';
      results.setAttribute('aria-busy', 'true');
      if (filters) filters.hidden = true;
      let pages;
      try {
        pages = await loadIndex();
      } catch (_) {
        if (disposed || revision !== searchRevision) return null;
        results.setAttribute('aria-busy', 'false');
        status.textContent = 'Search is unavailable right now. Please try again.';
        results.innerHTML = '<div class="search-result" role="note"><button class="btn-secondary" type="button" data-search-retry>Try again</button></div>';
        return null;
      }
      if (disposed || revision !== searchRevision) return null;

      const scored = pages
        .map((entry) => ({ entry, score: scoreEntry(entry, tokens) }))
        .filter((m) => m.score > 0)
        .sort((a, b) => b.score - a.score || String(a.entry.title).localeCompare(String(b.entry.title)));

      const totalMatches = scored.length;
      currentSearch = { entries: scored.map((match) => match.entry), query: trimmed, tokens };
      results.setAttribute('aria-busy', 'false');
      renderResults();
      return { query: trimmed, tokenCount: tokens.length, totalMatches };
    };

    syncInputs(initialQuery);
    activeInput.value = initialQuery;

    const bindForm = (form, input) => {
      if (!form || !input || form.dataset.searchBound === 'yes') return;
      form.dataset.searchBound = 'yes';
      cleanups.push(() => { delete form.dataset.searchBound; });
      listen(form, 'submit', (e) => {
        e.preventDefault();
        rememberSearch(input.value);
        const searchSurface = form === pageForm ? 'search_page' : 'header';
        void runSearch(input.value).then((metrics) => {
          if (!metrics || !metrics.tokenCount) return;
          trackSearchEvent('site_search', {
            query_length_bucket: lengthBucket(metrics.query),
            query_token_bucket: tokenBucket(metrics.tokenCount),
            result_count: metrics.totalMatches,
            search_surface: searchSurface
          });
        });
      });
    };

    const bindInput = (input) => {
      if (!input || input.dataset.searchBound === 'yes') return;
      input.dataset.searchBound = 'yes';
      cleanups.push(() => { delete input.dataset.searchBound; });
      listen(input, 'input', () => {
        searchRevision += 1;
        syncInputs(input.value, input);
        if (options.resetCategoryOnInput || !input.value.trim()) selectedCategory = 'All';
        rememberSearch(input.value);
        scheduleUpdate(() => runSearch(input.value));
      });

      listen(input, 'keydown', (e) => {
        if (e.isComposing || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
        if (e.key === 'ArrowDown' && input === pageInput) {
          e.preventDefault();
          const focusFirst = () => results.querySelector('a[href],button')?.focus();
          if (updateTimer || results.getAttribute('aria-busy') === 'true') {
            void runSearch(input.value).then((metrics) => {
              if (metrics && document.activeElement === input) focusFirst();
            });
          } else {
            focusFirst();
          }
          return;
        }
        if (e.key !== 'Escape') return;
        if (!input.value) return;
        e.preventDefault();
        input.value = '';
        syncInputs('', input);
        selectedCategory = 'All';
        rememberSearch('');
        void runSearch('');
      });
    };

    bindForm(headerForm, headerInput);
    bindForm(pageForm, pageInput);
    bindInput(headerInput);
    bindInput(pageInput);

    filterButtons.forEach((button) => listen(button, 'click', () => {
      selectedCategory = button.dataset.searchCategory;
      rememberSearch(activeInput.value);
      renderResults();
    }));

    listen(results, 'keydown', (e) => {
      if (e.isComposing || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || !['ArrowDown', 'ArrowUp', 'Escape'].includes(e.key)) return;
      const items = Array.from(results.querySelectorAll('a[href],button'));
      const current = items.indexOf(e.target);
      if (current < 0) return;
      e.preventDefault();
      if (e.key === 'Escape' || (current === 0 && e.key === 'ArrowUp')) activeInput.focus();
      else items[current + (e.key === 'ArrowDown' ? 1 : -1)]?.focus();
    });

    listen(results, 'click', (event) => {
      if (event.target.closest('[data-search-retry]')) {
        void runSearch(activeInput.value);
        return;
      }
      if (event.target.closest('[data-search-reset-category]')) {
        selectedCategory = 'All';
        rememberSearch(activeInput.value);
        renderResults();
        filterButtons[0]?.focus();
        return;
      }
      if (event.target.closest('a[href]')) rememberSearch(activeInput.value);
      const result = event.target.closest('a.search-result[href]');
      if (!result || !results.contains(result)) return;
      const resultLinks = Array.from(results.querySelectorAll('a.search-result[href]'));
      const position = resultLinks.indexOf(result) + 1;
      if (position <= 0) return;
      const category = String(result.dataset.searchResultCategory || 'Pages')
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 40) || 'pages';
      trackSearchEvent('site_search_result_click', {
        result_category: category,
        result_position: position
      });
    });

    // Initial run
    const ready = runSearch(activeInput.value).then((metrics) => {
      if (!metrics || !metrics.tokenCount) return;
      trackSearchEvent('site_search', {
        query_length_bucket: lengthBucket(metrics.query),
        query_token_bucket: tokenBucket(metrics.tokenCount),
        result_count: metrics.totalMatches,
        search_surface: 'landing'
      });
    });
    const controller = {
      ready,
      dispose() {
        if (disposed) return;
        options.dispose?.(activeInput.value, selectedCategory);
        disposed = true;
        searchRevision += 1;
        abortController.abort();
        if (updateTimer) window.clearTimeout(updateTimer);
        cleanups.splice(0).reverse().forEach((cleanup) => cleanup());
        controllers.delete(root);
      }
    };
    controllers.set(root, controller);
    context.cleanup?.(() => controller.dispose());
    return controller;
  };
  window.SiteSearch = Object.freeze({ mount, preload });
  if (window.SiteRoutes?.register) {
    window.SiteRoutes.register('search:search', {
      preload,
      async mount(context) {
        window.SiteContent?.mount(context);
        await mount(context)?.ready;
      }
    });
  } else {
    mount();
  }
})();
