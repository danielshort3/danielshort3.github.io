/* Named resumes in the authenticated Short Links workspace. */
(() => {
  'use strict';

  const ENDPOINT = '/api/short-links/_resumes';
  const MAX_PAGES = 40;
  const STORAGE_KEY = 'shortlinks_resume_request_v1';
  const EDITIONS = { personal: 'Personal', tourism: 'Tourism', analytics: 'Analytics', 'data-science': 'Data Science' };
  let workspaceCount = 0;
  const ICONS = {
    eye: 'M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12zm13 0a3 3 0 1 1-6 0 3 3 0 0 1 6 0z',
    close: 'm6 6 12 12M18 6 6 18',
    add: 'M12 5v14M5 12h14', back: 'm14 5-7 7 7 7', next: 'm9 5 7 7-7 7',
    down: 'm5 9 7 7 7-7', up: 'm5 15 7-7 7 7', search: 'M20.5 20.5l-5-5M17.5 10.5a7 7 0 1 1-14 0 7 7 0 0 1 14 0',
    copy: 'M8 7V4a1 1 0 0 1 1-1h9a2 2 0 0 1 2 2v12h-3M5 7h10a2 2 0 0 1 2 2v11a1 1 0 0 1-1 1H5a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2z',
    qr: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h3v3h4v4h-3M14 19v2M20 14h1',
    refresh: 'M20 5v5h-5M20 10a8 8 0 1 0 0 6', edit: 'm14 5 5 5M4 16 16 4a2 2 0 0 1 3 0l1 1a2 2 0 0 1 0 3L8 20l-5 1z'
  };
  const dateFormat = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', year: 'numeric' });

  function element(tag, className, text){
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function icon(name){
    const node = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    node.setAttribute('class', 'resume-icon');
    node.setAttribute('viewBox', '0 0 24 24');
    node.setAttribute('aria-hidden', 'true');
    node.setAttribute('fill', 'none');
    node.setAttribute('stroke', 'currentColor');
    node.setAttribute('stroke-width', '1.8');
    node.setAttribute('stroke-linecap', 'round');
    node.setAttribute('stroke-linejoin', 'round');
    const path = document.createElementNS(node.namespaceURI, 'path');
    path.setAttribute('d', ICONS[name]);
    node.append(path);
    return node;
  }

  function button(label, click, classes = '', symbol = ''){
    const node = element('button', 'resume-button ' + classes);
    node.type = 'button';
    node.setAttribute('aria-label', label);
    if (symbol) node.append(icon(symbol));
    if (classes.includes('is-icon')) node.title = label;
    else node.append(document.createTextNode(label));
    node.addEventListener('click', click);
    return node;
  }

  function selectField(label, values, value, onChange, key){
    const field = element('label', 'resume-field');
    const select = element('select');
    for (const [id, name] of values) select.add(new Option(name, id));
    select.value = value;
    select.dataset.resumeFocus = key;
    select.addEventListener('change', () => onChange(select.value));
    field.append(element('span', 'resume-field-label', label), select);
    return field;
  }

  function searchField(label, value, change, key){
    const field = element('label', 'resume-search');
    const input = element('input');
    input.type = 'search';
    input.placeholder = label;
    input.autocomplete = 'off';
    input.setAttribute('aria-label', label);
    input.dataset.resumeFocus = key;
    input.value = value;
    input.addEventListener('input', () => change(input.value));
    field.append(icon('search'), input);
    return field;
  }

  function lastOpen(summary){
    const time = Date.parse(summary.lastOpenedAt);
    if (!Number.isFinite(time)) return element('span', '', summary.totalOpens || summary.opens ? 'Date unavailable' : 'Never opened');
    const result = element('time', '', dateFormat.format(time));
    result.dateTime = summary.lastOpenedAt;
    result.title = new Date(time).toLocaleString();
    return result;
  }

  function pageRef(page){
    return page.slug ? { slug: page.slug } : { target: page.target };
  }

  function targetKey(target){
    return target && JSON.stringify([target.edition, target.id, target.search || '', target.hash || '']);
  }

  function destinationUrl(page){
    const value = page.destination;
    if (!value) return null;
    // Some older fixed paths predate absolute catalog URLs.
    const base = /^\/(?:tourism|analytics|data-science)(?:[/?#]|$)/.test(value) ? 'https://danielshort.me' : 'https://www.danielshort.me';
    try { return new URL(value, base); } catch { return null; }
  }

  function pageWebsite(page){
    if (Object.hasOwn(EDITIONS, page.target?.edition)) return page.target.edition;
    const url = destinationUrl(page);
    if (!url || !['https://danielshort.me', 'https://www.danielshort.me'].includes(url.origin)) return '';
    const prefix = url.pathname.split('/')[1];
    return Object.hasOwn(EDITIONS, prefix) ? prefix : 'personal';
  }

  function websiteLabel(page){
    return EDITIONS[pageWebsite(page)] || destinationUrl(page)?.host || 'Saved destination';
  }

  function snapshotUrl(site, path){
    if (typeof path !== 'string' || !Object.hasOwn(EDITIONS, site)) return '';
    const prefix = site === 'personal' ? '/img/resume-previews/' : '/' + site + '/_previews/';
    if (!path.startsWith(prefix) || !/^[a-f0-9]{20}\.webp$/.test(path.slice(prefix.length))) return '';
    return site === 'personal' ? path : 'https://danielshort.me' + path;
  }

  function samePage(a, b){
    if (a.slug && b.slug) return a.slug === b.slug;
    if (a.target && b.target) return a.target.id === b.target.id && a.target.edition === b.target.edition &&
      (a.target.search || '') === (b.target.search || '') && (a.target.hash || '') === (b.target.hash || '');
    // A printed fixed URL can represent a catalog row. Keep its full query and section.
    if (!a.destination || !b.destination) return false;
    if (a.destination === b.destination) return true;
    const fixed = destinationUrl(a);
    return !!fixed && fixed.href === destinationUrl(b)?.href;
  }

  function shortUrl(page){
    return window.ShortLinksClient.publicUrl(page.slug);
  }

  function usable(page){
    return !!page.slug && (!page.status || page.status === 'active') &&
      !(page.expiresAt && Number(page.expiresAt) * 1000 <= Date.now());
  }

  function pageLabel(page, pages){
    const label = page.label;
    if (!pages.some(other => other !== page && other.label.trim().toLowerCase() === label.trim().toLowerCase())) return label;
    const site = websiteLabel(page);
    const sameSite = pages.some(other => other !== page && other.label.trim().toLowerCase() === label.trim().toLowerCase() && websiteLabel(other) === site);
    return label + ' · ' + site + (sameSite && page.slug ? ' · ' + page.slug : '');
  }

  function bulkText(pages){
    return pages.filter(usable).map(page => pageLabel(page, pages) + ': ' + shortUrl(page)).join('\n');
  }

  function printQrImage(code, label, address){
    const image = document.createElement('canvas');
    image.width = code.width;
    const ctx = image.getContext('2d');
    const textWidth = image.width - 56;
    const titleFont = '600 38px Arial, sans-serif';
    ctx.font = titleFont;
    const lines = [];
    let line = '';
    for (const word of label.trim().split(/\s+/)) {
      const next = line ? line + ' ' + word : word;
      if (line && ctx.measureText(next).width > textWidth) { lines.push(line); line = word; }
      else line = next;
    }
    if (line) lines.push(line);
    image.height = code.height + lines.length * 48 + 68;
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, image.width, image.height);
    ctx.drawImage(code, 0, 0);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#102c46';
    ctx.font = titleFont;
    lines.forEach((text, i) => ctx.fillText(text, image.width / 2, code.height + i * 48, textWidth));
    ctx.font = '34px Arial, sans-serif';
    ctx.fillText(address, image.width / 2, code.height + lines.length * 48 + 4, textWidth);
    return image;
  }

  function downloadQr(canvas, filename){
    const link = element('a');
    link.download = filename;
    link.href = canvas.toDataURL('image/png');
    link.click();
  }

  function endpoint(id){
    return ENDPOINT + '/' + encodeURIComponent(id);
  }

  function locationFor(id, view){
    const url = new URL(location.href);
    for (const key of ['mode', 'link', 'section', 'batch', 'resume', 'view']) url.searchParams.delete(key);
    if (id) url.searchParams.set('resume', id);
    if (id && id !== 'new' && view !== 'links') url.searchParams.set('view', view);
    return url;
  }

  function currentRoute(){
    const params = new URLSearchParams(location.search);
    const id = params.get('resume') || '';
    // Older Ready to paste bookmarks open the same selected-page list as Links.
    const view = id === 'new' ? 'new' : !id ? 'list' : params.get('view') === 'performance' ? 'performance' : 'links';
    return { id, view };
  }

  function mount({ root, request, loadCatalog, pageUrl, drawQr, copy, hasAccess, getCredential, onLinksChanged,
    embedded = false, managementRoot, applicationTitle = '', applicationCompany = '', navigation: routing, journalKey = STORAGE_KEY, onSaved, onRemoved, getApplicationLinks, qrEditorUrl }){
    if (!root) return null;
    const readRoute = routing?.read || currentRoute;
    const routeHref = routing?.href || locationFor;
    const previewId = 'resume-page-preview-' + ++workspaceCount;
    let active = false;
    let epoch = 0;
    let navigation = 0;
    let id = '';
    let view = 'list';
    let list = [];
    let record = null;
    let draft = null;
    let catalog = null;
    let catalogError = '';
    let loading = false;
    let loadError = '';
    let listQuery = '';
    let edition = 'personal';
    let pageQuery = '';
    let pickerPages = null;
    let settings = null;
    let qrSlug = '';
    let sourceSequence = 0;
    let sourceBusy = false;
    let sourcePages = [];
    let editingCopiedPages = false;
    let defaultChosen = false;
    let owner = '';
    let pending = null;
    let flight = null;
    let version = 0;
    let savedVersion = 0;
    let saveError = null;
    let feedback = '';
    let feedbackTone = '';
    let manualCopy = '';
    let latestRoute = '';
    let routeIntent = 0;
    let removal = null;
    let historySlug = '';
    let historyKey = '';
    let historyHost = null;
    let historyViewer = null;
    let displayedRoute = '';
    let applicationLinks = [];
    let applicationLinksOwner = '';
    let applicationLinksVersion = 0;
    const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
    let updatePreviewLayout, previewWidth;
    const previewResize = embedded ? new ResizeObserver(([entry]) => {
      if (entry.contentRect.width === previewWidth) return;
      previewWidth = entry.contentRect.width;
      updatePreviewLayout?.();
    }) : null;
    previewResize?.observe(root);

    function editableResume(resume){
      return {
        title: resume ? resume.title || '' : applicationTitle.trim().slice(0, 160), defaultEdition: resume?.defaultEdition || 'personal',
        sourceId: '', pages: (resume?.pages || []).filter(page => page.selected !== false)
      };
    }

    function notify(text, tone = ''){
      feedback = text;
      feedbackTone = tone;
      const node = root.querySelector('.resume-status');
      if (node) {
        node.textContent = text;
        node.dataset.tone = tone;
      }
    }

    function clearJournal(){
      try { sessionStorage.removeItem(journalKey); } catch {}
    }

    function journal(){
      if (!owner || !pending) return;
      try {
        const pages = draft.pages.map(({ label, destination, target, slug, status }) => ({ label, destination, target, slug, status }));
        sessionStorage.setItem(journalKey, JSON.stringify({ owner, pending, draft: { ...draft, pages }, version }));
      } catch {}
    }

    function readJournal(){
      if (!owner) return null;
      try {
        const saved = JSON.parse(sessionStorage.getItem(journalKey));
        if (!saved) return null;
        if (saved.owner !== owner) { clearJournal(); return null; }
        return saved.pending?.id === id && saved.pending.body?.requestId && Array.isArray(saved.draft?.pages) ? saved : null;
      } catch { return null; }
    }

    function current(token){
      return epoch === token && hasAccess() && root.isConnected;
    }

    async function loadPages(refresh = false){
      const token = epoch;
      try {
        const data = await loadCatalog(refresh);
        if (!current(token)) return;
        catalog = data;
        catalogError = '';
      } catch (err) {
        if (!current(token)) return;
        catalogError = err.message || 'Could not load website pages.';
      }
      if (active && ['new', 'links'].includes(view)) render();
    }

    function restoreSelection(){
      draft.pages = draft.pages.map(page => record.pages.find(saved => samePage(saved, page)) || page);
    }

    function removePage(page){
      if (pickerPages || record?.removalPending || removal?.busy) return;
      const index = draft.pages.findIndex(entry => samePage(entry, page));
      if (index < 0) return;
      draft.pages.splice(index, 1);
      if (qrSlug === page.slug) qrSlug = '';
      const next = draft.pages[index] || draft.pages[index - 1];
      change();
      focusControl(next ? 'remove-page-' + selectionKey(next) : 'add-pages');
    }

    function openPicker(){
      if (pickerPages || record?.removalPending || removal?.busy || sourceBusy) return;
      pickerPages = [...draft.pages];
      edition = managementRoot ? '' : draft.defaultEdition;
      pageQuery = '';
      render();
      focusControl(embedded ? 'website' : 'page-filter', false);
    }

    function closePicker(apply){
      if (!pickerPages) return;
      const edited = pickerPages;
      pickerPages = null;
      // An autosave can finish while this picker is open. Resolve new targets to their issued codes.
      const changed = edited.length !== draft.pages.length || edited.some((page, i) => !samePage(page, draft.pages[i] || {}));
      if (apply && changed) {
        draft.pages = edited.map(page => record?.pages.find(saved => samePage(saved, page)) || page);
        if (qrSlug && !draft.pages.some(page => page.slug === qrSlug)) qrSlug = '';
        change();
      } else render();
      focusControl('add-pages');
    }

    function change(){
      version++;
      feedback = '';
      if (pending) journal();
      if (id !== 'new' && !saveError && !flight) void save();
      else render();
    }

    function changeUrl(nextId, nextView, replace){
      if (routing?.write) { routing.write(nextId, nextView, replace); return; }
      const url = routeHref(nextId, nextView);
      if (url.href !== location.href) {
        history[replace ? 'replaceState' : 'pushState'](history.state, '', url);
      }
    }

    async function go(nextId, nextView = 'links', replace = false){
      if (removal?.busy) return;
      const intent = ++routeIntent;
      if (id !== nextId && (flight || pending || (record && savedVersion !== version))) {
        if (!await flush()) return;
      }
      if (!active || intent !== routeIntent) return;
      changeUrl(nextId, nextView, replace);
      await openRoute();
      if (intent === routeIntent && id === nextId && view === nextView) focusHeading();
    }

    function focusHeading(){
      if (!active) return;
      const title = root.querySelector('.resume-title, [data-resume-issued-heading]');
      title?.focus({ preventScroll: true });
      if (!title) return;
      const { top, bottom } = title.getBoundingClientRect();
      const port = root.closest('.site-frame__viewport')?.getBoundingClientRect();
      const header = document.querySelector('header.site-header, [data-site-shell-header]')?.getBoundingClientRect();
      if (top < Math.max(0, port?.top || 0, header?.bottom || 0) || bottom > Math.min(innerHeight, port?.bottom ?? innerHeight)) {
        title.scrollIntoView({ block: 'center' });
      }
    }

    function routeLink(text, nextId, nextView, classes = ''){
      const link = element('a', classes, text);
      link.href = String(routeHref(nextId, nextView));
      link.addEventListener('click', event => {
        if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        void go(nextId, nextView);
      });
      return link;
    }

    function makeJob(){
      const body = { requestId: crypto.randomUUID(), title: draft.title.trim(), defaultEdition: draft.defaultEdition, pages: draft.pages.map(pageRef) };
      if (record) body.revision = record.revision;
      else if (draft.sourceId) body.sourceResumeId = draft.sourceId;
      return { id, version, body };
    }

    async function save(){
      if (!draft || !hasAccess() || saveError || record?.removalPending) return;
      if (flight) return flight;
      if (!pending && record && savedVersion === version) return;
      if (!pending) pending = makeJob();
      const job = pending;
      const creating = job.id === 'new';
      const token = epoch;
      journal();
      flight = (async () => {
        try {
          const response = await request(creating ? ENDPOINT : endpoint(job.id), { method: creating ? 'POST' : 'PATCH', body: job.body });
          if (!current(token)) return;
          if (creating || record?.summary?.linkCount !== response.resume?.summary?.linkCount) onLinksChanged?.();
          if (id !== job.id) return;
          record = response.resume;
          if (version === job.version || creating) draft = editableResume(record);
          else restoreSelection();
          const index = list.findIndex(item => item.id === record.id);
          if (index === -1) list.unshift(record);
          else list[index] = record;
          savedVersion = job.version;
          pending = null;
          clearJournal();
          if (creating) {
            id = record.id;
            view = 'links';
            edition = draft.defaultEdition;
            if (active && readRoute().id === job.id) changeUrl(id, view, true);
            latestRoute = id + '/' + view;
            void refreshApplicationLinks();
          }
          if (onSaved) {
            const saved = record;
            queueMicrotask(() => { if (current(token)) onSaved(saved, { created: creating }); });
          }
        } catch (err) {
          if (!current(token) || id !== job.id) return;
          saveError = { message: err.message || 'The save could not be confirmed.', conflict: err.status === 409 };
          if (err.status >= 400 && err.status < 500 && err.status !== 408 && err.status !== 429) {
            pending = null;
            clearJournal();
          }
        } finally {
          if (current(token) && id === (creating && !pending && !saveError ? record?.id : job.id)) {
            flight = null;
            if (!saveError && savedVersion !== version && record) void save();
            if (active) {
              render();
              if (creating && !saveError) focusHeading();
            }
          }
        }
      })();
      render();
      return flight;
    }

    function retrySave(){
      saveError = null;
      void save();
    }

    async function useSource(sourceId){
      const seq = ++sourceSequence;
      const token = epoch;
      const previousSource = draft.sourceId;
      const previousEdition = draft.defaultEdition;
      pickerPages = null;
      if (!sourceId) {
        sourceBusy = false;
        sourcePages = [];
        draft.sourceId = '';
        draft.pages = [];
        render();
        return;
      }
      const sourceFocused = root.contains(document.activeElement) && document.activeElement.dataset.resumeFocus === 'source';
      sourceBusy = true;
      draft.sourceId = sourceId;
      render();
      if (sourceFocused) focusControl('loading-source');
      try {
        const data = await request(endpoint(sourceId));
        if (!current(token) || seq !== sourceSequence || id !== 'new') return;
        sourcePages = data.resume.pages;
        draft.pages = sourcePages.filter(page => page.selected !== false);
        editingCopiedPages = false;
        if (!defaultChosen) draft.defaultEdition = data.resume.defaultEdition;
        edition = draft.defaultEdition;
        notify('');
      } catch (err) {
        if (!current(token) || seq !== sourceSequence || id !== 'new') return;
        draft.sourceId = previousSource;
        draft.defaultEdition = previousEdition;
        notify(err.message || 'Could not load this resume.', 'error');
      } finally {
        if (current(token) && seq === sourceSequence && id === 'new') {
          const returnFocus = root.contains(document.activeElement) && document.activeElement.dataset.resumeFocus === 'loading-source';
          sourceBusy = false;
          render();
          if (returnFocus) focusControl('source');
        }
      }
    }

    async function openRoute(force = false){
      if (!active || !hasAccess()) return;
      const route = readRoute();
      const routeKey = route.id + '/' + route.view;
      if (!force && latestRoute === routeKey) return;
      const sameRecord = !!record && route.id === id;
      const token = epoch;
      const seq = ++navigation;
      sourceSequence++;
      latestRoute = routeKey;
      view = route.view;
      id = route.id;
      settings = null;
      removal = null;
      pickerPages = null;
      historySlug = '';
      if (view !== 'performance' || !sameRecord) releaseHistory();
      qrSlug = '';
      feedback = '';
      manualCopy = '';
      loadError = '';
      if (sameRecord && !force) {
        render();
        if (view === 'performance') void refreshPerformance();
        return;
      }
      record = null;
      applicationLinks = [];
      applicationLinksVersion++;
      draft = null;
      flight = pending = saveError = null;
      version = savedVersion = 0;
      loading = true;
      sourceBusy = false;
      sourcePages = [];
      editingCopiedPages = false;
      defaultChosen = false;
      render();
      try {
        if (!owner && getCredential?.()) {
          const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(getCredential()));
          if (!current(token) || seq !== navigation) return;
          owner = Array.from(new Uint8Array(bytes), byte => byte.toString(16).padStart(2, '0')).join('');
        }
        if (!id || id === 'new') {
          const data = await request(ENDPOINT);
          if (!current(token) || seq !== navigation) return;
          list = Array.isArray(data.resumes) ? data.resumes : [];
        } else {
          const data = await request(endpoint(id));
          if (!current(token) || seq !== navigation) return;
          record = data.resume;
          void refreshApplicationLinks();
        }
        if (id) {
          draft = editableResume(record);
          const restored = !record?.removalPending && readJournal();
          if (restored) {
            draft = restored.draft;
            version = restored.version;
            pending = restored.pending;
          }
          edition = draft.defaultEdition;
          pageQuery = '';
          if (pending) void save();
          if (!catalog && view !== 'performance') void loadPages();
        }
      } catch (err) {
        if (current(token) && seq === navigation) loadError = err.message || 'Could not load resumes.';
      } finally {
        if (current(token) && seq === navigation) {
          loading = false;
          render();
        }
      }
    }

    async function refreshPerformance(){
      const token = epoch;
      const seq = ++navigation;
      const target = id;
      notify('Refreshing activity…');
      try {
        const data = await request(endpoint(target));
        if (!current(token) || seq !== navigation || id !== target || view !== 'performance') return;
        if (flight || pending || savedVersion !== version) return;
        record = data.resume;
        draft = editableResume(record);
        notify('');
        render();
      } catch (err) {
        if (current(token) && seq === navigation) notify(err.message || 'Could not refresh activity.', 'error');
      }
    }

    function releaseHistory(){
      historyViewer?.destroy();
      historyViewer = historyHost = null;
      historyKey = '';
    }

    function selectHistory(slug, jump = false){
      historySlug = slug;
      render();
      if (jump) {
        const selector = focusControl('history-destination', false);
        selector?.closest('.resume-history-section')?.scrollIntoView({ block: 'nearest' });
      }
    }

    function renderHistory(section){
      if (historySlug && !record.pages.some(page => page.slug === historySlug)) historySlug = '';
      const area = element('section', 'resume-history-section');
      area.setAttribute('aria-label', 'Click history');
      const controls = element('div', 'resume-history-controls');
      const choices = [['', 'All resume links'], ...record.pages.map(page => [page.slug, pageLabel(page, record.pages)])];
      controls.append(selectField('Show clicks for', choices, historySlug, slug => selectHistory(slug), 'history-destination'));
      const key = JSON.stringify([id, historySlug]);
      if (key !== historyKey) {
        releaseHistory();
        historyKey = key;
        historyHost = element('div', 'resume-history-host');
      }
      area.append(controls, historyHost);
      section.append(area);
    }

    function mountHistory(){
      if (!historyHost?.isConnected || historyViewer) return;
      if (!window.ShortLinksHistory) {
        historyHost.textContent = 'Click history could not load. Refresh the page to try again.';
        return;
      }
      historyViewer = window.ShortLinksHistory.mount(historyHost, {
        ...(historySlug ? { slug: historySlug } : { resumeId: id }), request, title: 'Click history'
      });
    }

    function titleNode(text){
      const title = element('h2', 'resume-title', text);
      title.tabIndex = -1;
      title.dataset.resumeFocus = 'view-heading';
      return title;
    }

    function backLink(text, target, targetView){
      const back = routeLink('', target, targetView, 'resume-back');
      back.append(icon('back'), document.createTextNode(text));
      return back;
    }

    function heading(title, back, action){
      const head = element('header', 'resume-head');
      const text = element('div', 'resume-heading');
      if (back) text.append(back);
      text.append(titleNode(title));
      head.append(text);
      if (action) {
        const actions = element('div', 'resume-actions');
        actions.append(action);
        head.append(actions);
      }
      return head;
    }

    function newButton(){
      const link = routeLink('', 'new', 'new', 'resume-button is-primary');
      link.append(icon('add'), document.createTextNode('New resume'));
      return link;
    }

    function blank(text){
      return element('p', 'resume-empty', text);
    }

    async function copyValue(text, successMessage){
      if (!text) { notify('There are no active links to copy.', 'error'); return; }
      const token = epoch;
      const route = latestRoute;
      const ok = await copy({ text, statusTarget: root.querySelector('.resume-status'), successMessage });
      if (!current(token) || route !== latestRoute) return;
      if (!ok) { showManualCopy(text); return; }
      if (manualCopy) { manualCopy = ''; render(); }
      notify(successMessage, 'success');
    }

    async function copyLinkedTitle(page, label){
      const address = shortUrl(page);
      const plain = label + ' — ' + address;
      const token = epoch, route = latestRoute;
      if (window.ClipboardItem && navigator.clipboard?.write) {
        try {
          const link = element('a', '', label);
          link.href = address;
          await navigator.clipboard.write([new ClipboardItem({
            'text/html': new Blob([link.outerHTML], { type: 'text/html' }),
            'text/plain': new Blob([plain], { type: 'text/plain' })
          })]);
          if (current(token) && route === latestRoute) {
            if (manualCopy) { manualCopy = ''; render(); }
            notify('Linked project title copied.', 'success');
          }
          return;
        } catch { /* Browsers without rich clipboard access can still copy the title and URL as text. */ }
      }
      if (current(token) && route === latestRoute) await copyValue(plain, 'Title and URL copied as plain text.');
    }

    function showManualCopy(text){
      manualCopy = text;
      notify('Clipboard access was blocked. Select and copy the links below.', 'error');
      render();
      const input = root.querySelector('.resume-copy-fallback textarea');
      input?.focus();
      input?.select();
    }

    async function copyListed(resume, control){
      const token = epoch;
      const seq = navigation;
      control.disabled = true;
      try {
        const data = await request(endpoint(resume.id));
        if (!current(token) || seq !== navigation || !active) return;
        const text = bulkText(data.resume.pages.filter(page => page.selected !== false));
        await copyValue(text, 'Resume links copied.');
      } catch (err) {
        if (current(token) && seq === navigation) notify(err.message || 'Could not copy the links.', 'error');
      } finally { control.disabled = false; }
    }

    function table(headings, label){
      const grid = element('table', 'resume-table');
      grid.setAttribute('aria-label', label);
      const row = grid.createTHead().insertRow();
      for (const label of headings) {
        const cell = element('th', '', label);
        cell.scope = 'col';
        row.append(cell);
      }
      grid.createTBody();
      return grid;
    }

    function cell(row, label, node){
      const item = row.insertCell();
      item.dataset.label = label;
      item.append(node);
      return item;
    }

    async function editResume(item){
      if (id !== item.id || view !== 'links') await go(item.id, 'links');
      if (!active || id !== item.id || view !== 'links' || !draft || removal?.busy || record?.removalPending) return;
      removal = null;
      pickerPages = null;
      settings = { title: draft.title, defaultEdition: draft.defaultEdition };
      render();
      focusControl('rename', false);
    }

    function askRemove(item, origin){
      if (removal?.busy || (record?.id === item.id && (flight || pending || saveError))) return;
      settings = null;
      pickerPages = null;
      removal = { id: item.id, title: item.title, origin, busy: false, loading: true, count: null, deleteLinks: false, error: '', conflict: false };
      render();
      focusControl('remove-cancel', false);
      void loadRemoval(removal);
    }

    async function loadRemoval(job){
      const token = epoch;
      job.loading = true;
      job.error = '';
      try {
        const { resume } = await request(endpoint(job.id));
        if (!current(token) || removal !== job) return;
        job.title = resume.title;
        job.revision = resume.revision;
        job.count = resume.summary.linkCount;
        job.locked = !!resume.removalPending;
        job.deleteLinks = job.locked;
      } catch (err) {
        if (!current(token) || removal !== job) return;
        job.error = err.message || 'Could not check the issued links.';
      } finally {
        if (current(token) && removal === job) { job.loading = false; render(); }
      }
    }

    function cancelRemove(){
      if (!removal || removal.busy) return;
      const origin = removal.origin;
      removal = null;
      render();
      if (origin instanceof HTMLElement && origin.isConnected) origin.focus();
      else focusControl(typeof origin === 'string' ? origin : 'add-pages');
    }

    async function removeResume(job){
      if (removal !== job || job.busy || job.conflict || job.loading || job.count === null) return;
      const token = epoch;
      job.busy = true;
      job.error = '';
      render();
      let deletedCount = null;
      try {
        const body = { revision: job.revision };
        if (job.deleteLinks) Object.assign(body, { deleteLinks: true, expectedLinkCount: job.count });
        const result = await request(endpoint(job.id), { method: 'DELETE', body });
        deletedCount = result.deletedLinkCount;
      } catch (err) {
        if (!current(token)) return;
        // Retrying after an interrupted successful removal also completes the action.
        if (err.status !== 404) {
          job.busy = false;
          job.conflict = err.status === 409;
          if (!job.conflict) job.locked = true;
          job.error = job.conflict ? 'This resume has changed. Review its latest details before removing it.' : err.message || 'Could not remove this resume. Try again.';
          if (removal === job) { render(); focusControl(job.conflict ? 'remove-review' : 'confirm-remove'); }
          return;
        }
      }
      if (!current(token)) return;
      if (job.deleteLinks) onLinksChanged?.();
      list = list.filter(item => item.id !== job.id);
      if (removal === job) removal = null;
      if (embedded) {
        if (id === job.id) {
          latestRoute = id = '';
          record = draft = null;
          root.replaceChildren();
        }
        onRemoved?.(job.id);
        return;
      }
      if (!active) {
        if (id === job.id) { latestRoute = ''; record = draft = null; }
        return;
      }
      if (id === job.id) {
        changeUrl('', 'list', true);
        await openRoute(true);
        if (!id) focusHeading();
      } else if (view === 'list') {
        render();
        focusHeading();
      }
      if (current(token) && active && !id) notify(Number.isInteger(deletedCount) && deletedCount > 0
        ? 'Resume and ' + deletedCount + (deletedCount === 1 ? ' issued link removed.' : ' issued links removed.') : 'Resume removed.', 'success');
    }

    function removeConfirmation(){
      const job = removal;
      const box = element('section', 'resume-remove-confirm');
      box.dataset.resumeMotion = 'confirm-' + job.id;
      box.setAttribute('aria-labelledby', 'resume-remove-title');
      const title = element('h3', 'resume-card-head', 'Remove “' + job.title + '”?');
      title.id = 'resume-remove-title';
      box.append(title);
      if (job.count !== null) {
        box.append(element('p', 'resume-deletion-count', job.count + (job.count === 1 ? ' issued link belongs' : ' issued links belong') +
          ' to this resume, including links for previously removed pages.'));
        const choices = element('fieldset', 'resume-deletion-choices');
        choices.append(element('legend', '', 'What should happen to its links?'));
        choices.disabled = job.busy || job.locked || job.conflict;
        for (const [deleting, label] of [[false, 'Keep issued links'], [true, 'Delete all issued links']]) {
          const option = element('label');
          const radio = element('input');
          radio.type = 'radio';
          radio.name = 'resume-delete-scope';
          radio.checked = job.deleteLinks === deleting;
          radio.dataset.resumeFocus = deleting ? 'scope-delete' : 'scope-keep';
          radio.addEventListener('change', () => { if (radio.checked && removal === job) { job.deleteLinks = deleting; render(); } });
          option.append(radio, element('span', '', label));
          choices.append(option);
        }
        box.append(choices, element('p', job.deleteLinks ? 'resume-delete-warning' : 'resume-delete-note', job.deleteLinks
          ? 'Printed short links and QR codes for these shortcuts will stop opening their destinations.'
          : 'Printed links and QR codes will keep working. You can find their click history in All links & QR codes.'));
      } else if (job.loading) box.append(element('p', '', 'Checking issued links…'));
      const actions = element('div', 'resume-confirm-actions');
      const cancel = button('Cancel', cancelRemove, 'is-quiet');
      cancel.dataset.resumeFocus = 'remove-cancel';
      cancel.disabled = job.busy;
      actions.append(cancel);
      if (!job.loading && job.count === null) {
        actions.append(button('Check issued links again', () => { void loadRemoval(job); render(); }, 'is-quiet', 'refresh'));
      } else if (job.conflict) {
        const review = button('Review updated resume', async () => {
          removal = null;
          if (id === job.id) await openRoute(true);
          if (record?.id === job.id && (record.removalPending || embedded)) askRemove(record, job.origin);
          else await editResume(job);
        });
        review.dataset.resumeFocus = 'remove-review';
        actions.append(review);
      } else {
        const confirmLabel = job.locked ? 'Retry removal' : job.deleteLinks ? 'Remove resume and delete links' : 'Remove resume';
        const confirm = button(job.busy ? 'Removing…' : confirmLabel, () => void removeResume(job), 'is-danger');
        confirm.dataset.resumeFocus = 'confirm-remove';
        confirm.disabled = job.busy || job.loading;
        actions.append(confirm);
      }
      box.append(actions);
      if (job.error) {
        const message = element('p', 'resume-remove-message', job.error);
        message.setAttribute('role', 'alert');
        box.append(message);
      }
      box.addEventListener('keydown', event => {
        if (event.key === 'Escape') {
          event.preventDefault();
          cancelRemove();
        }
      });
      return box;
    }

    function manageActions(item, inList){
      const group = element('div', inList ? 'resume-list-actions' : 'resume-manage');
      const edit = button(embedded ? 'Edit resume' : 'Edit', () => void editResume(item), 'is-quiet');
      const removeLabel = item.removalPending ? 'Retry removal' : embedded ? 'Remove resume…' : 'Remove';
      const remove = button(removeLabel, () => askRemove(item, remove.dataset.resumeFocus), 'is-quiet');
      edit.setAttribute('aria-label', inList ? 'Edit ' + item.title : 'Edit resume details');
      remove.setAttribute('aria-label', (item.removalPending ? 'Retry removal of ' : 'Remove ') + item.title);
      edit.dataset.resumeFocus = inList ? 'edit-' + item.id : 'edit-details';
      edit.disabled = !!removal?.busy || !!item.removalPending;
      remove.dataset.resumeFocus = 'remove-' + item.id;
      remove.setAttribute('aria-expanded', String(removal?.id === item.id));
      remove.disabled = !!removal?.busy || (!inList && !!(flight || pending || saveError));
      if (inList) {
        const copyLinks = button('Copy links', e => void copyListed(item, e.currentTarget), 'is-quiet', 'copy');
        copyLinks.setAttribute('aria-label', 'Copy links for ' + item.title);
        copyLinks.disabled = !item.summary?.selectedCount || !!item.removalPending;
        group.append(copyLinks);
      }
      group.append(edit, remove);
      return group;
    }

    function renderList(host){
      const body = host.tBodies[0];
      body.replaceChildren();
      const query = listQuery.trim().toLowerCase();
      const matches = list.filter(item => [item.title, EDITIONS[item.defaultEdition]].join(' ').toLowerCase().includes(query));
      for (const item of matches) {
        const summary = item.summary || {};
        const row = body.insertRow();
        row.className = 'resume-list-row';
        row.dataset.resumeMotion = 'resume-' + item.id;
        const name = element('th', 'resume-name');
        name.scope = 'row';
        const link = routeLink(item.title, item.id, 'links', 'resume-list-link');
        link.append(icon('next'));
        const badge = element('span', 'resume-badge', EDITIONS[item.defaultEdition] || 'Mixed websites');
        badge.dataset.edition = item.defaultEdition || '';
        name.append(link, badge);
        row.append(name);
        const opened = element('div', 'resume-progress');
        const count = summary.linkCount || 0;
        const openedCount = summary.openedLinks || 0;
        opened.append(element('span', '', openedCount + ' of ' + count));
        const bar = element('progress');
        bar.max = Math.max(count, 1);
        bar.value = openedCount;
        bar.setAttribute('aria-label', 'Links opened');
        opened.append(bar);
        cell(row, 'Links opened', opened);
        const countOpens = summary.totalOpens || 0;
        const activity = routeLink(String(countOpens), item.id, 'performance', 'resume-list-link');
        activity.setAttribute('aria-label', 'View performance for ' + item.title + ' (' + countOpens + ' total opens)');
        activity.append(icon('next'));
        cell(row, 'Total opens', activity);
        cell(row, 'Last opened', lastOpen(summary));
        cell(row, 'Actions', manageActions(item, true));
        if (removal?.id === item.id) {
          const confirmRow = body.insertRow();
          confirmRow.className = 'resume-confirm-row';
          const confirmCell = confirmRow.insertCell();
          confirmCell.colSpan = 5;
          confirmCell.append(removeConfirmation());
        }
      }
      if (!matches.length) {
        const message = body.insertRow().insertCell();
        message.colSpan = 5;
        message.append(blank(query ? 'No matching resumes.' : 'Create a resume to choose its pages and track their opens.'));
      }
    }

    function listView(section){
      section.append(heading('My resumes', null, newButton()));
      const wrap = element('div', 'resume-table-wrap');
      const grid = table(['Resume', 'Links opened', 'Total opens', 'Last opened', 'Actions'], 'My resumes');
      grid.classList.add('resume-list');
      const search = searchField('Find a resume', listQuery, value => { listQuery = value; renderList(grid); }, 'resume-filter');
      wrap.append(grid);
      section.append(search, wrap);
      renderList(grid);
    }

    function preview(page, label = page.label){
      let url;
      try { url = new URL(page.destination); } catch {}
      if (!url || !['https:', 'http:'].includes(url.protocol)) return element('strong', '', label);
      const link = element('a', 'resume-preview', label);
      link.href = url.href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.title = 'Preview ' + url.href;
      link.setAttribute('aria-label', 'Preview ' + label + ' destination');
      return link;
    }

    function showApplicationLinks(container){
      container.replaceChildren();
      if (!applicationLinksOwner || applicationLinksOwner !== trackerOwner()) {
        container.hidden = true;
        return;
      }
      for (const { label, href } of applicationLinks) {
        const link = element('a', 'resume-back', label);
        link.href = href;
        container.append(link);
      }
      container.hidden = !applicationLinks.length;
    }

    function trackerOwner(){
      const auth = window.ToolsAuth?.getAuth?.();
      if (!auth || (window.ToolsAuth.authIsValid && !window.ToolsAuth.authIsValid(auth))) return '';
      return String(window.ToolsAuth.getUser?.(auth)?.sub || auth.claims?.sub || '');
    }

    async function refreshApplicationLinks(){
      const seq = ++applicationLinksVersion;
      applicationLinks = [];
      applicationLinksOwner = '';
      const existing = root.querySelector('.resume-application-links');
      if (existing) showApplicationLinks(existing);
      if (embedded || !getApplicationLinks || !record || !active || !hasAccess()) return;
      const subject = trackerOwner();
      if (!subject) return;
      applicationLinksOwner = subject;
      const target = record.id;
      const token = epoch;
      let links;
      try { links = await getApplicationLinks(target); } catch { return; }
      if (!current(token) || record?.id !== target || id !== target || seq !== applicationLinksVersion || trackerOwner() !== subject) return;
      for (const item of Array.isArray(links) ? links : []) {
        if (!item?.href || !item.label) continue;
        let url;
        try { url = new URL(item.href, location.origin); } catch { continue; }
        if (url.origin !== location.origin || !['/tools/resume-suite', '/tools/job-application-tracker'].includes(url.pathname)) continue;
        applicationLinks.push({ label: item.label, href: url.href });
      }
      const container = root.querySelector('.resume-application-links');
      if (active && container) showApplicationLinks(container);
    }

    function detailHead(section){
      if (embedded) {
        section.append(manageActions(record, false));
      } else {
        const head = heading(draft.title, backLink('My resumes', '', 'list'), newButton());
        head.querySelector('.resume-actions').prepend(manageActions(record, false));
        const applications = element('nav', 'resume-application-links');
        applications.setAttribute('aria-label', 'Linked job applications');
        showApplicationLinks(applications);
        head.querySelector('.resume-heading').append(applications);
        section.append(head);
      }
      if (removal) section.append(removeConfirmation());
      if (settings) {
        const form = element('form', 'resume-form resume-settings');
        form.dataset.resumeMotion = 'settings';
        const label = element('label', 'resume-field');
        const input = element('input');
        input.required = true;
        input.maxLength = 160;
        input.value = settings.title;
        input.dataset.resumeFocus = 'rename';
        input.addEventListener('input', () => { settings.title = input.value; });
        label.append(element('span', 'resume-field-label', 'Resume name'), input);
        const website = selectField('Default website', Object.entries(EDITIONS), settings.defaultEdition, value => { settings.defaultEdition = value; }, 'settings-edition');
        const apply = button('Save details', () => {}, 'is-primary');
        apply.type = 'submit';
        const cancel = button('Cancel', () => { settings = null; render(); focusControl('edit-details'); }, 'is-quiet');
        form.append(label, website, apply, cancel);
        form.addEventListener('submit', event => {
          event.preventDefault();
          if (!settings || !form.isConnected) return;
          const title = input.value.trim();
          const defaultEdition = website.querySelector('select').value;
          if (!title) { input.focus(); return; }
          settings = null;
          if (title !== draft.title || defaultEdition !== draft.defaultEdition) {
            draft.title = title;
            draft.defaultEdition = defaultEdition;
            change();
          } else render();
          focusControl('edit-details');
        });
        section.append(form);
      }
      if (embedded) return;
      const tabs = element('nav', 'resume-tabs');
      tabs.setAttribute('aria-label', 'Resume sections');
      for (const [target, label] of [['links', 'Links'], ['performance', 'Performance']]) {
        const tab = routeLink(label, id, target, 'resume-tab');
        if (view === target) tab.setAttribute('aria-current', 'page');
        tabs.append(tab);
      }
      section.append(tabs);
    }

    function chooser(sourceFields, resumeName){
      const creating = id === 'new';
      const chosen = creating ? draft.pages : pickerPages;
      const panel = element('section', 'resume-card resume-picker');
      if (embedded) panel.classList.add('resume-picker--panel');
      panel.id = 'resume-page-picker';
      panel.dataset.resumeMotion = 'picker';
      panel.setAttribute('aria-labelledby', 'resume-picker-title');
      const title = element('h4', 'resume-card-head', 'Choose pages');
      title.id = 'resume-picker-title';
      const filters = element('div', 'resume-picker-filters');
      const pages = element('div', 'resume-page-list');
      const browser = element('div', 'resume-picker-browser');
      const pane = element('aside', 'resume-preview-pane');
      pane.id = previewId;
      pane.setAttribute('aria-label', 'Page preview');
      const placeholder = element('p', 'resume-preview-placeholder', 'Hover over a page or use its Preview button.');
      const content = element('div', 'resume-preview-content');
      if (embedded) pane.append(element('h4', 'resume-preview-title', 'Page preview'));
      pane.append(placeholder, content);
      let currentControl = null;
      let explicit = false;
      let returningFocus = false;
      const sidePreview = () => getComputedStyle(browser).getPropertyValue('--resume-preview-side').trim() === '1';

      function dismissPreview(returnFocus = false){
        const opener = returnFocus && pane.contains(document.activeElement) ? currentControl : null;
        currentControl?.setAttribute('aria-expanded', 'false');
        currentControl = null;
        explicit = false;
        delete pane.dataset.active;
        delete pane.dataset.explicit;
        content.replaceChildren();
        if (opener) {
          returningFocus = true;
          opener.focus({ preventScroll: embedded });
          returningFocus = false;
        }
      }

      function displayPreview(control, page, site, details, fromButton){
        if (returningFocus || (embedded && !fromButton && !sidePreview())) return;
        if (currentControl === control) {
          if (fromButton && explicit) dismissPreview();
          else if (fromButton) {
            explicit = true;
            pane.dataset.explicit = 'true';
            if (embedded && !sidePreview()) pane.querySelector('button')?.focus({ preventScroll: true });
          }
          return;
        }
        dismissPreview();
        currentControl = control;
        explicit = fromButton;
        control.setAttribute('aria-expanded', 'true');
        pane.dataset.active = 'true';
        if (fromButton) pane.dataset.explicit = 'true';
        const heading = element('div', 'resume-preview-heading');
        const title = element('div');
        const address = destinationUrl(page);
        const file = address?.pathname.match(/\.([a-z0-9]{2,5})$/i)?.[1]?.toUpperCase();
        const website = EDITIONS[site] || address?.hostname || 'Saved destination';
        title.append(element('small', '', file ? website + ' · ' + file : website), element('strong', '', page.label));
        const close = button('Close page preview', () => dismissPreview(true), 'is-icon is-quiet', 'close');
        if (details.description) title.append(element('p', 'resume-preview-description', details.description));
        heading.append(title, close);
        const imageContainer = element('div', 'resume-preview-media');
        const fallback = () => imageContainer.replaceChildren(element('p', '', file ? 'No image available for this file.' : 'Page image unavailable.'));
        if (details.preview) {
          const image = element('img');
          image.alt = 'Preview of ' + page.label + ' on ' + website;
          image.referrerPolicy = 'no-referrer';
          image.decoding = 'async';
          image.addEventListener('error', fallback, { once: true });
          image.src = details.preview;
          imageContainer.append(image);
        } else fallback();
        content.append(heading, imageContainer);
        if (address) content.append(element('p', 'resume-preview-address', address.host + address.pathname + address.search + address.hash));
        if (fromButton && embedded && !sidePreview()) close.focus({ preventScroll: true });
        else if (fromButton && !embedded && pane.getBoundingClientRect().top >= pages.getBoundingClientRect().bottom) pane.scrollIntoView({ block: 'nearest' });
      }
      const count = element('span', 'resume-picker-count');
      count.setAttribute('role', 'status');
      const review = element('details', 'resume-selection-review');
      const reviewToggle = element('summary', '', 'Review selected pages');
      const selected = element('ul');
      const defaultWebsite = selectField('Default website', Object.entries(EDITIONS), draft.defaultEdition, value => {
        draft.defaultEdition = value;
        defaultChosen = true;
      }, 'default-website');
      if (resumeName) {
        review.classList.add('resume-settings-disclosure');
        review.open = !!root.querySelector('.resume-view .resume-settings-disclosure[open]');
        reviewToggle.replaceChildren(count, icon('down'));
        const choices = element('div', 'resume-settings-fields');
        choices.append(resumeName, defaultWebsite, selected);
        review.append(reviewToggle, choices);
        review.addEventListener('focusout', event => {
          if (event.relatedTarget && !review.contains(event.relatedTarget)) review.open = false;
        });
      } else review.append(reviewToggle, selected, defaultWebsite);
      const submit = button('', () => {}, 'is-primary resume-create');
      submit.type = 'submit';
      function countPages(){
        const n = chosen.length;
        count.textContent = n + (n === 1 ? ' page selected' : ' pages selected') + (n >= MAX_PAGES - 5 ? ' · maximum ' + MAX_PAGES : '');
        if (!creating) return;
        const label = 'Prepare ' + n + (n === 1 ? ' link' : ' links');
        submit.textContent = label;
        submit.setAttribute('aria-label', label);
        submit.disabled = !n || n > MAX_PAGES || !!(sourceBusy || flight || pending);
        review.hidden = !n && !resumeName;
        if (resumeName) reviewToggle.setAttribute('aria-label', count.textContent + '. Review selection and resume settings');
        selected.replaceChildren(...chosen.map(page => element('li', '', page.label + ' · ' + websiteLabel(page))));
        defaultWebsite.querySelector('select').value = draft.defaultEdition;
      }
      const website = selectField('Website', [['', 'All websites'], ...Object.entries(EDITIONS)], edition, value => {
        edition = value;
        if (creating && edition && !chosen.length && !draft.sourceId && !defaultChosen) draft.defaultEdition = edition;
        showPages();
        pages.scrollTop = 0;
      }, 'website');
      const search = searchField('Find a page', pageQuery, value => {
        pageQuery = value;
        showPages();
        pages.scrollTop = 0;
      }, 'page-filter');
      if (embedded) {
        const find = button('Search pages', () => {
          search.hidden = !search.hidden;
          find.setAttribute('aria-expanded', String(!search.hidden));
          if (!search.hidden) search.querySelector('input').focus();
          else if (pageQuery) {
            pageQuery = '';
            search.querySelector('input').value = '';
            showPages();
            pages.scrollTop = 0;
          }
        }, 'is-icon is-quiet', 'search');
        find.dataset.resumeFocus = 'toggle-page-search';
        search.id = previewId + '-search';
        search.hidden = !pageQuery && root.querySelector('.resume-view .resume-picker--panel .resume-search')?.hidden !== false;
        find.setAttribute('aria-controls', search.id);
        find.setAttribute('aria-expanded', String(!search.hidden));
        filters.append(website, find, search);
      } else filters.append(website, search);
      const actions = element('div', 'resume-picker-actions');
      if (creating) actions.append(resumeName ? review : count, submit);
      else actions.append(count, button('Cancel', () => closePicker(false), 'is-quiet'), button('Apply selection', () => closePicker(true), 'is-primary'));
      let initialPreview = null;
      if (embedded) updatePreviewLayout = () => {
        if (!panel.isConnected) return;
        if (sidePreview()) {
          if (!currentControl) initialPreview?.show();
        } else if (currentControl && !explicit) dismissPreview();
      };
      function addRow(group, page, site, duplicateLabel, details){
        const row = element('div', 'resume-page');
        const choice = element('label', 'resume-page-choice');
        const input = element('input');
        input.type = 'checkbox';
        input.checked = chosen.some(entry => samePage(entry, page));
        const distinction = duplicateLabel ? page.slug || page.destination : '';
        const label = edition ? page.label : page.label + ' · ' + (EDITIONS[site] || websiteLabel(page));
        input.setAttribute('aria-label', distinction ? label + ' · ' + distinction : label);
        input.dataset.resumeFocus = 'pick-' + (page.slug || targetKey(page.target));
        input.addEventListener('change', () => {
          if (!panel.isConnected || (creating ? draft.pages : pickerPages) !== chosen) return;
          const index = chosen.findIndex(entry => samePage(entry, page));
          if (input.checked && index < 0) {
            if (chosen.length >= MAX_PAGES) {
              input.checked = false;
              count.textContent = chosen.length + ' pages selected. Remove a page before adding another.';
              return;
            }
            if (creating && !chosen.length && !draft.sourceId && !defaultChosen && EDITIONS[site]) draft.defaultEdition = site;
            chosen.push(page);
          } else if (!input.checked && index >= 0) chosen.splice(index, 1);
          countPages();
          if (!embedded) dismissPreview();
          animate(input, [{ transform: 'scale(.84)' }, { transform: 'none' }], 'resume-check');
        });
        const text = element('span', 'resume-page-copy');
        text.append(element('strong', '', page.label));
        if (distinction) text.append(element('small', 'resume-badge', page.slug && !record ? 'Source code ' + page.slug : distinction));
        if (!creating && draft.pages.some(entry => samePage(entry, page))) text.append(element('small', 'resume-badge', 'On this resume'));
        choice.append(input, text);
        const show = button('Preview ' + label, () => displayPreview(show, page, site, details, true), 'is-icon is-quiet resume-preview-toggle', 'eye');
        show.setAttribute('aria-expanded', 'false');
        show.setAttribute('aria-controls', previewId);
        show.dataset.resumeFocus = 'preview-' + (page.slug || targetKey(page.target));
        // Open one representative real page in the desktop preview without fetching every thumbnail.
        if (embedded) {
          const priority = Number(!!details.preview) * 2 + Number(input.checked);
          if (!initialPreview || priority > initialPreview.priority) initialPreview = { priority, show: () => displayPreview(show, page, site, details, false) };
        }
        row.addEventListener('pointerenter', event => {
          if (event.pointerType === 'mouse') displayPreview(show, page, site, details, false);
        });
        row.addEventListener('focusin', event => {
          if (event.target.matches(':focus-visible')) displayPreview(show, page, site, details, false);
        });
        row.append(choice, show);
        group.append(row);
      }
      function showPages(){
        dismissPreview();
        initialPreview = null;
        pages.replaceChildren();
        const query = pageQuery.trim().toLowerCase();
        let matches = 0;
        for (const site of edition ? [edition] : [...Object.keys(EDITIONS), '']) {
          const issued = (record?.pages || sourcePages).filter(page => pageWebsite(page) === site);
          const shownSlugs = new Set();
          const previews = new Map();
          const entries = (catalog?.editions?.[site] || []).map(item => {
            const targetPage = { label: item.label, destination: String(pageUrl(item, site)), target: { id: item.id, edition: site } };
            previews.set(destinationUrl(targetPage)?.href, { preview: snapshotUrl(site, item.preview), description: item.description || '' });
            const matching = issued.filter(entry => samePage(entry, targetPage));
            const saved = matching.find(entry => draft.pages.some(selected => selected.slug === entry.slug)) || matching[0];
            if (saved) shownSlugs.add(saved.slug);
            return { page: saved || targetPage, group: item.group || 'Pages' };
          });
          for (const saved of issued) {
            if (!shownSlugs.has(saved.slug)) entries.push({ page: saved, group: 'Previously issued' });
          }
          const groups = new Map();
          for (const { page, group } of entries) {
            if (query && ![page.label, page.slug, page.destination, group, EDITIONS[site]].join(' ').toLowerCase().includes(query)) continue;
            if (!groups.has(group)) groups.set(group, []);
            groups.get(group).push(page);
          }
          for (const [name, rows] of groups) {
            const group = element('div', 'resume-group');
            const allSitesLabel = site ? EDITIONS[site] + ' · ' + name : 'Other saved destinations';
            if (!edition || groups.size > 1) group.append(element('h5', 'resume-group-title', edition ? name : allSitesLabel));
            for (const page of rows) {
              const duplicate = entries.some(entry => entry.page !== page && entry.page.label === page.label);
              addRow(group, page, site, duplicate, previews.get(destinationUrl(page)?.href) || {});
            }
            pages.append(group);
            matches += rows.length;
          }
        }
        const unavailable = (catalog?.unavailableEditions || []).filter(site => !edition || site === edition);
        if (catalogError || unavailable.length) {
          const error = element('div', 'resume-empty');
          error.append(element('span', '', catalogError || 'Pages temporarily unavailable for ' + unavailable.map(site => EDITIONS[site]).join(', ') + '.'),
            button('Retry page list', () => void loadPages(true), 'is-quiet', 'refresh'));
          pages.append(error);
        }
        if (!matches && !catalogError && !unavailable.length) pages.append(blank(!catalog ? 'Loading pages…' : query ? 'No matching pages.' : 'No pages on this website.'));
        if (embedded && initialPreview) requestAnimationFrame(() => { if (panel.isConnected) updatePreviewLayout?.(); });
      }
      panel.addEventListener('keydown', event => {
        if (event.key === 'Escape') {
          event.preventDefault();
          if (review.open && review.contains(event.target)) { review.open = false; reviewToggle.focus(); }
          else if (currentControl) dismissPreview(true);
          else if (!creating) closePicker(false);
        }
        if (event.key === 'Enter' && event.target.type === 'search') event.preventDefault();
      });
      countPages();
      if (!embedded && creating && draft.sourceId && !editingCopiedPages && chosen.length) {
        title.textContent = 'Copied pages';
        selected.className = 'resume-copied-pages';
        const change = button('Change pages', () => {
          editingCopiedPages = true;
          render();
          focusControl('page-filter', false);
        }, 'is-quiet');
        actions.insertBefore(change, submit);
        panel.append(title, selected, actions);
        return panel;
      }
      showPages();
      if (embedded) {
        const choices = element('div', 'resume-picker-choices');
        if (sourceFields) choices.append(sourceFields);
        choices.append(title, filters, pages);
        browser.append(choices, pane);
        panel.append(browser);
      } else {
        browser.append(pages, pane);
        panel.append(title, filters, browser);
        if (creating) panel.append(review);
      }
      panel.append(actions);
      return panel;
    }

    function toggleQr(page){
      const opening = qrSlug !== page.slug;
      qrSlug = opening ? page.slug : '';
      render();
      focusControl((opening ? 'save-qr-' : 'qr-') + page.slug, false);
    }

    function qrTray(page){
      const tray = element('section', 'resume-qr-tray');
      tray.dataset.resumeMotion = 'qr-' + page.slug;
      const title = element('div', 'resume-card-head');
      const name = pageLabel(page, draft.pages);
      const label = element('h4', '', 'QR for ' + name);
      const close = button('Close QR preview', () => toggleQr(page), 'is-icon is-quiet', 'up');
      close.dataset.resumeFocus = 'close-qr-' + page.slug;
      title.append(label, close);
      tray.append(title);
      const canvas = element('canvas');
      if (!drawQr(canvas, { ...page, label: name }, 768)) { tray.append(blank('The QR image could not be drawn.')); return tray; }
      const image = element('div', 'resume-qr-body');
      const filename = page.slug.replace(/[^a-zA-Z0-9_-]+/g, '-');
      const address = shortUrl(page).replace(/^https?:\/\//, '');
      const saveImage = button('Save QR image', () => downloadQr(canvas, filename + '-qr.png'));
      saveImage.dataset.resumeFocus = 'save-qr-' + page.slug;
      const actions = element('div', 'resume-actions');
      const print = button('Save QR with short URL', () => downloadQr(printQrImage(canvas, name, address), filename + '-print.png'), 'is-primary');
      actions.append(saveImage, print);
      const editor = qrEditorUrl ? qrEditorUrl(page) : window.ShortLinksClient?.qrEditorUrl?.(page.slug);
      if (editor) {
        const customize = element('a', 'resume-button is-quiet', 'Customize QR');
        customize.href = editor;
        customize.dataset.navigation = 'hard';
        actions.append(customize);
      }
      image.append(canvas, actions);
      tray.append(image);
      return tray;
    }

    function pagesPanel(management){
      const panel = element('section', 'resume-card resume-pages');
      panel.setAttribute('aria-labelledby', 'resume-pages-title');
      const head = element('div', 'resume-pages-heading');
      const title = element('h3', 'resume-card-head', management ? 'Resume links' : 'Selected pages');
      title.id = 'resume-pages-title';
      if (management) {
        title.dataset.resumeIssuedHeading = '';
        title.tabIndex = -1;
      }
      const count = element('span', 'resume-page-count', String(draft.pages.length));
      count.setAttribute('aria-label', draft.pages.length + ' selected pages');
      const add = button(management ? 'Edit pages' : 'Add pages', () => pickerPages ? closePicker(false) : openPicker(),
        management ? 'is-quiet' : 'is-primary resume-add-pages', management ? '' : 'add');
      add.dataset.resumeFocus = 'add-pages';
      add.setAttribute('aria-expanded', String(!!pickerPages));
      if (pickerPages) add.setAttribute('aria-controls', 'resume-page-picker');
      add.disabled = !!record?.removalPending || !!removal?.busy;
      head.append(title, count);
      (management || head).append(add);
      panel.append(head);
      if (pickerPages) (management || panel).append(chooser());
      const list = element('ul', 'resume-ready resume-selected-list');
      for (const page of draft.pages) {
        const name = pageLabel(page, draft.pages);
        const key = selectionKey(page);
        const issued = !!record && !!page.slug;
        const row = element('li', 'resume-link-row');
        row.dataset.resumeMotion = 'link-' + key;
        const text = element('div', 'resume-link-copy');
        text.append(preview(page, name));
        text.append(element('small', 'resume-badge', websiteLabel(page)));
        if (issued) text.append(element('code', 'resume-code', shortUrl(page).replace(/^https?:\/\//, '')));
        else if (record) text.append(element('small', 'resume-badge', 'Saving link…'));
        if (issued && !usable(page)) text.append(element('small', 'resume-badge', page.status === 'disabled' ? 'Disabled' : 'Expired'));
        const actions = element('div', 'resume-row-actions');
        if (issued) {
          const one = button('Copy URL', () => void copyValue(shortUrl(page), 'Link copied.'), management ? 'resume-copy-url' : 'is-quiet', 'copy');
          one.setAttribute('aria-label', 'Copy URL for ' + name);
          one.dataset.resumeFocus = 'copy-' + page.slug;
          const linkedTitle = button('Copy linked title', () => void copyLinkedTitle(page, name), 'is-quiet');
          linkedTitle.setAttribute('aria-label', 'Copy linked title for ' + name);
          linkedTitle.dataset.resumeFocus = 'copy-title-' + page.slug;
          const qr = button(management ? 'QR code' : 'QR', () => toggleQr(page), 'is-quiet', 'qr');
          qr.setAttribute('aria-label', 'QR code for ' + name);
          qr.dataset.resumeFocus = 'qr-' + page.slug;
          qr.setAttribute('aria-expanded', String(qrSlug === page.slug));
          linkedTitle.disabled = one.disabled = qr.disabled = !usable(page) || !!record.removalPending;
          if (management) actions.append(one, qr, linkedTitle);
          else actions.append(linkedTitle, one, qr);
        }
        if (!management) {
          const remove = button('Remove', () => removePage(page), 'is-quiet resume-remove-page');
          remove.setAttribute('aria-label', 'Remove ' + name + ' from resume');
          remove.dataset.resumeFocus = 'remove-page-' + key;
          remove.disabled = !!pickerPages || !!removal?.busy || !!record?.removalPending;
          actions.append(remove);
        }
        row.append(text, actions);
        if (issued && usable(page) && qrSlug === page.slug) row.append(qrTray(page));
        list.append(row);
      }
      if (draft.pages.length) panel.append(list);
      else panel.append(blank(management ? 'Choose Edit pages in Manage resume to add a link.' : 'Add pages to include them in this resume.'));
      const available = record ? draft.pages.filter(usable) : [];
      if (available.length) {
        const single = management && available.length === 1;
        const all = button(single ? 'Copy link with page name' : 'Copy all ' + available.length + (available.length === 1 ? ' link' : ' links'),
          () => void copyValue(bulkText(draft.pages), 'Resume links copied.'), 'resume-copy-all');
        all.disabled = draft.pages.some(page => !page.slug) || !!record.removalPending;
        (single ? management : panel).append(all);
      }
      return panel;
    }

    function nameField(){
      const label = element('label', 'resume-field');
      const input = element('input');
      input.required = !embedded;
      input.maxLength = 160;
      input.placeholder = 'e.g. Destination Analyst';
      input.value = draft.title;
      input.dataset.resumeFocus = 'new-name';
      input.addEventListener('input', () => { draft.title = input.value; });
      label.append(element('span', 'resume-field-label', 'Resume name'), input);
      return label;
    }

    function selectionKey(page){
      // A newly checked page keeps its visual identity when its issued code arrives.
      const target = targetKey(page.target);
      if (target && !draft.pages.some(other => other !== page && targetKey(other.target) === target)) return target;
      return page.slug;
    }

    function newView(section){
      if (!embedded) section.append(heading('New resume', backLink('My resumes', '', 'list')));
      const form = element('form', 'resume-form resume-new');
      if (embedded) form.classList.add('resume-new--application');
      const fields = element('div', 'resume-new-fields');
      const name = nameField();
      if (!embedded) fields.append(name);
      const sources = list.filter(item => !item.removalPending);
      if (sources.length) {
        const choices = [['', 'Choose pages individually'], ...sources.map(item => [item.id, item.title])];
        const source = selectField('Copy pages from', choices, draft.sourceId, value => void useSource(value), 'source');
        const hint = element('p', 'resume-source-hint', embedded && applicationCompany ? 'Fresh links for ' + applicationCompany + '.' : 'Copied pages get fresh links and their own visit history.');
        hint.id = previewId + '-source-help';
        source.querySelector('select').setAttribute('aria-describedby', hint.id);
        fields.append(source);
        if (embedded) fields.append(hint);
        else form.append(fields, hint);
      } else if (!embedded) form.append(fields);
      if (sourceBusy) {
        const loadingSource = element('p', 'resume-save', 'Loading selected pages…');
        loadingSource.setAttribute('role', 'status');
        loadingSource.tabIndex = -1;
        loadingSource.dataset.resumeFocus = 'loading-source';
        (embedded ? fields : form).append(loadingSource);
      }
      form.append(embedded ? chooser(fields.childElementCount ? fields : null, name) : chooser());
      if (flight || pending || sourceBusy) for (const control of form.querySelectorAll('input, select, button')) control.disabled = true;
      form.addEventListener('submit', event => {
        event.preventDefault();
        if (!form.isConnected || flight || pending || sourceBusy || !draft.pages.length || draft.pages.length > MAX_PAGES) return;
        if (embedded && !draft.title.trim()) draft.title = applicationTitle.trim() || 'Application resume';
        if (!draft.title.trim()) { name.querySelector('input').focus(); notify('Enter a resume name.', 'error'); return; }
        saveError = null;
        void save();
      });
      section.append(form);
    }

    function performance(section){
      const summary = record.summary || {};
      const actions = element('div', 'resume-period');
      const historyJump = button('Click history', () => selectHistory('', true), 'is-quiet resume-history-jump');
      actions.append(historyJump, element('span', '', 'All time'), button('Refresh activity', () => void refresh(), 'is-icon is-quiet', 'refresh'));
      section.append(actions);
      const metrics = element('div', 'resume-metrics');
      for (const [value, label] of [[summary.totalOpens || 0, 'Recorded opens'], [(summary.openedLinks || 0) + ' of ' + (summary.linkCount || 0), 'Links opened']]) {
        const box = element('div', 'resume-metric');
        box.append(element('strong', '', String(value)), element('span', '', label));
        metrics.append(box);
      }
      const channels = [['link', 'Link', summary.linkOpens || 0], ['qr', 'QR', summary.qrOpens || 0]];
      if (summary.unclassifiedOpens) channels.push(['unclassified', 'Unclassified', summary.unclassifiedOpens]);
      const breakdown = element('div', 'resume-breakdown');
      const total = channels.reduce((sum, item) => sum + item[2], 0);
      const bar = element('div', 'resume-source-bar');
      bar.setAttribute('aria-hidden', 'true');
      const legend = element('div', 'resume-legend');
      for (const [key, label, n] of channels) {
        if (n) {
          const segment = element('span');
          segment.dataset.channel = key;
          segment.style.flexGrow = String(n);
          bar.append(segment);
        }
        const detail = element('span', '', n + ' ' + (key === 'link' ? 'link' : label) + (n === 1 ? ' open' : ' opens'));
        detail.dataset.channel = key;
        legend.append(detail);
      }
      if (!total) bar.dataset.empty = 'true';
      breakdown.append(bar, legend);
      metrics.append(breakdown);
      section.append(metrics, element('h3', 'resume-card-head', 'Link activity'));
      const columns = ['Destination', 'Opens', 'Link', 'QR'];
      if (summary.unclassifiedOpens) columns.push('Unclassified');
      columns.push('Last opened');
      const grid = table(columns, 'Recorded opens by destination');
      grid.classList.add('resume-performance-table');
      for (const page of record.pages) {
        const row = grid.tBodies[0].insertRow();
        if (!page.opens) row.className = 'is-unopened';
        const name = element('th');
        name.scope = 'row';
        name.append(preview(page, pageLabel(page, record.pages)));
        if (page.selected === false) name.append(element('small', 'resume-badge', 'Previously issued'));
        row.append(name);
        const opens = button(String(page.opens || 0), () => selectHistory(page.slug, true), 'is-quiet resume-opens');
        opens.setAttribute('aria-label', 'View click history for ' + pageLabel(page, record.pages));
        cell(row, 'Opens', opens);
        cell(row, 'Link', element('span', '', String(page.linkOpens || 0)));
        cell(row, 'QR', element('span', '', String(page.qrOpens || 0)));
        if (summary.unclassifiedOpens) cell(row, 'Unclassified', element('span', '', String(page.unclassifiedOpens || 0)));
        cell(row, 'Last opened', lastOpen(page));
      }
      const wrap = element('div', 'resume-table-wrap');
      wrap.append(grid);
      section.append(wrap);
      if (!record.pages.length) section.append(blank('Activity will appear when this resume has links.'));
      if (summary.unavailableCount) section.append(blank(summary.unavailableCount + ' previously issued ' + (summary.unavailableCount === 1 ? 'link is' : 'links are') + ' unavailable.'));
      renderHistory(section);
    }

    function saveState(section){
      if (!saveError && !flight) return;
      const line = element('div', 'resume-save');
      line.setAttribute('role', 'status');
      line.dataset.state = saveError ? 'error' : 'saving';
      if (!saveError) line.textContent = id === 'new' ? 'Creating links…' : 'Saving changes…';
      else {
        line.append(element('span', '', saveError.conflict ? 'This resume changed in another tab. Reload to see the latest version.' : saveError.message));
        if (saveError.conflict) line.append(button('Reload resume', () => { clearJournal(); void openRoute(true); }, 'is-quiet', 'refresh'));
        else if (pending || record) line.append(button('Retry save', retrySave, 'is-quiet', 'refresh'));
        if (record && !saveError.conflict) line.append(button('Reload saved version', () => { clearJournal(); void openRoute(true); }, 'is-quiet'));
      }
      section.append(line);
    }

    function focusControl(key, preventScroll = true){
      const match = Array.from(root.querySelectorAll('.resume-view [data-resume-focus]')).find(node => node.dataset.resumeFocus === key);
      match?.focus({ preventScroll });
      return match;
    }

    function animate(node, frames, name){
      if (motionPreference.matches || !node.animate) return null;
      const durationValue = getComputedStyle(root).getPropertyValue('--motion-fast').trim();
      const duration = parseFloat(durationValue) * (durationValue.endsWith('ms') ? 1 : 1000) || 160;
      return node.animate(frames, { id: name, duration, easing: 'cubic-bezier(.2,.7,.3,1)' });
    }

    function motionItems(section){
      return new Map(Array.from(section.querySelectorAll('[data-resume-motion]'), node => [node.dataset.resumeMotion, { node, rect: node.getBoundingClientRect() }]));
    }

    function replaceView(previous, next, routeChange, oldItems){
      const motion = !motionPreference.matches && !!root.animate;
      if (!previous) root.prepend(next);
      else {
        // Keep a moving row mounted through the autosave response that supplies its code.
        if (oldItems) for (const row of next.querySelectorAll('.resume-link-row, .resume-selected-row')) {
          const retained = oldItems.get(row.dataset.resumeMotion)?.node;
          if (retained) { retained.replaceChildren(...row.childNodes); row.replaceWith(retained); }
        }
        previous.dataset.view = next.dataset.view;
        previous.replaceChildren(...next.childNodes);
      }
      const visible = previous || next;
      if (routeChange) {
        root.querySelector('.resume-motion-layer')?.remove();
        visible.getAnimations?.().filter(animation => animation.id === 'resume-view-change').forEach(animation => animation.cancel());
        animate(visible, [{ opacity: .45, transform: 'translateY(5px)' }, { opacity: 1, transform: 'none' }], 'resume-view-change');
        return;
      }
      if (!motion || !oldItems) return;
      const items = motionItems(visible);
      // Reopening a disclosure or rechecking a page supersedes its outgoing visual.
      const departures = root.querySelector('.resume-motion-layer');
      if (departures) {
        for (const node of [...departures.children]) if (items.has(node.dataset.resumeMotion)) {
          node.getAnimations().forEach(animation => animation.cancel());
          node.remove();
        }
        if (!departures.childElementCount) departures.remove();
      }
      for (const [key, { node, rect }] of items) {
        if (!rect.height || !rect.width) continue;
        const oldRect = oldItems.get(key)?.rect;
        if (!oldRect) {
          animate(node, [{ opacity: 0, transform: 'translateY(5px)' }, { opacity: 1, transform: 'none' }], 'resume-item-enter');
        } else if (Math.abs(oldRect.y - rect.y) > 1 && !node.getAnimations().length) {
          animate(node, [{ transform: `translateY(${oldRect.y - rect.y}px)` }, { transform: 'none' }], 'resume-item-move');
        }
      }
      for (const [key, { node, rect }] of oldItems) {
        if (items.has(key) || !rect.width || !rect.height) continue;
        let layer = root.querySelector('.resume-motion-layer');
        if (!layer) {
          layer = element('div', 'resume-motion-layer');
          layer.inert = true;
          layer.setAttribute('aria-hidden', 'true');
          root.append(layer);
        }
        // Move the departing element, including any painted QR canvas, out of the layout.
        const origin = layer.getBoundingClientRect();
        node.classList.add('resume-motion-exit');
        node.querySelectorAll('[id]').forEach(child => child.removeAttribute('id'));
        Object.assign(node.style, { top: (rect.top - origin.top) + 'px', left: (rect.left - origin.left) + 'px', width: rect.width + 'px', height: rect.height + 'px' });
        layer.append(node);
        const exit = animate(node, [{ opacity: 1 }, { opacity: 0, transform: 'translateY(-4px)' }], 'resume-item-exit');
        const finish = () => { node.remove(); if (!layer.childElementCount) layer.remove(); };
        if (exit) exit.finished.then(finish, finish);
        else finish();
      }
    }

    function render(){
      if (!active || !hasAccess() || !root.isConnected) return;
      updatePreviewLayout = null;
      const focused = root.contains(document.activeElement) ? document.activeElement : null;
      const historyFocus = focused && historyHost?.contains(focused) ? focused : null;
      const focusKey = focused?.dataset.resumeFocus;
      const selection = focused?.matches('input[type="search"], input:not([type])') ? [focused.selectionStart, focused.selectionEnd] : null;
      const scrollTop = root.querySelector('.resume-view .resume-page-list')?.scrollTop || 0;
      const previous = root.querySelector(':scope > .resume-view');
      const routeKey = id + '/' + view;
      const routeChange = !loading && displayedRoute !== routeKey;
      const oldItems = previous && displayedRoute === routeKey && !loading && !motionPreference.matches && root.animate ? motionItems(previous) : null;
      const section = element('div', 'resume-view');
      const management = managementRoot ? document.createDocumentFragment() : null;
      section.dataset.view = view === 'links' ? 'pages' : view;
      if (loading || loadError) {
        if (!embedded) section.append(heading(view === 'list' ? 'My resumes' : view === 'new' ? 'New resume' : 'Resume links', id ? backLink('My resumes', '', 'list') : null));
        section.append(blank(loadError || 'Loading resumes…'));
        if (loadError) section.append(button('Retry', () => void openRoute(true), '', 'refresh'));
      } else if (view === 'list') { if (!embedded) listView(section); }
      else if (view === 'new') newView(section);
      else if (record && draft) {
        if (!management) detailHead(section);
        if (record.removalPending && !removal) {
          section.append(blank(management ? 'Link deletion is unfinished. Open Manage resume to retry removal.' : 'Link deletion is unfinished. Choose Retry removal to finish.'));
        }
        if (view === 'performance') performance(section);
        else section.append(pagesPanel(management));
        if (management) detailHead(management);
      }
      saveState(section);
      const status = element('p', 'resume-status', feedback);
      status.setAttribute('role', 'status');
      status.setAttribute('aria-live', 'polite');
      status.dataset.tone = feedbackTone;
      section.append(status);
      if (manualCopy) {
        const fallback = element('label', 'resume-field resume-copy-fallback');
        const input = element('textarea');
        input.readOnly = true;
        input.rows = Math.min(manualCopy.split('\n').length + 1, 6);
        input.value = manualCopy;
        fallback.append(element('span', 'resume-field-label', 'Links to copy'), input);
        section.append(fallback);
      }
      if (management) managementRoot.replaceChildren(management);
      replaceView(previous, section, routeChange, oldItems);
      if (!loading) displayedRoute = routeKey;
      if (view === 'performance' && !loading && !loadError) mountHistory();
      const pageList = root.querySelector('.resume-view .resume-page-list');
      if (pageList) pageList.scrollTop = scrollTop;
      if (historyFocus?.isConnected) historyFocus.focus({ preventScroll: true });
      else if (focusKey) {
        const match = focusControl(focusKey);
        if (match && selection) match.setSelectionRange(...selection);
      }
    }

    function activate(){
      if (!hasAccess()) return;
      const returning = !active;
      active = true;
      if (returning && readRoute().view === 'list') void openRoute(true);
      else {
        if (returning && record && readRoute().id === record.id && applicationLinksOwner !== trackerOwner()) void refreshApplicationLinks();
        if (returning) render();
        void openRoute();
      }
    }

    async function refresh(){
      if (!active || !hasAccess()) return;
      if (view === 'new') { await loadPages(true); return; }
      if (pickerPages) { await loadPages(true); return; }
      if (view === 'performance') { await Promise.all([refreshPerformance(), historyViewer?.refresh()]); return; }
      if (await flush()) await openRoute(true);
    }

    function deactivate(){
      routeIntent++;
      active = false;
      pickerPages = null;
      displayedRoute = '';
      releaseHistory();
    }

    function resetAccess(){
      epoch++;
      navigation++;
      routeIntent++;
      sourceSequence++;
      clearJournal();
      releaseHistory();
      displayedRoute = historySlug = '';
      removal = null;
      pickerPages = null;
      latestRoute = owner = id = listQuery = pageQuery = qrSlug = feedback = catalogError = manualCopy = '';
      draft = record = catalog = pending = flight = saveError = null;
      settings = null;
      list = [];
      applicationLinks = [];
      applicationLinksOwner = '';
      applicationLinksVersion++;
      sourcePages = [];
      version = savedVersion = 0;
      root.replaceChildren();
      active = false;
    }

    function onHistory(){
      routeIntent++;
      if (active && hasAccess()) void openRoute();
    }
    if (!embedded) window.addEventListener('popstate', onHistory);
    async function flush(){
      const token = epoch;
      if (removal?.busy || !current(token)) return false;
      if (!flight && !saveError && (pending || (record && savedVersion !== version))) void save();
      while (flight) {
        const writing = flight;
        await writing;
        if (!current(token) || writing === flight) return false;
      }
      return !pending && !saveError && (!record || savedVersion === version);
    }
    function dispose(){
      epoch++;
      routeIntent++;
      active = false;
      previewResize?.disconnect();
      window.removeEventListener('popstate', onHistory);
      releaseHistory();
      root.replaceChildren();
    }
    return { activate, deactivate, refresh, refreshApplicationLinks, resetAccess, dispose, flush,
      open(nextId, nextView = nextId === 'new' ? 'new' : 'links'){
        if (!hasAccess()) return Promise.resolve();
        active = true;
        return go(nextId, nextView);
      }
    };
  }

  window.ShortLinksResumes = Object.freeze({ mount });
})();
