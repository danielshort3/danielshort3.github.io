/* Named resumes in the authenticated Short Links workspace. */
(() => {
  'use strict';

  const ENDPOINT = '/api/short-links/_resumes';
  const STORAGE_KEY = 'shortlinks_resume_request_v1';
  const EDITIONS = { personal: 'Personal', tourism: 'Tourism', analytics: 'Analytics', 'data-science': 'Data Science' };
  const ICONS = {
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

  function samePage(a, b){
    if (a.slug && b.slug) return a.slug === b.slug;
    return !!a.target && !!b.target && a.target.id === b.target.id && a.target.edition === b.target.edition &&
      (a.target.search || '') === (b.target.search || '') && (a.target.hash || '') === (b.target.hash || '');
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
    let site = EDITIONS[page.target?.edition];
    if (!site) {
      try {
        const url = new URL(page.destination);
        site = /^(www\.)?danielshort\.me$/.test(url.hostname) ? EDITIONS[url.pathname.split('/')[1]] || EDITIONS.personal : url.host;
      } catch {}
    }
    return label + ' · ' + (site || 'Saved destination');
  }

  function bulkText(pages){
    return pages.filter(usable).map(page => pageLabel(page, pages) + ': ' + shortUrl(page)).join('\n');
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
    const view = id === 'new' ? 'new' : !id ? 'list' : ['ready', 'performance'].includes(params.get('view')) ? params.get('view') : 'links';
    return { id, view };
  }

  function mount({ root, request, loadCatalog, pageUrl, drawQr, copy, hasAccess, getCredential }){
    if (!root) return null;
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
    let browsing = false;
    let settings = null;
    let qrSlug = '';
    let sourceSequence = 0;
    let sourceBusy = false;
    let sourcePages = [];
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
    const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');

    function editableResume(resume){
      return {
        title: resume?.title || '', defaultEdition: resume?.defaultEdition || 'personal',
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
      try { sessionStorage.removeItem(STORAGE_KEY); } catch {}
    }

    function journal(){
      if (!owner || !pending) return;
      try {
        const pages = draft.pages.map(({ label, destination, target, slug, status }) => ({ label, destination, target, slug, status }));
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify({ owner, pending, draft: { ...draft, pages }, version }));
      } catch {}
    }

    function readJournal(){
      if (!owner) return null;
      try {
        const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY));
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

    function selected(page){
      return draft.pages.find(entry => samePage(entry, page));
    }

    function choose(page, checked){
      if (removal?.busy) { render(); return; }
      if (checked === !!selected(page)) return;
      if (checked && draft.pages.length >= 40) {
        notify('A resume can include up to 40 selected pages.', 'error');
        render();
        return;
      }
      if (checked) draft.pages.push(page);
      else draft.pages = draft.pages.filter(entry => !samePage(entry, page));
      const focusKey = document.activeElement?.dataset.resumeFocus;
      change();
      if (focusKey) {
        const control = focusControl(focusKey) || focusControl('browse-pages');
        if (control?.type === 'checkbox') animate(control, [{ transform: 'scale(.84)' }, { transform: 'none' }], 'resume-check');
      }
    }

    function change(){
      version++;
      feedback = '';
      if (pending) journal();
      if (id !== 'new' && !saveError && !flight) void save();
      else render();
    }

    function changeUrl(nextId, nextView, replace){
      const url = locationFor(nextId, nextView);
      if (url.href !== location.href) {
        history[replace ? 'replaceState' : 'pushState'](history.state, '', url);
      }
    }

    async function go(nextId, nextView = 'links', replace = false){
      const intent = ++routeIntent;
      if (id !== nextId && (flight || pending || (record && savedVersion !== version))) {
        if (!flight && !saveError) void save();
        while (flight && intent === routeIntent) await flight;
        if (pending || (record && savedVersion !== version)) return;
      }
      if (!active || intent !== routeIntent) return;
      changeUrl(nextId, nextView, replace);
      await openRoute();
      if (intent === routeIntent && id === nextId && view === nextView) focusHeading();
    }

    function focusHeading(){
      if (!active) return;
      const title = root.querySelector('.resume-title');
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
      link.href = locationFor(nextId, nextView).href;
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
      if (!draft || !hasAccess() || saveError) return;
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
          if (!current(token) || id !== job.id) return;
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
            view = matchMedia('(max-width: 680px)').matches ? 'ready' : 'links';
            edition = draft.defaultEdition;
            if (active && currentRoute().id === job.id) changeUrl(id, view, true);
            latestRoute = id + '/' + view;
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
      if (!sourceId) {
        sourceBusy = false;
        sourcePages = [];
        draft.sourceId = '';
        draft.pages = [];
        browsing = true;
        render();
        return;
      }
      sourceBusy = true;
      draft.sourceId = sourceId;
      render();
      try {
        const data = await request(endpoint(sourceId));
        if (!current(token) || seq !== sourceSequence || id !== 'new') return;
        sourcePages = data.resume.pages;
        draft.pages = sourcePages.filter(page => page.selected !== false);
        if (!defaultChosen) draft.defaultEdition = data.resume.defaultEdition;
        edition = draft.defaultEdition;
        browsing = !draft.pages.length;
        notify('');
      } catch (err) {
        if (!current(token) || seq !== sourceSequence || id !== 'new') return;
        draft.sourceId = previousSource;
        draft.defaultEdition = previousEdition;
        notify(err.message || 'Could not load this resume.', 'error');
      } finally {
        if (current(token) && seq === sourceSequence && id === 'new') {
          sourceBusy = false;
          render();
        }
      }
    }

    async function openRoute(force = false){
      if (!active || !hasAccess()) return;
      const route = currentRoute();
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
      draft = null;
      flight = pending = saveError = null;
      version = savedVersion = 0;
      loading = true;
      sourceBusy = false;
      sourcePages = [];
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
        }
        if (id) {
          draft = editableResume(record);
          const restored = readJournal();
          if (restored) {
            draft = restored.draft;
            version = restored.version;
            pending = restored.pending;
          }
          edition = draft.defaultEdition;
          pageQuery = '';
          browsing = !draft.pages.length;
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
      if (!active || id !== item.id || view !== 'links' || !draft || removal?.busy) return;
      removal = null;
      settings = { title: draft.title, defaultEdition: draft.defaultEdition };
      render();
      focusControl('rename', false);
    }

    function askRemove(item, origin){
      if (removal?.busy || (record?.id === item.id && (flight || pending || saveError))) return;
      settings = null;
      removal = { id: item.id, title: item.title, revision: item.revision, origin, busy: false, error: '', conflict: false };
      render();
      focusControl('remove-cancel', false);
    }

    function cancelRemove(){
      if (!removal || removal.busy) return;
      const origin = removal.origin;
      removal = null;
      render();
      focusControl(origin);
    }

    async function removeResume(job){
      if (removal !== job || job.busy || job.conflict) return;
      const token = epoch;
      job.busy = true;
      job.error = '';
      render();
      try {
        await request(endpoint(job.id), { method: 'DELETE', body: { revision: job.revision } });
      } catch (err) {
        if (!current(token)) return;
        // Retrying after an interrupted successful removal also completes the action.
        if (err.status !== 404) {
          job.busy = false;
          job.conflict = err.status === 409;
          job.error = job.conflict ? 'This resume has changed. Review its latest details before removing it.' : err.message || 'Could not remove this resume. Try again.';
          if (removal === job) { render(); focusControl(job.conflict ? 'remove-review' : 'confirm-remove'); }
          return;
        }
      }
      if (!current(token)) return;
      list = list.filter(item => item.id !== job.id);
      if (removal === job) removal = null;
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
      if (current(token) && active && !id) notify('Resume removed.', 'success');
    }

    function removeConfirmation(){
      const job = removal;
      const box = element('section', 'resume-remove-confirm');
      box.dataset.resumeMotion = 'confirm-' + job.id;
      box.setAttribute('aria-labelledby', 'resume-remove-title');
      const title = element('h3', 'resume-card-head', 'Remove “' + job.title + '”?');
      title.id = 'resume-remove-title';
      const note = element('p', '', 'You can still find its working links, QR codes and click history in All links & QR codes.');
      const actions = element('div', 'resume-confirm-actions');
      const cancel = button('Cancel', cancelRemove, 'is-quiet');
      cancel.dataset.resumeFocus = 'remove-cancel';
      cancel.disabled = job.busy;
      actions.append(cancel);
      if (job.conflict) {
        const review = button('Review updated resume', async () => {
          removal = null;
          if (id === job.id) await openRoute(true);
          await editResume(job);
        });
        review.dataset.resumeFocus = 'remove-review';
        actions.append(review);
      } else {
        const confirm = button(job.busy ? 'Removing…' : 'Remove resume', () => void removeResume(job), 'is-danger');
        confirm.dataset.resumeFocus = 'confirm-remove';
        confirm.disabled = job.busy;
        actions.append(confirm);
      }
      box.append(title, note, actions);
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
      const edit = button('Edit', () => void editResume(item), 'is-quiet');
      const remove = button('Remove', () => askRemove(item, remove.dataset.resumeFocus), 'is-quiet');
      edit.setAttribute('aria-label', inList ? 'Edit ' + item.title : 'Edit resume details');
      remove.setAttribute('aria-label', 'Remove ' + item.title);
      edit.dataset.resumeFocus = inList ? 'edit-' + item.id : 'edit-details';
      edit.disabled = !!removal?.busy;
      remove.dataset.resumeFocus = 'remove-' + item.id;
      remove.setAttribute('aria-expanded', String(removal?.id === item.id));
      remove.disabled = !!removal?.busy || (!inList && !!(flight || pending || saveError));
      if (inList) {
        const copyLinks = button('Copy links', e => void copyListed(item, e.currentTarget), 'is-quiet', 'copy');
        copyLinks.setAttribute('aria-label', 'Copy links for ' + item.title);
        copyLinks.disabled = !item.summary?.selectedCount;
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

    function detailHead(section){
      const head = heading(draft.title, backLink('My resumes', '', 'list'), newButton());
      head.querySelector('.resume-actions').prepend(manageActions(record, false));
      section.append(head);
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
      const tabs = element('nav', 'resume-tabs');
      tabs.setAttribute('aria-label', 'Resume sections');
      for (const [target, label] of [['links', 'Links'], ['performance', 'Performance']]) {
        const tab = routeLink(label, id, target, 'resume-tab');
        if (view === target) tab.setAttribute('aria-current', 'page');
        tabs.append(tab);
      }
      section.append(tabs);
    }

    function checklistRow(page, isChecked, editionLabel = ''){
      const row = element('label', 'resume-page');
      const input = element('input');
      input.type = 'checkbox';
      input.checked = isChecked;
      input.setAttribute('aria-label', editionLabel ? page.label + ', ' + editionLabel : page.label);
      input.dataset.resumeFocus = (editionLabel ? 'selected-' : 'page-') + (targetKey(page.target) || page.slug);
      input.addEventListener('change', () => choose(page, input.checked));
      const text = element('span', 'resume-page-copy');
      text.append(element('strong', '', page.label));
      if (editionLabel) text.append(element('small', 'resume-badge', editionLabel));
      row.append(input, text);
      return row;
    }

    function showCatalog(host){
      host.replaceChildren();
      const pages = catalog?.editions?.[edition] || [];
      const query = pageQuery.trim().toLowerCase();
      const groups = new Map();
      const library = pages.map(item => ({
        label: item.label, destination: String(pageUrl(item, edition)), target: { id: item.id, edition }, group: item.group
      }));
      const issuedPages = record?.pages || sourcePages;
      for (const issued of issuedPages) {
        const scope = issued.target?.edition || draft.defaultEdition;
        if (scope === edition && !library.some(page => samePage(issued, page))) {
          library.push({ ...issued, group: 'Previously issued' });
        }
      }
      for (let page of library) {
        if (query && !(page.label + ' ' + page.destination + ' ' + page.group).toLowerCase().includes(query)) continue;
        const group = page.group || 'Pages';
        const issued = issuedPages.find(row => samePage(row, page));
        if (issued) page = issued;
        if (!groups.has(group)) groups.set(group, []);
        groups.get(group).push(page);
      }
      if (catalogError || catalog?.unavailableEditions?.includes(edition)) {
        const error = element('div', 'resume-empty');
        error.append(element('span', '', catalogError || EDITIONS[edition] + ' pages are temporarily unavailable.'),
          button('Retry page list', () => void loadPages(true), 'is-quiet', 'refresh'));
        host.append(error);
      }
      if (!catalog && !catalogError) host.append(blank('Loading pages…'));
      for (const [name, entries] of groups) {
        const group = element('div', 'resume-group');
        if (groups.size > 1) group.append(element('h4', 'resume-group-title', name));
        for (const page of entries) group.append(checklistRow(page, !!selected(page)));
        host.append(group);
      }
      if (catalog && !groups.size && !catalog.unavailableEditions?.includes(edition)) host.append(blank(query ? 'No matching pages.' : 'No pages on this website.'));
    }

    function chooser(){
      const main = element('section', 'resume-main resume-card resume-chooser');
      main.append(element('h3', 'resume-card-head', 'Choose pages'));
      const pages = element('div', 'resume-page-list');
      const website = selectField('Website', Object.entries(EDITIONS), edition, value => {
        edition = value;
        pageQuery = '';
        render();
      }, 'website');
      const search = searchField('Find a page', pageQuery, value => { pageQuery = value; showCatalog(pages); }, 'page-filter');
      showCatalog(pages);
      main.append(website, search, pages);
      return main;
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
      const saveImage = button('Save QR image', () => {
        const link = element('a');
        link.download = page.slug.replace(/[^a-zA-Z0-9_-]+/g, '-') + '-qr.png';
        link.href = canvas.toDataURL('image/png');
        link.click();
      });
      saveImage.dataset.resumeFocus = 'save-qr-' + page.slug;
      image.append(canvas, saveImage);
      tray.append(image);
      return tray;
    }

    function readyPanel(standalone = false){
      const panel = element('section', standalone ? 'resume-card resume-ready-panel' : 'resume-aside resume-card resume-ready-panel');
      const count = draft.pages.length;
      if (!standalone) panel.append(element('h3', 'resume-card-head', 'Your ' + count + (count === 1 ? ' link' : ' links')));
      const list = element('div', 'resume-ready');
      for (const page of draft.pages) {
        const name = pageLabel(page, draft.pages);
        const row = element('div', 'resume-link-row');
        row.dataset.resumeMotion = 'link-' + selectionKey(page);
        const text = element('div', 'resume-link-copy');
        const code = page.slug ? shortUrl(page).replace(/^https?:\/\//, '') : 'Saving link…';
        text.append(preview(page, name), element('code', 'resume-code', code));
        if (page.slug && !usable(page)) text.append(element('small', 'resume-badge', page.status === 'disabled' ? 'Disabled' : 'Expired'));
        const actions = element('div', 'resume-row-actions');
        const one = button('Copy link for ' + name, () => void copyValue(shortUrl(page), 'Link copied.'), 'is-icon', 'copy');
        const qr = button('QR code for ' + name, () => toggleQr(page), 'is-icon', 'qr');
        qr.dataset.resumeFocus = 'qr-' + page.slug;
        qr.setAttribute('aria-expanded', String(!!page.slug && qrSlug === page.slug));
        one.disabled = qr.disabled = !usable(page);
        actions.append(one, qr);
        row.append(text, actions);
        list.append(row);
      }
      panel.append(list);
      if (!count) panel.append(blank('Choose a page to add its resume link.'));
      const available = draft.pages.filter(usable);
      const copyAll = button('Copy all ' + available.length + (available.length === 1 ? ' link' : ' links'), () => void copyValue(bulkText(draft.pages), 'Resume links copied.'), 'is-primary resume-copy-all');
      copyAll.disabled = !available.length || draft.pages.some(page => !page.slug);
      if (count) panel.append(copyAll);
      const qr = available.find(page => page.slug === qrSlug);
      if (qr) panel.append(qrTray(qr));
      return panel;
    }

    function nameField(){
      const label = element('label', 'resume-field');
      const input = element('input');
      input.required = true;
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
      section.append(heading('New resume', backLink('My resumes', '', 'list')));
      const form = element('form', 'resume-form resume-new');
      const grid = element('div', 'resume-grid');
      const fields = element('div', 'resume-main');
      const name = nameField();
      const website = selectField('Default website', Object.entries(EDITIONS), draft.defaultEdition, value => {
        defaultChosen = true; draft.defaultEdition = edition = value; pageQuery = ''; render();
      }, 'default-website');
      const choices = [['', 'Start with a blank resume'], ...list.map(item => [item.id, item.title])];
      fields.append(name, website, selectField('Use pages from', choices, draft.sourceId, value => void useSource(value), 'source'));
      const chosen = element('div', 'resume-selected');
      chosen.append(element('h3', 'resume-card-head', 'Selected pages'));
      if (!draft.pages.length) chosen.append(blank('Choose pages from any of your websites.'));
      for (const page of draft.pages) {
        const row = checklistRow(page, true, EDITIONS[page.target?.edition] || 'Saved destination');
        row.classList.add('resume-selected-row');
        row.dataset.resumeMotion = 'selected-' + selectionKey(page);
        chosen.append(row);
      }
      fields.append(chosen);
      const browse = button(browsing ? 'Hide page browser' : 'Browse pages', () => {
        browsing = !browsing; render();
        if (browsing) root.querySelector('[data-resume-focus="website"]')?.focus();
      }, 'is-quiet resume-browse-toggle');
      browse.setAttribute('aria-expanded', String(browsing));
      browse.dataset.resumeFocus = 'browse-pages';
      fields.append(browse);
      grid.append(fields);
      if (browsing) {
        const library = chooser();
        library.dataset.resumeMotion = 'browse';
        library.classList.remove('resume-main');
        library.classList.add('resume-aside');
        grid.append(library);
      }
      form.append(grid);
      const submit = button('Use ' + draft.pages.length + (draft.pages.length === 1 ? ' page' : ' pages'), () => {}, 'is-primary resume-create');
      submit.type = 'submit';
      submit.disabled = !draft.pages.length || sourceBusy || !!flight || !!pending;
      form.append(submit);
      if (sourceBusy) form.append(element('p', 'resume-save', 'Loading selected pages…'));
      if (flight || pending || sourceBusy) for (const control of form.querySelectorAll('input, select, button')) control.disabled = true;
      form.addEventListener('submit', event => {
        event.preventDefault();
        if (flight || pending || sourceBusy || !draft.pages.length) return;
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
      const focused = root.contains(document.activeElement) ? document.activeElement : null;
      const historyFocus = focused && historyHost?.contains(focused) ? focused : null;
      const focusKey = focused?.dataset.resumeFocus;
      const selection = focused?.matches('input[type="search"], input:not([type])') ? [focused.selectionStart, focused.selectionEnd] : null;
      const scrollTop = root.querySelector('.resume-page-list')?.scrollTop || 0;
      const previous = root.querySelector('.resume-view');
      const routeKey = id + '/' + view;
      const routeChange = !loading && displayedRoute !== routeKey;
      const oldItems = previous && displayedRoute === routeKey && !loading && !motionPreference.matches && root.animate ? motionItems(previous) : null;
      const section = element('div', 'resume-view');
      section.dataset.view = view === 'links' ? 'pages' : view;
      if (loading || loadError) {
        section.append(heading(view === 'list' ? 'My resumes' : view === 'new' ? 'New resume' : 'Resume links', id ? backLink('My resumes', '', 'list') : null));
        section.append(blank(loadError || 'Loading resumes…'));
        if (loadError) section.append(button('Retry', () => void openRoute(true), '', 'refresh'));
      } else if (view === 'list') listView(section);
      else if (view === 'new') newView(section);
      else if (record && draft) {
        if (view === 'ready') {
          const head = heading('Ready to paste', backLink(draft.title, id, 'links'));
          head.append(manageActions(record, false));
          section.append(head);
          if (removal) section.append(removeConfirmation());
          section.append(readyPanel(true));
          section.append(routeLink('View performance', id, 'performance', 'resume-back'));
        } else {
          detailHead(section);
          if (view === 'performance') performance(section);
          else {
            const grid = element('div', 'resume-grid');
            grid.append(chooser(), readyPanel());
            section.append(grid, routeLink('Ready to paste', id, 'ready', 'resume-button resume-mobile-ready'));
          }
        }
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
      replaceView(previous, section, routeChange, oldItems);
      if (!loading) displayedRoute = routeKey;
      if (view === 'performance' && !loading && !loadError) mountHistory();
      const pageList = root.querySelector('.resume-page-list');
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
      if (returning && currentRoute().view === 'list') void openRoute(true);
      else {
        if (returning) render();
        void openRoute();
      }
    }

    async function refresh(){
      if (!active || !hasAccess()) return;
      if (view === 'new') { await loadPages(true); return; }
      if (view === 'performance') { await Promise.all([refreshPerformance(), historyViewer?.refresh()]); return; }
      while (flight) await flight;
      if (!pending && !saveError) await openRoute(true);
    }

    function deactivate(){
      routeIntent++;
      active = false;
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
      latestRoute = owner = id = listQuery = pageQuery = qrSlug = feedback = catalogError = manualCopy = '';
      draft = record = catalog = pending = flight = saveError = null;
      settings = null;
      list = [];
      sourcePages = [];
      version = savedVersion = 0;
      root.replaceChildren();
      active = false;
    }

    function onHistory(){
      routeIntent++;
      if (active && hasAccess()) void openRoute();
    }
    window.addEventListener('popstate', onHistory);
    function dispose(){
      epoch++;
      routeIntent++;
      active = false;
      window.removeEventListener('popstate', onHistory);
      releaseHistory();
      root.replaceChildren();
    }
    return { activate, deactivate, refresh, resetAccess, dispose };
  }

  window.ShortLinksResumes = Object.freeze({ mount });
})();
