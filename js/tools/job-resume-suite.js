/* The tracker and Resume Suite share this application-scoped view. */
(() => {
  'use strict';
  const client = window.ShortLinksClient;
  const date = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
  const when = value => value && Number.isFinite(Date.parse(value)) ? date.format(new Date(value)) : '';
  const text = (tag, caption, css) => {
    const el = document.createElement(tag);
    if (caption) el.textContent = caption;
    if (css) el.className = css;
    return el;
  };
  const button = (caption, fn, css = 'btn-ghost') => {
    const el = text('button', caption, css);
    el.type = 'button';
    el.addEventListener('click', fn);
    return el;
  };
  const select = (label, choices, value, change) => {
    const field = text('label', label, 'suite-field');
    const input = document.createElement('select');
    input.setAttribute('aria-label', label);
    for (const [key, caption] of choices) input.add(new Option(caption, key));
    input.value = value;
    input.addEventListener('change', () => change(input.value));
    field.append(input);
    return field;
  };
  const countLabel = (n, singular, plural) => Number(n || 0).toLocaleString() + ' ' + (n === 1 ? singular : plural);
  const editions = { personal:'Personal', tourism:'Tourism', analytics:'Analytics', 'data-science':'Data Science' };
  const tabNames = ['details', 'resumes', 'clicks'];
  const safeTab = value => tabNames.includes(value) ? value : 'details';
  function setupAccountMenu(header) {
    const bar = header?.querySelector('[data-tools-account="bar"]');
    if (!bar) return;
    // The shared account UI supplies these controls after the tool has mounted.
    function install() {
      const actions = bar.querySelector('[data-tools-account="signed-in-actions"]');
      if (!actions) return false;
      if (actions.querySelector('.suite-account-menu')) return true;
      const menu = text('details', '', 'suite-account-menu');
      const trigger = text('summary', '', 'suite-account-trigger');
      trigger.setAttribute('aria-label', 'Account options');
      trigger.title = 'Account options';
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('viewBox', '0 0 24 24');
      svg.setAttribute('aria-hidden', 'true');
      const outline = document.createElementNS(svg.namespaceURI, 'path');
      outline.setAttribute('d', 'M16 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM3.5 21a8.5 8.5 0 0 1 17 0Z');
      svg.append(outline);
      trigger.append(svg);
      const items = text('div', '', 'suite-account-options');
      items.append(...actions.children);
      menu.append(trigger, items);
      actions.append(menu);
      menu.addEventListener('keydown', event => {
        if (event.key === 'Escape' && menu.open) {
          event.preventDefault(); menu.open = false; trigger.focus();
        }
      });
      document.addEventListener('pointerdown', event => {
        if (menu.open && !menu.contains(event.target) && !event.target.closest('[role="dialog"], dialog')) menu.open = false;
      });
      document.addEventListener('tools:auth-changed', () => { menu.open = false; });
      return true;
    }
    if (!install()) {
      const observer = new MutationObserver(() => { if (install()) observer.disconnect(); });
      observer.observe(bar, { childList: true, subtree: true });
    }
  }
  function route() {
    const query = new URLSearchParams(location.search);
    return { job: query.get('job') || '', panel: safeTab(query.get('panel')), resume:query.get('resume') || '' };
  }
  function jobUrl(id, panel, resume) {
    const url = new URL(location.href);
    for (const name of ['job', 'panel', 'resume']) url.searchParams.delete(name);
    if (id) {
      url.searchParams.set('job', id);
      if (panel !== 'details') url.searchParams.set('panel', panel);
      if (panel === 'resumes' && resume) url.searchParams.set('resume', resume);
    }
    return url;
  }
  function mount({ root, identity, renderList, wordOptions, onRoute, onClose }) {
    setupAccountMenu(document.getElementById('resume-suite-header'));
    const panels = new Map([...root.querySelectorAll('[data-suite-panel]')].map(el => [el.dataset.suitePanel, el]));
    const buttons = [...root.querySelectorAll('[data-suite-tab]')];
    const filter = document.querySelector('[data-suite-activity-filter]');
    const filterNote = document.querySelector('[data-suite-filter-note]');
    let owner = '', epoch = 0, run = 0, listRun = 0;
    let listState = 'loading', summaries = new Map(), record = null, entry = null;
    let tab = 'details', version = '', editor, viewer, catalog, detailLoad, pendingHistory;
    let detailBusy = false, focusNewResume = false;
    let previewHost, previewRun = 0;
    const isCurrent = token => epoch === token && owner && owner === identity();
    const resource = id => '/' + encodeURIComponent(id);
    function stateUrl(replace = false) {
      const url = jobUrl(entry?.applicationId, tab, version);
      if (url.href !== location.href) history[replace ? 'replaceState' : 'pushState']({ ...history.state }, '', url);
    }
    function releaseControls() {
      viewer?.destroy(); viewer = null;
      editor?.dispose(); editor = null;
      pendingHistory = null;
    }
    function loseDetail() {
      run++; releaseControls(); record = entry = detailLoad = null; detailBusy = focusNewResume = false; tab = 'details'; version = '';
      panels.get('resumes').replaceChildren(); panels.get('clicks').replaceChildren();
    }
    function syncIdentity() {
      const next = identity() || '';
      if (owner === next) return;
      clearPreview();
      owner = next; epoch++; listRun++; summaries = new Map(); listState = next ? 'loading' : 'signed-out'; catalog = null;
      if (filter) { filter.checked = false; filter.parentElement.hidden = true; }
      if (entry) { loseDetail(); onClose(); }
      explainFilter(); renderList();
    }
    async function refreshSummaries() {
      syncIdentity();
      if (!owner) return;
      const token = epoch, sequence = ++listRun;
      try {
        const data = await client.applicationRequest();
        if (!isCurrent(token) || sequence !== listRun) return;
        summaries = new Map(data.applications.map(row => [row.applicationId, row.summary]));
        listState = 'ready';
      } catch (error) {
        if (!isCurrent(token) || sequence !== listRun) return;
        summaries.clear();
        listState = error.status === 401 || error.status === 403 ? 'access' : 'error';
      }
      if (filter) {
        filter.parentElement.hidden = listState !== 'ready';
        if (listState !== 'ready') filter.checked = false;
      }
      explainFilter(); renderList();
    }
    function explainFilter() {
      if (!filterNote) return;
      const unknown = [...summaries.values()].filter(item => item.activityAvailable === false).length;
      filterNote.hidden = !filter.checked || !unknown;
      filterNote.textContent = filterNote.hidden ? '' : 'Showing confirmed activity. Clear the filter to open ' +
        countLabel(unknown, 'application with', 'applications with') + ' earlier activity to check.';
    }
    filter?.addEventListener('change', () => { explainFilter(); renderList(); });
    function summaryLabel(id) {
      if (listState !== 'ready') return { loading: 'Loading link activity…', access: 'Link access required', error: 'Link activity unavailable' }[listState] || '';
      const item = summaries.get(id);
      if (!item?.resumeCount) return 'No linked resume';
      if (item.activityAvailable === false) return 'Open application for link activity';
      if (!item.totalOpens && !item.sharedOpens && !item.unavailableOpens && !item.beforeAttachmentOpens) return 'No recorded visits yet';
      const parts = [countLabel(item.totalOpens, 'visit', 'visits')];
      if (item.sharedOpens) parts.push(item.sharedOpens + ' shared');
      if (item.beforeAttachmentOpens) parts.push(item.beforeAttachmentOpens + ' before attachment');
      if (item.unavailableOpens) parts.push('Earlier totals only');
      const latest = when(item.lastActivityAt || item.lastOpenedAt);
      if (latest) parts.push(latest);
      return parts.join(' · ');
    }
    function clearPreview() {
      previewRun++;
      previewHost?.replaceChildren();
      previewHost = null;
    }
    async function showPreview(job, host, openPanel) {
      clearPreview();
      if (!owner || !job?.applicationId || !host) return;
      const selection = previewRun, token = epoch;
      previewHost = host;
      const heading = text('header', '', 'suite-preview-head');
      heading.append(text('p', job.company || ''), text('h3', job.title || 'Application'));
      const known = listState === 'ready';
      const hasResume = summaries.get(job.applicationId)?.resumeCount > 0;
      const links = button(known && !hasResume ? 'Prepare resume links' : 'Resume & links',
        () => openPanel('resumes', known && !hasResume ? 'new' : ''), 'suite-text-action');
      const details = button('Application details', () => openPanel('details'), 'suite-text-action');
      const actions = text('div', '', 'suite-preview-actions');
      actions.append(links, details);
      host.append(heading, actions);
      const section = text('section', '', 'suite-preview-activity');
      section.append(text('h4', 'Activity'));
      host.append(section);
      if (known && !hasResume) {
        section.append(text('p', 'No links prepared for this application.', 'suite-status'));
        return;
      }
      const summary = text('p', 'Loading link activity…', 'suite-status');
      summary.setAttribute('role', 'status');
      section.append(summary);
      const full = button('View click history', () => openPanel('clicks'), 'suite-text-action');
      section.append(full);
      const current = () => selection === previewRun && isCurrent(token) && host.isConnected;
      try {
        const data = await client.applicationRequest(resource(job.applicationId) + '/clicks?limit=3');
        if (!current()) return;
        const totals = data.summary;
        const available = totals?.activityAvailable !== false && Number.isSafeInteger(totals?.linkOpens) && Number.isSafeInteger(totals?.qrOpens);
        summary.textContent = available ? countLabel(totals.linkOpens, 'link click', 'link clicks') + ' · ' + countLabel(totals.qrOpens, 'QR scan', 'QR scans') : 'Visit totals unavailable';
        if (totals?.sharedOpens) summary.append(document.createTextNode(' · ' + countLabel(totals.sharedOpens, 'shared visit', 'shared visits')));
        const visits = text('ul', '', 'suite-preview-visits');
        for (const event of (data.clicks || []).slice(0, 3)) {
          const item = text('li');
          const channel = { qr: 'QR scan', link: 'Link click' }[event.channel] || 'Visit';
          item.append(text('strong', event.label || event.slug || 'Page'), text('span', [channel, when(event.clickedAt)].filter(Boolean).join(' · ')));
          visits.append(item);
        }
        if (visits.childElementCount) full.before(visits);
      } catch (error) {
        if (current()) summary.textContent = [401, 403].includes(error.status) ? 'Link access required' : 'Link activity unavailable';
      }
    }
    function showTabs() {
      buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.suiteTab === tab)));
      for (const [name, el] of panels) el.hidden = name !== tab;
    }
    function setRecord(value) {
      record = value; summaries.set(entry.applicationId, value.summary); explainFilter(); renderList();
    }
    function getDetail(force = false) {
      if (!force && record) return Promise.resolve(record);
      if (!force && detailLoad) return detailLoad;
      const id = entry.applicationId, token = epoch;
      const promise = client.applicationRequest(resource(id)).then(({ application }) => {
        if (entry?.applicationId === id && isCurrent(token) && detailLoad === promise) setRecord(application);
        return application;
      }).finally(() => { if (detailLoad === promise) detailLoad = null; });
      detailLoad = promise;
      return promise;
    }
    function connection(host, error) {
      host.replaceChildren();
      const status = text('p', error.message || 'Could not load resume links.', 'suite-status');
      status.setAttribute('role', 'status'); host.append(status);
      if ([401, 403].includes(error.status)) {
        const form = text('form', '', 'suite-connect');
        const field = text('label', 'Short Links workspace key', 'suite-field');
        const input = document.createElement('input'); input.type = 'password'; input.autocomplete = 'off'; input.required = true;
        field.append(input);
        const connect = text('button', 'Connect link access', 'btn-primary'); connect.type = 'submit';
        form.addEventListener('submit', event => {
          event.preventDefault();
          if (input.value.trim()) client.setToken(input.value.trim());
        });
        form.append(field, connect); host.append(form);
      }
      host.append(button('Retry', () => { void refreshSummaries(); void paint(true); }));
    }
    function statBar(host, summary) {
      const available = summary?.activityAvailable !== false && Number.isSafeInteger(summary?.totalOpens);
      const headline = text('h3', available ? countLabel(summary.totalOpens, 'visit', 'visits') : 'Visit totals unavailable', 'suite-visit-headline');
      if (available) headline.setAttribute('aria-label', headline.textContent + ' on this application’s links');
      host.replaceChildren(headline);
      const metrics = text('div', '', 'suite-metrics');
      for (const [label, count] of [[summary?.linkOpens === 1 ? 'link click' : 'link clicks', summary?.linkOpens],
        [summary?.qrOpens === 1 ? 'QR scan' : 'QR scans', summary?.qrOpens]]) {
        const known = summary?.activityAvailable !== false && Number.isSafeInteger(count) && count >= 0;
        const item = text('div');
        item.append(text('strong', known ? count.toLocaleString() : 'Unavailable'), document.createTextNode(' ' + label));
        metrics.append(item);
      }
      if (summary?.lastOpenedAt) headline.title = 'Last visit on these links: ' + when(summary.lastOpenedAt);
      host.append(metrics);
      if (!summary) return;
      const notes = [];
      if (summary.sharedOpens) notes.push(countLabel(summary.sharedOpens, 'shared visit', 'shared visits') + ' across applications');
      if (summary.beforeAttachmentOpens) notes.push(countLabel(summary.beforeAttachmentOpens, 'visit before attachment', 'visits before attachment'));
      if (summary.unclassifiedOpens) notes.push(countLabel(summary.unclassifiedOpens, 'visit with an unknown channel', 'visits with an unknown channel'));
      if (summary.unavailableOpens) notes.push(countLabel(summary.unavailableOpens, 'earlier visit with limited detail', 'earlier visits with limited detail'));
      if (notes.length) host.append(text('p', notes.join(' · '), 'suite-status'));
    }
    function prepareResume() {
      if (tab === 'resumes') { void selectVersion('new'); return; }
      focusNewResume = true;
      version = 'new';
      void switchTab('resumes');
    }
    function historyView(host) {
      if (!record.resumes.length) {
        host.append(text('p', 'This application has no resume links yet.', 'suite-status'),
          button('Prepare resume links', prepareResume, 'btn-primary'));
        return;
      }
      const toolbar = text('div', '', 'suite-history-toolbar');
      const stats = text('div', '', 'suite-history-stats');
      const ranking = text('div', '', 'suite-visited-pages');
      const jobId = entry.applicationId, token = epoch;
      const controls = text('div', '', 'suite-filter-grid');
      const filterPanel = text('div', '', 'suite-history-filters');
      filterPanel.id = 'suite-visit-filters';
      filterPanel.hidden = true;
      const toggle = button('Filters', () => {
        filterPanel.hidden = !filterPanel.hidden;
        toggle.setAttribute('aria-expanded', String(!filterPanel.hidden));
      }, 'suite-filter-toggle');
      toggle.setAttribute('aria-expanded', 'false');
      toggle.setAttribute('aria-controls', filterPanel.id);
      filterPanel.addEventListener('keydown', event => {
        if (event.key === 'Escape' && !event.defaultPrevented) {
          toggle.click(); toggle.focus();
        }
      });
      filterPanel.append(controls, ranking);
      toolbar.append(stats, toggle);
      const log = text('div');
      const options = pendingHistory || { resumeId: '', page: '', channel: '' };
      pendingHistory = options;
      const editionBySlug = new Map();
      for (const resume of record.resumes) for (const page of resume.pages || []) {
        if (page.slug && editions[page.target?.edition]) editionBySlug.set(page.slug, editions[page.target.edition]);
      }
      function showPages(pages) {
        ranking.replaceChildren();
        const active = (pages || []).filter(p => p.totalOpens || p.sharedOpens);
        if (!active.length || options.page) return;
        ranking.append(text('h4','Pages visited'));
        const overflow = text('details');
        if (active.length > 3) overflow.append(text('summary', countLabel(active.length - 3, 'more page', 'more pages')));
        active.forEach((p, i) => {
          const label = [p.label, editions[p.edition]].filter(Boolean).join(' · ');
          const row = button('', () => {
            options.page = p.slug;
            refresh('Page');
          }, 'suite-visit-page');
          row.setAttribute('aria-label', 'View visits for ' + label);
          const counts = [];
          if (p.totalOpens) counts.push(countLabel(p.totalOpens, 'visit', 'visits'));
          if (p.sharedOpens) counts.push(p.sharedOpens + ' shared');
          row.append(text('span', label), text('span', counts.join(' · ')));
          (i < 3 ? ranking : overflow).append(row);
        });
        if (active.length > 3) ranking.append(overflow);
      }
      function refresh(focusLabel) {
        controls.replaceChildren();
        stats.replaceChildren();
        ranking.replaceChildren();
        const versions = record.resumes.filter(r => !options.resumeId || r.id === options.resumeId);
        const pages = new Map();
        for (const r of versions) for (const p of r.pages || []) {
          const key = p.destination || p.slug;
          if (!pages.has(key) || p.slug < pages.get(key).slug) pages.set(key, p);
        }
        const choices = [...pages.values()].map(p => [p.slug, [p.label, editions[p.target?.edition]].filter(Boolean).join(' · ')]);
        choices.sort((a,b) => a[1].localeCompare(b[1]) || a[0].localeCompare(b[0]));
        controls.append(
          select('Resume version', [['', 'All versions'], ...record.resumes.map(r => [r.id, r.title])], options.resumeId, v => { options.resumeId = v; options.page = ''; refresh('Resume version'); }),
          select('Page', [['', 'All pages'], ...choices], options.page, v => { options.page = v; refresh('Page'); }),
          select('Visit type', [['', 'All visits'], ['link', 'Link clicks'], ['qr', 'QR scans']], options.channel, v => { options.channel = v; refresh('Visit type'); })
        );
        if (focusLabel) controls.querySelector('[aria-label="' + focusLabel + '"]')?.focus({ preventScroll:true });
        viewer?.destroy();
        const filters = Object.fromEntries(Object.entries(options).filter(([,value]) => value));
        const activeFilters = Object.keys(filters).length;
        toggle.textContent = activeFilters ? 'Filters (' + activeFilters + ')' : 'Filters';
        viewer = window.ShortLinksHistory.mount(log, { title: '', endpoint: resource(jobId) + '/clicks',
          filters, applicationHistory:true, editionFor: slug => editionBySlug.get(slug) || '',
          request: client.applicationRequest, onSummary: (summary, pages) => {
            if (entry?.applicationId !== jobId || tab !== 'clicks' || !isCurrent(token)) return;
            statBar(stats, summary);
            showPages(pages);
            if (!summary || Object.keys(filters).length) return;
            const complete = summary.activityAvailable !== false && Number.isSafeInteger(summary.totalOpens);
            setRecord({ ...record, summary:{ ...record.summary, ...summary, activityAvailable:complete } });
          } });
      }
      host.append(toolbar, filterPanel, log); refresh();
    }
    function notify(host, value) { const status = text('p', value, 'suite-status'); status.setAttribute('role','status'); host.append(status); }
    async function editAssociation(action, resumeId, host, controls) {
      if (detailBusy || !entry) return;
      detailBusy = true;
      const activeEntry = entry, requestId = crypto.randomUUID();
      const id = activeEntry.applicationId;
      controls.forEach(b => b.disabled = true);
      try {
        const data = await client.applicationRequest(resource(id), { method: 'POST',
          body: { action, resumeId, requestId, revision: record.revision } });
        if (entry !== activeEntry) return;
        setRecord(data.application);
        version = resumeId; stateUrl(true); await paint();
      } catch (error) {
        if (entry !== activeEntry) return;
        notify(host, error.message);
        host.append(button('Reload versions', () => paint(true)));
      } finally { if (entry === activeEntry) { detailBusy = false; controls.forEach(b => b.disabled = false); } }
    }
    async function attachChooser(host, opener) {
      if (host.querySelector('.suite-attach')) return;
      const row = text('div', '', 'suite-attach');
      opener.closest('.suite-resume-toolbar').after(row);
      opener.disabled = true;
      const current = entry;
      try {
        const data = await client.request('/api/short-links/_resumes');
        if (!row.isConnected || entry !== current) return;
        const active = new Set(record.resumes.filter(r => r.active).map(r => r.id));
        const options = data.resumes.filter(r => !r.removalPending && !active.has(r.id));
        if (!options.length) { notify(row, 'No other resume sets are available to attach.'); }
        else {
          let selected = '';
          const field = select('Existing resume', [['','Choose a resume'], ...options.map(r => [r.id,r.title])], '', v => { selected = v; attach.disabled = !v; });
          const attach = button('Attach these links', () => editAssociation('attach', selected, row, [attach, cancel]), 'btn-primary');
          attach.disabled = true;
          row.append(field, text('p','These printed links keep their codes. Once another application uses the same codes, later visits appear as shared.', 'suite-status'), attach);
          field.querySelector('select').focus();
        }
        const cancel = button('Cancel', () => { row.remove(); opener.disabled = false; opener.focus(); });
        row.append(cancel);
      } catch (error) { notify(row, error.message); opener.disabled = false; row.append(button('Close', () => row.remove())); }
    }
    function decorateResume(host, chosen, association) {
      host.replaceChildren();
      association.replaceChildren();
      if (!chosen) return;
      if (chosen.active && !chosen.removed) {
        const unlink = button('Unlink from application', () => {
          association.replaceChildren(text('p','Keep its printed codes and end this association?'));
          const confirm = button('Unlink resume', () => editAssociation('detach', chosen.id, association, [confirm]));
          const cancel = button('Cancel', () => { association.replaceChildren(unlink); unlink.focus(); });
          association.append(confirm, cancel);
          cancel.focus();
        }, 'suite-text-action');
        association.append(unlink);
        window.JobResumeWord.mount(host, { entry, resume: chosen, ...wordOptions });
      } else {
        notify(host, chosen.removed ? 'This resume compilation was removed. Available visits are in Click history.' :
          'This version was previously linked. Its recorded visits are in Click history.');
      }
    }
    function resumeEditor(host, id, extra, managementRoot, association) {
      const activeEntry = entry, token = epoch;
      let editorId = id;
      const addr = resource(activeEntry.applicationId);
      const valid = () => host.isConnected && entry === activeEntry && isCurrent(token) && tab === 'resumes';
      editor = window.ShortLinksResumes.mount({
        root: host, embedded: true, managementRoot, applicationCompany: activeEntry.company,
        applicationTitle: [activeEntry.company, activeEntry.title].filter(Boolean).join(' — ').slice(0,160),
        journalKey: 'job_resume_' + owner + '_' + activeEntry.applicationId,
        navigation: {
          read: () => ({ id:editorId, view: editorId === 'new' ? 'new' : 'links' }),
          href: (next) => jobUrl(activeEntry.applicationId,'resumes',next),
          write: (next, view, replace) => {
            const initialSelection = editorId === next;
            editorId = version = next;
            if (valid()) stateUrl(replace || initialSelection);
          }
        },
        request: async (path, opts = {}) => {
          if (!valid()) throw new Error('This job is no longer open.');
          const payload = typeof opts.body === 'string' ? JSON.parse(opts.body) : opts.body;
          if (path === '/api/short-links/_resumes' && opts.method === 'POST') {
            const result = await client.applicationRequest(addr, { method:'POST', body:{...payload, action:'create', revision:record.revision} });
            if (valid()) setRecord(result.application);
            return result;
          }
          return client.request(path, opts);
        },
        loadCatalog: async force => {
          if (!catalog || force) catalog = client.request('/api/short-links/sets/_destinations');
          try { return await catalog; } catch (error) { catalog = null; throw error; }
        },
        pageUrl: (p, site) => new URL(p.path, site === 'personal' ? 'https://www.danielshort.me' : 'https://danielshort.me'),
        drawQr: client.drawBasicQr,
        qrEditorUrl: page => client.qrEditorUrl(page.slug, { returnTo: jobUrl(activeEntry.applicationId, 'resumes', version).href }),
        copy: async ({text: value}) => { try { await navigator.clipboard.writeText(value); return true; } catch { return false; } },
        hasAccess: valid, getCredential: () => owner,
        onRemoved: async () => {
          if (!valid()) return;
          version = '';
          await paint(true);
          if (entry === activeEntry) stateUrl(true);
          void refreshSummaries();
        },
        onSaved: async (r, { created }) => {
          if (!valid()) return;
          editorId = version = r.id; stateUrl(true);
          if (!created) { try { await getDetail(true); } catch { return; } }
          if (!valid()) return;
          updateVersionSelector();
          decorateResume(extra, record.resumes.find(resume => resume.id === version), association);
        }
      });
      const workspace = editor, origin = document.activeElement;
      const moveFocus = id === 'new' && focusNewResume;
      focusNewResume = false;
      workspace.open(id, id === 'new' ? 'new' : 'links').then(() => {
        if (moveFocus && editor === workspace && valid() && version === 'new' &&
          (document.activeElement === origin || document.activeElement === document.body)) {
          const target = host.querySelector('[data-resume-focus="source"]') || host.querySelector('[data-resume-focus="website"]');
          target?.focus({ preventScroll: true });
        }
      });
    }
    function updateVersionSelector() {
      const panel = panels.get('resumes');
      const control = panel.querySelector('[data-suite-versions]');
      if (!control || !record) return;
      const body = panel.querySelector('.suite-resume-editor');
      const management = body.querySelector('.suite-resume-management');
      const actions = body.querySelector('.suite-resume-actions');
      const preparing = version === 'new';
      management.hidden = preparing;
      actions.querySelector('[data-suite-fresh]').hidden = preparing;
      const target = preparing ? body : management;
      if (actions.parentElement !== target) target.append(actions);
      // Keep a single version below its links. A choice between versions comes first.
      if (!preparing && record.resumes.length > 1) body.before(control);
      else management.before(control);
      control.replaceChildren();
      if (record.resumes.length) {
        const choices = record.resumes.map(r => [r.id, r.title + (r.removed ? ' (removed)' : !r.active ? ' (previous)' : '')]);
        if (version === 'new') choices.push(['new','New resume links']);
        control.append(select('Resume version', choices, version, v => void selectVersion(v)));
      }
    }
    async function selectVersion(id) {
      if (editor && await editor.flush() === false) return;
      focusNewResume = id === 'new';
      version = id; stateUrl(); void paint();
    }
    function resumeView(host) {
      const controls = text('div','','suite-resume-toolbar');
      const switcher = text('div', '', 'suite-versions'); switcher.dataset.suiteVersions = '';
      const fresh = button('Prepare resume links', prepareResume, 'suite-text-action');
      fresh.dataset.suiteFresh = '';
      const attach = button('Attach links already sent', () => attachChooser(host, attach), 'suite-text-action');
      const chosen = record.resumes.find(r => r.id === version) || record.resumes.find(r => r.active) || record.resumes[0];
      if (version !== 'new') version = chosen?.id || 'new';
      const body = text('div','','suite-resume-editor'), extra = text('div','','suite-resume-extras');
      const management = text('details', '', 'suite-resume-management');
      const fields = text('div', '', 'resume-view suite-managed-fields');
      const actions = text('div', '', 'suite-resume-actions');
      const association = text('div', '', 'suite-version-actions');
      controls.append(fresh, attach);
      actions.append(controls, association);
      management.append(text('summary', 'Manage resume'), fields, actions);
      body.append(switcher, management);
      host.append(body, extra);
      updateVersionSelector();
      if (version === 'new' || (chosen?.active && !chosen.removed)) resumeEditor(body, version, extra, fields, association);
      if (version !== 'new') {
        decorateResume(extra, chosen, association);
        if (!chosen.active || chosen.removed) body.before(extra);
      }
    }
    async function paint(force = false) {
      const task = ++run, token = epoch;
      releaseControls(); showTabs();
      if (!entry || tab === 'details') return;
      const host = panels.get(tab); host.replaceChildren();
      if (!record || force) notify(host, 'Loading application links…');
      try {
        await getDetail(force || (tab === 'clicks' && record?.resumes.length === 0));
        if (run !== task || !isCurrent(token)) return;
        host.replaceChildren();
        if (tab === 'clicks') historyView(host); else resumeView(host);
      } catch (error) { if (task === run && isCurrent(token)) connection(host, error); }
    }
    async function switchTab(next, push = true) {
      next = safeTab(next);
      if (!entry || next === tab) return;
      if (editor && await editor.flush() === false) return;
      if (tab !== 'details') panels.get(tab).replaceChildren();
      if (next !== 'resumes') focusNewResume = false;
      tab = next;
      if (push) stateUrl();
      void paint();
    }
    function open(job, { panel = 'details', resume = '', push = true } = {}) {
      syncIdentity();
      if (!owner || !job?.applicationId) return;
      if (job.applicationId !== entry?.applicationId) loseDetail();
      entry = job; tab = safeTab(panel); version = resume;
      focusNewResume = push && tab === 'resumes' && version === 'new';
      if (push) stateUrl();
      void paint();
    }
    async function close(push = true) {
      if (editor && await editor.flush() === false) return false;
      loseDetail(); if (push) stateUrl(true);
      return true;
    }
    buttons.forEach((b,i) => {
      b.addEventListener('click', () => { void switchTab(b.dataset.suiteTab); });
      b.addEventListener('keydown', event => {
        if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
        event.preventDefault();
        const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1 : (i + (event.key === 'ArrowLeft' ? -1 : 1) + buttons.length) % buttons.length;
        buttons[next].focus(); buttons[next].click();
      });
    });
    window.addEventListener('popstate', () => onRoute(route()));
    window.addEventListener('shortlinks:access-changed', () => {
      clearPreview();
      epoch++; record = catalog = detailLoad = null; summaries.clear(); listState='loading'; releaseControls();
      void refreshSummaries(); if (entry) void paint(true);
    });
    async function prepareNavigation() {
      if (!editor || await editor.flush()) return true;
      stateUrl(true);
      return false;
    }
    return { open, close, prepareNavigation, route, refreshSummaries, summaryLabel, syncIdentity, showPreview, clearPreview,
      listActivity: id => listState === 'ready' ? summaries.get(id) || null : null,
      matches: id => {
        const item = summaries.get(id);
        return !filter?.checked || Boolean(item && item.activityAvailable !== false && (item.totalOpens || item.sharedOpens || item.beforeAttachmentOpens || item.unavailableOpens));
      } };
  }
  window.JobResumeSuite = Object.freeze({ mount });
})();
