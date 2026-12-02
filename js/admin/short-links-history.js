/* Recorded clicks for a short link or a resume. */
(() => {
  'use strict';

  const timeFormat = new Intl.DateTimeFormat(undefined, {
    year: 'numeric', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', second: '2-digit'
  });

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function action(text) {
    const button = element('button', 'shortlinks-history-action', text);
    button.type = 'button';
    return button;
  }

  function textValue(value) {
    return value == null ? '' : String(value).trim();
  }

  function count(value) {
    if (value == null || value === '') return null;
    const number = Number(value);
    return Number.isFinite(number) && number >= 0 ? number : null;
  }

  function quantity(number, singular, plural) {
    return number.toLocaleString() + ' ' + (number === 1 ? singular : plural);
  }

  function agentDetails(value) {
    const agent = textValue(value);
    const browsers = [
      ['Microsoft Edge', /Edg(?:e|A|iOS)?\//], ['Firefox', /(?:Firefox|FxiOS)\//],
      ['Chrome', /(?:Chrome|CriOS)\//], ['Chromium', /Chromium\//], ['Safari', /Version\/.*Safari\//]
    ];
    const systems = [['Windows', /Windows NT/], ['Android', /Android/], ['iOS', /iPhone|iPad|iPod/], ['macOS', /Mac OS X/], ['Linux', /Linux/]];
    return [browsers.find(([, pattern]) => pattern.test(agent))?.[0], systems.find(([, pattern]) => pattern.test(agent))?.[0]];
  }

  function eventRow(event, showLink) {
    const row = element('details', 'shortlinks-history-event');
    const summary = element('summary', 'shortlinks-history-event-head');
    const timestamp = new Date(event.clickedAt);
    const time = element('time', 'shortlinks-history-time', event.clickedAt && Number.isFinite(timestamp.getTime())
      ? timeFormat.format(timestamp) : (textValue(event.clickedAt) || 'Time unavailable'));
    if (event.clickedAt && Number.isFinite(timestamp.getTime())) time.dateTime = timestamp.toISOString();
    const channel = textValue(event.channel).toLowerCase();
    const source = { qr: 'QR scan', link: 'Link click', shortlink: 'Link click' }[channel];
    const attribution = { shared:'Shared across applications', 'before-attachment':'Before attachment' }[event.attribution];
    const context = [event.resumeTitle, showLink ? event.label || event.slug : '', attribution, event.placementName || event.placementId, event.refererHost || event.country]
      .map(textValue).filter(Boolean).join(' · ');
    const info = element('span', 'shortlinks-history-event-info');
    info.append(time, element('span', 'shortlinks-history-context', [source || 'Source unavailable', context].filter(Boolean).join(' · ')));
    const arrow = element('span', 'shortlinks-history-chevron');
    arrow.setAttribute('aria-hidden', 'true');
    summary.append(info, arrow);

    const grid = element('dl', 'shortlinks-history-metadata');
    const [browser, system] = agentDetails(event.userAgent);
    const httpStatus = Number(event.statusCode);
    const fields = [
      ['Resume', event.resumeTitle], ['Attribution', attribution],
      ['Link', event.slug], ['Link label', event.label], ['Source', source], ['Placement', event.placementName],
      ['Placement ID', event.placementId], ['Destination', event.destination], ['Redirect status', httpStatus >= 100 && httpStatus <= 599 ? httpStatus : ''],
      ['Request host', event.host], ['Request path', event.path], ['Referring page', event.referer],
      ['Referring host', event.refererHost], ['Approximate city', event.city], ['State or region (approximate)', event.region], ['Country', event.country],
      ['Time zone', event.timezone], ['Latitude', event.latitude], ['Longitude', event.longitude],
      ['Browser', browser], ['Operating system', system], ['User agent', event.userAgent], ['Recorded time', event.clickedAt], ['Event ID', event.clickId]
    ];
    for (const [label, value] of fields) {
      if (!textValue(value)) continue;
      const pair = element('div', 'shortlinks-history-field');
      pair.append(element('dt', '', label), element('dd', '', textValue(value)));
      grid.append(pair);
    }
    row.append(summary, grid);
    return row;
  }

  function mount(host, { resumeId, slug, request, endpoint, filters, onSummary, applicationHistory = false, title = 'Click history' }) {
    const base = endpoint || (resumeId
      ? '/api/short-links/_resumes/' + encodeURIComponent(resumeId) + '/clicks'
      : '/api/short-links/clicks/' + encodeURIComponent(slug));
    const root = element('section', 'shortlinks-history');
    root.setAttribute('aria-label', title || 'Click history');
    const head = element('div', 'shortlinks-history-head');
    if (title) head.append(element('h3', '', title));
    const refresh = action('Refresh');
    head.append(refresh);
    const totals = element('p', 'shortlinks-history-totals');
    const baseline = element('p', 'shortlinks-history-baseline');
    const list = element('div', 'shortlinks-history-list');
    const status = element('p', 'shortlinks-history-status');
    status.setAttribute('role', 'status');
    const olderLabel = applicationHistory ? 'Load older visits' : 'Load older clicks';
    const more = action(olderLabel);
    more.hidden = true;
    root.append(head, totals, baseline, list, status, more);
    host.replaceChildren(root);

    let next = null;
    let pageRequest = 0;
    let busy = false;
    let disposed = false;
    let shown = 0;
    let failed = false;

    function showTotals(summary) {
      const aggregate = count(summary.aggregateClicks);
      const records = count(summary.recordedEventCount);
      const historical = count(summary.historicalClicks);
      totals.textContent = [
        aggregate == null || applicationHistory ? '' : quantity(aggregate, 'total click', 'total clicks'),
        records == null ? quantity(shown, 'event shown', 'events shown') :
          shown.toLocaleString() + ' of ' + (applicationHistory ? quantity(records, 'recorded visit shown', 'recorded visits shown') :
            quantity(records, 'recorded event shown', 'recorded events shown'))
      ].filter(Boolean).join(' · ');
      baseline.textContent = historical > 0
        ? (applicationHistory ? quantity(historical, 'earlier visit has', 'earlier visits have') + ' totals only.' :
          'Historical baseline includes ' + quantity(historical, 'earlier click', 'earlier clicks') + ' without individual event details.')
        : '';
      if (!baseline.textContent && historical === null && aggregate > shown && !next && summary.baselineAvailable !== true) {
        baseline.textContent = applicationHistory ? 'Earlier visits include totals without individual details.' : 'Some clicks in the total have no individual event details.';
      }
    }

    async function loadPage(older) {
      if (disposed || (older && (busy || !next))) return;
      const returnToOlderEvents = older && document.activeElement === more;
      const id = ++pageRequest;
      busy = true;
      failed = false;
      refresh.disabled = true;
      more.setAttribute('aria-disabled', 'true');
      list.setAttribute('aria-busy', 'true');
      status.textContent = older ? 'Loading older clicks…' : 'Loading click history…';
      delete status.dataset.tone;
      const query = new URLSearchParams({ ...filters, limit: '50' });
      if (older) query.set('cursor', next);
      try {
        const data = await request(base + '?' + query, { method: 'GET' });
        if (disposed || id !== pageRequest) return;
        if (!Array.isArray(data?.clicks)) throw new Error('Click history could not be read.');
        const rows = document.createDocumentFragment();
        data.clicks.forEach(click => rows.append(eventRow(click, !!(resumeId || endpoint))));
        if (!older) {
          list.replaceChildren();
          shown = 0;
        }
        list.append(rows);
        shown += data.clicks.length;
        next = data.nextCursor || null;
        showTotals(data.summary || {});
        // The first page starts a snapshot. Loading older visits continues its
        // cursor even when a new visit arrives between requests.
        if (!older) onSummary?.(data.summary || null, data.pages);
        const message = count(data.summary?.aggregateClicks) === 0 ? (applicationHistory ? 'No recorded visits yet.' : 'No clicks yet.') :
          (applicationHistory ? 'No individual visit details are available.' : 'No individual click details are available.');
        status.textContent = shown ? '' : message;
        const followPage = returnToOlderEvents && !next && document.activeElement === more;
        more.hidden = !next;
        more.textContent = olderLabel;
        if (followPage) {
          const firstNew = list.querySelectorAll('summary')[shown - data.clicks.length];
          (firstNew || refresh).focus({ preventScroll: true });
        }
      } catch (error) {
        if (disposed || id !== pageRequest) return;
        failed = true;
        status.dataset.tone = 'error';
        status.textContent = error?.message || 'Could not load click history.';
        if (!older) onSummary?.(null);
        more.hidden = false;
        more.textContent = 'Try again';
        more.dataset.retry = older ? 'older' : 'first';
      } finally {
        if (!disposed && id === pageRequest) {
          busy = false;
          refresh.disabled = false;
          more.removeAttribute('aria-disabled');
          list.setAttribute('aria-busy', 'false');
        }
      }
    }

    refresh.addEventListener('click', () => loadPage(false));
    more.addEventListener('click', () => { if (!busy) void loadPage(failed ? more.dataset.retry === 'older' : true); });
    void loadPage(false);
    return {
      refresh: () => loadPage(false),
      destroy() {
        disposed = true;
        root.remove();
      }
    };
  }

  window.ShortLinksHistory = { mount };
})();
