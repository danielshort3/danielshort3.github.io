/* Recorded clicks for a short link or a resume. */
(() => {
  'use strict';

  const timeFormat = new Intl.DateTimeFormat(undefined, {
    year: 'numeric', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', second: '2-digit'
  });
  const clockFormat = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' });
  const dayFormat = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric' });
  const datedYearFormat = new Intl.DateTimeFormat(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
  const sourceLabel = channel => ({ qr: 'QR scan', link: 'Link click', shortlink: 'Link click' }[textValue(channel).toLowerCase()] || '');
  const attributionLabel = value => ({ shared: 'Shared across applications', 'before-attachment': 'Before attachment' }[value] || '');
  let visitViewId = 0;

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

  function recordedFields(event) {
    const [browser, system] = agentDetails(event.userAgent);
    const httpStatus = Number(event.statusCode);
    return [
      ['Resume', event.resumeTitle], ['Attribution', attributionLabel(event.attribution)],
      ['Link', event.slug], ['Link label', event.label], ['Source', sourceLabel(event.channel)], ['Placement', event.placementName],
      ['Placement ID', event.placementId], ['Destination', event.destination], ['Redirect status', httpStatus >= 100 && httpStatus <= 599 ? httpStatus : ''],
      ['Request host', event.host], ['Request path', event.path], ['Referring page', event.referer],
      ['Referring host', event.refererHost], ['Approximate city', event.city], ['State or region (approximate)', event.region], ['Country', event.country],
      ['Time zone', event.timezone], ['Latitude', event.latitude], ['Longitude', event.longitude],
      ['Browser', browser], ['Operating system', system], ['User agent', event.userAgent], ['Recorded time', event.clickedAt], ['Event ID', event.clickId]
    ];
  }

  function fieldList(className, fields) {
    const grid = element('dl', className);
    for (const [label, value, rowClass] of fields) {
      if (!textValue(value)) continue;
      const pair = element('div', 'shortlinks-history-field');
      if (rowClass) pair.classList.add(rowClass);
      pair.append(element('dt', '', label), element('dd', '', textValue(value)));
      grid.append(pair);
    }
    return grid;
  }

  function visitTime(event, timestamp, format) {
    const time = element('time', 'shortlinks-history-time', timestamp ? format.format(timestamp) : (textValue(event.clickedAt) || 'Time unavailable'));
    if (timestamp) {
      time.dateTime = timestamp.toISOString();
      time.title = timeFormat.format(timestamp);
    }
    return time;
  }

  function recordedDate(event) {
    const value = Date.parse(event.clickedAt);
    return Number.isFinite(value) ? new Date(value) : null;
  }

  function chevron() {
    const arrow = element('span', 'shortlinks-history-chevron');
    arrow.setAttribute('aria-hidden', 'true');
    return arrow;
  }

  function eventRow(event, showLink) {
    const row = element('details', 'shortlinks-history-event');
    const summary = element('summary', 'shortlinks-history-event-head');
    const context = [sourceLabel(event.channel) || 'Source unavailable', event.resumeTitle, showLink ? event.label || event.slug : '',
      attributionLabel(event.attribution), event.placementName || event.placementId, event.refererHost || event.country]
      .map(textValue).filter(Boolean).join(' · ');
    const info = element('span', 'shortlinks-history-event-info');
    info.append(visitTime(event, recordedDate(event), timeFormat), element('span', 'shortlinks-history-context', context));
    summary.append(info, chevron());
    row.append(summary, fieldList('shortlinks-history-metadata', recordedFields(event)));
    return row;
  }

  function websiteLabel(event, editionFor) {
    // A destination saved with the visit describes that redirect, even if the link was later edited.
    if (event.destination) {
      try {
        const destination = new URL(event.destination);
        if (/^https?:$/.test(destination.protocol)) {
          if (['danielshort.me', 'www.danielshort.me'].includes(destination.hostname)) {
            const prefix = destination.pathname.split('/')[1];
            return ({ tourism: 'Tourism', analytics: 'Analytics', 'data-science': 'Data Science' }[prefix] || 'Personal');
          }
          return destination.hostname;
        }
      } catch { /* Older records may contain a partial destination. */ }
    }
    return editionFor?.(event.slug) || '';
  }

  function deviceLabel(userAgent) {
    const agent = textValue(userAgent);
    if (/iPad|Tablet|Kindle|Silk\//i.test(agent)) return 'Tablet';
    if (/Mobi|iPhone|iPod|IEMobile|Windows Phone/i.test(agent)) return 'Mobile';
    if (/Android/i.test(agent)) return 'Android device';
    if (/Windows NT|Macintosh|X11|CrOS/i.test(agent) && agentDetails(agent)[0]) return 'Desktop';
    return '';
  }

  function visitDetails(event, editionFor) {
    const panel = element('div', 'shortlinks-visit-details');
    const location = [event.city, event.region].map(textValue).filter(Boolean).join(', ') || textValue(event.country);
    const common = fieldList('shortlinks-visit-fields', [
      ['Page', event.label || event.slug, 'shortlinks-visit-in-row'], ['Website', websiteLabel(event, editionFor)],
      ['Visit type', sourceLabel(event.channel) || 'Source unavailable', 'shortlinks-visit-in-row'],
      ['Approx. location', location || 'Not recorded'], ['Device', deviceLabel(event.userAgent) || 'Unavailable']
    ]);
    const more = element('details', 'shortlinks-visit-additional');
    more.append(element('summary', '', 'More visit details'), fieldList('shortlinks-visit-fields', recordedFields(event)));
    panel.append(common, more);
    return panel;
  }

  function visitIcon(channel) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('class', 'shortlinks-visit-icon');
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS(ns, 'path');
    const link = 'M10 13a4 4 0 0 0 6 .5l3.5-3.5a4 4 0 0 0-5.7-5.7l-2 2M14 11a4 4 0 0 0-6-.5L4.5 14a4 4 0 0 0 5.7 5.7l2-2';
    const qr = 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h3v3h4v4h-3M14 19v2M20 14h1';
    path.setAttribute('d', channel === 'qr' ? qr : sourceLabel(channel) ? link : 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zm0 4v5l3 2');
    svg.append(path);
    return svg;
  }

  function applicationVisits(list, editionFor) {
    const view = element('div', 'shortlinks-visit-browser');
    view.hidden = true;
    const stream = element('div', 'shortlinks-visit-stream');
    const columns = element('div', 'shortlinks-visit-columns');
    columns.setAttribute('aria-hidden', 'true');
    for (const label of ['Time', 'Page', 'Visit type']) columns.append(element('span', '', label));
    stream.append(columns, list);
    const inspector = element('aside', 'shortlinks-visit-inspector');
    const title = element('h4', '', 'Visit details');
    const panelId = 'shortlinks-selected-visit-' + (++visitViewId);
    title.id = panelId + '-title';
    inspector.setAttribute('aria-labelledby', title.id);
    inspector.hidden = true;
    inspector.append(title);
    view.append(stream, inspector);
    const wide = window.matchMedia('(min-width: 900px)');
    const seen = new Map();
    let group, first, active, panel, deliberate = false;

    function placeDetails() {
      inspector.hidden = !active || !wide.matches;
      if (active) (wide.matches ? inspector : active.row).append(panel);
    }
    function select(visit, manual) {
      deliberate = manual;
      if (active === visit) return;
      if (active) {
        active.row.open = false;
        active.summary.removeAttribute('aria-controls');
        panel.remove();
      }
      active = visit;
      if (active) {
        active.row.open = true;
        panel = visitDetails(active.event, editionFor);
        panel.id = panelId;
        active.summary.setAttribute('aria-controls', panelId);
      }
      placeDetails();
    }
    function changeLayout() {
      if (wide.matches && !active && first) select(first, false);
      else if (!wide.matches && active && !deliberate) select(null, false);
      else placeDetails();
    }
    wide.addEventListener('change', changeLayout);

    function append(clicks, reset) {
      const restore = reset && deliberate && active?.key;
      if (reset) {
        select(null, false);
        list.replaceChildren();
        seen.clear();
        first = group = null;
      }
      let firstNew = null, added = 0;
      for (const event of clicks) {
        const key = event.clickId && JSON.stringify([event.slug, event.clickId]);
        if (key && seen.has(key)) continue;
        const timestamp = recordedDate(event);
        const day = timestamp?.toDateString() || 'Date unavailable';
        if (!group || group.dataset.day !== day) {
          group = element('section', 'shortlinks-visit-day');
          group.dataset.day = day;
          const format = timestamp?.getFullYear() === new Date().getFullYear() ? dayFormat : datedYearFormat;
          group.append(element('h4', '', timestamp ? format.format(timestamp) : day));
          list.append(group);
        }
        const row = element('details', 'shortlinks-history-event shortlinks-visit');
        const summary = element('summary', 'shortlinks-history-event-head');
        const page = element('span', 'shortlinks-visit-page', event.label || event.slug || 'Page unavailable');
        const attribution = attributionLabel(event.attribution);
        if (attribution) page.append(element('small', '', attribution));
        summary.append(visitTime(event, timestamp, clockFormat), visitIcon(event.channel), page,
          element('span', 'shortlinks-visit-type', sourceLabel(event.channel) || 'Source unavailable'), chevron());
        const visit = { event, row, summary, key };
        summary.addEventListener('click', e => {
          e.preventDefault();
          select(active === visit && !wide.matches ? null : visit, true);
        });
        if (key) seen.set(key, visit);
        row.append(summary);
        group.append(row);
        if (!first) first = visit;
        if (!firstNew) firstNew = summary;
        added++;
      }
      view.hidden = !first;
      if (restore && seen.has(restore)) select(seen.get(restore), true);
      else if (!active && wide.matches && first) select(first, false);
      return { added, firstNew };
    }
    return { view, append, destroy: () => wide.removeEventListener('change', changeLayout) };
  }

  function mount(host, { resumeId, slug, request, endpoint, filters, onSummary, editionFor, applicationHistory = false, title = 'Click history' }) {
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
    const visits = applicationHistory ? applicationVisits(list, editionFor) : null;
    if (visits) {
      root.classList.add('shortlinks-history--application');
      const footer = element('div', 'shortlinks-visit-footer');
      footer.append(totals, more, refresh);
      if (title) root.append(head);
      root.append(baseline, visits.view, status, footer);
    } else {
      root.append(head, totals, baseline, list, status, more);
    }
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
        let firstNew;
        if (!older) shown = 0;
        if (visits) {
          const page = visits.append(data.clicks, !older);
          shown += page.added;
          firstNew = page.firstNew;
        } else {
          const rows = data.clicks.map(click => eventRow(click, !!(resumeId || endpoint)));
          if (!older) list.replaceChildren();
          list.append(...rows);
          shown += rows.length;
          firstNew = rows[0]?.querySelector('summary');
        }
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
        visits?.destroy();
        root.remove();
      }
    };
  }

  window.ShortLinksHistory = { mount };
})();
