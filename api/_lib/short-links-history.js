'use strict';

const { createHash } = require('node:crypto');
const { mapInGroups } = require('./short-links-resume-activity');
const { addHistoryLocation } = require('./short-link-locations');

function historyOptions(req){
  const params = new URL(req.url || '/', 'https://localhost').searchParams;
  return {
    limit: params.get('limit') ?? req.query?.limit,
    cursor: params.get('cursor') ?? req.query?.cursor ?? ''
  };
}

function validTotals(totals){
  return totals && typeof totals.baselineAvailable === 'boolean' &&
    typeof totals.reconciledAt === 'string' &&
    ['aggregateClicks', 'historicalClicks', 'recordedEventCount'].every(key =>
      totals[key] === null || (Number.isSafeInteger(totals[key]) && totals[key] >= 0));
}

function decodeCursor(raw, scope, links){
  if (raw === '') return null;
  try {
    if (typeof raw !== 'string' || raw.length > 4096 || !/^[A-Za-z0-9_-]+$/.test(raw)) throw new Error();
    const cursor = JSON.parse(Buffer.from(raw, 'base64url').toString('utf8'));
    if (cursor.scope !== scope || typeof cursor.id !== 'string' || !cursor.id || Buffer.byteLength(cursor.id) > 1024 ||
        !links.some(link => link.slug === cursor.slug) || !Number.isSafeInteger(cursor.seen) || cursor.seen < 1 ||
        !validTotals(cursor.totals)) throw new Error();
    return cursor;
  } catch {
    throw Object.assign(new Error('Invalid history cursor. Refresh the history to continue.'), { statusCode: 400 });
  }
}

function count(value){
  if (value == null || value === '') return null;
  const n = Number(value);
  return Number.isSafeInteger(n) && n >= 0 ? n : null;
}

function startingTotals(sources){
  let aggregate = 0;
  let hasAggregate = false;
  let historical = 0;
  let recorded = 0;
  let allRecorded = true;
  let baselineAvailable = false;
  let reconciledAt = '';
  for (const { baseline, link } of sources) {
    const older = count(baseline?.historicalClicks) ?? count(baseline?.count);
    const events = count(baseline?.recordedEventCount);
    const lifetime = count(baseline?.aggregateClicks) ??
      (older !== null && events !== null ? older + events : count(link.clicks));
    if (lifetime !== null) { aggregate += lifetime; hasAggregate = true; }
    historical += older || 0;
    recorded += events || 0;
    if (events === null && lifetime !== 0) allRecorded = false;
    if (baseline) baselineAvailable = true;
    if (baseline?.reconciledAt > reconciledAt) reconciledAt = baseline.reconciledAt;
  }
  return {
    aggregateClicks: hasAggregate || !sources.length ? aggregate : null,
    historicalClicks: baselineAvailable ? historical : null,
    recordedEventCount: allRecorded ? recorded : null,
    baselineAvailable, reconciledAt
  };
}

function buildHistorySummary(totals, returned, seen, more){
  // At the end we know exactly how many events are still retained, including
  // for old links which never had an explicit reconciliation record.
  const missing = !more && totals.aggregateClicks !== null ? Math.max(0, totals.aggregateClicks - seen) : null;
  return {
    ...totals,
    historicalClicks: missing !== null ? Math.max(missing, totals.historicalClicks || 0) : totals.historicalClicks,
    recordedEventCount: more ? totals.recordedEventCount : seen,
    detailedEventsReturned: returned,
    retentionMode: 'indefinite-target',
    retentionVerified: false
  };
}

function serializeClick(item, link){
  const text = key => typeof item[key] === 'string' ? item[key] : '';
  const placementId = text('placementId');
  const placement = placementId && Array.isArray(link.placements) && link.placements.find(entry => entry?.id === placementId);
  const click = {
    slug: link.slug, label: link.label || link.destination || link.slug,
    clickId: item.clickId, clickedAt: text('clickedAt'),
    channel: ['qr', 'link'].includes(item.channel) ? item.channel : 'unknown',
    placementId, placementName: placement?.name || '',
    statusCode: Number.isFinite(Number(item.statusCode)) ? Number(item.statusCode) : 0
  };
  // Return the existing allowlist of stored fields. Older events may have
  // richer context than today's coarse country and referrer-host records.
  for (const field of ['destination', 'host', 'path', 'referer', 'refererHost', 'userAgent',
    'country', 'timezone', 'latitude', 'longitude']) {
    click[field] = text(field);
  }
  addHistoryLocation(click,item);
  return click;
}

// The range key is the ISO click timestamp plus its unique suffix. For a
// shared range key across two slugs, the slug is the second ordering key.
async function* eventsFor(link, cursor, chunkSize, storage){
  let beforeId = cursor?.id;
  let inclusive = Boolean(cursor && link.slug < cursor.slug);
  for (;;) {
    const { items, more } = await storage.readClickHistoryChunk({
      slug: link.slug, beforeId, inclusive, limit: chunkSize, deferLocations:Boolean(storage.attachHistoryLocations)
    });
    for (const event of items) yield event;
    if (!more || !items.length) return;
    beforeId = items[items.length - 1].clickId;
    inclusive = false;
  }
}

async function readClickHistory(scopeName, links, { limit: rawLimit, cursor: rawCursor = '' } = {}, storage){
  const value = rawLimit == null || rawLimit === '' ? 50 : Number(rawLimit);
  const limit = Number.isFinite(value) ? Math.min(500, Math.max(1, Math.floor(value))) : 50;
  // Bind the continuation to this exact set of owned links. Renaming a resume
  // or changing which issued pages are selected does not invalidate it.
  const scope = createHash('sha256').update(JSON.stringify([scopeName, links.map(link => link.slug).sort()])).digest('base64url');
  const cursor = decodeCursor(rawCursor, scope, links);
  const size = Math.min(100, Math.max(5, Math.ceil((limit + 1) / Math.max(1, links.length))));
  const sources = await mapInGroups(links, async link => {
    const stream = eventsFor(link, cursor, size, storage);
    const [head, baseline] = await Promise.all([stream.next(), cursor ? null : storage.getClickBaseline(link.slug)]);
    return { link, stream, head, baseline };
  });
  const page = [], pageLinks = [];
  let more = false;
  for (;;) {
    let next;
    for (const source of sources) {
      if (source.head.done) continue;
      if (!next || source.head.value.clickId > next.head.value.clickId ||
          (source.head.value.clickId === next.head.value.clickId && source.link.slug > next.link.slug)) next = source;
    }
    if (!next) break;
    if (page.length === limit) { more = true; break; }
    page.push(next.head.value);
    pageLinks.push(next.link);
    next.head = await next.stream.next();
  }
  // Fetch optional fields only for rows that survived filtering and belong to this outgoing page.
  const items = page.length && storage.attachHistoryLocations ? await storage.attachHistoryLocations(page) : page;
  const clicks = items.map((item,index) => serializeClick(item,pageLinks[index]));
  // Freeze lifetime counters on the initial read. Newly arriving clicks do
  // not inflate the historical gap or require re-reading every baseline.
  const totals = cursor?.totals || startingTotals(sources);
  const seen = (cursor?.seen || 0) + clicks.length;
  const summary = buildHistorySummary(totals, clicks.length, seen, more);
  let nextCursor = null;
  if (more) {
    const last = clicks[clicks.length - 1];
    nextCursor = Buffer.from(JSON.stringify({
      scope, id: last.clickId, slug: last.slug, seen, totals
    })).toString('base64url');
  }
  return { limit, clicks, nextCursor, summary };
}

module.exports = { historyOptions, readClickHistory };
