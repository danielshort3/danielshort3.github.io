'use strict';

const { buildAnalyticsReport } = require('./short-links-management');
const { editionOfSavedUrl } = require('./short-links-destinations');

// A busy resume can contain many previously issued links. Bound concurrent reads
// for historical data; newly recorded link and QR opens are already on each link.
async function mapInGroups(items, read){
  const out = [];
  for (let offset = 0; offset < items.length; offset += 10) {
    out.push(...await Promise.all(items.slice(offset, offset + 10).map(read)));
  }
  return out;
}

function lastEvent(items){
  let latest = '';
  for (const event of items) {
    if (event.entityType === 'clickBaseline' || event.clickId === '__historical_baseline__') continue;
    const time = Date.parse(event.clickedAt);
    if (Number.isFinite(time) && time <= Date.now()) {
      const date = new Date(time).toISOString();
      if (date > latest) latest = date;
    }
  }
  return latest;
}

async function pageActivity(link, storage, detail){
  const opens = Math.max(0, Number(link.clicks) || 0);
  const result = {
    opens, lastOpenedAt: link.lastOpenedAt || '',
    linkOpens: Number(link.linkOpens) || 0, qrOpens: Number(link.qrOpens) || 0,
    unclassifiedOpens: Number(link.unclassifiedOpens) || 0
  };
  if (!opens) return result;
  if (!detail) {
    if (!result.lastOpenedAt) {
      try {
        result.lastOpenedAt = lastEvent(await storage.listClickHistory({ slug: link.slug, limit: 1 }));
      } catch (error) {
        if (error.code !== 'DDB_CLICKS_ENV_MISSING') throw error;
      }
    }
    return result;
  }
  const counted = result.linkOpens + result.qrOpens + result.unclassifiedOpens;
  if (counted === opens && result.lastOpenedAt) return result;
  const history = await storage.listAnalyticsEvents({ slug: link.slug });
  // Recent events have already updated the channel counters in the same transaction.
  // Query older events only to classify the remaining lifetime total. This also
  // preserves known channel counts if older events are missing or have expired.
  const historical = history.items.filter(event => !event.channelCounted);
  const { totals, completeness } = buildAnalyticsReport({
    ...history, links: [{ ...link, clicks: Math.max(0, opens - counted) }], items: historical, days: 'all'
  });
  const latest = lastEvent(history.items);
  return {
    opens: counted + totals.clicks, linkOpens: result.linkOpens + totals.linkClicks,
    qrOpens: result.qrOpens + totals.qrScans, unclassifiedOpens: result.unclassifiedOpens + totals.unknownClicks,
    lastOpenedAt: result.lastOpenedAt > latest ? result.lastOpenedAt : latest,
    partialHistory: !completeness.complete
  };
}

function resumeInfo({ id, record, batch, links }){
  const first = links[0] || {};
  return {
    id, title: record?.title || batch?.batchTitle || first.batchTitle || batch?.templateTitle || first.templateTitle || 'Resume',
    defaultEdition: record?.defaultEdition || batch?.edition || first.target?.edition || editionOfSavedUrl(first.destination),
    revision: record?.removalPending ? record.revision - 1 : record?.revision || 0,
    ...(record?.removalPending ? { removalPending:true } : {}),
    createdAt: record?.createdAt || batch?.createdAt || first.createdAt || '',
    updatedAt: record?.updatedAt || batch?.updatedAt || first.createdAt || ''
  };
}

async function describeResume(group, storage, detail){
  const { record, batch, links } = group;
  const selected = new Set(record?.selected ?? links.map(link => link.slug));
  const issued = record?.issued || batch?.links?.map(ref => ref.slug);
  const summary = {
    linkCount: links.length, selectedCount: 0, openedLinks: 0, totalOpens: 0, lastOpenedAt: '',
    unavailableCount: issued ? Math.max(0, new Set(issued).size - links.length) : 0
  };
  if (detail) Object.assign(summary, { linkOpens: 0, qrOpens: 0, unclassifiedOpens: 0, partialHistory: false });
  const pages = await mapInGroups(links, async link => {
    const metrics = await pageActivity(link, storage, detail);
    return {
      slug: link.slug, label: link.label || link.destination, destination: link.destination, target: link.target || null,
      selected: selected.has(link.slug), expiresAt: link.expiresAt || 0,
      status: link.disabled ? 'disabled' : link.expiresAt && link.expiresAt * 1000 <= Date.now() ? 'expired' : 'active',
      ...metrics
    };
  });
  for (const page of pages) {
    if (page.selected) summary.selectedCount++;
    if (page.opens) summary.openedLinks++;
    summary.totalOpens += page.opens;
    if (page.lastOpenedAt > summary.lastOpenedAt) summary.lastOpenedAt = page.lastOpenedAt;
    if (detail) {
      summary.linkOpens += page.linkOpens;
      summary.qrOpens += page.qrOpens;
      summary.unclassifiedOpens += page.unclassifiedOpens;
      if (page.partialHistory || page.unclassifiedOpens) summary.partialHistory = true;
    }
  }
  return { ...resumeInfo(group), summary, ...(detail ? { pages } : {}) };
}

module.exports = { describeResume, mapInGroups, resumeInfo };
