'use strict';

const { attribution, eventDate, party } = require('./short-links-application-records');

function summary(){
  return { totalOpens:0, linkOpens:0, qrOpens:0, unclassifiedOpens:0, sharedOpens:0,
    beforeAttachmentOpens:0, unavailableOpens:0, lastOpenedAt:'', lastActivityAt:'' };
}

function addSummary(target, source){
  if (source.activityAvailable === false) target.activityAvailable = false;
  for (const key of Object.keys(summary())) {
    if (key === 'lastOpenedAt' || key === 'lastActivityAt') {
      if (source[key] > target[key]) target[key] = source[key];
    } else target[key] += source[key];
  }
  return target;
}

function countEvent(value, type, event, at){
  if ((type === 'application' || type === 'shared') && at > value.lastActivityAt) value.lastActivityAt = at;
  if (type === 'shared') value.sharedOpens++;
  if (type === 'before-attachment') value.beforeAttachmentOpens++;
  if (type !== 'application') return;
  value.totalOpens++;
  if (event.channel === 'qr') value.qrOpens++;
  else if (event.channel === 'link') value.linkOpens++;
  else value.unclassifiedOpens++;
  if (at > value.lastOpenedAt) value.lastOpenedAt = at;
}

function pageMetrics(storage, { bounded = false } = {}){
  // Cache computed counters for the duration of this request, including when
  // several visible applications share the same printed codes.
  const cache = new Map();
  // Up to eight short projected reads (25 events apiece) for the entire job
  // list. A busy shared code can be inspected on the individual application.
  let remainingLookups = 8;
  const shortLimit = 25;
  async function calculate(group, link, channel){
    const events = group.pageEvents.get(link.slug);
    const values = new Map(events.map(event => [party(event.owner, event.applicationId, event.jobCreatedAt), summary()]));
    let count = link.missingCounters ? null : Math.max(0, Number(link.clicks) || 0);
    if (count === 0) return values;
    const first = events[0];
    const exclusive = events.length === 1 && first.action === 'attach' &&
      (first.origin || (link.createdAt && link.createdAt >= first.at));
    const knownLink = Number(link.linkOpens) || 0, knownQr = Number(link.qrOpens) || 0;
    const counted = knownLink + knownQr + (Number(link.unclassifiedOpens) || 0);
    const sole = values.values().next().value;
    const unavailable = () => {
      if (exclusive && count !== null && !channel) {
        Object.assign(sole, { totalOpens:count, linkOpens:knownLink, qrOpens:knownQr,
          unclassifiedOpens:Math.max(0,count - knownLink - knownQr), lastOpenedAt:link.lastOpenedAt || '', lastActivityAt:link.lastOpenedAt || '' });
      } else {
        for (const value of values.values()) value.activityAvailable = false;
      }
      return values;
    };
    if (exclusive && counted === count && link.lastOpenedAt && !channel) {
      Object.assign(sole, { totalOpens:count, linkOpens:knownLink, qrOpens:knownQr,
        unclassifiedOpens:count - knownLink - knownQr, lastOpenedAt:link.lastOpenedAt, lastActivityAt:link.lastOpenedAt });
      return values;
    }
    if (bounded) {
      if ((count !== null && count > shortLimit) || remainingLookups === 0) return unavailable();
      remainingLookups--;
    }
    let seen = 0;
    let beforeId;
    try {
      if (count === null && storage.getClickBaseline) {
        const baseline = await storage.getClickBaseline(link.slug);
        if (Number.isSafeInteger(baseline?.aggregateClicks)) count = baseline.aggregateClicks;
        if (bounded && count > shortLimit) return unavailable();
      }
      for (;;) {
        // List rows need only the timestamp and channel for older or shared codes.
        const chunk = await storage.readClickHistoryChunk({ slug:link.slug, beforeId, inclusive:false, limit:bounded ? shortLimit : 100, metricsOnly:true });
        for (const event of chunk.items) {
          seen++;
          if (channel && event.channel !== channel) continue;
          const at = eventDate(event);
          for (const [key, value] of values) countEvent(value, attribution(events, key, at), event, at);
        }
        if (!chunk.more || !chunk.items.length) break;
        if (bounded) return unavailable();
        beforeId = chunk.items.at(-1).clickId;
      }
    } catch (error) {
      if (error.code !== 'DDB_CLICKS_ENV_MISSING') throw error;
      if (count === null) return unavailable();
    }
    if (count === null) count = seen;
    if (exclusive && !channel) {
      // The code was issued for this job. Aggregate-only history belongs to
      // it even when an old timestamp or channel was never collected.
      sole.totalOpens = Math.max(count, sole.totalOpens);
      sole.linkOpens = Math.max(sole.linkOpens, knownLink);
      sole.qrOpens = Math.max(sole.qrOpens, knownQr);
      sole.unclassifiedOpens = Math.max(0, sole.totalOpens - sole.linkOpens - sole.qrOpens);
      if (link.lastOpenedAt > sole.lastOpenedAt) sole.lastOpenedAt = link.lastOpenedAt;
      sole.lastActivityAt = sole.lastOpenedAt;
    }
    if (!channel) {
      for (const value of values.values()) value.unavailableOpens = Math.max(0, count - seen);
    }
    return values;
  }
  return async (group, link, recipient, channel = '') => {
    const key = link.slug + '/' + channel;
    if (!cache.has(key)) cache.set(key, calculate(group, link, channel));
    return (await cache.get(key)).get(recipient);
  };
}

// Adapt the existing chronological, multi-slug cursor to the allowed events.
// Continue reading past concealed or filtered events to avoid empty middle pages.
async function visibleChunk(storage, options, group, recipient, channel){
  let beforeId = options.beforeId, inclusive = options.inclusive;
  const items = [];
  for (;;) {
    const chunk = await storage.readClickHistoryChunk({ slug:options.slug, beforeId, inclusive,
      limit:Math.max(10, options.limit), deferLocations:options.deferLocations });
    for (let i = 0; i < chunk.items.length; i++) {
      const item = chunk.items[i];
      if ((!channel || item.channel === channel) && attribution(group.pageEvents.get(options.slug), recipient, eventDate(item))) {
        items.push(item);
        if (items.length === options.limit) return { items, more:i + 1 < chunk.items.length || chunk.more };
      }
    }
    if (!chunk.more || !chunk.items.length) return { items, more:false };
    beforeId = chunk.items.at(-1).clickId;
    inclusive = false;
  }
}

module.exports = { summary, addSummary, pageMetrics, visibleChunk };
