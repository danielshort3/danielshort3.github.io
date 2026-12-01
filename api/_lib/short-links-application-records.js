'use strict';

const { createHash } = require('node:crypto');
const store = require('./short-links-store');
const { RESUME_KEY_PREFIX, normalizeSetId } = require('./short-links');
const { inputError } = require('./short-links-destinations');
const { resumeInfo } = require('./short-links-resume-activity');

const META = '__application_resume__/';
const REQUEST = '__application_request__/';
const SLOT = '__application_revision__/';
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const TRACKER_ID = /^(?:(?:APP|PROSPECT)#\d{10,16}#[a-f0-9-]{36}|APP#CAPTURE#[a-f0-9]{64})$/i;

function hash(value){
  return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}

function requestSignature(body){
  function canonical(value){
    if (Array.isArray(value)) return value.map(canonical);
    if (!value || typeof value !== 'object') return value;
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
  }
  return hash(canonical(body));
}

function validId(id){
  if (typeof id !== 'string' || !id || normalizeSetId(id) !== id) throw inputError('Invalid resume ID.');
  return id;
}

function party(owner, id, createdAt){
  return JSON.stringify([owner, id, createdAt || '']);
}

function belongs(event, owner, job){
  return event.owner === owner && event.applicationId === job.applicationId && (event.jobCreatedAt || '') === (job.createdAt || '');
}

function eventsForPage(group, link){
  // A printed code cannot have been issued to a job that detached before the
  // code existed. Reconstruct the active recipients on its actual issue date.
  const issued = link.createdAt;
  if (!issued || !group.events.length || issued <= group.events[0].at) return group.events;
  const active = new Map();
  let offset = 0;
  while (offset < group.events.length && group.events[offset].at < issued) {
    const event = group.events[offset++];
    const key = party(event.owner, event.applicationId, event.jobCreatedAt);
    if (event.action === 'attach') active.set(key, event);
    else active.delete(key);
  }
  return [...active.values()].map(event => ({ ...event, at:issued, origin:true })).concat(group.events.slice(offset));
}

function buildIndex(items, owner, jobs){
  const groups = new Map();
  const requests = new Map();
  const jobWrites = new Map();
  const bareRetirements = new Set();
  const ownedJobs = new Map(jobs.map(job => [job.applicationId, job]));
  for (const item of items) {
    if (item.entityType === 'retiredShortLink' && !item.batchId) {
      bareRetirements.add(item.slug);
      continue;
    }
    if (item.entityType === 'applicationRevision' && item.owner === owner && item.slug.startsWith(SLOT)) {
      const job = ownedJobs.get(item.applicationId);
      if (job && belongs(item, owner, job)) jobWrites.set(item.applicationId, Math.max(jobWrites.get(item.applicationId) || 0, item.revision));
      continue;
    }
    const record = item.entityType === 'resume' && item.slug === RESUME_KEY_PREFIX + item.resumeId;
    const meta = item.entityType === 'applicationResume' && item.slug === META + item.resumeId;
    const event = item.entityType === 'applicationResumeChange' && item.slug === REQUEST + item.requestId;
    const batch = store.isGeneratedBatchEntity(item);
    const retired = item.entityType === 'retiredShortLink' && item.retiredPage && item.batchId;
    if (!record && !meta && !event && !batch && !retired && !store.isLinkEntity(item)) continue;
    const id = record || meta || event ? item.resumeId : item.batchId;
    if (!id || normalizeSetId(id) !== id) continue;
    if (!groups.has(id)) groups.set(id, { id, record:null, batch:null, meta:null, links:[], events:[] });
    const group = groups.get(id);
    if (record) group.record = item;
    else if (meta) group.meta = item;
    else if (event) {
      group.events.push(item);
      requests.set(item.requestId, item);
    } else if (batch) group.batch = item;
    else group.links.push(retired ? { ...item, ...item.retiredPage, retired:true } : item);
  }
  // Older markers lack a batch ID. Use a surviving issuance record only if a
  // single group claims the exact spelling, never a lower-case alias or a name.
  const priorClaims = new Map();
  if (bareRetirements.size) {
    for (const group of groups.values()) {
      const batchPages = new Map((group.batch?.links || []).map(ref => [ref.slug,ref]));
      for (const slug of new Set([...(group.record?.issued || []), ...(group.record?.retiredIssued || []), ...batchPages.keys()])) {
        if (!bareRetirements.has(slug)) continue;
        if (priorClaims.has(slug)) priorClaims.set(slug,null);
        else priorClaims.set(slug,{ group, source:batchPages.get(slug) });
      }
    }
    for (const [slug, claim] of priorClaims) {
      if (!claim) continue;
      const { group, source } = claim;
      if (!source && new Set(group.events.map(event => party(event.owner, event.applicationId, event.jobCreatedAt))).size > 1) continue;
      group.links.push({ slug, batchId:group.id, label:source?.label || slug, destination:source?.destination || '',
        createdAt:source ? group.batch.createdAt : '', retired:true, missingCounters:true });
    }
  }
  for (const group of groups.values()) {
    const rows = [group.batch, ...group.links].filter(Boolean);
    const contexts = new Set(rows.filter(item => ['application', 'prospect'].includes(item.contextType) &&
      TRACKER_ID.test(item.contextEntryId)).map(item => item.contextEntryId));
    // Only tracker-assigned stable IDs qualify. A match outside this owner's
    // tracker can mark a code as shared but can never expose another job.
    if (contexts.size === 1) {
      const [id] = contexts;
      const at = group.batch?.createdAt || group.links.map(item => item.createdAt).filter(Boolean).sort()[0] || '';
      const prior = group.events.find(item => item.applicationId === id && (!item.jobCreatedAt || item.jobCreatedAt <= at));
      const job = ownedJobs.get(id);
      const matchesJob = job && (!job.createdAt || (at && job.createdAt <= at));
      group.events.push({ action:'attach', applicationId:id, owner:prior?.owner || (matchesJob ? owner : 'legacy'),
        jobCreatedAt:prior?.jobCreatedAt || (matchesJob ? job.createdAt : '') || '', at,
        origin:true, legacy:true, sequence:0 });
    }
    group.events.sort((a, b) => a.at.localeCompare(b.at) || (a.sequence || 0) - (b.sequence || 0));
    const references = group.record?.issued || group.batch?.links?.map(link => link.slug);
    if (references) {
      const bySlug = new Map(group.links.map(link => [link.slug, link]));
      const allIssued = new Set([...references, ...group.links.filter(link => link.retired).map(link => link.slug)]);
      group.links = [...allIssued].map(slug => bySlug.get(slug)).filter(Boolean);
    }
    const fallback = group.meta || {};
    group.info = resumeInfo(group);
    if (group.record?.removedAt) {
      group.info.title = fallback.title || group.info.title;
      group.info.defaultEdition = fallback.defaultEdition || group.info.defaultEdition;
    }
    group.pageEvents = new Map(group.links.map(link => [link.slug, eventsForPage(group, link)]));
  }
  function versions(job){
    return [...groups.values()].filter(group => group.events.some(item => belongs(item, owner, job)));
  }
  function revision(job){
    return hash([owner, job.applicationId, job.updatedAt, jobWrites.get(job.applicationId) || 0,
      versions(job).map(group => [group.id, group.meta?.revision || 0, group.record?.revision || 0]).sort((a, b) => a[0].localeCompare(b[0]))]);
  }
  return { groups, requests, jobWrites, versions, revision };
}

function describeAssociation(group, owner, job){
  const events = group.events.filter(event => belongs(event, owner, job));
  const recipients = new Set(group.events.map(event => party(event.owner, event.applicationId, event.jobCreatedAt)));
  return { attachedAt:events.find(event => event.action === 'attach')?.at || '',
    active:events.at(-1)?.action === 'attach', shared:recipients.size > 1,
    legacy:events.some(event => event.legacy), removed:Boolean(group.record?.removedAt) };
}

function attribution(events, recipient, at){
  if (!events.length || !at) return '';
  const first = events[0];
  if (at < first.at) return !first.origin && party(first.owner, first.applicationId, first.jobCreatedAt) === recipient ? 'before-attachment' : '';
  const ever = new Set();
  let active = false;
  for (const event of events) {
    if (event.at > at) break;
    const target = party(event.owner, event.applicationId, event.jobCreatedAt);
    if (event.action === 'attach') ever.add(target);
    if (target === recipient) active = event.action === 'attach';
  }
  if (!ever.has(recipient)) return '';
  if (ever.size > 1) return 'shared';
  return active ? 'application' : '';
}

function eventDate(event){
  const raw = event.clickedAt || String(event.clickId || '').slice(0, 24);
  const time = Date.parse(raw);
  return Number.isFinite(time) ? new Date(time).toISOString() : '';
}

module.exports = { META, REQUEST, SLOT, UUID, validId, party, belongs, hash, requestSignature, buildIndex, describeAssociation, attribution, eventDate };
