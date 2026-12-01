'use strict';

const { createHash } = require('node:crypto');
const store = require('./short-links-store');
const { RESUME_KEY_PREFIX, DEFAULT_RANDOM_LENGTH, normalizeSetId, normalizeDestination, normalizeSlug } = require('./short-links');
const { MAX_SET_ENTRIES } = require('./short-links-sets');
const { newCode } = require('./short-links-generate');
const { catalogForRequest, editionName, normalizeTarget, inputError } = require('./short-links-destinations');
const { describeResume, mapInGroups, resumeInfo } = require('./short-links-resume-activity');
const { readClickHistory } = require('./short-links-history');

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
// Leave room in the 4 MB transaction for a resume, eight large QR designs
// and their small case-insensitive reservations.
const REMOVAL_CHUNK_SIZE = 8;

function resumeId(value){
  const id = typeof value === 'string' && normalizeSetId(value);
  if (!id) throw inputError('Invalid resume ID.');
  return id;
}

function nativeId(id){
  return id.startsWith('r-') && UUID.test(id.slice(2));
}

function parseChanges(body, creating){
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw inputError('Invalid resume settings.');
  if (typeof body.requestId !== 'string' || !UUID.test(body.requestId)) throw inputError('A valid request ID is required.');
  const change = { requestId: body.requestId.toLowerCase() };
  if (!creating) {
    if (!Number.isSafeInteger(body.revision) || body.revision < 0) throw inputError('A valid resume revision is required.');
    change.revision = body.revision;
    if (body.sourceResumeId !== undefined) throw inputError('Use a previous resume when creating a new one.');
  } else if (body.sourceResumeId) {
    change.sourceResumeId = resumeId(body.sourceResumeId);
  }
  if (creating || body.title !== undefined) {
    const title = typeof body.title === 'string' ? body.title.replace(/\s+/g, ' ').trim() : '';
    if (!title || title.length > 160) throw inputError('Enter a resume name of 1 to 160 characters.');
    change.title = title;
  }
  if (creating || body.defaultEdition !== undefined) change.defaultEdition = editionName(body.defaultEdition ?? 'personal');
  if (creating || body.pages !== undefined) {
    const pages = body.pages === undefined ? [] : body.pages;
    if (!Array.isArray(pages) || pages.length > MAX_SET_ENTRIES) throw inputError('Choose up to ' + MAX_SET_ENTRIES + ' pages.');
    change.pages = pages.map(page => {
      if (!page || typeof page !== 'object' || Array.isArray(page)) throw inputError('Choose a website page.');
      if (page.slug !== undefined) {
        if (page.target !== undefined || typeof page.slug !== 'string' || normalizeSlug(page.slug) !== page.slug || !page.slug) {
          throw inputError('Invalid issued link selection.');
        }
        return { slug: page.slug };
      }
      return { target: normalizeTarget(page.target) };
    });
  }
  if (!creating && change.title === undefined && change.defaultEdition === undefined && change.pages === undefined) {
    throw inputError('Choose a resume change.');
  }
  return change;
}

function groupLinks(record, batch, owned){
  const refs = record?.issued || batch?.links?.map(link => link.slug);
  if (!refs) return owned;
  const bySlug = new Map(owned.map(link => [link.slug, link]));
  return [...new Set(refs)].map(slug => bySlug.get(slug)).filter(Boolean);
}

async function readGroup(id, storage, record){
  if (record === undefined) record = await storage.getResumeRecord(id);
  if (record?.removedAt) throw inputError('Resume not found.', 404);
  const batch = !record && !nativeId(id) ? await storage.getGeneratedBatch(id) : null;
  const refs = record?.issued || batch?.links?.map(link => link.slug);
  let links;
  if (refs) {
    links = (await mapInGroups([...new Set(refs)], slug => storage.getLink(slug)))
      .filter(link => store.isLinkEntity(link) && link.batchId === id);
  } else if (!nativeId(id)) {
    // Older template generation could write links before its batch receipt.
    links = (await storage.listLinks({ consistentRead:true })).filter(link => link.batchId === id);
  } else {
    links = [];
  }
  if (!record && !batch && !links.length) throw inputError('Resume not found.', 404);
  return { id, record, batch, links };
}

function targetKey(target){
  return target && JSON.stringify([target.edition, target.id, target.search || '', target.hash || '']);
}

async function resolveNew(target, catalog){
  const { destination, target: valid } = await catalog.resolve(target);
  const page = (await catalog.pagesFor(valid.edition)).find(item => item.id === valid.id);
  return { target: valid, destination, label: page.label };
}

async function selectPages(pages, group, source, catalog){
  const existingSlugs = new Map(group.links.map(link => [link.slug, link]));
  const sourceSlugs = new Map((source?.links || []).map(link => [link.slug, link]));
  const selections = new Map();
  for (const page of pages) {
    let candidate;
    let issued;
    if (page.slug) {
      const owner = source ? sourceSlugs : existingSlugs;
      const original = owner.get(page.slug);
      if (!original) throw inputError('An issued link is no longer available. Refresh the resume.', 409);
      if (!source) {
        issued = original;
      } else if (original.target) {
        candidate = await resolveNew(original.target, catalog);
        candidate.label = original.label || candidate.label;
      } else {
        const destination = normalizeDestination(original.destination, { absolutizeInternalPath: true, allowSavedUrl: true });
        if (!destination) throw inputError('The saved destination is invalid.');
        candidate = { destination, label: original.label || destination };
      }
    } else {
      // Retain issued pages during catalog outages, including saved query/section variants.
      issued = group.links.find(link => link.target && targetKey(link.target) === targetKey(page.target));
      if (!issued) {
        candidate = await resolveNew(page.target, catalog);
        issued = group.links.find(link => !link.target && link.destination === candidate.destination);
      }
    }
    const key = issued ? issued.slug : candidate.target ? targetKey(candidate.target) : 'saved:' + page.slug;
    if (!selections.has(key)) selections.set(key, issued ? { issued } : { candidate });
  }
  return [...selections.values()];
}

function checkReplay(record, change, signature, creating){
  const previous = creating ? record?.createRequest : record?.lastRequest;
  if (!previous || previous.id !== change.requestId) return false;
  if (previous.signature !== signature) throw inputError('This request was already used with different settings.', 409);
  return true;
}

function transactionConflict(error){
  return error.name === 'TransactionConflictException' ||
    error.CancellationReasons?.some(reason => reason.Code === 'TransactionConflict');
}

function removalInProgress(){
  return inputError('Link removal is in progress. Retry the confirmed removal to finish.', 409);
}

async function advanceRemoval(record, marker, storage){
  const chunk = record.issued.slice(0, REMOVAL_CHUNK_SIZE);
  const observed = await mapInGroups(chunk, slug => storage.getLink(slug));
  const links = observed.filter(link => store.isLinkEntity(link) && link.batchId === record.resumeId);
  const remaining = record.issued.slice(chunk.length);
  const deletedLinkCount = record.deletedLinkCount + links.length;
  const next = remaining.length
    ? { ...record, issued:remaining, deletedLinkCount }
    : { ...marker, deletedLinkCount };
  await storage.commitResumeRemovalChunk(record, next, links, observed);
  return next;
}

function resumeService(storage = store, catalog = catalogForRequest()){
  async function list(){
    const items = await storage.listAllItems({ consistentRead: true });
    const groups = new Map();
    for (const item of items) {
      const record = item.entityType === 'resume' && item.slug === RESUME_KEY_PREFIX + item.resumeId;
      const batch = store.isGeneratedBatchEntity(item);
      if (!record && !batch && !store.isLinkEntity(item)) continue;
      const id = record ? item.resumeId : item.batchId;
      if (!id || normalizeSetId(id) !== id) continue;
      if (!groups.has(id)) groups.set(id, { id, record: null, batch: null, links: [] });
      const group = groups.get(id);
      if (record) group.record = item;
      else if (batch) group.batch = item;
      else group.links.push(item);
    }
    const resumes = [];
    for (const group of groups.values()) {
      if (group.record?.removedAt) continue;
      group.links = groupLinks(group.record, group.batch, group.links);
      // Named records remain editable after individual links are deleted. An old
      // batch receipt without any surviving links has no dashboard activity.
      if (group.record || group.links.length) {
        resumes.push(await describeResume(group, storage, false));
      }
    }
    return resumes.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt) || a.title.localeCompare(b.title));
  }

  async function detail(id){
    return describeResume(await readGroup(resumeId(id), storage), storage, true);
  }

  async function history(rawId, options){
    const id = resumeId(rawId);
    const group = await readGroup(id, storage);
    return readClickHistory('resume:' + id, group.links, options, storage);
  }

  async function remove(rawId, revision, options = {}){
    const id = resumeId(rawId);
    if (!Number.isSafeInteger(revision) || revision < 0) throw inputError('A valid resume revision is required.');
    const { deleteLinks = false, expectedLinkCount } = options || {};
    if (typeof deleteLinks !== 'boolean' || (deleteLinks && (!Number.isSafeInteger(expectedLinkCount) || expectedLinkCount < 0))) {
      throw inputError('Confirm how many issued links to delete.');
    }
    const conflict = () => inputError('This resume changed. Refresh it and try again.', 409);
    // A completed marker blocks later creation retries and legacy reconstruction.
    // Only the cascade marker contains a deleted count (including zero), so
    // an interrupted or replayed keep-links request can never change the mode.
    const marker = {
      slug: RESUME_KEY_PREFIX + id, entityType: 'resume', resumeId: id,
      revision: revision + 1, removedAt: new Date().toISOString()
    };
    let record = await storage.getResumeRecord(id);
    let conflicts = 0;
    for (;;) {
      if (record?.removedAt) {
        if (record.revision !== marker.revision || deleteLinks !== Object.hasOwn(record, 'deletedLinkCount')) throw conflict();
        return deleteLinks ? { deletedLinkCount:record.deletedLinkCount } : {};
      }
      if (record?.removalPending && !deleteLinks) throw removalInProgress();
      const expectedRevision = record?.removalPending ? marker.revision : revision;
      if ((record?.revision ?? 0) !== expectedRevision || conflicts === 4) throw conflict();
      try {
        if (record?.removalPending) {
          const finished = record.retiredIssued ? { ...marker, retiredIssued:record.retiredIssued } : marker;
          record = await advanceRemoval(record, finished, storage);
        } else {
          const group = deleteLinks || !record ? await readGroup(id, storage, record) : null;
          // Retain previous issuance evidence for old individual retirements.
          // A current cascade records its live codes on their own tombstones.
          const live = new Set(group?.links.map(link => link.slug));
          const prior = (record?.issued || []).filter(slug => !live.has(slug));
          const evidence = prior.length ? { retiredIssued:prior } : {};
          let next = { ...marker, ...evidence };
          if (deleteLinks) {
            if (group.links.length !== expectedLinkCount) throw inputError('The number of owned links changed. Refresh before deleting.', 409);
            const { title, defaultEdition, createdAt, updatedAt } = resumeInfo(group);
            next = group.links.length ? {
              slug:marker.slug, entityType:'resume', resumeId:id, revision:marker.revision, removalPending:true,
              ...evidence, title, defaultEdition, createdAt, updatedAt, issued:group.links.map(link => link.slug),
              ...(record?.selected ? { selected:record.selected } : {}), deletedLinkCount:0
            } : { ...next, deletedLinkCount:0 };
          }
          await storage.commitLinkGroup(next, [], record?.revision ?? null);
          record = next;
        }
        conflicts = 0;
      } catch (error) {
        const transient = transactionConflict(error);
        if (!transient && !store.isSlugConflictError(error)) throw error;
        conflicts++;
        if (transient) await new Promise(resolve => setTimeout(resolve, conflicts * 25));
        const latest = await storage.getResumeRecord(id);
        // A concurrent request advanced the same removal. Continue from its
        // new checkpoint without charging that progress against the retry cap.
        if (latest?.removalPending && latest.issued.length < (record?.issued?.length ?? Infinity)) conflicts = 0;
        record = latest;
      }
    }
  }

  async function save(rawId, body){
    const creating = !rawId;
    const change = parseChanges(body, creating);
    const id = creating ? 'r-' + change.requestId : resumeId(rawId);
    const signature = createHash('sha256').update(JSON.stringify(change)).digest('hex');
    const record = await storage.getResumeRecord(id);
    if (record?.removedAt) throw inputError('Resume not found.', 404);
    if (record?.removalPending) throw removalInProgress();
    if (checkReplay(record, change, signature, creating)) return detail(id);
    if (creating && record) throw inputError('This resume already exists.', 409);
    if (!creating && change.revision !== (record?.revision || 0)) throw inputError('This resume changed. Refresh it and try again.', 409);
    const group = creating ? { id, record: null, batch: null, links: [] } : await readGroup(id, storage, record);
    const source = change.sourceResumeId ? await readGroup(change.sourceResumeId, storage) : null;
    if (source?.record?.removalPending) throw removalInProgress();
    const selected = change.pages ? await selectPages(change.pages, group, source, catalog) : null;
    const previousInfo = resumeInfo(group);
    const title = change.title ?? previousInfo.title;
    const defaultEdition = change.defaultEdition ?? previousInfo.defaultEdition;
    const used = selected?.some(entry => entry.candidate)
      ? new Set((await storage.listLinks()).map(link => link.slug.toLowerCase())) : new Set();
    const now = new Date().toISOString();
    const receipt = { id: change.requestId, signature };
    for (let attempt = 0; attempt < 8; attempt++) {
      const newLinks = [];
      const selectedSlugs = selected?.map(entry => {
        if (entry.issued) return entry.issued.slug;
        const slug = newCode(DEFAULT_RANDOM_LENGTH, used);
        newLinks.push({
          ...entry.candidate, slug, slugLower: slug.toLowerCase(), entityType: 'link', batchId: id, batchTitle: title,
          permanent: false, disabled: false, clicks: 0, createdAt: now, updatedAt: now
        });
        return slug;
      }) ?? record?.selected ?? group.links.map(link => link.slug);
      const links = [...group.links, ...newLinks];
      const oldSlugs = record?.issued || group.batch?.links?.map(link => link.slug) || group.links.map(link => link.slug);
      const next = {
        slug: RESUME_KEY_PREFIX + id, entityType: 'resume', resumeId: id,
        title, defaultEdition, revision: (record?.revision || 0) + 1, lastRequest: receipt,
        ...(creating || record?.createRequest ? { createRequest: creating ? receipt : record.createRequest } : {}),
        createdAt: previousInfo.createdAt || now, updatedAt: now,
        issued: [...new Set([...oldSlugs, ...newLinks.map(link => link.slug)])], selected: selectedSlugs
      };
      try {
        await storage.commitLinkGroup(next, newLinks, record?.revision ?? null, source?.id);
      } catch (error) {
        const transient = transactionConflict(error);
        if (!transient && !store.isSlugConflictError(error)) throw error;
        const latest = await storage.getResumeRecord(id);
        if (latest?.removedAt) throw inputError('Resume not found.', 404);
        if (latest?.removalPending) throw removalInProgress();
        if (checkReplay(latest, change, signature, creating)) return detail(id);
        if (latest?.revision !== record?.revision) throw inputError('This resume changed. Refresh it and try again.', 409);
        if (source) {
          const currentSource = await storage.getResumeRecord(source.id);
          if (currentSource?.removedAt) throw inputError('Source resume not found.', 404);
          if (currentSource?.removalPending) throw removalInProgress();
        }
        if (transient) await new Promise(resolve => setTimeout(resolve, (attempt + 1) * 25));
        continue;
      }
      return describeResume({ id, record: next, links }, storage, true);
    }
    throw inputError('Could not reserve the resume links. Retry this request.', 409);
  }

  return { list, detail, history, save, remove };
}

module.exports = { resumeService };
