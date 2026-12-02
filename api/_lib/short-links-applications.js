'use strict';

const store = require('./short-links-store');
const { catalogForRequest, inputError } = require('./short-links-destinations');
const { resumeService } = require('./short-links-resumes');
const { mapInGroups } = require('./short-links-resume-activity');
const { readClickHistory } = require('./short-links-history');
const { META, REQUEST, SLOT, UUID, hash, validId, party, belongs, requestSignature, buildIndex, describeAssociation, attribution, eventDate } = require('./short-links-application-records');
const { summary, addSummary, pageMetrics, visibleChunk } = require('./short-links-application-activity');

function applicationService(storage = store, catalog = catalogForRequest(), clock = () => new Date().toISOString()){
  const snapshot = async (owner, jobs) => buildIndex(await storage.listAllItems({ consistentRead:true }), owner, jobs);

  async function describe(index, owner, job, metrics, detail){
    const recipient = party(owner, job.applicationId, job.createdAt);
    const totals = { ...summary(), resumeCount:0, activeResumeCount:0 };
    const versions = await mapInGroups(index.versions(job), async group => {
      const association = describeAssociation(group, owner, job);
      const selected = new Set(group.record?.selected || group.links.map(link => link.slug));
      const sums = summary();
      const issued = group.links.filter(link => group.pageEvents.get(link.slug).some(event => belongs(event, owner, job)));
      const pages = await mapInGroups(issued, async link => {
        const counts = await metrics(group, link, recipient);
        addSummary(sums, counts);
        if (!detail) return;
        return { slug:link.slug, label:link.label || link.destination || link.slug, destination:link.destination,
          target:link.target || null, selected:!link.retired && selected.has(link.slug), expiresAt:link.expiresAt || 0,
          status:link.retired ? 'retired' : link.disabled ? 'disabled' : link.expiresAt && link.expiresAt * 1000 <= Date.now() ? 'expired' : 'active',
          ...counts, opens:counts.totalOpens };
      });
      totals.resumeCount++;
      if (association.active && !association.removed) totals.activeResumeCount++;
      addSummary(totals, sums);
      return { ...group.info, ...association, summary:sums, ...(detail ? { pages } : {}) };
    });
    return { ...job, revision:index.revision(job), summary:totals, ...(detail ? { resumes:versions.sort((a, b) =>
      Number(b.active && !b.removed) - Number(a.active && !a.removed) || b.attachedAt.localeCompare(a.attachedAt) || a.id.localeCompare(b.id)) } : {}) };
  }

  async function list(owner, jobs, resumeId){
    if (resumeId) validId(resumeId);
    const index = await snapshot(owner, jobs);
    const metrics = pageMetrics(storage, { bounded:true });
    if (resumeId) {
      const group = index.groups.get(resumeId);
      return jobs.filter(job => group?.events.some(event => belongs(event, owner, job)))
        .map(job => ({ ...job, ...describeAssociation(group, owner, job) }));
    }
    return mapInGroups(jobs, async job => {
      const result = await describe(index, owner, job, metrics, false);
      if (result.summary.activityAvailable === false) {
        for (const [key, empty] of Object.entries(summary())) result.summary[key] = empty === '' ? '' : null;
      }
      return result;
    });
  }

  async function detail(owner, job){
    return describe(await snapshot(owner, [job]), owner, job, pageMetrics(storage), true);
  }

  async function history(owner, job, options = {}){
    const { resumeId, slug, page, channel } = options;
    if (resumeId) validId(resumeId);
    if (channel && !['link','qr'].includes(channel)) throw inputError('Unknown visit type.');
    const index = await snapshot(owner, [job]);
    const recipient = party(owner, job.applicationId, job.createdAt);
    let groups = index.versions(job);
    if (resumeId) {
      groups = groups.filter(group => group.id === resumeId);
      if (!groups.length) throw inputError('Resume not found for this job.', 404);
    }
    const bySlug = new Map();
    const metrics = pageMetrics(storage);
    const totals = summary();
    const eligible = groups.flatMap(group => group.links.filter(link =>
      group.pageEvents.get(link.slug).some(event => belongs(event, owner, job))).map(link => ({ group, link })));
    // The page filter groups fresh codes that lead to the same edition and URL.
    // Resolve its representative code only among this application's visible links.
    const destination = link => link.destination || link.slug;
    const selected = page && eligible.find(item => item.link.slug === page);
    if (page && !selected) throw inputError('Page not found for this job.', 404);
    const input = eligible.filter(({ link }) => (!slug || slug === link.slug) &&
      (!selected || destination(link) === destination(selected.link)));
    if (slug && !input.length) throw inputError('Page not found for this job.', 404);
    const destinations = new Map();
    const links = await mapInGroups(input, async ({ group, link }) => {
      bySlug.set(link.slug, group);
      const value = await metrics(group, link, recipient, channel);
      addSummary(totals, value);
      if (!options.cursor) {
        const key = destination(link);
        let row = destinations.get(key);
        if (!row) {
          row = { slug:link.slug, label:link.label || key, edition:link.target?.edition || '', ...summary() };
          destinations.set(key, row);
        } else if (link.slug < row.slug) {
          row.slug = link.slug;
          row.label = link.label || key;
          row.edition = link.target?.edition || '';
        }
        addSummary(row, value);
      }
      const events = group.pageEvents.get(link.slug);
      const onlyOrigin = events.length === 1 && (events[0].origin || link.createdAt >= events[0].at);
      return { ...link, clicks:value.totalOpens + value.sharedOpens + value.beforeAttachmentOpens + (onlyOrigin ? 0 : value.unavailableOpens) };
    });
    const scope = hash([owner, job.applicationId, index.revision(job), resumeId || '', slug || '', channel || '',
      ...(selected ? [destination(selected.link)] : [])]);
    const result = await readClickHistory('application:' + scope, links, options, {
      getClickBaseline:async () => null,
      attachHistoryLocations:storage.attachHistoryLocations,
      readClickHistoryChunk:options => visibleChunk(storage, options, bySlug.get(options.slug), recipient, channel)
    });
    for (const click of result.clicks) {
      const group = bySlug.get(click.slug);
      Object.assign(click,{ resumeId:group.id, resumeTitle:group.info.title,
        attribution:attribution(group.pageEvents.get(click.slug), recipient, eventDate(click)) });
    }
    const pages = [...destinations.values()].sort((a,b) => b.totalOpens - a.totalOpens || b.sharedOpens - a.sharedOpens ||
      a.label.localeCompare(b.label) || a.slug.localeCompare(b.slug));
    return { ...result, summary:{ ...result.summary, ...totals }, ...(!options.cursor && { pages }) };
  }

  async function change(owner, job, body){
    if (!body || !['create','attach','detach'].includes(body.action) || typeof body.requestId !== 'string' || !UUID.test(body.requestId)) {
      throw inputError('Choose a resume action with a valid request ID.');
    }
    const { action, revision } = body;
    if (typeof revision !== 'string' || !/^[a-f0-9]{64}$/.test(revision)) throw inputError('Refresh the job before changing its resume links.', 409);
    const requestId = body.requestId.toLowerCase();
    const id = action === 'create' ? 'r-' + requestId : validId(body.resumeId);
    const { revision:precondition, ...settings } = body;
    const signature = requestSignature({ ...settings, requestId });
    const conflict = () => inputError('The resume links changed. Refresh the job and try again.', 409);
    const replay = index => {
      const prior = index.requests.get(requestId);
      if (!prior) return false;
      if (!belongs(prior, owner, job) || prior.resumeId !== id || prior.signature !== signature) {
        throw inputError('This request ID was already used for different resume links.', 409);
      }
      return true;
    };
    const response = async (index, resume) => ({
      application:await describe(index, owner, job, pageMetrics(storage), true),
      ...(action === 'create' ? { resume:resume || await resumeService(storage, catalog).detail(id) } : {})
    });
    const initial = await snapshot(owner, [job]);
    if (replay(initial)) return response(initial);
    if (revision !== initial.revision(job)) throw conflict();
    const group = initial.groups.get(id);
    if (action === 'create' && group) throw conflict();
    if (action !== 'create') {
      if (!group || (!group.record && !group.links.length && !group.meta)) throw inputError('Resume not found.', 404);
      const status = describeAssociation(group, owner, job);
      if (action === 'attach' && (status.removed || group.record?.removalPending)) throw inputError('Resume no longer available.', 404);
      if ((action === 'attach') === status.active) throw conflict();
    }
    const next = (group?.meta?.revision || 0) + 1;
    const slot = (initial.jobWrites.get(job.applicationId) || 0) + 1;
    const readTime = clock();
    const last = group?.events.at(-1)?.at;
    const at = last && readTime <= last ? new Date(Date.parse(last) + 1).toISOString() : readTime;
    const changeRow = { slug:REQUEST + requestId, entityType:'applicationResumeChange', resumeId:id,
      owner, applicationId:job.applicationId, jobCreatedAt:job.createdAt || '', requestId, signature, sequence:next,
      action:action === 'detach' ? 'detach' : 'attach', at, origin:action === 'create' };
    const jobRow = { slug:SLOT + hash([owner, job.applicationId, job.createdAt || '']) + '/' + slot, entityType:'applicationRevision', owner,
      applicationId:job.applicationId, jobCreatedAt:job.createdAt || '', revision:slot };
    const meta = info => ({ slug:META + id, entityType:'applicationResume', resumeId:id, revision:next,
      title:info.title, defaultEdition:info.defaultEdition });
    let resume;
    try {
      if (action === 'create') {
        const combined = Object.create(storage);
        combined.commitLinkGroup = (record, links, expected, source) => storage.commitLinkGroup(record, links, expected, source,
          [meta(record), { ...changeRow, at:record.createdAt }, jobRow]);
        resume = await resumeService(combined, catalog).save('', body);
      } else {
        await storage.commitLinkGroup(meta(group.info), [], group.meta?.revision ?? null, action === 'attach' ? id : undefined, [changeRow, jobRow]);
      }
    } catch (error) {
      // A retry may race the original commit or lose its successful response.
      if (!store.isSlugConflictError(error) && error.name !== 'TransactionConflictException' && error.statusCode !== 409) throw error;
      const latest = await snapshot(owner, [job]);
      if (replay(latest)) return response(latest);
      if (latest.revision(job) !== revision || store.isSlugConflictError(error) || error.name === 'TransactionConflictException') throw conflict();
      throw error;
    }
    const latest = await snapshot(owner, [job]);
    if (!replay(latest)) throw conflict();
    return response(latest, resume);
  }

  return { list, detail, change, history };
}

module.exports = { applicationService };
