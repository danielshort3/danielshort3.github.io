'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { randomUUID } = require('node:crypto');
const { applicationService } = require('../../api/_lib/short-links-applications');
const { resumeService } = require('../../api/_lib/short-links-resumes');
const { suiteIdentity, ownedTrackerJobs } = require('../../api/_lib/short-links-application-tracker');
const { makeHandler } = require('../../api/_lib/short-links-endpoints/applications');
const { catalogForRequest } = require('../../api/_lib/short-links-destinations');
const { isLinkEntity } = require('../../api/_lib/short-links-store');
const route = require('../../api/short-links/[...slug]');

const owner = 'first-owner';
const day = n => new Date(Date.UTC(2025, 0, n, 10)).toISOString();
const job = (prefix, title) => ({
  applicationId:prefix + '#1715000000000#' + randomUUID(), company:'Same employer', title, createdAt:day(1), updatedAt:day(2),
  recordType:prefix === 'PROSPECT' ? 'prospect' : 'application'
});
const a = job('APP','Analyst'), b = job('PROSPECT','Engineer');
const status = n => err => err.statusCode === n;
const catalog = catalogForRequest({ personal:async () => [
  { id:'contact', label:'Contact', path:'/contact', group:'Pages' },
  { id:'home', label:'Overview', path:'/', group:'Pages' },
  { id:'projects', label:'Projects', path:'/projects', group:'Pages' }
] });

function fixture(){
  const rows = new Map(), histories = new Map(), reads = { full:0, metrics:0 };
  const get = async key => structuredClone(rows.get(key) || null);
  let now = day(10);
  const storage = {
    getLink:get, getResumeRecord:id => get('__resume__/' + id), getGeneratedBatch:id => get('__batch__/' + id),
    listLinks:async () => [...rows.values()].filter(isLinkEntity),
    listAllItems:async () => structuredClone([...rows.values()]),
    async commitLinkGroup(record, links, expected, source, extra = []){
      const additions = [...links, ...[].concat(extra)];
      const src = rows.get('__resume__/' + source);
      if ((rows.get(record.slug)?.revision ?? null) !== expected || additions.some(item => rows.has(item.slug)) || src?.removedAt || src?.removalPending) {
        throw Object.assign(new Error('conflict'), { code:'SLUG_CONFLICT' });
      }
      for (const row of [record,...additions]) rows.set(row.slug, structuredClone(row));
    },
    async readClickHistoryChunk({ slug, beforeId, inclusive, limit, metricsOnly }){
      reads[metricsOnly ? 'metrics' : 'full']++;
      const raw = (histories.get(slug) || []).filter(item => !beforeId || item.clickId < beforeId || (inclusive && item.clickId === beforeId));
      const items = raw.slice(0,limit);
      return { more:raw.length > limit, items:metricsOnly ? items.map(({ clickedAt, clickId, channel }) => ({ clickedAt, clickId, channel })) : items };
    },
    listAnalyticsEvents:async ({ slug }) => ({ items:histories.get(slug) || [], configured:true, truncated:false }),
    listClickHistory:async ({ slug, limit }) => (histories.get(slug) || []).slice(0,limit)
  };
  const service = applicationService(storage, catalog, () => now);
  function seed(id, slug, context){
    const memo = context ? { contextEntryId:context.applicationId, contextType:context.recordType } : {};
    rows.set(slug, { slug, label:'Contact', destination:'https://www.danielshort.me/contact', entityType:'link', batchId:id, batchTitle:id,
      clicks:0, createdAt:day(4), ...memo });
    rows.set('__batch__/' + id, { slug:'__batch__/' + id, entityType:'generatedBatch', batchId:id, createdAt:day(4),
      batchTitle:id, ...memo, links:[{ slug }] });
  }
  function click(slug, n, channel, suffix = 'a'){
    const link = rows.get(slug);
    const at = typeof n === 'string' ? n : day(n);
    const event = { slug, clickId:at + '#' + suffix, clickedAt:at, channel, country:'US', refererHost:'example.test' };
    const all = [...(histories.get(slug) || []),event].sort((a,b) => b.clickId.localeCompare(a.clickId));
    histories.set(slug,all);
    link.clicks++;
    const key = channel === 'qr' ? 'qrOpens' : channel === 'link' ? 'linkOpens' : 'unclassifiedOpens';
    link[key] = (link[key] || 0) + 1;
    link.lastOpenedAt = all[0].clickedAt;
  }
  return { rows, storage, reads, service, seed, click, date:n => { now = day(n); } };
}

async function write(f, job, action, settings){
  const { revision } = await f.service.detail(owner, job);
  return f.service.change(owner, job, { action, requestId:randomUUID(), revision, ...settings });
}

test('separate tracker identity and short-link access, and stable scoped tracker lookup', async () => {
  const token = 'test-identity';
  const verify = async value => {
    if (value !== token) throw Error();
    return { sub:'owner', token_use:'id' };
  };
  const envAdmin = process.env.SHORTLINKS_ADMIN_TOKEN;
  try {
    process.env.SHORTLINKS_ADMIN_TOKEN = 'fixture-workspace-key';
    await assert.rejects(suiteIdentity({ headers:{ 'x-admin-token':'fixture-workspace-key' } }, verify), status(401));
    await assert.rejects(suiteIdentity({ headers:{ authorization:'Bearer ' + token } }, verify), status(403));
    const identity = await suiteIdentity({ headers:{ authorization:'Bearer ' + token, 'x-admin-token':'fixture-workspace-key' } }, verify);
    const calls = [];
    const fetcher = async (url, req) => {
      calls.push([url, req]);
      assert.equal(url.origin,'https://fhp2is6v8h.execute-api.us-east-2.amazonaws.com');
      assert.deepEqual(req.headers, { Authorization:'Bearer ' + token });
      assert.equal(req.redirect,'error');
      const owned = { ...a, userId:'owner', notes:'private', attachments:[{key:'private'}] };
      const other = { ...b, userId:'other' };
      const next = !url.searchParams.get('entryId') && url.pathname.endsWith('applications') && !url.searchParams.has('cursor');
      return { ok:true, status:200, json:async () => ({ resumeSuiteVersion:1, items:next ? [] : [owned,other],
        nextCursor:next ? 'another-page' : '' }) };
    };
    const [result] = await ownedTrackerJobs(identity, a.applicationId, fetcher);
    assert.equal(result.company,a.company);
    assert.equal(result.notes,undefined);
    await assert.rejects(ownedTrackerJobs(identity, b.applicationId, fetcher), status(404));
    const list = await ownedTrackerJobs(identity, '', fetcher);
    assert.ok(list.every(item => item.applicationId === a.applicationId));
    assert.ok(calls.some(([url]) => url.searchParams.get('cursor') === 'another-page'));
    assert.ok(calls.every(([url]) => url.searchParams.get('view') === 'resume-suite'));
    for (const path of ['_applications', '_applications%2F__collection__', '_applications/' + encodeURIComponent(a.applicationId) + '/clicks']) {
      const res = { setHeader(){}, end(raw){ this.body = JSON.parse(raw); } };
      await route({ method:'GET', url:'/api/short-links/' + path, headers:{ 'x-admin-token':'fixture-workspace-key' } }, res);
      assert.equal(res.statusCode,401);
    }
  } finally {
    if (envAdmin === undefined) delete process.env.SHORTLINKS_ADMIN_TOKEN;
    else process.env.SHORTLINKS_ADMIN_TOKEN = envAdmin;
  }
});

test('deployed tracker compatibility pages both legacy collections and forwards only verified job fields', async () => {
  const id = { sub:'one', token:'fixture-token', owner:'separate-link-access' };
  const captured = { ...a, applicationId:'APP#CAPTURE#' + 'e'.repeat(64) };
  const foreign = { ...job('PROSPECT','Foreign'), userId:'two' };
  const full = item => ({ ...item, userId:'one', notes:'private note', attachments:[{ privateKey:'private' }], customFields:{ sensitive:true } });
  const calls = [];
  const fetcher = async (url, options) => {
    const path = url.pathname.split('/').pop(), cursor = url.searchParams.get('cursor') || '';
    calls.push([path, cursor, url.searchParams.get('entryId')]);
    assert.equal(options.headers.Authorization,'Bearer fixture-token');
    const pages = path === 'prospects' ? [[foreign],[full(b)]] : [[full(a)],[full(captured)]];
    const rows = cursor ? pages[1] : pages[0];
    return { status:200, ok:true, json:async () => ({ items:rows, nextCursor:cursor ? '' : 'older' }) };
  };
  const [prospect] = await ownedTrackerJobs(id, b.applicationId, fetcher);
  assert.equal(prospect.applicationId,b.applicationId);
  assert.deepEqual(Object.keys(prospect).sort(),['applicationId','company','createdAt','recordType','title','updatedAt']);
  assert.deepEqual(calls.map(([path,cursor]) => [path,cursor]),[['applications',''],['prospects',''],['prospects','older']]);
  calls.length = 0;
  assert.equal((await ownedTrackerJobs(id, captured.applicationId, fetcher))[0].applicationId,captured.applicationId);
  assert.deepEqual(calls.map(([path,cursor]) => [path,cursor]),[['applications',''],['applications','older']]);
  assert.equal(calls[1][2],null,'the old tracker receives its ordinary paginated request');
  await assert.rejects(ownedTrackerJobs(id,foreign.applicationId,fetcher),status(404));
  assert.deepEqual((await ownedTrackerJobs(id,'',fetcher)).map(row => row.applicationId).sort(),
    [a.applicationId,b.applicationId,captured.applicationId].sort());
  let scopedCalls = 0;
  await assert.rejects(ownedTrackerJobs(id,foreign.applicationId,async () => {
    scopedCalls++; return {status:200,ok:true,json:async () => ({ resumeSuiteVersion:1, items:[foreign], nextCursor:'' })};
  }),status(404));
  assert.equal(scopedCalls,1,'a supported subject-limited lookup never falls back to a different collection');
  for (const denied of [401,403]) {
    let attempts = 0;
    await assert.rejects(ownedTrackerJobs(id,b.applicationId,async () => { attempts++; return { status:denied }; }),status(denied));
    assert.equal(attempts,1);
  }
  await assert.rejects(ownedTrackerJobs(id,b.applicationId,async () => ({ status:200,ok:true,
    json:async () => ({ items:[], nextCursor:'repeated' }) })),status(502));
  const oldest = await ownedTrackerJobs(id,b.applicationId,async url => {
    if (url.searchParams.has('view')) return { status:400 };
    return { status:200,ok:true,json:async () => ({
      items:url.pathname.endsWith('prospects') && !url.search ? [full(b)] : []
    }) };
  });
  assert.equal(oldest[0].applicationId,b.applicationId);
  const sizes = [];
  const smaller = await ownedTrackerJobs(id,b.applicationId,async url => {
    const limit = Number(url.searchParams.get('limit'));
    if (url.pathname.endsWith('prospects')) {
      sizes.push(limit);
      if (limit > 8) return { status:413 };
      return { status:200,ok:true,json:async () => ({ items:[{...full(b),company:{notes:'private'}}], nextCursor:'' }) };
    }
    return { status:200,ok:true,json:async () => ({ items:[], nextCursor:'' }) };
  });
  assert.deepEqual(sizes,[32,16,8]);
  assert.equal(smaller[0].company,'');
});

test('job history filters the outgoing location reads and retains expiry enforcement through attribution and serialization', async t => {
  const f = fixture();
  f.seed('library','printed',a);
  f.click('printed',10,'qr');
  f.click('printed',9,'link');
  const cutoff = Date.parse(day(10)) + 30 * 86400000;
  let now = cutoff - 1;
  t.mock.method(Date,'now',() => now);
  const read = f.storage.readClickHistoryChunk;
  f.storage.readClickHistoryChunk = async options => {
    const chunk = await read(options);
    if (!options.metricsOnly) for (const item of chunk.items) Object.assign(item,{
      destination:'https://danielshort.me/analytics', locationSchema:2, city:'Grand Junction', region:'CO'
    });
    return chunk;
  };
  const hydrated = [];
  f.storage.attachHistoryLocations = async events => {
    hydrated.push(...events);
    return events;
  };
  const result = await f.service.history(owner,a,{ channel:'qr' });
  assert.deepEqual(hydrated.map(e => e.channel),['qr']);
  assert.equal(result.clicks[0].attribution,'application');
  assert.equal(result.clicks[0].city,'Grand Junction');
  now = cutoff;
  const row = JSON.parse(JSON.stringify(result)).clicks[0];
  assert.equal(row.city,undefined);
  assert.equal(row.region,undefined);
  assert.equal(row.locationSchema,undefined);
  assert.equal(row.expiresAt,undefined);
});

test('legacy origins, unknown history, job reincarnation and authorized backlinks', async () => {
  const f = fixture();
  const capture = { ...a, applicationId:'APP#CAPTURE#' + 'c'.repeat(64) };
  f.seed('stable','alpha',capture);
  f.seed('names','guess',{ ...a, applicationId:'company-and-title' });
  f.seed('prospect','beta',b);
  f.click('alpha',5,'qr');
  f.rows.get('alpha').clicks += 2;
  const list = await f.service.list(owner, [capture,b,a]);
  assert.deepEqual(list.map(x => x.summary.resumeCount),[1,1,0]);
  assert.equal(list[0].summary.totalOpens,3);
  assert.equal(list[0].summary.unavailableOpens,2);
  assert.equal(list[0].summary.unclassifiedOpens,2);
  assert.equal(f.reads.full,0,'listing jobs never loads full visitor information');
  const result = await f.service.history(owner,capture);
  assert.deepEqual(result.clicks.map(row => [row.resumeTitle,row.attribution,row.country]),[['stable','application','US']]);
  assert.equal(result.summary.historicalClicks,2);
  assert.deepEqual((await f.service.list(owner,[capture,b],'stable')).map(job => job.applicationId),[capture.applicationId]);
  assert.equal((await f.service.detail(owner, { ...b, recordType:'application', updatedAt:day(15) })).resumes[0].legacy,true);
  const recreated = { ...capture, createdAt:day(20), updatedAt:day(20) };
  assert.equal((await f.service.detail(owner,recreated)).resumes.length,0);
  await write(f,capture,'detach',{ resumeId:'stable' });
  assert.equal((await f.service.list(owner,[recreated],'stable')).length,0);
  assert.equal((await f.service.list('other-owner',[b],'stable')).length,0);
});

test('mixed retained visits, page/channel filters, cursor isolation, multiple versions and permanent sharing', async () => {
  const f = fixture();
  f.seed('old','masked'); f.seed('second','version2',a);
  f.click('masked',5,'qr'); f.click('masked',9,'link');
  await write(f,a,'attach',{ resumeId:'old' });
  f.click('masked',11,'link'); f.click('masked',12,'qr');
  f.click('version2',12,'link'); // Equal time, different slug.
  f.date(15); await write(f,b,'attach',{ resumeId:'old' });
  f.click('masked',16,'qr');
  f.date(17); await write(f,a,'detach',{ resumeId:'old' });
  f.click('masked',18,'link');
  const detail = await f.service.detail(owner,a), other = await f.service.detail(owner,b);
  assert.deepEqual([detail.summary.totalOpens,detail.summary.linkOpens,detail.summary.qrOpens,detail.summary.beforeAttachmentOpens,detail.summary.sharedOpens],[3,2,1,2,2]);
  assert.deepEqual([other.summary.totalOpens,other.summary.beforeAttachmentOpens,other.summary.sharedOpens],[0,0,2]);
  assert.equal(other.summary.lastOpenedAt,'');
  assert.equal(other.summary.lastActivityAt,day(18));
  const version = detail.resumes.find(r => r.id === 'old');
  assert.equal(version.active,false); assert.equal(version.shared,true); assert.equal(version.pages[0].opens,2);
  const first = await f.service.history(owner,a,{ limit:2 });
  assert.ok(first.nextCursor);
  assert.equal(first.pages.length,1,'both versions point to the same Contact destination');
  assert.equal(first.pages[0].totalOpens,3);
  assert.equal(first.pages[0].sharedOpens,2);
  const destination = await f.service.history(owner,a,{ page:first.pages[0].slug, channel:'link' });
  assert.deepEqual(new Set(destination.clicks.map(row=>row.slug)),new Set(['masked','version2']));
  await assert.rejects(f.service.history(owner,b,{ page:'version2' }),status(404));
  const all = [...first.clicks];
  let cursor = first.nextCursor;
  while (cursor) {
    const page = await f.service.history(owner,a,{ limit:2, cursor });
    all.push(...page.clicks); cursor = page.nextCursor;
  }
  assert.equal(all.length,7); assert.equal(new Set(all.map(x => x.slug + x.clickId)).size,7);
  assert.deepEqual(all.map(x => x.attribution),['shared','shared','application','application','application','before-attachment','before-attachment']);
  assert.deepEqual((await f.service.history(owner,b)).clicks.map(x => x.attribution),['shared','shared']);
  const filtered = await f.service.history(owner,a,{ resumeId:'old', slug:'masked', channel:'qr' });
  assert.deepEqual(filtered.clicks.map(x => x.clickedAt),[day(16),day(12),day(5)]);
  assert.equal(filtered.summary.totalOpens,1);
  await assert.rejects(f.service.history(owner,b,{ cursor:first.nextCursor }),status(400));
  await assert.rejects(f.service.history(owner,a,{ channel:'link', cursor:first.nextCursor }),status(400));
  await assert.rejects(f.service.history(owner,b,{ resumeId:'second' }),status(404));
  await assert.rejects(f.service.history(owner,a,{ slug:'other-code' }),status(404));
  const relink = await write(f,a,'attach',{ resumeId:'old' });
  assert.equal(relink.application.summary.sharedOpens,2);
  // Removing the compilation while keeping its printed codes preserves job history.
  f.rows.set('__resume__/old',{ slug:'__resume__/old', entityType:'resume', resumeId:'old', revision:1, removedAt:day(25) });
  const removed = (await f.service.detail(owner,a)).resumes.find(r => r.id === 'old');
  assert.ok(removed.removed);
  assert.equal(removed.pages[0].slug,'masked');
  assert.equal((await f.service.history(owner,a)).clicks.length,7);
});

test('atomic creation/reuse, reload, changed settings, discarded records and optimistic racing writes', async () => {
  const f = fixture();
  const { revision } = await f.service.detail(owner,a);
  const create = { action:'create', title:'Job resume', defaultEdition:'personal',
    requestId:randomUUID(), revision, pages:[{ target:{ edition:'personal', id:'contact' } }] };
  const [first, retry] = await Promise.all([f.service.change(owner,a,create),f.service.change(owner,a,create)]);
  const id = first.resume.id, slug = first.resume.pages[0].slug;
  assert.equal(first.application.resumes[0].id,id);
  assert.equal(retry.resume.pages[0].slug,slug);
  assert.equal(f.rows.get(slug).destination,'https://www.danielshort.me/contact');
  assert.equal((await f.service.detail(owner,a)).summary.resumeCount,1);
  assert.equal((await f.service.detail('second-owner',a)).summary.resumeCount,0);
  await assert.rejects(f.service.change(owner,a,{ ...create,title:'Different' }),status(409));
  await assert.rejects(f.service.change(owner,b,create),status(409));
  const source = await write(f,b,'create',{ title:'Own version', pages:[{ slug }], sourceResumeId:id });
  assert.notEqual(source.resume.pages[0].slug,slug);
  assert.notEqual(source.resume.id,id);
  f.seed('another','separate');
  const fresh = (await f.service.detail(owner,a)).revision;
  const writes = await Promise.allSettled(['another',source.resume.id].map(resumeId => f.service.change(owner,a,{
    action:'attach', requestId:randomUUID(), revision:fresh, resumeId })));
  assert.equal(writes.filter(x => x.status === 'fulfilled').length,1);
  assert.equal(writes.find(x => x.status === 'rejected').reason.statusCode,409);
  const marker = f.rows.get('__resume__/' + id);
  marker.removedAt = day(30);
  await assert.rejects(f.service.change(owner,a,create),status(404));
  assert.equal(f.rows.get(slug).batchId,id,'printed link remains');
});

test('copying three pages to a second employer issues three independent codes and retains both histories', async () => {
  const f = fixture();
  const secondEmployer = { ...b, company:'Second employer', recordType:'application' };
  const first = await write(f,a,'create',{ title:'First employer', defaultEdition:'personal',
    pages:['home','projects','contact'].map(id => ({ target:{edition:'personal',id} })) });
  const original = first.resume.pages;
  const second = await write(f,secondEmployer,'create',{ title:'Second employer', defaultEdition:'personal',
    sourceResumeId:first.resume.id, pages:original.map(({slug}) => ({slug})) });
  assert.deepEqual(second.resume.pages.map(p=>p.destination),original.map(p=>p.destination));
  assert.equal(new Set([...original,...second.resume.pages].map(p=>p.slug)).size,6);
  const visitedAt = new Date(Math.max(Date.parse(first.resume.createdAt),Date.parse(second.resume.createdAt)) + 1000).toISOString();
  f.click(original[0].slug,visitedAt,'link');
  f.click(second.resume.pages[0].slug,visitedAt,'qr');
  const firstTotals = (await f.service.detail(owner,a)).summary;
  const secondTotals = (await f.service.detail(owner,secondEmployer)).summary;
  assert.deepEqual([firstTotals.linkOpens,firstTotals.qrOpens,firstTotals.sharedOpens],[1,0,0]);
  assert.deepEqual([secondTotals.linkOpens,secondTotals.qrOpens,secondTotals.sharedOpens],[0,1,0]);
  assert.deepEqual((await f.service.history(owner,a)).clicks.map(event=>event.slug),[original[0].slug]);
  assert.deepEqual((await f.service.history(owner,secondEmployer)).clicks.map(event=>event.slug),[second.resume.pages[0].slug]);
  await assert.rejects(f.service.history(owner,a,{page:second.resume.pages[0].slug}),status(404));
});

test('a page issued after a previous job detached belongs to the recipient of that edition', async () => {
  const f = fixture();
  f.seed('reused','first',a);
  f.date(10); await write(f,b,'attach',{ resumeId:'reused' });
  f.date(12); await write(f,a,'detach',{ resumeId:'reused' });
  f.rows.set('newpage',{ ...f.rows.get('first'), contextEntryId:undefined, slug:'newpage', createdAt:day(14) });
  f.rows.get('__batch__/reused').links.push({ slug:'newpage' });
  f.click('newpage',15,'qr');
  assert.equal((await f.service.detail(owner,a)).resumes[0].pages.some(page => page.slug === 'newpage'),false);
  const detail = await f.service.detail(owner,b);
  assert.equal(detail.summary.qrOpens,1);
  assert.equal((await f.service.history(owner,b,{ slug:'newpage' })).clicks[0].attribution,'application');
  await assert.rejects(f.service.history(owner,a,{ slug:'newpage' }),status(404));
});

test('retired printed codes retain individual visits and never appear as usable resume pages', async () => {
  const f = fixture();
  f.seed('retirement','printed',a);
  f.click('printed',5,'qr');
  await write(f,b,'attach',{resumeId:'retirement'});
  f.click('printed',12,'link');
  f.rows.set('printed', { slug:'printed', entityType:'retiredShortLink', batchId:'retirement',
    retiredPage:{ label:'Contact', destination:'https://www.danielshort.me/contact' },
    createdAt:day(4), clicks:2, qrOpens:1, linkOpens:1, lastOpenedAt:day(12) });
  f.rows.set('__resume__/retirement',{ slug:'__resume__/retirement', entityType:'resume', resumeId:'retirement', revision:2, removedAt:day(20) });
  const removed = await f.service.detail(owner,a);
  assert.equal(removed.resumes[0].pages[0]?.status,'retired');
  assert.equal(removed.resumes[0].pages[0].selected,false);
  assert.deepEqual((await f.service.history(owner,a)).clicks.map(x => [x.channel,x.attribution]),[['link','shared'],['qr','application']]);
  assert.deepEqual((await f.service.history(owner,b)).clicks.map(x => [x.channel,x.attribution]),[['link','shared']]);
  // The older marker retained only a slug. The original signed-in job's
  // batch receipt survives and uniquely identifies the issued page.
  f.rows.set('printed',{ slug:'printed', entityType:'retiredShortLink' });
  const legacy = await f.service.history(owner,a);
  assert.equal(legacy.summary.qrOpens,1);
  assert.equal(legacy.clicks.length,2);
  f.seed('ambiguous','another');
  f.rows.get('__batch__/ambiguous').links.push({slug:'printed'});
  assert.equal((await f.service.history(owner,a)).clicks.length,0,'conflicting old claims cannot attach a visit');
  for (const deleteLinks of [false,true]) {
    const id = 'native-older-' + deleteLinks, slug = 'old-native-' + deleteLinks;
    f.seed(id,slug); f.rows.delete('__batch__/' + id);
    f.rows.set('__resume__/' + id,{ slug:'__resume__/' + id, entityType:'resume', resumeId:id, revision:1, issued:[slug], title:id });
    await write(f,a,'attach',{ resumeId:id });
    f.click(slug,14,'qr'); f.rows.set(slug,{ slug, entityType:'retiredShortLink' });
    await resumeService(f.storage,catalog).remove(id,1,{ deleteLinks, expectedLinkCount:0 });
    assert.deepEqual(f.rows.get('__resume__/' + id).retiredIssued,[slug]);
    assert.equal((await f.service.history(owner,a,{slug})).summary.qrOpens,1);
  }
});

test('job-list summaries bound event reads across many busy shared codes', async () => {
  const f = fixture();
  f.seed('popular','busy',a);
  await write(f,b,'attach',{ resumeId:'popular' });
  for (let i = 0; i < 150; i++) f.click('busy',12,'qr',String(i).padStart(3,'0'));
  f.reads.metrics = 0;
  const list = await f.service.list(owner,[a,b]);
  assert.ok(list.every(item => item.summary.activityAvailable === false && item.summary.totalOpens === null));
  assert.equal(f.reads.full,0);
  assert.ok(f.reads.metrics <= 1);
  assert.equal((await f.service.history(owner,b)).summary.sharedOpens,150);
  const many = fixture();
  for (let i = 0; i < 20; i++) {
    many.seed('edition-' + i,'small-' + i,a);
    many.click('small-' + i,12,'qr');
    delete many.rows.get('small-' + i).lastOpenedAt;
  }
  assert.equal((await many.service.list(owner,[a]))[0].summary.totalOpens,20,'exclusive lifetime counters remain exact');
  assert.ok(many.reads.metrics <= 8,'one budget across all slugs and all visible applications');
});

test('filters out long runs of ineligible events and declines the endpoint before reading private data', async () => {
  const f = fixture(); f.seed('long','many'); f.date(20); await write(f,a,'attach',{resumeId:'long'});
  for (let i = 0; i < 30; i++) f.click('many',21,'qr',String(i).padStart(2,'0'));
  f.click('many',20,'link'); f.click('many',11,'link');
  const first = await f.service.history(owner,a,{ channel:'link', limit:1 });
  assert.equal(first.clicks[0].clickedAt,day(20));
  const next = await f.service.history(owner,a,{ channel:'link', limit:1, cursor:first.nextCursor });
  assert.equal(next.clicks[0].attribution,'before-attachment'); assert.equal(next.nextCursor,null);
  const res = { setHeader(){}, end(raw){ this.body = JSON.parse(raw); } };
  const deny = makeHandler(async () => ({ owner }), async () => { throw Object.assign(new Error('Job record not found.'),{ statusCode:404 }); },
    () => { throw Error('unauthorized read'); });
  await deny({ method:'GET', url:'/fixture' }, res, [a.applicationId,'clicks']);
  assert.equal(res.statusCode,404); assert.equal(res.body.ok,false);
});
