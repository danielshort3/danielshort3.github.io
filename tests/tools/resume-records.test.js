'use strict';

const assert = require('node:assert/strict');
const { randomUUID } = require('node:crypto');
const { resumeService } = require('../../api/_lib/short-links-resumes');
const { catalogForRequest } = require('../../api/_lib/short-links-destinations');
const { buildClickTransaction } = require('../../api/_lib/short-links-store');
const route = require('../../api/short-links/[...slug]');

function fixture(){
  const data = new Map();
  const events = new Map();
  const reads = { latest: 0, detail: 0 };
  const get = async slug => structuredClone(data.get(slug) || null);
  const storage = {
    getLink: get,
    getResumeRecord: id => get('__resume__/' + id),
    getGeneratedBatch: id => get('__batch__/' + id),
    listAllItems: async () => [...data.values()].map(row => structuredClone(row)),
    listLinks: async () => [...data.values()].filter(row => row.entityType === 'link'),
    async commitLinkGroup(record, links, expectedRevision){
      const existing = data.get(record.slug);
      if ((existing?.revision ?? null) !== expectedRevision || links.some(link => data.has(link.slug))) {
        throw Object.assign(new Error('conflict'), { code: 'SLUG_CONFLICT' });
      }
      for (const row of [record, ...links]) data.set(row.slug, structuredClone(row));
    },
    async deleteResumeRecord(id, revision){
      const key = '__resume__/' + id;
      if (data.get(key)?.revision !== revision) throw Object.assign(new Error('Changed'), { name: 'ConditionalCheckFailedException' });
      data.delete(key);
    },
    async listClickHistory({slug,limit}){
      assert.equal(limit, 1);
      reads.latest++;
      return (events.get(slug) || []).slice(0, 2);
    },
    async listAnalyticsEvents({slug}){
      assert.ok(slug, 'no event table scan for resume activity');
      reads.detail++;
      return { items: events.get(slug) || [], configured: true, truncated: false };
    }
  };
  const row = (id, label, path) => ({ id, label, path, group: 'Pages' });
  const catalog = catalogForRequest({
    personal: async () => [row('contact', 'Contact', '/contact')],
    professional: async () => ({
      tourism: [row('home','Tourism home','/tourism'),row('project:filing-review','Filing Review','/tourism/portfolio/filing-review')],
      analytics: [row('home','Analytics home','/analytics')],
      'data-science': [row('home','Data Science home','/data-science')]
    })
  });
  return { data, events, storage, reads, service: resumeService(storage, catalog) };
}

async function checkHandler(){
  const store = require('../../api/_lib/short-links-store');
  const { data, storage } = fixture();
  const originals = Object.fromEntries(Object.keys(storage).map(name => [name, store[name]]));
  const oldToken = process.env.SHORTLINKS_ADMIN_TOKEN;
  const token = 'resume-route-fixture';
  const base = '/api/short-links/_resumes';
  const rules = require('../../vercel.json').rewrites;
  assert(rules.some(rule => rule.source === base && rule.destination === base + '%2F__collection__'));
  assert(rules.some(rule => rule.source === base + '/:resumeId' && rule.destination === base + '%2F:resumeId'));
  async function request(method, url, body, authorized = true){
    const headers = { host: 'example.test' };
    if (authorized) headers['x-admin-token'] = token;
    const res = { headers: {}, setHeader(k, v){ this.headers[k] = v; }, end(raw){ this.body = JSON.parse(raw); } };
    await route({ method, url, headers, body, query: { slug: 'misleading' } }, res);
    return res;
  }
  try {
    process.env.SHORTLINKS_ADMIN_TOKEN = token;
    Object.assign(store, storage);
    for (const [method, path] of [['GET', ''], ['POST', '%2F__collection__'], ['PATCH', '/cafe1234'], ['DELETE', '/cafe1234']]) {
      const denied = await request(method, base + path, {}, false);
      assert([401,403].includes(denied.statusCode), method + ' requires administrator access');
    }
    const payload = {
      requestId: randomUUID(), title: 'HTTP fixture', defaultEdition: 'personal',
      pages: [{ target: { id: 'contact', edition: 'personal' } }]
    };
    const created = await request('POST', base + '%2F__collection__', payload);
    assert.equal(created.statusCode, 200);
    assert.equal(created.headers['Cache-Control'], 'no-store');
    const { id, pages } = created.body.resume;
    assert.equal(pages[0].destination, 'https://www.danielshort.me/contact');
    const edited = await request('PATCH', base + '%2F' + id, { revision: 1, requestId: randomUUID(), title: 'Updated name' });
    assert.equal(edited.body.resume.revision, 2);
    const listed = await request('GET', base);
    assert.deepEqual(listed.body.resumes.map(item => item.title), ['Updated name']);
    const detail = await request('GET', base + '/' + id + '?slug=other');
    assert.equal(detail.body.resume.pages[0].slug, pages[0].slug);
    const oldSlug = await request('POST', '/api/short-links/resumes', {});
    assert.equal(oldSlug.statusCode, 405, 'the existing public code still uses its own admin route');
    assert.equal((await request('DELETE', base + '/' + id, { revision: 2 })).statusCode, 409);
    assert(data.has(pages[0].slug), 'removing a resume record can never delete a printed link');
    data.delete(pages[0].slug);
    assert.equal((await request('DELETE', base + '/' + id, { revision: 1 })).statusCode, 409);
    assert.equal((await request('DELETE', base + '/' + id, { revision: 2 })).statusCode, 200);
    assert.equal((await request('GET', base + '/' + id)).statusCode, 404);
    assert.equal((await request('GET', base)).body.resumes.length, 0);
    assert.equal((await request('PUT', base)).statusCode, 405);
  } finally {
    Object.assign(store, originals);
    if (oldToken === undefined) delete process.env.SHORTLINKS_ADMIN_TOKEN;
    else process.env.SHORTLINKS_ADMIN_TOKEN = oldToken;
  }
}

async function run(){
  const { data, events, storage, reads, service } = fixture();
  const selection = (id, edition) => ({ target: { id, edition } });
  const home = selection('home','tourism');
  const filing = selection('project:filing-review','tourism');
  const contact = selection('contact','personal');
  const body = { title: 'Destination Analyst', defaultEdition: 'tourism', requestId: randomUUID(), pages: [home, filing] };
  const [first, retry] = await Promise.all([service.save('', body), service.save('', body)]);
  assert.equal(first.id, retry.id);
  assert.deepEqual(first.pages, retry.pages);
  assert.equal(first.revision, 1);
  assert.equal(first.summary.linkCount, 2);
  const [homeSlug, filingSlug] = first.pages.map(row => row.slug);
  assert.match(homeSlug,/^[a-z0-9]{6}$/i);
  assert.ok(!homeSlug.toLowerCase().includes('tourism'));
  assert.equal(first.pages[0].destination,'https://danielshort.me/tourism');
  assert.equal(first.pages[1].label,'Filing Review');
  const status = expected => err => err.statusCode === expected;
  await assert.rejects(service.save('', { ...body, title:'Different' }), status(409));
  await assert.rejects(service.save('', { ...body, requestId:randomUUID(), pages:[selection('project:filing-review','analytics')] }), status(400));
  await assert.rejects(service.save('', { ...body, requestId:randomUUID(), pages:[{destination:'https://example.com'}] }), status(400));
  await assert.rejects(service.save('', { ...body, requestId:randomUUID(), pages:Array(41).fill(home) }), status(400));

  const snapshot = structuredClone(data.get(homeSlug));
  const modify = { requestId:randomUUID(), revision:1, title:'Second title', pages:[{slug:filingSlug},contact] };
  const edited = await service.save(first.id,modify);
  assert.equal((await service.save(first.id,modify)).revision,2);
  assert.equal(edited.title,'Second title');
  assert.equal(edited.summary.linkCount,3);
  assert.equal(edited.summary.selectedCount,2);
  assert.equal(edited.pages.find(p=>p.slug===homeSlug).selected,false);
  assert.deepEqual(data.get(homeSlug),snapshot,'deselection does not edit an issued redirect');
  const restored = await service.save(first.id,{ requestId:randomUUID(),revision:2,pages:[home,home,{slug:homeSlug}] });
  assert.deepEqual(restored.pages.filter(row => row.selected).map(row => row.slug),[homeSlug]);
  assert.equal(restored.pages.length,3);
  const concurrent = await Promise.allSettled(['One','Two'].map(title => service.save(first.id, { title, revision:3, requestId:randomUUID() })));
  assert.equal(concurrent.filter(r=>r.status==='fulfilled').length,1);
  assert.equal(concurrent.find(r=>r.status==='rejected').reason.statusCode,409);
  await assert.rejects(service.save(first.id, { revision:2,title:'Stale',requestId:randomUUID() }),status(409));
  const copied = await service.save('', {
    requestId:randomUUID(),title:'Another application',defaultEdition:'tourism',sourceResumeId:first.id,pages:[{slug:homeSlug},contact]
  });
  assert.equal(copied.pages[0].destination,first.pages[0].destination);
  assert.notEqual(copied.pages[0].slug,homeSlug);
  assert.equal(copied.summary.totalOpens,0);
  await assert.rejects(service.save(copied.id,{ revision:1, requestId:randomUUID(),pages:[{slug:homeSlug}] }),status(409));
  await assert.rejects(service.save('',{ ...body,requestId:randomUUID(),sourceResumeId:copied.id,pages:[{slug:homeSlug}] }),status(409));
  const draft = await service.save('', {requestId:randomUUID(),title:'Empty'});
  assert.equal(draft.pages.length,0);
  assert((await service.list()).some(row=>row.id===draft.id));

  const historical = {
    slug:'__batch__/cafe1234',entityType:'generatedBatch',batchId:'cafe1234',batchTitle:'Legacy application',createdAt:'2026-02-01T12:00:00Z',
    links:[{slug:'OldFixed'},{slug:'Missing'},{slug:'SomebodyElse'}]
  };
  const event = (slug, channel, time) => ({ slug, channel, clickedAt:time,clickId:time+'#event' });
  data.set(historical.slug,historical);
  data.set('OldFixed',{entityType:'link',batchId:'cafe1234',slug:'OldFixed',label:'Original destination',destination:'https://example.test/review?view=map',clicks:4,expiresAt:12345});
  data.set('SomebodyElse',{entityType:'link',batchId:'different',slug:'SomebodyElse',destination:'https://other.test'});
  events.set('OldFixed',[{entityType:'clickBaseline',clickId:'__historical_baseline__'},event('OldFixed','qr','2026-02-02T15:00:00.000Z'),event('OldFixed','link','2026-02-01T15:00:00.000Z')]);
  data.set(homeSlug,{...data.get(homeSlug), clicks:3,linkOpens:2,qrOpens:1,lastOpenedAt:'2026-03-01T12:00:00.000Z'});
  const beforeEvents = reads.detail;
  const list = await service.list();
  assert.equal(reads.detail,beforeEvents,'overview uses last timestamp or latest-row query only');
  assert.equal(list.find(row=>row.id===first.id).summary.totalOpens,3);
  assert.equal(list.find(row=>row.id===historical.batchId).summary.lastOpenedAt,'2026-02-02T15:00:00.000Z');
  const live=await service.detail(first.id);
  assert.equal(reads.detail,beforeEvents,'incremented counters serve complete live channels without event reads');
  assert.equal(live.summary.qrOpens,1);
  const old = await service.detail(historical.batchId);
  assert.equal(old.revision,0);
  assert.equal(old.pages.length,1);
  assert.equal(old.pages[0].status,'expired');
  assert.equal(old.pages[0].target,null);
  assert.equal(old.summary.unavailableCount,2,'missing or reassigned slugs never contribute another resume’s activity');
  assert.deepEqual([old.summary.totalOpens,old.summary.linkOpens,old.summary.qrOpens,old.summary.unclassifiedOpens],[4,1,1,2]);
  assert.equal(old.summary.partialHistory,true);
  const qr = event('OldFixed','qr','2026-02-03T15:00:00.000Z');
  Object.assign(data.get('OldFixed'),{ clicks:6, qrOpens:2, lastOpenedAt:qr.clickedAt });
  events.get('OldFixed').push({ ...qr, channelCounted:true });
  const mixed = (await service.detail(historical.batchId)).summary;
  assert.deepEqual([mixed.totalOpens,mixed.linkOpens,mixed.qrOpens,mixed.unclassifiedOpens],[6,1,3,2]);
  const oldCode = structuredClone(data.get('OldFixed'));
  const wrapped = await service.save(historical.batchId,{revision:0,requestId:randomUUID(),title:'Renamed legacy',pages:[{slug:'OldFixed'},contact]});
  assert.equal(wrapped.revision,1);
  assert.equal(wrapped.summary.unavailableCount,2,'editing an old batch retains its unavailable references');
  assert.deepEqual(data.get('OldFixed'),oldCode);
  assert.deepEqual(data.get(historical.slug),historical,'the original generation receipt is immutable');
  const fromLegacy = await service.save('', { requestId:randomUUID(),title:'From legacy',sourceResumeId:historical.batchId,pages:[{slug:'OldFixed'}] });
  assert.equal(fromLegacy.pages[0].destination,oldCode.destination);
  assert.notEqual(fromLegacy.pages[0].slug,'OldFixed');
  assert.equal(fromLegacy.summary.totalOpens,0);
  data.delete(fromLegacy.pages[0].slug);
  const emptied = (await service.list()).find(row=>row.id===fromLegacy.id);
  assert.equal(emptied.summary.linkCount,0,'a named resume survives direct deletion of all its codes');
  assert.equal(emptied.summary.unavailableCount,1);
  const reopened = await service.save(fromLegacy.id, { requestId:randomUUID(),revision:1,title:'Still editable',pages:[contact] });
  assert.equal(reopened.summary.unavailableCount,1);
  assert.equal(reopened.summary.linkCount,1);
  const emptyBatch = { ...historical, slug:'__batch__/empty',batchId:'empty',links:[{slug:'never-issued'}] };
  data.set(emptyBatch.slug,emptyBatch);
  assert(!(await service.list()).some(row=>row.id==='empty'),'only empty historical receipts are hidden');

  for (const slug of ['old-first', 'old-second']) {
    data.set(slug, { entityType: 'link', slug, label: slug, batchId: 'r-old', templateTitle: 'Tourism history', destination: 'https://danielshort.me/tourism' });
  }
  const prefixed = await service.detail('r-old');
  assert.equal(prefixed.defaultEdition, 'tourism');
  const duplicateEdit = await service.save('r-old', {
    revision: 0, requestId: randomUUID(), pages: [
      { slug: 'old-first' }, { slug: 'old-second' }, home, selection('home', 'analytics'),
      { target: { ...home.target, hash: '#contact' } }
    ]
  });
  assert.equal(duplicateEdit.title, 'Tourism history', 'changing pages retains a historical template title');
  assert.equal(duplicateEdit.summary.selectedCount, 4, 'two issued duplicates survive while a redundant new selection reuses its code');
  assert.deepEqual(duplicateEdit.pages.map(page => page.destination), [
    'https://danielshort.me/tourism', 'https://danielshort.me/tourism',
    'https://danielshort.me/analytics', 'https://danielshort.me/tourism#contact'
  ]);

  const command=buildClickTransaction({tableName:'links',clicksTableName:'events',item:event('x','qr','2026-02-01T00:00:00Z'),currentAggregateClicks:3,currentLastOpenedAt:'2026-02-02T00:00:00Z'});
  assert.equal(command.TransactItems[0].Update.ExpressionAttributeNames['#channel'],'qrOpens');
  assert.equal(command.TransactItems[0].Update.ExpressionAttributeValues[':lastOpenedAt'],'2026-02-02T00:00:00Z');
  await checkHandler();
  return true;
}

module.exports = run;
if (require.main === module) run().then(()=>console.log('Resume records passed: legacy activity, source reuse, stable codes, concurrency, retries and authorization.')).catch(err=>{console.error(err);process.exitCode=1;});
