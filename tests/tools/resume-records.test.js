'use strict';

const assert = require('node:assert/strict');
const { randomUUID } = require('node:crypto');
const { resumeService } = require('../../api/_lib/short-links-resumes');
const { catalogForRequest } = require('../../api/_lib/short-links-destinations');
const { buildClickTransaction, buildSlugReservationKey, isLinkEntity } = require('../../api/_lib/short-links-store');
const route = require('../../api/short-links/[...slug]');

function fixture(){
  const data = new Map();
  const events = new Map();
  const reads = { latest: 0, detail: 0 };
  const get = async slug => structuredClone(data.get(slug) || null);
  const storage = {
    getLink: get,
    getLinkWithLegacyFallback: async slug => isLinkEntity(data.get(slug)) ? get(slug) : null,
    getResumeRecord: id => get('__resume__/' + id),
    getGeneratedBatch: id => get('__batch__/' + id),
    listAllItems: async () => [...data.values()].map(row => structuredClone(row)),
    listLinks: async () => [...data.values()].filter(isLinkEntity),
    async commitLinkGroup(record, links, expectedRevision, sourceResumeId){
      const existing = data.get(record.slug);
      const source = data.get('__resume__/' + sourceResumeId);
      if ((existing?.revision ?? null) !== expectedRevision || links.some(link => data.has(link.slug) || data.has(buildSlugReservationKey(link.slug))) ||
          (sourceResumeId && (source?.removedAt || source?.removalPending))) {
        throw Object.assign(new Error('conflict'), { code: 'SLUG_CONFLICT' });
      }
      for (const row of [record, ...links]) data.set(row.slug, structuredClone(row));
      for (const link of links) {
        const key = buildSlugReservationKey(link.slug);
        data.set(key, {slug:key, entityType:'slugReservation', canonicalSlug:link.slug});
      }
    },
    async commitResumeRemovalChunk(previous, next, links){
      const saved = data.get(previous.slug);
      if (!saved?.removalPending || saved.revision !== previous.revision || saved.issued.length !== previous.issued.length ||
          links.some(link => data.get(link.slug)?.batchId !== previous.resumeId)) {
        throw Object.assign(new Error('conflict'), { code:'SLUG_CONFLICT' });
      }
      for (const link of links) {
        const key = buildSlugReservationKey(link.slug);
        data.set(key, {slug:key, entityType:'slugReservation', canonicalSlug:link.slug.toLowerCase(), ...data.get(key), retired:true});
        data.set(link.slug, {slug:link.slug, entityType:'retiredShortLink'});
      }
      data.set(next.slug, structuredClone(next));
    },
    async getClickBaseline(slug){
      return (events.get(slug) || []).find(item => item.clickId === '__historical_baseline__') || null;
    },
    async readClickHistoryChunk({ slug, beforeId, inclusive, limit }){
      const rows = (events.get(slug) || []).filter(item => item.entityType !== 'clickBaseline' &&
        (!beforeId || item.clickId < beforeId || (inclusive && item.clickId === beforeId)))
        .sort((a, b) => a.clickId < b.clickId ? 1 : a.clickId > b.clickId ? -1 : 0);
      return { items: rows.slice(0, limit), more: rows.length > limit };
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
  const { data, events, storage } = fixture();
  const originals = Object.fromEntries(Object.keys(storage).map(name => [name, store[name]]));
  const oldToken = process.env.SHORTLINKS_ADMIN_TOKEN;
  const token = 'resume-route-fixture';
  const base = '/api/short-links/_resumes';
  const rules = require('../../vercel.json').rewrites;
  assert(rules.some(rule => rule.source === base && rule.destination === base + '%2F__collection__'));
  assert(rules.some(rule => rule.source === base + '/:resumeId' && rule.destination === base + '%2F:resumeId'));
  assert(rules.some(rule => rule.source === base + '/:resumeId/clicks' && rule.destination === base + '%2F:resumeId%2Fclicks'));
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
    for (const [method, path] of [['GET', ''], ['POST', '%2F__collection__'], ['PATCH', '/cafe1234'], ['DELETE', '/cafe1234'], ['GET', '/cafe1234/clicks']]) {
      const denied = await request(method, base + path, {}, false);
      assert([401,403].includes(denied.statusCode), method + ' requires administrator access');
    }
    assert.equal((await request('GET', '/api/short-links/clicks/old', null, false)).statusCode, 401);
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
    const link = data.get(pages[0].slug);
    link.clicks = 4;
    const time = '2026-01-03T08:23:10.000Z';
    const click = { clickId: time + '#a', clickedAt: time, channel: 'qr', country: 'US', refererHost: 'example.test' };
    const older = { ...click, clickId:time + '#0', channel:'link' };
    events.set(link.slug, [click, older]);
    const historyPath = base + '%2F' + id + '%2Fclicks';
    const before = await request('GET', historyPath + '?limit=50&slug=other');
    assert.equal(before.statusCode, 200);
    assert.equal(before.headers['Cache-Control'], 'no-store');
    assert.deepEqual(before.body.clicks.map(item => [item.slug, item.channel, item.country]), [[link.slug, 'qr', 'US'], [link.slug, 'link', 'US']]);
    assert.deepEqual([before.body.summary.historicalClicks, before.body.summary.recordedEventCount], [2, 2]);
    const linkHistoryPath = '/api/short-links/clicks/' + link.slug;
    for (const path of [historyPath, linkHistoryPath]) {
      const newest = await request('GET', path + '?limit=1');
      assert.deepEqual(newest.body.clicks.map(row => row.clickId), [click.clickId]);
      assert.ok(newest.body.nextCursor);
      const tail = await request('GET', path + '?limit=1&cursor=' + encodeURIComponent(newest.body.nextCursor));
      assert.deepEqual(tail.body.clicks.map(row => row.clickId), [older.clickId]);
      assert.equal(tail.body.nextCursor, null);
    }
    assert.equal((await request('DELETE', historyPath, {revision:2})).statusCode, 405);
    assert.equal((await request('GET', historyPath + '?cursor=garbage')).statusCode, 400);
    assert.equal((await request('DELETE', base + '/' + id, { revision: 1 })).statusCode, 409);
    assert.equal((await request('DELETE', base + '/' + id, { revision: 2 })).statusCode, 200);
    assert.equal((await request('DELETE', base + '/' + id, { revision: 2 })).statusCode, 200, 'lost deletion response can be retried');
    assert.equal((await request('GET', base + '/' + id)).statusCode, 404);
    assert.equal((await request('GET', historyPath)).statusCode, 404);
    assert.equal((await request('PATCH', base + '/' + id, { revision:2, requestId:randomUUID(), title:'Restored' })).statusCode, 404);
    assert.equal((await request('POST', base, payload)).statusCode, 404, 'a delayed creation retry cannot restore the group');
    assert.equal((await request('POST', base, { ...payload, requestId:randomUUID(), sourceResumeId:id })).statusCode, 404);
    assert.equal((await request('GET', base)).body.resumes.length, 0);
    const retained = await request('GET', linkHistoryPath);
    assert.equal(retained.statusCode, 200);
    assert.deepEqual(retained.body.clicks, before.body.clicks);
    assert.deepEqual(await storage.listLinks(), [link], 'the library retains the original issued shortcut');
    assert.deepEqual(events.get(link.slug), [click, older]);
    const second = (await request('POST', base, {...payload, requestId:randomUUID()})).body.resume;
    const removalPath = base + '/' + second.id;
    const cascade = {revision:second.revision, deleteLinks:true, expectedLinkCount:second.summary.linkCount};
    assert.equal((await request('DELETE', removalPath, cascade, false)).statusCode, 401);
    assert.equal((await request('DELETE', removalPath, {...cascade, expectedLinkCount:0})).statusCode, 409);
    assert.deepEqual((await request('DELETE', removalPath, cascade)).body, {ok:true, deletedLinkCount:1});
    assert.deepEqual((await request('DELETE', removalPath, cascade)).body, {ok:true, deletedLinkCount:1});
    assert(!isLinkEntity(data.get(second.pages[0].slug)));
    assert.deepEqual(await storage.listLinks(), [link], 'an independently issued link to the same destination remains');
    store.readClickHistoryChunk = async () => { throw Object.assign(new Error('unavailable'), { code:'DDB_CLICKS_ENV_MISSING' }); };
    assert.equal((await request('GET', linkHistoryPath)).statusCode, 503);
    assert.equal((await request('PUT', base)).statusCode, 405);
  } finally {
    Object.assign(store, originals);
    if (oldToken === undefined) delete process.env.SHORTLINKS_ADMIN_TOKEN;
    else process.env.SHORTLINKS_ADMIN_TOKEN = oldToken;
  }
}

async function checkPagedHistory(){
  const {data, events, storage, service} = fixture();
  const id = 'activity';
  const firstSlug = 'Alpha';
  const secondSlug = 'Zed';
  const retained = 603;
  const time = '2026-04-03T09:15:00.000Z';
  const baseline = {
    clickId: '__historical_baseline__', entityType: 'clickBaseline',
    aggregateClicks: retained + 4, historicalClicks: 4, recordedEventCount: retained, reconciledAt: time
  };
  const info = { placementId: 'qrcode', destination: 'https://danielshort.me/analytics', statusCode: 302,
    host: 'dshort.me', path: '/code', referer: 'https://older.example/link', refererHost: 'older.example',
    userAgent: 'Historical browser', country: 'US', region: 'CO', city: 'Grand Junction', timezone: 'America/Denver',
    latitude: '39', longitude: '-108' };
  for (const slug of [firstSlug, secondSlug]) {
    data.set(slug, { entityType: 'link', slug, label: slug + ' page', batchId: id, clicks: retained + 4,
      placements: [{id:'qrcode',name:'Printed resume',channel:'qr'}] });
    events.set(slug, [baseline, ...Array.from({length:retained}, (_, i) => ({
      slug, clickId: time + '#' + i.toString(16).padStart(8, '0'), clickedAt: time, channel:'qr',
      ...(i === retained - 1 ? { ...info, ip:'ignored', email:'ignored' } : {})
    }))]);
  }
  data.set('__resume__/' + id, { slug:'__resume__/' + id, resumeId:id, entityType:'resume', revision:1,
    title:'Activity', issued:[firstSlug, secondSlug, 'Missing', 'Reassigned'], selected:[firstSlug] });
  data.set('Reassigned', { slug:'Reassigned', entityType:'link', batchId:'someone-else', clicks:5 });
  events.set('Reassigned', [{ clickId:'z', clickedAt:time }]);
  const group = await service.history(id, { limit:51 });
  assert.equal(group.clicks.length, 51);
  assert.equal(group.clicks[0].slug, secondSlug, 'deselected, previously issued links remain in the feed');
  assert.equal(group.clicks[0].clickId, group.clicks[1].clickId, 'click IDs may also coincide across slugs');
  assert.equal(group.clicks[0].label, secondSlug + ' page');
  assert.equal(group.clicks[0].placementName, 'Printed resume');
  for (const [key, value] of Object.entries(info)) assert.equal(group.clicks[0][key], value);
  assert(!('ip' in group.clicks[0]) && !('email' in group.clicks[0]));
  assert.deepEqual([group.summary.aggregateClicks, group.summary.historicalClicks, group.summary.recordedEventCount],
    [2 * retained + 8, 8, 2 * retained]);
  assert.equal(group.summary.detailedEventsReturned, 51);
  const { readClickHistory } = require('../../api/_lib/short-links-history');
  const linkHistory = options => readClickHistory('link:' + firstSlug, [data.get(firstSlug)], options, storage);
  const single = await linkHistory({ limit:500 });
  assert.equal(single.clicks.length, 500);
  assert(single.nextCursor && group.nextCursor);
  await assert.rejects(linkHistory({ cursor:group.nextCursor }), err => err.statusCode === 400);
  await assert.rejects(service.history(id, { cursor:single.nextCursor }), err => err.statusCode === 400);

  const expectedKeys = [];
  const eventKey = item => item.clickId + '/' + item.slug;
  for (let i = retained - 1; i >= 0; i--) {
    for (const slug of [secondSlug, firstSlug]) expectedKeys.push(time + '#' + i.toString(16).padStart(8, '0') + '/' + slug);
  }
  // New events arrive both above the cursor's timestamp and within that
  // timestamp with a later range key. Repeating a continuation stays stable.
  events.get(firstSlug).push({ slug:firstSlug, clickedAt:time, clickId:time + '#ffffffff' });
  events.get(secondSlug).push({ slug:secondSlug, clickedAt:'2026-05-01T07:00:00.000Z', clickId:'2026-05-01T07:00:00.000Z#00000001' });
  for (const slug of [firstSlug, secondSlug]) {
    events.get(slug)[0] = { ...baseline, aggregateClicks:baseline.aggregateClicks + 1, recordedEventCount:retained + 1 };
    data.get(slug).clicks++;
  }
  const singleTail = await linkHistory({ limit:500, cursor:single.nextCursor });
  assert.equal(singleTail.nextCursor, null);
  assert.equal(singleTail.clicks.length, retained - 500);
  assert.deepEqual([...single.clicks, ...singleTail.clicks].map(eventKey), expectedKeys.filter(key => key.endsWith('/' + firstSlug)));
  const rows = group.clicks.map(eventKey);
  let page = await service.history(id, {cursor:group.nextCursor, limit:51});
  assert.deepEqual(page, await service.history(id, {cursor:group.nextCursor, limit:51}));
  for (;;) {
    rows.push(...page.clicks.map(eventKey));
    assert.equal(page.summary.aggregateClicks, 2 * retained + 8);
    assert.equal(page.summary.recordedEventCount, 2 * retained);
    if (!page.nextCursor) break;
    page = await service.history(id, {cursor:page.nextCursor, limit:500});
  }
  assert.deepEqual(rows, expectedKeys, 'every preexisting retained event, ordered by time and stable tie-breaks');
  const refreshed = await service.history(id, {limit:2});
  assert.deepEqual(refreshed.clicks.map(eventKey), [
    '2026-05-01T07:00:00.000Z#00000001/' + secondSlug, time + '#ffffffff/' + firstSlug
  ]);
  assert.equal(refreshed.summary.aggregateClicks, group.summary.aggregateClicks + 2);
  data.get(secondSlug).batchId = 'moved';
  await assert.rejects(service.history(id, {cursor:group.nextCursor}), err => err.statusCode === 400);
  for (const click of (await service.history(id, {limit:3})).clicks) assert.equal(click.slug, firstSlug);

  const onlyAggregate = await readClickHistory('link:Old', [{slug:'Old', clicks:19}], {}, storage);
  assert.deepEqual(onlyAggregate.clicks, []);
  assert.deepEqual([onlyAggregate.nextCursor, onlyAggregate.summary.historicalClicks, onlyAggregate.summary.recordedEventCount], [null,19,0]);
  assert.equal(onlyAggregate.summary.baselineAvailable, false);
}

async function checkCascade(){
  const { data, events, storage, service } = fixture();
  const status = code => error => error.statusCode === code;
  const remove = (id, revision, count) => service.remove(id, revision, {deleteLinks:true, expectedLinkCount:count});
  const draft = await service.save('', {title:'Long-lived application', requestId:randomUUID()});
  const id = draft.id;
  const record = data.get('__resume__/' + id);
  const slugFor = i => 'qa-' + i;
  const originalCount = 67;
  const destination = 'https://danielshort.me/analytics';
  const row = (slug, batchId) => ({ slug, batchId, entityType:'link', clicks:0, destination });
  for (let i = 0; i < originalCount; i++) {
    const slug = slugFor(i);
    data.set(slug, row(slug, id));
    record.issued.push(slug);
  }
  record.selected = [slugFor(1)];
  record.issued.push('missing', 'moved-before-confirmation', slugFor(1));
  data.set('moved-before-confirmation', row('moved-before-confirmation', 'another'));
  data.set('other-code', row('other-code', 'another'));
  data.set('loose', row('loose', ''));
  const oldEvent = { slug:slugFor(0), clickedAt:'2026-01-01T10:00:00.000Z', clickId:'2026-01-01T10:00:00.000Z#1', channel:'qr' };
  events.set(slugFor(0), [oldEvent]);
  assert.deepEqual([(await service.detail(id)).summary.linkCount, (await service.list())[0].summary.selectedCount], [originalCount, 1]);
  await assert.rejects(remove(id, draft.revision, 1), status(409));
  await assert.rejects(remove(id, draft.revision + 1, originalCount), status(409));
  for (const bad of [{deleteLinks:'false'}, {deleteLinks:true}, {deleteLinks:true, expectedLinkCount:-1}]) {
    await assert.rejects(service.remove(id, draft.revision, bad), status(400));
  }
  assert.equal(data.get(record.slug).removalPending, undefined);
  const commit = storage.commitResumeRemovalChunk;
  let committed = 0;
  storage.commitResumeRemovalChunk = async (...args) => {
    await commit(...args);
    if (++committed === 2) throw new Error('connection lost after the write');
  };
  await assert.rejects(remove(id, draft.revision, originalCount), /connection lost/);
  const interrupted = await service.detail(id);
  assert.equal(interrupted.removalPending, true);
  assert.equal(interrupted.revision, draft.revision);
  assert(interrupted.summary.linkCount > 49 && interrupted.summary.linkCount < originalCount);
  assert.equal((await service.list()).find(item => item.id === id).summary.linkCount, interrupted.summary.linkCount);
  await assert.rejects(service.remove(id, draft.revision), status(409), 'a retry cannot switch the confirmed mode');
  await assert.rejects(service.save(id, {title:'Changed', revision:draft.revision, requestId:randomUUID()}), status(409));
  await assert.rejects(service.save('', {title:'Copy', sourceResumeId:id, requestId:randomUUID()}), status(409));

  let reassigned;
  storage.commitResumeRemovalChunk = async (previous, next, links) => {
    if (!reassigned && links.length) {
      reassigned = links[0].slug;
      data.get(reassigned).batchId = 'new-owner';
    }
    await commit(previous, next, links);
  };
  const [a, b] = await Promise.all([
    remove(id, draft.revision, originalCount),
    remove(id, draft.revision, interrupted.summary.linkCount)
  ]);
  assert.deepEqual([a.deletedLinkCount, b.deletedLinkCount], [originalCount - 1, originalCount - 1]);
  assert.deepEqual(await remove(id, draft.revision, originalCount), a, 'lost final response can be replayed');
  await assert.rejects(service.remove(id, draft.revision), status(409));
  assert.deepEqual((await storage.listLinks()).map(link => link.slug).sort(), [reassigned,'moved-before-confirmation','other-code','loose'].sort());
  assert.equal(data.get(reassigned).batchId, 'new-owner');
  assert(!isLinkEntity(data.get(slugFor(0))), 'issued pages removed from the selection are included');
  assert.deepEqual(events.get(slugFor(0)), [oldEvent], 'click history rows are retained after a cascade');
  assert(!(await service.list()).some(item => item.id === id));
  await assert.rejects(service.detail(id), status(404));

  for (const withReceipt of [true, false]) {
    const legacyId = withReceipt ? 'old-batch' : 'old-links-only';
    const slug = 'old-' + legacyId;
    const link = row(slug, legacyId);
    delete link.entityType;
    data.set(slug, link);
    if (withReceipt) data.set('__batch__/' + legacyId, {slug:'__batch__/' + legacyId, entityType:'generatedBatch',
      batchId:legacyId, batchTitle:'Legacy', links:[{slug},{slug:'other-code'},{slug:'missing'}]});
    const detail = await service.detail(legacyId);
    assert.equal(detail.revision, 0);
    assert.equal(detail.summary.linkCount, 1);
    assert.equal((await remove(legacyId, 0, 1)).deletedLinkCount, 1);
    assert(!isLinkEntity(data.get(slug)));
    assert(data.has('other-code'));
    await assert.rejects(service.detail(legacyId), status(404));
  }

  const empty = await service.save('', {title:'Empty', requestId:randomUUID()});
  assert.deepEqual(await remove(empty.id, empty.revision, 0), {deletedLinkCount:0});
  await assert.rejects(service.remove(empty.id, empty.revision), status(409));
  const keep = await service.save('', {title:'Keep', requestId:randomUUID(), pages:[{target:{id:'contact',edition:'personal'}}]});
  await service.remove(keep.id, keep.revision);
  await assert.rejects(remove(keep.id, keep.revision, 1), status(409));
  assert(data.has(keep.pages[0].slug));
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

  await assert.rejects(service.remove(historical.batchId, 0), status(409));
  await service.remove(historical.batchId, wrapped.revision);
  assert.deepEqual(data.get(historical.slug), historical);
  assert.deepEqual(data.get('OldFixed'), oldCode);
  await assert.rejects(service.detail(historical.batchId), status(404));
  await assert.rejects(service.save('', { ...body, requestId:randomUUID(), sourceResumeId:historical.batchId }), status(404));
  assert(!(await service.list()).some(row => row.id === historical.batchId));

  for (const [id, withReceipt] of [['older-links', false], ['older-receipt', true]]) {
    const slug = 'issued-' + id;
    const printed = { slug, batchId:id, entityType:'link', clicks:7, destination:'https://danielshort.me/tourism' };
    data.set(slug, printed);
    if (withReceipt) data.set('__batch__/' + id, { slug:'__batch__/' + id, entityType:'generatedBatch', batchId:id, links:[{slug}] });
    assert.equal((await service.detail(id)).revision, 0);
    await Promise.all([service.remove(id, 0), service.remove(id, 0)]);
    await assert.rejects(service.detail(id), status(404));
    assert(!(await service.list()).some(row => row.id === id));
    assert.deepEqual(data.get(slug), printed);
    await assert.rejects(service.history(id, {limit:1}), status(404));
  }
  const removeRace = await Promise.allSettled([
    service.remove(first.id, 4),
    service.save(first.id, { revision:4, requestId:randomUUID(), title:'Concurrent edit' })
  ]);
  assert.equal(removeRace.filter(result => result.status === 'fulfilled').length, 1);
  const rejected = removeRace.find(result => result.status === 'rejected');
  assert([404,409].includes(rejected.reason.statusCode));
  if (removeRace[1].status === 'fulfilled') await service.remove(first.id, 5);
  assert(data.has(homeSlug));
  await assert.rejects(service.detail(first.id), status(404));

  // Pause a new copy after it reads its source but before its atomic write.
  // Removing the source during that window must leave no new links or group.
  let beginCopy;
  let finishCopy;
  const pending = new Promise(resolve => { beginCopy = resolve; });
  const release = new Promise(resolve => { finishCopy = resolve; });
  const commit = storage.commitLinkGroup;
  storage.commitLinkGroup = async (next, links, revision, sourceId) => {
    if (sourceId === copied.id) { beginCopy(); await release; }
    return commit(next, links, revision, sourceId);
  };
  const copyRequest = { title:'Late copy', requestId:randomUUID(), sourceResumeId:copied.id, pages:[{slug:copied.pages[0].slug}] };
  const pendingCopy = service.save('', copyRequest);
  await pending;
  const beforeRemoval = (await storage.listLinks()).length;
  await service.remove(copied.id, copied.revision);
  finishCopy();
  await assert.rejects(pendingCopy, status(404));
  assert.equal((await storage.listLinks()).length, beforeRemoval);
  assert(!data.has('__resume__/r-' + copyRequest.requestId));
  await service.remove(draft.id, draft.revision);
  await assert.rejects(service.detail(draft.id), status(404), 'empty QA groups remain removable');
  assert.deepEqual(Object.keys(data.get('__resume__/' + draft.id)).sort(),
    ['slug','entityType','resumeId','revision','removedAt'].sort(), 'the marker retains no resume title, destinations or encoded requests');

  const command=buildClickTransaction({tableName:'links',clicksTableName:'events',item:event('x','qr','2026-02-01T00:00:00Z'),currentAggregateClicks:3,currentLastOpenedAt:'2026-02-02T00:00:00Z'});
  assert.equal(command.TransactItems[0].Update.ExpressionAttributeNames['#channel'],'qrOpens');
  assert.equal(command.TransactItems[0].Update.ExpressionAttributeValues[':lastOpenedAt'],'2026-02-02T00:00:00Z');
  await checkPagedHistory();
  await checkCascade();
  await checkHandler();
  return true;
}

module.exports = run;
if (require.main === module) run().then(()=>console.log('Resume records passed: legacy activity, source reuse, stable codes, concurrency, retries and authorization.')).catch(err=>{console.error(err);process.exitCode=1;});
