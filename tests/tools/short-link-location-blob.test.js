'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { createLocationRouter } = require('../../api/_lib/short-link-locations');
const { readClickHistory } = require('../../api/_lib/short-links-history');
const { LOCATION_LIFETIME } = require('../../api/_lib/short-link-location-consent');
const { createFixture, geoHeaders, response } = require('./short-link-location.test');

const service = 'https://professional-private.vercel.app/api/shortlink-locations';
const start = Date.UTC(2026, 10, 25, 12, 0, 0, 120);
const table = 'fixture-clicks';
const good = { city:'Grand Junction', region:'CO' };
const toolsStore = { async save(){}, async attach(_, events){ return events; } };

function event(id, fields = {}){
  return { slug:'test-link', clickId:'test-visit-' + id, clickedAt:new Date(start).toISOString(),
    destination:'https://danielshort.me/analytics#projects', country:'US', locationSchema:2, ...fields };
}

function keyFor(e, name = table){
  return createHash('sha256').update(name + '\0' + e.slug + '\0' + e.clickId).digest('hex');
}

function ends(e){ return Math.floor(Date.parse(e.clickedAt) / 1000) + LOCATION_LIFETIME; }
function json(body){ return { ok:true, json:async () => body }; }
function fixture(options = {}, oldStore = toolsStore){
  const rows = new Map(), requests = [], audiences = [];
  const local = { now:start, respond:null };
  const router = createLocationRouter(oldStore, {
    clock:() => local.now, enabled:() => true,
    token:async ({ audience }) => { audiences.push(audience); return 'fixture-credential'; },
    request:async (url, config) => {
      assert.equal(url,service);
      assert.equal(config.method,'POST');
      assert.equal(config.headers.authorization,'Bearer fixture-credential');
      assert.equal(config.headers['content-type'],'application/json');
      assert.equal(config.redirect,'error');
      assert.equal(config.cache,'no-store');
      const payload = JSON.parse(config.body);
      requests.push(payload);
      if (local.respond) return local.respond(payload,config.signal);
      if (payload.op === 'put') {
        const { op, ...row } = payload;
        rows.set(row.key,row);
        return json({ ok:true });
      }
      const locations = payload.keys.map(key => rows.get(key)).filter(Boolean);
      return json({ ok:true, locations });
    },
    ...options
  });
  return { router, local, requests, rows, audiences };
}

test('writes a stable hashed key, validated fields and the original visit expiry under the dedicated audience', async () => {
  const f = fixture(), e = event(1);
  const sensitive = { ...good, country:'US', ip:'192.0.2.1', longitude:22, jobId:'job-fixture' };
  await f.router.save(table,e,sensitive);
  f.local.now += 60000;
  await f.router.save(table,e,sensitive);
  const expected = { op:'put', key:keyFor(e), expiresAt:ends(e), ...good };
  assert.deepEqual(f.requests,[expected, expected]);
  assert.deepEqual(f.audiences,[service,service]);
  await f.router.save('different-table',e,{ city:'<unsafe>', region:'CO' });
  assert.deepEqual(f.requests.at(-1),{ ...expected, key:keyFor(e,'different-table'), city:'' });
  await f.router.save(table,event(2),{ city:'Trois-Rivières', region:'bad!' });
  assert.deepEqual(f.requests.at(-1),{ op:'put', key:keyFor(event(2)), expiresAt:ends(e), city:'Trois-Rivières', region:'' });
  await f.router.save(table,e,{ city:'191.2.2.1', region:'bad!' });
  await f.router.save(table,e,{ city:'Invalid city 192.0.2.1', region:'' });
  await f.router.save(table,e,{ city:'Grand Junction 81501', region:'' });
  f.local.now += 7 * 86400000;
  await f.router.save(table,e,sensitive);
  assert.equal(f.requests.length,4);
  assert.deepEqual((await f.router.attach(table,[e]))[0],{ ...e, ...good });
  assert.deepEqual(f.requests.at(-1),{ op:'read', keys:[keyFor(e)] });
});

test('recent eligible visits are deduplicated into bounded batches and detailed results retain their order', async () => {
  const f = fixture();
  const eligible = Array.from({ length:125 },(_,i) => event(i));
  for (const e of eligible) f.rows.set(keyFor(e),{ key:keyFor(e), expiresAt:ends(e), ...good });
  const ineligible = [
    event('external',{ destination:'https://example.com/analytics' }), event('other',{ destination:'https://danielshort.me/wrong' }),
    event('expired',{ clickedAt:new Date(start - LOCATION_LIFETIME * 1000).toISOString() }),
    event('future',{ clickedAt:new Date(start + 1000).toISOString() }), event('invalid',{ clickedAt:'invalid' }),
    event('country',{ country:'' }), event('invalid-country',{ country:['US'] }), event('empty',{ clickId:'' })
  ];
  const all = [...eligible.slice(0,2), ...ineligible, ...eligible.slice(2), {...eligible[0]}];
  const actual = await f.router.attach(table,all);
  assert.deepEqual(f.requests.map(q => q.keys.length),[...Array(15).fill(8),5]);
  assert.deepEqual(f.requests.flatMap(q => q.keys),eligible.map(e => keyFor(e)));
  assert.deepEqual(f.audiences,[service]);
  assert.deepEqual(actual,all.map(e => ineligible.includes(e) ? e : { ...e, ...good }));
  const noRequests = fixture();
  for (const e of ineligible) await noRequests.router.save(table,e,good);
  assert.deepEqual(await noRequests.router.attach(table,ineligible),ineligible);
  assert.equal(noRequests.audiences.length,0);
});

test('slow or failed batches leave completed batches available with at most three concurrent requests for the whole page', async () => {
  const f = fixture({ readTimeout:250 });
  const events = Array.from({ length:50 },(_,i) => event(i));
  const byKey = new Map(events.map(e => [keyFor(e),e]));
  let active = 0, peak = 0;
  const pending = [];
  f.local.respond = (payload,signal) => new Promise((resolve,reject) => {
    active++;
    peak = Math.max(peak,active);
    let settled = false;
    const finish = completed => {
      if (settled) return;
      settled = true;
      active--;
      signal.removeEventListener('abort',abort);
      if (!completed) return reject(Error('unavailable'));
      resolve(json({ ok:true, locations:payload.keys.map(key => ({ key, expiresAt:ends(byKey.get(key)), ...good })) }));
    };
    const abort = () => finish(false);
    signal.addEventListener('abort',abort,{ once:true });
    pending.push({ keys:payload.keys, finish });
  });
  const read = f.router.attach(table,events);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(pending.length,3);
  pending[1].finish(false);
  pending[0].finish(true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(pending.length,4);
  for (let i = 3; i < 7; i++) {
    pending[i].finish(true);
    await new Promise(resolve => setImmediate(resolve));
  }
  const result = await read;
  const missed = new Set([...pending[1].keys,...pending[2].keys]);
  assert.equal(peak,3);
  assert.equal(active,0);
  assert.equal(result.filter(e => e.city).length,34);
  assert.deepEqual(result,events.map(e => missed.has(keyFor(e)) ? e : { ...e, ...good }));
});

test('a service response can enrich only the requested visit at its exact expiry with whitelisted fields', async () => {
  const f = fixture();
  const events = Array.from({ length:5 },(_,i) => event(i));
  const [a,b,c,d] = events;
  const row = (e, fields = {}) => ({ key:keyFor(e), expiresAt:ends(e), ...good, ...fields });
  f.local.respond = () => json({ ok:true, locations:[
    row(a,{ city:'L’Haÿ-les-Roses', region:'', rawIp:'192.0.2.1', postalCode:'12345', job:'other job' }),
    row(b,{ expiresAt:ends(b) + 1 }), row(c,{ expiresAt:String(ends(c)) }),
    row(d,{ city:'<script>', region:'invalid' }), row(event('not requested'))
  ] });
  const results = await f.router.attach(table,events);
  assert.deepEqual(results,[{ ...a, city:'L’Haÿ-les-Roses', region:'' }, ...events.slice(1)]);
  f.local.respond = () => json({ ok:true, locations:[row(a),row(a)] });
  assert.deepEqual(await f.router.attach(table,[a]),[a]);
  f.local.respond = () => json({ ok:false, locations:[row(a)] });
  assert.deepEqual(await f.router.attach(table,[a]),[a]);
});

test('unchecked provider retention, retried writes and elapsed time during the request cannot extend the thirty days', async () => {
  const f = fixture(), e = event('retained');
  const expiryMs = ends(e) * 1000;
  await f.router.save(table,e,good);
  f.local.now = expiryMs - 1;
  assert.deepEqual(await f.router.attach(table,[e]),[{ ...e, ...good }]);
  f.local.now = expiryMs;
  assert.deepEqual(await f.router.attach(table,[e]),[e]);
  f.local.now -= 5000;
  await f.router.save(table,e,good);
  assert.deepEqual(await f.router.attach(table,[e]),[e]);
  assert.equal(f.rows.size,1);
  assert.equal(f.requests.length,2);
  assert.equal(f.audiences.length,2);

  let clock = expiryMs - 1000;
  const duringAuth = fixture({ clock:() => clock, token:async () => { clock = expiryMs; return 'fixture-credential'; } });
  assert.deepEqual(await duringAuth.router.attach(table,[e]),[e]);
  assert.equal(duringAuth.requests.length,0);
  clock -= 1000;
  const saveAuth = fixture({ clock:() => clock, token:async () => { clock = expiryMs; return 'fixture-credential'; } });
  await saveAuth.router.save(table,e,good);
  assert.equal(saveAuth.requests.length,0);
  const duringRead = fixture();
  duringRead.local.now = expiryMs - 1;
  duringRead.local.respond = () => {
    duringRead.local.now = expiryMs;
    return json({ ok:true, locations:[{ key:keyFor(e), expiresAt:ends(e), ...good }] });
  };
  assert.deepEqual(await duringRead.router.attach(table,[e]),[e]);
});

test('credential, network, conflicting write, and timeout failures preserve the underlying visit', async () => {
  const e = event('timeout');
  for (const token of [async () => null, async () => { throw Error('unavailable'); }]) {
    const f = fixture({ token });
    await f.router.save(table,e,good);
    assert.deepEqual(await f.router.attach(table,[e]),[e]);
    assert.equal(f.requests.length,0);
  }
  const f = fixture();
  for (const respond of [() => ({ ok:false, status:409 }), () => Promise.reject(Error('offline')), () => json(null)]) {
    f.local.respond = respond;
    await f.router.save(table,e,good);
    assert.deepEqual(await f.router.attach(table,[e]),[e]);
  }
  let finishToken;
  const late = fixture({ writeTimeout:12, token:() => new Promise(resolve => { finishToken = resolve; }) });
  await late.router.save(table,e,good);
  finishToken('fixture-credential');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(late.requests.length,0);
  let captured, finishRequest;
  const hung = fixture({ readTimeout:12 });
  hung.local.respond = (_,signal) => {
    captured = signal;
    return new Promise(resolve => { finishRequest = resolve; });
  };
  assert.deepEqual(await hung.router.attach(table,[e]),[e]);
  assert.equal(captured.aborted,true);
  finishRequest(json({ ok:true, locations:[{ key:keyFor(e), expiresAt:ends(e), ...good }] }));
  await new Promise(resolve => setImmediate(resolve));
});

test('old Tools locations remain readable during the change and disabled Blob mode never contacts the provider', async () => {
  const old = event('old',{ locationSchema:1 }), current = event('new'), legacy = event('legacy',{ locationSchema:undefined });
  const writes = [], reads = [];
  const tools = { async save(_,e){ writes.push(e); }, async attach(_,events){
    reads.push(events);
    return events.map(e => e.locationSchema === 1 ? { ...e, city:'Existing city' } : e);
  } };
  let enabled = false;
  const f = fixture({ enabled:() => enabled },tools);
  assert.equal(f.router.schemaVersion(),1);
  await f.router.save(table,old,good);
  await f.router.save(table,current,good);
  assert.deepEqual(writes,[old]);
  assert.deepEqual(await f.router.attach(table,[current,legacy,old]),[current,legacy,{ ...old, city:'Existing city' }]);
  assert.deepEqual(f.requests,[]);
  enabled = true;
  assert.equal(f.router.schemaVersion(),2);
  await f.router.save(table,current,good);
  assert.deepEqual(await f.router.attach(table,[current,legacy,old]),[{ ...current, ...good },legacy,{ ...old, city:'Existing city' }]);
  assert.deepEqual(reads.at(-1),[legacy,old]);
});

test('the final asynchronous merge and serialization both enforce the expiry without modifying pre-schema visits', async t => {
  const e = event('window'), older = event('older',{ locationSchema:1 }), legacy = event('legacy',{ locationSchema:undefined });
  const cutoff = ends(e) * 1000;
  let clock = cutoff - 1;
  t.mock.method(Date,'now',() => clock);
  let past = true;
  const source = { getClickBaseline:async () => null, async readClickHistoryChunk({ beforeId }){
    if (!beforeId) return { items:[{ ...e, ...good },{ ...older, ...good },{ ...legacy, ...good }], more:true };
    if (past) clock = cutoff;
    return { items:[], more:false };
  } };
  const link = { slug:e.slug, clicks:3 };
  const result = await readClickHistory('link',[link],{},source);
  assert.equal(result.clicks[0].city,undefined);
  assert.equal(result.clicks[1].region,undefined);
  assert.equal(result.clicks[2].city,good.city);
  clock = cutoff - 1;
  past = false;
  const before = await readClickHistory('link',[link],{},source);
  assert.equal(before.clicks[0].city,good.city);
  clock = cutoff;
  const wire = JSON.parse(JSON.stringify(before));
  assert.equal(wire.clicks[0].city,undefined);
  assert.equal(wire.clicks[1].region,undefined);
  assert.equal(wire.clicks[2].region,good.region);
  for (const row of wire.clicks) {
    assert.equal(row.locationSchema,undefined);
    assert.equal(row.expiresAt,undefined);
  }
});

test('real redirect and protected click history share no persistent consent marker, do not enrich metrics and honor browser signals', async () => {
  let f;
  const site = createFixture(tools => {
    f = fixture({ clock:Date.now },tools);
    return f.router;
  });
  const consent = response();
  await site.redirect({ method:'POST', url:'/go/_location', body:'choice=allow', headers:{
    host:'dshort.me', origin:'https://dshort.me', 'content-type':'application/x-www-form-urlencoded' } },consent);
  const cookie = consent.headers['set-cookie'].split(';')[0];
  async function visit(slug, headers = {}, channel = 'link'){
    const res = response();
    await site.redirect({ method:'GET', url:'/' + slug + (channel === 'qr' ? '?__qr=1' : ''),
      headers:{ host:'dshort.me', ...geoHeaders, ...headers } },res);
    assert.equal(res.statusCode,channel === 'qr' ? 302 : 301);
    assert.equal(res.headers.location,site.links.get(slug).destination);
    return site.visits.at(-1);
  }
  const ordinary = await visit('analytics');
  const allowed = await visit('analytics',{ cookie },'qr');
  await visit('analytics',{ cookie, dnt:'1' });
  await visit('analytics',{ cookie, 'sec-gpc':'1' });
  await visit('analytics',{ cookie, purpose:'prefetch' });
  await visit('external',{ cookie });
  assert.deepEqual(f.requests,[{ op:'put', key:keyFor(allowed), expiresAt:ends(allowed), ...good }]);
  assert.equal(site.details.size,0);
  assert.equal(site.links.get('analytics').clicks,5);
  assert.equal(site.links.get('external').clicks,1);
  for (const row of site.visits) {
    assert.deepEqual(Object.keys(row).sort(),Object.keys(ordinary).sort());
    assert.equal(row.locationSchema,2);
    assert.equal(row.city,undefined);
    assert.equal(row.region,undefined);
    assert(!JSON.stringify(row).includes('192.0.2.4'));
  }
  async function history(token){
    const res = response();
    await site.history({ method:'GET', url:'/api/short-links/clicks/analytics', query:{ slug:['analytics'] },
      headers:{ host:'www.danielshort.me', ...(token ? { 'x-admin-token':token } : {}) } },res);
    return { status:res.statusCode, body:JSON.parse(res.body) };
  }
  assert.equal((await history()).status,401);
  await site.store.readClickHistoryChunk({ slug:'analytics', beforeId:'z', limit:10, metricsOnly:true });
  assert.equal(f.requests.length,1);
  const result = await history(process.env.SHORTLINKS_ADMIN_TOKEN);
  assert.equal(result.status,200);
  assert.equal(result.body.clicks.length,5);
  assert.equal(result.body.clicks.filter(row => row.city || row.region).length,1);
  assert.equal(result.body.clicks.find(row => row.clickId === allowed.clickId).city,'Grand Junction');
  assert.equal(result.body.clicks.find(row => row.clickId === allowed.clickId).channel,'qr');
  assert.equal(f.requests.length,2);
  assert.equal(f.requests[1].keys.length,5);
  f.local.respond = () => ({ ok:false, status:503 });
  const failedOptional = await visit('analytics',{ cookie });
  assert.equal(site.links.get('analytics').clicks,6);
  assert.equal(site.visits.filter(row => row.clickId === failedOptional.clickId).length,1);
});
