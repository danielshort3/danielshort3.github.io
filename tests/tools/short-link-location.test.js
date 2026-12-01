'use strict';

const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const Module = require('node:module');
const { createRequire } = Module;
const path = require('node:path');
const commands = require('@aws-sdk/lib-dynamodb');
const { DescribeTimeToLiveCommand } = require('@aws-sdk/client-dynamodb');
const { createLocationStore } = require('../../api/_lib/short-link-locations');
const { LOCATION_LIFETIME, networkLocation } = require('../../api/_lib/short-link-location-consent');

function loadWith(relative, mocks){
  const filename = path.resolve(__dirname, '../..', relative);
  const mod = new Module(filename, module);
  const nativeRequire = createRequire(filename);
  mod.filename = filename;
  mod.require = name => Object.hasOwn(mocks, name) ? mocks[name] : nativeRequire(name);
  mod._compile(readFileSync(filename, 'utf8'), filename);
  return mod.exports;
}

function response(){
  return {
    statusCode: 0, headers: {}, body: '',
    setHeader(name, value){ this.headers[name.toLowerCase()] = value; },
    end(value){ this.body = value || ''; }
  };
}

function createFixture(wrapLocation = store => store){
  Object.assign(process.env, {
    SHORTLINKS_ADMIN_TOKEN: 'local-location-fixture', VERCEL: '1', SHORTLINKS_AWS_REGION: 'us-east-2',
    SHORTLINKS_DDB_TABLE: 'fixture-links', SHORTLINKS_DDB_CLICKS_TABLE: 'fixture-clicks'
  });
  const links = new Map();
  for (const [id, target] of Object.entries({
    personal: 'https://www.danielshort.me/?source=resume#projects',
    tourism: 'https://danielshort.me/tourism?source=resume#projects',
    analytics: 'https://danielshort.me/analytics?source=resume#projects',
    science: 'https://danielshort.me/data-science?source=resume#projects',
    external: 'https://outside.example/intro?source=resume#section'
  })) links.set(id, { slug: id, destination: target, clicks: 0, permanent: true });
  const visits = [];
  const details = new Map();
  const reads = [];
  const ddb = { now: Date.now(), status: 'ENABLED', ttl: 'ttl', failBatch: false };
  const tempDb = { async send(cmd){
    const q = cmd.input;
    if (cmd instanceof DescribeTimeToLiveCommand) {
      return { TimeToLiveDescription: { TimeToLiveStatus: ddb.status, AttributeName: ddb.ttl } };
    }
    if (cmd instanceof commands.PutCommand) {
      details.set(q.Item.pk, q.Item);
      return {};
    }
    if (cmd instanceof commands.BatchGetCommand) {
      if (ddb.failBatch) throw Object.assign(new Error('Fixture read permission'), { name: 'AccessDeniedException' });
      return { Responses: { temporary: q.RequestItems.temporary.Keys.map(key => details.get(key.pk)).filter(Boolean) } };
    }
    if (cmd instanceof commands.GetCommand) return { Item: details.get(q.Key.pk) };
    throw Error('Unexpected expiring table command');
  } };
  const locationStore = wrapLocation(createLocationStore(() => ({ client: tempDb, tableName: 'temporary', ttlAttribute: 'ttl' }), () => ddb.now));
  const permanentDb = { async send(cmd){
    const q = cmd.input;
    if (cmd instanceof commands.TransactWriteCommand) {
      visits.push(q.TransactItems[1].Put.Item);
      const link = links.get(q.TransactItems[0].Update.Key.slug);
      link.clicks++;
      return {};
    }
    if (cmd instanceof commands.QueryCommand) {
      reads.push(q);
      const values = q.ExpressionAttributeValues;
      const hits = visits.filter(v => v.slug === values[':slug'] && (!values[':id'] || v.clickId < values[':id']))
        .sort((a, b) => b.clickId.localeCompare(a.clickId));
      return { Items: hits.slice(0, q.Limit) };
    }
    if (cmd instanceof commands.GetCommand) return {};
    throw Error('Unexpected permanent table command');
  } };
  const store = loadWith('api/_lib/short-links-store.js', {
    './aws-credentials': { resolveAwsCredentials: () => ({ cacheKey: 'fixture', credentials: {} }) },
    './short-link-locations': { locationStore },
    '@aws-sdk/lib-dynamodb': { ...commands, DynamoDBDocumentClient: { from: () => permanentDb } }
  });
  store.getLinkWithLegacyFallback = async slug => links.get(slug);
  const redirect = loadWith('api/go/[...slug].js', { '../_lib/short-links-store': store });
  const history = loadWith('api/_lib/short-links-endpoints/clicks.js', { '../short-links-store': store });
  return { store, links, visits, details, reads, ddb, redirect, history };
}

const geoHeaders = {
  'x-vercel-ip-country': 'US', 'x-vercel-ip-country-region': 'CO', 'x-vercel-ip-city': 'Grand%20Junction',
  'x-vercel-ip-latitude': '39.01', 'x-vercel-ip-longitude': '-108.5', 'x-vercel-ip-postal-code': '81501',
  'x-real-ip': '192.0.2.4', 'user-agent': 'fixture-only'
};

async function run(){
  const { store, links, visits, details, reads, ddb, redirect, history } = createFixture();
  // Store time follows the visit except in the explicit expiry fixtures below.
  ddb.now += 1000;
  async function visit(slug, headers = {}, method = 'GET', url = '/' + slug){
    const res = response();
    await redirect({ method, url, headers: { host: 'dshort.me', ...geoHeaders, ...headers } }, res);
    return res;
  }
  async function consent(choice, headers = {}){
    const res = response();
    await redirect({ method: 'POST', url: '/go/_location', body: 'choice=' + encodeURIComponent(choice), headers: {
      host: 'dshort.me', origin: 'https://dshort.me', 'content-type': 'application/x-www-form-urlencoded', ...headers
    } }, res);
    return res;
  }
  const settings = await visit('_location', {}, 'GET', '/go/_location');
  assert.equal(settings.statusCode, 200);
  assert.match(settings.body, /Off for this browser/);
  assert.equal(settings.headers['set-cookie'], undefined);
  assert.equal((await consent('allow', { origin: 'https://www.danielshort.me' })).statusCode, 403);
  assert.equal((await consent('allow', { origin: '' })).statusCode, 403);
  assert.equal((await consent('allow', { host: 'www.danielshort.me' })).statusCode, 404);
  assert.equal((await consent('allow', { 'sec-fetch-site': 'cross-site' })).statusCode, 403);
  assert.equal((await consent('other')).statusCode, 400);
  const denied = await consent('off');
  assert.match(denied.headers['set-cookie'], /Max-Age=0$/);
  assert.equal(visits.length, 0);
  assert.equal((await visit('personal')).headers.location, links.get('personal').destination);
  assert.equal(details.size, 0);
  assert.equal(visits[0].country, 'US');
  const allowed = await consent('allow');
  assert.equal(allowed.statusCode, 303);
  assert.equal(allowed.headers.location, '/go/_location');
  assert.match(allowed.headers['set-cookie'], /Domain=dshort.me; Path=\/; Secure; HttpOnly; SameSite=Lax; Max-Age=/);
  const cookie = allowed.headers['set-cookie'].split(';')[0];
  assert.equal((await consent('allow')).headers['set-cookie'].split(';')[0], cookie, 'same-day choices carry no unique visitor id');
  const expectedFields = Object.keys(visits[0]);
  for (const slug of ['personal', 'tourism', 'analytics', 'science']) {
    for (const qr of [false, true]) {
      const record = await visit(slug, { host: qr ? 'www.dshort.me' : 'dshort.me', cookie }, 'GET',
        '/' + slug + '?keep=one&keep=two' + (qr ? '&__qr=1' : ''));
      assert.equal(record.statusCode, qr ? 302 : 301);
      assert.equal(record.headers.location, links.get(slug).destination.replace('#', '&keep=one&keep=two#'));
      assert.equal(record.headers['set-cookie'], undefined);
      assert.equal(visits.at(-1).channel, qr ? 'qr' : 'link');
      assert.deepEqual(Object.keys(visits.at(-1)), expectedFields, 'indefinite rows never reveal consent');
    }
  }
  assert.equal(details.size, 8);
  for (const row of details.values()) {
    assert.deepEqual(Object.keys(row).sort(), ['city', 'pk', 'region', 'sk', 'ttl']);
    assert.equal(row.city, 'Grand Junction');
    assert.equal(row.region, 'CO');
    assert.equal(typeof row.ttl, 'number');
    assert.match(row.pk, /^SHORTLINK_LOCATION#[a-f0-9]{64}$/);
  }
  const noLocationHeaders = [
    { cookie: cookie.slice(0, -2) + 'xx' }, { cookie: cookie + '; ' + cookie }, { dnt: '1' }, { 'sec-gpc': '1' },
    { 'x-vercel-ip-country': '' }, { 'x-vercel-ip-city': '%z', 'x-vercel-ip-country-region': 'A!@' },
    { purpose: 'prefetch' }, { 'sec-fetch-dest': 'iframe' }, { 'sec-fetch-mode': 'cors' },
    { cookie: denied.headers['set-cookie'].split(';')[0] }, { host: 'www.danielshort.me' }
  ];
  for (const headers of noLocationHeaders) await visit('personal', { cookie, ...headers });
  await visit('external', { cookie });
  await visit('analytics', { cookie }, 'HEAD');
  assert.equal(details.size, 8);
  assert.equal((await consent('allow', { 'sec-gpc': '1' })).headers['set-cookie'].split(';')[0], denied.headers['set-cookie'].split(';')[0]);
  assert.match((await visit('_location', { cookie, dnt: 'yes' }, 'GET', '/go/_location')).headers['set-cookie'], /Max-Age=0/);
  assert.equal((await visit('_location', { cookie }, 'GET', '/go/_location')).body.includes('On for this browser'), true);
  const now = Math.floor(Date.now() / 1000);
  const req = { method: 'GET', headers: { host: 'dshort.me', ...geoHeaders, cookie } };
  const target = links.get('personal').destination;
  const expires = Number(cookie.match(/v1\.(\d+)\./)[1]);
  assert(networkLocation(req, target, 'US', expires - 1));
  assert.equal(networkLocation(req, target, 'US', expires), null);
  assert.equal(networkLocation(req, target, 'US', now - LOCATION_LIFETIME), null);
  for (const url of ['https://www.danielshort.me/go/other', 'https://danielshort.me/analytics-other',
    'http://danielshort.me/analytics', 'https://danielshort.me:444/tourism', 'https://user@danielshort.me/analytics',
    'https://danielshort.me.example/analytics', 'https://professional-private.vercel.app/analytics']) {
    assert.equal(networkLocation(req, url, 'US'), null, url);
  }
  const partial = networkLocation({ ...req, headers: { ...req.headers, 'x-vercel-ip-city': '%x' } }, target, 'US');
  assert.deepEqual(partial, { city: '', region: 'CO' });
  const countBefore = details.size;
  delete process.env.VERCEL;
  await visit('personal', { cookie });
  assert.equal(details.size, countBefore);
  process.env.VERCEL = '1';
  ddb.now += 61000;
  ddb.status = 'DISABLED';
  await visit('tourism', { cookie });
  assert.equal(details.size, countBefore, 'optional data fails closed without active expiry');
  ddb.now += 61000;
  ddb.status = 'ENABLED';
  ddb.ttl = 'wrong_attribute';
  await visit('tourism', { cookie });
  assert.equal(details.size, countBefore, 'expiry must be configured on the expected attribute');
  const historyRequest = async token => {
    const res = response();
    await history({ method: 'GET', url: '/api/short-links/clicks/analytics', query: { slug: ['analytics'] },
      headers: { host: 'www.danielshort.me', ...(token ? { 'x-admin-token': token } : {}) } }, res);
    return { status: res.statusCode, data: JSON.parse(res.body) };
  };
  assert.equal((await historyRequest(null)).status, 401);
  const admin = process.env.SHORTLINKS_ADMIN_TOKEN;
  ddb.failBatch = true;
  const before = await historyRequest(admin);
  assert.equal(before.status, 200);
  assert.equal(before.data.clicks.length, 2);
  assert(before.data.clicks.every(v => v.region === 'CO' && v.city === 'Grand Junction' && v.country === 'US'));
  const legacy = { slug: 'analytics', clickId: '2000-01-01T00:00:00.000Z#legacy', clickedAt: '2000-01-01T00:00:00.000Z', city: 'Historical', region: 'AZ', country: 'US' };
  visits.push(legacy);
  ddb.now = (Math.max(...[...details.values()].map(item => item.ttl))) * 1000;
  const after = await historyRequest(admin);
  assert.equal(after.data.clicks.length, 3);
  assert(after.data.clicks.filter(v => v.clickId !== legacy.clickId).every(v => !v.city && !v.region && v.country === 'US'));
  assert.equal(after.data.clicks.find(v => v.clickId === legacy.clickId).city, 'Historical');
  assert.equal(details.size, 8, 'expired fields stay hidden even if physical deletion is delayed');
  await store.readClickHistoryChunk({ slug: 'analytics', beforeId: 'z', inclusive: false, limit: 3, metricsOnly: true });
  assert.match(reads.at(-1).ProjectionExpression, /#metricChannel/);
  assert(!reads.at(-1).ProjectionExpression.includes('country'));
  assert.equal(reads.at(-1).ExpressionAttributeNames['#clickId'], 'clickId');
  assert(!JSON.stringify([...details.values(), ...visits]).includes('192.0.2.4'));
  console.log('Short-link location passed: consent, 4 destinations, link/QR, signals, expiry, TTL fallback, durable events and protected history.');
}

module.exports = { createFixture, geoHeaders, response };
if (require.main === module) run().catch(error => { console.error(error); process.exitCode = 1; });
