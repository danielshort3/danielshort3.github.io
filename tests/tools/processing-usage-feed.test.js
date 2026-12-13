'use strict';

const assert = require('node:assert/strict');
const { createHmac } = require('node:crypto');
const { test } = require('node:test');
const { createProcessingUsageHandler } = require('../../api/_lib/tools-endpoints/processing-usage');
const tools = require('../../api/tools/[...slug]');

const URL = '/api/tools/processing-usage';
const SECRET = '0123456789abcdef'.repeat(4);
const TIME = '1800000000';
const NONCE = '0123456789abcdef'.repeat(2);
const USAGE = {
  checkedAt: '2027-01-15T08:00:00.000Z',
  rows: [{ day: '2027-01-15', project: 'ask-daniel', home: 12, aws: { busy: 3, timeout: 1 } }]
};
const ENV = { VERCEL_ENV: 'production', PROCESSING_USAGE_FEED_SECRET: SECRET };

function headers(time = TIME, nonce = NONCE, path = URL, version = '1') {
  const input = ['home-usage-v' + version, 'GET', path, time, nonce].join('\n');
  return {
    ...(version === '1' ? {} : { 'x-usage-version': version }),
    'x-usage-time': time,
    'x-usage-nonce': nonce,
    'x-usage-signature': createHmac('sha256', SECRET).update(input).digest('hex')
  };
}

function handler(options = {}) {
  return createProcessingUsageHandler({ env: ENV, now: () => Number(TIME) * 1000, readUsage: () => USAGE, ...options });
}

async function call(handle, overrides = {}) {
  const res = {
    headers: {},
    setHeader(key, value) { this.headers[key] = value; },
    end(body) { this.body = body; }
  };
  await handle({ method: 'GET', url: URL, headers: headers(), ...overrides }, res);
  assert.equal(res.headers['Cache-Control'], 'no-store');
  if (res.statusCode !== 200) assert.equal(res.headers['X-Usage-Signature'], undefined);
  return res;
}

test('single-segment Tools route accepts only the usage feed path and rejects unsigned access', async () => {
  for (const query of [{}, { slug: 'processing-usage' }, { slug: ['processing-usage'] }]) {
    assert.equal((await call(tools, { headers: {}, query })).statusCode, 401);
    assert.equal((await call(handler(), { query })).statusCode, 200);
  }
  assert.equal((await call(tools, { url: URL + '/stop' })).statusCode, 404);
  for (const method of ['HEAD', 'POST', 'OPTIONS', 'PUT', 'DELETE']) {
    const res = await call(tools, { method });
    assert.equal(res.statusCode, 405);
    assert.equal(res.headers.Allow, 'GET');
  }
});

test('Windows test vector signs the exact UTC aggregate response with the request nonce', async () => {
  assert.equal(headers()['x-usage-signature'], 'e93fc74a43777404efad1fca98fffc0a26f390bd9790a6ade4d4640b63e81b92');
  const feed = handler();
  const result = await call(feed, { headers: { ...headers(), 'content-length': '0' } });
  assert.equal(result.statusCode, 200);
  assert.equal(result.headers['Content-Type'], 'application/json; charset=utf-8');
  assert.equal(result.body, JSON.stringify(USAGE));
  assert.equal(result.headers['X-Usage-Signature'], 'd17700aec909aef49641f86aaf95bf692656f3507d576016b2567956498d133c');
  const other = await call(feed, { headers: headers(TIME, 'a'.repeat(32)) });
  assert.notEqual(result.headers['X-Usage-Signature'], other.headers['X-Usage-Signature']);
});

test('browser credentials, wrong keys, malformed headers and excessive clock drift never query usage', async () => {
  let reads = 0;
  const readUsage = () => { reads++; return USAGE; };
  for (const env of [
    { ...ENV, VERCEL_ENV: 'preview' }, { VERCEL_ENV: 'production' },
    { ...ENV, PROCESSING_USAGE_FEED_SECRET: SECRET.toUpperCase() },
    { ...ENV, PROCESSING_USAGE_FEED_SECRET: '0'.repeat(64) }
  ]) {
    assert.equal((await call(handler({ env, readUsage }))).statusCode, 401);
  }
  const feed = handler({ readUsage });
  const signed = headers();
  for (const invalid of [
    { cookie: 'session=test', authorization: 'Bearer example' }, headers(TIME, NONCE, '/api/tools/aws-status'),
    headers('1800000061'), headers('1799999939'), headers('01800000000'), headers(TIME, NONCE.toUpperCase()),
    headers(TIME, 'a'.repeat(31)), { ...signed, 'x-usage-time': [TIME] },
    { ...signed, 'x-usage-nonce': [NONCE] }, { ...signed, 'x-usage-signature': [signed['x-usage-signature']] },
    { ...signed, 'x-usage-signature': signed['x-usage-signature'].toUpperCase() }, { ...signed, 'x-usage-signature': 'bad' }
  ]) {
    assert.equal((await call(feed, { headers: invalid })).statusCode, 401);
  }
  assert.equal(reads, 0);
  assert.equal((await call(feed)).statusCode, 200);
});

test('routing metadata and extra inputs cannot alter the fixed read or the signed result', async () => {
  for (const overrides of [
    { url: '/api/tools/[...slug]?slug=processing-usage', query: { slug: 'processing-usage' }, body: {} },
    { url: URL + '?slug=processing-usage', query: { slug: ['processing-usage'] }, body: Buffer.alloc(0) },
    { url: URL + '?action=stop', query: { action: 'stop' }, body: { project: 'archive', action: 'stop' } },
    { headers: { ...headers(), 'transfer-encoding': 'chunked' } }
  ]) {
    const feed = handler({ readUsage: (...args) => {
      assert.deepEqual(args, []);
      return USAGE;
    } });
    const result = await call(feed, overrides);
    assert.equal(result.statusCode, 200);
    assert.deepEqual(JSON.parse(result.body), USAGE);
  }
  assert.equal((await call(tools, { query: { slug: ['processing-usage', 'stop'] } })).statusCode, 404);
});

test('replays are blocked before awaiting I/O through both ends of the clock window', async () => {
  let seconds = Number(TIME) - 60;
  let count = 0;
  const feed = handler({ now: () => seconds * 1000, readUsage: async () => { count++; return USAGE; } });
  const first = call(feed);
  assert.equal((await call(feed)).statusCode, 401);
  assert.equal((await first).statusCode, 200);
  seconds += 120;
  assert.equal((await call(feed)).statusCode, 401);
  assert.equal(count, 1);
  assert.equal((await call(feed, { headers: headers(TIME, 'f'.repeat(32)) })).statusCode, 200);
  seconds++;
  assert.equal((await call(feed)).statusCode, 401);
  assert.equal((await call(feed, { headers: headers(String(seconds)) })).statusCode, 200);
});

test('empty usage is a signed result while an unavailable read is an unsigned generic error', async () => {
  const empty = { ...USAGE, rows: [] };
  const res = await call(handler({ readUsage: () => empty }));
  assert.equal(res.statusCode, 200);
  assert.deepEqual(JSON.parse(res.body), empty);
  for (const readUsage of [() => null, async () => { throw new Error('private reason'); }]) {
    const error = await call(handler({ readUsage }));
    assert.equal(error.statusCode, 503);
    assert.deepEqual(JSON.parse(error.body), { ok: false });
  }
});

test('v2 requires the explicit version and a matching signature, with no v1 downgrade', async t => {
  const report = { checkedAt: USAGE.checkedAt, rows: [], hours: [], events: [] };
  const readReport = t.mock.fn(() => report);
  const readUsage = t.mock.fn(() => USAGE);
  const feed = handler({ readUsage, readReport });
  const signed = headers(TIME, NONCE, URL, '2');
  assert.equal(signed['x-usage-signature'], '8264333a31683cfc5a44560c70a4a8301cb1a2c6d6aa7c26bbb6dec029b40993');
  for (const invalid of [
    { ...signed, 'x-usage-version': undefined }, { ...headers(), 'x-usage-version': '2' },
    { ...signed, 'x-usage-version': ['2'] }, { ...headers(), 'x-usage-version': '3' },
    { ...headers(), 'x-usage-version': '2, 1' }
  ]) assert.equal((await call(feed, { headers: invalid })).statusCode, 401);
  assert.equal(readReport.mock.callCount(), 0);
  assert.equal(readUsage.mock.callCount(), 0);
  const res = await call(feed, { headers: signed, query: { slug: 'processing-usage' } });
  assert.equal(res.statusCode, 200);
  assert.equal(res.body, JSON.stringify(report));
  assert.equal(res.headers['X-Usage-Signature'], 'c6108cc2d328473812f2bf864c0853b9fd88926f87b4698f4fd1b9cef7127ad3');
  assert.equal((await call(feed, { headers: signed })).statusCode, 401);
  assert.equal(readReport.mock.callCount(), 1);
  assert.deepEqual(readReport.mock.calls[0].arguments, []);
  assert.equal(readUsage.mock.callCount(), 0);
  const daily = await call(feed, { headers: headers(TIME, 'd'.repeat(32)), query: { version: '2' } });
  assert.deepEqual(JSON.parse(daily.body), USAGE);
  assert.equal(readReport.mock.callCount(), 1);
  assert.equal(readUsage.mock.callCount(), 1);
});

test('unavailable or oversized v2 data fails closed without a signature or a partial response', async t => {
  const readUsage = t.mock.fn(() => USAGE);
  for (const readReport of [() => null, () => { throw Error('private'); }, () => ({ payload: 'x'.repeat(512 * 1024) })]) {
    const result = await call(handler({ readReport, readUsage }), { headers: headers(TIME, NONCE, URL, '2') });
    assert.equal(result.statusCode, 503);
    assert.deepEqual(JSON.parse(result.body), { ok: false });
  }
  assert.equal(readUsage.mock.callCount(), 0);
});
