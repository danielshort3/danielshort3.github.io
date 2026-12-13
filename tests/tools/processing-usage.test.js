'use strict';

const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { test } = require('node:test');
const { QueryCommand, TransactWriteCommand } = require('@aws-sdk/lib-dynamodb');
const { PROJECTS, createUsageStore, readUsage, readReport, recordUsage } = require('../../api/_lib/processing-usage');

const TABLE = 'fixture-counters';
const DAILY = 'PROCESSING#DAILY#1';
const HOURLY = 'PROCESSING#HOURLY#1';
const EVENTS = 'PROCESSING#EVENT#1';
const HOUR = 3600000;
const DAY = 24 * HOUR;
const NOW = Date.parse('2026-03-01T00:00:00.500Z');
const EVENT = { project: 'shape', provider: 'home', eventId: 'private-request-id' };
const REASONS = ['direct', 'approved', 'aws-only', 'rollout', 'pilot', 'configuration', 'busy', 'disabled',
  'paused', 'stopped', 'unavailable', 'timeout', 'offline', 'invalid-response', 'connect-timeout',
  'first-token-timeout', 'circuit-open', 'insufficient-evidence', 'invalid-index'];

function fixture(send, now = () => NOW) {
  return createUsageStore(() => ({ tableName: TABLE, client: { send } }), now);
}

function canceled(...codes) {
  return Object.assign(new Error('private-storage-details'), {
    name: 'TransactionCanceledException',
    CancellationReasons: codes.map(Code => ({ Code }))
  });
}

test('one transaction commits receipt, daily and hourly totals and a short-lived event across UTC midnight', async t => {
  const warn = t.mock.method(console, 'warn', () => {});
  const writes = [];
  const receipts = new Set();
  let time = NOW;
  const store = fixture(async (command, options) => {
    writes.push({ command, options });
    const { pk } = command.input.TransactItems[0].Put.Item;
    if (receipts.has(pk)) throw canceled('ConditionalCheckFailed', 'None');
    receipts.add(pk);
  }, () => time);

  assert.equal(await store.recordUsage({ ...EVENT, account: 'private-account', prompt: 'private-prompt' }), true);
  const { command, options } = writes[0];
  assert(command instanceof TransactWriteCommand);
  assert(options.abortSignal instanceof AbortSignal);
  const ttl = Date.parse('2026-04-01T00:00:00Z') / 1000;
  const digest = createHash('sha256').update(EVENT.project + '\0' + EVENT.eventId).digest('hex');
  const id = digest.slice(0, 32);
  const expiry = Math.floor((NOW + DAY) / 1000);
  assert.deepEqual(command.input.TransactItems, [
    { Put: {
      TableName: TABLE, Item: { pk: 'PROCESSING#SEEN#' + digest, sk: '1', ttl },
      ConditionExpression: 'attribute_not_exists(pk)'
    } },
    { Update: {
      TableName: TABLE, Key: { pk: DAILY, sk: '2026-03-01#shape' },
      UpdateExpression: 'SET #ttl = :ttl ADD #bucket :one',
      ExpressionAttributeNames: { '#ttl': 'ttl', '#bucket': 'home' },
      ExpressionAttributeValues: { ':ttl': ttl, ':one': 1 }
    } },
    { Update: {
      TableName: TABLE, Key: { pk: HOURLY, sk: (NOW - 500) + '#shape' },
      UpdateExpression: 'SET #ttl = :ttl ADD #bucket :one',
      ExpressionAttributeNames: { '#ttl': 'ttl', '#bucket': 'home' },
      ExpressionAttributeValues: { ':ttl': expiry, ':one': 1 }
    } },
    { Put: {
      TableName: TABLE, Item: {
        pk: EVENTS, sk: NOW + '#' + id, ttl: expiry, id, at: NOW, project: 'shape', provider: 'home',
        reason: 'direct', status: 'ok', source: 'unknown', country: null, ms: null, pcMs: null, region: null, usd: null
      }
    } }
  ]);
  time = Date.parse('2026-03-02T00:00:00Z');
  assert.equal(await store.recordUsage({ ...EVENT, provider: 'aws', reason: 'busy' }), false);
  assert.equal(writes.length, 2, 'Duplicate receipts must not be retried');
  assert.equal(warn.mock.callCount(), 0);
  assert.equal(await store.recordUsage({ ...EVENT, project: 'archive' }), true);
  assert.equal(receipts.size, 2, 'The same opaque identifier is independent across projects');
  assert(!JSON.stringify(writes.map(({ command }) => command.input)).includes('private-'));
});

test('bad identifiers, unsupported projects and impossible routes never open the database', async () => {
  let connections = 0;
  const store = createUsageStore(() => { connections++; throw new Error('Unexpected connection'); });
  assert.equal(await store.recordUsage(), false);
  for (const overrides of [
    { eventId: undefined }, { eventId: '' }, { eventId: 1 }, { eventId: 'a'.repeat(513) },
    { project: 'system' }, { project: '__proto__' }, { provider: 'unknown' }, { reason: 'private-value' },
    { project: 'opencode', provider: 'aws' }, { project: 'watermark-remover', provider: 'aws' },
    { status: 'pending' }, { reason: 'failed', status: 'ok' }
  ]) assert.equal(await store.recordUsage({ ...EVENT, ...overrides }), false);
  assert.equal(connections, 0);
});

test('each PC project uses one counter and AWS increments retain their specific reason', async () => {
  const buckets = [];
  const store = fixture(async command => {
    const update = command.input.TransactItems[1].Update;
    buckets.push([update.Key.sk, update.ExpressionAttributeNames['#bucket']]);
  });
  assert.equal(new Set(PROJECTS).size, 11);
  for (const project of PROJECTS) {
    assert.equal(await store.recordUsage({ ...EVENT, project }), true);
    assert.deepEqual(buckets.pop(), ['2026-03-01#' + project, 'home']);
  }
  for (const reason of REASONS) {
    const project = reason === 'approved' ? 'file-transcriber' : 'ask-daniel';
    assert.equal(await store.recordUsage({ project, provider: 'aws', reason, eventId: 'fixture-' + reason }), true);
    assert.deepEqual(buckets.pop(), ['2026-03-01#' + project, 'aws_' + reason]);
  }
});

test('a transaction conflict retries the same write under one deadline and gives up after three attempts', async t => {
  const warn = t.mock.method(console, 'warn', () => {});
  const calls = [];
  const store = fixture(async (command, { abortSignal }) => {
    calls.push({ command, abortSignal });
    if (calls.length !== 3) throw canceled('None', 'TransactionConflict');
  });
  assert.equal(await store.recordUsage(EVENT), true);
  assert.equal(calls.length, 3);
  assert(calls.every(call => call.command === calls[0].command && call.abortSignal === calls[0].abortSignal));
  assert.equal(warn.mock.callCount(), 0);
  assert.equal(await store.recordUsage({ ...EVENT, eventId: 'private-another' }), false);
  assert.equal(calls.length, 6);
  assert.equal(warn.mock.callCount(), 1);
  assert(!JSON.stringify(warn.mock.calls[0].arguments).includes('private-'));
});

test('usage failures do not reject successful processing or reveal upstream details', async t => {
  const warn = t.mock.method(console, 'warn', () => {});
  const fail = () => { throw new Error('private-storage-details'); };
  const send = t.mock.fn(fail);
  assert.equal(await createUsageStore(fail).recordUsage(EVENT), false);
  assert.equal(await fixture(send).recordUsage(EVENT), false);
  assert.equal(send.mock.callCount(), 1, 'Generic errors must not trigger another transaction');
  assert.equal(warn.mock.callCount(), 2);
  for (const call of warn.mock.calls) assert(!JSON.stringify(call.arguments).includes('private-'));
  await assert.rejects(fixture(fail).readUsage(), /private-storage-details/);
});

test('a paginated consistent query returns only live, valid daily totals in the 30 UTC days', async () => {
  const queries = [];
  const cursor = { pk: DAILY, sk: '2026-01-31#shape' };
  const ttl = Math.floor(NOW / 1000) + 1;
  const totals = { sk: cursor.sk, ttl, home: 2, aws_busy: 3, aws_timeout: 1, aws_private: 4, details: 'private' };
  const store = fixture(async (command, { abortSignal }) => {
    queries.push({ command, abortSignal });
    if (queries.length === 1) return {
      LastEvaluatedKey: cursor,
      Items: [
        totals, { ...totals, sk: '2026-01-30#shape' }, { ...totals, sk: '2026-03-02#shape' },
        { ...totals, sk: '2026-02-02#unknown' }, { ...totals, sk: '2026-02-02#shape#private' },
        { ...totals, sk: '2026-02-a1#shape' }, { ...totals, sk: '2026-02-31#shape' },
        { ...totals, ttl: ttl - 1 }, { ...totals, ttl: String(ttl) }, { ...totals, ttl: undefined }
      ]
    };
    return { Items: [{
      sk: '2026-03-01#ask-daniel', ttl, home: -1, 'aws_invalid-index': 6, aws_timeout: 0,
      aws_busy: '9', aws_configuration: 1.5, aws_unavailable: 1000000001, aws_stopped: Infinity
    }] };
  });
  assert.deepEqual(await store.readUsage(), {
    checkedAt: new Date(NOW).toISOString(),
    rows: [
      { day: '2026-01-31', project: 'shape', home: 2, aws: { busy: 3, timeout: 1 } },
      { day: '2026-03-01', project: 'ask-daniel', home: 0, aws: { 'invalid-index': 6 } }
    ]
  });
  assert.equal(queries.length, 2);
  assert(queries[0].abortSignal instanceof AbortSignal);
  assert.equal(queries[0].abortSignal, queries[1].abortSignal);
  for (const [index, { command }] of queries.entries()) {
    assert(command instanceof QueryCommand);
    assert.deepEqual(command.input, {
      TableName: TABLE, KeyConditionExpression: 'pk = :pk AND sk BETWEEN :start AND :end',
      ExpressionAttributeValues: { ':pk': DAILY, ':start': '2026-01-31#', ':end': '2026-03-01#~' },
      ConsistentRead: true, ExclusiveStartKey: index ? cursor : undefined
    });
  }
});

test('local and preview entry points skip reads and writes altogether', async t => {
  const original = process.env;
  t.after(() => { process.env = original; });
  const warn = t.mock.method(console, 'warn', () => {});
  for (const env of [{}, { VERCEL_ENV: 'development' }, { VERCEL_ENV: 'preview' }]) {
    process.env = env;
    assert.equal(await recordUsage(EVENT), false);
    assert.equal(await readUsage(), null);
    assert.equal(await readReport(), null);
  }
  assert.equal(warn.mock.callCount(), 0);
});

test('event projection retains only server timing, provider, source and approximate country', async () => {
  let transaction;
  const store = fixture(async command => { transaction = command.input.TransactItems; });
  const traceId = 'abc0'.repeat(8);
  const headers = { 'user-agent': 'secret DanielShort-Android/1', 'x-vercel-ip-country': 'ca',
    'x-vercel-ip-city': 'secret', 'x-vercel-ip-country-region': 'secret', cookie: 'secret', 'x-forwarded-for': 'secret' };
  const req = { headers, query: 'secret', body: { prompt: 'secret' } };
  const event = { ...EVENT, req, traceId, provider: 'aws', reason: 'busy',
    ms: 94.3, pcMs: 7.6, region: 'us-east-2', usd: 0.00012 };
  assert.equal(await store.recordUsage(event), true);
  const item = () => transaction.at(-1).Put.Item;
  assert.equal(transaction[2].Update.ExpressionAttributeNames['#bucket'], 'aws');
  assert.deepEqual(item(), {
    pk: EVENTS, sk: NOW + '#' + traceId, ttl: Math.floor((NOW + DAY) / 1000),
    at: NOW, id: traceId, project: EVENT.project, provider: 'aws', reason: 'busy', source: 'android',
    country: 'CA', ms: 94, pcMs: 8, region: 'us-east-2', status: 'ok', usd: 0.00012
  });
  assert(!JSON.stringify(transaction).includes('secret'));
  await store.recordUsage({ ...event, req: { headers: { 'x-requested-with': 'me.danielshort.app' } } });
  assert.equal(item().source, 'android');
  for (const extra of [{ dnt: '1' }, { dnt: 'yes' }, { 'sec-gpc': '1' }, { dnt: '0, 1' },
    { 'x-vercel-ip-country': 'XX' }, { 'x-vercel-ip-country': 'ZZ' }, { 'x-vercel-ip-country': 'CA,US' },
    { 'x-vercel-ip-country': ['DE'] }, { 'x-vercel-ip-country': undefined }]) {
    assert.equal(await store.recordUsage({ ...event, req: { headers: { ...headers, ...extra } } }), true);
    assert.equal(item().country, null);
  }
  for (const project of ['file-transcriber', 'opencode', 'archive', 'watermark-remover']) {
    await store.recordUsage({ ...event, project, provider: 'home', req: { headers: { 'x-vercel-ip-country': 'US' } } });
    assert.equal(item().source, 'website');
    assert.equal(item().country, null);
    assert.equal(item().region, null);
    assert.notEqual(item().id, traceId);
    assert(!JSON.stringify(transaction).includes(EVENT.eventId));
  }
  await store.recordUsage({ ...event, req: { headers: { 'user-agent': 'Android browser' } },
    region: 'private-text', traceId: 'private-trace', ms: Infinity, pcMs: -1, usd: '0.10' });
  assert.equal(item().source, 'website');
  assert.equal(item().region, null);
  assert.equal(item().ms, null);
  assert.equal(item().pcMs, null);
  assert.equal(item().usd, null);
  assert(!JSON.stringify(transaction).includes('private-'));
});

test('failed operations are deduplicated but never inflate successful hourly or daily usage', async () => {
  const writes = [];
  const store = fixture(async command => { writes.push(command.input.TransactItems); });
  for (const provider of ['home', 'aws']) {
    assert.equal(await store.recordUsage({ ...EVENT, provider, status: 'failed', reason: 'failed' }), true);
    const write = writes.pop();
    assert.equal(write.length, 2);
    assert.equal(write[0].Put.ConditionExpression, 'attribute_not_exists(pk)');
    assert.equal(write[1].Put.Item.status, 'failed');
    assert.equal(write[1].Put.Item.provider, provider);
    assert.equal(write[1].Put.Item.pk, EVENTS);
  }
});

test('v2 reads 24 hourly slots and a rolling 24 hours of allowlisted events with one shared deadline', async () => {
  const ttl = Math.floor(NOW / 1000) + 1;
  const start = NOW - 500 - 23 * HOUR;
  const id = 'a'.repeat(32);
  const event = { at: NOW, id, sk: NOW + '#' + id, ttl, project: 'shape', provider: 'aws',
    status: 'ok', reason: 'busy', country: 'DE', region: 'eu-west-1', ms: 900,
    pcMs: 75, usd: 0.03, source: 'website' };
  const archive = { ...event, project: 'archive', at: NOW - DAY + 1, id: 'c'.repeat(32) };
  archive.sk = archive.at + '#' + archive.id;
  const hour = { sk: start + '#shape', ttl, home: 3, aws: 9 };
  const queries = [];
  const store = fixture(async (command, { abortSignal }) => {
    queries.push({ input: command.input, abortSignal });
    const values = command.input.ExpressionAttributeValues;
    if (values[':pk'] === DAILY) return { Items: [] };
    if (values[':pk'] === HOURLY) {
      assert.equal(values[':start'], start + '#');
      assert.equal(values[':end'], (NOW - 500) + '#~');
      return { Items: [hour, { ...hour, sk: (start - HOUR) + '#archive' }, { ...hour, sk: (start + 5) + '#archive' },
        { ...hour, ttl: ttl - 1 }, { ...hour, sk: start + '#unknown' }, { ...hour, home: '1', aws: -2 }] };
    }
    assert.equal(values[':pk'], EVENTS);
    assert.equal(values[':start'], (NOW - DAY) + '#');
    assert.equal(values[':end'], NOW + '#~');
    assert.equal(command.input.ScanIndexForward, false);
    assert.equal(command.input.Limit, 200);
    return { Items: [
      { ...event, prompt: 'secret' }, { ...event, at: NOW + 1 }, { ...event, reason: 'secret' },
      { ...event, id: 'secret' }, { ...event, ttl: ttl - 1 }, { ...event, status: 'secret' },
      { ...event, project: 'opencode' }, { ...event, provider: 'secret' },
      { ...archive, source: 'secret', region: 'secret', country: 'CA' }
    ] };
  });
  const report = await store.readReport();
  assert.equal(queries.length, 3);
  assert.equal(new Set(queries.map(q => q.abortSignal)).size, 1);
  assert(queries.every(q => q.input.ConsistentRead && q.input.TableName === TABLE));
  assert.deepEqual(report.hours, [{ project: 'shape', home: 3, aws: 9, hour: start }]);
  assert.deepEqual(report.rows, []);
  assert.equal(report.events.length, 2);
  const { sk: _key, ttl: _expiry, ...expected } = event;
  assert.deepEqual(report.events[0], expected);
  assert.equal(report.events[1].source, 'unknown');
  assert.equal(report.events[1].region, null);
  assert.equal(report.events[1].country, null);
  assert(!JSON.stringify(report).includes('secret'));
});

test('newest-first event query enforces a 200-item limit across DynamoDB pages', async () => {
  let calls = 0;
  const store = fixture(async ({ input }) => {
    if (input.ExpressionAttributeValues[':pk'] !== EVENTS) return { Items: [] };
    calls++;
    const offset = calls === 1 ? 0 : 150;
    assert.equal(input.Limit, 200 - offset);
    return { Items: Array.from({ length: input.Limit < 150 ? input.Limit : 150 }, (_, index) => {
      const at = NOW - offset - index;
      const id = at.toString().padStart(32, '0');
      return { at, sk: at + '#' + id, id, ttl: Math.floor(NOW / 1000) + 10,
        provider: 'home', status: 'ok', project: 'archive', reason: 'direct' };
    }), LastEvaluatedKey: { pk: EVENTS, sk: 'cursor' } };
  });
  const report = await store.readReport();
  assert.equal(calls, 2);
  assert.equal(report.events.length, 200);
  assert.equal(report.events[199].at, NOW - 199);
});
