'use strict';

const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { test } = require('node:test');
const { QueryCommand, TransactWriteCommand } = require('@aws-sdk/lib-dynamodb');
const { PROJECTS, createUsageStore, readUsage, recordUsage } = require('../../api/_lib/processing-usage');

const TABLE = 'fixture-counters';
const DAILY = 'PROCESSING#DAILY#1';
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

test('one transaction commits an opaque receipt and a daily increment, including across UTC midnight', async t => {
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
    { project: 'opencode', provider: 'aws' }, { project: 'watermark-remover', provider: 'aws' }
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
  }
  assert.equal(warn.mock.callCount(), 0);
});
