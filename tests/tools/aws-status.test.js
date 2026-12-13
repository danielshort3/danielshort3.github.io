'use strict';

const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { createAwsStatusHandler } = require('../../api/_lib/tools-endpoints/aws-status');
const home = require('../../api/_lib/home-processing');
const protocol = require('../../api/_lib/home-protocol');
const { loadStatusCatalog } = require('../../api/_lib/aws-status-catalog');
const { sanitizeSnapshot } = require('../../api/_lib/aws-status-snapshot');
const { COOKIE_NAME, createSessionFromClaims } = require('../../api/_lib/tools-auth-session');
const { main: publishReport, prepareReport } = require('../../build/publish-aws-status-report.cjs');

const CHECKED_AT = '2026-11-11T23:00:00.000Z';
const SNAPSHOT = {
  ok: true,
  checkedAt: CHECKED_AT,
  region: 'us-east-2',
  days: 90,
  connections: [{
    id: 'tracker',
    days: [{
      date: '2026-11-11', state: 'degraded', from: '2026-11-11T22:05:00Z', to: '2026-11-11T22:09:00Z',
      issue: 'Tracker errors exceeded the threshold.', alarmActions: ['private-sns-topic']
    }],
    hours: [{
      start: '2026-11-11T22:00:00.000Z', state: 'degraded', from: '2026-11-11T22:05:00Z',
      to: '2026-11-11T22:09:00Z', observedAt: '2026-11-11T22:10:00Z',
      issue: 'Tracker errors exceeded the threshold.', alarmActions: ['private-sns-topic']
    }]
  }],
  checks: [
    { id: 'tool:aws-status', state: 'operational', source: 'browser', lastChecked: CHECKED_AT },
    { id: 'tool:text-compare', state: 'operational', source: 'browser', lastChecked: CHECKED_AT, private: 'private-input' },
    { id: 'project:smartSentence', state: 'degraded', source: 'production', lastChecked: '2026-11-09T10:00:00Z' },
    { id: 'game:roulette', state: 'outage', source: 'local', lastChecked: '2026-11-11T22:00:00Z' },
    { id: 'tool:transcribe', state: 'degraded', source: 'production', lastChecked: '2026-11-11T21:00:00Z' },
    { id: 'tool:transcribe', state: 'operational', source: 'browser', lastChecked: CHECKED_AT },
    { id: 'tool:unknown-tool', state: 'operational', source: 'local', lastChecked: CHECKED_AT }
  ]
};

function createRequestHandler(t, options) {
  t.mock.method(Date, 'now', () => Date.parse(CHECKED_AT));
  const secret = process.env.TOOLS_SESSION_SECRETS;
  process.env.TOOLS_SESSION_SECRETS = randomBytes(32).toString('base64url');
  t.after(() => {
    if (secret === undefined) delete process.env.TOOLS_SESSION_SECRETS;
    else process.env.TOOLS_SESSION_SECRETS = secret;
  });
  const handler = createAwsStatusHandler({ readHome: () => null, readUsage: () => null, ...options });
  return async ({ claims, method = 'GET', headers = {}, query = {} } = {}) => {
    const responseHeaders = {};
    let body;
    const response = {
      setHeader: (name, value) => { responseHeaders[name] = value; },
      end: (value) => { body = JSON.parse(value); }
    };
    if (claims) {
      headers.cookie = `${COOKIE_NAME}=${createSessionFromClaims(claims).value}`;
    }
    await handler({ method, headers, query }, response);
    return { status: response.statusCode, headers: responseHeaders, body };
  };
}

const adminClaims = { sub: 'admin-test', 'cognito:groups': ['admin'] };

test('the production status key can only sign a read at the dedicated endpoint', async t => {
  const env = process.env;
  const key = randomBytes(32).toString('base64');
  process.env = { ...env, VERCEL: '1', VERCEL_ENV: 'production', HOME_STATUS_SECRET: key,
    HOME_PROCESSING_PROJECTS: 'shape', HOME_PROCESSING_MODE: 'home-first', HOME_PROCESSING_SHAPE: 'home-first' };
  delete process.env.HOME_PROCESSING_SECRET;
  t.after(() => { process.env = env; });
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    calls.push({ url, options });
    return new Response('{"accepted":true}\n{"result":{"paused":false}}\n');
  });
  const check = { project: 'system', operation: 'status', payload: {} };
  assert.equal(await home.invoke({ project: 'shape', operation: 'health', payload: {} }), null);
  assert.equal(calls.length, 0);
  assert.deepEqual(await home.invoke(check), { paused: false });
  const { url, options } = calls[0];
  assert.equal(new URL(url).pathname, '/home-status/v1');
  assert.equal(new URL(url).protocol, 'https:');
  assert.equal(options.redirect, 'error');
  assert.equal(options.headers['x-home-signature'], protocol.sign(key, options.body));
  assert.deepEqual(JSON.parse(options.body).payload, {});
  delete process.env.HOME_STATUS_SECRET;
  process.env.HOME_PROCESSING_SECRET = randomBytes(32).toString('base64');
  assert.equal(await home.invoke(check), null);
  assert.equal(calls.length, 1);
});

test('only verified admins can read signed PC status and cached AWS history never masks a new decline', async (t) => {
  const calls = [];
  const now = Date.parse(CHECKED_AT);
  t.mock.method(home, 'mode', (id, admin) => id === 'ask-daniel' && !admin ? 'aws-only' : 'home-first');
  t.mock.method(home, 'invoke', async options => {
    calls.push(options);
    return {
      updated: now, paused: false,
      resources: { secret: 'private-secret' },
      projects: {
        'ask-daniel': { mode: 'home-first', state: 'running', completed: 3, declined: calls.length, lastReason: 'busy',
          lastSuccess: now, machine: 'private-pc' },
        'private-project': { mode: 'home-first', state: 'running' },
        nonogram: { mode: 'home-only', state: 'private-state' },
        shape: { mode: 'home-only', state: 'paused', declined: -1, completed: 'private-count', lastReason: 'private-details' }
      },
      history: [
        { id: 'ask-daniel', outcome: 'completed', at: now - 5000, ms: 751, body: 'private-chat' },
        { id: 'private-project', outcome: 'busy', at: now },
        { id: 'nonogram', outcome: 'private-error', at: now },
        { id: 'shape', outcome: 'stopped', at: now + 120000 },
        { id: 'ask-daniel', outcome: 'busy', at: now, ms: 2 }
      ]
    };
  });
  const request = createRequestHandler(t, { readStatus: () => SNAPSHOT, readHome: undefined });
  await request();
  await request({ claims: { sub: 'ordinary' } });
  await request({ claims: adminClaims, method: 'POST' });
  await request({ claims: adminClaims, headers: { 'sec-fetch-site': 'cross-site' } });
  assert.equal(calls.length, 0);
  const { body } = await request({ claims: adminClaims });
  assert.deepEqual(calls, [{ project: 'system', operation: 'status', payload: {}, timeoutMs: 3500 }]);
  assert(!JSON.stringify(body.home).includes('private-'));
  assert.equal(body.home.state, 'online');
  assert.equal(body.home.checkedAt, CHECKED_AT);
  assert.equal(body.home.projects.length, 11);
  assert.equal(body.home.projects.find(item => item.id === 'nonogram').state, 'unknown');
  const chat = body.home.projects.find(service => service.id === 'ask-daniel');
  assert.equal(chat.website, 'admin');
  assert.equal(chat.lastSuccess, CHECKED_AT);
  assert.equal(chat.declined, 1);
  assert.equal(body.home.projects.find(service => service.id === 'shape').declined, null);
  assert.deepEqual(body.home.history.map(event => event.outcome), ['busy', 'completed']);
  const next = await request({ claims: adminClaims });
  assert.equal(next.body.cached, true);
  assert.equal(next.body.home.projects.find(service => service.id === 'ask-daniel').declined, 2);
});

test('all eleven PC routes keep the two local-only services and transcription approval separate', async t => {
  const previous = process.env;
  const dummy = randomBytes(32).toString('base64url');
  const origin = 'https://daniel-pc.tail9686c5.ts.net:8443';
  const shared = ['ask-daniel', 'shape', 'digit-generator', 'handwriting', 'minesweeper', 'nonogram', 'smart-sentence'];
  process.env = {
    VERCEL_ENV: 'production', HOME_PROCESSING_PROJECTS: shared.join(','), HOME_PROCESSING_MODE: 'home-first',
    HOME_PROCESSING_SECRET: dummy, HOME_STATUS_SECRET: dummy, HOME_PROCESSING_PERCENT: '100',
    HOME_ARCHIVE_IDENTITY: 'a'.repeat(24), HOME_ARCHIVE_SECRET: dummy, HOME_ARCHIVE_MODE: 'home-first',
    OPENCODE_LAUNCH_SECRET: dummy, HOME_GPU_WATERMARK_SECRET: dummy, HOME_GPU_WATERMARK_ORIGIN: origin,
    LOCAL_TRANSCRIBE_SHARED_SECRET: dummy, LOCAL_TRANSCRIBE_WORKER_ORIGIN: origin
  };
  t.after(() => { process.env = previous; });
  const request = createRequestHandler(t, { readHome: () => null });
  const { body } = await request({ claims: adminClaims, query: { view: 'processing' } });
  const routes = new Map(body.home.projects.map(row => [row.id, row.website]));
  assert.equal(routes.size, 11);
  for (const id of [...shared, 'archive']) assert.equal(routes.get(id), 'home-first');
  assert.equal(routes.get('file-transcriber'), 'approval');
  assert.equal(routes.get('watermark-remover'), 'home-only');
  assert.equal(routes.get('opencode'), 'home-only');
  assert.ok(body.home.projects.every(row => row.state === 'unknown'));
  assert(!JSON.stringify(body).includes(dummy));
});

test('home and AWS status fail independently and disclose no upstream exceptions', async (t) => {
  const failed = () => { throw new Error('private-upstream'); };
  t.mock.method(home, 'mode', () => 'home-first');
  const aws = createRequestHandler(t, { readStatus: () => SNAPSHOT, readHome: failed });
  const cloud = await aws({ claims: adminClaims });
  assert.equal(cloud.status, 200);
  assert.equal(cloud.body.home.state, 'unavailable');
  assert.equal(cloud.body.home.projects.length, 11);
  assert.ok(cloud.body.home.projects.every(row => row.state === 'unknown' && row.configured === null));
  assert.equal(cloud.body.checkedAt, CHECKED_AT);
  const pc = createRequestHandler(t, {
    readStatus: failed,
    readHome: () => ({
      updated: Date.now(), paused: true, projects: { handwriting: { mode: 'home-first', state: 'paused' } },
      history: Array.from({ length: 35 }, () => ({ id: 'handwriting', outcome: 'paused', at: Date.now() }))
    })
  });
  const local = await pc({ claims: adminClaims });
  assert.equal(local.status, 200);
  assert.equal(local.body.historyUnavailable, true);
  assert.equal(local.body.home.state, 'paused');
  assert.equal(local.body.home.history.length, 12);
  assert(!JSON.stringify([cloud.body, local.body]).includes('private-upstream'));
});

test('only administrators can read processing totals, including when the PC and history are offline', async t => {
  const usage = { checkedAt: CHECKED_AT, rows: [{ day: '2026-11-11', project: 'shape', home: 7, aws: { busy: 3 } }] };
  const query = { view: 'processing' };
  let usageReads = 0;
  let historyReads = 0;
  const request = createRequestHandler(t, {
    readStatus() { historyReads++; throw new Error('private-aws-failure'); },
    readHome() { throw new Error('private-gateway-failure'); },
    async readUsage() {
      usageReads++;
      await new Promise(resolve => setImmediate(resolve));
      return usage;
    }
  });
  for (const view of [{}, query]) {
    assert.equal((await request({ query: view })).status, 401);
    assert.equal((await request({ query: view, claims: { sub: 'visitor' } })).status, 403);
    assert.equal((await request({ query: view, claims: adminClaims, method: 'POST' })).status, 405);
    assert.equal((await request({ query: view, claims: adminClaims, headers: { 'sec-fetch-site': 'cross-site' } })).status, 403);
  }
  assert.equal(usageReads, 0);
  const [first, second] = await Promise.all([
    request({ claims: adminClaims, query }), request({ claims: adminClaims, query })
  ]);
  assert.equal(usageReads, 1);
  assert.equal(historyReads, 0);
  assert.deepEqual(first.body.home.usage, usage);
  assert.deepEqual(second.body.home.usage, usage);
  const full = await request({ claims: adminClaims });
  assert.equal(full.status, 200);
  assert.equal(full.body.historyUnavailable, true);
  assert.deepEqual(full.body.home.usage, usage);
  assert(!JSON.stringify(full.body).includes('private-'));
  assert.equal(usageReads, 2);
  assert.equal(historyReads, 1);
});

test('a usage read failure preserves live PC readings and history, then independently recovers', async t => {
  const usage = { checkedAt: CHECKED_AT, rows: [] };
  let reads = 0;
  const request = createRequestHandler(t, {
    readStatus: () => SNAPSHOT,
    readHome: () => ({
      updated: Date.now(), paused: false, projects: { shape: { mode: 'home-first', state: 'ready' } }
    }),
    readUsage() {
      if (++reads === 1) throw new Error('private-table-error');
      return usage;
    }
  });
  const first = await request({ claims: adminClaims });
  assert.equal(first.status, 200);
  assert.equal(first.body.checkedAt, CHECKED_AT);
  assert.equal(first.body.home.state, 'online');
  assert.equal(first.body.home.usage, null);
  assert(!JSON.stringify(first.body).includes('private-table-error'));
  const next = await request({ claims: adminClaims });
  assert.equal(next.body.cached, true);
  assert.deepEqual(next.body.home.usage, usage);
  assert.equal(reads, 2);
});

test('live status refresh is admin-only, limits archive data and never refetches history', async t => {
  const query = { view: 'processing' };
  let reads = 0;
  let history = 0;
  const now = Date.parse(CHECKED_AT);
  const request = createRequestHandler(t, {
    readStatus() { history++; return SNAPSHOT; },
    readHome() {
      reads++;
      return {
        updated: reads === 1 ? now : now - 150000, paused: true,
        projects: {
          archive: { mode: 'home-first', state: 'ready', configured: true, identity: 'private-index', query: 'private-text' },
          opencode: { mode: 'home-only', state: 'unavailable', configured: 'private-key' },
          'file-transcriber': { mode: 'home-first', state: 'running', configured: true },
          'watermark-remover': { mode: 'home-only', state: 'ready', configured: true },
          shape: { mode: 'home-first', state: 'diagnostic', configured: true }
        },
        chatEvaluation: { time: CHECKED_AT, supported: 142, expectedPageCited: 112, exactRefusals: 20,
          unsupported: 20, missedDeadline: 7, extra: 'private-model' }
      };
    }
  });
  assert.equal((await request({ query })).status, 401);
  assert.equal((await request({ query, claims: { sub: 'guest' } })).status, 403);
  assert.equal(reads, 0);
  const { body } = await request({ claims: adminClaims, query });
  const rows = new Map(body.home.projects.map(item => [item.id, item]));
  assert.equal(rows.size, 11);
  assert.equal(rows.get('archive').configured, true);
  assert.equal(rows.get('archive').state, 'ready');
  assert.equal(rows.get('opencode').configured, null);
  assert.equal(rows.get('shape').state, 'diagnostic');
  assert.equal(body.home.projects.filter(item => item.adminOnly).length, 4);
  assert.equal(body.home.chatEvaluation.expectedPageCited, 112);
  assert(!JSON.stringify(body).includes('private-'));
  const stale = (await request({ claims: adminClaims, query })).body.home;
  assert.equal(stale.checkedAt, null);
  assert.equal(stale.chatEvaluation, null);
  assert.ok(stale.projects.every(row => row.state === 'unknown'));
  assert.equal(history, 0);
});

test('only a verified admin can cause an AWS read, even after the cache is populated', async (t) => {
  let reads = 0;
  const request = createRequestHandler(t, { readStatus: () => { reads++; return SNAPSHOT; } });
  const guest = await request();
  assert.equal(guest.status, 401);
  assert.equal(guest.body.error, 'Sign in to view system status.');
  assert.equal((await request({ claims: { sub: 'ordinary-test' } })).status, 403);
  assert.equal((await request({ claims: adminClaims, method: 'POST' })).status, 405);
  assert.equal((await request({ claims: adminClaims, headers: { 'sec-fetch-site': 'cross-site' } })).status, 403);
  assert.equal((await request({ claims: adminClaims, headers: { origin: 'https://foreign.example', host: 'localhost' } })).status, 403);
  assert.equal(reads, 0);

  const [first, second] = await Promise.all([
    request({ claims: adminClaims }), request({ claims: adminClaims })
  ]);
  assert.equal(reads, 1);
  assert.equal(first.status, 200);
  assert.deepEqual(first, second);
  assert.equal(first.headers['Cache-Control'], 'no-store');
  assert.equal(first.body.days, 90);
  assert.equal(first.body.connections.length, 7);
  assert.equal(first.body.connections.find((item) => item.id === 'tracker').days[0].state, 'degraded');
  assert.equal(first.body.connections.find((item) => item.id === 'tracker').hours[0].state, 'degraded');
  assert.equal(first.body.connections.find((item) => item.id === 'contact').days.length, 0);
  const expectedCatalog = loadStatusCatalog();
  assert.deepEqual(first.body.catalog.map(({ id, label, group }) => ({ id, label, group })), expectedCatalog);
  assert(expectedCatalog.some((item) => item.group === 'Tools'));
  assert(expectedCatalog.some((item) => item.group === 'Projects'));
  assert(expectedCatalog.some((item) => item.group === 'Games'));
  assert.equal(first.body.catalog.find((item) => item.id === 'tool:text-compare').source, 'browser');
  assert.equal(first.body.catalog.find((item) => item.id === 'project:smartSentence').state, 'unknown');
  assert.equal(first.body.catalog.find((item) => item.id === 'game:roulette').state, 'outage');
  assert.equal(first.body.catalog.find((item) => item.id === 'tool:transcribe').state, 'degraded');
  assert(!first.body.catalog.some((item) => item.id === 'tool:unknown-tool'));
  assert(!JSON.stringify(first.body).includes('private-'));
  assert.equal((await request({ claims: { sub: 'ordinary-test' } })).status, 403);
  assert.equal((await request({ claims: adminClaims })).body.cached, true);
  assert.equal(reads, 1);
});

test('hourly history keeps valid observations ordered and handles older reader responses', () => {
  const earlier = {
    start: '2026-11-11T21:00:00.000Z', state: 'unknown', from: '2026-11-11T21:00:00Z',
    to: '2026-11-11T22:00:00Z', observedAt: '2026-11-11T22:00:00Z', issue: ' No check recorded. '
  };
  const { hours: [incident], ...daily } = SNAPSHOT.connections[0];
  const sanitize = (connection) => sanitizeSnapshot({ ...SNAPSHOT, connections: [connection] }, [])
    .connections.find(({ id }) => id === 'tracker');
  const output = sanitize({ ...daily, hours: [incident, earlier, {
    ...incident, start: '2026-11-11T22:30:00.000Z'
  }, {
    ...incident, start: '2026-11-11T20:00:00.000Z', from: '2026-11-11T20:55:00Z', to: '2026-11-11T21:05:00Z'
  }, { ...incident, state: 'unknown' }, null] });
  assert.deepEqual(output.hours, [
    { start: earlier.start, state: earlier.state, from: earlier.from, to: earlier.to, issue: 'No check recorded.' },
    { start: incident.start, state: incident.state, from: incident.from, to: incident.to, issue: incident.issue,
      observedAt: incident.observedAt }
  ]);
  assert.equal(output.days[0].state, 'degraded');
  assert.equal(Object.hasOwn(sanitize(daily), 'hours'), false);
  assert.equal(Object.hasOwn(sanitize({ ...daily, hours: Array(73).fill(incident) }), 'hours'), false);
});

test('verified transcription counts are typed and exposed only on File Transcriber history', () => {
  const counts = { completed: 1, failed: 0, inProgress: 0 };
  const baseHour = SNAPSHOT.connections[0].hours[0];
  const hour = (number, state, transcription) => ({
    ...baseHour, state, transcription,
    start: `2026-11-11T${number}:00:00.000Z`,
    from: `2026-11-11T${number}:00:00Z`,
    to: `2026-11-11T${number}:10:00Z`
  });
  const days = [{ ...SNAPSHOT.connections[0].days[0], state: 'operational', transcription: counts }];
  const sanitized = sanitizeSnapshot({ ...SNAPSHOT, connections: [
    { id: 'transcribe', days, hours: [
      hour(17, 'operational', { ...counts, jobName: 'private-job-name' }),
      hour(18, 'degraded', { ...counts, failed: 1 }),
      hour(19, 'unknown', { ...counts, completed: 0 }),
      hour(20, 'unknown', counts),
      hour(21, 'operational', { ...counts, failed: -1 }),
      hour(22, 'operational')
    ] },
    { id: 'tracker', days, hours: [hour(17, 'operational', counts)] }
  ] }, []);
  const transcribe = sanitized.connections.find(({ id }) => id === 'transcribe');
  const tracker = sanitized.connections.find(({ id }) => id === 'tracker');
  assert.deepEqual(transcribe.days[0].transcription, counts);
  assert.deepEqual(transcribe.hours.map((tile) => tile.transcription), [
    counts, { ...counts, failed: 1 }, { ...counts, completed: 0 }, undefined, undefined, undefined
  ]);
  assert.equal(tracker.days[0].transcription, undefined);
  assert.equal(tracker.hours[0].transcription, undefined);
});

test('catalog archive exposes only valid history for current catalog IDs', () => {
  const registered = loadStatusCatalog();
  const id = 'tool:aws-status';
  const days = '-'.repeat(89) + 'd';
  const now = Date.parse(CHECKED_AT);
  const history = {
    hourStart: '2026-11-09T00:00:00.000Z',
    dayStart: '2026-08-14',
    observedAt: Array(70).fill(null).concat('2026-11-11T22:25:00.000Z', '2026-11-11T23:05:00.000Z'),
    results: {
      [id]: {
        hours: '-'.repeat(70) + 'do', days, raw: 'private raw evidence',
        details: { hours: 'r' + '-'.repeat(69) + 'tr', days: '-'.repeat(89) + 'm', raw: 'secret' }
      },
      'tool:transcribe': { hours: '-'.repeat(71) + '!', days },
      'tool:no-longer-listed': { hours: '-'.repeat(72), days }
    }
  };
  const current = sanitizeSnapshot({ ...SNAPSHOT, catalogHistory: history }, registered, now);
  assert.deepEqual(current.catalogHistory.results, {
    [id]: {
      hours: '-'.repeat(70) + 'd-', days,
      details: { hours: '-'.repeat(70) + 't-', days: '-'.repeat(89) + 'm' }
    }
  });
  assert.deepEqual(current.catalogHistory.observedAt.slice(-2), ['2026-11-11T22:25:00.000Z', null]);
  assert.equal(current.catalog.find((item) => item.id === id).state, 'operational');
  assert.equal(current.catalog.find((item) => item.id === id).label, 'System Status');
  assert.equal(Object.hasOwn(sanitizeSnapshot(SNAPSHOT, registered, now), 'catalogHistory'), false);
  const invalid = sanitizeSnapshot({
    ...SNAPSHOT, catalogHistory: { ...history, dayStart: '2026-02-31' }
  }, registered, now);
  assert.equal(Object.hasOwn(invalid, 'catalogHistory'), false);
});

test('the shared hourly cutoff waits for every connection and catalog item or the grace deadline', () => {
  const catalog = [{ id: 'tool:text-compare' }, { id: 'tool:transcribe' }];
  const ids = ['cognito', 'tracker', 'short-links', 'contact', 'transcribe', 'chatbot', 'markdown'];
  const [tracker] = SNAPSHOT.connections;
  const [incident] = tracker.hours;
  const complete = { ...incident, complete: true };
  const missing = { ...incident, complete: 'true' };
  const settled = ids.map((id) => ({ id, days: [], hours: [{
    ...complete, state: id === 'transcribe' ? 'unknown' : complete.state
  }] }));
  const pending = settled.map((connection, i) => i === 2 ? { ...connection, hours: [missing] } : connection);
  const archived = { hours: '-'.repeat(70) + 'u-', days: '-'.repeat(90) };
  const catalogHistory = {
    hourStart: '2026-11-09T00:00:00.000Z', dayStart: '2026-08-14',
    observedAt: Array(70).fill(null).concat('2026-11-11T22:52:00.000Z', null),
    results: Object.fromEntries(catalog.map(({ id }) => [id, archived]))
  };
  const cutoff = (connections, history, now = '2026-11-11T23:10:00.000Z') => sanitizeSnapshot({
    ...SNAPSHOT, connections, catalogHistory: history
  }, catalog, Date.parse(now)).hourlyReadyThrough;
  const previous = '2026-11-11T21:00:00.000Z';
  const published = '2026-11-11T22:00:00.000Z';
  assert.equal(cutoff(settled, catalogHistory), published);
  assert.equal(cutoff(pending, catalogHistory), previous);
  assert.equal(cutoff(settled, { ...catalogHistory, results: { [catalog[0].id]: archived } }), previous);
  assert.equal(cutoff(settled, undefined), previous);
  assert.equal(cutoff(pending, undefined, '2026-11-11T23:19:59.999Z'), previous);
  assert.equal(cutoff(pending, undefined, '2026-11-11T23:20:00.000Z'), published);
  assert.equal(cutoff(settled, catalogHistory, '2026-11-11T22:59:59.999Z'), previous);
});

test('six-hour publication preserves legacy history, joins late results, and advances once per cycle', () => {
  const cycle = '2026-11-12T06:00:00.000Z';
  const utc = (clock) => '2026-11-12T' + clock + ':00.000Z';
  const catalog = [{ id: 'tool:transcribe', group: 'Tools', label: 'File Transcriber' }];
  const ids = ['cognito', 'tracker', 'short-links', 'contact', 'transcribe', 'chatbot', 'markdown'];
  const activity = { completed: 0, failed: 0, inProgress: 0 };
  const tile = { start: cycle, state: 'operational', from: utc('06:10'), to: utc('06:10'), complete: true, issue: '' };
  const legacy = { start: utc('05:00'), state: 'unknown', from: utc('05:00'), to: utc('05:59'), issue: '', transcription: activity };
  const extra = { ...tile, start: utc('07:00'), from: utc('07:02'), to: utc('07:02') };
  const snapshot = {
    ...SNAPSHOT, cadenceHours: 6, cadenceStart: cycle,
    connections: ids.map((id) => ({ id, days: [], hours: id === 'transcribe'
      ? [legacy, { ...tile, canary: 'passed', observedAt: utc('07:02'), previousSixHourActivity: activity }, extra]
      : [tile] })),
    catalogHistory: { hourStart: '2026-11-09T07:00:00.000Z', dayStart: '2026-08-15',
      observedAt: Array(71).fill(null).concat(utc('07:03')),
      results: { 'tool:transcribe': { hours: '-'.repeat(71) + 'o', days: '-'.repeat(90) } } }
  };
  const read = (clock) => sanitizeSnapshot(snapshot, catalog, Date.parse(utc(clock)));
  assert.equal(read('06:55').hourlyReadyThrough, legacy.start, 'wait for the browser result and reject future observations');
  const settled = read('07:03');
  assert.equal(settled.cadenceStart, cycle);
  assert.equal(settled.cadenceHours, 6);
  assert.equal(settled.hourlyReadyThrough, cycle);
  const row = settled.connections.find(({ id }) => id === 'transcribe');
  assert.equal(row.hours.length, 2, 'unscheduled intermediate hours are excluded');
  assert.deepEqual(row.hours[0].transcription, activity);
  assert.equal(row.hours[1].canary, 'passed');
  assert.equal(row.hours[1].observedAt, utc('07:02'));
  assert.deepEqual(row.hours[1].previousSixHourActivity, activity);
  assert.equal(settled.catalogHistory.observedAt[71], utc('07:03'));
  assert.equal(read('11:59').hourlyReadyThrough, cycle);
  assert.equal(read('13:19').hourlyReadyThrough, cycle);
  assert.equal(read('13:20').hourlyReadyThrough, utc('12:00'), 'missing check is published after the grace period');
  snapshot.connections.find(({ id }) => id === 'transcribe').hours[1].canary = 'mismatch';
  assert.equal(read('07:03').connections.find(({ id }) => id === 'transcribe').hours[1].state, 'unknown');
});

test('Home GPU history is optional, sanitized separately, and shares the hourly cutoff', () => {
  const catalog = [{ id: 'tool:transcribe' }];
  const [incident] = SNAPSHOT.connections[0].hours;
  const ids = ['cognito', 'tracker', 'short-links', 'contact', 'transcribe', 'chatbot', 'markdown'];
  const connections = ids.map((id) => ({ id, days: [], hours: [{ ...incident, complete: true }] }));
  const history = {
    hourStart: '2026-11-09T00:00:00.000Z', dayStart: '2026-08-14',
    observedAt: Array(70).fill(null).concat('2026-11-11T22:52:00.000Z', null),
    results: { 'tool:transcribe': { hours: '-'.repeat(70) + 'o-', days: '-'.repeat(90) } }
  };
  const read = (homeGpu) => sanitizeSnapshot({
    ...SNAPSHOT, connections, catalogHistory: history, homeGpu
  }, catalog, Date.parse('2026-11-11T23:11:00.000Z'));
  const previous = read();
  assert.equal(Object.hasOwn(previous, 'homeGpu'), false);
  assert.equal(previous.hourlyReadyThrough, incident.start);
  const tile = { ...incident, issue: 'No PC check-in.', state: 'outage' };
  const fixture = { id: 'home-gpu', label: 'private-host', location: 'private-origin', days: [], hours: [tile] };
  assert.equal(read(fixture).hourlyReadyThrough, '2026-11-11T21:00:00.000Z');
  const complete = read({ ...fixture, hours: [{ ...tile, complete: true }] });
  assert.equal(complete.hourlyReadyThrough, incident.start);
  assert.equal(complete.homeGpu.label, 'Home GPU');
  assert.equal(complete.homeGpu.hours[0].state, 'outage');
  assert.equal(complete.connections.find(({ id }) => id === 'transcribe').hours[0].state, 'degraded');
  assert.equal(complete.connections.length, 7);
  assert(!JSON.stringify(complete).includes('private-'));
});

test('publishing strips fixture content and rejects forged or duplicate catalog entries', () => {
  const report = { schemaVersion: 1, environment: 'local', checkedAt: CHECKED_AT,
    checks: [{ id: 'tool:text-compare', status: 'pass', method: 'browser', reason: 'private fixture text' }] };
  const payload = prepareReport(report, Date.parse(CHECKED_AT));
  assert.deepEqual(payload, { checks: [{
    id: 'tool:text-compare', state: 'operational', lastChecked: CHECKED_AT,
    source: 'browser', expiresAt: '2026-11-18T23:00:00.000Z'
  }] });
  assert.throws(() => prepareReport({ ...report, checks: [...report.checks, report.checks[0]] }, Date.parse(CHECKED_AT)), /duplicate/);
  assert.throws(() => prepareReport({ ...report, checks: [{ id: 'tool:unknown-tool', status: 'pass' }] }, Date.parse(CHECKED_AT)), /unrecognized/);
});

function browserReport() {
  return {
    schemaVersion: 1, environment: 'local', checkedAt: CHECKED_AT,
    checks: loadStatusCatalog().map(({ id }, index) => ({
      id, status: ['pass', 'fail', 'unknown'][index % 3], method: 'browser', reason: 'private fixture'
    }))
  };
}

test('GitHub publishing validates full browser coverage and limits report freshness', () => {
  const now = Date.parse(CHECKED_AT);
  const report = browserReport();
  report.checks[0].reasonCode = 'e';
  report.checks[1].reasonCode = 't';
  report.checks[2].reasonCode = 'n';
  report.checks[4].reasonCode = 'private fixture';
  const options = { githubOidc: true };
  const payload = prepareReport(report, now, options);
  assert.equal(payload.checks.length, loadStatusCatalog().length);
  assert.deepEqual(payload.checks[0], {
    id: report.checks[0].id, state: 'operational', lastChecked: CHECKED_AT,
    source: 'browser', expiresAt: '2026-11-12T06:00:00.000Z'
  });
  assert.deepEqual(payload.checks.slice(1, 3).map(({ state }) => state), ['degraded', 'unknown']);
  assert.deepEqual(payload.checks.slice(0, 5).map(({ reasonCode }) => reasonCode), [undefined, 't', 'n', undefined, undefined]);
  assert.equal(prepareReport(report, now).checks[1].reasonCode, undefined);
  assert(!JSON.stringify(payload).includes('private fixture'));
  assert.throws(() => prepareReport({ ...report, checks: report.checks.slice(1) }, now, options), /entire catalog/);
  for (const method of ['local', 'production', undefined]) {
    const checks = [{ ...report.checks[0], method }, ...report.checks.slice(1)];
    assert.throws(() => prepareReport({ ...report, checks }, now, options), /browser results/);
  }
  assert.throws(() => prepareReport(report, now + 30 * 60_000 + 1, options), /recent/);
  assert.throws(() => prepareReport(report, now - 1, options), /recent/);
  assert.throws(() => prepareReport({ ...report, checkedAt: CHECKED_AT.replace('.000', '') }, now, options), /UTC/);
  assert.equal(prepareReport(report, now + 30 * 60_000, options).checks.length, payload.checks.length);
});

test('GitHub publishing reads the deployed checkout catalog from JSON', (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'aws-status-catalog-test-'));
  const content = path.join(root, 'content');
  const directories = ['tools', 'projects', 'pages'].map((name) => path.join(content, name));
  for (const directory of directories) fs.mkdirSync(directory, { recursive: true });
  const games = path.join(directories[2], 'games.json');
  fs.writeFileSync(games, JSON.stringify({ games: [{ id: 'deployed-game', title: 'Deployed game' }] }));
  t.after(() => {
    fs.unlinkSync(games);
    for (const directory of [...directories, content, root]) fs.rmdirSync(directory);
  });
  const report = {
    ...browserReport(), checks: [{ id: 'game:deployed-game', status: 'pass', method: 'browser' }]
  };
  const now = Date.parse(CHECKED_AT);
  assert.equal(prepareReport(report, now, { githubOidc: true, catalogRoot: root }).checks[0].id, 'game:deployed-game');
  assert.throws(() => prepareReport(report, now, { githubOidc: true }), /unrecognized/);
});

test('publisher uses the exact GitHub role and alias and preserves the manual profile', (t) => {
  const now = Date.parse(CHECKED_AT);
  t.mock.method(Date, 'now', () => now);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aws-status-publisher-test-'));
  const file = path.join(dir, 'report.json');
  const report = browserReport();
  fs.writeFileSync(file, JSON.stringify(report));
  t.after(() => { fs.unlinkSync(file); fs.rmdirSync(dir); });

  const expirationKey = 'AWS_STATUS_GITHUB_CREDENTIAL_EXPIRATION';
  const testEnv = {
    AWS_ACCESS_KEY_ID: 'ASIAEXAMPLE',
    AWS_SECRET_ACCESS_KEY: 'example-secret',
    AWS_SESSION_TOKEN: 'example-session',
    AWS_PROFILE: 'other-profile',
    AWS_ENDPOINT_URL: 'https://example.invalid',
    AWS_STATUS_AWS_CLI: 'example-cli',
    [expirationKey]: new Date(now + 15 * 60_000).toISOString()
  };
  const before = Object.fromEntries(Object.keys(testEnv).map((key) => [key, process.env[key]]));
  Object.assign(process.env, testEnv);
  t.after(() => {
    for (const [key, value] of Object.entries(before)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });

  const account = '886623862678';
  const githubRole = `arn:aws:sts::${account}:assumed-role/website-aws-status-report-github/GitHubActions`;
  const functionArn = `arn:aws:lambda:us-east-2:${account}:function:website-aws-status-report`;
  let caller = { Account: account, Arn: githubRole };
  let mode = 'github';
  let invocations = 0;
  function runCli(args, env, executable) {
    if (mode === 'github') {
      assert.equal(executable, 'aws');
      assert(!args.includes('--profile'));
      assert.equal(env.AWS_SESSION_TOKEN, testEnv.AWS_SESSION_TOKEN);
      assert.equal(env.AWS_ACCESS_KEY_ID, testEnv.AWS_ACCESS_KEY_ID);
      assert.equal(env.AWS_SECRET_ACCESS_KEY, testEnv.AWS_SECRET_ACCESS_KEY);
      assert.equal(env.AWS_PROFILE, undefined);
      assert.equal(env.AWS_ENDPOINT_URL, undefined);
      assert.equal(env.AWS_EC2_METADATA_DISABLED, 'true');
      assert.equal(fs.readFileSync(env.AWS_CONFIG_FILE, 'utf8'), '');
      assert.equal(env.AWS_SHARED_CREDENTIALS_FILE, env.AWS_CONFIG_FILE);
    } else {
      assert.equal(executable, 'example-cli');
      assert.equal(args[args.indexOf('--profile') + 1], 'explicit-sso');
      assert.equal(env.AWS_ACCESS_KEY_ID, undefined);
      assert.equal(env.AWS_SECRET_ACCESS_KEY, undefined);
      assert.equal(env.AWS_SESSION_TOKEN, undefined);
    }
    assert.equal(args[args.indexOf('--region') + 1], 'us-east-2');
    if (args[0] === 'sts') return JSON.stringify(caller);
    assert.deepEqual(args.slice(0, 2), ['lambda', 'invoke']);
    assert.equal(args[args.indexOf('--function-name') + 1],
      mode === 'github' ? `${functionArn}:browser-ci` : functionArn);
    const payloadFile = args[args.indexOf('--payload') + 1].slice('fileb://'.length);
    const payload = JSON.parse(fs.readFileSync(payloadFile, 'utf8'));
    assert.deepEqual(payload, prepareReport(report, now, { githubOidc: mode === 'github' }));
    invocations++;
    fs.writeFileSync(args.at(-1), JSON.stringify({ ok: true, accepted: payload.checks.length }));
    return JSON.stringify({ StatusCode: 200 });
  }

  const githubArgs = [file, '--github-oidc'];
  process.env[expirationKey] = new Date(now + 15 * 60_000 + 1).toISOString();
  assert.throws(() => publishReport(githubArgs, runCli), /15-minute/);
  process.env[expirationKey] = testEnv[expirationKey];
  delete process.env.AWS_SESSION_TOKEN;
  assert.throws(() => publishReport(githubArgs, runCli), /15-minute/);
  process.env.AWS_SESSION_TOKEN = testEnv.AWS_SESSION_TOKEN;
  caller = { Account: account, Arn: githubRole.replace('-github/', '-github-extra/') };
  assert.throws(() => publishReport(githubArgs, runCli), /reporter role/);
  caller = { Account: '123456789012', Arn: githubRole.replace(account, '123456789012') };
  assert.throws(() => publishReport(githubArgs, runCli), /website AWS account/);
  assert.equal(invocations, 0);
  caller = { Account: account, Arn: githubRole };
  publishReport(githubArgs, runCli);
  mode = 'manual';
  caller = { Account: account, Arn: githubRole.replace('website-aws-status-report-github', 'WebsiteAdmin') };
  publishReport([file, '--profile', 'explicit-sso'], runCli);
  assert.equal(invocations, 2);
});

test('homepage reachability preserves fuller results and still surfaces observed failures', () => {
  const id = 'project:website';
  const catalog = [{ id, label: 'Website', group: 'Projects' }];
  const now = Date.parse(CHECKED_AT);
  const browser = { id, state: 'outage', source: 'browser', lastChecked: CHECKED_AT };
  const head = { id, state: 'operational', source: 'production', method: 'homepage-head', lastChecked: CHECKED_AT };
  const full = { id, state: 'degraded', source: 'production', lastChecked: '2026-11-11T22:00:00Z' };
  const status = (...checks) => sanitizeSnapshot({ ...SNAPSHOT, checks }, catalog, now).catalog[0];

  assert.equal(status(browser, head).state, 'outage');
  assert.equal(status({ ...browser, state: 'operational' }, { ...head, state: 'outage' }).state, 'outage');
  assert.equal(status(full, head).state, 'degraded');
  assert.equal(status(...Array(210).fill(browser), head).state, 'outage');
  assert.throws(() => status(...Array(211).fill(browser), head), /invalid AWS history snapshot/i);
});

test('invalid and failed sources never appear as all-clear status', async (t) => {
  const broken = createRequestHandler(t, {
    readStatus: () => ({ ...SNAPSHOT, checkedAt: null, connections: [{ id: 'tracker', days: [{ state: 'bad' }] }], checks: [] })
  });
  const result = await broken({ claims: adminClaims });
  assert.equal(result.status, 200);
  assert(result.body.connections.every((item) => item.days.length === 0));
  assert(result.body.catalog.every((item) => item.state === 'unknown' && item.lastChecked === null));
  assert.equal(result.body.checkedAt, null);

  const missing = createAwsStatusHandler({
    readStatus: () => { throw new Error('private role ARN'); }, readHome: () => null, readUsage: () => null
  });
  let body;
  const response = { setHeader() {}, end: (value) => { body = JSON.parse(value); } };
  const cookie = `${COOKIE_NAME}=${createSessionFromClaims(adminClaims).value}`;
  await missing({ method: 'GET', headers: { cookie } }, response);
  assert.equal(response.statusCode, 503);
  assert.equal(body.error, 'System status is temporarily unavailable.');
});
