'use strict';

const assert = require('node:assert/strict');
const { randomBytes, createHmac } = require('node:crypto');
const fs = require('node:fs');
const vm = require('node:vm');
const { createTicketHandler, homeArchiveConfig } = require('../../api/_lib/archive-reader-home');
const { createUsageHandler } = require('../../api/_lib/archive-reader-usage');
const { test } = require('node:test');
const { awsCredentialsProvider } = require('@vercel/oidc-aws-credentials-provider');
const route = require('../../api/tools/[...slug]');
const { createArchiveSessionHandler } = require('../../api/_lib/archive-reader-cloud');
const { COOKIE_NAME, createSessionFromClaims } = require('../../api/_lib/tools-auth-session');

const origin = 'https://www.danielshort.me';
const functionUrl = 'https://fixture123.lambda-url.us-east-2.on.aws';
const role = 'arn:aws:iam::111111111111:role/website-conversation-archive-browser';
const functionArn = 'arn:aws:lambda:us-east-2:111111111111:function:website-conversation-archive';
const production = { VERCEL_ENV: 'production', ARCHIVE_READER_INVOKE_ROLE_ARN: role, ARCHIVE_READER_FUNCTION_URL: functionUrl + '/' };
process.env.TOOLS_SESSION_SECRETS = randomBytes(32).toString('hex');
process.env.TOOLS_ADMIN_GROUPS = 'admin';

function cookie(group) {
  return COOKIE_NAME + '=' + createSessionFromClaims({ sub: 'archive-test', 'cognito:groups': [group] }).value;
}

async function request(handler, { method = 'POST', session, headers, body, slug = ['conversation-archive', 'cloud', 'session'] } = {}) {
  const req = { method, url: '/api/tools/conversation-archive/cloud/session', query: { slug }, body,
    headers: { host: 'www.danielshort.me', origin, 'sec-fetch-site': 'same-origin', 'x-forwarded-proto': 'https', cookie: session, ...headers } };
  const res = { headers: {}, setHeader(k, v) { this.headers[k.toLowerCase()] = v; }, end(body) { this.body = body; } };
  await handler(req, res);
  assert.match(res.headers['cache-control'], /no-store/);
  return res;
}

function fixtureCredentials() {
  return { accessKeyId: 'ASIA' + 'F'.repeat(16), secretAccessKey: 'fixture-only-secret', sessionToken: 'fixture-only-session',
    expiration: new Date(Date.now() + 900_000) };
}

test('only a same-origin POST with a verified administrator can request an archive session', async () => {
  let calls = 0;
  const handler = createArchiveSessionHandler({ env: production, provider() { calls++; throw new Error('unexpected credentials request'); } });
  for (const [options, expected] of [
    [{}, 401], [{ session: COOKIE_NAME + '=invalid' }, 401], [{ session: cookie('member') }, 403],
    [{ session: cookie('admin'), headers: { origin: undefined } }, 403],
    [{ session: cookie('admin'), headers: { origin: 'https://unrelated.example' } }, 403],
    [{ session: cookie('admin'), headers: { 'sec-fetch-site': 'cross-site' } }, 403],
    ...['HEAD', 'GET', 'DELETE', 'OPTIONS'].map(method => [{ method, session: cookie('admin') }, 405])
  ]) {
    const res = await request(handler, options);
    assert.equal(res.statusCode, expected);
    assert.equal(res.headers['cdn-cache-control'], 'no-store');
    assert.equal(res.headers['vercel-cdn-cache-control'], 'no-store');
    assert.equal(res.headers['access-control-allow-origin'], undefined);
    assert.equal(res.headers['cross-origin-resource-policy'], 'same-origin');
    assert.doesNotMatch(String(res.body), /accessKeyId|secretAccessKey|sessionToken/);
  }
  assert.equal(calls, 0);
});

test('production configuration is restricted to the dedicated browser role and an exact regional Function URL', async () => {
  let calls = 0;
  const session = cookie('admin');
  for (const invalid of [
    { VERCEL_ENV: 'preview' }, { VERCEL_ENV: 'development' }, { VERCEL_ENV: '' },
    { ARCHIVE_READER_INVOKE_ROLE_ARN: '' }, { ARCHIVE_READER_INVOKE_ROLE_ARN: role + '-other' },
    { ARCHIVE_READER_INVOKE_ROLE_ARN: 'arn:aws:iam::111111111111:role/website-tools-state-production' },
    { ARCHIVE_READER_FUNCTION_URL: '' }, { ARCHIVE_READER_FUNCTION_URL: functionUrl + '.example' },
    { ARCHIVE_READER_FUNCTION_URL: functionUrl + '/search' }, { ARCHIVE_READER_FUNCTION_URL: functionUrl + '?path=/' },
    { ARCHIVE_READER_FUNCTION_URL: functionUrl.replace('us-east-2', 'us-east-1') },
    { ARCHIVE_READER_FUNCTION_URL: functionUrl.replace('https:', 'http:') }
  ]) {
    const env = { ...production, ...invalid, AWS_ACCESS_KEY_ID: 'unused-fixture', AWS_SECRET_ACCESS_KEY: 'unused-fixture' };
    const handler = createArchiveSessionHandler({ env, provider() { calls++; throw Error('unexpected credentials request'); } });
    const res = await request(handler, { session });
    assert.equal(res.statusCode, 503);
    assert.doesNotMatch(res.body, /credentials|unused-fixture|arn:|lambda-url/);
  }
  assert.equal(calls, 0);
});

test('real Vercel and AWS SDKs request a 900-second invoke-only STS session', async t => {
  // Simulate the identity exchange and the terminal STS call. No network or real credentials.
  const token = 'fixture.' + Buffer.from(JSON.stringify({ exp: Math.floor(Date.now() / 1000) + 300 })).toString('base64url') + '.fixture';
  const previous = process.env.VERCEL_OIDC_TOKEN;
  process.env.VERCEL_OIDC_TOKEN = token;
  t.after(() => { if (previous === undefined) delete process.env.VERCEL_OIDC_TOKEN; else process.env.VERCEL_OIDC_TOKEN = previous; });
  const tokens = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, 'https://oidc.vercel.com/~token');
    tokens.push(JSON.parse(options.body));
    return new Response(JSON.stringify({ token: 'fixture-sts-audience-token' }));
  });
  let stsInput;
  const credentials = fixtureCredentials();
  const provider = options => awsCredentialsProvider({ ...options, roleAssumerWithWebIdentity: async input => {
    stsInput = input;
    return { ...credentials, extra: 'must-not-reach-the-browser' };
  } });
  const handler = createArchiveSessionHandler({ env: production, provider });
  const res = await request(handler, { session: cookie('admin') });
  assert.equal(res.statusCode, 200);
  assert.deepEqual(tokens, [{ token, aud: 'sts.amazonaws.com' }]);
  assert.equal(stsInput.WebIdentityToken, 'fixture-sts-audience-token');
  assert.equal(stsInput.RoleArn, role);
  assert.equal(stsInput.DurationSeconds, 900);
  assert.match(stsInput.RoleSessionName, /^archive-reader-[a-f0-9-]+$/);
  assert.deepEqual(JSON.parse(stsInput.Policy), {
    Version: '2012-10-17', Statement: [
      { Effect: 'Allow', Action: 'lambda:InvokeFunctionUrl', Resource: functionArn, Condition: { StringEquals: { 'lambda:FunctionUrlAuthType': 'AWS_IAM' } } },
      { Effect: 'Allow', Action: 'lambda:InvokeFunction', Resource: functionArn, Condition: { Bool: { 'lambda:InvokedViaFunctionUrl': 'true' } } }
    ]
  });
  assert.deepEqual(JSON.parse(res.body), { url: functionUrl, region: 'us-east-2',
    credentials: { ...credentials, expiration: credentials.expiration.toISOString() } });
});

test('failed issuance, long-lived and incomplete credentials never reach the browser', async () => {
  const session = cookie('admin');
  const credentials = fixtureCredentials();
  for (const result of [undefined, { ...credentials, accessKeyId: 'AKIA' + 'F'.repeat(16) },
    { ...credentials, sessionToken: '' }, { ...credentials, secretAccessKey: '' },
    { ...credentials, expiration: new Date(Date.now() + 3600_000) }, { ...credentials, expiration: new Date(0) }]) {
    const handler = createArchiveSessionHandler({ env: production, provider: () => async () => {
      if (!result) throw Error('private upstream detail');
      return result;
    } });
    const res = await request(handler, { session });
    assert.equal(res.statusCode, 503);
    assert.doesNotMatch(res.body, /fixture|private upstream detail|secretAccessKey|sessionToken/i);
  }
});

test('only the session route exists on the website for cloud search', async () => {
  assert.equal((await request(route, { slug: 'conversation-archive%2Fhome%2Fusage' })).statusCode, 401);
  assert.equal((await request(route, { slug: 'conversation-archive%2Fhome%2Fsession' })).statusCode, 401);
  assert.equal((await request(route, { slug: ['conversation-archive/cloud/session'] })).statusCode, 401);
  assert.equal((await request(route, { slug: 'conversation-archive%2Fcloud%2Fsession' })).statusCode, 401);
  for (const action of ['status', 'search', 'library', 'context', 'conversation', 'coverage']) {
    const res = await request(route, { session: cookie('admin'), slug: ['conversation-archive', 'cloud', action] });
    assert.equal(res.statusCode, 404);
    const home = await request(route, { session: cookie('admin'), slug: ['conversation-archive', 'home', action] });
    assert.equal(home.statusCode, 404);
  }
});

const homeEnv = { ...production, HOME_ARCHIVE_SECRET: randomBytes(32).toString('hex'), HOME_ARCHIVE_IDENTITY: 'b'.repeat(24) };
test('usage requires an admin and a signed, short-lived receipt bound to that session', async t => {
  const events = [];
  const usage = createUsageHandler({ env: homeEnv, record: async event => events.push(event) });
  const session = cookie('admin');
  const issue = async kind => JSON.parse((await request(createTicketHandler(homeEnv), {
    session, headers: { 'x-archive-usage': kind }, body: {}
  })).body);
  const { receipt } = await issue('search');
  assert.ok(receipt);
  const body = { receipt, provider: 'home', reason: 'direct' };
  const headers = { 'content-type': 'application/json' };
  const send = options => request(usage, { session, headers, body, ...options });
  for (const [overrides, code] of [
    [{ session: undefined }, 401], [{ session: cookie('member') }, 403], [{ session: cookie('admin') }, 403],
    [{ method: 'GET' }, 405], [{ headers: { ...headers, origin: 'https://invalid.example' } }, 403],
    [{ headers: { ...headers, 'sec-fetch-site': 'cross-site' } }, 403], [{ headers: {} }, 415],
    [{ body: { ...body, query: 'private' } }, 400], [{ body: { ...body, reason: 'private' } }, 400],
    [{ body: { ...body, provider: 'aws' } }, 400], [{ body: { ...body, provider: 'external' } }, 400],
    [{ body: { ...body, receipt: receipt.slice(0, -64) + '0'.repeat(64) } }, 403],
    [{ body: { ...body, query: 'X'.repeat(400) } }, 413]
  ]) assert.equal((await send(overrides)).statusCode, code);
  assert.equal(events.length, 0);
  await Promise.all([send(), send()]);
  await send({ body: { ...body, provider: 'aws', reason: 'offline' } });
  assert.deepEqual(events, [{ project: 'archive', provider: 'home', reason: 'direct', eventId: receipt.split('.')[2] }]);
  const aws = await issue('aws');
  assert.deepEqual(Object.keys(aws), ['receipt']);
  assert.equal((await send({ body: { ...body, receipt: aws.receipt } })).statusCode, 403);
  const fallback = { provider: 'aws', reason: 'circuit-open', receipt: aws.receipt };
  assert.equal((await send({ body: fallback })).statusCode, 200);
  assert.equal(events.length, 2);
  const failing = createUsageHandler({ env: homeEnv, record: async () => { throw Error('private'); } });
  assert.equal((await request(failing, { session, headers, body })).statusCode, 200);
  const expired = await issue('search');
  const future = Date.now() + 181000;
  t.mock.method(Date, 'now', () => future);
  assert.equal((await send({ body: { ...body, receipt: expired.receipt } })).statusCode, 403);
  assert.equal(events.length, 2);
});

test('only delivered initial searches report a provider once, without private request or result fields', async () => {
  const reports = [];
  let available = true;
  const reader = {
    homeArchive: homeArchiveConfig(homeEnv),
    async cloudJson(url, options) {
      if (url.startsWith('/api/')) {
        assert.equal(options.body, '{}');
        return { response: { ok: true }, data: {
          ticket: 'grant.' + 'b'.repeat(64), receipt: 'fixture', identity: homeEnv.HOME_ARCHIVE_IDENTITY
        } };
      }
      return {
        response: { ok: available, status: available ? 200 : 503, headers: new Headers() },
        data: { snapshot: homeEnv.HOME_ARCHIVE_IDENTITY, result: { hits: ['private answer'] } }
      };
    },
    async invokeCloud() { return { hits: [] }; },
    async fetch(url, options) {
      if (url.endsWith('/session')) {
        assert.equal(options.body, '{}');
        return { ok: true, json: () => ({ receipt: 'fallback' }) };
      }
      assert.equal(url, '/api/tools/conversation-archive/home/usage');
      reports.push(JSON.parse(options.body));
      throw Error('network unavailable');
    }
  };
  vm.runInNewContext(fs.readFileSync(require.resolve('../../api/_lib/archive-reader/home.js'), 'utf8'), reader);
  const requestAction = (action, offset = 0) =>
    reader.invokeArchive(action, { offset, q: 'private search' }, new AbortController().signal);
  for (const action of ['status', 'warmup', 'library', 'context', 'coverage', 'conversation', 'messageMatches']) {
    await reader.reportArchiveSearch(await requestAction(action));
  }
  await reader.reportArchiveSearch(await requestAction('search', 20));
  await requestAction('search'); // abandoned before rendering
  assert.deepEqual(reports, []);
  const local = await requestAction('search');
  available = false;
  const backup = await requestAction('search');
  await reader.reportArchiveSearch(local);
  await reader.reportArchiveSearch(local);
  await reader.reportArchiveSearch(backup);
  await reader.reportArchiveSearch(await requestAction('search'));
  await reader.reportArchiveSearch(await requestAction('search'));
  reader.homeArchive = null;
  await reader.reportArchiveSearch(await requestAction('search'));
  assert.deepEqual(reports, [
    { provider: 'home', reason: 'direct', receipt: 'fixture' },
    { provider: 'aws', reason: 'unavailable', receipt: 'fixture' },
    { provider: 'aws', reason: 'unavailable', receipt: 'fixture' },
    { provider: 'aws', reason: 'circuit-open', receipt: 'fallback' },
    { provider: 'aws', reason: 'aws-only', receipt: 'fallback' }
  ]);
});

test('home search issues independent short-lived signed grants only to production administrators', async () => {
  const handler = createTicketHandler(homeEnv);
  const session = cookie('admin');
  for (const [options, status] of [
    [{}, 401], [{ method: 'GET', session }, 405], [{ session: cookie('member') }, 403],
    [{ session, headers: { 'sec-fetch-site': 'cross-site' } }, 403],
    [{ session, headers: { origin: 'https://other.example', host: 'other.example' } }, 403]
  ]) assert.equal((await request(handler, options)).statusCode, status);
  for (const invalid of [{ VERCEL_ENV: 'preview' }, { HOME_ARCHIVE_MODE: 'aws-only' }, { HOME_ARCHIVE_SECRET: 'short' },
    { HOME_ARCHIVE_IDENTITY: 'wrong' }]) {
    assert.equal((await request(createTicketHandler({ ...homeEnv, ...invalid }), { session })).statusCode, 503);
  }
  const result = await request(handler, { session });
  assert.equal(result.statusCode, 200);
  assert.ok(!result.body.includes(homeEnv.HOME_ARCHIVE_SECRET));
  const { ticket, identity } = JSON.parse(result.body);
  assert.equal(identity, homeEnv.HOME_ARCHIVE_IDENTITY);
  assert.notEqual(ticket, JSON.parse((await request(handler, { session })).body).ticket);
  const [payload, mac] = ticket.split('.');
  assert.equal(mac, createHmac('sha256', homeEnv.HOME_ARCHIVE_SECRET).update(payload).digest('hex'));
  const grant = JSON.parse(Buffer.from(payload, 'base64url'));
  assert.equal(grant.snapshot, identity);
  assert.equal(grant.aud, 'archive:read');
  assert.equal(grant.origin, origin);
  assert.equal(grant.exp - grant.iat, 60);
  const strict = createArchiveSessionHandler({ env: { ...homeEnv, HOME_ARCHIVE_MODE: 'home-only' } });
  assert.equal((await request(strict, { session })).statusCode, 503);
});

test('reader uses home first and only retries unavailable reads on the pinned AWS archive', async () => {
  const homeArchive = homeArchiveConfig(homeEnv);
  const requests = [];
  let outcome = 'ok';
  const reader = {
    homeArchive,
    async cloudJson(url, options) {
      requests.push({ url, ...options });
      if (url.startsWith('/api/')) return {
        response: { ok: true }, data: { identity: homeArchive.identity, ticket: 'grant.' + 'a'.repeat(64) }
      };
      if (outcome === 'offline') throw Error('unavailable');
      const status = { ok: 200, invalid: 400, denied: 403, busy: 503, strict: 503 }[outcome];
      return {
        response: { ok: status === 200, status, headers: new Headers({ 'X-Archive-Mode': outcome === 'strict' ? 'home-only' : 'home-first' }) },
        data: { snapshot: homeArchive.identity, result: { provider: 'home' } }
      };
    },
    async invokeCloud(action, args) {
      requests.push({ action, ...args });
      assert.equal(args.snapshot, homeArchive.identity);
      return { provider: 'aws' };
    }
  };
  vm.runInNewContext(fs.readFileSync(require.resolve('../../api/_lib/archive-reader/home.js'), 'utf8'), reader);
  const search = () => reader.invokeArchive('search', { q: 'private phrase' }, new AbortController().signal);
  assert.equal((await search()).provider, 'home');
  assert.equal(requests[0].body, '{}');
  assert.equal(requests[1].url, homeArchive.endpoint);
  assert.ok(requests[1].headers.Authorization.startsWith('Bearer grant.'));
  assert.equal(requests[1].redirect, 'error');
  assert.equal(requests[1].credentials, 'omit');
  assert.equal(JSON.parse(requests[1].body).q, 'private phrase');
  for (outcome of ['invalid', 'denied', 'strict', 'offline']) await assert.rejects(search);
  assert.equal(requests.filter(x => x.action).length, 0);
  for (outcome of ['busy', 'offline', 'offline']) assert.equal((await search()).provider, 'aws');
  assert.deepEqual(requests.slice(-2).map(x => x.action), ['search', 'search'], 'two failures skip home during cooldown');
  await assert.rejects(() => reader.invokeArchive('search', {}, AbortSignal.abort()), /source changed/);
});
