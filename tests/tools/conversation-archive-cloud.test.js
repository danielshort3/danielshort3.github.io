'use strict';

const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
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

async function request(handler, { method = 'POST', session, headers, slug = ['conversation-archive', 'cloud', 'session'] } = {}) {
  const req = { method, url: '/api/tools/conversation-archive/cloud/session', query: { slug },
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
  assert.equal((await request(route, { slug: ['conversation-archive/cloud/session'] })).statusCode, 401);
  assert.equal((await request(route, { slug: 'conversation-archive%2Fcloud%2Fsession' })).statusCode, 401);
  for (const action of ['status', 'search', 'library', 'context', 'conversation', 'coverage']) {
    const res = await request(route, { session: cookie('admin'), slug: ['conversation-archive', 'cloud', action] });
    assert.equal(res.statusCode, 404);
  }
});
