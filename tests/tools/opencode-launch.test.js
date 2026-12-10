'use strict';

const assert = require('node:assert/strict');
const { createHmac, randomBytes } = require('node:crypto');
const { test } = require('node:test');
const config = require('../../vercel.json');
const route = require('../../api/tools/[...slug]');
const { COOKIE_NAME, createSessionFromClaims } = require('../../api/_lib/tools-auth-session');

const site = 'https://www.danielshort.me';
const gateway = 'https://daniel-pc.tail9686c5.ts.net';
const endpoint = '/api/tools/opencode/launch';

async function request(cookie, origin = site, method = 'POST', url = endpoint) {
  const req = { method, url, headers: { host: 'www.danielshort.me', 'x-forwarded-proto': 'https', origin, cookie } };
  const res = {
    headers: {},
    setHeader(key, value) { this.headers[key] = value; },
    end(body) { this.body = JSON.parse(body); }
  };
  await route(req, res);
  return res;
}

test('OpenCode signs canonical, short-lived launch tickets for the existing administrator roles', async t => {
  const keys = ['OPENCODE_LAUNCH_SECRET', 'TOOLS_SESSION_SECRETS', 'TOOLS_ADMIN_GROUPS', 'TOOLS_ADMIN_EMAILS'];
  const original = keys.map(key => process.env[key]);
  t.after(() => keys.forEach((key, i) => {
    if (original[i] === undefined) delete process.env[key]; else process.env[key] = original[i];
  }));
  const secret = randomBytes(32).toString('base64url');
  Object.assign(process.env, { OPENCODE_LAUNCH_SECRET: secret, TOOLS_SESSION_SECRETS: randomBytes(32).toString('base64url'),
    TOOLS_ADMIN_GROUPS: 'release-admin', TOOLS_ADMIN_EMAILS: 'admin@example.test' });
  const cookie = claims => COOKIE_NAME + '=' + createSessionFromClaims({ sub: 'operator', ...claims }).value;
  const admin = cookie({ 'cognito:groups': ['release-admin'] });
  assert.equal((await request(admin, site, 'GET')).statusCode, 405);
  assert.equal((await request('')).statusCode, 401);
  assert.equal((await request(cookie({}))).statusCode, 403);
  assert.equal((await request(cookie({ email: 'admin@example.test', email_verified: false }))).statusCode, 403);
  for (const origin of ['', 'null', 'https://preview.invalid']) assert.equal((await request(admin, origin)).statusCode, 403);
  for (const path of ['/api/tools/opencode', endpoint + '/x']) assert.equal((await request(admin, site, 'POST', path)).statusCode, 404);
  assert.equal((await request(cookie({ email: 'admin@example.test', email_verified: true }))).statusCode, 200);
  const res = await request(admin);
  assert.equal(res.headers['Cache-Control'], 'no-store');
  assert.equal(res.body.launchUrl, gateway + '/opencode-launch');
  const [data, sig] = res.body.ticket.split('.');
  assert.equal(sig, createHmac('sha256', secret).update(data).digest('base64url'));
  const claims = JSON.parse(Buffer.from(data, 'base64url'));
  assert.equal(claims.v, 1);
  assert.equal(claims.iss, site);
  assert.equal(claims.origin, site);
  assert.equal(claims.aud, 'home-opencode');
  assert.equal(claims.sub, 'operator');
  assert.equal(claims.exp - claims.iat, 60);
  assert.match(claims.jti, /^[\w-]{22}$/);
  assert.notEqual(res.body.ticket, (await request(admin)).body.ticket);
  process.env.OPENCODE_LAUNCH_SECRET = 'short';
  assert.equal((await request(admin)).statusCode, 503);
});

test('both deployment routes allow the authenticated cross-origin form handoff and exclude the generic CSP', () => {
  const generic = config.headers.find(rule => rule.source.startsWith('/:path((?!'));
  for (const path of ['/tools/opencode', '/tools/opencode.html']) {
    assert.equal(config.rewrites.find(rule => rule.source === path).destination, '/pages/opencode');
    const headers = Object.fromEntries(config.headers.find(rule => rule.source === path).headers.map(h => [h.key, h.value]));
    assert.ok(headers['Content-Security-Policy'].includes("form-action 'self' " + gateway + ';'));
    assert.equal(headers['Referrer-Policy'], 'strict-origin-when-cross-origin');
    assert.match(headers['Cache-Control'], /no-store/);
    assert.match(headers['X-Robots-Tag'], /noindex/);
    assert.ok(!new RegExp('^' + generic.source.slice('/:path'.length) + '$').test(path.slice(1)));
  }
  assert.equal(config.rewrites.find(rule => rule.source === endpoint).destination, '/api/tools/opencode%2Flaunch');
});
