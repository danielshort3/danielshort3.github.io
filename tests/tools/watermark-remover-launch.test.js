'use strict';

const assert = require('node:assert/strict');
const { createHmac, generateKeyPairSync, randomBytes, sign } = require('node:crypto');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');
const route = require('../../api/tools/[...slug]');
const { COOKIE_NAME, createSessionFromClaims } = require('../../api/_lib/tools-auth-session');

const SITE_ORIGIN = 'https://www.danielshort.me';
const GPU_ORIGIN = 'https://daniel-pc.tail9686c5.ts.net:8443';
const LAUNCH_API = '/api/tools/watermark-remover';
const LAUNCH_PATH = '/home-tools/watermark/session';

function request({ method = 'POST', origin = SITE_ORIGIN, cookie = '', bearer = '', url = LAUNCH_API } = {}) {
  const req = {
    method,
    url,
    headers: { host: 'www.danielshort.me', 'x-forwarded-proto': 'https', origin, cookie }
  };
  if (bearer) req.headers.authorization = 'Bearer ' + bearer;
  const res = {
    headers: {},
    setHeader(name, value) { this.headers[name] = value; },
    end(value) { this.body = JSON.parse(value); }
  };
  return route(req, res).then(() => res);
}

function configureEnvironment(t, configured) {
  t.mock.method(require('../../api/_lib/processing-usage'), 'recordUsage', async () => true);
  const original = Object.fromEntries(Object.keys(configured).map((key) => [key, process.env[key]]));
  t.after(() => {
    for (const [key, value] of Object.entries(original)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });
  Object.assign(process.env, configured);
}

test('launch endpoint validates the Tools administrator cookie, origin, configuration and scoped ticket', async (t) => {
  const secret = randomBytes(32).toString('base64url');
  const configured = {
    HOME_GPU_WATERMARK_SECRET: secret,
    HOME_GPU_WATERMARK_ORIGIN: GPU_ORIGIN,
    TOOLS_SESSION_SECRETS: randomBytes(32).toString('base64url'),
    TOOLS_ADMIN_EMAILS: 'verified-admin@example.test',
    TOOLS_ADMIN_GROUPS: 'admin',
    NODE_ENV: 'production',
    VERCEL: '1',
    VERCEL_ENV: 'production'
  };
  configureEnvironment(t, configured);
  const cookie = (claims) => `${COOKIE_NAME}=${createSessionFromClaims(claims).value}`;
  const admin = cookie({ sub: 'fixture-admin', 'cognito:groups': ['admin'] });
  const nonAdmin = cookie({ sub: 'fixture-member', email: 'verified-admin@example.test' });

  assert.equal((await request({ method: 'GET' })).statusCode, 405);
  assert.equal((await request({ origin: 'https://unknown.example', cookie: admin })).statusCode, 403);
  assert.equal((await request({ origin: '', cookie: admin })).statusCode, 403);
  assert.equal((await request()).statusCode, 401);
  assert.equal((await request({ cookie: nonAdmin })).statusCode, 403);
  assert.equal((await request({ cookie: admin, url: LAUNCH_API + '/unexpected' })).statusCode, 404);

  const first = await request({ cookie: admin });
  assert.equal(first.statusCode, 200);
  assert.equal(first.headers['Cache-Control'], 'no-store');
  assert.equal(first.body.launchUrl, GPU_ORIGIN + LAUNCH_PATH);
  const [claimsPart, signature] = first.body.ticket.split('.');
  const claims = JSON.parse(Buffer.from(claimsPart, 'base64url'));
  assert.deepEqual(Object.keys(claims).sort(), ['aud', 'exp', 'iat', 'jti', 'origin', 'sub', 'v']);
  assert.equal(claims.sub, 'fixture-admin');
  assert.equal(claims.v, 1);
  assert.equal(claims.aud, 'home-gpu-watermark');
  assert.equal(claims.origin, SITE_ORIGIN);
  assert.equal(claims.exp - claims.iat, 60);
  assert.ok(Math.abs(claims.iat - Math.floor(Date.now() / 1000)) < 2);
  assert.match(claims.jti, /^[\w-]{22}$/);
  assert.equal(signature, createHmac('sha256', secret).update(claimsPart, 'ascii').digest('base64url'));
  assert.notEqual((await request({ cookie: admin })).body.ticket, first.body.ticket);

  for (const origin of [
    'http://127.0.0.1:8788',
    'https://bad.example',
    GPU_ORIGIN + '/path',
    GPU_ORIGIN + '?test=yes',
    'https://example@daniel-pc.tail9686c5.ts.net:8443'
  ]) {
    process.env.HOME_GPU_WATERMARK_ORIGIN = origin;
    assert.equal((await request({ cookie: admin })).statusCode, 503, origin);
  }

  delete process.env.VERCEL;
  delete process.env.VERCEL_ENV;
  process.env.NODE_ENV = 'development';
  process.env.HOME_GPU_WATERMARK_ORIGIN = 'http://127.0.0.1:8788';
  assert.equal((await request({ cookie: admin })).body.launchUrl, 'http://127.0.0.1:8788' + LAUNCH_PATH);
  process.env.HOME_GPU_WATERMARK_SECRET = '';
  assert.equal((await request({ cookie: admin })).statusCode, 503);
});

test('launch accepts only a verified Cognito administrator ID token when the Tools cookie is unavailable', async (t) => {
  const issuer = 'https://cognito-idp.example.test/watermark';
  const clientId = 'watermark-tools-fixture';
  configureEnvironment(t, {
    HOME_GPU_WATERMARK_SECRET: randomBytes(32).toString('base64url'),
    HOME_GPU_WATERMARK_ORIGIN: GPU_ORIGIN,
    TOOLS_SESSION_SECRETS: '',
    TOOLS_SESSION_SECRET: '',
    TOOLS_COGNITO_ISSUER: issuer,
    TOOLS_COGNITO_CLIENT_ID: clientId,
    TOOLS_ADMIN_EMAILS: 'verified-admin@example.test',
    TOOLS_ADMIN_GROUPS: 'admin'
  });

  const { publicKey, privateKey } = generateKeyPairSync('rsa', { modulusLength: 2048 });
  const kid = 'watermark-fixture';
  t.mock.method(globalThis, 'fetch', async (url) => {
    assert.equal(url, issuer + '/.well-known/jwks.json');
    return { ok: true, async json() { return { keys: [{ ...publicKey.export({ format: 'jwk' }), kid }] }; } };
  });
  const encode = (value) => Buffer.from(JSON.stringify(value)).toString('base64url');
  const issue = (claims) => {
    const payload = {
      iss: issuer, aud: clientId, token_use: 'id', exp: Math.floor(Date.now() / 1000) + 300,
      sub: 'fixture-cognito-admin', 'cognito:groups': ['admin'], ...claims
    };
    const signingInput = encode({ alg: 'RS256', kid }) + '.' + encode(payload);
    return signingInput + '.' + sign('RSA-SHA256', Buffer.from(signingInput), privateKey).toString('base64url');
  };
  const adminToken = issue();
  assert.equal((await request({ bearer: adminToken })).statusCode, 200);
  const accept = await request({ bearer: adminToken, cookie: COOKIE_NAME + '=unavailable' });
  assert.equal(accept.statusCode, 200);
  assert.equal(accept.body.launchUrl, GPU_ORIGIN + LAUNCH_PATH);
  assert.equal(JSON.parse(Buffer.from(accept.body.ticket.split('.')[0], 'base64url')).sub, 'fixture-cognito-admin');

  const member = { 'cognito:groups': [], email: 'verified-admin@example.test' };
  const badSignature = adminToken.split('.').slice(0, 2).join('.') + '.' + Buffer.alloc(256).toString('base64url');
  for (const [options, status] of [
    [{ bearer: issue({ ...member, email_verified: false }) }, 403],
    [{ bearer: issue({ aud: 'wrong-client' }) }, 401],
    [{ bearer: badSignature }, 401],
    [{ bearer: adminToken, origin: 'https://unknown.example' }, 403]
  ]) {
    const rejected = await request(options);
    assert.equal(rejected.statusCode, status);
    assert.equal(rejected.body.ticket, undefined);
  }
  assert.equal((await request({ bearer: issue({ ...member, email_verified: true }) })).statusCode, 200);
});

function browserFixture() {
  const submissions = [];
  const frames = [];

  function element(tag) {
    const listeners = new Map();
    const node = {
      children: [], style: {}, dataset: {},
      addEventListener(type, callback) { listeners.set(type, callback); },
      emit(type, event = {}) { return listeners.get(type)?.(event); },
      focus() { this.focused = true; },
      setAttribute(name, value) { this[name] = String(value); },
      removeAttribute(name) { delete this[name]; },
      append(...nodes) {
        for (const child of nodes) {
          child.parent = this;
          this.children.push(child);
        }
      },
      remove() {
        if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this);
        this.parent = null;
      }
    };
    if (tag === 'form') node.submit = () => submissions.push({
      method: node.method.toUpperCase(), action: node.action, target: node.target,
      fields: Object.fromEntries(node.children.map(input => [input.name, input.value]))
    });
    if (tag === 'iframe') {
      node.getBoundingClientRect = () => ({ top: node.top ?? 260 });
      node.contentWindow = { postMessage(data, origin) { node.lastMessage = { ...data, origin }; } };
      frames.push(node);
    }
    return node;
  }

  const root = element();
  const controls = Object.fromEntries(['open', 'standalone', 'panel', 'status'].map(name => [name, element()]));
  root.querySelector = selector => controls[selector.match(/^\[data-watermark-([\w-]+)\]$/)?.[1]];
  root.append(...Object.values(controls));
  const document = Object.assign(element(), { readyState: 'complete', querySelector: () => root, createElement: element });
  const window = Object.assign(element(), {
    location: new URL(SITE_ORIGIN), innerHeight: 900,
    getComputedStyle: node => node.style,
    requestAnimationFrame: callback => setImmediate(callback)
  });
  let user = null;
  let issued = 0;
  let launchUrl = GPU_ORIGIN + LAUNCH_PATH;
  window.ToolsAuth = {
    getAuth: () => user, authIsValid: Boolean, isAdmin: auth => auth.admin, getUser: auth => auth,
    fetchWithAuth: async (url, options) => {
      assert.equal(url, LAUNCH_API);
      assert.equal(options.method, 'POST');
      const ticket = 'fixture.signature' + (++issued);
      return { ok: true, json: async () => ({ ok: true, ticket, launchUrl }) };
    }
  };
  const controller = readFileSync(path.join(__dirname, '../../js/tools/watermark-remover.js'), 'utf8');
  const timer = (fn, delay) => setTimeout(fn, delay).unref();
  vm.runInNewContext(controller, { document, window, URL, AbortController, setTimeout: timer, clearTimeout });
  const settled = () => new Promise(resolve => setImmediate(resolve));
  return { ...controls, frames, submissions, window,
    issued: () => issued,
    setDestination: url => { launchUrl = url; },
    async auth(value) { user = value; document.emit('tools:auth-changed'); await settled(); },
    async click(button) { button.emit('click'); await settled(); },
    message(frame, data, origin = GPU_ORIGIN, source = frame.contentWindow) {
      window.emit('message', { origin, source, data });
    }
  };
}

test('only administrators auto-launch an inline workspace and signed-in frames can close and reopen', async () => {
  const ui = browserFixture();
  for (const user of [null, { sub: 'member', admin: false }]) {
    await ui.auth(user);
    for (const button of [ui.open, ui.standalone]) {
      assert.equal(button.hidden, true);
      assert.equal(button.disabled, true);
    }
    assert.equal(ui.issued(), 0);
  }
  const admin = { sub: 'admin', admin: true };
  await ui.auth(admin);
  await ui.auth(admin);
  const [frame] = ui.frames;
  assert.ok(frame.parent);
  assert.equal(frame.name, 'watermark-workspace');
  assert.deepEqual(ui.submissions, [{
    method: 'POST', action: GPU_ORIGIN + LAUNCH_PATH, target: frame.name,
    fields: { ticket: 'fixture.signature1', embed: '1' }
  }]);

  const resize = { type: 'watermark:resize', height: 870 };
  const initial = frame.height;
  ui.message(frame, resize, 'https://other.example.test');
  ui.message(frame, resize, GPU_ORIGIN, {});
  assert.equal(frame.height, initial);
  ui.message(frame, { type: 'watermark:ready' });
  ui.message(frame, resize);
  assert.equal(frame.height, '870');
  assert.equal(frame.hidden, false);
  assert.equal(ui.standalone.hidden, true);
  ui.message(frame, { type: 'watermark:closed' });
  assert.equal(frame.parent, null);
  await ui.click(ui.open);
  assert.equal(ui.submissions.at(-1).fields.ticket, 'fixture.signature2');
  assert.equal(ui.submissions.at(-1).target, frame.name);
  const active = ui.frames.at(-1);
  ui.message(active, { type: 'watermark:ready' });
  await ui.auth(null);
  assert.equal(active.hidden, true);
  assert.deepEqual(active.lastMessage, { type: 'watermark:disconnect', origin: GPU_ORIGIN });
});

test('the inline worker receives only viewport geometry for the active tool scrollport', async () => {
  const ui = browserFixture();
  await ui.auth({ sub: 'admin', admin: true });
  const [frame] = ui.frames;
  frame.parentElement = {
    style: { overflowY: 'auto' }, clientTop: 2, clientHeight: 575,
    getBoundingClientRect: () => ({ top: 190 })
  };
  ui.message(frame, { type: 'watermark:ready' });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(frame.lastMessage, { type: 'watermark:viewport', origin: GPU_ORIGIN, top: 0, height: 575 });
  frame.top = -124;
  ui.window.emit('scroll');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(frame.lastMessage.top, 316);
  frame.parentElement.style.overflowY = 'visible';
  ui.window.emit('resize');
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(frame.lastMessage, { type: 'watermark:viewport', origin: GPU_ORIGIN, top: 124, height: 900 });
  ui.window.emit('scroll');
  await ui.auth(null);
  assert.equal(frame.lastMessage.type, 'watermark:disconnect');
});

test('a failed workspace offers explicit standalone launch with a fresh ticket', async () => {
  const ui = browserFixture();
  await ui.auth({ sub: 'admin', admin: true });
  const [frame] = ui.frames;
  assert.equal(ui.standalone.hidden, true);
  ui.message(frame, { type: 'watermark:error', message: 'This browser could not open the workspace.' });
  assert.equal(ui.standalone.hidden, false);
  assert.equal(ui.submissions.length, 1);
  await ui.click(ui.standalone);
  const standalone = ui.submissions.at(-1);
  assert.equal(ui.submissions.length, 2);
  assert.notEqual(standalone.target, 'watermark-workspace');
  assert.equal(standalone.action, GPU_ORIGIN + LAUNCH_PATH);
  assert.deepEqual(standalone.fields, { ticket: 'fixture.signature2' });
});

test('the controller never posts a ticket to an unexpected destination', async () => {
  const ui = browserFixture();
  ui.setDestination('https://other.example.test' + LAUNCH_PATH);
  await ui.auth({ sub: 'admin', admin: true });
  assert.equal(ui.issued(), 1);
  assert.equal(ui.submissions.length, 0);
});

test('both launch page aliases allow the intended worker form and frame', () => {
  const config = require('../../vercel.json');
  const routes = ['/tools/watermark-remover', '/tools/watermark-remover.html'];
  for (const source of routes) {
    assert.equal(config.rewrites.find((rule) => rule.source === source).destination, '/pages/watermark-remover');
    const headers = config.headers.find((rule) => rule.source === source).headers;
    assert.equal(headers.find((header) => header.key === 'X-Robots-Tag').value, 'noindex, nofollow');
    const policy = headers.find((header) => header.key === 'Content-Security-Policy').value;
    assert.ok(policy.includes(`form-action 'self' ${GPU_ORIGIN}/home-tools/watermark/;`));
    const frameRule = policy.split(';').map(rule => rule.trim()).find(rule => rule.startsWith('frame-src '));
    assert.ok(frameRule.split(/\s+/).some(source => source === GPU_ORIGIN || source === GPU_ORIGIN + '/home-tools/watermark/'));
  }
});
