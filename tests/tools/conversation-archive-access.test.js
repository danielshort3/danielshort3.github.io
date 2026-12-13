'use strict';

const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
const fs = require('node:fs');
const { once } = require('node:events');
const path = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const route = require('../../api/tools/[...slug]');
const { COOKIE_NAME, createSessionFromClaims } = require('../../api/_lib/tools-auth-session');
const { getArchiveFunctionOrigin } = require('../../api/_lib/archive-reader-origin');
const { createLocalServer } = require('../../build/dev');

const root = path.resolve(__dirname, '../..');
const canonical = '/tools/conversation-archive';
const origin = 'https://www.danielshort.me';
process.env.TOOLS_SESSION_SECRETS = randomBytes(32).toString('hex');
process.env.TOOLS_ADMIN_GROUPS = 'admin';
process.env.TOOLS_ADMIN_EMAILS = 'owner@fixture.example';
delete process.env.ARCHIVE_READER_FUNCTION_URL;

function cookieFor(claims) {
  return COOKIE_NAME + '=' + createSessionFromClaims({ sub: 'archive-test', ...claims }).value;
}

async function request({ method = 'GET', action, cookie, headers = {}, slug, url, query } = {}) {
  const res = {
    headers: {},
    setHeader(name, value) { this.headers[name.toLowerCase()] = value; },
    removeHeader(name) { delete this.headers[name.toLowerCase()]; },
    end(body) { this.body = body; }
  };
  const parts = slug || ['conversation-archive', ...(action ? [action] : [])];
  const req = {
    method, url: url || (action || slug ? '/api/tools/' + parts.join('/') : canonical),
    headers: { host: 'www.danielshort.me', 'x-forwarded-proto': 'https', accept: 'text/html', cookie, ...headers },
    query: query || { slug: parts }
  };
  await route(req, res);
  assert.match(res.headers['cache-control'], /no-store/);
  return res;
}

test('all document and companion entry points check the real Tools session', async () => {
  const ordinary = cookieFor({ 'cognito:groups': ['member'] });
  const unverified = cookieFor({ email: 'owner@fixture.example', email_verified: false });
  for (const action of [undefined, 'companion']) {
    for (const [cookie, status] of [[undefined, 401], [COOKIE_NAME + '=invalid', 401], [ordinary, 403], [unverified, 403]]) {
      const result = await request({ action, cookie });
      assert.equal(result.statusCode, status);
      assert.equal(result.headers['cdn-cache-control'], 'no-store');
      assert.match(result.headers['x-robots-tag'], /noindex/);
      assert.equal(result.headers['x-frame-options'], 'DENY');
      assert.equal(result.headers['content-disposition'], undefined);
      if (action) {
        assert.equal(typeof JSON.parse(result.body).error, 'string');
      } else {
        assert.match(result.body, status === 401 ? />Sign in<\/button>/ : />Switch account<\/button>/);
        assert.match(result.body, /\/js\/accounts\/tools-auth\.js/);
        assert.match(result.body, /data-personal-detail-panel="tools"[\s\S]*class="tool-workspace-card" data-archive-access=/);
        assert.doesNotMatch(result.body, /<iframe|type="file"|id="appShell"|\/api\/tools\/conversation-archive\/cloud/);
      }
      const head = await request({ method: 'HEAD', action, cookie });
      assert.equal(head.statusCode, status);
      assert.equal(head.body, undefined);
    }
  }
});

test('only a verified administrator receives the server-only artifacts', async () => {
  const admin = cookieFor({ 'cognito:groups': ['admin'] });
  const owner = cookieFor({ email: 'owner@fixture.example', email_verified: true });
  for (const cookie of [admin, owner]) {
    const head = await request({ method: 'HEAD', cookie });
    assert.equal(head.statusCode, 200);
    assert.equal(head.body, undefined);
    assert.equal(head.headers['cross-origin-resource-policy'], 'same-origin');
    assert.match(head.headers['content-security-policy'], /connect-src 'self';/);
    assert.match(head.headers['content-security-policy'], /frame-src 'self';/);
    assert.equal(head.headers['x-frame-options'], 'DENY');
    assert.match(head.headers['content-security-policy'], /frame-ancestors 'none'/);
  }
  const page = await request({ cookie: admin });
  assert.match(page.body, /data-site-shell-header/);
  assert.match(page.body, /data-site-tab-rail/);
  assert.match(page.body, /data-personal-detail-panel="tools"[\s\S]*data-personal-tool-header="conversation-archive"[\s\S]*<main id="main"[^>]*>[\s\S]*class="tool-workspace-card archive-reader-card"[\s\S]*<iframe id="archive-reader"/);
  assert.match(page.body, /href="\/tools" aria-label="Back to tool library"/);
  const manifest = JSON.parse(page.body.toString().match(/<script [^>]*id="site-route-manifest"[^>]*>([^<]+)<\/script>/)[1]);
  assert.equal(manifest.id, 'tools:conversation-archive');
  assert.equal(manifest.navigation, 'hard');
  assert.ok(manifest.scripts.some(src => /^\/dist\/site-shell\.[a-f0-9]+\.js$/.test(src)));
  assert.equal(manifest.scripts.some(src => /analytics|site-consent/.test(src)), false);
  assert.match(page.body, /<iframe [^>]*data-src="\/api\/tools\/conversation-archive"/);
  assert.doesNotMatch(page.body, /id="pick"|id="appShell"|googletagmanager|tools-account-ui/);
  const reader = await request({ cookie: admin, url: '/api' + canonical, headers: {
    'sec-fetch-site': 'same-origin', 'sec-fetch-mode': 'navigate', 'sec-fetch-dest': 'iframe'
  } });
  assert.equal(reader.statusCode, 200);
  assert.deepEqual(reader.body, fs.readFileSync(path.join(root, 'api/_lib/archive-reader/reader.html')));
  assert.equal(reader.headers['content-type'], 'text/html; charset=utf-8');
  assert.equal(reader.headers['x-frame-options'], 'SAMEORIGIN');
  assert.match(reader.headers['content-security-policy'], /frame-ancestors 'self'/);
  assert.match(reader.headers['content-security-policy'], /frame-src blob:/);
  const direct = await request({ cookie: admin, url: '/api' + canonical, headers: {
    'sec-fetch-mode': 'navigate', 'sec-fetch-dest': 'document'
  } });
  assert.equal(direct.statusCode, 302);
  assert.equal(direct.headers.location, canonical);
  assert.doesNotMatch(reader.body.toString(), /<script[^>]+src=["'][^"']*(googletagmanager|analytics|tools-account-ui)/i);
  const download = await request({ cookie: admin, slug: ['conversation-archive/companion'] });
  assert.equal(download.statusCode, 200);
  assert.equal(download.headers['content-type'], 'application/zip');
  assert.match(download.headers['content-disposition'], /^attachment;/);
  assert.deepEqual(download.body, fs.readFileSync(path.join(root, 'api/_lib/archive-reader/companion.zip')));
  assert.equal(download.body.readUInt32LE(0), 0x04034b50);
});

test('an origin-rejected document offers a native path back to Tools in the public access panel', async () => {
  const response = await request({ headers: {
    origin: 'https://foreign.example', 'sec-fetch-site': 'cross-site', 'sec-fetch-mode': 'navigate', 'sec-fetch-dest': 'document'
  } });
  assert.equal(response.statusCode, 403);
  assert.match(response.body, /data-personal-detail-panel="tools"[\s\S]*class="tool-workspace-card"[\s\S]*<a class="btn-primary" href="\/tools">Open Tools<\/a>/);
  assert.doesNotMatch(response.body, /<iframe|id="sign-in"|type="file"/);
});

test('foreign fetches, embedding and writes cannot download the reader', async () => {
  const cookie = cookieFor({ 'cognito:groups': ['admin'] });
  for (const headers of [
    { origin: 'https://foreign.example' }, { 'sec-fetch-site': 'same-site', 'sec-fetch-mode': 'no-cors' },
    { 'sec-fetch-site': 'cross-site', 'sec-fetch-mode': 'navigate', 'sec-fetch-dest': 'iframe' }
  ]) {
    for (const url of [canonical, '/api' + canonical]) assert.equal((await request({ cookie, headers, url })).statusCode, 403);
  }
  assert.equal((await request({ cookie, headers: { origin }, method: 'HEAD' })).statusCode, 200);
  for (const method of ['POST', 'PUT', 'DELETE']) assert.equal((await request({ cookie, method })).statusCode, 405);
});

test('the reader can only connect to its own origin and the configured private AWS endpoint', async () => {
  const allowed = 'https://a1b2c3.lambda-url.us-east-2.on.aws';
  const cookie = cookieFor({ 'cognito:groups': ['admin'] });
  try {
    for (const [value, expected] of [[allowed + '/', allowed], [allowed + ':443', ''], [allowed + '.unrelated.example', ''],
      [allowed.replace('https://', 'https://user@'), ''], [allowed.replace('us-east-2', 'us-east-1'), ''], ['', '']]) {
      process.env.ARCHIVE_READER_FUNCTION_URL = value;
      assert.equal(getArchiveFunctionOrigin(), expected);
      const head = await request({ method: 'HEAD', cookie, url: '/api' + canonical });
      const policy = head.headers['content-security-policy'];
      assert.equal(policy.split(';').map(s => s.trim()).find(s => s.startsWith('connect-src')), "connect-src 'self'" + (expected ? ' ' + expected : ''));
      assert.doesNotMatch(policy, /localhost|127\.0\.0\.1|tailscale|\*\.lambda-url/i);
    }
  } finally {
    delete process.env.ARCHIVE_READER_FUNCTION_URL;
  }
});

test('the configured private reader allows only the archive path and never embeds its signing secret', async t => {
  const env = { VERCEL_ENV: 'production', HOME_ARCHIVE_IDENTITY: 'a'.repeat(24),
    HOME_ARCHIVE_SECRET: randomBytes(32).toString('hex'), ARCHIVE_READER_FUNCTION_URL: 'https://abc.lambda-url.us-east-2.on.aws' };
  const oldEnv = process.env;
  process.env = { ...oldEnv, ...env };
  t.after(() => { process.env = oldEnv; });
  const cookie = cookieFor({ 'cognito:groups': ['admin'] });
  for (const mode of ['home-first', 'home-only']) {
    process.env.HOME_ARCHIVE_MODE = mode;
    const reader = await request({ cookie, url: '/api' + canonical });
    assert.equal(reader.statusCode, 200);
    const policy = reader.headers['content-security-policy'];
    assert.ok(policy.includes('https://daniel-pc.tail9686c5.ts.net:8443/home-archive/'));
    assert.equal(policy.includes(env.ARCHIVE_READER_FUNCTION_URL), mode !== 'home-only');
    const embedded = reader.body.match(/<meta http-equiv="Content-Security-Policy" content="([^"]+)"/i);
    assert.ok(embedded);
    assert.equal(embedded[1].match(/connect-src [^;]+;/)[0], policy.match(/connect-src [^;]+;/)[0]);
    assert.ok(!reader.body.includes(env.HOME_ARCHIVE_SECRET));
    assert.ok(reader.body.includes('await invokeArchive(action,args,signal)'));
    assert.ok(reader.body.includes('if(!more&&!restoring){if(cloudMode)reportArchiveSearch(data);'));
    assert.ok(reader.body.includes('Search private conversations'));
    const script = reader.body.match(/<script[^>]*>([\s\S]*?)<\/script>/)[1];
    assert.doesNotThrow(() => new vm.Script(script));
  }
});

test('local HTTP routing enforces access for aliases, bookmarks and direct asset requests', async t => {
  const server = createLocalServer({ envDir: __dirname });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(async () => {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  });
  const base = 'http://127.0.0.1:' + server.address().port;
  for (const pathname of [canonical, canonical + '.html', '/api' + canonical, '/api' + canonical + '/companion']) {
    const anonymous = await fetch(base + pathname, { headers: { Accept: 'text/html' } });
    assert.equal(anonymous.status, 401, pathname);
    assert.match(anonymous.headers.get('cache-control'), /no-store/);
    assert.doesNotMatch(await anonymous.text(), /id="appShell"|type="file"/);
    const admin = await fetch(base + pathname, { method: 'HEAD', headers: { cookie: cookieFor({ 'cognito:groups': ['admin'] }) } });
    assert.equal(admin.status, 200, pathname);
  }
  for (const pathname of ['/api/_lib/archive-reader/tool.html', '/api/_lib/archive-reader/reader.html', '/api/_lib/archive-reader/companion.zip']) {
    assert.equal((await fetch(base + pathname)).status, 404, pathname);
  }
  const redirect = await fetch(base + '/pages/conversation-archive.html', { redirect: 'manual' });
  assert.equal(redirect.status, 308);
  assert.equal(redirect.headers.get('location'), canonical);
});

test('unauthorized page signs in through Tools and returns to the canonical page', async () => {
  const script = fs.readFileSync(path.join(root, 'js/tools/conversation-archive-sign-in.js'), 'utf8');
  const signIns = [], requests = [], redirects = [];
  let click;
  const button = { closest: () => ({ dataset: { archiveAccess: '401' } }), addEventListener(name, handler) { if (name === 'click') click = handler; } };
  const doc = { body: { dataset: { access: '401' } }, getElementById(id) { return id === 'sign-in' ? button : {}; } };
  const auth = { getAuth: () => null, signIn: async ({ returnTo }) => signIns.push(returnTo) };
  const context = { document: doc, window: { ToolsAuth: auth, location: { replace: v => redirects.push(v) } },
    fetch: async (url, options) => { requests.push([url, options.method]); return { ok: true }; } };
  vm.runInNewContext(script, context);
  await click();
  assert.deepEqual(signIns, [canonical]);
  assert.deepEqual(requests, []);
  auth.getAuth = () => ({ idToken: 'ephemeral-test-token' });
  auth.authIsValid = () => true;
  vm.runInNewContext(script, context);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(requests, [['/api/tools/auth/exchange', 'POST'], [canonical, 'HEAD']]);
  assert.deepEqual(redirects, [canonical]);
});

test('clean links and API aliases reach the private handler without a public reader copy', () => {
  const config = require('../../vercel.json');
  const rewrite = source => config.rewrites.find(rule => rule.source === source)?.destination;
  for (const source of [canonical, canonical + '.html']) assert.equal(rewrite(source), '/api/tools/conversation-archive?__archiveReaderPage=1');
  assert.match(rewrite('/api/tools/conversation-archive/companion'), /%2Fcompanion$/);
  assert.match(rewrite('/api/tools/conversation-archive/cloud/session'), /%2Fcloud%2Fsession$/);
  assert.match(rewrite('/api/tools/conversation-archive/home/session'), /%2Fhome%2Fsession$/);
  assert.equal(rewrite('/api/tools/conversation-archive/cloud/:action'), undefined);
  for (const relative of ['pages/conversation-archive.html', 'public/pages/conversation-archive.html', 'public/api/_lib/archive-reader/tool.html', 'public/api/_lib/archive-reader/reader.html', 'public/api/_lib/archive-reader/companion.zip']) {
    assert.equal(fs.existsSync(path.join(root, relative)), false, relative);
  }
  const broad = config.headers.find(rule => rule.source.startsWith('/:path((?!tools/background-remover'));
  assert.ok(broad.source.includes('tools/conversation-archive') && broad.source.includes('api/tools/conversation-archive'));
});

test('production clean-URL rewrites return the embedding page with or without a catch-all parameter', async () => {
  for (const [url, query] of [[canonical, {}], [canonical + '.html?view=search', {}],
    [canonical, { slug: ['tools', 'conversation-archive'] }], ['/api/tools/[...slug]', { __archiveReaderPage: '1' }],
    ['/api' + canonical + '?__archiveReaderPage=1', { slug: 'conversation-archive', __archiveReaderPage: '1' }],
    ['/api/tools/[...slug]', { slug: ['conversation-archive'], __archiveReaderPage: '1' }]]) {
    assert.equal((await request({ url, query })).statusCode, 401);
    const admin = cookieFor({ 'cognito:groups': ['admin'] });
    assert.equal((await request({ url, query, cookie: admin, method: 'HEAD' })).statusCode, 200);
    assert.match((await request({ url, query, cookie: admin })).body, /id="archive-reader"/);
  }
});
