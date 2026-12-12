'use strict';

// Exercise the built auth, account and tool clients. Only their HTTP boundaries
// are simulated, so storage events and document resets cross real browser tabs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium, expect: playwrightExpect } = require('@playwright/test');
const { createLocalServer } = require('../../build/dev');

const expect = playwrightExpect.configure({ timeout: 15000 });
const tool = '/tools/nbsp-cleaner';
const pendingKey = 'toolsPendingDraft:person-a:nbsp-cleaner';
const input = '#nbsp-input';
const output = '#nbsp-output';

async function exercise(browser, base, scenario) {
  const context = await browser.newContext({ serviceWorkers: 'block' });
  const errors = [];
  const sessions = new Map();
  const writes = [];
  const state = { owner: 'person-a', authReads: 0, logouts: 0, now: Date.now() };
  const logout = Promise.withResolvers();
  context.on('page', page => page.on('pageerror', error => errors.push(error.message)));
  await context.route('**/*', async route => {
    const request = route.request();
    const url = new URL(request.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (url.origin !== base) {
      if (url.pathname === '/logout') {
        return route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>Signed out</title>' });
      }
      return route.abort('blockedbyclient');
    }
    if (!url.pathname.startsWith('/api/')) return route.continue();
    if (url.pathname === '/api/tools/auth/logout') {
      state.logouts++;
      await logout.promise;
      state.owner = '';
      return send({ ok: true });
    }
    if (url.pathname === '/api/tools/auth/session') {
      state.authReads++;
      if (!state.owner) return send({ ok: false }, 401);
      return send({ user: { sub: state.owner }, expiresAt: Math.floor(state.now / 1000) + 120 });
    }
    if (url.pathname === '/api/tools/activity') return send({ ok: true });
    if (url.pathname !== '/api/tools/state') return send({ ok: false }, 503);
    const session = sessions.get(state.owner);
    if (request.method() === 'GET') {
      if (!url.searchParams.has('session')) return send({ sessions: session ? [session] : [] });
      return session?.sessionId === url.searchParams.get('session') ? send({ session }) : send({}, 404);
    }
    const data = request.postDataJSON();
    writes.push({ owner: state.owner, data });
    if (data.expectedVersion !== (session?.version || 0)) return send({ code: 'VERSION_CONFLICT' }, 409);
    const next = { ...data, sessionId: state.owner + '-work', version: data.expectedVersion + 1 };
    sessions.set(state.owner, next);
    return send({ session: next });
  });

  const open = async (expectedOwner = state.owner) => {
    const page = await context.newPage();
    await page.clock.setFixedTime(state.now);
    await page.goto(base + tool);
    if (await page.locator('#pcz-reject').isVisible()) await page.locator('#pcz-reject').click();
    await expect(page.locator('#main')).toHaveAttribute('data-tools-draft-owner', expectedOwner);
    return page;
  };
  const edit = async (page, text) => {
    await page.fill(input, text);
    await page.click('#nbsp-form [type="submit"]');
    await expect(page.locator(output)).toHaveValue(text.replaceAll('\u00a0', ' '));
  };
  const expire = async page => {
    state.now += 61000;
    await page.clock.setFixedTime(state.now);
    assert.equal(await page.evaluate(() => window.ToolsAuth.getAuth()), null);
  };
  const saved = async (page, value) => {
    await expect.poll(() => sessions.get('person-a')?.snapshot.inputs.Input).toBe(value);
    await expect.poll(() => page.evaluate(key => localStorage.getItem(key), pendingKey)).toBeNull();
  };
  try {
    const first = await open();
    await edit(first, 'A\u00a0original');
    await saved(first, 'A\u00a0original');
    await scenario({ first, open, edit, expire, saved, state, writes, logout });
    assert.deepEqual(errors, []);
  } finally {
    logout.resolve();
    await context.close();
  }
}

async function peerLogout({ first, open, edit, state, writes, logout }) {
  const peer = await open();
  await expect(peer.locator(output)).toHaveValue('A original');
  await first.click('[data-tools-action="sign-out"]:visible');
  await expect.poll(() => state.logouts).toBe(1);
  // Keep the cookie valid while the peer reloads. It must stay signed out.
  await expect(peer.locator('#main')).toHaveAttribute('data-tools-draft-owner', 'guest');
  await expect(peer.locator(input)).toHaveValue('');
  await expect(peer.locator(output)).toHaveValue('');
  assert.equal(new URL(peer.url()).searchParams.has('session'), false);
  assert.equal(state.authReads, 1);
  const duringLogout = await open('guest');
  await expect(duringLogout.locator(input)).toHaveValue('');
  await expect(duringLogout.locator(output)).toHaveValue('');
  assert.equal(state.authReads, 1, 'A new tab must not restore a cookie while server logout is pending.');
  await duringLogout.close();
  logout.resolve();
  await first.waitForURL('**/logout?**');
  state.owner = 'person-b';
  await open();
  await expect(peer.locator('#main')).toHaveAttribute('data-tools-draft-owner', state.owner);
  await expect(peer.locator(input)).toHaveValue('');
  await edit(peer, 'B\u00a0only');
  await expect.poll(() => writes.at(-1)?.owner).toBe('person-b');
  assert.equal(writes.at(-1).data.snapshot.inputs.Input, 'B\u00a0only');
  assert.equal(JSON.stringify(writes.at(-1)).includes('original'), false);
}

async function renewableExpiry({ first, edit, expire, saved, state, writes }) {
  await expire(first);
  await edit(first, 'A\u00a0renewed');
  await saved(first, 'A\u00a0renewed');
  assert.equal(state.authReads, 2);
  assert.equal(writes[1].data.sessionId, 'person-a-work');
  assert.equal(writes[1].data.expectedVersion, 1);
  await first.reload();
  await expect(first.locator(output)).toHaveValue('A renewed');
}

async function expiredSignOut({ first, expire, state, writes, logout }, mode) {
  await expire(first);
  if (mode === 'offline') state.owner = '';
  if (mode !== 'clean') await first.fill(input, 'A edited before logout');
  await first.click('[data-tools-action="sign-out"]:visible');
  await expect.poll(() => state.logouts).toBe(1);
  assert.equal(writes.length, mode === 'renewed' ? 2 : 1);
  if (mode === 'clean') assert.equal(state.authReads, 1, 'An idle editor can sign out without reauthenticating.');
  if (mode === 'renewed') assert.equal(writes.at(-1).data.snapshot.inputs.Input, 'A edited before logout');
  const draft = await first.evaluate(key => JSON.parse(localStorage.getItem(key)), pendingKey);
  if (mode === 'offline') assert.equal(draft.snapshot.inputs.Input, 'A edited before logout');
  else assert.equal(draft, null);
  logout.resolve();
  await first.waitForURL('**/logout?**');
}

async function failedRenewal({ first, edit, expire, saved, state, writes }) {
  await expire(first);
  state.owner = '';
  await edit(first, 'A\u00a0pending');
  await expect(first.locator('[data-tools-account="status"]')).toContainText('Sign in to the same account');
  assert.equal(await first.evaluate(key => JSON.parse(localStorage.getItem(key)).snapshot.inputs.Input, pendingKey), 'A\u00a0pending');
  assert.equal(writes.length, 1);
  state.owner = 'person-a';
  await first.reload();
  await expect(first.locator(output)).toHaveValue('A pending');
  await saved(first, 'A\u00a0pending');
  assert.equal(writes.length, 2, 'Only the restored document should retry the expired draft.');
}

async function changedIdentity({ first, open, edit, expire, state, writes }) {
  const peer = await open();
  await expect(peer.locator(output)).toHaveValue('A original');
  await expire(first);
  state.owner = 'person-b';
  await edit(first, 'A\u00a0private');
  for (const page of [first, peer]) {
    await expect(page.locator('#main')).toHaveAttribute('data-tools-draft-owner', state.owner);
    await expect(page.locator(input)).toHaveValue('');
    await expect(page.locator(output)).toHaveValue('');
    assert.equal(new URL(page.url()).searchParams.has('session'), false);
  }
  assert.equal(writes.length, 1);
  assert.equal(await peer.evaluate(key => JSON.parse(localStorage.getItem(key)).snapshot.inputs.Input, pendingKey), 'A\u00a0private');
}

(async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'account-lifecycle-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', resolve);
    });
    browser = await chromium.launch();
    for (const scenario of [changedIdentity, peerLogout, renewableExpiry, failedRenewal]) {
      await exercise(browser, 'http://127.0.0.1:' + server.address().port, scenario);
      console.log('Account lifecycle passed:', scenario.name);
    }
    for (const mode of ['clean', 'renewed', 'offline']) {
      await exercise(browser, 'http://127.0.0.1:' + server.address().port, fixture => expiredSignOut(fixture, mode));
      console.log('Expired editor signed out:', mode);
    }
  } finally {
    await browser?.close();
    server.close();
    fs.rmdirSync(envDir);
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
