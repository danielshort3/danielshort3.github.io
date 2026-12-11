'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, 'fresh-workspace-guard.js'), 'utf8');
const marker = 'opencode.website.launch.v1';
const launchID = 'launch_0123456789abcdef';
const newLaunchID = 'launch_different_0123456';
const sessionID = 'ses_fresh_0123456789';
const settled = () => new Promise((resolve) => setImmediate(resolve));

function harness(options = {}) {
  const windowEvents = new Map();
  const documentEvents = new Map();
  const requests = [];
  const routes = [];
  const timers = [];
  const style = new Map();
  const oldView = { textContent: 'An older private chat' };
  let children = [oldView];
  let response = { ok: true, json: async () => ({ launchID, sessionID }) };
  const root = { style: {
    getPropertyValue: (key) => style.get(key)?.value || '',
    getPropertyPriority: (key) => style.get(key)?.priority || '',
    setProperty: (key, value, priority) => { style.set(key, { value, priority }); },
    removeProperty: (key) => { style.delete(key); }
  } };
  const document = {
    documentElement: root,
    readyState: options.loading ? 'loading' : 'complete',
    visibilityState: 'visible',
    createElement: () => ({ textContent: '', attributes: {}, setAttribute(key, value) { this.attributes[key] = value; } }),
    body: { replaceChildren: (...items) => { children = items; } },
    addEventListener: (name, fn) => { documentEvents.set(name, fn); }
  };
  const context = vm.createContext({
    document, AbortController,
    window: {
      localStorage: { getItem: (key) => {
        assert.equal(key, marker);
        if (options.storageFailed) throw new Error('Blocked');
        return options.missingMarker ? null : launchID;
      } },
      location: { replace: (route) => { assert.notEqual(children[0], oldView); routes.push(route); } },
      addEventListener: (name, fn) => { windowEvents.set(name, fn); }
    },
    setTimeout: (fn, delay) => { const timer = { fn, delay }; timers.push(timer); return timer; },
    clearTimeout: (timer) => { if (timer) timer.cleared = true; },
    fetch: async (url, init) => {
      requests.push({ url, init });
      return options.fetch ? options.fetch(url, init) : response;
    }
  });
  vm.runInContext(source, context);
  return {
    document, requests, routes, timers, oldView, windowEvents, documentEvents,
    children: () => children,
    hidden: () => root.style.getPropertyValue('visibility') === 'hidden',
    response: (next) => { response = next; },
    launch: (id) => { response = { ok: true, json: async () => ({ launchID: id, sessionID }) }; }
  };
}

test('native content stays hidden until its captured launch is authenticated', async () => {
  const h = harness();
  assert.equal(h.hidden(), true);
  await settled();
  assert.equal(h.hidden(), false);
  assert.equal(h.children()[0], h.oldView);
  assert.deepEqual(h.routes, []);
  assert.equal(h.requests[0].url, '/website-session');
  assert.equal(h.requests[0].init.credentials, 'same-origin');
  assert.equal(h.requests[0].init.cache, 'no-store');
  assert.equal(h.requests[0].init.redirect, 'error');
  assert.equal(h.timers[0].delay, 15000);
  assert.equal(h.timers[0].cleared, true);
});

test('a BFCache restoration hides immediately and removes the old view before redirecting a changed login', async () => {
  const h = harness();
  await settled();
  h.windowEvents.get('pagehide')({ persisted: true });
  assert.equal(h.hidden(), true);
  h.launch(newLaunchID);
  h.windowEvents.get('pageshow')({ persisted: true });
  assert.equal(h.hidden(), true);
  await settled();
  assert.deepEqual(h.routes, ['/website-start']);
  assert.notEqual(h.children()[0], h.oldView);
  assert.equal(h.children()[0].attributes.role, 'status');
  h.windowEvents.get('pageshow')({ persisted: true });
  await settled();
  assert.equal(h.requests.length, 2);
  assert.equal(h.routes.length, 1);
});

test('a valid restored launch retains its view after the metadata check', async () => {
  const h = harness();
  await settled();
  h.windowEvents.get('pageshow')({ persisted: true });
  assert.equal(h.hidden(), true);
  await settled();
  assert.equal(h.hidden(), false);
  assert.equal(h.children()[0], h.oldView);
  assert.deepEqual(h.routes, []);
});

test('returning from a hidden tab rechecks the login before revealing old content', async () => {
  const h = harness();
  await settled();
  h.document.visibilityState = 'hidden';
  h.documentEvents.get('visibilitychange')();
  assert.equal(h.hidden(), true);
  assert.equal(h.requests.length, 1);
  h.launch(newLaunchID);
  h.document.visibilityState = 'visible';
  h.documentEvents.get('visibilitychange')();
  await settled();
  assert.deepEqual(h.routes, ['/website-start']);
});

test('another tab changing the launch marker prompts an authenticated recheck', async () => {
  const h = harness();
  await settled();
  h.windowEvents.get('storage')({ key: 'other-app:draft', newValue: 'changed' });
  assert.equal(h.requests.length, 1);
  h.launch(newLaunchID);
  h.windowEvents.get('storage')({ key: marker, newValue: newLaunchID });
  assert.equal(h.hidden(), true);
  await settled();
  assert.deepEqual(h.routes, ['/website-start']);
});

test('auth and malformed metadata failures remove old content and show static text without a loop', async () => {
  for (const response of [
    { ok: false, json: async () => '<script>secret</script>' },
    { ok: true, json: async () => ({ launchID, sessionID: '../old' }) },
    { ok: true, json: async () => { throw new Error('untrusted secret'); } }
  ]) {
    const h = harness();
    await settled();
    h.response(response);
    h.windowEvents.get('pageshow')({ persisted: true });
    await settled();
    assert.deepEqual(h.routes, []);
    assert.notEqual(h.children()[0], h.oldView);
    assert.equal(h.children()[0].attributes.role, 'alert');
    assert.equal(h.children()[0].textContent.includes('secret'), false);
    assert.match(h.children()[0].textContent, /Return to the website/);
    h.windowEvents.get('pagehide')({ persisted: true });
    assert.equal(h.hidden(), false);
    h.documentEvents.get('visibilitychange')();
    await settled();
    assert.equal(h.requests.length, 2);
  }
});

test('a missing launch marker goes through history reset; blocked storage fails closed', async () => {
  const missing = harness({ missingMarker: true });
  await settled();
  assert.deepEqual(missing.routes, ['/website-start']);
  const blocked = harness({ storageFailed: true });
  await settled();
  assert.deepEqual(blocked.routes, []);
  assert.equal(blocked.requests.length, 0);
  assert.equal(blocked.children()[0].attributes.role, 'alert');
});

test('overlapping restore events do not reveal a stale in-flight result', async () => {
  const pending = [];
  const h = harness({ fetch: () => new Promise((resolve) => { pending.push(resolve); }) });
  h.windowEvents.get('pageshow')({ persisted: true });
  assert.equal(pending.length, 1);
  pending.shift()({ ok: true, json: async () => ({ launchID, sessionID }) });
  await settled();
  assert.equal(h.hidden(), true);
  assert.equal(pending.length, 1);
  pending.shift()({ ok: true, json: async () => ({ launchID: newLaunchID, sessionID }) });
  await settled();
  assert.deepEqual(h.routes, ['/website-start']);
});

test('a pending request that becomes hidden cannot reveal before the visible recheck', async () => {
  let resolve;
  const h = harness({ fetch: () => new Promise((done) => { resolve = done; }) });
  h.document.visibilityState = 'hidden';
  h.documentEvents.get('visibilitychange')();
  resolve({ ok: true, json: async () => ({ launchID, sessionID }) });
  await settled();
  assert.equal(h.hidden(), true);
  assert.deepEqual(h.routes, []);
});

test('metadata timeout fails closed without model requests or navigation', async () => {
  const h = harness({ fetch: async (_, init) => new Promise((resolve, reject) => {
    init.signal.addEventListener('abort', () => reject(new Error('Aborted')), { once: true });
  }) });
  h.timers[0].fn();
  await settled();
  assert.equal(h.requests[0].init.signal.aborted, true);
  assert.deepEqual(h.requests.map((request) => request.url), ['/website-session']);
  assert.deepEqual(h.routes, []);
  assert.equal(h.children()[0].attributes.role, 'alert');
});

test('head injection hides immediately and waits for a document body', async () => {
  const h = harness({ loading: true });
  assert.equal(h.hidden(), true);
  assert.equal(h.requests.length, 0);
  await h.documentEvents.get('DOMContentLoaded')();
  assert.equal(h.hidden(), false);
});
