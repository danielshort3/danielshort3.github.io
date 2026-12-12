'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, 'fresh-workspace.js'), 'utf8');
const origin = 'https://daniel-pc.example.test';
const launchID = 'launch_0123456789abcdef';
const sessionID = 'ses_fresh_0123456789';
const projectID = 'project_current';
const marker = 'opencode.website.launch.v1';
const historyKeys = [
  'opencode.window.browser.dat:tabs',
  'opencode.window.browser.dat:tabs.recent',
  'opencode.window.browser.dat:tabs.info',
  'opencode.window.browser.dat:tabs.closed',
  'opencode.global.dat:sidebar.recent',
  'opencode.pwa.last-route'
];
const preservedKeys = [
  'other-app:draft', 'tools:account',
  'opencode.global.dat:server', 'opencode.global.dat:model',
  'opencode.global.dat:settings', 'opencode.global.dat:layout',
  'opencode.global.dat:layout.scoped', 'layout.v6',
  'opencode.window.browser.dat:tabs.panes',
  'opencode.window.browser.dat:tabs.panes.shared',
  'opencode.draft.example.dat:draft:prompt',
  'opencode.workspace.example.dat:session:ses_old:prompt',
  'opencode.workspace.example.dat:mcp'
];

function harness(options = {}) {
  const values = options.values || new Map([...historyKeys, ...preservedKeys].map((key) => [key, 'original:' + key]));
  const requests = [];
  const routes = [];
  const timers = [];
  const attributes = {};
  const element = { textContent: '', setAttribute: (key, value) => { attributes[key] = value; } };
  const events = new Map();
  let appended = 0;
  const storage = options.storage || {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => { values.set(key, value); },
    removeItem: (key) => { values.delete(key); }
  };
  const window = {
    localStorage: storage,
    location: { origin, search: options.search || '', replace: (route) => { routes.push(route); } }
  };
  const document = {
    readyState: options.loading ? 'loading' : 'complete',
    querySelector: () => options.missingElement ? null : element,
    createElement: () => element,
    body: { appendChild: () => { appended += 1; } },
    addEventListener: (name, fn, settings) => { events.set(name, { fn, settings }); }
  };
  const context = vm.createContext({
    window, document, URLSearchParams, TextEncoder, AbortController,
    btoa: (value) => Buffer.from(value, 'binary').toString('base64'),
    setTimeout: (fn, delay) => { const timer = { fn, delay }; timers.push(timer); return timer; },
    clearTimeout: (timer) => { if (timer) timer.cleared = true; },
    fetch: async (url, init) => {
      requests.push({ url, init });
      if (options.fetch) return options.fetch(url, init);
      return { ok: options.ok !== false, json: async () => options.payload ?? { launchID, sessionID, projectID } };
    }
  });
  vm.runInContext(source, context);
  return { values, requests, routes, timers, attributes, element, events, appended: () => appended };
}

const settled = () => new Promise((resolve) => setImmediate(resolve));
const routeFor = (id) => '/server/' + Buffer.from(origin).toString('base64url') + '/session/' + id;

test('a new website launch clears only native history references and opens the fresh chat', async () => {
  const h = harness();
  await settled();
  assert.deepEqual(h.routes, [routeFor(sessionID)]);
  for (const key of historyKeys) assert.equal(h.values.has(key), false, key);
  for (const key of preservedKeys) assert.equal(h.values.get(key), 'original:' + key, key);
  assert.equal(h.values.get(marker), launchID);
  assert.equal(h.requests[0].url, '/website-session');
  assert.equal(h.requests[0].init.credentials, 'same-origin');
  assert.equal(h.requests[0].init.cache, 'no-store');
  assert.equal(h.requests[0].init.redirect, 'error');
  assert.equal(h.timers[0].delay, 30000);
  assert.equal(h.timers[0].cleared, true);
});

test('reopening the same authorization launch preserves its current native tabs', async () => {
  const values = new Map(historyKeys.map((key) => [key, 'current launch']));
  values.set(marker, launchID);
  const h = harness({ values });
  await settled();
  for (const key of historyKeys) assert.equal(h.values.get(key), 'current launch');
  assert.deepEqual(h.routes, [routeFor(sessionID)]);
});

test('a changed authorization launch clears the previous launch history', async () => {
  const values = new Map(historyKeys.map((key) => [key, 'older launch']));
  values.set(marker, 'launch_previous_012345');
  const h = harness({ values });
  await settled();
  for (const key of historyKeys) assert.equal(h.values.has(key), false);
  assert.equal(values.get(marker), launchID);
});

test('fresh launches forget projects only for this server and preserve unrelated settings', async () => {
  const other = 'https://independent.example.test';
  const registry = {
    list: [{ type: 'http', http: { url: other } }],
    hidden: { [other]: false }, hostnames: { [origin]: 'Home PC' },
    lastProjectID: { local: 'old', [origin]: 'old-alt', [other]: 'independent' },
    usedProjectIDs: { local: ['old'], [other]: ['independent'] },
    closedProjectIDs: { [origin]: ['closed'], [other]: ['independent-closed'] },
    projects: { local: [{ worktree: 'C:/old' }], [other]: [{ worktree: 'C:/independent' }] },
    futurePreference: { local: 'keep' },
  };
  const keys = ['opencode.global.dat:server', 'server.v3'];
  const values = new Map(keys.map((key) => [key, JSON.stringify(registry)]));
  const h = harness({ values });
  await settled();
  assert.deepEqual(h.routes, [routeFor(sessionID)]);
  for (const key of keys) {
    assert.deepEqual(JSON.parse(h.values.get(key)), {
      ...registry,
      lastProjectID: { [other]: 'independent', ...(key === keys[0] ? { local: projectID } : {}) },
      usedProjectIDs: { [other]: ['independent'], ...(key === keys[0] ? { local: [projectID] } : {}) },
      closedProjectIDs: { [other]: ['independent-closed'] },
      projects: { [other]: [{ worktree: 'C:/independent' }] },
    });
  }
});

test('Home and New session recognize only the launch project on first use or legacy migration', async () => {
  for (const legacy of [false, true]) {
    const values = new Map();
    if (legacy) values.set('server.v3', JSON.stringify({ usedProjectIDs: { local: ['old'] }, list: ['other'] }));
    const h = harness({ values });
    await settled();
    assert.deepEqual(h.routes, [routeFor(sessionID)]);
    const server = JSON.parse(values.get('opencode.global.dat:server'));
    assert.deepEqual(server.usedProjectIDs, { local: [projectID] });
    assert.deepEqual(server.lastProjectID, { local: projectID });
    if (legacy) assert.deepEqual(server.list, ['other']);
  }
});

test('same-launch navigation keeps current project state and never rewrites the server registry', async () => {
  const registry = JSON.stringify({ usedProjectIDs: { local: ['current'] } });
  const values = new Map([[marker, launchID], ['opencode.global.dat:server', registry]]);
  const h = harness({ values });
  await settled();
  assert.deepEqual(h.routes, [routeFor(sessionID)]);
  assert.equal(h.values.get('opencode.global.dat:server'), registry);
});

test('a blocked project history update never marks the new launch ready', async () => {
  const values = new Map([['opencode.global.dat:server', JSON.stringify({ usedProjectIDs: { local: ['old'] } })]]);
  const storage = {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => { if (key !== 'opencode.global.dat:server') values.set(key, value); },
    removeItem: (key) => values.delete(key),
  };
  const h = harness({ storage });
  await settled();
  assert.equal(h.attributes.role, 'alert');
  assert.deepEqual(h.routes, []);
  assert.equal(values.has(marker), false);
});

test('Full workspace can open the selected mobile chat within the same launch', async () => {
  const h = harness({ search: '?sessionID=ses_current_mobile' });
  await settled();
  assert.deepEqual(h.routes, [routeFor('ses_current_mobile')]);
});

test('invalid or repeated requested session IDs fail closed before fetching or clearing', async () => {
  for (const search of ['?sessionID=', '?sessionID=ses_x%2F..%2Fold', '?sessionID=ses_one&sessionID=ses_two', '?sessionID=https://elsewhere.test']) {
    const h = harness({ search });
    await settled();
    assert.deepEqual(h.routes, []);
    assert.equal(h.requests.length, 0);
    assert.equal(h.values.has(marker), false);
    for (const key of historyKeys) assert.equal(h.values.get(key), 'original:' + key);
    assert.equal(h.attributes.role, 'alert');
  }
});

test('invalid authenticated launch payloads cannot change history or navigate', async () => {
  for (const payload of [{}, { launchID: 'short', sessionID, projectID }, { launchID, sessionID: 'ses_x/old', projectID },
    { launchID: {}, sessionID, projectID }, { launchID, sessionID }, { launchID, sessionID, projectID: ' ' }]) {
    const h = harness({ payload });
    await settled();
    assert.deepEqual(h.routes, []);
    assert.equal(h.values.has(marker), false);
    assert.equal(h.values.has(historyKeys[0]), true);
    assert.equal(h.attributes.role, 'alert');
  }
});

test('authentication and network errors show safe text without opening the home route', async () => {
  for (const options of [{ ok: false }, { fetch: async () => { throw new Error('<script>untrusted server error</script>'); } }]) {
    const h = harness({ ...options, missingElement: true });
    await settled();
    assert.deepEqual(h.routes, []);
    assert.equal(h.attributes.role, 'alert');
    assert.match(h.element.textContent, /Could not open a fresh workspace/);
    assert.equal(h.element.textContent.includes('script'), false);
    assert.equal(h.values.has(marker), false);
    assert.equal(h.appended(), 2);
  }
});

test('unavailable or ineffective history storage fails closed', async () => {
  for (const storage of [
    { getItem: () => { throw new Error('Storage blocked'); } },
    { getItem: () => 'old history', removeItem: () => {} },
    { getItem: () => null, removeItem: () => {}, setItem: () => {} }
  ]) {
    const h = harness({ storage });
    await settled();
    assert.deepEqual(h.routes, []);
    assert.equal(h.attributes.role, 'alert');
  }
});

test('a partial reset never commits a successful launch marker', async () => {
  const values = new Map(historyKeys.map((key) => [key, 'old history']));
  const storage = {
    getItem: (key) => values.get(key) ?? null,
    removeItem: (key) => { if (key === historyKeys[2]) throw new Error('Removal failed'); values.delete(key); },
    setItem: (key, value) => { values.set(key, value); }
  };
  const h = harness({ values, storage });
  await settled();
  assert.deepEqual(h.routes, []);
  assert.equal(values.has(marker), false);
  assert.equal(values.has(historyKeys[2]), true);
});

test('a stalled launch request is aborted after the bounded timeout', async () => {
  const h = harness({ fetch: async (_, init) => new Promise((resolve, reject) => {
    init.signal.addEventListener('abort', () => reject(new Error('Aborted')), { once: true });
  }) });
  assert.equal(h.timers[0].delay, 30000);
  h.timers[0].fn();
  await settled();
  assert.equal(h.requests[0].init.signal.aborted, true);
  assert.deepEqual(h.routes, []);
  assert.equal(h.attributes.role, 'alert');
});

test('a head script waits for the launch status element before starting', async () => {
  const h = harness({ loading: true });
  assert.equal(h.requests.length, 0);
  const ready = h.events.get('DOMContentLoaded');
  assert.equal(ready.settings.once, true);
  await ready.fn();
  assert.deepEqual(h.routes, [routeFor(sessionID)]);
});
