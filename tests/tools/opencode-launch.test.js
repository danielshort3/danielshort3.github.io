'use strict';

const assert = require('node:assert/strict');
const { createHmac, randomBytes } = require('node:crypto');
const { readFileSync } = require('node:fs');
const { test } = require('node:test');
const { runInNewContext } = require('node:vm');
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
  t.mock.method(require('../../api/_lib/processing-usage'), 'recordUsage', async () => true);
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
  assert.equal(res.body.embedUrl, gateway + '/opencode-embed');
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

test('both OpenCode routes permit the gateway form and frame without widening other pages', () => {
  const generic = config.headers.find(rule => rule.source.startsWith('/:path((?!'));
  for (const path of ['/tools/opencode', '/tools/opencode.html']) {
    assert.equal(config.rewrites.find(rule => rule.source === path).destination, '/pages/opencode');
    const headers = Object.fromEntries(config.headers.find(rule => rule.source === path).headers.map(h => [h.key, h.value]));
    const directives = Object.fromEntries(headers['Content-Security-Policy'].split(';').filter(Boolean).map(part => {
      const [name, ...sources] = part.trim().split(/\s+/);
      return [name, sources];
    }));
    assert.deepEqual(directives['form-action'], ["'self'", gateway]);
    assert.ok(directives['frame-src'].includes(gateway));
    assert.ok(directives['connect-src'].includes(gateway));
    assert.ok(!directives['connect-src'].some(source => source.includes('tail9686c5') && source !== gateway));
    assert.ok(!directives['frame-src'].some(source => source.includes('*') || source === 'https:'));
    assert.deepEqual(directives['frame-ancestors'], ["'self'"]);
    assert.equal(headers['Referrer-Policy'], 'strict-origin-when-cross-origin');
    assert.match(headers['Cache-Control'], /no-store/);
    assert.match(headers['X-Robots-Tag'], /noindex/);
    assert.ok(!new RegExp('^' + generic.source.slice('/:path'.length) + '$').test(path.slice(1)));
  }
  for (const rule of config.headers.filter(rule => !['/tools/opencode', '/tools/opencode.html'].includes(rule.source))) {
    const csp = rule.headers.find(header => header.key === 'Content-Security-Policy')?.value;
    assert.ok(!csp?.match(/(?:^|;)\s*frame-src\s+([^;]+)/)?.[1].split(/\s+/).includes(gateway));
    if (!['/tools/transcribe', '/tools/transcribe.html'].includes(rule.source)) {
      assert.ok(!csp?.match(/(?:^|;)\s*connect-src\s+([^;]+)/)?.[1].split(/\s+/).includes(gateway));
    }
  }
  assert.equal(config.rewrites.find(rule => rule.source === endpoint).destination, '/api/tools/opencode%2Flaunch');
});

test('the inline workspace opens only for the current admin and submits into the named frame', async t => {
  const html = readFileSync(require.resolve('../../pages/opencode.html'), 'utf8');
  const script = readFileSync(require.resolve('../../js/tools/opencode.js'), 'utf8');
  const template = html.match(/<template\b[^>]*data-opencode-workspace[^>]*>([\s\S]*?)<\/template>/i);
  assert.ok(template, 'the frame must be inert until authentication');
  const frameTag = template[1].match(/<iframe\b[^>]*>/i)[0];
  const name = frameTag.match(/\bname="([^"]+)"/)[1];
  assert.ok(name && !name.startsWith('_'));
  assert.doesNotMatch(frameTag, /\bsrc=|allow-top-navigation/i);
  assert.doesNotMatch(html.replace(template[0], ''), /<iframe\b[^>]*daniel-pc[^>]*>/i);

  let admin = false;
  let requests = 0;
  let release;
  let mobile = false;
  let shortWindow = false;
  const submissions = [];
  const listeners = {};
  const windowListeners = {};
  const viewportListeners = {};
  const frameMessages = [];
  const navigation = [];
  const frameListeners = {};
  const statusReads = [];
  let statusReply = { ok: true, json: async () => ({ state: 'loading', stage: 'cache', label: 'Preparing cache', step: 4, steps: 4 }) };
  const timers = new Map();
  let nextTimer = 0;
  const control = () => ({ attributes: {}, events: {}, focusCount: 0, scrollCount: 0,
    addEventListener(name, callback) { this.events[name] = callback; },
    focus() { this.focusCount++; }, scrollIntoView() { this.scrollCount++; },
    setAttribute(name, value) { this.attributes[name] = value; },
    removeAttribute(name) { delete this.attributes[name]; },
    querySelectorAll: () => Array.from({ length: 4 }, () => ({ dataset: {} })) });
  const frame = {
    name, style: {}, dataset: {}, remove() {},
    addEventListener: (key, callback) => { frameListeners[key] = callback; },
    closest: () => null,
    getBoundingClientRect: () => ({ top: 206 + toolbar.getBoundingClientRect().height, bottom: 850 }),
    contentWindow: { postMessage: (message, target) => frameMessages.push({ message, target }) }
  };
  const toolbar = {
    style: {},
    getBoundingClientRect() { return { height: this.style.display === 'none' ? 0 : 44 }; }
  };
  const controls = {
    '[data-opencode-open]': control(), '[data-opencode-close]': control(), '[data-opencode-status]': control(),
    '[data-opencode-expand]': control(), '[data-opencode-progress]': control(),
    '[data-opencode-toolbar]': toolbar,
    '[data-opencode-workspace]': { content: { querySelector: () => ({ cloneNode: () => frame }) } }
  };
  const root = { dataset: {}, style: {}, querySelector: key => controls[key], append() {}, closest: () => null,
    getBoundingClientRect: () => ({ bottom: 850 }) };
  const bodyChildren = [];
  const document = {
    body: { dataset: {}, append: child => bodyChildren.push(child) },
    readyState: 'complete', querySelector: selector => selector === '[data-opencode-launch]' ? root : null,
    addEventListener: (key, callback) => { listeners[key] = callback; },
    createElement(tag) {
      if (tag === 'input') return {};
      assert.equal(tag, 'form');
      return { inputs: [], append(input) { this.inputs.push(input); }, submit() { submissions.push(this); }, remove() {} };
    }
  };
  const window = {
    innerHeight: 900, scrollY: 0,
    addEventListener: (key, callback) => { windowListeners[key] = callback; },
    matchMedia: query => ({ matches: query === '(max-height: 640px)' ? shortWindow : mobile }),
    location: { assign: target => navigation.push(target) },
    visualViewport: {
      height: 820, width: 390, offsetTop: 0, offsetLeft: 0,
      addEventListener: (key, callback) => { viewportListeners[key] = callback; }
    },
    ToolsAuth: {
      getAuth: () => ({}), authIsValid: () => true, isAdmin: () => admin, getUser: () => ({ sub: 'operator' }),
      fetchWithAuth(url, options) {
        assert.equal(url, endpoint);
        assert.equal(options.method, 'POST');
        requests++;
        return new Promise(resolve => { release = resolve; });
      }
    }
  };
  runInNewContext(script, { window, document, AbortController,
    fetch: async (url, options) => { statusReads.push({ url, options }); return statusReply; },
    setTimeout(callback, delay) { const id = ++nextTimer; timers.set(id, { callback, delay }); return id; },
    clearTimeout(id) { timers.delete(id); },
    ResizeObserver: class { observe() {} disconnect() {} }, requestAnimationFrame: callback => callback() });
  async function tick(delay) {
    const [id, timer] = [...timers].find(([, timer]) => timer.delay === delay) || [];
    assert.ok(timer, `a ${delay}ms status poll was scheduled`);
    timers.delete(id);
    timer.callback();
    await new Promise(setImmediate);
  }
  const authChanged = listeners['tools:auth-changed'];
  const notify = (type, origin = gateway, source = frame.contentWindow) =>
    windowListeners.message({ origin, source, data: { type } });
  function assertPanelState(expanded, mobile) {
    const { message, target } = frameMessages.filter(({ message }) => message.type === 'opencode:panel').at(-1);
    assert.equal(target, gateway);
    assert.deepEqual({ ...message }, { type: 'opencode:panel', expanded, mobile });
  }
  assert.equal(requests, 0);
  assert.equal(controls['[data-opencode-open]'].hidden, true);
  const ticket = 'fixture.' + 'x'.repeat(43);
  const response = { ok: true, json: async () => ({ ok: true, ticket, embedUrl: gateway + '/opencode-embed' }) };
  admin = true;
  authChanged();
  assert.equal(requests, 1);
  admin = false;
  authChanged();
  release(response);
  await new Promise(setImmediate);
  assert.equal(submissions.length, 0, 'an obsolete response must not open a workspace');
  admin = true;
  authChanged();
  assert.equal(requests, 2);
  release(response);
  await new Promise(setImmediate);
  assert.equal(submissions.length, 1);
  const [form] = submissions;
  assert.equal(form.target, name);
  assert.equal(form.method, 'POST');
  assert.equal(form.action, gateway + '/opencode-embed');
  assert.equal(form.inputs.length, 1, 'desktop uses the default gateway view');
  assert.equal(form.inputs[0].name, 'ticket');
  assert.equal(form.inputs[0].type, 'hidden');
  assert.equal(form.inputs[0].value, ticket);
  assert.equal(bodyChildren.length, 0);

  assert.equal(statusReads.length, 0, 'status waits until the submitted gateway document loads');
  frameListeners.load();
  await new Promise(setImmediate);
  const progress = controls['[data-opencode-progress]'];
  assert.equal(statusReads[0].url, gateway + '/website-model-status');
  assert.equal(statusReads[0].options.credentials, 'include');
  assert.equal(progress.hidden, false);
  assert.equal(progress.attributes['aria-valuenow'], '3', 'the fourth active stage does not imply completed startup');
  assert.equal(progress.attributes['aria-valuetext'], 'Preparing cache. Step 4 of 4.');
  statusReply = { ok: true, json: async () => ({ state: 'ready', label: 'Strata is ready', step: 4 }) };
  await tick(1000);
  assert.equal(progress.hidden, true);
  assert.equal(controls['[data-opencode-status]'].textContent, 'Strata is ready');
  statusReply = { ok: false, status: 401 };
  await tick(3000);
  assert.match(controls['[data-opencode-status]'].textContent, /Session expired/);
  assert.equal([...timers.values()].some(timer => [1000, 3000].includes(timer.delay)), false, 'an expired cookie stops status polling');
  document.hidden = true;
  listeners.visibilitychange();
  document.hidden = false;
  listeners.visibilitychange();
  assert.equal(statusReads.length, 3, 'visibility does not retry an expired cookie');
  statusReply = { ok: true, json: async () => ({ state: 'unloaded', label: 'Strata loads with your first prompt', step: 0 }) };
  frameListeners.load();
  await new Promise(setImmediate);
  assert.equal(statusReads.length, 4, 'a later gateway load can restart status polling');
  document.hidden = true;
  listeners.visibilitychange();
  assert.equal([...timers.values()].some(timer => [1000, 3000].includes(timer.delay)), false, 'hidden pages stop status polling');
  let resolveStatus;
  statusReply = new Promise(resolve => { resolveStatus = resolve; });
  document.hidden = false;
  listeners.visibilitychange();
  const pendingStatus = statusReads.at(-1).options.signal;

  windowListeners.pagehide();
  assert.equal(pendingStatus.aborted, true, 'leaving the page aborts an in-flight status request');
  resolveStatus({ ok: true, json: async () => ({ state: 'loading', label: 'Obsolete result', step: 1 }) });
  mobile = true;
  windowListeners.pageshow();
  release(response);
  await new Promise(setImmediate);
  const mobileForm = submissions[1];
  assert.deepEqual(mobileForm.inputs.map(input => [input.name, input.value]), [['ticket', ticket], ['view', 'mobile']]);
  assert.equal(mobileForm.target, name);
  assert.equal(bodyChildren[0], frame);
  assert.equal(document.body.dataset.opencodeMobile, 'true');
  assert.equal(frame.style.height, '820px');
  assert.equal(frame.style.width, '390px');
  assert.equal(controls['[data-opencode-status]'].textContent, 'OpenCode on Daniel_PC');
  frameListeners.load();
  assert.equal(statusReads.length, 5, 'the mobile chat owns its own model status polling');
  assert.equal(frameMessages.length, 0, 'viewport messages wait for the gateway document');
  windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type: 'opencode:ready' } });
  assertPanelState(false, true);
  assert.equal(toolbar.style.display, 'none');
  notify('opencode:expand');
  assert.equal(root.dataset.opencodeExpanded, undefined, 'mobile is already full viewport');

  window.visualViewport.height = 420;
  window.visualViewport.offsetTop = 24;
  viewportListeners.resize();
  assert.equal(frame.style.height, '420px', 'the frame contracts with the keyboard');
  assert.equal(frame.style.top, '24px');
  assert.equal(frameMessages.at(-1).message.height, 420);
  assert.equal(frameMessages.at(-1).target, gateway);

  windowListeners.message({ origin: 'https://untrusted.example', source: frame.contentWindow, data: { type: 'opencode:back' } });
  windowListeners.message({ origin: gateway, source: {}, data: { type: 'opencode:back' } });
  assert.equal(navigation.length, 0);
  windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type: 'opencode:back' } });
  assert.deepEqual(navigation, ['/tools']);
  windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type: 'opencode:end' } });
  assert.equal(document.body.dataset.opencodeMobile, undefined, 'site controls return while logout completes');
  assert.equal(toolbar.style.display, '');
  assert.equal(submissions[2].action, gateway + '/opencode-embed/logout');
  assert.equal(submissions[2].inputs.length, 0);
  windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type: 'opencode:closed' } });
  assert.equal(controls['[data-opencode-status]'].textContent, 'Session ended.');
  const messageCount = frameMessages.length;
  viewportListeners.resize();
  assert.equal(frameMessages.length, messageCount, 'an ended workspace receives no viewport messages');

  await t.test('unified desktop takes over the toolbar, loading and expansion without reloading', async () => {
    mobile = false;
    controls['[data-opencode-open]'].events.click();
    release(response);
    await new Promise(setImmediate);
    const posts = submissions.length;
    const reads = statusReads.length;
    statusReply = new Promise(resolve => { resolveStatus = resolve; });
    frameListeners.load();
    assert.equal(statusReads.length, reads + 1, 'the fallback toolbar monitors startup');
    const pending = statusReads.at(-1).options.signal;
    const initialHeight = parseInt(frame.style.height, 10);
    for (const type of ['opencode:ready', 'opencode:end', 'opencode:error', 'opencode:expand']) {
      notify(type, 'https://untrusted.example');
      notify(type, gateway, {});
    }
    notify('opencode:expand');
    assert.equal(toolbar.style.display, '');
    listeners.click();
    assert.equal(frameMessages.length, messageCount);
    assert.equal(pending.aborted, false);
    assert.equal(root.dataset.opencodeExpanded, undefined);
    notify('opencode:ready');
    assert.equal(toolbar.style.display, 'none');
    assert.equal(parseInt(frame.style.height, 10), initialHeight + 44, 'the frame fills the old toolbar space');
    assertPanelState(false, false);
    listeners.click();
    assert.equal(frameMessages.at(-1).target, gateway);
    assert.equal(frameMessages.at(-1).message.type, 'opencode:dismiss');
    assert.equal(pending.aborted, true);
    resolveStatus({ ok: true, json: async () => ({ state: 'loading', label: 'Obsolete result', step: 2 }) });
    await new Promise(setImmediate);
    frameListeners.load();
    listeners.visibilitychange();
    assert.equal(statusReads.length, reads + 1, 'a late load or returning focus cannot restart duplicate polling');
    assert.equal(progress.hidden, true);
    assert.equal([...timers.values()].some(timer => [1000, 3000].includes(timer.delay)), false);
    shortWindow = true;
    viewportListeners.resize();
    assertPanelState(true, true);
    assert.equal(frame.style.height, '420px', 'a short desktop window leaves the full viewport available for chat');
    notify('opencode:expand');
    assert.equal(document.body.dataset.opencodeExpanded, 'true', 'the chat cannot collapse under the header');
    shortWindow = false;
    viewportListeners.resize();
    assertPanelState(false, false);
    assert.equal(document.body.dataset.opencodeExpanded, undefined, 'the original layout returns when there is room');
    notify('opencode:expand');
    assert.equal(document.body.dataset.opencodeExpanded, 'true');
    assert.equal(frame.style.height, '420px', 'the unified chat gets the full viewport');
    assertPanelState(true, false);
    notify('opencode:expand');
    assert.equal(document.body.dataset.opencodeExpanded, undefined);
    assertPanelState(false, false);
    notify('opencode:expand');
    listeners.keydown({ key: 'Escape', preventDefault() {} });
    assertPanelState(false, false);
    assert.equal(controls['[data-opencode-expand]'].focusCount, 0, 'the hidden parent toolbar never steals focus');
    assert.equal(submissions.length, posts, 'expansion never resubmits the launch');
    notify('opencode:end');
    assert.equal(submissions.at(-1).action, gateway + '/opencode-embed/logout');
    assert.equal(toolbar.style.display, '', 'the parent shows logout feedback');
    assert.match(controls['[data-opencode-status]'].textContent, /Ending the session/);
    notify('opencode:ready');
    assert.equal(toolbar.style.display, '', 'late readiness cannot hide the feedback');
    notify('opencode:closed');
    assert.equal(controls['[data-opencode-open]'].hidden, false);
  });

  await t.test('desktop ready before iframe load skips polling and recovers from a chat error', async () => {
    controls['[data-opencode-open]'].events.click();
    release(response);
    await new Promise(setImmediate);
    const reads = statusReads.length;
    notify('opencode:ready');
    frameListeners.load();
    assert.equal(statusReads.length, reads);
    notify('opencode:expand');
    notify('opencode:error');
    assert.equal(toolbar.style.display, '');
    assert.equal(document.body.dataset.opencodeExpanded, undefined);
    assert.equal(controls['[data-opencode-open]'].hidden, false);
    assert.match(controls['[data-opencode-status]'].textContent, /could not connect/);
  });

  const outcomes = [
    ['unloaded', 'Session ended. Strata unloaded and its model memory was released.'],
    ['already-unloaded', 'Session ended. Strata was already unloaded.'],
    ['kept-in-use', 'Session ended. Strata remains available for another active session.'],
    ['kept-busy', 'Session ended. Running or queued work prevented an unload request.'],
    ['unavailable', 'Session ended. Memory release could not be confirmed; normal idle unloading still applies.'],
    ['<img src=x onerror=alert(1)>', 'Session ended.'],
    ['__proto__', 'Session ended.'],
    [{ message: 'Memory is definitely free' }, 'Session ended.'],
    [undefined, 'Session ended.']
  ];
  for (const isMobile of [false, true]) {
    for (const [strata, expected] of outcomes) {
      await t.test(`${isMobile ? 'mobile' : 'desktop'} logout outcome ${typeof strata === 'object' ? 'object' : strata}`, async () => {
        mobile = isMobile;
        controls['[data-opencode-open]'].events.click();
        release(response);
        await new Promise(setImmediate);
        const currentStatus = controls['[data-opencode-status]'].textContent;
        windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type: 'opencode:closed', strata } });
        assert.equal(controls['[data-opencode-status]'].textContent, currentStatus, 'an unsolicited acknowledgement cannot end a running session');
        if (mobile) windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type: 'opencode:end' } });
        else controls['[data-opencode-close]'].events.click();
        assert.equal(submissions.at(-1).action, gateway + '/opencode-embed/logout');
        const closingStatus = controls['[data-opencode-status]'].textContent;
        assert.equal(closingStatus, 'Ending the session and checking Strata\u2026');
        assert.equal(root.dataset.opencodeFeedback, 'true', 'ending text uses the readable feedback layout');
        assert.equal(controls['[data-opencode-status]'].tabIndex, -1);
        const focusCount = controls['[data-opencode-status]'].focusCount;
        const scrollCount = controls['[data-opencode-status]'].scrollCount;
        assert(focusCount > 0 && scrollCount > 0, 'ending feedback returns focus and scroll to the parent status');
        for (const type of ['opencode:error', 'opencode:ready', 'opencode:back', 'opencode:end']) {
          windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type } });
          assert.equal(controls['[data-opencode-status]'].textContent, closingStatus, 'late mobile events must preserve the closing frame and feedback');
        }
        assert.deepEqual(navigation, ['/tools'], 'late back events cannot leave before acknowledgement');
        assert.equal([...timers.values()].filter(timer => timer.delay === 90000).length, 1, 'allow bounded idle checks and engine shutdown to finish');
        assert.equal([...timers.values()].some(timer => timer.delay === 30000), false, 'the old timeout cannot discard a valid unload result');
        windowListeners.message({ origin: 'https://untrusted.example', source: frame.contentWindow, data: { type: 'opencode:closed', strata: 'unloaded' } });
        windowListeners.message({ origin: gateway, source: {}, data: { type: 'opencode:closed', strata: 'unloaded' } });
        assert.equal(controls['[data-opencode-status]'].textContent, closingStatus, 'untrusted frames cannot claim memory was released');
        windowListeners.message({ origin: gateway, source: frame.contentWindow, data: { type: 'opencode:closed', strata } });
        assert.equal(controls['[data-opencode-status]'].textContent, expected);
        assert.equal(controls['[data-opencode-status]'].focusCount, focusCount + 1, 'the completed result receives focus');
        assert.equal(controls['[data-opencode-status]'].scrollCount, scrollCount + 1, 'the complete result stays in view');
        assert.equal(controls['[data-opencode-open]'].hidden, false, 'a new session can be opened after every logout outcome');
        assert.equal([...timers.values()].some(timer => timer.delay === 90000), false, 'acknowledged logout clears its timeout');
      });
    }
  }
  await t.test('an unacknowledged logout never claims memory was freed', async () => {
    mobile = false;
    controls['[data-opencode-open]'].events.click();
    release(response);
    await new Promise(setImmediate);
    controls['[data-opencode-close]'].events.click();
    await tick(90000);
    assert.equal(controls['[data-opencode-status]'].textContent,
      'Chat closed. The PC could not confirm sign-out. Sessions expire after one hour.');
    assert.equal(controls['[data-opencode-open]'].hidden, false);
  });
});
