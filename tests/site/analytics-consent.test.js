'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { render } = require('../../build/shared-core.cjs');

const root = path.resolve(__dirname, '../..');
const config = fs.readFileSync(path.join(root, 'js/privacy/config.js'), 'utf8');
const manager = render(root, fs.readFileSync(path.join(root, 'shared/behavior/consent-manager.js'))).toString();
const container = require('../../build/gtm/GTM-MX6DNH8L-activity.json').containerVersion;
const measurementId = container.tag.find(tag => tag.type === 'googtag').parameter.find(p => p.key === 'tagId').value;
const all = { analytics: true, advertising: true, functional: true };

function harness(categories = {}, { embedded = false, enabled = true, ...signals } = {}) {
  const window = new EventTarget();
  const location = new URL('https://www.danielshort.me/');
  window.self = window;
  window.top = embedded ? { location } : window;
  window.location = location;
  window.SiteAnalyticsEnvironment = { enabled };
  const navigator = { language: 'en-US', onLine: true, ...signals };
  const nodes = new Map();
  const requests = [];
  const document = Object.assign(new EventTarget(), {
    readyState: 'complete',
    body: { removeAttribute() {} },
    querySelectorAll: () => [],
    getElementById: id => id.startsWith('pcz-consent-') ? {} : nodes.get(id),
    createElement: () => ({ remove() { nodes.delete(this.id); } }),
    head: { appendChild(node) {
      nodes.set(node.id, node);
      if (node.src) {
        assert.equal(commands.at(-1).action, 'update');
        assert.equal(commands.at(-1).settings.analytics_storage, 'granted', 'Grant before GTM loads');
        requests.push(node.src);
      }
    } }
  });
  const context = vm.createContext({ window, document, navigator, location, URLSearchParams, CustomEvent });
  vm.runInContext(config, context);
  const { vendors, storageKey } = window.PrivacyConfig;
  assert.equal(vendors.gtm.id, container.container.publicId);
  assert.equal(vendors.gtm.measurementId, measurementId, 'The opt-out switch must target the deployed Google tag');
  const storage = new Map([[storageKey, JSON.stringify({ categories })]]);
  context.localStorage = {
    getItem: key => storage.get(key),
    setItem: (key, value) => storage.set(key, value),
    removeItem: key => storage.delete(key)
  };
  const commands = [];
  window.gtag = (type, action, settings) => {
    assert.equal(type, 'consent');
    commands.push({ action, settings, disabled: window['ga-disable-' + measurementId] });
  };
  vm.runInContext(manager, context);
  assert.equal(commands[0].action, 'default');
  for (const signal of ['analytics_storage', 'ad_storage', 'ad_user_data', 'ad_personalization']) {
    assert.equal(commands[0].settings[signal], 'denied', signal + ' must default to denied');
  }
  assert.equal(commands[0].disabled, true, 'Disable GA4 before the default consent command');
  return {
    api: window.consentAPI,
    requests,
    script: () => nodes.get('gtm-src'),
    starts: () => window.dataLayer.filter(entry => entry.event === 'gtm.js').length,
    online() {
      navigator.onLine = true;
      window.dispatchEvent(new Event('online'));
    },
    peerChange(categories) {
      storage.set(storageKey, JSON.stringify({ categories }));
      window.dispatchEvent(Object.assign(new Event('storage'), { key: storageKey }));
    },
    check(analytics, advertising = false) {
      const { action, settings, disabled } = commands.at(-1);
      assert.equal(action, 'update');
      assert.equal(disabled, !analytics, 'Change the GA4 opt-out switch before consent updates');
      assert.equal(settings.analytics_storage, analytics ? 'granted' : 'denied');
      for (const key of ['ad_storage', 'ad_user_data', 'ad_personalization']) {
        assert.equal(settings[key], advertising ? 'granted' : 'denied');
      }
    }
  };
}

for (const value of ['false', 'true', 1, {}, [], null]) {
  const malformed = { analytics: value, advertising: value, functional: value };
  const state = harness(malformed);
  state.check(false);
  state.api.set(malformed);
  state.check(false);
  assert.deepEqual({ ...state.api.get() }, { necessary: true, analytics: false, advertising: false, functional: false });
  assert.equal(state.requests.length, 0);
}

for (const options of [{ embedded: true }, { enabled: false }, { doNotTrack: '1' }]) {
  const blocked = harness(all, options);
  blocked.check(false);
  blocked.api.set(all);
  blocked.online();
  blocked.check(false);
  assert.equal(blocked.requests.length, 0);
}
const gpc = harness(all, { globalPrivacyControl: true });
gpc.check(true, false);
assert.equal(gpc.requests.length, 1);

const live = harness(all);
live.check(true, true);
live.api.set({ advertising: true });
live.check(false);
assert.equal(live.api.get().advertising, true, 'Withdrawing Analytics preserves the separate advertising preference');
live.api.set({ analytics: true });
live.check(true, false);
live.peerChange({});
live.check(false);
live.peerChange(all);
live.check(true, true);
assert.equal(live.requests.length, 1, 'Re-granting consent reuses a loaded container');
assert.equal(live.starts(), 1);

const offline = harness(all, { onLine: false });
assert.equal(offline.requests.length, 0);
offline.online();
assert.equal(offline.requests.length, 1);
offline.script().onerror();
assert.equal(offline.script(), undefined);
offline.online();
offline.online();
assert.equal(offline.requests.length, 2, 'A failed download retries once on reconnection');
offline.script().onerror();
offline.api.set({});
offline.online();
assert.equal(offline.requests.length, 2, 'Withdrawal cancels retries');
offline.api.set(all);
offline.api.set(all);
assert.equal(offline.requests.length, 3, 'A fresh grant can retry the failed download');
assert.equal(offline.starts(), 1, 'All retries share a single GTM startup event');

console.log('Google tag consent, withdrawal and retry checks passed.');
