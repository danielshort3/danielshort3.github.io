'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const source = fs.readFileSync(path.join(__dirname, '../../js/analytics/environment.js'), 'utf8');
function load(href, storage = new Map()) {
  const window = {
    location: { href },
    sessionStorage: {
      getItem: (key) => storage.get(key) || null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: (key) => storage.delete(key)
    }
  };
  vm.runInNewContext(source, { window, URL });
  return window;
}

for (const url of ['https://www.danielshort.me/', 'https://danielshort.me/portfolio']) {
  const window = load(url);
  assert.strictEqual(window.SiteAnalyticsEnvironment.enabled, true);
  assert.strictEqual(window.dataLayer[0].analytics_debug, undefined, 'Visitors must not receive debug_mode=false');
  assert.strictEqual(window.dataLayer[0].traffic_type, undefined);
}
for (const url of ['http://localhost:4181/', 'http://127.0.0.1:4181/', 'https://website-preview.vercel.app/', 'https://www.danielshort.me.evil.example/', 'file:///test/index.html']) {
  assert.strictEqual(load(url).SiteAnalyticsEnvironment.enabled, false, `${url} must not load production analytics by default`);
}
const storage = new Map();
function checkDeveloper(window) {
  assert.strictEqual(window.SiteAnalyticsEnvironment.enabled, true);
  assert.strictEqual(window.SiteAnalyticsEnvironment.debug, true);
  assert.strictEqual(window.SiteAnalyticsEnvironment.trafficType, undefined);
  assert.strictEqual(window.dataLayer[0].analytics_debug, true);
  assert.strictEqual(window.dataLayer[0].traffic_type, undefined, 'The internal filter discards DebugView events');
}
checkDeveloper(load('http://127.0.0.1:4181/?analytics_debug=1', storage));
checkDeveloper(load('http://127.0.0.1:4181/tools', storage));
assert.strictEqual(load('http://127.0.0.1:4181/?analytics_debug=0', storage).SiteAnalyticsEnvironment.enabled, false, 'Explicit reset ends debug collection');
const site = 'https://www.danielshort.me/';
checkDeveloper(load(site + '?analytics_debug=1'));
checkDeveloper(load(site + '?gtm_debug=1797346287521', storage));
checkDeveloper(load(site + 'portfolio', storage));
assert.equal(load(site + '?analytics_debug=0', storage).dataLayer[0].analytics_debug, undefined);
assert.equal(load(site + '?gtm_debug=invalid').SiteAnalyticsEnvironment.debug, false);
assert.equal(load('https://website-preview.vercel.app/?gtm_debug=1797346287521').SiteAnalyticsEnvironment.enabled, false);
const campaign = load(site + '?utm_source=QA&analytics_debug=1', storage);
assert.equal(campaign.dataLayer[0].traffic_type, 'internal');
assert.equal(campaign.dataLayer[0].analytics_debug, true);
assert.equal(load(site + 'contact', storage).dataLayer[0].traffic_type, 'internal');
assert.equal(load(site + '?analytics_debug=0', storage).dataLayer[0].traffic_type, undefined);
assert.equal(load(site + '?utm_source=qa').dataLayer[0].traffic_type, 'internal');
const previous = new Map([['site_analytics_debug_v1', '1']]);
assert.equal(load(site, previous).dataLayer[0].traffic_type, 'internal', 'Preserve existing internal tabs');
checkDeveloper(load(site + '?analytics_debug=1', previous));
const blockedStorage = load('https://www.danielshort.me/');
blockedStorage.sessionStorage.getItem = () => { throw new Error('Storage denied'); };
vm.runInNewContext(source, { window: blockedStorage, URL });
assert.strictEqual(blockedStorage.SiteAnalyticsEnvironment.enabled, true, 'Unavailable storage must not block normal production collection');
blockedStorage.location.href = site + '?analytics_debug=1';
blockedStorage.sessionStorage.setItem = () => { throw new Error('Storage denied'); };
vm.runInNewContext(source, { window: blockedStorage, URL });
assert.equal(blockedStorage.SiteAnalyticsEnvironment.debug, true, 'Use the explicit developer flag even without storage');
assert.equal(blockedStorage.SiteAnalyticsEnvironment.trafficType, undefined);
console.log('Analytics environment tests passed.');
