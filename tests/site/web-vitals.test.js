'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('js/analytics/web-vitals.js', 'utf8').replace(/^import .*;\r?\n/, '');
function harness({ consent = false, enabled = true, dnt = '' } = {}) {
  const listeners = {}, callbacks = [], sent = [];
  const window = {
    SiteAnalyticsEnvironment: { enabled },
    consentAPI: { get: () => ({ analytics: consent }) },
    addEventListener: (name, fn) => { listeners[name] = fn; },
    sendWebVital: metric => sent.push(metric)
  };
  vm.runInNewContext(source, { window, navigator: { doNotTrack: dnt }, onCLS: fn => callbacks.push(fn), onINP: fn => callbacks.push(fn), onLCP: fn => callbacks.push(fn) });
  return { callbacks, sent, consent: value => listeners['consent-changed']({ detail: { categories: { analytics: value } } }) };
}
const test = harness();
assert.equal(test.callbacks.length, 0);
test.consent(true);
assert.equal(test.callbacks.length, 3);
test.callbacks[0]({ name: 'LCP', value: 123, rating: 'good' });
assert.equal(test.sent.length, 1);
test.consent(false);
test.callbacks.forEach(fn => fn({ name: 'CLS', value: .1, rating: 'good' }));
assert.equal(test.sent.length, 1, 'Withdrawal must suppress callbacks');
test.consent(true);
assert.equal(test.callbacks.length, 3, 'No duplicate document observers');
test.callbacks[0]({ name: 'LCP', value: 123, rating: 'good' });
assert.equal(test.sent.length, 1, 'Do not replay data from the withdrawn period');
assert.equal(harness({ consent: true, enabled: false }).callbacks.length, 0);
assert.equal(harness({ consent: true, dnt: '1' }).callbacks.length, 0);

const events = fs.readFileSync('shared/behavior/ga4-events.js', 'utf8');
for (const [path, page, expectedPath] of [
  ['/oops/qa%40example.com', 'not-found', '/404'],
  ['/missing/private-token', 'not-found', '/404'],
  ['/portfolio/qa%40example.com', 'project', '/404'],
  ['/bad/%E0%A4', 'home', '/404'],
  ['/tools/text-compare?draft=private', 'text-compare', '/tools/text-compare']
]) {
  const origin = 'https://www.danielshort.me';
  const window = Object.assign(new EventTarget(), {
    location: new URL(path, origin),
    consentAPI: { get: () => ({ analytics: true }) },
    gtag(...args) { this.dataLayer.push(args); }
  });
  const document = Object.assign(new EventTarget(), { body: { dataset: { page } } });
  vm.runInNewContext(events, { window, document, URL });
  const entry = window.dataLayer.find(item => item[0] === 'set')[1];
  assert.equal(entry.page_location, origin + expectedPath);
  window.location = new URL('/tools', origin);
  document.body.dataset.page = 'tools';
  window.dispatchEvent(new CustomEvent('site:route-complete', { detail: { url: window.location.href } }));
  window.sendWebVital({ name: 'LCP', value: 123, rating: 'good' });
  const view = window.dataLayer.find(item => item.event === 'virtual_page_view');
  assert.equal(view.page_referrer, origin + expectedPath, 'the first safe navigation retains a safe referrer');
  assert.equal(window.dataLayer.find(item => item.event === 'web_vital').page_path, expectedPath);
  assert.doesNotMatch(JSON.stringify(window.dataLayer), /example\.com|private|%E0%A4/);
}
console.log('Web vital consent, withdrawal, DNT, environment and observer lifetime passed.');
