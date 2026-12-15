'use strict';

const assert = require('node:assert/strict');
const { localOrigin, parseCollect, publishedScript, verifyWebVital } = require('../../build/ga4-smoke');

const endpoint = 'https://region1.google-analytics.com/g/collect?tid=G-TEST&dl=%2Ftools';
const [probe] = parseCollect(endpoint, 'en=web_vital&ep.metric_name=LCP&ep.metric_rating=good&epn.metric_value=1234.4321&dp=%2Ftools&ep.page_id=tools');
verifyWebVital(probe);
assert.throws(() => verifyWebVital({ ...probe, dp: '/contact' }));
assert.throws(() => verifyWebVital({ ...probe, 'ep.activity_label': 'stale' }));
assert.deepEqual(parseCollect(endpoint + '&en=page_view', null), [
  { tid: 'G-TEST', dl: '/tools', en: 'page_view' }
]);
assert.deepEqual(parseCollect(endpoint, 'en=page_view&dl=%2Fgames&dt=All+games\r\nen=game_session_start&ep.activity_label=roulette\n'), [
  { tid: 'G-TEST', en: 'page_view', dl: '/games', dt: 'All games' },
  { tid: 'G-TEST', en: 'game_session_start', dl: '/tools', 'ep.activity_label': 'roulette' }
]);
assert.deepEqual(parseCollect(endpoint + '&en=common', 'en=tool_run_start&tid=G-OTHER\nen=tool_run_complete'), [
  { tid: 'G-OTHER', dl: '/tools', en: 'tool_run_start' },
  { tid: 'G-TEST', dl: '/tools', en: 'tool_run_complete' }
]);

const tag = 'https://www.googletagmanager.com/gtm.js?id=GTM-MX6DNH8L';
const ga4 = 'https://www.googletagmanager.com/gtag/js?id=G-0VL37MQ62P';
assert.equal(publishedScript(new URL(tag + '&private=1'), 'GET', 'script'), tag);
assert.equal(publishedScript(new URL(ga4 + '&gtm=dynamic'), 'GET', 'script'), ga4 + '&cx=c');
for (const url of [tag + '2', ga4 + '2', tag.replace('.com/', '.com.example/'),
  tag.replace('https:', 'http:'), tag.replace('/gtm.js', '/g/collect'), endpoint]) {
  assert.equal(publishedScript(new URL(url), 'GET', 'script'), null);
}
assert.equal(publishedScript(new URL(tag), 'POST', 'script'), null);
assert.equal(publishedScript(new URL(tag), 'GET', 'fetch'), null);
assert.equal(localOrigin('http://127.0.0.1:4173/'), 'http://127.0.0.1:4173');
assert.throws(() => localOrigin('https://www.danielshort.me'), /loopback/);
assert.throws(() => localOrigin('http://localhost.example/'), /loopback/);

console.log('GA4 unbatched and batched hit parsing, Google script allowlist and local preview checks passed.');
