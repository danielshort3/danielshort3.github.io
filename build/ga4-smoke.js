'use strict';

/*
 * Run after npm run build. Only the two public Google scripts are fetched,
 * using fixed URLs from Node. The isolated browser never sends hits to GA4.
 * Use --require-web-vital once the corresponding GTM version is published.
 */
const assert = require('node:assert/strict');
const { once } = require('node:events');
const { setTimeout: delay } = require('node:timers/promises');

const CONTAINER = 'GTM-MX6DNH8L';
const DESTINATION = 'G-0VL37MQ62P';
const GOOGLE = 'https://www.googletagmanager.com';

function localOrigin(value) {
  const url = new URL(value);
  assert(['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname) &&
    ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password,
  'BASE_URL must be a loopback preview.');
  return url.origin;
}

function publishedScript(url, method, resourceType) {
  if (url.origin !== GOOGLE || method !== 'GET' || resourceType !== 'script') return null;
  const id = url.searchParams.get('id');
  if (url.pathname === '/gtm.js' && id === CONTAINER) return GOOGLE + '/gtm.js?id=' + CONTAINER;
  if (url.pathname === '/gtag/js' && id === DESTINATION) return GOOGLE + '/gtag/js?id=' + DESTINATION + '&cx=c';
  return null;
}

// A single GET may carry everything. GA4 batches share query fields across
// newline-separated POST records. Each record overrides only its own fields.
function parseCollect(url, body = '') {
  const common = Object.fromEntries(new URL(url).searchParams);
  const lines = (body || '').split(/\r?\n/).filter(Boolean);
  if (!lines.length) return [common];
  return lines.map(line => ({ ...common, ...Object.fromEntries(new URLSearchParams(line)) }));
}

function verifyWebVital(hit) {
  assert.equal(hit['ep.metric_name'], 'LCP');
  assert.equal(hit['ep.metric_rating'], 'good');
  assert.equal(hit['epn.metric_value'], '1234.4321');
  // Google encodes page_path in the dedicated Page Path field on the wire.
  assert.equal(hit.dp ?? hit['ep.page_path'], '/tools');
  assert.equal(hit['ep.page_id'], 'tools');
  assert.equal(hit['ep.activity_label'], undefined);
}

async function intercept(context, base) {
  const log = { scripts: [], hits: [], errors: [], contactRequests: 0 };
  await context.route('**/*', async route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === base) {
      if (url.pathname === '/api/contact') {
        log.contactRequests += 1;
        return route.fulfill({ json: { ok: true } });
      }
      if (url.pathname.startsWith('/api/')) {
        return route.fulfill({ json: { authenticated: false, ok: true, sessions: [], recentSessions: [] } });
      }
      if (request.method() === 'GET') return route.continue();
      return route.abort();
    }
    const source = publishedScript(url, request.method(), request.resourceType());
    if (source) {
      log.scripts.push(url.pathname);
      try {
        const response = await fetch(source, { redirect: 'error', signal: AbortSignal.timeout(12000) });
        assert(response.ok && response.headers.get('content-type')?.includes('javascript'),
          source + ' did not return JavaScript (' + response.status + ')');
        return route.fulfill({ contentType: 'application/javascript', body: await response.text() });
      } catch (error) {
        log.errors.push('Failed to load ' + source + ' — ' + error.message);
        return route.abort();
      }
    }
    if (/(^|\.)google-analytics\.com$/.test(url.hostname) && /^\/(?:g\/)?collect$/.test(url.pathname)) {
      if (request.method() !== 'OPTIONS') log.hits.push(...parseCollect(url, request.postData()));
      return route.fulfill({ status: 204, headers: { 'access-control-allow-origin': base,
        'access-control-allow-credentials': 'true' } });
    }
    if (url.origin === GOOGLE && request.resourceType() === 'script') {
      log.errors.push('Unexpected Google script at ' + url.pathname);
    }
    return route.abort('blockedbyclient');
  });
  return log;
}

async function runChecks(browser, base) {
  const context = await browser.newContext({
    baseURL: base, reducedMotion: 'reduce', serviceWorkers: 'block', viewport: { width: 1280, height: 720 }
  });
  const log = await intercept(context, base);
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  const events = name => log.hits.filter(hit => hit.en === name);
  const waitFor = async (name, count = 1) => {
    const until = Date.now() + 30000;
    while (events(name).length < count) {
      assert.deepEqual(log.errors, []);
      assert(Date.now() < until, 'Missing ' + name + ' #' + count + '. Captured events: ' +
        log.hits.map(hit => hit.en).join(', '));
      await delay(100);
    }
    return events(name)[count - 1];
  };
  const consent = async analytics => {
    assert.equal(await page.evaluate(value => window.consentAPI.set({ analytics: value }), analytics), true);
    assert.equal(await page.evaluate(id => window['ga-disable-' + id], DESTINATION), !analytics);
  };
  const select = id => page.evaluate(contentId => window.gaEvent('select_content', {
    content_id: contentId, content_type: 'game', resource_type: 'game'
  }), id);

  await page.goto('/tools?analytics_debug=1&utm_source=qa&q=QA_PRIVATE_QUERY&s=QA_PRIVATE_SHARE&link=QA_PRIVATE_LINK');
  await page.locator('#pcz-reject').click();
  await page.reload();
  assert.equal(await page.evaluate(() => window.consentAPI.get()?.analytics), false);
  assert.equal(await select('denied'), false);
  assert.deepEqual(log, { scripts: [], hits: [], errors: [], contactRequests: 0 }, 'No Google tags or hits before opt-in.');

  await consent(true);
  const initial = await waitFor('page_view');
  assert.equal(initial['ep.page_id'], 'tools');
  assert.equal(initial.dl, base + '/tools?utm_source=qa', 'Preserve attribution without tool and search state.');
  assert.equal(initial.dr, '', 'Discard private referrer parameters.');
  assert(['1', 'true'].includes(initial._dbg || initial['ep.debug_mode']), 'Local QA must be debug traffic.');
  assert.equal(initial.tt || initial['ep.traffic_type'], 'internal');
  assert.equal(await page.evaluate(() => window.sendWebVital({
    name: 'LCP', value: 1234.4321, rating: 'good', entries: [{ text: 'QA_PRIVATE_DOM' }]
  })), true);

  await page.evaluate(() => {
    const owner = [window.SiteFrame?.viewport(), document.scrollingElement].find(element =>
      element && element.clientHeight > 0 && element.scrollHeight > element.clientHeight);
    if (!owner) throw new Error('Tools library is not scrollable.');
    owner.scrollTop = owner.scrollHeight;
  });
  await page.waitForFunction(() => window.dataLayer.some(item => item.event === 'directory_depth_reached'));
  await page.locator('#main [data-catalog-tiles] a[href="/tools/text-compare"]').click();
  await page.waitForURL('**/tools/text-compare');
  // A URL change can precede the route's measurement update. Interact with
  // the mounted form only after Google has received the new page context.
  await waitFor('page_view', 2);
  await page.locator('#textcompare-original').click();
  await page.locator('#textcompare-original').fill('QA_PRIVATE_ORIGINAL');
  await page.locator('#textcompare-revised').fill('QA_PRIVATE_REVISED');
  await page.locator('#textcompare-form button[type="submit"]').click();
  await page.locator('#textcompare-copy:enabled').waitFor();
  await page.goBack();
  await page.waitForFunction(() => location.pathname === '/tools' && !window.SiteNavigation.isNavigating());
  assert.equal(await page.evaluate(() => window.SiteNavigation.navigate('/games/roulette')), true);
  await page.locator('#main [data-chip="5"]').click();
  await page.locator('#main [data-chip="1"]').click();
  assert.equal(await page.evaluate(() => window.SiteNavigation.navigate('/contact')), true);
  await page.waitForFunction(() => window.__contactModalReady && document.querySelector('[data-contact-inline]'));
  const submitContact = async company => {
    await page.locator('#contact-name').fill('QA_PRIVATE_NAME');
    await page.locator('#contact-email').fill('QA_PRIVATE_EMAIL@example.test');
    await page.locator('#contact-message').fill('QA_PRIVATE_MESSAGE');
    await page.locator('#contact-company').evaluate((field, value) => { field.value = value; }, company);
    await page.locator('#contact-form button[type="submit"]').click();
    await page.locator('#contact-success').waitFor();
  };
  await submitContact('QA_PRIVATE_SPAM');
  assert.equal(await page.evaluate(() => window.dataLayer.some(item => item.event === 'contact_form_success')),
    false, 'A silent spam rejection must not count as a lead.');
  await page.locator('[data-contact-new]').click();
  await submitContact('');
  assert.equal(log.contactRequests, 2, 'Only the local mock receives the two contact attempts.');
  const lead = await waitFor('generate_lead');
  assert.equal(lead['ep.page_id'], 'contact');
  assert.equal(lead['ep.activity_label'], 'contact_form_success');
  assert.equal((await waitFor('directory_depth_reached'))['ep.activity_label'], 'tools');
  assert.equal((await waitFor('game_session_start'))['ep.activity_label'], 'roulette');
  for (const name of ['tool_run_start', 'tool_run_complete']) {
    assert.equal((await waitFor(name))['ep.activity_label'], 'text-compare');
  }

  const priorHits = log.hits.length;
  await consent(false);
  assert.equal(await select('withdrawn'), false);
  // Exercise the already-loaded Google tag independently of the app's event gate.
  await page.evaluate(() => window.dataLayer.push({ event: 'select_content', activity_label: 'withdrawn' }));
  await delay(1000);
  assert.equal(log.hits.length, priorHits, 'No further hits after withdrawal.');
  await consent(true);
  const expected = events('select_content').length + 1;
  assert.equal(await select('regranted'), true);
  assert.equal((await waitFor('select_content', expected))['ep.activity_label'], 'regranted');
  // Let the next batch flush so late duplicates also fail the assertions.
  await delay(1500);
  assert.deepEqual(log.errors, []);
  assert.deepEqual(log.scripts, ['/gtm.js', '/gtag/js'], 'One GTM and one GA4 loader across the session.');
  assert.deepEqual(events('page_view').map(hit => new URL(hit.dl).pathname),
    ['/tools', '/tools/text-compare', '/tools', '/games/roulette', '/contact']);
  assert.deepEqual(events('page_view').slice(1).map(hit => new URL(hit.dr).pathname),
    ['/tools', '/tools/text-compare', '/tools', '/games/roulette']);
  assert.deepEqual(events('page_view').map(hit => hit['ep.page_id']), ['tools', 'text-compare', 'tools', 'roulette', 'contact']);
  assert.deepEqual(events('select_content').map(hit => hit['ep.activity_label']), ['text-compare', 'regranted']);
  for (const name of ['tool_run_start', 'tool_run_complete', 'game_session_start', 'generate_lead']) {
    assert.equal(events(name).length, 1, name + ' should fire once.');
  }
  for (const hit of log.hits) {
    assert.equal(hit.tid, DESTINATION, 'Every event must use the same GA4 destination.');
    assert(!hit.em && !hit.user_data && !JSON.stringify(hit).toUpperCase().includes('QA_PRIVATE_'), 'Private field leaked into ' + hit.en);
    assert.equal(hit.tt || hit['ep.traffic_type'], 'internal', hit.en + ' must remain internal.');
    assert.equal(hit.gcs, 'G101', hit.en + ' must reflect analytics-only consent.');
    assert(hit.gcd, hit.en + ' must carry consent mode information.');
  }
  const probes = events('web_vital').filter(hit => hit['epn.metric_value'] === '1234.4321');
  if (probes.length) {
    assert.equal(probes.length, 1, 'Each metric must be forwarded once.');
    verifyWebVital(probes[0]);
    const toolForm = events('form_start').find(hit => new URL(hit.dl).pathname === '/tools/text-compare');
    assert.equal(toolForm?.['ep.page_id'], 'text-compare', 'Automatic form events must follow route changes.');
  } else {
    assert(!process.argv.includes('--require-web-vital'), 'Published GTM did not forward the web_vital probe.');
    console.warn('Published GTM did not forward web_vital. Recheck with --require-web-vital after publication.');
  }
  console.log('Intercepted ' + log.hits.length + ' GA4 events for ' + DESTINATION +
    '. Consent, navigation, library depth, Text Compare, game and mock lead checks passed.');

  // A developer session should reach DebugView without matching the internal filter.
  await page.goto('/tools?analytics_debug=1');
  const debugView = await waitFor('page_view', 6);
  assert.equal(debugView.dl, base + '/tools');
  await select('developer');
  const debugEvent = await waitFor('select_content', expected + 1);
  for (const hit of [debugView, debugEvent]) {
    assert.equal(hit.tid, DESTINATION);
    assert(['1', 'true'].includes(hit._dbg || hit['ep.debug_mode']), hit.en + ' must be identified as debug traffic.');
    assert.equal(hit.tt ?? hit['ep.traffic_type'], undefined, hit.en + ' must not match the internal filter.');
    assert.equal(hit.gcs, 'G101');
  }
  console.log('Developer page and interaction hits carried the debug flag without an internal label.');
}

async function main() {
  const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
  const { createLocalServer } = require('./dev');
  const server = process.env.BASE_URL ? null : createLocalServer({ envDir: __dirname });
  let browser;
  try {
    if (server) {
      server.listen(0, '127.0.0.1');
      await once(server, 'listening');
    }
    const base = localOrigin(process.env.BASE_URL || 'http://127.0.0.1:' + server.address().port);
    // Keep browser DNS/preconnect hints local, too. Node fetches scripts above.
    browser = await chromium.launch({
      args: ['--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost']
    });
    await runChecks(browser, base);
  } finally {
    await browser?.close();
    server?.closeAllConnections();
    server?.close();
  }
}

module.exports = { parseCollect, publishedScript, localOrigin, verifyWebVital };
if (require.main === module) {
  main().catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
