'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright');
const { createLocalServer } = require('../../build/dev');

async function checkHeaderSearch({ browser, base }, width, start) {
  const context = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: 'reduce', serviceWorkers: 'block' });
  const requests = [];
  await context.route('**/*', (route) => {
    const request = route.request();
    const url = new URL(request.url());
    requests.push([url.href, request.headers().referer, request.postData()]);
    if (url.origin !== base || url.pathname.startsWith('/api/')) return route.abort();
    return route.continue();
  });
  const page = await context.newPage();
  const query = 'synthetic digit generator';
  const form = page.locator(width < 768 ? '.mobile-site-masthead__search' : '.nav-search');
  const projects = page.locator('[data-search-category="Projects"]');
  const waitForSearch = () => page.waitForFunction(() => location.pathname === '/search' &&
    !location.search && !location.hash && !history.state?.siteRouteProvisional &&
    document.querySelector('#search-results a')?.getAttribute('href') === '/portfolio/digitGenerator');
  try {
    await page.goto(base + start, { waitUntil: 'networkidle' });
    if (await page.locator('#pcz-reject').isVisible()) await page.locator('#pcz-reject').click();
    await form.locator('button').click();
    await form.locator('input[name="q"]').fill(query);
    await form.locator('input[name="q"]').press('Enter');
    await waitForSearch();
    assert.equal(await page.evaluate(() => history.state?.siteRoute?.url), base + '/search');
    assert.equal(await page.locator('#search-page-q').inputValue(), query);
    await projects.click();
    await page.locator('#search-results a').first().click();
    await page.waitForFunction(() => location.pathname === '/portfolio/digitGenerator' && !history.state?.siteRouteProvisional);
    assert.equal(await page.evaluate(() => history.state?.siteSearch), undefined, 'no query on the result entry');
    await page.goBack();
    await waitForSearch();
    assert.equal(await projects.getAttribute('aria-pressed'), 'true');
    await page.goBack();
    await page.waitForURL(base + start);
    await page.goForward();
    await waitForSearch();
    assert.equal(await projects.getAttribute('aria-pressed'), 'true');
    await page.evaluate(() => window.SiteNavigation.navigate('/'));
    assert.equal(await page.evaluate(() => history.state?.siteSearch), undefined, 'no query on a new home entry');
    await page.evaluate(() => window.SiteNavigation.navigate('/search'));
    assert.equal(await page.locator('#search-page-q').inputValue(), '', 'a fresh Search entry starts empty');
    assert(requests.some(([href]) => new URL(href).pathname === '/search'));
    assert(!requests.some(([href]) => new URL(href).searchParams.has('q')), 'header requests omit q');
    assert(!/synthetic(?:%20|\+| )digit/i.test(JSON.stringify(requests)), 'requests and referrers exclude the header query');
    console.log(`Header search handoff passed from ${start} at ${width}px`);
  } finally { await context.close(); }
}

async function runSearchChecks({ browser, base, artifactDir }) {
  fs.mkdirSync(artifactDir, { recursive: true });
  await checkHeaderSearch({ browser, base }, 1440, '/');
  await checkHeaderSearch({ browser, base }, 390, '/');
  await checkHeaderSearch({ browser, base }, 390, '/tools/transcribe');
  for (const width of [320, 390, 1440]) {
    const context = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: 'reduce', serviceWorkers: 'block' });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    try {
      await page.goto(`${base}/search?q=image`, { waitUntil: 'networkidle' });
      if (await page.locator('#pcz-reject').isVisible()) await page.locator('#pcz-reject').click();
      await page.locator('#search-results a').first().waitFor();
      assert.equal(await page.title(), 'Search | Daniel Short');
      assert.equal(await page.locator('#search-results a').first().getAttribute('href'), '/tools/image-optimizer');
      assert(!new URL(page.url()).searchParams.has('q'), 'raw query stays out of the address/history');
      await page.evaluate(() => document.fonts.ready);
      const geometry = await page.evaluate(() => {
        const panel = document.querySelector('.search-card').getBoundingClientRect();
        return [...document.querySelectorAll('.search-result, .search-input, .search-filters button:not([hidden])')].map((node) => {
          const box = node.getBoundingClientRect();
          return { left: box.left, right: box.right, width: box.width, panelLeft: panel.left, panelRight: panel.right, client: node.clientWidth, scroll: node.scrollWidth };
        });
      });
      for (const box of geometry) {
        assert(box.left >= box.panelLeft && box.right <= box.panelRight, `${width}: complete results and controls fit within their card`);
        assert(box.scroll <= box.client + 1, `${width}: result text is not clipped inside the card`);
      }
      await page.screenshot({ path: path.join(artifactDir, `search-${width}.png`) });
      const tools = page.locator('[data-search-category="Tools"]');
      await tools.focus();
      await page.keyboard.press('Enter');
      assert.equal(await tools.getAttribute('aria-pressed'), 'true');
      const count = Number((await tools.getAttribute('aria-label')).match(/\d+/)[0]);
      assert.equal(await page.locator('#search-results a').count(), count);
      assert((await page.locator('.search-badge').allTextContents()).every((value) => value === 'Tool'));
      await page.locator('#search-results a').first().click();
      await page.waitForURL('**/tools/image-optimizer');
      await page.locator('[data-imgopt-pick]').waitFor();
      await page.waitForFunction(() => !history.state?.siteRouteProvisional && history.state?.siteRoute?.url?.includes('/tools/image-optimizer'));
      await page.goBack();
      await page.locator('[data-search-category="Tools"][aria-pressed="true"]').waitFor();
      assert.equal(await page.locator('#search-page-q').inputValue(), 'image', 'query and selected category survive returning from a result');
      await page.locator('#search-page-q').fill('synthetic digit generator');
      await page.getByRole('button', { name: 'Show all results', exact: true }).waitFor();
      await page.getByRole('button', { name: 'Show all results', exact: true }).click();
      assert.equal(await page.locator('#search-results a').first().getAttribute('href'), '/portfolio/digitGenerator');
      assert.equal(await page.locator('[data-search-category="All"]').evaluate((node) => node === document.activeElement), true);
      await page.locator('#search-page-q').fill('starfall');
      await page.waitForFunction(() => document.querySelector('#search-results a')?.getAttribute('href') === '/games/project-starfall');
      assert.deepEqual(await page.locator('#search-results a').evaluateAll((links) => links.map((link) => link.getAttribute('href'))), ['/games/project-starfall', '/games', '/']);
      await page.getByRole('button', { name: 'Games, 1 result', exact: true }).click();
      assert.deepEqual(await page.locator('.search-badge').allTextContents(), ['Game']);
      assert.equal(await page.locator('#search-results mark').first().innerText(), 'Starfall');
      await page.locator('#search-page-q').fill('unfindablezzq');
      await page.waitForFunction(() => document.querySelector('#search-status').textContent.includes('No results'));
      assert.equal(await page.locator('#search-filters').isVisible(), false);
      await page.locator('#search-page-q').fill('');
      await page.waitForFunction(() => document.querySelector('#search-status').textContent.startsWith('Try a tool name'));
      assert.equal(await page.locator('#search-results a').count(), 0);
      for (const [phrase, expected] of [
        ['tag campaign links', '/tools/utm-batch-builder'],
        ['I need to tag campaign links', '/tools/utm-batch-builder'],
        ['campaign links', '/tools/utm-batch-builder'],
        ['UTM Batch Builder', '/tools/utm-batch-builder'],
        ['compare documents', '/tools/text-compare'],
        ['text compare', '/tools/text-compare']
      ]) {
        await page.locator('#search-page-q').fill(phrase);
        await page.locator('#search-page-q').press('Enter');
        await page.waitForFunction(value => document.querySelector('#search-status').textContent.includes(value), phrase);
        assert.equal(await page.locator('#search-results a').first().getAttribute('href'), expected, phrase);
        assert(!new URL(page.url()).searchParams.has('q'));
      }
      await page.goto(`${base}/solutions`);
      const cards = await page.locator('.solution-card').evaluateAll(links =>
        links.map(link => [new URL(link.href).pathname, link.querySelector('h3').innerText]));
      const promises = new Map(cards);
      assert.equal(promises.size, 8);
      assert.match(promises.get('/portfolio/retailStore'), /store.*loss/i);
      assert.match(promises.get('/portfolio/digitGenerator'), /handwritten digit/i);
      assert.match(promises.get('/tools/qr-code-generator'), /QR code/i);
      for (const [url] of cards) {
        if (!url.startsWith('/tools/')) continue;
        const slug = url.split('/').pop();
        const tool = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../content/tools', slug + '.json'), 'utf8'));
        assert(tool.visibility === 'public' && !tool.hidden, `${slug} should be available to guests`);
      }
      assert.deepEqual(errors, []);
      console.log(`Search responsive flow passed: ${width}px`);
    } finally { await context.close(); }
  }

  const directSearch = await browser.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'block', reducedMotion: 'reduce' });
  const directSearchPage = await directSearch.newPage();
  try {
    await directSearchPage.goto(`${base}/search?q=synthetic+digit+generator`, { waitUntil: 'networkidle' });
    if (await directSearchPage.locator('#pcz-reject').isVisible()) await directSearchPage.locator('#pcz-reject').click();
    await directSearchPage.locator('[data-search-category="Projects"]').click();
    const project = directSearchPage.locator('#search-results a').first();
    await directSearchPage.waitForFunction(() => document.querySelector('#search-results a')?.href.includes('/portfolio/digitGenerator'));
    const destination = new URL(await project.getAttribute('href'), base);
    assert.equal(destination.pathname, '/portfolio/digitGenerator');
    assert.equal(destination.search, '', 'Search results lead to the canonical project page.');
    assert(!new URL(directSearchPage.url()).searchParams.has('q'));
    const input = directSearchPage.locator('#search-page-q');
    await input.focus();
    await directSearchPage.keyboard.press('Escape');
    await input.fill('starfall ');
    await directSearchPage.keyboard.press('ArrowDown');
    await directSearchPage.waitForFunction(() => document.activeElement === document.querySelector('#search-results a'));
    assert.equal(await input.inputValue(), 'starfall ', 'live search preserves the space before the next word');
    await directSearchPage.keyboard.press('ArrowDown');
    assert.equal(await directSearchPage.locator('#search-results a:focus').getAttribute('href'), '/games');
    await directSearchPage.keyboard.press('ArrowUp');
    assert.equal(await directSearchPage.locator('#search-results a:focus').getAttribute('href'), '/games/project-starfall');
    await directSearchPage.keyboard.press('Escape');
    assert.equal(await input.evaluate(node => node === document.activeElement), true);
    assert.equal(await input.inputValue(), 'starfall ', 'Escape in the results returns to the current query');
    await directSearchPage.keyboard.press('Escape');
    assert.equal(await input.evaluate(node => node === document.activeElement), true, 'clearing the query keeps focus');
    assert.equal(await input.inputValue(), '');
    assert.equal(await directSearchPage.evaluate(() => history.state.siteSearch.query), '');
    console.log('Direct search returns a canonical project link.');
  } finally { await directSearch.close(); }

  // Categories are counted/filtered before the display cap, including matches
  // ranked after the first 50; malformed result text is always escaped.
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'block', reducedMotion: 'reduce' });
  const fixtures = [
    ...Array.from({ length: 55 }, (_, index) => ({ title: `Signal ${index}`, category: 'Tools', url: `/tools/signal-${index}`, description: 'A signal tool.' })),
    { title: 'Zeta project', category: 'Portfolio', url: '/portfolio/zeta', description: 'A signal project.' },
    { title: 'Signal <img src=x onerror=alert(1)>', category: 'Pages', url: '/signal', description: 'signal' }
  ];
  await context.route('**/dist/search-index.json', (route) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ pages: fixtures }) }));
  const page = await context.newPage();
  try {
    await page.goto(`${base}/search?q=signal`, { waitUntil: 'networkidle' });
    if (await page.locator('#pcz-reject').isVisible()) await page.locator('#pcz-reject').click();
    assert.equal(await page.locator('#search-results a').count(), 50);
    assert.match(await page.locator('#search-status').innerText(), /50 of 57/);
    assert.equal(await page.locator('#search-results img').count(), 0);
    await page.locator('[data-search-category="Projects"]').click();
    assert.equal(await page.locator('#search-results a').count(), 1);
    assert.equal(await page.locator('#search-results a').first().getAttribute('href'), '/portfolio/zeta');
  } finally { await context.close(); }

  // A failed index load must remain an unavailable state, rather than a false
  // zero-match result; explicit retry fetches again and recovers.
  const recovery = await browser.newContext({ serviceWorkers: 'block', reducedMotion: 'reduce' });
  let unavailable = true;
  await recovery.route('**/dist/search-index.json', (route) => route.fulfill({ status: unavailable ? 503 : 200, contentType: 'application/json', body: unavailable ? '{}' : JSON.stringify({ pages: fixtures }) }));
  const recoveryPage = await recovery.newPage();
  try {
    await recoveryPage.goto(`${base}/search?q=signal`, { waitUntil: 'networkidle' });
    if (await recoveryPage.locator('#pcz-reject').isVisible()) await recoveryPage.locator('#pcz-reject').click();
    await recoveryPage.getByRole('button', { name: 'Try again', exact: true }).waitFor();
    assert.match(await recoveryPage.locator('#search-status').innerText(), /unavailable/);
    unavailable = false;
    await recoveryPage.getByRole('button', { name: 'Try again', exact: true }).click();
    await recoveryPage.locator('#search-results a').first().waitFor();
    assert.equal(await recoveryPage.locator('#search-results a').count(), 50);
  } finally { await recovery.close(); }
  console.log('Search ranking, category counts, cap, escaping and retry checks passed.');
}

async function main() {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'search-review-env-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    browser = await chromium.launch({ headless: true });
    await runSearchChecks({ browser, base: `http://127.0.0.1:${server.address().port}`, artifactDir: path.join(os.tmpdir(), 'search-implemented-2026-09-26') });
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
    fs.rmdirSync(envDir);
  }
}

module.exports = runSearchChecks;
if (require.main === module) main().catch((error) => { console.error(error); process.exitCode = 1; });
