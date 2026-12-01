'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createLocalServer } = require('../../build/dev');

function fixture(){
  const editions = {};
  for (const edition of ['personal', 'analytics', 'tourism', 'data-science']) {
    const prefix = edition === 'personal' ? '' : '/' + edition;
    editions[edition] = [{ id: 'portfolio', label: 'Project library', path: prefix + '/portfolio', group: 'Pages' }];
  }
  editions.tourism.push({ id: 'project:filing-review', label: 'Filing Review', path: '/tourism/portfolio/filing-review', group: 'Portfolio' });
  editions.analytics.push({ id: 'workplace:hotel', label: 'Hotel Reporting', path: '/analytics#workplace-hotel-reporting', group: 'Workplace' });
  const links = [];
  const requests = [];
  const batches = new Map();
  let saved = null;
  let loseResponse = true;
  async function respond(route){
    const req = route.request();
    const url = new URL(req.url());
    const body = req.postDataJSON() || {};
    requests.push({ path: url.pathname + url.search, method: req.method(), body });
    const ok = data => route.fulfill({ json: { ok: true, ...data } });
    if (url.pathname.endsWith('/sets/_destinations')) return ok({ version: 1, editions });
    if (url.pathname.endsWith('/_resumes')) {
      return ok({ resumes: [...batches.values()].map(({ batch }) => ({ id: batch.batchId, title: batch.batchTitle })) });
    }
    if (url.pathname.endsWith('/sets')) {
      if (req.method() === 'GET') return ok({ sets: saved ? [saved] : [] });
      saved = { ...body, setId: 'resume', updatedAt: '2026-11-30T12:00:00Z' };
      return ok({ set: saved });
    }
    if (url.pathname.endsWith('/sets/resume')) {
      saved = { ...saved, ...body, updatedAt: '2026-11-30T12:01:00Z' };
      return ok({ set: saved });
    }
    if (url.pathname.endsWith('/generate')) {
      let result = batches.get(body.requestId);
      if (!result) {
        const batchId = 'batch-' + (batches.size + 1);
        const generated = saved.entries.filter(entry => entry.enabled).map((entry, index) => {
          const edition = entry.target.edition === 'inherit' ? body.edition : entry.target.edition;
          const selected = editions[edition].find(p => p.id === entry.target.id);
          const origin = edition === 'personal' ? 'https://www.danielshort.me' : 'https://danielshort.me';
          const slug = batchId + '-' + index;
          return { label: entry.label, slug, batchId, batchTitle: body.batchTitle, destination: origin + selected.path,
            shortUrl: 'https://dshort.me/' + slug, clicks: 0, createdAt: '2026-11-30T12:05:00Z' };
        });
        result = { batch: { batchId, batchTitle: body.batchTitle, permanent: true }, links: generated };
        batches.set(body.requestId, result);
        links.push(...generated);
      }
      if (loseResponse) {
        loseResponse = false;
        return route.abort('failed');
      }
      return ok(result);
    }
    if (url.pathname === '/api/short-links') {
      if (req.method() === 'POST') {
        const link = { ...body, clicks: 0, updatedAt: '2026-11-30T12:00:00Z' };
        links.push(link);
        return ok({ link });
      }
      const batch = url.searchParams.get('batchId');
      return ok({ links: batch ? links.filter(link => link.batchId === batch) : links });
    }
    return ok({ links: [], sets: [], recentSessions: [], tools: [], clicks: [] });
  }
  return { respond, links, requests, batches };
}

async function checkAccessChanges(browser, base){
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce', serviceWorkers: 'block' });
  let releaseCatalog;
  const gate = new Promise(resolve => { releaseCatalog = resolve; });
  try {
    const mock = fixture();
    await context.route('**/api/**', async route => {
      if (new URL(route.request().url()).pathname.endsWith('/sets/_destinations')) await gate;
      return mock.respond(route);
    });
    await context.addInitScript(() => {
      const restore = new URLSearchParams(location.search).has('restore');
      if (!restore) sessionStorage.setItem('shortlinks_admin_token', 'fixture-one');
      let finishRestore;
      const restoring = restore ? new Promise(resolve => { finishRestore = resolve; }) : Promise.resolve();
      let account = null;
      const auth = {
        getAuth: () => account, getUser: value => value?.claims, isAdmin: value => !!value?.claims?.admin,
        authIsValid: () => !!account, ensureFreshAuth: async () => { await restoring; return account; },
        handleRedirect: async () => ({ handled: false }),
        getConfig: () => ({})
      };
      Object.defineProperty(window, 'ToolsAuth', { configurable: true, get: () => auth, set: () => {} });
      window.simulateAccount = (sub, idToken = '', notify = true) => {
        account = sub ? { sessionOnly: !idToken, idToken, claims: { sub, admin: true } } : null;
        finishRestore?.();
        if (notify) document.dispatchEvent(new CustomEvent('tools:auth-changed'));
      };
    });
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    const field = name => page.locator('[data-shortlinks="' + name + '"]');
    await page.goto(base + '/tools/short-links?mode=links');
    const reject = page.locator('#pcz-reject');
    if (await reject.isVisible()) await reject.click();
    await field('new-link-from-list').click();
    await field('destination').fill('https://example.test/resume-draft');
    const catalog = page.waitForRequest(request => new URL(request.url()).pathname.endsWith('/sets/_destinations'));
    await field('destination-picker-open').click();
    await catalog;
    assert(await field('destination-audience').isDisabled(), 'First-load catalog is still pending');
    await page.evaluate(() => window.simulateAccount('secondary-account'));
    assert.equal(await field('destination-modal').getAttribute('aria-hidden'), 'false', 'Account notification preserves the picker when the stored admin token still authorizes requests');
    releaseCatalog();
    await field('destination-audience').selectOption('tourism');
    await page.getByRole('button', { name: /Filing Review/ }).waitFor();
    assert.equal(await field('destination').inputValue(), 'https://example.test/resume-draft');
    await page.evaluate(() => {
      sessionStorage.setItem('shortlinks_pending_generation', 'previous-resume');
      window.ShortLinksClient.setToken('fixture-two');
    });
    assert.equal(await field('destination-modal').getAttribute('aria-hidden'), 'true');
    assert(await page.locator('#shortlinks-mode-single').isHidden());
    assert.equal(await field('destination').inputValue(), '');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('shortlinks_pending_generation')), null);
    await page.evaluate(() => window.ShortLinksClient.setToken(''));
    await field('new-link-from-list').click();
    await field('destination-picker-open').click();
    await field('destination-audience').selectOption('analytics');
    await page.evaluate(() => {
      window.simulateAccount('secondary-account', 'bearer-one');
      window.simulateAccount('secondary-account', 'bearer-two');
      window.simulateAccount('secondary-account');
    });
    assert.equal(await field('destination-audience').inputValue(), 'analytics');
    assert.equal(await field('destination-modal').getAttribute('aria-hidden'), 'false');
    await page.evaluate(() => window.simulateAccount('another-account'));
    assert.equal(await field('destination-modal').getAttribute('aria-hidden'), 'true');
    assert(await page.locator('#shortlinks-mode-single').isHidden());
    await page.evaluate(() => window.simulateAccount(null));
    await field('signed-out').waitFor();
    assert(await field('workspace').isHidden());

    // Discover a cookie session after startup without an auth notification, with the initial template load delayed.
    let releaseTemplates;
    const templateResponse = new Promise(resolve => { releaseTemplates = resolve; });
    await page.route('**/api/short-links/sets', async route => { await templateResponse; return mock.respond(route); });
    try {
      await page.goto(base + '/tools/short-links?restore=1&mode=links');
      await field('signed-out').waitFor();
      const loading = page.waitForRequest(request => new URL(request.url()).pathname === '/api/short-links/sets');
      await page.evaluate(() => window.simulateAccount('restored-account', '', false));
      await field('workspace').waitFor();
      await loading;
      await page.locator('.shortlinks-tools-menu > summary').click();
      await page.locator('#shortlinks-tab-templates').click();
      const row = page.locator('[data-set-row-id]').first();
      await row.locator('[data-set-row-picker]').click();
      await field('destination-audience').selectOption('tourism');
      await page.evaluate(() => window.simulateAccount('restored-account', 'renewed-bearer'));
      releaseTemplates();
      await page.getByText('Loaded 0 template(s).', { exact: true }).waitFor();
      await page.getByRole('button', { name: /Filing Review/ }).click();
      assert.equal(await row.locator('[data-set-row-field="destination"]').inputValue(), 'https://danielshort.me/tourism/portfolio/filing-review');
    } finally {
      releaseTemplates();
    }
    await page.evaluate(() => {
      window.ShortLinksClient.setToken('remembered-token', true);
      window.simulateAccount(null);
    });
    const other = await context.newPage();
    await other.goto(base + '/robots.txt?restore=1');
    await other.evaluate(() => localStorage.clear());
    await field('signed-out').waitFor();
    assert(await field('workspace').isHidden(), 'Clearing remembered access in another tab closes this workspace');
    console.log('Short Links kept single and template pickers across unchanged access, session restoration and renewal, and cleared them on credential changes.');
  } finally {
    releaseCatalog();
    await context.close();
  }
}

async function check(browser, base, width){
  const context = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: 'reduce', serviceWorkers: 'block' });
  try {
    const f = fixture();
    await context.route('**/api/**', f.respond);
    await context.addInitScript(() => {
      sessionStorage.setItem('shortlinks_admin_token', 'browser-fixture');
    });
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(base + '/tools/short-links?mode=links');
    const field = name => page.locator('[data-shortlinks="' + name + '"]');
    const reject = page.locator('#pcz-reject');
    if (await reject.isVisible()) await reject.click();
    await field('new-link-from-list').click();
    await field('destination-picker-open').click();
    await field('destination-audience').selectOption('analytics');
    await field('destination-search').fill('Filing');
    await page.getByText('No matches for "filing".', { exact: true }).waitFor();
    await field('destination-audience').selectOption('tourism');
    if (process.env.BROWSER_ARTIFACT_DIR) {
      await page.screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, 'resume-picker-' + width + '.png') });
    }
    await page.getByRole('button', { name: /Filing Review/ }).click();
    assert.equal(await field('destination').inputValue(), 'https://danielshort.me/tourism/portfolio/filing-review');
    await field('destination').fill('https://danielshort.me/tourism/portfolio/filing-review?utm_source=resume#findings');
    await field('create-link').click();
    await field('create-result').waitFor();
    const single = f.requests.find(req => req.method === 'POST' && req.path === '/api/short-links').body;
    assert.deepEqual(single.target, { id: 'project:filing-review', edition: 'tourism', search: '?utm_source=resume', hash: '#findings' });
    await field('editor-close').click();
    await page.locator('.shortlinks-tools-menu > summary').click();
    await page.locator('#shortlinks-tab-templates').click();
    await field('set-title').fill('Employer resume');
    await field('template-edition').selectOption('tourism');
    const rows = page.locator('[data-set-row-id]');
    await rows.nth(0).locator('[data-set-row-picker]').click();
    assert.equal(await field('destination-audience').inputValue(), 'inherit');
    await page.getByRole('button', { name: /Filing Review/ }).click();
    await field('set-add-row').click();
    await rows.nth(1).locator('[data-set-row-picker]').click();
    await field('destination-audience').selectOption('personal');
    await page.getByRole('button', { name: /Project library/ }).click();
    await field('set-save').click();
    await page.getByText('Saved template "Employer resume".', { exact: true }).waitFor();
    const template = f.requests.find(req => req.method === 'POST' && req.path.endsWith('/sets')).body;
    assert.equal(template.defaultEdition, 'tourism');
    assert.deepEqual(template.entries.map(row => row.target.edition), ['inherit', 'personal']);
    await field('batch-edition').selectOption('analytics');
    assert.match(await field('batch-preview').innerText(), /unavailable on Analytics/);
    assert(await field('batch-generate').isDisabled());
    await field('batch-edition').selectOption('tourism');
    assert.match(await field('batch-preview').innerText(), /https:\/\/www.danielshort.me\/portfolio/);
    await field('set-generate').evaluate(form => { form.requestSubmit(); form.requestSubmit(); });
    await page.waitForFunction(() => document.querySelector('[data-shortlinks="batch-status"]').dataset.tone === 'error');
    assert.equal(f.requests.filter(req => req.path.endsWith('/generate')).length, 1);
    await field('batch-generate').click();
    const activity = page.getByRole('button', { name: /View this resume/ });
    await activity.waitFor();
    assert.equal(f.batches.size, 1, 'Retry uses the original request ID');
    const firstId = f.requests.filter(req => req.path.endsWith('/generate'))[0].body.requestId;
    assert.equal(f.requests.filter(req => req.path.endsWith('/generate'))[1].body.requestId, firstId);
    f.links.find(link => link.batchId === 'batch-1').clicks = 1;
    f.links.find(link => link.batchId === 'batch-1').lastClickedAt = '2026-11-30T12:06:00Z';
    await activity.click();
    await field('batch-activity-links').getByText(/1 click · Last clicked/).waitFor();
    assert.match(await field('batch-activity-links').innerText(), /0 clicks · Never opened/);
    if (process.env.BROWSER_ARTIFACT_DIR) {
      await field('resume-activity').scrollIntoViewIfNeeded();
      await field('resume-activity').screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, 'resume-activity-' + width + '.png') });
    }
    await field('batch-generate').click();
    await page.waitForFunction(() => document.querySelector('[data-shortlinks="batch-results"]').textContent.includes('batch-2-'));
    await activity.click();
    await page.waitForFunction(() => document.querySelector('[data-shortlinks="batch-activity-links"]').textContent.includes('batch-2-'));
    assert.equal(f.batches.size, 2);
    assert(!/batch-1|1 click ·/.test(await field('batch-activity-links').innerText()));
    await page.reload();
    await page.waitForFunction(() => document.querySelector('[data-shortlinks="batch-activity-links"]').textContent.includes('batch-2-'));
    assert.equal(await field('activity-batch').inputValue(), 'batch-2');
    await field('template-edition').selectOption('data-science');
    const missing = rows.nth(0).locator('[data-set-row-field="destination"]');
    assert.equal(await missing.getAttribute('aria-invalid'), 'true');
    assert.equal(await rows.nth(1).locator('[data-set-row-field="destination"]').inputValue(), 'https://www.danielshort.me/portfolio');
    await rows.nth(0).locator('[data-set-row-field="enabled"]').uncheck();
    await field('set-save').click();
    await page.getByText('Saved template "Employer resume".', { exact: true }).waitFor();
    const update = f.requests.find(req => req.method === 'PATCH' && req.path.endsWith('/sets/resume')).body;
    assert.equal(update.entries[0].enabled, false);
    assert.equal(update.entries[0].target.id, 'project:filing-review');
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    assert.deepEqual(errors, []);
    console.log('Resume shortcuts passed at ' + width + 'px.');
  } finally {
    await context.close();
  }
}

(async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'resume-shortcuts-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.BROWSER_EXECUTABLE_PATH } : {}) });
    const base = 'http://127.0.0.1:' + server.address().port;
    await checkAccessChanges(browser, base);
    for (const width of [1400, 390]) await check(browser, base, width);
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
