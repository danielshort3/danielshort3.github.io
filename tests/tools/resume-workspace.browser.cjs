'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createLocalServer } = require('../../build/dev');
const { resumeService } = require('../../api/_lib/short-links-resumes');
const { catalogForRequest } = require('../../api/_lib/short-links-destinations');

function fixture(){
  const items = new Map();
  const requests = [];
  const get = async key => structuredClone(items.get(key) || null);
  const storage = {
    getLink: get, getGeneratedBatch: id => get('__batch__/' + id), getResumeRecord: id => get('__resume__/' + id),
    listAllItems: async () => [...items.values()], listLinks: async () => [...items.values()].filter(row => row.entityType === 'link'),
    listClickHistory: async () => [], listAnalyticsEvents: async () => ({ items: [], configured: true, truncated: false }),
    async commitLinkGroup(record, links, revision){
      assert.equal(items.get(record.slug)?.revision ?? null, revision);
      for (const row of [record, ...links]) items.set(row.slug, structuredClone(row));
    }
  };
  const page = (id, label, path) => ({ id, label, path, group: 'Pages' });
  const personal = [page('contact', 'Personal contact', '/contact')];
  const professional = {
    tourism: [page('home', 'Tourism home', '/tourism'), page('filing', 'Filing Review', '/tourism/portfolio/filing-review'),
      page('booking', 'Booking Mix', '/tourism/portfolio/booking-mix'), page('hotel', 'Hotel Revenue', '/tourism/portfolio/hotel-revenue'),
      page('shared', 'Shared project', '/tourism/portfolio/shared')],
    analytics: [page('home', 'Analytics home', '/analytics'), page('shared', 'Shared project', '/analytics/portfolio/shared')],
    'data-science': [page('home', 'Data Science home', '/data-science')]
  };
  const catalog = catalogForRequest({ personal: async () => personal, professional: async () => professional });
  const service = resumeService(storage, catalog);
  function seed(id, title, edition, records){
    const links = records.map(([slug, entry, site, linkOpens = 0, qrOpens = 0]) => {
      const destination = new URL(entry.path, site === 'personal' ? 'https://www.danielshort.me' : 'https://danielshort.me').href;
      const link = { entityType: 'link', slug, batchId: id, batchTitle: title, label: entry.label, destination,
        target: { id: entry.id, edition: site }, clicks: linkOpens + qrOpens, linkOpens, qrOpens,
        lastOpenedAt: linkOpens + qrOpens ? '2026-11-29T12:00:00Z' : '' };
      items.set(slug, link);
      return { slug };
    });
    const batch = { slug: '__batch__/' + id, batchId: id, entityType: 'generatedBatch', edition, batchTitle: title, createdAt: '2026-11-28T10:00:00Z', links };
    items.set(batch.slug, batch);
  }
  seed('previous', 'Destination Analyst', 'tourism', [['v7K4p2', professional.tourism[0], 'tourism', 2, 1],
    ['m2Q8r5', professional.tourism[1], 'tourism', 1], ['c9N3t6', personal[0], 'personal']]);
  seed('reporting', 'Reporting Analyst', 'analytics', [['aa1234', professional.analytics[0], 'analytics']]);
  seed('research', 'Research Analyst', 'data-science', [['ds1234', professional['data-science'][0], 'data-science', 1]]);
  const fault = { list: true, create: true, patch: false, conflict: false };
  const gates = new Map();
  function holdNext(key){
    const hold = {};
    hold.started = new Promise(resolve => { hold.begin = resolve; });
    hold.wait = new Promise(resolve => { hold.release = resolve; });
    gates.set(key, hold);
    return hold;
  }
  async function releaseWhenReady(key){
    const held = gates.get(key);
    if (!held) return;
    gates.delete(key);
    held.begin();
    await held.wait;
  }
  async function handle(route){
    const req = route.request();
    const url = new URL(req.url());
    const ok = data => route.fulfill({ json: { ok: true, ...data } });
    if (url.pathname.endsWith('/sets/_destinations')) {
      await releaseWhenReady('catalog');
      return ok(await catalog.catalog());
    }
    if (!url.pathname.startsWith('/api/short-links/_resumes')) return ok({ links: [], sets: [], recentSessions: [], tools: [] });
    assert.equal(req.headers().authorization, 'Bearer test-resume-workspace');
    const id = url.pathname.split('/')[4] || '';
    const body = req.postDataJSON();
    requests.push({ method: req.method(), id, body });
    if (!id && req.method() === 'GET' && fault.list) {
      fault.list = false;
      return route.fulfill({ status: 503, json: { ok: false, error: 'Resume service unavailable.' } });
    }
    if (req.method() === 'GET') return id ? ok({ resume: await service.detail(id) }) : ok({ resumes: await service.list() });
    if (id) await releaseWhenReady('patch');
    if (fault.conflict && id) {
      fault.conflict = false;
      const current = await service.detail(id);
      await service.save(id, { title: 'Renamed elsewhere', requestId: crypto.randomUUID(), revision: current.revision });
    }
    try {
      const result = await service.save(id, body);
      if ((!id && fault.create) || (id && fault.patch)) {
        if (id) fault.patch = false;
        else fault.create = false;
        return route.abort('failed');
      }
      return ok({ resume: result });
    } catch (err) {
      return route.fulfill({ status: err.statusCode || 500, json: { ok: false, error: err.message } });
    }
  }
  return { handle, requests, items, fault, service, holdNext };
}

async function assertQr(page, slug){
  const matches = await page.locator('.resume-qr-tray canvas').evaluate((canvas, code) => {
    const qr = window.qrcode(0, 'H');
    qr.addData('https://dshort.me/' + code + '?__qr=1');
    qr.make();
    const n = qr.getModuleCount();
    const cell = canvas.width / (n + 8);
    const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const pixel = 4 * (Math.floor((4.5 + r) * cell) * canvas.width + Math.floor((4.5 + c) * cell));
      if ((pixels[pixel] < 128) !== qr.isDark(r, c)) return false;
    }
    return true;
  }, slug);
  assert(matches, 'The rendered matrix encodes the short URL with the QR attribution marker');
  const next = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Save QR image' }).click();
  const download = await next;
  assert.equal(download.suggestedFilename(), slug + '-qr.png');
  const contents = fs.readFileSync(await download.path());
  assert.equal(contents.subarray(1, 4).toString(), 'PNG');
  assert(contents.readUInt32BE(16) >= 600);
}

async function run(browser, base, width){
  const lab = fixture();
  const context = await browser.newContext({
    viewport: { width, height: width < 700 ? 844 : 1024 }, permissions: ['clipboard-read', 'clipboard-write'],
    reducedMotion: 'reduce', serviceWorkers: 'block'
  });
  const dir = process.env.BROWSER_ARTIFACT_DIR;
  async function shot(page, name){
    if (dir) {
      fs.mkdirSync(dir, { recursive: true });
      await page.screenshot({ path: path.join(dir, 'resumes-' + name + '-' + width + '.png'), animations: 'disabled' });
    }
  }
  try {
    await context.route('**/api/**', lab.handle);
    await context.addInitScript(() => {
      if (!sessionStorage.getItem('test-signed-out')) sessionStorage.setItem('shortlinks_admin_token', 'test-resume-workspace');
    });
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(base + '/tools/short-links');
    assert.match(await page.title(), /Resume|Links/i);
    const reject = page.locator('#pcz-reject');
    if (await reject.isVisible()) await reject.click();
    const area = page.locator('[data-resumes-root]');
    const phone = width <= 680;
    const action = name => area.getByRole('button', { name, exact: true });
    const link = name => area.getByRole('link', { name, exact: true });
    const check = name => area.locator('.resume-chooser').getByRole('checkbox', { name, exact: true });
    const clipboard = () => page.evaluate(() => navigator.clipboard.readText());
    async function mode(name){
      const menu = page.locator('.shortlinks-tools-menu');
      if (!await menu.evaluate(el => el.open)) await menu.locator(':scope > summary').click();
      await menu.getByRole('tab', { name, exact: true }).click();
    }
    await area.getByText('Resume service unavailable.').waitFor();
    await action('Retry').click();
    await area.getByRole('heading', { name: 'My resumes' }).waitFor();
    await link('Destination Analyst').waitFor();
    assert.match(await area.getByRole('row', { name: /Destination Analyst/ }).innerText(), /2 of 3/);
    await shot(page, 'list');
    await area.getByPlaceholder('Find a resume').fill('missing');
    await area.getByText('No matching resumes.').waitFor();
    await area.getByPlaceholder('Find a resume').fill('tourism');
    assert.equal(await area.locator('tbody tr').count(), 1);
    await action('Copy links for Destination Analyst').click();
    await area.getByText('Resume links copied.').waitFor();
    assert.match(await clipboard(), /Filing Review: https:\/\/dshort\.me\/m2Q8r5/);
    await page.evaluate(() => {
      navigator.clipboard.writeText = async () => { throw new DOMException('Permission denied', 'NotAllowedError'); };
    });
    await action('Copy links for Destination Analyst').click();
    const manual = area.getByRole('textbox', { name: 'Links to copy' });
    assert.match(await manual.inputValue(), /Personal contact: https:\/\/dshort\.me\/c9N3t6/);
    assert(await manual.evaluate(field => field.selectionStart === 0 && field.selectionEnd === field.value.length));
    await page.evaluate(() => { delete navigator.clipboard.writeText; });
    await area.getByPlaceholder('Find a resume').fill('');
    await mode('All links');
    Object.assign(lab.items.get('aa1234'), { clicks: 7, linkOpens: 7, lastOpenedAt: '2026-11-30T12:00:00Z' });
    await mode('My resumes');
    await area.getByRole('row', { name: /Reporting Analyst/ }).getByText('7', { exact: true }).waitFor();
    Object.assign(lab.items.get('aa1234'), { clicks: 8, linkOpens: 8 });
    const account = page.locator('.shortlinks-account-menu');
    await account.locator(':scope > summary').click();
    await account.locator('[data-shortlinks="access-card"] > summary').click();
    await account.locator('[data-shortlinks="refresh"]').click();
    await area.getByRole('row', { name: /Reporting Analyst/ }).getByText('8', { exact: true }).waitFor();
    if (await account.evaluate(el => el.open)) await account.locator(':scope > summary').click();
    const catalogGate = lab.holdNext('catalog');
    try {
      await link('Destination Analyst').focus();
      await page.keyboard.press('Enter');
      await catalogGate.started;
      await page.waitForFunction(() => document.activeElement.dataset.resumeFocus === 'view-heading');
    } finally { catalogGate.release(); }
    await check('Filing Review').waitFor();
    assert.equal(await page.evaluate(() => document.activeElement.dataset.resumeFocus), 'view-heading');
    await area.getByRole('heading', { name: 'Choose pages' }).waitFor();
    if (phone) await link('Ready to paste').click();
    else await area.getByRole('heading', { name: 'Your 3 links' }).waitFor();
    assert.equal(await link('Preview Filing Review destination').getAttribute('href'), 'https://danielshort.me/tourism/portfolio/filing-review');
    await shot(page, 'links');
    if (phone) await link('Destination Analyst').click();
    await link('Performance').click();
    await area.getByRole('heading', { name: 'Link activity' }).waitFor();
    assert.match(await area.locator('.resume-metrics').innerText(), /3 link opens/);
    assert.match(await area.locator('.resume-metrics').innerText(), /1 QR open/);
    assert.match(await area.getByRole('row', { name: /Preview Personal contact destination/ }).innerText(), /Never opened/);
    await shot(page, 'performance');
    const dataPoint = lab.items.get('v7K4p2');
    dataPoint.clicks++;
    dataPoint.unclassifiedOpens = 1;
    await action('Refresh activity').click();
    await area.getByText('1 Unclassified open', { exact: true }).waitFor();
    await page.reload();
    await area.getByRole('heading', { name: 'Link activity' }).waitFor();
    assert.match(page.url(), /resume=previous&view=performance/);

    if (phone) await link('My resumes').click();
    await link('New resume').click();
    assert(await action('Use 0 pages').isDisabled());
    await area.getByLabel('Resume name').fill('Tourism application');
    await area.getByLabel('Use pages from').selectOption('previous');
    await area.getByRole('button', { name: 'Use 3 pages' }).waitFor();
    assert.equal(await area.getByLabel('Default website').inputValue(), 'tourism');
    await shot(page, 'new');
    await action('Browse pages').click();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('analytics');
    assert.equal(await check('Filing Review').count(), 0);
    await check('Analytics home').check();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('tourism');
    await area.getByPlaceholder('Find a page').fill('hotel');
    assert.equal(await area.locator('.resume-chooser input[type=checkbox]').count(), 1);
    await area.locator('.resume-new').evaluate(form => { form.requestSubmit(); form.requestSubmit(); });
    await action('Retry save').waitFor();
    const creates = () => lab.requests.filter(item => item.method === 'POST');
    assert.equal(creates().length, 1, 'Double submission issued one creation request');
    const journal = await page.evaluate(() => sessionStorage.getItem('shortlinks_resume_request_v1'));
    assert(journal && !journal.includes('test-resume-workspace'));
    await page.reload();
    const paste = phone;
    await area.getByRole('heading', { name: paste ? 'Ready to paste' : 'Your 4 links' }).waitFor();
    assert.equal(creates().length, 2);
    assert.deepEqual(creates()[1].body, creates()[0].body, 'An uncertain creation reload replays precisely the original action');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('shortlinks_resume_request_v1')), null);
    const freshId = new URL(page.url()).searchParams.get('resume');
    const fresh = await lab.service.detail(freshId);
    const filing = fresh.pages.find(item => item.label === 'Filing Review');
    assert.notEqual(filing.slug, 'm2Q8r5');
    assert.equal(fresh.summary.totalOpens, 0);
    await action('Copy link for Filing Review').click();
    assert.equal(await clipboard(), 'https://dshort.me/' + filing.slug);
    await action('Copy all 4 links').click();
    const copied = await clipboard();
    assert.equal(copied.split('\n').length, 4);
    assert(copied.includes('Analytics home: https://dshort.me/'));
    const qrButton = action('QR code for Filing Review');
    await qrButton.focus();
    await page.keyboard.press('Enter');
    assert.equal(await page.evaluate(() => document.activeElement.textContent), 'Save QR image');
    await page.keyboard.press('Shift+Tab');
    assert.equal(await page.evaluate(() => document.activeElement.getAttribute('aria-label')), 'Close QR preview');
    await page.keyboard.press('Enter');
    assert.equal(await page.evaluate(() => document.activeElement.getAttribute('aria-label')), 'QR code for Filing Review');
    await page.keyboard.press('Tab');
    assert.notEqual(await page.evaluate(() => document.activeElement.tagName), 'BODY');
    await page.keyboard.press('Shift+Tab');
    await page.keyboard.press('Enter');
    await assertQr(page, filing.slug);
    await shot(page, 'qr');
    if (paste) await link('Tourism application').click();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('tourism');
    lab.fault.patch = true;
    await check('Filing Review').uncheck();
    await action('Retry save').click();
    await area.locator('.resume-ready-panel').getByText('Your 3 links', { exact: true }).waitFor({ state: 'attached' });
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    let updates = lab.requests.filter(item => item.method === 'PATCH');
    assert.deepEqual(updates[0].body, updates[1].body);
    assert.equal((await lab.service.detail(freshId)).pages.find(item => item.slug === filing.slug).selected, false);
    await check('Filing Review').check();
    assert(await check('Filing Review').isChecked());
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    assert.equal((await lab.service.detail(freshId)).pages.find(item => item.label === 'Filing Review').slug, filing.slug);
    assert.equal((await lab.service.detail(freshId)).pages.length, 4);
    const held = lab.holdNext('patch');
    try {
      await check('Booking Mix').check();
      await held.started;
      await check('Hotel Revenue').check();
      await link('My resumes').click();
    } finally { held.release(); }
    await link('Tourism application').click();
    const queued = await lab.service.detail(freshId);
    assert.equal(queued.summary.selectedCount, 6, 'Navigating away waits for the latest queued edit');
    assert.equal(new Set(queued.pages.map(page => page.slug)).size, 6);
    await action('Edit resume details').click();
    await area.getByLabel('Resume name').fill('Renamed application');
    lab.fault.conflict = true;
    await action('Save details').click();
    await action('Reload resume').click();
    await area.getByRole('heading', { name: /Renamed elsewhere/ }).waitFor();
    await link('Performance').click();
    await area.getByRole('heading', { name: 'Link activity' }).waitFor();
    assert.equal(await area.getByText('Never opened', { exact: true }).count(), 6);
    await link('Links').click();
    await check('Shared project').check();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('analytics');
    await check('Shared project').check();
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    if (phone) await link('Ready to paste').click();
    await action('Copy link for Shared project · Analytics').click();
    await action('QR code for Shared project · Tourism').click();
    await area.getByRole('heading', { name: 'QR for Shared project · Tourism' }).waitFor();
    await action('Copy all 8 links').click();
    const mixed = await clipboard();
    assert.match(mixed, /Shared project · Tourism: https:\/\/dshort.me\//);
    assert.match(mixed, /Shared project · Analytics: https:\/\/dshort.me\//);
    await link(phone ? 'View performance' : 'Performance').click();
    await link('Preview Shared project · Tourism destination').waitFor();
    await link('Preview Shared project · Analytics destination').waitFor();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'No horizontal viewport overflow');
    assert.deepEqual(errors, []);
    await page.evaluate(() => {
      sessionStorage.setItem('test-signed-out', 'yes');
      window.ShortLinksClient.clearToken();
    });
    await page.locator('[data-shortlinks="signed-out"]').waitFor();
    assert.equal(await area.innerText(), '');
    const count = lab.requests.length;
    await page.reload();
    await page.locator('[data-shortlinks="signed-out"]').waitFor();
    assert.equal(lab.requests.length, count);
    console.log('Named resume workspace passed at ' + width + 'px, including creation replay, retained codes, clipboard, QR PNG, conflicts, activity and sign-out.');
  } finally {
    await context.close();
  }
}

(async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'resume-workspace-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.BROWSER_EXECUTABLE_PATH } : {}) });
    const base = 'http://127.0.0.1:' + server.address().port;
    for (const width of [1536, 390]) await run(browser, base, width);
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
