'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createLocalServer } = require('../../build/dev');
const { resumeService } = require('../../api/_lib/short-links-resumes');
const { readClickHistory } = require('../../api/_lib/short-links-history');
const { catalogForRequest } = require('../../api/_lib/short-links-destinations');

function fixture(){
  const items = new Map();
  const requests = [];
  const get = async key => structuredClone(items.get(key) || null);
  const storage = {
    getLink: get, getGeneratedBatch: id => get('__batch__/' + id), getResumeRecord: id => get('__resume__/' + id),
    listAllItems: async () => [...items.values()], listLinks: async () => [...items.values()].filter(row => row.entityType === 'link'),
    listClickHistory: async () => [], listAnalyticsEvents: async () => ({ items: [], configured: true, truncated: false }),
    getClickBaseline: async () => null,
    async readClickHistoryChunk({ slug, beforeId, inclusive, limit }){
      const rows = events.filter(event => event.slug === slug &&
        (!beforeId || event.clickId < beforeId || (inclusive && beforeId === event.clickId)));
      return { items: rows.slice(0, limit), more: rows.length > limit };
    },
    async commitLinkGroup(record, links, revision){
      assert.equal(items.get(record.slug)?.revision ?? null, revision);
      for (const row of [record, ...links]) items.set(row.slug, structuredClone(row));
    },
    async commitResumeRemovalChunk(previous, next, ownedLinks){
      if (fault.chunk) {
        fault.chunk = false;
        throw Object.assign(new Error('Connection interrupted during removal.'), { statusCode: 503 });
      }
      const saved = items.get(previous.slug);
      assert.equal(saved.revision, previous.revision);
      assert.equal(saved.issued.length, previous.issued.length);
      for (const link of ownedLinks) assert.equal(items.get(link.slug)?.batchId, previous.resumeId);
      for (const link of ownedLinks) items.delete(link.slug);
      items.set(next.slug, structuredClone(next));
    }
  };
  const page = (id, label, path) => ({ id, label, path, group: 'Pages' });
  const personal = [page('contact', 'Personal contact', '/contact')];
  personal[0].preview = require('../../api/_lib/short-links-personal-pages.json').find(row => row.id === 'contact').preview;
  const professional = {
    tourism: [page('home', 'Tourism home', '/tourism'), page('filing', 'Filing Review', '/tourism/portfolio/filing-review'),
      page('booking', 'Booking Mix', '/tourism/portfolio/booking-mix'), page('hotel', 'Hotel Revenue', '/tourism/portfolio/hotel-revenue'),
      page('shared', 'Shared project', '/tourism/portfolio/shared'),
      page('filing-evidence', 'Filing evidence', '/tourism/portfolio/filing-review?year=2024#evidence')],
    analytics: [page('home', 'Analytics home', '/analytics'), page('shared', 'Shared project', '/analytics/portfolio/shared')],
    'data-science': [page('home', 'Data Science home', '/data-science')]
  };
  const catalog = catalogForRequest({ personal: async () => personal, professional: async () => professional });
  professional.tourism[1].preview = '/tourism/_previews/' + '1'.repeat(20) + '.webp';
  professional.tourism[1].description = 'Compares fictional hotel filings to flag unusual revenue declines.';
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
  function extraLegacy(){
    seed('old-mail', 'Older mailing', 'analytics', [
      ['own123', professional.analytics[0], 'analytics'], ['lost123', personal[0], 'personal'], ['moved123', personal[0], 'personal']
    ]);
    items.delete('lost123');
    delete items.get('moved123').batchId;
  }
  function mixedFixedUrls(){
    seed('printed', 'Printed references', 'analytics', [
      ['old-fil', professional.tourism[1], 'tourism', 2], ['old-section', professional.tourism[5], 'tourism'],
      ['old-other', professional.tourism[5], 'tourism'], ['old-contact', personal[0], 'personal'],
      ['old-extra', personal[0], 'personal'], ['old-science', professional['data-science'][0], 'data-science'],
      ['old-hash', professional.tourism[5], 'tourism'], ['old-external', personal[0], 'personal']
    ]);
    for (const link of items.values()) if (link.batchId === 'printed' && link.entityType === 'link') delete link.target;
    Object.assign(items.get('old-other'), { label: 'Earlier filing evidence', destination: 'https://danielshort.me/tourism/portfolio/filing-review?year=2023#evidence' });
    Object.assign(items.get('old-hash'), { label: 'Follow-up section', destination: 'https://danielshort.me/tourism/portfolio/filing-review?year=2024#follow-up' });
    Object.assign(items.get('old-external'), { label: 'Employer portal', destination: 'https://example.test/analytics' });
  }
  const events = [
    ['v7K4p2', '2026-11-29T12:00:00Z', 'qr', 'Denver'], ['m2Q8r5', '2026-11-28T18:00:00Z', 'link', 'Boulder'],
    ['v7K4p2', '2026-11-28T10:00:00Z', 'link', 'Grand Junction'], ['ds1234', '2026-11-27T13:00:00Z', 'link', 'Fort Collins']
  ].map(([slug, clickedAt, channel, city], index) => ({
    slug, clickedAt, channel, city, clickId: clickedAt + '#' + index, country: 'US', userAgent: 'Fixture browser',
    refererHost: 'example.test', label: items.get(slug).label, destination: items.get(slug).destination
  }));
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
    if (url.pathname === '/api/short-links') return ok({ links: await storage.listLinks() });
    const scopedHistory = url.pathname.match(/^\/api\/short-links\/(?:_resumes\/([^/]+)\/clicks|clicks\/([^/]+))$/);
    if (scopedHistory) {
      assert.equal(req.headers().authorization, 'Bearer test-resume-workspace');
      const [, resumeId, slug] = scopedHistory;
      // A small server page exercises real cursor handling with a short, readable fixture.
      const options = { limit: 2, cursor: url.searchParams.get('cursor') || '' };
      return ok(resumeId ? await service.history(resumeId, options)
        : await readClickHistory('link:' + slug, [await storage.getLink(slug)], options, storage));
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
    try {
      if (req.method() === 'GET') {
        if (id) await releaseWhenReady('resume-detail');
        return id ? ok({ resume: await service.detail(id) }) : ok({ resumes: await service.list() });
      }
      if (req.method() === 'DELETE') {
        await releaseWhenReady('remove');
        return ok(await service.remove(id, body.revision, body));
      }
      if (id) await releaseWhenReady('patch');
      if (fault.conflict && id) {
        fault.conflict = false;
        const current = await service.detail(id);
        await service.save(id, { title: 'Renamed elsewhere', requestId: crypto.randomUUID(), revision: current.revision });
      }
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
  return { handle, requests, items, fault, service, holdNext, extraLegacy, mixedFixedUrls };
}

async function assertQr(page, slug){
  const matches = await page.locator('.resume-view .resume-qr-tray canvas').evaluate((canvas, code) => {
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
  const editor = new URL(await page.getByRole('link', { name: 'Customize QR', exact: true }).getAttribute('href'), page.url());
  assert.equal(editor.pathname, '/tools/qr-code-generator');
  assert.equal(editor.searchParams.get('link'), slug);
  const next = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Save QR image' }).click();
  const download = await next;
  assert.equal(download.suggestedFilename(), slug + '-qr.png');
  const contents = fs.readFileSync(await download.path());
  assert.equal(contents.subarray(1, 4).toString(), 'PNG');
  assert(contents.readUInt32BE(16) >= 600);
  await page.evaluate(() => {
    const original = CanvasRenderingContext2D.prototype.fillText;
    const captions = [];
    CanvasRenderingContext2D.prototype.fillText = function(...args){
      captions.push(args[0]);
      return original.apply(this, args);
    };
    window.finishQrCaptions = () => {
      CanvasRenderingContext2D.prototype.fillText = original;
      delete window.finishQrCaptions;
      return captions;
    };
  });
  const printDownload = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Save QR with short URL' }).click();
  const printed = await printDownload;
  const captions = await page.evaluate(() => window.finishQrCaptions());
  assert.deepEqual(captions, ['Filing Review', 'dshort.me/' + slug], 'The printed URL is the ordinary link');
  assert.equal(printed.suggestedFilename(), slug + '-print.png');
  const image = fs.readFileSync(await printed.path());
  const sharp = require('sharp');
  const size = contents.readUInt32BE(16);
  assert(image.readUInt32BE(20) > size);
  assert.deepEqual(await sharp(image).extract({left:0,top:0,width:size,height:size}).raw().toBuffer(), await sharp(contents).raw().toBuffer(),
    'The printed QR has the same modules and quiet zone as the verified scan URL');
  const captionInk = await sharp(image).extract({left:0,top:size,width:size,height:image.readUInt32BE(20)-size}).raw().toBuffer();
  assert(captionInk.some(value => value < 80), 'The downloadable image visibly includes its caption');
  if (process.env.BROWSER_ARTIFACT_DIR) {
    fs.writeFileSync(path.join(process.env.BROWSER_ARTIFACT_DIR, 'printed-' + page.viewportSize().width + '-' + slug + '.png'), image);
  }
}

async function run(browser, base, width){
  const lab = fixture();
  const context = await browser.newContext({
    viewport: { width, height: width < 700 ? 844 : 1024 }, permissions: ['clipboard-read', 'clipboard-write'],
    hasTouch: width < 700,
    reducedMotion: width <= 680 ? 'reduce' : 'no-preference', serviceWorkers: 'block'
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
    const sample = require('../../api/_lib/short-links-personal-pages.json').find(row => row.id === 'contact');
    await context.route('https://danielshort.me/**/_previews/*', route => route.fulfill({
      path: path.join(__dirname, '../..', sample.preview), contentType: 'image/webp'
    }));
    await context.addInitScript(() => {
      if (!sessionStorage.getItem('test-signed-out')) sessionStorage.setItem('shortlinks_admin_token', 'test-resume-workspace');
      window.resumeMotionEvents = [];
      const animate = Element.prototype.animate;
      Element.prototype.animate = function(frames, options){
        if (options?.id?.startsWith('resume-')) window.resumeMotionEvents.push(options.id);
        return animate.call(this, frames, options);
      };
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
    const check = name => area.locator('.resume-picker').getByRole('checkbox', { name, exact: true });
    const selectedRows = area.locator('.resume-view .resume-selected-list > li');
    const saved = () => page.waitForFunction(() => !document.querySelector('.resume-view .resume-save'));
    async function add(pageName, edition){
      await action('Add pages').click();
      if (edition) await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption(edition);
      await check(pageName).check();
      await action('Apply selection').click();
    }
    const clipboard = () => page.evaluate(() => navigator.clipboard.readText());
    async function keepFrame(){
      await page.waitForFunction(() => document.querySelector('[data-site-route-panel]')?.contains(document.querySelector('[data-resumes-root]')));
      await page.evaluate(() => { window.resumeFrame = document.querySelector('[data-site-route-panel]'); });
    }
    async function assertFrame(){
      assert(await page.evaluate(() => window.resumeFrame?.isConnected && window.resumeFrame.contains(document.querySelector('[data-resumes-root]'))),
        'Resume actions keep the same tools panel mounted');
    }
    async function mode(name){
      await page.getByRole('tablist', { name: 'Workspace sections' }).getByRole('tab', { name, exact: true }).click();
    }
    await area.getByText('Resume service unavailable.').waitFor();
    await action('Retry').click();
    await area.getByRole('heading', { name: 'My resumes' }).waitFor();
    await link('Destination Analyst').waitFor();
    await keepFrame();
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
    await mode('All links & QR codes');
    Object.assign(lab.items.get('aa1234'), { clicks: 7, linkOpens: 7, lastOpenedAt: '2026-11-30T12:00:00Z' });
    await mode('My resumes');
    await assertFrame();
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
    assert.equal(await page.evaluate(() => document.activeElement.dataset.resumeFocus), 'view-heading');
    await area.getByRole('heading', { name: 'Selected pages' }).waitFor();
    assert.equal(await selectedRows.count(), 3);
    assert.equal(await check('Filing Review').count(), 0);
    assert.equal(await link('Preview Filing Review destination').getAttribute('href'), 'https://danielshort.me/tourism/portfolio/filing-review');
    // This workspace key remains valid as the Tools account changes.
    await page.evaluate(() => {
      const tools = window.ToolsAuth;
      const originals = { getAuth: tools.getAuth, getUser: tools.getUser, fetchWithAuth: tools.fetchWithAuth };
      window.fixtureTrackerAccount = 'first-owner';
      tools.getAuth = () => window.fixtureTrackerAccount ? { claims: { sub: window.fixtureTrackerAccount }, sessionOnly: true, expiresAt: Date.now() + 3600000 } : null;
      tools.getUser = auth => ({ sub: auth?.claims?.sub || '' });
      tools.fetchWithAuth = async (url, options) => {
        if (!String(url).includes('/_applications?')) return originals.fetchWithAuth(url, options);
        const subject = window.fixtureTrackerAccount;
        if (subject === 'next-owner') await new Promise(done => { window.releaseFixtureBacklinks = done; });
        return Response.json({ applications: [{ applicationId: subject, company: subject, title: 'Analyst' }] });
      };
      window.restoreFixtureTracker = () => {
        Object.assign(tools, originals);
        document.dispatchEvent(new Event('tools:auth-changed'));
      };
      document.dispatchEvent(new Event('tools:auth-changed'));
    });
    try {
      await link('first-owner · Analyst').waitFor();
      assert(await page.evaluate(() => {
        window.fixtureTrackerAccount = 'next-owner';
        document.dispatchEvent(new Event('tools:auth-changed'));
        return !document.querySelector('.resume-application-links a');
      }), 'Changing the tracker owner clears the old backlink synchronously');
      await page.waitForFunction(() => typeof window.releaseFixtureBacklinks === 'function');
      await page.evaluate(async () => {
        window.fixtureTrackerAccount = '';
        document.dispatchEvent(new Event('tools:auth-changed'));
        window.releaseFixtureBacklinks();
        await new Promise(resolve => requestAnimationFrame(resolve));
      });
      assert.equal(await area.locator('.resume-application-links a').count(), 0, 'An old subject’s pending response stays hidden after sign-out');
    } finally { await page.evaluate(() => window.restoreFixtureTracker()); }
    await shot(page, 'links');
    await action('Add pages').click();
    const pane = area.getByRole('complementary', { name: 'Page preview' });
    const requests = [];
    const collect = request => requests.push(request);
    const clicks = lab.items.get('m2Q8r5').clicks;
    page.on('request', collect);
    try {
      if (phone) await action('Preview Filing Review').tap();
      else await check('Filing Review').hover();
      const image = pane.getByRole('img', { name: 'Preview of Filing Review on Tourism' });
      await image.evaluate(img => img.decode());
      await pane.getByText('Compares fictional hotel filings to flag unusual revenue declines.').waitFor();
      assert((await image.getAttribute('src')).startsWith('https://danielshort.me/tourism/_previews/'));
      assert(await check('Filing Review').isChecked());
      assert.match(await pane.innerText(), /danielshort\.me\/tourism\/portfolio\/filing-review/);
      assert(await area.locator('.resume-picker').evaluate(picker => picker.contains(picker.querySelector('.resume-preview-pane'))));
      await action('Close page preview').click();
      assert.equal(await pane.locator('img').count(), 0);
      await check('Booking Mix').focus();
      await page.keyboard.press('Tab');
      await pane.getByText('Page image unavailable.').waitFor();
      assert.equal(await check('Booking Mix').isChecked(), false);
      await page.keyboard.press('Escape');
      await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('personal');
      await action('Preview Personal contact').click();
      await pane.locator('img').evaluate(img => img.decode());
      assert.equal(await pane.locator('img').getAttribute('src'), sample.preview);
      await area.getByPlaceholder('Find a page').fill('unmatched-preview');
      assert.equal(await pane.locator('img').count(), 0);
      assert.equal(lab.items.get('m2Q8r5').clicks, clicks);
      assert(requests.some(req => new URL(req.url()).pathname.includes('/_previews/')));
      for (const request of requests) {
        const url = new URL(request.url());
        assert(!request.isNavigationRequest() && url.hostname !== 'dshort.me');
        if (url.hostname === 'danielshort.me') assert.match(url.pathname, /^\/tourism\/_previews\/[a-f0-9]{20}\.webp$/);
        assert.doesNotMatch(url.pathname, /\/api\/short-links\/clicks|\/api\/go\//);
      }
    } finally { page.off('request', collect); }
    await action('Cancel').click();
    await action('Remove Filing Review from resume').click();
    await saved();
    assert.equal(await page.evaluate(() => document.activeElement.getAttribute('aria-label')), 'Remove Personal contact from resume');
    await add('Filing Review');
    await saved();
    const restored = (await lab.service.detail('previous')).pages.find(row => row.label === 'Filing Review');
    assert.equal(restored.slug, 'm2Q8r5');
    assert.equal(restored.opens, 1, 'Removing and restoring a page preserves the printed code and recorded opens');
    await link('Performance').click();
    await area.getByRole('heading', { name: 'Link activity' }).waitFor();
    assert.match(await area.locator('.resume-metrics').innerText(), /3 link opens/);
    assert.match(await area.locator('.resume-metrics').innerText(), /1 QR open/);
    assert.match(await area.getByRole('row', { name: /Preview Personal contact destination/ }).innerText(), /Never opened/);
    await shot(page, 'performance');
    const journalView = area.locator('.shortlinks-history');
    await journalView.locator('details').first().waitFor();
    await journalView.locator('details > summary').first().click();
    await journalView.getByText('Denver', { exact: true }).waitFor();
    const firstDetail = await journalView.locator('details').first().elementHandle();
    await action('Load older clicks').click();
    await journalView.locator('details').nth(2).waitFor();
    assert.equal(await journalView.locator('details').count(), 3);
    await journalView.locator('details > summary').last().click();
    await journalView.getByText('Grand Junction', { exact: true }).waitFor();
    assert(await firstDetail.evaluate(el => el.open && el.isConnected), 'Reading older events retains expanded metadata');
    await shot(page, 'click-history');
    await action('View click history for Filing Review').click();
    await journalView.locator('details').first().waitFor();
    assert.equal(await area.getByLabel('Show clicks for').inputValue(), 'm2Q8r5');
    await journalView.locator('details > summary').click();
    await journalView.getByText('Boulder', { exact: true }).waitFor();
    await area.getByLabel('Show clicks for').selectOption('c9N3t6');
    await journalView.getByText('No clicks yet.').waitFor();
    await action('Click history').click();
    await action('Load older clicks').waitFor();
    await assertFrame();
    const dataPoint = lab.items.get('v7K4p2');
    dataPoint.clicks++;
    dataPoint.unclassifiedOpens = 1;
    await action('Refresh activity').click();
    await area.getByText('1 Unclassified open', { exact: true }).waitFor();
    await page.reload();
    await area.getByRole('heading', { name: 'Link activity' }).waitFor();
    assert.match(page.url(), /resume=previous&view=performance/);
    await keepFrame();

    if (phone) await link('My resumes').click();
    const original = await lab.service.detail('previous');
    await link('New resume').click();
    assert(await action('Prepare 0 links').isDisabled());
    assert(await area.getByPlaceholder('Find a page').isVisible());
    const sourceChooser = area.getByLabel('Copy pages from');
    const firstLoad = lab.holdNext('resume-detail');
    try {
      await sourceChooser.focus();
      await sourceChooser.selectOption('reporting');
      await firstLoad.started;
      const outside = page.locator('header a[href]:visible').first();
      await outside.focus();
      firstLoad.release();
      await action('Prepare 1 link').waitFor();
      assert(await outside.evaluate(el => document.activeElement === el), 'Completing a source load preserves a new focus target');
    } finally { firstLoad.release(); }
    const secondLoad = lab.holdNext('resume-detail');
    try {
      await sourceChooser.focus();
      await sourceChooser.selectOption('previous');
      await secondLoad.started;
    } finally { secondLoad.release(); }
    await action('Prepare 3 links').waitFor();
    assert(await sourceChooser.evaluate(el => document.activeElement === el), 'Focus returns to the source when its copied pages arrive');
    await action('Prepare 3 links').click();
    assert(await area.getByLabel('Resume name').evaluate(input => input === document.activeElement && !input.validity.valid));
    await area.getByLabel('Resume name').fill('Tourism application');
    assert.equal(await area.locator('.resume-copied-pages li').count(), 3);
    assert.equal(await area.getByPlaceholder('Find a page').count(), 0);
    await shot(page, 'new');
    await action('Change pages').click();
    assert.equal(await area.getByLabel('Default website').inputValue(), 'tourism');
    assert.equal(await action('Copy URL for Filing Review').count(), 0, 'A source resume supplies destinations, never its existing codes');
    assert(await check('Filing Review').isChecked());
    await check('Filing Review').uncheck();
    await check('Booking Mix').check();
    await shot(page, 'page-picker');
    await area.getByText('Review selected pages', {exact:true}).click();
    assert.match(await area.locator('.resume-selection-review ul').innerText(), /Booking Mix · Tourism/);
    await check('Booking Mix').uncheck();
    await check('Filing Review').check();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('analytics');
    assert.equal(await check('Filing Review').count(), 0);
    await check('Analytics home').check();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('tourism');
    await area.getByPlaceholder('Find a page').fill('hotel');
    assert.equal(await area.locator('.resume-picker input[type=checkbox]').count(), 1);
    await area.getByPlaceholder('Find a page').press('Enter');
    assert.equal(lab.requests.filter(item => item.method === 'POST').length, 0);
    assert(await action('Prepare 4 links').isEnabled());
    await area.locator('.resume-new').evaluate(form => { form.requestSubmit(); form.requestSubmit(); });
    await action('Retry save').waitFor();
    const creates = () => lab.requests.filter(item => item.method === 'POST');
    assert.equal(creates().length, 1, 'Double submission issued one creation request');
    const journal = await page.evaluate(() => sessionStorage.getItem('shortlinks_resume_request_v1'));
    assert(journal && !journal.includes('test-resume-workspace'));
    await page.reload();
    await action('Copy all 4 links').waitFor();
    assert.equal(new URL(page.url()).searchParams.get('view'), null, 'Creation returns to the same selected list at every screen width');
    await keepFrame();
    assert.equal(creates().length, 2);
    assert.deepEqual(creates()[1].body, creates()[0].body, 'An uncertain creation reload replays precisely the original action');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('shortlinks_resume_request_v1')), null);
    const freshId = new URL(page.url()).searchParams.get('resume');
    const fresh = await lab.service.detail(freshId);
    const filing = fresh.pages.find(item => item.label === 'Filing Review');
    assert.notEqual(filing.slug, 'm2Q8r5');
    assert.equal(fresh.summary.totalOpens, 0);
    assert(fresh.pages.every(page => !original.pages.some(source => source.slug === page.slug)));
    const sourceAfterCopy = await lab.service.detail('previous');
    assert.deepEqual(sourceAfterCopy.pages, original.pages, 'Copying destinations leaves every original code and its history unchanged');
    assert.equal(await action('Copy URL for Filing Review').innerText(), 'Copy URL');
    await action('Copy URL for Filing Review').click();
    assert.equal(await clipboard(), 'https://dshort.me/' + filing.slug);
    assert.equal(await action('Copy linked title for Filing Review').innerText(), 'Copy linked title');
    await action('Copy linked title for Filing Review').click();
    await area.getByText('Linked project title copied.', { exact:true }).waitFor();
    const paste = await page.evaluate(async () => {
      const [item] = await navigator.clipboard.read();
      const html = new DOMParser().parseFromString(await (await item.getType('text/html')).text(), 'text/html');
      const link = html.querySelector('a');
      return { title:link?.textContent, href:link?.href, plain:await (await item.getType('text/plain')).text() };
    });
    assert.deepEqual(paste, { title:'Filing Review', href:'https://dshort.me/' + filing.slug, plain:'Filing Review — https://dshort.me/' + filing.slug });
    await page.evaluate(() => { navigator.clipboard.write = async () => { throw new DOMException('Unavailable', 'NotAllowedError'); }; });
    await action('Copy linked title for Filing Review').click();
    await area.getByText('Title and URL copied as plain text.', { exact:true }).waitFor();
    assert.equal(await clipboard(), paste.plain);
    await page.evaluate(() => { delete navigator.clipboard.write; });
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
    lab.fault.patch = true;
    await action('Remove Filing Review from resume').click();
    await action('Retry save').click();
    await action('Copy all 3 links').waitFor();
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    const updates = lab.requests.filter(item => item.method === 'PATCH' && item.id === freshId);
    assert.deepEqual(updates[0].body, updates[1].body);
    assert.equal((await lab.service.detail(freshId)).pages.find(item => item.slug === filing.slug).selected, false);
    await add('Filing Review');
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    assert.equal((await lab.service.detail(freshId)).pages.find(item => item.label === 'Filing Review').slug, filing.slug);
    assert.equal((await lab.service.detail(freshId)).pages.length, 4);
    const held = lab.holdNext('patch');
    try {
      await add('Booking Mix');
      await held.started;
      await add('Hotel Revenue');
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
    const beforeMulti = lab.requests.filter(item => item.method === 'PATCH').length;
    await action('Add pages').click();
    await check('Shared project').check();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('analytics');
    await check('Shared project').check();
    await area.getByRole('combobox', { name: 'Website', exact: true }).selectOption('');
    await area.getByPlaceholder('Find a page').fill('shared');
    assert(await check('Shared project · Tourism').isChecked());
    assert(await check('Shared project · Analytics').isChecked());
    await action('Apply selection').click();
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    assert.equal(lab.requests.filter(item => item.method === 'PATCH').length, beforeMulti + 1, 'Applying selections across editions makes a single save');
    await action('Copy URL for Shared project · Analytics').click();
    await action('QR code for Shared project · Tourism').click();
    await area.getByRole('heading', { name: 'QR for Shared project · Tourism' }).waitFor();
    await action('Copy all 8 links').click();
    const mixed = await clipboard();
    assert.match(mixed, /Shared project · Tourism: https:\/\/dshort.me\//);
    assert.match(mixed, /Shared project · Analytics: https:\/\/dshort.me\//);
    await link('Performance').click();
    await link('Preview Shared project · Tourism destination').waitFor();
    await link('Preview Shared project · Analytics destination').waitFor();
    await assertFrame();
    const motions = await page.evaluate(() => window.resumeMotionEvents);
    if (phone) assert.deepEqual(motions, [], 'Reduced motion skips resume view, row and checkbox animations');
    else for (const name of ['resume-view-change', 'resume-item-enter', 'resume-item-exit', 'resume-check']) {
      assert(motions.includes(name), 'Normal motion includes ' + name);
    }
    await link('My resumes').click();
    await action('Edit Reporting Analyst').click();
    const edits = () => lab.requests.filter(call => call.id === 'reporting' && call.method === 'PATCH').length;
    await action('Save details').click();
    assert.equal(edits(), 0, 'Accepting unchanged resume settings does not write a revision');
    await action('Edit resume details').click();
    await area.getByLabel('Resume name').fill('Reporting application');
    await area.getByLabel('Default website').selectOption('personal');
    await area.locator('.resume-view .resume-settings').evaluate(form => { form.requestSubmit(); form.requestSubmit(); });
    await area.getByRole('heading', { name: 'Reporting application' }).waitFor();
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    const edited = await lab.service.detail('reporting');
    assert.equal(edits(), 1, 'Double submission saves a single revision');
    assert.equal(edited.defaultEdition, 'personal');
    assert.equal(edited.pages[0].slug, 'aa1234');
    assert.equal(edited.summary.totalOpens, 8);
    await link('My resumes').click();
    await link('View performance for Reporting application (8 total opens)').click();
    await area.getByRole('heading', { name: 'Link activity' }).waitFor();
    await page.goBack();
    await link('Reporting application').click();
    const queuedEdit = lab.holdNext('patch');
    try {
      await add('Personal contact');
      await queuedEdit.started;
      await link('My resumes').click();
      await link('Performance').click();
    } finally { queuedEdit.release(); }
    await page.waitForFunction(() => !document.querySelector('.resume-save'));
    await area.getByRole('heading', { name: 'Link activity' }).waitFor();
    assert.match(page.url(), /resume=reporting&view=performance/, 'The latest tab navigation wins while an earlier one is waiting for a save');
    await link('My resumes').click();
    await action('Remove Research Analyst').click();
    await area.getByRole('heading', { name: 'Remove “Research Analyst”?' }).waitFor();
    await area.getByRole('radio', { name: 'Keep issued links' }).waitFor();
    assert(await area.getByRole('radio', { name: 'Keep issued links' }).isChecked());
    await shot(page, 'remove-confirmation');
    assert.equal(await page.evaluate(() => document.activeElement.dataset.resumeFocus), 'remove-cancel');
    await page.keyboard.press('Escape');
    assert.equal(await page.evaluate(() => document.activeElement.dataset.resumeFocus), 'remove-research');
    assert.equal(lab.requests.filter(call => call.method === 'DELETE').length, 0);
    await action('Remove Research Analyst').click();
    await area.getByRole('radio', { name: 'Keep issued links' }).waitFor();
    const deletion = lab.holdNext('remove');
    try {
      await action('Remove resume').evaluate(button => { button.click(); button.click(); });
      await deletion.started;
      assert(await action('Removing…').isDisabled());
    } finally { deletion.release(); }
    await area.getByText('Resume removed.', { exact: true }).waitFor();
    assert.equal(await link('Research Analyst').count(), 0);
    const deletes = lab.requests.filter(call => call.method === 'DELETE');
    assert.equal(deletes.length, 1);
    assert.deepEqual(deletes[0].body, { revision: 0 });
    await link('Renamed elsewhere').click();
    await action('Remove Renamed elsewhere').click();
    await area.getByRole('radio', { name: 'Keep issued links' }).waitFor();
    const beforeRemoval = await lab.service.detail(freshId);
    await lab.service.save(freshId, { title: 'Revised name', requestId: crypto.randomUUID(), revision: beforeRemoval.revision });
    await action('Remove resume').click();
    await action('Review updated resume').click();
    assert.equal(await area.getByLabel('Resume name').inputValue(), 'Revised name');
    await action('Cancel').click();
    await action('Remove Filing Review from resume').click();
    await saved();
    assert.equal(await selectedRows.count(), 7);
    await action('Remove Revised name').click();
    await area.getByText('8 issued links belong', { exact: false }).waitFor();
    await area.getByRole('radio', { name: 'Delete all issued links' }).check();
    await area.getByText('Printed short links and QR codes for these shortcuts will stop opening their destinations.').waitFor();
    await shot(page, 'delete-issued-links');
    lab.fault.chunk = true;
    await action('Remove resume and delete links').click();
    await action('Retry removal').waitFor();
    assert((await lab.service.detail(freshId)).removalPending);
    await page.reload();
    await keepFrame();
    await action('Retry removal of Revised name').click();
    await area.getByRole('radio', { name: 'Delete all issued links' }).waitFor();
    assert(await area.getByRole('radio', { name: 'Delete all issued links' }).isChecked());
    assert(await area.getByRole('radio', { name: 'Keep issued links' }).isDisabled());
    await action('Retry removal').click();
    await area.getByText('Resume and 8 issued links removed.', { exact: true }).waitFor();
    assert(beforeRemoval.pages.every(link => !lab.items.has(link.slug)), 'Every owned shortcut was removed, including the deselected Filing Review');
    assert(lab.items.has('m2Q8r5'), 'A separate code for the same Filing Review still resolves');
    const cascades = lab.requests.filter(call => call.method === 'DELETE' && call.body?.deleteLinks);
    assert.equal(cascades.length, 2);
    assert.equal(cascades[0].body.expectedLinkCount, 8);
    assert.deepEqual(cascades[0].body, cascades[1].body);
    await assertFrame();
    await mode('All links & QR codes');
    const retained = page.locator('[data-shortlinks="list"] [data-shortlinks-link-slug="ds1234"]');
    await retained.locator('[data-shortlinks="link-history"]').click();
    const retainedHistory = page.locator('.shortlinks-history:visible');
    await retainedHistory.locator('details > summary').click();
    await retainedHistory.getByText('Fort Collins', { exact: true }).waitFor();
    await assertFrame();
    await page.locator('[data-shortlinks="clicks-modal-close"]').click();
    await mode('My resumes');
    const keepId = (await lab.service.save('', { title: 'Keep these codes', defaultEdition: 'personal', requestId: crypto.randomUUID(),
      pages: [{ target: { id: 'contact', edition: 'personal' } }] })).id;
    const keepSlug = (await lab.service.detail(keepId)).pages[0].slug;
    await page.goto(base + '/tools/short-links?resume=' + keepId + '&view=ready');
    await action('Copy URL for Personal contact').waitFor();
    await action('Remove Personal contact from resume').click();
    await saved();
    assert.equal(await selectedRows.count(), 0, 'The last selected page can be removed');
    assert.equal(await page.evaluate(() => document.activeElement.dataset.resumeFocus), 'add-pages');
    await page.reload();
    await action('Add pages').waitFor();
    assert.equal(await selectedRows.count(), 0);
    await add('Personal contact');
    await saved();
    assert.equal((await lab.service.detail(keepId)).pages[0].slug, keepSlug);
    const delayedIssue = lab.holdNext('patch');
    try {
      await add('Hotel Revenue', 'tourism');
      await delayedIssue.started;
      await mode('All links & QR codes');
      await page.locator('[data-shortlinks="list"] [data-shortlinks-link-slug="' + keepSlug + '"]').waitFor();
    } finally { delayedIssue.release(); }
    await page.locator('[data-shortlinks="list"] [data-shortlinks-link-slug]').filter({ hasText: 'Hotel Revenue' }).waitFor();
    await mode('My resumes');
    await link('Keep these codes').click();
    await action('Remove Keep these codes').click();
    await action('Remove resume').click();
    await area.getByText('Resume removed.', { exact: true }).waitFor();
    assert(lab.items.has(keepSlug), 'The default keep scope preserves native codes');
    lab.extraLegacy();
    await page.reload();
    await action('Remove Older mailing').click();
    await area.getByText('1 issued link belongs', { exact: false }).waitFor();
    await area.getByRole('radio', { name: 'Delete all issued links' }).check();
    const removingLegacy = lab.holdNext('remove');
    const ownedRow = page.locator('[data-shortlinks="list"] [data-shortlinks-link-slug="own123"]');
    try {
      await action('Remove resume and delete links').click();
      await removingLegacy.started;
      await mode('All links & QR codes');
      await ownedRow.waitFor();
    } finally { removingLegacy.release(); }
    await ownedRow.waitFor({ state: 'detached' });
    assert(!lab.items.has('own123') && lab.items.has('moved123') && lab.items.has('aa1234'), 'Legacy deletion uses actual ownership');
    await mode('My resumes');
    lab.mixedFixedUrls();
    await page.goto(base + '/tools/short-links?resume=printed');
    await action('Add pages').click();
    assert.equal(await area.getByRole('combobox', { name: 'Website', exact: true }).inputValue(), 'analytics');
    assert.equal(await check('Filing Review').count(), 0, 'A targetless Tourism URL belongs to Tourism, including on an Analytics resume');
    const site = area.getByRole('combobox', { name: 'Website', exact: true });
    await site.selectOption('tourism');
    for (const label of ['Filing Review', 'Filing evidence', 'Earlier filing evidence', 'Follow-up section']) assert(await check(label).isChecked());
    assert.equal(await check('Filing evidence').count(), 1, 'The full catalog URL, including its query and fragment, matches the saved code');
    await check('Filing Review').focus();
    assert.equal(await page.evaluate(() => document.activeElement.dataset.resumeFocus), 'pick-old-fil');
    await site.selectOption('data-science');
    assert(await check('Data Science home').isChecked());
    await site.selectOption('');
    assert(await check('Employer portal · example.test').isChecked(), 'An external fixed destination is available under All websites');
    await site.selectOption('personal');
    assert(await check('Personal contact · old-contact').isChecked());
    assert(await check('Personal contact · old-extra').isChecked());
    await check('Personal contact · old-extra').uncheck();
    await action('Apply selection').click();
    await saved();
    const fixed = await lab.service.detail('printed');
    assert.equal(fixed.pages.length, 8, 'Distinct printed codes stay separate');
    assert.equal(fixed.pages.find(link => link.slug === 'old-extra').selected, false);
    assert.equal(fixed.pages.find(link => link.slug === 'old-contact').selected, true);
    await action('Remove Filing Review from resume').click();
    await saved();
    await add('Filing Review', 'tourism');
    await saved();
    const restoredFixed = (await lab.service.detail('printed')).pages;
    assert.equal(restoredFixed.length, 8);
    assert.equal(restoredFixed.find(link => link.slug === 'old-fil').opens, 2);
    assert.equal(restoredFixed.find(link => link.slug === 'old-fil').selected, true);
    await link('My resumes').click();
    await page.reload();
    await link('Reporting application').waitFor();
    assert.equal(await link('Research Analyst').count(), 0);
    assert.equal(await link('Revised name').count(), 0);
    await link('New resume').click();
    assert.equal(await area.getByLabel('Copy pages from').locator('option[value="research"]').count(), 0);
    assert.equal(await area.getByLabel('Copy pages from').locator('option[value="' + freshId + '"]').count(), 0);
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
    console.log('Resume workspace passed at ' + width + 'px, including staged page selection, issued-code reuse, keep and cascade removal, interrupted removal recovery, paged history, QR, motion and sign-out.');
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
