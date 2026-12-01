'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createLocalServer } = require('../../build/dev');
const { buildLinkPatch, nextLinkTimestamp } = require('../../api/_lib/short-links-management');

const links = [
  { slug: 'r7h5', label: 'Filing Review', destination: 'https://danielshort.me/tourism/portfolio/filing-review', batchId: 'resume-one', batchTitle: 'Tourism analyst', clicks: 5 },
  { slug: 'personal', label: 'Personal home', destination: 'https://www.danielshort.me/', clicks: 0 }
];
const event = (index, city, channel) => ({
  slug: links[0].slug, label: links[0].label, clickId: 'event-' + index,
  clickedAt: '2026-11-30T12:01:00Z', channel, city, region: 'CO', country: 'US',
  timezone: 'America/Denver', latitude: '39.7', longitude: '-104.9', destination: links[0].destination,
  placementName: 'Printed resume', placementId: 'cv', path: '/r7h5', host: 'dshort.me', statusCode: 302,
  referer: 'https://example.test/resumes', refererHost: 'example.test', userAgent: 'Mozilla/5.0 (iPhone) Version/18.0 Safari/605.1.15'
});

async function run(browser, origin, width) {
  const phone = width < 700;
  const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, hasTouch: phone, isMobile: phone,
    permissions: ['clipboard-read', 'clipboard-write'], reducedMotion: phone ? 'reduce' : 'no-preference', serviceWorkers: 'block' });
  const errors = [];
  const writes = [];
  const cursors = [];
  const codes = [...links, ...Array.from({ length: 8 }, (_, i) => ({ slug: 'control-' + i, label: 'Control ' + i, destination: 'https://example.test/control/' + i, clicks: 0 }))];
  const records = new Map(codes.map((link, i) => [link.slug, { ...link, permanent: link.slug === 'personal', disabled: false, expiresAt: 0,
    tags: [link.slug === 'r7h5' ? 'tourism' : 'existing'], createdAt: '2026-10-01T01:02:03Z', updatedAt: '2026-11-01T01:02:03Z' }]));
  let lostDelete = false;
  let olderFailed = false;
  let resumeTitle = 'Current tourism resume';
  try {
    await context.addInitScript(() => sessionStorage.setItem('shortlinks_admin_token', 'test-link-panel'));
    await context.route('**/api/**', async route => {
      const url = new URL(route.request().url());
      const ok = data => route.fulfill({ json: { ok: true, ...data } });
      if (url.pathname === '/api/short-links') {
        if (url.searchParams.get('view') === 'analytics') return ok({ analytics: { totals: { clicks: 3 }, days: 30 } });
        return ok({ links: [...records.values()] });
      }
      if (url.pathname.includes('/clicks/')) {
        assert.equal(route.request().headers().authorization, 'Bearer test-link-panel');
        if (url.pathname.endsWith('/personal')) return ok({ clicks: [], nextCursor: null, summary: { aggregateClicks: 0, historicalClicks: 0, recordedEventCount: 0 } });
        const cursor = url.searchParams.get('cursor');
        cursors.push(cursor);
        assert.equal(url.searchParams.get('limit'), '50');
        const summary = { aggregateClicks: 5, historicalClicks: 2, baselineAvailable: true, recordedEventCount: 3 };
        if (!cursor) return ok({ clicks: [event(3, 'Denver', 'qr'), event(2, 'Boulder', 'link')], nextCursor: 'opaque&/+=', summary });
        assert.equal(cursor, 'opaque&/+=');
        if (!olderFailed) {
          olderFailed = true;
          return route.fulfill({ status: 503, json: { ok: false, error: 'History temporarily unavailable.' } });
        }
        return ok({ clicks: [{ ...event(1, 'Grand Junction', 'unknown'), statusCode: 0 }], nextCursor: null, summary });
      }
      const match = url.pathname.match(/^\/api\/short-links\/(r7h5|personal|control-\d+)$/);
      if (match) {
        assert.equal(route.request().headers().authorization, 'Bearer test-link-panel');
        const slug = match[1];
        const record = records.get(slug);
        const method = route.request().method();
        const fail = (status, error) => route.fulfill({ status, json: { ok: false, error } });
        if (method === 'GET') return record ? ok({ link: record }) : fail(404, 'Link no longer exists.');
        const body = route.request().postDataJSON();
        writes.push({ slug, method, body });
        if (!record || body.expectedUpdatedAt !== record.updatedAt) return fail(409, 'This link changed.');
        if (method === 'DELETE') {
          records.delete(slug);
          if (lostDelete && slug === 'r7h5') { lostDelete = false; return fail(503, 'Connection lost after deletion.'); }
          return ok({});
        }
        assert.equal(method, 'PATCH');
        const updatedAt = nextLinkTimestamp(record);
        const patch = buildLinkPatch(body, record, updatedAt);
        const link = { ...record, ...patch, updatedAt };
        records.set(slug, link);
        return ok({ link });
      }
      if (url.pathname.endsWith('/_resumes')) return ok({ resumes: [{ id: 'active-resume', title: resumeTitle }] });
      if (url.pathname.endsWith('/_destinations')) return ok({ editions: { personal: { pages: [] }, tourism: { pages: [] }, analytics: { pages: [] }, 'data-science': { pages: [] } } });
      return ok({ sets: [], links: [], tools: [], recentSessions: [] });
    });
    const page = await context.newPage();
    page.setDefaultTimeout(7500);
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(origin + '/tools/short-links?mode=links');
    assert.match(await page.title(), /Links/i);
    const consent = page.locator('#pcz-reject');
    if (await consent.isVisible()) await consent.click();
    const library = page.locator('[data-shortlinks="list"]');
    const row = library.locator('[data-shortlinks-link-slug="r7h5"]');
    const historyButton = row.getByRole('button', { name: /Click history for Filing Review/ });
    await historyButton.waitFor();
    await page.waitForFunction(() => document.querySelector('.site-frame__slot-content')?.contains(document.querySelector('[data-shortlinks="list"]')));
    await page.evaluate(() => { window.testLinkSlot = document.querySelector('.site-frame__slot-content'); });
    async function contained(dialog) {
      assert(await dialog.evaluate(el => {
        const slot = window.testLinkSlot;
        const r = el.getBoundingClientRect(), p = slot.getBoundingClientRect();
        return slot.isConnected && slot.contains(el) && r.width > 0 && r.height > 0 && r.left >= p.left - 2 &&
          r.right <= p.right + 2 && r.top >= Math.max(p.top, 0) - 2 && r.bottom <= Math.min(innerHeight, p.bottom) + 2;
      }), 'The visible window fits inside the original Tools slot and the viewport');
    }
    async function shot(name) {
      if (!process.env.BROWSER_ARTIFACT_DIR) return;
      fs.mkdirSync(process.env.BROWSER_ARTIFACT_DIR, { recursive: true });
      await page.screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, 'library-' + name + '-' + width + '.png'), animations: 'disabled' });
    }
    await shot('links');
    await historyButton.click();
    const historyWindow = page.getByRole('dialog', { name: 'Click history' });
    await contained(historyWindow);
    const viewer = historyWindow.locator('.shortlinks-history');
    const items = viewer.locator('details');
    await items.first().waitFor();
    assert.match(await viewer.innerText(), /5 total clicks/);
    assert.match(await viewer.innerText(), /2 earlier clicks/);
    await items.first().locator('summary').click();
    await items.first().getByText('Safari', { exact: true }).waitFor();
    assert.match(await items.first().innerText(), /Denver/);
    assert.match(await items.first().innerText(), /Printed resume/);
    await shot('event');
    await viewer.getByRole('button', { name: 'Load older clicks' }).click();
    await viewer.getByText('History temporarily unavailable.').waitFor();
    assert.equal(await items.count(), 2);
    const retry = viewer.getByRole('button', { name: 'Try again' });
    await retry.focus();
    await page.keyboard.press('Enter');
    await items.nth(2).waitFor();
    assert.equal(await items.count(), 3);
    assert(await items.nth(2).locator('summary').evaluate(node => node === document.activeElement), 'Keyboard focus follows the final page of older clicks');
    assert(await items.first().evaluate(el => el.open));
    await items.nth(2).locator('summary').click();
    await items.nth(2).getByText('Grand Junction', { exact: true }).waitFor();
    assert(!await viewer.getByRole('button', { name: 'Load older clicks' }).isVisible());
    assert.match(await items.nth(2).innerText(), /Source unavailable/);
    assert.doesNotMatch(await items.nth(2).innerText(), /Redirect status/);
    await contained(historyWindow);
    await shot('history');
    await page.keyboard.press('Escape');
    assert(await historyButton.evaluate(el => el === document.activeElement));
    await row.getByRole('button', { name: 'Copy link for Filing Review' }).click();
    assert.match(await page.evaluate(() => navigator.clipboard.readText()), /\/r7h5$/);
    await row.getByRole('button', { name: 'QR code for Filing Review' }).click();
    const qr = page.getByRole('dialog', { name: 'QR code' });
    await contained(qr);
    assert.match(await qr.innerText(), /__qr=1/);
    const saved = page.waitForEvent('download');
    await qr.getByRole('link', { name: 'Download PNG' }).click();
    const download = await saved;
    assert.equal(download.suggestedFilename(), 'r7h5.png');
    const data = fs.readFileSync(await download.path());
    assert.equal(data.subarray(1, 4).toString(), 'PNG');
    assert(data.readUInt32BE(16) >= 900);
    await shot('qr');
    await page.keyboard.press('Escape');
    await library.locator('[data-shortlinks-link-slug="personal"] [data-shortlinks="link-history"]').click();
    await historyWindow.getByText('No clicks yet.').waitFor();
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'New standalone link' }).click();
    const editor = page.getByRole('dialog', { name: /Create a (short )?link/i });
    await contained(editor);
    await editor.getByRole('button', { name: 'Choose a website page' }).click();
    const picker = page.getByRole('dialog', { name: 'Pick a destination' });
    await contained(picker);
    await page.keyboard.press('Escape');
    assert(await editor.isVisible());
    await page.keyboard.press('Escape');
    async function checkMenu(target, useLast) {
      const trigger = target.locator('.shortlinks-library-menu-trigger');
      await trigger.scrollIntoViewIfNeeded();
      const metrics = () => target.evaluate(el => {
        const rect = el.getBoundingClientRect();
        const neighbor = el.nextElementSibling || el.previousElementSibling;
        return [rect.height, rect.top, neighbor.getBoundingClientRect().top];
      });
      const before = await metrics();
      if (useLast) {
        await trigger.focus();
        await page.keyboard.press('ArrowUp');
      } else if (phone) await trigger.tap();
      else await trigger.click();
      const menu = page.getByRole('menu', { name: await trigger.getAttribute('aria-label'), exact: true });
      await menu.waitFor();
      await contained(menu);
      const after = await metrics();
      assert(before.every((value, i) => Math.abs(value - after[i]) <= 1), 'An open ellipsis leaves its row and neighbor in place');
      const item = menu.getByRole('menuitem', { name: useLast ? 'Delete link' : 'View details' });
      assert(await item.evaluate(el => el === document.activeElement));
      if (useLast) {
        await page.keyboard.press('Home');
        assert(await menu.getByRole('menuitem', { name: 'View details' }).evaluate(el => el === document.activeElement));
        await page.keyboard.press('Escape');
        assert(await trigger.evaluate(el => el === document.activeElement));
      } else {
        await shot('row-menu');
        await page.locator('[data-shortlinks="filter"]').click();
      }
      assert(!await menu.isVisible());
      assert.equal(Math.round((await metrics())[0]), Math.round(before[0]));
    }
    await checkMenu(library.locator('[data-shortlinks-link-slug]').first(), false);
    await checkMenu(library.locator('[data-shortlinks-link-slug]').last(), true);
    const search = page.locator('[data-shortlinks="filter"]');
    await search.fill('Control');
    await checkMenu(library.locator('[data-shortlinks-link-slug]').last(), true);
    await search.fill('');
    await row.locator('.shortlinks-library-menu-trigger').click();
    await page.getByRole('menuitem', { name: 'Disable link' }).click();
    const confirm = page.getByRole('dialog', { name: /Disable/ });
    await contained(confirm);
    await confirm.getByRole('button', { name: 'Cancel' }).click();
    await row.getByRole('button', { name: /Show details for/ }).click();
    await page.getByRole('tab', { name: 'Activity', exact: true }).click();
    await page.locator('#shortlinks-detail-content .shortlinks-history details').first().waitFor();
    assert.equal(new URL(page.url()).searchParams.get('section'), 'activity');
    await page.reload();
    await page.locator('#shortlinks-detail-content .shortlinks-history details').first().waitFor();
    await page.evaluate(() => { window.reloadedWorkspace = document.querySelector('[data-shortlinks="workspace"]'); });
    await page.goBack();
    await page.waitForFunction(() => document.querySelector('#shortlinks-detail-tab-overview')?.getAttribute('aria-selected') === 'true');
    await page.waitForFunction(() => !window.SiteNavigation?.isNavigating());
    assert(await page.evaluate(() => window.reloadedWorkspace?.isConnected), 'Back keeps the dashboard mounted after site navigation settles');
    await page.goForward();
    await page.locator('#shortlinks-detail-content .shortlinks-history details').first().waitFor();
    await page.waitForFunction(() => !window.SiteNavigation?.isNavigating());
    assert(await page.evaluate(() => window.reloadedWorkspace?.isConnected), 'Forward keeps the dashboard mounted');
    await page.getByRole('tab', { name: 'All links & QR codes' }).click();
    await historyButton.waitFor();
    assert.equal(await page.locator('[data-shortlinks="workspace-tools"]').count(), 0);
    await page.goto(origin + '/tools/short-links?mode=qr');
    const qrCard = page.locator('.shortlinks-qr-card').filter({ hasText: 'Filing Review' });
    await qrCard.getByRole('button', { name: /Click history for Filing Review/ }).waitFor();
    const tabs = page.getByRole('tablist', { name: 'Workspace sections' });
    assert.deepEqual(await tabs.getByRole('tab').evaluateAll(els => els.map(el => el.tabIndex)), [0, 0]);
    await page.goBack();
    await historyButton.waitFor();
    await page.goForward();
    await qrCard.getByRole('button', { name: /QR code for Filing Review/ }).waitFor();
    if (phone) {
      const account = page.locator('.shortlinks-account-menu');
      await account.locator(':scope > summary').tap();
      await account.locator('[data-shortlinks="access-card"] > summary').tap();
      await account.locator('[data-shortlinks="refresh"]').tap();
    }
    await page.goto(origin + '/tools/short-links?batch=resume-one');
    const batch = page.locator('[data-shortlinks="activity-batch"]');
    await batch.locator('option[value="active-resume"]').waitFor({ state: 'attached' });
    assert.equal(await batch.inputValue(), '');
    assert.equal(await batch.locator('option[value="resume-one"]').count(), 0);
    assert.equal(new URL(page.url()).searchParams.get('batch'), null);
    assert.equal(new URL(page.url()).searchParams.get('mode'), 'templates');
    await batch.selectOption('active-resume');
    resumeTitle = 'Revised tourism resume';
    await page.locator('[data-shortlinks="activity-refresh"]').click();
    await page.waitForFunction(() => document.querySelector('[data-shortlinks="activity-batch"]')?.selectedOptions[0]?.text === 'Revised tourism resume');
    await page.getByRole('tab', { name: 'All links & QR codes' }).click();
    await historyButton.waitFor();
    const selection = page.locator('[data-shortlinks="selection-bar"]');
    const selectedCount = page.locator('[data-shortlinks="selection-count"]');
    const filter = page.locator('[data-shortlinks="filter"]');
    const selectVisible = page.locator('[data-shortlinks="select-visible"]');
    async function clearWithKeyboard(expectedFocus) {
      await selection.getByRole('button', { name: 'Clear', exact: true }).focus();
      await page.keyboard.press('Enter');
      assert(!await selection.isVisible());
      assert(await expectedFocus.evaluate(el => el === document.activeElement), 'Clearing selection returns focus to a persistent control');
    }
    const checkbox = slug => library.locator('[data-shortlinks-link-slug="' + slug + '"] input[type="checkbox"]');
    const editSelection = async type => {
      await selection.getByRole('button', { name: 'Edit selected' }).click();
      const dialog = page.getByRole('dialog', { name: /^Edit \d+ links?$/ });
      await dialog.getByRole('combobox', { name: 'Action', exact: true }).selectOption(type);
      return dialog;
    };
    async function operate(type, verb, slugs, value) {
      for (const slug of slugs) await checkbox(slug).check();
      const dialog = await editSelection(type);
      if (type.endsWith('-tags')) await dialog.getByLabel('Tags (comma-separated)').fill(value);
      if (type === 'set-expiry') await dialog.getByLabel('Expiration (local time)').fill(value);
      await dialog.getByRole('button', { name: verb, exact: true }).click();
      await dialog.getByRole('button', { name: 'Done' }).waitFor();
      const text = await dialog.innerText();
      await dialog.getByRole('button', { name: 'Done' }).focus();
      await page.keyboard.press('Enter');
      const target = await selection.isVisible() ? selection.getByRole('button', { name: 'Edit selected' }) : selectVisible;
      assert(await target.evaluate(el => el === document.activeElement), 'Closing bulk results returns focus to the available selection controls');
      return text;
    }
    const controlBefore = structuredClone(records.get('control-0'));
    assert(!await selection.isVisible());
    await checkbox('r7h5').check();
    await filter.fill('no matching link for this filter');
    assert(await selectVisible.isDisabled());
    await clearWithKeyboard(filter);
    await filter.fill('');
    await checkbox('r7h5').check();
    await filter.fill('Personal home');
    await page.locator('[data-shortlinks="select-visible"]').check();
    assert.equal(await selectedCount.textContent(), '2 selected');
    const downloadSelected = page.waitForEvent('download');
    await selection.getByRole('button', { name: 'Export selected' }).click();
    const csv = fs.readFileSync(await (await downloadSelected).path(), 'utf8');
    assert.match(csv, /r7h5/); assert.match(csv, /personal,/); assert.doesNotMatch(csv, /control-0/);
    await filter.fill('');
    const tagEditor = await editSelection('add-tags');
    await tagEditor.getByLabel('Tags (comma-separated)').fill('reviewed');
    records.set('personal', { ...records.get('personal'), tags: ['existing', 'another edit'], updatedAt: nextLinkTimestamp(records.get('personal')) });
    // A background UI change after review cannot widen the original selection.
    await checkbox('control-0').evaluate(el => { el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true })); });
    await tagEditor.locator('form').evaluate(form => { form.requestSubmit(); form.requestSubmit(); });
    await tagEditor.getByRole('button', { name: 'Review failed links' }).waitFor();
    assert.equal(writes.length, 2, 'Double submission sent one guarded mutation per selected link');
    assert.deepEqual(records.get('r7h5').tags, ['tourism', 'reviewed']);
    assert.match(await tagEditor.innerText(), /Personal home.*Changed since selection/s);
    await tagEditor.getByRole('button', { name: 'Review failed links' }).click();
    await tagEditor.getByText(/another edit/).waitFor();
    assert.equal(writes.length, 2, 'Reviewing did not retry a mutation');
    await tagEditor.getByRole('button', { name: 'Add tags to 1 link', exact: true }).click();
    await tagEditor.getByText('Updated 2 links.', { exact: true }).waitFor();
    await tagEditor.getByRole('button', { name: 'Done' }).click();
    assert.deepEqual(records.get('personal').tags, ['existing', 'another edit', 'reviewed']);
    assert.equal(records.get('r7h5').clicks, 5);
    assert.equal(records.get('r7h5').destination, links[0].destination);
    await clearWithKeyboard(selectVisible);
    await operate('disable', 'Disable 2 links', ['r7h5', 'personal']);
    assert(records.get('r7h5').disabled && records.get('personal').disabled);
    await operate('enable', 'Enable 2 links', ['r7h5', 'personal']);
    assert(!records.get('r7h5').disabled && !records.get('personal').disabled);
    await operate('remove-tags', 'Remove tags from 2 links', ['r7h5', 'personal'], 'reviewed');
    assert.deepEqual(records.get('personal').tags, ['existing', 'another edit']);
    const expiryResult = await operate('set-expiry', 'Set expiration on 2 links', ['r7h5', 'personal'], '2099-03-01T12:00');
    assert.match(expiryResult, /permanent redirect/);
    assert(records.get('r7h5').expiresAt > 0 && !records.get('personal').expiresAt);
    await clearWithKeyboard(selectVisible);
    await operate('clear-expiry', 'Clear expiration on 1 link', ['r7h5']);
    assert.equal(records.get('r7h5').expiresAt, 0);
    for (const slug of ['r7h5', 'personal']) await checkbox(slug).check();
    const cancelDelete = await editSelection('delete');
    await cancelDelete.getByRole('button', { name: 'Cancel' }).click();
    assert(records.has('r7h5') && records.has('personal'));
    lostDelete = true;
    const removal = await editSelection('delete');
    await removal.getByRole('button', { name: 'Delete 2 links', exact: true }).click();
    await removal.getByRole('button', { name: 'Review failed links' }).click();
    await removal.getByText('Removed 1 link. 1 link was already absent.', { exact: true }).waitFor();
    await removal.getByRole('button', { name: 'Done' }).click();
    assert.equal(writes.filter(write => write.method === 'DELETE').length, 2, 'Lost response reconciled against the missing link');
    assert.equal(await checkbox('r7h5').count(), 0);
    assert(!records.has('personal'));
    assert.deepEqual(records.get('control-0'), controlBefore);
    await checkbox('control-1').check();
    const staleDelete = await editSelection('delete');
    records.set('control-1', { ...records.get('control-1'), label: 'Reassigned code', batchId: 'a-different-resume', updatedAt: nextLinkTimestamp(records.get('control-1')) });
    await staleDelete.getByRole('button', { name: 'Delete 1 link', exact: true }).click();
    await staleDelete.getByRole('button', { name: 'Review failed links' }).click();
    await staleDelete.getByText(/This code has been reassigned/).waitFor();
    assert(!await staleDelete.getByRole('button', { name: 'Delete 1 link', exact: true }).count());
    await staleDelete.getByRole('button', { name: 'Done' }).click();
    assert.equal(records.get('control-1').label, 'Reassigned code');
    assert(!await checkbox('control-1').isChecked());
    assert.deepEqual(errors, []);
    assert(cursors.includes('opaque&/+='));
    console.log('All-links panel passed at ' + width + 'px, including fixed row geometry, keyboard menus, guarded bulk actions, reconciliation, QR export, history and navigation.');
  } finally {
    await context.close();
  }
}

(async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'shortlinks-history-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.BROWSER_EXECUTABLE_PATH } : {}) });
    for (const width of [1440, 390]) await run(browser, 'http://127.0.0.1:' + server.address().port, width);
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
