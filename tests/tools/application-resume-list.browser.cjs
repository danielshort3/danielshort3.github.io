'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { expect } = require('@playwright/test');
const { startServer } = require('../status-coverage/static-server.cjs');
const { fixtureAuth } = require('../status-coverage/tools.cjs');
const { setupSuite, jobId } = require('../status-coverage/resume-suite.cjs');

const root = path.resolve(__dirname, '../..');

async function verifyBootstrap(browser, base) {
  const context = await browser.newContext();
  try {
    const page = await context.newPage();
    await context.route(base + '/**', route => {
      if (route.request().resourceType() !== 'document') return route.continue();
      return route.fulfill({ contentType: 'text/html', body: '<!doctype html><script src="/js/common/no-js.js"></script>' });
    });
    for (const [route, reserves] of [
      ['/tools/job-application-tracker', false],
      ['/tools/job-application-tracker.html/', false],
      ['/tools/resume-suite/', false],
      ['/tools/resume-suite.html', false],
      ['/pages/resume-suite.html', false],
      ['/tools/short-links', true],
      ['/portfolio/resume-suite', true]
    ]) {
      await page.goto(base + route);
      assert.equal(await page.locator('html[data-consent-reserve="true"]').count(), Number(reserves), route);
    }
  } finally {
    await context.close();
  }
}

async function exercise(browser, base, width, route, isTouch) {
  const height = width <= 390 ? 844 : 880;
  const context = await browser.newContext({ viewport: { width, height }, hasTouch: isTouch, reducedMotion: 'reduce', serviceWorkers: 'block' });
  try {
    await fixtureAuth(context);
    await setupSuite(context, base).ready;
    let tied = false;
    let loads = 0;
    let emptyLinked = false, pendingSummaries;
    await context.route(base + '/api/short-links/_applications', async request => {
      const older = '2026-11-16T10:00:00Z';
      const newer = '2026-11-29T10:00:00Z';
      loads++;
      if (pendingSummaries) await pendingSummaries;
      return request.fulfill({ json: { ok: true, applications: [
        { applicationId: jobId, summary: { resumeCount: 1, totalOpens: 2, lastOpenedAt: older } },
        { applicationId: 'empty', summary: { resumeCount: emptyLinked ? 1 : 0, totalOpens: 0 } },
        { applicationId: 'unopened', summary: { resumeCount: 1, sharedOpens: 1, lastActivityAt: tied ? older : newer } }
      ] } });
    });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const response = await page.goto(base + route);
    assert.equal(response.status(), 200);
    const heading = route.endsWith('/resume-suite') ? 'Resume Suite' : 'Job Application Tracker';
    const isSuite = heading === 'Resume Suite';
    await expect(page.getByRole('heading', { level: 1, name: heading, exact: true })).toBeVisible();
    const list = page.locator('[data-jobtrack="entry-list"]');
    const rows = list.locator('[data-jobtrack-row]');
    const search = page.locator('#jobtrack-entry-search');
    const sort = page.locator('#jobtrack-entry-sort');
    const filters = page.getByRole('button', { name: 'Filters', exact: true });
    const record = page.locator('.suite-record');
    const selection = page.locator('[data-jobtrack="entry-bulk-tools"]');
    const empty = list.locator('[data-jobtrack-row="empty"]');
    const prepare = empty.getByRole('button', { name: 'Prepare resume links' });
    await expect(prepare).toBeVisible();
    await expect(rows).toHaveCount(3);
    await expect(page.locator('#jobtrack-tab-entries')).toHaveAttribute('aria-selected', 'true');
    await expect(prepare).toHaveText('Prepare links');
    await expect(filters).toHaveAttribute('aria-expanded', 'false');
    await expect(sort).toBeHidden();
    await expect(page.getByRole('link', { name: 'All links & QR codes' })).toHaveAttribute('href', '/tools/short-links?mode=links');
    await expect(selection).toBeHidden();
    await page.evaluate(() => document.fonts.ready);
    const first = await rows.first().boundingBox();
    const searchBox = await search.boundingBox();
    const filtersBox = await filters.boundingBox();
    assert(first.y >= 0 && first.y + first.height <= height, width + 'px: an entire application fits in the first viewport');
    assert(searchBox.y >= 0 && searchBox.y + searchBox.height < first.y);
    assert(filtersBox.height <= searchBox.height + 2, 'Filters stays on one line beside search');
    if (isSuite && width <= 390) assert(first.y < 360, width + 'px: the application list starts close to the search tools');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    const original = list.locator('[data-jobtrack-row="' + jobId + '"]');
    await expect(original.locator('.suite-row-job strong')).toHaveText('Reporting Analyst');
    await expect(original.locator('.suite-row-job span')).toHaveText('Mesa Research');
    await expect(original.locator('.suite-row-links')).toHaveText('2 visits');
    const preview = page.getByRole('complementary', { name: 'Selected application' });
    if (isSuite && width >= 1024) {
      await original.focus();
      await page.keyboard.press('Enter');
      await expect(preview).toContainText('Mesa Research');
      await expect(preview).toBeFocused();
      await expect(original).toHaveAttribute('data-preview-selected', '');
      assert.equal(new URL(page.url()).searchParams.has('job'), false);
      await page.keyboard.press('Escape');
      await expect(original).toBeFocused();
      await expect(preview).toBeHidden();
      await original.locator('.suite-row-job').click();
      await search.fill('Pinyon');
      await expect(rows).toHaveCount(1);
      await expect(preview).toBeHidden();
      await page.getByRole('button', { name: 'Add application' }).click();
      await page.getByRole('tab', { name: 'Applications' }).click();
      await expect(search).toHaveValue('Pinyon');
      await expect(preview).toBeHidden();
      await search.fill('');
      await expect(preview).toContainText('Mesa Research');
      await empty.locator('.suite-row-job').click();
      await expect(preview).toContainText('Pinyon Research');
      await expect(original).not.toHaveAttribute('data-preview-selected', '');
      await expect(preview).toContainText('No links prepared');
      await filters.click();
      let finishSummaries;
      pendingSummaries = new Promise(resolve => { finishSummaries = resolve; });
      emptyLinked = true;
      const initialLoads = loads;
      await page.getByRole('button', { name: 'Refresh applications' }).click();
      await expect.poll(() => loads).toBeGreaterThan(initialLoads);
      finishSummaries();
      pendingSummaries = null;
      await expect(preview.getByRole('button', { name: 'Resume & links' })).toBeVisible();
      await expect(empty.locator('.suite-row-links')).toHaveText('0 visits');
      emptyLinked = false;
      await page.getByRole('button', { name: 'Refresh applications' }).click();
      await expect(preview).toContainText('No links prepared');
      await filters.click();
      await preview.getByRole('button', { name: 'Application details' }).click();
      await expect(record).toBeVisible();
      await expect(record.locator('[data-jobtrack="detail-modal-title"]')).toBeFocused();
      assert.equal(new URL(page.url()).searchParams.get('job'), 'empty');
      await record.getByRole('button', { name: 'Back to applications' }).click();
      await expect(preview).toContainText('Pinyon Research');
      await original.locator('.suite-row-job').click();
      await expect(preview).toContainText('Mesa Research');
      await expect(preview.locator('.suite-preview-visits li').first()).toBeVisible();
      await page.setViewportSize({ width: 768, height });
      await expect(preview).toBeHidden();
      await page.setViewportSize({ width, height });
      await expect(preview.locator('.suite-preview-visits li').first()).toBeVisible();
    } else {
      const job = original.locator('.suite-row-job');
      if (isTouch) await job.tap();
      else await job.click();
      await expect(record).toBeVisible();
      await expect(preview).toBeHidden();
      await record.getByRole('button', { name: 'Back to applications' }).click();
    }
    if (process.env.BROWSER_ARTIFACT_DIR) {
      fs.mkdirSync(process.env.BROWSER_ARTIFACT_DIR, { recursive: true });
      await page.screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, (isSuite ? 'resume' : 'tracker') + '-applications-' + width + '.png'), animations: 'disabled' });
    }

    if (isSuite && width >= 1024) {
      await preview.getByRole('button', { name: 'Application details' }).click();
      await record.getByRole('button', { name: 'Edit entry' }).click();
      const title = page.locator('#jobtrack-title');
      await title.fill('Unsaved role');
      await page.getByRole('tab', { name: 'Applications' }).click();
      const add = page.getByRole('button', { name: 'Add application' });
      page.once('dialog', dialog => dialog.dismiss());
      await add.click();
      await expect(title).toHaveValue('Unsaved role');
      page.once('dialog', dialog => dialog.accept());
      await add.click();
      await expect(title).toBeEmpty();
      const save = page.getByRole('button', { name: 'Save application' });
      await save.click();
      await expect(page.locator('[data-jobtrack="entry-form-status"]')).toHaveText('Company and role title are required.');
      await page.getByRole('tab', { name: 'Applications' }).click();
      await expect(original.locator('strong')).toHaveText('Reporting Analyst');
    }

    const order = () => rows.evaluateAll(elements => elements.map(el => el.dataset.jobtrackRow));
    await search.fill('No matching position');
    await expect(rows).toHaveCount(0);
    await expect(preview).toBeHidden();
    await expect(list).toContainText('No entries match');
    await search.fill('');
    await filters.click();
    await expect(filters).toHaveAttribute('aria-expanded', 'true');
    await page.locator('label:has(> #jobtrack-entry-view-table)').click();
    await expect(original.locator('[data-label="Applied date"]')).toBeVisible();
    await page.locator('label:has(> #jobtrack-entry-view-compact)').click();
    await expect(original.locator('.suite-row-job')).toBeVisible();
    await sort.selectOption('activity-desc');
    await expect.poll(order).toEqual(['unopened', jobId, 'empty']);
    const activityFilter = page.getByLabel('With link activity');
    await activityFilter.check();
    await expect.poll(order).toEqual(['unopened', jobId]);
    await expect(page.getByRole('button', { name: 'Filters, 1 active' })).toBeVisible();
    await page.getByRole('button', { name: 'Reset filters' }).click();
    await expect(activityFilter).not.toBeChecked();
    await filters.click();
    await search.fill('Operations Analyst');
    await expect.poll(order).toEqual(['empty']);
    await prepare.focus();
    await page.keyboard.press('Enter');
    await expect(record).toBeVisible();
    await expect(record.locator('[data-suite-tab="resumes"]')).toHaveAttribute('aria-pressed', 'true');
    assert.equal(new URL(page.url()).searchParams.get('job'), 'empty');
    assert.equal(new URL(page.url()).searchParams.get('resume'), 'new');
    await record.getByRole('button', { name: /Back to applications/ }).click();
    await expect(prepare).toBeFocused();
    await search.fill('');
    await expect(rows).toHaveCount(3);
    const check = rows.first().getByRole('checkbox');
    await check.focus();
    await page.keyboard.press('Space');
    await expect(check).toBeChecked();
    await expect(selection).toBeVisible();
    await expect(selection.getByRole('button', { name: 'Apply status' })).toBeVisible();
    await rows.nth(1).getByRole('checkbox').check();
    await expect(selection.locator('[data-jobtrack="entry-selected-count"]')).toHaveText('2 selected');
    await expect(record).toBeHidden();
    await selection.getByRole('button', { name: 'Clear selection' }).click();
    await expect(selection).toBeHidden();
    await expect(check).toBeFocused();
    await expect(list.locator('input:checked')).toHaveCount(0);

    await filters.click();
    tied = true;
    const before = loads;
    await page.getByRole('button', { name: 'Refresh applications' }).click();
    await expect.poll(() => loads).toBeGreaterThan(before);
    await expect.poll(order).toEqual([jobId, 'unopened', 'empty']);
    await filters.click();
    await rows.first().getByRole('button', { name: /^View link activity/ }).click();
    await expect(record.locator('[data-suite-tab="clicks"]')).toHaveAttribute('aria-pressed', 'true');
    assert.equal(new URL(page.url()).searchParams.get('job'), jobId);
    await page.reload();
    await expect(record.locator('[data-suite-tab="clicks"]')).toHaveAttribute('aria-pressed', 'true');
    await expect(record.locator('.shortlinks-history-event').first()).toBeVisible();
    assert(await page.evaluate(() => document.activeElement === document.body || document.activeElement === document.documentElement),
      'a direct record load leaves initial document focus in place');
    assert.deepEqual(errors, []);
    console.log(route + ' at ' + width + 'px: search and first record visible, contextual actions, history, sort, selection and refresh passed.');
  } finally {
    await context.close();
  }
}

(async () => {
  const server = await startServer(root);
  const browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.BROWSER_EXECUTABLE_PATH } : {}) });
  try {
    await verifyBootstrap(browser, server.base);
    await exercise(browser, server.base, 1370, '/tools/job-application-tracker', false);
    await exercise(browser, server.base, 1370, '/tools/resume-suite', false);
    await exercise(browser, server.base, 390, '/tools/resume-suite', true);
  } finally {
    await browser.close();
    await server.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
