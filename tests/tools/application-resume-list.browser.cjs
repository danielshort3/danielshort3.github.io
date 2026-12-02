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
    await context.route(base + '/api/short-links/_applications', request => {
      const older = '2026-11-16T10:00:00Z';
      const newer = '2026-11-29T10:00:00Z';
      loads++;
      return request.fulfill({ json: { ok: true, applications: [
        { applicationId: jobId, summary: { resumeCount: 1, totalOpens: 2, lastOpenedAt: older } },
        { applicationId: 'empty', summary: { resumeCount: 0 } },
        { applicationId: 'unopened', summary: { resumeCount: 1, sharedOpens: 1, lastActivityAt: tied ? older : newer } }
      ] } });
    });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const response = await page.goto(base + route);
    assert.equal(response.status(), 200);
    const heading = route.endsWith('/resume-suite') ? 'Resume Suite' : 'Job Application Tracker';
    await expect(page.getByRole('heading', { level: 1, name: heading, exact: true })).toBeVisible();
    const list = page.locator('[data-jobtrack="entry-list"]');
    const rows = list.locator('[data-jobtrack-row]');
    const search = page.locator('#jobtrack-entry-search');
    const sort = page.locator('#jobtrack-entry-sort');
    const selection = page.locator('[data-jobtrack="entry-bulk-tools"]');
    const empty = list.locator('[data-jobtrack-row="empty"]');
    const prepare = empty.getByRole('button', { name: 'Prepare resume links' });
    await expect(prepare).toBeVisible();
    await expect(rows).toHaveCount(3);
    await expect(page.getByRole('tab', { name: 'Applications' })).toHaveAttribute('aria-selected', 'true');
    await expect(selection).toBeHidden();
    await page.evaluate(() => document.fonts.ready);
    const first = await rows.first().boundingBox();
    const searchBox = await search.boundingBox();
    assert(first.y >= 0 && first.y + first.height <= height, width + 'px: an entire application fits in the first viewport');
    assert(searchBox.y >= 0 && searchBox.y + searchBox.height < first.y);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    if (process.env.BROWSER_ARTIFACT_DIR) {
      fs.mkdirSync(process.env.BROWSER_ARTIFACT_DIR, { recursive: true });
      await page.screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, 'resume-applications-' + width + '.png'), animations: 'disabled' });
    }

    const order = () => rows.evaluateAll(elements => elements.map(el => el.dataset.jobtrackRow));
    await sort.selectOption('activity-desc');
    await expect.poll(order).toEqual(['unopened', jobId, 'empty']);
    const activityFilter = page.getByLabel('With link activity');
    await activityFilter.check();
    await expect.poll(order).toEqual(['unopened', jobId]);
    await activityFilter.uncheck();
    await search.fill('Operations Analyst');
    await expect.poll(order).toEqual(['empty']);
    await prepare.focus();
    await page.keyboard.press('Enter');
    const record = page.locator('.suite-record');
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

    const disclosure = page.locator('.suite-list-options > summary');
    await disclosure.click();
    tied = true;
    const before = loads;
    await page.getByRole('button', { name: 'Refresh applications' }).click();
    await expect.poll(() => loads).toBeGreaterThan(before);
    await expect.poll(order).toEqual([jobId, 'unopened', 'empty']);
    await disclosure.click();
    await rows.first().getByRole('button', { name: /^View link activity/ }).click();
    await expect(record.locator('[data-suite-tab="clicks"]')).toHaveAttribute('aria-pressed', 'true');
    assert.equal(new URL(page.url()).searchParams.get('job'), jobId);
    await page.reload();
    await expect(record.locator('[data-suite-tab="clicks"]')).toHaveAttribute('aria-pressed', 'true');
    await expect(record.locator('.shortlinks-history-event').first()).toBeVisible();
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
    await exercise(browser, server.base, 390, '/tools/resume-suite', true);
  } finally {
    await browser.close();
    await server.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
