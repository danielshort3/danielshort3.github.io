'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const { expect } = require('@playwright/test');
const { fixtureAuth } = require('../status-coverage/tools.cjs');
const { setupSuite } = require('../status-coverage/resume-suite.cjs');

async function checkFirstApplication(browser, base, width, { route = '/tools/resume-suite', screenshots } = {}) {
  const phone = width < 600;
  const context = await browser.newContext({
    viewport: { width, height: phone ? 844 : 900 }, hasTouch: phone, reducedMotion: 'reduce', serviceWorkers: 'block'
  });
  try {
    await fixtureAuth(context);
    await context.addInitScript(() => {
      Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
        writeText: async value => { window.fixtureCopiedUrl = value; }
      } });
    });
    await context.route(base + '/api/tools/**', route => route.fulfill({ json: { ok: true, sessions: [] } }));
    const model = setupSuite(context, base, { empty: true });
    await model.ready;
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const finishAccountBootstrap = () => page.evaluate(async () => {
      document.dispatchEvent(new CustomEvent('tools:auth-changed', {detail:{source:'tools-account-bootstrap'}}));
      await new Promise(resolve => requestAnimationFrame(resolve));
    });
    const capture = name => screenshots && page.screenshot({ path: path.join(screenshots, name + '-' + width + '.png'), animations: 'disabled' });
    const first = page.getByRole('button', { name: 'Add your first application', exact: true });
    const filters = page.getByRole('button', { name: 'Filters', exact: true });
    const columns = page.getByRole('button', { name: /^Columns\b/ });
    const search = page.getByRole('searchbox', { name: /search applications/i });
    const form = page.locator('[data-jobtrack="entry-form"]');
    const save = form.getByRole('button', { name: 'Save application', exact: true });
    const notice = page.locator('[data-jobtrack="saved-application"]');
    const prepare = notice.getByRole('button', { name: 'Prepare resume links for this application' });
    const record = page.locator('.suite-record');
    const role = form.locator('[name="title"]');
    const fill = async title => {
      await form.locator('[name="company"]').fill('Pinyon Research');
      await role.fill(title);
    };
    let releaseRead;
    const pendingRead = new Promise(resolve => { releaseRead = resolve; });
    let listReady = false, rejectSave = false, holdSave = null, holdRefresh = null;
    let delayedReads = 0;
    let initialRead = phone ? 'complete' : 'failed';
    await page.route(/\/api\/(?:applications|prospects)(?:\?|$)/, async intercepted => {
      const request = intercepted.request();
      if (request.method() === 'GET') {
        if (!listReady) await pendingRead;
        if (holdRefresh) {
          delayedReads++;
          await holdRefresh;
          return intercepted.fulfill({json:{items:[], nextCursor:''}});
        }
        if (new URL(request.url()).pathname.endsWith('/api/applications')) {
          if (initialRead === 'failed') return intercepted.fulfill({status:503, json:{error:'Temporary tracker failure'}});
          if (initialRead === 'stalled') return intercepted.fulfill({json:{items:[], nextCursor:'repeated-cursor'}});
        }
      } else if (request.method() === 'POST') {
        if (rejectSave) return intercepted.fulfill({status:409, json:{error:'Please retry this application.'}});
        if (holdSave) await holdSave;
      }
      return intercepted.fallback();
    });
    await page.goto(base + route);
    await expect(page).toHaveTitle(route.endsWith('resume-suite') ? /Resume Suite/ : /Job Application Tracker/);
    await expect(page.locator('#jobtrack-tab-entries')).toHaveAttribute('aria-selected', 'true');
    await expect(first).toBeHidden();
    listReady = true; releaseRead();
    const consent = page.locator('#pcz-reject');
    if (await consent.isVisible()) await consent.click();
    if (!phone) {
      const status = page.locator('[data-jobtrack="entry-list-status"]');
      await expect(status).toContainText('Temporary tracker failure');
      await finishAccountBootstrap();
      await expect(status).toContainText('Temporary tracker failure');
      await expect(first).toBeHidden();
      initialRead = 'stalled';
      await page.reload();
      await expect(status).toContainText('repeated page');
      await expect(first).toBeHidden();
      initialRead = 'complete';
      await page.reload();
    }
    await expect(first).toBeVisible();
    await finishAccountBootstrap();
    await expect(page.locator('[data-jobtrack="entry-list-status"]')).toBeHidden();
    await expect(page.getByRole('button', { name: 'Add application', exact: true })).toBeHidden();
    await expect(filters).toBeHidden();
    await expect(columns).toBeHidden();
    await expect(search).toBeHidden();
    await expect(page.locator('[data-jobtrack="entry-range"]')).toBeHidden();
    await expect(page.getByRole('link', {name:'All links & QR codes'})).toBeVisible();
    await capture('empty');
    await first.click();
    await fill('Research Analyst');
    rejectSave = true;
    await save.click();
    await expect(page.locator('[data-jobtrack="entry-form-status"]')).toContainText('Please retry');
    await expect(prepare).toBeHidden();
    await expect(role).toHaveValue('Research Analyst');
    rejectSave = false;
    let releaseRefresh;
    holdRefresh = new Promise(resolve => { releaseRefresh = resolve; });
    try {
      await save.dblclick();
      await expect(notice).toContainText('Research Analyst');
      await expect(notice).toContainText('Pinyon Research');
      assert.equal(model.entries.size, 1);
      await capture('saved');
      await prepare.click();
      await expect(record).toContainText('Research Analyst');
      await expect(record.getByRole('heading', {name:'Choose pages'})).toBeVisible();
      assert.equal(new URL(page.url()).searchParams.get('job'), model.entries.keys().next().value);
      await expect.poll(() => delayedReads).toBeGreaterThan(0);
    } finally {
      holdRefresh = null;
      releaseRefresh();
    }
    await record.getByRole('combobox', {name:'Website', exact:true}).selectOption('analytics');
    await record.getByRole('checkbox', {name:/Analytics home/}).check();
    await record.getByRole('button', {name:'Prepare 1 link', exact:true}).click();
    const copy = record.getByRole('button', {name:'Copy URL for Analytics home'});
    const qr = record.getByRole('button', {name:'QR code for Analytics home'});
    const manage = record.locator('summary').filter({hasText:'Manage resume'});
    await expect(copy).toBeVisible();
    await expect(qr).toBeVisible();
    await expect(manage).toBeVisible();
    await expect(record.getByRole('button', {name:'Edit resume details'})).toBeHidden();
    await expect(record.getByRole('button', {name:'Attach links already sent'})).toBeHidden();
    const [copyBox, qrBox, manageBox] = await Promise.all([copy.boundingBox(), qr.boundingBox(), manage.boundingBox()]);
    assert(copyBox.y + copyBox.height <= manageBox.y && qrBox.y + qrBox.height <= manageBox.y, 'Copy and QR precede resume management');
    assert(qrBox.y >= 0 && qrBox.y + qrBox.height <= page.viewportSize().height, 'QR fits in the first viewport after issuance');
    await capture('issued');
    await copy.click();
    await expect.poll(() => page.evaluate(() => window.fixtureCopiedUrl)).toBe('https://dshort.me/Z2fxy0');
    await qr.click();
    await expect(record.getByRole('link', {name:'Customize QR'})).toBeVisible();
    await record.getByRole('button', {name:'Click history', exact:true}).click();
    await expect(record.getByRole('heading', {name:'0 visits on this application’s links'})).toBeVisible();
    await record.getByRole('button', {name:'Back to applications'}).click();
    await expect(page.locator('[data-jobtrack-row]').filter({hasText:'Research Analyst'})).toBeVisible();
    await expect(search).toBeVisible();
    await search.fill('A role that does not match');
    await expect(page.locator('[data-jobtrack="entry-list"]')).toContainText('No entries match');
    await expect(first).toBeHidden();
    await expect(filters).toBeVisible();
    await expect(columns).toBeVisible();
    const add = page.getByRole('button', {name:'Add application', exact:true});
    await add.click();
    await fill('Reporting Analyst');
    await save.click();
    await expect(notice).toContainText('Reporting Analyst');
    await prepare.click();
    await expect(record).toContainText('Reporting Analyst');
    assert.equal(new URL(page.url()).searchParams.get('job'), [...model.entries.keys()][1]);
    await expect(record.getByRole('heading', {name:'Choose pages'})).toBeVisible();
    await record.getByRole('button', {name:'Back to applications'}).click();
    await search.fill('');
    await add.click();
    await fill('Tourism Analyst');
    await save.click();
    await notice.getByRole('button', {name:'Add another application'}).click();
    await expect(role).toHaveValue('');
    await fill('Revenue Analyst');
    await save.click();
    await notice.getByRole('button', {name:'Back to applications'}).click();
    await expect(page.locator('[data-jobtrack-row]')).toHaveCount(4);
    if (!phone) {
      async function beginDelayedSave(title) {
        await fill(title);
        let release;
        holdSave = new Promise(resolve => { release = resolve; });
        const isSave = req => req.method() === 'POST' && new URL(req.url()).pathname.endsWith('/api/applications');
        const started = page.waitForRequest(isSave);
        const finished = page.waitForResponse(res => isSave(res.request()));
        await save.click();
        await started;
        return async () => { holdSave = null; release(); await finished; };
      }
      await add.click();
      const finishOld = await beginDelayedSave('Earlier submission');
      await role.fill('My next role');
      await finishOld();
      await expect(save).toBeEnabled();
      await expect(role).toHaveValue('My next role');
      await expect(prepare).toBeHidden();
      await page.getByRole('tab', {name:'Applications', exact:true}).click();
      await add.click();
      const finishGuest = await beginDelayedSave('Delayed save');
      await page.evaluate(() => { window.fixtureRole = 'guest'; document.dispatchEvent(new CustomEvent('tools:auth-changed')); });
      await finishGuest();
      await expect(prepare).toBeHidden();
      await expect(first).toBeHidden();
    }
    assert.deepEqual(errors, []);
    console.log(width + 'px ' + route + ': first application, save recovery, repeat entry, exact-job handoff, issued Copy URL and QR, management and click history passed.');
  } finally {
    await context.close();
  }
}

module.exports = { checkFirstApplication };
