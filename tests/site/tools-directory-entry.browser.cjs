'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const { expect } = require('@playwright/test');

module.exports = async function checkToolsDirectoryEntry({ browser, base, artifactDir }) {
  for (const width of [1440, 390]) {
    for (const role of ['admin', 'member', 'guest']) {
      const context = await browser.newContext({
        viewport: { width, height: width === 390 ? 844 : 900 },
        serviceWorkers: 'block',
        reducedMotion: 'reduce'
      });
      const page = await context.newPage();
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      let releaseSession;
      const sessionReady = new Promise(resolve => { releaseSession = resolve; });
      await context.route('**/api/tools/**', async route => {
        if (new URL(route.request().url()).pathname !== '/api/tools/auth/session') return route.fulfill({ json: {} });
        await sessionReady;
        const user = { sub: 'directory-fixture', groups: role === 'admin' ? ['admin'] : [] };
        return route.fulfill({ json: role === 'guest' ? { authenticated: false } :
          { user, expiresAt: Math.floor(Date.now() / 1000) + 3600 } });
      });
      try {
        await page.goto(base + '/');
        const reject = page.locator('#pcz-reject');
        if (await reject.isVisible()) await reject.click();
        const documentStart = await page.evaluate(() => performance.timeOrigin);
        const toolsTab = page.locator('[data-site-tab="tools"]');
        if (await toolsTab.isVisible()) {
          await toolsTab.click();
        } else {
          await page.locator('[data-mobile-explore] > button').click();
          await page.locator('[data-mobile-explore-category="tools"]').click();
        }
        await page.getByRole('link', { name: 'Browse all tools' }).click();
        await page.waitForURL(url => url.pathname === '/tools');
        const restricted = page.locator('[data-tools-visibility]:visible');
        const account = page.locator('[data-tools-visibility="authed"]:visible');
        const admin = page.locator('[data-tools-visibility="admin"]:visible');
        const publicTool = page.locator('a[data-content-id="text-compare"]').first();
        await expect(publicTool).toBeVisible();
        await expect(restricted).toHaveCount(0);
        releaseSession();
        const accountAction = role === 'guest' ? 'sign-in' : 'open-account';
        await expect(page.locator('[data-tools-action="' + accountAction + '"]').first()).toBeVisible();
        await expect(page.locator('[data-tools-visibility] [data-content-id="job-application-tracker"]'))
          .toBeVisible({ visible: role !== 'guest' });
        await expect(page.locator('[data-tools-visibility] [data-content-id="conversation-archive"]'))
          .toBeVisible({ visible: role === 'admin' });
        if (role !== 'admin') await expect(admin).toHaveCount(0);
        if (role === 'guest') await expect(account).toHaveCount(0);
        const jumps = page.locator('[data-home-library-jump]:visible');
        const expectedJumps = ['Text', 'Images & video', 'Links'];
        if (role !== 'guest') expectedJumps.push('Account tools');
        if (role === 'admin') expectedJumps.push('Admin tools');
        await expect(jumps).toHaveText(expectedJumps);
        if (width === 390) {
          const card = page.locator('.home-library__list a[data-content-id="text-compare"]');
          const { height } = await card.boundingBox();
          assert(height >= 112 && height <= 128, 'Short mobile tool cards stay compact.');
        }
        await jumps.last().click();
        await expect(page.getByRole('heading', { name: expectedJumps.at(-1), exact: true })).toBeFocused();
        const visibleIds = () => page.locator('.home-library__list a[data-content-id]:visible')
          .evaluateAll(links => links.map(link => link.dataset.contentId));
        const initial = await visibleIds();
        assert.equal(await page.evaluate(() => performance.timeOrigin), documentStart, 'Tools opens in the same document');
        if (artifactDir && role === 'admin') {
          await page.getByRole('heading', { name: 'Admin tools' }).scrollIntoViewIfNeeded();
          await page.screenshot({ path: path.join(artifactDir, 'admin-first-visit-' + width + '.png') });
        }
        await page.goBack();
        await expect(page.getByRole('link', { name: 'Browse all tools' })).toBeVisible();
        await page.goForward();
        await expect(page.locator('[data-tools-action="' + accountAction + '"]').first()).toBeVisible();
        assert.deepEqual(await visibleIds(), initial, 'Forward restores the same visible tools');
        await expect(jumps).toHaveText(expectedJumps);
        await page.reload();
        await expect(page.locator('[data-tools-action="' + accountAction + '"]').first()).toBeVisible();
        assert.deepEqual(await visibleIds(), initial, 'The first visit and refresh expose identical tools');
        if (role === 'admin' && width === 1440) {
          await page.goto(base + '/?view=library#tools');
          await page.waitForURL(url => url.pathname === '/tools');
          await expect(page.locator('[data-tools-visibility="admin"]:visible').first()).toBeVisible();
          assert.deepEqual(await visibleIds(), initial, 'The old library URL opens the account-aware directory');
        }
        assert.deepEqual(errors, []);
        console.log('Tools directory first visit, history and refresh passed: ' + role + ', ' + width + 'px');
      } finally {
        releaseSession();
        await context.close();
      }
    }
  }
};
