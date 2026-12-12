'use strict';
const AxeBuilder = require('@axe-core/playwright').default;
const { test, expect, ready, settle, compare, mockAccount } = require('./fixtures.cjs');
const runContactRecoveryChecks = require('../site/contact-recovery.browser.cjs');
async function audit(page, testInfo, name) {
  const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']).analyze();
  await testInfo.attach(`axe-${name}`, { body: JSON.stringify(results, null, 2), contentType: 'application/json' });
  expect(results.violations, `${name}: ${results.violations.map((v) => v.id + ': ' + v.nodes.map((node) => node.target.join(' ')).join(', ')).join('\n')}`).toEqual([]);
}
async function reflow(page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(1);
}
for (const width of [1440, 320]) {
  test(`homepage panels and libraries: WCAG A/AA and ${width}px reflow`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 900 });
    await ready(page, '/#closed');
    await audit(page, info, 'closed-home');
    for (const category of ['about', 'projects', 'tools', 'games', 'contact']) {
      const rail = page.locator(`[data-site-tab="${category}"]`);
      if (await rail.isVisible()) await rail.click();
      else await page.locator(`[data-mobile-section="${category}"]`).click();
      await settle(page);
      await reflow(page);
      await audit(page, info, category);
    }
    for (const route of ['/portfolio', '/tools', '/games']) {
      await ready(page, route);
      await reflow(page);
      await audit(page, info, route.slice(1));
    }
  });
}
test('project, result, expanded search and dialogs: accessibility and keyboard focus', async ({ page }, info) => {
  await ready(page, '/portfolio/website');
  await audit(page, info, 'project');
  const question = page.locator('.project-question-link');
  await question.focus();
  await page.keyboard.press('Enter');
  const dialog = page.getByRole('dialog', { name: 'Send a Message' });
  await expect(dialog).toBeVisible();
  await page.locator('#contact-form [type="submit"]').click();
  await expect(page.locator('#contact-name')).toBeFocused();
  await page.locator('#contact-modal .modal-close').focus();
  await page.keyboard.press('Shift+Tab');
  await expect(page.locator('#contact-form [type="submit"]')).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.locator('#contact-modal .modal-close')).toBeFocused();
  await audit(page, info, 'contact-validation');
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(question).toBeFocused();
  await ready(page, '/tools/text-compare');
  await compare(page);
  await audit(page, info, 'tool-result');
  const search = page.locator('.nav-search-button:visible');
  await search.focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('#nav-search-q')).toBeFocused();
  await audit(page, info, 'expanded-search');
  await page.locator('#nav-search-q').fill('digit');
  await page.locator('#nav-search-q').press('Enter');
  await expect(page.locator('#search-results a').first()).toBeVisible();
  await audit(page, info, 'search-results');
});
test('account dialog: WCAG A/AA and keyboard focus restoration', async ({ page }, info) => {
  await ready(page, '/tools/text-compare');
  await mockAccount(page);
  await audit(page, info, 'account');
  await page.keyboard.press('Escape');
  await expect(page.locator('[data-tools-action="open-account"]')).toBeFocused();
});
test('keyboard targets, forced colors, enlarged text and reduced motion', async ({ page, browserName }, info) => {
  await ready(page, '/#closed');
  const first = page.locator('[data-site-tab="about"]');
  await page.keyboard.press('Tab');
  await first.focus();
  await page.keyboard.press('Enter');
  await settle(page);
  await expect(first).toHaveAttribute('aria-expanded', 'true');
  const moving = await page.evaluate(() => document.getAnimations().filter((animation) => {
    const timing = animation.effect?.getComputedTiming();
    return animation.playState === 'running' && timing?.iterations !== Infinity && timing?.endTime > 1;
  }).length);
  expect(moving, 'Reduced motion must settle the actual interface, not only the media preference').toBe(0);
  const outline = await first.evaluate((node) => { const style = getComputedStyle(node); return { width: parseFloat(style.outlineWidth), style: style.outlineStyle }; });
  expect(outline.width).toBeGreaterThanOrEqual(2);
  expect(outline.style).not.toBe('none');
  await page.keyboard.press('Enter');
  await settle(page);
  await expect(first).toHaveAttribute('aria-expanded', 'false');
  expect(await page.evaluate(() => matchMedia('(prefers-reduced-motion: reduce)').matches)).toBe(true);
  if (browserName !== 'webkit') {
    await page.emulateMedia({ forcedColors: 'active' });
    await first.focus();
    await expect(first).toBeVisible();
    await audit(page, info, 'forced-colors');
  }
  await page.setViewportSize({ width: 320, height: 900 });
  await ready(page, '/tools/text-compare');
  await page.evaluate(() => { document.documentElement.style.fontSize = '200%'; });
  await reflow(page);
  await expect(page.locator('#textcompare-original')).toBeVisible();
  // A 320 CSS-pixel viewport models 400% zoom from a 1280px-wide desktop.
  await audit(page, info, 'enlarged-text');
});
test('contact request and response-body recovery across modal lifecycles', async ({ browser, baseURL }, info) => {
  await runContactRecoveryChecks({ browser, base: baseURL, artifactDir: info.outputPath('contact-recovery') });
});

test('analytics withdrawal reaches active and restored tabs without a reload', async ({ context, page }) => {
  await context.route('https://www.googletagmanager.com/gtm.js**', route => route.fulfill({
    contentType: 'application/javascript', body: '/* no external transport */'
  }));
  await page.goto('/privacy?analytics_debug=1');
  await page.locator('#pcz-accept').click();
  const peer = await context.newPage();
  await peer.goto('/contact?analytics_debug=1');
  const mode = () => peer.evaluate(() => window.dataLayer.filter(item => item[0] === 'consent').at(-1)[2].analytics_storage);
  await expect.poll(mode).toBe('granted');
  expect(await peer.evaluate(() => window.trackProjectView('website'))).toBe(true);
  await peer.locator('#privacy-settings-link-footer').click();
  const analytics = '#pcz-modal .pref-toggle[data-pref="analytics"]';
  await expect(peer.locator(analytics)).toHaveAttribute('aria-pressed', 'true');
  await page.bringToFront();
  await page.locator('#privacy-settings-link-footer').click();
  await page.locator(analytics).click();
  await page.locator('#pcz-save').click();
  await expect(page.locator('#privacy-preferences-form button[data-pref="analytics"]')).toHaveAttribute('aria-pressed', 'false');
  await peer.bringToFront();
  await expect.poll(mode).toBe('denied');
  await expect(peer.locator(analytics)).toHaveAttribute('aria-pressed', 'false');
  await expect(peer.locator('link[id^="pcz-analytics-"]')).toHaveCount(0);
  expect(await peer.evaluate(() => window.trackProjectView('website'))).toBe(false);
  expect(await peer.evaluate(() => sessionStorage.getItem('ds_analytics_project_views_v1'))).toBeNull();

  // Simulate a suspended document missing the storage event. No data may
  // leave the queue gate in the interval before the persisted pageshow.
  await peer.evaluate(() => {
    window.consentAPI.set({ analytics: true });
    localStorage.removeItem('pcz_consent_v1');
  });
  expect(await peer.evaluate(() => window.sendWebVital({ name: 'LCP', value: 1234, rating: 'good' }))).toBe(false);
  await peer.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })));
  await expect.poll(mode).toBe('denied');
});

for (const failure of ['SecurityError', 'QuotaExceededError']) {
  test(`consent remains dismissible and private on ${failure}`, async ({ page }, info) => {
    await page.setViewportSize({ width: 320, height: 568 });
    await page.addInitScript(reason => {
      if (reason === 'SecurityError') {
        Object.defineProperty(window, 'localStorage', { get() { throw new DOMException('Denied', reason); } });
      } else {
        const write = Storage.prototype.setItem;
        Storage.prototype.setItem = function (key, value) {
          if (this === window.localStorage) throw new DOMException('Full', reason);
          return write.call(this, key, value);
        };
      }
    }, failure);
    await page.goto('/contact?analytics_debug=1');
    await page.locator('#pcz-reject').click();
    await expect(page.locator('#pcz-banner')).toHaveCount(0);
    const notice = page.locator('#pcz-storage-notice');
    await expect(notice.getByRole('status')).toContainText('Optional services are off');
    await reflow(page);
    await page.screenshot({ path: info.outputPath('storage-notice.png') });
    await notice.getByRole('button').click();
    await page.locator('#privacy-settings-link-footer').click();
    await page.locator('.pref-toggle[data-pref="analytics"]').click();
    await page.locator('#pcz-save').click();
    await expect(page.locator('#pcz-modal')).toHaveCount(0);
    await expect(notice).toBeVisible();
    expect(await page.evaluate(() => window.consentAPI.get().analytics)).toBe(false);
    await expect(page.locator('#gtm-src, link[id^="pcz-analytics-"]')).toHaveCount(0);
    await notice.getByRole('button').click();
    await page.locator('#contact-name').fill('Local fixture');
    await page.goto('/privacy');
    await page.locator('#pcz-reject').click();
    await notice.getByRole('button').click();
    const inlineAnalytics = page.locator('#privacy-preferences-form button[data-pref="analytics"]');
    await inlineAnalytics.click();
    await expect(inlineAnalytics).toHaveAttribute('aria-pressed', 'true');
    await page.locator('#save-privacy-preferences').click();
    await expect(inlineAnalytics).toHaveAttribute('aria-pressed', 'false');
    await expect(page.locator('#privacy-preferences-status')).toContainText('could not be saved');
  });
}
