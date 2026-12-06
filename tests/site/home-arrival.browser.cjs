'use strict';

const assert = require('node:assert/strict');
const os = require('node:os');
const { chromium, expect } = require('@playwright/test');
const { createLocalServer } = require('../../build/dev');

async function settled(page) {
  await page.waitForFunction(() => window.SiteFrame?.root() && !window.SiteNavigation?.isNavigating() &&
    !SiteFrame.root().matches('.site-frame--held,.site-frame--moving'));
}

async function delayHome(page) {
  const gate = Promise.withResolvers();
  await page.route(/\/dist\/site-home\.[a-f0-9]+\.js/, async route => {
    if (route.request().resourceType() === 'script') await gate.promise;
    await route.continue().catch(() => {});
  });
  return gate.resolve;
}

async function enterHome(page) {
  await page.locator('header a[href="/"]:visible').first().click();
  await page.waitForFunction(() => SiteFrame.homeState() && SiteNavigation.isNavigating() &&
    document.querySelector('script[data-site-route-owned-script="home"]'));
}

async function pageFor(browser, origin, route, reducedMotion) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion, serviceWorkers: 'block' });
  await page.route('**/*', request => new URL(request.request().url()).origin === origin ? request.continue() : request.abort());
  await page.goto(origin + route);
  await page.locator('#pcz-reject').click();
  await settled(page);
  return page;
}

async function selectWhileOpening(browser, origin, key, reducedMotion) {
  const page = await pageFor(browser, origin, '/portfolio/babynames', reducedMotion);
  const release = await delayHome(page);
  try {
    await enterHome(page);
    const tab = page.locator('a[data-site-tab="projects"]');
    await expect(tab).toBeVisible();
    await tab.focus();
    await page.keyboard.down(key);
    await page.keyboard.down(key);
    release();
    await page.keyboard.up(key);
    await expect(page).toHaveURL(origin + '/#projects');
    await settled(page);
    await expect(tab).toHaveAttribute('aria-expanded', 'true');
    await expect(tab).toBeFocused();
    await page.keyboard.press('ArrowRight');
    await expect(page.locator('a[data-site-tab="tools"]')).toBeFocused();
    await page.goBack();
    await settled(page);
    await expect(page).toHaveURL(origin + '/');
    await page.goForward();
    await expect(page).toHaveURL(origin + '/#projects');
    await settled(page);
    await expect(tab).toHaveAttribute('aria-expanded', 'true');
  } finally { release(); await page.close(); }
}

async function backDuringMount(browser, origin) {
  const page = await pageFor(browser, origin, '/tools/text-compare', 'no-preference');
  let release = () => {};
  try {
    await page.evaluate(() => SiteNavigation.navigate('/contact'));
    await settled(page);
    release = await delayHome(page);
    await enterHome(page);
    await page.goBack();
    release();
    await expect(page).toHaveURL(origin + '/tools/text-compare');
    await settled(page);
    await page.goForward();
    await expect(page).toHaveURL(origin + '/contact');
    await settled(page);
    assert.equal(await page.evaluate(() => document.body.dataset.page), 'contact');
  } finally { release(); await page.close(); }
}

(async () => {
  const app = createLocalServer({ envDir: os.tmpdir() });
  await new Promise(resolve => app.listen(0, '127.0.0.1', resolve));
  const origin = 'http://127.0.0.1:' + app.address().port;
  let browser;
  try {
    browser = await chromium.launch();
    for (const [key, motion] of [['Space', 'no-preference'], ['Enter', 'reduce']]) {
      await selectWhileOpening(browser, origin, key, motion);
    }
    await backDuringMount(browser, origin);
    console.log('Home arrival preserves the selected tab, keyboard focus, Back and Forward.');
  } finally {
    if (browser) await browser.close();
    app.closeAllConnections();
    await new Promise(resolve => app.close(resolve));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
