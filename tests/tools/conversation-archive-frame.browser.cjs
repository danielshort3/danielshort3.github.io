'use strict';

const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
const os = require('node:os');
const path = require('node:path');
const { chromium, webkit, expect } = require('@playwright/test');
const { createLocalServer } = require('../../build/dev');
const { COOKIE_NAME, createSessionFromClaims } = require('../../api/_lib/tools-auth-session');
const { zipSync, strToU8 } = require('../../js/vendor/fflate/fflate.min.js');

const route = '/tools/conversation-archive';
const sample = {
  name: 'layout.zip', mimeType: 'application/zip',
  buffer: Buffer.from(zipSync({ 'conversations.json': strToU8('[]'), 'first.txt': strToU8('First'), 'second.txt': strToU8('Second') }))
};
const bounds = () => {
  const active = document.querySelector('[data-site-tab="tools"]');
  const title = document.querySelector('h1');
  const card = document.querySelector('.tool-workspace-card');
  const iframe = document.getElementById('archive-reader');
  const rect = node => node.getBoundingClientRect();
  const style = getComputedStyle(card);
  return { windowTop: scrollY, panelTop: SiteFrame.viewport().scrollTop,
    railTop: rect(active).top, headingTop: rect(title).top, cardTop: rect(card).top,
    inset: rect(card).left - rect(SiteFrame.viewport()).left,
    border: parseFloat(style.borderLeftWidth), width: card.clientWidth, readerWidth: iframe?.clientWidth };
};

async function check(context, origin, width, input, full) {
  const page = await context.newPage();
  await page.goto(origin + route);
  const reader = page.frameLocator('#archive-reader');
  await reader.locator('#pick').waitFor({ state: 'attached' });
  await expect(page.locator('.site-frame [data-site-tab="tools"]')).toBeVisible();
  await page.evaluate(() => window.SiteFrame.whenSettled());
  const before = await page.evaluate(bounds);
  assert(before.border >= 1 && before.inset >= 8 && before.readerWidth <= before.width, JSON.stringify(before));
  assert(before.headingTop >= 0 && before.railTop >= 0, 'The first screen shows both the title and Tools rail');
  if (process.env.ARCHIVE_FRAME_SCREENSHOTS) await page.screenshot({ path: path.join(process.env.ARCHIVE_FRAME_SCREENSHOTS, width + '-entry.png') });
  await reader.locator('#pick').setInputFiles(input);
  await expect(reader.locator('body')).toHaveAttribute('data-screen', 'browse', { timeout: full ? 240000 : 10000 });
  const iframe = await (await page.locator('#archive-reader').elementHandle()).contentFrame();
  if (full) {
    // Only aggregate counts leave the frame. The original file stays on disk.
    await iframe.waitForFunction(() => ready && !cloudMode && chats.length && files.length, undefined, { timeout: 240000 });
    const counts = await iframe.evaluate(() => ({ conversations: chats.length, files: files.length }));
    assert(counts.conversations > 0 && counts.files > 0);
    console.log('Full local ZIP', counts);
  }
  await page.waitForTimeout(550);
  const after = await page.evaluate(bounds);
  for (const key of ['windowTop', 'panelTop', 'railTop', 'headingTop', 'cardTop']) {
    assert(Math.abs(after[key] - before[key]) <= 2, key + ' moved on open: ' + JSON.stringify({ before, after }));
  }
  if (process.env.ARCHIVE_FRAME_SCREENSHOTS && !full) await page.screenshot({ path: path.join(process.env.ARCHIVE_FRAME_SCREENSHOTS, width + '-open.png') });
  const toggle = reader.locator('#drawerToggle');
  if (await toggle.isVisible() && await toggle.getAttribute('aria-expanded') !== 'true') await toggle.click();
  await reader.locator('#filesTab').click();
  await reader.locator('#list button.row').first().click();
  await reader.locator('#next').click();
  await expect(reader.locator('#prev')).toBeEnabled();
  await page.close();
  console.log(width + ' px: Tools frame, stable reader entry, files and Next passed.');
}

(async () => {
  process.env.TOOLS_SESSION_SECRETS = randomBytes(32).toString('hex');
  process.env.TOOLS_ADMIN_GROUPS = 'admin';
  const server = createLocalServer({ envDir: os.tmpdir() });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = 'http://127.0.0.1:' + server.address().port;
  try {
    for (const [engine, width, height] of [[chromium, 320, 568], [chromium, 390, 844], [chromium, 980, 1370],
      [chromium, 1440, 900], [webkit, 844, 390], [webkit, 390, 844]]) {
      const browser = await engine.launch();
      try {
        const context = await browser.newContext({ viewport: { width, height }, hasTouch: width < 1000, serviceWorkers: 'block' });
        let cookie = '';
        await context.route('**/*', async request => {
          if (new URL(request.request().url()).origin !== origin) return request.abort();
          if (cookie && request.request().url().includes('/tools/conversation-archive')) {
            return request.fulfill({ response: await request.fetch({ headers: { ...request.request().headers(), cookie }, maxRedirects: 0 }) });
          }
          return request.continue();
        });
        if (width === 320) {
          const gate = await context.newPage();
          for (const status of [401, 403]) {
            if (status === 403) cookie = COOKIE_NAME + '=' + createSessionFromClaims({ sub: 'fixture-member' }).value;
            assert.equal((await gate.goto(origin + route)).status(), status);
            await expect(gate.locator('.site-frame [data-site-tab="tools"]')).toBeVisible();
            await expect(gate.locator('.tool-workspace-card #sign-in')).toBeVisible();
            assert.equal(await gate.locator('iframe').count(), 0);
          }
          await gate.close();
        }
        cookie = COOKIE_NAME + '=' + createSessionFromClaims({ sub: 'fixture-admin', 'cognito:groups': ['admin'] }).value;
        const full = engine === chromium && width === 390 && process.env.ARCHIVE_FRAME_LOCAL_ZIP;
        await check(context, origin, width, full || sample, Boolean(full));
      } finally { await browser.close(); }
    }
  } finally { server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); }
})().catch(error => { console.error(error); process.exitCode = 1; });
