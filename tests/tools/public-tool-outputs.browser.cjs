'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright');
const { createLocalServer } = require('../../build/dev');
const { expect, isolateRequests, ready, settle } = require('../release/fixtures.cjs');

async function checkSharing(page, viaLibrary) {
  const first = 'A café in 東京\nDay one';
  const second = 'A café in 東京\nDay two';
  const original = page.locator('#textcompare-original');
  const revised = page.locator('#textcompare-revised');
  const share = page.locator('#main [data-tool-share-link]');
  if (viaLibrary) {
    await ready(page, '/tools');
    await page.evaluate(() => { window.fromToolsLibrary = true; });
    await page.locator('a[href*="tools/text-compare"]:visible').first().click();
    await original.waitFor();
    await settle(page);
    assert(await page.evaluate(() => window.fromToolsLibrary), 'Exercise soft navigation within the frame');
  } else {
    await ready(page, '/tools/text-compare');
  }
  await original.fill(first);
  await revised.fill(second);
  await page.getByText('Comparison options', { exact: true }).click();
  await share.click();
  await expect(share).toHaveText('Link copied');
  const links = await page.evaluate(() => window.copiedLinks);
  assert.equal(links.length, 1, 'Only one handler should copy a link');
  const link = new URL(links[0]);
  const state = JSON.parse(Buffer.from(link.searchParams.get('s'), 'base64url').toString('utf8'));
  assert.equal(state['textcompare-original'], first);
  assert.equal(state['textcompare-revised'], second);

  // Existing guest work must not silently replace the requested content.
  await original.fill('Previous guest draft');
  await page.waitForFunction(() => sessionStorage.getItem('ds:session-draft:v1:tools:text-compare')?.includes('Previous guest draft'));
  link.searchParams.set('ref', 'fixture');
  await ready(page, link.href);
  await expect(original).toHaveValue(first);
  await expect(revised).toHaveValue(second);
  await expect(page.locator('.draft-recovery-notice')).toHaveCount(0);
  assert.equal(new URL(page.url()).search, '?ref=fixture', 'Remove only the applied share token');
  await page.locator('#textcompare-form button[type="submit"]').click();
  await expect(page.locator('#textcompare-output ins')).toContainText('two');
}

async function checkDeviceSettings(page) {
  await ready(page, '/tools/screen-recorder');
  await page.locator('.screenrec-controls .screenrec-more-options summary').click();
  await page.locator('#screenrec-fps').selectOption('30');
  await page.locator('[data-tool-share-link]').click();
  const link = new URL(await page.evaluate(() => window.copiedLinks[0]));
  const state = JSON.parse(Buffer.from(link.searchParams.get('s'), 'base64url').toString('utf8'));
  assert.equal(state['screenrec-fps'], '30');
  assert(!('screenrec-mic-select' in state) && !('screenrec-mic' in state));
  state['screenrec-mic'] = ['on'];
  link.searchParams.set('s', Buffer.from(JSON.stringify(state)).toString('base64url'));
  await ready(page, link.href);
  await expect(page.locator('#screenrec-fps')).toHaveValue('30');
  await expect(page.locator('#screenrec-mic')).not.toBeChecked();
  assert.equal(await page.evaluate(() => window.micRequests), 0, 'A link cannot authorize the microphone');
}

async function checkQr(page) {
  await ready(page, '/tools/qr-code-generator');
  await expect(page.locator('#main [data-tools-share="copy"]')).toHaveCount(0);
  const destination = page.locator('#qrtool-data');
  const png = page.locator('#qrtool-download-png');
  const url = 'https://example.org/a?x=1&y=2#part';
  await destination.fill(url);
  await expect(png).toBeEnabled();
  for (const invalid of ['not a URL', 'ftp://example.org', 'https:///path', 'https://']) {
    await destination.fill(invalid);
    assert(await png.isDisabled(), 'A previous QR must not remain downloadable after an invalid edit');
    await expect(destination).toHaveAttribute('aria-invalid', 'true');
    await expect(page.locator('#qrtool-url-error')).toContainText('https://');
    await expect(page.locator('#qrtool-quality')).not.toHaveText('Business-ready');
    await expect(page.locator('#qrtool-stage')).toHaveAttribute('data-preview-state', 'error');
  }
  await destination.fill(url);
  await expect(png).toBeEnabled();
  await expect(page.locator('#qrtool-url-error')).toBeHidden();
  await expect(page.locator('#qrtool-payload-preview')).toHaveValue(url);
  const [download] = await Promise.all([page.waitForEvent('download'), png.click()]);
  assert.equal(await download.failure(), null);
  assert(fs.readFileSync(await download.path()).subarray(0, 8).equals(Buffer.from('89504e470d0a1a0a', 'hex')));
  await destination.fill('not a URL');
  await page.locator('#qrtool-payload-mode').selectOption('text');
  await page.locator('#qrtool-payload-text').fill('not a URL');
  await expect(png).toBeEnabled();
  await expect(page.locator('#qrtool-payload-preview')).toHaveValue('not a URL');
}

async function main() {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tool-outputs-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', resolve);
    });
    const baseURL = 'http://127.0.0.1:' + server.address().port;
    browser = await chromium.launch();
    for (const width of [1440, 390]) {
      const context = await browser.newContext({
        baseURL, viewport: { width, height: width === 390 ? 844 : 900 },
        hasTouch: width === 390, reducedMotion: 'reduce', serviceWorkers: 'block'
      });
      await isolateRequests(context, baseURL);
      await context.addInitScript(() => {
        window.copiedLinks = [];
        window.micRequests = 0;
        Object.defineProperty(navigator, 'clipboard', {
          value: { writeText: async text => { window.copiedLinks.push(text); } }
        });
        Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => {
          window.micRequests++;
          throw new Error('Synthetic test only');
        } });
        Object.defineProperty(navigator.mediaDevices, 'enumerateDevices', { value: async () => [] });
      });
      const page = await context.newPage();
      const errors = [];
      page.setDefaultTimeout(15000);
      page.on('pageerror', error => errors.push(error.message));
      await checkSharing(page, width === 390);
      await checkDeviceSettings(page);
      await checkQr(page);
      assert.deepEqual(errors, []);
      console.log('Tool links, local device exclusions and direct QR recovery passed at ' + width + 'px.');
      await context.close();
    }
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
