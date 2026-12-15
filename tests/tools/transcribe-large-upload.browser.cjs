'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright');
const { expect } = require('@playwright/test');
const { createLocalServer } = require('../../build/dev');
const { fixtureAuth, visit } = require('../status-coverage/tools.cjs');

const largeUploadMaxBytes = 20 * 1024 ** 3;

// Provide real audio for the metadata probe and simulate size at the File boundary.
async function selectAudio(page, bytes) {
  await page.locator('#transcribe-files').evaluate((input, size) => {
    const data = new Uint8Array(44 + 8000 * 16);
    const view = new DataView(data.buffer);
    const label = (offset, text) => data.set(new TextEncoder().encode(text), offset);
    label(0, 'RIFF');
    view.setUint32(4, data.length - 8, true);
    label(8, 'WAVEfmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 8000, true);
    view.setUint32(28, 8000, true);
    view.setUint16(32, 1, true);
    view.setUint16(34, 8, true);
    label(36, 'data');
    view.setUint32(40, data.length - 44, true);
    const file = new File([data], 'recording.wav', { type: 'audio/wav' });
    Object.defineProperty(file, 'size', { value: size });
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    input.dispatchEvent(new Event('change'));
  }, bytes);
}

async function runChecks(browser, base) {
  const context = await browser.newContext({ reducedMotion: 'reduce', serviceWorkers: 'block' });
  await fixtureAuth(context);
  const config = {
    configured: true, enabled: true, maxFileBytes: 500 * 1024 ** 2, maxFilesPerRun: 10,
    maxServiceDurationSeconds: 28800, supportedFormats: ['wav', 'm4a'], minDurationSeconds: 1,
    minBillableSeconds: 1, service: 'Amazon Transcribe', pricePerSecond: 0.0001
  };
  let granted = false;
  let workerUpdated = false;
  const tickets = [];
  const errors = [];
  await context.route('**/*', route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== base) return route.fulfill({ body: '' });
    const json = data => route.fulfill({ json: { ok: true, ...data } });
    switch (url.pathname) {
      case '/api/tools/transcribe/config': return json(config);
      case '/api/tools/transcribe/local-config':
        return json({ ...config, workerOrigin: base, chunkBytes: 8 * 1024 ** 2,
          ...(granted ? { largeUploadMaxBytes } : {}) });
      case '/v1/health': return json({ ready: true, capabilities: workerUpdated ? { largeUploadMaxBytes } : {} });
      case '/api/tools/transcribe/local-ticket':
        tickets.push(request.postDataJSON());
        return route.fulfill({ status: 403, json: { ok: false, error: 'Test ends at ticket request.' } });
      default:
        if (url.pathname.startsWith('/api/')) return json({});
        return route.continue();
    }
  });
  const page = await context.newPage();
  page.on('pageerror', error => errors.push(error.message));
  const button = page.locator('#transcribe-large-upload');
  const rows = page.locator('#transcribe-file-rows');
  const approve = page.locator('#transcribe-approve');
  const start = page.locator('#transcribe-start');
  const open = async () => {
    await visit(page, base, '/tools/transcribe');
    await expect(page.locator('#transcribe-local-state')).toHaveAttribute('data-state', 'online');
  };
  try {
    await open();
    await expect(button).toBeHidden();
    await selectAudio(page, largeUploadMaxBytes);
    await expect(rows).toContainText('File exceeds 500 MB');
    granted = true;
    await open();
    await expect(button).toHaveText('Increase limit to 20 GB');
    await selectAudio(page, largeUploadMaxBytes);
    await expect(rows).toContainText('File exceeds 500 MB');
    await button.click();
    await expect(rows).toContainText('updated Home GPU');
    await expect(start).toBeDisabled();
    workerUpdated = true;
    await page.locator('#transcribe-local-refresh').click();
    await expect(approve).toBeEnabled();
    await page.locator('input[name="transcribe-source"][value="url"]').check({ force: true });
    await expect(button).toBeHidden();
    await page.locator('input[name="transcribe-source"][value="file"]').check({ force: true });
    await expect(button).toBeVisible();
    await page.locator('#transcribe-reset').click();
    await expect(button).toHaveText('Increase limit to 20 GB');

    await open();
    await button.click();
    await selectAudio(page, largeUploadMaxBytes + 1);
    await expect(rows).toContainText('File exceeds 20 GB');
    await page.locator('#transcribe-reset').click();
    await selectAudio(page, largeUploadMaxBytes);
    await button.click();
    await expect(approve).toBeEnabled();
    await approve.check();
    await expect(start).toBeEnabled();
    await button.click();
    await expect(approve).not.toBeChecked();
    await expect(start).toBeDisabled();
    await button.click();
    await page.locator('[data-provider="aws"]').click();
    await expect(rows).toContainText('AWS limit is 500 MB');
    await expect(start).toBeDisabled();
    await page.locator('[data-provider="local"]').click();
    assert.equal(tickets.length, 0);
    await approve.check();
    await start.click();
    await expect.poll(() => tickets.length).toBe(1);
    assert.equal(tickets[0].largeUpload, true);
    assert.equal(tickets[0].bytes, largeUploadMaxBytes);

    await open();
    await button.click();
    await selectAudio(page, largeUploadMaxBytes);
    await expect(approve).toBeEnabled();
    await page.evaluate(() => {
      window.fixtureRole = 'ordinary';
      document.dispatchEvent(new CustomEvent('tools:auth-changed'));
    });
    await expect(button).toBeHidden();
    await expect(rows).toBeEmpty();
    await selectAudio(page, largeUploadMaxBytes);
    await expect(rows).toContainText('File exceeds 500 MB');
    assert.deepEqual(errors, []);
    console.log('Transcriber large file browser checks passed.');
  } finally {
    await context.close();
  }
}

async function main() {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'large-upload-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    browser = await chromium.launch();
    await runChecks(browser, 'http://127.0.0.1:' + server.address().port);
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
}

module.exports = runChecks;
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
