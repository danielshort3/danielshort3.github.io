'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { once } = require('node:events');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createLocalServer } = require('../../build/dev');

async function withBrowser(run) {
  const server = createLocalServer({ envDir: os.tmpdir() }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  let browser;
  try {
    browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH && { executablePath: process.env.BROWSER_EXECUTABLE_PATH }) });
    await run(browser, 'http://127.0.0.1:' + server.address().port);
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
}

async function checkViewport(browser, base, width, height) {
  const mobile = width < 600;
  const context = await browser.newContext({ viewport: { width, height }, isMobile: mobile, hasTouch: mobile, serviceWorkers: 'block' });
  try {
    const page = await context.newPage();
    const requests = [];
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await context.route(base + '/api/chatbot', async route => {
      if (route.request().method() === 'GET') return route.fulfill({ json: { enabled: true } });
      const { message } = route.request().postDataJSON();
      requests.push(message);
      if (message === 'Repeat this question.') return route.fulfill({ status: 503, json: { error: 'The assistant is temporarily unavailable.' } });
      const known = message === 'What instrument does Daniel play?';
      const answer = known ? 'Daniel plays [French horn](/#about).' : 'I could not find that detail in the published sources.';
      const sources = known ? [{ title: 'About Daniel Short', url: '/#about' }] : [];
      return route.fulfill({ contentType: 'application/x-ndjson', body: [
        { type: 'meta', sources }, { type: 'token', text: answer }, { type: 'done', data: { ok: true, answer, sources } }
      ].map(event => JSON.stringify(event)).join('\n') + '\n' });
    });
    await page.goto(base + '/ask-daniel-demo');
    const frame = page.frameLocator('iframe.project-demo-wrapper-iframe');
    const prompts = frame.locator('[data-chatbot-prompt]');
    const input = frame.locator('#site-chatbot-message');
    await prompts.first().waitFor();
    assert.equal(await prompts.count(), 3);
    await input.fill('   ');
    await input.press('Enter');
    assert.equal(requests.length, 0);
    if (mobile) await prompts.first().tap();
    else { await prompts.first().focus(); await prompts.first().press('Enter'); }
    const evidence = frame.locator('.site-chatbot__sources[open] a');
    await evidence.waitFor();
    assert.equal(requests.length, 1);
    assert.equal(await evidence.getAttribute('href'), base + '/#about');
    await evidence.focus();
    assert(await evidence.evaluate(link => document.activeElement === link));
    const destination = context.waitForEvent('page');
    await evidence.press('Enter');
    const source = await destination;
    await source.waitForURL(base + '/#about');
    await source.close();
    assert(await input.isVisible());
    await input.fill('Does Daniel publish this private detail?');
    await input.press('Enter');
    await frame.getByText('I could not find that detail in the published sources.').waitFor();
    assert.equal(await frame.locator('.site-chatbot__message--assistant').last().locator('a').count(), 0);
    await input.fill('Repeat this question.');
    await input.press('Enter');
    await frame.getByText('The assistant is temporarily unavailable.').waitFor();
    assert.equal(await input.inputValue(), 'Repeat this question.');
    await frame.getByRole('button', { name: 'Reset chat' }).click();
    await prompts.first().waitFor();
    assert.equal(await frame.locator('.site-chatbot__message').count(), 0);
    await page.reload();
    await prompts.first().waitFor();
    const fits = await input.evaluate(element => document.documentElement.scrollWidth <= window.innerWidth + 1 &&
      element.getBoundingClientRect().width > 100);
    assert(fits, 'The composer should fit the viewport.');
    const iframeBox = await page.locator('iframe.project-demo-wrapper-iframe').boundingBox();
    assert(iframeBox.width <= width + 1 && iframeBox.height > 200, 'The wrapper should give the demo a readable viewport.');
    if (process.env.BROWSER_ARTIFACT_DIR) {
      fs.mkdirSync(process.env.BROWSER_ARTIFACT_DIR, { recursive: true });
      await page.screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, 'ask-daniel-' + width + '.png') });
    }
    assert.deepEqual(errors, []);
    console.log('Ask Daniel ' + width + 'x' + height + ': presets, keyboard/touch, sources, fallback, retry, reset and refresh passed.');
  } finally {
    await context.close();
  }
}

module.exports = { withBrowser };
if (require.main === module) withBrowser(async (browser, base) => {
  for (const [width, height] of [[1440, 900], [390, 844], [320, 740]]) {
    await checkViewport(browser, base, width, height);
  }
}).catch(error => { console.error(error); process.exitCode = 1; });
