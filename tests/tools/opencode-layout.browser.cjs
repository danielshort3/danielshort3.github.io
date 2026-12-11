'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright');
const { createLocalServer } = require('../../build/dev');
const { isolateRequests, settle } = require('../release/fixtures.cjs');

const root = path.resolve(__dirname, '../..');
const gateway = 'https://daniel-pc.tail9686c5.ts.net';
const fixture = '<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">' +
  '<style>html,body{margin:0;height:100%;font:16px sans-serif}body{display:grid;grid-template-rows:44px 1fr 60px}main{overflow:auto}</style>' +
  '<header>OpenCode layout fixture</header><main>Conversation</main><textarea aria-label="Prompt"></textarea>';

async function measure(page) {
  return page.evaluate(() => {
    const box = element => {
      const rect = element.getBoundingClientRect();
      return { top: rect.top, bottom: rect.bottom, height: rect.height, width: rect.width };
    };
    const frame = document.querySelector('iframe.opencode-workspace');
    const viewport = document.querySelector('.site-frame__viewport');
    return {
      screenHeight: innerHeight, screenWidth: innerWidth,
      scrollHeight: document.documentElement.scrollHeight,
      scrollWidth: document.documentElement.scrollWidth,
      viewport: { ...box(viewport), overflow: viewport.scrollHeight - viewport.clientHeight, scrollTop: viewport.scrollTop },
      frame: box(frame),
      header: box(document.querySelector('[data-page-masthead]')),
      mobile: document.body.dataset.opencodeMobile === 'true'
    };
  });
}

async function check(page, width, height, mobile) {
  await page.setViewportSize({ width, height });
  await settle(page);
  await page.waitForFunction(() => {
    const frame = document.querySelector('iframe.opencode-workspace');
    return frame && frame.getBoundingClientRect().height > 0;
  });
  const dimensions = await measure(page);
  assert(dimensions.scrollWidth <= width + 1, `${width}x${height}: no horizontal page overflow`);
  assert(dimensions.frame.bottom <= height + 1, `${width}x${height}: frame bottom is visible ${JSON.stringify(dimensions)}`);
  if (mobile) {
    assert(dimensions.mobile, 'mobile keeps the full viewport chat');
    assert(Math.abs(dimensions.frame.height - height) <= 1);
    assert(Math.abs(dimensions.frame.top) <= 1);
  } else {
    assert(!dimensions.mobile, 'desktop keeps the native workspace');
    assert(dimensions.header.top >= 0 && dimensions.header.bottom <= dimensions.frame.top,
      `${width}x${height}: the heading remains visible above the chat`);
    assert(dimensions.viewport.overflow <= 1, `${width}x${height}: no surrounding tool scrollbar ${JSON.stringify(dimensions)}`);
    assert(dimensions.scrollHeight <= height + 1, `${width}x${height}: no outer page scrollbar ${JSON.stringify(dimensions)}`);
    assert(dimensions.frame.height >= 120, `${width}x${height}: chat header and composer remain reachable`);
  }
  const prompt = page.frameLocator('iframe.opencode-workspace').getByRole('textbox', { name: 'Prompt' });
  await prompt.fill('A draft survives a window resize.');
  assert.equal(await prompt.inputValue(), 'A draft survives a window resize.');
  console.log(JSON.stringify({ width, height, mobile, frameHeight: dimensions.frame.height,
    frameTop: dimensions.frame.top, frameBottom: dimensions.frame.bottom,
    pageOverflow: dimensions.scrollHeight - height, toolOverflow: dimensions.viewport.overflow }));
}

async function runCase(browser, origin, viewport, mobile = false) {
  const context = await browser.newContext({ viewport, hasTouch: mobile, serviceWorkers: 'block', reducedMotion: 'reduce' });
  await isolateRequests(context, origin);
  await context.route('**/js/tools/opencode.js*', route => route.fulfill({ status: 200,
    contentType: 'application/javascript', body: fs.readFileSync(path.join(root, 'js/tools/opencode.js'), 'utf8') }));
  await context.route(gateway + '/**', route => route.fulfill({ status: 200, contentType: 'text/html', body: fixture }));
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto(origin + '/tools/opencode', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__toolsAccountUiController);
    if (await page.locator('#pcz-reject').isVisible()) await page.locator('#pcz-reject').click();
    await settle(page);
    await page.evaluate(() => {
      window.ToolsAuth = {
        ...window.ToolsAuth,
        getAuth: () => ({ fixture: true }), authIsValid: () => true, isAdmin: () => true,
        getUser: () => ({ sub: 'local-layout-fixture', name: 'Local reviewer' }),
        ensureFreshAuth: async () => null,
        fetchWithAuth: async () => ({ ok: true, json: async () => ({ ok: true,
          embedUrl: 'https://daniel-pc.tail9686c5.ts.net/opencode-embed', ticket: 'fixture.' + 'x'.repeat(43) }) })
      };
      document.dispatchEvent(new CustomEvent('tools:auth-changed'));
    });
    await page.frameLocator('iframe.opencode-workspace').getByRole('textbox', { name: 'Prompt' }).waitFor();
    await check(page, viewport.width, viewport.height, mobile);
    if (!mobile) {
      await page.setViewportSize({ width: viewport.width, height: viewport.height - 100 });
      await settle(page);
      const prompt = page.frameLocator('iframe.opencode-workspace').getByRole('textbox', { name: 'Prompt' });
      assert.equal(await prompt.inputValue(), 'A draft survives a window resize.');
      await check(page, viewport.width, viewport.height - 100, mobile);
    }
    assert.deepEqual(errors, []);
  } finally { await context.close(); }
}

(async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'opencode-layout-env-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    browser = await chromium.launch({ headless: true });
    const origin = 'http://127.0.0.1:' + server.address().port;
    for (const viewport of [{ width: 2560, height: 1392 }, { width: 1440, height: 900 },
      { width: 1280, height: 720 }, { width: 900, height: 800 }]) {
      await runCase(browser, origin, viewport);
    }
    await runCase(browser, origin, { width: 390, height: 844 }, true);
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
