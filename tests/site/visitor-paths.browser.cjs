/** Private QR text, contact suggestions, the cookie panel and dashboard errors. No message is sent. */
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const engines = require('playwright');
const { createLocalServer } = require('../../build/dev');
const { isolateRequests, settle } = require('../release/fixtures.cjs');

// node tests/site/visitor-paths.browser.cjs [chromium|firefox|webkit] [check name]
const engine = process.argv[2] || 'chromium';
const only = process.argv[3] || '';
const SECRET = 'private-marker-7391';

async function newPage(browser, base, viewport = { width: 1280, height: 800 }, options = {}) {
  const context = await browser.newContext({ viewport, serviceWorkers: 'block', reducedMotion: 'reduce', ...options });
  await isolateRequests(context, base);
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  return page;
}

async function open(page, url, choose = true) {
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  if (choose && await page.locator('#pcz-reject').isVisible()) await page.locator('#pcz-reject').click();
  await settle(page);
}

const encode = (config) => Buffer.from(JSON.stringify(config)).toString('base64url');

// Everything the address and lasting browser storage reveal, with saved settings decoded.
const traces = (page) => page.evaluate(() => {
  const token = new URL(location.href).searchParams.get('cfg');
  let decoded = '';
  try { decoded = token ? new TextDecoder().decode(Uint8Array.from(atob(token.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0))) : ''; } catch { decoded = token; }
  return { address: location.href + decoded, token, stored: JSON.stringify(Object.entries(localStorage)) };
});

const PAYLOADS = {
  url: async (page) => page.locator('#qrtool-data').fill(`https://example.test/${SECRET}`),
  text: async (page) => page.locator('#qrtool-payload-text').fill(SECRET),
  wifi: async (page) => page.locator('#qrtool-wifi-ssid').fill(SECRET),
  vcard: async (page) => page.locator('#qrtool-vcard-last').fill(SECRET)
};

async function qrTextStaysPrivate(browser, base, mode) {
  const page = await newPage(browser, base);
  await open(page, `${base}/tools/qr-code-generator`);
  if (mode !== 'url') await page.locator('#qrtool-payload-mode').selectOption(mode);
  await PAYLOADS[mode](page);
  await page.locator('#qrtool-fg').evaluate((input) => {
    input.value = '#123456';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await page.waitForFunction(() => JSON.stringify(Object.entries(localStorage)).includes('#123456'));
  await page.waitForTimeout(400);
  const after = await traces(page);
  assert(!after.address.includes(SECRET), `${mode}: typed content stays out of the address`);
  assert(!after.stored.includes(SECRET), `${mode}: typed content stays out of lasting storage`);
  assert.equal(after.token, null, `${mode}: nothing is shared until Share is pressed`);

  const later = await page.context().newPage();
  await open(later, `${base}/tools/qr-code-generator`);
  assert.equal((await later.locator('#qrtool-fg').inputValue()).toLowerCase(), '#123456', `${mode}: colors are still remembered`);
  await page.context().close();
}

async function qrShareIsDeliberate(browser, base) {
  const page = await newPage(browser, base);
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: async (text) => { window.__copied = text; } } });
  });
  await open(page, `${base}/tools/qr-code-generator`);
  await PAYLOADS.url(page);
  await page.locator('#qrtool-config-share').evaluate((button) => button.click());
  await page.waitForFunction(() => window.__copied);
  const link = await page.evaluate(() => window.__copied);
  assert(new URL(link).searchParams.get('cfg'), 'Share copies a link that carries the code.');
  await page.waitForTimeout(400);
  assert.equal((await traces(page)).token, null, 'Copying the link does not change the address.');
  const recipient = await newPage(browser, base);
  await open(recipient, link);
  assert.equal(await recipient.locator('#qrtool-data').inputValue(), `https://example.test/${SECRET}`, 'The shared link restores the code.');
  await recipient.waitForTimeout(400);
  const after = await traces(recipient);
  assert.equal(after.token, null, 'Opening a shared link cleans the address.');
  assert(!after.stored.includes(SECRET), 'Opening a shared link does not store its content.');
  await recipient.context().close();
  await page.context().close();
}

async function qrOldRecordsAreCleaned(browser, base) {
  const page = await newPage(browser, base);
  await page.addInitScript((record) => {
    if (!sessionStorage.getItem('seeded')) {
      sessionStorage.setItem('seeded', '1');
      localStorage.setItem('qrtool_last_config_v1', record);
      localStorage.setItem('unrelated', 'keep me');
    }
  }, JSON.stringify({ payloadMode: 'url', data: `https://example.test/${SECRET}`, fg: '#123456', captionText: SECRET, filename: SECRET }));
  await open(page, `${base}/tools/qr-code-generator`);
  await page.waitForTimeout(400);
  const after = await traces(page);
  assert(!after.stored.includes(SECRET), 'Text saved by an earlier version is removed.');
  assert.equal((await page.locator('#qrtool-fg').inputValue()).toLowerCase(), '#123456', 'Saved colors survive.');
  assert(after.stored.includes('keep me'), 'Other saved settings are untouched.');
  await page.context().close();
}

async function qrSignInKeepsTheCode(browser, base, logoBytes = 0) {
  const page = await newPage(browser, base);
  if (logoBytes) {
    // A tab draft holds 1 MB, so a large logo must not cost the visitor their text.
    const logo = `data:image/svg+xml,${encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><rect width="9" height="9"/></svg>')}`;
    await page.addInitScript((record) => {
      if (!localStorage.getItem('qrtool_last_config_v1')) localStorage.setItem('qrtool_last_config_v1', record);
    }, JSON.stringify({ payloadMode: 'url', centerMode: 'image', logoDataUrl: `${logo}${'%20'.repeat(logoBytes / 3)}` }));
  }
  await open(page, `${base}/tools/qr-code-generator`);
  await page.evaluate(() => { window.ToolsAuth = { ...window.ToolsAuth, signIn: async () => { location.reload(); } }; });
  await PAYLOADS.url(page);
  await Promise.all([
    page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
    page.locator('[data-qrtool-sign-in], [data-qrtool-signin], [data-qrtool-picker-signin]').first().evaluate((button) => button.click())
  ]);
  await settle(page);
  assert.equal(await page.locator('#qrtool-data').inputValue(), `https://example.test/${SECRET}`, 'Signing in returns to the same code.');
  if (logoBytes) assert.equal(await page.locator('#qrtool-center-mode').inputValue(), 'image', 'The logo comes back too.');
  assert(!(await traces(page)).stored.includes(SECRET));
  await page.context().close();
}

async function suggestionNamesTheOpenProject(browser, base) {
  const page = await newPage(browser, base);
  const message = page.locator('#contact-message');
  const suggestion = () => page.locator('.project-question-link').first().getAttribute('data-contact-message');
  const ask = async () => {
    await page.locator('.project-question-link').first().click();
    await page.locator('#contact-modal.active').waitFor();
    await settle(page);
    return message.inputValue();
  };
  const close = async () => {
    await page.keyboard.press('Escape');
    await page.locator('#contact-modal.active').waitFor({ state: 'hidden' });
  };
  await open(page, `${base}/portfolio/covidAnalysis`);
  assert.equal(await ask(), await suggestion());
  await close();
  await open(page, `${base}/portfolio/babynames`);
  const second = await suggestion();
  assert.match(second, /Baby Name/);
  assert.equal(await ask(), second, 'The form suggests the project that is open.');
  await message.fill(`${second}Which years did you use?`);
  await close();
  await open(page, `${base}/portfolio/covidAnalysis`);
  assert.equal(await ask(), `${second}Which years did you use?`, 'The form keeps what the visitor wrote.');
  await page.context().close();
}

async function panelNeverCoversFocus(browser, base, route, viewport) {
  const page = await newPage(browser, base, viewport);
  await open(page, base + route, false);
  await page.locator('#pcz-banner.pcz-visible').waitFor();
  const covered = [];
  let stops = 0;
  for (const key of ['Tab', 'Shift+Tab']) {
    for (let step = 0; step < 30; step += 1) {
      await page.keyboard.press(key);
      await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
      const result = await page.evaluate(() => {
        const control = document.activeElement;
        const banner = document.getElementById('pcz-banner');
        if (!control || control === document.body) return { ended: true };
        if (!banner || banner.contains(control)) return {};
        const a = control.getBoundingClientRect();
        const b = banner.querySelector('.pcz-card').getBoundingClientRect();
        const across = Math.min(a.right, b.right) - Math.max(a.left, b.left);
        const down = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        // A side tab can be taller than the space beside the panel. Most of it must still show.
        const allowed = a.height > innerHeight / 2 ? a.height / 3 : 1;
        return across > 0 && down > allowed ? { covered: control.textContent.trim().replace(/\s+/g, ' ').slice(0, 50) || control.tagName } : {};
      });
      if (result.ended) break;
      stops += 1;
      if (result.covered) covered.push(result.covered);
    }
  }
  assert(stops > 15, 'The keyboard reaches the page controls.');
  assert.deepEqual(covered, [], 'Every focused control stays clear of the cookie panel.');
  const card = await page.locator('#pcz-banner .pcz-card').boundingBox();
  assert(card.y >= 0 && card.y + card.height <= viewport.height, 'The whole panel stays on screen.');
  await page.context().close();
}

async function dashboardFailureIsConsistent(browser, base) {
  const page = await newPage(browser, base);
  let fail = true;
  await page.route('**/retail-loss-sales/data.json*', (route) => fail ? route.abort() : route.fallback());
  await open(page, `${base}/demos/retail-loss-sales-demo.html`);
  const dashboard = page.frameLocator('iframe[src*="retail-loss-sales-demo"]');
  await dashboard.locator('#status-pill[data-state="err"]').waitFor();
  const waiting = () => dashboard.locator('#main').evaluate((main) => [...main.querySelectorAll('*')]
    .filter((node) => !node.children.length && /\bloading\b/i.test(node.textContent) && !['SCRIPT', 'STYLE'].includes(node.tagName))
    .map((node) => node.id || node.textContent.trim()));
  assert.deepEqual(await waiting(), [], 'Nothing claims to be loading after the data fails.');
  assert.equal(await dashboard.locator('#date-range-pill').textContent(), 'Dates unavailable');
  fail = false;
  await dashboard.locator('#retry-demo').click();
  await dashboard.locator('#status-pill[data-state="ok"]').waitFor();
  assert.deepEqual(await waiting(), []);
  for (const id of ['kpi-meta', 'dept-meta', 'incident-meta', 'shrink-meta', 'date-range-pill']) {
    assert.doesNotMatch(await dashboard.locator(`#${id}`).textContent(), /unavailable|loading/i, `Retry restores ${id}.`);
  }
  await page.context().close();
}

async function run() {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'visitor-paths-env-'));
  const server = createLocalServer({ envDir });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  const browser = await engines[engine].launch();
  const checks = [
    ...Object.keys(PAYLOADS).map((mode) => [`QR ${mode}`, () => qrTextStaysPrivate(browser, base, mode)]),
    ['QR share', () => qrShareIsDeliberate(browser, base)],
    ['QR old records', () => qrOldRecordsAreCleaned(browser, base)],
    ['QR sign-in', () => qrSignInKeepsTheCode(browser, base)],
    ['QR sign-in with a large logo', () => qrSignInKeepsTheCode(browser, base, 1500000)],
    ['Contact suggestion', () => suggestionNamesTheOpenProject(browser, base)],
    ['Dashboard failure', () => dashboardFailureIsConsistent(browser, base)]
  ];
  // Headless WebKit skips links in Tab order, so its result would prove nothing.
  if (engine !== 'webkit') {
    for (const [width, height] of [[320, 640], [390, 844], [844, 390], [1280, 800]]) {
      for (const route of ['/', '/contact', '/portfolio/babynames']) {
        checks.push([`Panel ${route} ${width}x${height}`, () => panelNeverCoversFocus(browser, base, route, { width, height })]);
      }
    }
  }
  const failures = [];
  const selected = checks.filter(([name]) => name.includes(only));
  assert(selected.length, `No check is named ${only}`);
  const queue = selected.slice();
  try {
    await Promise.all(Array.from({ length: 4 }, async () => {
      for (let check = queue.shift(); check; check = queue.shift()) {
        try { await check[1](); } catch (error) { failures.push(`${check[0]}: ${error.message}`); }
      }
    }));
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
    fs.rmSync(envDir, { recursive: true, force: true });
  }
  assert.deepEqual(failures, [], `${selected.length - failures.length}/${selected.length} visitor path checks passed`);
  console.log(`Visitor path checks passed: ${selected.length} in ${engine}`);
}

run().catch((error) => {
  console.error(error.message.slice(0, 9000));
  process.exitCode = 1;
});
