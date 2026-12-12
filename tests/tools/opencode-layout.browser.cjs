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
  '<header>OpenCode layout fixture <button id="end">End session</button></header><main>Conversation</main><textarea aria-label="Prompt"></textarea>' +
  '<script>document.querySelector("#end").onclick=()=>parent.postMessage({type:"opencode:end"},"*");</script>';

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
      toolbar: box(document.querySelector('[data-opencode-toolbar]')),
      expanded: document.body.dataset.opencodeExpanded === 'true',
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
    assert(dimensions.toolbar.height <= 54, `the session controls use one compact toolbar row: ${JSON.stringify(dimensions)}`);
    assert(Math.abs(dimensions.toolbar.bottom - dimensions.frame.top) <= 1, 'the toolbar joins the chat panel');
  }
  const prompt = page.frameLocator('iframe.opencode-workspace').getByRole('textbox', { name: 'Prompt' });
  await prompt.fill('A draft survives a window resize.');
  assert.equal(await prompt.inputValue(), 'A draft survives a window resize.');
  console.log(JSON.stringify({ width, height, mobile, frameHeight: dimensions.frame.height,
    frameTop: dimensions.frame.top, frameBottom: dimensions.frame.bottom,
    pageOverflow: dimensions.scrollHeight - height, toolOverflow: dimensions.viewport.overflow }));
}

async function checkExpandedUnobscured(page) {
  const obstruction = await page.evaluate(async () => {
    const frame = document.querySelector('iframe.opencode-workspace');
    const panel = document.querySelector('[data-opencode-launch]');
    // Check during the frame's normal motion as well as after it settles.
    for (let sample = 0; sample < 24; sample++) {
      await new Promise(resolve => requestAnimationFrame(resolve));
      const panelBox = panel.getBoundingClientRect();
      if (Math.abs(panelBox.top) > 1 || Math.abs(panelBox.left) > 1) {
        return { sample, reason: 'expanded panel is offset', top: panelBox.top, left: panelBox.left,
          ancestors: [...document.querySelectorAll('[data-opencode-expanded-ancestor]')].map(element => {
            const style = getComputedStyle(element);
            return { className: element.className, transform: style.transform, contain: style.contain,
              willChange: style.willChange, containerType: style.containerType, animations: element.getAnimations().length };
          }) };
      }
      const box = frame.getBoundingClientRect();
      for (const x of [8, innerWidth / 2, innerWidth - 8]) {
        for (const y of [box.top + 20, (box.top + box.bottom) / 2, box.bottom - 8]) {
          const hit = document.elementFromPoint(x, y);
          if (hit !== frame) return { sample, x, y, reason: 'chat is covered', covering: hit?.className || hit?.tagName };
        }
      }
    }
    return null;
  });
  assert.equal(obstruction, null, `expanded chat stays unobscured from its first animation frame: ${JSON.stringify(obstruction)}`);
  assert.equal(await page.locator('.site-frame__tab:visible').count(), 0, 'the actual site navigation rails are hidden while expanded');
}

async function runCase(browser, origin, viewport, mobile = false) {
  const context = await browser.newContext({ viewport, hasTouch: mobile, serviceWorkers: 'block', reducedMotion: 'no-preference' });
  await isolateRequests(context, origin);
  await context.route(origin + '/tools/opencode', route => route.fulfill({ status: 200,
    contentType: 'text/html', body: fs.readFileSync(path.join(root, 'pages/opencode.html'), 'utf8') }));
  await context.route('**/js/tools/opencode.js*', route => route.fulfill({ status: 200,
    contentType: 'application/javascript', body: fs.readFileSync(path.join(root, 'js/tools/opencode.js'), 'utf8') }));
  await context.route(gateway + '/**', route => route.fulfill({ status: 200, contentType: 'text/html', body: fixture }));
  let modelState = { state: 'loading', stage: 'weights', label: 'Loading model weights', step: 2, steps: 4, elapsedSeconds: 3 };
  await context.route(gateway + '/website-model-status', route => route.fulfill({ status: 200,
    headers: { 'access-control-allow-origin': origin, 'access-control-allow-credentials': 'true' },
    contentType: 'application/json', body: JSON.stringify(modelState) }));
  let releaseLogout;
  let logoutRequested;
  const logoutRequest = new Promise(resolve => { logoutRequested = resolve; });
  await context.route(gateway + '/opencode-embed/logout', async route => {
    logoutRequested();
    await new Promise(resolve => { releaseLogout = resolve; });
    await route.fulfill({ status: 200, contentType: 'text/html', body: '<!doctype html><title>Session ended</title><script>' +
      `parent.postMessage({type:"opencode:closed",strata:"unloaded"},${JSON.stringify(origin)});</script>` });
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto(origin + '/tools/opencode', { waitUntil: 'domcontentloaded' });
    assert.match(await page.title(), /OpenCode/);
    // Exercise authored component CSS without rebuilding the shared generated bundle.
    await page.addStyleTag({ content: fs.readFileSync(path.join(root, 'css/components/opencode.css'), 'utf8') });
    await page.waitForFunction(() => window.__toolsAccountUiController);
    await page.locator('#pcz-reject').click();
    await page.locator('#pcz-banner').waitFor({ state: 'detached' });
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
    const short = !mobile && viewport.height < 500;
    if (short) {
      const prompt = page.frameLocator('iframe.opencode-workspace').getByRole('textbox', { name: 'Prompt' });
      await prompt.evaluate(() => parent.postMessage({ type: 'opencode:ready' }, '*'));
      await page.locator('body[data-opencode-expanded="true"]').waitFor();
      await checkExpandedUnobscured(page);
      assert.equal((await measure(page)).frame.height, viewport.height);
      await prompt.fill('Keep this draft through both resizes.');
      await page.setViewportSize({ width: 1340, height: 850 });
      await settle(page);
      assert.equal((await measure(page)).expanded, false);
      await page.setViewportSize(viewport);
      await settle(page);
      await checkExpandedUnobscured(page);
      assert.equal(await prompt.inputValue(), 'Keep this draft through both resizes.');
    } else await check(page, viewport.width, viewport.height, mobile);
    if (!mobile && !short) {
      await page.getByRole('progressbar', { name: 'Strata model startup' }).waitFor();
      assert.match(await page.locator('[data-opencode-status]').textContent(), /Step 2 of 4/);
      assert.equal(await page.getByRole('progressbar').getAttribute('aria-valuetext'), 'Loading model weights. Step 2 of 4.');
      assert.equal(await page.locator('[data-opencode-toolbar] [data-opencode-close]').count(), 1);
      modelState = { state: 'ready', stage: 'ready', label: 'Strata is ready', step: 4, steps: 4, elapsedSeconds: null };
      await page.locator('[data-opencode-status]').filter({ hasText: 'Strata is ready' }).waitFor();
      assert.equal(await page.getByRole('progressbar').count(), 0, 'ready models do not retain a loading bar');
      await page.evaluate(() => {
        window.__opencodeFixtureFrame = document.querySelector('iframe.opencode-workspace');
        window.__opencodeFixtureLoads = 0;
        window.__opencodeFixtureFrame.addEventListener('load', () => window.__opencodeFixtureLoads++);
      });
      assert((await page.locator('.site-frame__tab:visible').count()) > 0, 'the embedded fixture includes the real site navigation rail');
      await page.getByRole('button', { name: 'Expand', exact: true }).click();
      await checkExpandedUnobscured(page);
      await settle(page);
      let expanded = await measure(page);
      assert(expanded.expanded);
      assert.equal(expanded.toolbar.top, 0, 'expanded controls start at the top of the window');
      assert.equal(expanded.frame.width, viewport.width, 'expanded chat uses the full window width');
      assert(Math.abs(expanded.frame.bottom - viewport.height) <= 1, 'expanded chat reaches the window bottom');
      assert.equal(await page.getByRole('button', { name: 'Restore', exact: true }).getAttribute('aria-expanded'), 'true');
      await page.setViewportSize({ width: viewport.width, height: viewport.height - 100 });
      await checkExpandedUnobscured(page);
      await settle(page);
      const prompt = page.frameLocator('iframe.opencode-workspace').getByRole('textbox', { name: 'Prompt' });
      assert.equal(await prompt.inputValue(), 'A draft survives a window resize.');
      expanded = await measure(page);
      assert(Math.abs(expanded.frame.bottom - (viewport.height - 100)) <= 1, 'expanded chat follows window resizing');
      await page.getByRole('button', { name: 'Restore', exact: true }).click();
      await settle(page);
      assert((await page.locator('.site-frame__tab:visible').count()) > 0, 'restoring the chat restores the site navigation rail');
      assert.equal(await page.evaluate(() => window.__opencodeFixtureFrame === document.querySelector('iframe.opencode-workspace')), true);
      assert.equal(await page.evaluate(() => window.__opencodeFixtureLoads), 0, 'expand, resize, and restore never reload the iframe');
      assert.equal(await prompt.inputValue(), 'A draft survives a window resize.');
      await page.getByRole('button', { name: 'Expand', exact: true }).click();
      await page.keyboard.press('Escape');
      await settle(page);
      assert.equal((await measure(page)).expanded, false, 'Escape restores while the panel controls have focus');
      await check(page, viewport.width, viewport.height - 100, mobile);
      await page.getByRole('button', { name: 'Expand', exact: true }).click();
    }
    if (mobile || short) await page.frameLocator('iframe.opencode-workspace').getByRole('button', { name: 'End session' }).click();
    else await page.locator('[data-opencode-close]').click();
    await logoutRequest;
    const status = page.locator('[data-opencode-status]');
    await status.filter({ hasText: 'Ending the session and checking Strata' }).waitFor();
    await page.evaluate(() => {
      const source = document.querySelector('iframe.opencode-workspace').contentWindow;
      for (const type of ['opencode:error', 'opencode:ready', 'opencode:back']) {
        window.dispatchEvent(new MessageEvent('message', {
          origin: 'https://daniel-pc.tail9686c5.ts.net', source, data: { type }
        }));
      }
    });
    assert.match(await status.textContent(), /^Ending the session and checking Strata/,
      'late old-document events do not destroy the logout acknowledgement');
    assert.equal(await page.locator('iframe.opencode-workspace').count(), 1);
    releaseLogout();
    const expected = 'Session ended. Strata unloaded and its model memory was released.';
    await status.filter({ hasText: expected }).waitFor();
    await settle(page);
    await page.evaluate(() => document.dispatchEvent(new CustomEvent('tools:auth-changed')));
    assert.equal(await status.textContent(), expected, 'same-account refresh preserves the final result');
    assert.equal(await page.locator('iframe.opencode-workspace').count(), 0);
    assert(await page.getByRole('button', { name: 'Start chat' }).isVisible());
    const feedback = await status.evaluate(element => {
      const box = element.getBoundingClientRect();
      return { top: box.top, bottom: box.bottom, left: box.left, right: box.right,
        width: innerWidth, height: innerHeight, focused: document.activeElement === element,
        whiteSpace: getComputedStyle(element).whiteSpace,
        clipped: element.scrollHeight > element.clientHeight + 1 || element.scrollWidth > element.clientWidth + 1 };
    });
    assert(feedback.focused, 'closing returns keyboard focus to the result');
    assert.equal(feedback.whiteSpace, 'normal', 'the complete result wraps instead of using the compact chat ellipsis');
    assert(!feedback.clipped && feedback.top >= 0 && feedback.bottom <= feedback.height &&
      feedback.left >= 0 && feedback.right <= feedback.width, `the result is fully readable in the viewport: ${JSON.stringify(feedback)}`);
    const evidenceDir = path.join(os.tmpdir(), 'opencode-end-feedback-qa');
    fs.mkdirSync(evidenceDir, { recursive: true });
    await page.screenshot({ path: path.join(evidenceDir, `${viewport.width}x${viewport.height}-${mobile ? 'mobile' : 'desktop'}.png`) });
    assert.equal(await page.locator('nextjs-portal, vite-error-overlay').count(), 0);
    assert.deepEqual(errors, []);
  } finally { await context.close(); }
}

(async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'opencode-layout-env-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    browser = await chromium.launch({ headless: true, executablePath: process.env.BROWSER_EXECUTABLE_PATH });
    const origin = 'http://127.0.0.1:' + server.address().port;
    await runCase(browser, origin, { width: 948, height: 435 });
    for (const viewport of [{ width: 2560, height: 1392 }, { width: 1440, height: 900 },
      { width: 1280, height: 720 }, { width: 900, height: 800 }]) {
      await runCase(browser, origin, viewport);
    }
    await runCase(browser, origin, { width: 390, height: 844 }, true);
    await runCase(browser, origin, { width: 320, height: 720 }, true);
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
