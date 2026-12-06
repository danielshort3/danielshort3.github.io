'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium, expect } = require('@playwright/test');
const { createLocalServer } = require('../../build/dev');

async function exercise(browser, base, mobile) {
  const viewport = mobile ? { width: 390, height: 844 } : { width: 1440, height: 960 };
  const context = await browser.newContext({ viewport, hasTouch: mobile, reducedMotion: mobile ? 'reduce' : 'no-preference', serviceWorkers: 'block' });
  const page = await context.newPage();
  const requests = [];
  const external = new Set();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await context.route('**/*', route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== base) {
      external.add(url.origin);
      return route.abort();
    }
    requests.push({ method: request.method(), path: url.pathname, type: request.resourceType() });
    return route.continue();
  });
  async function screenshot(id) {
    if (process.env.BROWSER_ARTIFACT_DIR) {
      fs.mkdirSync(process.env.BROWSER_ARTIFACT_DIR, { recursive: true });
      await page.screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, id + (mobile ? '-phone.png' : '-desktop.png')) });
    }
  }
  try {
    await page.goto(base + '/portfolio');
    const consent = page.locator('#pcz-reject');
    if (await consent.isVisible()) await consent.click();
    await page.getByRole('region', { name: 'Data stories', exact: true }).locator('a[href="/portfolio/prompt-themes"]').click();
    const action = page.getByRole('link', { name: 'Explore this theme', exact: true });
    assert.equal(await action.getAttribute('href'), '/prompt-themes-demo?day=2026-05-04&theme=tourism');
    await page.getByRole('heading', { name: 'Tourism grew to nearly a quarter of my prompts.' }).waitFor();
    assert.equal(requests.filter(r => r.path.endsWith('prompt-themes-daily.json')).length, 0);
    await action.click();
    await page.waitForURL(base + '/prompt-themes-demo?day=2026-05-04&theme=tourism');

    const frame = page.frameLocator('.project-demo-wrapper-iframe');
    const date = frame.locator('[data-date]');
    const matches = frame.locator('[data-history-stat]');
    const selected = frame.locator('[data-history-theme]');
    const timeline = frame.locator('[data-timeline]');
    await matches.filter({ hasText: '80 of 197' }).waitFor();
    assert.equal(await date.inputValue(), '2026-05-04');
    assert.equal(await selected.textContent(), 'Tourism & regional research');
    assert.match(await matches.innerText(), /40\.6%/);
    assert.match(await frame.locator('[data-day-count]').innerText(), /65 prompts/);
    assert.equal(await frame.locator('[data-play]').getAttribute('aria-pressed'), 'false');
    assert.equal(await frame.locator('[data-theme="tourism"]').getAttribute('aria-pressed'), 'true');
    const order = () => frame.locator('[data-theme-list] button').evaluateAll(list => list.map(button => button.dataset.theme));
    const originalOrder = await order();
    assert.equal(originalOrder.length, 12);
    if (!mobile) {
      await page.locator('[data-header-breadcrumb-list] [aria-current="page"]').filter({ hasText: 'Demo' }).waitFor();
      const rowHeight = await frame.locator('[data-theme="tourism"]').evaluate(button => button.getBoundingClientRect().height);
      assert.ok(rowHeight <= 32, 'All twelve theme rows should fit on desktop');
    }
    const geometry = await frame.locator('[data-map]').evaluate(canvas => ({
      width: canvas.getBoundingClientRect().width, height: canvas.getBoundingClientRect().height,
      overflow: document.documentElement.scrollWidth - innerWidth
    }));
    assert.ok(geometry.width > 200 && geometry.height >= 140 && geometry.overflow <= 1, JSON.stringify(geometry));
    await screenshot('explorer');

    await frame.locator('[data-match="strong"]').click();
    assert.match(await matches.innerText(), /45 of 88/);
    const picker = frame.locator('[data-open-themes]');
    if (mobile) { await picker.click(); await frame.getByRole('dialog').waitFor(); await screenshot('theme-picker'); }
    await frame.locator('[data-window="1"]').click();
    if (mobile && await frame.getByRole('dialog').isVisible()) await frame.locator('[data-close-themes]').click();
    assert.match(await matches.innerText(), /22 of 34/);
    await frame.locator('[data-match="all"]').click();
    assert.match(await matches.innerText(), /35 of 65/);
    await timeline.focus();
    await timeline.press('ArrowRight');
    assert.equal(await date.inputValue(), '2026-05-05');
    await frame.locator('[data-previous]').click();
    assert.equal(await date.inputValue(), '2026-05-04');
    if (mobile) await picker.click();
    await frame.locator('[data-theme="music"]').click();
    await page.waitForURL(/theme=music/);
    await page.reload();
    await selected.filter({ hasText: 'Music & notation' }).waitFor();
    assert.equal(await date.inputValue(), '2026-05-04');
    assert.equal(await frame.locator('[data-window="1"]').getAttribute('aria-pressed'), 'true');
    if (mobile) await picker.click();
    await frame.locator('[data-clear]').click();
    await selected.filter({ hasText: 'All themes' }).waitFor();

    const play = frame.locator('[data-play]');
    await play.click();
    await expect(date).not.toHaveValue('2026-05-04');
    if (mobile) await picker.click();
    await frame.locator('[data-theme="tourism"]').click();
    assert.equal(await play.getAttribute('aria-pressed'), 'true', 'Changing theme keeps playback running');
    await play.click();
    assert.ok((await date.inputValue()) > '2026-05-04', 'Playback advanced past the selected day');
    assert.deepEqual(await order(), originalOrder);
    await date.fill('2026-12-03');
    assert.equal(await frame.locator('[data-next]').isDisabled(), true);
    const firstDay = '2022-12-10';
    await date.fill(firstDay);
    assert.equal(await frame.locator('[data-previous]').isDisabled(), true);
    const firstPaintedDay = await play.evaluate(button => {
      // A browser frame can already be queued when the user presses Play.
      const queuedAt = performance.now() - 1;
      const requestFrame = window.requestAnimationFrame;
      let firstFrame;
      window.requestAnimationFrame = callback => { firstFrame = callback; return 0; };
      try {
        button.click();
      } finally {
        window.requestAnimationFrame = requestFrame;
      }
      firstFrame(queuedAt);
      return document.querySelector('[data-date]').value;
    });
    assert.ok(firstPaintedDay >= firstDay, 'The first playback frame stays within the archive');

    const data = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../demos/data/prompt-themes-daily.json'), 'utf8'));
    const quiet = new Date(Date.parse(data.start) + data.days.findIndex(rows => !rows.length) * 86400000).toISOString().slice(0, 10);
    await date.fill(quiet);
    await frame.locator('[data-empty]').waitFor();
    assert.doesNotMatch(await matches.innerText(), /NaN|Infinity|0\.0%/);

    const payloads = requests.filter(r => r.path.startsWith('/demos/data/'));
    assert.ok(payloads.length >= 1);
    assert.ok(payloads.every(r => r.path === '/demos/data/prompt-themes-daily.json' && r.method === 'GET'));
    assert.deepEqual([...external], []);
    assert.deepEqual(errors, []);
    await page.getByRole('link', { name: 'Back to Prompt Themes Over Time', exact: true }).click();
    await action.waitFor();
    console.log('Public story, explorer state, navigation, playback and aggregate requests passed at ' + viewport.width + 'px.');
  } finally { await context.close(); }
}

(async () => {
  const server = createLocalServer();
  let browser;
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.BROWSER_EXECUTABLE_PATH } : {}) });
    const base = 'http://127.0.0.1:' + server.address().port;
    await exercise(browser, base, false);
    await exercise(browser, base, true);
  } finally {
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
