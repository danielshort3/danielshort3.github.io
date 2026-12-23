'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');
const { startServer } = require('../status-coverage/static-server.cjs');

(async () => {
  const server = await startServer(path.resolve(__dirname, '../..'));
  const browser = await chromium.launch({ headless: true, args: ['--enable-gpu'] });
  try {
    for (const mobile of [false, true]) {
      const page = await browser.newPage({
        viewport: mobile ? { width: 390, height: 844 } : { width: 1280, height: 800 },
        serviceWorkers: 'block', isMobile: mobile, hasTouch: mobile
      });
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      await page.route('**/*', route => route.request().url().startsWith(server.base)
        ? route.continue() : route.abort());
      // Advance only the renderer's visible time. Hidden tabs and paused scenes do not accrue time.
      await page.addInitScript(() => {
        const frame = window.requestAnimationFrame.bind(window);
        window.offsetMs = 0;
        window.requestAnimationFrame = callback => frame(t => callback((window.fixedTime ?? t) + window.offsetMs));
      });
      const control = name => page.locator('#ocean-wave-' + name);
      const section = name => page.locator('.ocean-wave-more summary').filter({ hasText: name });
      const check = () => page.waitForFunction(() => document.querySelector('#ocean-wave-stage').dataset.oceanRenderer === 'webgl');
      await page.goto(server.base + '/games/ocean-wave-simulation?quality=low&utm_medium=test');
      await check();
      assert.match(await page.title(), /Ocean Wave Simulator/);
      assert.equal(new URL(page.url()).pathname, '/games/ocean-wave-simulation');
      if (await page.locator('#pcz-reject').isVisible()) await page.locator('#pcz-reject').click();
      await control('tides').click();
      assert.equal(await control('scene').inputValue(), 'cove');
      assert.equal(await control('tides').getAttribute('aria-expanded'), 'true');
      assert(await control('tide-panel').isVisible());
      const panelFits = () => control('tide-panel').evaluate(panel => {
        const box = panel.getBoundingClientRect();
        const stage = panel.closest('#ocean-wave-stage').getBoundingClientRect();
        return box.width > 0 && box.height > 0 && box.left >= stage.left && box.right <= stage.right
          && box.top >= stage.top && box.bottom <= stage.bottom + 1 && panel.scrollWidth <= panel.clientWidth;
      });
      assert(await panelFits());
      if (mobile) {
        assert.equal(await page.locator('.ocean-wave-hud').evaluate(el => getComputedStyle(el).backdropFilter), 'none');
        for (const [width, height] of [[844, 390], [320, 600], [390, 844]]) {
          await page.setViewportSize({ width, height });
          assert(await panelFits(), `The open panel must stay inside the stage at ${width}×${height}.`);
        }
      }
      await page.locator('[data-ocean-tide="0"]').click();
      assert.match(await control('tide-level').innerText(), /Low.*-0.90 m/);
      await control('tide-period').selectOption('60');
      await page.evaluate(() => { window.offsetMs += 30000; });
      await page.waitForFunction(() => document.querySelector('#ocean-wave-tide-phase').valueAsNumber > 45);
      await control('tide-phase').press('Home');
      assert.equal(await control('tide-period').inputValue(), '0');
      await page.locator('[data-ocean-tide="50"]').click();
      assert.match(await control('tide-level').innerText(), /High.*0.90 m/);
      await page.keyboard.press('Escape');
      assert(await control('tide-panel').isHidden());
      await page.waitForFunction(() => new URL(location.href).searchParams.get('tide') === '50.00');
      await control('settings-toggle').click();
      await section('Changing skies').click();
      // Keep slow software renderers from crossing a second light preset
      // while the browser scrolls the settings panel to the checkboxes.
      await page.evaluate(() => { window.fixedTime = performance.now(); });
      await control('day-cycle').check();
      await control('weather').check();
      await control('wildlife').check();
      await page.evaluate(() => { window.offsetMs += 55000; });
      await page.waitForFunction(() => document.querySelector('#ocean-wave-life').width > 300);
      await page.waitForFunction(() => document.querySelector('#ocean-wave-wind').valueAsNumber > 6);
      assert.equal(await page.locator('[data-ocean-preset="open-ocean-swell"]').getAttribute('aria-pressed'), 'true');
      await page.evaluate(() => { window.fixedTime = null; });
      await page.locator('[data-ocean-preset="dusk"]').click();
      assert.equal(await control('day-cycle').isChecked(), false);
      await control('wind').press('Home');
      assert.equal(await control('weather').isChecked(), false);
      await control('sky').selectOption('storm');
      await control('view').selectOption('dive');
      assert.equal(await control('stage').getAttribute('data-ocean-submerged'), 'true');
      assert(await control('float').isDisabled());
      await section('Favorite scenes').click();
      await control('favorite-name').fill('Still water');
      await control('save').click();
      assert.match(await control('favorite-message').innerText(), /Saved Still water/);
      assert.doesNotMatch(await page.evaluate(() => localStorage.getItem('ds-ocean-favorites-v1')), /utm_medium/);
      await control('reset').click();
      assert.equal(await control('tide-badge').textContent(), '0.00 m');
      await control('randomize').click();
      await control('restore').click();
      assert.equal(await control('tide-badge').textContent(), '+0.90 m');
      assert.equal(await control('wind').inputValue(), '0');
      assert.equal(await page.locator('[data-ocean-preset="dusk"]').getAttribute('aria-pressed'), 'true');
      assert.equal(await control('sky').inputValue(), 'storm');
      assert.equal(await control('view').inputValue(), 'dive');
      await page.waitForFunction(() => {
        const params = new URL(location.href).searchParams;
        return params.get('view') === 'dive' && params.get('sky') === 'storm' && Number(params.get('depth')) > 0;
      });
      await page.locator('[data-ocean-preset="moon"]').click();
      await control('hide').click();
      assert(await control('settings-toggle').isHidden());
      if (mobile) await control('canvas').tap();
      else await page.keyboard.press('Escape');
      await control('surface').click();
      assert.equal(await control('stage').getAttribute('data-ocean-submerged'), 'false');
      await control('settings-toggle').click();
      await control('view').selectOption('cinematic');
      await page.emulateMedia({ reducedMotion: 'reduce' });
      await page.waitForFunction(() => document.querySelector('#ocean-wave-life').hidden
        && document.querySelector('#ocean-wave-weather').disabled);
      assert(await control('weather').isDisabled());
      assert.equal(await control('view').inputValue(), 'surface');
      assert(await control('view').evaluate(menu => menu.querySelector('option[value="cinematic"]').disabled));
      await page.reload();
      await check();
      await control('tides').click();
      assert.equal(await control('tide-phase').inputValue(), '50');
      assert(await control('tide-period').isDisabled());
      await page.locator('[data-ocean-tide="0"]').click();
      await control('shore').click();
      assert(await control('tide-panel').isHidden());
      await control('scene').selectOption('ocean');
      assert.equal(await control('tide-badge').textContent(), '');
      await control('settings-toggle').click();
      await section('Favorite scenes').click();
      assert.match(await control('favorites').innerText(), /Still water/);
      await control('forget').click();
      await control('forget').click();
      assert(await control('favorites').isDisabled());
      assert.equal(await control('toggle').getAttribute('aria-pressed'), 'true');
      assert.deepEqual(errors, []);
      await page.close();
    }
    console.log('Ocean tides, shore view, cycles, wildlife, manual takeover, favorites and reduced motion passed.');
  } finally {
    await browser.close();
    await server.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
