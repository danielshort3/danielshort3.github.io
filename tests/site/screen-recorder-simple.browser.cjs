/** Recorder workflow with synthetic canvas capture and the real browser encoder. */
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createLocalServer } = require('../../build/dev');

function installSyntheticCapture() {
  const test = window.__screenRecorderTest = { cancelNext: true, captureCalls: 0, microphoneCalls: 0, frames: 0, bytes: 0, streams: [], recorders: [], calls: {} };
  Object.defineProperty(navigator.mediaDevices, 'getDisplayMedia', { configurable: true, value: async () => {
    test.captureCalls += 1;
    if (test.cancelNext) {
      test.cancelNext = false;
      throw new DOMException('Synthetic capture permission canceled.', 'NotAllowedError');
    }
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 360;
    const ctx = canvas.getContext('2d');
    const stream = canvas.captureStream(20);
    test.streams.push(stream);
    const paint = () => {
      if (!stream.active) return;
      test.frames += 1;
      ctx.fillStyle = '#091f3b';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#087f8c';
      ctx.fillRect((test.frames * 6) % 560, 220, 80, 80);
      ctx.fillStyle = '#ffffff';
      ctx.font = '28px sans-serif';
      ctx.fillText('Synthetic recording test', 36, 90);
      ctx.font = '18px sans-serif';
      ctx.fillText('No screen or microphone was captured.', 36, 130);
      requestAnimationFrame(paint);
    };
    paint();
    return stream;
  } });
  Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { configurable: true, value: async () => {
    test.microphoneCalls += 1;
    throw new Error('This test must never request a real microphone.');
  } });
  Object.defineProperty(navigator.mediaDevices, 'enumerateDevices', { configurable: true, value: async () => [] });
  for (const method of ['start', 'pause', 'resume', 'stop']) {
    const original = MediaRecorder.prototype[method];
    MediaRecorder.prototype[method] = function (...args) {
      test.calls[method] = (test.calls[method] || 0) + 1;
      if (method === 'start' && test.failRetake) throw new Error('Synthetic start failure.');
      if (method === 'start' && !test.recorders.includes(this)) {
        test.recorders.push(this);
        this.addEventListener('dataavailable', event => { test.bytes += event.data?.size || 0; });
      }
      return original.apply(this, args);
    };
  }
}

async function checkStage(page, viewport, expected) {
  const control = key => page.locator(`[data-screenrec="${key}"]`);
  assert.equal(await control('grid').getAttribute('data-step'), expected);
  assert.equal(await control('preview-panel').isVisible(), expected !== 'choose');
  assert.equal(await control('start-record').isVisible(), expected === 'sharing');
  assert.equal(await control('pause-record').isVisible(), ['recording', 'paused'].includes(expected));
  assert.equal(await control('download-all').isVisible(), expected === 'export');
  assert.equal(await control('download-panel').isVisible(), expected === 'export');
  assert.equal(await control('welcome').isVisible(), expected === 'choose');
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), expected + ' should fit ' + viewport.width + 'px');
}

async function checkViewport({ browser, base, artifactDir }, viewport) {
  const name = viewport.width <= 320 ? 'mobile-narrow' : viewport.width < 600 ? 'mobile' : 'desktop';
  const context = await browser.newContext({ viewport, hasTouch: viewport.width < 600, reducedMotion: 'reduce', serviceWorkers: 'block', acceptDownloads: true });
  await context.addInitScript(installSyntheticCapture);
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  let stage = 'initial';
  const control = key => page.locator(`[data-screenrec="${key}"]`);
  try {
    await page.goto(base + '/tools/screen-recorder', { waitUntil: 'networkidle' });
    await control('start-capture').waitFor();
    assert(await control('support-notice').isHidden(), 'Supported browsers do not show a capability warning, including at narrow widths.');
    for (const key of ['audio-toggle', 'mic-toggle']) {
      const size = await control(key).evaluate(input => {
        const rect = input.getBoundingClientRect();
        return [rect.width, rect.height, input.closest('label').getBoundingClientRect().height];
      });
      assert.deepEqual(size.slice(0, 2), [40, 24], 'The switch track stays compact on touch screens.');
      assert(size[2] >= 44, 'The whole label remains a large touch target.');
    }
    const essential = page.locator('#pcz-reject');
    if (await essential.isVisible()) await essential.click();
    assert.equal(await page.locator('[data-screenrec="test-capture"], [data-screenrec="delay-record"], [data-screenrec="countdown"]').count(), 0, 'Removed test/countdown controls should not remain in the page');
    assert(await control('start-record').isDisabled(), 'Recording requires an active capture');
    assert(await control('download-all').isDisabled(), 'Download requires a completed clip');
    assert.equal(await page.evaluate(() => window.__screenRecorderTest.captureCalls), 0, 'Loading the tool must not start screen capture');
    assert(await control('audio-toggle').isVisible(), 'Common audio controls stay visible.');
    assert(await control('fps-select').isHidden(), 'Advanced video controls start collapsed.');
    await page.locator('.screenrec-controls .screenrec-more-options > summary').click();
    await control('fps-select').selectOption('30');
    assert(await control('format-options').isVisible(), 'Video and download settings are available together.');
    await page.locator('.screenrec-controls .screenrec-more-options > summary').click();
    assert.match(await control('settings-summary').textContent(), /30 fps/, 'Chosen settings survive closing the disclosure.');
    assert.equal(await page.evaluate(() => window.__screenRecorderTest.captureCalls), 0, 'Editing options must not start capture.');
    await control('start-capture').scrollIntoViewIfNeeded();
    await checkStage(page, viewport, 'choose');

    stage = 'permission cancellation';
    await control('start-capture').click();
    await page.waitForFunction(() => window.__screenRecorderTest.captureCalls === 1 && !document.querySelector('[data-screenrec="start-capture"]').disabled);
    assert.match(await control('status').innerText(), /cancel|blocked|denied|permission/i);
    assert(await control('start-record').isDisabled(), 'Permission cancellation must not enable recording');
    assert(await control('stop-capture').isDisabled(), 'Permission cancellation must not leave an active capture');
    assert(await control('support-notice').isHidden(), 'Cancelling sharing does not mark the browser unsupported.');
    assert(await control('controls-panel').isVisible(), 'Capture settings remain available after cancellation.');
    await checkStage(page, viewport, 'choose');

    stage = 'capture';
    await control('start-capture').click();
    await page.waitForFunction(() => {
      const video = document.querySelector('[data-screenrec="video"]');
      return video.srcObject instanceof MediaStream && video.videoWidth > 0 && !document.querySelector('[data-screenrec="start-record"]').disabled;
    });
    assert.equal(await page.evaluate(() => window.__screenRecorderTest.captureCalls), 2);
    await checkStage(page, viewport, 'sharing');
    await control('crop-toggle').click();
    await control('crop-presets-toggle').click();
    await page.getByRole('button', { name: '1:1 (1080x1080)' }).click();
    assert.equal(await control('crop-presets-label').innerText(), '1:1');
    await control('crop-toggle').click();
    assert(await control('crop-options').isHidden());
    await control('stage-title').scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(artifactDir, `screen-recorder-${name}-capture.png`) });

    stage = 'recording';
    await control('start-record').click();
    await page.waitForFunction(() => window.__screenRecorderTest.recorders.some(recorder => recorder.state === 'recording'));
    await page.waitForFunction(() => window.__screenRecorderTest.bytes > 0);
    assert(await control('start-record').isDisabled(), 'A second recording cannot start while recording');
    await checkStage(page, viewport, 'recording');

    stage = 'pause and resume';
    await control('pause-record').click();
    await page.waitForFunction(() => window.__screenRecorderTest.recorders.every(recorder => recorder.state === 'paused'));
    assert.match(await control('pause-record').innerText(), /Resume/i);
    const pausedTimer = await control('timer').innerText();
    await page.waitForTimeout(350);
    assert.equal(await control('timer').innerText(), pausedTimer, 'Pause freezes the recording timer');
    await checkStage(page, viewport, 'paused');
    await control('pause-record').click();
    await page.waitForFunction(() => window.__screenRecorderTest.recorders.every(recorder => recorder.state === 'recording'));
    assert.match(await control('pause-record').innerText(), /Pause/i);
    await checkStage(page, viewport, 'recording');

    stage = 'stop and download';
    await control('stop-record').click();
    await page.waitForFunction(() => !document.querySelector('[data-screenrec="download-all"]').disabled);
    assert(await control('pause-record').isDisabled(), 'Pause is disabled after finalizing');
    assert(await control('stop-record').isDisabled(), 'Stop recording is disabled after finalizing');
    assert(await control('download-items').isHidden(), 'Format details start collapsed.');
    await control('download-panel').locator('summary').click();
    assert(await control('download-items').getByRole('link').first().isVisible());
    assert((await control('download-items').innerText()).trim().length > 0, 'Completed download shows its format and size');
    const session = await page.evaluate(() => {
      const payload = {};
      document.dispatchEvent(new CustomEvent('tools:session-capture', { detail: { toolId: 'screen-recorder', payload } }));
      document.dispatchEvent(new CustomEvent('tools:session-applied', { detail: { toolId: 'screen-recorder' } }));
      return payload;
    });
    assert.match(session.outputSummary, /^Recorded/);
    assert.equal(session.inputs.FPS, '30 fps');
    assert(await control('preview-panel').isVisible(), 'Applying settings retains an existing clip preview.');
    assert(await control('download-all').isEnabled(), 'Applying settings retains the existing download.');
    await checkStage(page, viewport, 'export');
    assert(await control('sharing-status').isVisible(), 'The live source is disclosed beside the completed clip.');
    assert.match(await control('sharing-status').innerText(), /sharing active/i);
    assert(await control('stop-capture').isVisible(), 'Stopping sharing does not require opening a disclosure.');
    const downloadEvent = page.waitForEvent('download');
    await control('download-all').click();
    const download = await downloadEvent;
    assert.match(download.suggestedFilename(), /\.(?:webm|mp4|mkv|zip)$/i, 'Download has a recording format filename');
    assert.equal(await download.failure(), null);
    const downloadedFile = await download.path();
    assert(fs.statSync(downloadedFile).size > 100, 'The real encoder must produce a nonempty downloadable recording');
    await control('download-panel').scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(artifactDir, `screen-recorder-${name}-download.png`) });
    stage = 'failed retake';
    const originalUrl = await control('download-items').getByRole('link').first().getAttribute('href');
    await control('record-again').click();
    await checkStage(page, viewport, 'sharing');
    assert(await control('retake-budget').isVisible(), 'Retakes show the remaining space');
    page.once('dialog', dialog => dialog.dismiss());
    await control('discard-clip').click();
    assert(await control('preview-clip').isVisible(), 'Cancelling discard keeps the previous clip');
    await page.evaluate(() => { window.__screenRecorderTest.failRetake = true; });
    await control('start-record').click();
    await page.waitForFunction(() => document.querySelector('[data-screenrec="status"]').textContent.includes('Recording failed'));
    await control('preview-clip').click();
    await checkStage(page, viewport, 'export');
    assert.equal(await control('download-items').getByRole('link').first().getAttribute('href'), originalUrl);
    assert(await page.evaluate(async url => (await (await fetch(url)).blob()).size > 100, originalUrl),
      'A failed retake leaves the prior download usable.');
    await control('stop-capture').click();
    await page.waitForFunction(() => window.__screenRecorderTest.streams.every(stream => stream.getTracks().every(track => track.readyState === 'ended')));
    assert(await control('sharing').isHidden());
    assert(await control('download-all').isEnabled(), 'Ending capture retains the download.');
    await control('video').evaluate(async video => {
      video.muted = true;
      await video.play();
    });
    await page.waitForFunction(() => document.querySelector('[data-screenrec="video"]').currentTime > 0);
    await checkStage(page, viewport, 'export');
    const capture = await page.evaluate(() => ({ microphoneCalls: window.__screenRecorderTest.microphoneCalls, calls: window.__screenRecorderTest.calls }));
    assert.equal(capture.microphoneCalls, 0, 'No microphone was requested');
    for (const method of ['start', 'pause', 'resume', 'stop']) assert(capture.calls[method] >= 1, `The real MediaRecorder.${method} path was exercised`);
    stage = 'explicit discard';
    await control('record-again').click();
    await control('start-capture').click();
    await control('discard-clip').waitFor();
    page.once('dialog', dialog => dialog.accept());
    await control('discard-clip').click();
    assert(await control('preview-clip').isHidden() && await control('retake').isHidden());
    assert.equal(await control('download-items').getByRole('link').count(), 0);
    assert(await control('start-record').isEnabled(), 'Discard leaves the shared source ready');
    await control('stop-capture').click();
    await checkStage(page, viewport, 'choose');
    assert.deepEqual(errors, [], 'Recorder interactions should not produce page errors');
    console.log(`Simple recorder passed: ${name}, canceled permission, synthetic capture, real recording/pause/resume/stop/download, track cleanup.`);
  } catch (error) {
    const screenshot = path.join(artifactDir, `screen-recorder-${name}-failure.png`);
    await page.screenshot({ path: screenshot }).catch(() => {});
    error.message = `${name} ${stage}: ${error.message} (screenshot: ${screenshot})`;
    throw error;
  } finally {
    await context.close();
  }
}

async function checkUnavailable({ browser, base, artifactDir }, viewport, missingApi) {
  const context = await browser.newContext({ viewport, reducedMotion: 'reduce', serviceWorkers: 'block' });
  await context.addInitScript(api => {
    window.__screenRecorderSupportTest = { captureRequests: 0, microphoneRequests: 0 };
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { configurable: true, value: async () => {
      window.__screenRecorderSupportTest.microphoneRequests += 1;
      throw new Error('Unsupported capture must not request microphone access.');
    } });
    Object.defineProperty(navigator.mediaDevices, 'getDisplayMedia', { configurable: true, value: api === 'capture' ? undefined : async () => {
      window.__screenRecorderSupportTest.captureRequests += 1;
      throw new Error('Unsupported capture must not request screen access.');
    } });
    if (api === 'recorder') Object.defineProperty(window, 'MediaRecorder', { configurable: true, value: undefined });
  }, missingApi);
  await context.route('**/api/tools/**', route => route.fulfill({ status: 200, contentType: 'application/json', body: '{"authenticated":false}' }));
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  const label = `${missingApi}-${viewport.width}`;
  try {
    await page.goto(base + '/tools/screen-recorder', { waitUntil: 'networkidle' });
    assert.equal(new URL(page.url()).pathname, '/tools/screen-recorder');
    assert.match(await page.title(), /^Screen Recorder/);
    const essential = page.locator('#pcz-reject');
    if (await essential.isVisible()) await essential.click();
    await page.evaluate(() => document.fonts.ready);
    const notice = page.locator('[data-screenrec="support-notice"]');
    assert(await notice.isVisible(), `${label}: a missing API immediately explains support.`);
    assert.match(await notice.innerText(), /Screen capture is unavailable here/);
    assert.match(await notice.innerText(), missingApi === 'capture' ? /does not provide screen sharing/ : /does not provide video recording/);
    for (const key of ['controls-panel', 'preview-panel', 'start-capture', 'start-record', 'download-all']) {
      assert(await page.locator(`[data-screenrec="${key}"]`).isHidden(), `${label}: inapplicable ${key} controls are hidden.`);
    }
    const layout = await notice.evaluate(node => {
      const rect = node.getBoundingClientRect();
      const hero = document.querySelector('.personal-tool-header').getBoundingClientRect();
      return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom, heroBottom: hero.bottom, overflow: document.documentElement.scrollWidth - innerWidth };
    });
    assert(layout.left >= 0 && layout.right <= viewport.width + 1 && layout.overflow <= 1, `${label}: the support notice fits without horizontal clipping.`);
    assert(layout.top >= layout.heroBottom && layout.top - layout.heroBottom <= 40, `${label}: the notice immediately follows the hero.`);
    assert(layout.bottom < viewport.height, `${label}: the explanation is visible in the first viewport.`);
    await page.screenshot({ path: path.join(artifactDir, `screen-recorder-unsupported-${label}.png`) });
    const payload = await page.evaluate(() => {
      document.querySelector('[data-screenrec="fps-select"]').value = '60';
      document.dispatchEvent(new CustomEvent('tools:session-applied', { detail: { toolId: 'screen-recorder' } }));
      const payload = {};
      document.dispatchEvent(new CustomEvent('tools:session-capture', { detail: { toolId: 'screen-recorder', payload } }));
      return payload;
    });
    assert.equal(payload.inputs.FPS, '60 fps', 'Restored settings remain serializable.');
    assert.equal(payload.outputSummary, 'No clip yet');
    assert(await page.locator('[data-screenrec="grid"]').isHidden(), 'Session restoration does not reveal inapplicable controls.');
    assert.deepEqual(await page.evaluate(() => window.__screenRecorderSupportTest), { captureRequests: 0, microphoneRequests: 0 });
    assert.deepEqual(errors, [], `${label}: unsupported state does not produce runtime or console errors.`);
    console.log(`Recorder support passed: missing ${missingApi}, ${viewport.width}px, immediate notice, hidden capture controls, restored settings.`);
  } finally {
    await context.close();
  }
}

async function runScreenRecorderSimpleChecks(options) {
  fs.mkdirSync(options.artifactDir, { recursive: true });
  for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }, { width: 320, height: 740 }]) {
    for (const missingApi of ['capture', 'recorder']) await checkUnavailable(options, viewport, missingApi);
    await checkViewport(options, viewport);
  }
}

module.exports = runScreenRecorderSimpleChecks;

if (require.main === module) (async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'screen-recorder-browser-env-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.BROWSER_EXECUTABLE_PATH } : {}) });
    await runScreenRecorderSimpleChecks({ browser, base: `http://127.0.0.1:${server.address().port}`, artifactDir: process.env.BROWSER_ARTIFACT_DIR || path.join(os.tmpdir(), 'site-browser-screen-recorder') });
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
