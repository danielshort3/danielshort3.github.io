'use strict';

const assert = require('node:assert/strict');
const { withBrowser } = require('./chatbot-guided-start.browser.cjs');

withBrowser(async (browser, base) => {
  const context = await browser.newContext({ serviceWorkers: 'block' });
  try {
    const page = await context.newPage();
    let online = false;
    let postCount = 0;
    let release;
    const pending = new Promise(resolve => { release = resolve; });
    await context.route(base + '/api/chatbot', async route => {
      if (route.request().method() === 'GET') return route.fulfill({ json: { enabled: online } });
      postCount++;
      await pending;
      return route.fulfill({ json: { ok: true, answer: 'The published page describes the method.', sources: [] } });
    });
    await page.goto(base + '/ask-daniel-demo');
    const frame = page.frameLocator('iframe.project-demo-wrapper-iframe');
    const reconnect = frame.getByRole('button', { name: 'Reconnect' });
    await reconnect.waitFor();
    assert.equal(await frame.getByRole('link', { name: 'read about Daniel' }).getAttribute('href'), base + '/#about');
    online = true;
    await reconnect.click();
    const prompt = frame.getByRole('button', { name: 'How does the Nonogram Solver work?' });
    await prompt.click();
    const input = frame.locator('#site-chatbot-message');
    await frame.getByRole('button', { name: 'Stop response' }).waitFor();
    assert(await input.isDisabled());
    await frame.locator('form').evaluate(form => form.requestSubmit());
    await frame.getByText('Stopped before final answer.').waitFor();
    assert.equal(postCount, 1);
    release();
    await input.fill('Retry the question.');
    await input.press('Enter');
    await frame.getByText('The published page describes the method.').waitFor();
    assert.equal(postCount, 2);
    console.log('Ask Daniel reconnect, busy state, duplicate submit, cancellation and next request passed.');
  } finally {
    await context.close();
  }
}).catch(error => { console.error(error); process.exitCode = 1; });
