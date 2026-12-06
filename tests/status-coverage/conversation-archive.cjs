'use strict';

const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
const path = require('node:path');
const { expect } = require('@playwright/test');
const { zipSync, strToU8 } = require('../../js/vendor/fflate/fflate.min.js');

const title = 'Printing a trail guide';
const passage = 'The blue loop fits on the folded sheet.';
const filename = 'Packing list.txt';

function sampleArchive() {
  const message = (role, text) => ({ author: { role }, content: { content_type: 'text', parts: [text] } });
  const conversation = {
    id: 'status-trail-guide', title, current_node: 'reply', create_time: 1700000000,
    mapping: {
      question: { id: 'question', parent: null, children: ['reply'], message: message('user', 'Which loop fits on one sheet?') },
      reply: { id: 'reply', parent: 'question', children: [], message: message('assistant',
        passage + '\n\n' + 'Keep the trail markers visible after folding the map. '.repeat(100)) }
    }
  };
  return Buffer.from(zipSync({
    'conversations.json': strToU8(JSON.stringify([conversation])),
    [filename]: strToU8('Pack a spare pencil.')
  }));
}

module.exports = async function checkArchive({ context, page, base, item, siteRoot }) {
  const url = base + item.route;
  const { COOKIE_NAME, createSessionFromClaims } = require(path.resolve(siteRoot, 'api/_lib/tools-auth-session.js'));
  const fixtureGroup = 'archive-status-admin';
  const fixtureUrl = 'https://archivefixture.lambda-url.us-east-2.on.aws/';
  const settings = { TOOLS_SESSION_SECRETS: randomBytes(32).toString('hex'), TOOLS_ADMIN_GROUPS: fixtureGroup, TOOLS_ADMIN_EMAILS: '', ARCHIVE_READER_FUNCTION_URL: fixtureUrl };
  const previous = Object.fromEntries(Object.keys(settings).map(key => [key, process.env[key]]));
  Object.assign(process.env, settings);
  async function setIdentity(role) {
    const { value } = createSessionFromClaims({ sub: 'status-' + role, 'cognito:groups': role === 'admin' ? [fixtureGroup] : [] });
    await context.addCookies([{
      name: COOKIE_NAME, value, domain: new URL(base).hostname, path: '/',
      secure: true, httpOnly: true, sameSite: 'Strict'
    }]);
  }
  try {
    const preparationRequests = [];
    const cloudRequests = [];
    let offline = true;
    await page.route(base + '/api/tools/conversation-archive/cloud/session', async route => {
      preparationRequests.push([route.request().method(), route.request().postData()]);
      if (offline) return route.fulfill({ status: 503, json: { error: 'Offline fixture' } });
      return route.fulfill({ json: { url: fixtureUrl, region: 'us-east-2', credentials: {
        accessKeyId: 'fixture', secretAccessKey: 'fixture', sessionToken: 'fixture',
        expiration: new Date(Date.now() + 900000).toISOString()
      } } });
    });
    for (const [role, code] of [['guest', 401], ['member', 403], ['admin', 200]]) {
      if (role !== 'guest') await setIdentity(role);
      const response = await page.goto(url, { waitUntil: 'domcontentloaded' });
      assert.equal(response.status(), code);
      assert.match(response.headers()['cache-control'], /no-store/i);
      if (code !== 200) {
        await expect(page.locator('iframe')).toHaveCount(0);
        const embedded = await page.evaluate(async () => {
          const response = await fetch('/api/tools/conversation-archive', { credentials: 'same-origin' });
          return { status: response.status, text: await response.text() };
        });
        assert.equal(embedded.status, code);
        assert.doesNotMatch(embedded.text, /id="pick"|id="appShell"/);
        assert.equal(preparationRequests.length, 0);
      }
    }

    await page.waitForLoadState('load');
    await expect(page.getByRole('navigation', { name: 'Site header', exact: true })).toBeVisible();
    const panel = page.locator('[data-site-persistent-shell][data-active-panel="tools"]');
    await expect(panel.locator('[data-site-tab="tools"].is-active')).toBeVisible();
    await expect(panel.getByRole('heading', { name: 'Conversation archive', exact: true })).toBeVisible();
    await expect(panel.getByRole('link', { name: 'Back to tool library' })).toHaveAttribute('href', '/tools');
    await expect(panel.locator('[data-site-frame-viewport]').getByTitle('Conversation archive reader')).toBeVisible();
    const reader = page.frameLocator('#archive-reader');
    const titleHeader = panel.locator('[data-personal-tool-header]');
    const titleTop = (await titleHeader.boundingBox()).y;
    const viewport = panel.locator('[data-site-frame-viewport]');
    await viewport.hover({ position: { x: 30, y: 30 } });
    await page.mouse.wheel(0, 400);
    await expect.poll(async () => titleTop - (await titleHeader.boundingBox()).y).toBeGreaterThan(80);
    const badge = reader.locator('#cloudEntry .aws-status-badge');
    await expect(badge).toHaveText('AWS · Reconnect');
    await expect(badge).toBeEnabled();
    assert.deepEqual(preparationRequests, [['POST', '{}']]);
    // Hold the signed response so a local file is selected while AWS is still starting.
    let releaseWarmup;
    const pendingWarmup = new Promise(resolve => { releaseWarmup = resolve; });
    const headers = { 'Access-Control-Allow-Origin': base, 'Access-Control-Allow-Headers': '*', 'Access-Control-Allow-Methods': 'POST' };
    await page.route(fixtureUrl, async route => {
      if (route.request().method() === 'OPTIONS') return route.fulfill({ status: 200, headers });
      cloudRequests.push(route.request().postDataJSON());
      await pendingWarmup;
      return route.fulfill({ headers, json: { ready: true } });
    });
    offline = false;
    await badge.click();
    await expect.poll(() => cloudRequests).toEqual([{ action: 'warmup' }]);
    await reader.locator('#cloudOpen').click();
    await expect(badge).toHaveText('AWS · Connecting');
    await expect(badge).toBeDisabled();
    await expect(reader.locator('#choose')).toBeEnabled();
    let unexpectedTransfers = 0;
    page.on('request', request => {
      const target = new URL(request.url());
      if (['blob:', 'data:'].includes(target.protocol)) return;
      const sessionCheck = target.origin === base && target.pathname === '/api/tools/conversation-archive' &&
        !target.search && request.method() === 'HEAD' && !request.postDataBuffer();
      if (!sessionCheck) {
        unexpectedTransfers++;
      }
    });
    const [choose] = await Promise.all([page.waitForEvent('filechooser'), reader.locator('#choose').click()]);
    await choose.setFiles({ name: 'trail-guide-status.zip', mimeType: 'application/zip', buffer: sampleArchive() });
    await reader.locator('#chatsTab').click();
    await expect(reader.locator('.archiveHead .aws-status-badge')).toBeHidden();
    await reader.locator('#list').getByRole('button', { name: new RegExp(title) }).click();
    const reply = reader.locator('#detail .turn[data-role="assistant"]').filter({ hasText: passage });
    await expect(reply).toContainText(passage);
    releaseWarmup();
    await reply.hover();
    await reply.getByRole('button', { name: 'Save passage', exact: true }).click();
    await expect(reply.getByRole('button', { name: 'Remove saved passage' })).toHaveAttribute('aria-pressed', 'true');

    await reader.locator('#filesTab').click();
    await reader.locator('#list').getByRole('button', { name: /Packing list\.txt/ }).click();
    await expect(reader.locator('#browseHeading')).toHaveText(filename);
    await reader.locator('#savedTab').click();
    await reader.locator('#collectionPanel').getByRole('button', { name: new RegExp(passage) }).click();
    await expect(reader.locator('#browseHeading')).toHaveText(title);
    await expect(reply.getByRole('button', { name: 'Remove saved passage' })).toHaveAttribute('aria-pressed', 'true');
    await reader.locator('#filesTab').click();
    await page.evaluate(() => { location.hash = 'conversation=status-trail-guide&message=reply'; });
    await expect(reader.locator('#browseHeading')).toHaveText(title);
    await expect(reply).toContainText(passage);
    await expect(page).toHaveURL(url);
    await page.setViewportSize({ width: 390, height: 760 });
    const article = reader.locator('#detail');
    await article.evaluate(node => { node.scrollTop = 0; });
    await article.hover({ position: { x: 48, y: 60 } });
    await page.mouse.wheel(0, 360);
    await expect(page.locator('body')).toHaveClass(/is-mobile-chrome-hidden/);
    await page.mouse.wheel(0, -360);
    await expect(page.locator('body')).not.toHaveClass(/is-mobile-chrome-hidden/);
    await reader.locator('#drawerToggle').click();
    await reader.locator('#filesTab').click();
    await reader.locator('#browseOptions summary').click();
    await expect(reader.locator('#browseOptions')).toHaveAttribute('open', '');
    await reader.locator('#list button.row').first().click();
    const firstFile = await reader.locator('#browseHeading').innerText();
    await reader.getByRole('button', { name: 'Next item', exact: false }).click();
    await expect(reader.locator('#browseHeading')).not.toHaveText(firstFile);
    assert.equal(unexpectedTransfers, 0);
    assert.deepEqual(preparationRequests, [['POST', '{}'], ['POST', '{}']]);
    assert.deepEqual(cloudRequests, [{ action: 'warmup' }]);
    await setIdentity('member');
    await reader.locator('body').evaluate(body => body.ownerDocument.defaultView.dispatchEvent(new Event('focus')));
    await expect(page.locator('#sign-in')).toHaveText('Switch account');
    await expect(page.locator('iframe')).toHaveCount(0);
    return { status: 'pass', reason: 'An administrator opened a ZIP and a saved passage in the Tools panel. The archive denied guests and members, including after a role change.' };
  } finally {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
};

