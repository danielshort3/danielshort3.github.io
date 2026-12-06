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
      reply: { id: 'reply', parent: 'question', children: [], message: message('assistant', passage) }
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
  const settings = { TOOLS_SESSION_SECRETS: randomBytes(32).toString('hex'), TOOLS_ADMIN_GROUPS: fixtureGroup, TOOLS_ADMIN_EMAILS: '' };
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
    for (const [role, code] of [['guest', 401], ['member', 403], ['admin', 200]]) {
      if (role !== 'guest') await setIdentity(role);
      const response = await page.goto(url, { waitUntil: 'domcontentloaded' });
      assert.equal(response.status(), code);
      assert.match(response.headers()['cache-control'], /no-store/i);
      if (code !== 200) await expect(page.locator('#pick')).toHaveCount(0);
    }

    await page.waitForLoadState('load');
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
    const [choose] = await Promise.all([page.waitForEvent('filechooser'), page.locator('#choose').click()]);
    await choose.setFiles({ name: 'trail-guide-status.zip', mimeType: 'application/zip', buffer: sampleArchive() });
    await page.locator('#chatsTab').click();
    await page.locator('#list').getByRole('button', { name: new RegExp(title) }).click();
    const reply = page.locator('#detail .turn[data-role="assistant"]').filter({ hasText: passage });
    await expect(reply).toContainText(passage);
    await reply.hover();
    await reply.getByRole('button', { name: 'Save passage', exact: true }).click();
    await expect(reply.getByRole('button', { name: 'Remove saved passage' })).toHaveAttribute('aria-pressed', 'true');

    await page.locator('#filesTab').click();
    await page.locator('#list').getByRole('button', { name: /Packing list\.txt/ }).click();
    await expect(page.locator('#browseHeading')).toHaveText(filename);
    await page.locator('#savedTab').click();
    await page.locator('#collectionPanel').getByRole('button', { name: new RegExp(passage) }).click();
    await expect(page.locator('#browseHeading')).toHaveText(title);
    await expect(reply.getByRole('button', { name: 'Remove saved passage' })).toHaveAttribute('aria-pressed', 'true');
    assert.equal(unexpectedTransfers, 0);
    return { status: 'pass', reason: 'Guests and members were denied. A fixture admin opened a local ZIP and reopened its bookmarked conversation passage.' };
  } finally {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
};

