'use strict';

const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../..');
const output = path.join(os.tmpdir(), 'opencode-mobile-design-qa');
const localModel = { id: 'fixture-local', providerID: 'strata' };
const cloudModel = { id: 'fixture-gpt', providerID: 'openai' };
const directory = 'C:/Projects/website';
const sessions = new Map();
const replies = new Map();
const requests = [];
const sockets = new Set();
const events = new Set();
let failPrompt = false;
let permissions = [];
let forms = [];
let modelStatus = { state: 'unloaded', stage: null, step: 0, steps: 4, elapsedSeconds: null };
let modelStatusCode = 200;
let strataAvailable = true;
let launchNumber = 1;
let websiteSession = { launchID: 'fixture_website_launch_1', sessionID: 'ses_website_launch_1' };

function makeSession(id, model = localModel) {
  const session = { id, title: 'Review the website', location: { directory }, model,
    time: { created: 1, idle: 2 } };
  sessions.set(id, session);
  replies.set(id, []);
  return session;
}
makeSession('ses_history');
makeSession(websiteSession.sessionID);
replies.set('ses_history', [{ id: 'history-latest', type: 'assistant', model: localModel,
  time: { created: 10 }, content: [{ type: 'text', text: 'Saved conversation from the isolated test.' }] }]);

function update(id) {
  for (const response of events) response.write('data: ' + JSON.stringify({ data: { sessionID: id } }) + '\n\n');
}
function nextLaunch() {
  launchNumber++;
  websiteSession = { launchID: 'fixture_website_launch_' + launchNumber, sessionID: 'ses_website_launch_' + launchNumber };
  makeSession(websiteSession.sessionID);
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost');
    const asset = url.pathname.replace('/website-chat/', '') || 'index.html';
    if (url.pathname.startsWith('/website-chat/') && ['index.html', 'app.js', 'render.js', 'styles.css', 'Inter-Latin.woff2'].includes(asset)) {
      const file = asset === 'Inter-Latin.woff2' ? path.join(root, 'css/fonts', asset)
        : path.join(root, 'scripts/opencode-remote/mobile', asset);
      const type = asset.endsWith('.js') ? 'application/javascript' : asset.endsWith('.css') ? 'text/css'
        : asset.endsWith('.woff2') ? 'font/woff2' : 'text/html';
      res.writeHead(200, { 'Content-Type': type });
      return res.end(await fs.readFile(file));
    }
    if (url.pathname === '/api/event') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write(': local test fixture\n\n');
      events.add(res);
      res.on('close', () => events.delete(res));
      return;
    }
    let body;
    if (req.method === 'POST') {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
    }
    requests.push({ method: req.method, path: url.pathname, query: Object.fromEntries(url.searchParams), body });
    let result;
    if (url.pathname === '/website-start') {
      assert.ok(sessions.has(url.searchParams.get('sessionID')), 'Full workspace keeps the current chat');
      res.writeHead(200, { 'Content-Type': 'text/html' });
      return res.end('<!doctype html><title>Full workspace fixture</title><p>Current chat workspace</p>');
    } else if (url.pathname === '/website-session') {
      result = websiteSession;
    } else if (url.pathname === '/website-model-status') {
      res.writeHead(modelStatusCode, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify(modelStatus));
    } else if (url.pathname === '/api/model') {
      result = { data: [...(strataAvailable ? [{ ...localModel, name: 'Strata', enabled: true }] : []),
        { ...cloudModel, name: 'Connected GPT model', enabled: true }], location: { directory } };
    } else if (url.pathname === '/api/project') {
      result = [{ canonical: directory, name: 'Personal website' },
        { canonical: 'C:/Projects/transcriber', name: 'File transcriber' }];
    } else if (url.pathname === '/api/session') {
      result = req.method === 'POST' ? { data: makeSession(body.id, body.model) } : { data: [...sessions.values()] };
    } else if (url.pathname === '/api/fs/list') {
      result = url.searchParams.get('path') === 'src'
        ? { data: [{ path: 'src/app.js', type: 'file' }] }
        : { data: [{ path: 'src\\', type: 'directory' }, { path: 'README.md', type: 'file' }] };
    } else if (url.pathname.startsWith('/api/fs/read/')) {
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      return res.end('# Website\n\nProject documentation for the isolated layout check.');
    } else if (url.pathname.startsWith('/api/session/')) {
      const [, , , id, action] = url.pathname.split('/');
      const session = sessions.get(id);
      assert.ok(session, 'Request must refer to a fixture session');
      if (action === 'model') {
        session.model = body.model;
        result = { data: session };
      } else if (action === 'prompt') {
        if (failPrompt) {
          failPrompt = false;
          res.writeHead(503, { 'Content-Type': 'application/json' });
          return res.end(JSON.stringify({ error: 'Fixture connection interrupted. Try again.' }));
        }
        const messages = replies.get(id);
        if (!messages.some(message => message.id === body.id)) {
          messages.push({ id: body.id, type: 'user', text: body.text, files: body.files,
            time: { created: Date.now() } },
          { id: body.id + '-reply', type: 'assistant', model: session.model, time: { created: Date.now() + 1 },
            content: [{ type: 'text', text: 'The website contains a tools library and a shared account system.\n\n### Starting point\nReview the navigation and page styles.\n\n```javascript\nconst page = "tools";\n```' }] });
        }
        result = { data: session };
        update(id);
      } else if (action === 'message') {
        assert.ok(!url.searchParams.has('cursor') || !url.searchParams.has('order'), 'Cursor and order cannot be combined');
        result = url.searchParams.has('cursor')
          ? { data: [{ id: 'history-older', type: 'user', text: 'An earlier saved message.', time: { created: 3 } }], cursor: { next: null } }
          : { data: [...replies.get(id)].reverse(), cursor: { next: id === 'ses_history' ? 'fixture-older' : null } };
      } else if (action === 'permission') {
        if (req.method === 'POST') { permissions = []; update(id); }
        result = { data: permissions };
      } else if (action === 'form') {
        if (req.method === 'POST' || req.method === 'DELETE') { forms = []; update(id); }
        result = { data: forms };
      } else if (action === 'diff') {
        result = { data: [{ file: 'README.md', additions: 1, deletions: 0, patch: '+ Test-only documentation line', more: false }] };
      } else result = { data: session };
    } else if (url.pathname === '/favicon.ico') {
      res.writeHead(204);
      return res.end();
    } else {
      res.writeHead(404);
      return res.end('Unknown fixture route');
    }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(result));
  } catch (error) {
    res.writeHead(500, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: error.message }));
  }
});
server.on('connection', socket => {
  sockets.add(socket);
  socket.on('close', () => sockets.delete(socket));
});

async function screenshot(page, name) {
  await page.screenshot({ path: path.join(output, name + '.png') });
}

async function layout(page, width, height) {
  await page.setViewportSize({ width, height });
  await page.locator('#prompt-input').focus();
  const measured = await page.evaluate(() => {
    const composer = document.getElementById('composer-form').getBoundingClientRect();
    const conversation = document.getElementById('conversation').getBoundingClientRect();
    return { overflow: document.documentElement.scrollWidth - innerWidth,
      bottom: composer.bottom, conversationHeight: conversation.height };
  });
  assert.equal(measured.overflow, 0, 'The mobile page must not scroll horizontally');
  assert.ok(measured.bottom <= height, 'The composer must remain in the viewport');
  assert.ok(measured.conversationHeight >= 50, 'Messages need usable space above the composer');
  await screenshot(page, 'mobile-' + width + 'x' + height);
}

async function check() {
  await fs.mkdir(output, { recursive: true });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const browser = await chromium.launch({ headless: true });
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => {
      if (!['error', 'warning'].includes(message.type())) return;
      // The isolated client runs top-level on loopback, without the production parent frame.
      if (message.text().includes("The target origin provided ('https://www.danielshort.me')") &&
        message.text().includes("recipient window's origin ('" + base + "')")) return;
      // This fixture intentionally exercises failed prompt and model-status requests.
      if (/Failed to load resource/.test(message.text()) &&
        /\/(?:website-model-status|api\/session\/[^/]+\/prompt)$/.test(message.location().url)) return;
      errors.push(message.text());
    });
    const base = 'http://127.0.0.1:' + server.address().port;
    await page.addInitScript(() => {
      if (sessionStorage.getItem('fixture-seeded')) return;
      sessionStorage.setItem('fixture-seeded', 'true');
      sessionStorage.setItem('opencode-mobile-launch', 'previous_website_launch');
      sessionStorage.setItem('opencode-mobile-session', 'ses_history');
    });
    await page.goto(base + '/website-chat/');
    await page.getByText('Home PC · Connected', { exact: true }).waitFor();
    assert.equal(page.url(), base + '/website-chat/');
    assert.equal(await page.title(), 'OpenCode chat');
    await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, websiteSession.sessionID);
    assert.equal(await page.locator('#messages .message').count(), 0, 'a genuine new login never restores an old conversation');
    assert.equal(await page.locator('#empty-state').isVisible(), true, 'the new server-created chat starts blank');
    assert.equal(await page.locator('#history-button, #history-dialog').count(), 0, 'older chats have no mobile browser control');
    assert.equal(await page.locator('#project-name').innerText(), 'website');
    assert.equal(await page.locator('#project-button, #project-dialog, #workspace-change-project').count(), 0,
      'the current workspace label has no project selector');
    assert.equal(await page.getByText('File transcriber', { exact: true }).count(), 0);
    assert(!requests.some(request => request.path === '/api/project'), 'a new login never requests the global project list');
    assert(!requests.some(request => request.path.startsWith('/api/session/ses_history')), 'old selection is never read on a new login');
    assert.equal(await page.locator('#model-name').textContent(), 'Strata');
    await page.getByText('Loads on your next message · Runs on your PC', { exact: true }).waitFor();
    assert.equal(await page.locator('#model-loading').isVisible(), false);
    assert.equal(await page.locator('#header-end-session-button').isVisible(), true);
    modelStatus = { state: 'loading', stage: 'weights', step: 2, steps: 4, elapsedSeconds: 7 };
    await page.getByText('Reading model weights · Step 2 of 4', { exact: true }).waitFor();
    assert.equal(await page.locator('#model-loading-time').textContent(), '0:07');
    assert.equal(await page.locator('#model-loading-bar .is-complete').count(), 1);
    assert.equal(await page.locator('#model-loading-bar .is-current').count(), 1);
    assert.equal(await page.locator('#model-loading-bar').getAttribute('aria-valuenow'), null, 'Loading stages must not claim a percentage');
    await screenshot(page, 'mobile-strata-loading');
    await layout(page, 320, 568);
    await layout(page, 390, 844);
    await page.locator('#model-button').click();
    await screenshot(page, 'mobile-models');
    assert.equal(await page.getByRole('button', { name: /Connected GPT model/ }).count(), 0, 'cloud models are never offered');
    assert.equal(await page.locator('#model-list button').count(), 1);
    await page.locator('#model-list button').first().click();
    assert.equal(await page.locator('#model-loading').isVisible(), true, 'Strata selection retains its local loading progress');
    await page.locator('#new-chat-button').click();
    assert.equal(await page.locator('#model-name').textContent(), 'Strata');
    assert.equal(await page.locator('#project-name').innerText(), 'website');
    modelStatus = { state: 'loading', stage: 'cache', step: 4, steps: 4, elapsedSeconds: 19 };
    await page.getByText('Preparing GPU cache · Step 4 of 4', { exact: true }).waitFor();
    assert.equal(await page.locator('#model-loading-bar .is-complete').count(), 3);
    modelStatus = { state: 'ready', stage: 'ready', step: 4, steps: 4, elapsedSeconds: null };
    await page.getByText('Strata ready · Runs on your PC', { exact: true }).waitFor();
    assert.equal(await page.locator('#model-loading').isVisible(), false);
    modelStatusCode = 503;
    await page.getByText('Loading status unavailable · Runs on your PC', { exact: true }).waitFor();
    assert.equal(await page.locator('#error-banner').isVisible(), false, 'Monitoring failure must not become a prompt error');
    modelStatusCode = 200;
    modelStatus = { state: 'ready', stage: 'ready', step: 4, steps: 4, elapsedSeconds: null };

    await page.locator('#prompt-input').fill('Summarize this project.');
    await page.locator('#attachment-input').setInputFiles({ name: 'notes.md', mimeType: 'text/markdown', buffer: Buffer.from('Fixture project note.') });
    await page.locator('#attachments').waitFor();
    await page.locator('#send-button').click();
    await page.locator('.is-assistant').waitFor();
    assert.equal(requests.find(request => request.path === '/api/session' && request.method === 'POST').body.model.providerID, 'strata');
    assert.equal(requests.find(request => request.path === '/api/session' && request.method === 'POST').body.location.directory, directory,
      'new chat stays in the current workspace');
    assert.equal(requests.find(request => request.path.endsWith('/prompt')).body.files[0].name, 'notes.md');
    const firstChat = await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
    await page.reload();
    await page.locator('.is-assistant').waitFor();
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), firstChat,
      'a reload inside the same website login restores only its current chat');
    await screenshot(page, 'mobile-conversation');

    await page.locator('#prompt-input').fill('Keep this draft while browsing the project.');
    await page.locator('#workspace-button').click();
    await page.locator('#files-list button').first().waitFor();
    assert.equal(await page.locator('#workspace-path').innerText(), 'website');
    assert.equal(await page.getByRole('button', { name: /choose|change project/i }).count(), 0);
    await screenshot(page, 'mobile-workspace');
    const drawer = await page.locator('#workspace-dialog').boundingBox();
    const composer = await page.locator('#composer-form').boundingBox();
    assert.ok(drawer.height <= 844 * .61);
    assert.ok(drawer.y + drawer.height <= composer.y + 3, 'The project sheet must leave the composer visible');
    await page.getByRole('button', { name: 'src Folder', exact: true }).click();
    await page.getByRole('button', { name: 'app.js File', exact: true }).waitFor();
    assert.ok(requests.some(request => request.path === '/api/fs/list' && request.query.path === 'src'));
    assert(requests.filter(request => request.path === '/api/fs/list')
      .every(request => request.query['location[directory]'] === directory), 'file navigation stays in the same workspace');
    await page.locator('#file-back-button').click();
    await page.getByRole('button', { name: /README.md/ }).click();
    await page.locator('#file-content').filter({ hasText: 'Project documentation' }).waitFor();
    assert.match(await page.locator('#file-content').textContent(), /Project documentation/);
    await page.locator('#workspace-tab-changes').click();
    await page.getByText('README.md  +1 −0').waitFor();
    await page.locator('#workspace-tab-activity').click();
    assert.match(await page.locator('#activity-list').textContent(), /No tool activity/);
    await page.locator('[data-dialog-close="workspace-dialog"]').click();
    assert.equal(await page.locator('#prompt-input').inputValue(), 'Keep this draft while browsing the project.');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), firstChat,
      'project drawer navigation does not replace the current chat');
    nextLaunch();
    await page.reload();
    await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, websiteSession.sessionID);
    assert.equal(await page.locator('#messages .message').count(), 0, 'a second login opens the new blank server chat');
    assert.equal(await page.locator('#prompt-input').inputValue(), '');
    assert.equal(await page.locator('#model-name').textContent(), 'Strata');
    assert(sessions.has(firstChat) && sessions.has('ses_history'), 'older backend records are preserved');
    await page.locator('#prompt-input').fill('First prompt in this new login.');
    await page.locator('#send-button').click();
    await page.locator('.is-assistant').waitFor();

    failPrompt = true;
    await page.locator('#prompt-input').fill('Check retry handling.');
    await page.locator('#send-button').click();
    await page.locator('#error-banner').waitFor();
    await page.locator('#retry-button').click();
    await page.locator('#error-banner').waitFor({ state: 'hidden' });
    await page.waitForFunction(() => document.querySelectorAll('.is-assistant').length === 2);
    const retryRequests = requests.filter(request => request.body?.text === 'Check retry handling.');
    assert.equal(retryRequests.length, 2);
    assert.equal(retryRequests[0].body.id, retryRequests[1].body.id, 'Retry must preserve the message id');

    permissions = [{ id: 'permission_fixture', action: 'Read project files',
      message: '<img src=x onerror="window.fixtureInjected=true">', resources: ['README.md'] }];
    forms = [{ id: 'form_fixture', title: 'Review preference', fields: [
      { key: 'note', title: 'Review note', type: 'string', required: true }
    ] }];
    await page.locator('#prompt-input').fill('Review the project.');
    await page.locator('#send-button').click();
    await page.getByRole('button', { name: 'Allow once', exact: true }).waitFor();
    assert.equal(await page.locator('#permissions img').count(), 0);
    assert.equal(await page.evaluate(() => window.fixtureInjected), undefined);
    await screenshot(page, 'mobile-approval');
    await page.getByRole('button', { name: 'Allow once', exact: true }).click();
    await page.getByLabel('Review note', { exact: true }).fill('Only inspect the selected project.');
    await page.getByRole('button', { name: 'Send answers', exact: true }).click();
    await page.locator('#permissions').waitFor({ state: 'hidden' });
    const approved = requests.find(request => request.path.endsWith('/permission/permission_fixture/reply'));
    const answered = requests.find(request => request.path.endsWith('/form/form_fixture/reply'));
    assert.equal(approved.body.decision, 'once');
    assert.equal(answered.body.answer.note, 'Only inspect the selected project.');
    const links = await page.evaluate(() => {
      const test = document.createElement('div');
      MobileRender.markdown(test, '[Documentation](https://example.test/docs) [Unsafe](javascript:alert(1)) <img src=x onerror="window.fixtureInjected=true">');
      return { links: [...test.querySelectorAll('a')].map(a => ({ href: a.href, rel: a.rel })), images: test.querySelectorAll('img').length };
    });
    assert.deepEqual(links, { links: [{ href: 'https://example.test/docs', rel: 'noopener noreferrer' }], images: 0 });

    const currentChat = await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
    sessions.get(currentChat).model = cloudModel;
    update(currentChat);
    await page.locator('#prompt-input').fill('Keep this website request on Strata.');
    await page.locator('#send-button').click();
    await page.waitForFunction(text => [...document.querySelectorAll('.is-user')].some(node => node.textContent === text),
      'Keep this website request on Strata.');
    assert.equal(sessions.get(currentChat).model.providerID, 'strata', 'a changed backing model is corrected before sending');
    assert(requests.filter(request => request.body?.model).every(request => request.body.model.providerID === 'strata'),
      'all explicit model writes select Strata');
    assert(!requests.some(request => request.method === 'GET' && request.path === '/api/session'), 'the mobile UI never lists older chats');
    await page.locator('#workspace-button').click();
    await page.locator('#native-workspace-button').click();
    await page.waitForURL('**/website-start?sessionID=' + currentChat);
    await page.goto(base + '/website-chat/');
    await page.locator('.is-assistant').first().waitFor();
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), currentChat,
      'returning from Full workspace keeps the current chat');
    nextLaunch();
    await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })));
    await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, websiteSession.sessionID);
    assert.equal(await page.locator('#messages .message').count(), 0, 'browser Back revalidates the login before restoring old content');
    await page.locator('#new-chat-button').click();
    await page.reload();
    await page.getByText('Home PC · Connected', { exact: true }).waitFor();
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), 'new',
      'an explicitly blank New chat stays blank across same-login reload');

    await layout(page, 390, 844);
    await layout(page, 320, 720);
    await layout(page, 390, 420);
    await layout(page, 320, 360);
    await page.setViewportSize({ width: 1200, height: 800 });
    await screenshot(page, 'desktop-conversation');
    const expired = page.waitForResponse(response => response.url().endsWith('/website-model-status') && response.status() === 401);
    modelStatusCode = 401;
    await expired;
    const statusRequests = requests.filter(request => request.path === '/website-model-status').length;
    await new Promise(resolve => setTimeout(resolve, 3500));
    assert.equal(requests.filter(request => request.path === '/website-model-status').length, statusRequests, 'Expired sessions must stop polling');
    modelStatusCode = 200;
    strataAvailable = false;
    nextLaunch();
    await page.reload();
    await page.getByText('Strata is unavailable. Check the local model on your PC.', { exact: true }).waitFor();
    await page.locator('#prompt-input').fill('Do not fall back to a cloud provider.');
    assert.equal(await page.locator('#send-button').isDisabled(), true, 'missing Strata never enables cloud fallback');
    assert.equal(await page.locator('#model-button').isDisabled(), true);
    assert(!requests.some(request => request.path === '/api/project'),
      'reloads, workspace navigation and subsequent logins never request project history');
    assert.deepEqual(errors, []);
    console.log('Mobile OpenCode passed Strata-only models, fresh login isolation, same-login reload/workspace restoration, hidden history, no cloud fallback, staged loading, expired-session cleanup, send/reply, project files/changes/activity, retries, approvals and safe rendering.');
    console.log('Layouts passed at 390×844, 320×720, 390×420, and 320×360. Screenshots saved to ' + output);
  } finally {
    await browser.close();
    for (const socket of sockets) socket.destroy();
    await new Promise(resolve => server.close(resolve));
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
