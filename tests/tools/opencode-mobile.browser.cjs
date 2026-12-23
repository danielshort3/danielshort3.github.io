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
// These are canned Strata results for individual fixture turns, never inferred by the client.
const projectTip = 'Which parts of the tools library require signing in?';
const trimTip = 'What happens if the project name is only spaces?';
const blankTip = 'Can you show a validation message for a blank name?';
const sourceTip = 'How long should I allow for the train ride back to Kyoto?';
const branchTip = 'Which sights would you visit on the shorter route?';
const nestedTip = 'How would you spend a rainy day in Osaka?';
const calculusTip = 'Can you find the distance traveled by a bike that speeds up?';
const followUps = new Map();
const sampleTurns = new Map([
  ['Summarize this project.\nInclude a short example.\nKeep it brief.', { suggestion: projectTip }],
  ['How do I trim a project name?', { suggestion: trimTip }],
  [trimTip, { answer: 'A name containing only spaces becomes an empty string. Reject it before saving.', suggestion: blankTip }],
  ['Can we visit Nara in half a day?', {
    answer: 'Yes. Take the morning train to Nara, then walk through the park to Tōdai-ji.',
    suggestion: branchTip
  }],
  ['Could we visit Osaka instead?', { answer: 'Osaka is a short train ride from Kyoto.', suggestion: nestedTip }]
]);
const requests = [];
const followUpRequests = (id, replyID) => requests.filter(request =>
  request.path === '/api/session/' + id + '/follow-up' && request.body?.replyID === replyID);
const sockets = new Set();
const events = new Set();
let failPrompt = false;
const branches = new Map();
let failFork = false;
let blockFork;
let permissions = [];
let forms = [];
let modelStatus = { state: 'unloaded', stage: null, step: 0, steps: 4, elapsedSeconds: null };
let modelStatusCode = 200;
let strataAvailable = true;
let catalogStarting = true;
let launchNumber = 1;
let websiteSession = { launchID: 'fixture_website_launch_1', sessionID: 'ses_website_launch_1' };
let chatIDs = [websiteSession.sessionID];

function makeSession(id, model = localModel) {
  const session = { id, title: 'Session', location: { directory }, model,
    time: { created: Date.now(), idle: 2 } };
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
  chatIDs = [websiteSession.sessionID];
  makeSession(websiteSession.sessionID);
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost');
    const asset = url.pathname.replace('/website-chat/', '') || 'index.html';
    if (url.pathname.startsWith('/website-chat/') && ['index.html', 'app.js', 'stream.js', 'chats.js', 'chats.css', 'panel.js', 'workspace.js', 'render.js', 'styles.css', 'code.css', 'workspace.css', 'Inter-Latin.woff2'].includes(asset)) {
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
    if (url.pathname === '/website-session') {
      result = { ...websiteSession, chatIDs };
    } else if (url.pathname === '/website-hardware') {
      result = { ...modelStatus, hardware: { ramUsedMiB: 2048, ramTotalMiB: 16384, vramUsedMiB: 512,
        vramTotalMiB: 8192, tokensPerSecond: 45.25 } };
    } else if (url.pathname === '/website-model-status') {
      res.writeHead(modelStatusCode, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify(modelStatus));
    } else if (url.pathname === '/api/model') {
      if (catalogStarting) {
        catalogStarting = false;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ data: [], location: { directory } }));
      }
      result = { data: [...(strataAvailable ? [{ ...localModel, name: 'Strata', enabled: true }] : []),
        { ...cloudModel, name: 'Connected GPT model', enabled: true }], location: { directory } };
    } else if (url.pathname === '/api/project') {
      result = [{ canonical: directory, name: 'Personal website' },
        { canonical: 'C:/Projects/transcriber', name: 'File transcriber' }];
    } else if (url.pathname === '/api/session') {
      if (req.method === 'POST') chatIDs.push(body.id);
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
      if (action === 'follow-up') {
        assert.equal(req.method, 'POST');
        const latest = replies.get(id).findLast(message => message.type === 'assistant');
        assert.ok(latest, 'A suggestion needs an assistant reply in this chat');
        assert.deepEqual(body, { replyID: latest.id }, 'Only the latest reply ID is requested');
        result = { suggestion: (await followUps.get(latest.id)) || '' };
      } else if (action === 'fork') {
        assert.equal(req.method, 'POST');
        assert.deepEqual(Object.keys(body).sort(), ['before', 'requestID']);
        assert.match(body.requestID, /^ses_[a-f0-9]{32}$/);
        const messages = replies.get(id);
        const boundary = messages.findIndex(message => message.id === body.before && message.type === 'user');
        assert.ok(boundary >= 0);
        if (!branches.has(body.requestID)) {
          const branch = makeSession('ses_branch_' + branches.size);
          branch.title = session.title;
          branch.fork = { sessionID: id, boundary: { type: 'before', messageID: body.before } };
          replies.set(branch.id, messages.slice(0, boundary).map(message => ({ ...message, id: message.id + '_123' })));
          branches.set(body.requestID, branch);
          chatIDs.push(branch.id);
        }
        if (blockFork) await blockFork;
        if (failFork) {
          failFork = false;
          res.writeHead(503, { 'Content-Type': 'application/json' });
          return res.end(JSON.stringify({ message: 'The fork response was lost.' }));
        }
        result = { data: branches.get(body.requestID) };
      } else if (action === 'model') {
        session.model = body.model;
        result = { data: session };
      } else if (action === 'prompt') {
        if (failPrompt) {
          failPrompt = false;
          res.writeHead(503, { 'Content-Type': 'application/json' });
          return res.end(JSON.stringify({ error: 'Fixture connection interrupted. Try again.' }));
        }
        const messages = replies.get(id);
        if (!messages.length) session.title = body.text.split('\n')[0];
        if (!messages.some(message => message.id === body.id)) {
          const sample = sampleTurns.get(body.text);
          followUps.set(body.id + '-reply', sample?.suggestion || '');
          messages.push({ id: body.id, type: 'user', text: body.text, files: body.files,
            time: { created: Date.now() } },
          { id: body.id + '-reply', type: 'assistant', model: session.model, time: { created: Date.now() + 1, completed: Date.now() + 2 },
            content: [{ type: 'text', text: sample?.answer || (body.text === 'How do I trim a project name?'
              ? 'Use `trim()` to remove spaces at both ends. Spaces between words stay intact.\n\n```javascript\nfunction projectName(name) {\n  return name.trim();\n}\n\nprojectName("  Home PC  "); // "Home PC"\n```'
              : 'The website contains a tools library and a shared account system.\n\n### Starting point\nReview the navigation and page styles.\n\n```javascript\nconst page = "tools";\n```') }] });
        }
        result = { data: session };
        update(id);
      } else if (action === 'message') {
        assert.ok(!url.searchParams.has('cursor') || !url.searchParams.has('order'), 'Cursor and order cannot be combined');
        const start = Number(url.searchParams.get('cursor')) || 0;
        const limit = Number(url.searchParams.get('limit')) || 50;
        const ordered = [...replies.get(id)];
        if (url.searchParams.get('order') !== 'asc') ordered.reverse();
        const data = ordered.slice(start, start + limit);
        result = { data, cursor: { next: data.length ? String(start + data.length) : null } };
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
  await page.screenshot({ path: path.join(output, name + '.png'), animations: 'disabled' });
}

async function checkDelayedSuggestions(page) {
  nextLaunch();
  const travel = websiteSession.sessionID;
  const garden = makeSession('ses_garden');
  garden.title = 'Balcony garden';
  chatIDs.push(garden.id);
  const input = page.locator('#prompt-input');
  const gardenTip = 'How often should I water basil in a small pot?';
  function addTurn(id, replyID, question, answer) {
    const messages = replies.get(id);
    const now = messages.length + 1;
    messages.push(
      { id: replyID + '_question', type: 'user', text: question, time: { created: now } },
      { id: replyID, type: 'assistant', model: localModel, time: { created: now + 1, completed: now + 1 },
        content: [{ type: 'text', text: answer }] }
    );
  }
  async function holdSuggestion(id, replyID, question, answer) {
    let release;
    followUps.set(replyID, new Promise(resolve => { release = resolve; }));
    const started = page.waitForRequest(request =>
      request.url().endsWith('/api/session/' + id + '/follow-up') && request.postDataJSON().replyID === replyID);
    addTurn(id, replyID, question, answer);
    update(id);
    const request = await started;
    return async suggestion => {
      release(suggestion);
      // A client may cancel the old request when changing chats.
      const response = await request.response();
      if (response) await response.finished();
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    };
  }
  addTurn(garden.id, 'msg_basil', 'What grows well on a sunny balcony?', 'Basil thrives in a sunny spot with good drainage.');
  followUps.set('msg_basil', gardenTip);
  await page.reload();
  await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, travel);
  await page.locator('#connection-status[data-state="ready"]').waitFor();
  const finishFirst = await holdSuggestion(travel, 'msg_trip', 'When do the cherry trees bloom in Kyoto?',
    'Late March or early April is typical, but the exact dates vary.');
  await input.fill('I already booked my flight.');
  const travelTip = 'Where can I see the cherry blossoms in early April?';
  await finishFirst(travelTip);
  assert.equal(await input.inputValue(), 'I already booked my flight.', 'A late suggestion leaves typed text intact');
  assert.equal(await input.getAttribute('aria-keyshortcuts'), null);
  await input.fill('');
  await page.getByPlaceholder(travelTip, { exact: true }).waitFor();

  const finishLate = await holdSuggestion(travel, 'msg_evening', 'Are there evening walks?',
    'Maruyama Park has illuminated trees during the spring festival.');
  await page.locator('#chats-button').tap();
  await page.locator('#chat-list .choice-row').filter({ hasText: garden.title }).tap();
  await page.getByPlaceholder(gardenTip, { exact: true }).waitFor();
  await finishLate('What time do the lanterns come on at Maruyama Park?');
  assert.equal(await input.getAttribute('placeholder'), gardenTip, 'A late answer from another chat cannot replace the current suggestion');
  assert.equal(await input.inputValue(), '');

  const finishEmpty = await holdSuggestion(garden.id, 'msg_done', 'Thanks, that covers everything.', 'Happy gardening!');
  await finishEmpty('');
  assert.equal(await input.getAttribute('placeholder'), 'Message Strata…', 'An empty result has no template fallback');
  assert.equal(await input.getAttribute('aria-keyshortcuts'), null);
  await input.press('Space');
  assert.equal(await input.inputValue(), ' ');
  await input.fill('');
  assert.equal(followUpRequests(garden.id, 'msg_done').length, 1, 'An empty response is also cached');
}

async function checkBranching(page) {
  nextLaunch();
  const source = websiteSession.sessionID;
  const input = page.locator('#prompt-input');
  const picker = page.locator('#chats-button');
  const chats = page.locator('#chat-list .choice-row');
  const current = () => page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
  const itinerary = [
    ['Where can I go from Kyoto?', 'Nara is a good day trip by train.'],
    ['What should I see in Nara?', 'Start with Nara Park, then walk to Tōdai-ji.'],
    ['How late should I stay?', 'Leave by late afternoon to be back in Kyoto for dinner.']
  ];
  const revised = 'Can we visit Nara in half a day?';
  const messages = itinerary.flatMap(([text, answer], index) => [
    { id: 'msg_question_' + index, type: 'user', text, time: { created: index * 2 + 1 } },
    { id: 'msg_reply_' + index, type: 'assistant', model: localModel, time: { created: index * 2 + 2, completed: index * 2 + 2 },
      content: [{ type: 'text', text: answer }] }
  ]);
  replies.set(source, structuredClone(messages));
  followUps.set(messages.at(-1).id, sourceTip);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();
  const edits = page.getByRole('button', { name: 'Edit prompt in a new branch' });
  await edits.nth(2).waitFor();
  await page.getByPlaceholder(sourceTip, { exact: true }).waitFor();
  await input.fill('Keep this draft in the source.');
  await page.locator('#attachment-input').setInputFiles({ name: 'source.md', mimeType: 'text/markdown', buffer: Buffer.from('Draft file') });
  await page.locator('#attachments').getByText('source.md').waitFor();
  const offset = requests.length;
  const posts = () => requests.slice(offset).filter(request => request.method === 'POST');
  await edits.nth(1).tap();
  assert.equal(await input.inputValue(), itinerary[1][0]);
  assert.equal(await page.locator('#attachments').isVisible(), false);
  await input.fill(revised);
  await screenshot(page, 'mobile-edit-branch');
  await page.keyboard.press('Escape');
  assert.equal(await input.inputValue(), 'Keep this draft in the source.');
  await edits.nth(1).tap();
  await input.fill(revised);
  assert.equal(posts().length, 0, 'Editing and cancelling are local');

  failFork = true;
  failPrompt = true;
  await input.press('Enter');
  await page.getByText('The fork response was lost.').waitFor();
  assert.equal(await current(), source);
  assert.equal(await input.inputValue(), revised);
  const fork = posts()[0];
  assert.equal(fork.path, '/api/session/' + source + '/fork');
  assert.equal(fork.body.before, messages[2].id);
  const branch = branches.get(fork.body.requestID);
  const failed = page.waitForResponse(response => response.url().endsWith('/prompt') && response.status() === 503);
  await page.locator('#retry-button').tap();
  await failed;
  await page.locator('#error-banner').waitFor();
  assert.equal(await current(), branch.id);
  assert.equal(await input.inputValue(), revised);
  await page.locator('#retry-button').tap();
  await page.locator('.is-assistant').nth(1).waitFor();
  assert.deepEqual(posts().filter(post => post.path.endsWith('/fork')), [fork, fork], 'Fork retries reuse one request ID');
  const sends = posts().filter(post => post.path.endsWith('/prompt'));
  assert.equal(sends.length, 2);
  assert.deepEqual(sends[0], sends[1], 'A failed branch send retries without duplicating the turn or fork');
  assert.equal(sends[0].path, '/api/session/' + branch.id + '/prompt');
  assert.deepEqual(sends[0].body.files, []);
  assert.deepEqual(await page.locator('.is-user p').allTextContents(), [itinerary[0][0], revised]);
  assert.deepEqual(replies.get(source), messages, 'All original turns survive unchanged');
  await page.getByPlaceholder(branchTip, { exact: true }).waitFor();
  assert.equal(followUpRequests(branch.id, replies.get(branch.id).at(-1).id).length, 1);
  await picker.tap();
  const original = chats.filter({ hasText: 'Original' });
  await original.waitFor();
  const branchRow = chats.filter({ hasText: revised });
  assert.match(await branchRow.textContent(), /Branch/);
  assert.match(await original.textContent(), /Draft/);
  await screenshot(page, 'mobile-branch-picker');
  await original.tap();
  await edits.nth(2).waitFor();
  assert.equal(await input.inputValue(), 'Keep this draft in the source.');
  await page.locator('#attachments').getByText('source.md').waitFor();
  await picker.tap();
  await branchRow.tap();
  await edits.nth(1).waitFor();
  await page.getByPlaceholder(branchTip, { exact: true }).waitFor();
  assert.equal(followUpRequests(branch.id, replies.get(branch.id).at(-1).id).length, 1,
    'Switching back reuses the suggestion for that branch and reply');
  await edits.first().tap();
  await input.fill('Could we visit Osaka instead?');
  await input.press('Enter');
  await page.getByText('Could we visit Osaka instead?', { exact: true }).waitFor();
  const nested = sessions.get(await current());
  assert.equal(nested.fork.sessionID, branch.id);
  assert.equal(nested.fork.boundary.messageID, 'msg_question_0_123');
  assert.equal(replies.get(branch.id).length, 4);
  await page.getByPlaceholder(nestedTip, { exact: true }).waitFor();
  assert.equal(followUpRequests(nested.id, replies.get(nested.id).at(-1).id).length, 1);

  // A late response must not submit a revision into a newer launch.
  let unblock;
  blockFork = new Promise(resolve => { unblock = resolve; });
  await edits.first().tap();
  await input.fill('Never submit this');
  const response = page.waitForResponse(result => result.url().endsWith('/fork'));
  const sent = page.waitForRequest(request => request.url().endsWith('/fork'));
  await input.press('Enter');
  await sent;
  assert(await page.locator('#cancel-edit').isDisabled());
  nextLaunch();
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })));
  await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, websiteSession.sessionID);
  unblock();
  blockFork = null;
  await (await response).finished();
  await page.waitForFunction(() => !document.getElementById('prompt-input').readOnly);
  assert.equal(await input.inputValue(), '');
  assert.equal(posts().at(-1).path, '/api/session/' + nested.id + '/fork');
}

async function checkStreaming(page) {
  nextLaunch();
  const sessionID = websiteSession.sessionID;
  const assistantMessageID = 'msg_calculus';
  followUps.set(assistantMessageID, calculusTip);
  const messages = replies.get(sessionID);
  const question = { id: 'msg_question', type: 'user', text: 'Can you summarize derivatives and integrals?',
    time: { created: 1 } };
  sessions.get(sessionID).time.busy = 10;
  await page.reload();
  await page.getByText('Generating response…', { exact: true }).waitFor();
  await page.evaluate(() => {
    window.replyFrames = [];
    new MutationObserver(() => {
      const paragraph = document.querySelector('.is-assistant .message__content p');
      if (paragraph) window.replyFrames.push(paragraph.textContent);
    }).observe(document.getElementById('messages'), { childList: true, subtree: true, characterData: true });
  });
  function publish(type, detail) {
    const data = { sessionID, assistantMessageID, ordinal: 1, ...detail };
    for (const response of events) response.write('data: ' + JSON.stringify({ type, data }) + '\n\n');
  }
  const start = 'A derivative measures a rate of change. An integral measures accumulation.';
  publish('session.text.started', {});
  publish('session.reasoning.delta', { delta: 'INTERNAL_CONTENT' });
  publish('session.reasoning.delta', { delta: 'PRIVATE_STEP_TWO' });
  publish('session.reasoning.delta', { delta: 'PRIVATE_STEP_THREE' });
  publish('session.text.delta', { delta: 'OTHER_CHAT', sessionID: 'ses_history' });
  publish('session.text.delta', { delta: start });
  await page.getByText(start, { exact: true }).waitFor();
  assert.equal(await page.locator('#turn-status').innerText(), 'Generating response…');
  assert.equal(await page.locator('#chat-status').evaluate(node => {
    const range = document.createRange();
    range.selectNodeContents(node);
    return range.getClientRects().length;
  }), 1, 'Reasoning events leave just one line of status');
  assert.equal(await page.locator('.is-assistant').count(), 1);
  assert.doesNotMatch(await page.locator('body').innerText(), /PRIVATE_STEP|INTERNAL_CONTENT/);
  const frames = await page.evaluate(() => window.replyFrames);
  assert(new Set(frames).size >= 3, 'one large delta is spread across intermediate frames');
  assert(frames.every(text => start.startsWith(text)), 'no private or unrelated deltas are rendered');
  assert.equal(messages.length, 0, 'the visible reply is streaming ahead of the saved snapshot');
  const table = [
    '---', '', '### Quick summary', '',
    '| Concept | Question it answers | Symbol | Example |',
    '|---|---|---|---|',
    "| **Derivative** | How fast is it changing *right now*? | `f′(x)` | Speed from position |",
    '| **Integral** | How much has accumulated *in total*? | `∫ f(x) dx` | Distance from speed |',
    '| **Fundamental Thm** | They undo each other | — | The bridge between them |'
  ].join('\n');
  publish('session.text.delta', { delta: '\n\n' + table });
  await page.getByText('The bridge between them', { exact: true }).waitFor();
  await page.locator('.reply-table').evaluate(node => { window.firstTable = node; });
  const conclusion = '\n\n---\n\nFor example, integrating *speed* over time gives distance.';
  publish('session.text.delta', { delta: conclusion });
  await page.getByText('speed', { exact: true }).waitFor();
  const answer = start + '\n\n' + table + conclusion;
  publish('session.text.ended', { text: answer });
  messages.push(question, { id: assistantMessageID, type: 'assistant', model: localModel, time: { created: 2, completed: 3 },
    content: [{ type: 'reasoning', text: 'INTERNAL_CONTENT' }, { type: 'text', text: answer },
      { type: 'reasoning', text: 'PRIVATE_STEP_TWO' }, { type: 'reasoning', text: 'PRIVATE_STEP_THREE' }] });
  sessions.get(sessionID).time.idle = 12;
  publish('session.idle', {});
  await page.locator('#prompt-input[aria-keyshortcuts]').waitFor();
  assert.equal(await page.locator('#prompt-input').getAttribute('placeholder'), calculusTip);
  assert.equal(followUpRequests(sessionID, assistantMessageID).length, 1);
  assert.equal(await page.locator('.is-assistant').count(), 1);
  assert.deepEqual(await page.locator('.message').evaluateAll(nodes => nodes.map(node => node.dataset.messageId)),
    [question.id, assistantMessageID], 'a fast answer stays below its prompt after the snapshot arrives');
  assert.equal(await page.locator('.is-assistant[aria-busy]').count(), 0);
  assert.equal(await page.locator('.reply-table').evaluate(node => node === window.firstTable), true);
  assert.equal(await page.locator('th[scope=col]').count(), 4);
  assert.equal(await page.locator('tbody tr').count(), 3);
  assert.equal(await page.locator('td em').count(), 2);
  assert.equal(await page.locator('.is-assistant hr').count(), 2);
  assert.doesNotMatch(await page.locator('.is-assistant').innerText(), /INTERNAL_CONTENT|PRIVATE_STEP|OTHER_CHAT|---|\|---/);
  if (await page.locator('#workspace-dialog').isVisible()) {
    await page.locator('#workspace-button').click();
    await page.locator('#workspace-dialog').waitFor({ state: 'hidden' });
  }
  for (const [width, height] of [[1366, 880], [390, 930], [320, 720]]) {
    await page.setViewportSize({ width, height });
    await page.locator('#conversation').evaluate(node => { node.scrollTop = node.scrollHeight; });
    assert(await page.locator('#conversation').evaluate(node => node.scrollWidth <= node.clientWidth));
    assert(await page.locator('#prompt-input').evaluate(input => input.scrollHeight <= input.clientHeight + 1));
    if (width < 400) assert(await page.locator('.reply-table').evaluate(node => node.scrollWidth > node.clientWidth));
    if (width > 320) await screenshot(page, 'calculus-' + width);
  }
  await page.getByRole('button', { name: 'Copy reply' }).click();
  assert.equal(await page.evaluate(() => window.fixtureClipboard), answer);
}

async function checkWorkspaceControls(page) {
  assert.equal(await page.locator('#native-workspace-button, #full-workspace-button, #full-dialog').count(), 0);
  assert.equal(await page.getByRole('button', { name: 'Open full workspace' }).count(), 0);
  assert.equal(await page.getByText('Open full workspace', { exact: true }).count(), 0);
}

async function tapOutside(page, selector) {
  const panel = page.locator(selector);
  await panel.waitFor();
  const box = await panel.boundingBox();
  assert.ok(box.y > 8 || box.x > 8, 'The tap must land outside ' + selector);
  await page.touchscreen.tap(8, 8);
  await panel.waitFor({ state: 'hidden' });
}

async function checkSuggestionDraft(page, text, requestOffset) {
  const input = page.locator('#prompt-input');
  assert.equal(await input.inputValue(), text);
  assert.equal(await input.evaluate(node => document.activeElement === node &&
    node.selectionStart === node.value.length && node.selectionEnd === node.value.length), true,
    'The draft should be ready for typing at the end');
  assert.equal(await page.locator('#send-button').isEnabled(), true);
  assert.equal(requests.slice(requestOffset).some(request => request.method === 'POST'), false,
    'Choosing a suggestion must not create a server chat, set a model or send a prompt');
}

async function layout(page, width, height) {
  await page.setViewportSize({ width, height });
  await page.locator('#prompt-input').focus();
  const measured = await page.evaluate(() => {
    const composer = document.getElementById('composer-form').getBoundingClientRect();
    const conversation = document.getElementById('conversation').getBoundingClientRect();
    const header = ['workspace-button', 'chats-button', 'new-chat-button', 'more-button']
      .map(id => document.getElementById(id).getBoundingClientRect());
    const controls = ['attach-button', 'prompt-input', 'send-button'].map(id => document.getElementById(id).getBoundingClientRect());
    const centers = controls.map(rect => rect.top + rect.height / 2);
    return { overflow: document.documentElement.scrollWidth - innerWidth, vertical: document.documentElement.scrollHeight - innerHeight,
      headerFits: header.every((box, i) => box.width >= 40 && box.height >= 40 && box.right <= innerWidth &&
        box.left >= (i ? header[i - 1].right : 0) && Math.abs(box.top - header[0].top) < 2),
      singleRow: Math.max(...centers) - Math.min(...centers) < 4 && controls[0].right <= controls[1].left &&
        controls[1].right <= controls[2].left && controls[2].right <= innerWidth,
      bottom: composer.bottom, conversationHeight: conversation.height };
  });
  assert.equal(measured.overflow, 0, 'The mobile page must not scroll horizontally');
  assert.equal(measured.vertical, 0, 'Only the message list should scroll vertically');
  assert.ok(measured.headerFits, 'Workspace, Chats, New chat and More fit on one row without overlaps');
  assert.equal(measured.singleRow, true, 'Attach, the empty message input and Send share one line');
  assert.ok(measured.bottom <= height, 'The composer must remain in the viewport');
  assert.ok(measured.conversationHeight >= 50, 'Messages need usable space above the composer');
  await screenshot(page, 'mobile-' + width + 'x' + height);
}

async function checkPinnedLoading(page) {
  await page.locator('#model-loading').waitFor();
  const layout = await page.evaluate(() => {
    const conversation = document.getElementById('conversation');
    const progress = document.getElementById('model-loading');
    const header = document.querySelector('.chat-header').getBoundingClientRect();
    conversation.scrollTop = 0;
    const start = progress.getBoundingClientRect();
    const chat = conversation.getBoundingClientRect();
    conversation.scrollTop = conversation.scrollHeight;
    return {
      scrolled: conversation.scrollTop > 0,
      pinned: start.top === progress.getBoundingClientRect().top,
      aligned: start.top === header.bottom && start.bottom === chat.top && start.left === chat.left && start.right === chat.right
    };
  });
  assert.ok(layout.scrolled && layout.pinned, 'Loading progress stays fixed while scrolling through a long chat');
  assert.ok(layout.aligned, 'Loading progress spans the chat directly below the header, above the messages');
  assert.equal(await page.locator('#turn-status').isVisible(), false, 'Loading leaves no duplicate activity row below chat');
}

async function check() {
  await fs.mkdir(output, { recursive: true });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const browser = await chromium.launch({ headless: true, executablePath: process.env.BROWSER_EXECUTABLE_PATH });
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true, reducedMotion: 'no-preference' });
    page.setDefaultTimeout(8500);
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => {
      if (!['error', 'warning'].includes(message.type())) return;
      // The isolated client runs top-level on loopback, without the production parent frame.
      if (message.text().includes("The target origin provided ('https://www.danielshort.me')") &&
        message.text().includes("recipient window's origin ('" + base + "')")) return;
      // This fixture intentionally exercises failed prompt and model-status requests.
      if (/Failed to load resource/.test(message.text()) &&
        /\/(?:website-model-status|api\/session\/[^/]+\/(?:prompt|fork))$/.test(message.location().url)) return;
      errors.push(message.text());
    });
    const base = 'http://127.0.0.1:' + server.address().port;
    await page.addInitScript(() => {
      // Exercise the full copy interaction without changing the user's system clipboard.
      Object.defineProperty(navigator, 'clipboard', { value: {
        async writeText(text) { window.fixtureClipboard = text; }
      } });
      if (sessionStorage.getItem('fixture-seeded')) return;
      localStorage.setItem('strata.chat.enter-sends', 'false');
      sessionStorage.setItem('fixture-seeded', 'true');
      sessionStorage.setItem('opencode-mobile-launch', 'previous_website_launch');
      sessionStorage.setItem('opencode-mobile-session', 'ses_history');
    });
    const statusResponse = code => page.waitForResponse(response =>
      response.url().endsWith('/website-model-status') && response.status() === code);
    const unloaded = statusResponse(200);
    await page.goto(base + '/website-chat/');
    await unloaded;
    await page.locator('#connection-status:not(.is-offline)').waitFor({ state: 'attached' });
    await page.locator('#connection-status[data-state="unloaded"]').waitFor();
    assert.equal(requests.filter(request => request.path === '/api/model').length, 2,
      'fresh workspace retries the initial empty catalog without manual intervention');
    assert.equal(await page.locator('#error-banner').isVisible(), false);
    assert(!requests.some(request => request.method === 'POST'), 'model discovery creates no chats or prompts');
    assert.equal(page.url(), base + '/website-chat/');
    assert.equal(await page.title(), 'OpenCode chat');
    await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, websiteSession.sessionID);
    assert.equal(await page.locator('#messages .message').count(), 0, 'a genuine new login never restores an old conversation');
    assert.equal(await page.locator('#empty-state').isVisible(), true, 'the new server-created chat starts blank');
    const chatPicker = page.locator('#chats-button');
    const chats = page.locator('#chat-list .choice-row');
    await page.locator('#chats-dialog').evaluate(dialog => {
      dialog.addEventListener('transitionrun', event => {
        if (event.target === dialog && event.propertyName === 'opacity' && !event.pseudoElement) window.fixtureSheetEntered = true;
      });
    });
    await chatPicker.click();
    await page.waitForFunction(() => window.fixtureSheetEntered);
    await chats.first().waitFor();
    assert.equal(await chats.count(), 1, 'a new login only lists the active blank chat');
    assert.equal(await chats.first().getAttribute('aria-current'), 'true');
    await page.locator('#chats-title').tap();
    await tapOutside(page, '#chats-dialog');
    assert.equal(await page.locator('#connection-status').getAttribute('data-state'), 'unloaded');
    assert.equal(await page.locator('#workspace-button #project-name').count(), 0);
    assert.equal(await page.locator('#workspace-button').getAttribute('aria-controls'), 'workspace-dialog');
    assert.ok((await page.locator('.chat-header').boundingBox()).height <= 58, 'Header remains one row');
    assert.equal(await page.locator('#project-button, #project-dialog, #workspace-change-project').count(), 0,
      'the current workspace label has no project selector');
    assert.equal(await page.getByText('File transcriber', { exact: true }).count(), 0);
    assert(!requests.some(request => request.path === '/api/project'), 'a new login never requests the global project list');
    assert(!requests.some(request => request.path.startsWith('/api/session/ses_history')), 'old selection is never read on a new login');
    assert.equal(await page.locator('#chat-title').textContent(), 'Strata');
    assert.equal(await page.locator('#model-button, #model-dialog, #model-usage').count(), 0);
    assert.doesNotMatch(await page.locator('body').innerText(), /Runs on your PC|Loads on your next message|Connected GPT model/i);
    assert.equal(await page.locator('#model-loading').isVisible(), false);
    await screenshot(page, 'mobile-start');
    const starter = page.getByRole('button', { name: 'Investigate an issue' });
    const followUp = page.locator('#prompt-input[aria-keyshortcuts~="Space"]');
    const promptPosts = () => requests.filter(request => request.path.endsWith('/prompt'));
    const starterBox = await starter.boundingBox();
    await page.locator('#more-button').tap();
    await page.touchscreen.tap(starterBox.x + 24, starterBox.y + 20);
    await page.locator('#more-options').waitFor({ state: 'hidden' });
    assert.equal(await page.locator('#prompt-input').inputValue(), '', 'The outside tap must not create a draft');
    assert.equal(promptPosts().length, 0, 'Dismissing More must not trigger the starter underneath');
    assert.equal(await followUp.isVisible(), false);
    await page.locator('#connection-status').click();
    await page.getByText('2.0 / 16.0 GiB').waitFor();
    assert.equal(await page.locator('#vram-value').textContent(), '0.5 / 8.0 GiB');
    assert.equal(await page.locator('#speed-value').textContent(), '45.3 tokens/s');
    await screenshot(page, 'mobile-hardware');
    await page.locator('#hardware-title').tap();
    await tapOutside(page, '#hardware-dialog');
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.locator('#more-button').tap();
    assert.equal(await page.locator('#more-options').evaluate(node => getComputedStyle(node).transitionDuration), '0s',
      'Reduced motion must skip menu transitions');
    await tapOutside(page, '#more-options');
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    assert.equal(await page.locator('#more-button').getAttribute('aria-expanded'), 'false');
    await page.locator('#more-button').click();
    assert.equal(await page.locator('#header-end-session-button').isVisible(), true);
    await page.locator('#settings-button').click();
    assert.equal(await page.locator('#enter-sends').count(), 0, 'Enter always sends');
    await page.locator('#show-suggestions').uncheck();
    assert.equal(await page.locator('#suggestions').isVisible(), false);
    await page.locator('#show-suggestions').check();
    await tapOutside(page, '#settings-dialog');
    modelStatus = { state: 'loading', stage: 'weights', step: 2, steps: 4, elapsedSeconds: 7 };
    await page.getByText('Reading model weights · Step 2 of 4', { exact: true }).waitFor();
    assert.equal(await page.locator('#model-loading-time').textContent(), '0:07');
    assert.equal(await page.locator('#model-loading-bar .is-complete').count(), 1);
    assert.equal(await page.locator('#model-loading-bar .is-current').count(), 1);
    const progress = page.getByRole('progressbar', { name: 'Strata model loading' });
    assert.equal(await progress.getAttribute('aria-valuenow'), null, 'Loading stages must not claim a percentage');
    assert.equal(await progress.getAttribute('aria-valuetext'), 'Reading model weights · Step 2 of 4');
    await screenshot(page, 'mobile-strata-loading');
    await layout(page, 320, 568);
    await layout(page, 390, 844);
    await page.locator('#new-chat-button').click();
    assert.equal(await page.locator('#model-loading').isVisible(), true, 'A new chat retains local startup progress');
    assert.equal(await page.locator('#chat-title').textContent(), 'Strata');
    assert.equal(await page.locator('#connection-status').getAttribute('data-state'), 'loading');
    modelStatus = { state: 'loading', stage: 'cache', step: 4, steps: 4, elapsedSeconds: 19 };
    await page.getByText('Preparing GPU cache · Step 4 of 4', { exact: true }).waitFor();
    assert.equal(await progress.getAttribute('aria-valuetext'), 'Preparing GPU cache · Step 4 of 4');
    assert.equal(await page.locator('#model-loading-bar .is-complete').count(), 3);
    modelStatus = { state: 'ready', stage: 'ready', step: 4, steps: 4, elapsedSeconds: null };
    await page.locator('#model-loading').waitFor({ state: 'hidden' });
    assert.doesNotMatch(await page.locator('body').innerText(), /Strata ready|Runs on your PC/i);
    modelStatusCode = 503;
    await statusResponse(503);
    assert.equal(await page.locator('#model-loading').isVisible(), false);
    assert.equal(await page.locator('#error-banner').isVisible(), false, 'Monitoring failure must not become a prompt error');
    modelStatusCode = 200;
    modelStatus = { state: 'ready', stage: 'ready', step: 4, steps: 4, elapsedSeconds: null };

    const prompt = page.locator('#prompt-input');
    assert.equal(await prompt.getAttribute('rows'), '1');
    const compactHeight = (await page.locator('#composer-form').boundingBox()).height;
    assert.ok(compactHeight <= 70, 'Empty input is a single compact row');
    await prompt.fill('Summarize this project.');
    await prompt.press('Shift+Enter');
    await page.keyboard.insertText('Include a short example.\nKeep it brief.');
    assert.equal(await prompt.inputValue(), 'Summarize this project.\nInclude a short example.\nKeep it brief.');
    await prompt.dispatchEvent('keydown', { key: 'Enter', isComposing: true, bubbles: true });
    assert.equal(promptPosts().length, 0, 'A newline and IME confirmation do not submit');
    await page.waitForFunction(h => document.getElementById('composer-form').offsetHeight > h + 12, compactHeight);
    await screenshot(page, 'mobile-composer-expanded');
    await page.locator('#attachment-input').setInputFiles({ name: 'notes.md', mimeType: 'text/markdown', buffer: Buffer.from('Fixture project note.') });
    await page.locator('#attachments').waitFor();
    await prompt.press('Enter');
    await page.locator('.is-assistant').waitFor();
    assert.equal(await prompt.inputValue(), '');
    assert.equal(promptPosts().length, 1);
    assert.equal(promptPosts()[0].body.text, 'Summarize this project.\nInclude a short example.\nKeep it brief.');
    await followUp.waitFor();
    assert.equal(await followUp.getAttribute('placeholder'), projectTip);
    assert.ok(await prompt.evaluate(input => input === document.activeElement), 'Enter keeps the composer focused');
    await page.locator('#dismiss-follow-up').tap();
    assert.equal(await prompt.getAttribute('placeholder'), 'Message Strata…');
    assert.equal((await page.locator('#composer-form').boundingBox()).height, compactHeight, 'The empty input can collapse again');
    await page.keyboard.type('Own message');
    assert.equal(await prompt.inputValue(), 'Own message', 'Dismissal focuses the input without accepting the suggestion');
    await prompt.fill('');
    assert.equal(await followUp.isVisible(), false, 'Dismissing persists for this reply');
    assert.equal(requests.find(request => request.path === '/api/session' && request.method === 'POST').body.model.providerID, 'strata');
    assert.equal(requests.find(request => request.path === '/api/session' && request.method === 'POST').body.location.directory, directory,
      'new chat stays in the current workspace');
    assert.equal(requests.find(request => request.path.endsWith('/prompt')).body.files[0].name, 'notes.md');
    const firstChat = await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
    assert.equal(followUpRequests(firstChat, replies.get(firstChat).at(-1).id).length, 1,
      'Dismissing the suggestion never triggers another request');
    await page.reload();
    await page.locator('.is-assistant').waitFor();
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), firstChat,
      'a reload inside the same website login restores only its current chat');
    assert.equal(await page.locator('#older-messages').count(), 0, 'No earlier page on a short chat with a cursor');
    await screenshot(page, 'mobile-conversation');
    await followUp.waitFor();
    assert.equal(await followUp.getAttribute('placeholder'), projectTip);
    const copy = page.locator('.is-assistant .message__meta .copy-button');
    assert.equal(await copy.getAttribute('aria-label'), 'Copy reply');
    assert.equal(await copy.locator('svg use').getAttribute('href'), '#icon-copy');
    const metaBox = await page.locator('.is-assistant .message__meta').boundingBox();
    const copyBox = await copy.boundingBox();
    const replyBox = await page.locator('.is-assistant').boundingBox();
    assert.ok(Math.abs(copyBox.x + copyBox.width - replyBox.x - replyBox.width) < 1 &&
      copyBox.y >= metaBox.y && copyBox.y + copyBox.height <= metaBox.y + metaBox.height,
      'The copy control sits at the upper-right edge of the response');
    assert.equal(await page.locator('.is-user .copy-button').count(), 0);
    assert.doesNotMatch(await page.locator('.is-assistant').innerText(), /^Copy$/m);
    await copy.click();
    await page.locator('.copy-button.is-copied[aria-label="Copied"]').waitFor();
    assert.equal(await copy.locator('svg use').getAttribute('href'), '#icon-check');
    await copy.evaluate(button => Promise.all(button.getAnimations().map(animation => animation.finished)));
    assert.equal(await copy.evaluate(button => getComputedStyle(button).color),
      await page.locator('#connection-status').evaluate(status => getComputedStyle(status, '::before').backgroundColor),
      'The confirmation checkmark uses the green success color');
    const replyText = replies.get(firstChat)[1].content[0].text;
    assert.equal(await page.evaluate(() => window.fixtureClipboard), replyText, 'Copy preserves full Markdown and code');
    await screenshot(page, 'mobile-copied');
    await page.locator('.copy-button:not(.is-copied)[aria-label="Copy reply"]').waitFor({ timeout: 4000 });
    assert.equal(await copy.locator('svg use').getAttribute('href'), '#icon-copy');
    // An embedded cross-origin chat may need selection-based copy instead.
    await page.evaluate(() => {
      navigator.clipboard.writeText = async () => { throw new Error('Clipboard restricted'); };
      document.execCommand = command => {
        const selection = document.activeElement;
        if (command !== 'copy' || !(selection instanceof HTMLTextAreaElement)) return false;
        window.fixtureSelection = selection.value.slice(selection.selectionStart, selection.selectionEnd);
        return true;
      };
    });
    await copy.click();
    await page.locator('.copy-button.is-copied').waitFor();
    assert.equal(await page.evaluate(() => window.fixtureSelection), replyText);
    assert.equal(await page.locator('body > textarea').count(), 0, 'Temporary copy field was removed');
    assert.ok(await copy.evaluate(button => document.activeElement === button), 'Copy restores focus');

    await page.getByRole('button', { name: 'Copy code' }).click();
    assert.equal(await page.evaluate(() => window.fixtureSelection), 'const page = "tools";' );
    await page.getByRole('button', { name: 'Expand code' }).click();
    await page.locator('.code-viewer[open]').waitFor();
    await page.keyboard.press('Escape');
    await page.locator('#prompt-input').fill('Keep this draft while browsing the project.');
    assert.equal(await followUp.isVisible(), false, 'A recommendation cannot replace a draft');
    await page.getByRole('button', { name: 'Edit prompt in a new branch' }).click();
    assert.match(await prompt.inputValue(), /Summarize this project/);
    assert.match(await page.locator('#editing-prompt').textContent(), /Reattach files/);
    await page.locator('#cancel-edit').click();
    assert.equal(branches.size, 0, 'Cancel never forks');
    assert.equal(await prompt.inputValue(), 'Keep this draft while browsing the project.');
    await page.locator('#workspace-button').click();
    await page.locator('#files-list button').first().waitFor();
    assert.equal(await page.locator('#workspace-path').innerText(), 'website');
    await checkWorkspaceControls(page);
    assert.equal(await page.getByRole('button', { name: /choose|change project/i }).count(), 0);
    await screenshot(page, 'mobile-workspace');
    const drawer = await page.locator('#workspace-dialog').boundingBox();
    const composer = await page.locator('#composer-form').boundingBox();
    assert.ok(drawer.height <= 844 * .61);
    assert.ok(drawer.y + drawer.height <= composer.y + 3, 'The project sheet must leave the composer visible');
    await page.locator('#file-search').fill('readme');
    assert.equal(await page.locator('#files-list button:visible').count(), 1);
    await page.locator('#file-search').fill('');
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
    await page.locator('#changes-list summary').first().waitFor();
    assert.equal(await page.locator('#change-count').textContent(), '1');
    if (!await page.locator('#changes-list details[open]').count()) await page.locator('#changes-list summary').first().click();
    await page.locator('#changes-list .syntax-addition').first().waitFor();
    await page.locator('#workspace-tab-activity').click();
    assert.match(await page.locator('#activity-list').textContent(), /No tool activity/);
    await tapOutside(page, '#workspace-dialog');
    await page.locator('#workspace-button[aria-expanded="false"]').waitFor();
    assert.equal(await page.locator('#prompt-input').inputValue(), 'Keep this draft while browsing the project.');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), firstChat,
      'project drawer navigation does not replace the current chat');

    await page.locator('#new-chat-button').click();
    assert.equal(await prompt.inputValue(), '');
    await prompt.fill('How do I trim a project name?');
    await page.locator('#send-button').click();
    await page.locator('.is-assistant').waitFor();
    const secondChat = await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
    assert.notEqual(secondChat, firstChat);
    await followUp.waitFor();
    const suggested = await followUp.getAttribute('placeholder');
    assert.equal(suggested, trimTip, 'The placeholder comes from the PC response for the selected chat');
    assert.equal(await prompt.inputValue(), '', 'A suggestion is only a placeholder');
    assert.equal(await page.locator('#follow-up-button').count(), 0, 'No separate follow-up message or button');
    assert.equal(await prompt.evaluate(input => getComputedStyle(input, '::placeholder').color), 'rgb(97, 114, 133)');
    assert.ok(await prompt.evaluate(input => input.scrollHeight <= input.clientHeight + 1), 'The full suggestion fits in the composer');
    await screenshot(page, 'mobile-follow-up');
    await prompt.press('Enter');
    assert.equal(await prompt.inputValue(), '', 'Enter never accepts an empty placeholder');
    await prompt.press('Escape');
    assert.equal(await followUp.isVisible(), false);
    await prompt.press('Space');
    assert.equal(await prompt.inputValue(), ' ', 'Space remains ordinary when the recommendation has been dismissed');
    await prompt.fill('');
    await chatPicker.click();
    const firstRow = chats.filter({ hasText: 'Summarize this project.' });
    const secondRow = chats.filter({ hasText: 'How do I trim a project name?' });
    await firstRow.waitFor();
    assert.equal(await chats.count(), 2, 'unused launch chat and prior website sessions stay hidden');
    assert.match(await firstRow.textContent(), /Draft/);
    assert.equal(await secondRow.getAttribute('aria-current'), 'true');
    await screenshot(page, 'mobile-session-chats');
    await firstRow.click();
    await page.locator('.attachment-label').waitFor();
    assert.equal(await prompt.inputValue(), 'Keep this draft while browsing the project.');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), firstChat);
    await chatPicker.click();
    await secondRow.click();
    await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, secondChat);
    await page.locator('.is-assistant pre').waitFor();
    assert.equal(await prompt.inputValue(), '');
    assert.equal(await page.locator('.attachment-label').count(), 0);
    await page.reload();
    await page.locator('.is-assistant pre').waitFor();
    await followUp.waitFor();
    assert.equal(await followUp.getAttribute('placeholder'), suggested);
    const replyID = replies.get(secondChat).at(-1).id;
    const beforeSettings = followUpRequests(secondChat, replyID).length;
    assert.equal(promptPosts().length, 2, 'Switching and suggesting never send prompts');
    await page.locator('#more-button').tap();
    await page.locator('#settings-button').click();
    await page.locator('#show-suggestions').uncheck();
    assert.equal(await followUp.isVisible(), false);
    await page.locator('#show-suggestions').check();
    await tapOutside(page, '#settings-dialog');
    const beforeFollowUp = requests.length;
    await followUp.press('Space');
    await checkSuggestionDraft(page, suggested, beforeFollowUp);
    await prompt.press('Space');
    assert.equal(await prompt.inputValue(), suggested + ' ', 'Typing after acceptance edits the draft');
    await prompt.fill('');
    await followUp.evaluate(input => input.dispatchEvent(new InputEvent('beforeinput', {
      inputType: 'insertText', data: ' ', cancelable: true
    })));
    await checkSuggestionDraft(page, suggested, beforeFollowUp);
    await prompt.fill('');
    await followUp.tap();
    assert.equal(await prompt.inputValue(), '', 'Tapping a suggestion only focuses the composer');
    assert.equal(await prompt.getAttribute('placeholder'), suggested);
    await page.keyboard.type('My own follow-up');
    assert.equal(await prompt.inputValue(), 'My own follow-up', 'Typing after a tap starts an independent message');
    await prompt.fill('');
    await followUp.tap();
    await page.keyboard.press('Space');
    await checkSuggestionDraft(page, suggested, beforeFollowUp);
    assert.equal(followUpRequests(secondChat, replyID).length, beforeSettings,
      'Changing settings, accepting and clearing reuse the same recommendation');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), secondChat);
    assert.equal(await page.locator('.is-assistant').count(), 1, 'Drafting a follow-up retains the current thread');
    assert.equal(await followUp.isVisible(), false);
    await prompt.press('Enter');
    await page.locator('.is-assistant').nth(1).waitFor();
    assert.equal(promptPosts().length, 3);
    assert.equal(promptPosts().at(-1).path, '/api/session/' + secondChat + '/prompt');
    assert.equal(promptPosts().at(-1).body.text, suggested);
    await followUp.waitFor();
    assert.notEqual(await followUp.getAttribute('placeholder'), suggested);
    assert.equal(await followUp.getAttribute('placeholder'), blankTip, 'Strata suggested a different next turn');
    assert.equal(followUpRequests(secondChat, replies.get(secondChat).at(-1).id).length, 1);
    await chatPicker.click();
    await firstRow.click();
    await page.locator('.attachment-label').waitFor();
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), firstChat);
    assert.equal(await page.evaluate(() => JSON.stringify(sessionStorage).includes('Summarize this project')), false);
    assert.equal(promptPosts().length, 3, 'switching never resends prompts');
    await followUp.waitFor();
    assert.equal(await followUp.getAttribute('placeholder'), projectTip, 'Suggestions stay in their own chat');

    await page.locator('#new-chat-button').click();
    await prompt.fill('Private unsent draft');
    await page.locator('#attachment-input').setInputFiles({ name: 'draft.txt', mimeType: 'text/plain', buffer: Buffer.from('Unsent') });
    await page.locator('#attachments').getByText('draft.txt').waitFor();
    const starterPrompt = await starter.getAttribute('data-prompt');
    const beforeStarter = requests.length;
    await starter.tap();
    await checkSuggestionDraft(page, starterPrompt, beforeStarter);
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), 'new');
    assert.equal(await page.locator('#messages .message').count(), 0);
    assert.equal(await page.locator('#attachments').isVisible(), false);
    await screenshot(page, 'mobile-starter-draft');
    const editedStarter = starterPrompt + 'A project name has extra spaces.';
    const nameTip = 'Can you tell whether the spaces are in the saved value?';
    sampleTurns.set(editedStarter, { answer: 'Do the spaces appear after saving or only in the text box?', suggestion: nameTip });
    await page.keyboard.insertText('A project name has extra spaces.');
    await chatPicker.click();
    const starterRow = chats.filter({ hasText: editedStarter });
    await starterRow.waitFor();
    assert.match(await starterRow.textContent(), /Draft/);
    assert.equal(await starterRow.getAttribute('aria-current'), 'true');
    await chats.filter({ hasText: 'Private unsent draft' }).click();
    await page.locator('#attachments').getByText('draft.txt').waitFor();
    assert.equal(await prompt.inputValue(), 'Private unsent draft');
    await chatPicker.click();
    await starterRow.click();
    assert.equal(await prompt.inputValue(), editedStarter);
    assert.equal(promptPosts().length, 3, 'Neither the starter nor switching drafts can submit the prompt');
    await page.locator('#send-button').click();
    await page.locator('.is-assistant').waitFor();
    const starterChat = await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
    assert(![firstChat, secondChat, websiteSession.sessionID].includes(starterChat));
    assert.equal(promptPosts().length, 4, 'Only explicit submission sends the edited starter');
    assert.equal(promptPosts().at(-1).path, '/api/session/' + starterChat + '/prompt');
    assert.deepEqual(promptPosts().at(-1).body.files, []);
    assert.equal(promptPosts().at(-1).body.text, editedStarter);
    assert.equal(await page.locator('.is-user').count(), 1);
    await followUp.waitFor();
    assert.equal(await followUp.getAttribute('placeholder'), nameTip);
    // A later answer can resolve a starter after Strata asks for clarification.
    const solutionTip = 'Will spaces between the words in my project name stay intact?';
    followUps.set('msg_solution', solutionTip);
    replies.get(starterChat).push({ id: 'msg_solution', type: 'assistant', model: localModel,
      time: { created: Date.now() + 2, completed: Date.now() + 3 }, content: [
        { type: 'text', text: 'Here is a solution.' },
        { type: 'text', text: 'Use `trim()` and compare the lengths before and after.' }
      ] });
    update(starterChat);
    await page.getByPlaceholder(solutionTip, { exact: true }).waitFor();
    assert.equal(followUpRequests(starterChat, 'msg_solution').length, 1);
    assert.equal(promptPosts().length, 4, 'Getting a recommendation never submits a prompt');
    await chatPicker.click();
    await chats.filter({ hasText: 'Private unsent draft' }).click();
    await page.locator('#attachments').getByText('draft.txt').waitFor();
    assert.equal(await prompt.inputValue(), 'Private unsent draft');
    assert.equal(await followUp.isVisible(), false);
    await chatPicker.click();
    await firstRow.click();
    await page.locator('.attachment-label').waitFor();

    const records = Array.from({ length: 51 }, (_, i) => ({
      id: 'page-' + i, type: 'user', text: 'Page item ' + i, time: { created: i + 1 }
    }));
    replies.set(firstChat, records.slice(0, 50));
    modelStatus = { state: 'loading', stage: 'weights', step: 2, steps: 4, elapsedSeconds: 9 };
    await page.reload();
    await page.locator('[data-message-id="page-49"]').waitFor();
    await page.locator('#conversation').evaluate(node => { node.scrollTop = 0; });
    await page.locator('#jump-latest').click();
    await page.locator('#jump-latest').waitFor({ state: 'hidden' });
    assert.equal(await page.locator('#older-messages').count(), 0, 'Even a full final page has no earlier messages');
    await checkPinnedLoading(page);
    await page.setViewportSize({ width: 1200, height: 800 });
    await page.reload();
    await page.locator('#workspace-dialog[open]').waitFor();
    await page.locator('[data-message-id="page-49"]').waitFor();
    await checkPinnedLoading(page);
    await page.setViewportSize({ width: 390, height: 844 });
    modelStatus = { state: 'ready', stage: 'ready', step: 4, steps: 4, elapsedSeconds: null };
    replies.set(firstChat, records);
    await page.reload();
    await page.locator('#older-messages').click();
    await page.locator('[data-message-id="page-0"]').waitFor();
    assert.equal(await page.locator('.message').count(), 51);
    assert.equal(await page.locator('#older-messages').count(), 0, 'Only show the control for nonempty pages');
    nextLaunch();
    await page.reload();
    await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, websiteSession.sessionID);
    assert.equal(await page.locator('#messages .message').count(), 0, 'a second login opens the new blank server chat');
    assert.equal(await page.locator('#prompt-input').inputValue(), '');
    assert.equal(await page.locator('#chat-title').textContent(), 'Strata');
    assert(sessions.has(firstChat) && sessions.has('ses_history'), 'older backend records are preserved');
    await chatPicker.click();
    await chats.first().waitFor();
    assert.equal(await chats.count(), 1);
    assert.equal(await secondRow.count(), 0);
    await page.keyboard.press('Escape');
    await page.locator('#prompt-input').fill('First prompt in this new login.');
    await prompt.evaluate(input => input.dispatchEvent(new InputEvent('beforeinput', {
      inputType: 'insertLineBreak', cancelable: true
    })));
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
    assert.equal(await followUp.isVisible(), false, 'Approvals take priority over suggestions');
    assert.equal(await page.locator('#permissions img').count(), 0);
    assert.equal(await page.evaluate(() => window.fixtureInjected), undefined);
    await screenshot(page, 'mobile-approval');
    // Wait for the approval refresh to rebuild the remaining form before
    // typing, even if the resolved permission card disappeared immediately.
    const formRefresh = page.waitForResponse(response => !permissions.length && response.url().endsWith('/form'));
    await page.getByRole('button', { name: 'Allow once', exact: true }).click();
    await (await formRefresh).finished();
    await page.getByRole('button', { name: 'Allow once', exact: true }).waitFor({ state: 'hidden' });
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
    await page.waitForFunction(text => [...document.querySelectorAll('.is-user .message__content p')].some(node => node.textContent === text),
      'Keep this website request on Strata.');
    assert.equal(sessions.get(currentChat).model.providerID, 'strata', 'a changed backing model is corrected before sending');
    assert(requests.filter(request => request.body?.model).every(request => request.body.model.providerID === 'strata'),
      'all explicit model writes select Strata');
    assert(!requests.some(request => request.method === 'GET' && request.path === '/api/session'), 'the mobile UI never lists older chats');
    await page.locator('#workspace-button').click();
    await page.getByRole('button', { name: 'Close workspace' }).click();
    await page.locator('#workspace-dialog').waitFor({ state: 'hidden' });
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), currentChat);
    nextLaunch();
    await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })));
    await page.waitForFunction(id => sessionStorage.getItem('opencode-mobile-session') === id, websiteSession.sessionID);
    assert.equal(await page.locator('#messages .message').count(), 0, 'browser Back revalidates the login before restoring old content');
    await page.locator('#new-chat-button').click();
    await page.reload();
    await page.locator('#connection-status:not(.is-offline)').waitFor({ state: 'attached' });
    assert.equal(await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session')), 'new',
      'an explicitly blank New chat stays blank across same-login reload');

    await layout(page, 390, 844);
    await layout(page, 320, 720);
    await layout(page, 390, 420);
    await layout(page, 320, 360);
    await page.setViewportSize({ width: 1200, height: 800 });
    await page.reload();
    await page.locator('#workspace-dialog[open] #files-list button').first().waitFor();
    await checkWorkspaceControls(page);
    await page.getByRole('button', { name: 'src Folder', exact: true }).click();
    await page.getByRole('button', { name: 'app.js File', exact: true }).waitFor();
    const desktopDrawer = await page.locator('#workspace-dialog').boundingBox();
    const desktopChat = await page.locator('#conversation').boundingBox();
    assert.ok(desktopDrawer.x + desktopDrawer.width <= desktopChat.x + 1);
    const explainFile = page.getByRole('button', { name: 'Explain a file' });
    const beforeDesktopStarter = requests.length;
    await explainFile.click();
    await checkSuggestionDraft(page, await explainFile.getAttribute('data-prompt'), beforeDesktopStarter);
    await prompt.fill('How do I trim a project name?');
    await page.locator('#send-button').click();
    await page.locator('.is-assistant').first().waitFor();
    await followUp.waitFor();
    await screenshot(page, 'desktop-conversation');
    const desktopSuggestion = await followUp.getAttribute('placeholder');
    const beforeDesktopFollowUp = requests.length;
    await followUp.click();
    assert.equal(await prompt.inputValue(), '', 'Clicking the composer never accepts its suggestion');
    assert.equal(await prompt.getAttribute('placeholder'), desktopSuggestion);
    await page.keyboard.press('Space');
    await checkSuggestionDraft(page, desktopSuggestion, beforeDesktopFollowUp);
    await prompt.fill('');
    await chatPicker.click();
    await secondRow.waitFor();
    await page.locator('#start-chat').click();
    await prompt.fill('Unsent local draft');
    await chatPicker.click();
    await secondRow.click();
    await page.locator('.is-assistant pre').waitFor();
    await chatPicker.click();
    await chats.filter({ hasText: 'Unsent local draft' }).click();
    await page.waitForFunction(() => document.getElementById('prompt-input').value === 'Unsent local draft');
    await chatPicker.click();
    await secondRow.click();
    await page.locator('.is-assistant pre').waitFor();
    assert.equal(await page.locator('.is-assistant pre').getAttribute('data-lines'), '1\n2\n3\n4\n5');
    await prompt.fill('Unsent draft');
    await chatPicker.click();
    await secondRow.waitFor();
    await page.mouse.click(8, 8);
    await page.locator('#chats-dialog').waitFor({ state: 'hidden' });
    // The fixture is top level, so its parent window is the page itself.
    const siteTap = origin => page.evaluate(site => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'opencode:dismiss' }, origin: site, source: parent
      }));
    }, origin);
    await page.locator('#more-button').click();
    await siteTap('https://untrusted.example');
    assert.equal(await page.locator('#more-options').isVisible(), true);
    await siteTap('https://www.danielshort.me');
    await page.locator('#more-options').waitFor({ state: 'hidden' });
    await page.locator('#connection-status').click();
    await siteTap('https://www.danielshort.me');
    await page.locator('#hardware-dialog').waitFor({ state: 'hidden' });
    assert.equal(await page.locator('#workspace-dialog').isVisible(), true, 'Outside clicks leave the desktop sidebar open');
    assert.equal(await prompt.inputValue(), 'Unsent draft');
    await page.locator('#workspace-button').click();
    await page.locator('#workspace-dialog').waitFor({ state: 'hidden' });
    const source = await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
    await page.getByRole('button', { name: 'Edit prompt in a new branch' }).click();
    await prompt.fill('Show me another example.');
    await page.locator('#send-button').click();
    await page.getByText('Show me another example.', { exact: true }).waitFor();
    await page.locator('#editing-prompt').waitFor({ state: 'hidden' });
    assert.equal(await page.locator('.is-user').count(), 1, 'Editing the first prompt starts a branch with no copied messages');
    const running = await page.evaluate(() => sessionStorage.getItem('opencode-mobile-session'));
    assert.notEqual(running, source);
    assert.equal(sessions.get(running).fork.sessionID, source);
    assert.equal(replies.get(source).length, 2);
    sessions.get(running).time.busy = 10;
    replies.get(running).at(-1).content.push({ type: 'tool', name: 'read', state: { status: 'running', input: { filePath: 'src/app.js' } } });
    update(running);
    await page.getByText('Reading app.js', { exact: true }).waitFor();
    assert.equal(await followUp.isVisible(), false, 'No follow-up while Strata is working');
    const activityBox = await page.locator('#turn-status').boundingBox();
    const scrollBox = await page.locator('#conversation').boundingBox();
    assert.equal(activityBox.y + activityBox.height, scrollBox.y, 'Response activity stays above the scrollable messages');
    await page.locator('#turn-activity').click();
    await page.locator('#activity-list summary').first().waitFor();
    sessions.get(running).time.idle = 12;
    update(running);
    await page.locator('#turn-status').waitFor({ state: 'hidden' });
    await checkDelayedSuggestions(page);
    await checkBranching(page);
    await checkStreaming(page);
    const expired = statusResponse(401);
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
    assert.equal(await starter.isDisabled(), true, 'Starters also require Strata');
    assert.equal(await page.locator('#connection-status.is-offline').count(), 1);
    assert.equal(await page.locator('#model-button, #model-dialog').count(), 0);
    assert(!requests.some(request => request.path === '/api/project'),
      'reloads, workspace navigation and subsequent logins never request project history');
    assert.deepEqual(errors, []);
    assert(!requests.some(request => request.path === '/website-start'), 'Chat never opens the native workspace');
    console.log('Mobile OpenCode passed compact header, outside dismissal, editable starter and follow-up drafts, growing composer, reply copy feedback, Strata-only selection, fresh login isolation, same-login reload, hidden history, no cloud fallback, staged loading, expired-session cleanup, send/reply, project files/changes/activity, retries, approvals and safe rendering.');
    console.log('Layouts passed at 390×844, 320×720, 390×420, and 320×360. Screenshots saved to ' + output);
  } finally {
    await browser.close();
    for (const socket of sockets) socket.destroy();
    await new Promise(resolve => server.close(resolve));
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
