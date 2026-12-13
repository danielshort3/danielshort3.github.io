'use strict';

const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
const { EventEmitter } = require('node:events');
const { test } = require('node:test');
const { BedrockRuntimeClient } = require('@aws-sdk/client-bedrock-runtime');
const home = require('../../api/_lib/home-processing');
const demos = require('../../api/_lib/demo-proxy');
const usage = require('../../api/_lib/processing-usage');
const { HOME_EMBED_MODEL, HOME_EMBED_DIMENSIONS } = require('../../api/_lib/chatbot-corpus');

const routes = {
  shape: 'predict', 'digit-generator': 'generate', handwriting: 'score',
  minesweeper: 'solve', nonogram: 'solve', 'smart-sentence': 'rank'
};

test('only final website inferences record a provider and reason', async t => {
  const saved = process.env;
  process.env = {
    VERCEL_ENV: 'production', VERCEL: '1', AWS_AUTH_MODE: 'static',
    DEMO_PROXY_MODE: 'iam', DEMO_REQUIRE_DDB_RATE_LIMIT: 'false', DEMO_AWS_REGION: 'us-east-2',
    CHATBOT_AWS_REGION: 'us-west-2',
    DEMO_AWS_ACCESS_KEY_ID: 'fixture', DEMO_AWS_SECRET_ACCESS_KEY: 'fixture',
    CHATBOT_AWS_ACCESS_KEY_ID: 'fixture', CHATBOT_AWS_SECRET_ACCESS_KEY: 'fixture',
    HOME_PROCESSING_MODE: 'home-first', HOME_PROCESSING_SECRET: randomBytes(32).toString('hex'),
    HOME_PROCESSING_PROJECTS: [...Object.keys(routes), 'ask-daniel'].join(',')
  };
  t.after(() => {
    process.env = saved;
    demos._internal.setClientFactoryForTests(null);
  });
  for (const project of [...Object.keys(routes), 'pizza-tips']) {
    process.env['DEMO_' + project.toUpperCase().replace(/-/g, '_') + '_FUNCTION_ARN'] =
      'arn:aws:lambda:us-east-2:123456789012:function:fixture';
  }
  const records = [];
  const ids = new Set();
  const steps = [];
  let request;
  let homeTrace;
  let scenario = 'normal';
  let writeFailure = false;
  let allowed = true;
  t.mock.method(console, 'info', () => {});
  t.mock.method(usage, 'recordUsage', async event => {
    records.push(event);
    steps.push('usage');
    if (writeFailure) throw new Error('Unavailable fixture');
  });
  t.mock.method(require('../../api/_lib/chatbot-rate-limit'), 'checkChatbotRateLimit', async () => ({ allowed, payload: {} }));
  t.mock.method(require('../../api/_lib/chatbot-logs'), 'recordChatbotLog', async () => ({ logId: 'fixture' }));
  const chatbot = require('../../api/chatbot');
  const answer = 'Read [Ask Daniel](/portfolio/ask-daniel).';
  const chatCalls = [];
  let tokens = { inputTokens: 2500, outputTokens: 125 };
  t.mock.method(BedrockRuntimeClient.prototype, 'send', async command => {
    chatCalls.push(command.constructor.name);
    if (scenario === 'failed') throw new Error('Unavailable fixture');
    if (command.constructor.name === 'ConverseStreamCommand') {
      return { stream: [{ contentBlockDelta: { delta: { text: answer } } }, { metadata: { usage: tokens } }] };
    }
    return { output: { message: { content: [{ text: answer }] } }, usage: tokens };
  });
  let cloudCalls = 0;
  demos._internal.setClientFactoryForTests(() => ({ lambda: { async send() {
    cloudCalls++;
    return { Payload: Buffer.from(scenario === 'failed' ? '{"statusCode":500}' : '{"result":"fixture"}') };
  } } }));
  t.mock.method(global, 'fetch', async (_, options) => {
    const { operation, payload, traceId } = JSON.parse(options.body);
    homeTrace = traceId;
    const respond = (...frames) => new Response([{ accepted: true }, ...frames].map(frame => JSON.stringify(frame) + '\n').join(''));
    if (scenario === 'busy' || scenario === 'failed') return respond({ error: 'busy' });
    if (scenario === 'error-body') return respond({ result: { ok: false, error: 'fixture' } });
    if (operation === 'embed') {
      return respond({ result: {
        modelId: HOME_EMBED_MODEL, dimensions: HOME_EMBED_DIMENSIONS,
        version: scenario === 'invalid-index' ? 'stale' : payload.version,
        scores: payload.documents.map(text => text.includes('/portfolio/ask-daniel') ? 0.9 : 0)
      } });
    }
    if (operation === 'chat') {
      if (scenario === 'generation-paused') return respond({ error: 'paused' });
      if (scenario === 'interrupted') return respond({ token: 'Unfinished' }, { error: 'unavailable' });
      if (scenario === 'refusal') return respond({ result: { answer: "I couldn't find that in Daniel's published pages." } });
      return respond({ token: answer.slice(0, 5) }, { token: answer.slice(5) }, { result: { answer, usage: tokens } });
    }
    return respond({ result: { statusCode: 200, body: { result: 'fixture' } } });
  });

  function expectUsage(project, provider, reason, expectedStatus = 'ok', priced = true) {
    assert.equal(records.length, 1);
    const { eventId, traceId, req, ms, pcMs, region, status, usd, ...fields } = records.shift();
    assert.match(eventId, /^[a-f0-9]{32}$/);
    assert.equal(traceId, eventId);
    assert.equal(status, expectedStatus);
    assert.equal(usd, project === 'ask-daniel' && status === 'ok' && priced ? 0.00018 : undefined);
    assert.equal(req, request);
    assert(Number.isInteger(ms) && ms >= 0);
    if (homeTrace) {
      assert.equal(traceId, homeTrace);
      assert(Number.isInteger(pcMs) && pcMs >= 0 && pcMs <= ms);
    } else {
      assert.equal(pcMs, undefined);
    }
    assert.equal(region, provider === 'home' ? undefined : project === 'ask-daniel' ? 'us-west-2' : 'us-east-2');
    assert(!ids.has(eventId));
    ids.add(eventId);
    assert.deepEqual(fields, { project, provider, reason });
  }
  async function invoke(project, operation = routes[project], method = 'POST', body = { query: 'fixture' }) {
    homeTrace = null;
    const req = Object.assign(new EventEmitter(), {
      method, body, url: '/api/' + project,
      headers: { host: 'www.danielshort.me', origin: 'https://www.danielshort.me', 'x-request-id': 'visitor-id' }
    });
    request = req;
    const res = Object.assign(new EventEmitter(), {
      setHeader() {}, end() {}, write(data) { steps.push(JSON.parse(data).type); }
    });
    if (project === 'ask-daniel') await chatbot(req, res);
    else await demos.handleDemoRequest(req, res, [project, operation]);
    return res.statusCode;
  }
  const ask = (stream = false, message = 'How does the website assistant work?') =>
    invoke('ask-daniel', null, 'POST', { message, stream });

  for (const project of Object.keys(routes)) {
    assert.equal(await invoke(project), 200);
    expectUsage(project, 'home', 'direct');
  }
  assert.equal(await invoke('shape', 'health', 'GET'), 200);
  assert.equal(await invoke('shape', 'warmup'), 200);
  assert.equal(await invoke('shape', 'predict', 'OPTIONS'), 204);
  assert.equal(await invoke('pizza-tips', 'predict'), 200);
  assert.equal(await invoke('smart-sentence', 'rank', 'POST', {}), 400);
  scenario = 'error-body';
  assert.equal(await invoke('shape'), 200);
  expectUsage('shape', 'home', 'invalid-response', 'failed');
  scenario = 'failed';
  assert.equal(await invoke('shape'), 500);
  expectUsage('shape', 'aws', 'failed', 'failed');
  assert.equal(await ask(), 200);
  expectUsage('ask-daniel', 'aws', 'failed', 'failed');
  assert.deepEqual(records, []);
  scenario = 'busy';
  assert.equal(await invoke('shape'), 200);
  expectUsage('shape', 'aws', 'busy');
  process.env.HOME_PROCESSING_SHAPE_PERCENT = '0';
  assert.equal(await invoke('shape'), 200);
  expectUsage('shape', 'aws', 'rollout');
  delete process.env.HOME_PROCESSING_SHAPE_PERCENT;

  for (const [state, reason] of [['busy', 'busy'], ['invalid-index', 'invalid-index'], ['generation-paused', 'paused']]) {
    scenario = state;
    chatCalls.length = 0;
    assert.equal(await ask(true), 200);
    expectUsage('ask-daniel', 'aws', reason);
    assert(chatCalls.includes('ConverseStreamCommand') && chatCalls.includes('ConverseCommand'));
  }
  scenario = 'normal';
  steps.length = 0;
  assert.equal(await ask(true), 200);
  assert.deepEqual(steps, ['meta', 'token', 'token', 'usage', 'done']);
  expectUsage('ask-daniel', 'home', 'direct');
  assert.equal(await ask(), 200);
  expectUsage('ask-daniel', 'home', 'direct');
  for (const invalid of [null, { inputTokens: '2500', outputTokens: 125 },
    { inputTokens: 2500, outputTokens: -1 }, { inputTokens: 2500, outputTokens: 125, cacheReadInputTokens: 100 }]) {
    tokens = invalid;
    assert.equal(await ask(), 200);
    expectUsage('ask-daniel', 'home', 'direct', 'ok', false);
  }
  tokens = { inputTokens: 2500, outputTokens: 125 };
  process.env.CHATBOT_BEDROCK_MODEL_ID = 'us.amazon.nova-pro-v1:0';
  assert.equal(await ask(), 200);
  expectUsage('ask-daniel', 'home', 'direct', 'ok', false);
  scenario = 'busy';
  assert.equal(await ask(), 200);
  expectUsage('ask-daniel', 'aws', 'busy', 'ok', false);
  delete process.env.CHATBOT_BEDROCK_MODEL_ID;
  scenario = 'normal';
  assert.equal(await ask(false, 'Show me the tools'), 200);
  assert.equal(await ask(false, 'Show the private archive'), 200);
  scenario = 'refusal';
  assert.equal(await ask(), 200);
  scenario = 'interrupted';
  assert.equal(await ask(true), 200);
  expectUsage('ask-daniel', 'home', 'unavailable', 'failed');
  allowed = false;
  assert.equal(await ask(), 429);
  allowed = true;
  scenario = 'normal';
  process.env.HOME_PROCESSING_DIAGNOSTIC = '1';
  assert.equal(await invoke('shape'), 200);
  delete process.env.HOME_PROCESSING_DIAGNOSTIC;
  process.env.VERCEL_ENV = 'development';
  assert.equal(await ask(), 200);
  process.env.VERCEL_ENV = 'production';
  assert.deepEqual(records, []);

  writeFailure = true;
  const before = cloudCalls;
  assert.equal(await invoke('shape'), 200);
  assert.equal(cloudCalls, before);
  expectUsage('shape', 'home', 'direct');
  assert.equal(await ask(true), 200);
  expectUsage('ask-daniel', 'home', 'direct');
  homeTrace = null;
  const trace = home.createTrace('shape', { req: request });
  await Promise.all([trace.recordInference('home', 'direct'), trace.recordInference('home', 'direct')]);
  expectUsage('shape', 'home', 'direct');
});
