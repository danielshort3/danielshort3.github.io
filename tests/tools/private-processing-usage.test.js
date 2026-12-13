'use strict';

const { after, test } = require('node:test');
const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
const { S3Client } = require('@aws-sdk/client-s3');
const { TranscribeClient } = require('@aws-sdk/client-transcribe');
const { DynamoDBDocumentClient } = require('@aws-sdk/lib-dynamodb');
// The local transcription handler captures the environment object at import.
// Keep it isolated and populate that same object for each request fixture.
const originalEnvironment = process.env;
const fixtureEnvironment = {};
process.env = fixtureEnvironment;
after(() => { process.env = originalEnvironment; });
const route = require('../../api/tools/[...slug]');
const usage = require('../../api/_lib/processing-usage');
const { COOKIE_NAME, createSessionFromClaims } = require('../../api/_lib/tools-auth-session');
const { reportLocalAcceptance } = require('../../js/tools/whisper-transcribe-monitor');

const fixtureFile = {
  filename: 'private-fixture.mp3', format: 'mp3', bytes: 1024, durationSeconds: 60, contentType: 'audio/mpeg'
};

function fixture(t){
  const key = () => randomBytes(32).toString('base64url');
  Object.assign(fixtureEnvironment, {
    NODE_ENV: 'test', TOOLS_SESSION_SECRETS: key(), TOOLS_ADMIN_GROUPS: 'admin',
    HOME_GPU_WATERMARK_SECRET: key(), HOME_GPU_WATERMARK_ORIGIN: 'https://daniel-pc.tail9686c5.ts.net:8443',
    OPENCODE_LAUNCH_SECRET: key(), LOCAL_TRANSCRIBE_SHARED_SECRET: key(),
    AWS_AUTH_MODE: 'static', AWS_REGION: 'us-east-2', TRANSCRIBE_AWS_ACCESS_KEY_ID: 'fixture',
    TRANSCRIBE_AWS_SECRET_ACCESS_KEY: 'fixture', TRANSCRIBE_UPLOAD_BUCKET: 'fixture-bucket',
    TRANSCRIBE_SIGNING_SECRET: key(), TRANSCRIBE_DDB_TABLE: 'fixture-table'
  });
  t.after(() => {
    for (const name of Object.keys(fixtureEnvironment)) delete fixtureEnvironment[name];
  });
  const cookie = groups => COOKIE_NAME + '=' + createSessionFromClaims({
    sub: 'fixture-owner', 'cognito:groups': groups
  }).value;
  const admin = cookie(['admin']);
  const member = cookie([]);
  const events = [];
  t.mock.method(usage, 'recordUsage', async event => events.push(event));
  const request = async (path, body = {}, options = {}) => {
    const res = {
      setHeader() {},
      end(data) { this.body = JSON.parse(data); }
    };
    await route({
      url: '/api/tools/' + path, method: options.method || 'POST', body, query: options.query || {},
      headers: {
        'content-type': 'application/json', 'x-forwarded-proto': 'https', 'sec-fetch-site': 'same-origin',
        host: 'www.danielshort.me', origin: 'https://www.danielshort.me', cookie: admin, ...options.headers
      }
    }, res);
    return res;
  };
  return { events, request, member };
}

test('PC-only apps count distinct successful launch authorizations without exposing bearer tickets', async t => {
  const { events, request, member } = fixture(t);
  for (const project of ['opencode', 'watermark-remover']) {
    const path = project === 'opencode' ? 'opencode/launch' : project;
    const count = events.length;
    assert.equal((await request(path, {}, { headers: { cookie: member } })).statusCode, 403);
    assert.equal(events.length, count);
    const launch = await request(path);
    assert.equal(launch.statusCode, 200);
    const { jti } = JSON.parse(Buffer.from(launch.body.ticket.split('.')[0], 'base64url'));
    assert.deepEqual(events[count], { project, provider: 'home', reason: 'direct', eventId: jti });
    await request(path);
    assert.equal(events.length, count + 2);
    assert.notEqual(events[count + 1].eventId, jti);
  }
  usage.recordUsage.mock.mockImplementation(async () => { throw new Error('Unavailable'); });
  for (const path of ['opencode/launch', 'watermark-remover']) {
    assert.equal((await request(path)).statusCode, 200);
  }
});

test('only same-origin administrators can report a PC job after acceptance, never on ticket issue', async t => {
  const { events, request, member } = fixture(t);
  const ticket = await request('transcribe/local-ticket', fixtureFile);
  assert.equal(ticket.statusCode, 200);
  const jobId = ticket.body.job.id;
  const path = 'transcribe/local-accepted';
  const receive = async (body, options) => (await request(path, body, options)).statusCode;
  assert.equal(await receive({ jobId }, { method: 'GET' }), 405);
  assert.equal(await receive({ jobId }, { headers: { cookie: '' } }), 401);
  assert.equal(await receive({ jobId }, { headers: { cookie: member } }), 403);
  assert.equal(await receive({ jobId }, { headers: { origin: 'https://example.test' } }), 403);
  assert.equal(await receive({ jobId }, { headers: { 'sec-fetch-site': 'cross-site' } }), 403);
  assert.equal(await receive({ jobId }, { headers: { 'content-type': 'text/plain' } }), 415);
  assert.equal((await request(path + '/extra', { jobId })).statusCode, 404);
  for (const bad of [{ jobId: [jobId] }, { jobId: '123' }, { jobId, provider: 'aws' },
    { jobId, reason: 'offline' }, { jobId, project: 'opencode' }, { jobId, filename: fixtureFile.filename }]) {
    assert.equal(await receive(bad), 400);
  }
  assert.deepEqual(events, []);
  const sent = [];
  await reportLocalAcceptance(jobId, async (url, options) => {
    sent.push({ url, ...options });
    return request(path, JSON.parse(options.body));
  });
  assert.equal(sent.length, 1);
  assert.equal(sent[0].url, '/api/tools/transcribe/local-accepted');
  assert.equal(sent[0].method, 'POST');
  assert.deepEqual(JSON.parse(sent[0].body), { jobId });
  assert.deepEqual(events, [{ project: 'file-transcriber', provider: 'home', reason: 'direct', eventId: jobId }]);
  await reportLocalAcceptance(jobId, async () => { throw new Error('Offline'); });
  usage.recordUsage.mock.mockImplementation(() => { throw new Error('Unavailable'); });
  assert.equal(await receive({ jobId }), 200);
});

function mockAws(t, delayed){
  const runtime = { starts: 0, job: null, record: null };
  t.mock.method(S3Client.prototype, 'send', async command => {
    assert.equal(command.constructor.name, 'HeadObjectCommand');
    return { ContentLength: fixtureFile.bytes, ContentType: fixtureFile.contentType };
  });
  t.mock.method(DynamoDBDocumentClient.prototype, 'send', async command => {
    const { input } = command;
    if (input.TransactItems) {
      runtime.record = input.TransactItems.find(x => x.Put?.Item?.entityType === 'transcribe_run').Put.Item;
      return {};
    }
    if (command.constructor.name === 'GetCommand') return { Item: runtime.record };
    if (input.Key.sk.startsWith('RUN#')) {
      runtime.record = { ...runtime.record, jobCreated: true, state: 'RUNNING', lastJobSeenAt: Date.now() / 1000 };
      return { Attributes: runtime.record };
    }
    return {};
  });
  t.mock.method(TranscribeClient.prototype, 'send', async command => {
    if (command.constructor.name === 'StartTranscriptionJobCommand') {
      runtime.starts++;
      runtime.job = { ...command.input, TranscriptionJobStatus: 'IN_PROGRESS' };
      if (delayed) throw new Error('Interrupted start response');
    } else if (delayed && !runtime.visible) {
      throw new Error('Not confirmed yet');
    }
    return { TranscriptionJob: runtime.job };
  });
  return runtime;
}

for (const delayed of [false, true]) {
  test('AWS counts one approved job after ' + (delayed ? 'delayed confirmation' : 'direct acceptance') +
    ' despite polling, retries or a failed usage store', async t => {
    const { events, request } = fixture(t);
    const runtime = mockAws(t, delayed);
    // Sign a synthetic upload locally. Every cloud client is stubbed above.
    const presign = await request('transcribe/presign', fixtureFile);
    assert.equal(presign.statusCode, 200);
    const { quoteToken } = presign.body;
    assert.deepEqual(events, []);
    usage.recordUsage.mock.mockImplementation(async event => {
      events.push(event);
      throw new Error('Usage storage unavailable');
    });
    const start = () => request('transcribe/start', { quoteToken });
    const result = await start();
    assert.equal(result.statusCode, delayed ? 202 : 200);
    assert.equal(events.length, delayed ? 0 : 1);
    runtime.visible = true;
    for (let i = 0; i < 3; i++) {
      const res = await request('transcribe/status', {}, { method: 'GET', query: { run: result.body.runToken } });
      assert.equal(res.statusCode, 200);
      assert.equal(res.body.status, 'IN_PROGRESS');
    }
    assert.equal((await start()).body.idempotent, true);
    assert.equal(runtime.starts, 1);
    assert.deepEqual(events, [{
      project: 'file-transcriber', provider: 'aws', reason: 'approved', eventId: result.body.jobName,
      usd: result.body.estimatedCostUsd, region: 'us-east-2'
    }]);
  });
}
