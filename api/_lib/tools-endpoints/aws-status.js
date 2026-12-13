'use strict';

const { InvokeCommand, LambdaClient } = require('@aws-sdk/client-lambda');
const { resolveAwsCredentials } = require('../aws-credentials');
const { isToolsAdminClaims } = require('../short-links');
const { sendJson } = require('../tools-api');
const { assertSameOriginRequest, authenticateToolsRequest } = require('../tools-auth-session');

const { loadStatusCatalog } = require('../aws-status-catalog');
const { sanitizeSnapshot } = require('../aws-status-snapshot');
const home = require('../home-processing');
const usageStore = require('../processing-usage');
const { getLocalTranscribeConfig } = require('../local-transcribe')._internal;
const { getWorkerOrigin } = require('./watermark-remover');

const REGION = 'us-east-2';
const CACHE_MS = 60_000;
const MAX_PAYLOAD_BYTES = 448 * 1024;
// The private tools participate in status reporting only. They must never be
// added to the public gateway's inference allowlist.
const PRIVATE_IDS = new Set(['file-transcriber', 'watermark-remover', 'opencode', 'archive']);
const HOME_IDS = new Set(usageStore.PROJECTS);
const MODES = new Set(['home-first', 'home-only', 'aws-only']);
const DECLINES = new Set(['busy', 'disabled', 'paused', 'stopped', 'unavailable']);
const HOME_STATES = new Set([...DECLINES, 'ready', 'running', 'warming', 'diagnostic', 'unknown']);
const OUTCOMES = new Set([...DECLINES, 'completed', 'rejected']);

function readHomeStatus() {
  return home.invoke({ project: 'system', operation: 'status', payload: {}, timeoutMs: 3500 });
}

function websiteRoute(id) {
  const env = process.env;
  const hasKey = key => Buffer.byteLength(env[key] || '') >= 32;
  if (id === 'file-transcriber') return getLocalTranscribeConfig().configured ? 'approval' : 'not-configured';
  if (id === 'watermark-remover') {
    return getWorkerOrigin(env) && hasKey('HOME_GPU_WATERMARK_SECRET') ? 'home-only' : 'not-configured';
  }
  if (id === 'opencode') return hasKey('OPENCODE_LAUNCH_SECRET') ? 'home-only' : 'not-configured';
  if (id === 'archive') {
    const mode = env.HOME_ARCHIVE_MODE || 'home-first';
    return env.VERCEL_ENV === 'production' && hasKey('HOME_ARCHIVE_SECRET') &&
      /^[a-f0-9]{24}$/.test(env.HOME_ARCHIVE_IDENTITY || '') && MODES.has(mode) ? mode : 'aws-only';
  }
  const mode = home.mode(id);
  if (mode === 'aws-only') return home.mode(id, true) !== 'aws-only' ? 'admin' : mode;
  if (mode === 'home-first') {
    const key = 'HOME_PROCESSING_' + id.toUpperCase().replace(/-/g, '_') + '_PERCENT';
    const percent = Number(env[key] ?? env.HOME_PROCESSING_PERCENT ?? 100);
    if (!Number.isInteger(percent) || percent <= 0 || percent > 100) return 'admin';
    if (percent < 100) return 'limited';
  }
  return mode;
}

function overview(gateway, usage) {
  const readings = new Map(gateway?.projects.map(row => [row.id, row]));
  const projects = Array.from(HOME_IDS, id => ({
    id, website: websiteRoute(id), adminOnly: PRIVATE_IDS.has(id),
    ...(readings.get(id) || { state: 'unknown', configured: null })
  }));
  return {
    state: gateway?.state || (home.mode('system') === 'aws-only' ? 'unconfigured' : 'unavailable'),
    checkedAt: gateway?.checkedAt || null,
    projects, usage, history: gateway?.history || [], chatEvaluation: gateway?.chatEvaluation || null
  };
}

function sanitizeHome(raw) {
  const now = Date.now();
  if (!Number.isSafeInteger(raw?.updated) || Math.abs(raw.updated - now) > 120000 ||
      typeof raw.paused !== 'boolean' || !raw.projects || typeof raw.projects !== 'object' ||
      Array.isArray(raw.projects)) return null;
  const time = value => Number.isSafeInteger(value) && value > 0 && value <= raw.updated + 60000
    ? new Date(value).toISOString() : null;
  const count = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
  const services = [];
  for (const id of HOME_IDS) {
    const item = raw.projects[id];
    if (!MODES.has(item?.mode) || !HOME_STATES.has(item.state)) continue;
    services.push({
      id,
      configured: typeof item.configured === 'boolean' ? item.configured : null,
      mode: item.mode,
      state: item.state,
      completed: count(item.completed),
      declined: count(item.declined),
      lastSuccess: time(item.lastSuccess),
      lastReason: DECLINES.has(item.lastReason) ? item.lastReason : null
    });
  }
  if (!services.length) return null;
  const history = [];
  for (const event of Array.isArray(raw.history) ? raw.history.slice(-12).reverse() : []) {
    if (!HOME_IDS.has(event?.id) || !OUTCOMES.has(event.outcome) || !time(event.at)) continue;
    history.push({ id: event.id, at: time(event.at), outcome: event.outcome, ms: count(event.ms) });
  }
  const trial = raw.chatEvaluation;
  let chatEvaluation = null;
  if (trial && typeof trial.time === 'string' && time(Date.parse(trial.time)) &&
      count(trial.supported) > 0 && count(trial.expectedPageCited) !== null && trial.expectedPageCited <= trial.supported &&
      count(trial.unsupported) > 0 && count(trial.exactRefusals) !== null && trial.exactRefusals <= trial.unsupported &&
      count(trial.missedDeadline) !== null && trial.missedDeadline <= trial.supported + trial.unsupported) {
    chatEvaluation = {
      time: time(Date.parse(trial.time)), supported: trial.supported, expectedPageCited: trial.expectedPageCited,
      unsupported: trial.unsupported, exactRefusals: trial.exactRefusals, missedDeadline: trial.missedDeadline
    };
  }
  return { state: raw.paused ? 'paused' : 'online', checkedAt: time(raw.updated), projects: services, history, chatEvaluation };
}

async function readAwsStatus() {
  const functionArn = String(process.env.AWS_STATUS_FUNCTION_ARN || '').trim();
  const roleArn = String(process.env.AWS_STATUS_AWS_ROLE_ARN || '').trim();
  const fn = /^arn:aws:lambda:us-east-2:(\d{12}):function:website-aws-status$/.exec(functionArn);
  if (process.env.VERCEL_ENV !== 'production' || !fn ||
    roleArn !== `arn:aws:iam::${fn[1]}:role/website-aws-status-vercel`) {
    throw new Error('AWS status is unconfigured.');
  }

  const auth = resolveAwsCredentials({
    service: 'aws-status',
    region: REGION,
    roleArnEnvKeys: ['AWS_STATUS_AWS_ROLE_ARN']
  });
  if (auth.source !== 'oidc') throw new Error('Temporary AWS status access is required.');

  const client = new LambdaClient({ region: REGION, credentials: auth.credentials, maxAttempts: 1 });
  try {
    const response = await client.send(new InvokeCommand({
      FunctionName: functionArn,
      InvocationType: 'RequestResponse',
      Payload: Buffer.from('{}')
    }), { abortSignal: AbortSignal.timeout(15_000) });
    if (response.StatusCode !== 200 || response.FunctionError ||
      !response.Payload?.length || response.Payload.length > MAX_PAYLOAD_BYTES) {
      throw new Error('AWS status collector returned an invalid response.');
    }
    return JSON.parse(Buffer.from(response.Payload).toString('utf8'));
  } finally {
    client.destroy();
  }
}

function createAwsStatusHandler({
  readStatus = readAwsStatus, readHome = readHomeStatus, readUsage = usageStore.readUsage
} = {}) {
  let cached;
  let pending;
  let pendingHome;
  let pendingUsage;
  let catalog;

  async function history() {
    if (cached && Date.now() < cached.expiresAt) return { ...cached.snapshot, cached: true };
    pending ||= Promise.resolve().then(readStatus).then((snapshot) => {
      catalog ||= loadStatusCatalog();
      return sanitizeSnapshot(snapshot, catalog);
    }).then((snapshot) => {
      cached = { snapshot, expiresAt: Date.now() + CACHE_MS };
      return snapshot;
    }).finally(() => { pending = undefined; });
    return { ...await pending, cached: false };
  }

  return async (req, res) => {
    if (req.method !== 'GET') {
      res.setHeader('Allow', 'GET');
      return sendJson(res, 405, { ok: false, error: 'Method not allowed.' });
    }
    const fetchSite = String(req.headers?.['sec-fetch-site'] || '');
    if (fetchSite && fetchSite !== 'same-origin' && fetchSite !== 'none') {
      return sendJson(res, 403, { ok: false, error: 'Same-origin request required.' });
    }

    let claims;
    try {
      assertSameOriginRequest(req, { checkReadOrigin: true });
      ({ claims } = await authenticateToolsRequest(req));
    } catch (error) {
      if (error.code === 'AUTH_ORIGIN_MISMATCH') {
        return sendJson(res, 403, { ok: false, error: 'Same-origin request required.' });
      }
      return sendJson(res, 401, { ok: false, error: 'Sign in to view system status.' });
    }
    if (!claims?.sub || !isToolsAdminClaims(claims)) {
      return sendJson(res, 403, { ok: false, error: 'Administrator access required.' });
    }

    // Refresh the PC independently of the slower, cached AWS history. Only
    // verified administrators can start or join either in-flight request.
    pendingHome ||= Promise.resolve().then(readHome).then(sanitizeHome)
      .catch(() => null).finally(() => { pendingHome = undefined; });
    pendingUsage ||= Promise.resolve().then(readUsage)
      .catch(() => null).finally(() => { pendingUsage = undefined; });
    if (req.query?.view === 'processing') {
      const [gateway, usage] = await Promise.all([pendingHome, pendingUsage]);
      return sendJson(res, 200, { ok: true, home: overview(gateway, usage) });
    }
    const [snapshot, gateway, usage] = await Promise.all([history().catch(() => null), pendingHome, pendingUsage]);
    if (!snapshot && !gateway && !usage) {
      return sendJson(res, 503, { ok: false, error: 'System status is temporarily unavailable.' });
    }
    return sendJson(res, 200, {
      ...(snapshot || { ok: true, historyUnavailable: true }),
      home: overview(gateway, usage)
    });
  };
}

module.exports = createAwsStatusHandler();
module.exports.createAwsStatusHandler = createAwsStatusHandler;
