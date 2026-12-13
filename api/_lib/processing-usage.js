'use strict';

const { createHash } = require('node:crypto');
const { DynamoDBClient } = require('@aws-sdk/client-dynamodb');
const { DynamoDBDocumentClient, QueryCommand, TransactWriteCommand } = require('@aws-sdk/lib-dynamodb');
const { resolveAwsCredentials } = require('./aws-credentials');

const PROJECTS = Object.freeze(['file-transcriber', 'watermark-remover', 'opencode', 'archive', 'ask-daniel',
  'shape', 'digit-generator', 'handwriting', 'minesweeper', 'nonogram', 'smart-sentence']);
const REASONS = Object.freeze(['direct', 'approved', 'aws-only', 'rollout', 'pilot', 'configuration', 'busy',
  'disabled', 'paused', 'stopped', 'unavailable', 'timeout', 'offline', 'invalid-response', 'connect-timeout',
  'first-token-timeout', 'circuit-open', 'insufficient-evidence', 'invalid-index']);
const DAY = 86400000;
const HOUR = 3600000;
const WINDOW = 30;
const COUNTERS = 'PROCESSING#DAILY#1';
const HOURS = 'PROCESSING#HOURLY#1';
const EVENTS = 'PROCESSING#EVENT#1';
const MAX_EVENTS = 200;
const PRIVATE = new Set(['file-transcriber', 'archive', 'opencode', 'watermark-remover']);
const COUNTRIES = new Set((
  'AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ ' +
  'CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR ' +
  'GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP ' +
  'KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT ' +
  'MU MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW ' +
  'SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ ' +
  'UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW'
).split(' '));
const dayOf = ms => new Date(ms).toISOString().slice(0, 10);
const hourOf = ms => Math.floor(ms / HOUR) * HOUR;
const expires = ms => Math.floor(ms / 1000);
let table;

function getTable() {
  if (table) return table;
  const tableName = process.env.PROCESSING_USAGE_TABLE;
  if (!tableName) throw new Error('Missing usage table');
  const region = 'us-east-2';
  const auth = resolveAwsCredentials({
    service: 'processing-usage', region, roleArnEnvKeys: ['PROCESSING_USAGE_ROLE_ARN']
  });
  if (auth.source !== 'oidc') throw new Error('Missing usage role');
  const client = DynamoDBDocumentClient.from(new DynamoDBClient({
    region, credentials: auth.credentials, maxAttempts: 2
  }));
  table = { tableName, client };
  return table;
}

function safeCount(count) {
  return Number.isSafeInteger(count) && count > 0 && count <= 1000000000 ? count : 0;
}

function validRoute({ project, provider, reason, status }) {
  return PROJECTS.includes(project) && ['aws', 'home'].includes(provider) &&
    !(provider === 'aws' && ['watermark-remover', 'opencode'].includes(project)) &&
    ['ok', 'failed'].includes(status) && (REASONS.includes(reason) || (status === 'failed' && reason === 'failed'));
}

function duration(value) {
  return Number.isFinite(value) && value >= 0 && value <= DAY ? Math.round(value) : null;
}

function requestOrigin(req, project) {
  const headers = req?.headers || {};
  const android = headers['x-requested-with'] === 'me.danielshort.app' ||
    (typeof headers['user-agent'] === 'string' &&
      /(?:^|\s)DanielShort-Android\/[0-9]+(?:\.[0-9]+)*(?:\s|$)/i.test(headers['user-agent']));
  // The client hint is for display only. Never use it to authorize requests.
  const source = android ? 'android' : (req || PRIVATE.has(project) ? 'website' : 'unknown');
  const code = headers['x-vercel-ip-country'];
  const optOut = /(?:^|,)\s*(?:1|yes)\s*(?:,|$)/i;
  const country = !PRIVATE.has(project) && !optOut.test(headers.dnt) && !optOut.test(headers['sec-gpc']) &&
    typeof code === 'string' && /^[a-z]{2}$/i.test(code) ? code.toUpperCase() : null;
  return { source, country };
}

// Apply the same projection on both sides of storage. A future schema change
// must never forward an unexpected field to the tray, even on a signed read.
function projectEvent({ at, id, project, provider, reason, status, source, country, ms, pcMs, region, usd }) {
  return {
    at, id, project, provider, reason, status,
    source: ['website', 'android'].includes(source) ? source : 'unknown',
    country: !PRIVATE.has(project) && COUNTRIES.has(country) ? country : null,
    ms: duration(ms), pcMs: duration(pcMs),
    region: provider === 'aws' && typeof region === 'string' && /^[a-z]{2}(?:-[a-z]{2,10}){1,2}-[1-9]\d?$/.test(region)
      ? region : null,
    usd: Number.isFinite(usd) && usd >= 0 && usd <= 1000000 ? usd : null
  };
}

function increment(tableName, pk, sk, ttl, bucket) {
  return { Update: {
    TableName: tableName, Key: { pk, sk },
    UpdateExpression: 'SET #ttl = :ttl ADD #bucket :one',
    ExpressionAttributeNames: { '#ttl': 'ttl', '#bucket': bucket },
    ExpressionAttributeValues: { ':ttl': ttl, ':one': 1 }
  } };
}

// Credential refresh can happen before the SDK starts its HTTP request.
// Bound that time as well so telemetry cannot stall a working tool.
async function send(client, command, signal) {
  signal.throwIfAborted();
  let onAbort;
  const deadline = new Promise((_, reject) => {
    onAbort = () => reject(signal.reason);
    signal.addEventListener('abort', onAbort, { once: true });
  });
  try {
    return await Promise.race([client.send(command, { abortSignal: signal }), deadline]);
  } finally {
    signal.removeEventListener('abort', onAbort);
  }
}

// Receipt, recent event and successful usage increments commit together.
// Replays across UTC midnight cannot increment another day.
function createUsageStore(connect, now = Date.now) {
  async function recordUsage({ project, provider, reason = 'direct', eventId, req, traceId, status = 'ok',
    ms, pcMs, region, usd } = {}) {
    if (!validRoute({ project, provider, reason, status }) ||
        typeof eventId !== 'string' || !eventId.length || eventId.length > 512) return false;
    const time = now();
    const ttl = expires(time + (WINDOW + 1) * DAY);
    const digest = createHash('sha256').update(project + '\0' + eventId).digest('hex');
    const id = !PRIVATE.has(project) && typeof traceId === 'string' && /^[a-f0-9]{32}$/.test(traceId)
      ? traceId : digest.slice(0, 32);
    const bucket = provider === 'home' ? 'home' : 'aws_' + reason;
    const signal = AbortSignal.timeout(1600);
    try {
      const { client, tableName } = connect();
      const event = projectEvent({ at: time, id, project, provider, reason, status,
        ms, pcMs, region, usd, ...requestOrigin(req, project) });
      const writes = [{ Put: {
        TableName: tableName, Item: { pk: 'PROCESSING#SEEN#' + digest, sk: '1', ttl },
        ConditionExpression: 'attribute_not_exists(pk)'
      } }];
      if (status === 'ok') {
        writes.push(increment(tableName, COUNTERS, dayOf(time) + '#' + project, ttl, bucket));
        writes.push(increment(tableName, HOURS, hourOf(time) + '#' + project, expires(time + DAY), provider));
      }
      writes.push({ Put: {
        TableName: tableName, Item: { pk: EVENTS, sk: time + '#' + id, ttl: expires(time + DAY), ...event }
      } });
      const command = new TransactWriteCommand({ TransactItems: writes });
      for (let attempt = 0; ; attempt++) {
        try {
          await send(client, command, signal);
          return true;
        } catch (error) {
          const reasons = error.CancellationReasons || [];
          if (error.name !== 'TransactionCanceledException') throw error;
          if (reasons[0]?.Code === 'ConditionalCheckFailed') return false;
          if (attempt >= 2 || !reasons.some(item => item.Code === 'TransactionConflict')) throw error;
          await new Promise(resolve => setTimeout(resolve, 15 * (attempt + 1)));
        }
      }
    } catch {
      console.warn('Processing usage could not be recorded', project, provider);
      return false;
    }
  }

  async function query(pk, first, last, time, signal, collect) {
    const { tableName, client } = connect();
    const recent = pk === EVENTS;
    const results = [];
    let remaining = MAX_EVENTS;
    let cursor;
    do {
      const response = await send(client, new QueryCommand({
        TableName: tableName,
        KeyConditionExpression: 'pk = :pk AND sk BETWEEN :start AND :end',
        ExpressionAttributeValues: { ':pk': pk, ':start': first + '#', ':end': last + '#~' },
        ...(recent ? { ScanIndexForward: false, Limit: remaining } : {}),
        ExclusiveStartKey: cursor, ConsistentRead: true
      }), signal);
      for (const item of response.Items || []) {
        if (!remaining) break;
        if (recent) remaining--;
        if (!Number.isSafeInteger(item.ttl) || item.ttl <= time / 1000) continue;
        const [key, suffix, extra] = String(item.sk).split('#');
        if (extra !== undefined || !suffix || key < String(first) || key > String(last)) continue;
        const record = collect(item, key, suffix);
        if (record) results.push(record);
      }
      cursor = response.LastEvaluatedKey;
    } while (cursor && remaining > 0);
    return results;
  }

  async function readUsage(time = now(), signal = AbortSignal.timeout(2400)) {
    const first = dayOf(time - (WINDOW - 1) * DAY);
    const rows = await query(COUNTERS, first, dayOf(time), time, signal, (item, day, project) => {
      if (!PROJECTS.includes(project) || !/^\d{4}-\d{2}-\d{2}$/.test(day) ||
          !Number.isFinite(Date.parse(day)) || dayOf(Date.parse(day)) !== day) return;
      const aws = {};
      for (const reason of REASONS) {
        const count = safeCount(item['aws_' + reason]);
        if (count) aws[reason] = count;
      }
      return { day, project, home: safeCount(item.home), aws };
    });
    return { checkedAt: new Date(time).toISOString(), rows };
  }

  // The website and the older Windows client only receive daily aggregates.
  // A separately signed v2 call requests all three projections in parallel.
  async function readReport() {
    const time = now();
    const lastHour = hourOf(time);
    const signal = AbortSignal.timeout(2400);
    const [usage, hours, events] = await Promise.all([
      readUsage(time, signal),
      query(HOURS, lastHour - 23 * HOUR, lastHour, time, signal, (item, key, project) => {
        const hour = Number(key);
        if (!PROJECTS.includes(project) || !/^\d{13}$/.test(key) || hour % HOUR !== 0) return;
        const home = safeCount(item.home);
        const aws = safeCount(item.aws);
        if (home || aws) return { hour, project, home, aws };
      }),
      query(EVENTS, time - DAY, time, time, signal, (item, key, id) => {
        if (!validRoute(item) || !Number.isSafeInteger(item.at) || item.at <= time - DAY ||
            item.at > time || String(item.at) !== key || !/^[a-f0-9]{32}$/.test(id) || id !== item.id) return;
        return projectEvent(item);
      })
    ]);
    return { ...usage, hours, events };
  }

  return { recordUsage, readUsage, readReport };
}

const store = createUsageStore(getTable);
function recordUsage(event) {
  return process.env.VERCEL_ENV === 'production' ? store.recordUsage(event) : Promise.resolve(false);
}

function readUsage() {
  if (process.env.VERCEL_ENV !== 'production') return null;
  return store.readUsage();
}

function readReport() {
  if (process.env.VERCEL_ENV !== 'production') return null;
  return store.readReport();
}

module.exports = { PROJECTS, recordUsage, readUsage, readReport, createUsageStore };
