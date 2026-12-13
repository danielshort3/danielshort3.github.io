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
const WINDOW = 30;
const COUNTERS = 'PROCESSING#DAILY#1';
const dayOf = ms => new Date(ms).toISOString().slice(0, 10);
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

// A receipt and a daily increment commit together. Replays across UTC midnight
// cannot increment another day. No user identifiers or request text enter the counters.
function createUsageStore(connect, now = Date.now) {
  async function recordUsage({ project, provider, reason = 'direct', eventId } = {}) {
    if (!PROJECTS.includes(project) || !['home', 'aws'].includes(provider) || !REASONS.includes(reason) ||
        typeof eventId !== 'string' || !eventId.length || eventId.length > 512 ||
        (provider === 'aws' && ['watermark-remover', 'opencode'].includes(project))) return false;
    const time = now();
    const ttl = Math.floor((time + (WINDOW + 1) * DAY) / 1000);
    const digest = createHash('sha256').update(project + '\0' + eventId).digest('hex');
    const bucket = provider === 'home' ? 'home' : 'aws_' + reason;
    const signal = AbortSignal.timeout(1600);
    try {
      const { client, tableName } = connect();
      const command = new TransactWriteCommand({ TransactItems: [
        { Put: {
          TableName: tableName, Item: { pk: 'PROCESSING#SEEN#' + digest, sk: '1', ttl },
          ConditionExpression: 'attribute_not_exists(pk)'
        } },
        { Update: {
          TableName: tableName, Key: { pk: COUNTERS, sk: dayOf(time) + '#' + project },
          UpdateExpression: 'SET #ttl = :ttl ADD #bucket :one',
          ExpressionAttributeNames: { '#ttl': 'ttl', '#bucket': bucket },
          ExpressionAttributeValues: { ':ttl': ttl, ':one': 1 }
        } }
      ] });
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

  async function readUsage() {
    const time = now();
    const first = dayOf(time - (WINDOW - 1) * DAY);
    const last = dayOf(time);
    const signal = AbortSignal.timeout(2400);
    const { tableName, client } = connect();
    const rows = [];
    let cursor;
    do {
      const response = await send(client, new QueryCommand({
        TableName: tableName,
        KeyConditionExpression: 'pk = :pk AND sk BETWEEN :start AND :end',
        ExpressionAttributeValues: { ':pk': COUNTERS, ':start': first + '#', ':end': last + '#~' },
        ExclusiveStartKey: cursor, ConsistentRead: true
      }), signal);
      for (const item of response.Items || []) {
        const [day, project, extra] = String(item.sk).split('#');
        if (extra !== undefined || !PROJECTS.includes(project) || !/^\d{4}-\d{2}-\d{2}$/.test(day) ||
            day < first || day > last || !Number.isFinite(Date.parse(day)) || dayOf(Date.parse(day)) !== day ||
            !Number.isSafeInteger(item.ttl) || item.ttl <= time / 1000) continue;
        const aws = {};
        for (const reason of REASONS) {
          const count = safeCount(item['aws_' + reason]);
          if (count) aws[reason] = count;
        }
        rows.push({ day, project, home: safeCount(item.home), aws });
      }
      cursor = response.LastEvaluatedKey;
    } while (cursor);
    return { checkedAt: new Date(time).toISOString(), rows };
  }

  return { recordUsage, readUsage };
}

const store = createUsageStore(getTable);
function recordUsage(event) {
  return process.env.VERCEL_ENV === 'production' ? store.recordUsage(event) : Promise.resolve(false);
}

function readUsage() {
  if (process.env.VERCEL_ENV !== 'production') return null;
  return store.readUsage();
}

module.exports = { PROJECTS, recordUsage, readUsage, createUsageStore };
