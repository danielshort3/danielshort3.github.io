/*
  DynamoDB storage for short links.

  Env vars required:
  - SHORTLINKS_DDB_TABLE
  - SHORTLINKS_AWS_REGION (falls back to AWS_REGION or AWS_DEFAULT_REGION)
  - Prefer SHORTLINKS_AWS_ROLE_ARN for Vercel OIDC credentials
  - Prefer SHORTLINKS_AWS_ACCESS_KEY_ID / SHORTLINKS_AWS_SECRET_ACCESS_KEY to avoid conflicts
  - Falls back to AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (or any AWS SDK credential provider chain)
  - Optional (temporary creds only): SHORTLINKS_AWS_SESSION_TOKEN / AWS_SESSION_TOKEN

  Click log table (required for synchronized click tracking):
  - SHORTLINKS_DDB_CLICKS_TABLE
*/
'use strict';

const { DynamoDBClient } = require('@aws-sdk/client-dynamodb');
const {
  DynamoDBDocumentClient,
  DeleteCommand,
  GetCommand,
  PutCommand,
  QueryCommand,
  ScanCommand,
  TransactWriteCommand,
  UpdateCommand
} = require('@aws-sdk/lib-dynamodb');
const { resolveAwsCredentials } = require('./aws-credentials');
const { nextLinkTimestamp, revisedDestinations } = require('./short-links-management');
const { locationStore } = require('./short-link-locations');
const {
  SET_KEY_PREFIX,
  BATCH_KEY_PREFIX,
  RESUME_KEY_PREFIX,
  buildSetRecordKey,
  buildBatchRecordKey,
  isInternalRecordSlug,
  normalizeSlugLower
} = require('./short-links');

const SLUG_RESERVATION_PREFIX = '__slug_lower__/';
const CLICK_BASELINE_ID = '__historical_baseline__';
const CLICK_TTL_ATTRIBUTE = 'expiresAt';
const SHORTLINKS_STATIC_CREDENTIAL_SETS = Object.freeze([
  Object.freeze({
    name: 'short-links',
    accessKeyId: 'SHORTLINKS_AWS_ACCESS_KEY_ID',
    secretAccessKey: 'SHORTLINKS_AWS_SECRET_ACCESS_KEY',
    sessionToken: 'SHORTLINKS_AWS_SESSION_TOKEN'
  }),
  Object.freeze({
    name: 'default',
    accessKeyId: 'AWS_ACCESS_KEY_ID',
    secretAccessKey: 'AWS_SECRET_ACCESS_KEY',
    sessionToken: 'AWS_SESSION_TOKEN'
  })
]);

function pickEnv(keys){
  for (const key of keys) {
    if (!key) continue;
    if (typeof process.env[key] === 'undefined') continue;
    const raw = String(process.env[key]);
    if (!raw.trim()) continue;
    return { key, raw };
  }
  return { key: '', raw: '' };
}

function getAwsCredentialConfig(region){
  return resolveAwsCredentials({
    service: 'short-links',
    region,
    roleArnEnvKeys: ['SHORTLINKS_AWS_ROLE_ARN'],
    staticCredentialSets: SHORTLINKS_STATIC_CREDENTIAL_SETS
  });
}

function getAwsCredentialsFromEnv(region){
  return getAwsCredentialConfig(region).credentials || null;
}

function getAwsCredentialEnvInfo(){
  const crypto = require('crypto');

  const accessKeyIdEnv = pickEnv(['SHORTLINKS_AWS_ACCESS_KEY_ID', 'AWS_ACCESS_KEY_ID']);
  const secretAccessKeyEnv = pickEnv(['SHORTLINKS_AWS_SECRET_ACCESS_KEY', 'AWS_SECRET_ACCESS_KEY']);
  const sessionTokenEnv = pickEnv(['SHORTLINKS_AWS_SESSION_TOKEN', 'AWS_SESSION_TOKEN']);

  const accessKeyIdRaw = accessKeyIdEnv.raw;
  const secretAccessKeyRaw = secretAccessKeyEnv.raw;
  const sessionTokenRaw = sessionTokenEnv.raw;

  const accessKeyId = accessKeyIdRaw.trim();
  const secretAccessKey = secretAccessKeyRaw.trim();
  const sessionToken = sessionTokenRaw.trim();

  const sessionTokenUsed = !!(sessionToken && accessKeyId && accessKeyId.startsWith('ASIA'));
  const secretFingerprint = secretAccessKey
    ? crypto.createHash('sha256').update(secretAccessKey, 'utf8').digest('hex').slice(0, 12)
    : '';

  return {
    accessKeyId,
    accessKeyIdSource: accessKeyIdEnv.key,
    secretSource: secretAccessKeyEnv.key,
    sessionTokenSource: sessionTokenEnv.key,
    accessKeyConfigured: !!accessKeyId,
    secretConfigured: !!secretAccessKey,
    sessionTokenConfigured: !!sessionToken,
    sessionTokenUsed,
    sessionTokenIgnored: !!sessionToken && !sessionTokenUsed,
    accessKeyTrimmed: accessKeyIdRaw !== accessKeyId,
    secretTrimmed: secretAccessKeyRaw !== secretAccessKey,
    sessionTokenTrimmed: sessionTokenRaw !== sessionToken,
    accessKeyLength: accessKeyIdRaw.length,
    secretLength: secretAccessKeyRaw.length,
    sessionTokenLength: sessionTokenRaw.length,
    secretFingerprint
  };
}

function getRequiredEnv(){
  const tableName = process.env.SHORTLINKS_DDB_TABLE ? String(process.env.SHORTLINKS_DDB_TABLE).trim() : '';
  const region = pickEnv(['SHORTLINKS_AWS_REGION', 'AWS_REGION', 'AWS_DEFAULT_REGION']).raw.trim();

  if (!tableName) {
    const err = new Error('SHORTLINKS_DDB_TABLE is not configured');
    err.code = 'DDB_ENV_MISSING';
    throw err;
  }
  if (!region) {
    const err = new Error('SHORTLINKS_AWS_REGION, AWS_REGION, or AWS_DEFAULT_REGION must be configured');
    err.code = 'DDB_ENV_MISSING';
    throw err;
  }

  return { tableName, region };
}

function getClicksTableName(){
  return process.env.SHORTLINKS_DDB_CLICKS_TABLE ? String(process.env.SHORTLINKS_DDB_CLICKS_TABLE).trim() : '';
}

function sanitizeValue(value, maxLen){
  const raw = typeof value === 'string' ? value : '';
  if (!raw) return '';
  const cleaned = raw.replace(/\s+/g, ' ').trim();
  if (!cleaned) return '';
  if (cleaned.length <= maxLen) return cleaned;
  return cleaned.slice(0, maxLen);
}

function buildSlugReservationKey(slug){
  const lower = normalizeSlugLower(slug);
  return lower ? `${SLUG_RESERVATION_PREFIX}${lower}` : '';
}

function createSlugConflictError(slug){
  const err = new Error(`Slug conflicts with an existing link: ${slug}`);
  err.code = 'SLUG_CONFLICT';
  err.statusCode = 409;
  return err;
}

function isSlugConflictError(err){
  if (!err) return false;
  if (err.code === 'SLUG_CONFLICT') return true;
  if (err.name !== 'TransactionCanceledException') return false;
  if (Array.isArray(err.CancellationReasons)) {
    return err.CancellationReasons.some(reason => reason && reason.Code === 'ConditionalCheckFailed');
  }
  return /ConditionalCheckFailed/i.test(String(err.message || ''));
}

function encodeCursor(lastEvaluatedKey){
  if (!lastEvaluatedKey || typeof lastEvaluatedKey.slug !== 'string') return '';
  return Buffer.from(JSON.stringify({ slug: lastEvaluatedKey.slug }), 'utf8').toString('base64url');
}

function decodeCursor(cursor){
  const raw = typeof cursor === 'string' ? cursor.trim() : '';
  if (!raw) return undefined;
  try {
    const parsed = JSON.parse(Buffer.from(raw, 'base64url').toString('utf8'));
    if (!parsed || typeof parsed.slug !== 'string' || !parsed.slug) throw new Error('Invalid cursor');
    return { slug: parsed.slug };
  } catch {
    const err = new Error('Invalid pagination cursor');
    err.code = 'INVALID_CURSOR';
    err.statusCode = 400;
    throw err;
  }
}

let cachedDocClient = null;
let cachedKey = '';

function getDocClient(){
  const { region } = getRequiredEnv();
  const auth = getAwsCredentialConfig(region);
  const key = `${region}:${auth.cacheKey}`;
  if (cachedDocClient && cachedKey === key) return cachedDocClient;

  const client = new DynamoDBClient({ region, credentials: auth.credentials });
  cachedDocClient = DynamoDBDocumentClient.from(client, {
    marshallOptions: { removeUndefinedValues: true }
  });
  cachedKey = key;
  return cachedDocClient;
}

function isLinkEntity(item){
  if (!item || typeof item !== 'object') return false;
  const slug = typeof item.slug === 'string' ? item.slug : '';
  if (!slug || isInternalRecordSlug(slug) || slug.startsWith(SLUG_RESERVATION_PREFIX)) return false;
  return !item.entityType || item.entityType === 'link';
}

function isSetTemplateEntity(item){
  if (!item || typeof item !== 'object') return false;
  const slug = typeof item.slug === 'string' ? item.slug : '';
  return item.entityType === 'setTemplate' && slug.startsWith(SET_KEY_PREFIX);
}

function isGeneratedBatchEntity(item){
  if (!item || typeof item !== 'object') return false;
  const slug = typeof item.slug === 'string' ? item.slug : '';
  return item.entityType === 'generatedBatch' && slug.startsWith(BATCH_KEY_PREFIX);
}

async function getLink(slug){
  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  const result = await client.send(new GetCommand({
    TableName: tableName,
    Key: { slug },
    ConsistentRead: true
  }));
  return result && result.Item ? result.Item : null;
}

async function getClickHistoryState(slug){
  const clicksTableName = getClicksTableName();
  if (!clicksTableName) {
    return { configured: false, hasRows: false, baseline: null };
  }

  const client = getDocClient();
  const result = await client.send(new QueryCommand({
    TableName: clicksTableName,
    KeyConditionExpression: 'slug = :slug',
    ExpressionAttributeValues: { ':slug': slug },
    ScanIndexForward: false,
    ConsistentRead: true,
    Limit: 1
  }));
  const items = result && Array.isArray(result.Items) ? result.Items : [];
  const item = items[0] || null;
  const baseline = item && item.clickId === CLICK_BASELINE_ID && item.entityType === 'clickBaseline'
    ? item
    : null;
  if (baseline && (!Number.isSafeInteger(baseline.aggregateClicks) || baseline.aggregateClicks < 0)) {
    throw createSlugConflictError(slug);
  }
  return {
    configured: true,
    clicksTableName,
    hasRows: items.length > 0,
    baseline
  };
}

async function getSlugReservation(slug){
  const key = buildSlugReservationKey(slug);
  if (!key) return null;
  return getLink(key);
}

async function getLinkWithLegacyFallback(slug){
  const exact = await getLink(slug);
  if (isLinkEntity(exact)) return exact;
  if (exact?.entityType === 'retiredShortLink') return null;

  const lower = normalizeSlugLower(slug);
  if (!lower) return null;

  const reservation = await getSlugReservation(lower);
  const canonicalSlug = reservation && typeof reservation.canonicalSlug === 'string'
    ? reservation.canonicalSlug
    : '';
  if (canonicalSlug && canonicalSlug !== slug) {
    const canonical = await getLink(canonicalSlug);
    if (isLinkEntity(canonical)) return canonical;
  }

  if (lower === slug) return null;

  const legacy = await getLink(lower);
  return isLinkEntity(legacy) ? legacy : null;
}

async function putItem(item){
  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  await client.send(new PutCommand({
    TableName: tableName,
    Item: item
  }));
  return item;
}

async function upsertLink({ slug, destination, permanent, expiresAt, updatedAt, metadata, createOnly = false }){
  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  const currentLink = await getLink(slug);
  const currentIsLink = isLinkEntity(currentLink);
  if (currentIsLink) updatedAt = nextLinkTimestamp(currentLink, Date.parse(updatedAt) || Date.now());
  if (createOnly && currentLink) throw createSlugConflictError(slug);
  if (currentLink && !currentIsLink) throw createSlugConflictError(slug);
  const currentClicksPresent = Boolean(
    currentIsLink && Object.prototype.hasOwnProperty.call(currentLink, 'clicks')
  );
  const currentClicks = currentClicksPresent ? currentLink.clicks : 0;
  if (!Number.isSafeInteger(currentClicks) || currentClicks < 0) {
    throw createSlugConflictError(slug);
  }
  const clickHistoryState = await getClickHistoryState(slug);
  if (clickHistoryState.hasRows && !clickHistoryState.baseline) {
    throw createSlugConflictError(slug);
  }
  const initialClicks = clickHistoryState.baseline
    ? clickHistoryState.baseline.aggregateClicks
    : 0;
  if (currentIsLink && clickHistoryState.baseline && currentClicks !== initialClicks) {
    throw createSlugConflictError(slug);
  }
  const setExpressions = [
    'entityType = :entityType',
    'slugLower = :slugLower',
    'destination = :destination',
    'permanent = :permanent',
    'updatedAt = :updatedAt',
    'disabled = if_not_exists(disabled, :disabled)',
    'createdAt = if_not_exists(createdAt, :createdAt)',
    'clicks = if_not_exists(clicks, :initialClicks)'
  ];

  const removeExpressions = [];
  const values = {
    ':entityType': 'link',
    ':slugLower': normalizeSlugLower(slug),
    ':destination': destination,
    ':permanent': !!permanent,
    ':updatedAt': updatedAt,
    ':disabled': false,
    ':createdAt': updatedAt,
    ':initialClicks': initialClicks
  };
  if (currentIsLink && currentLink.destination && currentLink.destination !== destination) {
    setExpressions.push('destinationHistory = :destinationHistory');
    values[':destinationHistory'] = revisedDestinations(currentLink, updatedAt);
  }

  if (permanent) {
    removeExpressions.push('expiresAt');
  } else if (typeof expiresAt !== 'undefined') {
    const numericExpiresAt = Number(expiresAt);
    if (Number.isFinite(numericExpiresAt) && numericExpiresAt > 0) {
      setExpressions.push('expiresAt = :expiresAt');
      values[':expiresAt'] = Math.floor(numericExpiresAt);
    } else {
      removeExpressions.push('expiresAt');
    }
  }

  const optionalTextFields = [
    ['label', 160],
    ['templateId', 64],
    ['templateTitle', 160],
    ['batchId', 64],
    ['batchTitle', 160],
    ['contextType', 32],
    ['contextEntryId', 96],
    ['contextCompany', 160],
    ['contextTitle', 160]
  ];

  optionalTextFields.forEach(([field, maxLen]) => {
    if (typeof metadata?.[field] === 'undefined') return;
    const cleaned = sanitizeValue(metadata && metadata[field], maxLen);
    if (cleaned) {
      setExpressions.push(`${field} = :${field}`);
      values[`:${field}`] = cleaned;
    } else {
      removeExpressions.push(field);
    }
  });

  if (metadata?.target === undefined && currentIsLink && currentLink.target && destination !== currentLink.destination) {
    removeExpressions.push('#target');
  }
  ['tags', 'qrDesign', 'target'].forEach(field => {
    if (typeof metadata?.[field] === 'undefined') return;
    const name = field === 'target' ? '#target' : field;
    if (metadata[field] === null) removeExpressions.push(name);
    else {
      setExpressions.push(`${name} = :${field}`);
      values[`:${field}`] = metadata[field];
    }
  });

  const updateExpression = `SET ${setExpressions.join(', ')}${removeExpressions.length ? ` REMOVE ${removeExpressions.join(', ')}` : ''}`;
  const reservationKey = buildSlugReservationKey(slug);
  if (!reservationKey) throw createSlugConflictError(slug);

  const linkCondition = currentIsLink
    ? {
        ConditionExpression: `(attribute_not_exists(#entityType) OR #entityType = :entityType) AND ${currentClicksPresent ? '#clicks = :priorClicks' : 'attribute_not_exists(#clicks)'}`,
        ExpressionAttributeNames: {
          '#entityType': 'entityType',
          '#clicks': 'clicks'
        }
      }
    : {
        ConditionExpression: 'attribute_not_exists(#slug)',
        ExpressionAttributeNames: { '#slug': 'slug' }
      };
  if (currentClicksPresent) values[':priorClicks'] = currentClicks;
  if (updateExpression.includes('#target')) linkCondition.ExpressionAttributeNames['#target'] = 'target';
  if (currentIsLink) {
    linkCondition.ExpressionAttributeNames['#priorUpdatedAt'] = 'updatedAt';
    if (typeof currentLink.updatedAt === 'string') {
      linkCondition.ConditionExpression += ' AND #priorUpdatedAt = :priorUpdatedAt';
      values[':priorUpdatedAt'] = currentLink.updatedAt;
    } else {
      linkCondition.ConditionExpression += ' AND attribute_not_exists(#priorUpdatedAt)';
    }
  }

  try {
    const transactItems = [
      {
        Update: {
          TableName: tableName,
          Key: { slug: reservationKey },
          // A retired namespace can still contain an older live case variant.
          // Updating its exact row must preserve the existing canonical routing.
          ConditionExpression: currentIsLink
            ? 'attribute_not_exists(#slug) OR #canonicalSlug = :canonicalSlug OR #retired = :true'
            : 'attribute_not_exists(#retired) AND (attribute_not_exists(#slug) OR #canonicalSlug = :canonicalSlug)',
          UpdateExpression: 'SET #entityType = :reservationType, #slugLower = :slugLower, #canonicalSlug = if_not_exists(#canonicalSlug, :canonicalSlug), #createdAt = if_not_exists(#createdAt, :updatedAt), #updatedAt = :updatedAt',
          ExpressionAttributeNames: {
            '#slug': 'slug',
            '#entityType': 'entityType',
            '#slugLower': 'slugLower',
            '#canonicalSlug': 'canonicalSlug',
            '#retired': 'retired',
            '#createdAt': 'createdAt',
            '#updatedAt': 'updatedAt'
          },
          ExpressionAttributeValues: {
            ':reservationType': 'slugReservation',
            ':slugLower': normalizeSlugLower(slug),
            ':canonicalSlug': slug,
            ...(currentIsLink ? { ':true':true } : {}),
            ':updatedAt': updatedAt
          }
        }
      },
      {
        Update: {
          TableName: tableName,
          Key: { slug },
          ...linkCondition,
          UpdateExpression: updateExpression,
          ExpressionAttributeValues: values
        }
      }
    ];

    if (clickHistoryState.configured) {
      const baselineCondition = clickHistoryState.baseline
        ? {
            ConditionExpression: '#entityType = :baselineType AND #aggregateClicks = :aggregateClicks',
            ExpressionAttributeNames: {
              '#entityType': 'entityType',
              '#aggregateClicks': 'aggregateClicks'
            },
            ExpressionAttributeValues: {
              ':baselineType': 'clickBaseline',
              ':aggregateClicks': initialClicks
            }
          }
        : {
            ConditionExpression: 'attribute_not_exists(#clickId)',
            ExpressionAttributeNames: { '#clickId': 'clickId' }
          };
      transactItems.push({
        ConditionCheck: {
          TableName: clickHistoryState.clicksTableName,
          Key: { slug, clickId: CLICK_BASELINE_ID },
          ...baselineCondition
        }
      });
    }

    await client.send(new TransactWriteCommand({ TransactItems: transactItems }));
  } catch (err) {
    if (isSlugConflictError(err)) throw createSlugConflictError(slug);
    throw err;
  }

  return getLink(slug);
}

function buildLinkUpdate({ tableName, slug, patch, updatedAt, expectedUpdatedAt }){
  const names = { '#slug': 'slug', '#entityType': 'entityType', '#updatedAt': 'updatedAt' };
  const values = { ':linkType': 'link', ':updatedAt': updatedAt };
  const sets = ['#updatedAt = :updatedAt'];
  const removes = [];
  const allowed = new Set(['destination', 'destinationHistory', 'target', 'placements', 'label', 'tags', 'expiresAt', 'permanent', 'disabled', 'qrDesign']);
  Object.entries(patch).forEach(([key, value]) => {
    if (!allowed.has(key)) return;
    names[`#${key}`] = key;
    if (value === null || (key === 'expiresAt' && value === 0)) removes.push(`#${key}`);
    else {
      sets.push(`#${key} = :${key}`);
      values[`:${key}`] = value;
    }
  });
  let condition = 'attribute_exists(#slug) AND (attribute_not_exists(#entityType) OR #entityType = :linkType)';
  if (typeof expectedUpdatedAt === 'string') {
    condition += ' AND #updatedAt = :expectedUpdatedAt';
    values[':expectedUpdatedAt'] = expectedUpdatedAt;
  } else if (expectedUpdatedAt === null) {
    condition += ' AND attribute_not_exists(#updatedAt)';
  }
  return {
    TableName: tableName, Key: { slug }, ConditionExpression: condition,
    UpdateExpression: `SET ${sets.join(', ')}${removes.length ? ` REMOVE ${removes.join(', ')}` : ''}`,
    ExpressionAttributeNames: names, ExpressionAttributeValues: values, ReturnValues: 'ALL_NEW'
  };
}

async function updateLink(options){
  const { tableName } = getRequiredEnv();
  const result = await getDocClient().send(new UpdateCommand(buildLinkUpdate({ ...options, tableName })));
  return result?.Attributes || null;
}

async function setLinkDisabled({ slug, disabled, updatedAt }){
  if (!buildSlugReservationKey(slug)) throw createSlugConflictError(slug);
  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  const result = await client.send(new UpdateCommand({
    TableName: tableName,
    Key: { slug },
    ConditionExpression: 'attribute_exists(slug) AND (attribute_not_exists(#type) OR #type = :link)',
    ExpressionAttributeNames: { '#type':'entityType' },
    UpdateExpression: 'SET disabled = :disabled, updatedAt = :updatedAt',
    ExpressionAttributeValues: {
      ':disabled': !!disabled,
      ':link':'link',
      ':updatedAt': updatedAt
    },
    ReturnValues: 'ALL_NEW'
  }));
  return result && result.Attributes ? result.Attributes : null;
}

// Retire each folded namespace once per transaction without replacing a live
// legacy canonical mapping. An unreserved legacy variant falls back to lower case.
function retireReservations(tableName, slugs){
  const lowers = new Set(slugs.map(normalizeSlugLower).filter(Boolean));
  return [...lowers].map(lower => ({ Update: {
    TableName:tableName, Key:{ slug:buildSlugReservationKey(lower) },
    UpdateExpression:'SET #retired = :true, #type = if_not_exists(#type, :reservation), #lower = if_not_exists(#lower, :lower), #canonical = if_not_exists(#canonical, :lower)',
    ExpressionAttributeNames:{ '#retired':'retired', '#type':'entityType', '#lower':'slugLower', '#canonical':'canonicalSlug' },
    ExpressionAttributeValues:{ ':true':true, ':reservation':'slugReservation', ':lower':lower }
  } }));
}

function linkDelete(tableName, slug){
  return {
    TableName: tableName, Key: { slug },
    ConditionExpression: 'attribute_exists(#slug) AND (attribute_not_exists(#type) OR #type = :link)',
    ExpressionAttributeNames: { '#slug':'slug', '#type':'entityType' },
    ExpressionAttributeValues: { ':link':'link' }
  };
}

function retireExact(row, link){
  const { Key, ...conditions } = row;
  if (isLinkEntity(link) && link.batchId) {
    // Preserve the issued page and its counters in place. A click that wins
    // the transaction race is counted, and a retired row cannot take new clicks.
    const retiredPage = { label:link.label || link.destination || link.slug };
    for (const field of ['destination', 'target', 'placements']) {
      if (link[field]) retiredPage[field] = link[field];
    }
    const names = { ...row.ExpressionAttributeNames, '#type':'entityType', '#batch':'batchId', '#page':'retiredPage' };
    const values = { ...row.ExpressionAttributeValues, ':retiredLink':'retiredShortLink', ':batch':link.batchId, ':page':retiredPage };
    let guard = row.ConditionExpression + ' AND #batch = :batch';
    if (!Object.hasOwn(values, ':expected') && typeof link.updatedAt === 'string') {
      names['#at'] = 'updatedAt';
      values[':at'] = link.updatedAt;
      guard += ' AND #at = :at';
    }
    const discard = ['destination','label','target','placements','destinationHistory','qrDesign','tags','expiresAt',
      'permanent','disabled','contextCompany','contextTitle'];
    for (const field of discard) names['#old_' + field] = field;
    return { Update:{ ...row, ConditionExpression:guard, ExpressionAttributeNames:names, ExpressionAttributeValues:values,
      UpdateExpression:'SET #type = :retiredLink, #page = :page REMOVE ' + discard.map(field => '#old_' + field).join(', ') } };
  }
  // A printed URL stays retired even if a different spelling still resolves.
  return { Put: { ...conditions, Item:{ slug:Key.slug, entityType:'retiredShortLink' } } };
}

async function deleteLink(slug, expectedUpdatedAt){
  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  const reservationKey = buildSlugReservationKey(slug);
  if (!reservationKey) throw createSlugConflictError(slug);
  let link = await getLink(slug);
  if (expectedUpdatedAt === undefined && link?.entityType === 'retiredShortLink') return;
  const row = linkDelete(tableName, slug);
  if (expectedUpdatedAt !== undefined) {
    row.ExpressionAttributeNames['#updated'] = 'updatedAt';
    row.ExpressionAttributeValues[':expected'] = expectedUpdatedAt;
    row.ConditionExpression += expectedUpdatedAt === ''
      ? ' AND (attribute_not_exists(#updated) OR #updated = :expected)' : ' AND #updated = :expected';
  } else if (!link?.batchId) {
    // Keep ordinary legacy deletion idempotent while preventing stale requests
    // from erasing either half of a newer retirement.
    try {
      await client.send(new TransactWriteCommand({ TransactItems: [
        { Delete:{
          TableName:tableName, Key:{slug}, ConditionExpression:'(attribute_not_exists(#type) OR #type = :link) AND (attribute_not_exists(#batch) OR #batch IN (:blank, :null))',
          ExpressionAttributeNames:{ '#type':'entityType', '#batch':'batchId' }, ExpressionAttributeValues:{ ':link':'link', ':blank':'', ':null':null }
        } },
        { Delete:{
          TableName:tableName, Key:{slug:reservationKey},
          ConditionExpression:'attribute_not_exists(#retired) AND (attribute_not_exists(#slug) OR #canonicalSlug = :canonicalSlug)',
          ExpressionAttributeNames:{ '#retired':'retired', '#slug':'slug', '#canonicalSlug':'canonicalSlug' },
          ExpressionAttributeValues:{ ':canonicalSlug':slug }
        } }
      ] }));
      return;
    } catch (error) {
      if (!isSlugConflictError(error)) throw error;
      const [exact, reservation] = await Promise.all([getLink(slug), getLink(reservationKey)]);
      if (exact?.entityType === 'retiredShortLink') return;
      if (!exact?.batchId && reservation?.retired !== true) throw error;
      if (!isLinkEntity(exact)) return;
      link = exact;
      // This older live sibling shared a previously retired namespace.
      // Accept simultaneous retirement of this same exact row as a successful retry.
      row.ConditionExpression = 'attribute_exists(#slug) AND (attribute_not_exists(#type) OR #type IN (:link, :retired))';
      row.ExpressionAttributeValues[':retired'] = 'retiredShortLink';
    }
  }
  if (!link?.batchId) {
    row.ConditionExpression = '(' + row.ConditionExpression + ') AND (attribute_not_exists(#batch) OR #batch IN (:blank, :null))';
    row.ExpressionAttributeNames['#batch'] = 'batchId';
    Object.assign(row.ExpressionAttributeValues, { ':blank':'', ':null':null });
  }
  try {
    await client.send(new TransactWriteCommand({
      TransactItems:[retireExact(row, link), ...retireReservations(tableName, [slug])]
    }));
  } catch (error) {
    if (expectedUpdatedAt === undefined && isSlugConflictError(error) && (await getLink(slug))?.entityType === 'retiredShortLink') return;
    throw error;
  }
}

async function listAllItems({ consistentRead = false } = {}){
  const { tableName } = getRequiredEnv();
  const client = getDocClient();

  const items = [];
  let startKey;
  do {
    const result = await client.send(new ScanCommand({
      TableName: tableName,
      ...(consistentRead ? { ConsistentRead: true } : {}),
      ExclusiveStartKey: startKey
    }));
    if (result && Array.isArray(result.Items)) items.push(...result.Items);
    startKey = result && result.LastEvaluatedKey ? result.LastEvaluatedKey : undefined;
  } while (startKey);

  return items;
}

async function listLinks(options){
  const items = await listAllItems(options);
  return items.filter(isLinkEntity);
}

async function listLinksPage({ limit, cursor } = {}){
  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  const safeLimit = Number.isFinite(Number(limit)) ? Math.max(1, Math.min(500, Math.floor(Number(limit)))) : 100;
  const items = [];
  let startKey = decodeCursor(cursor);
  let lastEvaluatedKey;

  do {
    const remaining = safeLimit - items.length;
    const result = await client.send(new ScanCommand({
      TableName: tableName,
      ExclusiveStartKey: startKey,
      Limit: remaining,
      FilterExpression: 'attribute_not_exists(#entityType) OR #entityType = :linkType',
      ExpressionAttributeNames: { '#entityType': 'entityType' },
      ExpressionAttributeValues: { ':linkType': 'link' }
    }));
    if (result && Array.isArray(result.Items)) items.push(...result.Items.filter(isLinkEntity));
    lastEvaluatedKey = result && result.LastEvaluatedKey ? result.LastEvaluatedKey : undefined;
    startKey = lastEvaluatedKey;
  } while (items.length < safeLimit && startKey);

  return {
    items,
    nextCursor: encodeCursor(lastEvaluatedKey)
  };
}

async function findLinkByLowerSlug(slug){
  const target = normalizeSlugLower(slug);
  if (!target) return null;
  if ((await getLink(slug))?.entityType === 'retiredShortLink') return null;
  const items = await listLinks();
  return items.find(item => normalizeSlugLower(item.slug) === target) || null;
}

async function getSetTemplate(setId){
  return getLink(buildSetRecordKey(setId));
}

async function listSetTemplates(){
  const items = await listAllItems();
  return items
    .filter(isSetTemplateEntity)
    .sort((a, b) => String(a.title || '').localeCompare(String(b.title || '')));
}

async function listSetTemplatesPage({ limit, cursor } = {}){
  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  const safeLimit = Number.isFinite(Number(limit)) ? Math.max(1, Math.min(200, Math.floor(Number(limit)))) : 50;
  const items = [];
  let startKey = decodeCursor(cursor);
  let lastEvaluatedKey;

  do {
    const remaining = safeLimit - items.length;
    const result = await client.send(new ScanCommand({
      TableName: tableName,
      ExclusiveStartKey: startKey,
      Limit: remaining,
      FilterExpression: '#entityType = :entityType',
      ExpressionAttributeNames: { '#entityType': 'entityType' },
      ExpressionAttributeValues: { ':entityType': 'setTemplate' }
    }));
    if (result && Array.isArray(result.Items)) items.push(...result.Items.filter(isSetTemplateEntity));
    lastEvaluatedKey = result && result.LastEvaluatedKey ? result.LastEvaluatedKey : undefined;
    startKey = lastEvaluatedKey;
  } while (items.length < safeLimit && startKey);

  return {
    items,
    nextCursor: encodeCursor(lastEvaluatedKey)
  };
}

async function saveSetTemplate(template){
  return putItem(template);
}

async function deleteSetTemplate(setId){
  const { tableName } = getRequiredEnv();
  await getDocClient().send(new DeleteCommand({ TableName:tableName, Key:{ slug:buildSetRecordKey(setId) } }));
}

async function getGeneratedBatch(batchId){
  const record = await getLink(buildBatchRecordKey(batchId));
  return isGeneratedBatchEntity(record) ? record : null;
}

async function commitGeneratedBatch(batch, links){
  return commitLinkGroup(batch, links, null);
}

async function getResumeRecord(id){
  const record = await getLink(RESUME_KEY_PREFIX + id);
  return record?.entityType === 'resume' ? record : null;
}

// The link-table role has conditional UpdateItem and DeleteItem permission.
// An absent row remains absent. For an existing row the condition protects the
// read while the update preserves its exact type, including a missing type.
function guardLinkRow(tableName, slug, observed, condition, names, values){
  const key = { TableName:tableName, Key:{ slug } };
  if (!observed) return { Delete:{ ...key, ConditionExpression:'attribute_not_exists(#slug)', ExpressionAttributeNames:{ '#slug':'slug' } } };
  const typed = Object.hasOwn(observed, 'entityType');
  return { Update:{ ...key,
    ConditionExpression:'attribute_exists(#slug) AND ' + (typed ? 'attribute_exists(#rowType)' : 'attribute_not_exists(#rowType)') + ' AND (' + condition + ')',
    UpdateExpression:typed ? 'SET #rowType = #rowType' : 'REMOVE #rowType',
    ExpressionAttributeNames:{ ...names, '#slug':'slug', '#rowType':'entityType' }, ExpressionAttributeValues:values
  } };
}

// Advance the saved work and delete its owned links in the same transaction.
// An ownership change or a second worker moving the cursor cancels every write.
async function commitResumeRemovalChunk(previous, next, links, observed){
  const { tableName } = getRequiredEnv();
  const operations = [{ Put: {
    TableName: tableName, Item: next,
    ConditionExpression: '#revision = :revision AND #pending = :pending AND size(#issued) = :remaining',
    ExpressionAttributeNames: { '#revision':'revision', '#pending':'removalPending', '#issued':'issued' },
    ExpressionAttributeValues: { ':revision':previous.revision, ':pending':true, ':remaining':previous.issued.length }
  } }];
  for (const link of links) {
    const row = linkDelete(tableName, link.slug);
    row.ConditionExpression += ' AND #owner = :owner';
    row.ExpressionAttributeNames['#owner'] = 'batchId';
    row.ExpressionAttributeValues[':owner'] = previous.resumeId;
    operations.push(retireExact(row, link));
  }
  const owned = new Set(links.map(link => link.slug));
  const processed = previous.issued.length - (next.issued?.length || 0);
  for (const [index, slug] of previous.issued.slice(0, processed).entries()) {
    if (owned.has(slug)) continue;
    const existing = observed ? observed[index] : await getLink(slug);
    operations.push(guardLinkRow(tableName, slug, existing,
      'attribute_not_exists(#owner) OR #owner <> :owner OR (attribute_exists(#rowType) AND #rowType <> :link)',
      { '#owner':'batchId' }, { ':owner':previous.resumeId, ':link':'link' }));
  }
  operations.push(...retireReservations(tableName, links.map(link => link.slug)));
  await getDocClient().send(new TransactWriteCommand({ TransactItems:operations }));
}

// The group revision and all new codes/reservations must succeed together. Previously
// issued link rows keep their destinations and concurrently incremented click counters.
async function commitLinkGroup(record, links, expectedRevision, sourceResumeId, applicationAssociation){
  const { tableName } = getRequiredEnv();
  // A deleted code can still have click history. A new resume starts with fresh codes.
  const histories = await Promise.all(links.map(link => getClickHistoryState(link.slug)));
  if (histories.some(history => history.hasRows)) throw createSlugConflictError('previously used code');
  const putNew = Item => ({
    Put: {
      TableName: tableName, Item, ConditionExpression: 'attribute_not_exists(#slug)',
      ExpressionAttributeNames: { '#slug': 'slug' }
    }
  });
  // A source check and 40 entries fit within DynamoDB's 100-operation limit.
  const first = putNew(record);
  if (expectedRevision !== null) {
    first.Put.ConditionExpression = '#revision = :revision';
    first.Put.ExpressionAttributeNames = { '#revision': 'revision' };
    first.Put.ExpressionAttributeValues = { ':revision': expectedRevision };
  }
  const items = [first];
  // The job association and retry/version guards commit with its codes, within the 100-item limit.
  if (applicationAssociation) {
    const records = Array.isArray(applicationAssociation) ? applicationAssociation : [applicationAssociation];
    items.push(...records.map(putNew));
  }
  if (sourceResumeId) {
    const sourceKey = RESUME_KEY_PREFIX + sourceResumeId;
    const source = await getLink(sourceKey);
    items.push(guardLinkRow(tableName, sourceKey, source,
      '#rowType = :resume AND attribute_not_exists(#removedAt) AND attribute_not_exists(#pending)',
      { '#removedAt':'removedAt', '#pending':'removalPending' }, { ':resume':'resume' }));
  }
  for (const link of links) {
    items.push(putNew({
      slug: buildSlugReservationKey(link.slug), entityType: 'slugReservation', slugLower: link.slugLower,
      canonicalSlug: link.slug, createdAt: link.createdAt, updatedAt: link.updatedAt
    }), putNew(link));
  }
  await getDocClient().send(new TransactWriteCommand({ TransactItems: items }));
}

function buildClickEventItem(event){
  const slug = typeof event.slug === 'string' ? event.slug : '';
  const clickId = typeof event.clickId === 'string' ? event.clickId : '';
  const clickedAt = typeof event.clickedAt === 'string' ? event.clickedAt : '';
  if (!slug || !clickId || !clickedAt) return null;

  return {
    slug,
    clickId,
    entityType: 'clickEvent',
    // Every new event has this schema, regardless of the visitor's choice. Precise
    // consent state and optional geography never enter the indefinite click table.
    locationSchema: locationStore.schemaVersion?.() || 1,
    channel: ['qr', 'link'].includes(event.channel) ? event.channel : 'unknown',
    channelCounted: true,
    ...(event.placementId ? { placementId: event.placementId } : {}),
    clickedAt,
    destination: sanitizeValue(event.destination, 2048),
    statusCode: Number.isFinite(Number(event.statusCode)) ? Number(event.statusCode) : undefined,
    host: sanitizeValue(event.host, 255),
    path: sanitizeValue(event.path, 2048),
    refererHost: sanitizeValue(event.refererHost, 255),
    country: /^[A-Z]{2}$/.test(String(event.country || '')) ? event.country : ''
  };
}

function buildClickTransaction({ tableName, clicksTableName, item, currentAggregateClicks, currentLastOpenedAt = '' }){
  const crypto = require('crypto');
  const aggregateBeforeClick = Number.isFinite(Number(currentAggregateClicks))
    ? Math.max(0, Math.floor(Number(currentAggregateClicks)))
    : 0;
  const requestToken = crypto
    .createHash('sha256')
    .update(`${item.slug}\u0000${item.clickId}\u0000${aggregateBeforeClick}`, 'utf8')
    .digest('hex')
    .slice(0, 36);

  return {
    ClientRequestToken: requestToken,
    TransactItems: [
      {
        Update: {
          TableName: tableName,
          Key: { slug: item.slug },
          ConditionExpression: 'attribute_exists(#slug) AND (attribute_not_exists(#entityType) OR #entityType = :linkType) AND ((attribute_not_exists(#clicks) AND :aggregateBeforeClick = :zero) OR #clicks = :aggregateBeforeClick)',
          UpdateExpression: 'SET clicks = if_not_exists(clicks, :zero) + :one, #channel = if_not_exists(#channel, :zero) + :one, #lastOpenedAt = :lastOpenedAt',
          ExpressionAttributeNames: {
            '#slug': 'slug',
            '#entityType': 'entityType',
            '#clicks': 'clicks',
            '#channel': item.channel === 'qr' ? 'qrOpens' : item.channel === 'link' ? 'linkOpens' : 'unclassifiedOpens',
            '#lastOpenedAt': 'lastOpenedAt'
          },
          ExpressionAttributeValues: {
            ':zero': 0,
            ':one': 1,
            ':linkType': 'link',
            ':aggregateBeforeClick': aggregateBeforeClick,
            ':lastOpenedAt': currentLastOpenedAt > item.clickedAt ? currentLastOpenedAt : item.clickedAt
          }
        }
      },
      {
        Put: {
          TableName: clicksTableName,
          Item: item,
          ConditionExpression: 'attribute_not_exists(#slug) AND attribute_not_exists(#clickId)',
          ExpressionAttributeNames: {
            '#slug': 'slug',
            '#clickId': 'clickId'
          }
        }
      },
      {
        Update: {
          TableName: clicksTableName,
          Key: {
            slug: item.slug,
            clickId: CLICK_BASELINE_ID
          },
          ConditionExpression: 'attribute_not_exists(#clickId) OR (#entityType = :entityType AND #aggregateClicks = :aggregateBeforeClick AND attribute_exists(#historicalClicks) AND attribute_exists(#recordedEventCount))',
          UpdateExpression: 'SET #entityType = if_not_exists(#entityType, :entityType), #historicalClicks = if_not_exists(#historicalClicks, :aggregateBeforeClick), #recordedEventCount = if_not_exists(#recordedEventCount, :zero) + :one, #aggregateClicks = if_not_exists(#aggregateClicks, :aggregateBeforeClick) + :one, #reconciledAt = if_not_exists(#reconciledAt, :clickedAt), #createdAt = if_not_exists(#createdAt, :clickedAt), #updatedAt = :clickedAt',
          ExpressionAttributeNames: {
            '#clickId': 'clickId',
            '#entityType': 'entityType',
            '#historicalClicks': 'historicalClicks',
            '#recordedEventCount': 'recordedEventCount',
            '#aggregateClicks': 'aggregateClicks',
            '#reconciledAt': 'reconciledAt',
            '#createdAt': 'createdAt',
            '#updatedAt': 'updatedAt'
          },
          ExpressionAttributeValues: {
            ':entityType': 'clickBaseline',
            ':aggregateBeforeClick': aggregateBeforeClick,
            ':zero': 0,
            ':one': 1,
            ':clickedAt': item.clickedAt
          }
        }
      }
    ]
  };
}

function isClickTransactionConflict(err){
  return Boolean(err && err.name === 'TransactionCanceledException');
}

async function recordClick(event){
  const clicksTableName = getClicksTableName();
  if (!clicksTableName) return false;

  const item = buildClickEventItem(event);
  if (!item) return false;

  const { tableName } = getRequiredEnv();
  const client = getDocClient();
  let currentAggregateClicks = Number.isFinite(Number(event.currentAggregateClicks))
    ? Math.max(0, Math.floor(Number(event.currentAggregateClicks)))
    : 0;
  let currentLastOpenedAt = event.currentLastOpenedAt || '';

  for (let attempt = 0; attempt < 5; attempt += 1) {
    try {
      await client.send(new TransactWriteCommand(buildClickTransaction({
        tableName,
        clicksTableName,
        item,
        currentAggregateClicks, currentLastOpenedAt
      })));
      if (event.optionalLocation) await locationStore.save(clicksTableName, item, event.optionalLocation);
      return true;
    } catch (err) {
      if (!isClickTransactionConflict(err) || attempt === 4) throw err;
      const latestLink = await getLink(item.slug);
      if (!isLinkEntity(latestLink)) throw err;
      currentAggregateClicks = Number.isFinite(Number(latestLink.clicks))
        ? Math.max(0, Math.floor(Number(latestLink.clicks)))
        : 0;
      currentLastOpenedAt = latestLink.lastOpenedAt || '';
    }
  }

  return false;
}

function requiredClicksTable(){
  const clicksTableName = getClicksTableName();
  if (!clicksTableName) {
    const err = new Error('SHORTLINKS_DDB_CLICKS_TABLE is not configured');
    err.code = 'DDB_CLICKS_ENV_MISSING';
    throw err;
  }
  return clicksTableName;
}

function isHistoricalBaseline(item){
  return item.clickId === CLICK_BASELINE_ID || item.entityType === 'clickBaseline' || /baseline/i.test(item.eventType || '');
}

async function getClickBaseline(slug){
  const TableName = requiredClicksTable();
  const { Item } = await getDocClient().send(new GetCommand({
    TableName, Key: { slug, clickId: CLICK_BASELINE_ID }, ConsistentRead: true
  }));
  return Item || null;
}

function attachHistoryLocations(items){
  const table = getClicksTableName();
  if (!table || !items.some(item => item.locationSchema === 1 || item.locationSchema === 2)) return items;
  return locationStore.attach(table,items);
}

async function readClickHistoryChunk({ slug, beforeId, inclusive, limit, metricsOnly = false, deferLocations = false }){
  const TableName = requiredClicksTable();
  const input = {
    TableName, ConsistentRead: true, ScanIndexForward: false,
    KeyConditionExpression: 'slug = :slug',
    ExpressionAttributeValues: { ':slug': slug }
  };
  if (beforeId) {
    input.KeyConditionExpression += inclusive ? ' AND #clickId <= :id' : ' AND #clickId < :id';
    input.ExpressionAttributeNames = { '#clickId': 'clickId' };
    input.ExpressionAttributeValues[':id'] = beforeId;
  }
  if (metricsOnly) {
    input.ProjectionExpression = '#clickId, clickedAt, #metricChannel, entityType, eventType';
    input.ExpressionAttributeNames = { ...input.ExpressionAttributeNames, '#clickId': 'clickId', '#metricChannel': 'channel' };
  }
  const items = [];
  let cursor;
  do {
    const page = await getDocClient().send(new QueryCommand({
      ...input, Limit: limit - items.length, ExclusiveStartKey: cursor
    }));
    for (const item of page.Items || []) {
      if (!isHistoricalBaseline(item)) items.push(item);
    }
    cursor = page.LastEvaluatedKey;
  } while (cursor && items.length < limit);
  return { items: metricsOnly || deferLocations ? items : await locationStore.attach(TableName, items), more: Boolean(cursor) };
}

async function listClickHistory({ slug, limit }){
  const clicksTableName = requiredClicksTable();
  const client = getDocClient();
  const safeLimit = Number.isFinite(Number(limit)) ? Math.max(1, Math.min(500, Number(limit))) : 100;

  const result = await client.send(new QueryCommand({
    TableName: clicksTableName,
    KeyConditionExpression: 'slug = :slug',
    ExpressionAttributeValues: { ':slug': slug },
    ScanIndexForward: false,
    ConsistentRead: true,
    Limit: safeLimit + 1
  }));

  return result && Array.isArray(result.Items) ? result.Items : [];
}

async function listAnalyticsEvents({ slug = '', maxItems = 20000, maxPages = 40 } = {}){
  const clicksTableName = getClicksTableName();
  if (!clicksTableName) return { items: [], configured: false, truncated: false };
  const client = getDocClient();
  const items = [];
  let cursor;
  let page = 0;
  do {
    const input = {
      TableName: clicksTableName, ExclusiveStartKey: cursor,
      ConsistentRead: true, Limit: Math.min(500, maxItems - items.length)
    };
    if (slug) {
      input.KeyConditionExpression = 'slug = :slug';
      input.ExpressionAttributeValues = { ':slug': slug };
      input.ScanIndexForward = false;
    }
    const result = await client.send(slug ? new QueryCommand(input) : new ScanCommand(input));
    items.push(...(Array.isArray(result?.Items) ? result.Items : []));
    cursor = result?.LastEvaluatedKey;
    page += 1;
  } while (cursor && items.length < maxItems && page < maxPages);
  return { items, configured: true, truncated: Boolean(cursor) };
}

module.exports = {
  getAwsCredentialConfig,
  getAwsCredentialsFromEnv,
  getAwsCredentialEnvInfo,
  getRequiredEnv,
  getLink,
  getLinkWithLegacyFallback,
  putItem,
  upsertLink,
  updateLink,
  buildLinkUpdate,
  setLinkDisabled,
  deleteLink,
  listAllItems,
  listLinks,
  listLinksPage,
  findLinkByLowerSlug,
  getSetTemplate,
  listSetTemplates,
  listSetTemplatesPage,
  saveSetTemplate,
  deleteSetTemplate,
  getGeneratedBatch,
  commitGeneratedBatch,
  commitLinkGroup,
  commitResumeRemovalChunk,
  getResumeRecord,
  isLinkEntity,
  isSetTemplateEntity,
  isGeneratedBatchEntity,
  buildClickEventItem,
  buildClickTransaction,
  recordClick,
  getClickBaseline,
  readClickHistoryChunk,
  attachHistoryLocations,
  listClickHistory,
  listAnalyticsEvents,
  CLICK_TTL_ATTRIBUTE,
  CLICK_BASELINE_ID,
  SLUG_RESERVATION_PREFIX,
  buildSlugReservationKey,
  isSlugConflictError
};
