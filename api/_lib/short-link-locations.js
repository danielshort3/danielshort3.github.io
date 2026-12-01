'use strict';

const { createHash } = require('node:crypto');
const { DescribeTimeToLiveCommand } = require('@aws-sdk/client-dynamodb');
const { BatchGetCommand, GetCommand, PutCommand } = require('@aws-sdk/lib-dynamodb');
const { LOCATION_LIFETIME, eligibleDestination } = require('./short-link-location-consent');

function locationKey(clicksTable, event){
  // Partition outside USER#. Neither a browser identifier nor a job ID is needed.
  const id = createHash('sha256').update([clicksTable, event.slug, event.clickId].join('\0')).digest('hex');
  return { pk: 'SHORTLINK_LOCATION#' + id, sk: 'LOCATION' };
}

function expiry(event, now){
  const visit = Math.floor(Date.parse(event.clickedAt) / 1000);
  return Number.isFinite(visit) && visit <= now && visit + LOCATION_LIFETIME > now ? visit + LOCATION_LIFETIME : 0;
}

function createLocationStore(getTable, clock = Date.now){
  let checked = null;

  async function ttlEnabled({ client, tableName, ttlAttribute }, options){
    if (checked && checked.client === client && checked.tableName === tableName &&
        checked.attribute === ttlAttribute && checked.until > clock()) return checked.enabled;
    const result = await client.send(new DescribeTimeToLiveCommand({ TableName: tableName }), options);
    const ttl = result.TimeToLiveDescription;
    const enabled = ttl?.TimeToLiveStatus === 'ENABLED' && ttl.AttributeName === ttlAttribute;
    checked = { client, tableName, attribute: ttlAttribute, enabled, until: clock() + 60000 };
    return enabled;
  }

  async function save(clicksTable, event, location){
    const expires = expiry(event, Math.floor(clock() / 1000));
    if (!expires || !location || (!location.city && !location.region)) return;
    try {
      const table = getTable();
      const options = { abortSignal: AbortSignal.timeout(1200) };
      if (!await ttlEnabled(table, options)) return;
      await table.client.send(new PutCommand({
        TableName: table.tableName,
        Item: {
          ...locationKey(clicksTable, event), [table.ttlAttribute]: expires,
          ...(location.city ? { city: location.city } : {}),
          ...(location.region ? { region: location.region } : {})
        }
      }), options);
    } catch (error) {
      // The operational visit is already committed. A sidecar failure must never retry it.
      console.warn('Optional short-link location was unavailable', error.name);
    }
  }

  async function readKeys(table, keys, options){
    const { client, tableName } = table;
    let rows = [];
    let remaining = keys;
    try {
      const response = await client.send(new BatchGetCommand({
        RequestItems: { [tableName]: { Keys: keys, ConsistentRead: true } }
      }), options);
      rows = response.Responses?.[tableName] || [];
      remaining = response.UnprocessedKeys?.[tableName]?.Keys || [];
    } catch (error) {
      if (error.name !== 'AccessDeniedException') throw error;
      // Some installations only grant GetItem to the existing Tools role.
    }
    for (let index = 0; index < remaining.length; index += 10) {
      const page = await Promise.all(remaining.slice(index, index + 10).map(Key =>
        client.send(new GetCommand({ TableName: tableName, Key, ConsistentRead: true }), options)));
      rows.push(...page.map(result => result.Item).filter(Boolean));
    }
    return rows;
  }

  async function attach(clicksTable, events){
    const now = Math.floor(clock() / 1000);
    const recent = events.filter(event => event.locationSchema === 1 && event.country &&
      expiry(event, now) && eligibleDestination(event.destination));
    if (!recent.length) return events;
    const byKey = new Map();
    try {
      const table = getTable();
      const options = { abortSignal: AbortSignal.timeout(2200) };
      for (let index = 0; index < recent.length; index += 100) {
        const keys = recent.slice(index, index + 100).map(event => locationKey(clicksTable, event));
        for (const row of await readKeys(table, keys, options)) {
          byKey.set(row.pk, { city: row.city, region: row.region, expires: row[table.ttlAttribute] });
        }
      }
    } catch (error) {
      console.warn('Optional short-link location could not be read', error.name);
    }
    return events.map(event => {
      if (event.locationSchema !== 1) return event;
      const ends = expiry(event, Math.floor(clock() / 1000));
      const location = ends && byKey.get(locationKey(clicksTable, event).pk);
      // Reads stop at the visit's expiry even during DynamoDB's asynchronous TTL cleanup.
      if (!location || location.expires !== ends) return event;
      return { ...event, city: location.city || '', region: location.region || '' };
    });
  }

  return { save, attach };
}

const locationStore = createLocationStore(() => require('./tools-store-ddb').getExpiringTable());
module.exports = { createLocationStore, locationStore };
