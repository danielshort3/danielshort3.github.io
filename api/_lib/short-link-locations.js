'use strict';

const { createHash } = require('node:crypto');
const { DescribeTimeToLiveCommand } = require('@aws-sdk/client-dynamodb');
const { BatchGetCommand, GetCommand, PutCommand } = require('@aws-sdk/lib-dynamodb');
const { LOCATION_LIFETIME, eligibleDestination } = require('./short-link-location-consent');
const { createBlobLocationStore } = require('./short-link-location-blob');

function locationDigest(clicksTable, event){
  return createHash('sha256').update([clicksTable, event.slug, event.clickId].join('\0')).digest('hex');
}

function locationKey(clicksTable, event){
  // Partition outside USER#. Neither a browser identifier nor a job ID is needed.
  const id = locationDigest(clicksTable,event);
  return { pk: 'SHORTLINK_LOCATION#' + id, sk: 'LOCATION' };
}

function expiry(event, now){
  const visit = Math.floor(Date.parse(event.clickedAt) / 1000);
  return Number.isFinite(visit) && visit <= now && visit + LOCATION_LIFETIME > now ? visit + LOCATION_LIFETIME : 0;
}

function addHistoryLocation(click, event){
  const text = name => typeof event[name] === 'string' ? event[name] : '';
  if (event.locationSchema == null) {
    Object.assign(click,{ city:text('city'), region:text('region') });
    return;
  }
  if (![1,2].includes(event.locationSchema) || typeof event.country !== 'string' ||
      !/^[A-Z]{2}$/.test(event.country) || !eligibleDestination(event.destination)) return;
  const observedAt = Math.floor(Date.now() / 1000);
  const cutoff = expiry(event,observedAt);
  if (!cutoff) return;
  let values = { city:text('city'), region:text('region') };
  // JSON.stringify reads each field after all paged reads and job attribution.
  // Do not send a location if it expires while the response is being assembled.
  for (const name of ['city','region']) {
    if (!values[name]) continue;
    Object.defineProperty(click,name,{ enumerable:true, get(){
      const current = Math.floor(Date.now() / 1000);
      if (!(current >= observedAt && current < cutoff)) values = null;
      return values?.[name];
    } });
  }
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

function createLocationRouter(toolsStore, { enabled = () => process.env.SHORTLINKS_LOCATION_STORE === 'professional-blob', ...clientOptions } = {}){
  const blob = createBlobLocationStore({ ...clientOptions, digest:locationDigest, expiry });
  return {
    // All visits within a deployment have the same schema, regardless of consent.
    schemaVersion:() => enabled() ? 2 : 1,
    save(table,event,location){
      if (event.locationSchema === 2) return enabled() ? blob.save(table,event,location) : undefined;
      return toolsStore.save(table,event,location);
    },
    async attach(table,events){
      if (!enabled() || !events.some(event => event.locationSchema === 2)) return toolsStore.attach(table,events);
      const old = events.filter(event => event.locationSchema !== 2);
      if (!old.length) return blob.attach(table,events);
      const current = events.filter(event => event.locationSchema === 2);
      const [olderLocations,newLocations] = await Promise.all([toolsStore.attach(table,old),blob.attach(table,current)]);
      let oldIndex = 0, currentIndex = 0;
      return events.map(event => event.locationSchema === 2 ? newLocations[currentIndex++] : olderLocations[oldIndex++]);
    }
  };
}

const locationStore = createLocationRouter(createLocationStore(() => require('./tools-store-ddb').getExpiringTable()));
module.exports = { createLocationStore, createLocationRouter, locationStore, addHistoryLocation };
