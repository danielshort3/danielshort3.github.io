'use strict';

const { getVercelOidcToken } = require('@vercel/oidc');
const { LOCATION_LIFETIME, eligibleDestination } = require('./short-link-location-consent');

const SERVICE_URL = 'https://professional-private.vercel.app/api/shortlink-locations';
// One request fits a single provider read wave. Several can finish independently.
const BATCH_SIZE = 8;
const MAX_CONCURRENT_READS = 3;
const WRITE_WINDOW = 120;

function cleanLocation(value){
  if (!value || typeof value !== 'object') return null;
  const city = typeof value.city === 'string' && value.city.length <= 100 && /\p{L}/u.test(value.city) &&
    !/\d{4}|(?:\d+\.){3}\d+/.test(value.city) &&
    /^[\p{L}\p{M}0-9 .'\u2019()-]+$/u.test(value.city) ? value.city.trim() : '';
  const region = typeof value.region === 'string' && /^[A-Z0-9]{1,3}$/.test(value.region) ? value.region : '';
  return city || region ? { city, region } : null;
}

// Bound the entire request, including the OIDC exchange which does not accept
// an AbortSignal. Its completion after a timeout must never start a service call.
async function withDeadline(ms, execute){
  const controller = new AbortController();
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      controller.abort();
      reject(new Error('Optional-location request timed out'));
    }, ms);
  });
  try { return await Promise.race([execute(controller.signal),timeout]); }
  finally { clearTimeout(timer); }
}

function createBlobLocationStore({ digest, expiry, clock = Date.now, token = getVercelOidcToken,
  request = fetch, writeTimeout = 1200, readTimeout = 6000 }){
  let latestSecond = 0;
  function now(){
    const current = Math.floor(clock() / 1000);
    if (!Number.isSafeInteger(current)) return NaN;
    // A clock adjustment must not revive an expiry already observed by this process.
    latestSecond = Math.max(latestSecond,current);
    return latestSecond;
  }
  function valid(expiresAt){
    const time = now();
    return Number.isSafeInteger(expiresAt) && expiresAt > time && expiresAt <= time + LOCATION_LIFETIME;
  }

  function freshForWrite(expiresAt){
    const time = now();
    const visitedAt = expiresAt - LOCATION_LIFETIME;
    return visitedAt <= time && time - visitedAt <= WRITE_WINDOW;
  }

  function visit(table, event){
    if (typeof table !== 'string' || !table || event?.locationSchema !== 2 || typeof event.slug !== 'string' || !event.slug ||
        typeof event.clickId !== 'string' || !event.clickId || typeof event.country !== 'string' || !/^[A-Z]{2}$/.test(event.country) ||
        !eligibleDestination(event.destination)) return null;
    const expiresAt = expiry(event, now());
    return expiresAt ? { key:digest(table, event), expiresAt } : null;
  }

  async function post(bearer, payload, signal){
    signal.throwIfAborted();
    if (typeof bearer !== 'string' || !bearer || bearer.length > 16000) throw new Error('Workload credential unavailable');
    const response = await request(SERVICE_URL, {
      method:'POST', headers:{ authorization:'Bearer ' + bearer, 'content-type':'application/json', accept:'application/json' },
      redirect:'error', cache:'no-store', signal, body:JSON.stringify(payload)
    });
    if (!response.ok) throw new Error('Optional-location service unavailable');
    const data = await response.json();
    signal.throwIfAborted();
    if (data?.ok !== true) throw new Error('Invalid optional-location response');
    return data;
  }

  async function save(table, event, location){
    const meta = visit(table, event), clean = cleanLocation(location);
    if (!meta || !clean || !freshForWrite(meta.expiresAt)) return;
    try {
      await withDeadline(writeTimeout, async signal => {
        const bearer = await token({ audience:SERVICE_URL });
        if (freshForWrite(meta.expiresAt)) await post(bearer, { op:'put', ...meta, ...clean }, signal);
      });
    } catch {
      // The visit is already durable. Never retry a click or expose service data in logs.
      console.warn('Optional short-link location could not be saved to the private service');
    }
  }

  async function attach(table, events){
    const expected = new Map();
    const keysByEvent = new Map();
    for (const event of events) {
      const meta = visit(table,event);
      if (!meta) continue;
      expected.set(meta.key,meta.expiresAt);
      keysByEvent.set(event,meta.key);
    }
    if (!expected.size) return events;
    const known = new Map();
    try {
      await withDeadline(readTimeout, async signal => {
        const bearer = await token({ audience:SERVICE_URL });
        const keys = [...expected.keys()];
        let offset = 0, failed = false;
        async function worker(){
          while (!signal.aborted && offset < keys.length) {
            const batch = keys.slice(offset,offset + BATCH_SIZE).filter(key => valid(expected.get(key)));
            offset += BATCH_SIZE;
            if (!batch.length) continue;
            try {
              const { locations } = await post(bearer,{ op:'read', keys:batch },signal);
              if (!Array.isArray(locations) || locations.length > batch.length) throw new Error('Invalid optional-location response');
              const requested = new Set(batch);
              for (const row of locations) {
                if (!requested.has(row?.key) || row.expiresAt !== expected.get(row.key) || !valid(row.expiresAt)) continue;
                const clean = cleanLocation(row);
                if (clean) {
                  requested.delete(row.key);
                  known.set(row.key,clean);
                }
              }
            } catch {
              failed = true;
              return;
            }
          }
        }
        const workers = Math.min(MAX_CONCURRENT_READS,Math.ceil(keys.length / BATCH_SIZE));
        await Promise.all(Array.from({ length:workers },worker));
        if (failed) throw new Error('Optional-location batch was unavailable');
      });
    } catch {
      console.warn('Optional short-link location could not be read from the private service');
    }
    return events.map(event => {
      const key = keysByEvent.get(event);
      const location = known.get(key);
      return location && valid(expected.get(key)) ? { ...event, ...location } : event;
    });
  }

  return { save, attach };
}

module.exports = { createBlobLocationStore };
