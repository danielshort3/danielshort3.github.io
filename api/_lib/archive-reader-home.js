'use strict';

const { createHmac, randomBytes } = require('node:crypto');
const { readFile } = require('node:fs/promises');
const path = require('node:path');
const { withArchiveAdmin, send } = require('./archive-reader-cloud');
const { createReceipt } = require('./archive-reader-usage');

const ORIGIN = 'https://www.danielshort.me';
const ENDPOINT = 'https://daniel-pc.tail9686c5.ts.net:8443/home-archive/';

function homeArchiveConfig(env = process.env) {
  const mode = env.HOME_ARCHIVE_MODE || 'home-first';
  if (env.VERCEL_ENV !== 'production' || mode === 'aws-only') return null;
  const identity = env.HOME_ARCHIVE_IDENTITY;
  if (!['home-first', 'home-only'].includes(mode) || !/^[a-f0-9]{24}$/.test(identity) ||
      Buffer.byteLength(env.HOME_ARCHIVE_SECRET || '') < 32) return null;
  // Only these public values enter the authenticated reader.
  return { identity, endpoint: ENDPOINT, homeOnly: mode === 'home-only' };
}

function createTicketHandler(env = process.env) {
  return withArchiveAdmin((req, res) => {
    if (req.headers.origin !== ORIGIN) return send(req, res, 403, { error: 'Use the production reader.' });
    const usage = req.headers['x-archive-usage'];
    // An AWS-only read or a circuit break can bypass the PC grant entirely.
    // This request returns no credentials or access to either backend.
    if (usage === 'aws') {
      if (env.VERCEL_ENV !== 'production' || env.HOME_ARCHIVE_MODE === 'home-only') {
        return send(req, res, 403, { ok: false });
      }
      return send(req, res, 200, { receipt: createReceipt(req, 'aws') });
    }
    const config = homeArchiveConfig(env);
    if (!config) return send(req, res, 503, { error: 'Home search is unavailable.' });
    // This endpoint accepts no search text, file, or conversation identifier.
    const now = Math.floor(Date.now() / 1000);
    const payload = Buffer.from(JSON.stringify({
      aud: 'archive:read', origin: ORIGIN, snapshot: config.identity, iat: now, exp: now + 60,
      nonce: randomBytes(18).toString('hex')
    })).toString('base64url');
    const mac = createHmac('sha256', env.HOME_ARCHIVE_SECRET).update(payload).digest('hex');
    return send(req, res, 200, {
      ticket: payload + '.' + mac, identity: config.identity,
      ...(usage === 'search' ? { receipt: createReceipt(req, config.homeOnly ? 'home' : 'both') } : {})
    });
  });
}

// The companion owns reader.html. Apply this website-only adapter when serving
// the authenticated frame, leaving both generated reader distributions intact.
async function renderHomeReader(reader, config, connectPolicy) {
  const script = await readFile(path.join(__dirname, 'archive-reader/home.js'), 'utf8');
  const hook = 'const result=await invokeCloud(action,args,signal,true);';
  // The browser enforces both the response header and the reader's own policy.
  // Keep the same narrow endpoint list in both for the authenticated frame.
  const embeddedPolicy = "connect-src 'self' https://*.lambda-url.us-east-2.on.aws;";
  const start = reader.indexOf('function setCloudHealth(state)');
  const end = reader.indexOf('async function signedCloudRequest(', start);
  if (start < 0 || end <= start || !reader.includes(hook) || !reader.includes(embeddedPolicy)) {
    throw Error('Unsupported archive reader version.');
  }
  const rendered = (reader.slice(0, start) + 'const homeArchive = ' + JSON.stringify(config) + ';\n' + script + '\n' + reader.slice(end))
    .replace(embeddedPolicy, connectPolicy)
    .replace(hook, 'const result=await invokeArchive(action,args,signal);')
    // Only a successful, still-current initial search reaches this branch.
    // Paged results, history restoration and the local ZIP reader do not count.
    .replace('if(!more&&!restoring){trackQuery(query);',
      'if(!more&&!restoring){if(cloudMode)reportArchiveSearch(data);trackQuery(query);');
  if (!config) return rendered;
  return rendered
    .replaceAll('AWS · Connecting', 'Home PC · Connecting')
    .replace('Search AWS conversations', 'Search private conversations')
    .replace('Opening your private AWS archive', 'Opening your private archive')
    .replace("'AWS · '+fmt", "archiveProvider+' · '+fmt")
    .replace('CPU theme search in AWS.', 'CPU theme search.')
    .replace('Preparing AWS search', 'Preparing search')
    .replace('AWS conversation archive', 'Private conversation archive')
    .replace("throw Error(response.status===429?", "if(response.status===409)throw Error('Archive versions differ. Reload the reader.');\n    throw Error(response.status===429?");
}

module.exports = { homeArchiveConfig, createTicketHandler, issueTicket: createTicketHandler(), renderHomeReader };
