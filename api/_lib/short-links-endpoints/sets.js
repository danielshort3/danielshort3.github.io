/*
  Admin API for a short-link set template or template generation.
*/
'use strict';

const {
  deleteSetTemplate,
  getSetTemplate,
  listSetTemplates,
  listSetTemplatesPage,
  saveSetTemplate
} = require('../short-links-store');
const {
  getRequestBaseUrl,
  authorizeAdminRequest,
  normalizeSetId,
  readJson,
  sendJson
} = require('../short-links');
const {
  buildSetTemplateRecord,
  MAX_SET_ENTRIES,
  serializeSetTemplate
} = require('../short-links-sets');

const { catalogForRequest, inputError } = require('../short-links-destinations');
const { generateBatch } = require('../short-links-generate');
const COLLECTION_SENTINEL = '__collection__';

function getRouteParts(req){
  const direct = req.query && req.query.setId;
  if (Array.isArray(direct)) return direct.map(part => String(part || '').trim()).filter(Boolean);
  if (typeof direct === 'string' && direct.trim()) return [direct.trim()];
  try {
    const url = new URL(req.url, getRequestBaseUrl(req));
    const match = url.pathname.match(/\/api\/short-links\/sets\/(.+)$/);
    if (!match) return [];
    return match[1]
      .split('/')
      .map(part => decodeURIComponent(part || '').trim())
      .filter(Boolean);
  } catch {
    return [];
  }
}

function buildShortUrl(slug, req){
  const base = getRequestBaseUrl(req);
  try {
    const url = new URL(base);
    const host = String(url.hostname || '').toLowerCase();
    if (host === 'localhost' || host === '127.0.0.1' || host.endsWith('.vercel.app')) {
      return `${url.origin}/go/${slug}`;
    }
  } catch {}
  return `https://dshort.me/${slug}`;
}

function isCollectionRoute(parts){
  return Array.isArray(parts)
    && parts.length === 1
    && String(parts[0] || '').trim().toLowerCase() === COLLECTION_SENTINEL;
}

function getSearchParams(req){
  try {
    return new URL(req.url, getRequestBaseUrl(req)).searchParams;
  } catch {
    return new URLSearchParams();
  }
}

function normalizePageLimit(value){
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 50;
  return Math.max(1, Math.min(200, Math.floor(numeric)));
}

function serializeGeneratedLink(record, req){
  const slug = typeof record?.slug === 'string' ? record.slug : '';
  return {
    label: typeof record?.label === 'string' ? record.label : '',
    slug,
    shortUrl: slug ? buildShortUrl(slug, req) : '',
    destination: typeof record?.destination === 'string' ? record.destination : ''
  };
}

async function prepareTemplate(body, existing){
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw inputError('Invalid template settings.');
  if (Array.isArray(body.entries) && body.entries.length > MAX_SET_ENTRIES) {
    throw inputError('A template can contain up to ' + MAX_SET_ENTRIES + ' rows.');
  }
  const record = buildSetTemplateRecord(body, existing);
  if (!record.title) throw inputError('Template title is required');
  if (!record.entries.length) throw inputError('Add at least one valid URL row before saving the set');
  const catalog = catalogForRequest();
  await Promise.all(record.entries.map(async row => {
    if (!row.enabled || !row.target) return;
    const resolved = await catalog.resolve(row.target, record.defaultEdition || 'personal', row);
    row.destination = resolved.destination;
    row.target = { ...resolved.target, edition: row.target.edition };
  }));
  return record;
}

function sendError(res, err){
  const status = err.statusCode || (err.code === 'DDB_ENV_MISSING' ? 503 : 502);
  const message = err.statusCode || err.code === 'DDB_ENV_MISSING' ? err.message : 'DynamoDB backend unavailable';
  sendJson(res, status, { ok: false, error: message, ...(err.rowId ? { rowId: err.rowId } : {}) });
}

module.exports = async (req, res) => {
  if (!await authorizeAdminRequest(req, res)) return;

  const parts = getRouteParts(req);
  if (parts.length === 1 && parts[0] === '_destinations') {
    if (req.method !== 'GET') {
      res.setHeader('Allow', 'GET');
      sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
      return;
    }
    sendJson(res, 200, await catalogForRequest().catalog());
    return;
  }
  if (isCollectionRoute(parts)) {
    if (req.method === 'GET') {
      try {
        const params = getSearchParams(req);
        if (String(params.get('pageMode') || '').trim().toLowerCase() === 'storage') {
          const limit = normalizePageLimit(params.get('limit'));
          const page = await listSetTemplatesPage({
            limit,
            cursor: String(params.get('cursor') || '').trim()
          });
          sendJson(res, 200, {
            ok: true,
            sets: page.items.map(serializeSetTemplate),
            pagination: {
              mode: 'storage',
              total: null,
              limit,
              cursor: String(params.get('cursor') || '').trim(),
              nextCursor: page.nextCursor
            }
          });
          return;
        }
        const items = await listSetTemplates();
        sendJson(res, 200, {
          ok: true,
          sets: items.map(serializeSetTemplate)
        });
        return;
      } catch (err) {
        if (err.code === 'DDB_ENV_MISSING') {
          sendJson(res, 503, { ok: false, error: err.message });
          return;
        }
        if (err.code === 'INVALID_CURSOR') {
          sendJson(res, 400, { ok: false, error: err.message });
          return;
        }
        sendJson(res, 502, { ok: false, error: 'DynamoDB backend unavailable' });
        return;
      }
    }

    if (req.method === 'POST') {
      let body;
      try {
        body = await readJson(req);
      } catch {
        sendJson(res, 400, { ok: false, error: 'Invalid JSON body' });
        return;
      }

      let record;
      try {
        record = await prepareTemplate(body, null);
        await saveSetTemplate(record);
      } catch (err) {
        sendError(res, err);
        return;
      }

      sendJson(res, 200, { ok: true, set: serializeSetTemplate(record) });
      return;
    }

    res.statusCode = 405;
    res.setHeader('Allow', 'GET, POST');
    sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
    return;
  }

  const isGenerateRoute = parts.length >= 2 && parts[parts.length - 1].toLowerCase() === 'generate';
  const setId = normalizeSetId(isGenerateRoute ? parts.slice(0, -1).join('-') : parts.join('-'));
  if (!setId) {
    sendJson(res, 400, { ok: false, error: 'Invalid set ID' });
    return;
  }

  if (isGenerateRoute && req.method === 'POST') {
    let body;
    try {
      body = await readJson(req);
    } catch {
      sendJson(res, 400, { ok: false, error: 'Invalid JSON body' });
      return;
    }
    try {
      const batch = await generateBatch(setId, body);
      const { batchId, batchTitle, templateId, templateTitle, edition, randomLength, permanent, expiresAt } = batch;
      const context = { type: batch.contextType, entryId: batch.contextEntryId, company: batch.contextCompany, title: batch.contextTitle };
      sendJson(res, 200, {
        ok: true, batch: { batchId, batchTitle, templateId, templateTitle, edition, randomLength, permanent, expiresAt, context },
        links: batch.links.map(link => serializeGeneratedLink(link, req))
      });
    } catch (err) {
      sendError(res, err);
    }
    return;
  }

  let existing;
  try {
    existing = await getSetTemplate(setId);
  } catch (err) {
    if (err.code === 'DDB_ENV_MISSING') {
      sendJson(res, 503, { ok: false, error: err.message });
      return;
    }
    sendJson(res, 502, { ok: false, error: 'DynamoDB backend unavailable' });
    return;
  }

  if (!existing) {
    sendJson(res, 404, { ok: false, error: 'Not Found' });
    return;
  }

  if (!isGenerateRoute && req.method === 'GET') {
    sendJson(res, 200, { ok: true, set: serializeSetTemplate(existing) });
    return;
  }

  if (!isGenerateRoute && req.method === 'PATCH') {
    let body;
    try {
      body = await readJson(req);
    } catch {
      sendJson(res, 400, { ok: false, error: 'Invalid JSON body' });
      return;
    }

    let next;
    try {
      next = await prepareTemplate(body, existing);
      await saveSetTemplate(next);
    } catch (err) {
      sendError(res, err);
      return;
    }

    sendJson(res, 200, { ok: true, set: serializeSetTemplate(next) });
    return;
  }

  if (!isGenerateRoute && req.method === 'DELETE') {
    try {
      await deleteSetTemplate(setId);
    } catch (err) {
      if (err.code === 'DDB_ENV_MISSING') {
        sendJson(res, 503, { ok: false, error: err.message });
        return;
      }
      sendJson(res, 502, { ok: false, error: 'DynamoDB backend unavailable' });
      return;
    }

    sendJson(res, 200, { ok: true });
    return;
  }

  res.statusCode = 405;
  res.setHeader('Allow', isGenerateRoute ? 'POST' : 'GET, PATCH, DELETE');
  sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
};
