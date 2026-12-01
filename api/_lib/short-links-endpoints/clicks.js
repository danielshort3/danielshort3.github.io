'use strict';

const store = require('../short-links-store');
const { authorizeAdminRequest, sendJson, normalizeSlug } = require('../short-links');
const { readClickHistory, historyOptions } = require('../short-links-history');

module.exports = async (req, res) => {
  if (!await authorizeAdminRequest(req, res)) return;
  if (req.method !== 'GET') {
    res.setHeader('Allow', 'GET');
    return sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
  }
  const slug = normalizeSlug(Array.isArray(req.query?.slug) ? req.query.slug.join('/') : req.query?.slug);
  if (!slug) return sendJson(res, 400, { ok: false, error: 'Invalid slug' });
  try {
    const link = await store.getLinkWithLegacyFallback(slug) || { slug };
    const history = await readClickHistory('link:' + link.slug, [link], historyOptions(req), store);
    return sendJson(res, 200, { ok: true, slug: link.slug, ...history });
  } catch (error) {
    const missingTable = ['DDB_ENV_MISSING', 'DDB_CLICKS_ENV_MISSING'].includes(error.code);
    const status = missingTable ? 503 : error.statusCode || 502;
    return sendJson(res, status, { ok: false, error: status === 502 ? 'DynamoDB backend unavailable' : error.message });
  }
};
