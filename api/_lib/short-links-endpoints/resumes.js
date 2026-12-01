'use strict';

const { authorizeAdminRequest, readJson, sendJson } = require('../short-links');
const { resumeService } = require('../short-links-resumes');
const { historyOptions } = require('../short-links-history');

module.exports = async (req, res, parts) => {
  if (!await authorizeAdminRequest(req, res)) return;
  const history = parts.length === 2 && parts[1] === 'clicks';
  if (parts.length > 1 && !history) return sendJson(res, 404, { ok: false, error: 'Resume not found.' });
  const id = parts[0] || '';
  const methods = history ? ['GET'] : id ? ['GET', 'PATCH', 'DELETE'] : ['GET', 'POST'];
  if (!methods.includes(req.method)) {
    res.setHeader('Allow', methods.join(', '));
    return sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
  }
  try {
    const service = resumeService();
    if (req.method === 'GET') {
      if (history) return sendJson(res, 200, { ok: true, ...await service.history(id, historyOptions(req)) });
      if (id) return sendJson(res, 200, { ok: true, resume: await service.detail(id) });
      return sendJson(res, 200, { ok: true, resumes: await service.list() });
    }
    let body;
    try {
      body = await readJson(req);
    } catch (error) {
      return sendJson(res, error.statusCode || 400, { ok: false, error: 'Invalid resume request body.' });
    }
    if (req.method === 'DELETE') {
      const result = await service.remove(id, body?.revision, body);
      return sendJson(res, 200, { ok: true, ...result });
    }
    return sendJson(res, 200, { ok: true, resume: await service.save(id, body) });
  } catch (error) {
    const missingTable = ['DDB_ENV_MISSING', 'DDB_CLICKS_ENV_MISSING'].includes(error.code);
    const status = error.statusCode || (missingTable ? 503 : 502);
    const message = error.statusCode ? error.message : 'Resume links are temporarily unavailable.';
    return sendJson(res, status, { ok: false, error: message });
  }
};
