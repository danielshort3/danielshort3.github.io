'use strict';

const { readJson, sendJson } = require('../short-links');
const { historyOptions } = require('../short-links-history');
const { suiteIdentity, ownedTrackerJobs } = require('../short-links-application-tracker');
const { applicationService } = require('../short-links-applications');

function makeHandler(authenticate = suiteIdentity, getJobs = ownedTrackerJobs, getService = applicationService){
  return async (req, res, parts) => {
    try {
      const identity = await authenticate(req);
      const id = parts[0] || '';
      const clicks = parts.length === 2 && parts[1] === 'clicks';
      if (id.length > 180 || (parts.length > 1 && !clicks)) return sendJson(res, 404, { ok:false, error:'Job record not found.' });
      const methods = id && !clicks ? ['GET','POST'] : ['GET'];
      if (!methods.includes(req.method)) {
        res.setHeader('Allow', methods.join(', '));
        return sendJson(res, 405, { ok:false, error:'Method Not Allowed' });
      }
      const jobs = await getJobs(identity, id);
      const service = getService();
      const params = new URL(req.url || '/', 'https://localhost').searchParams;
      if (!id) return sendJson(res, 200, { ok:true, applications:await service.list(identity.owner, jobs, params.get('resumeId')) });
      const [job] = jobs;
      if (clicks) {
        const options = { ...historyOptions(req), resumeId:params.get('resumeId'), slug:params.get('slug'),
          page:params.get('page'), channel:params.get('channel') };
        const result = await service.history(identity.owner, job, options);
        return sendJson(res, 200, { ok:true, ...result });
      }
      if (req.method === 'GET') return sendJson(res, 200, { ok:true, application:await service.detail(identity.owner, job) });
      let body;
      try { body = await readJson(req); } catch (error) {
        return sendJson(res, error.statusCode || 400, { ok:false, error:'Invalid resume request body.' });
      }
      return sendJson(res, 200, { ok:true, ...await service.change(identity.owner, job, body) });
    } catch (error) {
      const status = error.statusCode || (['DDB_ENV_MISSING','DDB_CLICKS_ENV_MISSING'].includes(error.code) ? 503 : 502);
      return sendJson(res, status, { ok:false, error:error.statusCode ? error.message : 'Application link activity is temporarily unavailable.' });
    }
  };
}

module.exports = makeHandler();
module.exports.makeHandler = makeHandler;
