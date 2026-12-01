'use strict';

const { createHash } = require('node:crypto');
const { getBearerToken } = require('./tools-api');
const { verifyCognitoIdToken } = require('./cognito-jwt');
const { isToolsAdminClaims, isAdminRequest } = require('./short-links');
const { inputError } = require('./short-links-destinations');

// The same API Gateway and Cognito application used by the standalone tracker.
// Only the tracker ID token is forwarded to this fixed host.
const TRACKER_BASE = 'https://fhp2is6v8h.execute-api.us-east-2.amazonaws.com/prod';
const textField = value => typeof value === 'string' ? value : '';

async function suiteIdentity(req, verify = verifyCognitoIdToken){
  const token = getBearerToken(req);
  if (!token) throw inputError('Sign in to the Job Application Tracker.', 401);
  let claims;
  try { claims = await verify(token); } catch {
    throw inputError('Sign in to the Job Application Tracker.', 401);
  }
  if (!claims?.sub || claims.token_use !== 'id') throw inputError('Sign in to the Job Application Tracker.', 401);
  if (!isToolsAdminClaims(claims) && !isAdminRequest({ headers: { 'x-admin-token': req.headers?.['x-admin-token'] } })) {
    throw inputError('Connect Short Links to see resume activity.', 403);
  }
  return { token, sub: claims.sub, owner: createHash('sha256').update(claims.sub).digest('hex') };
}

async function ownedTrackerJobs(identity, id = '', fetcher = fetch){
  async function readPage(path, { projected = false, exact = false, cursor = '', limit = 32 } = {}){
    const url = new URL(TRACKER_BASE + '/api/' + path);
    if (projected) url.searchParams.set('view', 'resume-suite');
    if (exact) url.searchParams.set('entryId', id);
    if (cursor) url.searchParams.set('cursor', cursor);
    let result;
    for (;;) {
      if (limit) url.searchParams.set('limit', String(limit));
      result = await fetcher(url, { headers:{ Authorization:'Bearer ' + identity.token }, redirect:'error', signal:AbortSignal.timeout(12000) });
      // The previous Lambda applies a byte ceiling to full notes and attachments.
      if (result.status !== 413 || !limit || limit <= 1) break;
      limit = Math.max(1, Math.floor(limit / 2));
    }
    if (result.status === 401 || result.status === 403) throw inputError('Sign in to the Job Application Tracker.', result.status);
    if (projected && [400,404].includes(result.status)) return null;
    if (!result.ok) throw inputError('The Job Application Tracker is temporarily unavailable.', 502);
    const body = await result.json();
    if (!Array.isArray(body?.items) || (body.nextCursor != null && typeof body.nextCursor !== 'string')) {
      throw inputError('Job records are temporarily unavailable.', 502);
    }
    // Old releases ignore view/entryId and can return full records. Discard their
    // private fields and unrelated records before another page is requested.
    const jobs = [];
    for (const item of body.items) {
      if (item?.userId !== identity.sub || typeof item.applicationId !== 'string' ||
          !['application','prospect'].includes(item.recordType || 'application') || (id && item.applicationId !== id)) continue;
      jobs.push({ applicationId:item.applicationId, company:textField(item.company), title:textField(item.title),
        recordType:item.recordType || 'application', createdAt:textField(item.createdAt), updatedAt:textField(item.updatedAt) });
    }
    return { jobs, projected:body.resumeSuiteVersion === 1, paginated:Object.hasOwn(body, 'nextCursor'), cursor:body.nextCursor || '' };
  }
  async function collection(path, page){
    const jobs = [];
    const seen = new Set();
    if (!page) page = await readPage(path);
    if (id && page.jobs.length) return page.jobs;
    // The oldest tracker collection omitted nextCursor; its unparameterized
    // route is the established unpaged listing used by the standalone tracker.
    if (!page.paginated) page = await readPage(path, { limit:0 });
    for (;;) {
      jobs.push(...page.jobs);
      if ((id && jobs.length) || !page.cursor) return jobs;
      if (seen.has(page.cursor)) throw inputError('Job records could not be paged.', 502);
      seen.add(page.cursor);
      page = await readPage(path, { cursor:page.cursor, projected:page.projected, limit:page.projected ? 250 : 32 });
      if (!page) throw inputError('Job records could not be paged.', 502);
    }
  }
  if (id) {
    const probe = await readPage('applications', { projected:true, exact:true, limit:1 });
    if (probe?.jobs.length) return [probe.jobs[0]];
    if (!probe?.projected) {
      // Promoted prospects retain their original key on newer trackers. On an
      // older release search both owner-scoped collections, starting with the
      // likely one and reusing the probed application's page and cursor.
      const paths = id.startsWith('PROSPECT#') ? ['prospects','applications'] : ['applications','prospects'];
      for (const path of paths) {
        const jobs = await collection(path, path === 'applications' ? probe : null);
        if (jobs.length) return [jobs[0]];
      }
    }
    throw inputError('Job record not found.', 404);
  }
  const groups = await Promise.all(['applications','prospects'].map(async path => collection(path, await readPage(path, { projected:true }))));
  // A promotion can fall between the two collection reads.
  const byId = new Map();
  for (const job of groups.flat()) if (!byId.has(job.applicationId)) byId.set(job.applicationId, job);
  return [...byId.values()];
}

module.exports = { suiteIdentity, ownedTrackerJobs };
