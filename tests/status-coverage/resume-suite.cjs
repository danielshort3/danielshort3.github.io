'use strict';

const assert = require('node:assert/strict');
const { expect } = require('@playwright/test');

const jobId = 'APP#1763227200000#43d55bdc-1709-4577-90a0-1bb5ccbb0df8';
const rootPath = '/api/short-links';
const applicationPath = rootPath + '/_applications';
const resumePath = rootPath + '/_resumes';
const target = { id: 'home', edition: 'analytics' };
const destination = 'https://danielshort.me/analytics';
const timestamp = '2026-11-29T14:00:00Z';
const blank = { totalOpens: 0, linkOpens: 0, qrOpens: 0, unclassifiedOpens: 0, sharedOpens: 0, unavailableOpens: 0, beforeAttachmentOpens: 0 };

function setupSuite(context, base) {
  const app = { applicationId: jobId, company: 'Mesa Research', title: 'Reporting Analyst', appliedDate: '2026-11-12',
    recordType: 'application', status: 'Applied', createdAt: timestamp, updatedAt: timestamp, attachments: [] };
  const second = { ...app, applicationId: 'empty', title: 'Operations Analyst' };
  const third = { ...app, applicationId: 'unopened', company:'Valley Research', title:'Data Analyst' };
  const entries = new Map([app, second, third].map(entry => [entry.applicationId, entry]));
  const sums = { ...blank, totalOpens: 2, linkOpens: 1, qrOpens: 1, lastOpenedAt: timestamp };
  const page = { label: 'Analytics home', target, slug: 'aC971r', destination, selected: true, status: 'active', opens: 2 };
  const issued = { id: 'issued', title: 'Submitted resume', defaultEdition: 'analytics', revision: 1, updatedAt: timestamp,
    active: true, pages: [page], createdAt: timestamp, summary: { ...sums, linkCount:1 } };
  const draft = { ...issued, id: 'draft', title: 'November revision', pages: [{...page, slug: 'other'}], summary: blank };
  const rows = new Map([['issued',issued], ['draft',draft]]);
  const jobs = new Map([[jobId,[issued]], ['unopened',[draft]], ['empty',[]]]);
  const events = ['qr','link'].map((channel, i) => ({ slug:page.slug, channel, resumeId:issued.id, resumeTitle:issued.title,
    attribution:'application', clickId:'fixture-' + i, label:page.label, clickedAt:i ? '2026-11-17T09:37:00Z' : timestamp,
    city:i ? 'Grand Junction' : '', region:i ? 'CO' : '', country:'US', refererHost:'example.test', destination }));
  const calls = [];
  const model = { app, jobs, rows, calls, denied:false, deletes:[] };
  const detail = id => {
    const resumes = jobs.get(id) || [];
    return { applicationId:id, revision:'rev-' + calls.filter(c => c.method === 'POST').length, resumes,
      summary: { ...(id === jobId ? sums : blank), resumeCount:resumes.length } };
  };
  model.ready = Promise.all([
    context.route('**/api/job-tracker/**', async route => {
      const url = new URL(route.request().url());
      if (route.request().method() === 'DELETE') {
        const id = decodeURIComponent(url.pathname.split('/').pop());
        model.deletes.push(id);
        if (model.deleteDelay) await model.deleteDelay;
        if (model.failDeletion) return route.fulfill({status:409,json:{error:'Entry changed. Try again.'}});
        if (!entries.delete(id)) return route.fulfill({status:404,json:{error:'Entry missing'}});
        return route.fulfill({json:{ok:true}});
      }
      const items = url.pathname.endsWith('/api/applications') ? [...entries.values()] : [];
      return route.fulfill({ json:{ items, applications:items, series:[], statusBreakdown:{} } });
    }),
    context.route(base + rootPath + '**', async route => {
      const req = route.request(), url = new URL(req.url()), method = req.method();
      const path = decodeURIComponent(url.pathname);
      const body = method === 'POST' || method === 'PATCH' ? req.postDataJSON() : {};
      calls.push({path, method, body, query:Object.fromEntries(url.searchParams)});
      const ok = data => route.fulfill({ json:{ ok:true, ...data } });
      if (path.startsWith(applicationPath)) {
        if (model.denied) return route.fulfill({status:403,json:{ok:false,error:'Connect Short Links to see resume activity.'}});
        if (path === applicationPath) return ok({ applications:[...jobs.keys()].map(id => ({ ...app,...detail(id) })) });
        const [,id,channel] = path.slice(applicationPath.length).split('/');
        if (channel === 'clicks') {
          const filtered = events.filter(e => (!url.searchParams.get('channel') || url.searchParams.get('channel') === e.channel) &&
            (!url.searchParams.get('resumeId') || e.resumeId === url.searchParams.get('resumeId')) &&
            (!url.searchParams.get('slug') || e.slug === url.searchParams.get('slug')));
          const skip = url.searchParams.has('cursor') ? 1 : 0;
          return ok({clicks:filtered.slice(skip,skip+1),nextCursor:!skip && filtered.length>1 ? 'older' : null,
            summary:{aggregateClicks:filtered.length,recordedEventCount:filtered.length,historicalClicks:0} });
        }
        if (method === 'POST') {
          assert(body.requestId && body.revision);
          if (body.action === 'create') {
            const resume = { ...issued, id:'fresh', title:body.title, summary:blank, pages:[{...page,slug:'Z2fxyz',opens:0}] };
            rows.set(resume.id,resume); jobs.get(id).push(resume);
            return ok({resume,application:detail(id)});
          }
          if (body.action === 'attach') jobs.get(id).push({...rows.get(body.resumeId),active:true,shared:true});
          if (body.action === 'detach') jobs.get(id).find(r=>r.id===body.resumeId).active=false;
        }
        return ok({application:detail(id)});
      }
      if (path === resumePath) return ok({resumes:[...rows.values()]});
      if (path.startsWith(resumePath+'/')) {
        if (model.resumeDelay) await model.resumeDelay;
        return ok({resume:rows.get(path.slice(resumePath.length+1))});
      }
      if (path === rootPath+'/sets/_destinations') return ok({version:1,editions:{
        personal:[], tourism:[], analytics:[{...target,label:page.label,group:'Pages',path:'/analytics'}], 'data-science':[]
      }});
      if (path === rootPath+'/health') return ok({status:'ok',configured:true});
      return ok({link:page,links:[page]});
    })
  ]);
  return model;
}

async function openHistory(page, base, route) {
  const response = await page.goto(base + route);
  assert.equal(response.status(),200);
  const row = page.locator('[data-jobtrack-row]').filter({hasText:'Reporting Analyst'}).first();
  await expect(row).toContainText('2 opens');
  await row.click();
  const record = page.locator('.suite-record');
  await record.getByRole('button',{name:'Click history',exact:true}).click();
  const list = record.locator('.shortlinks-history-event');
  await expect(list).toHaveCount(1);
  await record.getByRole('button',{name:'Load older clicks'}).click();
  await expect(list).toHaveCount(2);
  await list.last().locator('summary').click();
  await expect(list.last()).toContainText('Grand Junction');
  await expect(list.last()).toContainText('Submitted resume');
  return record;
}

module.exports = { setupSuite, openHistory, jobId };
