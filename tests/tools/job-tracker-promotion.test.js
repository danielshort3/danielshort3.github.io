'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname,'../../js/tools/job-application-tracker.js'),'utf8');
const start = source.indexOf('  const prospectCopyId = ');
const end = source.indexOf('  const convertProspectToApplication = ',start);
assert(start > 0 && end > start);
const prospect = { applicationId:'PROSPECT#1720000000000#test',updatedAt:'initial' };
const payload = {company:'Mesa',title:'Analyst',appliedDate:'2026-12-01',notes:'Retain these notes'};
function harness(upgraded, confirmed = true) {
  const calls = [], state = {entries:[prospect]};
  let copy, loseFirstResponse = false;
  const run = vm.runInNewContext(source.slice(start,end)+'\nsavePromotedApplication;',{
    URLSearchParams,state,confirmAction:()=>confirmed,
    requestJson:async (url, options={}) => {
      calls.push({url,...options});
      if (!options.method) return upgraded ? {resumeSuiteVersion:1,items:[prospect]} : {items:[]};
      if (url === '/api/applications/capture') {
        copy ||= { applicationId:'APP#CAPTURE#fixture',captureId:options.body.captureId,createdAt:'t1',updatedAt:'t1' };
        if (loseFirstResponse) { loseFirstResponse = false; throw Error('Network interrupted'); }
        return {item:copy};
      }
      if (url === '/api/applications') return {applicationId:options.body.promoteProspectId};
      assert.equal(options.method,'PATCH');
      assert.equal(options.body.expectedUpdatedAt,'t1');
      copy = {...copy,...options.body,updatedAt:'t2'};
      return copy;
    }
  });
  return {run:()=>run(payload,prospect),calls,state,interrupt:()=>{loseFirstResponse=true;}};
}
test('a capable tracker moves the original ID with an optimistic version check', async () => {
  const h=harness(true), result=await h.run();
  assert.equal(result.item.applicationId,prospect.applicationId);
  assert.equal(result.copied,false);
  assert.equal(h.calls[1].body.expectedProspectUpdatedAt,prospect.updatedAt);
});
test('an older tracker retries one application copy and preserves the prospect and its links', async () => {
  const h=harness(false);
  h.interrupt();
  await assert.rejects(h.run,/interrupted/);
  const result=await h.run();
  assert.equal(result.copied,true);
  assert.equal(result.item.notes,payload.notes);
  const captures=h.calls.filter(c=>c.url==='/api/applications/capture');
  assert.equal(captures[0].body.captureId,captures[1].body.captureId);
  h.state.entries.push(result.item);
  const writes=h.calls.length;
  assert.equal((await h.run()).item.applicationId,result.item.applicationId);
  assert.equal(h.calls.length,writes);
  assert(!h.calls.some(c=>c.method==='DELETE'));
});
test('declining a copy on the old tracker writes nothing',async()=>{
  const h=harness(false,false);
  assert.equal(await h.run(),null);
  assert(h.calls.every(c=>!c.method));
});
