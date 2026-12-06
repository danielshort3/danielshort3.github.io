'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { expect } = require('@playwright/test');
const zip = require('../../js/vendor/fflate/fflate.min.js');
const { startServer } = require('../status-coverage/static-server.cjs');
const { fixtureAuth } = require('../status-coverage/tools.cjs');
const { setupSuite, openHistory, jobId } = require('../status-coverage/resume-suite.cjs');
const { checkFirstApplication } = require('./first-application-flow.cjs');
const root = path.resolve(__dirname, '../..');
const wordRel = 'word/_rels/document.xml.rels';

function wordSource() {
  const relation = (id,target) => '<Relationship Id="'+id+'" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="'+target+'" TargetMode="External"/>';
  const xml = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+
    relation('rId1','https://danielshort.me/analytics') + relation('rId2','https://example.test/work')+'</Relationships>';
  return zip.zipSync(Object.fromEntries(Object.entries({
    '[Content_Types].xml':'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
    'word/document.xml':'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p/></w:body></w:document>',
    'word/styles.xml':'<styles/>', [wordRel]:xml
  }).map(([k,v])=>[k,Buffer.from(v)])));
}

async function verifyHistoryRefresh(page, base, path, phone) {
  const events = [];
  const summaries = [
    ['application','link','other'], ['application','qr','other'], ['shared','qr','other'], ['application','link','second-page']
  ];
  const add = ([attribution,channel,slug]) => {
    const n = events.length + 1;
    events.unshift({ clickId:'visit-' + n, clickedAt:new Date(Date.UTC(2026,10,30,12,n)).toISOString(),
      resumeId:'draft', resumeTitle:'November revision', attribution, channel, slug, label:'Activity fixture' });
  };
  let responseMode = 'complete';
  await page.route(base + '/api/short-links/_applications/unopened/clicks*', async route => {
    const params = new URL(route.request().url()).searchParams;
    const filtered = events.filter(row => ['resumeId','channel','slug'].every(key => !params.get(key) || params.get(key) === row[key]) &&
      (!params.get('page') || params.get('page') === row.slug));
    const owned = filtered.filter(row => row.attribution === 'application');
    const cursor = params.get('cursor');
    const index = cursor ? filtered.findIndex(row => row.clickId === cursor) + 1 : 0;
    const summary = { totalOpens:owned.length, linkOpens:owned.filter(row => row.channel === 'link').length,
      qrOpens:owned.filter(row => row.channel === 'qr').length, sharedOpens:filtered.filter(row => row.attribution === 'shared').length,
      beforeAttachmentOpens:0, unclassifiedOpens:0, unavailableOpens:0, lastOpenedAt:owned[0]?.clickedAt || '',
      aggregateClicks:filtered.length, recordedEventCount:filtered.length, historicalClicks:0 };
    if (responseMode === 'older totals') return route.fulfill({json:{ok:true,clicks:[],nextCursor:null,
      summary:{aggregateClicks:8,historicalClicks:8,recordedEventCount:0}}});
    if (responseMode === 'unavailable') Object.assign(summary,{ activityAvailable:false,linkOpens:null,qrOpens:null });
    const pages = [...new Set(filtered.map(row=>row.slug))].map(slug => ({
      slug, label:slug === 'other' ? 'Analytics home' : 'Filing Review', edition:slug === 'other' ? 'analytics' : 'tourism',
      totalOpens:owned.filter(row=>row.slug===slug).length, sharedOpens:filtered.filter(row=>row.slug===slug && row.attribution==='shared').length
    }));
    return route.fulfill({json:{ok:true,pages,clicks:filtered.slice(index,index+1),
      nextCursor:index+1 < filtered.length ? filtered[index].clickId : null,summary}});
  });
  await page.goto(base + path + '?job=unopened&panel=resumes&resume=draft');
  const record = page.locator('.suite-record');
  await expect(record.getByRole('button',{name:'Copy URL for Analytics home'})).toBeVisible();
  add(summaries[0]); add(summaries[1]); // The open job still has its previously loaded zero summary.
  await record.getByRole('button',{name:'Click history',exact:true}).click();
  const stats = record.locator('.suite-metrics');
  const values = stats.locator('strong');
  async function counts(links, qr){
    await expect(values.nth(0)).toHaveText(String(links));
    await expect(values.nth(1)).toHaveText(String(qr));
  }
  const rows = record.locator('.shortlinks-history-event');
  await expect(rows).toHaveCount(1);
  await counts(1,1);
  add(summaries[2]); add(summaries[3]);
  await record.getByRole('button',{name:'Refresh',exact:true}).click();
  await counts(2,1);
  await expect(record).toContainText('1 shared visit');
  add(summaries[0]); // A newer visit must not change the current paged snapshot.
  await record.getByRole('button',{name:'Load older visits'}).click();
  await expect(rows).toHaveCount(2);
  await counts(2,1);
  await record.getByRole('button',{name:'Refresh',exact:true}).click();
  await counts(3,1);
  await expect(record.getByRole('heading',{name:'4 visits on this application’s links'})).toBeVisible();
  await expect(record).toContainText('1 shared visit across applications');
  await expect(record).toContainText('1 of 5 recorded visits shown');
  const filters = record.getByRole('button', { name: 'Filters', exact: true });
  await expect(filters).toHaveAttribute('aria-expanded', 'false');
  await filters.click();
  await record.getByRole('button',{name:'View visits for Filing Review · Tourism'}).click();
  await counts(1,0);
  await expect(record.getByLabel('Page',{exact:true})).toBeFocused();
  await expect(record.getByLabel('Page',{exact:true})).toHaveValue('second-page');
  await record.getByLabel('Page',{exact:true}).selectOption('');
  await counts(3,1);
  if (process.env.SUITE_EVIDENCE) await page.screenshot({path:require('node:path').join(process.env.SUITE_EVIDENCE,'current-history-'+(phone?'phone':'desktop')+'.png')});
  await record.getByLabel('Resume version').selectOption('draft');
  await record.getByLabel('Page',{exact:true}).selectOption('other');
  await counts(2,1);
  await record.getByLabel('Visit type').selectOption('qr');
  await counts(0,1);
  await expect(record).toContainText('1 shared visit');
  await record.getByLabel('Visit type').selectOption('link');
  await counts(2,0);
  await expect(record).not.toContainText('1 shared visit');
  responseMode = 'unavailable';
  await record.getByRole('button',{name:'Refresh',exact:true}).click();
  await counts('Unavailable','Unavailable');
  responseMode = 'older totals';
  await record.getByRole('button',{name:'Refresh',exact:true}).click();
  await expect(record).toContainText('8 earlier visits');
  await counts('Unavailable','Unavailable');
  await record.getByRole('button',{name:'Back to applications',exact:false}).click();
  await expect(page.locator('[data-jobtrack-row]').filter({hasText:'Data Analyst'}).first()).toContainText('4 visits');
}

async function verifyResumeControls(page, base, path, model) {
  let allowLoad;
  model.resumeDelay = new Promise(resolve => { allowLoad = resolve; });
  await page.goto(base + path + '?job=' + encodeURIComponent(jobId) + '&panel=resumes&resume=issued');
  const panel = page.getByRole('region', {name:'Resume and links'});
  await expect(panel).toContainText('Loading resumes');
  const remove = panel.getByRole('button', {name:'Remove Submitted resume',exact:true});
  await expect(remove).toHaveCount(0);
  allowLoad();
  model.resumeDelay = null;
  await expect(panel.getByRole('button', {name:'Copy URL for Analytics home'})).toBeVisible();
  await expect(remove).toBeHidden();
  await panel.locator('summary').filter({hasText:'Manage resume'}).click();
  const editPages = panel.getByRole('button', {name:'Edit pages', exact:true});
  await editPages.click();
  const analytics = panel.getByRole('checkbox', {name:/Analytics home/});
  await expect(analytics).toBeChecked();
  await analytics.uncheck();
  await panel.getByRole('button', {name:'Cancel', exact:true}).click();
  await expect(editPages).toBeFocused();
  await expect(panel.getByRole('button', {name:'Copy URL for Analytics home'})).toBeVisible();
  await panel.getByRole('button', {name:'Edit resume details'}).click();
  await expect(panel.getByLabel('Resume name')).toHaveValue('Submitted resume');
  await panel.getByRole('button', {name:'Cancel',exact:true}).click();
  await remove.click();
  await expect(panel).toContainText('3 issued links belong to this resume');
  await panel.getByRole('radio', {name:'Delete all issued links'}).check();
  await expect(panel.getByRole('button', {name:'Remove resume and delete links'})).toBeEnabled();
  await panel.getByRole('button', {name:'Cancel',exact:true}).click();
  await expect(remove).toBeFocused();
}

async function openRowDetails(page, target) {
  await target.click();
  if (page.viewportSize().width >= 1024 && new URL(page.url()).pathname.endsWith('/resume-suite')) {
    await page.getByRole('complementary', { name: 'Selected application' }).getByRole('button', { name: 'Application details' }).click();
  }
}

async function verifyEntryDeletion(page, model) {
  const list = page.locator('[data-jobtrack="entry-list"]');
  const row = list.getByRole('row',{name:/View Operations Analyst/});
  await openRowDetails(page, row.getByText('Pinyon Research',{exact:true}));
  const record = page.locator('.suite-record');
  const remove = record.getByRole('button', {name:'Delete entry'});
  await remove.click();
  await expect(record).toContainText('Delete Operations Analyst · Pinyon Research from your tracker?');
  const cancel = record.getByRole('button', {name:'Cancel',exact:true});
  await expect(cancel).toBeFocused();
  await cancel.click();
  await expect(remove).toBeFocused();
  model.failDeletion = true;
  await remove.click();
  const confirm = record.getByRole('button', {name:'Delete application',exact:true});
  await confirm.click();
  await expect(confirm).toBeEnabled();
  await expect(record.locator('[role="status"]').filter({hasText:/Entry changed|409/}).first()).toBeVisible();
  model.failDeletion = false;
  await confirm.dblclick();
  await expect(record).toBeHidden();
  await expect(row).toHaveCount(0);
  await expect(page.getByRole('searchbox',{name:'Search applications',exact:true})).toBeFocused();
  await expect(list.getByRole('row',{name:/View Reporting Analyst/})).toBeVisible();
  assert.deepEqual(model.deletes, ['empty','empty']);
  const undo = page.locator('[data-jobtrack="entry-undo-message"]');
  await expect(undo).toContainText('Operations Analyst');
  await page.evaluate(() => { window.fixtureRole = 'guest'; document.dispatchEvent(new CustomEvent('tools:auth-changed')); });
  await expect(undo).toBeEmpty();
  await page.evaluate(() => { window.fixtureRole = 'admin'; document.dispatchEvent(new CustomEvent('tools:auth-changed')); });
  await expect(list.getByRole('row',{name:/View Reporting Analyst/})).toBeVisible();
}

async function exercise(browser, base, phone) {
  const context = await browser.newContext({viewport:phone?{width:390,height:844}:{width:1370,height:880}, hasTouch:phone,serviceWorkers:'block'});
  await fixtureAuth(context);
  const model = setupSuite(context,base);
  await model.ready;
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror',error=>errors.push(error.message));
  const path = phone?'/tools/job-application-tracker':'/tools/resume-suite';
  try {
    await page.goto(base + path);
    if (path.endsWith('/resume-suite')) {
      const account = page.locator('.suite-account-trigger');
      await account.click();
      await expect(page.locator('.suite-account-options').getByRole('button', { name: 'Sign out' })).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(account).toBeFocused();
    }
    await page.getByRole('link', { name: 'All links & QR codes' }).click();
    await expect(page.getByRole('tab', { name: 'All links & QR codes' })).toHaveAttribute('aria-selected','true');
    await verifyResumeControls(page,base,path,model);
    await verifyHistoryRefresh(page,base,path,phone);
    const record = await openHistory(page,base,path);
    await record.getByRole('button', { name: 'Filters', exact: true }).click();
    await record.getByLabel('Visit type').selectOption('qr');
    await expect(record.locator('.shortlinks-history-event')).toHaveCount(1);
    await expect(record.locator('.shortlinks-history-event')).toContainText('QR scan');
    await expect(record.getByRole('button',{name:'Load older visits'})).toBeHidden();
    if (process.env.SUITE_EVIDENCE) await page.screenshot({path:require('node:path').join(process.env.SUITE_EVIDENCE,'suite-history-'+(phone?'phone':'desktop')+'.png')});
    await record.getByRole('button',{name:'Resume & links',exact:true}).click();
    await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('issued');
    await expect(record.getByRole('button',{name:'Copy URL for Analytics home'})).toBeVisible();
    await page.goBack();
    await expect(record.getByRole('button',{name:'Click history',exact:true})).toHaveAttribute('aria-pressed','true');
    await page.goForward();
    await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('issued');
    await record.getByRole('button',{name:'QR code for Analytics home'}).click();
    const customize = record.getByRole('link',{name:'Customize QR'});
    const editorUrl = await customize.getAttribute('href');
    assert.equal(new URL(new URL(editorUrl,base).searchParams.get('returnTo'),base).searchParams.get('job'),jobId);
    if (!phone) {
      // The QR editor flushes its tool draft before returning to the application.
      // The static fixture server otherwise returns 404 for the real state API.
      const stateRoute = base + '/api/tools/state**';
      let qrDraft;
      await page.route(stateRoute, async route => {
        const request = route.request();
        if (request.method() === 'GET') {
          const single = new URL(request.url()).searchParams.has('sessionId');
          return route.fulfill({ json: single ? { session: qrDraft } : { sessions: qrDraft ? [qrDraft] : [] } });
        }
        assert.equal(request.method(), 'POST');
        const { toolId, snapshot } = request.postDataJSON();
        assert.equal(toolId, 'qr-code-generator');
        qrDraft = { toolId, snapshot, sessionId: 'fixture-qr', version: (qrDraft?.version || 0) + 1 };
        return route.fulfill({ json: { ok: true, session: qrDraft } });
      });
      await customize.click();
      const back = page.getByRole('link',{name:'Return to application'});
      await expect(back).toBeVisible();
      await back.click();
      await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('issued');
      await page.unroute(stateRoute);
      const source = wordSource();
      await record.locator('summary').filter({hasText:'Download a linked Word copy'}).click();
      await record.getByLabel('Source document').selectOption('file');
      await record.getByLabel('Word document').setInputFiles({name:'original.docx',mimeType:'application/octet-stream',buffer:Buffer.from(source)});
      await record.getByRole('button',{name:'Review hyperlinks'}).click();
      await expect(record).toContainText('1 of 2 hyperlink destinations selected');
      const download = page.waitForEvent('download');
      await record.getByRole('button',{name:'Download linked DOCX'}).click();
      const result = zip.unzipSync(fs.readFileSync(await (await download).path()));
      const original = zip.unzipSync(source);
      for (const k of Object.keys(original).filter(k=>k!==wordRel)) assert.deepEqual(result[k],original[k]);
      assert.match(Buffer.from(result[wordRel]).toString(),/https:\/\/dshort\.me\/aC971r/);
      assert.match(Buffer.from(result[wordRel]).toString(),/https:\/\/example\.test\/work/);
      assert.match(Buffer.from(original[wordRel]).toString(),/https:\/\/danielshort\.me\/analytics/);
    }
    await page.reload();
    await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('issued');
    await record.getByRole('button',{name:'Back to applications',exact:false}).click();
    const otherJob = page.locator('[data-jobtrack-row]').filter({hasText:'Pinyon Research'}).first();
    await openRowDetails(page, otherJob.getByText('Pinyon Research',{exact:true}));
    await record.getByRole('button',{name:'Click history',exact:true}).click();
    await record.getByRole('button',{name:'Prepare resume links',exact:true}).click();
    await expect(record.getByRole('button',{name:'Prepare 0 links'})).toBeDisabled();
    await expect(record.getByLabel('Resume name')).toHaveValue('Pinyon Research — Operations Analyst');
    await expect(record.getByLabel('Copy pages from')).toBeFocused();
    await record.getByLabel('Copy pages from').selectOption('issued');
    const website = record.getByRole('combobox', { name: 'Website', exact: true });
    await website.selectOption('personal');
    const contact = record.getByRole('checkbox', { name: /Contact/ });
    await expect(contact).toBeChecked();
    const preview = record.getByRole('button', { name: 'Preview Contact', exact: true });
    await preview.click();
    await expect(record.locator('.resume-preview-pane[data-explicit]')).toContainText('Contact');
    await record.getByRole('button', { name: 'Close page preview' }).click();
    await expect(preview).toBeFocused();
    await expect(contact).toBeChecked();
    await contact.uncheck();
    await expect(record.getByRole('button', { name: 'Prepare 2 links' })).toBeEnabled();
    await contact.check();
    await record.getByRole('button',{name:'Prepare 3 links',exact:true}).dblclick();
    await expect.poll(()=>model.calls.filter(c=>c.body.action==='create').length).toBe(1);
    await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('fresh');
    assert.equal(model.calls.find(c=>c.body.action==='create').body.sourceResumeId,'issued');
    const first = model.jobs.get(jobId)[0], copied = model.jobs.get('empty')[0];
    assert.equal(model.jobs.get(jobId).length,1);
    assert.deepEqual(copied.pages.map(p=>p.destination),first.pages.map(p=>p.destination));
    assert.equal(new Set([...first.pages,...copied.pages].map(p=>p.slug)).size,6);
    await record.locator('summary').filter({hasText:'Manage resume'}).click();
    await record.getByRole('button',{name:'Attach links already sent'}).click();
    await record.getByLabel('Existing resume').selectOption('issued');
    await expect(record).toContainText('These printed links keep their codes.');
    await record.getByRole('button',{name:'Attach these links',exact:true}).click();
    await expect(record.getByRole('combobox',{name:'Resume version'})).toHaveValue('issued');
    const shared = model.jobs.get('empty').find(resume=>resume.id==='issued');
    assert.equal(shared.shared,true);
    assert.deepEqual(shared.pages.map(p=>p.slug),first.pages.map(p=>p.slug));
    assert.equal(model.calls.filter(c=>c.body.action==='create').length,1);
    await record.getByRole('button',{name:'Back to applications',exact:false}).click();
    const table = page.locator('[data-jobtrack="entry-list"]');
    await expect(table).toContainText('0 visits');
    await verifyEntryDeletion(page,model);
    await page.locator('[data-jobtrack="list-filter-toggle"]').click();
    await page.getByLabel('With link activity').check();
    await expect(table).not.toContainText('Operations Analyst');
    await expect(table).toContainText('Reporting Analyst');
    await page.getByLabel('With link activity').uncheck();
    model.denied = true;
    await page.reload();
    await expect(table).toContainText('Link access required');
    await openRowDetails(page, table.getByText('Reporting Analyst',{exact:false}).first());
    await record.getByRole('button',{name:'Click history',exact:true}).click();
    await expect(record.getByRole('button',{name:'Connect link access'})).toBeVisible();
    await record.getByRole('button',{name:'Application details'}).click();
    await expect(record.getByRole('button',{name:'Edit entry'})).toBeVisible();
    let finishDelete;
    model.deleteDelay = new Promise(resolve => { finishDelete = resolve; });
    await record.getByRole('button',{name:'Delete entry'}).click();
    await record.getByRole('button',{name:'Delete application',exact:true}).click();
    await expect.poll(() => model.deletes.at(-1)).toBe(jobId);
    await record.getByRole('button',{name:'Back to applications',exact:false}).click();
    await openRowDetails(page, table.getByRole('row',{name:/View Reporting Analyst/}));
    await expect(record.getByRole('button',{name:'Delete entry'})).toBeDisabled();
    await page.evaluate(()=>{ window.fixtureRole='guest'; document.dispatchEvent(new CustomEvent('tools:auth-changed')); });
    await expect(record).toBeHidden();
    const deleted = page.waitForResponse(response => response.request().method() === 'DELETE');
    finishDelete();
    await deleted;
    await expect(page.locator('[data-jobtrack="entry-undo-message"]')).toBeEmpty();
    await expect(table).not.toContainText('Mesa Research');
    assert.deepEqual(errors,[]);
  } finally {
    await context.close();
  }
}

(async () => {
  const server = await startServer(root);
  const browser = await chromium.launch({ headless:true, ...(process.env.BROWSER_EXECUTABLE_PATH ? {executablePath:process.env.BROWSER_EXECUTABLE_PATH} : {}) });
  try {
    await exercise(browser,server.base,false);
    await exercise(browser,server.base,true);
    await checkFirstApplication(browser, server.base, 1370);
    await checkFirstApplication(browser, server.base, 390);
    console.log('Resume Suite and tracker passed application, history, resume, Word and permission flows on desktop and phone.');
  } finally { await browser.close(); await server.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
