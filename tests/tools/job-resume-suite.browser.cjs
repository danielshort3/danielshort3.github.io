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
    const record = await openHistory(page,base,path);
    await record.getByLabel('Visit type').selectOption('qr');
    await expect(record.locator('.shortlinks-history-event')).toHaveCount(1);
    await expect(record.locator('.shortlinks-history-event')).toContainText('QR scan');
    await expect(record.getByRole('button',{name:'Load older clicks'})).toBeHidden();
    if (process.env.SUITE_EVIDENCE) await page.screenshot({path:require('node:path').join(process.env.SUITE_EVIDENCE,'suite-history-'+(phone?'phone':'desktop')+'.png')});
    await record.getByRole('button',{name:'Resume & links',exact:true}).click();
    await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('issued');
    await expect(record.getByRole('button',{name:'Copy link for Analytics home'})).toBeVisible();
    await page.goBack();
    await expect(record.getByRole('button',{name:'Click history',exact:true})).toHaveAttribute('aria-pressed','true');
    await page.goForward();
    await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('issued');
    await record.getByRole('button',{name:'QR code for Analytics home'}).click();
    const customize = record.getByRole('link',{name:'Customize QR'});
    const editorUrl = await customize.getAttribute('href');
    assert.equal(new URL(new URL(editorUrl,base).searchParams.get('returnTo'),base).searchParams.get('job'),jobId);
    if (!phone) {
      await customize.click();
      const back = page.getByRole('link',{name:'Return to application'});
      await expect(back).toBeVisible();
      await back.click();
      await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('issued');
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
    await record.getByRole('button',{name:'New resume',exact:true}).click();
    await expect(record.getByRole('button',{name:'Use 0 pages'})).toBeDisabled();
    await record.getByLabel('Resume name').fill('Second submission');
    await record.getByLabel('Use pages from').selectOption('issued');
    await record.getByRole('button',{name:'Use 1 page',exact:true}).dblclick();
    await expect.poll(()=>model.calls.filter(c=>c.body.action==='create').length).toBe(1);
    await expect(record.getByRole('combobox',{name:/Resume version/})).toHaveValue('fresh');
    assert.equal(model.calls.find(c=>c.body.action==='create').body.sourceResumeId,'issued');
    assert.equal(model.jobs.get(jobId).length,2);
    await record.getByRole('button',{name:'Back to applications',exact:false}).click();
    const table = page.locator('[data-jobtrack="entry-list"]');
    await expect(table).toContainText('No opens yet');
    await expect(table).toContainText('No linked resume');
    await page.getByLabel('With link activity').check();
    await expect(table).not.toContainText('Operations Analyst');
    await expect(table).toContainText('Reporting Analyst');
    await page.getByLabel('With link activity').uncheck();
    model.denied = true;
    await page.reload();
    await expect(table).toContainText('Link access required');
    await table.getByText('Reporting Analyst',{exact:false}).first().click();
    await record.getByRole('button',{name:'Click history',exact:true}).click();
    await expect(record.getByRole('button',{name:'Connect link access'})).toBeVisible();
    await record.getByRole('button',{name:'Application details'}).click();
    await expect(record.getByRole('button',{name:'Edit entry'})).toBeVisible();
    await page.evaluate(()=>{ window.fixtureRole='guest'; document.dispatchEvent(new CustomEvent('tools:auth-changed')); });
    await expect(record).toBeHidden();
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
    console.log('Resume Suite and tracker passed application, history, resume, Word and permission flows on desktop and phone.');
  } finally { await browser.close(); await server.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
