'use strict';

// Optional authoring command. Capture local, built pages and ship the resulting
// static thumbnails; the picker never opens a visitor URL to make a preview.
// node build/capture-resume-page-previews.cjs [--professional ../professional]
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { createHash } = require('node:crypto');
const { execFileSync } = require('node:child_process');
const { chromium } = require('playwright');
const sharp = require('sharp');
const { startServer } = require('../tests/status-coverage/static-server.cjs');

const site = path.resolve(__dirname, '..');
const profIndex = process.argv.indexOf('--professional');
const professional = profIndex >= 0 ? path.resolve(process.argv[profIndex + 1]) : '';
const build = professional ? path.join(professional, 'upload') : site;
const files = process.env.PREVIEW_PUBLIC_ROOT || path.join(build, 'public');
const personalFiles = process.env.PREVIEW_PERSONAL_PUBLIC_ROOT || path.join(site, 'public');
const viewport = { width: 1080, height: 720 };
const out = professional ? path.join(professional, 'source/content/resume-previews') : path.join(site, 'img/resume-previews');
const index = professional ? path.join(out, 'catalog.json') : path.join(site, 'build/resume-page-previews.json');
const loadJson = filename => JSON.parse(fs.readFileSync(filename, 'utf8'));

async function capture() {
  if (!fs.existsSync(files)) throw new Error('Build the site before capturing page previews.');
  const catalogs = professional ? loadJson(path.join(build, 'edition-catalog.json')).editions
    : { personal: loadJson(path.join(site, 'api/_lib/short-links-personal-pages.json')) };
  const editionRoutes = professional ? loadJson(path.join(build, 'edition-routes.json')) : {};
  const remoteAssets = professional ? new Map(loadJson(path.join(build, 'public-assets-remote.json')).map(asset => [asset.path, asset.sha256])) : new Map();
  const fallbackAssets = new Map();
  function localFile(name) {
    const relative = name.replace(/^\/+/, '');
    if (relative.split('/').some(part => part === '..' || part.includes('\\'))) return '';
    const file = path.join(files, relative);
    if (fs.existsSync(file) && fs.statSync(file).isFile()) return file;
    // The private deployment hydrates large files by hash. Reuse only a local
    // copy with exactly the recorded content, without contacting its CDN.
    if (professional && remoteAssets.has(relative) && !fallbackAssets.has(relative)) {
      const personal = path.join(personalFiles, relative);
      const same = fs.existsSync(personal) && createHash('sha256').update(fs.readFileSync(personal)).digest('hex') === remoteAssets.get(relative);
      fallbackAssets.set(relative, same ? personal : '');
    }
    return fallbackAssets.get(relative) || '';
  }
  const staging = fs.mkdtempSync(path.join(os.tmpdir(), 'resume-previews-'));
  const server = !professional && await startServer(process.env.PREVIEW_PERSONAL_BUILD_ROOT || site);
  const base = server ? server.base : 'https://danielshort.me';
  const browser = await chromium.launch({ headless: true, ...(process.platform === 'win32' ? { channel: 'chrome' } : {}) });
  const result = {};
  const pages = Object.entries(catalogs).flatMap(([edition, entries]) => entries.map(entry => ({ ...entry, edition })));
  let renderReports = true;
  async function imageFile(entry) {
    const target = editionRoutes[entry.path] || entry.path;
    if (entry.id === 'document:resume' && professional) {
      const title = { analytics:'Analytics', tourism:'Tourism', 'data-science':'Data-Science' }[entry.edition];
      const dir = path.join(professional, 'source/documents');
      const image = fs.readdirSync(dir).find(name => name.startsWith('Resume-' + title + '-') && name.endsWith('.png'));
      if (image) return sharp(path.join(dir, image)).resize({ width:450, withoutEnlargement:true }).webp({ quality:78 }).toBuffer();
    }
    if (!/\.pdf$/i.test(target) || !renderReports) return null;
    const file = localFile(target);
    if (!file) return null;
    // PDF reports are reproducible with Poppler's standard first-page renderer.
    try {
      const png = execFileSync(process.env.PDFTOPPM || 'pdftoppm', ['-f', '1', '-l', '1', '-singlefile', '-scale-to', '640', '-png', file],
        { maxBuffer: 12 * 1024 * 1024, windowsHide: true });
      return sharp(png).webp({ quality: 77 }).toBuffer();
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
      renderReports = false;
      console.warn('Report thumbnails skipped. Regenerate PDFs with pdftoppm when available.');
      return null;
    }
  }
  const htmlEntries = new Set(pages.filter(p => !p.id.startsWith('document:')).map(p => p.path.split('#')[0]));
  async function serveLocal(route) {
    const url = new URL(route.request().url());
    if (!['http:', 'https:'].includes(url.protocol)) return route.continue();
    if (url.origin !== base || /(?:^|\/)(?:api|go)\//.test(url.pathname)) return route.abort();
    if (!professional) return route.continue();
    const editionPath = /^\/(analytics|data-science|tourism)(\/.*)?$/.exec(url.pathname);
    const tail = editionPath?.[2] || '/';
    if (tail === '/_access.css') return route.fulfill({ contentType:'text/css', body:'[data-private-preview-lock],.private-preview-lock{display:none!important}' });
    const file = localFile(editionRoutes[url.pathname] || (editionPath ? tail : url.pathname));
    if (file) return route.fulfill({ path:file });
    return route.fulfill({ status:404, body:'' });
  }
  async function captureHtml(context, entry) {
    // The offline capture cannot contact the assistant. Its project poster shows
    // an actual conversation with the source links expanded.
    if (!professional && entry.path === '/ask-daniel-demo') {
      return sharp(path.join(site, 'img/projects/ask-daniel.png')).resize({ width: 520 }).webp({ quality: 72 }).toBuffer();
    }
    const page = await context.newPage();
    try {
      const target = new URL(entry.path, base);
      if (!htmlEntries.has(target.pathname + target.search)) throw new Error('Unexpected route');
      const response = await page.goto(target.href, { waitUntil:'domcontentloaded', timeout:20000 });
      if (response.status() !== 200) throw new Error(entry.path + ' returned ' + response.status());
      await page.locator('main').first().waitFor({ state:'attached' });
      const reject = page.locator('#pcz-reject');
      await page.waitForFunction(() => document.readyState === 'complete', null, {timeout:10000}).catch(() => {});
      if (await reject.isVisible()) await reject.evaluate(control => control.click());
      await page.evaluate(async () => {
        await document.fonts.ready;
        const images = [...document.images].filter(i => {
          const r=i.getBoundingClientRect();
          return r.width && r.height && r.top < innerHeight && r.bottom > 0;
        });
        await Promise.race([Promise.all(images.map(i => i.decode().catch(()=>{}))), new Promise(r => setTimeout(r,1000))]);
      });
      await page.waitForTimeout(350);
      const shot = await page.screenshot({ animations:'disabled', timeout:30000 });
      return sharp(shot).resize({width:520}).webp({quality:72}).toBuffer();
    } catch (error) {
      throw new Error(entry.path + ': ' + error.message, { cause:error });
    } finally { await page.close(); }
  }
  try {
    const subset = process.env.PREVIEW_ONLY && new RegExp(process.env.PREVIEW_ONLY);
    if (subset && fs.existsSync(index)) {
      const previous = loadJson(index);
      for (const entry of pages) {
        if (previous[entry.path]) result[entry.path] = previous[entry.path];
      }
    }
    const queue = pages.filter(entry => !subset || subset.test(entry.path));
    async function worker() {
      const context = await browser.newContext({ viewport, reducedMotion:'reduce', serviceWorkers:'block', locale:'en-US', timezoneId:'UTC' });
      await context.route('**/*', serveLocal);
      try {
        while (queue.length) {
          const entry = queue.shift();
          const bytes = entry.id.startsWith('document:') ? await imageFile(entry) : await captureHtml(context, entry);
          if (!bytes) continue;
          const hash = createHash('sha256').update(bytes).digest('hex').slice(0,20);
          fs.writeFileSync(path.join(staging,hash+'.webp'),bytes);
          result[entry.path] = hash+'.webp';
        }
      } finally { await context.close(); }
    }
    const settled = await Promise.allSettled(Array.from({length:2},worker));
    for (const r of settled) if(r.status==='rejected') throw r.reason;
    fs.mkdirSync(out,{recursive:true});
    for(const file of fs.readdirSync(staging)) fs.copyFileSync(path.join(staging,file),path.join(out,file));
    const sorted = Object.fromEntries(Object.entries(result).sort(([a],[b]) => a.localeCompare(b,'en')));
    fs.writeFileSync(index,JSON.stringify(sorted,null,2)+'\n');
    console.log(Object.keys(sorted).length+' catalog destinations have static previews.');
  } finally {
    await browser.close();
    if(server) await server.close();
    for (const file of fs.readdirSync(staging)) fs.unlinkSync(path.join(staging,file));
    fs.rmdirSync(staging);
  }
}
capture().catch(error => { console.error(error.message); process.exitCode = 1; });
