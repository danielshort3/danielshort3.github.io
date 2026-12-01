'use strict';

const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const https = require('node:https');
const path = require('node:path');
const os = require('node:os');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createFixture, geoHeaders } = require('./short-link-location.test');

const root = path.resolve(__dirname, '../..');
const upload = process.env.PROFESSIONAL_UPLOAD_DIR;
const mimeTypes = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.json': 'application/json',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.woff2': 'font/woff2' };

function readFile(directory, pathname){
  const file = path.resolve(directory, '.' + pathname);
  if (!file.startsWith(directory + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) return null;
  return { body: fs.readFileSync(file), type: mimeTypes[path.extname(file)] || 'application/octet-stream' };
}

function tlsFiles(directory){
  const gitOpenSsl = path.join(process.env.ProgramFiles || 'C:/Program Files', 'Git/usr/bin/openssl.exe');
  const exe = process.env.OPENSSL_EXECUTABLE || (fs.existsSync(gitOpenSsl) ? gitOpenSsl : 'openssl');
  const key = path.join(directory, 'local.key');
  const cert = path.join(directory, 'local.crt');
  const result = spawnSync(exe, ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', key, '-out', cert,
    '-days', '1', '-subj', '/CN=local-short-link-fixture'], { stdio: 'ignore', windowsHide: true });
  assert.equal(result.status, 0, 'OpenSSL is required for the temporary local HTTPS server.');
  return { key: fs.readFileSync(key), cert: fs.readFileSync(cert) };
}

async function run(){
  const proPublic = upload ? path.resolve(upload, 'public') : null;
  const routes = upload ? JSON.parse(fs.readFileSync(path.join(upload, 'edition-routes.json'), 'utf8')) : null;
  const publicDir = path.join(root, 'public');
  const generatedPersonal = fs.existsSync(path.join(publicDir, 'index.html'));
  const { links, visits, details, ddb, redirect } = createFixture();
  ddb.now += 60000;
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'short-link-location-'));
  let browser, server;
  const requests = [];
  try {
    server = https.createServer(tlsFiles(folder), async (req, res) => {
      try {
        const host = req.headers.host;
        const pathname = new URL(req.url, 'https://' + host).pathname;
        requests.push({ host, pathname, method: req.method, origin: req.headers.origin || '', referer: req.headers.referer || '' });
        let file;
        if (host === 'dshort.me' || host === 'www.dshort.me') {
          if (pathname === '/js/privacy/short-link-location-choice.js') file = readFile(root, pathname);
          else {
            Object.assign(req.headers, geoHeaders);
            return await redirect(req, res);
          }
        } else if (host === 'www.danielshort.me') {
          let name = pathname === '/' ? '/index.html' : pathname === '/privacy' ? '/pages/privacy.html' : pathname;
          file = readFile(generatedPersonal ? publicDir : root, name);
          if (!file && !generatedPersonal && /^\/dist\/site-consent\.[a-f0-9]+\.js$/.test(name)) {
            file = { type: 'text/javascript', body: ['config.js', 'consent_manager.js'].map(filename =>
              fs.readFileSync(path.join(root, 'js/privacy', filename), 'utf8')).join('\n') };
          }
        } else if (host === 'danielshort.me') {
          if (routes) {
            const name = routes[pathname] || pathname.replace(/^\/(?:analytics|tourism|data-science)(?=\/)/, '');
            file = readFile(proPublic, name);
          } else if ([...links.values()].some(link => new URL(link.destination).pathname === pathname)) {
            // Standalone public checkout. Only the destination document comes from this fixture.
            file = { type: 'text/html', body: '<h1>Test portfolio destination</h1>' };
          }
        } else if (host === 'outside.example') {
          file = { type: 'text/html', body: '<h1>External destination</h1>' };
        }
        if (!file) { res.writeHead(404); return res.end(); }
        res.setHeader('Content-Type', file.type);
        return res.end(file.body);
      } catch (error) { res.writeHead(500); res.end(); console.error(error); }
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const port = server.address().port;
    browser = await chromium.launch({
      headless: true, executablePath: process.env.BROWSER_EXECUTABLE_PATH || chromium.executablePath(),
      args: ['--no-proxy-server', '--host-resolver-rules=MAP * 127.0.0.1:' + port]
    });
    const ctx = await browser.newContext({ ignoreHTTPSErrors: true, serviceWorkers: 'block' });
    const page = await ctx.newPage();
    const pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    async function openSettings(site){
      await page.goto(site, { waitUntil: 'domcontentloaded' });
      const banner = page.locator('#pcz-banner #pcz-manage');
      const footer = page.getByRole('link', { name: 'Cookie settings', exact: true }).or(page.getByRole('button', { name: 'Cookie settings', exact: true }));
      // First visits enter via the cookie card. Returning visitors use the persistent footer.
      try {
        await page.waitForFunction(() => Boolean(window.consentAPI), undefined, { timeout: 8000 });
      } catch (error) {
        throw new Error('Consent manager did not initialize on ' + site + '. ' + pageErrors.join(' ') +
          ' Requested scripts: ' + requests.filter(request => request.pathname.endsWith('.js')).slice(-8).map(item => item.pathname).join(', '), { cause: error });
      }
      if (await banner.isVisible()) await banner.click();
      else await footer.click();
      const choice = page.locator('#pcz-modal a[href="https://dshort.me/go/_location"]');
      const popup = ctx.waitForEvent('page');
      await choice.click();
      const settings = await popup;
      await settings.waitForLoadState('domcontentloaded');
      assert.equal(new URL(settings.url()).origin, 'https://dshort.me');
      return settings;
    }
    async function press(settings, button){
      const [result] = await Promise.all([
        settings.waitForNavigation({ waitUntil: 'domcontentloaded', timeout: 8000 }),
        settings.getByRole('button', { name: button, exact: true }).click({ timeout: 8000 })
      ]);
      const post = requests.filter(request => request.method === 'POST').at(-1);
      assert.equal(result.status(), 200, 'The saved choice must return to settings. Request origin: ' + post?.origin);
    }
    async function openPrinted(slug, suffix = '', host = 'dshort.me'){
      const url = 'https://' + host + '/' + slug + suffix;
      const result = await page.goto(url, { waitUntil: 'domcontentloaded' });
      assert.equal(result.status(), 200);
      const expected = new URL(links.get(slug).destination);
      if (suffix.includes('keep=1')) expected.searchParams.append('keep', '1');
      assert.equal(new URL(result.url()).pathname, expected.pathname);
      assert.equal(new URL(result.url()).search, expected.search);
      assert.equal(new URL(page.url()).hash, expected.hash);
      assert(!result.url().includes('__qr'));
    }
    await openPrinted('personal');
    assert.equal(details.size, 0);
    const initial = visits.length;
    const origins = ['https://www.danielshort.me/'];
    if (routes) origins.push(...['analytics', 'data-science', 'tourism'].map(s => 'https://danielshort.me/' + s));
    for (const site of origins) {
      const settings = await openSettings(site);
      assert.equal(await settings.locator('#location-status').textContent(), 'Off for this browser');
      await settings.close();
    }
    assert.equal(visits.length, initial, 'viewing settings never counts as an individual visit');
    const settings = await openSettings(origins.at(-1));
    await press(settings, 'Keep off');
    assert.equal((await ctx.cookies('https://dshort.me')).length, 0);
    await press(settings, 'Allow approximate location');
    assert.equal(await settings.locator('#location-status').textContent(), 'On for this browser');
    const consent = (await ctx.cookies('https://dshort.me')).find(c => c.name === '__Secure-dshort_location');
    assert(consent?.secure && consent.httpOnly && consent.sameSite === 'Lax');
    assert.equal((await ctx.cookies('https://danielshort.me')).some(c => c.name === consent.name), false);
    assert.equal((await ctx.cookies('https://www.danielshort.me')).some(c => c.name === consent.name), false);
    for (const slug of ['personal', 'science', 'tourism', 'analytics']) {
      await openPrinted(slug, '?__qr=1&keep=1', 'www.dshort.me');
      assert.equal(visits.at(-1).channel, 'qr');
    }
    assert.equal(details.size, 4);
    await openPrinted('external');
    assert.equal(details.size, 4);
    await press(settings, 'Turn off for this browser');
    await openPrinted('analytics');
    assert.equal(details.size, 4);
    await settings.close();
    assert(requests.filter(r => /\/go\/_location/.test(r.pathname) && r.referer).every(r => new URL(r.referer).hostname === 'dshort.me'));
    await ctx.close();
    const locked = await browser.newContext({ ignoreHTTPSErrors: true, viewport: { width: 390, height: 844 }, serviceWorkers: 'block' });
    await locked.addCookies([consent]);
    await locked.addInitScript(() => Object.defineProperty(navigator, 'globalPrivacyControl', { value: true }));
    const mobile = await locked.newPage();
    await mobile.goto('https://dshort.me/go/_location');
    await mobile.getByText('Off. Your browser is sending a privacy signal.').waitFor();
    await mobile.getByRole('button', { name: 'Keep off' }).waitFor();
    assert.equal((await locked.cookies('https://dshort.me')).length, 0);
    assert(await mobile.getByRole('button', { name: 'Allow approximate location' }).isDisabled());
    assert(await mobile.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await locked.close();
    const noScript = await browser.newContext({ ignoreHTTPSErrors: true, javaScriptEnabled: false });
    const plain = await noScript.newPage();
    await plain.goto('https://dshort.me/go/_location');
    assert(await plain.getByRole('button', { name: 'Allow approximate location' }).isDisabled());
    await press(plain, 'Keep off');
    assert.equal((await noScript.cookies()).length, 0);
    await noScript.close();
    console.log('Local HTTPS verified consent, QR/anchor/query redirects, withdrawal and browser privacy signals. Cookie settings entry points tested: ' + origins.join(', '));
  } finally {
    if (browser) await browser.close();
    if (server?.listening) await new Promise(resolve => server.close(resolve));
    for (const file of ['local.key', 'local.crt']) fs.rmSync(path.join(folder, file), { force: true });
    fs.rmdirSync(folder);
  }
}

if (require.main === module) run().catch(error => { console.error(error); process.exitCode = 1; });
