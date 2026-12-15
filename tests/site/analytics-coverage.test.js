'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { compileRoutes, matchRule } = require('../../build/dev');
const { rewrites } = require('../../vercel.json');

const root = path.resolve(__dirname, '../..');
const published = path.join(root, 'public');
const read = file => fs.readFileSync(path.join(published, file), 'utf8');
const isolated = new Set(['pages/job-application-tracker.html', 'pages/resume-suite.html']);
const routes = compileRoutes(rewrites);
const documents = new Set();
const { consent } = JSON.parse(read('dist/scripts-manifest.json'));
assert.match(consent, /^site-consent\.[a-f0-9]{8}\.js$/);
assert(read('dist/' + consent).includes('GTM-MX6DNH8L'), 'Missing GTM configuration in the published bundle');

for (const entry of fs.readdirSync(published, { recursive: true })) {
  const file = entry.split(path.sep).join('/');
  if (!file.endsWith('.html')) continue;
  const html = read(file);
  const scripts = [...html.matchAll(/<script\b[^>]*\bsrc=["']([^"']+)["'][^>]*>/gi)].map(match => match[1]);
  const loaders = scripts.filter(src => /(?:^|\/)site-consent[.]/.test(src));
  assert(!/(?:googletagmanager|google-analytics)\.com\/|\/analytics\/ga4-events\.js|gtag\s*\(\s*['"]config/i.test(html),
    file + ' must not bypass the consent-managed loader');
  if (isolated.has(file) || file.startsWith('dist/ai-pages/')) {
    assert.equal(loaders.length, 0, file + ' must remain untracked');
    continue;
  }
  assert.deepEqual(loaders.map(src => path.posix.basename(src)), [consent], file + ' needs exactly one current consent bundle');
  documents.add(file);
}

for (const file of isolated) assert(fs.existsSync(path.join(published, file)), 'Missing isolated surface ' + file);
const locations = [...read('sitemap.xml').matchAll(/<loc>([^<]+)<\/loc>/g)];
assert(locations.length > 0);
for (const [, location] of locations) {
  const url = new URL(location);
  const match = matchRule(url.pathname, routes, { headers: { host: url.host } }, url);
  const destination = match ? match.rule.destination.replace(/:(\w+)/g, (_, name) => match.params[name]) : url.pathname;
  const file = destination === '/' ? 'index.html' : destination.slice(1).replace(/\.html$/, '') + '.html';
  assert(documents.has(file), location + ' must resolve to a tagged document, got ' + file);
}
console.log('Consent bundle verified on %d visitor documents and %d sitemap URLs.', documents.size, locations.length);
