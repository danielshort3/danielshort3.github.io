#!/usr/bin/env node
'use strict';

/*
  Generates a JSON manifest of internal site destinations for the Short Links admin tool.

  Output:
  - dist/shortlinks-destinations.json
*/

const fs = require('fs');
const path = require('path');
const { normalizePathname, loadNoindexPathnamesFromVercel } = require('./lib/seo-routing');

const root = path.resolve(__dirname, '..');
const outputPath = path.join(root, 'dist', 'shortlinks-destinations.json');
const LEGACY_DESTINATION_ALIASES = new Set();
const DESTINATION_LABELS = new Map();

function readFileSafe(filePath){
  try {
    return fs.readFileSync(filePath, 'utf8');
  } catch {
    return '';
  }
}

function listHtmlFiles(dir){
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir)
    .filter(name => name.endsWith('.html'))
    .map(name => path.join(dir, name));
}

function extractTitle(html){
  const match = html.match(/<title[^>]*>([^<]*)<\/title>/i);
  return match ? String(match[1]).trim() : '';
}

function extractCanonicalHref(html){
  const direct = html.match(/<link[^>]*rel=["']canonical["'][^>]*href=["']([^"']+)["'][^>]*>/i);
  if (direct) return String(direct[1]).trim();
  const flipped = html.match(/<link[^>]*href=["']([^"']+)["'][^>]*rel=["']canonical["'][^>]*>/i);
  if (flipped) return String(flipped[1]).trim();
  return '';
}

function isNoindex(html){
  const match = String(html || '').match(/<meta\b[^>]*\bname=["']robots["'][^>]*\bcontent=["']([^"']*)["'][^>]*>/i)
    || String(html || '').match(/<meta\b[^>]*\bcontent=["']([^"']*)["'][^>]*\bname=["']robots["'][^>]*>/i);
  return Boolean(match && /(?:^|[,\s])noindex(?:$|[,\s])/i.test(String(match[1] || '')));
}

function decodeHtmlEntities(value){
  return String(value || '')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&apos;/g, "'");
}

function firstSentence(value){
  const text = decodeHtmlEntities(value).replace(/\s+/g, ' ').trim();
  // Named products such as "Quick, Draw!" may contain punctuation mid-sentence.
  return text.match(/^.*?[.!?](?=\s+[A-Z]|$)/u)?.[0] || text;
}

function pageDescription(html){
  const meta = html.match(/<meta\b(?=[^>]*\bname=["']description["'])[^>]*\bcontent=(["'])(.*?)\1[^>]*>/i);
  return firstSentence(meta?.[2]);
}

function fileDescription(file, project, resourceLabel){
  if (file.endsWith('.pdf')) return 'Read the PDF report for ' + project + '.';
  if (file.endsWith('.ipynb')) return 'Explore the Jupyter notebook for ' + project + '.';
  if (file.endsWith('.xlsx')) return 'Open the Excel workbook for ' + project + '.';
  if (file.endsWith('.zip')) {
    const contents = /pdf/i.test(resourceLabel) ? 'PDFs' : /notebook/i.test(resourceLabel) ? 'notebooks' : 'supporting files';
    return 'Download the ' + contents + ' for ' + project + ' as a ZIP archive.';
  }
  return 'Download the supporting file for ' + project + '.';
}

function normalizeLabel(title){
  let label = String(title || '').trim();
  label = decodeHtmlEntities(label);
  label = label.replace(/\s*\|\s*Daniel Short\s*$/i, '').trim();
  label = label.replace(/\s*-\s*Daniel Short\s*$/i, '').trim();
  label = label.replace(/^Daniel Short\s*-\s*/i, '').trim();
  label = label.replace(/\s*\(\s*Daniel\s*Short\s*\)\s*$/i, '').trim();
  return label || title || '';
}

function classifyGroup(pathname){
  const p = String(pathname || '');
  if (p.startsWith('/tools/')) return 'Tools';
  if (p === '/tools') return 'Tools';
  if (p.startsWith('/portfolio/')) return 'Portfolio';
  if (p === '/portfolio') return 'Portfolio';
  if (p.includes('-demo')) return 'Demos';
  return 'Pages';
}

function loadDemoRoutes(){
  const vercelPath = path.join(root, 'vercel.json');
  const raw = readFileSafe(vercelPath);
  if (!raw) return [];

  let config;
  try {
    config = JSON.parse(raw);
  } catch {
    return [];
  }

  const rewrites = Array.isArray(config.rewrites) ? config.rewrites : [];
  const demos = rewrites
    .filter(rule => rule && typeof rule.source === 'string' && typeof rule.destination === 'string')
    .filter(rule => rule.destination.startsWith('/demos/'))
    .filter(rule => !rule.source.includes(':') && !rule.source.includes('('));

  const byDestination = new Map();
  demos.forEach(rule => {
    const dest = rule.destination;
    const source = rule.source;
    if (!byDestination.has(dest)) byDestination.set(dest, []);
    byDestination.get(dest).push(source);
  });

  const routes = [];
  for (const [dest, sources] of byDestination.entries()) {
    const clean = sources.find(src => !src.endsWith('.html')) || sources[0];
    const slug = dest.replace(/^\/demos\//, '');
    const filePath = path.join(root, 'demos', `${slug}.html`);
    const html = readFileSafe(filePath);
    if (isNoindex(html)) continue;
    const title = normalizeLabel(extractTitle(html)) || slug;
    routes.push({ path: clean, label: title, group: 'Demos', description: pageDescription(html) });
  }

  return routes;
}

function buildManifest(){
  const noindexPathnames = loadNoindexPathnamesFromVercel(root);
  const files = [];
  files.push(...listHtmlFiles(root));
  files.push(...listHtmlFiles(path.join(root, 'pages')));
  files.push(...listHtmlFiles(path.join(root, 'pages', 'portfolio')));

  const seen = new Map();
  files.forEach(filePath => {
    const html = readFileSafe(filePath);
    if (!html) return;
    if (isNoindex(html)) return;
    const canonical = extractCanonicalHref(html);
    if (!canonical) return;

    let pathname = '';
    try {
      const url = new URL(canonical);
      pathname = url.pathname || '';
    } catch {
      return;
    }
    if (!pathname) return;
    if (pathname === '/404.html') return;
    if (LEGACY_DESTINATION_ALIASES.has(pathname)) return;
    if (noindexPathnames.has(normalizePathname(pathname))) return;

    const label = normalizeLabel(extractTitle(html)) || pathname;
    const group = classifyGroup(pathname);
    const finalLabel = pathname === '/'
      ? 'Home'
      : (DESTINATION_LABELS.get(pathname) || label);
    if (!seen.has(pathname)) seen.set(pathname, { path: pathname, label: finalLabel, group, description: pageDescription(html) });
  });

  loadDemoRoutes().forEach(route => {
    if (noindexPathnames.has(normalizePathname(route.path))) return;
    if (!seen.has(route.path)) {
      seen.set(route.path, route);
    }
  });

  const groupOrder = ['Pages', 'Tools', 'Portfolio', 'Demos'];
  const pages = Array.from(seen.values())
    .sort((a, b) => {
      const aGroup = groupOrder.indexOf(a.group);
      const bGroup = groupOrder.indexOf(b.group);
      if (aGroup !== bGroup) return aGroup - bGroup;
      const aLabel = String(a.label || '');
      const bLabel = String(b.label || '');
      const byLabel = aLabel.localeCompare(bLabel);
      if (byLabel !== 0) return byLabel;
      return String(a.path || '').localeCompare(String(b.path || ''));
    });

  return {
    generatedAt: new Date().toISOString(),
    origin: 'https://www.danielshort.me',
    pages
  };
}

function personalPageId(pathname){
  if (pathname === '/') return 'home';
  if (pathname === '/portfolio') return 'portfolio';
  if (pathname.startsWith('/portfolio/')) return 'project:' + pathname.slice('/portfolio/'.length);
  if (/^\/[\w-]+-demo$/.test(pathname)) return 'demo:' + pathname.slice(1);
  if (pathname === '/contact') return 'contact';
  if (pathname === '/search') return 'search';
  if (pathname === '/privacy') return 'privacy';
  return 'page:' + pathname.slice(1);
}

function managedPersonalExtras(manifest){
  const rows = new Map();
  const add = (id, label, route, group, description) => rows.set(id, { id, label, path: route, group, description });
  const audience = require('../content/audiences/personal.json');
  const home = audience.page.sections.find(section => section.enabled !== false && section.type === 'home-accordion');
  for (const category of home?.props?.categories || []) {
    add('section:' + category.id, category.label, '/#' + category.id, 'Home sections', firstSentence(category.lead));
  }
  const search = readFileSafe(path.join(root, 'pages/search.html'));
  if (search) add('search', 'Search', '/search', 'Pages', pageDescription(search));
  const { getProjectDemoId } = require('./lib/project-demo-routes');
  for (const page of manifest.pages.filter(entry => entry.path.startsWith('/portfolio/'))) {
    const html = readFileSafe(path.join(root, 'pages', page.path + '.html'));
    const projectFile = path.join(root, 'content/projects', path.basename(page.path) + '.json');
    const project = fs.existsSync(projectFile) ? JSON.parse(fs.readFileSync(projectFile, 'utf8')) : {};
    const takeaway = firstSentence(project.outcomeIntro);
    if (takeaway) add(personalPageId(page.path), page.label, page.path, page.group, takeaway);
    for (const match of html.matchAll(/<a\b[^>]*?\bhref="([^"]+)"[^>]*>/gi)) {
      let url;
      try { url = new URL(decodeHtmlEntities(match[1]), manifest.origin); } catch { continue; }
      if (url.origin !== manifest.origin) continue;
      const demoId = getProjectDemoId(url.href);
      if (demoId && fs.existsSync(path.join(root, 'pages/demos', demoId + '.html'))) {
        add('demo:' + demoId, page.label + ' demo', '/' + demoId, 'Demos', firstSentence(project.embed?.description) || page.description);
      }
      const doc = /^\/documents\/([\w.-]+)$/.exec(url.pathname);
      if (doc && fs.existsSync(path.join(root, 'documents', doc[1]))) {
        const resource = project.resources?.find(link => link.url === url.pathname);
        add('document:' + doc[1], page.label + ' · ' + doc[1], url.pathname, 'Documents', fileDescription(doc[1], page.label, resource?.label));
      }
    }
  }
  const excluded = loadNoindexPathnamesFromVercel(root);
  for (const file of listHtmlFiles(path.join(root, 'pages/games'))) {
    const html = readFileSafe(file);
    if (isNoindex(html)) continue;
    const canonical = extractCanonicalHref(html);
    if (!canonical) continue;
    const route = new URL(canonical, manifest.origin);
    if (route.origin !== manifest.origin || !route.pathname.startsWith('/games/') || excluded.has(normalizePathname(route.pathname))) continue;
    add('page:' + route.pathname.slice(1), normalizeLabel(extractTitle(html)), route.pathname, 'Games', pageDescription(html));
  }
  return [...rows.values()];
}

function writeManifest(){
  const manifest = buildManifest();
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, JSON.stringify(manifest, null, 2) + '\n');
  // Package the broader Personal list with the admin function. Public discovery keeps its original filters.
  const pages = new Map(manifest.pages.map(page => {
    const id = personalPageId(page.path);
    return [id, { id, label: page.label, path: page.path, group: page.group, description: page.description }];
  }));
  for (const extra of managedPersonalExtras(manifest)) pages.set(extra.id, extra);
  const previews = require('./resume-page-previews.json');
  for (const page of pages.values()) {
    const file = previews[page.path];
    if (file) {
      if (!/^[0-9a-f]{20}\.webp$/.test(file) || !fs.existsSync(path.join(root, 'img/resume-previews', file))) {
        throw new Error('Missing page preview for ' + page.path);
      }
      page.preview = '/img/resume-previews/' + file;
    }
  }
  const serverCatalog = path.join(root, 'api/_lib/short-links-personal-pages.json');
  fs.writeFileSync(serverCatalog, JSON.stringify([...pages.values()], null, 2) + '\n');
  process.stdout.write(`Wrote ${path.relative(root, outputPath)} (${manifest.pages.length} destinations)\n`);
}

writeManifest();
