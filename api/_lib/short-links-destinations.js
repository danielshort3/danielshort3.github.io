'use strict';

const { readFile } = require('node:fs/promises');
const { getVercelOidcToken } = require('@vercel/oidc');
const { normalizeDestination } = require('./short-links');

const PERSONAL_ORIGIN = 'https://www.danielshort.me';
const PROFESSIONAL_ORIGIN = 'https://danielshort.me';
const CATALOG_URL = 'https://professional-private.vercel.app/api/shortlink-destinations';
const PROFESSIONAL_EDITIONS = ['analytics', 'data-science', 'tourism'];
const EDITIONS = ['personal', ...PROFESSIONAL_EDITIONS];
const retiredPageIds = new Map([
  ['project:chatbotLora', 'project:ask-daniel'],
  ['demo:chatbot-demo', 'demo:ask-daniel-demo']
]);

function inputError(message, statusCode = 400){
  return Object.assign(new Error(message), { statusCode });
}

function editionName(value, allowInherit = false){
  if (EDITIONS.includes(value) || (allowInherit && value === 'inherit')) return value;
  throw inputError('Choose a valid website edition.');
}

// Fixed links predate structured targets. Only established website paths identify
// a professional edition; unrelated saved URLs keep the personal default.
function editionOfSavedUrl(value){
  if (typeof value !== 'string' || !URL.canParse(value, PERSONAL_ORIGIN)) return 'personal';
  const url = new URL(value, PERSONAL_ORIGIN);
  if (![PERSONAL_ORIGIN, PROFESSIONAL_ORIGIN].includes(url.origin)) return 'personal';
  const firstSegment = url.pathname.split('/')[1];
  return PROFESSIONAL_EDITIONS.includes(firstSegment) ? firstSegment : 'personal';
}

function normalizeTarget(target, allowInherit = false){
  if (!target || typeof target !== 'object' || Array.isArray(target) ||
      typeof target.id !== 'string' || !target.id || target.id.length > 256) {
    throw inputError('Choose a website page.');
  }
  const result = { id: target.id, edition: editionName(target.edition, allowInherit) };
  for (const [key, prefix] of [['search', '?'], ['hash', '#']]) {
    if (!target[key]) continue;
    if (typeof target[key] !== 'string' || !target[key].startsWith(prefix) ||
        target[key].length > 2048 || /[\u0000-\u001f\u007f]/.test(target[key])) {
      throw inputError('Invalid destination query or section.');
    }
    result[key] = target[key];
  }
  return result;
}

async function loadPersonalPages(){
  return require('./short-links-personal-pages.json');
}

async function loadProfessionalEditions(){
  if (!process.env.VERCEL && process.env.PROFESSIONAL_DESTINATIONS_FILE) {
    return readProfessionalCatalog(JSON.parse(await readFile(process.env.PROFESSIONAL_DESTINATIONS_FILE, 'utf8')));
  }
  if (!process.env.VERCEL && !process.env.VERCEL_OIDC_TOKEN) throw new Error('Local professional catalog not configured');
  const token = await getVercelOidcToken({ audience: CATALOG_URL });
  const response = await fetch(CATALOG_URL, {
    headers: { authorization: 'Bearer ' + token, accept: 'application/json' },
    redirect: 'error', signal: AbortSignal.timeout(5000)
  });
  if (!response.ok) {
    console.warn('Professional destination catalog request failed', { status: response.status });
    throw new Error('Professional catalog unavailable');
  }
  return readProfessionalCatalog(await response.json());
}

function readProfessionalCatalog(catalog){
  if (catalog.version !== 1) throw new Error('Unsupported destination catalog');
  for (const edition of PROFESSIONAL_EDITIONS) {
    const pages = catalog.editions?.[edition];
    const ids = new Set();
    if (!Array.isArray(pages) || !pages.length) throw new Error('Missing edition');
    for (const page of pages) {
      const url = new URL(page.path, PROFESSIONAL_ORIGIN);
      if (typeof page.id !== 'string' || !page.id || ids.has(page.id) ||
          typeof page.label !== 'string' || !page.label || typeof page.group !== 'string' ||
          !(page.path === '/' + edition || page.path.startsWith('/' + edition + '/') || page.path.startsWith('/' + edition + '#') || page.path.startsWith('/' + edition + '?')) ||
          url.origin !== PROFESSIONAL_ORIGIN || !(url.pathname === '/' + edition || url.pathname.startsWith('/' + edition + '/'))) {
        throw new Error('Invalid professional destination');
      }
      ids.add(page.id);
    }
  }
  return catalog.editions;
}

// A single generation resolves every row against the same edition list. Public redirects use only the saved URL.
function catalogForRequest({ personal = loadPersonalPages, professional = loadProfessionalEditions } = {}){
  let personalPages;
  let professionalPages;
  async function pagesFor(edition){
    try {
      if (edition === 'personal') {
        personalPages ||= personal();
        return await personalPages;
      }
      professionalPages ||= professional();
      return (await professionalPages)[edition];
    } catch {
      throw inputError('The ' + edition + ' destination list is temporarily unavailable. Try again.', 503);
    }
  }
  async function catalog(){
    const editions = {};
    const unavailableEditions = [];
    await Promise.all(EDITIONS.map(async edition => {
      try {
        const pages = await pagesFor(edition);
        // Version-one catalogs deployed before page previews can omit the description.
        editions[edition] = pages.map(page => ({
          ...page, description: typeof page.description === 'string' ? page.description.replace(/\s+/g, ' ').trim() : ''
        }));
      }
      catch { editions[edition] = []; unavailableEditions.push(edition); }
    }));
    return { ok: true, version: 1, editions, unavailableEditions };
  }
  async function resolve(target, defaultEdition, row){
    const selection = normalizeTarget(target, defaultEdition !== undefined);
    const edition = selection.edition === 'inherit' ? editionName(defaultEdition) : selection.edition;
    const pages = await pagesFor(edition);
    // Old resume sets may still refer to a retired project or demo by its stored ID.
    const page = pages.find(entry => entry.id === selection.id)
      || pages.find(entry => entry.id === retiredPageIds.get(selection.id));
    if (!page) {
      const label = row?.label || selection.id;
      throw Object.assign(inputError('“' + label + '” is unavailable on ' + edition + '. Choose another page or edition, or disable this row.'), { rowId: row?.rowId });
    }
    const url = new URL(page.path, edition === 'personal' ? PERSONAL_ORIGIN : PROFESSIONAL_ORIGIN);
    if (row?.destination && URL.canParse(row.destination, url.origin)) {
      const original = new URL(row.destination, url.origin);
      const savedPath = original.pathname
        .replace(/\/portfolio\/chatbotLora(?:\.html)?$/, '/portfolio/ask-daniel')
        .replace(/\/chatbot-demo(?:\.html)?$/, '/ask-daniel-demo');
      if ([PERSONAL_ORIGIN, PROFESSIONAL_ORIGIN].includes(original.origin) && savedPath === url.pathname) {
        if (!selection.search && original.search && original.search !== url.search) selection.search = original.search;
        if (!selection.hash && original.hash && original.hash !== url.hash) selection.hash = original.hash;
      }
    }
    if (selection.search) {
      const params = new URLSearchParams(selection.search);
      params.delete('audience');
      params.delete('mode');
      for (const key of new Set(params.keys())) {
        url.searchParams.delete(key);
        for (const value of params.getAll(key)) url.searchParams.append(key, value);
      }
    }
    if (selection.hash) url.hash = selection.hash;
    const destination = normalizeDestination(url.href, { absolutizeInternalPath: true });
    if (!destination) throw inputError('The selected destination is too long.');
    return { destination, target: { ...selection, id: page.id, edition } };
  }
  return { catalog, pagesFor, resolve };
}

module.exports = { catalogForRequest, editionName, editionOfSavedUrl, inputError, normalizeTarget };
