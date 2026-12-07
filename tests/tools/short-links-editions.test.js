'use strict';

const assert = require('node:assert/strict');
const { randomUUID } = require('node:crypto');
const { catalogForRequest } = require('../../api/_lib/short-links-destinations');
const { generateBatch } = require('../../api/_lib/short-links-generate');
const { buildSetTemplateRecord, serializeSetTemplate } = require('../../api/_lib/short-links-sets');

async function run(){
  const page = (id, path) => ({ id, label: id, path, group: 'Portfolio' });
  let reads = 0;
  const catalog = catalogForRequest({
    personal: async () => [{ ...page('project:sharedCase', '/portfolio/sharedCase'), description: '  Compare   reports.\n' }],
    professional: async () => {
      reads++;
      return {
        analytics: [page('project:sharedCase', '/analytics/portfolio/sharedCase')],
        'data-science': [page('project:sharedCase', '/data-science/portfolio/sharedCase')],
        tourism: [page('project:tourismOnly', '/tourism/portfolio/tourismOnly'), page('section:projects', '/tourism#projects')]
      };
    }
  });
  const api = await catalog.catalog();
  assert.equal(reads, 1);
  assert.equal(api.editions.personal[0].id, 'project:sharedCase');
  assert.equal(api.editions.personal[0].description, 'Compare reports.');
  assert.equal(api.editions.analytics[0].description, '', 'an older edition still resolves without preview text');
  const personal = require('../../api/_lib/short-links-personal-pages.json');
  const current = catalogForRequest({ personal: async () => personal });
  for (const [previous, id, path] of [
    ['project:chatbotLora', 'project:ask-daniel', '/portfolio/ask-daniel'],
    ['demo:chatbot-demo', 'demo:ask-daniel-demo', '/ask-daniel-demo']
  ]) {
    const result = await current.resolve({ edition: 'personal', id: previous, search: '?utm_source=resume' });
    assert.equal(result.target.id, id);
    assert.equal(result.destination, 'https://www.danielshort.me' + path + '?utm_source=resume');
    assert(personal.find(entry => entry.id === id).preview, 'The replacement has a resume picker preview.');
    assert(!personal.some(entry => entry.id === previous), 'The retired page is hidden from the picker.');
  }
  assert(personal.every(entry => entry.description && !/[<>]|&(?:quot|amp|#39);/.test(entry.description)), 'Each personal destination supplies plain preview text.');
  assert.equal(personal.find(entry => entry.id === 'project:babynames').description, require('../../content/projects/babynames.json').outcomeIntro);
  assert.equal(personal.find(entry => entry.id === 'project:pizzaDashboard').description, require('../../content/projects/pizzaDashboard.json').outcomeIntro, 'Preserve decimal amounts in project findings.');
  assert.match(personal.find(entry => entry.id === 'demo:baby-names-demo').description, /ratings and predicted favorites/i);
  assert.match(personal.find(entry => entry.id === 'document:Project_2.ipynb').description, /Jupyter notebook for Baby Name Predictor/);
  assert(personal.some(entry => entry.id === 'project:retailStore' && entry.path === '/portfolio/retailStore'));
  assert(personal.some(entry => entry.id === 'demo:retail-loss-sales-demo'));
  assert.deepEqual(api.unavailableEditions, []);
  const unavailable = catalogForRequest({
    personal: async () => [page('home', '/')],
    professional: async () => { throw new Error('offline'); }
  });
  assert.deepEqual((await unavailable.catalog()).unavailableEditions.sort(), ['analytics', 'data-science', 'tourism']);
  assert.equal((await unavailable.resolve({ id: 'home', edition: 'personal' })).destination, 'https://www.danielshort.me/');
  await assert.rejects(unavailable.resolve({ id: 'home', edition: 'analytics' }), { statusCode: 503 });
  assert.equal((await catalog.resolve({ id: 'section:projects', edition: 'tourism' })).destination, 'https://danielshort.me/tourism#projects');
  const project = { id: 'project:sharedCase', edition: 'inherit', search: '?utm_source=resume&audience=tourism', hash: '#findings' };
  const template = buildSetTemplateRecord({
    setId: 'sample', title: 'Resume', defaultEdition: 'analytics',
    entries: [
      { rowId: 'case', label: 'Case', target: project },
      { label: 'Personal case', target: { id: 'project:sharedCase', edition: 'personal' } },
      { label: 'Practice', destination: 'https://example.org/' },
      { label: 'Disabled', enabled: false, target: { id: 'removed', edition: 'inherit' } }
    ]
  });
  assert.equal(serializeSetTemplate(template).entries[0].target.edition, 'inherit');
  const legacy = buildSetTemplateRecord({ setId: 'legacy', title: 'Legacy', entries: [{ label: 'Portfolio', destination: '/portfolio?audience=tourism' }] });
  assert.equal(serializeSetTemplate(legacy).entries[0].destination, '/portfolio?audience=tourism');
  const receipts = new Map();
  const links = new Map();
  let transactions = 0;
  const storage = {
    getSetTemplate: async id => id === 'legacy' ? legacy : template,
    getGeneratedBatch: async id => receipts.get(id),
    listLinks: async () => [...links.values()],
    commitGeneratedBatch: async (batch, records) => {
      await new Promise(resolve => setImmediate(resolve));
      if (receipts.has(batch.batchId)) throw Object.assign(new Error('Duplicate'), { code: 'SLUG_CONFLICT' });
      transactions++;
      receipts.set(batch.batchId, batch);
      for (const record of records) links.set(record.slug, record);
    }
  };
  const generate = body => generateBatch('sample', body, storage, catalog);
  await assert.rejects(generate({ edition: 'tourism' }), { statusCode: 400, rowId: 'case' });
  await assert.rejects(generate({ requestId: 'malformed' }), { statusCode: 400 });
  assert.equal(transactions, 0);
  const input = { requestId: randomUUID(), edition: 'data-science', context: { company: 'Example', title: 'Research' } };
  const [first, same] = await Promise.all([generate(input), generate(input)]);
  assert.equal(transactions, 1);
  assert.deepEqual(first, same);
  assert.equal(first.links.length, 3);
  assert.equal(first.links[0].destination, 'https://danielshort.me/data-science/portfolio/sharedCase?utm_source=resume#findings');
  assert.equal(first.links[1].destination, 'https://www.danielshort.me/portfolio/sharedCase');
  assert.equal(first.links[2].destination, 'https://example.org/');
  assert.equal(links.get(first.links[0].slug).target.edition, 'data-science');
  const second = await generate({ ...input, requestId: randomUUID() });
  assert.notEqual(first.links[0].slug, second.links[0].slug);
  assert.equal(second.links[0].destination, first.links[0].destination);
  assert.equal(transactions, 2);
  await assert.rejects(generate({ ...input, edition: 'tourism' }), { statusCode: 409 });
  assert.equal((await generateBatch('legacy', {}, storage, unavailable)).links[0].destination,
    'https://www.danielshort.me/portfolio?audience=tourism');
  assert.equal((await generateBatch('sample', input, storage, unavailable)).batchId, first.batchId);
}

module.exports = run;
if (require.main === module) run().then(() => console.log('Edition destinations and atomic resume generation passed.')).catch(err => { console.error(err); process.exitCode = 1; });
