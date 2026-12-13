'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { buildKnowledge, hasIndexableContent } = require('../../build/generate-chatbot-knowledge');
const { assertCurrentIndex } = require('./chatbot-retrieval-evaluation.test');

assert.equal(hasIndexableContent(
  'Ocean Wave Simulator',
  'Explore a free ocean wave simulator in your browser. Adjust wind, swell, daylight, and camera, or relax with ambient wave sound.',
  'Your browser does not support the HTML canvas element. Calm dawn'
), true, 'A concise canvas experience must remain discoverable from its real title and description.');
assert.equal(hasIndexableContent('Coming soon', '', 'Coming soon.'), false, 'Placeholder pages must remain excluded.');
assert.equal(hasIndexableContent('A descriptive title '.repeat(20), '', ''), false, 'A long title cannot make an empty page eligible.');
assert.equal(hasIndexableContent('', '', ''), false);

const knowledge = buildKnowledge();
const ocean = knowledge.pages.find(page => page.url === '/games/ocean-wave-simulation');
assert(ocean, 'The actual concise simulator page must survive the generator pipeline.');
assert.equal(ocean.title, 'Ocean Wave Simulator');
assert(knowledge.chunks.some(chunk => chunk.url === ocean.url && chunk.text.includes(ocean.description)),
  'The simulator must retain a citeable chunk grounded in its page description.');
assert(!knowledge.pages.some(page => ['/privacy', '/games/project-starfall', '/tools/dashboard'].includes(page.url)),
  'Metadata eligibility must not bypass excluded or noindex routes.');

assert(knowledge.chunks.some(chunk => chunk.url === '/#about' && /French horn/i.test(chunk.text)),
  'The public About tab should have a direct citation.');

const fixture = fs.mkdtempSync(path.join(os.tmpdir(), 'ask-daniel-public-content-'));
try {
  const publish = (name, markup) => {
    const target = path.join(fixture, name);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, markup);
  };
  const page = (value, extra = '') => '<title>Notebook experiments</title>' + extra + '<main><h1>Notebook experiments</h1><p>' +
    'This public project explains how a notebook records and checks observations at each stage of a small sample study. ' +
    'The example is documented so a reader can trace the results. ' + value + '</p>' +
    '<div hidden><div>Nested hidden text</div><span class="project-tag">private-filing-zircon</span></div></main>';
  publish('content/projects/experiment.json', JSON.stringify({ id: 'experiment', unpublishedNotes: 'private-filing-zircon' }));
  publish('pages/professional/example.html', page('private-filing-zircon'));
  publish('pages/analytics/hidden.html', page('private-filing-zircon'));
  publish('pages/private.html', page('private-filing-zircon', '<meta name="robots" content="noindex">'));
  publish('pages/sealed.html', page('private-filing-zircon'));
  publish('vercel.json', JSON.stringify({ headers: [{ source: '/sealed', headers: [{ key: 'X-Robots-Tag', value: 'noindex' }] }] }));
  publish('index.html', '<title>Profile</title><main><section data-home-accordion-panel="about" hidden inert><p>Public profile prose.</p>' +
    '<div hidden><p>private-filing-zircon</p></div></section><section hidden><span>private-filing-zircon</span></section></main>');
  const retrievalModule = require.resolve('../../api/_lib/chatbot-knowledge');
  const query = (term) => JSON.parse(execFileSync(process.execPath, ['-e',
    'const {retrieveKnowledge,publicSources}=require(process.argv[1]); const result=retrieveKnowledge(process.argv[2]); ' +
    'console.log(JSON.stringify({source:publicSources(result.chunks,1)[0]?.url,text:result.chunks[0]?.text}));',
    retrievalModule, term], { cwd: fixture, encoding: 'utf8' }));
  const rebuild = () => {
    const result = buildKnowledge(fixture);
    const database = JSON.stringify(result);
    assert(!database.includes('private-filing-zircon'), 'Hidden or unpublished notes entered a search field.');
    publish('dist/chatbot-knowledge.json', database);
  };
  publish('pages/portfolio/experiment.html', page('The published sample uses blue-lantern.'));
  rebuild();
  assert.equal(query('blue-lantern').source, '/portfolio/experiment');
  const assertStale = () => {
    const previous = JSON.parse(fs.readFileSync(path.join(fixture, 'dist/chatbot-knowledge.json'), 'utf8'));
    assert.throws(() => assertCurrentIndex(previous, buildKnowledge(fixture), 'fixture'), /differs from the rendered public pages/);
  };
  publish('pages/portfolio/experiment.html', page('The published sample now uses green-compass.'));
  assertStale();
  rebuild();
  const changed = query('green-compass');
  assert.equal(changed.source, '/portfolio/experiment');
  assert.match(changed.text, /green-compass/);
  assert.equal(query('blue-lantern').source, undefined, 'Superseded facts must leave retrieval on the next build.');
  fs.unlinkSync(path.join(fixture, 'pages/portfolio/experiment.html'));
  assertStale();
  rebuild();
  assert.equal(query('green-compass').source, undefined, 'Removed pages must leave retrieval.');
  assert.equal(query('private-filing-zircon').source, undefined);
} finally {
  fs.rmSync(fixture, { recursive: true, force: true });
}
console.log('Chatbot knowledge passed public-page eligibility, About citations, stale index detection, source edits, removal, and hidden-data exclusions.');
