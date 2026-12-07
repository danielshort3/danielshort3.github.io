'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { lowConfidenceAnswer, modelEvidence } = require('../../api/chatbot.js')._private;

const widget = fs.readFileSync(path.join(__dirname, '../../js/chatbot/site-chatbot.js'), 'utf8');
const start = widget.indexOf('  function normalizeLinks(');
const end = widget.indexOf('  function normalizeFollowups(', start);
assert(start >= 0 && end > start);
const context = {
  URL, window: { location: { origin: 'https://www.danielshort.me' } }, demoMount: {},
  linkAllowedForActiveAudience: () => true, document: { createElement: () => ({}) }
};
vm.runInNewContext(widget.slice(start, end), context);
const sources = context.normalizeLinks([
  { title: 'About Daniel Short', url: '/#about' }, { title: 'Duplicate', url: '/#about' },
  { title: 'Unsafe', url: 'javascript:alert(1)' }, { title: 'Data', url: 'data:text/html,demo' },
  { title: 'Delivery Tip', url: '/portfolio/deliveryTip' }
]);
assert.deepEqual(Array.from(sources, item => item.href), [
  'https://www.danielshort.me/#about', 'https://www.danielshort.me/portfolio/deliveryTip'
]);
const link = context.makeLink(sources[0]);
assert.equal(link.textContent, 'About Daniel Short');
assert.equal(link.target, '_blank');
assert.equal(link.rel, 'noopener noreferrer');
const about = { title: 'About Daniel Short', url: '/#about' };
const contact = { title: 'Contact', url: '/contact' };
const declined = modelEvidence("The published pages don't mention that, but you can [Contact Daniel](/contact).", [about, contact], [contact]);
assert.equal(declined.answer, "I couldn't find that in Daniel's published pages.");
assert.deepEqual(declined.sources, []);
assert.deepEqual(declined.suggestedLinks, []);
const unknown = lowConfidenceAnswer('Unknown fact?', { chunks: [], bestScore: 0 });
assert.equal(unknown.answer, declined.answer);
assert.deepEqual(unknown.sources, []);
assert.deepEqual(unknown.suggestedLinks, []);
const supported = modelEvidence('Daniel plays French horn. [About Daniel Short](/#about)', [about, contact], [contact]);
assert.deepEqual(supported.sources, [about]);
assert(supported.answer.includes('(/#about)') && !supported.answer.includes('/contact'));
console.log('Website assistant source links retain case and section anchors, deduplicate, and reject unsafe URLs.');
