'use strict';

// Score the same public retrieval, context budget and abstention functions used by the API.
// No request handler, embedding service, generated answers or visitor logs are involved.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { buildKnowledge } = require('../../build/generate-chatbot-knowledge');
const { retrieveKnowledge, publicSources } = require('../../api/_lib/chatbot-knowledge');
const { buildContext, lowConfidenceAnswer, navigationAnswer } = require('../../api/chatbot')._private;

const root = path.resolve(__dirname, '../..');
// Each answer needs the expected URL and all listed fact fragments in a single passage.
const answerable = [
  ['What instrument does Daniel play?', '/#about', 'French horn'],
  ['What service powers the website assistant?', '/portfolio/ask-daniel', 'Amazon Bedrock'],
  ['How much did Daniel earn in pizza tips on Fridays?', '/portfolio/deliveryTip', '$51.72', '53 Fridays'],
  ['What was the median tip on a pizza delivery?', '/portfolio/pizzaDashboard', '$6.00', 'median'],
  ['How many handwritten nines did the classifier miss?', '/portfolio/handwritingRating', 'all 11', 'nines'],
  ['How did the share of prompts about tourism change?', '/portfolio/prompt-themes', '27 of 7,883', '1,297 of 5,680'],
  ['Which store had the most incidents?', '/portfolio/retailStore', 'Store_1869', '5,233'],
  ['What share of empty package value came from Location-03?', '/portfolio/targetEmptyPackage', 'Location-03', '56.8%'],
  ['How did XGBoost compare with a simple ICU occupancy rule?', '/portfolio/covidAnalysis', '94', '29', '308'],
  ['What book is used for semantic search?', '/portfolio/smartSentence', 'Alice', 'Wonderland'],
  ['How many cells are in the Nonogram puzzle?', '/portfolio/nonogram', '25 cells'],
  ['How many names did the baby name predictor recommend?', '/portfolio/babynames', '50 names'],
  ['Which month had the most UFO reports?', '/portfolio/ufoDashboard', 'July', '810'],
  ['How large was the upscaled sheet music scan?', '/portfolio/sheetMusicUpscale', '1,700', '2,200'],
  ['Can I read Android summaries offline?', '/portfolio/androidApp', 'summaries offline']
];
const unsupported = [
  ['unrelated', 'What is the melting point of cobalt?'],
  ['unrelated', 'When is the next lunar eclipse?'],
  ['unrelated', 'How tall is Mount Kilimanjaro?'],
  ['unrelated', 'What is the capital of Finland?'],
  ['unrelated', 'Who composed the Goldberg Variations?'],
  ['related', 'What brand is Daniel’s French horn?'],
  ['related', 'What is the Android app’s Play Store download count?'],
  ['related', 'What was Daniel’s hourly wage delivering pizza?'],
  ['related', 'Which reviewer approved the ICU model for clinical use?'],
  ['related', 'Which author edited the birthday chapter of the semantic search book?']
];

function comparableIndex({ version, origin, pages, chunks }) {
  // Ignore generation times and optional embedding vectors, never the actual indexed text.
  return { version, origin, pages, chunks: chunks.map(({ embedding, ...chunk }) => chunk) };
}

function assertCurrentIndex(actual, fresh, filename) {
  assert(JSON.stringify(comparableIndex(actual)) === JSON.stringify(comparableIndex(fresh)),
    filename + ' differs from the rendered public pages. Rebuild before evaluating retrieval.');
}

function runEvaluation() {
  const fresh = buildKnowledge(root);
  for (const filename of ['dist/chatbot-knowledge.json', 'public/dist/chatbot-knowledge.json']) {
    const actual = JSON.parse(fs.readFileSync(path.join(root, filename), 'utf8'));
    assertCurrentIndex(actual, fresh, filename);
  }

  const failures = [];
  function search(question) {
    const retrieval = retrieveKnowledge(question);
    assert.equal(retrieval.retrievalMode, 'lexical');
    assert.equal(navigationAnswer(question, retrieval), null, 'Use factual questions, outside the directory shortcut path');
    assert(retrieval.chunks.length <= 5);
    if (!retrieval.confident) {
      const response = lowConfidenceAnswer(question, retrieval);
      assert(response.skippedModel && !response.sources.length && !response.suggestedLinks.length);
      assert.match(response.answer, /couldn't find that/);
    }
    return retrieval;
  }

  let first = 0;
  let supported = 0;
  for (const [question, url, ...facts] of answerable) {
    const matches = chunk => chunk.url === url && facts.every(fact => chunk.text.toLowerCase().includes(fact.toLowerCase()));
    assert(fresh.chunks.some(matches), 'Check the expected reference for ' + question);
    const result = search(question);
    const context = buildContext(result.chunks);
    const rank = result.confident ? result.chunks.findIndex(chunk =>
      matches(chunk) && context.includes(buildContext([chunk]))) + 1 : 0;
    if (rank > 0) {
      assert(publicSources(result.chunks).some(source => source.url === url));
      supported += 1;
    }
    if (rank === 1) first += 1;
    if (!rank) failures.push({ question, reason: result.confident ? 'missing supporting passage' : 'early abstention' });
    if (process.argv.includes('--details')) console.log('Reference rank', rank || 'miss', question);
  }

  const abstentions = { unrelated: 0, related: 0 };
  for (const [group, question] of unsupported) {
    const result = search(question);
    if (!result.confident) abstentions[group] += 1;
    else failures.push({ question, reason: 'passed gate with ' + result.chunks[0].url });
    if (process.argv.includes('--details')) console.log(result.confident ? 'Passed gate' : 'Abstained', question);
  }

  const summary = { answerable: answerable.length, first, supported, unsupported: unsupported.length, ...abstentions };
  console.log('Ask Daniel offline lexical evaluation', JSON.stringify(summary));
  if (process.argv.includes('--details')) console.table(failures);
  // The case study publishes this run. A changed result needs review even when it improves.
  assert.deepEqual(summary, { answerable: 15, first: 12, supported: 14, unsupported: 10, unrelated: 4, related: 1 },
    'Review the public Ask Daniel results against the new rankings with --details.');
}

module.exports = { assertCurrentIndex, runEvaluation };
if (require.main === module) runEvaluation();
