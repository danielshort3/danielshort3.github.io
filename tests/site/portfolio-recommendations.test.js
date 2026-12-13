const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..', '..');

const read = (relativePath) => fs.readFileSync(path.join(ROOT, relativePath), 'utf8');
const readJson = (relativePath) => JSON.parse(read(relativePath));

const countMatches = (value, pattern) => (String(value || '').match(pattern) || []).length;

module.exports = function runPortfolioRecommendationTests({ assert }) {
  require('./project-content-clarity.test.js').runProjectContentClarityTests({ assert });
  const personal = readJson('content/audiences/personal.json');
  const startHere = Array.isArray(personal.startHere) ? personal.startHere : [];
  assert(
    JSON.stringify(startHere.map((item) => item.id)) === JSON.stringify([
      'handwritingRating',
      'tools',
    ]),
    'personal Start Here should use the approved project and tools entry points',
  );
  assert(
    JSON.stringify(startHere.map((item) => item.href)) === JSON.stringify([
      '/portfolio/handwritingRating',
      '/tools',
    ]),
    'personal Start Here should use stable clean routes',
  );

  const audienceConfig = read('js/common/audience-config.js');
  const personalSource = read('content/audiences/personal.json');
  const indexHtml = read('index.html');
  const accordionJs = read('js/home/category-accordion.js');
  const accordionCss = read('css/components/home-category-accordion.css');
  startHere.forEach((item) => {
    assert(audienceConfig.includes(`id: '${item.id}'`), `generated audience config missing Start Here item ${item.id}`);
    assert(personalSource.includes(item.href), `personal no-JS source missing Start Here route ${item.href}`);
    assert(indexHtml.includes(item.href), `generated homepage missing Start Here route ${item.href}`);
  });
  assert(!personalSource.includes('href=\\"/analytics') && !indexHtml.includes('href="/analytics"'),
    'personal homepage sources should not advertise an unlisted professional route');
  assert(!personalSource.includes('professional analytics profile') && !personalSource.includes('professional analytics work'),
    'personal Start Here copy should not disclose hidden professional entry points');
  assert(
    indexHtml.includes('data-home-accordion-item="about"') &&
      indexHtml.includes('data-content-id="handwritingRating"') &&
      indexHtml.includes('data-content-id="project-starfall"') &&
      indexHtml.includes('Work in progress') &&
      indexHtml.includes('href="/tools"'),
    'home accordion should keep the selected starting points and expose the work-in-progress Project Starfall',
  );
  assert(
    !/animation[^;\n}]*\binfinite\b/.test(accordionCss),
    'home accordion motion should not loop infinitely',
  );
  assert(
    accordionCss.includes('@media (pointer: coarse)') &&
      accordionCss.includes('min-height: 44px') &&
      accordionJs.includes("event.key === 'ArrowDown'"),
    'home accordion should preserve coarse-pointer targets and keyboard rail navigation',
  );

  const storyIds = ['retailStore', 'ask-daniel', 'digitGenerator', 'smartSentence', 'website'];
  const evaluationStatuses = {
    'ask-daniel': 'partial',
    covidAnalysis: 'measured',
    digitGenerator: 'partial',
    handwritingRating: 'measured',
    nonogram: 'measured',
    shapeClassifier: 'partial',
    sheetMusicUpscale: 'partial',
    smartSentence: 'partial',
  };

  storyIds.forEach((id) => {
    const project = readJson(`content/projects/${id}.json`);
    assert(project.personalStory && typeof project.personalStory === 'object', `${id} missing personalStory`);
    ['why', 'surprise', 'next'].forEach((field) => {
      assert(
        typeof project.personalStory[field] === 'string' && project.personalStory[field].trim(),
        `${id} personalStory.${field} should be a non-empty string`,
      );
    });
  });

  Object.entries(evaluationStatuses).forEach(([id, expectedStatus]) => {
    const project = readJson(`content/projects/${id}.json`);
    const evaluation = project.evaluation;
    assert(evaluation && evaluation.status === expectedStatus, `${id} should use evaluation status ${expectedStatus}`);
    ['goal', 'dataset', 'split', 'baseline', 'decision'].forEach((field) => {
      assert(typeof evaluation[field] === 'string' && evaluation[field].trim(), `${id} evaluation.${field} missing`);
    });
    assert(Array.isArray(evaluation.metrics), `${id} evaluation.metrics should be an array`);
    evaluation.metrics.forEach((metric) => {
      assert(metric && metric.label && metric.value && metric.context, `${id} has an incomplete evaluation metric`);
    });
    assert(
      Array.isArray(evaluation.limitations) && evaluation.limitations.length > 0,
      `${id} should preserve at least one authored evaluation limitation`,
    );
    assert(
      evaluation.evidence && evaluation.evidence.label && evaluation.evidence.url,
      `${id} should preserve its authored evaluation source`,
    );
  });

  const selection = ['handwritingRating', 'retailStore', 'deliveryTip'];
  const cards = personal.page.sections.find(section => section.type === 'home-accordion')
    .props.categories.find(category => category.id === 'projects').items;
  for (const ids of [cards.map(item => item.id), personal.featuredProjectIds, personal.projectLibrary.startHereProjectIds,
    readJson('content/site/navigation.json').portfolio.featuredProjectIds]) {
    assert(JSON.stringify(ids) === JSON.stringify(selection), 'Homepage, navigation and library should present the same selected projects in order');
  }
  for (const item of cards) {
    const project = readJson(`content/projects/${item.id}.json`);
    assert(item.title === project.title && item.href === `/portfolio/${project.id}` && item.iconImage === project.iconImage,
      `${item.id} preview should match its canonical project`);
  }

  const covid = readJson('content/projects/covidAnalysis.json');
  const evaluationSource = 'https://github.com/danielshort3/Covid-Analysis/blob/1137f1876321ebe04267d593274ccb846b9ffd65/';
  for (const file of ['covid_analysis.ipynb', 'results/evaluation.json', 'results/test-predictions.csv']) {
    assert(covid.resources.some(resource => resource.url === evaluationSource + file), `ICU evidence must link to the tested version of ${file}`);
  }
  assert(covid.evaluation.metrics.some(metric => metric.label === 'XGBoost recall' && metric.value === '9.4%') &&
    covid.evaluation.metrics.some(metric => metric.label === 'Early warnings' && metric.value === '3 of 214') &&
    covid.evaluation.baseline.includes('94 of 308') && covid.decisionBrief.context.includes('889 of 18,630'),
  'The ICU comparison must retain the corrected labels, baseline and early-warning denominator');
  assert(covid.decisionBrief.finding.includes('1 of 25') && covid.decisionBrief.decision.includes('withhold'),
    'Lead the ICU decision with distinct events, keeping the day-level evidence separate');
  const website = read('pages/portfolio/website.html');
  assert(website.includes('Before · 3 px') && website.includes('After · 26 px') &&
    website.includes('drawing-working-room.browser.cjs#L94-L96') && website.includes('/commit/4f06c7a10'),
  'The narrow-phone comparison must link both the original change and the test');
  const sentence = read('pages/portfolio/smartSentence.html');
  assert(sentence.includes('blinded AI reviewer') && sentence.includes('HTTP 502') &&
    sentence.includes('remain unmeasured') && sentence.includes('William the Conqueror') &&
    sentence.includes('17 of 18 target passages') && sentence.includes('563 ms') && sentence.includes('847 ms'),
  'Keep the local example, hosted failures and successful response times separate');
  const handwriting = readJson('content/projects/handwritingRating.json');
  assert(handwriting.evaluation.metrics.some(metric => metric.label === 'Personal accuracy' && metric.value === '72.73%') &&
    handwriting.decisionBrief.finding.includes('80 of my 110') && handwriting.results.some(line => line.includes('75.56%') && line.includes('batch')),
  'Handwriting recognition should distinguish per-image checkpoint results from the earlier notebook batch average');
  const delivery = readJson('content/projects/deliveryTip.json');
  assert(!/per hour|hourly/i.test(JSON.stringify(delivery)) && delivery.decisionBrief.finding.includes('$51.72') &&
    delivery.decisionBrief.finding.includes('$8.07') && delivery.evaluation.dataset.includes('186 dates'),
  'Delivery records support comparisons by night and ticket with separate denominators');

  const publicProofText = [
    read('content/audiences/personal.json'),
    read('js/portfolio/portfolio.js'),
    ...Object.keys(evaluationStatuses).map((id) => read(`content/projects/${id}.json`)),
  ].join('\n');
  ['+14.13%', '+23.3%', 'High accuracy', 'strong solve rates'].forEach((claim) => {
    assert(!publicProofText.includes(claim), `unsupported public claim should be removed: ${claim}`);
  });

  assert(['analytics', 'data-science', 'tourism'].every((audience) =>
    !fs.existsSync(path.join(ROOT, `content/audiences/${audience}.json`)) &&
    !fs.existsSync(path.join(ROOT, `pages/${audience}.html`))),
  'Retired audience homepages and sources should be absent');

  const projectsData = read('js/portfolio/projects-data.js');
  const projectGenerator = read('build/generate-project-pages.js');
  assert(
    !projectGenerator.includes('project-pager') &&
      !projectGenerator.includes('project-personal-notes') &&
      !projectGenerator.includes('project-evidence-details') &&
      projectGenerator.includes('project-next-steps'),
    'generated project details should omit the disabled evidence disclosure and provide a curated next step without a pager or repeated personal-notes section',
  );
  storyIds.forEach((id) => {
    const project = readJson(`content/projects/${id}.json`);
    assert(projectsData.includes(project.personalStory.why), `${id} story should survive generated project data`);
  });
  Object.keys(evaluationStatuses).forEach((id) => {
    const page = read(`pages/portfolio/${id}.html`);
    const starIndex = page.indexOf('STAR Summary');
    const evaluationIndex = page.indexOf('Evidence &amp; limitations');
    const demoIndex = page.indexOf('project-demo-shell');
    assert(
      starIndex >= 0 && evaluationIndex === -1 && demoIndex > starIndex,
      `${id} should place its original results before the demo and retain the evidence setting`,
    );
  });
  storyIds.forEach((id) => {
    const page = read(`pages/portfolio/${id}.html`);
    const starIndex = page.indexOf('STAR Summary');
    const storyIndex = page.indexOf('Personal notes');
    const demoIndex = page.indexOf('project-demo-shell');
    assert(
      starIndex >= 0 && storyIndex === -1 && demoIndex > starIndex,
      `${id} should render the original summary before the demo or preview and retain the notes setting`,
    );
  });

  const portfolioHtml = read('pages/portfolio.html');
  const portfolioJs = read('js/portfolio/portfolio.js');
  assert(
    !portfolioHtml.includes('<option value="default">Featured first</option>') &&
      portfolioHtml.includes('data-personal-accordion-shell'),
    'The canonical project library should use the direct shared shell',
  );
  assert(
    !portfolioHtml.includes('Preview summary') &&
      !portfolioJs.includes('Preview summary') &&
      portfolioJs.includes('aria-label="Quick view for ${escapeHtml(project.title)}">Quick view</button>'),
    'portfolio cards should remove the wordy Preview summary action and use a concise Quick view control only when JavaScript is available',
  );
  assert(
    portfolioJs.includes('personalStoryItems') &&
      portfolioJs.includes('Personal notes') &&
      portfolioJs.includes('!isAudienceScopedView'),
    'personal portfolio search and inspector should expose authored story fields',
  );

  const { loadSiteContent } = require('../../build/lib/content-loader');
  const loadedProject = loadSiteContent(ROOT).projectsById['ask-daniel'];
  assert(
    loadedProject.personalStory?.why === readJson('content/projects/ask-daniel.json').personalStory?.why &&
      loadedProject.evaluation?.status === readJson('content/projects/ask-daniel.json').evaluation?.status,
    'content loading should preserve authored project story and evaluation fields',
  );
};
