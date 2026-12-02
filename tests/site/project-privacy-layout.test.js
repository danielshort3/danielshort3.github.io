'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { preparePersonalProjectDetailHtml, renderProjectPage } = require('../../build/generate-project-pages');
const { wrapPersonalAccordionHtml } = require('../../build/lib/personal-accordion-shell');

const ROOT = path.resolve(__dirname, '../..');
const read = (file) => fs.readFileSync(path.join(ROOT, file), 'utf8');
const project = (id) => JSON.parse(read(`content/projects/${id}.json`));
const intro = (html) => html.match(/<section class="project-hero project-hero--compact">([\s\S]*?)<\/section>/)?.[1] || '';
const methods = (html) => html.match(/<details class="project-disclosure">([\s\S]*?)<\/details>/)?.[1] || '';

function runProjectPrivacyLayoutTests({ assert }) {
  const babyNames = renderProjectPage(project('babynames'));
  assert(!/^[\t ]+$/m.test(babyNames), 'Omitted project sections do not leave whitespace-only generated lines.');
  const babyIntro = intro(babyNames);
  const babyMethods = methods(babyNames);
  const report = babyMethods.match(/<a\b[^>]* href="\/documents\/Project_2\.pdf"[^>]*>[\s\S]*?<\/a>/)?.[0] || '';
  assert(babyIntro.includes('class="project-intro-actions" aria-label="Project actions"'),
    'Project introductions expose a named navigation group for existing project actions.');
  assert(/class="project-intro-action project-intro-action--demo" href="\/baby-names-demo"[^>]*>Try the demo<\/a>/.test(babyIntro),
    'The primary Baby Names action opens the canonical shared demo wrapper.');
  assert(!babyIntro.includes('/documents/Project_2.pdf') && /Project report · PDF · \d+ KB<\/span>/.test(report),
    'The supporting report retains its real PDF destination, format and file size under Data and methods.');
  assert(!babyIntro.includes('target="_blank"') && !report.includes('target="_blank"')
    && babyNames.indexOf('project-intro-actions') < babyNames.indexOf('class="project-star"'),
    'Local project actions stay in the current tab and the primary demo precedes the narrative.');
  assert((babyIntro.match(/data-content-open="true"/g) || []).length === 1
    && babyIntro.includes('data-content-type="project_resource" data-resource-type="demo" data-source-surface="project_intro"')
    && report.includes('data-content-open="true"')
    && report.includes('data-content-type="project_resource" data-resource-type="report" data-source-surface="project_links"'),
  'The primary demo and supporting report record resource clicks at their respective locations.');
  assert(babyNames.includes('class="project-demo-shell"') && babyMethods.includes('project-link-label">Notebook'),
    'The primary demo and grouped methods preserve the embedded demo and notebook.');
  assert(!babyNames.includes('class="project-demo-header"') && babyIntro.includes('aria-label="Demo instructions"')
    && babyNames.includes('class="project-demo-launch-image"') && !babyNames.includes('class="project-demo-preview-label"'),
  'Baby Names keeps one heading and accessible help with the masthead actions above a quiet phone preview.');
  assert((babyNames.match(/data-resource-type="demo"/g) || []).length === 1
    && !babyNames.includes('project-demo-mobile-open'),
  'Desktop and phone share the same measured full-demo launch in the masthead.');
  assert(babyNames.includes('style="--project-preview-aspect: 1280 / 800;"'),
    'The project preview reserves its supplied aspect ratio before a lazy image has loaded.');
  assert(babyNames.includes('<nav class="project-next-steps" aria-label="Continue exploring">')
    && babyNames.includes('<a class="project-all-link" href="/portfolio">All projects</a>'),
  'Every project keeps a library return at the end, even without a next-project suggestion.');
  for (const id of ['handwritingRating', 'shapeClassifier']) {
    const drawing = renderProjectPage(project(id));
    assert(drawing.includes('project-main--drawing') && !drawing.includes('class="project-demo-header"'),
      `${id} uses one page introduction without repeating it above the canvas.`);
    assert(drawing.includes('class="project-demo-preview-label"') && !drawing.includes('class="project-demo-mobile-open btn-primary"'),
      `${id} labels its static preview without adding an action inside the cropped drawing image.`);
    assert(intro(drawing).includes('aria-label="Demo instructions"')
      && (drawing.match(/aria-label="Demo instructions"/g) || []).length === 1,
    `${id} keeps its instructions beside the masthead actions exactly once.`);
    assert(drawing.includes('STAR Summary'), `${id} preserves the project narrative label.`);
  }

  const personalBabyNames = preparePersonalProjectDetailHtml(babyNames);
  assert(!/^[\t ]+$/m.test(preparePersonalProjectDetailHtml(renderProjectPage(project('website')))),
    'Personal mastheads without launch actions also omit whitespace-only lines.');
  const personalIntro = personalBabyNames.match(/<header class="project-hero project-hero--compact" data-page-masthead>([\s\S]*?)<\/header>/)?.[1] || '';
  assert(personalIntro.includes('href="/portfolio" data-page-masthead-parent')
    && personalIntro.includes('<span>Project library</span>')
    && personalIntro.indexOf('data-page-masthead-parent') < personalIntro.indexOf('data-page-masthead-intro'),
  'Personal project headers place the project-library return link above the introduction.');
  assert(personalIntro.includes('data-page-masthead-copy') && personalIntro.includes('data-page-masthead-actions')
    && personalIntro.includes('<h1>Baby Name Predictor</h1>')
    && personalIntro.includes('class="project-subtitle"'),
  'The personal masthead keeps the authored heading, subtitle, and action group in one shared introduction row.');
  const introLinks = (value) => Array.from(value.matchAll(/<a class="project-intro-action [^>]+>[\s\S]*?<\/a>/g), (match) => match[0]);
  assert(JSON.stringify(introLinks(personalIntro)) === JSON.stringify(introLinks(babyIntro)),
    'Integrating the personal header preserves every resource link, click-measurement attribute, and label exactly.');
  assert(preparePersonalProjectDetailHtml(personalBabyNames) === personalBabyNames,
    'Repeating personal project preparation does not duplicate the header or its controls.');
  assert(!babyNames.includes('data-page-masthead') && babyNames.includes('<section class="project-hero project-hero--compact">'),
    'The raw project renderer keeps the existing professional presentation before personal-only preparation.');
  assert(personalBabyNames.slice(personalBabyNames.indexOf('<section class="project-body'))
    === babyNames.slice(babyNames.indexOf('<section class="project-body')),
  'Integrating the header leaves the project narrative, embedded demo, resources, and scripts unchanged.');

  const musicIntro = intro(renderProjectPage(project('sheetMusicUpscale')));
  assert(musicIntro.includes('href="/documents/Project_10_pdf.zip"') && /Reports · ZIP · [\d.]+ (?:KB|MB)/.test(musicIntro)
    && !musicIntro.includes('href="/documents/Project_10.zip"'),
  'A report archive is identified as ZIP and is not confused with the notebook archive.');

  const externalMethods = methods(renderProjectPage(project('smartSentence')));
  assert(/class="project-link" href="https:[^"]+\.pdf" target="_blank" rel="noopener noreferrer"/.test(externalMethods),
    'External reports retain explicit safe new-tab behavior.');
  const starContent = {
    problem: 'Readers need to inspect the project deliverable.',
    task: 'Provide the available demo and report entry points.',
    actions: ['Expose the supplied resources in the project introduction.'],
    results: ['Readers can open the available project resources.']
  };
  const dashboardIntro = intro(renderProjectPage({ ...starContent, id: 'dashboard-fixture', title: 'Dashboard', embed: { type: 'tableau', base: 'https://public.tableau.com/views/Example/Main' } }));
  assert(dashboardIntro.includes('href="https://public.tableau.com/views/Example/Main?:showVizHome=no&amp;:embed=y&amp;:tabs=no"')
    && dashboardIntro.includes('>Open dashboard</a>'),
  'Tableau projects promote the actual dashboard URL with its required parameters and native sheet tabs hidden.');
  const previewIntro = intro(renderProjectPage({ ...starContent, id: 'preview-fixture', title: 'Preview', resources: [{ label: 'Notebook', url: '/documents/example.zip' }] }));
  assert(!previewIntro.includes('project-intro-actions'),
    'Projects without an actual demo or report do not get invented or empty actions.');
  const personalPreview = preparePersonalProjectDetailHtml(renderProjectPage({ ...starContent, id: 'preview-fixture', title: 'Preview' }));
  assert(personalPreview.includes('data-page-masthead-copy') && !personalPreview.includes('data-page-masthead-actions'),
    'A personal project without a demo or report gets its header without an empty action group.');

  const privacy = read('pages/privacy.html');
  const privacyMain = privacy.match(/<main\b[^>]*>([\s\S]*?)<\/main>/)?.[1] || '';
  assert(privacyMain.includes('class="privacy-intro"') && privacyMain.includes('class="policy-card privacy-article"')
    && privacyMain.includes('class="privacy-rail"'),
  'Privacy separates its introduction, readable article, and one preferences/navigation rail.');
  assert(privacyMain.indexOf('class="privacy-preferences-jump"') < privacyMain.indexOf('id="optional-analytics"'),
    'The direct preferences action precedes the policy text on small screens.');
  const idCounts = new Map();
  for (const match of privacyMain.matchAll(/\bid="([^"]+)"/g)) idCounts.set(match[1], (idCounts.get(match[1]) || 0) + 1);
  assert([...idCounts.values()].every((count) => count === 1), 'Moving preferences creates no duplicate IDs.');
  const shortcuts = [...privacyMain.matchAll(/href="(\/privacy#[^"]+)"/g)].map((match) => match[1]);
  assert(shortcuts.length === 12, 'Privacy has two early actions, nine section shortcuts, and an inline account deletion link.');
  assert(privacyMain.includes('id="assistant-and-links"') && shortcuts.includes('/privacy#assistant-and-links')
    && privacyMain.includes('configurable retention period, with a 30-day default'),
  'Assistant notices reach a real policy section that distinguishes configurable log retention from a universal promise.');
  assert(privacyMain.includes('id="android-app"') && shortcuts.includes('/privacy#android-app'),
    'The Android policy has a direct section shortcut.');
  assert(privacyMain.includes('id="account-deletion"') && shortcuts.filter((href) => href === '/privacy#account-deletion').length === 3
    && privacyMain.includes('mailto:daniel@danielshort.me?subject=Delete%20my%20Daniel%20Short%20Tools%20account'),
  'Account deletion has a public anchor, visible navigation, and a direct email request.');
  for (const href of shortcuts) {
    const url = new URL(href, 'https://www.danielshort.me/');
    assert(url.pathname === '/privacy' && idCounts.get(url.hash.slice(1)) === 1,
      `${href} stays on Privacy despite the root base URL and reaches one real section.`);
  }
  for (const id of ['privacy-preferences-form', 'save-privacy-preferences', 'privacy-preferences-status']) {
    assert(idCounts.get(id) === 1, `${id} remains a single consent API control.`);
  }
  for (const pref of ['necessary', 'analytics', 'functional', 'advertising']) {
    assert((privacyMain.match(new RegExp(`class="pref-toggle" data-pref="${pref}"`, 'g')) || []).length === 1,
      `${pref} has exactly one actual preference toggle.`);
    assert(idCounts.get(`pref-desc-${pref}`) === 1 && privacyMain.includes(`aria-describedby="pref-desc-${pref}"`) &&
      !new RegExp(`id="pref-desc-${pref}"[^>]* hidden`).test(privacyMain),
      `${pref} keeps its purpose visible and associates it with the control.`);
  }
  assert(/data-pref="necessary"[^>]*data-locked="true" disabled/.test(privacyMain),
    'Necessary cookies remain locked on.');
  const wrapped = wrapPersonalAccordionHtml(privacy, { category: 'about', view: 'detail', itemId: 'privacy', backHref: '/#about', fit: 'viewport' });
  assert(wrapped.includes('class="privacy-layout"') && wrapped.includes('class="privacy-rail"')
    && (wrapped.match(/id="privacy-preferences-form"/g) || []).length === 1,
  'The authoritative personal-shell pass preserves the new content and one preferences form.');
}

if (require.main === module) {
  let checks = 0;
  runProjectPrivacyLayoutTests({ assert(condition, message) { checks += 1; if (!condition) throw new Error(message); } });
  process.stdout.write(`Project/privacy layout tests passed (${checks} checks).\n`);
}

module.exports = runProjectPrivacyLayoutTests;
