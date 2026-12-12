'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { renderProjectPage, loadProjects, isPublishedProject } = require('../../build/generate-project-pages');
const { buildHomeLibraryData } = require('../../build/generate-content-artifacts');

const ROOT = path.resolve(__dirname, '../..');
const readJson = (file) => JSON.parse(fs.readFileSync(path.join(ROOT, file), 'utf8'));
const escape = (value) => String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;')
  .replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
const descriptions = (html) => Array.from(html.matchAll(/<meta (?:name|property)="(?:description|og:description|twitter:description)" content="([^"]*)"/g), (match) => match[1]);

function runProjectContentClarityTests({ assert }) {
  const projects = fs.readdirSync(path.join(ROOT, 'content/projects'))
    .filter((file) => file.endsWith('.json'))
    .map((file) => readJson(`content/projects/${file}`))
    .filter((project) => project.published !== false);
  const byId = new Map(projects.map((project) => [project.id, project]));
  const projectOrder = loadProjects().filter(isPublishedProject).map((project) => project.id);
  const personal = readJson('content/audiences/personal.json');
  const library = buildHomeLibraryData({ projects, audiences: [personal], pages: [], tools: [] });
  const libraryProjects = library.projects.items;

  for (const project of projects) {
    assert(typeof project.metaDescription === 'string' && project.metaDescription.length >= 80 && project.metaDescription.length <= 160,
      `${project.id} should have a concise authored search description`);
    assert(!project.metaDescription.includes('.:') && !project.metaDescription.endsWith('…'),
      `${project.id} should use complete edited sentences rather than stitched or truncated copy`);
    const nextId = projectOrder[(projectOrder.indexOf(project.id) + 1) % projectOrder.length];
    const nextProject = byId.get(nextId);
    const html = renderProjectPage(project, { nextProject });
    assert(project.outcomeIntro && html.includes('<p class="project-subtitle">' + escape(project.outcomeIntro) + '</p>'),
      project.id + ' opens with an authored outcome.');
    assert(JSON.stringify(descriptions(html)) === JSON.stringify(Array(3).fill(escape(project.metaDescription))),
      `${project.id} should use the same authored description in search, Open Graph, and Twitter metadata`);
    const structured = JSON.parse(html.match(/<script type="application\/ld\+json">\s*([\s\S]*?)\s*<\/script>/)[1]);
    assert(structured['@graph'].find((entry) => entry['@type'] === 'CreativeWork').description === project.metaDescription,
      `${project.id} structured data should describe the same project as its social and search metadata`);
    assert(libraryProjects.find((item) => item.id === project.id).summary === project.subtitle,
      `${project.id} library card should use its benefit-oriented subtitle`);
    const next = html.match(/<nav class="project-next-steps"[^>]*>([\s\S]*?)<\/nav>/)[1];
    assert((next.match(/class="project-next-link"/g) || []).length === 1 &&
      next.includes(`href="/portfolio/${nextProject.id}"`) && next.includes(escape(nextProject.title)),
    `${project.id} should link to the next project in the complete collection`);
    const question = html.match(/<div class="project-question-dock">([\s\S]*?)<\/div>/)[1];
    assert(/<svg\b[^>]*width="22"[^>]*height="22"/.test(question),
      `${project.id} question icon must stay small even if its stylesheet is unavailable`);
    assert(question.includes('href="/contact" data-contact-modal-link="true"') &&
      question.includes(`data-contact-message="Hi Daniel, I have a question about ${escape(project.title)}:`),
    `${project.id} should retain a native contact fallback and provide the project name to the existing prefill flow`);

    assert(project.decisionBrief && ['finding', 'decision', 'context'].every(key =>
      project.decisionBrief[key]?.trim() && html.includes(escape(project.decisionBrief[key]))),
    `${project.id} presents the finding, decision and context`);
    if (project.evaluation || project.notes) assert(html.includes('Methods and limitations'),
      `${project.id} exposes the supporting evidence`);
    const generatedPaths = [`pages/portfolio/${project.id}.html`];
    for (const generatedPath of generatedPaths) {
      const generated = fs.readFileSync(path.join(ROOT, generatedPath), 'utf8');
      assert((generated.match(/class="project-decision"/g) || []).length === 1 &&
        generated.includes(escape(project.decisionBrief.finding)), `${generatedPath} has the current brief`);
      assert(generated.match(/class="project-next-link"[^>]*data-content-id="([^"]+)"/)?.[1] === nextId,
        `${generatedPath} should follow the complete project cycle`);
    }
  }

  // Follow the generated links, not the selection helper, to catch short loops.
  const visited = new Set();
  let currentId = projectOrder[0];
  while (!visited.has(currentId)) {
    assert(byId.has(currentId), 'Next project links must only visit published projects');
    visited.add(currentId);
    const page = fs.readFileSync(path.join(ROOT, `pages/portfolio/${currentId}.html`), 'utf8');
    currentId = page.match(/class="project-next-link"[^>]*data-content-id="([^"]+)"/)?.[1];
  }
  assert(visited.size === projects.length && currentId === projectOrder[0],
    'Explore next must visit every published project once before returning to its start');

  const fixture = { ...byId.get('handwritingRating'), metaDescription: undefined, outcomeIntro: undefined, subtitle: 'One clear sentence.', problem: 'This should remain in the case study.' };
  const baby = renderProjectPage(byId.get('babynames'));
  const babyActions = baby.match(/<nav class="project-intro-actions"[^>]*>([\s\S]*?)<\/nav>/)[1];
  const babyMethods = baby.match(/<details class="project-disclosure">([\s\S]*?)<\/details>/)[1];
  assert(babyActions.includes('>Try the demo</a>') && (babyActions.match(/<a\b/g) || []).length === 1,
    'Baby Name Predictor should lead with one link to the working demo.');
  assert(babyMethods.includes('>Data and methods</h2>') && (babyMethods.match(/class="project-link"/g) || []).length === 4 &&
    byId.get('babynames').resources.filter(resource => resource.label !== 'Live Demo').every(resource => babyMethods.includes(`href="${escape(resource.url)}"`)),
    'The native methods disclosure should retain the original report, source, notebook and dataset.');
  for (const id of ['deliveryTip', 'sheetMusicUpscale']) {
    const html = renderProjectPage(byId.get(id));
    const primary = html.match(/<a class="project-intro-action project-intro-action--report" href="([^"]+)"/)[1];
    assert(html.includes('>Data and methods</h2>') && html.split(`href="${primary}"`).length === 2,
      `${id} should retain its report as the primary action and group the supporting material separately.`);
  }
  assert(!renderProjectPage(byId.get('ask-daniel')).includes('>Data and methods</h2>'),
    'A project with one supporting link should expose it directly.');
  assert(descriptions(renderProjectPage(fixture))[0] === 'One clear sentence.', 'Metadata fallback should choose one clear source instead of joining complete sentences with a colon');
  assert(renderProjectPage(fixture).includes('<p class="project-subtitle">One clear sentence.</p>'),
    'A project without a separate outcome retains its subtitle.');
  const literal = { ...fixture, metaDescription: 'A <literal> & "quoted" description.' };
  assert(descriptions(renderProjectPage(literal))[0] === escape(literal.metaDescription), 'Authored metadata should be escaped without changing its meaning');
  const homeProjects = personal.page.sections.find((section) => section.type === 'home-accordion').props.categories.find((category) => category.id === 'projects');
  assert(!homeProjects.items.find((item) => item.id === 'handwritingRating').summary.includes('objective'),
    'The homepage should not promise an objective measure of general handwriting legibility');
}

module.exports = { runProjectContentClarityTests };

if (require.main === module) {
  let count = 0;
  runProjectContentClarityTests({ assert(condition, message) { count += 1; if (!condition) throw new Error(message); } });
  process.stdout.write(`Project content clarity tests passed (${count} checks).\n`);
}
