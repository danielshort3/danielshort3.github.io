/** Project content visibility, contextual navigation, and contact drafts; never sends a message. */
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const { createLocalServer } = require('../../build/dev');
const { loadProjects, isPublishedProject } = require('../../build/generate-project-pages');

async function settle(page) {
  await page.waitForFunction(() => {
    const frame = window.SiteFrame?.root();
    return document.readyState !== 'loading' && !window.SiteNavigation?.isNavigating?.()
      && (!frame || !frame.matches('.site-frame--moving, .site-frame--held'));
  });
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

async function checkProjectEvidence(page) {
  const decision = page.getByRole('region', { name: 'Decision brief', exact: true });
  assert(await decision.getByRole('heading', { level: 2 }).isVisible(), 'The finding should be visible without opening a disclosure');
  assert.equal(await decision.locator('p').count(), 2, 'Decision and context accompany each finding');
  const methods = page.locator('.project-methods').filter({ has: page.locator('summary', { hasText: /^Methods and limitations$/ }) });
  assert.equal(await methods.getAttribute('open'), null);
  await methods.locator('summary').click();
  assert(await methods.locator('li').first().isVisible(), 'Recognition and generation projects publish measurements');
  await methods.locator('summary').click();
  assert(await page.locator('.project-star').isVisible(), 'The STAR summary must remain available');
  const layout = await page.evaluate(() => {
    const star = document.querySelector('.project-star');
    const demo = document.querySelector('.project-demo-shell');
    return {
      resultsBeforeDemo: Boolean(star.compareDocumentPosition(demo) & Node.DOCUMENT_POSITION_FOLLOWING),
      overflow: document.documentElement.scrollWidth - innerWidth
    };
  });
  assert(layout.resultsBeforeDemo, 'The authored results lead into the demo');
  const narrative = page.locator('.project-star details');
  assert.equal(await narrative.getAttribute('open'), null);
  await narrative.locator('summary').click();
  assert(await narrative.getByText('Situation', { exact: true }).isVisible());
  assert(layout.overflow <= 1, 'Project content must not create horizontal page overflow');
}

async function checkResourceLinks(page, groupLabel = 'Data and methods') {
  const group = page.locator('#links details');
  const grouped = await group.count() > 0;
  const summary = group.locator('summary');
  if (grouped) {
    assert.equal((await summary.textContent()).trim(), groupLabel);
    assert.equal(await group.getAttribute('open'), null, 'Supporting materials begin collapsed');
    await summary.focus();
    await page.keyboard.press('Enter');
  }
  const labels = await page.locator('#links .project-link-label:visible').allTextContents();
  assert(labels.length > 0, 'Published project cases must show resource links');
  const list = page.getByRole('region', { name: grouped ? groupLabel : 'Links', exact: true }).getByRole('list');
  assert.equal(await list.count(), 1, 'Project resources must share one named list region');
  const items = list.getByRole('listitem');
  assert.equal(await items.count(), labels.length, 'Each project resource must occupy one list item');
  for (const [index, label] of labels.entries()) {
    assert(label.trim(), 'Each project resource must have a visible name');
    assert.equal(await items.nth(index).getByRole('link', { name: label, exact: true }).count(), 1,
      `Resource "${label}" must be exposed as a link in its list item`);
  }
  if (grouped) {
    await page.keyboard.press('Space');
    await list.waitFor({ state: 'hidden' });
  }
}

async function checkViewport({ browser, base, artifactDir }, viewport) {
  const name = viewport.width < 600 ? 'mobile' : 'desktop';
  const context = await browser.newContext({ viewport, reducedMotion: 'reduce', serviceWorkers: 'block' });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  let submissions = 0;
  let stage = 'project load';
  page.on('pageerror', error => errors.push(error.message));
  await context.route('**/api/contact', async route => {
    submissions += 1;
    await route.abort();
  });
  // These checks exercise project content, not paid inference or embedded demos.
  await context.route('**/*', route => {
    const request = route.request();
    if (request.resourceType() === 'document' && request.frame().parentFrame()) {
      return route.fulfill({ status: 200, contentType: 'text/html', body: '<!doctype html><title>Local demo fixture</title><p>Interactive demo fixture</p>' });
    }
    return route.fallback();
  });
  try {
    await page.goto(`${base}/portfolio/handwritingRating`);
    await page.locator('.project-star').waitFor();
    const essential = page.locator('#pcz-reject');
    if (await essential.isVisible()) await essential.click();
    await settle(page);
    assert.equal(await page.locator('body').getAttribute('data-audience'), 'personal',
      'Project case studies use the canonical personal site.');

    stage = 'resource link semantics';
    await checkResourceLinks(page);

    stage = 'project evidence';
    await checkProjectEvidence(page);
    assert.equal(await page.locator('.project-demo-header').count(), 0, 'Drawing projects use the page masthead without a duplicate demo heading');
    await page.locator('[data-page-masthead]').scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(artifactDir, `project-content-${name}.png`) });

    stage = 'project contact prefill';
    const question = page.locator('.project-question-link');
    assert.equal(await question.getAttribute('href'), '/contact', 'Contact must retain a native fallback route');
    await question.click();
    const modal = page.locator('#contact-modal.active');
    await modal.waitFor();
    const message = modal.locator('#contact-message');
    assert.match(await message.inputValue(), /^Hi Daniel, I have a question about Handwritten Digit Recognition:/);
    const draft = 'Browser verification draft: keep this text. Do not send.';
    await message.fill(draft);
    await modal.getByRole('button', { name: 'Close dialog', exact: true }).click();
    await page.locator('#contact-modal.active').waitFor({ state: 'hidden' });
    await question.click();
    await modal.waitFor();
    assert.equal(await message.inputValue(), draft, 'Reopening a project contact link must preserve the visitor draft');
    await page.screenshot({ path: path.join(artifactDir, `project-contact-${name}.png`) });
    await modal.getByRole('button', { name: 'Close dialog', exact: true }).click();
    await page.locator('#contact-modal.active').waitFor({ state: 'hidden' });

    stage = 'next project in collection';
    const next = page.locator('.project-next-link');
    assert.equal(await next.count(), 1);
    assert.equal(await next.getAttribute('href'), '/portfolio/digitGenerator');
    await next.click();
    await page.waitForURL(`${base}/portfolio/digitGenerator`);
    await settle(page);
    assert.equal(await page.locator('h1:visible').innerText(), 'Synthetic Digit Generator');
    await checkProjectEvidence(page);

    if (name === 'desktop') {
      stage = 'complete published project cycle';
      const projects = loadProjects().filter(isPublishedProject);
      await page.goto(`${base}/portfolio/${projects[0].id}`);
      await settle(page);
      const visited = new Set();
      for (const [index, project] of projects.entries()) {
        assert.equal(new URL(page.url()).pathname, `/portfolio/${project.id}`);
        assert.equal(await page.locator('h1:visible').innerText(), project.title);
        await checkResourceLinks(page, project.promptStory ? 'How I grouped the prompts' : 'Data and methods');
        visited.add(project.id);
        const destination = projects[(index + 1) % projects.length];
        await page.locator('.project-next-link').click();
        await page.waitForURL(`${base}/portfolio/${destination.id}`);
        await settle(page);
      }
      assert.equal(visited.size, projects.length, 'Explore next visits every project before repeating');
      assert.equal(new URL(page.url()).pathname, `/portfolio/${projects[0].id}`, 'The last project wraps back to the first');
    }
    assert.equal(submissions, 0, 'No contact request may be sent during verification');
    assert.deepEqual(errors, [], 'Project content interactions must not produce page errors');
    console.log(`Project content passed: ${name}, decision brief and methods, contact prefill/draft preservation, related navigation${name === 'desktop' ? ', complete project cycle' : ''}.`);
  } catch (error) {
    const screenshot = path.join(artifactDir, `project-content-${name}-failure.png`);
    await page.screenshot({ path: screenshot }).catch(() => {});
    error.message = `${name} ${stage}: ${error.message} (screenshot: ${screenshot})`;
    throw error;
  } finally {
    await context.close();
  }
}

async function runProjectContentChecks(options) {
  fs.mkdirSync(options.artifactDir, { recursive: true });
  for (const viewport of [{ width: 1440, height: 1000 }, { width: 390, height: 844 }]) {
    await checkViewport(options, viewport);
    const context = await options.browser.newContext({ viewport, javaScriptEnabled: false, serviceWorkers: 'block' });
    try {
      const page = await context.newPage();
      await page.goto(`${options.base}/portfolio/babynames`);
      const demo = page.getByRole('link', { name: 'Try the demo', exact: true });
      assert.equal(await demo.getAttribute('href'), '/baby-names-demo');
      assert.equal(await page.locator('.project-intro-actions a').count(), 1, 'The demo is the primary Baby Name Predictor action');
      await checkResourceLinks(page);
      await page.locator('#links summary').click();
      const materials = page.locator('#links .project-link');
      const targets = await materials.evaluateAll(links => links.map(link => link.getAttribute('href')));
      assert.deepEqual(new Set(targets), new Set(['/documents/Project_2.pdf', '/documents/Project_2.ipynb',
        'https://github.com/danielshort3/Baby-Names', 'https://www.ssa.gov/oact/babynames/']));
      await page.screenshot({ path: path.join(options.artifactDir, `baby-name-methods-${viewport.width}-native.png`) });
      await demo.click();
      await page.waitForURL(`${options.base}/baby-names-demo`);
      await page.locator('main.project-demo-wrapper-main').waitFor();
      await page.goBack();
      await demo.waitFor();
      console.log(`Baby Name Predictor native navigation passed at ${viewport.width}px.`);
    } finally {
      await context.close();
    }
  }
}

module.exports = runProjectContentChecks;

if (require.main === module) (async () => {
  const envDir = fs.mkdtempSync(path.join(os.tmpdir(), 'project-content-browser-env-'));
  const server = createLocalServer({ envDir });
  let browser;
  try {
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.BROWSER_EXECUTABLE_PATH } : {}) });
    await runProjectContentChecks({ browser, base: `http://127.0.0.1:${server.address().port}`, artifactDir: process.env.BROWSER_ARTIFACT_DIR || path.join(os.tmpdir(), 'site-browser-project-content') });
  } finally {
    await browser?.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    fs.rmdirSync(envDir);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
