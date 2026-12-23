'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

async function measure(page) {
  return page.evaluate(() => {
    const box = (selector) => {
      const node = document.querySelector(selector);
      if (!node) return null;
      const rect = node.getBoundingClientRect();
      return { x: rect.x, y: rect.y, width: rect.width, height: rect.height, right: rect.right, bottom: rect.bottom };
    };
    return {
      viewport: { width: innerWidth, height: innerHeight },
      document: { width: document.documentElement.scrollWidth, height: document.documentElement.scrollHeight },
      header: box('[data-site-shell-header] .nav'),
      headerInner: box('[data-site-shell-header] .nav .wrapper'),
      stage: box('[data-site-frame-stage]'),
      contentWidth: parseFloat(getComputedStyle(SiteFrame.viewport()).width),
      libraryLists: [...document.querySelectorAll('.home-library__list')].filter((list) => list.getBoundingClientRect().width > 0).map((list) => {
        const cards = [...list.querySelectorAll('.home-library__card')].map((card) => {
          const { x, y, width, height, right } = card.getBoundingClientRect();
          const summary = card.querySelector('.home-library__summary');
          const summaryBottom = summary ? summary.getBoundingClientRect().bottom - y : 0;
          return { x, y, width, height, right, summaryBottom };
        }).filter((card) => card.width > 0);
        return {
          width: list.getBoundingClientRect().width,
          columns: getComputedStyle(list).gridTemplateColumns.split(' ').length,
          cards
        };
      }),
      footer: box('[data-site-shell-footer]'),
      footerInner: box('[data-site-shell-footer] .footer-inner'),
      footerVisible: (() => {
        const footer = document.querySelector('[data-site-shell-footer]');
        if (!footer) return false;
        const style = getComputedStyle(footer);
        return style.display !== 'none' && style.visibility === 'visible' && Number(style.opacity) > 0;
      })(),
      about: box('.home-about'),
      profile: box('.home-about__profile'),
      story: box('.home-about__story'),
      aboutColumns: document.querySelector('.home-about')
        ? getComputedStyle(document.querySelector('.home-about')).gridTemplateColumns.split(' ').length : 0,
      storyOnly: Boolean(document.querySelector('.home-about--story-only')),
      interestCount: document.querySelectorAll('.home-about [data-home-about-connection]').length,
      backgroundNodes: document.querySelectorAll('.home-about .home-timeline, .home-about .home-background, .home-about [data-home-timeline-item]').length
    };
  });
}

function assertDesktopFrame(metrics, label) {
  const { viewport, document, header, stage, footer, footerVisible } = metrics;
  assert.equal(stage.width, Math.min(1500, viewport.width - 28), `${label} caps the shared frame at a readable desktop width.`);
  assert(Math.abs(stage.x - (viewport.width - stage.width) / 2) <= 1, `${label} centers the frame horizontally.`);
  for (const region of [metrics.headerInner, metrics.footerInner]) {
    assert(region && Math.abs(region.x - stage.x) <= 1 && Math.abs(region.width - stage.width) <= 1,
      `${label} aligns the masthead, frame, and footer to one desktop width.`);
  }
  assert(header && Math.abs(stage.y - header.bottom - 14) <= 1, `${label} retains its 14px gap below navigation.`);
  assert(footerVisible && footer && footer.height >= 40 && Math.abs(footer.bottom - viewport.height) <= 1,
    `${label} keeps the footer visible at the bottom of the screen.`);
  assert(Math.abs(footer.y - stage.bottom - 14) <= 1, `${label} fills the height down to its 14px footer gap.`);
  assert(document.width <= viewport.width + 1 && document.height <= viewport.height + 1,
    `${label} keeps scrolling inside the desktop frame.`);
}

function assertClosedDesktopFrame(metrics) {
  const { viewport, document, stage, footer, footerVisible } = metrics;
  assert.equal(stage.width, 360, 'The closed homepage keeps its compact tab block on wide screens.');
  assert(stage.height >= 320 && stage.height <= 470 && stage.x >= 0 && stage.right <= viewport.width,
    'The closed tab block remains fully visible within the viewport.');
  assert(footerVisible && footer && Math.abs(footer.bottom - viewport.height) <= 1,
    'The closed homepage keeps the footer at the bottom of the screen.');
  assert(document.width <= viewport.width + 1 && document.height <= viewport.height + 1,
    'The closed desktop homepage does not scroll outside the viewport.');
}

function assertLibraryColumns(metrics, route) {
  const viewportWidth = metrics.viewport.width;
  const compactTools = route === '/tools' && viewportWidth <= 680;
  assert(metrics.libraryLists.length > 0, `${route} displays its library at ${metrics.viewport.width}px.`);
  for (const list of metrics.libraryLists) {
    const tileWidth = viewportWidth <= 680 ? Math.min(viewportWidth - 48, 432) : Math.min(330, Math.max(280, viewportWidth * .275));
    const expected = Math.max(1, Math.floor((list.width + 12 + .5) / (tileWidth + 12)));
    assert.equal(list.columns, expected, `${route} fits ${expected} tracks in ${list.width}px.`);
    assert(list.cards.every(card => Math.abs(card.width - Math.min(list.width, tileWidth)) <= 1),
      `${route} gives every card the shared width, including incomplete rows.`);
    if (route === '/games') {
      assert(list.cards.every(card => card.height > 168 && Math.abs(card.height - list.cards[0].height) <= 1),
        'Game rows align across the directory with room for the 16:9 previews.');
    } else {
      // Compact tool cards keep their 112px minimum or fit the summary plus bottom padding and border.
      assert(list.cards.every(card => {
        const height = compactTools ? Math.max(112, card.summaryBottom + 13) : 168;
        return Math.abs(card.height - height) <= 1;
      }),
        `${route} uses ${compactTools ? 'compact' : 'standard'} card heights at ${viewportWidth}px.`);
    }
    assert(list.cards.every((card) => card.x >= -1 && card.right <= metrics.viewport.width + 1),
      `${route} keeps every card within the screen.`);
    const firstRow = list.cards.filter((card) => Math.abs(card.y - list.cards[0].y) <= 1);
    assert.equal(firstRow.length, Math.min(expected, list.cards.length), `${route} lays out the expected number of cards side by side.`);
  }
}

async function assertProjectRailNavigation(page, viewport) {
  const railSelector = '.personal-library--projects .home-library__jump-links';
  const rail = page.locator(railSelector);
  const railState = await rail.evaluate(node => ({
    width: node.clientWidth,
    scrollWidth: node.scrollWidth,
    overflowX: getComputedStyle(node).overflowX,
    cue: getComputedStyle(node, '::before').content
  }));
  if (viewport.width <= 480) {
    assert(railState.scrollWidth > railState.width && railState.overflowX === 'auto',
      'The mobile project category links use a real horizontal scroller.');
    assert.equal(railState.cue, '"Swipe →"', 'The mobile category rail explains the additional offscreen links.');
    const lastLink = page.locator(`${railSelector} a[data-home-library-jump]`).last();
    await lastLink.focus();
    await page.waitForFunction(selector => {
      const scroller = document.querySelector(selector);
      const link = scroller.querySelector('a[data-home-library-jump]:last-child');
      const railBox = scroller.getBoundingClientRect();
      const linkBox = link.getBoundingClientRect();
      return scroller.scrollLeft > 0 && linkBox.left >= railBox.left - 1 && linkBox.right <= railBox.right + 1;
    }, railSelector);
    assert.equal(await page.evaluate(() => document.activeElement.textContent.trim()), 'Practical applications',
      'Keyboard focus can reveal the final category without requiring a swipe.');
  } else assert.equal(railState.cue, 'none', 'The desktop category rail needs no mobile swipe instruction.');
  for (const [index, label] of [[2, 'Data stories'], [3, 'Practical applications'], [2, 'Data stories']]) {
    const link = page.locator(`${railSelector} a[data-home-library-jump]`).nth(index);
    const headingId = (await link.getAttribute('href')).slice(1);
    await link.click();
    await page.waitForTimeout(250);
    const position = await page.evaluate(({ railSelector, headingId }) => {
      const rail = document.querySelector(railSelector);
      const heading = document.getElementById(headingId);
      return {
        current: rail.querySelector('a[aria-current="location"]')?.textContent.trim(),
        currentCount: rail.querySelectorAll('a[aria-current="location"]').length,
        railBottom: rail.getBoundingClientRect().bottom,
        headingTop: heading.getBoundingClientRect().top
      };
    }, { railSelector, headingId });
    assert.equal(position.current, label, `${viewport.width}px keeps ${label} current after the jump settles.`);
    assert.equal(position.currentCount, 1, `${viewport.width}px marks only one current project category.`);
    assert(position.headingTop >= position.railBottom + 8,
      `${viewport.width}px keeps the ${label} heading below the sticky category rail.`);
  }
  if (viewport.width === 1440) {
    await page.evaluate(() => { SiteFrame.viewport().scrollTop = 400; });
    await page.waitForTimeout(80);
    assert.equal((await page.locator(`${railSelector} a[aria-current="location"]`).textContent()).trim(), 'Machine learning',
      'Manual desktop scrolling updates the current project category after a jump.');
  }
}

async function runResponsiveSpacingChecks({ browser, base, settle, assertLayout, artifactDir }) {
  const context = await browser.newContext({ viewport: { width: 2560, height: 1440 }, reducedMotion: 'reduce' });
  const page = await context.newPage();
  page.setDefaultTimeout(12000);
  const errors = [];
  const results = { wideRoutes: [], librarySizes: [], aboutSizes: [], errors };
  let activeCase = 'wide-home';
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  page.on('response', (response) => {
    if (response.url().startsWith(base) && response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
  });

  const open = async (route) => {
    const navigation = await page.goto(base + route, { waitUntil: 'domcontentloaded' });
    const response = navigation || await page.reload({ waitUntil: 'domcontentloaded' });
    assert.equal(response.status(), 200, `${route} loads normally.`);
    await settle(page);
    await page.evaluate(() => document.fonts.ready);
    if (await page.locator('#pcz-reject').isVisible()) {
      await page.locator('#pcz-reject').click();
      await page.locator('#pcz-banner').waitFor({ state: 'hidden' });
    }
    await assertLayout(page);
    await page.evaluate(() => {
      scrollTo({ top: 0, behavior: 'instant' });
      SiteFrame.viewport().scrollTo({ top: 0, behavior: 'instant' });
    });
  };

  try {
    let baseline;
    for (const route of ['/', '/portfolio', '/tools', '/games', '/contact', '/portfolio/babynames', '/tools/text-compare', '/privacy', '/games/stellar-dogfight']) {
      activeCase = `wide-${route.replace(/^\//, '').replaceAll('/', '-') || 'home'}`;
      await open(route);
      let embeddedDemo;
      if (route === '/portfolio/babynames') {
        const demo = page.frameLocator('.project-demo-shell iframe.project-embed-frame');
        await demo.locator('#status-pill[data-state="ok"]').waitFor({ state: 'visible', timeout: 12000 });
        const ratingEntries = Number((await demo.locator('#stat-rated').innerText()).replaceAll(',', ''));
        assert(ratingEntries > 0, 'The embedded Baby Names demo is populated before its project screenshot.');
        embeddedDemo = { status: 'ready', ratingEntries };
      }
      const metrics = await measure(page);
      if (route === '/') {
        assertClosedDesktopFrame(metrics);
      } else {
        baseline ||= metrics.stage;
        assertDesktopFrame(metrics, route);
        assert(metrics.stage.height > 960, `${route} uses the extra height available on a tall desktop screen.`);
        for (const key of ['x', 'y', 'width', 'height']) {
          assert(Math.abs(metrics.stage[key] - baseline[key]) <= 1, `${route} shares the expanded frame's ${key}.`);
        }
      }
      if (['/portfolio', '/tools', '/games'].includes(route)) assertLibraryColumns(metrics, route);
      if (route === '/games/stellar-dogfight') {
        await page.getByRole('button', { name: 'Open command menu', exact: true }).click();
        await page.waitForFunction(() => document.getElementById('command-menu')?.getAttribute('aria-hidden') === 'false');
        await page.locator('#command-menu button[data-action="command-menu-close"]').click();
        await page.waitForFunction(() => document.getElementById('command-menu')?.getAttribute('aria-hidden') === 'true');
      }
      assert.deepEqual(errors, [], `${route} produces no new browser or local request errors.`);
      results.wideRoutes.push({ route, ...metrics, ...(embeddedDemo ? { embeddedDemo } : {}) });
      await page.screenshot({ path: path.join(artifactDir, `spacing-${activeCase}.png`), fullPage: false });
    }

    for (const viewport of [{ width: 1920, height: 1080 }, { width: 1440, height: 900 },
      { width: 681, height: 900 }, { width: 680, height: 900 }, { width: 390, height: 844 }]) {
      await page.setViewportSize(viewport);
      for (const route of ['/portfolio', '/tools', '/games']) {
        activeCase = `library-${route.slice(1)}-${viewport.width}`;
        await open(route);
        const metrics = await measure(page);
        assertLibraryColumns(metrics, route);
        if (route === '/portfolio' && [1440, 390].includes(viewport.width)) {
          await assertProjectRailNavigation(page, viewport);
        }
        if (viewport.width >= 960) assertDesktopFrame(metrics, activeCase);
        assert(metrics.document.width <= viewport.width + 1, `${activeCase} avoids horizontal document scrolling.`);
        results.librarySizes.push({ route, ...metrics });
      }
    }

    activeCase = 'header-brand-900';
    await page.setViewportSize({ width: 900, height: 900 });
    await open('/');
    const headerBrand = await page.evaluate(() => {
      const title = document.querySelector('[data-site-shell-header] .brand-title');
      const logo = document.querySelector('[data-site-shell-header] .brand-logo');
      const brand = document.querySelector('[data-site-shell-header] .brand');
      const titleBox = title?.getBoundingClientRect();
      const logoBox = logo?.getBoundingClientRect();
      return {
        underlineContent: title ? getComputedStyle(title, '::after').content : null,
        brandVisible: Boolean(brand && titleBox?.width && logoBox?.width),
        titleCenterY: titleBox ? titleBox.top + titleBox.height / 2 : null,
        logoCenterY: logoBox ? logoBox.top + logoBox.height / 2 : null
      };
    });
    assert(headerBrand.brandVisible, 'The 900px header keeps both the DS logo and Daniel Short name visible.');
    assert.equal(headerBrand.underlineContent, 'none', 'The 900px header does not add a responsive underline beneath the name.');
    assert(Math.abs(headerBrand.titleCenterY - headerBrand.logoCenterY) <= 2,
      'The 900px header keeps the logo and name vertically aligned as one identity.');
    await page.screenshot({ path: path.join(artifactDir, 'spacing-header-brand-900.png'), fullPage: false });

    for (const viewport of [{ width: 1200, height: 900 }, { width: 1199, height: 900 }, { width: 768, height: 1024 }, { width: 320, height: 740 }]) {
      activeCase = `about-${viewport.width}`;
      await page.setViewportSize(viewport);
      await open('/#about');
      await page.locator('.home-about__portrait').evaluate((image) => image.decode());
      const metrics = await measure(page);
      assert(metrics.about && metrics.profile && metrics.story,
        `About has its profile and personal connections at ${viewport.width}px.`);
      assert(metrics.document.width <= viewport.width + 1, `About fits ${viewport.width}px without horizontal scrolling.`);
      assert(metrics.storyOnly && metrics.aboutColumns === 1 && metrics.about.width <= 961,
        'About keeps its centered, readable story-only column at every tested width.');
      assert(metrics.backgroundNodes === 0 && metrics.interestCount === 3,
        'The hidden background leaves no markup while all three interests remain.');
      for (const [name, rect] of [['profile', metrics.profile], ['story', metrics.story]]) {
        assert(rect.x >= -1 && rect.right <= viewport.width + 1, `${name} stays within ${viewport.width}px.`);
      }
      assert(metrics.profile.bottom <= metrics.story.y + 1 && metrics.story.width >= 240,
        'The profile and connections stack in reading order with adequate width.');
      if (viewport.width === 320) {
        assert.equal(await page.locator('.home-about__connection').count(), 3, 'All three personal connections remain present.');
        assert.equal(await page.locator('.home-about [data-home-timeline-item]').count(), 0,
          'No hidden resume entries are included at the narrowest width.');
      }
      results.aboutSizes.push(metrics);
      await page.screenshot({ path: path.join(artifactDir, `spacing-${activeCase}.png`), fullPage: viewport.width <= 768 });
    }
    const [above, below] = results.aboutSizes;
    assert(Math.abs(above.about.height - below.about.height) <= 160,
      `Crossing 1200px does not produce a large About height jump (${above.about.height} vs ${below.about.height}).`);
    assert.deepEqual(errors, [], 'Responsive layout checks produce no new browser or local request errors.');
    results.pass = true;
    console.log(`Responsive spacing passed: ${results.wideRoutes.length} wide routes, ${results.librarySizes.length} responsive libraries, and ${results.aboutSizes.length} About breakpoints`);
  } catch (error) {
    results.pass = false;
    results.failure = { case: activeCase, url: page.url(), message: error.message };
    await page.screenshot({ path: path.join(artifactDir, 'spacing-failure.png'), fullPage: false }).catch(() => {});
    throw error;
  } finally {
    fs.writeFileSync(path.join(artifactDir, 'responsive-spacing.json'), JSON.stringify(results, null, 2));
    await context.close();
  }
}

module.exports = runResponsiveSpacingChecks;
