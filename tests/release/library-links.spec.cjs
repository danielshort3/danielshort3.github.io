'use strict';
const { test, expect, ready, settle } = require('./fixtures.cjs');

for (const width of [390, 1440]) {
  test(`game cards launch without external fonts at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    // The shared release fixture rejects third-party requests. Use in-site
    // navigation because direct document loads tolerate failed stylesheets.
    await ready(page, '/games');
    for (const game of ['roulette', 'stellar-dogfight']) {
      await page.locator(`.home-library__card[href$="games/${game}"]:visible`).first().click();
      await expect(page).toHaveURL(`/games/${game}`);
      await settle(page);
      if (game === 'roulette') {
        await page.locator('[data-chip="25"]').click();
        await page.locator('[data-bet-id="straight-8"]').click();
        await expect(page.locator('#roulette-total-bet')).toHaveText('$25');
      } else {
        const menu = page.locator('[data-action="command-menu"][aria-controls="command-menu"]');
        await menu.click();
        await expect(menu).toHaveAttribute('aria-expanded', 'true');
        await page.keyboard.press('Escape');
        await expect(menu).toHaveAttribute('aria-expanded', 'false');
      }
      await page.goBack();
      await expect(page).toHaveURL('/games');
      await settle(page);
    }
  });
}

test('Probability Engine exposes the reel lock group only after the skill unlocks', async ({ page }) => {
  await ready(page, '/games/probability-engine');
  const locks = page.getByRole('group', { name: 'Reel lock controls' });
  await expect(page.locator('#lock-row')).toBeHidden();
  await expect(locks).toHaveCount(0);
  await page.addInitScript(() => {
    localStorage.setItem('probability-engine-save-v1', JSON.stringify({ skillTree: { symbolLocking: true } }));
  });
  await page.reload();
  const first = locks.getByRole('button', { name: 'Col 1 Unlocked' });
  await first.click();
  await locks.getByRole('button', { name: 'Col 1 Locked' }).click();
  await expect(first).toBeVisible();
});

async function expectSharedTiles(cards, width, label) {
  await expect(cards.first()).toBeVisible();
  const mismatches = await cards.evaluateAll((links, { expectedWidth, compactTools }) => links.filter(link => {
    const tile = link.getBoundingClientRect();
    const headline = link.querySelector('.home-library__headline').getBoundingClientRect();
    const summary = link.querySelector('.home-library__summary');
    const description = summary?.getBoundingClientRect();
    // Compact directory rows grow to fit the headline/icon and wrapped summary.
    // Allow 12px padding and a 1px border on each side, plus a 6px row gap.
    const expectedHeight = compactTools
      ? Math.max(112, Math.max(44, headline.height) + (description?.height || 0) + 32)
      : 168;
    return Math.abs(tile.width - expectedWidth) > 1 || Math.abs(tile.height - expectedHeight) > 1 ||
      (description && (description.top < headline.bottom - 1 || description.left >= headline.left ||
        description.bottom > tile.bottom || summary.scrollHeight > summary.clientHeight + 1));
  }).map(link => link.getAttribute('href')), {
    expectedWidth: width === 1440 ? 330 : width - 48,
    compactTools: label === '/tools' && width <= 680
  });
  expect(mismatches, `${label} uses correctly sized tiles with full descriptions below the headline`).toEqual([]);
}

async function expectUndecoratedCards(cards, label) {
  const decorated = await cards.evaluateAll((links) => links.flatMap((link) => {
    // An underline on the anchor propagates through its inline descendants, so
    // checking only the title/description's own computed style misses the bug.
    const nodes = [link, ...link.querySelectorAll('.home-library__copy, .home-library__copy *')];
    return nodes.filter((node) => getComputedStyle(node).textDecorationLine !== 'none')
      .map((node) => ({ href: link.getAttribute('href'), element: node.tagName,
        className: node.className, decoration: getComputedStyle(node).textDecorationLine }));
  }));
  expect(decorated, `${label}: card text must not inherit prose-link underlines`).toEqual([]);
}

test.describe('server-rendered directories', () => {
  test.use({ javaScriptEnabled: false });
  test('all three directories retain their responsive tile sizes without JavaScript', async ({ page }) => {
    for (const width of [1440, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      for (const route of ['/portfolio', '/tools', '/games']) {
        await page.goto(route);
        await expect.poll(() => page.evaluate(() => document.fonts.status)).toBe('loaded');
        await expectSharedTiles(page.locator('[data-catalog-tiles] a:visible'), width, route);
      }
    }
  });
});

for (const width of [1440, 390, 320]) {
  test(`library cards retain clean text and keyboard navigation at ${width}px`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 900 });
    for (const route of ['/portfolio', '/tools', '/games']) {
      await ready(page, route);
      expect(new URL(page.url()).pathname).toBe(route);
      const library = page.locator('main .home-library:visible');
      await expect(library.locator('h1')).toBeVisible();
      const cards = library.locator('a.home-library__card:visible');
      await expectSharedTiles(cards, width, route);
      const first = cards.first();
      await expect(first).toBeVisible();
      expect(await cards.count()).toBeGreaterThan(0);
      await page.mouse.move(0, 0);
      await expectUndecoratedCards(cards, `${route} default`);
      await first.hover();
      await expectUndecoratedCards(cards, `${route} hover`);
      await page.mouse.move(0, 0);
      // Establish keyboard modality before programmatically selecting the card.
      await page.keyboard.press('Tab');
      await first.focus();
      await expect(first).toBeFocused();
      expect(await first.evaluate((node) => node.matches(':focus-visible'))).toBe(true);
      await expectUndecoratedCards(cards, `${route} keyboard focus`);
      const outline = await first.evaluate((node) => {
        const style = getComputedStyle(node);
        return { width: parseFloat(style.outlineWidth), style: style.outlineStyle };
      });
      expect(outline.width, `${route}: preserve the visible focus indicator`).toBeGreaterThanOrEqual(2);
      expect(outline.style).not.toBe('none');
      await info.attach(`library-${route.slice(1)}-${width}-keyboard-focus`, {
        body: await page.screenshot({ fullPage: false }), contentType: 'image/png'
      });
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow, `${route}: no horizontal overflow`).toBeLessThanOrEqual(1);

      // Probes use the real page styles; the fix must not remove the normal
      // underline affordance from prose links outside the card component.
      await page.evaluate(() => {
        const prose = document.createElement('section');
        prose.id = 'library-prose-link-probes';
        prose.innerHTML = '<p><a data-prose-link="paragraph" href="#paragraph">Paragraph link</a></p>' +
          '<ul><li><a data-prose-link="list" href="#list">List link</a></li></ul>';
        document.body.append(prose);
      });
      for (const kind of ['paragraph', 'list']) {
        await expect(page.locator(`#library-prose-link-probes [data-prose-link="${kind}"]`))
          .toHaveCSS('text-decoration-line', 'underline');
      }
      await page.locator('#library-prose-link-probes').evaluate((node) => node.remove());

      if (route === '/portfolio') {
        const destination = new URL(await first.getAttribute('href'), page.url());
        expect(destination.origin).toBe(new URL(page.url()).origin);
        await first.focus();
        await page.keyboard.press('Enter');
        await expect.poll(() => new URL(page.url()).pathname).toBe(destination.pathname);
        await settle(page);
        await expect(page.locator('main#main')).toBeVisible();
      }
    }
  });

  test(`overview and library entries use responsive tile sizes at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    for (const category of ['projects', 'tools', 'games']) {
      await ready(page, `/#${category}`);
      const panel = page.locator(`[data-home-accordion-item="${category}"]`);
      await expectSharedTiles(panel.locator('.home-accordion__card:visible'), width, category);
      // A pointer left over the new grid starts a card prefetch just as the
      // next category replaces the document. Keep this geometry check focused
      // on the two layouts, with the normal keyboard navigation path.
      await page.mouse.move(0, 0);
      await panel.getByRole('link', { name: `Browse all ${category}` }).press('Enter');
      await settle(page);
      await expectSharedTiles(page.locator('.home-library__card:visible'), width, new URL(page.url()).pathname);
    }
  });
}
