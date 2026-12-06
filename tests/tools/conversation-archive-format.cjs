'use strict';

const assert = require('node:assert/strict');
const { expect } = require('@playwright/test');

// Synthetic export. Keep private conversations and search metadata out of fixtures.
const body = [
  '## Example listings', '',
  '<box gap={3}>', '  <row align="center">',
  '    **Example model** <badge color="success">Selected</badge>', '  </row>',
  '  <title size="lg">$100</title>',
  '  <text>Near <Entity ref="turn1business2" value={turn1business2.name}/></text>',
  '  <AsyncImage query="Example photograph"/>',
  '  <Link url={turn1search3.url.uri} title="Referenced listing"/>',
  '  <Link url={turn1search4.url.uri} title="Unresolved listing"/>',
  '  <Link url="https://example.invalid/dealer" title="Dealer inventory"/>',
  '</box><caption>Exported prices <Cite refs={["turn1search3"]}/></caption>', '',
  'Literal inline code: `<row>**keep**</row>`.', '',
  '```jsx', '<box>**source**</box>', '```'
].join('\r\n');
const sampleChat = {
  id: 'format-fixture', title: 'Format fixture', current_node: 'answer',
  mapping: { answer: { id: 'answer', parent: null, children: [], message: {
    author: { role: 'assistant' }, content: { content_type: 'text', parts: [body] },
    metadata: {
      view_state: { widgets: { map: { points: [{ name: 'Example dealer', refs: [{ turn_index: 1, ref_type: 'business', ref_index: 2 }] }] } } },
      search_result_groups: [{ entries: [
        { ref_id: { turn_index: 1, ref_type: 'search', ref_index: 3 }, title: 'Saved citation', url: 'https://example.invalid/item' },
        { title: 'Other saved source', url: 'https://example.invalid/other' }
      ] }]
    }
  } } }
};

async function checkFormatting(reader) {
  const drawer = reader.locator('#drawerToggle');
  if (await drawer.isVisible() && await drawer.getAttribute('aria-expanded') !== 'true') await drawer.click();
  await reader.locator('#chatsTab').click();
  await reader.locator('#list button.row').filter({ hasText: sampleChat.title }).click();
  const card = reader.locator('#detail [data-anchor="answer"]');
  await expect(card.getByRole('heading', { name: 'Example listings' })).toBeVisible();
  await expect(card.locator('strong', { hasText: 'Example model' })).toBeVisible();
  await expect(card.locator('.rich-badge')).toHaveText('Selected');
  await expect(card.locator('.rich-title')).toHaveText('$100');
  await expect(card.locator('.rich-text')).toHaveText('Near Example dealer');
  await expect(card.getByRole('link', { name: 'Referenced listing' })).toHaveAttribute('href', 'https://example.invalid/item');
  await expect(card.getByRole('link', { name: 'Dealer inventory' })).toHaveAttribute('href', 'https://example.invalid/dealer');
  await expect(card.getByRole('link', { name: 'Unresolved listing' })).toHaveCount(0);
  await expect(card.locator('.richUnavailable', { hasText: 'Unresolved listing' })).toContainText('URL unavailable');
  await expect(card.locator('.rich-caption a')).toHaveText('Saved citation');
  await expect(card.locator('.messageBody img')).toHaveCount(0);
  assert.deepEqual(await card.locator('code').allTextContents(), ['<row>**keep**</row>', '<box>**source**</box>']);
  await card.getByText('Sources saved with this reply (2)').click();
  await expect(card.getByRole('link', { name: 'Other saved source' })).toHaveAttribute('href', 'https://example.invalid/other');
  await card.getByRole('button', { name: 'View original' }).click();
  assert.equal(await card.locator('.originalText').textContent(), body);
  await card.getByRole('button', { name: 'Read formatted' }).click();

  const excerpts = await card.evaluate(() => {
    const literal = 'Example model', leading = 'maxWidth="136px"/>\n    <box gap={2}>\n      **';
    const row = resultRow({ match: 'exact', leading, literal, trailing: '**\n     <title size=', before: true, after: true,
      title: 'Example', sourceKind: 'ChatGPT', key: 'format-fixture', role: 'assistant' }, 0);
    const excerpt = row.querySelector('.excerptText');
    const escaped = document.createElement('div');
    renderMarkdown(escaped, String.raw`\<box>\<row>\*\*Sample\*\*\</row>\</box>`, { rich: true });
    const ordinary = document.createElement('div');
    renderMarkdown(ordinary, '<box>literal</box>', {});
    const description = document.createElement('div'), image = '<box><AsyncImage query="Only in the description"/></box>';
    const start = image.indexOf('description');
    renderMarkdown(description, image, { rich: true, range: { start, end: start + 11, cls: 'hit' } });
    let copied;
    const nestedCode = ['<WritingBlock>', '  ```python', '  def example():', '      return 3', '  ```', '</WritingBlock>'].join('\r\n');
    renderMarkdown(document.createElement('div'), nestedCode, { rich: true, codeActions: (_, source) => {
      copied = source; return document.createElement('span');
    } });
    return [excerpt.textContent, excerpt.querySelector('mark')?.textContent,
      escaped.querySelector('strong')?.textContent, ordinary.textContent, description.querySelector('.rich-box mark')?.textContent, copied];
  });
  assert.equal(excerpts[1], 'Example model');
  assert.doesNotMatch(excerpts[0], /maxWidth|<title|gap=|\*\*/);
  assert.deepEqual(excerpts.slice(2), ['Sample', '<box>literal</box>', 'description', '  def example():\r\n      return 3\r\n']);
}

module.exports = { sampleChat, checkFormatting };
