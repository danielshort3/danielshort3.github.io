'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const key = 'demos/data/prompt-themes-daily.json';
const publicNames = {
  'data-analysis': 'Data analysis & visualization',
  'machine-learning': 'Machine learning & language models',
  tourism: 'Tourism & regional research',
  careers: 'Careers & applications',
  programming: 'Programming & websites',
  marketing: 'Marketing & audiences',
  writing: 'Writing & workplace communication',
  games: 'Game development & puzzles',
  art: 'Art & graphic design',
  computers: 'Computers & AI tools',
  'everyday-life': 'Everyday life & conversation',
  music: 'Music & notation'
};

function verifyAggregateCounts() {
  const source = fs.readFileSync(path.join(root, key));
  const published = fs.readFileSync(path.join(root, 'public', key));
  assert.ok(published.equals(source), 'The deployed asset must be the validated aggregate file');
  const data = JSON.parse(source);
  assert.deepEqual(Object.keys(data).sort(), ['days', 'end', 'grid', 'start', 'themes', 'version']);
  assert.equal(data.version, 1);
  assert.deepEqual([data.start, data.end, data.grid], ['2022-12-10', '2026-12-03', [24, 24]]);
  assert.deepEqual(data.themes.map(theme => theme.slug).sort(), Object.keys(publicNames).sort());
  for (const theme of data.themes) {
    assert.deepEqual(Object.keys(theme).sort(), ['color', 'name', 'slug']);
    assert.equal(theme.name, publicNames[theme.slug]);
    assert.match(theme.color, /^#[a-f0-9]{6}$/);
  }

  const dayMs = 86400000;
  assert.equal(data.days.length, 1 + (Date.parse(data.end) - Date.parse(data.start)) / dayMs);
  const tourism = data.themes.findIndex(theme => theme.slug === 'tourism');
  const cells = new Map();
  let all = 0, strong = 0, emptyDays = 0;
  const days = data.days.map(entries => {
    let total = 0, selected = 0, strongTotal = 0, strongSelected = 0;
    const unique = new Set();
    assert.ok(Array.isArray(entries));
    for (const entry of entries) {
      // Day and theme are carried by indices; only integer grid cells and counts may follow.
      assert.ok(Array.isArray(entry) && entry.length === 4 && entry.every(Number.isSafeInteger));
      const [family, cell, count, high] = entry;
      assert.ok(family >= 0 && family < data.themes.length && cell >= 0 && cell < 24 * 24);
      assert.ok(count > 0 && high >= 0 && high <= count);
      const group = family * 24 * 24 + cell;
      assert.ok(!unique.has(group), 'One count per day, theme and map cell');
      unique.add(group);
      cells.set(group, (cells.get(group) || 0) + count);
      total += count;
      strongTotal += high;
      if (family === tourism) {
        selected += count;
        strongSelected += high;
      }
    }
    if (!total) emptyDays++;
    all += total;
    strong += strongTotal;
    return [selected, total, strongSelected, strongTotal];
  });
  assert.ok([...cells.values()].every(n => n >= 5), 'Sparse locations must pool into established theme cells');
  assert.deepEqual([all, strong, emptyDays], [37787, 21435, 130]);

  const offset = date => (Date.parse(date) - Date.parse(data.start)) / dayMs;
  function sum(start, end) {
    return days.slice(offset(start), offset(end) + 1).reduce((total, day) => total.map((n, i) => n + day[i]), [0, 0, 0, 0]);
  }
  assert.deepEqual(days[offset('2026-05-04')], [35, 65, 22, 34]);
  assert.deepEqual(sum('2026-04-28', '2026-05-04'), [80, 197, 45, 88]);
  assert.deepEqual([2023, 2024, 2025, 2026].map(y => sum(y + '-01-01', y + '-11-30')),
    [[27, 7883, 8, 4934], [817, 11576, 393, 6776], [1256, 9420, 609, 5341], [1297, 5680, 583, 2685]]);
}

function verifyFindingPage(html) {
  const cta = 'href="/prompt-themes-demo?day=2026-05-04&amp;theme=tourism"';
  assert.ok(html.includes(cta), 'Primary action opens the matching date and theme');
  assert.equal((html.match(/>Explore this theme<\/(?:span|a)>/g) || []).length, 1);
  assert.ok(html.indexOf('Tourism grew to nearly a quarter of my prompts.') < html.indexOf('A day inside the trend'));
  for (const landmark of ['Tourism grew to nearly a quarter of my prompts.', 'A day inside the trend', 'prompt-story-method', 'id="prompt-story-counts"']) {
    assert.ok(html.includes(landmark), 'Finding page must include ' + landmark);
  }
  for (const value of ['0.3%', '7.1%', '13.3%', '22.8%', '7,883', '11,576', '9,420', '5,680', 'May 4, 2026']) {
    assert.ok(html.includes(value), 'Missing comparison evidence ' + value);
  }
  assert.doesNotMatch(html, /<(?:iframe|script|link)\b[^>]*(?:\/demos\/prompt-themes-demo\.html|\/demos\/data\/prompt-themes-daily\.json)/);
}

module.exports = { verifyAggregateCounts, verifyFindingPage };
