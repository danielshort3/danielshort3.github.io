'use strict';

const fs = require('node:fs');
const path = require('node:path');

const dailyCountsFile = path.join(__dirname, '../../demos/data/prompt-themes-daily.json');
const dayMilliseconds = 86400000;
const formatCount = new Intl.NumberFormat('en-US').format;

function countPeriod(data, themeIndex, start, end) {
  const first = (Date.parse(start) - Date.parse(data.start)) / dayMilliseconds;
  const last = (Date.parse(end) - Date.parse(data.start)) / dayMilliseconds;
  if (!Number.isInteger(first) || !Number.isInteger(last) || first < 0 || last >= data.days.length || first > last) {
    throw new Error(`Prompt story dates fall outside the daily counts: ${start} through ${end}`);
  }

  let matches = 0;
  let total = 0;
  for (let index = first; index <= last; index += 1) {
    for (const [theme, , allCount] of data.days[index]) {
      total += allCount;
      if (theme === themeIndex) matches += allCount;
    }
  }
  if (!total) throw new Error(`The prompt story has no prompts for ${start} through ${end}`);
  return { matches, total, share: 100 * matches / total };
}

function dateLabel(isoDay, includeYear = false) {
  return new Date(isoDay).toLocaleDateString('en-US', {
    month: 'long', day: 'numeric', timeZone: 'UTC', ...(includeYear ? { year: 'numeric' } : {})
  });
}

function annualChart(annual) {
  const ceiling = Math.max(5, Math.ceil(Math.max(...annual.map(({ share }) => share)) / 5) * 5);
  const points = annual.map(({ year, share, matches, total }, index) => ({
    year, share, matches, total,
    x: (100 * index / (annual.length - 1)).toFixed(2),
    y: (100 * share / ceiling).toFixed(2)
  }));
  const grid = [];
  for (let tick = 0; tick <= ceiling; tick += 10) {
    grid.push(`<span class="prompt-story-chart__tick" style="bottom:${100 * tick / ceiling}%"><span>${tick}%</span></span>`);
  }

  return `<figure class="prompt-story-chart">
    <figcaption>Share of prompts</figcaption>
    <div class="prompt-story-chart__plot">
      <div aria-hidden="true">${grid.join('')}</div>
      <div class="prompt-story-chart__series">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <polyline fill="none" stroke="currentColor" stroke-width="3" vector-effect="non-scaling-stroke" points="${points.map(({ x, y }) => `${x},${(100 - y).toFixed(2)}`).join(' ')}"></polyline>
        </svg>
        <ol class="prompt-story-chart__points" role="list">
          ${points.map(({ year, share, matches, total, x, y }) => `<li style="--point-x:${x}%;--point-y:${y}%">
            <span class="prompt-story-chart__year">${year}</span>
            <strong class="prompt-story-chart__share">${share.toFixed(1)}%</strong><span class="visually-hidden">, ${formatCount(matches)} of ${formatCount(total)} prompts</span>
          </li>`).join('\n          ')}
        </ol>
      </div>
    </div>
    <p class="prompt-story-chart__period">Jan 1–Nov 30 each year · All matches</p>
  </figure>`;
}

function renderPromptThemesStory(project, { escapeHtml, resourcesHtml }) {
  const data = JSON.parse(fs.readFileSync(dailyCountsFile, 'utf8'));
  const selection = new URL(project.embed.url, 'https://www.danielshort.me').searchParams;
  const day = selection.get('day');
  const themeIndex = data.themes.findIndex(({ slug }) => slug === selection.get('theme'));
  if (themeIndex < 0 || data.version !== 1) throw new Error('Invalid prompt story theme or daily count format.');
  const theme = escapeHtml(data.themes[themeIndex].name);
  const years = project.promptStory.years;
  if (years.length < 2 || !years.every(Number.isInteger)) throw new Error('The prompt story requires at least two comparison years.');
  const annual = years.map((year) => ({
    year, ...countPeriod(data, themeIndex, `${year}-01-01`, `${year}-11-30`)
  }));
  const first = annual[0];
  const last = annual[annual.length - 1];
  const selected = countPeriod(data, themeIndex, day, day);
  const weekStart = new Date(Date.parse(day) - 6 * dayMilliseconds).toISOString().slice(0, 10);
  const week = countPeriod(data, themeIndex, weekStart, day);

  return `<div class="prompt-story">
    <section class="prompt-story-lead" aria-labelledby="prompt-story-finding">
      <div class="prompt-story-copy">
        <p class="prompt-story-theme">${theme}</p>
        <h2 id="prompt-story-finding">${escapeHtml(project.results[0])}</h2>
        <p>In January–November ${first.year}, ${formatCount(first.matches)} of ${formatCount(first.total)} prompts matched this theme. In the same months of ${last.year}, ${formatCount(last.matches)} of ${formatCount(last.total)} did.</p>
      </div>
      ${annualChart(annual)}
    </section>
    <section class="prompt-story-day" aria-labelledby="prompt-story-day-title">
      <img src="${escapeHtml(project.promptStory.thumbnail)}" width="336" height="200" alt="" loading="lazy" decoding="async">
      <div>
        <h2 id="prompt-story-day-title">A day inside the trend</h2>
        <p>The time-lapse opens on ${dateLabel(day, true)}, when ${formatCount(selected.matches)} of ${formatCount(selected.total)} prompts matched this theme. Across the seven days from ${dateLabel(weekStart)} through ${dateLabel(day)}, the share was ${formatCount(week.matches)} of ${formatCount(week.total)} prompts (${week.share.toFixed(1)}%).</p>
      </div>
    </section>
    <section class="prompt-story-method project-resources--flat" id="links" aria-labelledby="prompt-story-method-title">
      <details>
        <summary id="prompt-story-method-title">How I grouped the prompts</summary>
        <div class="prompt-story-method__body">
          <p>${project.actions.map(escapeHtml).join(' ')}</p>
          <p><strong>All matches</strong> includes every theme assignment. <strong>Strong matches</strong> keeps assignments with clear support from similar prompts.</p>
          <table id="prompt-story-counts">
            <caption>${theme}, January 1–November 30 each year</caption>
            <thead><tr><th scope="col">Year</th><th scope="col">Theme prompts</th><th scope="col">All prompts</th><th scope="col">Share</th></tr></thead>
            <tbody>
              ${annual.map(({ year, matches, total, share }) => `<tr><th scope="row">${year}</th><td>${formatCount(matches)}</td><td>${formatCount(total)}</td><td>${share.toFixed(1)}%</td></tr>`).join('\n              ')}
            </tbody>
          </table>
          <p>Figures come from Daniel Short’s daily aggregate counts for <cite>Prompt Themes Over Time</cite>.</p>
          ${resourcesHtml}
        </div>
      </details>
    </section>
  </div>`;
}

module.exports = { renderPromptThemesStory };
