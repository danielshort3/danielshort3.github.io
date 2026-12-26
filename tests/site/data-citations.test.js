'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const project = JSON.parse(fs.readFileSync(path.join(root, 'content/projects/covidAnalysis.json'), 'utf8'));
const dataset = project.resources.find((resource) => resource.type === 'data');
const notebook = project.resources.find((resource) => resource.url.endsWith('/covid_analysis.ipynb'));
const revision = notebook.url.match(/\/blob\/([0-9a-f]{40})\//)[1];

// HHS and Data.gov removed the dataset. The project keeps the copy the analysis used.
assert.equal(dataset.url, `https://github.com/danielshort3/Covid-Analysis/tree/${revision}/data`);
for (const file of ['pages/portfolio/covidAnalysis.html', 'js/portfolio/projects-data.js']) {
  const text = fs.readFileSync(path.join(root, file), 'utf8');
  assert(text.includes(dataset.url), `${file}: links to the saved hospital data`);
  assert.doesNotMatch(text, /catalog\.data\.gov|(?:datahub\.hhs|healthdata)\.gov/, `${file}: has no link to the removed dataset`);
}

console.log('Data citation checks passed.');
