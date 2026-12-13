'use strict';

// The measured button edges are in CSS pixels. Show the same bottom slice in both views.
function phone(gap, label) {
  return `<figure>
    <svg viewBox="0 0 320 160" aria-hidden="true" focusable="false" width="320" height="160">
      <rect width="320" height="160" fill="#f3f7fc"/>
      <g transform="translate(0 -${gap})">
        <rect x="51" y="0" width="218" height="108" rx="10" fill="#12243d"/>
        <text x="160" y="65" text-anchor="middle" fill="#fff" font-size="16">Draw here</text>
        <rect x="78" y="116" width="164" height="44" rx="8" fill="#005fed"/>
        <text x="160" y="143" text-anchor="middle" fill="#fff" font-size="15" font-weight="700">Rate digit</text>
      </g>
      <path d="M0 152H320" stroke="#9f3600" stroke-width="2" stroke-dasharray="5 4"/>
      <path d="M0 159H320" stroke="#091f3b" stroke-width="2"/>
    </svg>
    <figcaption>${label} · ${gap} px below the button</figcaption>
  </figure>`;
}

function mobileLayoutExample() {
  const source = 'https://github.com/danielshort3/danielshort3.github.io/';
  return `<section class="layout-example" aria-labelledby="phone-comparison">
    <h2 id="phone-comparison">What changed on a small phone?</h2>
    <p>These diagrams show the bottom 160 pixels of the same 320 × 740 screen. The dashed line marks the 8-pixel clearance I test for.</p>
    <div class="layout-example__pair">
      ${phone(3, 'Before')}
      ${phone(26, 'After')}
    </div>
    <p>“Draw a digit to compare the model’s ten scores” fits in two lines instead of three. The pad and button move up together.</p>
    <a href="${source}commit/4f06c7a10ea9443894336a3abe0ccaa887082513">See the copy change</a> ·
    <a href="${source}blob/218225a0b3df9fff2238866ae9d1a2e89256e33d/tests/site/drawing-working-room.browser.cjs#L94-L96">Inspect the browser test</a>
  </section>`;
}

module.exports = { mobileLayoutExample };
