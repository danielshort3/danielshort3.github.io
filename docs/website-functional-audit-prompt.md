# Functional audit of Daniel Short’s website

Audit [www.danielshort.me](https://www.danielshort.me/) and the available checkout of `danielshort3/danielshort3.github.io`. Act as a senior product engineer and usability evaluator. Perform the audit now and return a prioritized report. Leave the site, repository, accounts, and deployment unchanged.

Answer three questions for the person maintaining this site.

1. Where can a visitor get stuck, lose work, receive an incorrect result, or misunderstand what happened?
2. Which tasks succeed but take avoidable effort, especially on a phone or with a keyboard?
3. What should I change first, what should I preserve, and how will I know the change helped?

Focus on the personal website. Include appearance, copy, search visibility, and infrastructure when they affect a task. Respect the shared light-only design and the individual visual styles of games and demos. Follow website handoffs to their intended destinations. Exclude internal reviews of the native Android app, extension, and separate sites.

## Establish what you can verify

- Record the audit date, URLs, tested revision, local changes, browsers, devices, and available evidence. Label production, local build, mocked behavior, and source inspection separately. Establish deployment parity only with evidence. If a surface is unavailable, continue with the others and explain the resulting gaps.
- With repository access, read `AGENTS.md`, `docs/REPOSITORY_MAP.md`, `docs/RELEASE_QUALITY.md`, `tests/README.md`, and `package.json` first. Check `git status --short`. Use the current catalogs, visibility flags, `vercel.json`, navigation, and sitemap to identify intended routes. Trace issues to authored content, generators, or runtime code. Avoid proposing patches to generated HTML, bundles, or `public/`.
- Use a fresh browser profile and synthetic data. Limit production checks to ordinary, low-volume public browsing. Use isolated local fixtures for submissions, login, saving, uploads, inference, recordings, and failure simulation. Do not send real messages, trigger paid jobs, change live records, capture personal media, or access private workspaces. Redact sensitive evidence.
- Build and run checks in a disposable copy preserving the source revision under review, without personal credentials or environment files. The build can rewrite tracked files. Keep evidence outside the working tree and leave baselines unchanged.

## Set the evaluation criteria

Verify guidance on the audit date. Cite the relevant section and link beside each standards-based finding. Distinguish a published requirement, a documented site promise, a usability heuristic, and an improvement hypothesis. If you cannot verify a source, flag that limitation. Use these starting points.

| Question | Guidance |
|---|---|
| Can someone complete the entire task accessibly? | Evaluate [WCAG 2.2 Levels A and AA](https://www.w3.org/TR/WCAG22/), including applicable exceptions. Use [W3C evaluation methodology](https://www.w3.org/WAI/test-evaluate/conformance/wcag-em/) to choose representative pages and complete processes. |
| Do controls and forms behave predictably? | Consult the [ARIA Authoring Practices Guide](https://www.w3.org/WAI/ARIA/apg/) for interaction patterns and [WAI form notifications](https://www.w3.org/WAI/tutorials/forms/notifications/) for errors and confirmation. |
| Could a successful task be easier? | Apply [Nielsen’s usability heuristics](https://www.nngroup.com/articles/ten-usability-heuristics/) and [GOV.UK task benchmarking guidance](https://www.gov.uk/service-manual/measuring-success/usability-benchmarking-a-website-or-whole-service). Treat expert observations as hypotheses about users until tested with people. |
| Can people rely on the feature in their browser? | Check the specific API’s compatibility and permission requirements in MDN, starting with [Baseline](https://developer.mozilla.org/en-US/docs/Glossary/Baseline/Compatibility). Verify behavior on available devices. |
| Is the site responsive and stable? | Consult [Core Web Vitals](https://web.dev/articles/vitals) and [lab versus field measurements](https://web.dev/articles/lab-and-field-data-differences). |
| Do visitors control their data? | Compare actual behavior with the site’s [privacy disclosures](https://www.danielshort.me/privacy) and [W3C Privacy Principles](https://www.w3.org/TR/privacy-principles/). Keep legal conclusions out of scope. |

## Test real tasks

Start from a visitor’s goal before consulting implementation details for the solution. For each task record the entry point, expected outcome, steps, observed result, and proof. Verify the resulting text, file, saved state, destination, or recovery. For the most important tasks, count actions, wrong turns, repeated entries, and waits. Compare the same task across entry points or devices. Keep automated timings separate from human task times.

Inventory the current public routes. Check every public directory entry and primary internal destination for a useful page, correct identity, and working next action. Exercise one meaningful task in each public tool. Deep-test the journeys below on desktop and mobile, sampling different project, demo, and game types. Adapt examples to the current site. Report counts and specific omissions if coverage is partial.

### 1. Find something useful

- From a first visit to `/`, work out who Daniel is, find an example of his work, and reach a contact option. Then try “I need to tag campaign links” via site search and `/solutions` without entering the tool’s name. Where a public link leads to a restricted feature, check whether the visitor gets advance notice and a useful next step.
- Exercise the initially closed homepage, all five sections, mobile Explore navigation, breadcrumbs, footer, and `/sitemap`. Projects and Games can expand inline. “View all tools” should reach `/tools`. Check switching, closing, rapid taps, and remembered position.
- Search by exact title, partial term, visitor vocabulary, and a term with no matches. Try keyboard selection, clearing, revising, and Back. Check direct entry, reload, Forward, new tabs, anchors, legacy aliases, and a missing page. Verify the URL, title, active section, focus, and scroll position stay consistent.

### 2. Evaluate a project and try its demo

- Open a case study from `/portfolio`. Identify its outcome, inspect supporting evidence, launch the demo, and return. Compare the embedded desktop and standalone mobile paths where offered. Check nested scrolling, resizing, loading, exit, and direct links.
- Exercise a drawing or model demo with local fixtures. Simulate slow startup, cancellation, a late response, and retry. Verify an old result cannot replace a newer one.
- In Ask Daniel, use a fixture to ask about delivery tips. Follow the linked project and check whether it supports the answer. Test a question with no supporting source. Check what remains useful when a Tableau embed is blocked. Distinguish fixture behavior from live answer quality.

### 3. Produce a result worth keeping

- In Text Compare, compare identical drafts, then change one word and one line. Verify the highlighted differences, copy behavior, repeated edits, and recovery after reload. If sharing is offered, check what the link contains and what a fresh profile can restore.
- In `/tools/nbsp-cleaner`, enter `A\u00A0B\u202FC café` with the two escapes converted to actual Unicode characters. With defaults, expect two hard spaces replaced, `A B C café` copied exactly, and zero replacements on a second pass.
- In Word Frequency Analyzer, check `river canyon river` against hand counts, then exclude “river” and verify the updated results. For the Oxford comma and point-of-view checkers, compare a clear example with an ambiguous one. Check whether the explanation helps someone decide what to change.
- Build a campaign URL from a link with an existing query and fragment. Verify the encoded values and any exported rows independently. Export a static QR code for `https://example.org/a?x=1&y=2#part` and decode it locally without visiting it. Compare the full string.
- For image tools, reopen a synthetic output and check the promised dimensions, format, and transparency where applicable. For Screen Recorder, test denied permission, cancellation, unsupported browsers, and stopping a synthetic capture. Confirm a successful recording plays and capture ends.
- Across tools, vary empty, invalid, Unicode, and safely bounded large inputs. Check reset, paste, copy denial, repeat runs, interrupted work, and stale output. Compare what users are told runs locally with actual requests and storage.

### 4. Return to saved work

Test guest draft restore and discard. With isolated account fixtures, sign in, produce a result, change settings, save, reopen from Recent sessions, and check the inputs, output, summary, and metadata. Test an expired session, failed save, two tabs, sign-out, and switching test accounts. Confirm errors are visible and work stays with the correct user. Check that password fields, sensitive QR previews, and raw files stay out of ordinary session snapshots. Respect intentionally restricted tools.

### 5. Contact Daniel and manage privacy

Compare the homepage or project contact dialog with inline `/contact`. Check labels, autofill, required fields, invalid email, keyboard submission, close and reopen, and draft recovery. With intercepted local requests, simulate rejection, timeout, double submit, explicit retry, and confirmed success. Inspect request counts. Verify the draft survives failure and clears only after confirmation or deliberate discard.

From fresh profiles, try no choice, rejection, acceptance, and withdrawal of analytics consent. Revisit and navigate between sections. Inspect attempted requests and storage before and after each choice. Verify that essential tasks still work when optional tracking is off and that analytics excludes contact text, search terms, tool inputs, and files.

### 6. Play, pause, and leave

From `/games`, try a quick game, a simulation, and a game with saved progress. Verify first meaningful input, touch and keyboard controls where supported, rotation, pause or backgrounding, return, restart, and exit. Check that progress survives as promised in a disposable profile and that input, audio, and scrolling return to normal on exit.

## Look for failures that a normal run misses

- **Devices and access.** Cover Chromium, Firefox, and WebKit where available. Include a desktop, a phone at 390 CSS pixels wide, reflow at 320 CSS pixels, and short landscape. Try touch, keyboard only, the on-screen keyboard, 200% text size, 400% browser zoom, forced colors, and normal and reduced motion. Label emulation and real-device runs separately.
- **Interaction.** Check skip links, names and roles, reading order, contrast, visible unobscured focus, target size and spacing, alternatives to dragging, dialog containment and focus return, and announcements for errors, loading, and results. Use the manual screen-reader checklist when equipped. Never infer full conformance from automated checks.
- **Reliability.** Repeat high-value tasks with delayed scripts, offline and reconnect, unavailable storage, a blocked dependency, and local error responses. Inspect failed requests and console errors in context. Test cold and warm visits and service-worker upgrades with an older tab open. Check that the basic directories remain usable without JavaScript.
- **Performance.** Measure meaningful waits such as opening search, producing a comparison, and reaching an interactive demo. Record device, network, cache state, runs, and variability. For sufficient field data, report the 75th percentile separately for mobile and desktop, with the time window and page or origin scope. Recheck the [good thresholds](https://web.dev/articles/vitals) of LCP ≤ 2.5 s, INP ≤ 200 ms, and CLS ≤ 0.1. Report Lighthouse medians separately. Never use lab TBT as field INP.

## Use the existing checks

Confirm current commands in the manifest. On Windows use `npm.cmd` in place of `npm`. Run the applicable checks from the isolated repository root. Record commands, outcomes, skips, and blockers. Continue independent checks after failures.

| Purpose | Commands |
|---|---|
| Build, generated output, and routes | `npm run build`, `npm run test:parity`, `npm run test:seo`, `npm run test:legacy-routes` |
| Browser, recovery, and consent | `npm run test:browser`, `npm run test:recovery`, `npm run test:analytics` |
| Cross-browser accessibility and layout | `npm run test:release`, `npm run test:geometry` |
| Performance and additional coverage | `npm run performance:lab`, focused checks from the repository map, and `npm test` where practical |

Use the clean-route server in `tests/release/server.cjs` for local exploration. Apply request isolation separately as in `tests/release/fixtures.cjs`. Starting the server alone does not mock services. Check the current release configuration for blocked service workers, reduced motion, mocked providers, and platform-specific skips. Exercise these gaps separately where safe. A simulated rejection can verify recovery without proving that the live service accepts requests.

## Return a report I can act on

1. **What matters most.** Lead with up to five changes in recommended order. Name the affected task, evidence, impact, and why each deserves attention. Identify tested strengths worth protecting.
2. **Coverage.** Give a compact table by journey with route, environment, browser or device, account state, result, and evidence. Distinguish passed, failed, blocked, and untested. Give tested versus discovered counts by surface. Separate environment failures from product defects.
3. **Confirmed findings.** Reproduce failures in a fresh state and report how often intermittent issues occurred. Group symptoms by root cause. For each, give an ID, severity, confidence, affected audience, exact route and preconditions, numbered reproduction steps, expected versus actual result, and concise redacted proof. Include the applicable criterion or product promise, likely source path and line when known, smallest practical fix, tradeoffs, effort (S/M/L), and a repeatable acceptance test. Mark inferred causes explicitly.
4. **Opportunities even where tasks pass.** Show the current path and a simpler proposed path. Identify a step, wait, mistake, or uncertainty it would remove. Explain the cost, measurable success criterion, and how to validate it with a test or user study. Separate unverified risks and missing evidence from observed friction. Do not invent traffic, conversion gains, or user opinions.
5. **Implementation order.** Group findings into Now, Next, and Later by impact, reach, recoverability, evidence, effort, and dependencies. Prefer shared fixes that help multiple journeys. Finish with the first change to make, the regression check to add, and any remaining manual verification.

Use **critical** for confirmed data loss, unintended disclosure, or widespread inability to complete a core task, **high** for a blocked important journey with no reasonable workaround for an affected group, **medium** for significant recoverable friction, and **low** for minor inconvenience. Keep severity independent of effort. If no issue is confirmed in an area, say what passed and what remains unknown. Do not pad the report or implement changes.
