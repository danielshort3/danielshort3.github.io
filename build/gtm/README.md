# Google Tag Manager activity container

`GTM-MX6DNH8L-activity.json` is the importable source of truth for the site's GTM web container.

It contains one initial Google tag, one configuration update and 17 GA4 event tags. All use the existing destination `G-0VL37MQ62P`. The site loads only this container, through the consent bundle. Leave the private tracker, Resume Suite and generated AI digests untagged.

Regenerate the import file after changing `generate-activity-container.js`:

```powershell
node build/gtm/generate-activity-container.js
node tests/site/gtm-container.test.js
```

## Review an unpublished release

1. Run `npm run build`, `npm run test:analytics`, and `npm run test:recovery`. The analytics tests check each built document, route resolution, consent, event fields and the generated container.
2. Run `npm run test:analytics:smoke` with Playwright installed. This optional test downloads the two public Google scripts. A loopback browser intercepts collection and mocks contact delivery. It checks the currently published container, so changes waiting in a workspace require separate testing.
3. Start a fresh GTM workspace from the live version and compare the export against it. **Merge** preserves renamed items. Keeping **Content & Contributions** alongside **Content** would double-count scroll and expansion events. Use **Overwrite** only in an isolated draft after verifying every difference. Preserve unrelated changes and leave the default workspace alone.
4. Preview the workspace in Tag Assistant on an isolated local QA origin with `?analytics_debug=1`. Check denial before loading, analytics-only grant, withdrawal and regrant. Check all four consent signals, a single initial view, forward and Back views, the current page on automatic events, and numeric Web Vitals. Respect browser privacy signals throughout.
5. Review the site diff, GTM workspace and GA4 edits together before publishing. After approval, apply stream protections first, then release the website and container. Run `npm run test:analytics:smoke -- --require-web-vital` against the updated public scripts. Check live coverage and GA4 diagnostics separately. Keep the previous site release and GTM version available for rollback.

## Privacy and event routing

- Do not send contact-form contents, names, email addresses, chatbot prompts or answers, search terms, uploaded filenames, saved-session contents, or free-form error messages.
- Keep event values to curated IDs, enums, booleans, counts, and low-cardinality buckets.
- Let the initial Google tag own page-load views, and Enhanced Measurement own outbound clicks, file downloads, form submissions, and engagement time. The custom container owns completed client-side route changes, semantic directory depth, project/resource selection, resume intent, and tool outcomes.
- `virtual_page_view` routes through **Virtual Page View** as the GA4 event `page_view`. Its separate event settings use `page_location`, `page_title`, `page_referrer`, `page_id`, and `audience`, without carrying previous activity fields into the page view. The site supplies the completed route's URL/title and preceding page URL together in the same data-layer event; it must not emit this event for initial page load, same-page changes, or failed navigation.
- The initial Google tag also reads `page_id` and `audience` from the site's synchronous context push so the first page view has the same reporting dimensions.
- The site sets sanitized page URLs before startup and on completed routes. Entry URLs keep standard UTM attributes and recognized audience variants. External entry referrers retain only their origin. The [configuration update](https://developers.google.com/analytics/devguides/collection/ga4/measure-spa-gtm) uses `update=true` and priority 10 to refresh automatic events before the virtual view. `analytics_regranted` refreshes the same fields without sending an event or replaying missed views.
- Denial and withdrawal set the GA4 opt-out flag. Consent precedes even connection hints. Advertising signals require both choices, and browser privacy signals can restrict the saved choices further. Do not add direct tags, fallback pixels or unconditional preconnects.
- `directory_depth_reached` routes through **Directory Behavior**, `tool_run_error` through **Tool Activation**, and `game_milestone` through **Game Activation**.

## QA traffic

- For [DebugView](https://support.google.com/analytics/answer/7201382?hl=en), use a fresh tab with `?analytics_debug=1` and grant Analytics only. A numeric Tag Assistant `gtm_debug` parameter on the production domain also selects developer mode. GTM passes `debug_mode=true` without setting `traffic_type`. Keep the [developer exclusion](https://support.google.com/analytics/answer/13296662?hl=en) active so tests stay out of ordinary reports. Check for a new device, one initial page view, and a known interaction. Leave filters and browser privacy controls in place.
- For internal QA, use `?utm_source=qa`. This also sets `traffic_type=internal` and takes precedence over other flags on that URL. The internal exclusion can discard those events before DebugView. Each mode persists in the current tab when session storage is available. Open a clean URL with `?analytics_debug=0` to reset it. Preview and local hosts stay off unless explicitly enabled with the site debug flag or QA campaign.
- Ordinary traffic explicitly clears both data-layer keys with JavaScript `undefined`; the data-layer variables have no default. Do not send `false` or the string `'undefined'` for `debug_mode`: [Google requires omitting this parameter to disable debug mode](https://support.google.com/analytics/answer/7201382?hl=en).
- The site must provide complete page context on every `virtual_page_view` and clear absent per-event fields. GTM's data model persists values between pushes, so omitting a previously populated key would retain its old value.
- Configure GA4 data filters separately to exclude developer/internal traffic from ordinary reports. Marking traffic does not activate a reporting filter by itself. Consent is still required before collection.

## Separate GA4 settings

Review these stream and property settings with an Analytics Admin or Editor. Importing a GTM container leaves them unchanged.

1. In **Enhanced Measurement**, disable **Site Search** so raw `q` values are not collected as `view_search_results` terms.
2. In **Page Views → Show advanced settings**, keep browser page-load tracking enabled and disable page changes based on browser history events. The site emits `virtual_page_view` after a successful client-side route change, so history tracking would duplicate those views and count incidental `replaceState` changes. See [Google's single-page application guidance](https://developers.google.com/analytics/devguides/collection/ga4/single-page-applications).
3. Enable [email and URL query redaction](https://support.google.com/analytics/answer/13544947?hl=en) for `q`, `code`, `state`, `session`, `cfg`, `povcfg`, `s`, `job`, `resume`, `link`, `placement`, `batch`, and `returnTo`. Automatic fields such as `form_destination` and `link_url` can use a different URL from the sanitized page location. Keep standard UTM attribution available.
4. Keep developer and internal traffic exclusions in place. Preserve `generate_lead` for confirmed contact delivery only. The server acknowledges filled spam traps without forwarding them. The client must suppress the success event for those submissions.
5. In [Tag Assistant](https://developers.google.com/tag-platform/security/guides/consent-debugging), check that all four signals start denied before GTM loads. Analytics-only consent grants only `analytics_storage`. Advertising requires a separate opt-in and analytics consent. Withdrawing analytics denies all four. [GA4 consent notifications](https://support.google.com/analytics/answer/14275483?hl=en) can take 48–72 hours to refresh. Never broaden consent to clear a diagnostic.

## Web Vitals

The consent-gated `web_vital` event carries `metric_name` (LCP, INP, CLS), numeric `metric_value`, `metric_rating`, `page_path`, `page_id` and `audience`. LCP and INP use milliseconds. CLS is unitless. The site freezes the document entry context and excludes DOM attribution, queries, account identifiers and tool contents from metric fields. Withdrawal suppresses further document metrics until the next document with consent.

Use event-scoped dimensions for `metric_name` and `metric_rating`, and a standard numeric metric for `metric_value`. Tag Assistant shows `page_path` as Page Path (`dp`). Check the [built-in path dimension](https://support.google.com/analytics/table/13948007?hl=en-GB) against the entry route after navigation before relying on it in reports. Use the existing `page_id` for entry-page grouping. Compute the 75th percentile separately per metric and page from the latest report per visit. Never combine CLS with millisecond measurements.
