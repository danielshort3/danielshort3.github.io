# Shared website sources

The main site owns the common styles and controls. These files are public. Keep credentials, restricted text, audience data, access rules and deployment configuration in their respective applications.

| Change | Edit | Check |
| --- | --- | --- |
| Typography, focus, motion, spacing, buttons, navigation, footer or dialogs | [Design sources](../shared/design/) | Preserve the existing CSS layers and light theme. Inspect compact and wide pages with keyboard focus. |
| Image viewer structure, styling or interaction | [Project image viewer](../shared/components/) | Open an image, zoom, pan, press Escape and check focus after navigating away and back. |
| Shared navigation, search, drafts, contact or consent behavior | [Behavior sources](../shared/behavior/) | Exercise initial load, page transitions, browser history and a second visit. Verify the same action fires once. |
| Site-specific markup, layout or routing inside a control | [Site adapters](../site-adapters/) | Test the assembled script. Some adapters are JavaScript fragments. |
| Destination or ownership | [File allowlist](../build/shared-files.json) | Coordinate additions with each consumer. Check the [parity validator](../build/verify-quality-parity.cjs) and public build output. |

The allowlist maps every shared source to a generated compatibility file under `css/` or `js/`. These paths keep existing page references, build inputs, testing tools and browser URLs working. For mapped files, make edits in `shared/` or `site-adapters/`. Unlisted files retain their existing owners. Each `/* @site-config:slot */` in a template expands to the corresponding `site-adapters/slot.js` fragment at build preparation time. Adapters can contain site-specific sections, link destinations and controls. Keep the reusable behavior in the template.

## Update a shared feature

1. Start with current `main` on a feature branch. Use Node 22 and install locked dependencies. Change one feature with its focused tests. Choose a higher `MAJOR.MINOR.PATCH` version in [the manifest](../shared/manifest.json) for changed shared bytes. Separate incompatible schema or contract changes from routine updates.
2. Run `npm run shared:sync`. Review every changed file including the SHA-256 entries and generated targets. The command regenerates mirrors and can replace direct edits there. A normal build only verifies the files.
3. Run `npm run shared:verify`, `npm run shared:lint`, `npm run build`, `npm test` and `npm run test:parity`. Verify the built pages. Keep outgoing fingerprinted bundles available for open tabs using the [asset retention helper](../build/issued-navigation-assets.cjs). Review generated references and keep unrelated output out of the change.
4. Commit the sources, adapters, manifest, mirrors, retained assets, intended references and tests together. Use the local release workflow to qualify compatible consumers at this exact revision before opening draft reviews. No consumer credentials or external checkout are needed to build this repository.
5. Review test evidence, retained URLs and visual changes before approving this site's release. Merging to `main` triggers the existing deployment. A consumer can stay on a previously verified revision while its own release is reviewed.

## Verify and recover

The [source verifier](../build/shared-site.cjs) checks the exact file set, expected destinations, compatibility version, checksums and resulting bytes. The deployable site is assembled from the generated site files. The source templates and release tools stay outside the upload.

For an unsuccessful rollout, restore the last reviewed sources and generated references in a revert branch. Keep issued navigation assets available for open tabs. Rebuild, rerun the same checks and review the revert before merging. Publish subsequent corrections under a fresh version.
