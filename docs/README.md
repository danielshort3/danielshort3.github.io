# Docs

Design guides, audits, and plans. This site ships as static HTML — files in
`docs/` are **not** published (see `build/copy-to-public.js`); they exist for
developers, designers, and future contributors.

Start with the [Repository map](REPOSITORY_MAP.md) to find the source files, generators, and checks for a website or Android change. It distinguishes authored code from generated output and links to the deeper guides below.

## Top-level audits & plans

| File | What it is |
|---|---|
| [Website functional audit prompt](website-functional-audit-prompt.md) | Reusable instructions for testing visitor tasks and prioritizing improvements |
| `project-starfall-balance-optimization-audit.md` | Starfall combat/balance audit |
| `project-starfall-class-skill-system-audit.md` | Class & skill design audit |
| `project-starfall-code-organization-plan.md` | Running log of the code-organization effort |
| `project-starfall-map-optimization-audit.md` | Map/level optimization audit |
| `project-starfall-map-optimization-implementation.md` | Implementation notes for the map work |
| `project-starfall-monster-book-blueprint.md` | Monster book feature blueprint |
| `project-starfall-ui-visual-iteration-audit.md` | UI/visual iteration audit |
| `aws-data-migrations.md` | AWS/backfill data-migration notes |
| `tool-icon-generation-prompts.md` | Icon generation prompts |
| `visual-style.md` | Shared glyph, illustration, and icon-well conventions |
| `brand-guide.md` | Brand PDF source ownership, current standards, and regeneration workflow |
| `tools-audit-and-hardening-plan-2026-07-11.md` | Tools account audit & hardening plan |
| `tools-local-sign-in.md` | Local Cognito callbacks and tools sign-in setup |

## Project subdirectories

| Directory | Contents |
|---|---|
| `project-starfall/` | Core Starfall design guides + GDD + map contact sheets (see its `README.md`) |
| `project-starfall-concepts/` | Fractured-Frontier concept art & gameplay notes |
| `project-starfall-item-visuals/` | Item visual identity audit + template (see its `README.md`) |
| `research/` | Resume/industry best-practice research |
