# Project Starfall improvement review

Play and inspect the current Project Starfall build. Create a prioritized improvement plan that answers three questions.

1. What makes Starfall worth playing, and what should we protect?
2. Where do players lose control, understanding, interest, or progress?
3. Which change should we try first, and what result would justify keeping it?

Plan only. Write or update `docs/project-starfall/GAME_IMPROVEMENT_PLAN.md`. Leave game code, assets, design contracts, real saves, and deployments untouched. If file access is read-only, return the complete plan in chat.

## Establish the baseline

Read `AGENTS.md`, `docs/REPOSITORY_MAP.md`, and `docs/project-starfall/README.md`. Check `git status --short`. Record the revision, relevant local changes, test conditions, and any previous plan. Consult §0 and the design pillars in `project_starfall_gdd_v0_5.md`, the class, item and map guides, and `BALANCE_PLAYTEST.md` under `docs/project-starfall/`.

Verify what players can actually reach against `pages/games/project-starfall.html`, `js/games/project-starfall/`, and `tests/project-starfall/`. Flag discrepancies. Separate the local single-player experience and simulated allies from longer-term multiplayer ambitions. Treat earlier audits as leads to recheck.

Use an isolated local copy that includes current source changes for builds and tests. From its root, run `npm.cmd run dev -- --port 4173` and open `/games/project-starfall` with disposable browser storage. The dev server builds the site and can rewrite tracked outputs.

## Follow the player through the game

1. **Start fresh.** Try Fighter, Mage and Archer. Follow the game's own cues from Starfall Crossing to Starfall Verge. Defeat three Glassbacks, collect loot, claim First Expedition, spend a skill point, equip an upgrade and find the next destination. Record delays, wrong turns, satisfying moments and choices that feel automatic. Compare first-session milestones with the playtest guide.
2. **Develop a character.** Follow a build through Thornpath Thicket, a dungeon, defeat and recovery, class trials, advancement and specialization. Compare the nine advanced branches for distinct decisions, resource use, mobility and viable builds. Try solo and companion play across difficulty settings.
3. **Test the reasons to return.** Pursue a specific boss drop, weigh standard and high-risk upgrades, try Fracture Ops and revisit an alternate character. Reload mid-goal and check what persists. Can a returning player explain their next goal, its reward and a different strategy worth trying?
4. **Repeat decisive moments.** Compare keyboard and touch, desktop and narrow screens, Pixi and Canvas. Reproduce the most consequential findings under a second condition. Use isolated developer scenarios for hard-to-reach states and label them. Use ordinary play for pacing and economy claims.

## Review every system

Build a coverage table from the current game. For each area, record what works, the strongest improvement opportunity, evidence and gaps. Include systems discovered during play. Mark areas that already work well.

| Area | What to examine |
| --- | --- |
| Core play | Movement, jumping, ladders, camera, responsiveness, attack commitment, hit detection, enemy behavior, boss tells, counterplay and recovery |
| World and story | Setting, character voice, NPCs, quest variety, exploration rewards, navigation, platform routes, spawn safety, enemy density, travel and downtime |
| Progression and replay | Class identity, skills, builds, difficulty spikes, party roles, mastery, achievements, optional challenges, endgame variety and repetition |
| Rewards and economy | Loot utility, drop protection, gear comparisons, upgrade odds and loss warnings, currency sources and costs, shops, pets, cards, storage and daily incentives |
| Interface and access | Onboarding, HUD clutter, inventory, menus, prompts, key rebinding, focus, readability, non-color cues, motion, sound controls and touch reach |
| Art, motion and audio | Silhouettes, equipment fit, scenery depth, icon recognition, animation weight, effects, music, cue timing, repetition and clarity during crowded fights |
| Reliability and engineering | Startup and retry, frame pacing, memory, asset loading, browser compatibility, save migration and recovery, privacy, maintainability, content tools and regression tests |

Before visual review, read “Confirmed Art Direction and References” and “Combat Visual Language v1” in `docs/project-starfall/ASSET_GENERATION_GUIDE.md`, then `asset-sources/project-starfall/prompts/README.md`. Preserve the clean illustrated style, compact identities, anatomy-specific motion, functional colors and symbols, separate actor and FX layers, and existing export contracts. Inspect a melee strike, an area attack and an Oracle heal at gameplay scale. Compare the warning, visible contact, sound and actual health change. Use Alt+F3 to check collision geometry.

## Challenge the findings

Run `npm.cmd run test:starfall:full` and `npm.cmd run test:starfall:browser` after the build. Use focused checks and matched, seeded training runs from `BALANCE_PLAYTEST.md` to investigate outliers. Keep loadouts, routes, difficulty and seeds comparable. Report sample sizes, failures and timeouts. Distinguish observed play, code inspection, simulation, automated checks and human feedback. Practice damage cannot establish balance. Simulation time cannot establish browser frame rate or player enjoyment.

For each major finding, test a competing explanation. If a Fighter levels slowly, check target reach, travel and healing costs before proposing a damage increase. Look for interactions across systems and identify which other players could be hurt by a fix. If blocked, continue elsewhere and record the exact missing check.

## Deliver a plan someone can act on

- **Open with the recommendation.** Name the most important change, why it comes first, and the strengths to preserve. Summarize the three highest-impact opportunities.
- **Show the evidence.** Include the coverage table, tested scenarios, commands and results. Tag unverified ideas as hypotheses. Give each a practical way to test it with players.
- **Rank the work.** Give each item a stable ID, player problem, reproduction or evidence, likely cause, proposed change, affected source paths, impact, confidence, effort, dependencies, risks and a testable acceptance criterion. Prioritize lost progress, blockers and unfair outcomes. Explain tradeoffs. Include opportunities to simplify or remove friction.
- **Sequence the work into Now, Next and Later.** Keep the first iteration small enough to evaluate independently. Specify its baseline, proposed target, smallest useful change, regression checks, playtest questions and criteria to keep, revise or revert it. Separate larger experiments and future product decisions.
- **On repeat runs**, recheck previous priorities, record regressions and verified improvements, preserve IDs and merge duplicates. Explain what changed in the ranking. End with the next scenario to play and the decision it will inform. Stop before implementation.
