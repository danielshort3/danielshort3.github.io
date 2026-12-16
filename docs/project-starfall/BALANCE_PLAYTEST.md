# Starfall balance and playtesting

## What players can try

- **Settings in town** changes one character's difficulty. Veteran is the default for new and legacy heroes. Adventure makes enemies gentler. Ascendant pairs elite traits and adds 25% combat XP and coins. Quest rewards and earned XP stay intact.
- **Skills → Practice** runs a separate level 35 preview with fully ranked moves and suggested shortcuts for any of the twelve classes. Try a stationary or moving target, a pack, or Brambleking. Practice checks how a move works. Its opponent health, free ranks and lack of rewards make its damage readout unsuitable for balance comparisons.
- **Field hunts** alternate a treasure carrier and two ambushers after twelve regular field kills, or eight on Ascendant. These use existing respawn slots. Leaving resets the hunt, and skipping it never blocks a quest. Clear ground allows faster travel after a short run. Approaching a target, attacking, climbing, jumping or entering a slope returns movement to normal.
- **Equipment** shows outcomes before upgrading. Standard upgrades keep the item and its rank. The first five ranks are guaranteed. Five unsuccessful standard attempts at a rank guarantee the next standard attempt. Optional high risk starts at +11, can grant two ranks and can destroy the item. Checkpoints are +5, +10 and +15.
- **Monster Guide** lets a player cycle through missing eligible pieces for a sighted boss. Progress survives target changes. A guaranteed Epic drops by eligible clear 12, a Relic by 20. Players still have to pick up the protected drop.
- **Fracture Ops** offers six weekly routes with the same reward budget. Choose a standard Rift, a contract with a specific objective and hazard, or a boss challenge. Compare records within a class and difficulty. A clean challenge clear can earn the Crown Breaker cosmetic.

Use a normal local character for economic testing. The Worldwright console is opt-in on localhost via `?dev=1` with separate local storage. The normal game removes the old automatic console grant and debug rates on load. These local checks are convenience features for a single-player game. They cannot establish leaderboard integrity.

## Reproduce the comparisons

Use a fixed checkout and a fresh output path per experiment. Run these from the project root in PowerShell. Keep generated reviews outside the repository.

```powershell
npm.cmd run test:starfall:full
npm.cmd run test:starfall:browser
node build/analyze-project-starfall-training.js --starter --seeds=ten --workers=4 --output="$env:TEMP\starfall-fresh.json"
node build/analyze-project-starfall-training.js --maps=ashglassPass,eclipseFrontier --levels=50,90 --supplies=realistic --seeds=ten --warmup=60 --seconds=300 --fps=30 --workers=4 --no-party --output="$env:TEMP\starfall-classes.json"
node build/analyze-project-starfall-training.js --maps=frostfenOutskirts,astralArchive --levels=45,80 --supplies=realistic --seeds=ten --warmup=60 --seconds=300 --fps=30 --workers=4 --no-party --output="$env:TEMP\starfall-other-fields.json"
node build/analyze-project-starfall-training.js --maps=greenrootMeadow --level=1 --classes=fighter,mage,archer --supplies=realistic --seeds=ten --warmup=0 --seconds=360 --fps=30 --workers=3 --no-party --output="$env:TEMP\starfall-opening.json"
node build/analyze-project-starfall-training.js --boss=rimewarden --level=70 --gear=upgraded --supplies=realistic --skill=competent --seeds=ten --seconds=900 --fps=30 --workers=4 --no-party --output="$env:TEMP\starfall-boss.json"
node build/analyze-project-starfall-training.js --boss=clockworkTitan --level=54 --gear=upgraded --supplies=realistic --skill=competent --seeds=41,127,241 --seconds=900 --fps=30 --workers=4 --no-party --output="$env:TEMP\starfall-titan.json"
```

Use the encounter ID in `BOSS_ENCOUNTERS` for other bosses. Compare `beginner`, `competent`, `optimized` and `first-ready` skill use separately. Gear choices are `ordinary`, `upgraded` and `optimized`. Use `--all-parties` to pair solo and companion runs across the roster. Compare assisted runs on leader XP, companion downtime and potion costs. Crediting every companion to the leader would overstate the advantage.

The controller uses real inputs, a fixed level, a legal skill budget, a limited supply budget under `realistic` and deterministic seeds. It does not shop, turn in quests or convert XP into new levels. For a first outing use `--starter`. It keeps the actual starting equipment, ranks and supplies, leaves the two skill points unspent and ends at the first XP threshold or six minutes. The median includes unfinished attempts as slower than the time limit. Standard training spends skill points and supplies a potion budget.

Check the following before reporting a win.

1. Keep map, level, loadout, difficulty, seeds and route identical between comparisons. Check hashes, route coverage, stalled time, invalid coordinates and recovery. Report timeouts, missed contacts and deaths separately.
2. For each eligible class, average XP per minute across ten seeds. Divide by the median class rate on that map at that level, then average the ratios with equal map weight. Investigate a deviation beyond 15% across at least two complete cohorts. Inspect individual maps for specialties and outliers even if the combined ratio passes.
3. Inspect travel over 30% or respawn waiting over 10%. Report median and tails. Count fighting while pursuing an aggroed pack separately from empty travel. Check whether an adjustment changes close control or the time available to respond to a hazard.
4. Use the first XP threshold from spawn for an opening estimate. After warmup, `levelMinutesAtObservedRate` extrapolates the measured XP rate. A five-minute run can exhaust its opening supplies or span several real level-ups. Neither number measures the full campaign.
5. Review earnings after potion replacement, time to a usable upgrade and missing-piece progress. Count optional rewards per hundred kills separately from guaranteed monster materials and direct coin awards.

## Pace and reporting

| Level band | Intended time for a level |
| --- | --- |
| 1–24 | 2–8 minutes, with the first level in 2–4 minutes |
| 25–49 | 8–15 minutes |
| 50–79 | 15–25 minutes |
| 80–100 | 20–35 minutes |

Beyond level 100, evaluate score, tier, build diversity and voluntary retries separately. The current game allows further leveling. The time targets cover the first hundred levels.

The static economy model uses rounded reference rates of 19 kills per minute before level 15, 29 through level 49 and 28 thereafter. They are based on three starting classes in short field runs and full-roster tests in Ashglass Pass and Eclipse Frontier. Combat shares of 65%, 74%, 76% and 80% approximate the four bands. These assumptions keep the XP and drop projections independent of the desired level time. Recheck them after changing layouts, class rotations or supplies. Use the input-driven runs to judge a change.

## Roster comparison

### Field leveling

These are solo Veteran simulations with ordinary gear, competent inputs and limited supplies. Each class ran ten seeds per map, with 60 seconds of warmup and 300 seconds of measurement. Percentages compare each class's mean XP per minute with that map's median class. The four map columns show the new results. Before and after give each map equal weight, using the unrounded rates for each version. The baseline includes the earlier Fighter and Guardian adjustments.

| Class | Frostfen 45 | Ashglass 50 | Astral 80 | Eclipse 90 | Before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fighter | +8.8% | +0.8% | −4.0% | −1.4% | +1.2% | +1.0% |
| Guardian | +14.4% | +11.2% | +14.3% | +13.9% | +13.7% | +13.5% |
| Berserker | +12.4% | +16.4% | +5.0% | +1.4% | +10.6% | +8.8% |
| Duelist | +9.2% | +5.5% | −0.7% | −1.8% | +3.4% | +3.0% |
| Mage | −9.1% | −10.4% | −4.0% | −2.7% | −7.1% | −6.5% |
| Fire Mage | −0.8% | −3.4% | +9.3% | +11.8% | +4.4% | +4.2% |
| Rune Mage | −8.4% | −5.7% | +12.3% | +14.3% | +7.0% | +3.1% |
| Storm Mage | +4.7% | +1.4% | +0.7% | +1.5% | +2.2% | +2.1% |
| Archer | −7.5% | −7.6% | −12.9% | −8.7% | −9.4% | −9.2% |
| Sniper | −18.2% | −0.8% | −15.8% | −10.3% | −12.6% | −11.3% |
| Trapper | −9.3% | −2.9% | +8.7% | +7.9% | +3.8% | +1.1% |
| Beast Archer | +0.8% | +14.4% | −8.0% | −4.3% | +0.8% | +0.7% |

All 480 final field trials covered their planned route with no deaths or invalid coordinates. Median travel was 21.2% of play time and the 90th percentile was 28.1%. Respawn waiting was 0% and 0.24% respectively. The controller flagged some stalled movement in 224 attempts, averaging 1.65 seconds over all trials with a maximum of 17.3 seconds. Rune Mage spent 31.6% of the Astral Archive run traveling on average. Check that route with human players.

All four-map averages fall within the 15% review threshold. The same Guardian runs now compare against slightly different medians. Three map results still warrant attention. Sniper trailed in Frostfen Outskirts and Astral Archive, while Berserker led in Ashglass Pass. Keep measuring how quickly Sniper can engage successive targets compared with a boss. Blood Cleave puts full power on the enemy nearest the center, bosses and elites. Other enemies take 52% of its power at full HP, rising to 72% at half HP or lower.

### Boss encounters

Each cell shows clears per attempt and the median successful clear time in seconds. The level 70 Rimewarden comparison used ten matched seeds per class. The level 54 Clockwork Titan check used three independent seeds per class. Both used upgraded gear, no companions, realistic supplies and a 900-second limit. A dash means there were no successful clears. Compare clear counts first because a fast median can hide failed attempts.

| Class | Rimewarden before | Rimewarden after | Titan before | Titan after |
| --- | ---: | ---: | ---: | ---: |
| Fighter | 8/10 (711 s) | 9/10 (560 s) | 2/3 (877 s) | 2/3 (774 s) |
| Guardian | 10/10 (270 s) | 10/10 (270 s) | 3/3 (496 s) | 3/3 (496 s) |
| Berserker | 10/10 (605 s) | 10/10 (501 s) | 0/3 (—) | 2/3 (863 s) |
| Duelist | 10/10 (338 s) | 10/10 (338 s) | 3/3 (522 s) | 3/3 (522 s) |
| Mage | 3/10 (759 s) | 10/10 (565 s) | 0/3 (—) | 3/3 (686 s) |
| Fire Mage | 9/10 (608 s) | 10/10 (473 s) | 0/3 (—) | 2/3 (890 s) |
| Rune Mage | 10/10 (212 s) | 10/10 (336 s) | 3/3 (552 s) | 3/3 (667 s) |
| Storm Mage | 0/10 (—) | 10/10 (529 s) | 0/3 (—) | 3/3 (641 s) |
| Archer | 7/10 (656 s) | 10/10 (379 s) | 2/3 (749 s) | 3/3 (557 s) |
| Sniper | 10/10 (234 s) | 10/10 (260 s) | 3/3 (295 s) | 3/3 (458 s) |
| Trapper | 4/10 (676 s) | 10/10 (330 s) | 0/3 (—) | 3/3 (730 s) |
| Beast Archer | 6/10 (624 s) | 10/10 (317 s) | 3/3 (381 s) | 3/3 (381 s) |

Rimewarden went from 87 clears, 12 deaths and 21 timeouts to 119 clears and one Fighter timeout. Clockwork Titan went from 19 to 33 clears, with three remaining timeouts split between Fighter, Berserker and Fire Mage. All attempts made contact. Successful Rimewarden fights had a median of 7.1 minutes after tuning. Sniper, Guardian, Beast Archer, Trapper, Rune Mage and Duelist still cleared in under six minutes at the median. For Titan, check recovery time and boss positioning over more seeds before increasing damage. These tests measure one automated solo rotation and gear budget. They cannot establish player skill, party balance or long-term engagement.

To reproduce the four-map comparison, run the two field commands above and combine their `runs` arrays using `summarizeTrainingRuns` followed by `summarizeClassBalance` from the training harness. The final comparison reuses unchanged classes' results and replaces the Berserker rows after testing its low-HP sweep separately. No comparison changes the controller, XP table or boss health.

## Class mechanics to verify

Use Skills → Practice to compare stationary, moving, group and boss targets. The boss preview uses encounter bonuses and resists ordinary knockback. For each class, check what happens when setup succeeds, when it misses and when the player changes targets.

| Class | What to try | What should happen |
| --- | --- | --- |
| Fighter | Chain Heavy Strike three times on the same boss. | The third and subsequent hits gain 25% of base power while the combo lasts. A four-second gap resets it. |
| Guardian | Absorb a hit and center Retaliation Wave on one enemy. | A shield builds Impact under pressure. The center gets full power and the rest of the pack still staggers. |
| Berserker | Aim Blood Cleave into a pack, then build Rage against a boss. | The nearest target gets the strongest hit even if it spawned last. Low HP still increases damage. Up to 100 Rage strengthens Cleave against bosses without spending it. |
| Duelist | Finish a regular foe with Quick Cut, then switch targets. | Carry at most two Tempo for two seconds. A miss breaks the chain. Momentum Burst still consumes it. |
| Mage | Cast Spell Mark before Magic Bolt. | The bolt gets 20% extra power against a marked target, or 40% and 3 MP back on a marked boss. |
| Fire Mage | Vent into empty space, then send Fireball into an already burning boss. | A missed vent keeps Heat. Contact spends up to 25 once across the group. Fireball rewards keeping the boss burning. |
| Rune Mage | Layer two Glyphs and Grand Inscription, then let the stronger field expire. | Only the current cast can refund its cooldown. The weaker pulse cannot prolong the stronger vulnerability. Rune Mark still explodes, with more splash power on surrounding foes than on the original target. |
| Storm Mage | Compare a lone marked boss with a chain through a pack. | A single-target Chain Bolt concentrates power on the boss and returns 3 MP if marked. Jumps keep their falloff. The bonus arc from Energy Release cannot earn the single-target bonus. |
| Archer | Follow Marked Shot with Quick Shot, including while airborne. | Quick Shot gets 20% more power on a marked target. Both damage lines still share one shot. |
| Sniper | Land Aimed Shot from at least 320 units, then expose a weak point. | Precision grants 35% extra power on ordinary targets and 12% on elites and bosses. A weak point replaces the generic boss bonus. The two finishers still consume it. |
| Trapper | Arm a trap under Tactical Field and detonate at 40 Preparation. | Tactical Field contributes its damage stat once. Manual detonation gains more from Preparation against bosses. Passive entry limits and charge costs remain. |
| Beast Archer | Keep Companion Strike on one boss, then switch to an unmarked target. | Repeated hits maintain Bond and recovery. Tall bosses are easier to track without a separate damage multiplier. |

Rimewarden exposed an aiming problem shared by the bow classes. In one Beast Archer timeout only 10 of 328 Companion Strikes fired from 100–199 units away and 50–100 units below its aim point connected. Arrows now allow up to 24 extra vertical units for steering toward a tall encounter boss. The actual projectile still has to touch the sprite. Other enemies keep their existing steering range.

## Guardian comparison before the roster pass

The Veteran comparison used ten seeds per class on each of two maps, ordinary gear, competent inputs, limited supplies and no companions. Each run used 60 seconds of warmup and 300 measured seconds. The table shows XP per minute relative to the map's median class. The final column weights each map equally and uses unrounded rates.

| Class | Ashglass Pass, level 50 | Eclipse Frontier, level 90 | Combined |
| --- | ---: | ---: | ---: |
| Fighter | −0.3% | −1.4% | −0.9% |
| Mage | −9.9% | −3.6% | −6.7% |
| Archer | −5.5% | −12.0% | −8.8% |
| Guardian | +10.1% | +13.8% | +12.0% |
| Berserker | +12.8% | +5.5% | +9.1% |
| Duelist | +7.8% | −5.2% | +1.3% |
| Fire Mage | −4.4% | +11.7% | +3.7% |
| Rune Mage | −4.9% | +24.0% | +9.5% |
| Storm Mage | +0.3% | +1.4% | +0.9% |
| Sniper | −4.7% | −14.0% | −9.3% |
| Trapper | +0.8% | +10.3% | +5.5% |
| Beast Archer | +13.2% | −4.3% | +4.4% |

All 240 runs visited all planned platforms. No deaths or invalid coordinates were recorded. The controller flagged some stalled movement in 79 runs, averaging 0.41 seconds per Ashglass run and 1.69 seconds per Eclipse run across all attempts. Travel medians were 21% and 20%. Median extrapolated level times were 21.3 and 28.5 minutes.

### Guardian counters

Before tuning, Guardian led the median by 13.1% at level 50 and 23.6% at level 90, or 18.4% with equal map weights. A rank 20 Shield Bash generated 66 Stored Impact before stat bonuses, more than the 45 that Retaliation Wave could spend. Both Wave and Verdict dealt full damage to every enemy in the blast. Limiting Bash generation alone left the level 90 lead at 22.3%.

Bash now builds 10 plus half its rank per hit, up to 20 before bonuses. Impact Guard and shield absorption keep their full gains. Aim the center of Wave or Verdict at a priority target. The closest enemy to the center, bosses and elites take full power. Other enemies take half power with unchanged armor crack, stagger and knockback. The reduction applies before defense and damage rolls. Shield strength, boss break, cooldowns, hit areas and XP rewards are unchanged.

At level 90, Bash supplied 53.4% of net Impact gained, down from 76.2%. The meter was full for 50.7% of measured frames, down from 71.8%. A shield was active for 98.3% of frames, previously 97.9%. To repeat these diagnostics, measure the actual change in the meter across successful Bash gains after the resource cap and sample the shield and meter after each measured frame. Run each seed in a fresh process.

The two additional fields put Guardian 14.6% above the median in Frostfen Outskirts at level 45 and 16.2% above in Astral Archive at level 80. Their average of 15.4% warrants another look, especially in Astral Archive. An earlier baseline attempt there stalled for 19.5 seconds, so use the final comparison against peers. All four final cohorts met the route criteria. Across 480 runs, the four equally weighted fields put Guardian 13.7% above the median. A further cut to Bash damage against regular enemies moved the four-map result to 12.9% and the additional fields to 15.3%. We kept Bash damage intact.

In ten matched level 70 Rimewarden fights per version with upgraded gear, Guardian won all 20 without a death. The median clear went from 265.8 to 270.1 seconds. Check more bosses and party play before drawing conclusions about every encounter.

### Reaching level 2 on Starfall Verge

Before the Guardian adjustment, disabling the opening low pass gave identical results in all 80 matched level 50 and 90 runs for Fighter, Guardian, Berserker and Duelist.

The previous test controller considered an enemy within 90 vertical pixels of the hero's center reachable. A melee hit requires the actors' feet to be within 38 pixels of each other and the swing to intersect the enemy silhouette. In ten six-minute Fighter runs, the selected target was a Rift Lantern for 3,530 of 3,982 missed swings. Repeatedly swinging below a flying enemy used MP and left the Fighter exposed.

Training now uses the engine's vertical check and jumps for elevated flyers. With the same supplies and skill investment as the earlier comparison, that input correction alone moved the Fighter median from 280 to 137 seconds. The in-game change is local to Starfall Verge. Rift Lanterns come down into melee reach when approached, preserving their speed limit, hovering motion and stationary windup and recovery. Neither class damage nor XP payouts changed.

The following comparison uses fresh characters and ten matching seeds per class. The controller and loadouts are identical across columns. The times measure field combat and travel from entry to 508 XP. They exclude the opening quest reward.

| Class | Previous flight pattern | Close-range low pass |
| --- | ---: | ---: |
| Fighter | 147 s | 138 s |
| Mage | 140 s | 140 s |
| Archer | 170 s | 150 s |

All 30 fresh characters reached the threshold without a death after the change. A second set of 30 using `--seeds=41,127,241,311,499,653,701,823,911,991` also finished without deaths. The medians were 137 seconds for Fighter, 142 for Mage and 141 for Archer. In normal play, the timing of the first quest turn-in will also affect the result.

### Moving to Thornpath Thicket

Thornpath Thicket used to place level 12 Briar Stags along the first level 5 route. At level 6, the three base classes lost 25 lives across 30 fixed-level runs. Limiting regular enemies to one level above the player, subject to the map minimum, reduced this to 8 deaths in 30 matched runs. Each class had ten seeds, 60 seconds of warmup and 300 seconds of measurement. All 30 completed the planned route, with median travel of 29%. Check this transition in the human study, especially with limited healing.

## Two-week human study

This protocol still needs participants. Recruit 12 volunteers, with four starting on each base class. Include new and experienced players, keyboard users and touch users. Let everyone choose their preferred difficulty. Avoid asking participants to maintain a streak or offering rewards for returning.

- **First session** — Observe 15–30 minutes without coaching. Time first contact, first level, first skill choice, first useful equipment change and first challenge. Aim for a meaningful skill choice by five minutes, equipment by 5–10 minutes and a challenge by 10–15 minutes. Ask what dealt damage, what their meter enables and what they expect to try next.
- **Follow-up** — Let players return voluntarily. Record first advancement against a 90–150 minute active-play target. Ask whether players can explain their class loop, failed boss mechanics and upgrade risk. Check desire to try another class, build or route. Review actual next-day and seven-day returns as counts with denominators.
- **Second week** — Compare voluntary boss replays, optional challenge choices, return reasons, frustration and abandoned goals. Ask what became repetitive. Record device, experience and class in aggregate. Keep observations separate from simulations.
- **Decision** — Reproduce blockers, accidental losses and unreadable attacks first. Change one pacing, reward or combat variable at a time. Rerun the matching scenarios and observe the affected class again before expanding content. Twelve players can expose problems but cannot establish population retention or precise win rates.

A character save stores first milestone times in active seconds under `state.playtest.first`. Local developer sessions, practice and performance probes are excluded. Saves from before this feature start with a returning-player flag. The existing site consent gate controls optional `game_milestone` events. The game sends a milestone, class, outcome or difficulty and coarse level and duration buckets. It adds no player name, save identifier, inventory or chat. A resource spend only establishes that the meter was used. Verify intentional combos by observation. Use consented study notes for recurring visits, useful gear changes and motivation, which first-event counts alone cannot establish.
