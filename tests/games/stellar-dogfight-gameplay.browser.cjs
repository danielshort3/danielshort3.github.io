const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const root = path.resolve(__dirname, "../..");
const origin = "http://dogfight.test";
const gamePath = "js/games/stellar-dogfight/";
const html = fs.readFileSync(path.join(root, "pages/games/stellar-dogfight.html"), "utf8");
const shell = html.match(/<main id="main"[\s\S]*?<\/main>/)[0];
const runtime = fs.readFileSync(path.join(root, gamePath, "app.js"), "utf8");

// Keep fast-forwarding and forced random rolls local to this test document.
const fixture = runtime.replace("      init();", `
      window.flight = {
        state, progress, update, render, startMission,
        get player() { return player; },
        get enemies() { return enemies; },
        get bullets() { return bullets; },
        spawn(wave) {
          enemies = [];
          state.wave = wave;
          spawnWave(wave);
        },
        force(value) { random = () => value; },
        updateWaveObjective, buildChoiceEvent,
        isPriorityEnemy, destroyEnemy, getEnemyAttackTelegraph, updateEnemies,
        updateRunRecords, triggerGameOver, setOverlay, showTip, rollUpgrades,
        updateDrill, setPaused, getDailyChallengeInfo
      };
      init();`);

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ hasTouch: true, viewport: { width: 1280, height: 720 } });
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.route("**/*", async (route) => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname === "/") return route.fulfill({
        contentType: "text/html",
        body: `<!doctype html><html><head><style>.visually-hidden,body.is-playing .mission-session-status{display:none}</style><link rel="stylesheet" href="/css/games/stellar-dogfight.css"></head>
          <body class="personal-accordion-page" data-personal-item="stellar-dogfight">${shell}</body></html>`
      });
      if (!/^\/(?:css|img)\/games\/stellar-dogfight[./]/.test(url.pathname)) return route.abort();
      return route.fulfill({ path: path.join(root, url.pathname) });
    });
    await page.goto(origin);
    for (const script of ["data", "audio", "unlocks", "art"]) {
      await page.addScriptTag({ path: path.join(root, gamePath, script + ".js") });
    }
    await page.evaluate(() => {
      const schedule = requestAnimationFrame;
      window.requestAnimationFrame = (fn) => fn.name === "loop" ? 0 : schedule(fn);
    });
    await page.addScriptTag({ content: fixture });
    assert.deepEqual(errors, []);
    page.setDefaultTimeout(4000);
    await page.locator("[data-overlay-action=launch]").click();
    const fullscreen = page.locator("[data-action=fullscreen]");
    await fullscreen.click();
    await page.waitForSelector("[data-action=fullscreen][aria-pressed=true]");
    await fullscreen.click();
    await page.waitForSelector("[data-action=fullscreen][aria-pressed=false]");

    const hunts = await page.evaluate(() => {
      const f = window.flight;
      f.force(0.8);
      return [6, 14].map((wave) => {
        f.spawn(wave);
        const targets = f.enemies.filter(f.isPriorityEnemy);
        const objective = f.state.waveObjective;
        for (const target of targets) f.destroyEnemy(target, f.enemies.indexOf(target));
        f.updateWaveObjective(0.1);
        return [objective.id, targets.length, objective.complete];
      });
    });
    assert.deepEqual(hunts, [["elite-hunt", 2, true], ["elite-hunt", 3, true]]);

    const branches = await page.evaluate(() => {
      const f = window.flight;
      f.force(0.6);
      return ["aggression", "fortify", "prospector"].map((id) => {
        f.enemies.length = 0;
        f.state.wave = 9;
        f.state.choiceEvent = f.buildChoiceEvent(9);
        f.setOverlay("choice-event");
        document.querySelector('[data-choice-id="' + id + '"]').click();
        const boss = f.enemies.find((enemy) => enemy.capital);
        f.updateWaveObjective(40);
        const objective = f.state.waveObjective;
        const before = objective.complete;
        boss.x = f.player.x + 160;
        boss.y = f.player.y;
        boss.broadsideTimer = 0;
        f.updateEnemies(0.02);
        const warning = f.getEnemyAttackTelegraph(boss);
        f.render();
        boss.health = boss.maxHealth * 0.3;
        f.updateEnemies(0.02);
        f.destroyEnemy(boss, f.enemies.indexOf(boss));
        f.updateWaveObjective(0.1);
        return [objective.id, f.state.hazards.length, boss.name, warning.rays?.length || warning.radius,
          boss.phaseIndex, before, objective.complete, f.state.routeBonus.wavesRemaining];
      });
    });
    assert.deepEqual(branches, [
      ["boss", 2, "Helios", 5, 2, false, true, 1],
      ["boss", 0, "Bastion", 180, 2, false, true, 1],
      ["boss", 1, "Vesper", 12, 2, false, true, 1]
    ]);

    const daily = await page.evaluate(() => {
      const f = window.flight;
      f.triggerGameOver();
      f.progress.featureUnlocks.dailySector = true;
      f.progress.settings.gameMode = "daily";
      f.startMission();
      const snapshot = () => {
        f.spawn(8);
        return JSON.stringify([
          f.state.waveObjective, f.enemies.map((e) => [e.id, e.x, e.y, e.elite?.id]),
          f.state.hazards.map((h) => [h.x, h.y, h.radius]), f.rollUpgrades().map((u) => u.id)
        ]);
      };
      const first = snapshot();
      f.force(0.1);
      const second = snapshot();
      f.state.dailyChallenge = { date: "2030-01-01", seed: "alternate" };
      const third = snapshot();
      for (const score of [60, 150, 25]) f.updateRunRecords({ score, wave: 8 });
      f.state.dailyChallenge = f.getDailyChallengeInfo();
      f.updateRunRecords({ score: 90, wave: 8 });
      f.state.score = 50;
      Object.assign(f.state.telemetryRun, { shotsFired: 25, shotsHit: 1 });
      f.triggerGameOver();
      return [first === second, second !== third, f.progress.dailyRuns.map((item) => item.score)];
    });
    assert.deepEqual(daily, [true, true, [90, 150]]);
    assert.match(await page.locator(".daily-best").innerText(), /90/);

    assert.match(await page.locator("[data-role=daily-bests]").textContent(), /150 points/);
    await page.setViewportSize({ width: 390, height: 844 });
    const inventory = () => page.evaluate(() => {
      const p = flight.progress;
      return [p.xp, p.rank, p.totalKills, p.bankedCredits, p.runHistory.length, p.onboarding.flightSeconds, p.achievements];
    });
    const before = await inventory();
    await page.locator("[data-drill=tracking]").click();
    const bar = await page.locator(".touch-action-bar").boundingBox();
    const hud = await page.locator(".arena-hud").boundingBox();
    assert(hud.y + hud.height <= bar.y, "touch buttons clear the HUD");
    const practice = await page.evaluate(() => {
      const f = window.flight;
      f.showTip(null, "Coaching", "A tip");
      f.setPaused(true);
      f.update(0.5);
      const paused = f.state.drill.remaining;
      f.setPaused(false);
      for (let i = 0; i < 3; i += 1) {
        const { x, y } = f.enemies[0];
        f.bullets.push({ x, y, owner: "player", vx: 0, vy: 0, life: 1, radius: 8 });
        f.update(0.01);
        if (i < 2) f.updateDrill(1);
      }
      return [paused, f.state.drill.count, f.state.mode, document.querySelectorAll(".tip-card").length];
    });
    assert.deepEqual(practice, [30, 3, "gameover", 0]);
    await page.locator("[data-drill=tracking]").click();
    await page.evaluate(() => flight.updateDrill(30));
    assert.match(await page.locator(".result-header h3").innerText(), /Time/);
    assert.deepEqual(await inventory(), before);
    await page.locator("[data-overlay-action=reset]").click();
    assert.equal(await page.evaluate(() => flight.state.gameMode), "daily");
    assert.match(await page.locator(".overlay-header p").last().innerText(), /Best today 90/);

    await page.evaluate(() => {
      flight.startMission();
      flight.state.telemetryRun.hazardTicks = 20;
      flight.triggerGameOver();
    });
    await page.locator("[data-drill=escape]").click();
    const escaped = await page.evaluate(() => {
      for (let i = 0; i < 3; i += 1) {
        flight.player.boosting = true;
        flight.player.x += 150;
        flight.updateDrill(0.1);
        if (i < 2) flight.updateDrill(1);
      }
      return flight.state.drill.count;
    });
    assert.equal(escaped, 3);
    assert.deepEqual(errors, []);
    console.log("Stellar Dogfight gameplay checks passed.");
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
