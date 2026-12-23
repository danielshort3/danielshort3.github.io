"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");
const game = read("pages/games/stormbreak.html")
  .split("<!-- personal-accordion-content:start -->")[1].split("<!-- personal-accordion-content:end -->")[0];
const key = "stormbreak-idle-olympus:v1";
const oldSave = {
  schemaVersion: 1, autoAttack: false, gold: 876, ambrosia: 2, level: 40, xp: 21, hp: 35,
  activeZone: "temple", zoneWaves: { temple: 5, cyclops: 3, elysium: 2 },
  upgrades: { lightning: 40, aegis: 1, harvest: 4 }, totalEnemiesDefeated: 160
};

async function openGame(browser, save) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 860 }, reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.setDefaultTimeout(5000);
  await page.clock.install({ time: new Date("2026-01-01T00:00:00Z") });
  await page.clock.pauseAt(new Date("2026-01-01T00:00:05Z"));
  await page.addInitScript(({ key, save }) => {
    Math.random = () => 0.5;
    if (!localStorage.getItem(key)) localStorage.setItem(key, JSON.stringify({ ...save, savedAt: Date.now() }));
  }, { key, save });
  await page.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.hostname !== "stormbreak.test") return route.abort();
    if (/^\/img\/games\/stormbreak\/[a-z-]+\.(webp|png)$/.test(url.pathname)) {
      return route.fulfill({ path: path.join(root, url.pathname) });
    }
    if (["/js/games/stormbreak/app.js", "/css/games/stormbreak.css", "/css/fonts/Inter-Latin.woff2",
      "/css/components/page-masthead.css"].includes(url.pathname)) {
      return route.fulfill({ path: path.join(root, url.pathname) });
    }
    if (url.pathname !== "/") return route.abort();
    return route.fulfill({
      contentType: "text/html",
      body: `<!doctype html><html><head>
        <link rel="stylesheet" href="/css/components/page-masthead.css">
        <link rel="stylesheet" href="/css/games/stormbreak.css">
        </head>
        <body class="stormbreak-page personal-accordion-page" data-personal-item="stormbreak" data-audience="personal">
        <div class="site-frame">${game}</div><script src="/js/games/stormbreak/app.js"></script></body></html>`
    });
  });
  const ready = async () => {
    await page.locator("[data-stormbreak-root].is-ready").waitFor();
    await page.clock.runFor(48);
  };
  await page.goto("http://stormbreak.test/");
  await ready();
  return {
    page, errors,
    state: () => page.evaluate(() => window.StormbreakGame.getState()),
    stored: () => page.evaluate((name) => JSON.parse(localStorage.getItem(name)), key),
    reload: async () => { await page.reload(); await ready(); },
    action: (name) => page.locator('[data-action="' + name + '"]'),
    blessing: (name) => page.locator('[data-blessing="' + name + '"]')
  };
}

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    const { page, errors, state, stored, reload, action, blessing } = await openGame(browser, oldSave);
    const initial = await state();
    assert.deepEqual(initial.zoneWaves, oldSave.zoneWaves);
    assert.deepEqual(initial.upgrades, oldSave.upgrades);
    assert.equal(initial.gold, oldSave.gold);
    assert.equal(initial.ambrosia, 2);
    assert.deepEqual(initial.blessings, []);
    assert.equal(initial.enemy.boss, true);
    assert.equal(initial.enemiesInWave, 1);
    assert.equal(await page.locator('[data-bind="objective"]').textContent(), "Defeat " + initial.enemy.name);
    await page.locator(".sb-blessings summary").click();
    await blessing("immortality").click();
    assert.equal((await state()).blessing, "immortality");
    assert.equal((await state()).ambrosia, 1);
    assert.equal(await blessing("immortality").getAttribute("aria-pressed"), "true");
    assert(await blessing("immortality").isDisabled());
    await blessing("thunderstorm").click();
    assert.equal((await state()).ambrosia, 0);
    assert(await blessing("divine").isDisabled());
    assert.equal((await state()).blessing, "immortality");
    assert.equal((await state()).nextBlessing, "thunderstorm");
    await blessing("thunderstorm").click();
    assert.equal((await state()).nextBlessing, "");
    await blessing("thunderstorm").click();
    assert.equal((await stored()).nextBlessing, "thunderstorm");
    await reload();
    assert.equal((await state()).ambrosia, 0);
    assert.equal((await state()).blessing, "immortality");
    assert.equal((await state()).nextBlessing, "thunderstorm");
    await page.locator('[data-ability="storm"]').click();
    const victory = await state();
    assert.equal(victory.wave, 6);
    assert.equal(victory.hp, 55, "Immortality heals for the completed wave before switching");
    assert.equal(victory.ambrosia, 1);
    assert.equal(victory.blessing, "thunderstorm");
    assert.equal(victory.nextBlessing, "");
    assert.equal(victory.defeatedThisWave, 0);
    assert.equal((await stored()).zoneWaves.temple, 6);
    assert.equal((await stored()).blessing, "thunderstorm");
    await page.clock.runFor(120);
    await page.locator('[data-ability="bolt"]').click();
    assert.equal((await state()).defeatedThisWave, 2, "Thunderstorm carries excess damage to just one extra enemy");

    await reload();
    assert.equal((await state()).wave, 6);
    assert.equal((await state()).blessing, "thunderstorm");
    assert.deepEqual((await state()).blessings.sort(), ["immortality", "thunderstorm"]);
    await action("fullscreen").click();
    await page.locator('[data-action="fullscreen"][aria-pressed="true"]').waitFor();
    await action("fullscreen").click();
    await page.locator('[data-action="fullscreen"][aria-pressed="false"]').waitFor();
    await page.setViewportSize({ width: 390, height: 844 });
    await page.evaluate(() => { document.querySelector("[data-stormbreak-root]").requestFullscreen = undefined; });
    await action("fullscreen").click();
    await page.locator(".sb-theater[open]").waitFor();
    await page.keyboard.press("Escape");
    await page.locator(".sb-theater").waitFor({ state: "detached" });
    assert.equal((await state()).blessing, "thunderstorm");
    await action("reset").click();
    await action("cancel-reset").click();
    assert.equal((await state()).wave, 6);
    await action("reset").click();
    await action("confirm-reset").click();
    await reload();
    const reset = await state();
    assert.equal(reset.wave, 1);
    assert.equal(reset.gold, 0);
    assert.equal(reset.ambrosia, 0);
    assert.deepEqual(reset.blessings, []);
    assert.equal(reset.blessing, "");
    assert.equal(reset.nextBlessing, "");
    assert.deepEqual(errors, []);

    const shield = await openGame(browser, {
      ...oldSave, activeZone: "cyclops", blessing: "divine", blessings: ["divine", "unknown"], nextBlessing: "immortality"
    });
    const guardian = await shield.state();
    assert.deepEqual(guardian.blessings, ["divine"]);
    assert.equal(guardian.nextBlessing, "");
    assert.equal(guardian.enemy.name, "Obsidian Gargoyle");
    await shield.page.locator('[data-ability="aegis"]').click();
    await shield.page.clock.runFor(1400);
    assert((await shield.state()).enemy.hp < guardian.enemy.hp, "Divine Aegis reflects damage while auto attacks are off");
    assert.deepEqual(shield.errors, []);
    console.log("Stormbreak legacy saves, blessing effects, boss rewards, switching, fullscreen and reset passed.");
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
