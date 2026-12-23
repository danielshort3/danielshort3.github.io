"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");
const game = read("pages/games/probability-engine.html")
  .split("<!-- personal-accordion-content:start -->")[1].split("<!-- personal-accordion-content:end -->")[0];
const scripts = ["constants", "big", "symbols", "content", "app"]
  .map((file) => read("js/games/probability-engine/" + file + ".js")).join("\n");
const key = "probability-engine-save-v1";

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ reducedMotion: "reduce", viewport: { width: 390, height: 844 } });
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    page.setDefaultTimeout(5000);
    await page.route("http://engine.test/**", (route) => {
      const url = new URL(route.request().url());
      if (/^\/img\/games\/probability-engine\/symbols\/[a-z]+\.webp$/.test(url.pathname)) {
        return route.fulfill({ path: path.join(root, url.pathname) });
      }
      return route.fulfill({
        contentType: "text/html",
        body: `<!doctype html><html><head><style>${read("css/games/probability-engine.css")}</style></head>
          <body class="personal-accordion-page" data-personal-item="probability-engine">
            ${game}<script>${read("js/common/modal-accessibility.js")}\n${scripts}</script>
          </body></html>`
      });
    });
    await page.goto("http://engine.test/");
    const el = (selector) => page.locator(selector);
    const overflow = () => page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
    assert.equal(await el("#slot-grid img").count(), 9);
    assert(await el("#slot-grid img").evaluateAll((images) => images.every((img) => img.naturalWidth)));
    assert.equal(await el("#export-save-button").isVisible(), false);
    await el(".save-menu summary").click();
    assert(await el("#export-save-button").isVisible());
    await el(".save-menu summary").click();
    await el(".more-stats summary").click();
    assert(await el("#more-stats").isVisible());
    await el("#tab-market").click();
    assert(await el('[data-upgrade="autoRate"]').isDisabled());
    assert.match(await el("#reserve-notice").textContent(), /5 credits/);
    await el("#tab-deck").click();
    await el("#test-add").selectOption("sheep");
    await el("#test-deck").click();
    await el("#test-results table").waitFor();
    assert.match(await el("#test-status").innerText(), /10,000 spins per deck/);
    assert.match(await el("#test-results").innerText(), /Wolf devoured Sheep/);
    assert.match(await el("#test-results").innerText(), /Volatility/);
    assert.equal(await el("#stats .value").first().innerText(), "120");
    assert.match(await el("#deck-summary").innerText(), /10 symbols/);
    assert.equal(await page.evaluate((saveKey) => localStorage.getItem(saveKey), key), null);
    await page.setViewportSize({ width: 320, height: 730 });
    assert.equal(await overflow(), false);
    await el("#apply-deck").click();
    assert.match(await el("#deck-summary").innerText(), /11 symbols/);
    const save = await page.evaluate((saveKey) => JSON.parse(localStorage.getItem(saveKey)), key);
    assert.equal(save.inventory.sheep, 1);
    assert.equal(save.machines[0].deck.length, 11);
    assert.equal(save.totalSpins, 0);
    await el("#test-deck").click();
    await el("#test-remove").selectOption("coin");
    assert.equal(await el("#apply-deck").isVisible(), false);
    await el("#tab-machine").click();
    await el("#engine-fullscreen").click();
    await el('#engine-fullscreen[aria-pressed="true"]').waitFor();
    await el("#engine-fullscreen").click();
    await el('#engine-fullscreen[aria-pressed="false"]').waitFor();
    await page.evaluate(() => { document.getElementById("engine-playground").requestFullscreen = undefined; });
    await el("#engine-fullscreen").click();
    await el("dialog[open]").waitFor();
    await page.keyboard.press("Escape");
    await el("dialog").waitFor({ state: "detached" });
    await page.setViewportSize({ width: 1280, height: 800 });
    save.wallet = [0, 0];
    save.skillTree.symbolLocking = true;
    save.skillTree.grid4 = true;
    save.machines[0].lockedCols = [true, true, true, true];
    save.machines[0].grid = Array.from({ length: 16 }, (_, index) => index % 2 ? "gear" : "coal");
    await el("#import-save-input").setInputFiles({
      name: "stranded.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(save))
    });
    await el("#recovery-spin-button").click();
    await el("#slot-grid.settled .linked").first().waitFor();
    assert.equal(await el("#slot-grid img").count(), 16);
    assert.equal(await el("#recovery-spin-button").isVisible(), false);
    assert.match(await el("#spin-result-status").textContent(), /Credits/);
    assert.equal(await el(".linked img").first().evaluate((img) => getComputedStyle(img).animationName), "none");
    assert.equal(await overflow(), false);
    assert.deepEqual(errors, []);
    console.log("Probability Engine deck trials, recovery, mobile controls and fullscreen passed.");
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
