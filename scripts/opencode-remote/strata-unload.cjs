"use strict";

const http = require("node:http");

function createStrataUnload({ port = 8080, timeoutMs = 75000 } = {}) {
  return function unloadIfIdle() {
    return new Promise((resolve) => {
      let done = false;
      const finish = (result) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        resolve(result);
      };
      // This dedicated endpoint is atomic with Strata admission. Never fall back
      // to the stock /unload route, which does not guard every admitted request.
      const req = http.request({
        hostname: "127.0.0.1", port, path: "/v1/unload-if-idle", method: "POST",
        headers: { "Content-Type": "application/json", "Content-Length": "2" },
      }, (res) => {
        let size = 0;
        const chunks = [];
        res.on("data", (chunk) => {
          size += chunk.length;
          if (size > 32768) {
            finish("unavailable");
            res.destroy();
          } else chunks.push(chunk);
        });
        res.on("error", () => finish("unavailable"));
        res.on("end", () => {
          try {
            const value = JSON.parse(Buffer.concat(chunks).toString("utf8"));
            if (res.statusCode === 409 && value.error?.code === "model_busy")
              return finish("kept-busy");
            if (res.statusCode === 200 && value.loaded === false && value.guard === "website-idle-v1") {
              if (value.status === "unloaded") return finish("unloaded");
              if (value.status === "not loaded") return finish("already-unloaded");
            }
          } catch { /* A missing or changed control endpoint must fail closed. */ }
          finish("unavailable");
        });
      });
      const timer = setTimeout(() => {
        finish("unavailable");
        req.destroy();
      }, timeoutMs);
      req.on("error", () => finish("unavailable"));
      req.end("{}");
    });
  };
}

module.exports = { createStrataUnload };
