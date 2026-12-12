"use strict";

const fs = require("node:fs/promises");
const path = require("node:path");
const { randomUUID } = require("node:crypto");

const unavailable = () => Object.assign(new Error("Workspace item unavailable."), { status: 404 });
const previewLimit = 200001; // The client displays 200 KB and checks one extra byte for truncation.

async function createWebsiteWorkspace(base) {
  await fs.mkdir(base, { recursive: true, mode: 0o700 });
  // Never reuse a directory, even if a previous launch was interrupted.
  // Keep the user-facing folder name short and the run ID out of the drawer.
  const run = path.join(await fs.realpath(base), randomUUID());
  await fs.mkdir(run, { mode: 0o700 });
  const directory = path.join(run, "Session files");
  await fs.mkdir(directory, { mode: 0o700 });
  return directory;
}

function sameDirectory(directory, value) {
  return typeof value === "string" && path.isAbsolute(value) && path.relative(directory, value) === "";
}

// OpenCode's native file browser can navigate above a location. The website
// instead exposes a read-only listing and bounded preview rooted at this run.
function validPart(name) {
  return name && !/[<>:"/\\|?*\x00-\x1f]|[. ]$/.test(name) &&
    !/^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(name);
}

async function workspaceFile(directory, target) {
  const list = target.pathname === "/api/fs/list";
  const query = target.url.searchParams;
  if ((!list && !target.pathname.startsWith("/api/fs/read/")) ||
      [...query.keys()].some(key => key !== "location[directory]" && !(list && key === "path")) ||
      query.getAll("path").length > 1 ||
      query.getAll("location[directory]").some(value => !sameDirectory(directory, value))) throw unavailable();
  const relative = list ? query.get("path") : target.pathname.slice("/api/fs/read/".length);
  const parts = relative ? relative.split("/") : [];
  if (parts.length > 128 || !parts.every(validPart)) throw unavailable();
  let item = directory;
  try {
    if (!sameDirectory(directory, await fs.realpath(directory))) throw unavailable();
    for (const part of parts) {
      item = path.join(item, part);
      if ((await fs.lstat(item)).isSymbolicLink()) throw unavailable();
    }
    if (!sameDirectory(item, await fs.realpath(item))) throw unavailable();
    if (list) {
      const entries = await fs.readdir(item, { withFileTypes: true });
      const data = entries.filter(entry => validPart(entry.name) && (entry.isDirectory() || entry.isFile()))
        .map(entry => ({ path: entry.name, type: entry.isDirectory() ? "directory" : "file" }));
      return { type: "application/json", body: JSON.stringify({ data }) };
    }
    const stat = await fs.lstat(item);
    if (!stat.isFile() || stat.nlink !== 1) throw unavailable();
    const file = await fs.open(item, "r");
    try {
      const opened = await file.stat();
      if (stat.dev !== opened.dev || stat.ino !== opened.ino || opened.nlink !== 1) throw unavailable();
      const buffer = Buffer.alloc(previewLimit);
      const { bytesRead } = await file.read(buffer, 0, previewLimit, 0);
      return { type: "text/plain", body: buffer.subarray(0, bytesRead) };
    } finally { await file.close(); }
  } catch { throw unavailable(); }
}

module.exports = { createWebsiteWorkspace, sameDirectory, workspaceFile };
