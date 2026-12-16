(function initProjectStarfallEnemyHurtboxes(global) {
  'use strict';

  // Node consumers stay synchronous. The browser receives the same generated
  // table from its hashed chunk after Start, rather than bundling it eagerly.
  const nodeRequire = typeof module === 'object' && typeof module.require === 'function'
    ? module.require.bind(module) : null;
  const nodeData = nodeRequire ? nodeRequire('../data/enemy-hurtboxes.js') : null;
  const getData = () => nodeData || global.ProjectStarfallEnemyHurtboxesData;
  const CombatGeometry = (typeof require === 'function' ? require('./combat-geometry.js') : null) || global.ProjectStarfallEngineModules.combatGeometry;
  const Visuals = (typeof require === 'function' ? require('./visuals.js') : null) || global.ProjectStarfallEngineModules && global.ProjectStarfallEngineModules.visuals;
  const decodedFrames = new Map();
  let decodedData = null;
  const ROW_BAND_HEIGHT = 8;

  function decodeFrame(encoded) {
    const bytes = typeof Buffer === 'function'
      ? Buffer.from(encoded, 'base64')
      : Uint8Array.from(global.atob(encoded), character => character.charCodeAt(0));
    let nibbleIndex = 4;
    const nibble = () => {
      const value = bytes[nibbleIndex >> 1];
      return (nibbleIndex++ & 1) ? value & 15 : value >> 4;
    };
    const byte = () => nibble() * 16 + nibble();
    const rectangles = [];
    const startY = bytes[0];
    const endY = startY + bytes[1];
    let previous = [];
    let previousRectangles = new Map();
    let minX = Infinity;
    let maxX = -Infinity;
    let pixelCount = 0;
    let sumX = 0;
    let sumY = 0;
    for (let y = startY; y < endY;) {
      let count = nibble();
      const repeat = nibble() + 1;
      if (count === 15) count = byte();
      const row = [];
      for (let index = 0; index < count * 2; index += 1) {
        const value = nibble();
        row.push(value === 15 ? byte() : (previous[index] || 0) + ((value & 1) ? -(value + 1) / 2 : value / 2));
      }
      const currentRectangles = new Map();
      for (let index = 0; index < row.length; index += 2) {
        const x = row[index];
        const width = row[index + 1] - x;
        const key = `${x}:${width}`;
        let rect = previousRectangles.get(key);
        if (rect && rect.y + rect.h === y) rect.h += repeat;
        else {
          rect = { x, y, w: width, h: repeat };
          rectangles.push(rect);
        }
        currentRectangles.set(key, rect);
        minX = Math.min(minX, x);
        maxX = Math.max(maxX, x + width);
        const area = width * repeat;
        pixelCount += area;
        sumX += (x + width / 2) * area;
        sumY += (y + repeat / 2) * area;
      }
      previousRectangles = currentRectangles;
      previous = row;
      y += repeat;
    }
    if (!pixelCount) return null;
    const centroidX = sumX / pixelCount;
    const centroidY = sumY / pixelCount;
    let aim = null;
    let nearest = Infinity;
    rectangles.forEach(rect => {
      // Choose the center of a solid source pixel, including for hollow actors.
      const x = Math.max(rect.x + 0.5, Math.min(rect.x + rect.w - 0.5, Math.floor(centroidX) + 0.5));
      const y = Math.max(rect.y + 0.5, Math.min(rect.y + rect.h - 0.5, Math.floor(centroidY) + 0.5));
      const distance = (x - centroidX) ** 2 + (y - centroidY) ** 2;
      if (distance < nearest) {
        nearest = distance;
        aim = { x, y };
      }
    });
    // Index references to the original merged rectangles once per source frame.
    // Queries keep their exact narrow-phase math, but skip unrelated sprite rows.
    const rowBands = Array.from({ length: Math.ceil(endY / ROW_BAND_HEIGHT) }, () => []);
    for (const rect of rectangles) {
      const first = Math.floor(rect.y / ROW_BAND_HEIGHT);
      const last = Math.ceil((rect.y + rect.h) / ROW_BAND_HEIGHT) - 1;
      for (let band = first; band <= last; band += 1) rowBands[band].push(rect);
    }
    return { rectangles, rowBands, bounds: { x: minX, y: startY, w: maxX - minX, h: endY - startY }, aim, pixelCount };
  }

  function createEnemyHurtbox(animation, frame, renderBox, facing) {
    const Data = getData();
    if (!Data || !Visuals || !animation || !frame || !renderBox) return null;
    if (Data !== decodedData) {
      decodedFrames.clear();
      decodedData = Data;
    }
    const sheet = Data.sheets[animation.sheet];
    if (!sheet || Number(frame.frameWidth || animation.frameWidth) !== sheet.frameWidth || Number(frame.frameHeight || animation.frameHeight) !== sheet.frameHeight) return null;
    const row = Number(frame.row || 0);
    const column = Number(frame.frameIndex || 0);
    if (!Number.isInteger(row) || !Number.isInteger(column) || row < 0 || row >= sheet.rows || column < 0 || column >= sheet.columns) return null;
    const index = row * sheet.columns + column;
    const key = `${sheet.maskIndex}:${index}`;
    if (!decodedFrames.has(key)) decodedFrames.set(key, decodeFrame(Data.masks[sheet.maskIndex][index]));
    const mask = decodedFrames.get(key);
    if (!mask) return null;
    const draw = Visuals.createAnimationFrameDrawState(frame, renderBox.x, renderBox.y, renderBox.w, renderBox.h, facing, { registration: animation.registration });
    if (!draw) return null;
    const scaleX = draw.drawWidth / sheet.frameWidth * draw.scaleX;
    const scaleY = draw.drawHeight / sheet.frameHeight * draw.scaleY;
    const originX = draw.translateX + draw.drawX * draw.scaleX;
    const originY = draw.translateY + draw.drawY * draw.scaleY;
    const bounds = {
      x: Math.min(originX + mask.bounds.x * scaleX, originX + (mask.bounds.x + mask.bounds.w) * scaleX),
      y: Math.min(originY + mask.bounds.y * scaleY, originY + (mask.bounds.y + mask.bounds.h) * scaleY),
      w: mask.bounds.w * Math.abs(scaleX),
      h: mask.bounds.h * Math.abs(scaleY)
    };
    return { bounds, mask, originX, originY, scaleX, scaleY, sheet: animation.sheet, row, frameIndex: column };
  }

  function getBounds(hurtbox) {
    return hurtbox ? hurtbox.bounds : null;
  }

  function getAimPoint(hurtbox) {
    return hurtbox ? {
      x: hurtbox.originX + hurtbox.mask.aim.x * hurtbox.scaleX,
      y: hurtbox.originY + hurtbox.mask.aim.y * hurtbox.scaleY
    } : null;
  }

  function forEachRect(hurtbox, callback) {
    if (!hurtbox || typeof callback !== 'function') return;
    hurtbox.mask.rectangles.forEach(rect => {
      callback({
        x: Math.min(hurtbox.originX + rect.x * hurtbox.scaleX, hurtbox.originX + (rect.x + rect.w) * hurtbox.scaleX),
        y: Math.min(hurtbox.originY + rect.y * hurtbox.scaleY, hurtbox.originY + (rect.y + rect.h) * hurtbox.scaleY),
        w: rect.w * Math.abs(hurtbox.scaleX),
        h: rect.h * Math.abs(hurtbox.scaleY)
      });
    });
  }

  // A swept shot touches an edge with zero overlap. Pick the closest visible
  // contact to the attack center, including that edge, before recoil starts.
  function getContactPoint(hurtbox, attack, fallbackBody) {
    const x = attack.x + attack.w / 2;
    const y = attack.y + attack.h / 2;
    let best = Infinity;
    let contact = null;
    const consider = rect => {
      const px = Math.max(rect.x, Math.min(x, rect.x + rect.w));
      const py = Math.max(rect.y, Math.min(y, rect.y + rect.h));
      if (Math.abs(px - x) > attack.w / 2 + 1e-6 || Math.abs(py - y) > attack.h / 2 + 1e-6) return;
      const distance = (px - x) ** 2 + (py - y) ** 2;
      if (distance < best) {
        best = distance;
        contact = { x: px, y: py };
      }
    };
    if (hurtbox) forEachRect(hurtbox, consider);
    else if (fallbackBody) consider(fallbackBody);
    return contact;
  }

  function overlaps(a, b) {
    return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
  }

  function intersectsRect(hurtbox, rect) {
    if (!hurtbox || !rect || !(rect.w > 0) || !(rect.h > 0) || !overlaps(hurtbox.bounds, rect)) return false;
    const x1 = (rect.x - hurtbox.originX) / hurtbox.scaleX;
    const x2 = (rect.x + rect.w - hurtbox.originX) / hurtbox.scaleX;
    const y1 = (rect.y - hurtbox.originY) / hurtbox.scaleY;
    const y2 = (rect.y + rect.h - hurtbox.originY) / hurtbox.scaleY;
    const sourceX = Math.min(x1, x2);
    const sourceY = Math.min(y1, y2);
    const sourceRight = sourceX + Math.abs(x2 - x1);
    const sourceBottom = sourceY + Math.abs(y2 - y1);
    const bands = hurtbox.mask.rowBands;
    const first = Math.max(0, Math.floor(sourceY / ROW_BAND_HEIGHT));
    const last = Math.min(bands.length - 1, Math.floor(sourceBottom / ROW_BAND_HEIGHT));
    for (let band = first; band <= last; band += 1) {
      const candidates = bands[band];
      for (let index = 0; index < candidates.length; index += 1) {
        const candidate = candidates[index];
        if (candidate.x < sourceRight && candidate.x + candidate.w > sourceX
          && candidate.y < sourceBottom && candidate.y + candidate.h > sourceY) return true;
      }
    }
    return false;
  }

  function sweepRect(hurtbox, rect, dx, dy) {
    if (!dx && !dy) return intersectsRect(hurtbox, rect) ? 0 : Infinity;
    if (CombatGeometry.sweepRect(rect, dx, dy, hurtbox.bounds) === Infinity) return Infinity;
    const { mask, scaleX, scaleY, originX, originY } = hurtbox;
    const source = {
      x: (rect.x + (scaleX < 0 ? rect.w : 0) - originX) / scaleX,
      y: (rect.y + (scaleY < 0 ? rect.h : 0) - originY) / scaleY,
      w: rect.w / Math.abs(scaleX),
      h: rect.h / Math.abs(scaleY)
    };
    const moveX = dx / scaleX;
    const moveY = dy / scaleY;
    const first = Math.max(0, Math.floor((source.y + Math.min(0, moveY)) / ROW_BAND_HEIGHT));
    const last = Math.min(mask.rowBands.length - 1, Math.floor((source.y + source.h + Math.max(0, moveY)) / ROW_BAND_HEIGHT));
    let contact = Infinity;
    for (let band = first; band <= last; band += 1) {
      for (const candidate of mask.rowBands[band]) {
        contact = Math.min(contact, CombatGeometry.sweepRect(source, moveX, moveY, candidate));
        if (contact === 0) return 0;
      }
    }
    return contact;
  }

  function intersectsCircle(hurtbox, x, y, radius) {
    if (!hurtbox || !Number.isFinite(x) || !Number.isFinite(y) || !(radius >= 0)) return false;
    const bounds = hurtbox.bounds;
    const nearestX = Math.max(bounds.x, Math.min(x, bounds.x + bounds.w));
    const nearestY = Math.max(bounds.y, Math.min(y, bounds.y + bounds.h));
    const radiusSquared = radius * radius;
    if ((nearestX - x) ** 2 + (nearestY - y) ** 2 > radiusSquared) return false;
    const numericRadius = Number(radius);
    const sourceY1 = hurtbox.scaleY ? (y - numericRadius - hurtbox.originY) / hurtbox.scaleY : -Infinity;
    const sourceY2 = hurtbox.scaleY ? (y + numericRadius - hurtbox.originY) / hurtbox.scaleY : Infinity;
    const bands = hurtbox.mask.rowBands;
    // Include neighboring source rows so exact tangencies remain candidates,
    // including inverse-transform rounding at a band boundary.
    const first = Math.max(0, Math.floor((Math.min(sourceY1, sourceY2) - 1) / ROW_BAND_HEIGHT));
    const last = Math.min(bands.length - 1, Math.floor((Math.max(sourceY1, sourceY2) + 1) / ROW_BAND_HEIGHT));
    // Start nearest the center: wide area attacks commonly reach solid anatomy
    // here, avoiding a walk through every row at the edge of their radius.
    if (first > last) return false;
    const center = hurtbox.scaleY ? Math.max(first, Math.min(last, Math.floor((y - hurtbox.originY) / hurtbox.scaleY / ROW_BAND_HEIGHT))) : first;
    for (let step = first - 1; step <= last; step += 1) {
      if (step === center) continue;
      const band = step < first ? center : step;
      const candidates = bands[band];
      for (let index = 0; index < candidates.length; index += 1) {
        const rect = candidates[index];
        const y1 = hurtbox.originY + rect.y * hurtbox.scaleY;
        const y2 = hurtbox.originY + (rect.y + rect.h) * hurtbox.scaleY;
        const closestY = Math.max(Math.min(y1, y2), Math.min(y, Math.max(y1, y2)));
        const distanceY = (closestY - y) ** 2;
        if (distanceY > radiusSquared) continue;
        const x1 = hurtbox.originX + rect.x * hurtbox.scaleX;
        const x2 = hurtbox.originX + (rect.x + rect.w) * hurtbox.scaleX;
        const closestX = Math.max(Math.min(x1, x2), Math.min(x, Math.max(x1, x2)));
        if ((closestX - x) ** 2 + distanceY <= radiusSquared) return true;
      }
    }
    return false;
  }

  const api = { createEnemyHurtbox, intersectsRect, intersectsCircle, sweepRect, getBounds, getAimPoint, getContactPoint, forEachRect, isReady: () => Boolean(getData()) };
  const modules = global.ProjectStarfallEngineModules || {};
  modules.enemyHurtboxes = Object.assign({}, modules.enemyHurtboxes || {}, api);
  global.ProjectStarfallEngineModules = modules;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
