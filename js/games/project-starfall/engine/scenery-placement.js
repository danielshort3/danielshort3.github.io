(function initProjectStarfallSceneryPlacement(global) {
  'use strict';

  const Geometry = (typeof require === 'function' ? require('../core/geometry.js') : null) || global.ProjectStarfallCore;
  const MathCore = (typeof require === 'function' ? require('../core/math.js') : null) || global.ProjectStarfallCore;

  function getDecorationBlockers(runtime) {
    const source = runtime || {};
    const blockers = [];
    (source.climbables || []).forEach(item => blockers.push({ x: item.x - 36, y: item.y - 16, w: item.w + 72, h: item.h + 32 }));
    (source.stations || []).forEach(item => blockers.push({ x: item.x - 52, y: item.y - 90, w: item.w + 104, h: item.h + 112 }));
    (source.portals || []).forEach(item => blockers.push({ x: item.x - 56, y: item.y - 40, w: item.w + 112, h: item.h + 74 }));
    (source.questNpcs || []).forEach(item => blockers.push({ x: item.x - 44, y: item.y - 54, w: item.w + 88, h: item.h + 78 }));
    (source.spawnPoints || []).forEach(point => {
      const platform = (source.platforms || [])[point.platformIndex || 0];
      if (!platform) return;
      const x = Number(point.x || 0);
      const leftY = Geometry.getPlatformSurfaceY(platform, x - 34);
      const rightY = Geometry.getPlatformSurfaceY(platform, x + 34);
      blockers.push({ x: x - 34, y: Math.min(leftY, rightY) - 72, w: 68, h: 94 + Math.abs(rightY - leftY) });
    });
    return blockers;
  }

  function isPlacementSafe(platform, x, y, w, h, blockers, visibility) {
    if (!platform || x < platform.x + 28 || x + w > platform.x + platform.w - 28) return false;
    const clearance = Number(visibility && visibility.combatClearancePx || 72);
    const rect = { x: x - clearance * 0.25, y: y - clearance * 0.2, w: w + clearance * 0.5, h: h + clearance * 0.35 };
    return !(blockers || []).some(blocker => MathCore.rectsOverlap(rect, blocker));
  }

  function getPropFooting(platform, x, w, h, kind) {
    if (!platform || w <= 0 || h <= 0) return null;
    const centerX = x + w / 2;
    const surfaceY = Geometry.getPlatformSurfaceY(platform, centerX);
    // Flexible plants have small roots; rigid props need their whole base supported.
    const flexible = ['grass', 'flower', 'vine', 'glow', 'tree', 'tall'].includes(kind);
    const footprint = w * (flexible ? 0.22 : 0.72);
    const left = centerX - footprint / 2;
    const right = centerX + footprint / 2;
    if (left < platform.x + 8 || right > platform.x + platform.w - 8) return null;
    const rise = Math.abs(Geometry.getPlatformSurfaceY(platform, right) - Geometry.getPlatformSurfaceY(platform, left));
    if (rise > (flexible ? 8 : 5)) return null;
    return { surfaceY, x, y: surfaceY - h, w, h, anchorX: centerX };
  }

  function buildPlacements(runtime, map, profile, visibility, layer, densityScale, getKinds, getSize) {
    const blockers = getDecorationBlockers(runtime);
    const density = Number(profile.density ?? 0.5) * densityScale;
    if (!Number.isFinite(density) || density <= 0) return [];
    const spacing = layer === 'rear' ? 430 : 340;
    const placements = [];
    (runtime.platforms || []).forEach((platform, platformIndex) => {
      if (!platform || platform.w < 120) return;
      const kinds = getKinds(profile, layer, platformIndex);
      if (!kinds.length) return;
      const rawCount = Math.max(1, Math.round(platform.w / spacing * density));
      const count = layer === 'rear' ? Math.min(8, rawCount) : Math.min(platformIndex === 0 ? 6 : 2, rawCount);
      for (let index = 0; index < count; index += 1) {
        const seed = `${map.id}:${layer}:${platformIndex}:${index}`;
        const kind = MathCore.seededPick(kinds, seed, 'kind') || 'grass';
        const size = getSize(kind, layer, platformIndex, visibility);
        const usableW = Math.max(1, platform.w - 96);
        const x = platform.x + 48 + Math.floor(usableW * ((index + 0.35 + MathCore.seededUnit(seed, 'x') * 0.3) / Math.max(1, count)));
        const footing = getPropFooting(platform, x, size.w, size.h, kind);
        if (!footing || !isPlacementSafe(platform, x, footing.y, size.w, size.h, blockers, visibility)) continue;
        placements.push({ kind, x, y: footing.y, w: size.w, h: size.h, seed, platformIndex, surfaceY: footing.surfaceY });
      }
    });
    return placements;
  }

  function getTerrainSurfaceTop(platform, style, topHeight, isGround) {
    // Contact-normalized stone atlases start at their walkable edge. Older
    // atlases retain their authored grass/lip allowance above the foot plane.
    return Number(platform.y) - (style && style.contactAligned ? 0 : topHeight - (isGround ? 0 : 2));
  }

  // A continuation must carry the walkable surface beyond the endpoint.
  // A runway underneath a floating ledge does not hide that ledge's end.
  function getTerrainEdges(runtime, platform) {
    const left = platform.x;
    const right = left + platform.w;
    let exposedLeft = left > 0;
    let exposedRight = right < (runtime.worldWidth || Infinity);
    for (const other of runtime.platforms || []) {
      if (!other || other === platform) continue;
      const end = other.x + other.w;
      if (other.x < left && end >= left && Math.abs(Geometry.getPlatformSurfaceY(other, left) - platform.y) <= 2) exposedLeft = false;
      if (end > right && other.x <= right && Math.abs(Geometry.getPlatformSurfaceY(other, right) - platform.y) <= 2) exposedRight = false;
      if (!exposedLeft && !exposedRight) break;
    }
    return { exposedLeft, exposedRight };
  }

  // Share rounding at every join. Distribute the remainder instead of stretching
  // a one-pixel sliver of the final tile. Keep the overlap inside the platform.
  function forEachTerrainCell(x, width, size, edges, visit) {
    if (!(width > 0 && size > 0)) return;
    const count = Math.max(width > 1 ? 2 : 1, Math.round(width / size));
    const step = width / count;
    for (let i = 0; i < count; i += 1) {
      const first = i === 0;
      const last = i === count - 1;
      const left = first ? x : x + Math.round(step * i) - 1;
      const right = last ? x + width : x + Math.round(step * (i + 1)) + 1;
      // Stone caps have deeply chamfered corners. Keep their full contact row
      // at the outermost walkable pixel by using the interior stone instead.
      const side = edges.contactAligned ? 'mid' :
        first && edges.exposedLeft ? 'left' : last && edges.exposedRight ? 'right' : 'mid';
      visit(side, Math.max(x, left), Math.min(right, x + width) - Math.max(x, left), i);
    }
  }

  function getPanoramaBox(width, height, imageWidth, imageHeight, camera, viewWidth, worldWidth, reduced) {
    // A small overscan lets even a full-width panorama pan without changing
    // aspect ratio as the camera rises. No wrapping at either world boundary.
    const scale = Math.max(width / imageWidth, height / imageHeight) * (reduced ? 1 : 1.04);
    const w = Math.ceil(imageWidth * scale);
    const h = Math.ceil(imageHeight * scale);
    const travel = Math.max(1, worldWidth - viewWidth);
    const progress = reduced ? 0.5 : MathCore.clamp((camera.x || 0) / travel, 0, 1);
    const range = Math.min(w - width, travel * 0.16);
    const dx = (w - width) / 2 + range * (progress - 0.5);
    const dy = reduced ? 0 : MathCore.clamp((camera.y || 0) * 0.06, 0, h - height);
    return { x: -Math.round(dx), y: -Math.round(dy), w, h };
  }

  const MOTES = Array.from({ length: 20 }, (_, i) => ({
    x: MathCore.seededUnit('starfall:mote:x', i),
    y: MathCore.seededUnit('starfall:mote:y', i),
    depth: i % 3 === 0 ? 0.31 : 0.15,
    phase: i * 2.4
  }));

  function visitAtmosphere(width, height, mapId, camera, time, reduced, visit) {
    if (reduced || !mapId || !width || !height || mapId === 'eclipseThrone' || /Shop$/.test(mapId)) return;
    const snow = /frost|glacier|rime/i.test(mapId);
    const ember = /ember|cinder|foundry|ashglass/i.test(mapId);
    const tint = snow ? 0xe6f7ff : ember ? 0xffcb88 : 0xfff1c8;
    const count = Math.min(MOTES.length, Math.ceil(width / 78));
    for (let i = 0; i < count; i += 1) {
      const p = MOTES[i];
      const wave = Math.sin(p.phase + time * 0.7);
      const u = p.x + (time * 17 * p.depth + wave * 5 - (camera.x || 0) * p.depth) / (width + 24);
      const v = p.y + (time * p.depth * (snow ? 39 : ember ? -29 : -10) - (camera.y || 0) * p.depth) / height;
      const x = (u - Math.floor(u)) * (width + 24) - 12;
      const y = (v - Math.floor(v)) * height;
      const fade = Math.min(1, y / 36, (height - y) / 64);
      visit(x, y, 0.65 + p.depth * 3, tint, (0.38 + 0.15 * wave) * fade);
    }
  }

  // Relative lamp and crystal centres on the authored town illustrations.
  const LIGHT_ANCHORS = {
    lanternArch: [[0.09, 0.56], [0.90, 0.56]],
    stormbreakGate: [[0.10, 0.57], [0.90, 0.57]],
    frontierGate: [[0.11, 0.71], [0.89, 0.71]],
    marketAwning: [[0.11, 0.58]],
    rustcoilWorkshop: [[0.67, 0.72]],
    frostfenLodge: [[0.31, 0.73], [0.68, 0.73]],
    expeditionDepot: [[0.30, 0.73]],
    crossingStorageKiosk: [[0.93, 0.63]],
    lensWorkshop: [[0.37, 0.66, 0xb8e8ff, 0.18]],
    crossingRepairWorkbench: [[0.66, 0.57, 0xb8e8ff, 0.15]],
    crystal: [[0.5, 0.43, 0xc9edff, 0.54]],
    glow: [[0.5, 0.5, 0xffedb2, 0.56]]
  };

  function collectSceneryLights(lights, kind, x, y, w, h) {
    const anchors = LIGHT_ANCHORS[kind];
    if (!lights || !anchors) return;
    for (const [u, v, tint = 0xffca73, size = 0.09] of anchors) {
      lights.push({ x: x + w * u, y: y + h * v, r: Math.min(38, Math.min(w, h) * size), tint });
    }
  }

  function visitSceneryLights(lights, left, right, time, reduced, draw) {
    if (!lights || reduced) return;
    for (const light of lights) {
      if (light.x + light.r < left || light.x - light.r > right) continue;
      const pulse = Math.sin(time * 1.8 + light.x * 0.04);
      draw(light.x, light.y, light.r * (1 + pulse * 0.08), light.tint, 0.085 + pulse * 0.026);
      draw(light.x, light.y, light.r * 0.48, light.tint, 0.16 + pulse * 0.06);
    }
  }

  // Storefront names belong to their buildings. Only travel gates use
  // directional cues pinned to the viewport edge.
  function getShopDoorLabel(portal, cameraLeft, cameraRight) {
    const x = portal.x + portal.w / 2;
    if (x < cameraLeft + 30 || x > cameraRight - 30) return null;
    const label = { weapon: 'Weapon', armor: 'Armor', supply: 'Supply', special: 'Special' }[portal.shopVendorType];
    return { x, y: portal.y - 18, label: label || portal.label || 'Shop' };
  }

  function getPortalPulse(portal, time, reduced) {
    return reduced ? 0.5 : 0.5 + Math.sin(time * 2.6 + portal.x * 0.01) * 0.5;
  }

  function isStarstoneGate(portal) {
    return /starstone/i.test(portal.portalStyle || '');
  }

  function getStarstoneGate(portal, locked, pulse) {
    const w = Math.max(64, portal.w);
    const h = Math.max(92, portal.h);
    const cx = portal.x + portal.w / 2;
    const baseY = portal.y + portal.h;
    const paths = [];
    const light = locked ? '#8a97a5' : '#9cebf2';
    const alpha = locked ? 0.28 : 0.56 + pulse * 0.28;
    for (const side of [-1, 1]) {
      const dx = side * w;
      paths.push({
        points: [[cx + dx * 0.17, baseY - 4], [cx + dx * 0.47, baseY - h * 0.2],
          [cx + dx * 0.38, baseY - h * 0.72], [cx + dx * 0.18, baseY - h], [cx + dx * 0.08, baseY - h * 0.46]],
        fill: locked ? '#394452' : '#26364a', stroke: locked ? '#778391' : '#587086', width: 2, alpha: 0.88
      }, {
        points: [[cx + dx * 0.2, baseY - h * 0.16], [cx + dx * 0.27, baseY - h * 0.48], [cx + dx * 0.2, baseY - h * 0.78]],
        stroke: light, width: 2, alpha
      });
    }
    paths.push({
      points: [[cx, baseY - 10], [cx - w * 0.08, baseY - h * 0.28], [cx + w * 0.06, baseY - h * 0.52], [cx, baseY - h * 0.86]],
      stroke: light, width: 3, alpha
    });
    return {
      cx, w, baseY, paths, light,
      coreY: baseY - h * 0.55, coreRadius: 3 + pulse * 2, coreAlpha: locked ? 0.24 : 0.52 + pulse * 0.34
    };
  }

  function getActorShadow(actor, platforms, out) {
    if (!actor || !platforms || !actor.w || actor.visible === false || actor.hp <= 0) return null;
    const center = actor.x + actor.w * 0.5;
    const feet = actor.y + actor.h;
    let ground = null;
    let gap = 112;
    for (let i = 0; i < platforms.length; i += 1) {
      const p = platforms[i];
      if (!p || center < p.x || center > p.x + p.w) continue;
      const distance = Geometry.getPlatformSurfaceY(p, center) - feet;
      if (distance < -3 || distance >= gap) continue;
      ground = p;
      gap = distance;
    }
    if (!ground) return null;
    const strength = 1 - Math.max(0, gap) / 112;
    const radius = Math.min(48, actor.w * 0.56) * (0.60 + 0.40 * strength);
    const left = Math.max(ground.x, center - radius);
    const right = Math.min(ground.x + ground.w, center + radius);
    const shadow = out || {};
    shadow.x = (left + right) * 0.5;
    shadow.y = Geometry.getPlatformSurfaceY(ground, shadow.x) + 1;
    shadow.rx = (right - left) * 0.5;
    shadow.ry = Math.min(6, Math.max(1.6, shadow.rx * 0.22));
    shadow.angle = Geometry.isSlopePlatform(ground) ? Math.atan2(ground.y2 - ground.y, ground.w) : 0;
    shadow.alpha = 0.29 * strength;
    return shadow;
  }

  // Normalize each material once. Trim the atlas gutters and soft fringe,
  // retaining the illustrated surface and the original colors underfoot.
  const surfaceMaterials = new WeakMap();
  function getSurfaceMaterial(image, asset, ground, rampCell) {
    if (!image || !asset || !global.document?.createElement) return null;
    const ramp = rampCell != null;
    const key = ramp ? 'r' + rampCell : ground ? 'ground' : 'ledge';
    let materials = surfaceMaterials.get(image);
    if (!materials) {
      materials = new Map();
      surfaceMaterials.set(image, materials);
    }
    if (materials.has(key)) return materials.get(key);
    const size = asset.cellSize || (ramp ? 128 : 64);
    const source = global.document.createElement('canvas');
    source.width = size * (ramp ? 1 : 2);
    source.height = size;
    const ctx = source.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    const first = ramp ? rampCell : ground ? 1 : 5;
    const columns = asset.columns || (ramp ? 4 : 8);
    let bytes;
    try {
      ctx.drawImage(image, first % columns * size, Math.floor(first / columns) * size,
        source.width, size, 0, 0, source.width, size);
      bytes = ctx.getImageData(0, 0, source.width, size).data;
    } catch {
      return null;
    }
    const spans = [];
    for (let x = 0; x < source.width; x++) {
      let top = 0;
      let bottom = size - 1;
      const alpha = y => bytes[(y * source.width + x) * 4 + 3];
      while (top < size && (alpha(top) < 160 || alpha(top + 1) < 160)) top++;
      while (bottom > top && alpha(bottom) < 96) bottom--;
      if (bottom - top >= 8) spans.push({ x, top, bottom });
    }
    if (spans.length < 8) return null;
    const strip = global.document.createElement('canvas');
    strip.width = spans.length;
    strip.height = ramp ? 28 : size;
    const paint = strip.getContext('2d');
    const result = paint.createImageData(strip.width, strip.height);
    // Crop all flat columns to a common bearing row. A varying offset under
    // each blade of grass would visibly shear the stones underneath.
    const bearing = Math.max(...spans.map(column => column.top));
    spans.forEach(({ x, top, bottom }, i) => {
      if (!ramp) top = Math.min(bearing, bottom);
      for (let row = 0; row < strip.height; row++) {
        const y = Math.min(bottom, top + Math.round(row * (ramp ? 1 : (size - 1 - top) / (size - 1))));
        const src = (y * source.width + x) * 4;
        const dst = (row * strip.width + i) * 4;
        result.data[dst] = bytes[src];
        result.data[dst + 1] = bytes[src + 1];
        result.data[dst + 2] = bytes[src + 2];
        result.data[dst + 3] = 255;
      }
    });
    paint.putImageData(result, 0, 0);
    const material = ramp ? strip : composeTerrainBand(strip, image, asset, ground);
    materials.set(key, material);
    return material;
  }

  // Bake the illustrated atlas into a longer repeat once per biome. Vary the
  // courses of stone independently of the grass line, retaining the original
  // colors and making a continuous joint where the band wraps.
  function composeTerrainBand(strip, image, asset, ground) {
    if (asset.schema !== 'modular-v2' || !asset.path || asset.path.includes('shop-interior')) return strip;
    const band = global.document.createElement('canvas');
    band.width = 768;
    band.height = strip.height;
    const ctx = band.getContext('2d');
    const meadow = /greenroot|bramble|thornpath/.test(asset.path);
    const crossing = asset.path.includes('starfall-crossing');
    const widths = ground ? [86, 124, 113, 77, 105, 135, 128] : [104, 79, 114, 88, 102, 77, 118, 86];
    let x = 0;
    for (const [i, w] of widths.entries()) {
      ctx.save();
      ctx.translate(x, 0);
      if (i === 2 || i === 5) {
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(strip, 0, 0, w, band.height);
      ctx.restore();
      x += w;
    }
    if (ground && (meadow || crossing)) {
      // A separate foundation keeps boulders round on deeper foreground
      // floors. The atlas body cell sits directly below the sod and roots.
      const size = asset.cellSize;
      const y = meadow ? 17 : 14;
      const course = [65, 84, 72, 90, 70, 86, 93, 62, 80, 66];
      x = 0;
      for (const [i, w] of course.entries()) {
        const h = size - y;
        const sampleH = h + (i % 3 - 1) * 8;
        const sampleY = size + 2 + i * 7 % (size - sampleH - 2);
        ctx.save();
        ctx.translate(x, 0);
        if (i % 3) {
          ctx.translate(w, 0);
          ctx.scale(-1, 1);
        }
        ctx.drawImage(image, i % 4 * size, sampleY, size, sampleH, 0, y, w, h);
        ctx.restore();
        x += w;
      }
      if (meadow) {
        // Carry the authored root detail beneath two of the ivy clusters.
        for (const left of [123, 609]) {
          ctx.drawImage(image, 7 * size, 2 * size + 8, size, size - 8, left, y - 3, 45, 47);
        }
      }
      const ledge = ctx.createLinearGradient(0, y - 2, 0, y + 11);
      ledge.addColorStop(0, 'rgba(23,15,13,0)');
      ledge.addColorStop(0.2, 'rgba(24,14,13,0.66)');
      ledge.addColorStop(1, 'rgba(39,27,19,0)');
      ctx.fillStyle = ledge;
      ctx.fillRect(0, y - 2, band.width, 13);
    }
    if (crossing) {
      // A carved brass sill and shallow bevel echo the town clockwork.
      const y = ground ? 11 : 8;
      const h = ground ? 8 : 15;
      const brass = ctx.createLinearGradient(0, y, 0, y + h);
      brass.addColorStop(0, '#4d341b');
      brass.addColorStop(0.16, '#f6d38c');
      brass.addColorStop(0.32, '#cd9245');
      brass.addColorStop(0.75, '#8d5426');
      brass.addColorStop(1, '#352217');
      ctx.fillStyle = brass;
      ctx.fillRect(0, y, band.width, h);
      for (let i = 24; i < band.width; i += 96) {
        ctx.fillStyle = '#472f20';
        ctx.fillRect(i - 2, y, 4, h);
        ctx.fillStyle = '#f1ba61';
        ctx.fillRect(i + 1, y, 1, h);
      }
    }
    if (meadow || crossing) {
      // Short trails of ivy are part of the stone face, never scenery above
      // the walking line. Offset them from the repeating masonry joints.
      ctx.lineJoin = ctx.lineCap = 'round';
      const clusters = crossing ? [115, 315, 642] : [37, 145, 267, 318, 492, 629, 704];
      for (const [i, center] of clusters.entries()) {
        const dir = i % 2 ? -1 : 1;
        const y = meadow ? 13 : ground ? 10 : 7;
        const count = [4, 2, 3, 1, 4, 2, 2][i];
        ctx.save();
        ctx.translate(center, y);
        ctx.scale(dir * (i % 2 ? 0.8 : 1), ground ? 1 : 1.15);
        ctx.beginPath();
        ctx.moveTo(-6, 0);
        ctx.quadraticCurveTo(7, 0, 1, count * 6);
        ctx.strokeStyle = '#342e12';
        ctx.lineWidth = 2.7;
        ctx.stroke();
        ctx.strokeStyle = '#92922e';
        ctx.lineWidth = 1.1;
        ctx.stroke();
        for (let j = 0; j <= count; j++) {
          ctx.save();
          ctx.translate(j ? 2 : -3, j * 5);
          ctx.scale(j % 2 ? -1 : 1, 1);
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.quadraticCurveTo(8, -2, 8, 7);
          ctx.quadraticCurveTo(1, 7, 0, 0);
          ctx.fillStyle = j % 2 ? '#608321' : '#7b9a24';
          ctx.fill();
          ctx.lineWidth = 1.3;
          ctx.strokeStyle = '#263717';
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(1, 0.7);
          ctx.lineTo(5.4, 4);
          ctx.strokeStyle = '#d3d95c';
          ctx.stroke();
          ctx.restore();
        }
        ctx.restore();
      }
    }
    return band;
  }

  // A recessed end block makes detached platforms legible against scenery.
  // The outline turns under the ledge, leaving the walkable edge untouched.
  function paintEndBlock(ctx, depth, crossing) {
    ctx.save();
    ctx.scale(1, depth / 28);
    ctx.beginPath();
    ctx.moveTo(0, 1);
    ctx.lineTo(16, 1);
    ctx.lineTo(14, 8);
    ctx.lineTo(10, 11);
    ctx.lineTo(11, 18);
    ctx.lineTo(20, 27);
    ctx.lineTo(12, 27);
    ctx.quadraticCurveTo(0, 27, 0, 14);
    ctx.closePath();
    const bevel = ctx.createLinearGradient(0, 1, 10, 26);
    bevel.addColorStop(0, crossing ? '#ecc485' : 'rgba(255,241,176,0.52)');
    bevel.addColorStop(0.22, crossing ? '#a46932' : 'rgba(255,222,152,0.12)');
    bevel.addColorStop(1, crossing ? '#593019' : 'rgba(25,16,19,0.62)');
    ctx.fillStyle = bevel;
    ctx.fill();
    ctx.strokeStyle = 'rgba(38,21,16,0.75)';
    ctx.lineWidth = 1.1;
    ctx.stroke();
    if (crossing) {
      ctx.fillStyle = '#275361';
      ctx.fillRect(1, 7, 9, 9);
      ctx.fillStyle = '#ffda8a';
      ctx.beginPath();
      ctx.moveTo(5, 8);
      ctx.lineTo(8, 11);
      ctx.lineTo(5, 15);
      ctx.lineTo(2, 11);
      ctx.fill();
    }
    ctx.restore();
  }

  // Measure in world space. A pitched section uses the same repeating deck
  // as a flat section, with its grain running along the actual slope. The
  // vertical clipping planes meet the two landings without pointed ends.
  function paintDeck(material, width, rise, depth, phase, { left, right, atGrade, crossing, scale = 1 } = {}) {
    if (!material) return null;
    const canvas = global.document.createElement('canvas');
    const height = Math.ceil(Math.abs(rise) + depth);
    canvas.width = Math.ceil(width * scale);
    canvas.height = height * scale;
    const ctx = canvas.getContext('2d');
    const top = Math.max(0, -rise);
    const angle = Math.atan2(rise, width);
    const length = Math.hypot(width, rise);
    const thickness = depth * Math.cos(angle);
    ctx.scale(scale, scale);
    ctx.translate(0, top);
    ctx.save();
    // Shape only the underside of end caps. Every foot position has a lip.
    const leftRadius = left ? Math.min(14, width / 4) : 0;
    const rightRadius = right ? Math.min(14, width / 4) : 0;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(width, rise);
    ctx.lineTo(width, rise + depth - rightRadius);
    ctx.quadraticCurveTo(width, rise + depth, width - rightRadius, rise + depth);
    ctx.lineTo(leftRadius, depth);
    ctx.quadraticCurveTo(0, depth, 0, depth - leftRadius);
    ctx.closePath();
    ctx.clip();
    if (atGrade) {
      // Bury the lower end in the runway, leaving a thin overlap for zoom.
      ctx.beginPath();
      ctx.rect(0, -top, width, Math.abs(rise) + 1.5);
      ctx.clip();
    }
    ctx.rotate(angle);
    // Start one tile early to cover the lower corners after rotation.
    for (let x = -material.width - phase; x < length + depth; x += material.width) {
      ctx.drawImage(material, x, 0, material.width, thickness);
    }
    const shade = ctx.createLinearGradient(0, 0, 0, thickness);
    shade.addColorStop(0, 'rgba(255,248,202,0.22)');
    shade.addColorStop(0.1, 'rgba(255,232,165,0.03)');
    shade.addColorStop(0.65, 'rgba(23,12,25,0.04)');
    shade.addColorStop(1, 'rgba(18,10,23,0.55)');
    ctx.fillStyle = shade;
    ctx.fillRect(-depth, 0, length + depth * 2, thickness);
    ctx.fillStyle = 'rgba(255,243,194,0.4)';
    ctx.fillRect(-depth, 0, length + depth * 2, 1.4);
    ctx.fillStyle = 'rgba(22,14,25,0.58)';
    ctx.fillRect(-depth, thickness - 2, length + depth * 2, 2);
    ctx.restore();
    if (left) paintEndBlock(ctx, depth, crossing);
    if (right) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
      paintEndBlock(ctx, depth, crossing);
    }
    return { canvas, width, height, topOffset: -top };
  }

  function createRampSurface(image, asset, cellIndex, width, rise, bodyDepth) {
    return paintDeck(getSurfaceMaterial(image, asset, false, cellIndex), width, rise, bodyDepth, 0);
  }

  // Bridge decks can extend behind a ramp entrance. Keep the continuous
  // uphill edge visible while preserving authored platform indices.
  function forEachTerrainPlatform(platforms, draw) {
    for (const slope of [false, true]) {
      platforms.forEach((platform, index) => {
        if (platform && !!Geometry.isSlopePlatform(platform) === slope) draw(platform, index);
      });
    }
  }

  function drawTerrainSections(runtime, platform, style, asset, image, bounds, draw) {
    const ground = platform.index === 0;
    const material = getSurfaceMaterial(image, asset, ground);
    if (!material) return false;
    const rise = Geometry.isSlopePlatform(platform) ? platform.y2 - platform.y : 0;
    const edges = rise ? {} : getTerrainEdges(runtime, platform);
    const depth = ground ? Math.max(48, style.groundBodyDepth || 52)
      : MathCore.clamp(style.platformBodyDepth || 28, 24, 36);
    // Clip only where the flat floor continues under the full ramp foot.
    // A freestanding bridge needs the entire underside at its joint.
    const atGrade = !!rise && runtime.platforms.some(p => {
      const baseX = platform.x + (rise > 0 ? platform.w : 0);
      const toeX = baseX - depth * platform.w / rise;
      return p !== platform && p.x <= Math.min(baseX, toeX) && p.x + p.w >= Math.max(baseX, toeX) &&
        !Geometry.isSlopePlatform(p) && p.y === Math.max(platform.y, platform.y2);
    });
    // Anchor a pitched deck at its upper landing so its grain joins the flat
    // course, even when its measured length exceeds its horizontal run.
    const crest = rise < 0 ? platform.w - Math.hypot(platform.w, rise) : 0;
    const origin = ground ? 0 : Math.min(platform.y, platform.y + rise) * 7;
    // Split long floors below mobile texture limits. Shared phase and a
    // single pixel of bleed avoid cracks at fractional world zoom.
    const step = rise ? platform.w : 768;
    for (let offset = 0; offset < platform.w; offset += step) {
      const start = offset ? offset - 1 : 0;
      const end = Math.min(offset + step, platform.w);
      const joinLeft = !rise && !start && !edges.exposedLeft && platform.x > 0;
      const joinRight = !rise && end === platform.w && !edges.exposedRight && platform.x + end < runtime.worldWidth;
      const x = platform.x + start - (joinLeft ? 1 : 0);
      const width = end - start + (joinLeft ? 1 : 0) + (joinRight ? 1 : 0);
      if (bounds && (x + width < bounds.left - 80 || x > bounds.right + 80)) continue;
      const phase = Math.round(x + crest + origin) % material.width;
      const left = !start && !!edges.exposedLeft;
      const right = end === platform.w && !!edges.exposedRight;
      const key = [asset.path, 'deck', ground, width, rise, depth, phase, left, right, atGrade].join(':');
      draw(key, x, platform.y + Math.min(0, rise), () => paintDeck(material, width, rise, depth, phase, {
        left, right, atGrade, crossing: asset.path?.includes('starfall-crossing'), scale: rise ? 2 : 1
      }));
    }
    return true;
  }

  // Shared Canvas/Pixi rope, timber, vine and forged climbing kits. Each
  // palette supplies a dark outline, rail, rung, edge light and binding.
  const climbingMaterials = {
    timber: ['#38201b', '#96522e', '#ce8540', '#ffe0a4', '#dba44c'],
    rope: ['#45291c', '#b88750', '#c88943', '#ffe0a4', '#774828'],
    vine: ['#20321b', '#54823a', '#a7783b', '#e4ef8a', '#bdc154'],
    metal: ['#232635', '#6f7a82', '#a1adad', '#f7ecca', '#d59440'],
    chain: ['#321e22', '#794838', '#ad6446', '#ffe1ac', '#e99240'],
    frost: ['#1e3b54', '#58869d', '#89becd', '#e7faff', '#e6ae59'],
    rune: ['#27213f', '#676494', '#908cb6', '#e2edff', '#83dbd8']
  };

  function drawClimbableSection(runtime, map, climbable, draw) {
    if (!global.document?.createElement) return false;
    const theme = (map.environment?.terrain || map.id || '').toLowerCase();
    const id = (climbable.id || '').toLowerCase();
    let kind = 'rope';
    if (/frost|rime|glacier/.test(theme)) kind = 'frost';
    else if (/astral|eclipse|rift|storm/.test(theme)) kind = 'rune';
    else if (/gear|rust|quarry|titan|deepcore/.test(theme) || /lift|ladder/.test(id)) kind = 'metal';
    else if (/ember|cinder|ashglass/.test(theme) || id.includes('chain')) kind = 'chain';
    else if (/thorn|bramble/.test(theme) || id.includes('vine')) kind = 'vine';
    else if (id.includes('stair')) kind = 'timber';
    const center = climbable.x + climbable.w / 2;
    const span = Math.min(30, Math.round(climbable.w * 0.68));
    const stops = [0, climbable.h];
    for (const platform of runtime.platforms || []) {
      if (center < platform.x || center > platform.x + platform.w) continue;
      const offset = Math.round(Geometry.getPlatformSurfaceY(platform, center) - climbable.y);
      if (offset > 6 && offset < climbable.h - 6 && !stops.includes(offset)) stops.push(offset);
    }
    const key = ['ascent', kind, span, ...stops].join(':');
    draw(key, center - span / 2 - 12, climbable.y - 10,
      () => paintClimbable(kind, span, climbable.h, stops));
    return true;
  }

  function paintClimbable(kind, span, height, stops) {
    const canvas = global.document.createElement('canvas');
    canvas.width = (span + 24) * 2;
    canvas.height = (height + 20) * 2;
    const ctx = canvas.getContext('2d');
    ctx.scale(2, 2);
    ctx.translate(12, 10);
    ctx.lineJoin = ctx.lineCap = 'round';
    const [outline, rail, wood, shine, binding] = climbingMaterials[kind];
    const vine = kind === 'vine';
    const rope = kind === 'rope' || vine;
    const bar = (x, y, w, h, color, vertical = false) => {
      const gradient = ctx.createLinearGradient(x, y, x + (vertical ? w : 0), y + (vertical ? 0 : h));
      gradient.addColorStop(0, shine);
      gradient.addColorStop(0.38, color);
      gradient.addColorStop(1, outline);
      ctx.fillStyle = gradient;
      ctx.strokeStyle = outline;
      ctx.lineWidth = 1.35;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x, y, w, h, Math.min(1.8, w / 2, h / 2));
      else ctx.rect(x, y, w, h);
      ctx.fill();
      ctx.stroke();
    };
    const stroke = (x, y, dx, dy, color, width) => {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + dx, y + dy);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    // Soft contact shadows belong only at the footholds. Keeping the rungs
    // open between them helps distinguish a ladder from a solid platform.
    ctx.fillStyle = 'rgba(25,13,20,0.48)';
    for (const y of stops) {
      ctx.beginPath();
      ctx.ellipse(span / 2, y + 5, span / 2 + 11, 3.6, 0, 0, 2 * Math.PI);
      ctx.fill();
    }
    for (const x of [0, span]) {
      bar(x - 2.6, -5, 5.2, height + 9, rail, true);
      if (rope) {
        for (let y = 3; y < height - 2; y += 5) {
          stroke(x - 1.9, y, 3.8, -2.6, outline, 1);
          stroke(x - 1.5, y - 1, 2, -1.4, shine, 0.7);
        }
      }
      if (kind === 'chain') {
        for (let y = 8; y < height - 4; y += 11) {
          ctx.beginPath();
          ctx.ellipse(x, y, 3, 5.5, 0, 0, 2 * Math.PI);
          ctx.lineWidth = 2.4;
          ctx.strokeStyle = outline;
          ctx.stroke();
          ctx.lineWidth = 1.1;
          ctx.strokeStyle = binding;
          ctx.stroke();
        }
      }
    }
    // One rung per 23 world pixels matches the eight-pose 184 px stride.
    const count = Math.max(2, Math.round(height / 23));
    for (let i = 1; i < count; i++) {
      const y = Math.round(height * i / count);
      if (stops.some(stop => Math.abs(stop - y) < 10)) continue;
      bar(-4, y - 2.5, span + 8, 5, wood);
      for (const x of [0, span]) {
        if (rope) {
          stroke(x - 2, y + 2.4, 4, -5, binding, 2);
          stroke(x - 1, y - 2.4, 3, 5, shine, 1.1);
        } else {
          stroke(x - 1, y, 2, 0, outline, 2.4);
          stroke(x - 1, y - 0.6, 1, 0, shine, 1);
        }
      }
      if (vine) {
        const side = i % 2 === 0 ? -1 : 1;
        const x = side < 0 ? 0 : span;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.quadraticCurveTo(x + side * 2, y - 9, x + side * 10, y - 8);
        ctx.quadraticCurveTo(x + side * 9, y - 1, x, y);
        ctx.fillStyle = rail;
        ctx.fill();
        ctx.strokeStyle = outline;
        ctx.stroke();
        stroke(x + side, y - 1, side * 6, -5, binding, 1);
      }
    }
    for (const y of stops) {
      bar(-8, y, span + 16, 6, binding);
      for (const x of [0, span]) {
        // Splayed shoes carry each rail into the landing. The lower collar
        // sits flush on the floor, and the top bracket hooks over the lip.
        const bottom = y === height;
        const dir = x === 0 ? -1 : 1;
        stroke(x, y - 3, dir * 5.8, 6, outline, 4.8);
        stroke(x, y - 3, dir * 5.8, 6, wood, 2.5);
        bar(x - 4, y - 5, 8, 10, rail, true);
        bar(x - 5.2, y + 3.5, 10.4, 3.4, binding);
        if (!bottom) bar(x - 5, y - 5.8, 10, 3.8, binding);
        if (rope) {
          stroke(x - 3, y - 2.1, 6, 4.3, outline, 2.8);
          stroke(x - 3, y - 2.1, 6, 4.3, shine, 1.4);
          stroke(x - 3, y + 2.1, 6, -4.3, outline, 2.8);
          stroke(x - 3, y + 2.1, 6, -4.3, wood, 1.5);
        } else {
          stroke(x, y, 0, 1, outline, 4.4);
          stroke(x, y - 0.2, 0, 0.7, shine, 2.1);
        }
      }
      if (kind === 'rune') {
        stroke(span / 2, y - 2, 0, 8, outline, 5);
        stroke(span / 2, y - 2, 0, 7, binding, 2);
      }
    }
    return { canvas, width: span + 24, height: height + 20 };
  }

  const api = {
    forEachTerrainPlatform, drawTerrainSections, drawClimbableSection,
    getDecorationBlockers, isPlacementSafe, getPropFooting, buildPlacements, getTerrainSurfaceTop, createRampSurface,
    getTerrainEdges, forEachTerrainCell, getPanoramaBox, visitAtmosphere, collectSceneryLights, visitSceneryLights,
    getShopDoorLabel, getPortalPulse, isStarstoneGate, getStarstoneGate, getActorShadow
  };
  const modules = global.ProjectStarfallEngineModules || {};
  modules.sceneryPlacement = api;
  global.ProjectStarfallEngineModules = modules;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
