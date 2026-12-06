(() => {
  'use strict';

  const DAY = 86400000;
  const STORY_DAY = '2026-05-04';
  const ALL_THEMES = -1;
  const DAYS_PER_SECOND = 7;
  const SPEEDS = [.5, 1, 2, 4];
  const BLUE = '#005fed';
  const get = (name) => document.querySelector('[data-' + name + ']');
  const dayFormat = new Intl.DateTimeFormat('en-US', { month: 'long', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
  const shortFormat = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
  const monthDayFormat = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
  const monthYearFormat = new Intl.DateTimeFormat('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' });
  const number = new Intl.NumberFormat('en-US');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const narrow = window.matchMedia('(max-width: 760px)');
  const canvas = get('map');
  const context = canvas.getContext('2d');
  const background = document.createElement('canvas');
  const dialog = document.getElementById('theme-picker');
  const hostWindow = window.frameElement ? window.parent : window;
  const timeline = get('timeline');
  const dateInput = get('date');
  const state = { day: 0, theme: ALL_THEMES, match: 0, span: 7, speed: 1, playing: false };
  let archive;
  let rows = [];
  let mapGeometry;
  let currentCells;
  let nextCells;
  let playbackKeys;
  let playStartTime = 0;
  let playStartDay = 0;
  let animation = 0;
  let lastQueryWrite = 0;

  // Cumulative totals make every theme, day and trailing-window query exact.
  function indexArchive(data) {
    const start = Date.parse(data.start);
    const last = (Date.parse(data.end) - start) / DAY;
    if (data.version !== 1 || data.days.length !== last + 1 || !data.themes.length ||
      !data.grid.every((side) => Number.isInteger(side) && side > 0)) {
      throw new Error('Unrecognized daily archive');
    }
    const stride = data.themes.length + 1;
    const prefixes = [0, 1].map(() => new Uint32Array((data.days.length + 1) * stride));
    const footprint = new Uint32Array(data.grid[0] * data.grid[1]);
    data.days.forEach((bins, day) => {
      const offset = (day + 1) * stride;
      for (const prefix of prefixes) prefix.copyWithin(offset, offset - stride, offset);
      for (const [theme, cell, all, strong] of bins) {
        footprint[cell] += all;
        prefixes[0][offset + theme] += all;
        prefixes[1][offset + theme] += strong;
        prefixes[0][offset + stride - 1] += all;
        prefixes[1][offset + stride - 1] += strong;
      }
    });
    return { ...data, startTime: start, last, stride, prefixes, footprint };
  }

  function total(day, theme, span) {
    const column = theme === ALL_THEMES ? archive.themes.length : theme;
    const end = day + 1;
    const prefix = archive.prefixes[state.match];
    return prefix[end * archive.stride + column] - prefix[Math.max(0, end - span) * archive.stride + column];
  }

  function timeAt(day) { return archive.startTime + day * DAY; }
  function isoAt(day) { return new Date(timeAt(day)).toISOString().slice(0, 10); }

  function indexOfDate(value) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value || '')) return null;
    const time = Date.parse(value);
    if (!Number.isFinite(time) || new Date(time).toISOString().slice(0, 10) !== value) return null;
    return Math.max(0, Math.min(archive.last, (time - archive.startTime) / DAY));
  }

  function windowLabel() {
    const first = Math.max(0, state.day - state.span + 1);
    const end = new Date(timeAt(state.day));
    if (first === state.day) return shortFormat.format(end);
    const begin = new Date(timeAt(first));
    const left = begin.getUTCFullYear() === end.getUTCFullYear() ? monthDayFormat : shortFormat;
    return left.format(begin) + ' – ' + shortFormat.format(end);
  }

  function promptCount(count) {
    if (state.match) return number.format(count) + (count === 1 ? ' strong match' : ' strong matches');
    return number.format(count) + (count === 1 ? ' prompt' : ' prompts');
  }

  function restoreQuery() {
    const query = new URLSearchParams(window.location.search);
    const theme = query.get('theme');
    const found = archive.themes.findIndex((item) => item.slug === theme);
    state.theme = theme === 'all' ? ALL_THEMES : found >= 0 ? found : archive.themes.findIndex((item) => item.slug === 'tourism');
    state.day = indexOfDate(query.get('day')) ?? indexOfDate(STORY_DAY) ?? 0;
    state.span = ['day', '1'].includes(query.get('window')) ? 1 : 7;
    state.match = Number(query.get('matches') === 'strong');
  }

  function writeQuery() {
    // Only the dedicated site wrapper owns a shareable explorer URL.
    const owner = window.frameElement?.classList.contains('project-demo-wrapper-iframe') ? window.parent : window;
    const url = new URL(owner.location.href);
    url.searchParams.set('day', isoAt(state.day));
    url.searchParams.set('theme', archive.themes[state.theme]?.slug || 'all');
    if (state.span === 1) url.searchParams.set('window', 'day');
    else url.searchParams.delete('window');
    if (state.match) url.searchParams.set('matches', 'strong');
    else url.searchParams.delete('matches');
    if (url.href !== owner.location.href) owner.history.replaceState(owner.history.state, '', url);
    lastQueryWrite = performance.now();
  }

  function buildRows() {
    const indexed = archive.themes.map((theme, index) => ({ ...theme, index }));
    const list = get('theme-list');
    list.replaceChildren();
    return indexed.sort((a, b) => a.name.localeCompare(b.name, 'en')).map((theme) => {
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'theme-choice';
      button.dataset.theme = theme.slug;
      button.style.setProperty('--tone', theme.color);
      const dot = document.createElement('i');
      dot.className = 'theme-dot';
      dot.setAttribute('aria-hidden', 'true');
      const label = document.createElement('span');
      label.textContent = theme.name;
      const count = document.createElement('span');
      count.className = 'theme-total';
      const bar = document.createElement('i');
      bar.className = 'theme-bar';
      bar.setAttribute('aria-hidden', 'true');
      button.append(dot, label, count, bar);
      button.addEventListener('click', () => selectTheme(state.theme === theme.index ? ALL_THEMES : theme.index));
      item.append(button);
      list.append(item);
      return { index: theme.index, button, count, bar };
    });
  }

  function buildYears() {
    const years = get('years');
    years.replaceChildren();
    for (const fraction of [0, 1 / 3, 2 / 3, 1]) {
      const time = timeAt(Math.round(archive.last * fraction));
      const label = document.createElement('span');
      label.style.left = fraction * 100 + '%';
      label.textContent = fraction === 0 || fraction === 1 ? monthYearFormat.format(time) : new Date(time).getUTCFullYear();
      years.append(label);
    }
  }

  function chartHistory() {
    const values = [];
    let high = state.theme === ALL_THEMES ? 1 : 100;
    for (let day = 0; day <= archive.last; day++) {
      const all = total(day, ALL_THEMES, state.span);
      const value = state.theme === ALL_THEMES ? all : all ? 100 * total(day, state.theme, state.span) / all : null;
      if (value !== null) high = Math.max(high, value);
      values.push(value);
    }
    const path = [];
    let start = true;
    values.forEach((value, day) => {
      if (value === null) {
        start = true;
        return;
      }
      const x = 1000 * day / Math.max(1, archive.last);
      const y = 30 - 27 * value / high;
      path.push((start ? 'M' : 'L') + x.toFixed(2) + ' ' + y.toFixed(2));
      start = false;
    });
    get('history-line').setAttribute('d', path.join(' '));
  }

  function updateCursor(day) {
    const x = String(day * 1000 / Math.max(1, archive.last));
    get('cursor').setAttribute('x1', x);
    get('cursor').setAttribute('x2', x);
  }

  // One position per public grid cell. The two halves hold this day and its trail.
  function cellsForDay(day) {
    const cells = new Map();
    const themeCount = archive.themes.length;
    for (let index = Math.max(0, day - state.span + 1); index <= day; index++) {
      const layer = index === day ? 0 : themeCount;
      for (const bin of archive.days[index]) {
        const [theme, cell] = bin;
        const count = bin[2 + state.match];
        if (!count || (state.theme !== ALL_THEMES && theme !== state.theme)) continue;
        if (!cells.has(cell)) cells.set(cell, new Float32Array(themeCount * 2));
        cells.get(cell)[layer + theme] += count;
      }
    }
    return cells;
  }

  function sizeMap() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height || !archive) return;
    const ratio = Math.min(3, window.devicePixelRatio || 1);
    if (mapGeometry?.width === width && mapGeometry.height === height && mapGeometry.ratio === ratio) return;
    canvas.width = background.width = Math.round(width * ratio);
    canvas.height = background.height = Math.round(height * ratio);
    const [columns, rowCount] = archive.grid;
    const pitch = Math.min(width / columns, height / rowCount) * .976;
    const left = (width - columns * pitch) / 2;
    const top = (height - rowCount * pitch) / 2;
    const centers = Array.from(archive.footprint, (_, cell) => ({
      x: left + (cell % columns + .5) * pitch,
      y: top + (Math.floor(cell / columns) + .5) * pitch
    }));
    mapGeometry = { width, height, ratio, pitch, centers };
    const base = background.getContext('2d');
    base.setTransform(ratio, 0, 0, ratio, 0, 0);
    const max = Math.max(...archive.footprint);
    archive.footprint.forEach((count, cell) => {
      if (!count) return;
      const { x, y } = centers[cell];
      const density = Math.sqrt(count / max);
      const radius = pitch * (1 + density * .7);
      const wash = base.createRadialGradient(x, y, 0, x, y, radius);
      wash.addColorStop(0, 'rgba(133,156,145,' + (.045 + density * .10) + ')');
      wash.addColorStop(1, 'rgba(133,156,145,0)');
      base.fillStyle = wash;
      base.fillRect(x - radius, y - radius, radius * 2, radius * 2);
      base.fillStyle = 'rgba(129,151,140,' + (.12 + density * .23) + ')';
      base.beginPath();
      base.arc(x, y, pitch * (.105 + .22 * density), 0, 2 * Math.PI);
      base.fill();
    });
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    drawMap(currentCells);
  }

  function paintCircle(center, radius, counts, offset, totalCount, ring) {
    let angle = -Math.PI / 2;
    archive.themes.forEach((theme, index) => {
      const count = counts[offset + index];
      if (!count) return;
      const end = angle + Math.PI * 2 * count / totalCount;
      context.beginPath();
      if (!ring && count !== totalCount) context.moveTo(center.x, center.y);
      context.arc(center.x, center.y, radius, angle, end);
      if (ring) {
        context.strokeStyle = theme.color;
        context.stroke();
      } else {
        context.fillStyle = theme.color;
        context.fill();
      }
      angle = end;
    });
  }

  function drawMap(from, to = from, fraction = 0, keys = from?.keys()) {
    if (!mapGeometry || !from) return;
    const { width, height, pitch, centers } = mapGeometry;
    const themeCount = archive.themes.length;
    const counts = new Float32Array(themeCount * 2);
    context.clearRect(0, 0, width, height);
    context.drawImage(background, 0, 0, width, height);
    context.lineWidth = Math.max(.9, pitch * .085);
    const radiusFor = (count) => pitch * .96 * Math.sqrt(count) / (Math.sqrt(count) + 4.4);
    for (const cell of keys) {
      const a = from.get(cell);
      const b = to.get(cell);
      let today = 0;
      let trail = 0;
      for (let index = 0; index < counts.length; index++) {
        const before = a?.[index] || 0;
        counts[index] = before + ((b?.[index] || 0) - before) * fraction;
        if (index < themeCount) today += counts[index];
        else trail += counts[index];
      }
      const radius = radiusFor(today);
      if (trail > 0) {
        const trailRadius = Math.max(radiusFor(trail), today ? radius + pitch * .10 : 0);
        context.globalAlpha = .62 * Math.min(1, trail);
        paintCircle(centers[cell], trailRadius, counts, themeCount, trail, true);
      }
      if (today > 0) {
        context.globalAlpha = .95 * Math.min(1, today);
        paintCircle(centers[cell], radius, counts, 0, today, false);
      }
    }
    context.globalAlpha = 1;
  }

  function renderDay(announce = false) {
    const day = state.day;
    const theme = archive.themes[state.theme];
    const themeName = theme?.name || 'All themes';
    const date = dayFormat.format(timeAt(day));
    const dailyTotal = total(day, ALL_THEMES, 1);
    const windowTotal = total(day, ALL_THEMES, state.span);
    const selectedTotal = total(day, state.theme, state.span);
    const period = state.span === 7 ? 'Past 7 days' : 'This day';
    const fraction = windowTotal ? ' · ' + (100 * selectedTotal / windowTotal).toFixed(1) + '%' : '';
    const quantity = theme ? number.format(selectedTotal) + ' of ' + number.format(windowTotal) + fraction : promptCount(windowTotal);
    const range = windowLabel();
    const iso = isoAt(day);
    const dateLabel = get('date-label');
    dateLabel.dateTime = dateInput.value = iso;
    dateLabel.textContent = date;
    get('day-count').textContent = promptCount(dailyTotal) + ' this day';
    get('history-theme').textContent = themeName;
    get('history-stat').textContent = quantity + ' · ' + period;
    get('window-note').textContent = range + ' · ' + promptCount(windowTotal);
    get('trail-key').hidden = state.span === 1;
    get('previous').disabled = day === 0;
    get('next').disabled = day === archive.last;
    get('clear').hidden = !theme;
    get('empty').textContent = !windowTotal ? 'No matching prompts in this window.' : 'No matches for this theme in this window.';
    get('empty').hidden = selectedTotal > 0;
    timeline.value = day;
    timeline.setAttribute('aria-valuetext', date);
    dateInput.title = 'Jump to a date. Selected ' + date;
    canvas.setAttribute('aria-label', themeName + ' map, ' + range + '. ' + quantity + '.');
    document.documentElement.style.setProperty('--atlas-tone', theme?.color || BLUE);
    for (const row of rows) {
      const count = total(day, row.index, state.span);
      row.count.textContent = number.format(count);
      row.button.setAttribute('aria-pressed', String(row.index === state.theme));
      row.bar.style.setProperty('--share', String(windowTotal ? count / windowTotal : 0));
    }
    updateCursor(day);
    if (announce) get('announcement').textContent = date + '. ' + themeName + '. ' + quantity + '. ' + period + '.';
  }

  function updateMode() {
    document.querySelectorAll('[data-match]').forEach((button) => {
      button.setAttribute('aria-pressed', String(Number(button.dataset.match === 'strong') === state.match));
    });
    document.querySelectorAll('[data-window]').forEach((button) => {
      button.setAttribute('aria-pressed', String(Number(button.dataset.window) === state.span));
    });
    currentCells = cellsForDay(state.day);
    chartHistory();
    renderDay(true);
    if (state.playing) {
      prepareNextDay();
      paintPlayback();
    } else {
      drawMap(currentCells);
    }
  }

  function showPlayState() {
    get('play').setAttribute('aria-pressed', String(state.playing));
    get('play-icon').toggleAttribute('hidden', state.playing);
    get('pause-icon').toggleAttribute('hidden', !state.playing);
    get('play-label').textContent = state.playing ? 'Pause' : 'Play';
  }

  function pause(save = true) {
    if (!state.playing) return;
    window.cancelAnimationFrame(animation);
    state.playing = false;
    showPlayState();
    drawMap(currentCells);
    updateCursor(state.day);
    if (save) {
      renderDay(true);
      writeQuery();
    }
  }

  function goTo(day, save = true) {
    pause(false);
    state.day = Math.max(0, Math.min(archive.last, day));
    currentCells = cellsForDay(state.day);
    renderDay(save);
    drawMap(currentCells);
    if (save) writeQuery();
  }

  function prepareNextDay() {
    nextCells = cellsForDay(Math.min(archive.last, state.day + 1));
    playbackKeys = new Set([...currentCells.keys(), ...nextCells.keys()]);
  }

  function playhead(now) {
    return Math.min(archive.last, playStartDay + (now - playStartTime) * DAYS_PER_SECOND * state.speed / 1000);
  }

  function paintPlayback() {
    // A queued frame's timestamp can predate the Play or theme-selection event.
    const now = performance.now();
    const position = playhead(now);
    const day = Math.floor(position);
    if (day !== state.day) {
      currentCells = day === state.day + 1 ? nextCells : cellsForDay(day);
      state.day = day;
      prepareNextDay();
      renderDay();
      if (now - lastQueryWrite >= 1000) writeQuery();
      if (day === archive.last) {
        pause();
        return;
      }
    }
    if (reducedMotion.matches) {
      drawMap(currentCells);
    } else {
      const fraction = position - day;
      const blend = fraction * fraction * (3 - 2 * fraction);
      drawMap(currentCells, nextCells, blend, playbackKeys);
      updateCursor(position);
    }
  }

  function tick() {
    if (!state.playing) return;
    paintPlayback();
    if (state.playing) animation = window.requestAnimationFrame(tick);
  }

  function play() {
    if (!archive.last) return;
    if (state.day === archive.last) goTo(0, false);
    state.playing = true;
    playStartDay = state.day;
    playStartTime = performance.now();
    prepareNextDay();
    showPlayState();
    animation = window.requestAnimationFrame(tick);
  }

  function selectTheme(index) {
    state.theme = index;
    updateMode();
    writeQuery();
    if (dialog.open) dialog.close();
  }

  function labelSpeed() {
    const label = state.speed + '×';
    get('speed').textContent = label;
    const description = 'Playback speed ' + label + ', ' + (DAYS_PER_SECOND * state.speed) + ' archive days per second. Change speed';
    get('speed').setAttribute('aria-label', description);
    get('speed').title = description;
  }

  // Keep a modal inside the part of an embedded map actually visible on the phone.
  function positionPicker() {
    if (!dialog.open) return;
    const frame = window.frameElement?.getBoundingClientRect();
    const top = frame ? Math.max(0, -frame.top) : 0;
    const bottom = frame ? Math.min(window.innerHeight, hostWindow.innerHeight - frame.top) : window.innerHeight;
    dialog.style.setProperty('--picker-top', top + 8 + 'px');
    dialog.style.setProperty('--picker-height', Math.max(96, Math.min(620, bottom - top - 16)) + 'px');
  }

  function listen() {
    document.querySelector('.skip-link').addEventListener('click', (event) => {
      event.preventDefault();
      document.getElementById('main').focus();
    });
    get('previous').addEventListener('click', () => goTo(state.day - 1));
    get('next').addEventListener('click', () => goTo(state.day + 1));
    timeline.addEventListener('input', () => goTo(Number(timeline.value), false));
    timeline.addEventListener('change', () => { renderDay(true); writeQuery(); });
    dateInput.addEventListener('change', () => {
      const index = indexOfDate(dateInput.value);
      if (index !== null) goTo(index);
    });
    get('play').addEventListener('click', () => state.playing ? pause() : play());
    get('speed').addEventListener('click', () => {
      const now = performance.now();
      if (state.playing) {
        playStartDay = playhead(now);
        playStartTime = now;
      }
      state.speed = SPEEDS[(SPEEDS.indexOf(state.speed) + 1) % SPEEDS.length];
      labelSpeed();
    });
    document.querySelectorAll('[data-match], [data-window]').forEach((button) => {
      button.addEventListener('click', () => {
        if (button.dataset.match) state.match = Number(button.dataset.match === 'strong');
        else state.span = Number(button.dataset.window);
        updateMode();
        writeQuery();
      });
    });
    get('clear').addEventListener('click', () => {
      const selected = rows.find((row) => row.index === state.theme)?.button;
      const mobile = dialog.open;
      selectTheme(ALL_THEMES);
      if (!mobile) selected?.focus();
    });
    get('open-themes').addEventListener('click', () => {
      dialog.append(get('theme-panel'));
      dialog.showModal();
      positionPicker();
      const list = get('theme-list');
      const selected = rows.find((row) => row.index === state.theme)?.button;
      if (selected) {
        const offset = selected.getBoundingClientRect().top - list.getBoundingClientRect().top;
        list.scrollTop += offset - (list.clientHeight - selected.offsetHeight) / 2;
      } else {
        list.scrollTop = 0;
      }
      hostWindow.addEventListener('scroll', positionPicker, true);
      window.addEventListener('resize', positionPicker);
      get('close-themes').focus({ preventScroll: true });
    });
    get('close-themes').addEventListener('click', () => dialog.close());
    dialog.addEventListener('close', () => {
      hostWindow.removeEventListener('scroll', positionPicker, true);
      window.removeEventListener('resize', positionPicker);
      get('desktop-themes').append(get('theme-panel'));
      if (narrow.matches) get('open-themes').focus({ preventScroll: true });
    });
    dialog.addEventListener('click', (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
    });
    narrow.addEventListener('change', () => { if (dialog.open && !narrow.matches) dialog.close(); });
    reducedMotion.addEventListener('change', () => { if (reducedMotion.matches) pause(); });
    document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
    window.addEventListener('pagehide', () => pause());
    new ResizeObserver(sizeMap).observe(canvas);
  }

  async function load() {
    get('loading').hidden = false;
    get('retry').hidden = true;
    get('loading-message').textContent = 'Loading the daily theme map…';
    try {
      const response = await fetch('/demos/data/prompt-themes-daily.json');
      if (!response.ok) throw new Error('Daily archive unavailable');
      archive = indexArchive(await response.json());
    } catch {
      get('loading-message').textContent = 'The daily theme map could not load.';
      get('retry').hidden = false;
      return;
    }
    restoreQuery();
    rows = buildRows();
    buildYears();
    dateInput.min = archive.start;
    dateInput.max = archive.end;
    timeline.max = archive.last;
    labelSpeed();
    updateMode();
    get('loading').hidden = true;
    get('explorer').hidden = false;
    sizeMap();
    listen();
  }

  if (window.self !== window.top) document.documentElement.dataset.embedded = 'true';
  get('retry').addEventListener('click', load);
  load();
})();
