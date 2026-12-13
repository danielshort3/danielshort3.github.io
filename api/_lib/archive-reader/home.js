// Inlined only into the admin frame. The same-origin issuer sees an empty body.
let archiveProvider = homeArchive ? 'Home PC' : 'AWS';
let archiveFailures = 0;
let archiveRetryAt = 0;
let archiveLocalOnly = false;
const archiveSearchRoutes = new WeakMap();

// Keep attribution attached to this specific response. A later request can
// change the badge without changing which service answered an earlier search.
async function reportArchiveSearch(result) {
  try {
    const route = archiveSearchRoutes.get(result);
    if (!route) return;
    archiveSearchRoutes.delete(result);
    const options = {
      method: 'POST', credentials: 'same-origin', cache: 'no-store', referrerPolicy: 'no-referrer',
      redirect: 'error', headers: { 'Content-Type': 'application/json' }, keepalive: true
    };
    let receipt = route.receipt;
    if (!receipt && route.provider === 'aws') {
      const response = await fetch('/api/tools/conversation-archive/home/session', {
        ...options, headers: { ...options.headers, 'X-Archive-Usage': 'aws' }, body: '{}'
      });
      if (!response.ok) return;
      receipt = (await response.json()).receipt;
    }
    if (!receipt) return;
    await fetch('/api/tools/conversation-archive/home/usage', {
      ...options, body: JSON.stringify({ provider: route.provider, reason: route.reason, receipt })
    });
  } catch { /* A missing receipt or failed counter cannot affect the reader. */ }
}

function setCloudHealth(state) {
  const label = { warming: 'Connecting', ok: 'Connected', err: 'Reconnect' }[state];
  for (const button of document.querySelectorAll('.aws-status-badge')) {
    button.dataset.state = state;
    button.textContent = archiveProvider + ' · ' + label;
    button.disabled = state === 'warming';
    button.title = (button.disabled ? 'Connecting to ' : 'Reconnect to ') + archiveProvider;
    button.setAttribute('aria-label', (state === 'ok' ? archiveProvider + ' connected. ' : '') + button.title);
  }
}

async function archiveFetch(url, options, timeout) {
  try {
    return await cloudJson(url, {
      method: 'POST', cache: 'no-store', redirect: 'error', referrerPolicy: 'no-referrer', ...options
    }, timeout);
  } catch (error) {
    if (options.signal.aborted) throw Error('Archive source changed.');
    const reason = ['AbortError', 'TimeoutError'].includes(error?.name) ? 'timeout' :
      error?.name === 'TypeError' ? 'offline' : 'unavailable';
    throw Object.assign(Error('Home search is temporarily unavailable.'), { unavailable: true, reason });
  }
}

async function invokeHomeArchive(action, args, signal, route) {
  const headers = { 'Content-Type': 'application/json' };
  const lease = await archiveFetch('/api/tools/conversation-archive/home/session', {
    signal, credentials: 'same-origin', headers: route ? { ...headers, 'X-Archive-Usage': 'search' } : headers, body: '{}'
  }, 2000);
  if (lease.response.status === 401 || lease.response.status === 403) {
    accessEnded();
    throw Error('Administrator sign-in required.');
  }
  if (!lease.response.ok) {
    throw Object.assign(Error('Home search is unavailable.'), { unavailable: lease.response.status >= 500 });
  }
  if (lease.data.identity !== homeArchive.identity || !/^[\w-]+\.[a-f0-9]{64}$/.test(lease.data.ticket)) {
    throw Error('The archive version changed. Reload the reader.');
  }
  if (route) route.receipt = lease.data.receipt;
  const { response, data } = await archiveFetch(homeArchive.endpoint, {
    signal, credentials: 'omit', headers: { ...headers, Authorization: 'Bearer ' + lease.data.ticket },
    body: JSON.stringify({ ...args, action, snapshot: homeArchive.identity })
  }, ['warmup', 'status'].includes(action) ? 1000 : 4000);
  const mode = response.headers.get('X-Archive-Mode');
  if (mode) archiveLocalOnly = mode === 'home-only';
  if (response.status === 400) throw Object.assign(Error('Invalid archive request.'), { invalidInput: true });
  if (!response.ok) {
    throw Object.assign(Error('Home search could not open the requested data.'), {
      unavailable: response.status >= 500 || response.status === 408 || response.status === 409,
      reason: mode === 'aws-only' ? 'disabled' : [408, 504].includes(response.status) ? 'timeout' : 'unavailable'
    });
  }
  if (data?.snapshot !== homeArchive.identity || !data.result) throw Error('Unexpected home archive response.');
  return data.result;
}

async function invokeArchive(action, args, signal) {
  const route = action === 'search' && args.offset === 0 ? {} : null;
  let reason = homeArchive ? 'circuit-open' : 'aws-only';
  if (homeArchive && (Date.now() >= archiveRetryAt || homeArchive.homeOnly || archiveLocalOnly)) {
    try {
      const value = await invokeHomeArchive(action, args, signal, route);
      archiveProvider = 'Home PC';
      archiveFailures = archiveRetryAt = 0;
      if (route && Array.isArray(value?.hits)) {
        archiveSearchRoutes.set(value, { provider: 'home', reason: 'direct', receipt: route.receipt });
      }
      return value;
    } catch (error) {
      if (signal.aborted || !error.unavailable || homeArchive.homeOnly || archiveLocalOnly) throw error;
      reason = error.reason || 'unavailable';
      if (++archiveFailures >= 2) archiveRetryAt = Date.now() + 30000;
    }
  }
  if (signal.aborted) throw Error('Archive source changed.');
  archiveProvider = 'AWS';
  const value = await invokeCloud(action, homeArchive ? { ...args, snapshot: homeArchive.identity } : args, signal, true);
  if (route && Array.isArray(value?.hits)) {
    archiveSearchRoutes.set(value, { provider: 'aws', reason, receipt: route.receipt });
  }
  return value;
}
