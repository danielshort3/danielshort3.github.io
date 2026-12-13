// Inlined only into the admin frame. The same-origin issuer sees an empty body.
let archiveProvider = 'Home PC';
let archiveFailures = 0;
let archiveRetryAt = 0;
let archiveLocalOnly = false;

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
  } catch {
    if (options.signal.aborted) throw Error('Archive source changed.');
    throw Object.assign(Error('Home search is temporarily unavailable.'), { unavailable: true });
  }
}

async function invokeHomeArchive(action, args, signal) {
  const headers = { 'Content-Type': 'application/json' };
  const lease = await archiveFetch('/api/tools/conversation-archive/home/session', {
    signal, credentials: 'same-origin', headers, body: '{}'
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
  const { response, data } = await archiveFetch(homeArchive.endpoint, {
    signal, credentials: 'omit', headers: { ...headers, Authorization: 'Bearer ' + lease.data.ticket },
    body: JSON.stringify({ ...args, action, snapshot: homeArchive.identity })
  }, ['warmup', 'status'].includes(action) ? 1000 : 4000);
  const mode = response.headers.get('X-Archive-Mode');
  if (mode) archiveLocalOnly = mode === 'home-only';
  if (response.status === 400) throw Object.assign(Error('Invalid archive request.'), { invalidInput: true });
  if (!response.ok) {
    throw Object.assign(Error('Home search could not open the requested data.'), {
      unavailable: response.status >= 500 || response.status === 408 || response.status === 409
    });
  }
  if (data?.snapshot !== homeArchive.identity || !data.result) throw Error('Unexpected home archive response.');
  return data.result;
}

async function invokeArchive(action, args, signal) {
  if (Date.now() >= archiveRetryAt || homeArchive.homeOnly || archiveLocalOnly) {
    try {
      const value = await invokeHomeArchive(action, args, signal);
      archiveProvider = 'Home PC';
      archiveFailures = archiveRetryAt = 0;
      return value;
    } catch (error) {
      if (signal.aborted || !error.unavailable || homeArchive.homeOnly || archiveLocalOnly) throw error;
      if (++archiveFailures >= 2) archiveRetryAt = Date.now() + 30000;
    }
  }
  if (signal.aborted) throw Error('Archive source changed.');
  archiveProvider = 'AWS';
  return invokeCloud(action, { ...args, snapshot: homeArchive.identity }, signal, true);
}
