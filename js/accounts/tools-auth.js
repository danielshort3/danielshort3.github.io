(() => {
  'use strict';

  const STORAGE_KEY = 'toolsAuth';
  const LEGACY_STORAGE_KEYS = ['jobTrackerAuth'];
  const STATE_KEY = 'toolsAuthState';
  const VERIFIER_KEY = 'toolsAuthCodeVerifier';
  const RETURN_TO_KEY = 'toolsAuthReturnTo';
  const LOGOUT_RETURN_TO_KEY = 'toolsAuthLogoutReturnTo';
  const PENDING_LOGOUT_KEY = 'toolsAuthPendingLogout';
  const DEFAULT_RETURN_TO = '/#tools';
  const POPUP_STATE_PREFIX = 'toolsAuthPopupState:';
  const AUTH_BROADCAST_KEY = 'toolsAuthBroadcast';
  const POPUP_STATE_TTL_MS = 10 * 60 * 1000;
  const SESSION_API = {
    exchange: '/api/tools/auth/exchange',
    session: '/api/tools/auth/session',
    logout: '/api/tools/auth/logout'
  };
  const SESSION_MODES = new Set(['legacy', 'dual', 'cookie']);
  let authGeneration = 0;
  let authRenewal = null;
  let sessionRestoreBlocked = false;
  let logoutPromise = null;
  // A new tab has no storage event history. Keep silent restoration off
  // until the server clears the cookie or a deliberate sign-in succeeds.
  const logoutPending = () => {
    try { return Boolean(localStorage.getItem(PENDING_LOGOUT_KEY)); } catch { return false; }
  };
  const completeLogout = () => {
    try { localStorage.removeItem(PENDING_LOGOUT_KEY); } catch {}
  };
  try {
    sessionRestoreBlocked = logoutPending() || Boolean(sessionStorage.getItem(LOGOUT_RETURN_TO_KEY));
  } catch {}

  const cancelAuthRenewal = () => {
    authGeneration += 1;
    authRenewal?.controller?.abort();
    authRenewal = null;
  };

  const authOperationIsCurrent = (operation) => !operation
    || (operation.generation === authGeneration && !sessionRestoreBlocked);

  const checkAuthOperation = (operation) => {
    if (authOperationIsCurrent(operation)) return;
    const error = new Error('Authentication changed while the request was pending.');
    error.name = 'AbortError';
    throw error;
  };

  const getConfig = () => {
    const source = document.body || document.documentElement || {};
    const fromDataset = {
      cognitoDomain: (source.dataset.cognitoDomain || '').trim(),
      cognitoClientId: (source.dataset.cognitoClientId || '').trim(),
      cognitoRedirect: (source.dataset.cognitoRedirect || '').trim(),
      cognitoScopes: (source.dataset.cognitoScopes || '').trim(),
      cognitoPrompt: (source.dataset.cognitoPrompt || '').trim(),
      sessionMode: (source.dataset.toolsSessionMode || '').trim().toLowerCase()
    };

    const globalConfig = window.TOOLS_AUTH_CONFIG || {};
    const fallbackRedirect = (() => {
      try {
        return `${window.location.origin}/tools/dashboard`;
      } catch {
        return '';
      }
    })();

    const configuredSessionMode = fromDataset.sessionMode || String(globalConfig.sessionMode || '').trim().toLowerCase();
    return {
      cognitoDomain: fromDataset.cognitoDomain || String(globalConfig.cognitoDomain || '').trim(),
      cognitoClientId: fromDataset.cognitoClientId || String(globalConfig.cognitoClientId || '').trim(),
      cognitoRedirect: fromDataset.cognitoRedirect || String(globalConfig.cognitoRedirect || '').trim() || fallbackRedirect,
      cognitoScopes: fromDataset.cognitoScopes || String(globalConfig.cognitoScopes || '').trim() || 'openid email profile',
      cognitoPrompt: fromDataset.cognitoPrompt || String(globalConfig.cognitoPrompt || '').trim() || 'select_account',
      sessionMode: SESSION_MODES.has(configuredSessionMode) ? configuredSessionMode : 'dual'
    };
  };

  const parseJwt = (token) => {
    try {
      const payload = String(token || '').split('.')[1];
      if (!payload) return null;
      const normalized = payload.replace(/-/g, '+').replace(/_/g, '/');
      const decoded = atob(normalized.padEnd(normalized.length + (4 - normalized.length % 4) % 4, '='));
      return JSON.parse(decoded);
    } catch (err) {
      console.error('[tools-auth] Failed to parse JWT token:', err);
      return null;
    }
  };

  const getAuthClaims = (auth) => {
    if (!auth?.idToken && !auth?.sessionOnly) return {};
    return auth.claims || parseJwt(auth.idToken) || {};
  };

  const getAuthExpiresAt = (auth) => {
    const numeric = Number(auth?.expiresAt) || 0;
    if (numeric) return numeric;
    const claims = getAuthClaims(auth);
    if (claims?.exp) return claims.exp * 1000;
    return 0;
  };

  const normalizeAuth = (auth) => {
    if (!auth?.idToken && !auth?.sessionOnly) return null;
    const claims = getAuthClaims(auth);
    const expiresAt = getAuthExpiresAt({ ...auth, claims });
    return {
      ...auth,
      claims,
      expiresAt
    };
  };

  const authIsValid = (auth) => {
    if (!auth || (!auth.idToken && !auth.sessionOnly)) return false;
    const expiresAt = getAuthExpiresAt(auth);
    if (!expiresAt) return false;
    if (Date.now() > expiresAt - 60 * 1000) return false;
    return true;
  };

  const loadAuthFromKey = (key) => {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || (!parsed.idToken && !parsed.sessionOnly)) return null;
      return parsed;
    } catch (err) {
      console.error('[tools-auth] Failed to parse auth from storage key "' + key + '":', err);
      return null;
    }
  };

  const loadAuth = () => {
    const primary = normalizeAuth(loadAuthFromKey(STORAGE_KEY));
    if (authIsValid(primary)) return primary;

    for (const legacyKey of LEGACY_STORAGE_KEYS) {
      const legacy = normalizeAuth(loadAuthFromKey(legacyKey));
      if (authIsValid(legacy)) {
        saveAuth(legacy);
        return legacy;
      }
    }

    return null;
  };

  // Keep getAuth() valid-only for UI access checks, but retain expired tokens
  // privately so their refresh token can renew the bearer before an API call.
  const loadRefreshCandidate = () => {
    for (const key of [STORAGE_KEY, ...LEGACY_STORAGE_KEYS]) {
      const auth = normalizeAuth(loadAuthFromKey(key));
      if (auth?.idToken && !auth.sessionOnly && auth.refreshToken) return { key, auth };
    }
    return null;
  };

  const saveAuth = (auth) => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(auth));
    } catch {}
  };

  const clearAllAuth = () => {
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {}
    LEGACY_STORAGE_KEYS.forEach((key) => {
      try {
        localStorage.removeItem(key);
      } catch {}
    });
    try {
      Object.keys(localStorage)
        .filter((key) => String(key || '').startsWith(POPUP_STATE_PREFIX))
        .forEach((key) => localStorage.removeItem(key));
    } catch {}
    try {
      sessionStorage.removeItem(STATE_KEY);
      sessionStorage.removeItem(VERIFIER_KEY);
      sessionStorage.removeItem(RETURN_TO_KEY);
    } catch {}
  };

  const randomBase64Url = (size = 32) => {
    const buffer = new Uint8Array(size);
    crypto.getRandomValues(buffer);
    const binary = String.fromCharCode(...buffer);
    return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  };

  const sha256 = async (plain) => {
    const encoder = new TextEncoder();
    const data = encoder.encode(plain);
    const digest = await crypto.subtle.digest('SHA-256', data);
    return new Uint8Array(digest);
  };

  const savePopupState = ({ state, verifier, returnTo }) => {
    if (!state || !verifier) return;
    try {
      localStorage.setItem(`${POPUP_STATE_PREFIX}${state}`, JSON.stringify({
        verifier,
        returnTo: normalizeReturnTo(returnTo || ''),
        createdAt: Date.now()
      }));
    } catch {}
  };

  const loadPopupState = (state) => {
    const key = `${POPUP_STATE_PREFIX}${String(state || '')}`;
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      localStorage.removeItem(key);
      const createdAt = Number(parsed?.createdAt) || 0;
      if (!createdAt || Date.now() - createdAt > POPUP_STATE_TTL_MS) return null;
      const verifier = String(parsed?.verifier || '').trim();
      if (!verifier) return null;
      return {
        verifier,
        returnTo: normalizeReturnTo(parsed?.returnTo || '')
      };
    } catch {
      try {
        localStorage.removeItem(key);
      } catch {}
      return null;
    }
  };

  const dispatchAuthChanged = (source) => {
    try {
      document.dispatchEvent(new CustomEvent('tools:auth-changed', { detail: { source: source || 'tools-auth' } }));
    } catch {}
  };

  const broadcastAuthChanged = (source) => {
    try {
      localStorage.setItem(AUTH_BROADCAST_KEY, JSON.stringify({
        source: source || 'tools-auth',
        at: Date.now()
      }));
    } catch {}
    dispatchAuthChanged(source);
  };

  const notifyOpenerAuthComplete = () => {
    try {
      if (window.opener && !window.opener.closed) {
        window.opener.postMessage({ type: 'tools-auth:complete', source: 'tools-auth-popup' }, window.location.origin);
      }
    } catch {}
  };

  const buildAuthorizeUrl = async (config, options = {}) => {
    const verifier = randomBase64Url(48);
    const challengeBytes = await sha256(verifier);
    checkAuthOperation(options.operation);
    const challenge = btoa(String.fromCharCode(...challengeBytes))
      .replace(/\+/g, '-')
      .replace(/\//g, '_')
      .replace(/=+$/, '');
    const authState = randomBase64Url(16);
    if (options.mode === 'popup') {
      savePopupState({ state: authState, verifier, returnTo: options.returnTo || '' });
    } else {
      sessionStorage.setItem(STATE_KEY, authState);
      sessionStorage.setItem(VERIFIER_KEY, verifier);
    }

    const params = new URLSearchParams({
      response_type: 'code',
      client_id: config.cognitoClientId,
      redirect_uri: config.cognitoRedirect,
      scope: config.cognitoScopes,
      code_challenge_method: 'S256',
      code_challenge: challenge,
      state: authState
    });
    const authPrompt = String(options.prompt || config.cognitoPrompt || '').trim();
    if (authPrompt) params.set('prompt', authPrompt);
    return `https://${config.cognitoDomain}/oauth2/authorize?${params.toString()}`;
  };

  const exchangeCodeForTokens = async (config, code, verifierOverride, operation) => {
    const verifier = String(verifierOverride || sessionStorage.getItem(VERIFIER_KEY) || '').trim();
    if (!verifierOverride) {
      sessionStorage.removeItem(VERIFIER_KEY);
      sessionStorage.removeItem(STATE_KEY);
    }
    if (!verifier) throw new Error('Missing PKCE verifier.');

    const params = new URLSearchParams({
      grant_type: 'authorization_code',
      client_id: config.cognitoClientId,
      redirect_uri: config.cognitoRedirect,
      code,
      code_verifier: verifier
    });

    const res = await fetch(`https://${config.cognitoDomain}/oauth2/token`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: params.toString()
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(text || 'Unable to exchange auth code.');
    }
    const data = await res.json();
    if (!data.id_token) throw new Error('Missing id_token from auth response.');
    const claims = parseJwt(data.id_token) || {};
    const expiresAt = claims.exp ? claims.exp * 1000 : Date.now() + (data.expires_in || 3600) * 1000;
    const auth = normalizeAuth({
      idToken: data.id_token,
      accessToken: data.access_token,
      refreshToken: data.refresh_token,
      expiresAt,
      claims
    });
    if (!auth) throw new Error('Unable to save auth.');
    return persistAuthForSessionMode(config, auth, operation);
  };

  const sessionAuthFromResponse = (data) => {
    const expiresAt = Number(data?.expiresAt) * 1000;
    const user = data?.user || {};
    if (!expiresAt || !user.sub) return null;
    return normalizeAuth({
      sessionOnly: true,
      expiresAt,
      claims: {
        sub: String(user.sub || '').trim(),
        email: String(user.email || '').trim(),
        email_verified: user.emailVerified === true || user.emailVerified === 'true',
        name: String(user.name || '').trim(),
        'cognito:groups': Array.isArray(user.groups) ? user.groups : []
      }
    });
  };

  const establishServerSession = async (auth, operation) => {
    checkAuthOperation(operation);
    if (!auth?.idToken) throw new Error('Missing ID token for session exchange.');
    const res = await fetch(SESSION_API.exchange, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { Authorization: `Bearer ${auth.idToken}` },
      ...(operation?.controller ? { signal: operation.controller.signal } : {})
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(String(data?.error || `Unable to establish server session (${res.status}).`));
    }
    const data = await res.json();
    const sessionAuth = sessionAuthFromResponse(data);
    if (!sessionAuth) throw new Error('Invalid server session response.');
    return sessionAuth;
  };

  const persistAuthForSessionMode = async (config, auth, operation) => {
    checkAuthOperation(operation);
    const mode = String(config?.sessionMode || 'dual');
    if (mode === 'legacy') {
      saveAuth(auth);
      return auth;
    }
    try {
      const sessionAuth = await establishServerSession(auth, operation);
      checkAuthOperation(operation);
      const next = mode === 'cookie'
        ? sessionAuth
        : normalizeAuth({
            ...auth,
            serverSession: true,
            serverSessionExpiresAt: sessionAuth.expiresAt
          });
      saveAuth(next);
      return next;
    } catch (err) {
      checkAuthOperation(operation);
      if (mode === 'cookie') throw err;
      saveAuth(auth);
      return auth;
    }
  };

  const refreshTokens = async (config, auth, operation) => {
    const refreshToken = String(auth?.refreshToken || '').trim();
    if (!refreshToken) throw new Error('Missing refresh token.');

    const params = new URLSearchParams({
      grant_type: 'refresh_token',
      client_id: config.cognitoClientId,
      refresh_token: refreshToken
    });

    const res = await fetch(`https://${config.cognitoDomain}/oauth2/token`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: params.toString(),
      ...(operation?.controller ? { signal: operation.controller.signal } : {})
    });
    checkAuthOperation(operation);
    if (!res.ok) {
      const error = new Error('Unable to refresh session.');
      error.status = res.status;
      throw error;
    }
    const data = await res.json();
    if (!data.id_token) throw new Error('Missing id_token from refresh response.');
    const claims = parseJwt(data.id_token) || {};
    const expiresAt = claims.exp ? claims.exp * 1000 : Date.now() + (data.expires_in || 3600) * 1000;
    const next = normalizeAuth({
      ...auth,
      idToken: data.id_token,
      accessToken: data.access_token || auth.accessToken,
      refreshToken: data.refresh_token || auth.refreshToken,
      expiresAt,
      claims
    });
    if (!authIsValid(next)) throw new Error('Invalid refreshed session.');
    return persistAuthForSessionMode(config, next, operation);
  };

  const isAccountCallbackPath = (pathname) => /^\/(?:tools\/dashboard|pages\/tools-dashboard|tools-dashboard)(?:\.html)?\/?$/.test(pathname);

  const normalizeReturnTo = (value) => {
    const raw = String(value || '').trim();
    if (!raw) return '';
    try {
      const url = new URL(raw, window.location.origin);
      if (url.origin !== window.location.origin) return '';
      // Keep the registered callback as plumbing, never a dashboard destination.
      if (isAccountCallbackPath(url.pathname)) return DEFAULT_RETURN_TO;
      return `${url.pathname}${url.search}${url.hash}`;
    } catch {
      return '';
    }
  };

  const getLogoutReturnTo = () => {
    try {
      const stored = sessionStorage.getItem(LOGOUT_RETURN_TO_KEY);
      return stored ? (normalizeReturnTo(stored) || DEFAULT_RETURN_TO) : '';
    } catch {
      return '';
    }
  };

  const signIn = async (options = {}) => {
    const config = getConfig();
    if (!config.cognitoDomain || !config.cognitoClientId || !config.cognitoRedirect) {
      throw new Error('Cognito settings are missing.');
    }
    // Let the browser finish its hosted logout before starting another login.
    // A late website logout response must never clear a newly established cookie.
    if (logoutPromise || getLogoutReturnTo()) {
      await (logoutPromise || signOut());
      return { mode: 'redirect' };
    }
    cancelAuthRenewal();
    sessionRestoreBlocked = false;
    const operation = { generation: authGeneration };

    const returnTo = normalizeReturnTo(options.returnTo || `${window.location.pathname}${window.location.search}${window.location.hash}`) || DEFAULT_RETURN_TO;
    const mode = options.mode === 'popup' ? 'popup' : 'redirect';
    let popup = null;
    if (mode === 'popup') {
      popup = window.open('', 'tools-auth-sign-in', 'popup,width=520,height=720');
      if (!popup) {
        throw new Error('Sign-in popup was blocked. Allow popups for this site, then try again.');
      }
      try {
        popup.document.title = 'Signing in...';
        popup.document.body.innerHTML = '<p style="font:16px system-ui,sans-serif;padding:24px;">Opening sign-in...</p>';
      } catch {}
    }

    if (mode !== 'popup' && returnTo) {
      try {
        sessionStorage.setItem(RETURN_TO_KEY, returnTo);
      } catch {}
    }

    let url;
    try {
      url = await buildAuthorizeUrl(config, { mode, returnTo, operation });
      checkAuthOperation(operation);
    } catch (err) {
      if (mode === 'popup') {
        try { popup.close(); } catch {}
      }
      throw err;
    }
    if (mode === 'popup') {
      try {
        popup.location.href = url;
        popup.focus();
      } catch (err) {
        try { popup.close(); } catch {}
        throw new Error(err?.message || 'Unable to open sign-in popup.');
      }
      return { mode: 'popup', popup };
    }

    window.location.assign(url);
    return { mode: 'redirect' };
  };

  const handleRedirect = async () => {
    const params = new URLSearchParams(window.location.search);
    const code = params.get('code');
    const logoutReturnTo = getLogoutReturnTo();
    const callback = new URL(getConfig().cognitoRedirect, window.location.origin);
    if (!code && logoutReturnTo && callback.origin === window.location.origin && callback.pathname === window.location.pathname) {
      cancelAuthRenewal();
      sessionRestoreBlocked = true;
      clearAllAuth();
      sessionStorage.removeItem(LOGOUT_RETURN_TO_KEY);
      // Logout returns signed out; it must not immediately start authorization.
      window.location.replace(logoutReturnTo);
      return { handled: true, redirected: true, signedOut: true };
    }
    const returnedState = params.get('state') || '';
    const storedState = sessionStorage.getItem(STATE_KEY) || '';
    const popupState = returnedState ? loadPopupState(returnedState) : null;
    if (!code) return { handled: false };
    if (!popupState && storedState && returnedState && storedState !== returnedState) {
      throw new Error('Auth state mismatch.');
    }

    const config = getConfig();
    cancelAuthRenewal();
    sessionRestoreBlocked = false;
    logoutPromise = null;
    await exchangeCodeForTokens(config, code, popupState?.verifier, { generation: authGeneration });
    completeLogout();

    params.delete('code');
    params.delete('state');
    const nextQuery = params.toString();
    const nextUrl = nextQuery ? `${window.location.pathname}?${nextQuery}` : window.location.pathname;
    window.history.replaceState({}, document.title, nextUrl);

    if (popupState) {
      broadcastAuthChanged('tools-auth-popup');
      notifyOpenerAuthComplete();
      try {
        window.close();
      } catch {}
      return { handled: true, redirected: false, popup: true };
    }

    const returnTo = normalizeReturnTo(sessionStorage.getItem(RETURN_TO_KEY) || '')
      || (isAccountCallbackPath(window.location.pathname) ? DEFAULT_RETURN_TO : '');
    try {
      sessionStorage.removeItem(RETURN_TO_KEY);
    } catch {}

    if (returnTo && returnTo !== `${window.location.pathname}${window.location.search}${window.location.hash}`) {
      window.location.replace(returnTo);
      return { handled: true, redirected: true };
    }

    return { handled: true, redirected: false };
  };

  window.addEventListener('message', (event) => {
    if (event.origin !== window.location.origin) return;
    if (event.data?.type !== 'tools-auth:complete') return;
    if (logoutPromise || getLogoutReturnTo()) return;
    cancelAuthRenewal();
    sessionRestoreBlocked = false;
    logoutPromise = null;
    dispatchAuthChanged('tools-auth-message');
  });

  const syncPeerAuth = () => {
    cancelAuthRenewal();
    if (logoutPromise || getLogoutReturnTo()) return;
    sessionRestoreBlocked = !loadAuth() && !loadRefreshCandidate();
    dispatchAuthChanged('tools-auth-storage');
  };

  window.addEventListener('storage', (event) => {
    if (event.key === STORAGE_KEY || LEGACY_STORAGE_KEYS.includes(event.key) || event.key === null
      || (event.key === AUTH_BROADCAST_KEY && event.newValue)) syncPeerAuth();
  });

  const getUser = (auth) => {
    const claims = getAuthClaims(auth);
    return {
      sub: String(claims.sub || '').trim(),
      email: String(claims.email || '').trim(),
      name: String(claims.name || claims['cognito:username'] || '').trim()
    };
  };

  const normalizeStringList = (value) => {
    if (Array.isArray(value)) {
      return value
        .map((entry) => String(entry || '').trim().toLowerCase())
        .filter(Boolean);
    }

    const raw = String(value || '').trim();
    if (!raw) return [];

    if (raw.startsWith('[') && raw.endsWith(']')) {
      try {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          return parsed
            .map((entry) => String(entry || '').trim().toLowerCase())
            .filter(Boolean);
        }
      } catch {}
    }

    return raw
      .split(/[\s,]+/g)
      .map((entry) => entry.trim().toLowerCase())
      .filter(Boolean);
  };

  const getClaimGroups = (auth) => {
    const claims = getAuthClaims(auth);
    const groups = claims['cognito:groups'] || claims.groups || claims.group;
    return normalizeStringList(groups);
  };

  const getConfiguredAdminGroups = () => {
    const config = window.TOOLS_AUTH_CONFIG || {};
    const configured = normalizeStringList(config.adminGroups);
    if (configured.length) return configured;
    return ['admin', 'admins'];
  };

  const getConfiguredAdminEmails = () => {
    const config = window.TOOLS_AUTH_CONFIG || {};
    return normalizeStringList(config.adminEmails);
  };

  const isAdmin = (authInput) => {
    const auth = normalizeAuth(authInput || loadAuth());
    if (!authIsValid(auth)) return false;

    const adminGroups = new Set(getConfiguredAdminGroups());
    const claimGroups = getClaimGroups(auth);
    if (claimGroups.some((group) => adminGroups.has(group))) return true;

    const adminEmails = new Set(getConfiguredAdminEmails());
    if (adminEmails.size) {
      const claims = getAuthClaims(auth);
      const emailVerified = claims.email_verified === true || claims.email_verified === 'true';
      const email = String(getUser(auth).email || '').trim().toLowerCase();
      if (emailVerified && email && adminEmails.has(email)) return true;
    }

    return false;
  };

  const getAuth = () => loadAuth();

  const renewAuth = async (config, operation) => {
    const candidate = loadRefreshCandidate();
    if (candidate) {
      try {
        const refreshed = await refreshTokens(config, candidate.auth, operation);
        return authOperationIsCurrent(operation) ? refreshed : null;
      } catch (err) {
        if (!authOperationIsCurrent(operation)) return null;
        // A temporary network/server error must not destroy the refresh token.
        if (err.status !== 400 && err.status !== 401) return null;
        for (const key of [STORAGE_KEY, ...LEGACY_STORAGE_KEYS]) {
          if (loadAuthFromKey(key)?.refreshToken === candidate.auth.refreshToken) {
            try { localStorage.removeItem(key); } catch {}
          }
        }
      }
    }
    if (config.sessionMode === 'legacy') return null;
    try {
      const res = await fetch(SESSION_API.session, {
        method: 'GET',
        credentials: 'same-origin',
        ...(operation.controller ? { signal: operation.controller.signal } : {})
      });
      if (!res.ok) return null;
      const restored = sessionAuthFromResponse(await res.json());
      if (!authOperationIsCurrent(operation) || !authIsValid(restored)) return null;
      saveAuth(restored);
      return restored;
    } catch {
      return null;
    }
  };

  const ensureFreshAuth = async () => {
    if (sessionRestoreBlocked || logoutPending()) return null;
    const current = loadAuth();
    if (authIsValid(current)) return current;
    if (authRenewal) return authRenewal.promise;
    const operation = {
      generation: authGeneration,
      controller: typeof AbortController === 'function' ? new AbortController() : null
    };
    operation.promise = renewAuth(getConfig(), operation).finally(() => {
      if (authRenewal === operation) authRenewal = null;
    });
    authRenewal = operation;
    return operation.promise;
  };

  const fetchWithAuth = async (url, options = {}) => {
    const { requireIdToken = false, ...fetchOptions } = options;
    const generation = authGeneration;
    const auth = await ensureFreshAuth();
    if (!auth || generation !== authGeneration || sessionRestoreBlocked) throw new Error('Not authenticated.');
    if (requireIdToken && (auth.sessionOnly || !auth.idToken)) {
      const error = new Error('Sign in again to reconnect this tool.');
      error.code = 'TOOLS_ID_TOKEN_REQUIRED';
      error.status = 401;
      throw error;
    }
    const headers = new Headers(options.headers || {});
    const target = new URL(String(url || ''), window.location.origin);
    const sameOrigin = target.origin === window.location.origin;
    if (auth.sessionOnly && !sameOrigin) {
      throw new Error('Cookie-only tools sessions require a same-origin API proxy for this request.');
    }
    // Dual mode deliberately keeps sending the verified ID token during the
    // migration. The server still authenticates the cookie first, but can use
    // this header if the browser cookie was cleared or expired between calls.
    if (!auth.sessionOnly && auth.idToken && !headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${auth.idToken}`);
    }
    const credentials = sameOrigin ? 'same-origin' : options.credentials;
    const res = await fetch(url, { ...fetchOptions, headers, credentials });
    return res;
  };

  const signOut = () => {
    if (logoutPromise) return logoutPromise;
    sessionRestoreBlocked = true;
    cancelAuthRenewal();
    try { localStorage.setItem(PENDING_LOGOUT_KEY, '1'); } catch {}
    clearAllAuth();
    const config = getConfig();
    const previousPage = getLogoutReturnTo()
      || normalizeReturnTo(`${window.location.pathname}${window.location.search}${window.location.hash}`)
      || DEFAULT_RETURN_TO;
    const returnPage = new URL(previousPage, window.location.origin);
    // A saved-session selector belongs to the old account. The next account
    // should resume its own work instead of requesting that account's session.
    returnPage.searchParams.delete('session');
    const returnTo = `${returnPage.pathname}${returnPage.search}${returnPage.hash}`;
    try {
      sessionStorage.setItem(LOGOUT_RETURN_TO_KEY, returnTo);
    } catch {}
    logoutPromise = fetch(SESSION_API.logout, {
      method: 'POST',
      credentials: 'same-origin',
      keepalive: true
    }).then((res) => {
      if (!res.ok) throw new Error('Unable to finish signing out. Please try again.');
      completeLogout();
      if (!config.cognitoDomain || !config.cognitoClientId) {
        sessionStorage.removeItem(LOGOUT_RETURN_TO_KEY);
        return { redirected: false };
      }
      // Cognito has its own browser cookie, separate from the website session.
      // Use an exact registered logout URI, then restore the original page there.
      const params = new URLSearchParams({
        client_id: config.cognitoClientId,
        logout_uri: config.cognitoRedirect
      });
      window.location.assign(`https://${config.cognitoDomain}/logout?${params.toString()}`);
      return { redirected: true };
    }).catch(() => {
      logoutPromise = null;
      throw new Error('Unable to finish signing out. Please try again.');
    });
    return logoutPromise;
  };

  window.ToolsAuth = {
    getConfig,
    getAuth,
    getUser,
    authIsValid,
    isAdmin,
    signIn,
    signOut,
    handleRedirect,
    ensureFreshAuth,
    fetchWithAuth
  };
})();
