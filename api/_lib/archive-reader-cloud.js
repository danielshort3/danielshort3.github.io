'use strict';

const { randomUUID } = require('node:crypto');
const { awsCredentialsProvider } = require('@vercel/oidc-aws-credentials-provider');
const setPrivateArchiveHeaders = require('./archive-reader-headers');
const { getArchiveFunctionOrigin } = require('./archive-reader-origin');
const { isToolsAdminClaims } = require('./short-links');
const { assertSameOriginRequest, authenticateToolsRequest } = require('./tools-auth-session');

const REGION = 'us-east-2';
const DURATION_SECONDS = 900;
const DEDICATED_ROLE = /^arn:aws:iam::(\d{12}):role\/website-conversation-archive-browser$/;

function invokePolicy(functionArn) {
  return JSON.stringify({
    Version: '2012-10-17',
    Statement: [
      { Effect: 'Allow', Action: 'lambda:InvokeFunctionUrl', Resource: functionArn,
        Condition: { StringEquals: { 'lambda:FunctionUrlAuthType': 'AWS_IAM' } } },
      { Effect: 'Allow', Action: 'lambda:InvokeFunction', Resource: functionArn,
        Condition: { Bool: { 'lambda:InvokedViaFunctionUrl': 'true' } } }
    ]
  });
}

function send(req, res, status, data) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(req.method === 'HEAD' ? undefined : JSON.stringify(data));
}

function withArchiveAdmin(issue) {
  return async (req, res) => {
    setPrivateArchiveHeaders(res);
    if (req.method !== 'POST') {
      res.setHeader('Allow', 'POST');
      return send(req, res, 405, { error: 'Method not allowed.' });
    }
    const fetchSite = req.headers?.['sec-fetch-site'];
    if (fetchSite && fetchSite !== 'same-origin') return send(req, res, 403, { error: 'Same-origin request required.' });
    try {
      assertSameOriginRequest(req);
      const { claims } = await authenticateToolsRequest(req, { allowBearer: true });
      if (!claims?.sub || !isToolsAdminClaims(claims)) return send(req, res, 403, { error: 'Administrator access required.' });
    } catch (err) {
      if (err.code === 'AUTH_ORIGIN_MISMATCH') return send(req, res, 403, { error: 'Same-origin request required.' });
      if (err.code === 'AUTH_UNAUTHORIZED' || err.statusCode === 401) return send(req, res, 401, { error: 'Sign in to continue.' });
      return send(req, res, 503, { error: 'Account verification is temporarily unavailable.' });
    }

    return issue(req, res);
  };
}

function createArchiveSessionHandler({ env = process.env, provider = awsCredentialsProvider } = {}) {
  return withArchiveAdmin(async (req, res) => {
    const url = getArchiveFunctionOrigin(env);
    const roleArn = String(env.ARCHIVE_READER_INVOKE_ROLE_ARN || '').trim();
    const role = DEDICATED_ROLE.exec(roleArn);
    if (env.VERCEL_ENV !== 'production' || env.HOME_ARCHIVE_MODE === 'home-only' || !url || !role) {
      return send(req, res, 503, { error: 'Private archive search is unavailable.' });
    }
    try {
      const credentials = await provider({
        roleArn,
        roleSessionName: 'archive-reader-' + randomUUID(),
        audience: 'sts.amazonaws.com',
        clientConfig: { region: REGION, maxAttempts: 1 },
        durationSeconds: DURATION_SECONDS,
        policy: invokePolicy('arn:aws:lambda:' + REGION + ':' + role[1] + ':function:website-conversation-archive')
      })();
      const { accessKeyId, secretAccessKey, sessionToken } = credentials;
      const expiration = new Date(credentials.expiration);
      const remaining = expiration.getTime() - Date.now();
      if (!/^ASIA[A-Z0-9]{16}$/.test(accessKeyId) || !secretAccessKey || !sessionToken ||
          !(remaining > 0 && remaining <= (DURATION_SECONDS + 5) * 1000)) {
        throw new Error('Invalid archive role session.');
      }
      return send(req, res, 200, {
        url, region: REGION, credentials: { accessKeyId, secretAccessKey, sessionToken, expiration: expiration.toISOString() }
      });
    } catch {
      return send(req, res, 503, { error: 'Private archive search is temporarily unavailable.' });
    }
  });
}

module.exports = createArchiveSessionHandler();
module.exports.createArchiveSessionHandler = createArchiveSessionHandler;
module.exports.withArchiveAdmin = withArchiveAdmin;
module.exports.send = send;
module.exports.REGION = REGION;
