'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const { createRequire } = require('node:module');
const vm = require('node:vm');
const aws = require('@aws-sdk/client-dynamodb');

async function run(){
  const filename = require.resolve('../../api/_lib/short-links-endpoints/health');
  const nativeRequire = createRequire(filename);
  const mod = { exports: {} };
  const states = {
    tools: { TimeToLiveStatus: 'ENABLED', AttributeName: 'ttl' },
    links: { TimeToLiveStatus: 'ENABLED', AttributeName: 'expiresAt' },
    clicks: { TimeToLiveStatus: 'DISABLED' }
  };
  const reads = [];
  function clientFor(role){
    return { async send(command){
      const name = command.input.TableName;
      reads.push({ role, name });
      assert.equal(role, name === 'tools' ? 'tools' : 'links');
      if (command instanceof aws.DescribeTableCommand) return { Table: { TableName: name, TableStatus: 'ACTIVE' } };
      assert(command instanceof aws.DescribeTimeToLiveCommand, 'Only table metadata can be read.');
      if (states[name] instanceof Error) throw states[name];
      return { TimeToLiveDescription: states[name] };
    } };
  }
  const mock = {
    '@aws-sdk/client-dynamodb': { ...aws, DynamoDBClient: class { constructor(){ return clientFor('links'); } } },
    '../short-links-store': {
      CLICK_TTL_ATTRIBUTE: 'expiresAt', getRequiredEnv: () => ({ region: 'test', tableName: 'links' }),
      getAwsCredentialConfig: () => ({ source: 'fixture' }), getAwsCredentialEnvInfo: () => ({})
    },
    '../tools-store-ddb': { getExpiringTable: () => ({ client: clientFor('tools'), tableName: 'tools', ttlAttribute: 'ttl' }) },
    '../short-links': {
      authorizeAdminRequest: async (req, res) => { if (!req.authorized) res.statusCode = 401; return req.authorized; },
      sendJson: (res, status, body) => { res.statusCode = status; res.data = body; }
    }
  };
  const env = { SHORTLINKS_DDB_CLICKS_TABLE: 'clicks' };
  vm.runInNewContext(fs.readFileSync(filename, 'utf8'), {
    require: name => mock[name] || nativeRequire(name), module: mod,
    process: { env }, AbortSignal
  }, { filename });
  async function check(authorized = true){
    const res = {};
    await mod.exports({ method: 'GET', authorized }, res);
    return res;
  }
  assert.equal((await check(false)).statusCode, 401);
  assert.equal(reads.length, 0);
  const first = (await check()).data;
  assert(first.clicks.ok && first.locationRetention.ready);
  assert.equal(first.locationRetention.toolsTable.configuredAttribute, 'ttl');
  assert.equal(first.locationRetention.primaryLinksTable.attribute, 'expiresAt');
  assert(first.locationRetention.primaryLinksTable.ready);
  states.tools = Object.assign(new Error('private fixture role or table'), { name: 'AccessDeniedException' });
  const denied = (await check()).data;
  assert.equal(denied.locationRetention.toolsTable.reason, 'access-denied');
  assert.equal(denied.locationRetention.ready, false);
  assert(denied.locationRetention.primaryLinksTable.ready && denied.clicks.ok && !denied.degraded);
  assert(!JSON.stringify(denied).includes('private fixture'));
  states.tools = { TimeToLiveStatus: 'ENABLED', AttributeName: 'oldTTL' };
  states.links = { TimeToLiveStatus: 'ENABLING', AttributeName: 'expiresAt' };
  states.clicks = { TimeToLiveStatus: 'ENABLED', AttributeName: 'expiresAt' };
  const changing = (await check()).data;
  assert.equal(changing.locationRetention.ready, false);
  assert.equal(changing.locationRetention.primaryLinksTable.ready, false);
  assert.equal(changing.locationRetention.toolsTable.attribute, 'oldTTL');
  assert(changing.clicks.degraded && changing.degraded);
  env.SHORTLINKS_LOCATION_STORE = 'professional-blob';
  const blob = (await check()).data.locationRetention;
  assert.equal(blob.activeStore, 'professional-blob');
  assert.equal(blob.verification, 'per-object-expiration');
  assert.equal(blob.ready, null);
  console.log('Short Links health passed: scoped role probes, sanitized TTL failures, readiness and independent click retention.');
}

if (require.main === module) run().catch(error => { console.error(error); process.exitCode = 1; });
