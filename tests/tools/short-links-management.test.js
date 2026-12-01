'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { createRequire } = require('module');
const management = require('../../api/_lib/short-links-management');
const helpers = require('../../api/_lib/short-links');
const sessions = require('../../api/_lib/tools-auth-session');
const store = require('../../api/_lib/short-links-store');
const redirect = require('../../api/go/[...slug]');

function loadModule(relative, overrides){
  const filename = path.resolve(__dirname, '../..', relative);
  const localRequire = createRequire(filename);
  const module = { exports: {} };
  vm.runInNewContext(fs.readFileSync(filename, 'utf8'), {
    module, exports: module.exports,
    require: name => Object.prototype.hasOwnProperty.call(overrides, name) ? overrides[name] : localRequire(name),
    Buffer, URL, URLSearchParams, Date, console, process, setTimeout, clearTimeout
  }, { filename });
  return module.exports;
}

function response(){
  return {
    headers: {}, statusCode: 0,
    setHeader(key, value){ this.headers[key] = value; },
    end(value){ this.raw = value || ''; try { this.body = JSON.parse(value); } catch {} }
  };
}

async function call(handler, method, url, body, headers = { 'x-admin-token': 'short-links-test-only' }){
  const res = response();
  await handler({ method, url, body, headers: { host: 'example.test', ...headers } }, res);
  return res;
}

// Exercise allocation and redirects against the actual storage commands. Honor
// the exact-key and folded-key admission conditions before applying any writes.
function applyRetirementTransaction(rows, {TransactItems}){
  for (const item of TransactItems) {
    const op = item.Put || item.Update || item.Delete || item.ConditionCheck;
    const key = (op.Key || op.Item).slug;
    const current = rows.get(key);
    const condition = op.ConditionExpression || '';
    const expected = op.ExpressionAttributeValues;
    const guard = ['SET #rowType = #rowType','REMOVE #rowType'].includes(op.UpdateExpression);
    const rejected = (condition === 'attribute_not_exists(#slug)' && current) ||
      (guard && (!current || Object.hasOwn(current,'entityType') !== (op.UpdateExpression === 'SET #rowType = #rowType'))) ||
      (guard && expected[':resume'] && (current?.entityType !== 'resume' || current?.removedAt || current?.removalPending)) ||
      (guard && expected[':owner'] && current?.batchId === expected[':owner'] && (!current.entityType || current.entityType === 'link')) ||
      (condition.startsWith('attribute_not_exists(#retired) AND') && current?.retired === true) ||
      (condition.includes('attribute_not_exists(#batch)') && Boolean(current?.batchId)) ||
      (condition.includes('#batch = :batch') && current?.batchId !== expected[':batch']) ||
      (item.Delete && condition.includes('#type = :link') && current?.entityType && current.entityType !== 'link') ||
      (condition.includes('#owner = :owner') && current?.batchId !== expected[':owner']);
    if (rejected) throw Object.assign(new Error('ConditionalCheckFailed'), {
      name:'TransactionCanceledException', CancellationReasons:[{Code:'ConditionalCheckFailed'}]
    });
  }
  for (const {Put, Update, Delete} of TransactItems) {
    if (Put) rows.set(Put.Item.slug, {...Put.Item});
    if (Delete) rows.delete(Delete.Key.slug);
    if (!Update) continue;
    const current = rows.get(Update.Key.slug) || {};
    const values = Update.ExpressionAttributeValues;
    const row = {...Update.Key, ...current};
    if (values[':retiredLink']) {
      Object.assign(row,{ entityType:values[':retiredLink'], retiredPage:values[':page'] });
      for (const [alias, name] of Object.entries(Update.ExpressionAttributeNames)) {
        if (alias.startsWith('#old_')) delete row[name];
      }
    } else if (Update.UpdateExpression.includes('#retired = :true')) {
      assert(Update.UpdateExpression.includes('#canonical = if_not_exists(#canonical, :lower)'));
      Object.assign(row, {retired:true, entityType:'slugReservation', slugLower:values[':lower'],
        canonicalSlug:current.canonicalSlug ?? values[':lower']});
    } else if (values[':reservationType']) {
      assert(Update.UpdateExpression.includes('#canonicalSlug = if_not_exists(#canonicalSlug, :canonicalSlug)'));
      Object.assign(row, {entityType:'slugReservation', canonicalSlug:current.canonicalSlug ?? values[':canonicalSlug']});
    } else if (values[':destination']) {
      Object.assign(row, {entityType:'link', destination:values[':destination'], updatedAt:values[':updatedAt']});
    }
    rows.set(row.slug, row);
  }
}

async function run(){
  const priorEnv = {};
  for (const key of ['SHORTLINKS_ADMIN_TOKEN', 'TOOLS_SESSION_SECRET', 'TOOLS_SESSION_SECRETS', 'TOOLS_ADMIN_EMAILS', 'TOOLS_ADMIN_GROUPS', 'SHORTLINKS_DDB_TABLE', 'SHORTLINKS_DDB_CLICKS_TABLE', 'AWS_REGION']) {
    priorEnv[key] = process.env[key];
  }
  process.env.SHORTLINKS_ADMIN_TOKEN = 'short-links-test-only';
  process.env.TOOLS_SESSION_SECRET = 'a'.repeat(64);
  delete process.env.TOOLS_SESSION_SECRETS;
  delete process.env.TOOLS_ADMIN_EMAILS;
  delete process.env.TOOLS_ADMIN_GROUPS;
  process.env.SHORTLINKS_DDB_TABLE = 'short-links-test';
  process.env.AWS_REGION = 'us-east-2';
  delete process.env.SHORTLINKS_DDB_CLICKS_TABLE;
  try {
    const future = Math.floor(Date.now() / 1000) + 86400;
    const existing = {
      slug: 'Portfolio', destination: 'https://example.test/before', permanent: false,
      expiresAt: future, disabled: true, clicks: 27, label: 'Portfolio title', tags: ['work'],
      updatedAt: '2026-09-01T00:00:00.000Z', contextCompany: 'Example',
      qrDesign: { schemaVersion: 1, fg: '#3095AA' }
    };
    const editTime = '2026-09-02T12:00:00.000Z';
    const patch = management.buildLinkPatch({ destination: 'https://example.test/after', expectedUpdatedAt: existing.updatedAt }, existing, editTime);
    assert.deepStrictEqual(patch, { destination: 'https://example.test/after', destinationHistory: [{ destination: existing.destination, changedAt: editTime }] });
    assert.equal(management.nextLinkTimestamp({ updatedAt: editTime }, Date.parse(editTime)), '2026-09-02T12:00:00.001Z');
    const edited = { ...existing, ...patch, updatedAt: editTime };
    assert.throws(() => management.buildLinkPatch({ destination: existing.destination, expectedUpdatedAt: existing.updatedAt }, edited), error => error.statusCode === 409);
    assert.deepStrictEqual(management.buildLinkPatch({ destination: edited.destination }, edited), { destination: edited.destination });
    const restore = management.buildLinkPatch({ destination: patch.destinationHistory[0].destination, expectedUpdatedAt: editTime }, edited);
    assert.equal(restore.destination, existing.destination);
    const encoded = helpers.normalizeDestination('/' + '山'.repeat(2010), { absolutizeInternalPath: true });
    assert(encoded.length > 2048);
    assert.throws(() => management.buildLinkPatch({ destination: encoded }, existing), /valid destination/);
    const longHistory = Array.from({ length: 25 }, (_, i) => ({ destination: encoded + i, changedAt: editTime }));
    const legacyLong = { ...existing, destination: encoded, destinationHistory: longHistory };
    const fromLong = management.buildLinkPatch({ destination: existing.destination }, legacyLong, editTime);
    assert(Buffer.byteLength(JSON.stringify(fromLong.destinationHistory)) <= 128 * 1024);
    assert(fromLong.destinationHistory.length > 1 && fromLong.destinationHistory.length < 25);
    assert.equal(management.buildLinkPatch({ destination: encoded }, { ...legacyLong, ...fromLong }).destination, encoded);
    assert.deepStrictEqual(restore.destinationHistory.map(entry => entry.destination), [edited.destination, existing.destination]);
    const { placements } = management.buildLinkPatch({ addPlacement: { name: ' Visitor center  brochure ', channel: 'qr' } }, edited);
    assert.equal(placements[0].name, 'Visitor center brochure');
    assert.match(placements[0].id, /^[A-Za-z0-9_-]{8}$/);
    assert.equal(placements[0].channel, 'qr');
    assert.throws(() => management.buildLinkPatch({ addPlacement: { name: 'visitor center brochure', channel: 'qr' } }, { ...edited, placements }), /already exists/);
    assert.throws(() => management.buildLinkPatch({ addPlacement: { name: 'Poster', channel: 'other' } }, edited), /QR code or short link/);
    assert.throws(() => management.buildLinkPatch({ addPlacement: { name: ' ', channel: 'qr' } }, edited), /placement name/);
    assert.deepStrictEqual(management.serializeLink(existing).placements, []);
    assert.deepStrictEqual(management.serializeLink(edited).destinationHistory, patch.destinationHistory);
    const command = store.buildLinkUpdate({ tableName: 'test-links', slug: existing.slug, patch, updatedAt: 'later', expectedUpdatedAt: existing.updatedAt });
    assert(!/clicks|disabled|expiresAt|contextCompany|qrDesign/.test(command.UpdateExpression), 'Editing a destination must not overwrite other link state');
    assert(command.ConditionExpression.includes('#updatedAt = :expectedUpdatedAt'), 'Concurrent edits must not silently overwrite each other');
    assert(command.UpdateExpression.includes('#destinationHistory = :destinationHistory'), 'History and destination must be written atomically');
    assert(store.buildLinkUpdate({ tableName: 'test', slug: 'old', patch, updatedAt: editTime, expectedUpdatedAt: null }).ConditionExpression.includes('attribute_not_exists(#updatedAt)'));
    assert.throws(() => management.buildLinkPatch({ slug: 'renamed', label: 'New' }, existing), /cannot be renamed/);
    assert.throws(() => management.buildLinkPatch({ destination: 'https://' }, existing), /valid destination/);
    assert.deepStrictEqual(management.buildLinkPatch({ expiresAt: 0 }, existing), { expiresAt: 0 });
    assert.throws(() => management.buildLinkPatch({ expiresAt: future }, { ...existing, permanent: true, expiresAt: 0 }), /temporary redirect/);
    assert.deepStrictEqual(management.normalizeTags([' work ', 'work', 'launch']), ['work', 'launch']);
    assert.throws(() => management.normalizeTags('work'), /list/);

    const design = management.normalizeQrDesign({ schemaVersion: 1, fg: '#3095aa', ecc: 'H', payloadMode: 'wifi', wifiPassword: 'never-store', data: 'private', previewDataUrl: 'data:image/png;base64,YQ==' });
    assert.deepStrictEqual(Object.keys(design).sort(), ['schemaVersion', 'fg', 'ecc', 'previewDataUrl'].sort());
    assert.throws(() => management.normalizeQrDesign({ logoDataUrl: 'javascript:alert(1)' }), /logo/);
    assert.throws(() => management.normalizeQrDesign({ captionText: 'x'.repeat(128 * 1024) }), /128 KB/);
    assert.throws(() => management.normalizeQrDesign({ fg: 'red' }), /fg/);
    assert.equal(management.serializeLink(existing).qrDesign.fg, '#3095AA');
    assert.deepStrictEqual(management.serializeLink(existing).tags, ['work']);

    let storedRecord = existing;
    let lastTransaction;
    let collide = false;
    let historyRows = [];
    let storedBySlug;
    let applyTransaction;
    const historyQueries = [];
    const awsDocument = require('@aws-sdk/lib-dynamodb');
    const isolatedStore = loadModule('api/_lib/short-links-store.js', {
      './aws-credentials': { resolveAwsCredentials: () => ({ cacheKey: 'test', credentials: { accessKeyId: 'test', secretAccessKey: 'test' } }) },
      '@aws-sdk/lib-dynamodb': {
        ...awsDocument,
        DynamoDBDocumentClient: { from: () => ({ send: async command => {
          if (command.input.TableName === 'history-fixture') {
            const input = command.input;
            assert.equal(input.ConsistentRead, true);
            if (command instanceof awsDocument.GetCommand) {
              return { Item:historyRows.find(row => row.slug === input.Key.slug && row.clickId === input.Key.clickId) };
            }
            assert(command instanceof awsDocument.QueryCommand, 'history reads are scoped queries');
            assert.equal(input.ScanIndexForward, false);
            historyQueries.push(input);
            const slug = input.ExpressionAttributeValues[':slug'];
            const before = input.ExpressionAttributeValues[':id'];
            const rows = historyRows.filter(row => row.slug === slug &&
              (!before || row.clickId < before || (input.KeyConditionExpression.includes('<=') && row.clickId === before)) &&
              (!input.ExclusiveStartKey || row.clickId < input.ExclusiveStartKey.clickId));
            const Items = rows.slice(0, Math.min(2, input.Limit)); // simulate DynamoDB's byte ceiling
            const last = Items[Items.length - 1];
            return { Items, LastEvaluatedKey:rows.length > Items.length ? {slug,clickId:last.clickId} : undefined };
          }
          if (command instanceof awsDocument.GetCommand) return { Item: storedBySlug ? storedBySlug.get(command.input.Key.slug) : storedRecord };
          if (command instanceof awsDocument.TransactWriteCommand) {
            lastTransaction = command.input;
            if (applyTransaction) applyTransaction(storedBySlug, command.input);
            if (collide) {
              const error = new Error('ConditionalCheckFailed');
              error.name = 'TransactionCanceledException';
              error.CancellationReasons = [{ Code: 'ConditionalCheckFailed' }];
              throw error;
            }
            return {};
          }
          throw new Error(`Unexpected storage command ${command.constructor.name}`);
        } }) }
      }
    });
    await assert.rejects(isolatedStore.upsertLink({ slug: existing.slug, destination: 'https://example.test/new', createOnly: true }), error => error.code === 'SLUG_CONFLICT');
    assert.equal(lastTransaction, undefined, 'A create request must never update a preexisting record');
    await isolatedStore.upsertLink({ slug: existing.slug, destination: 'https://example.test/legacy-edit', updatedAt: editTime });
    const legacyEdit = lastTransaction.TransactItems[1].Update;
    assert.equal(legacyEdit.ExpressionAttributeValues[':destinationHistory'][0].destination, existing.destination);
    assert.equal(legacyEdit.ExpressionAttributeValues[':priorUpdatedAt'], existing.updatedAt);
    assert(legacyEdit.ConditionExpression.includes('#priorUpdatedAt = :priorUpdatedAt'));
    storedRecord = null;
    await isolatedStore.upsertLink({ slug: 'new-link', destination: 'https://example.test/new', createOnly: true, updatedAt: 'now' });
    const atomicCreate = lastTransaction.TransactItems[1].Update;
    assert.equal(atomicCreate.ConditionExpression, 'attribute_not_exists(#slug)');
    assert(!atomicCreate.UpdateExpression.includes('REMOVE label'), 'Legacy metadata omitted from a request must be preserved');
    const generated = Array.from({ length: 40 }, (_, i) => ({ slug: 'New' + i, slugLower: 'new' + i, createdAt: editTime, updatedAt: editTime }));
    await isolatedStore.commitGeneratedBatch({ slug: '__batch__/sample' }, generated);
    assert.equal(lastTransaction.TransactItems.length, 81);
    assert.equal(lastTransaction.TransactItems[0].Put.Item.slug, '__batch__/sample');
    assert.equal(new Set(lastTransaction.TransactItems.map(op => op.Put.Item.slug)).size, 81);
    assert(lastTransaction.TransactItems.every(op => op.Put.ConditionExpression === 'attribute_not_exists(#slug)'));
    assert.equal(lastTransaction.TransactItems[1].Put.Item.slug, '__slug_lower__/new0');
    await isolatedStore.commitLinkGroup({ slug: '__resume__/example', revision: 2 }, [], 1);
    assert.equal(lastTransaction.TransactItems.length, 1, 'editing a resume never overwrites its existing link rows');
    assert.equal(lastTransaction.TransactItems[0].Put.ConditionExpression, '#revision = :revision');
    assert.equal(lastTransaction.TransactItems[0].Put.ExpressionAttributeValues[':revision'], 1);
    await isolatedStore.commitLinkGroup({slug:'__resume__/copy', revision:1}, [], null, 'example');
    const checkSource = lastTransaction.TransactItems[1].Delete;
    assert.equal(checkSource.Key.slug, '__resume__/example');
    assert.equal(checkSource.ConditionExpression,'attribute_not_exists(#slug)');
    const sourceKey = '__resume__/example';
    const existingSource = { slug:sourceKey, entityType:'resume', revision:3, issued:['printed'], title:'Source' };
    storedBySlug = new Map([[sourceKey,existingSource]]);
    applyTransaction = applyRetirementTransaction;
    await isolatedStore.commitLinkGroup({slug:'__resume__/separate-copy', revision:1}, [], null, 'example');
    const sourceGuard = lastTransaction.TransactItems[1].Update;
    assert.equal(sourceGuard.UpdateExpression,'SET #rowType = #rowType');
    assert.match(sourceGuard.ConditionExpression,/attribute_not_exists\(#removedAt\).*attribute_not_exists\(#pending\)/);
    assert.deepEqual(storedBySlug.get(sourceKey),existingSource);
    for (const state of [{...existingSource, removedAt:editTime},{...existingSource,removalPending:true},{slug:sourceKey,entityType:'other'}]) {
      storedBySlug.set(sourceKey,state);
      await assert.rejects(isolatedStore.commitLinkGroup({slug:'__resume__/blocked-copy',revision:1},[],null,'example'),
        err => isolatedStore.isSlugConflictError(err));
      assert.equal(storedBySlug.has('__resume__/blocked-copy'),false);
      assert.deepEqual(storedBySlug.get(sourceKey),state);
    }
    storedBySlug.delete(sourceKey);
    applyTransaction = (rows, transaction) => {
      rows.set(sourceKey,{ ...existingSource, removedAt:editTime });
      applyRetirementTransaction(rows,transaction);
    };
    await assert.rejects(isolatedStore.commitLinkGroup({slug:'__resume__/racing-copy'},[],null,'example'),err => isolatedStore.isSlugConflictError(err));
    assert.equal(storedBySlug.has('__resume__/racing-copy'),false);
    assert.equal(storedBySlug.get(sourceKey).removedAt,editTime,'a concurrent create or retirement survives an absence check');
    applyTransaction = undefined;
    storedBySlug = new Map([
      ['case', {slug:'case', batchId:'other', destination:'https://example.test/elsewhere'}],
      ['moved',{slug:'moved',batchId:'different',destination:'https://example.test/foreign'}],
      ['__slug_lower__/case', {slug:'__slug_lower__/case', entityType:'slugReservation', canonicalSlug:'case'}]
    ]);
    const previous = {slug:'__resume__/example', resumeId:'example', revision:2, issued:['Case','plain','missing','moved']};
    const ended = {slug:previous.slug, revision:2, removedAt:editTime, deletedLinkCount:2};
    await isolatedStore.commitResumeRemovalChunk(previous, ended, [{slug:'Case'}, {slug:'plain'}]);
    const operations = lastTransaction.TransactItems;
    assert.equal(operations[0].Put.ExpressionAttributeValues[':remaining'], 4);
    assert(operations[0].Put.ConditionExpression.includes('size(#issued)'));
    const protectedCase = operations[1].Put;
    assert.equal(protectedCase.Item.entityType, 'retiredShortLink');
    assert.deepEqual(Object.keys(protectedCase.Item).sort(), ['entityType','slug']);
    assert.equal(protectedCase.ExpressionAttributeValues[':owner'], previous.resumeId);
    assert.equal(operations[2].Put?.Item.entityType, 'retiredShortLink', 'an unclicked printed code must remain unavailable to subsequent allocations');
    assert(operations[2].Put.ConditionExpression.includes('#owner = :owner'));
    assert(operations.some(op => op.Update?.Key.slug === 'moved' && op.Update.UpdateExpression === 'REMOVE #rowType' &&
      op.Update.ConditionExpression.includes('#owner <> :owner')));
    assert(operations.some(op => op.Delete?.Key.slug === 'missing' && op.Delete.ConditionExpression === 'attribute_not_exists(#slug)'));
    assert(operations.every(op => !op.ConditionCheck),'the deployed link-table role only allows native condition checks on the click table');
    const retiredFold = operations.find(op => op.Update?.Key.slug === '__slug_lower__/case').Update;
    assert(retiredFold.UpdateExpression.includes('#canonical = if_not_exists(#canonical, :lower)'));
    assert.equal(retiredFold.ExpressionAttributeValues[':true'], true);
    const keys = Array.from(operations, op => { const action = op.Delete || op.ConditionCheck || op.Put || op.Update; return (action.Key || action.Item).slug; });
    assert.equal(new Set(keys).size, keys.length, 'DynamoDB forbids two transaction actions targeting the same key');
    storedBySlug.set('Case', protectedCase.Item);
    const printedRoutes = loadModule('api/go/[...slug].js', { '../_lib/short-links-store':{
      getLinkWithLegacyFallback:isolatedStore.getLinkWithLegacyFallback, recordClick:async () => {}
    } });
    for (const suffix of ['', '?__qr=1']) {
      const gone = await call(printedRoutes, 'GET', '/go/Case' + suffix, undefined, {host:'dshort.me'});
      assert.match(gone.headers.Location, /\/dshort\?/);
      const live = await call(printedRoutes, 'GET', '/go/case' + suffix, undefined, {host:'dshort.me'});
      assert.equal(live.headers.Location, 'https://example.test/elsewhere');
    }
    assert.equal(await isolatedStore.getLinkWithLegacyFallback('Case'), null);
    assert.equal((await isolatedStore.getLinkWithLegacyFallback('case')).batchId, 'other');
    storedBySlug.clear();
    await isolatedStore.deleteLink('unchanged', editTime);
    const guarded = lastTransaction.TransactItems[0].Put;
    assert.equal(guarded.ExpressionAttributeValues[':expected'], editTime);
    assert(guarded.ConditionExpression.includes('#updated = :expected') && guarded.ConditionExpression.includes('attribute_exists(#slug)'));
    await isolatedStore.deleteLink('legacy', '');
    assert(lastTransaction.TransactItems[0].Put.ConditionExpression.includes('attribute_not_exists(#updated) OR #updated = :expected'));

    applyTransaction = applyRetirementTransaction;
    const retiredSlug = 'Abc123';
    const otherSpellings = [retiredSlug, 'abc123', 'ABC123', 'aBC123'];
    const oldId = 'tourism-original';
    const originalJob = {applicationId:'APP#1715000000000#550e8400-e29b-41d4-a716-446655440000',company:'Example',title:'Coordinator',
      createdAt:'2026-01-01T00:00:00.000Z',updatedAt:'2026-01-01T00:00:00.000Z',recordType:'application'};
    const oldDestination = 'https://danielshort.me/tourism';
    const newDestination = 'https://danielshort.me/analytics';
    storedBySlug.set('__resume__/' + oldId, {slug:'__resume__/' + oldId, entityType:'resume', resumeId:oldId,
      title:'Tourism', revision:1, issued:[retiredSlug], selected:[], defaultEdition:'tourism'});
    const issued = {slug:retiredSlug, batchId:oldId, entityType:'link', destination:oldDestination, label:'Tourism',
      clicks:1, qrOpens:1, lastOpenedAt:editTime, createdAt:'2026-02-01T00:00:00.000Z', updatedAt:editTime,
      contextType:'application', contextEntryId:originalJob.applicationId, qrDesign:{caption:'retire the design'}};
    storedBySlug.set(retiredSlug, issued);
    const foldedKey = store.buildSlugReservationKey(retiredSlug);
    storedBySlug.set(foldedKey, {slug:foldedKey, entityType:'slugReservation', canonicalSlug:retiredSlug, slugLower:'abc123'});
    const forced = [retiredSlug, 'aBC123', 'Fresh9'];
    const { resumeService } = loadModule('api/_lib/short-links-resumes.js', { './short-links-generate':{
      newCode(){ assert(forced.length, 'expected the fresh third candidate to succeed'); return forced.shift(); }
    } });
    const page = {id:'home', edition:'analytics', label:'Analytics'};
    const storage = {...isolatedStore, listLinks:async () => [...storedBySlug.values()].filter(isolatedStore.isLinkEntity)};
    const service = resumeService(storage, { resolve:async () => ({destination:newDestination, target:page}), pagesFor:async () => [page] });
    assert.deepEqual(await service.remove(oldId, 1, {deleteLinks:true, expectedLinkCount:1}), {deletedLinkCount:1});
    assert.equal(storedBySlug.get(foldedKey).retired, true);
    const historyService = require('../../api/_lib/short-links-applications').applicationService({
      ...storage, listAllItems:async () => [...storedBySlug.values()],
      readClickHistoryChunk:async ({slug,beforeId}) => ({ items:beforeId ? [] : [{slug,clickId:editTime + '#a',clickedAt:editTime,channel:'qr'}],more:false })
    });
    for (const [mode, slug] of [['cascade',retiredSlug],['standalone','Separate'],['legacy-delete','SeparateOld']]) {
      if (mode !== 'cascade') {
        storedBySlug.set(slug,{ ...issued, slug, batchId:slug.toLowerCase() });
        await isolatedStore.deleteLink(slug, mode === 'standalone' ? editTime : undefined);
        await isolatedStore.deleteLink(slug);
      }
      const archived = storedBySlug.get(slug);
      assert.equal(archived.entityType,'retiredShortLink');
      assert.equal(archived.destination,undefined,'no redirect can use a retired record');
      assert.equal(archived.qrDesign,undefined);
      assert.equal(archived.retiredPage.destination,oldDestination);
      assert.equal(await isolatedStore.getLinkWithLegacyFallback(slug),null);
      const pageHistory = await historyService.history('owner',originalJob,{slug});
      assert.equal(pageHistory.summary.qrOpens,1);
      assert.deepEqual(pageHistory.clicks.map(x => [x.channel,x.attribution]),[['qr','application']]);
    }
    const fresh = await service.save('', { title:'Analytics', requestId:require('node:crypto').randomUUID(), pages:[{target:{id:'home',edition:'analytics'}}] });
    assert.equal(fresh.pages[0].slug, 'Fresh9');
    assert.equal(fresh.pages[0].destination, newDestination);
    for (const slug of otherSpellings) {
      for (const createOnly of [true, false]) {
        await assert.rejects(isolatedStore.upsertLink({slug, destination:newDestination, updatedAt:editTime, createOnly}), error => error.code === 'SLUG_CONFLICT');
      }
      await isolatedStore.deleteLink(slug);
      assert.equal(storedBySlug.get(foldedKey).retired, true, 'legacy unversioned deletion cannot reopen the namespace');
      for (const suffix of ['', '?__qr=1']) {
        const gone = await call(printedRoutes, 'GET', '/go/' + slug + suffix, undefined, {host:'dshort.me'});
        assert.match(gone.headers.Location, /\/dshort\?/);
      }
    }
    assert.deepEqual([...(await storage.listLinks()).map(link => link.slug)], ['Fresh9']);
    assert.equal((await isolatedStore.getLinkWithLegacyFallback('Fresh9')).destination, newDestination);

    // A legacy case collision can span chunks. Exact siblings outside the
    // resume keep their routing when both owned spellings retire.
    const olderId = 'across-chunks';
    const mixed = Array.from({length:12}, (_, index) => 'later-' + index);
    mixed[0] = 'CaSe42';
    mixed[10] = 'casE42';
    const survivingCase = 'CASE42';
    for (const slug of mixed) storedBySlug.set(slug, {slug, batchId:olderId, destination:oldDestination, clicks:0});
    storedBySlug.set(survivingCase, {slug:survivingCase, batchId:'unrelated', destination:newDestination});
    const mixedKey = store.buildSlugReservationKey(survivingCase);
    storedBySlug.set(mixedKey, {slug:mixedKey, entityType:'slugReservation', canonicalSlug:survivingCase});
    storedBySlug.set('__resume__/' + olderId, {slug:'__resume__/' + olderId, resumeId:olderId, entityType:'resume',
      title:'Older', revision:3, issued:mixed, selected:[mixed[0]]});
    assert.deepEqual(await service.remove(olderId, 3, {deleteLinks:true, expectedLinkCount:12}), {deletedLinkCount:12});
    for (const slug of mixed) assert.equal(await isolatedStore.getLinkWithLegacyFallback(slug), null);
    assert.equal((await isolatedStore.getLinkWithLegacyFallback(survivingCase)).destination, newDestination);
    assert.equal(storedBySlug.get(mixedKey).canonicalSlug, survivingCase);
    assert.equal(storedBySlug.get(mixedKey).retired, true);

    const duplicate = 'legacycase';
    const surviving = 'LegacyCase';
    const alias = store.buildSlugReservationKey(duplicate);
    for (const slug of [duplicate, surviving]) storedBySlug.set(slug, {slug, entityType:'link', destination:oldDestination, updatedAt:editTime});
    storedBySlug.set(alias, {slug:alias, entityType:'slugReservation', canonicalSlug:surviving});
    await isolatedStore.deleteLink(duplicate, editTime);
    await isolatedStore.deleteLink(duplicate);
    assert.equal(await isolatedStore.getLinkWithLegacyFallback(duplicate), null);
    assert.equal((await isolatedStore.getLinkWithLegacyFallback('LEGACYCASE')).slug, surviving);
    await isolatedStore.upsertLink({slug:surviving, destination:newDestination, updatedAt:editTime});
    assert.equal(storedBySlug.get(alias).canonicalSlug, surviving);
    assert.equal(storedBySlug.get(alias).retired, true);
    await isolatedStore.deleteLink(surviving);
    for (const slug of [surviving, duplicate, 'LEGACYCASE']) assert.equal(await isolatedStore.getLinkWithLegacyFallback(slug), null);
    await assert.rejects(isolatedStore.upsertLink({slug:'LEGACYCASE', destination:newDestination}), error => error.code === 'SLUG_CONFLICT');
    await assert.rejects(isolatedStore.deleteLink(alias), error => error.code === 'SLUG_CONFLICT');
    await assert.rejects(isolatedStore.setLinkDisabled({slug:alias, disabled:false}), error => error.code === 'SLUG_CONFLICT');
    applyTransaction = undefined;
    storedBySlug = undefined;
    await assert.rejects(isolatedStore.readClickHistoryChunk({slug:'A', limit:4}), err => err.code === 'DDB_CLICKS_ENV_MISSING');
    process.env.SHORTLINKS_DDB_CLICKS_TABLE = 'history-fixture';
    historyRows = [
      { slug:'A', clickId:store.CLICK_BASELINE_ID, entityType:'clickBaseline', historicalClicks:4 },
      { slug:'A', clickId:'5' }, { slug:'A', clickId:'4', eventType:'historicalBaseline' },
      { slug:'A', clickId:'3' }, { slug:'A', clickId:'2' }, { slug:'A', clickId:'1' },
      { slug:'B', clickId:'5' }
    ];
    assert.equal((await isolatedStore.getClickBaseline('A')).historicalClicks, 4);
    const firstHistory = await isolatedStore.readClickHistoryChunk({ slug:'A', limit:3 });
    assert.deepEqual(Array.from(firstHistory.items, row => row.clickId), ['5','3','2']);
    assert.equal(firstHistory.more, true);
    assert(historyQueries.some(input => input.ExclusiveStartKey), 'partial DynamoDB pages are followed');
    const remaining = await isolatedStore.readClickHistoryChunk({ slug:'A', beforeId:'2', inclusive:false, limit:3 });
    assert.deepEqual(Array.from(remaining.items, row => row.clickId), ['1']);
    assert.equal(remaining.more, false);
    const tied = await isolatedStore.readClickHistoryChunk({slug:'A', beforeId:'2', inclusive:true, limit:3});
    assert.deepEqual(Array.from(tied.items, row => row.clickId), ['2','1']);
    delete process.env.SHORTLINKS_DDB_CLICKS_TABLE;
    collide = true;
    await assert.rejects(isolatedStore.upsertLink({ slug: 'new-link', destination: 'https://example.test/new', createOnly: true, updatedAt: 'now' }), error => error.code === 'SLUG_CONFLICT');

    const target = redirect._internal.buildRedirectTarget({ url: '/go/Portfolio?__qr=1&utm_source=poster&slug=ignored' }, 'https://example.test/page?mode=read&__qr=old', 'https://dshort.me');
    assert.equal(target.channel, 'qr');
    assert.equal(target.finalUrl, 'https://example.test/page?mode=read&utm_source=poster');
    assert.equal(redirect._internal.buildRedirectTarget({ url: '/Portfolio?__qr=0' }, 'https://example.test', 'https://dshort.me').channel, 'link');
    assert.equal(store.buildClickEventItem({ slug: 'a', clickId: '1', clickedAt: 'now', channel: 'qr' }).channel, 'qr');
    assert.equal(store.buildClickEventItem({ slug: 'a', clickId: '1', clickedAt: 'now' }).channel, 'unknown');
    assert.equal(store.buildClickEventItem({ slug: 'a', clickId: '1', clickedAt: 'now', placementId: placements[0].id }).placementId, placements[0].id);

    const cookie = claims => sessions.createSessionFromClaims({ sub: 'test-user', exp: Math.floor(Date.now() / 1000) + 3600, ...claims }).cookie.split(';')[0];
    const adminCookie = cookie({ 'cognito:groups': ['admin'] });
    assert.equal(await helpers.authorizeAdminRequest({ method: 'PATCH', headers: { host: 'example.test', origin: 'https://example.test', 'x-forwarded-proto': 'https', cookie: adminCookie } }, response()), true);
    const crossOrigin = response();
    assert.equal(await helpers.authorizeAdminRequest({ method: 'PATCH', headers: { host: 'example.test', origin: 'https://other.test', 'x-forwarded-proto': 'https', cookie: adminCookie } }, crossOrigin), false);
    assert.equal(crossOrigin.statusCode, 403);
    const nonAdmin = response();
    assert.equal(await helpers.authorizeAdminRequest({ method: 'GET', headers: { cookie: cookie({ email: 'reader@example.test', email_verified: true }) } }, nonAdmin), false);
    assert.equal(nonAdmin.statusCode, 403);
    assert.equal(helpers.isToolsAdminClaims({ email: 'daniel@danielshort.me', email_verified: false }), false);
    assert.equal(helpers.isToolsAdminClaims({ email: 'daniel@danielshort.me', email_verified: true }), true);
    assert.equal(await helpers.authorizeAdminRequest({ headers: { 'x-admin-token': 'short-links-test-only' } }, response()), true);
    assert.equal(await helpers.authorizeAdminRequest({ headers: {} }, response()), false);

    let writes = 0;
    let createdOptions;
    let updatedOptions;
    const memoryStore = {
      ...store,
      listLinks: async () => [existing],
      getLinkWithLegacyFallback: async slug => slug.toLowerCase() === 'portfolio' ? existing : null,
      upsertLink: async options => { writes += 1; createdOptions = options; return { ...options, ...options.metadata }; },
      updateLink: async options => { writes += 1; updatedOptions = options; return { ...existing, ...options.patch }; }
    };
    const index = loadModule('api/short-links/index.js', { '../_lib/short-links-store': memoryStore });
    const single = loadModule('api/short-links/[...slug].js', { '../_lib/short-links-store': memoryStore });
    let res = await call(index, 'POST', '/api/short-links', { intent: 'create', slug: 'Portfolio', destination: 'https://example.test/new' });
    assert.equal(res.statusCode, 409);
    assert.equal(writes, 0);
    res = await call(index, 'POST', '/api/short-links', { intent: 'create', slug: 'portfolio', destination: 'https://example.test/new' });
    assert.equal(res.statusCode, 409);
    assert.equal(writes, 0);
    res = await call(index, 'POST', '/api/short-links', { intent: 'create', destination: 'https://example.test/new', label: 'New campaign' });
    assert.equal(res.statusCode, 200);
    assert.equal(res.body.generated, true);
    assert.equal(createdOptions.createOnly, true);
    assert.equal(createdOptions.permanent, false);
    res = await call(index, 'POST', '/api/short-links', { slug: 'Portfolio', destination: 'https://example.test/new' });
    assert.equal(res.statusCode, 200, 'Legacy template and project upsert stays available');
    assert.equal(createdOptions.createOnly, false);
    res = await call(single, 'PATCH', '/api/short-links/portfolio', { destination: 'https://example.test/after' });
    assert.equal(res.statusCode, 200);
    assert.equal(updatedOptions.slug, 'Portfolio');
    assert.equal(res.body.link.expiresAt, existing.expiresAt);
    assert.equal(res.body.link.clicks, 27);
    assert.equal(res.body.link.disabled, true);
    assert.equal(res.body.link.contextCompany, 'Example');
    assert.equal(res.body.link.qrDesign.fg, '#3095AA');
    res = await call(single, 'PATCH', '/api/short-links/Portfolio', { destination: existing.destination, expectedUpdatedAt: 'old' });
    assert.equal(res.statusCode, 409);
    res = await call(single, 'PATCH', '/api/short-links/Portfolio', { qrDesign: null });
    assert.equal(res.body.link.qrDesign, null);
    const authorizedWrites = writes;
    res = await call(single, 'PATCH', '/api/short-links/Portfolio', { label: 'Denied' }, {});
    assert.equal(res.statusCode, 401);
    assert.equal(writes, authorizedWrites);
    const currentVersions = new Map([['live',editTime], ['legacy','']]);
    const versionedManager = loadModule('api/short-links/[...slug].js', { '../_lib/short-links-store': {
      ...memoryStore,
      async deleteLink(slug, expected){
        if (expected !== undefined && (!currentVersions.has(slug) || expected !== currentVersions.get(slug))) {
          throw Object.assign(new Error('conditional write failed'), {code:'SLUG_CONFLICT'});
        }
        currentVersions.delete(slug);
      }
    } });
    const removeLink = (slug, body, headers) => call(versionedManager, 'DELETE', '/api/short-links/' + slug, body, headers);
    assert.equal((await removeLink('live', {expectedUpdatedAt:editTime}, {})).statusCode, 401);
    for (const invalid of [[editTime], {expectedUpdatedAt:null}, {expectedUpdateAt:editTime}, '{invalid']) {
      assert.equal((await removeLink('live', invalid)).statusCode, 400);
    }
    assert.equal((await removeLink('live', {expectedUpdatedAt:'earlier'})).statusCode, 409);
    assert.equal((await removeLink('live', {expectedUpdatedAt:editTime})).statusCode, 200);
    assert.equal((await removeLink('live', {expectedUpdatedAt:editTime})).statusCode, 409);
    currentVersions.set('live', 'replacement');
    assert.equal((await removeLink('live', {expectedUpdatedAt:editTime})).statusCode, 409);
    assert.equal(currentVersions.get('live'), 'replacement');
    assert.equal((await removeLink('legacy', {expectedUpdatedAt:''})).statusCode, 200);
    assert.equal((await removeLink('already-absent')).statusCode, 200);

    const now = Date.parse('2026-09-05T12:00:00Z');
    const events = [
      { slug: 'Portfolio', clickId: 'baseline', entityType: 'clickBaseline' },
      { slug: 'Portfolio', clickId: '1', clickedAt: '2026-09-05T10:00:00Z', channel: 'qr' },
      { slug: 'Portfolio', clickId: '2', clickedAt: '2026-09-04T10:00:00Z', channel: 'link' },
      { slug: 'Portfolio', clickId: '3', clickedAt: '2026-09-04T11:00:00Z' },
      { slug: 'deleted', clickId: '4', clickedAt: '2026-09-04T11:00:00Z', channel: 'qr' }
    ];
    const report = management.buildAnalyticsReport({ links: [existing], items: events, days: '7', now });
    assert.deepStrictEqual(report.totals, { clicks: 3, qrScans: 1, linkClicks: 1, unknownClicks: 1, lifetimeClicks: 27 });
    assert.equal(report.daily.length, 7);
    assert.equal(report.completeness.complete, false);
    assert.equal(report.completeness.unattributedHistoricalClicks, 24);
    const all = management.buildAnalyticsReport({ links: [existing], items: events, days: 'all', now });
    assert.equal(all.totals.clicks, 27);
    assert.equal(all.totals.unknownClicks, 25);
    assert.equal(all.daily.reduce((sum, day) => sum + day.clicks, 0), 3, 'Undated activity must not be fabricated into the trend');
    assert.equal(management.buildAnalyticsReport({ links: [], items: [], truncated: true, now }).completeness.complete, false);

    const placedEvents = [
      { slug: 'Portfolio', clickedAt: '2026-09-05T10:00:00Z', channel: 'qr', placementId: placements[0].id },
      { slug: 'Portfolio', clickedAt: '2026-09-05T11:00:00Z', channel: 'link' },
      { slug: 'Portfolio', clickedAt: '2026-08-23T00:00:00Z', channel: 'qr', placementId: placements[0].id },
      { slug: 'Portfolio', clickedAt: '2026-08-22T23:59:59Z', channel: 'qr' }
    ];
    const framed = { ...existing, clicks: placedEvents.length, placements };
    const period = management.buildAnalyticsReport({ links: [framed], items: placedEvents, now, days: '7', slug: 'Portfolio' });
    assert.deepStrictEqual(period.previous, { clicks: 1, start: '2026-08-23', end: '2026-08-29', complete: true });
    assert.deepStrictEqual(period.placements, [
      { id: '', name: 'Unassigned', channel: 'link', clicks: 1, slug: 'Portfolio' },
      { ...placements[0], clicks: 1, slug: 'Portfolio' }
    ]);
    assert.equal(all.previous, null);
    assert.equal(all.placements.reduce((sum, row) => sum + row.clicks, 0), all.totals.clicks);
    const perLinkApi = loadModule('api/short-links/index.js', { '../_lib/short-links-store': {
      getLinkWithLegacyFallback: async slug => slug === framed.slug ? framed : null,
      findLinkByLowerSlug: async slug => slug.toLowerCase() === framed.slug.toLowerCase() ? framed : null,
      listAnalyticsEvents: async ({ slug }) => { assert.equal(slug, framed.slug); return { items: placedEvents }; }
    } });
    res = await call(perLinkApi, 'GET', '/api/short-links?view=analytics&slug=portfolio&days=all');
    assert.equal(res.statusCode, 200);
    assert.equal(res.body.analytics.placements.find(row => row.id === placements[0].id).clicks, 2);

    let recorded;
    const redirectHandler = loadModule('api/go/[...slug].js', {
      '../_lib/short-links-store': {
        getLinkWithLegacyFallback: async () => ({ ...existing, placements, disabled: false, permanent: true, expiresAt: 0 }),
        recordClick: async event => { recorded = event; }
      }
    });
    res = await call(redirectHandler, 'GET', `/go/Portfolio?__qr=1&__p=${placements[0].id}&utm_source=poster`);
    assert.equal(res.statusCode, 302, 'QR redirects remain editable even for legacy permanent links');
    assert.equal(res.headers['Cache-Control'], 'no-store');
    assert.equal(recorded.channel, 'qr');
    assert(!res.headers.Location.includes('__qr'));
    assert(!res.headers.Location.includes('__p'));
    assert.equal(recorded.placementId, placements[0].id);
    res = await call(redirectHandler, 'GET', '/go/Portfolio?__qr=1&__p=unknown&utm_source=kept');
    assert.equal(recorded.placementId, '', 'Unrecognized placements must not create analytics labels');
    assert.equal(res.headers.Location, 'https://example.test/before?utm_source=kept');
    await call(redirectHandler, 'GET', `/go/Portfolio?__p=${placements[0].id}`);
    assert.equal(recorded.placementId, '', 'QR placements cannot attribute ordinary link visits');
    recorded = null;
    await call(redirectHandler, 'HEAD', '/go/Portfolio?__qr=1');
    assert.equal(recorded, null, 'Health probes must not count as QR visits');
    const batchId = 'batch-1';
    const siblings = [
      { slug: 'One', destination: 'https://www.danielshort.me/portfolio', batchId, clicks: 0 },
      { slug: 'Two', destination: 'https://www.danielshort.me/portfolio', batchId, clicks: 0 }
    ];
    let lastClickedAt = '';
    let resumeRecord = null;
    const batchStore = {
      getGeneratedBatch: async id => id === batchId ? { links: siblings } : null,
      getResumeRecord: async () => resumeRecord,
      listLinks: async () => siblings,
      getLink: async slug => siblings.find(link => link.slug === slug),
      getLinkWithLegacyFallback: async slug => siblings.find(link => link.slug === slug),
      commitLinkGroup: async (record, links, revision) => {
        assert.equal(revision, null);
        assert.equal(links.length, 0);
        resumeRecord = record;
      },
      updateLink: async ({slug, patch}) => Object.assign(siblings.find(link => link.slug === slug), patch),
      listClickHistory: async ({ slug }) => slug === 'One' ? [{ entityType: 'clickEvent', clickedAt: lastClickedAt }] : [],
      recordClick: async event => { siblings.find(link => link.slug === event.slug).clicks++; lastClickedAt = event.clickedAt; }
    };
    const resumeRedirect = loadModule('api/go/[...slug].js', { '../_lib/short-links-store': batchStore });
    const resumeActivity = loadModule('api/short-links/index.js', { '../_lib/short-links-store': batchStore });
    await call(resumeRedirect, 'HEAD', '/go/Two');
    await call(resumeRedirect, 'GET', '/go/One');
    res = await call(resumeActivity, 'GET', '/api/short-links?batchId=' + batchId);
    assert.equal(res.statusCode, 200);
    assert.deepEqual(res.body.links.map(link => link.clicks), [1, 0]);
    assert.equal(res.body.links[0].lastClickedAt, lastClickedAt);
    assert.equal(res.body.links[1].lastClickedAt, '');
    await require('../../api/_lib/short-links-resumes').resumeService(batchStore).remove(batchId, 0);
    assert.equal((await call(resumeActivity, 'GET', '/api/short-links?batchId=' + batchId)).statusCode, 404);
    const printed = await call(resumeRedirect, 'GET', '/go/One?__qr=1');
    assert.equal(printed.statusCode, 302);
    assert.equal(printed.headers.Location, siblings[0].destination);
    const globalLinks = await call(resumeActivity, 'GET', '/api/short-links?limit=20');
    assert.equal(globalLinks.statusCode, 200);
    assert.equal(globalLinks.body.links.find(link => link.slug === 'One').clicks, 2);
    const globalManager = loadModule('api/short-links/[...slug].js', { '../_lib/short-links-store':batchStore });
    const libraryEdit = await call(globalManager, 'PATCH', '/api/short-links/One', {label:'Printed portfolio'});
    assert.equal(libraryEdit.statusCode, 200);
    assert.equal(libraryEdit.body.link.label, 'Printed portfolio');
    assert.equal(libraryEdit.body.link.clicks, 2);

    const managedTarget = { id: 'portfolio', edition: 'personal' };
    const rawPatch = management.buildLinkPatch({ destination: 'https://example.test/free' }, { ...existing, target: managedTarget }, editTime);
    assert.equal(rawPatch.target, null, 'Editing the destination as a literal clears a stale edition selection');
    assert.deepEqual(management.serializeLink({ ...existing, target: managedTarget }).target, managedTarget);
    await require('./short-links-editions.test')();
    await require('./resume-records.test')();
    process.stdout.write('Short links management tests passed\n');
  } finally {
    Object.entries(priorEnv).forEach(([key, value]) => { if (typeof value === 'undefined') delete process.env[key]; else process.env[key] = value; });
  }
}

run().catch(error => { process.stderr.write(`${error.stack || error}\n`); process.exitCode = 1; });
