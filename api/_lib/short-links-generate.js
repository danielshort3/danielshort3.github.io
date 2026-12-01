'use strict';

const { createHash } = require('node:crypto');
const {
  buildBatchRecordKey, createBatchId, generateRandomSlug, normalizeDestination, normalizeRandomLength, normalizeSlugLower
} = require('./short-links');
const { buildBatchTitle, normalizeGenerationContext, resolveBatchTiming, serializeSetTemplate } = require('./short-links-sets');
const { catalogForRequest, editionName, inputError } = require('./short-links-destinations');
const store = require('./short-links-store');

const MAX_ATTEMPTS = 40;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function requestSignature(setId, body, context){
  const fields = ['edition', 'randomLength', 'batchTitle', 'expiresAt', 'expirationMode', 'durationValue', 'durationUnit'];
  return createHash('sha256').update(JSON.stringify([setId, ...fields.map(key => body[key] ?? null), context])).digest('hex');
}

function resumeBatch(record, signature){
  if (record.requestSignature !== signature) throw inputError('This generation request was already used with different settings.', 409);
  return record;
}

function newCode(length, used){
  for (let i = 0; i < MAX_ATTEMPTS; i++) {
    const code = generateRandomSlug(length);
    const lower = normalizeSlugLower(code);
    if (!used.has(lower)) {
      used.add(lower);
      return code;
    }
  }
  throw inputError('Unable to reserve a new short code. Try a longer random code.', 409);
}

async function generateBatch(setId, body, storage = store, catalog = catalogForRequest()){
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw inputError('Invalid generation settings.');
  if (body.requestId !== undefined && (typeof body.requestId !== 'string' || !UUID.test(body.requestId))) {
    throw inputError('Invalid generation request ID.');
  }
  const context = normalizeGenerationContext(body.context);
  const signature = requestSignature(setId, body, context);
  const batchId = body.requestId?.toLowerCase() || createBatchId();
  if (body.requestId) {
    const previous = await storage.getGeneratedBatch(batchId);
    if (previous) return resumeBatch(previous, signature);
  }
  const existing = await storage.getSetTemplate(setId);
  if (!existing) throw inputError('Template not found.', 404);
  const template = serializeSetTemplate(existing);
  const edition = editionName(body.edition ?? template.defaultEdition ?? 'personal');
  const timing = resolveBatchTiming(body, template);
  if (!timing.ok) throw inputError(timing.error);
  const entries = template.entries.filter(entry => entry.enabled);
  if (!entries.length) throw inputError('This template does not have any enabled URLs to generate');
  const destinations = await Promise.all(entries.map(async entry => {
    if (entry.target) return catalog.resolve(entry.target, edition, entry);
    const destination = normalizeDestination(entry.destination, { absolutizeInternalPath: true });
    if (!destination) throw Object.assign(inputError('Invalid destination in template row "' + entry.label + '".'), { rowId: entry.rowId });
    return { destination };
  }));

  const randomLength = normalizeRandomLength(body.randomLength, template.defaultRandomLength);
  const createdAt = new Date().toISOString();
  const metadata = {
    batchId, templateId: template.setId, templateTitle: template.title,
    batchTitle: buildBatchTitle(body.batchTitle, template.title, context),
    contextType: context.type, contextEntryId: context.entryId, contextCompany: context.company, contextTitle: context.title
  };
  // Existing rows can predate case-insensitive reservations.
  const used = new Set((await storage.listLinks()).map(link => normalizeSlugLower(link.slug)));
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    const links = entries.map((entry, i) => {
      const slug = newCode(randomLength, used);
      return {
        entityType: 'link', slug, slugLower: normalizeSlugLower(slug), ...destinations[i], label: entry.label,
        ...metadata, createdAt, updatedAt: createdAt, disabled: false, clicks: 0, permanent: timing.permanent,
        ...(timing.expiresAt ? { expiresAt: timing.expiresAt } : {})
      };
    });
    const batch = {
      slug: buildBatchRecordKey(batchId), entityType: 'generatedBatch', ...metadata, requestSignature: signature,
      edition, randomLength, permanent: timing.permanent, expiresAt: timing.expiresAt, expirationMode: timing.expirationMode,
      durationValue: timing.durationValue, durationUnit: timing.durationUnit, createdAt, updatedAt: createdAt,
      links: links.map(({ slug, label, destination }) => ({ slug, label, destination }))
    };
    try {
      await storage.commitGeneratedBatch(batch, links);
      return batch;
    } catch (err) {
      if (body.requestId) {
        const completed = await storage.getGeneratedBatch(batchId);
        if (completed) return resumeBatch(completed, signature);
      }
      const concurrent = err.name === 'TransactionConflictException' ||
        err.CancellationReasons?.some(reason => reason.Code === 'TransactionConflict');
      if (!concurrent && !store.isSlugConflictError(err)) throw err;
      if (concurrent) await new Promise(resolve => setTimeout(resolve, Math.min((attempt + 1) * 25, 250)));
    }
  }
  throw inputError('Unable to reserve a new set of short codes. Retry this request.', 409);
}

module.exports = { generateBatch, newCode };
