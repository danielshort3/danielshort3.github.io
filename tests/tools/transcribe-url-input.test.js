'use strict';

const assert = require('node:assert/strict');
const {
  normalizeYouTubeUrl, normalizePageUrl, normalizePageCandidates,
  updateLocalSourceMetadata, isRecoverableItem, captureUrlSources,
  approvalKey, quoteMatchesApproval, canOfferAws
} = require('../../js/tools/whisper-transcribe-monitor');

const canonical = 'https://www.youtube.com/watch?v=BaW_jenozKc';
for (const source of [
  canonical,
  ' https://youtube.com/watch?v=BaW_jenozKc&t=45#section ',
  'https://m.youtube.com/watch?v=BaW_jenozKc',
  'https://youtu.be/BaW_jenozKc?si=tracking',
  'https://www.youtube.com/shorts/BaW_jenozKc/',
  'https://youtube.com/live/BaW_jenozKc',
  'https://youtube.com/embed/BaW_jenozKc'
]) {
  assert.equal(normalizeYouTubeUrl(source), canonical);
}

for (const source of [
  null,
  { url: canonical },
  'http://www.youtube.com/watch?v=BaW_jenozKc',
  'https://music.youtube.com/watch?v=BaW_jenozKc',
  'https://youtube.com.evil.example/watch?v=BaW_jenozKc',
  'https://user:password@youtube.com/watch?v=BaW_jenozKc',
  'https://youtube.com:8443/watch?v=BaW_jenozKc',
  'https://127.0.0.1/watch?v=BaW_jenozKc',
  'https://youtube.com/watch?v=BaW_jenozKc&list=PLtest',
  'https://youtu.be/BaW_jenozKc?list=',
  'https://youtube.com/playlist?list=PLtest',
  'https://youtube.com/watch?v=BaW_jenozKc&v=BaW_jenozKc',
  'https://youtube.com/watch?v=short',
  'https://youtu.be/BaW_jenozKc/extra',
  'https://youtube.com\\@127.0.0.1/watch?v=BaW_jenozKc',
  `${canonical}\n`,
  `${canonical}&tracking=${'a'.repeat(2048)}`
]) {
  assert.throws(() => normalizeYouTubeUrl(source), /single public YouTube/);
}

const urlItem = { sourceKind: 'url', sourceUrl: canonical, name: 'YouTube video BaW_jenozKc', durationSeconds: null, bytes: null };
updateLocalSourceMetadata(urlItem, { stage: 'resolving', maxDurationSeconds: 28800 });
assert.equal(urlItem.durationSeconds, null, 'the allowed duration must not become the source duration');
updateLocalSourceMetadata(urlItem, { title: 'A useful video', filename: 'A useful video.webm', durationSeconds: 60.5, bytes: 12345 });
assert.equal(urlItem.name, 'A useful video');
assert.equal(urlItem.downloadName, 'A useful video.webm');
assert.equal(urlItem.durationSeconds, 60.5);
assert.equal(urlItem.bytes, 12345);
updateLocalSourceMetadata(urlItem, { durationSeconds: -1, bytes: 'unknown' });
assert.equal(urlItem.durationSeconds, 60.5);
assert.equal(urlItem.bytes, 12345);
const fileItem = { sourceKind: 'file', name: 'original.wav', durationSeconds: 42 };
updateLocalSourceMetadata(fileItem, { title: 'replacement', durationSeconds: 100 });
assert.deepEqual(fileItem, { sourceKind: 'file', name: 'original.wav', durationSeconds: 42 });
assert.equal(isRecoverableItem({ provider: 'local', sourceKind: 'url', status: 'failed', runErrorType: 'network', runToken: 'never-use-aws' }), false);

const privatePageUrl = 'https://publisher.example/episode?token=private#video';
assert.equal(normalizePageUrl(privatePageUrl), 'https://publisher.example/episode?token=private');
assert.equal(normalizePageUrl(' https://Publisher.example:443 '), 'https://publisher.example/');
for (const source of [
  '',
  'file://publisher.example/episode',
  'http://publisher.example/episode',
  'https://name:secret@publisher.example/episode',
  'https://publisher.example:8443/episode',
  'https://publisher.example./episode',
  'https://localhost/',
  'https://worker.internal/',
  'https://127.0.0.1/',
  'https://[::1]/',
  'https://publisher.example\\@localhost/episode',
  'https://publisher.example/\nvideo',
  'https://publisher.example/' + 'a'.repeat(2048)
]) {
  assert.throws(() => normalizePageUrl(source), /public HTTPS web page/);
}

const candidateId = 'd'.repeat(32);
assert.deepEqual(normalizePageCandidates([
  { id: candidateId, title: ' Video 1 ', provider: 'YouTube', durationSeconds: 121,
    pageUrl: privatePageUrl, ticket: 'secret' },
  { id: candidateId, title: 'Duplicate' },
  { id: 'bad', title: 'Invalid' },
  { id: 'e'.repeat(32), title: ' ', durationSeconds: -1 }
]), [
  { id: candidateId, title: 'Video 1', provider: 'YouTube', durationSeconds: 121 },
  { id: 'e'.repeat(32), title: 'Video', provider: '', durationSeconds: null }
]);
const pageItem = {
  sourceKind: 'page', provider: 'local', pageCandidateId: candidateId,
  pageScan: { pageUrl: privatePageUrl, ticket: 'private scan ticket' },
  localTicket: 'private job ticket', localJobId: 'private job id', name: 'Found video',
  durationSeconds: null, bytes: null, status: 'ready'
};
updateLocalSourceMetadata(pageItem, { title: 'Resolved title', durationSeconds: 90, bytes: 4096 });
assert.equal(pageItem.name, 'Resolved title');
assert.equal(pageItem.durationSeconds, 90);
assert.equal(pageItem.bytes, 4096);
assert.equal(isRecoverableItem({ ...pageItem, status: 'failed', runToken: 'never-use-aws' }), false);
assert.equal(isRecoverableItem({ ...pageItem, provider: 'aws', status: 'failed', runToken: 'aws-page-run' }), true);
assert.equal(isRecoverableItem({ ...urlItem, provider: 'aws', status: 'canceled', quoteToken: 'aws-url-quote', uploadComplete: true }), true);
assert.equal(isRecoverableItem({ ...urlItem, provider: 'aws', status: 'failed', quoteToken: 'aws-url-quote', uploadComplete: false }), false);

const approvedFile = { ...fileItem, id: 'file-1', provider: 'aws', status: 'ready', billableSeconds: 42,
  estimatedCostUsd: 0.0168, bytes: 128, fingerprint: 'fixture' };
const quote = { billableSeconds: 42, estimatedCostUsd: 0.0168 };
const approval = approvalKey('owner', 'aws', '', [approvedFile]);
assert.equal(quoteMatchesApproval(approvedFile, { quote, quoteToken: 'signed' }), true);
assert.equal(quoteMatchesApproval(approvedFile, { quote }), false);
assert.equal(quoteMatchesApproval(approvedFile, { quote: { ...quote, estimatedCostUsd: 0.02 }, quoteToken: 'signed' }), false);
assert.equal(quoteMatchesApproval({ ...approvedFile, provider: 'local' }, { quote, quoteToken: 'signed' }), false);
assert.notEqual(approvalKey('owner', 'local', 'local-worker', [approvedFile]), approval);
assert.notEqual(approvalKey('other', 'aws', '', [approvedFile]), approval);
assert.notEqual(approvalKey('owner', 'aws', '', [approvedFile, approvedFile]), approval);
for (const change of [{ bytes: 129 }, { fingerprint: 'other' }, { estimatedCostUsd: 0.02 },
  { durationSeconds: 43 }, { preparation: { localJobId: 'new' } }]) {
  assert.notEqual(approvalKey('owner', 'aws', '', [{ ...approvedFile, ...change }]), approval);
}
assert.equal(canOfferAws([approvedFile], false), true);
for (const active of [{ status: 'uploading' }, { runToken: 'paid' }, { quoteToken: 'reserved' }, { localJobId: 'home' }]) {
  assert.equal(canOfferAws([{ ...approvedFile, ...active }], true), false);
}
const staged = { ...urlItem, status: 'ready', preparation: { media: { bytes: 12345 } } };
assert.equal(canOfferAws([staged], true), true);
assert.equal(canOfferAws([staged], false), false);
assert.equal(canOfferAws([{ ...staged, preparation: null }], true), false);

assert.deepEqual(captureUrlSources([
  fileItem,
  pageItem,
  { ...urlItem, sourceUrl: `${canonical}&si=tracking`, status: 'complete', transcript: 'private transcript', localTicket: 'private ticket', runToken: 'private token' }
]), [{ sourceKind: 'url', sourceUrl: canonical, title: 'A useful video', durationSeconds: 60.5, status: 'complete' }],
'session metadata includes only canonical YouTube sources and omits page imports, transcript bodies and job credentials');

console.log('transcribe-url-input tests passed');
