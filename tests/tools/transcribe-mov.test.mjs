import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  BlobSource, BufferTarget, EncodedAudioPacketSource, EncodedPacket, EncodedPacketSink,
  EncodedVideoPacketSource, Input, MovOutputFormat, MP4, Output, WebMOutputFormat
} from 'mediabunny';
import { extractMovAudio, readMediaDuration } from '../../build/entries/transcribe-mov.entry.mjs';

async function makeVideo(format, codec, data, duration, decoderConfig) {
  const target = new BufferTarget();
  const output = new Output({ format, target });
  const video = new EncodedVideoPacketSource('vp9');
  output.addVideoTrack(video);
  const audio = codec && new EncodedAudioPacketSource(codec);
  if (audio) output.addAudioTrack(audio);
  await output.start();
  // A 16x16 black frame with a duration independent of the audio.
  const frame = Buffer.from('gkmDQgAA8AD2ADgkHBhKAAAwYAAAEL///UiMAA==', 'base64');
  await video.add(new EncodedPacket(frame, 'key', 0, 2), {
    decoderConfig: { codec: 'vp09.00.10.08', codedWidth: 16, codedHeight: 16 }
  });
  if (audio) {
    await audio.add(new EncodedPacket(data, 'key', 0, duration), {
      decoderConfig: { numberOfChannels: 1, sampleRate: 16000, ...decoderConfig }
    });
  }
  await output.finalize();
  return new File([target.buffer], 'recording' + format.fileExtension.toUpperCase(), { type: format.mimeType });
}

test('MOV with AAC becomes audio-only M4A without re-encoding', async () => {
  // One silent AAC-LC frame at 16 kHz.
  const frame = Uint8Array.of(0x01, 0x18, 0x20, 0x07);
  const file = await makeVideo(new MovOutputFormat(), 'aac', frame, 1024 / 16000, {
    codec: 'mp4a.40.2', description: Uint8Array.of(0x14, 0x08)
  });
  const result = await extractMovAudio(file, 100000);
  assert.equal(result.format, 'm4a');
  assert.equal(result.blob.type, 'audio/mp4');
  assert.equal(await readMediaDuration(result.blob), 1024 / 16000);
  assert.equal(result.durationSeconds, 1024 / 16000);
  const audio = new Input({ source: new BlobSource(result.blob), formats: [MP4] });
  try {
    assert.equal(await audio.getPrimaryVideoTrack(), null);
    const track = await audio.getPrimaryAudioTrack();
    assert.equal(await track.getCodec(), 'aac');
    const packet = await new EncodedPacketSink(track).getFirstPacket();
    assert.deepEqual(packet.data, frame);
  } finally {
    audio.dispose();
  }
});

test('MOV with PCM becomes a sized WAV and respects the upload limit', async () => {
  const samples = new Uint8Array(32000).fill(3);
  const file = await makeVideo(new MovOutputFormat(), 'pcm-s16', samples, 1, { codec: 'pcm-s16' });
  const result = await extractMovAudio(file, 100000);
  assert.equal(result.format, 'wav');
  assert.equal(result.blob.type, 'audio/wav');
  assert.equal(await readMediaDuration(result.blob), 1);
  assert.equal(result.durationSeconds, 1);
  const wav = Buffer.from(await result.blob.arrayBuffer());
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.toString('ascii', 8, 12), 'WAVE');
  assert.deepEqual(wav.subarray(44), Buffer.from(samples));
  const capped = await extractMovAudio(file, 1024);
  assert.match(capped.skipReason, /size limit/);
  assert.equal(capped.blob, undefined);
});

test('WAV header updates preserve audio across multiple chunks and count only final bytes', async () => {
  const samples = Buffer.alloc(100 * 32000);
  for (let i = 0; i < samples.length; i += 1) samples[i] = i % 251;
  const file = await makeVideo(new MovOutputFormat(), 'pcm-s16', samples, 100, { codec: 'pcm-s16' });
  const bytes = samples.length + 44;
  const result = await extractMovAudio(file, bytes);
  assert.equal(result.durationSeconds, 100);
  assert.equal(result.blob.size, bytes);
  const wav = Buffer.from(await result.blob.arrayBuffer());
  assert.equal(wav.readUInt32LE(4), bytes - 8);
  assert.equal(wav.readUInt32LE(40), samples.length);
  assert.ok(wav.subarray(44).equals(samples));
  const capped = await extractMovAudio(file, bytes - 1);
  assert.match(capped.skipReason, /size limit/);
  assert.equal(capped.blob, undefined);
});

test('MOV and WebM without an audio track are skipped before upload', async () => {
  for (const format of [new MovOutputFormat(), new WebMOutputFormat()]) {
    const result = await extractMovAudio(await makeVideo(format), 20 * 1024 ** 3);
    assert.deepEqual(result, { skipReason: 'No audio track found.' });
  }
});
