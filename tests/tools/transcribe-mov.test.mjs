import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  BlobSource, BufferTarget, EncodedAudioPacketSource, EncodedPacket, EncodedPacketSink,
  EncodedVideoPacketSource, Input, MovOutputFormat, MP4, Output
} from 'mediabunny';
import { extractMovAudio } from '../../build/entries/transcribe-mov.entry.mjs';

async function makeMov(codec, data, duration, decoderConfig) {
  const target = new BufferTarget();
  const output = new Output({ format: new MovOutputFormat(), target });
  const video = new EncodedVideoPacketSource('vp9');
  output.addVideoTrack(video);
  const audio = codec && new EncodedAudioPacketSource(codec);
  if (audio) output.addAudioTrack(audio);
  await output.start();
  // A 16x16 black frame that lasts longer than the audio in either fixture.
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
  return new File([target.buffer], 'recording.MOV', { type: 'video/quicktime' });
}

test('MOV with AAC becomes audio-only M4A without re-encoding', async () => {
  // One silent AAC-LC frame at 16 kHz.
  const frame = Uint8Array.of(0x01, 0x18, 0x20, 0x07);
  const file = await makeMov('aac', frame, 1024 / 16000, {
    codec: 'mp4a.40.2', description: Uint8Array.of(0x14, 0x08)
  });
  const result = await extractMovAudio(file, 100000);
  assert.equal(result.format, 'm4a');
  assert.equal(result.blob.type, 'audio/mp4');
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
  const file = await makeMov('pcm-s16', samples, 1, { codec: 'pcm-s16' });
  const result = await extractMovAudio(file, 100000);
  assert.equal(result.format, 'wav');
  assert.equal(result.blob.type, 'audio/wav');
  assert.equal(result.durationSeconds, 1);
  const wav = Buffer.from(await result.blob.arrayBuffer());
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.toString('ascii', 8, 12), 'WAVE');
  assert.deepEqual(wav.subarray(44), Buffer.from(samples));
  const capped = await extractMovAudio(file, 1024);
  assert.match(capped.skipReason, /size limit/);
  assert.equal(capped.blob, undefined);
});

test('MOV without an audio track is skipped before upload', async () => {
  const result = await extractMovAudio(await makeMov(), 100000);
  assert.deepEqual(result, { skipReason: 'No audio track found.' });
});
