/*! Mediabunny source (MPL-2.0): https://www.npmjs.com/package/mediabunny/v/1.66.7 */
import {
  BlobSource, Conversion, FLAC, Input, MP3, MP4, Mp4OutputFormat, OGG, Output, QTFF,
  StreamTarget, WAVE, WavOutputFormat, WEBM
} from 'mediabunny';

const CHUNK_BYTES = 1024 * 1024;
// The services accept eight hours. Mono 16 kHz s16 plus its WAV header fits RIFF.
const MAX_WAV_BYTES = 8 * 60 * 60 * 16000 * 2 + 44;

// Some browsers cannot load metadata for files the worker can transcribe.
// Read the container from the Blob without decoding or copying the whole file.
export async function readMediaDuration(file) {
  const input = new Input({ source: new BlobSource(file), formats: [MP4, WEBM, WAVE, FLAC, OGG, MP3] });
  try {
    if (!await input.getPrimaryAudioTrack()) return null;
    return await input.computeDuration();
  } finally {
    input.dispose();
  }
}

function audioTarget(chunks) {
  return new StreamTarget(new WritableStream({
    write({ position, data }) {
      // Chunked writes stay within aligned blocks. Both muxers seek back to
      // patch headers, so replace only the affected bytes in the old block.
      const index = Math.floor(position / CHUNK_BYTES);
      const offset = position % CHUNK_BYTES;
      const old = chunks[index];
      chunks[index] = old
        ? new Blob([old.slice(0, offset), data, old.slice(offset + data.byteLength)])
        : new Blob([data]);
    }
  }), { chunked: true, chunkSize: CHUNK_BYTES });
}

// Read only the primary audio track. The browser need not support the video codec.
export async function extractMovAudio(file, maxBytes) {
  const input = new Input({ source: new BlobSource(file), formats: [QTFF, MP4, WEBM] });
  try {
    const track = await input.getPrimaryAudioTrack();
    if (!track) return { skipReason: 'No audio track found.' };

    // Copy AAC packets without re-encoding. For other decodable audio, make
    // a mono 16 kHz PCM file that both transcription services can read.
    const copyAac = await track.getCodec() === 'aac';
    const chunks = [];
    const target = audioTarget(chunks);
    const output = new Output({
      format: copyAac ? new Mp4OutputFormat({ fastStart: false }) : new WavOutputFormat(),
      target
    });
    const conversion = await Conversion.init({
      input,
      output,
      tracks: 'primary',
      video: { discard: true },
      audio: copyAac ? {} : { codec: 'pcm-s16', sampleRate: 16000, numberOfChannels: 1 },
      tags: {},
      showWarnings: false
    });
    if (!conversion.isValid) {
      // Home GPU accepts these containers directly, even if the browser
      // cannot decode their audio or read their duration with a media element.
      if (/\.(mp4|webm)$/i.test(file.name)) return { durationSeconds: await input.computeDuration() };
      return { skipReason: 'Unsupported MOV audio codec. Export the audio as M4A or WAV and try again.' };
    }

    // A compressed track can expand past the upload limit during conversion.
    const limit = copyAac ? maxBytes : Math.min(maxBytes, MAX_WAV_BYTES);
    let tooLarge = false;
    target.on('write', ({ end }) => {
      if (end > limit && !tooLarge) {
        tooLarge = true;
        void conversion.cancel();
      }
    });
    try {
      await conversion.execute();
    } catch (error) {
      if (!tooLarge) throw error;
    }
    if (tooLarge) {
      return { skipReason: limit < maxBytes
        ? 'Extracted audio exceeds the 8-hour limit.'
        : 'Extracted audio exceeds the file size limit.' };
    }

    // Price and approve the actual audio, which can be shorter than the video.
    const blob = new Blob(chunks, { type: copyAac ? 'audio/mp4' : 'audio/wav' });
    const audio = new Input({ source: new BlobSource(blob), formats: [MP4, WAVE] });
    try {
      return {
        blob,
        format: copyAac ? 'm4a' : 'wav',
        durationSeconds: await audio.computeDuration()
      };
    } finally {
      audio.dispose();
    }
  } finally {
    input.dispose();
  }
}
