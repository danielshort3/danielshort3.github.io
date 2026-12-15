/*! Mediabunny source (MPL-2.0): https://www.npmjs.com/package/mediabunny/v/1.66.7 */
import {
  BlobSource, BufferSource, BufferTarget, Conversion, Input, MP4, Mp4OutputFormat,
  Output, QTFF, WAVE, WavOutputFormat
} from 'mediabunny';

// Read only the primary audio track. The browser need not support the video codec.
export async function extractMovAudio(file, maxBytes) {
  const input = new Input({ source: new BlobSource(file), formats: [QTFF, MP4] });
  try {
    const track = await input.getPrimaryAudioTrack();
    if (!track) return { skipReason: 'No audio track found.' };

    // Copy AAC packets without re-encoding. For other decodable audio, make
    // a mono 16 kHz PCM file that both transcription services can read.
    const copyAac = await track.getCodec() === 'aac';
    const target = new BufferTarget();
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
      return { skipReason: 'Unsupported MOV audio codec. Export the audio as M4A or WAV and try again.' };
    }

    // A compressed track can expand past the upload limit during conversion.
    let tooLarge = false;
    target.on('write', ({ end }) => {
      if (end > maxBytes && !tooLarge) {
        tooLarge = true;
        void conversion.cancel();
      }
    });
    try {
      await conversion.execute();
    } catch (error) {
      if (!tooLarge) throw error;
    }
    if (tooLarge) return { skipReason: 'Extracted audio exceeds the file size limit.' };

    // Price and approve the actual audio, which can be shorter than the video.
    const audio = new Input({ source: new BufferSource(target.buffer), formats: [MP4, WAVE] });
    try {
      return {
        blob: new Blob([target.buffer], { type: copyAac ? 'audio/mp4' : 'audio/wav' }),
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
