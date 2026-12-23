(() => {
  'use strict';

  const RECORDINGS = {
    ocean: '/audio/ocean/gentle-water.json',
    cove: '/audio/ocean/quiet-beach.json'
  };
  const CROSSFADE = 6;
  const clamp = (value, fallback = 0) => Number.isFinite(Number(value))
    ? Math.max(0, Math.min(1, Number(value))) : fallback;
  const condition = (value, maximum, fallback, minimum = 0) => value !== null && value !== ''
    && typeof value !== 'boolean' && Number.isFinite(Number(value))
    ? Math.max(minimum, Math.min(maximum, Number(value))) : fallback;
  const recordingBytes = (data) => {
    if (typeof Uint8Array.fromBase64 === 'function') return Uint8Array.fromBase64(data);
    const binary = window.atob(data);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index++) bytes[index] = binary.charCodeAt(index);
    return bytes;
  };

  const create = ({ onStatus = () => {}, onError = () => {} } = {}) => {
    let context = null;
    let master = null;
    let immersion = null;
    let enabled = false;
    let visible = true;
    let disposed = false;
    let volume = 0.35;
    let fade = 1;
    let scene = 'ocean';
    const conditions = { wind: 2.4, waveHeight: 0.65, shore: 0, pan: 0, wash: 0.5, rain: 0, submerged: false };
    let epoch = 0;
    let scheduler = 0;
    let suspendTimer = 0;
    let windLayer = null;
    let windBuffer = null;
    let rainLayer = null;
    let rainBuffer = null;
    const mixTargets = new WeakMap();
    const layers = new Set();
    const buffers = new Map();
    const requests = new Map();
    const controllers = new Set();

    const notify = (state) => {
      if (!disposed) onStatus({ state, enabled });
    };
    const shouldPlay = () => enabled && visible && fade > 0 && !disposed;
    const disconnect = (node) => { try { node.disconnect(); } catch (_) {} };
    const hold = (parameter, time) => {
      if (typeof parameter.cancelAndHoldAtTime === 'function') parameter.cancelAndHoldAtTime(time);
      else {
        const value = parameter.value;
        parameter.cancelScheduledValues(time);
        parameter.setValueAtTime(value, time);
      }
    };
    const updateGain = (seconds = 0.65) => {
      if (!master || !context || disposed) return;
      const now = context.currentTime;
      hold(master.gain, now);
      master.gain.linearRampToValueAtTime(shouldPlay() ? Math.pow(volume, 1.35) * fade : 0, now + seconds);
    };
    // Panning and wave motion arrive much more frequently than weather
    // changes. Leave unrelated audio ramps alone as the camera turns.
    const smooth = (parameter, target, seconds = 0.85) => {
      if (mixTargets.get(parameter) === target) return;
      mixTargets.set(parameter, target);
      hold(parameter, context.currentTime);
      parameter.setTargetAtTime(target, context.currentTime, seconds);
    };
    const updateMix = () => {
      if (!context || !layers.size || disposed) return;
      const swell = Math.sqrt(conditions.waveHeight / 5);
      const breeze = conditions.wind / 20;
      const shore = scene === 'cove' ? conditions.shore : 0;
      const { wash, submerged } = conditions;
      // The simulator sends one rain update per 1/30 change. The final
      // near-zero sample may be the last event for a stationary camera.
      const rain = Math.round(conditions.rain * 30) ? conditions.rain : 0;
      const pan = conditions.pan * Math.sqrt(shore) * (submerged ? 0.25 : 0.7);
      // Transfer energy from breaking surf to the rocky lapping recording
      // on the retreat. Both passages run continuously at their native speed.
      const energy = 0.5 + 0.25 * swell;
      const surf = 0.025 + 0.25 * swell + shore * (0.28 + 0.18 * swell + 0.24 * wash);
      for (const layer of layers) {
        const breaking = layer.name === 'cove';
        smooth(layer.gain.gain, energy * (breaking ? surf : 1 - surf));
        if (layer.panner) smooth(layer.panner.pan, breaking ? pan : -pan * 0.28, 0.16);
        if (layer.distance) smooth(layer.distance.frequency, 2600 + shore * (5000 + 4800 * wash), 0.42);
      }
      smooth(immersion.frequency, submerged ? 490 : context.sampleRate * 0.46, 0.12);
      if (windLayer) {
        smooth(windLayer.gain.gain, submerged ? 0 : 0.12 * Math.pow(breeze, 1.5) * (1 - shore * 0.2));
        smooth(windLayer.filter.frequency, 280 + 850 * breeze);
      }
      if (rain > 0 && shouldPlay() && !rainLayer) beginRain();
      if (rainLayer) {
        smooth(rainLayer.gain.gain, rain * (submerged ? 0.04 : 0.18), 0.4);
        if (rain > 0) rainLayer.stopAt = null;
        else if (rainLayer.stopAt === null) rainLayer.stopAt = context.currentTime + 3;
      }
    };
    const stopLayer = (layer) => {
      if (!layers.has(layer)) return;
      for (const clip of layer.clips) {
        clip.source.onended = null;
        try { clip.source.stop(); } catch (_) {}
        disconnect(clip.source);
        disconnect(clip.gain);
      }
      layer.clips.clear();
      disconnect(layer.gain);
      if (layer.panner) disconnect(layer.panner);
      if (layer.distance) disconnect(layer.distance);
      layers.delete(layer);
    };
    const stopRain = () => {
      if (!rainLayer) return;
      try { rainLayer.source.stop(); } catch (_) {}
      disconnect(rainLayer.source);
      disconnect(rainLayer.gain);
      rainLayer = null;
    };
    const stopLayers = () => {
      window.clearInterval(scheduler);
      scheduler = 0;
      [...layers].forEach(stopLayer);
      stopRain();
      if (windLayer) {
        try { windLayer.source.stop(); } catch (_) {}
        Object.values(windLayer).forEach(disconnect);
        windLayer = null;
      }
    };

    const load = (name) => {
      if (buffers.has(name)) return Promise.resolve(buffers.get(name));
      if (requests.has(name)) return requests.get(name);
      const controller = new AbortController();
      controllers.add(controller);
      const timeout = window.setTimeout(() => controller.abort(), 20000);
      const request = (async () => {
        try {
          const response = await fetch(RECORDINGS[name], { signal: controller.signal, credentials: 'same-origin' });
          if (!response.ok || response.status === 204) throw new Error('The ocean recording could not be loaded.');
          // A JSON envelope keeps download managers from taking over background
          // media requests. The enclosed recording remains an ordinary MP3.
          const payload = await response.json();
          if (disposed || payload.encoding !== 'base64' || payload.mediaType !== 'audio/mpeg'
            || typeof payload.data !== 'string' || !payload.data.length || payload.data.length > 11 * 1024 * 1024) {
            throw new Error('The ocean recording is unavailable.');
          }
          const bytes = recordingBytes(payload.data);
          const buffer = await context.decodeAudioData(bytes.buffer);
          if (disposed) throw new Error('Audio has been closed.');
          if (buffer.duration < 15 || buffer.duration > 240 || buffer.numberOfChannels > 2) {
            throw new Error('The ocean recording has an unsupported format.');
          }
          buffers.set(name, buffer);
          return buffer;
        } finally {
          window.clearTimeout(timeout);
          controllers.delete(controller);
          requests.delete(name);
        }
      })();
      requests.set(name, request);
      return request;
    };

    const scheduleClip = (layer, when) => {
      // Long, unaltered field-recording passages preserve natural wave timing.
      // Changing the passage and its length avoids an obvious short repeating loop.
      const duration = Math.min(layer.buffer.duration - 0.5, 48 + Math.random() * 24);
      let offset = Math.random() * Math.max(0, layer.buffer.duration - duration - 0.25);
      if (Math.abs(offset - layer.lastOffset) < 8) {
        offset = (offset + layer.buffer.duration * 0.31) % Math.max(0.01, layer.buffer.duration - duration - 0.25);
      }
      layer.lastOffset = offset;
      const source = context.createBufferSource();
      const gain = context.createGain();
      source.buffer = layer.buffer;
      source.connect(gain);
      gain.connect(layer.gain);
      const fadeIn = new Float32Array(65);
      const fadeOut = new Float32Array(65);
      for (let index = 0; index < fadeIn.length; index += 1) {
        const angle = index / (fadeIn.length - 1) * Math.PI * 0.5;
        fadeIn[index] = Math.sin(angle);
        fadeOut[index] = Math.cos(angle);
      }
      gain.gain.setValueAtTime(0, when);
      gain.gain.setValueCurveAtTime(fadeIn, when, CROSSFADE);
      gain.gain.setValueAtTime(1, when + duration - CROSSFADE);
      gain.gain.setValueCurveAtTime(fadeOut, when + duration - CROSSFADE, CROSSFADE);
      const clip = { source, gain };
      layer.clips.add(clip);
      source.onended = () => {
        layer.clips.delete(clip);
        disconnect(source);
        disconnect(gain);
      };
      source.start(when, offset, duration);
      layer.nextAt = when + duration - CROSSFADE;
    };

    const pump = () => {
      if (!shouldPlay() || !context || context.state !== 'running') return;
      const now = context.currentTime;
      if (rainLayer && rainLayer.stopAt !== null && now >= rainLayer.stopAt) stopRain();
      for (const layer of layers) {
        if (layer.nextAt <= now + 2) {
          // Timers can be throttled without notice. Do not schedule in the past.
          scheduleClip(layer, Math.max(now + 0.025, layer.nextAt));
        }
      }
    };

    const beginLayer = (name, buffer) => {
      if ([...layers].some(layer => layer.name === name)) return;
      const gain = context.createGain();
      const distance = name === 'cove' ? context.createBiquadFilter() : null;
      const panner = context.createStereoPanner?.();
      if (distance) {
        distance.type = 'lowpass';
        distance.frequency.value = 2600;
        distance.Q.value = -3;
        gain.connect(distance);
      }
      (distance || gain).connect(panner || master);
      if (panner) panner.connect(master);
      gain.gain.value = 0;
      const layer = { name, buffer, gain, distance, panner, clips: new Set(), nextAt: 0, lastOffset: -100 };
      layers.add(layer);
      scheduleClip(layer, context.currentTime + 0.04);
      if (!scheduler) scheduler = window.setInterval(pump, 1000);
    };

    // A diffuse patter with small resonant splashes, mixed into one cached
    // stereo buffer. No per-drop nodes, downloads or animation callbacks.
    const beginRain = () => {
      if (!rainBuffer) {
        const rate = context.sampleRate;
        const length = Math.round(rate * 4.7);
        rainBuffer = context.createBuffer(2, length, rate);
        for (let channel = 0; channel < 2; channel++) {
          const data = rainBuffer.getChannelData(channel);
          let smoothNoise = 0;
          for (let i = 0; i < length; i++) {
            const noise = Math.random() - 0.5;
            smoothNoise += (noise - smoothNoise) * 0.65;
            data[i] = smoothNoise * 0.37;
          }
          for (let i = 0; i < 540; i++) {
            const start = Math.floor(Math.random() * length);
            const pitch = 2 * Math.PI * (650 + Math.random() * 3500) / rate;
            const duration = rate * (0.001 + Math.random() * 0.002);
            // A damped oscillator needs just one sine/cosine pair per drop.
            const decay = Math.exp(-1 / duration);
            const feedback = 2 * decay * Math.cos(pitch);
            let sample = (0.06 + Math.random() ** 3 * 0.29) * Math.sin(pitch) * decay;
            let previous = 0;
            for (let j = 1; j < 6 * duration; j++) {
              data[(start + j) % length] += sample;
              const next = feedback * sample - decay * decay * previous;
              previous = sample;
              sample = next;
            }
          }
        }
      }
      const source = context.createBufferSource();
      const gain = context.createGain();
      source.buffer = rainBuffer;
      source.loop = true;
      gain.gain.value = 0;
      source.connect(gain);
      gain.connect(master);
      source.start(context.currentTime, Math.random() * rainBuffer.duration);
      rainLayer = { source, gain, stopAt: null };
    };

    const beginWind = () => {
      if (windLayer) return;
      if (!windBuffer) {
        const length = Math.round(context.sampleRate * 16);
        const overlap = Math.round(context.sampleRate * 0.25);
        windBuffer = context.createBuffer(1, length, context.sampleRate);
        const samples = windBuffer.getChannelData(0);
        // Interpolate the slow gust envelope between short blocks. Generate
        // the tail directly into the head to avoid a second 16-second buffer.
        const gust = index => {
          const phase = index / length * Math.PI * 2;
          return 0.72 + 0.16 * Math.sin(phase) + 0.12 * Math.sin(phase * 3 + 0.7);
        };
        const block = 128;
        let previous = 0;
        let amplitude = gust(0);
        for (let start = 0; start < length + overlap; start += block) {
          const step = (gust(start + block) - amplitude) / block;
          const end = Math.min(start + block, length + overlap);
          for (let index = start; index < end; index++, amplitude += step) {
            previous = previous * 0.96 + (Math.random() * 2 - 1) * 0.12;
            const sample = previous * amplitude;
            if (index < length) samples[index] = sample;
            else {
              const head = index - length;
              const blend = head / overlap;
              samples[head] = sample * (1 - blend) + samples[head] * blend;
            }
          }
        }
      }
      const source = context.createBufferSource();
      const filter = context.createBiquadFilter();
      const highpass = context.createBiquadFilter();
      const gain = context.createGain();
      source.buffer = windBuffer;
      source.loop = true;
      filter.type = 'lowpass';
      filter.frequency.value = 280;
      filter.Q.value = 0.5;
      highpass.type = 'highpass';
      highpass.frequency.value = 90;
      highpass.Q.value = 0.5;
      gain.gain.value = 0;
      source.connect(filter);
      filter.connect(highpass);
      highpass.connect(gain);
      gain.connect(master);
      windLayer = { source, filter, highpass, gain };
      source.start(context.currentTime + 0.04);
    };

    const activate = async () => {
      const token = ++epoch;
      window.clearTimeout(suspendTimer);
      if (!shouldPlay()) return false;
      try {
        if (!context) {
          const AudioContext = window.AudioContext || window.webkitAudioContext;
          if (!AudioContext) throw new Error('Ocean sound is not supported in this browser.');
          context = new AudioContext({ latencyHint: 'playback', sampleRate: 32000 });
          master = context.createGain();
          master.gain.value = 0;
          immersion = context.createBiquadFilter();
          immersion.type = 'lowpass';
          immersion.frequency.value = context.sampleRate * 0.46;
          immersion.Q.value = -3;
          master.connect(immersion);
          immersion.connect(context.destination);
        }
        // Resume immediately inside the sound-button gesture, before fetching.
        const resumed = context.resume();
        if (buffers.size < Object.keys(RECORDINGS).length) notify('loading');
        const [ocean, cove] = await Promise.all([load('ocean'), load('cove'), resumed]);
        if (token !== epoch || !shouldPlay()) return false;
        beginLayer('ocean', ocean);
        beginLayer('cove', cove);
        beginWind();
        updateMix();
        updateGain(2);
        notify('playing');
        return true;
      } catch (error) {
        if (disposed || token !== epoch) return false;
        enabled = false;
        controllers.forEach(controller => controller.abort());
        stopLayers();
        if (context && context.state !== 'closed') context.suspend().catch(() => {});
        notify('error');
        onError(error);
        return false;
      }
    };

    const suspend = () => {
      epoch += 1;
      window.clearTimeout(suspendTimer);
      if (!context) return;
      updateGain(0.18);
      suspendTimer = window.setTimeout(() => {
        if (shouldPlay() || disposed) return;
        stopLayers();
        context.suspend().catch(() => {});
      }, 240);
    };

    return {
      get enabled() { return enabled; },
      async setEnabled(value) {
        if (disposed) return false;
        enabled = Boolean(value);
        if (enabled && shouldPlay()) return activate();
        suspend();
        notify(enabled ? 'suspended' : 'off');
        return enabled;
      },
      setVolume(value) {
        volume = clamp(value, volume);
        updateGain();
      },
      setScene(value) {
        const next = Object.prototype.hasOwnProperty.call(RECORDINGS, value) ? value : 'ocean';
        if (disposed || next === scene) return;
        scene = next;
        conditions.shore = next === 'cove' ? 0.45 : 0;
        updateMix();
      },
      setConditions(value = {}) {
        if (disposed || !value || typeof value !== 'object') return;
        const next = {
          wind: condition(value.wind, 20, conditions.wind),
          waveHeight: condition(value.waveHeight, 5, conditions.waveHeight),
          shore: condition(value.shore, 1, conditions.shore),
          pan: condition(value.pan, 1, conditions.pan, -1),
          wash: condition(value.wash, 1, conditions.wash),
          rain: condition(value.rain, 1, conditions.rain),
          submerged: typeof value.submerged === 'boolean' ? value.submerged : conditions.submerged,
        };
        if (Object.keys(next).every(key => next[key] === conditions[key])) return;
        Object.assign(conditions, next);
        updateMix();
      },
      setFade(value) {
        const next = clamp(value, fade);
        if (disposed || next === fade) return;
        const wasPlaying = shouldPlay();
        fade = next;
        if (wasPlaying && !shouldPlay()) suspend();
        else if (!wasPlaying && shouldPlay()) void activate();
        else updateGain(0.3);
      },
      setVisible(value) {
        const next = Boolean(value);
        if (disposed || next === visible) return;
        visible = next;
        if (shouldPlay()) void activate();
        else {
          suspend();
          if (enabled) notify('suspended');
        }
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        enabled = false;
        epoch += 1;
        window.clearTimeout(suspendTimer);
        controllers.forEach((controller) => controller.abort());
        controllers.clear();
        stopLayers();
        buffers.clear();
        requests.clear();
        windBuffer = null;
        rainBuffer = null;
        if (master) disconnect(master);
        if (immersion) disconnect(immersion);
        if (context && context.state !== 'closed') context.close().catch(() => {});
        master = null;
        immersion = null;
      }
    };
  };

  window.OceanWaveAudio = { create };
})();
