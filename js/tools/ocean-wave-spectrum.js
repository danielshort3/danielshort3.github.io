(() => {
  'use strict';

  // Tessendorf's deep-water spectrum, evaluated entirely on the GPU after a
  // wind change. Two independent length scales avoid a single repeating swell.
  // https://jtessen.people.clemson.edu/reports/papers_files/waterslides2001.pdf
  // https://developer.nvidia.com/gpugems/gpugems/part-i-natural-effects/chapter-1-effective-water-simulation-physical-models
  const TAU = Math.PI * 2;
  const GRAVITY = 9.81;
  const WIND_ANGLE = 1.12;
  const SWELL_PROFILES = Object.freeze({
    balanced: Object.freeze({ lengthScale: 1, cutoff: .76, ripple: 1, spread: 1 }),
    long: Object.freeze({ lengthScale: 1.65, cutoff: .56, ripple: .7, spread: 1.7 }),
    chop: Object.freeze({ lengthScale: .62, cutoff: 1.05, ripple: 1.6, spread: .7 }),
  });
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const QUALITY_RESOLUTIONS = Object.freeze({
    low: Object.freeze({ size: 64, foamSize: 128 }),
    medium: Object.freeze({ size: 128, foamSize: 256 }),
    high: Object.freeze({ size: 256, foamSize: 512 }),
    ultra: Object.freeze({ size: 512, foamSize: 1024 }),
  });

  const VERTEX_SOURCE = `
    attribute vec2 aPosition;
    varying vec2 vUv;
    void main() {
      vUv = aPosition * 0.5 + 0.5;
      gl_Position = vec4(aPosition, 0.0, 1.0);
    }
  `;

  const EVOLUTION_SOURCE = `
    precision highp float;
    uniform highp sampler2D uSpectrum;
    uniform float uSize;
    uniform float uLength;
    uniform float uTime;
    varying vec2 vUv;
    vec2 multiplyComplex(vec2 a, vec2 b) {
      return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }
    void main() {
      vec2 index = floor(vUv * uSize);
      vec2 signedIndex = index - step(vec2(uSize * 0.5), index) * uSize;
      vec2 waveNumber = signedIndex * (6.28318530718 / uLength);
      float omega = sqrt(9.81 * length(waveNumber));
      float phase = mod(omega * uTime, 6.28318530718);
      vec2 rotation = vec2(cos(phase), sin(phase));
      vec4 initial = texture2D(uSpectrum, vUv);
      vec2 height = multiplyComplex(initial.xy, rotation)
        + multiplyComplex(initial.zw, vec2(rotation.x, -rotation.y));
      // Nyquist bins are self-conjugate and have zero sampled derivative.
      vec2 derivativeK = waveNumber * (1.0 - step(vec2(0.25),
        vec2(0.5) - abs(index - vec2(uSize * 0.5))));
      // Pack slope X + i*slope Z as a second complex transform. Its inverse
      // yields both real spatial derivatives without two additional FFTs.
      vec2 slopes = multiplyComplex(height, vec2(-derivativeK.y, derivativeK.x));
      gl_FragColor = vec4(height, slopes);
    }
  `;

  const FFT_SOURCE = `
    precision highp float;
    uniform highp sampler2D uInput;
    uniform float uSize;
    uniform float uSubSize;
    uniform vec2 uAxis;
    uniform float uPackScale;
    varying vec2 vUv;
    vec2 multiplyComplex(vec2 a, vec2 b) {
      return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }
    vec2 twiddleAt(float index, float size) {
      float angle = 6.28318530718 * mod(index, size) / size;
      return vec2(cos(angle), sin(angle));
    }
    vec4 butterfly(vec4 evenValue, vec4 oddValue, vec2 twiddle) {
      return evenValue + vec4(
        multiplyComplex(twiddle, oddValue.xy),
        multiplyComplex(twiddle, oddValue.zw));
    }
    void main() {
      float original = dot(vUv, uAxis);
      float index = floor(original * uSize);
      float stride = uSubSize == 2.0 ? 1.0 : uSubSize * 0.25;
      float sourceIndex = floor(index / uSubSize) * stride + mod(index, stride);
      vec2 uv = vUv + uAxis * ((sourceIndex + 0.5) / uSize - original);
      vec4 a = texture2D(uInput, uv);
      vec4 b = texture2D(uInput, uv + uAxis * 0.5);
      if (uSubSize > 2.0) {
        // Fuse two Stockham stages. The two intermediate butterflies
        // share a twiddle and start a quarter of a texture apart.
        vec2 first = twiddleAt(index, uSubSize * 0.5);
        vec4 c = texture2D(uInput, uv + uAxis * 0.25);
        vec4 d = texture2D(uInput, uv + uAxis * 0.75);
        a = butterfly(a, b, first);
        b = butterfly(c, d, first);
      }
      vec4 result = butterfly(a, b, twiddleAt(index, uSubSize));
      // The final vertical stage writes height and both slopes directly.
      gl_FragColor = uPackScale < 0.0 ? result : vec4(result.rba, 0.0) * uPackScale;
    }
  `;

  const FOAM_SOURCE = `
    precision highp float;
    uniform sampler2D uPrevious;
    uniform sampler2D uSwell;
    uniform sampler2D uRipple;
    uniform vec2 uLengths;
    uniform vec2 uFieldSizes;
    uniform float uLinear;
    uniform vec2 uOrigin;
    uniform vec2 uPreviousOrigin;
    uniform float uLength;
    uniform float uSize;
    uniform float uPreviousSize;
    uniform float uDelta;
    uniform float uTime;
    uniform float uWind;
    uniform float uHeight;
    uniform float uScene;
    uniform float uReset;
    varying vec2 vUv;
    /* OCEAN_SHORE */
    vec2 rotate(vec2 p, float angle) {
      float c = cos(angle), s = sin(angle);
      return vec2(c * p.x - s * p.y,s * p.x + c * p.y);
    }
    vec3 sampleWave(sampler2D field, vec2 uv, float size) {
      if (uLinear > .5) return texture2D(field,uv,-16.0).rgb;
      vec2 pixel = uv * size - .5;
      vec2 base = (floor(pixel) + .5) / size;
      vec2 f = fract(pixel);
      vec3 a = texture2D(field,base).rgb;
      vec3 b = texture2D(field,base + vec2(1.0 / size,0.0)).rgb;
      vec3 c = texture2D(field,base + vec2(0.0,1.0 / size)).rgb;
      vec3 d = texture2D(field,base + vec2(1.0 / size)).rgb;
      return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
    }
    float previousDensity(vec2 uv) {
      // Explicit bilinear advection also works on devices without float-linear
      // textures. Otherwise sub-texel drift would stick or disappear in steps.
      vec2 pixel = uv * uPreviousSize - .5;
      vec2 base = (floor(pixel) + .5) / uPreviousSize;
      vec2 f = fract(pixel);
      float a = texture2D(uPrevious,base).r;
      float b = texture2D(uPrevious,base + vec2(1.0 / uPreviousSize,0.0)).r;
      float c = texture2D(uPrevious,base + vec2(0.0,1.0 / uPreviousSize)).r;
      float d = texture2D(uPrevious,base + vec2(1.0 / uPreviousSize)).r;
      return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
    }
    void main() {
      vec2 world = uOrigin + vUv * uLength;
      vec3 wave = sampleWave(uSwell,world / uLengths.x,uFieldSizes.x);
      vec3 ripple = sampleWave(uRipple,rotate(world,.42) / uLengths.y + vec2(.173,.387),uFieldSizes.y);
      ripple.yz = rotate(ripple.yz,-.42);
      wave += ripple;
      float sigma = max(.08,uHeight * .25);
      float shape = clamp(wave.x / sigma,-2.5,2.5);
      wave.x += sigma * .12 * (shape * shape - 1.0) * smoothstep(0.0,.15,uHeight);
      wave.yz *= max(.4,1.0 + .24 * shape);
      vec3 shore = vec3(0.0);
      if (uScene > .5) {
        shore = shoreGeometry(world);
        wave = nearshoreSurfaceGeometry(world,shore,wave,uTime,uHeight);
      }
      float crest = smoothstep(.12,.95,wave.x / sigma);
      float source = smoothstep(.38,.9,length(wave.yz)) * smoothstep(4.0,14.0,uWind) * crest;
      vec2 drift = vec2(.436,.900) * (.035 + uWind * .013);
      float wet = 1.0;
      if (uScene > .5) {
        float width = .16 + min(uHeight,3.0) * .37;
        float zone = (shore.x - width * .68) / width;
        float breaker = exp(-zone * zone);
        vec2 offshore = normalize(shore.yz);
        // Slope into the beach marks the rolling front. Send newly aerated
        // water up the sand, then carry the remaining froth out in the trough.
        float front = smoothstep(-.018,.055,dot(offshore,wave.yz));
        float plunging = smoothstep(.03,.86,wave.x / sigma) * (.36 + .64 * front);
        float rim = 1.0 - smoothstep(.02,.15,abs(shore.x + wave.x));
        source = max(source,(breaker * plunging + rim * .45) * smoothstep(.03,.2,uHeight));
        drift += offshore * (.32 - .93 * front) * exp(-max(0.0,shore.x));
        wet = smoothstep(-.22,.02,shore.x + wave.x);
      }
      vec2 previousUv = (world - drift * uDelta - uPreviousOrigin) / uLength;
      float inside = step(0.0,previousUv.x) * step(0.0,previousUv.y)
        * step(previousUv.x,1.0) * step(previousUv.y,1.0);
      float history = previousDensity(clamp(previousUv,vec2(0.0),vec2(1.0)))
        * inside * (1.0 - uReset) * exp(-uDelta * .24);
      // A rate-based source and exponential decay give the same lifetime at
      // 30/60 Hz; previous-frame density is never replaced by procedural noise.
      float density = history + (1.0 - history) * (1.0 - exp(-source * uDelta * 2.4));
      density *= mix(exp(-uDelta * 2.5),1.0,wet);
      gl_FragColor = vec4(clamp(density,0.0,1.0),0.0,0.0,1.0);
    }
  `;

  const makeGaussian = (size, seed) => {
    const values = new Float32Array(size * size * 2);
    // Seed by signed wave number rather than texture offset, preserving the
    // existing long waves when quality adds or removes high-frequency bins.
    for (let y = 0; y < size; y++) {
      const ky = y < size / 2 ? y : y - size;
      for (let x = 0; x < size; x++) {
        const kx = x < size / 2 ? x : x - size;
        let state = (seed ^ Math.imul(kx, 374761393) ^ Math.imul(ky, 668265263)) >>> 0;
        state = Math.imul(state ^ (state >>> 13), 1274126177) >>> 0;
        state = (state ^ (state >>> 16)) >>> 0;
        const a = (state + .5) / 4294967296;
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        const b = (state + .5) / 4294967296;
        const radius = Math.sqrt(-2 * Math.log(a));
        const angle = TAU * b;
        const index = (y * size + x) * 2;
        values[index] = radius * Math.cos(angle);
        values[index + 1] = radius * Math.sin(angle);
      }
    }
    return values;
  };

  const createFieldSet = (gl, options) => {
    if (!gl || gl.isContextLost()) return null;
    const precision = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
    if (!precision || precision.precision < 16 || !gl.getExtension('OES_texture_float')) return null;
    gl.getExtension('WEBGL_color_buffer_float');
    const linear = Boolean(gl.getExtension('OES_texture_float_linear'));
    let mipmapped = linear;
    let validateUpdatedMipmaps = true;
    const { size, foamSize } = options;
    const resources = { textures: [], programs: [], shaders: [], buffers: [], framebuffers: [] };
    const mipTextures = [];
    let disposed = false;
    const previous = {
      framebuffer: gl.getParameter(gl.FRAMEBUFFER_BINDING),
      arrayBuffer: gl.getParameter(gl.ARRAY_BUFFER_BINDING),
      activeTexture: gl.getParameter(gl.ACTIVE_TEXTURE),
      texture: gl.getParameter(gl.TEXTURE_BINDING_2D),
    };

    const dispose = () => {
      if (disposed) return;
      disposed = true;
      resources.textures.forEach((texture) => gl.deleteTexture(texture));
      resources.programs.forEach((program) => gl.deleteProgram(program));
      resources.shaders.forEach((shader) => gl.deleteShader(shader));
      resources.buffers.forEach((buffer) => gl.deleteBuffer(buffer));
      resources.framebuffers.forEach((framebuffer) => gl.deleteFramebuffer(framebuffer));
    };

    const makeProgram = (fragmentSource, names) => {
      const compile = (type, source) => {
        const shader = gl.createShader(type);
        if (!shader) throw new Error('Unable to allocate ocean spectrum shader.');
        resources.shaders.push(shader);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          throw new Error(gl.getShaderInfoLog(shader) || 'Ocean spectrum shader compilation failed.');
        }
        return shader;
      };
      const program = gl.createProgram();
      if (!program) throw new Error('Unable to allocate ocean spectrum program.');
      resources.programs.push(program);
      gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX_SOURCE));
      gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentSource));
      gl.bindAttribLocation(program, 0, 'aPosition');
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(program) || 'Ocean spectrum program linking failed.');
      }
      const uniforms = {};
      names.forEach((name) => { uniforms[name] = gl.getUniformLocation(program, name); });
      return { program, uniforms };
    };

    const disableMipmaps = () => {
      mipmapped = false;
      for (const texture of mipTextures) {
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, linear ? gl.LINEAR : gl.NEAREST);
      }
    };
    const makeTexture = (filtered, withMipmaps = true, repeat = true, dimension = size) => {
      const texture = gl.createTexture();
      if (!texture) throw new Error('Unable to allocate ocean spectrum texture.');
      resources.textures.push(texture);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      const filter = filtered && linear ? gl.LINEAR : gl.NEAREST;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, dimension, dimension, 0, gl.RGBA, gl.FLOAT, null);
      if (gl.getError() !== gl.NO_ERROR) throw new Error('Ocean spectrum texture allocation failed.');
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        throw new Error('Ocean spectrum target is unsupported.');
      }
      if (filtered && withMipmaps && mipmapped) {
        mipTextures.push(texture);
        gl.generateMipmap(gl.TEXTURE_2D);
        if (gl.getError() === gl.NO_ERROR) gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        else disableMipmaps();
      }
      return texture;
    };

    try {
      const framebuffer = gl.createFramebuffer();
      if (!framebuffer) throw new Error('Unable to allocate ocean spectrum framebuffer.');
      resources.framebuffers.push(framebuffer);
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      const ping = makeTexture(false);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ping, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        dispose();
        return null;
      }
      const pong = makeTexture(false);
      const cascades = [
        { length: 180, seed: 78197, swell: true },
        { length: 18, seed: 249433, swell: false },
      ].map((config) => ({
        ...config,
        texture: makeTexture(true),
        initial: makeTexture(false),
        gaussian: makeGaussian(size, config.seed),
        waveNumbers: Float64Array.from({ length: size }, (_, i) => (i < size / 2 ? i : i - size) * TAU / config.length),
        basePower: new Float64Array(size * size),
      }));
      // Uploads are sequential. Sharing the scratch arrays leaves room to
      // cache each profile's wind-independent power without increasing memory.
      const coefficients = new Float32Array(size * size * 2);
      const upload = new Float32Array(size * size * 4);
      const fields = cascades.map((cascade) => ({ texture: cascade.texture, size, length: cascade.length }));
      const evolution = makeProgram(EVOLUTION_SOURCE, ['uSpectrum', 'uSize', 'uLength', 'uTime']);
      const fft = makeProgram(FFT_SOURCE, ['uInput', 'uSize', 'uSubSize', 'uAxis', 'uPackScale']);
      // Odd exponents (128, 512) need one radix-2 stage before radix-4 pairs.
      const firstStage = Math.log2(size) % 2 ? 2 : 4;
      const shoreSource = window.OceanWaveShaders?.shoreSource || `
        vec3 shoreGeometry(vec2 p) { return vec3(100.0,.085,0.0); }
        vec3 nearshoreSurfaceGeometry(vec2 p, vec3 shore, vec3 wave, float seconds, float height) { return wave; }
      `;
      const foamProgram = makeProgram(FOAM_SOURCE.replace('/* OCEAN_SHORE */', shoreSource), [
        'uPrevious', 'uSwell', 'uRipple', 'uLengths', 'uFieldSizes', 'uLinear', 'uOrigin', 'uPreviousOrigin', 'uLength',
        'uSize', 'uPreviousSize', 'uDelta', 'uTime', 'uWind', 'uHeight', 'uScene', 'uReset', 'tideLevel',
      ]);
      let foamPrevious = makeTexture(true, false, false, foamSize);
      let foamTarget = makeTexture(true, false, false, foamSize);
      // Stable descriptor; texture swaps after update. World mapping is
      // uv = (worldXZ - vec2(originX, originZ)) / length, with no rotation.
      const foam = { texture: foamPrevious, size: foamSize, length: 180, originX: -90, originZ: -90, tideLevel: 0 };
      let viewX = -90;
      let viewZ = -90;
      let scene = 'ocean';
      let tideLevel = 0;
      let viewVersion = 0;
      let previousViewVersion = -1;
      let previousScene = scene;
      const triangle = gl.createBuffer();
      if (!triangle) throw new Error('Unable to allocate ocean spectrum triangle.');
      resources.buffers.push(triangle);
      gl.bindBuffer(gl.ARRAY_BUFFER, triangle);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      let previousWind = NaN;
      let previousTime = NaN;
      let previousHeight = NaN;
      let previousSwell = '';
      let inheritedFoam = null;
      const inheritFoam = (history, seconds) => {
        inheritedFoam = { ...history };
        foam.originX = history.originX;
        foam.originZ = history.originZ;
        foam.tideLevel = history.tideLevel;
        previousTime = Number.isFinite(seconds) ? seconds : 0;
        previousScene = scene;
      };

      const prepareProfile = (cascade, profile) => {
        const { waveNumbers, basePower } = cascade;
        const damping = cascade.swell ? 0.7 : 0.028;
        const direction = WIND_ANGLE + (cascade.swell ? -0.3 : 0.16);
        const windX = Math.cos(direction);
        const windZ = Math.sin(direction);
        // A second, oblique wave train shares the swell transform. Blend its
        // energy into the directional spectrum before height normalization.
        const crossX = Math.cos(direction + 1.21);
        const crossZ = Math.sin(direction + 1.21);
        for (let y = 0; y < size; y++) {
          const kz = waveNumbers[y];
          for (let x = 0; x < size; x++) {
            const kx = waveNumbers[x];
            const k2 = kx * kx + kz * kz;
            if (k2 === 0) continue;
            const k = Math.sqrt(k2);
            const alignment = (kx * windX + kz * windZ) / k;
            // Complementary broad bands retain a continuous range of scales.
            const ratio = k / profile.cutoff;
            const longBand = Math.exp(-(ratio * ratio * ratio * ratio));
            const band = cascade.swell ? longBand : 1 - longBand;
            const directionality = 0.07 + 0.93 * Math.pow(alignment * alignment, cascade.swell ? profile.spread : 1);
            const travel = alignment > 0 ? 0.12 : 1;
            let power = directionality * travel;
            if (cascade.swell) {
              const across = (kx * crossX + kz * crossZ) / k;
              const lobe = across * across;
              power += .52 * lobe * lobe * lobe * (across > 0 ? .12 : 1);
            }
            basePower[y * size + x] = Math.exp(-k2 * damping * damping) * power * band / (k2 * k2);
          }
        }
      };

      const initialize = (cascade, wind, profile) => {
        const { waveNumbers, basePower, gaussian } = cascade;
        const effectiveWind = cascade.swell ? 7.6 + wind * 0.25 : Math.max(0.8, wind);
        const largestWave = effectiveWind * effectiveWind / GRAVITY * (cascade.swell ? profile.lengthScale : 1);
        let energy = 0;
        for (let y = 0; y < size; y++) {
          const kz = waveNumbers[y];
          for (let x = 0; x < size; x++) {
            const kx = waveNumbers[x];
            const k2 = kx * kx + kz * kz;
            const bin = y * size + x;
            const base = basePower[bin];
            const power = base === 0 ? 0 : base * Math.exp(-1 / (k2 * largestWave * largestWave));
            const scale = Math.sqrt(power * 0.5);
            const index = bin * 2;
            coefficients[index] = gaussian[index] * scale;
            coefficients[index + 1] = gaussian[index + 1] * scale;
            energy += power;
          }
        }
        // E[h^2] = 2*sum(P). An unnormalized inverse FFT retains this variance.
        const normalize = energy > 0 ? 1 / Math.sqrt(2 * energy) : 0;
        for (let y = 0; y < size; y++) {
          for (let x = 0; x < size; x++) {
            const index = (y * size + x) * 2;
            const mirror = (((size - y) % size) * size + (size - x) % size) * 2;
            const output = index * 2;
            upload[output] = coefficients[index] * normalize;
            upload[output + 1] = coefficients[index + 1] * normalize;
            upload[output + 2] = coefficients[mirror] * normalize;
            upload[output + 3] = -coefficients[mirror + 1] * normalize;
          }
        }
        gl.bindTexture(gl.TEXTURE_2D, cascade.initial);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, size, size, gl.RGBA, gl.FLOAT, upload);
      };

      const drawTo = (texture) => {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      };

      // Call before the scene draw. After the first field update validates
      // mipmap support, animation has no synchronous state queries. This binds
      // its framebuffer, program, ARRAY_BUFFER,
      // attribute 0 and texture units 0-2, and disables blend/depth/scissor/cull.
      // The caller must bind its framebuffer, viewport, program and vertex data
      // after update(), then bind fields[].texture and foam.texture for its
      // own rendering pass. Call setView(scene, cameraX, cameraZ, tideLevel) beforehand.
      const setView = (value = 'ocean', x = 0, z = 0, level = 0) => {
        const nextScene = value === 'cove' ? 'cove' : 'ocean';
        tideLevel = nextScene === 'cove' && Number.isFinite(level) ? level : 0;
        const texel = foam.length / foamSize;
        const nextX = Math.floor((Number.isFinite(x) ? x : 0) / texel) * texel - foam.length * .5;
        const nextZ = Math.floor((Number.isFinite(z) ? z : 0) / texel) * texel - foam.length * .5;
        if (nextScene !== scene || nextX !== viewX || nextZ !== viewZ) viewVersion += 1;
        scene = nextScene;
        viewX = nextX;
        viewZ = nextZ;
      };
      const update = (timeSeconds, windMetresPerSecond, significantWaveHeightMetres, swell = 'balanced') => {
        if (disposed || gl.isContextLost()) return false;
        const time = Number.isFinite(timeSeconds) ? timeSeconds : 0;
        const wind = clamp(Number.isFinite(windMetresPerSecond) ? windMetresPerSecond : 2.4, 0, 25);
        const waveHeight = clamp(Number.isFinite(significantWaveHeightMetres) ? significantWaveHeightMetres : 0.65, 0, 8);
        const swellName = Object.prototype.hasOwnProperty.call(SWELL_PROFILES, swell) ? swell : 'balanced';
        const profile = SWELL_PROFILES[swellName];
        // Panning a paused cove or changing its tide adjusts the foam map.
        // Both wave fields are independent of the view, so reuse their FFTs.
        const sameWaves = time === previousTime && wind === previousWind
          && waveHeight === previousHeight && swellName === previousSwell;
        if (sameWaves && viewVersion === previousViewVersion && tideLevel === foam.tideLevel) return true;
        gl.disable(gl.BLEND);
        gl.disable(gl.DEPTH_TEST);
        gl.disable(gl.SCISSOR_TEST);
        gl.disable(gl.CULL_FACE);
        gl.colorMask(true, true, true, true);
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.viewport(0, 0, size, size);
        gl.bindBuffer(gl.ARRAY_BUFFER, triangle);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.activeTexture(gl.TEXTURE0);
        if (wind !== previousWind || swellName !== previousSwell) {
          for (const cascade of cascades) {
            if (swellName !== previousSwell) prepareProfile(cascade, profile);
            initialize(cascade, wind, profile);
          }
        }

        const rippleShare = clamp(clamp(0.12 + wind * 0.025, 0.12, 0.38) * profile.ripple, .07, .62);
        for (let index = 0; !sameWaves && index < cascades.length; index++) {
          const cascade = cascades[index];
          gl.useProgram(evolution.program);
          gl.uniform1i(evolution.uniforms.uSpectrum, 0);
          gl.uniform1f(evolution.uniforms.uSize, size);
          gl.uniform1f(evolution.uniforms.uLength, cascade.length);
          gl.uniform1f(evolution.uniforms.uTime, time);
          gl.bindTexture(gl.TEXTURE_2D, cascade.initial);
          drawTo(ping);
          let source = ping;
          let target = pong;
          gl.useProgram(fft.program);
          gl.uniform1i(fft.uniforms.uInput, 0);
          gl.uniform1f(fft.uniforms.uSize, size);
          gl.uniform1f(fft.uniforms.uPackScale, -1);
          for (let axis = 0; axis < 2; axis++) {
            gl.uniform2f(fft.uniforms.uAxis, axis === 0 ? 1 : 0, axis === 1 ? 1 : 0);
            for (let subSize = firstStage; subSize <= size; subSize *= 4) {
              gl.uniform1f(fft.uniforms.uSubSize, subSize);
              gl.bindTexture(gl.TEXTURE_2D, source);
              if (axis === 1 && subSize === size) {
                const share = cascade.swell ? Math.sqrt(1 - rippleShare * rippleShare) : rippleShare;
                gl.uniform1f(fft.uniforms.uPackScale, waveHeight * 0.25 * share);
                drawTo(cascade.texture);
                break;
              }
              drawTo(target);
              const next = source;
              source = target;
              target = next;
            }
          }
          if (mipmapped) {
            gl.bindTexture(gl.TEXTURE_2D, cascade.texture);
            gl.generateMipmap(gl.TEXTURE_2D);
            if (validateUpdatedMipmaps && gl.getError() !== gl.NO_ERROR) disableMipmaps();
          }
        }
        validateUpdatedMipmaps = false;
        // Preserve advection through gradual tides. An abrupt manual jump can
        // put the former breaker line metres inland or out at sea.
        const resetFoam = !Number.isFinite(previousTime) || time < previousTime || scene !== previousScene
          || Math.abs(tideLevel - foam.tideLevel) > .20;
        // Advection is a backtrace and decay is exponential, so a slower frame
        // can consume its full elapsed time without Euler-integration drift.
        const delta = resetFoam ? 1 / 30 : Math.max(0, time - previousTime);
        const uniforms = foamProgram.uniforms;
        gl.useProgram(foamProgram.program);
        gl.uniform1i(uniforms.uPrevious, 0);
        gl.uniform1i(uniforms.uSwell, 1);
        gl.uniform1i(uniforms.uRipple, 2);
        gl.uniform2f(uniforms.uLengths, fields[0].length, fields[1].length);
        gl.uniform2f(uniforms.uFieldSizes, fields[0].size, fields[1].size);
        gl.uniform1f(uniforms.uLinear, linear ? 1 : 0);
        gl.uniform2f(uniforms.uOrigin, viewX, viewZ);
        gl.uniform2f(uniforms.uPreviousOrigin, foam.originX, foam.originZ);
        gl.uniform1f(uniforms.uLength, foam.length);
        gl.uniform1f(uniforms.uSize, foamSize);
        gl.uniform1f(uniforms.uPreviousSize, inheritedFoam?.size || foamSize);
        gl.uniform1f(uniforms.uDelta, delta);
        gl.uniform1f(uniforms.uTime, time);
        gl.uniform1f(uniforms.uWind, wind);
        gl.uniform1f(uniforms.uHeight, waveHeight);
        gl.uniform1f(uniforms.uScene, scene === 'cove' ? 1 : 0);
        gl.uniform1f(uniforms.tideLevel, tideLevel);
        gl.uniform1f(uniforms.uReset, resetFoam ? 1 : 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, inheritedFoam?.texture || foamPrevious);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, fields[0].texture);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, fields[1].texture);
        gl.viewport(0, 0, foamSize, foamSize);
        drawTo(foamTarget);
        const completedFoam = foamTarget;
        foamTarget = foamPrevious;
        foamPrevious = completedFoam;
        foam.texture = completedFoam;
        foam.originX = viewX;
        foam.originZ = viewZ;
        foam.tideLevel = tideLevel;
        inheritedFoam = null;
        previousWind = wind;
        previousTime = time;
        previousHeight = waveHeight;
        previousSwell = swellName;
        previousViewVersion = viewVersion;
        previousScene = scene;
        return true;
      };

      return { fields, foam, linear, get mipmapped() { return mipmapped; }, inheritFoam, setView, update, dispose };
    } catch {
      dispose();
      return null;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, previous.framebuffer);
      gl.bindBuffer(gl.ARRAY_BUFFER, previous.arrayBuffer);
      gl.activeTexture(previous.activeTexture);
      gl.bindTexture(gl.TEXTURE_2D, previous.texture);
    }
  };

  const create = (gl, options = {}) => {
    if (!gl || gl.isContextLost()) return null;
    const maximum = Math.min(...[gl.MAX_TEXTURE_SIZE, gl.MAX_RENDERBUFFER_SIZE].map(name => {
      const value = Number(gl.getParameter(name));
      return Number.isFinite(value) && value > 0 ? value : 2048;
    }));
    const dimension = (value, fallback, maximumSize) => {
      const requested = Number.isFinite(Number(value)) && Number(value) > 0 ? Number(value) : fallback;
      return 2 ** Math.floor(Math.log2(Math.min(maximum, clamp(requested, 64, maximumSize))));
    };
    const resolve = (configuration) => ({
      size: dimension(configuration.size, 128, 512),
      foamSize: dimension(configuration.foamSize, configuration.size || 128, 1024),
    });
    const profile = (quality) => QUALITY_RESOLUTIONS[quality === 'auto' ? 'high' : quality];
    const initial = resolve(profile(options.quality) || options);
    const key = configuration => `${configuration.size}:${configuration.foamSize}`;
    const allocate = (configuration) => {
      let { size, foamSize } = configuration;
      for (;;) {
        const candidate = createFieldSet(gl, { size, foamSize });
        if (candidate) return candidate;
        if (size <= 64 && foamSize <= 128) return null;
        size = Math.max(64, size / 2);
        foamSize = Math.max(128, foamSize / 2);
      }
    };
    let current = allocate(initial);
    if (!current) return null;
    let requestedKey = key(initial);
    let disposed = false;
    let view = ['ocean', 0, 0];
    let lastUpdate = null;
    let renderedScene = 'ocean';
    // These descriptors stay stable across quality changes and foam swaps so
    // callers can retain them while all replaced GPU allocations are released.
    const fields = current.fields.map(field => ({ ...field }));
    const foam = { ...current.foam };
    const syncDescriptors = () => {
      current.fields.forEach((field, index) => Object.assign(fields[index], field));
      Object.assign(foam, current.foam);
    };
    const setView = (...values) => {
      if (disposed) return;
      view = values;
      current.setView(...values);
    };
    const update = (...values) => {
      if (disposed) return false;
      const updated = current.update(...values);
      if (updated) {
        lastUpdate = values;
        renderedScene = view[0] === 'cove' ? 'cove' : 'ocean';
        syncDescriptors();
      }
      return updated;
    };
    const setQuality = (quality) => {
      if (disposed || !profile(quality) || gl.isContextLost()) return false;
      const configuration = resolve(profile(quality));
      const nextKey = key(configuration);
      if (nextKey === requestedKey) return false;
      requestedKey = nextKey;
      if (configuration.size === fields[0].size && configuration.foamSize === foam.size) return false;
      const replacement = allocate(configuration);
      if (!replacement) return false;
      replacement.setView(...view);
      if (lastUpdate && renderedScene === (view[0] === 'cove' ? 'cove' : 'ocean')) {
        replacement.inheritFoam(current.foam, lastUpdate[0]);
      }
      if (lastUpdate && !replacement.update(...lastUpdate)) {
        replacement.dispose();
        return false;
      }
      const previous = current;
      current = replacement;
      syncDescriptors();
      previous.dispose();
      return true;
    };
    const dispose = () => {
      if (disposed) return;
      disposed = true;
      current.dispose();
    };
    return {
      fields, foam, get linear() { return current.linear; }, get mipmapped() { return current.mipmapped; },
      setQuality, setView, update, dispose,
    };
  };

  window.OceanWaveSpectrum = { create };
})();
