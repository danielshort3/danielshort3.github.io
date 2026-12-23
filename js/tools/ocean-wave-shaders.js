(() => {
  'use strict';

  // Shared by the surface and persistent-foam pass so breakers, wet sand and
  // foam occupy the same shoreline. Depth is signed: dry land is negative.
  const shoreSource = `
    uniform float tideLevel;

    vec2 shoreDistances(vec2 p) {
      float headland = exp(-pow((p.y - 245.0) / 138.0,2.0));
      float left = -25.0 - p.y * .18 + headland * 79.0
        + sin(p.y * .025) * 4.5 + sin(p.y * .083) * 1.25;
      float right = 215.0 + p.y * .17 + sin(p.y * .012 + 1.8) * 28.0;
      return vec2(left - p.x,p.x - right);
    }

    vec3 shoreGeometry(vec2 p) {
      vec2 coast = shoreDistances(p);
      float headland = exp(-pow((p.y - 245.0) / 138.0,2.0));
      float leftSlope = -.18 - headland * 158.0 * (p.y - 245.0) / 19044.0
        + cos(p.y * .025) * .1125 + cos(p.y * .083) * .10375;
      float rightSlope = .17 + cos(p.y * .012 + 1.8) * .336;
      // The vertical offset changes depth, but not the spatial derivatives.
      return coast.x > coast.y ? vec3(tideLevel - coast.x * .085,.085,-leftSlope * .085)
        : vec3(tideLevel - coast.y * .085,-.085,rightSlope * .085);
    }

    vec3 shoreWashGeometry(vec2 p, vec3 shore, float seconds, float height) {
      float depth = max(shore.x,-.35);
      // Integrating k proportional to 1/sqrt(depth) compresses incoming crests
      // toward the beach; phase moves landward, then the same front recedes.
      float root = sqrt(depth + .4);
      // An oblique swell refracts across the incoming one. Their crests
      // alternately reinforce and break up along the same stretch of sand.
      float crossing = (root - .8) * 4.19 + seconds * .817 - p.y * .112;
      float crossWave = sin(crossing), crossSlope = cos(crossing);
      float phase = (root - .8) * 5.8 + seconds * 1.13 + p.y * .067 + .47 * crossWave + 1.15;
      float s = sin(phase), c = cos(phase);
      // Pitch the crest forward and flatten the trailing backwash. Carry
      // both spatial derivatives into the surface normal and the foam pass.
      float profile = s + .33 * (s * s - .5) + .27 * s * c + .24 * crossWave;
      float profileSlope = c * (1.0 + .66 * s) + .27 * (c * c - s * s);
      float obliqueSlope = (.47 * profileSlope + .24) * crossSlope;
      float beach = smoothstep(-.35,-.08,shore.x);
      float beachT = clamp((shore.x + .35) / .27,0.0,1.0);
      float beachSlope = 6.0 * beachT * (1.0 - beachT) / .27;
      float decay = exp(-max(0.0,depth) * .56);
      float strength = (.016 + min(height,3.0) * .21) * smoothstep(0.0,.12,height);
      float amplitude = strength * decay * beach;
      float amplitudeSlope = strength * decay * (beachSlope - .56 * beach * step(0.0,depth));
      float slope = amplitudeSlope * profile + amplitude * (profileSlope * 2.9 + obliqueSlope * 2.095) / root;
      float alongBeach = amplitude * (profileSlope * .067 - obliqueSlope * .112);
      return vec3(amplitude * profile,shore.yz * slope + vec2(0.0,alongBeach));
    }

    vec3 shoreWash(vec2 p, float seconds, float height) {
      return shoreWashGeometry(p,shoreGeometry(p),seconds,height);
    }

    vec3 nearshoreSurfaceGeometry(vec2 p, vec3 shore, vec3 wave, float seconds, float height) {
      float depth = max(0.0,shore.x);
      float t = clamp(depth / 3.0,0.0,1.0);
      float shelter = mix(.10,.72,t * t * (3.0 - 2.0 * t));
      float shelterSlope = .62 * 6.0 * t * (1.0 - t) / 3.0;
      float shoal = exp(-pow((depth - 1.4) / .85,2.0));
      float scale = shelter * (1.0 + .18 * shoal);
      float scaleSlope = shelterSlope * (1.0 + .18 * shoal)
        - shelter * .36 * shoal * (depth - 1.4) / (.85 * .85);
      wave.yz = wave.yz * scale + shore.yz * wave.x * scaleSlope * step(0.0,shore.x);
      wave.x *= scale;
      return wave + shoreWashGeometry(p,shore,seconds,height);
    }

    vec3 nearshoreSurface(vec2 p, vec3 wave, float seconds, float height) {
      return nearshoreSurfaceGeometry(p,shoreGeometry(p),wave,seconds,height);
    }

    // Interfering refracted wave trains concentrate sunlight into small,
    // drifting folds. Keep the pattern fixed to the bottom as the view moves.
    float shoalCaustic(vec2 bed, float seconds) {
      vec2 warped = bed * 3.47 + sin(bed.yx * 2.67 + seconds * vec2(.71,-.94)) * .86;
      vec2 fold = sin(warped + seconds * vec2(-1.08,.67))
        + .67 * sin(warped.yx * 1.58 + seconds * vec2(.43,-.82));
      vec2 light = 1.0 - smoothstep(vec2(.0),vec2(.29),abs(fold));
      return .62 * max(light.x,light.y) + .38 * min(light.x,light.y);
    }
  `;

  // Linear radiance throughout; tone mapping happens once at the display edge.
  // Water IOR 1.333 gives F0 = ((1 - 1.333) / (1 + 1.333))^2 = 0.0204.
  const fragment = `
    precision highp float;
    uniform vec2 resolution;
    uniform float time;
    uniform float wind;
    uniform float waveHeight;
    uniform float swellStyle;
    uniform float elevation;
    uniform vec2 cameraAngle;
    uniform vec3 cameraPosition;
    uniform vec4 mood;
    uniform float brightness;
    uniform sampler2D swellField;
    uniform sampler2D rippleField;
    uniform float spectralReady;
    uniform float spectralMipmaps;
    uniform vec2 fieldLengths;
    uniform vec2 fieldSizes;
    uniform float spectralLinear;
    uniform sampler2D foamField;
    uniform float foamReady;
    uniform vec3 foamMapping;
    uniform float foamSize;
    uniform sampler2D environmentA;
    uniform sampler2D environmentB;
    uniform vec2 environmentScale;
    uniform vec2 environmentEncoding;
    uniform vec2 environmentRotation;
    uniform float environmentMix;
    uniform float environmentReady;
    uniform vec3 sunDirection;
    uniform float solarStrength;
    uniform vec3 solarRadiance;
    uniform vec3 horizonLight;
    uniform float sceneKind;
    uniform float renderQuality;
    uniform vec3 weather;
    uniform float night;
    uniform vec2 tideCycle;
    uniform sampler2D detailMap;
    uniform vec2 cloudDrift;
    #ifdef OCEAN_STANDARD
      #define OCEAN_ULTRA false
    #else
      #define OCEAN_ULTRA (renderQuality > 2.5)
    #endif
    const float PI = 3.14159265359;
    const float TAU = 6.28318530718;

    vec2 rotate(vec2 p, float angle) {
      float c = cos(angle), s = sin(angle);
      return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
    }

    vec3 fallbackWave(vec2 p, vec2 direction, float k, float amp, float phase) {
      if (spectralReady < .5) k *= swellStyle < .5 ? 1.0 : swellStyle < 1.5 ? .65 : 1.55;
      float angle = dot(p, direction) * k - time * sqrt(9.81 * k) * 0.6 + phase;
      return vec3(sin(angle), cos(angle) * direction * k) * amp;
    }

    vec3 sampleField(sampler2D field, vec2 uv, float level, float size) {
      #ifndef OCEAN_FLOAT_LINEAR
      if (spectralLinear < .5) {
        // Float-linear filtering is optional on WebGL 1, including tablets.
        // Reconstruct the field explicitly instead of displaying square cells.
        vec2 pixel = uv * size - .5;
        vec2 base = (floor(pixel) + .5) / size;
        vec2 f = fract(pixel);
        vec3 a = texture2D(field,base).rgb;
        vec3 b = texture2D(field,base + vec2(1.0 / size,0.0)).rgb;
        vec3 c = texture2D(field,base + vec2(0.0,1.0 / size)).rgb;
        vec3 d = texture2D(field,base + vec2(1.0 / size)).rgb;
        return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
      }
      #endif
      #ifdef OCEAN_EXPLICIT_LOD
        return texture2DLodEXT(field, uv, level).rgb;
      #else
        return texture2D(field, uv, level).rgb;
      #endif
    }

    float sampleFoam(vec2 uv) {
      #ifdef OCEAN_FLOAT_LINEAR
      return texture2D(foamField,uv).r;
      #else
      if (spectralLinear > .5) return texture2D(foamField,uv).r;
      vec2 pixel = uv * foamSize - .5;
      vec2 base = (floor(pixel) + .5) / foamSize;
      vec2 f = fract(pixel);
      return mix(mix(texture2D(foamField,base).r,texture2D(foamField,base + vec2(1.0 / foamSize,0.0)).r,f.x),
        mix(texture2D(foamField,base + vec2(0.0,1.0 / foamSize)).r,texture2D(foamField,base + vec2(1.0 / foamSize)).r,f.x),f.y);
      #endif
    }

    float noise(vec2 p) {
      vec2 cell = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      vec3 q = fract(vec3(cell.xyx) * .1031);
      q += dot(q, q.yzx + 33.33);
      float a = fract((q.x + q.y) * q.z);
      q = fract(vec3((cell + vec2(1.0,0.0)).xyx) * .1031);
      q += dot(q, q.yzx + 33.33);
      float b = fract((q.x + q.y) * q.z);
      q = fract(vec3((cell + vec2(0.0,1.0)).xyx) * .1031);
      q += dot(q, q.yzx + 33.33);
      float c = fract((q.x + q.y) * q.z);
      q = fract(vec3((cell + vec2(1.0)).xyx) * .1031);
      q += dot(q, q.yzx + 33.33);
      float d = fract((q.x + q.y) * q.z);
      return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
    }

    ${shoreSource}

    // The intertidal rocks belong to the fixed beach. The second component
    // describes their apron of darker, sheltered sand for contact shading.
    vec2 littoralRock(vec2 p, float d) {
      if (d <= -7.0 || d >= 11.0) return vec2(0.0);
      vec2 grid = rotate(p,.57) / 4.6;
      vec2 cell = floor(grid);
      vec3 seed = fract(cell.xyx * vec3(.1031,.11369,.13787));
      seed += dot(seed,seed.yzx + 19.19);
      seed = fract((seed.xxy + seed.yzz) * seed.zyx);
      if (seed.z < .48) return vec2(0.0);
      vec2 local = fract(grid) - .5 - (seed.xy - .5) * .28;
      vec2 q = rotate(local,seed.x * TAU) / vec2(.12 + seed.z * .18,.10 + seed.y * .15);
      // Asymmetric facets, a sloping top and one fractured edge.
      float edge = max(dot(q,q),max(abs(q.x + q.y * .48),abs(q.y - q.x * .64)) * (.84 + seed.y * .22));
      float shear = sin(q.x * 6.0 + seed.z * 20.0) * sin(q.y * 5.0 + seed.y * 14.0);
      float cap = min(1.0 - edge,.58 + .18 * q.x - .11 * q.y - .12 * abs(shear));
      float cluster = .64 + .36 * sin(cell.x * 1.3 + sin(cell.y * .86) * 2.0);
      float size = smoothstep(.54,.91,seed.z) * cluster
        * smoothstep(-7.0,-3.0,d) * (1.0 - smoothstep(8.0,11.0,d));
      return vec2(max(0.0,cap) * (1.2 + seed.y * .88),1.0 - smoothstep(.94,1.87,edge)) * size;
    }

    float terrain(vec2 p, vec2 coast) {
      float d = max(coast.x,coast.y);
      // The hill and cliff weights are zero across the sand. Avoid five
      // erosion-noise samples for each seabed and beach intersection probe.
      // Continue the same slope through the entire exposed low-tide beach.
      if (d <= -7.0) return max(-24.0,d * .085);
      float apron = littoralRock(p,d).x;
      if (d <= 0.0) return d * .085 + apron;
      float beach = OCEAN_ULTRA ? 1.6 * (1.0 - exp(-d * .055)) : 2.5 * (1.0 - exp(-d * .034));
      if (d <= 4.0) return beach + apron;
      float promontory = exp(-pow((p.y - 245.0) / 170.0,2.0));
      float headlandMass = promontory;
      promontory = mix(promontory,.65,step(coast.x,coast.y));
      if (OCEAN_ULTRA) {
        // Ultra resolves the cliff as geometry: broken faces, cut gullies
        // and separate talus rocks, rather than a smooth hill with noisy color.
        // The signed coast and intertidal slope remain shared with the water.
        vec2 erosionPoint = p + vec2(noise(p * .028),noise(p * .031 + vec2(17.0,9.0))) * 11.0;
        float broadRidge = 1.0 - abs(noise(erosionPoint * .034) * 2.0 - 1.0);
        float brokenRidge = 1.0 - abs(noise(rotate(erosionPoint,.49) * .092) * 2.0 - 1.0);
        float ridge = broadRidge * broadRidge * .69 + brokenRidge * brokenRidge * .31;
        float edgeWarp = noise(vec2(p.y * .057,p.x * .018)) * 4.0
          + noise(erosionPoint * .19) * 1.7;
        // The opposite shore begins as a lower bluff and develops its own
        // changing relief, instead of mirroring an equally high cliff wall.
        if (coast.y > coast.x) promontory = .16 + headlandMass * .47;
        float cliffStart = 6.0 + edgeWarp + (1.0 - promontory) * 4.0;
        float cliffDepth = d - cliffStart;
        float faceWidth = 4.8 + brokenRidge * 6.0;
        float face = smoothstep(.0,faceWidth,cliffDepth);
        // Occasional broken ledges fade into the main face. There are no
        // continuous, equally spaced terraces wrapping the entire headland.
        float ledge = smoothstep(.0,1.2 + brokenRidge,cliffDepth) * .24
          + smoothstep(2.5 + broadRidge * 2.0,faceWidth + 1.0,cliffDepth) * .76;
        float ledgePresence = smoothstep(.68,.91,broadRidge) * (1.0 - smoothstep(.55,.9,brokenRidge));
        face = mix(face,ledge,ledgePresence * .48);
        float endpoint = .48 + .52 * smoothstep(.05,.72,headlandMass);
        float cliffHeight = (9.0 + promontory * 25.0) * (.60 + ridge * .60) * endpoint;
        float gully = pow(1.0 - abs(noise(vec2(p.y * .11,p.x * .032)) * 2.0 - 1.0),6.0);
        float erodedFace = face * cliffHeight * (1.0 - gully * .25);
        float upperLand = (1.0 - exp(-max(0.0,cliffDepth - faceWidth * .8) * .024))
          * (7.0 + promontory * 15.0) * (.3 + ridge * .7);
        float blocks = (noise(erosionPoint * .46) - .5) * .85
          + (noise(rotate(erosionPoint,-.36) * 1.13) - .5) * .24;
        erodedFace += blocks * smoothstep(.0,5.0,cliffDepth);
        return beach + erodedFace + upperLand + apron;
      }
      // Use the same five terrain noise samples as the hill pass. Broad
      // erosion sets back the cliff edge, finer channels split the ridge.
      vec2 erosion = vec2(noise(p * .023),noise(rotate(p,.35) * .051 + vec2(13.0,7.0)));
      vec2 warped = p + erosion * 11.0;
      float fold = noise(rotate(warped,.67) * .078);
      // A rounded crest keeps the normal continuous along the fold.
      float relief = fold * 2.0 - 1.0;
      float ridge = 1.0 - sqrt(relief * relief + .024);
      float channel = noise(rotate(warped,-.49) * .19);
      float depth = d - (5.0 + erosion.x * 10.0 + erosion.y * 3.0);
      float face = smoothstep(.0,6.0 + fold * 4.0,depth);
      float bluff = (2.4 + 14.0 * promontory) * (.29 + .38 * ridge + .23 * channel + .48 * erosion.y);
      float rise = 1.0 - exp(-max(0.0,depth - 5.0) * .021);
      float hill = rise * (6.0 + 20.0 * promontory) * (.32 + noise(warped * .035) * .74 + ridge * .18);
      return beach + apron + hill + face * bluff + smoothstep(4.0,14.0,d) * (channel - .5) * .64;
    }

    float terrain(vec2 p) {
      return terrain(p,shoreDistances(p));
    }

    vec3 surface(vec2 p, float travel, float detail) {
      if (spectralReady > 0.5) {
        float footprint = max(0.01, travel * travel / max(0.5, cameraPosition.y) / resolution.y);
        bool finalSample = detail > 1.5;
        float shading = OCEAN_ULTRA && finalSample ? 1.0 : 0.0;
        detail = min(1.0,detail);
        // A grazing pixel is long along the viewing direction but narrow
        // across it. Ultra retains those cross-wave slopes with three taps.
        float filteredFootprint = mix(footprint,max(travel / resolution.y,footprint / 3.0),shading);
        float filter = detail * clamp(log2(max(1.0, filteredFootprint * fieldSizes.y / fieldLengths.y)) - 0.7, 0.0, 9.0);
        float largeFilter = detail * clamp(log2(max(1.0, footprint * fieldSizes.x / fieldLengths.x)) - 0.7, 0.0, 9.0);
        vec3 large = sampleField(swellField, p / fieldLengths.x, largeFilter * spectralMipmaps,fieldSizes.x);
        vec2 smallUv = rotate(p, 0.42) / fieldLengths.y + vec2(0.173, 0.387);
        vec3 small = sampleField(rippleField, smallUv, filter * spectralMipmaps,fieldSizes.y);
        if (OCEAN_ULTRA && shading > .5) {
          vec2 alongView = normalize(p - cameraPosition.xz + vec2(.0001));
          vec2 tap = rotate(alongView,.42) * footprint * .33 / fieldLengths.y;
          small = (small + sampleField(rippleField,smallUv + tap,filter * spectralMipmaps,fieldSizes.y)
            + sampleField(rippleField,smallUv - tap,filter * spectralMipmaps,fieldSizes.y)) / 3.0;
        }
        small.yz = rotate(small.yz, -0.42);
        // The unresolved slopes become roughness in the reflection model below.
        small.yz *= mix(1.0, exp(-footprint * 0.65), detail * (1.0 - spectralMipmaps));
        vec3 wave = large + small;
        // A second-order Stokes term narrows crests and opens the troughs.
        // Its derivative is applied to the normals as well as the geometry.
        float sigma = max(.08,waveHeight * .25);
        float shape = clamp(wave.x / sigma,-2.5,2.5);
        wave.x += sigma * .12 * (shape * shape - 1.0) * smoothstep(0.0,.15,waveHeight);
        wave.yz *= max(.4,1.0 + .24 * shape);
        // Sub-millimetre capillary waves change glints more than silhouette.
        // Evaluate their slope only at the final sample, after finding depth.
        if (finalSample && filteredFootprint < .55) {
          vec2 streak = p - vec2(.436,.9) * time * (.35 + wind * .43);
          float gust = noise(vec2(dot(streak,vec2(.123,-.06)),dot(streak,vec2(.026,.054))));
          float capillary = exp(-filteredFootprint * 22.0) * smoothstep(.2,2.5,wind)
            * (.38 + 1.48 * gust + weather.y);
          wave.yz += (fallbackWave(p,vec2(.83,.558),22.0,.0011,2.3)
            + fallbackWave(p,vec2(-.38,.925),31.0,.00065,.7)
            + fallbackWave(p,vec2(.15,.989),47.0,.00032,4.1)).yz * capillary;
        }
        if (sceneKind > .5) {
          wave = nearshoreSurface(p,wave,time,waveHeight);
        }
        return wave;
      }
      vec3 wave = fallbackWave(p, vec2(.24,.971), .3,.24,.4);
      wave += fallbackWave(p, vec2(-.32,.947), .53,.15,2.0);
      wave += fallbackWave(p, vec2(.77,.638), .90,.08,4.2);
      wave += fallbackWave(p, vec2(-.91,.415), 1.47,.047,1.2);
      wave += fallbackWave(p, vec2(.13,.991), 2.41,.027,3.6);
      wave += fallbackWave(p, vec2(.94,.341), 3.86,.018,5.2);
      wave += fallbackWave(p, vec2(-.48,.877), 5.96,.008,.8);
      wave *= waveHeight * mix(.7,1.2,wind / 20.0);
      return sceneKind > .5 ? nearshoreSurface(p,wave,time,waveHeight) : wave;
    }

    vec3 analyticSky(vec3 ray) {
      float altitude = clamp(ray.y,0.0,1.0);
      float sunward = pow(max(0.0,dot(normalize(vec3(ray.x,.04,ray.z)),normalize(vec3(sunDirection.x,.04,sunDirection.z)))),6.0);
      vec3 zenith = vec3(.16,.34,.64) * mood.x + vec3(.12,.34,.75) * mood.y
        + vec3(.15,.28,.49) * mood.z + vec3(.055,.085,.18) * mood.w;
      vec3 horizon = vec3(.58,.48,.44) * mood.x + vec3(.62,.77,.93) * mood.y
        + vec3(.61,.39,.26) * mood.z + vec3(.27,.21,.33) * mood.w;
      float haze = exp(-altitude * 5.5);
      vec3 color = mix(zenith,horizon,haze);
      vec3 warm = vec3(1.0,.48,.19) * (mood.x * .33 + mood.z * .43)
        + vec3(.5,.48,.4) * mood.y * .17;
      color += warm * sunward * exp(-altitude * 4.0);
      return color;
    }

    vec2 environmentUv(vec3 ray, float rotation) {
      ray.xz = rotate(ray.xz, rotation);
      // Avoid sampling the pole row beyond the panorama's vertical extent.
      return vec2(atan(ray.x,ray.z) / TAU + .5, clamp(acos(clamp(ray.y,-1.0,1.0)) / PI,.00025,.99975));
    }

    vec3 panorama(sampler2D image, vec3 ray, float rotation, float blur, float encoding, float scale) {
      vec3 sampleColor = texture2D(image, environmentUv(ray,rotation), blur).rgb;
      if (encoding > .5) sampleColor = pow(max(sampleColor,vec3(0.0)),vec3(2.2));
      return sampleColor * scale;
    }

    // Coordinates on a horizontal cloud deck, shared by direct sky, the
    // reflection lobe and the soft patches of shade travelling over land.
    float cloudCover(vec2 point) {
      vec2 uv = (point - cloudDrift) * .00085;
      float large = texture2D(detailMap,uv).r;
      float curls = texture2D(detailMap,rotate(uv,.63) * 2.72 + cloudDrift * .00016).r;
      return smoothstep(.61 - weather.x * .44,.88 - weather.x * .32,large * .78 + curls * .22);
    }

    vec3 sky(vec3 ray, float blur) {
      ray = normalize(ray);
      // These branches are uniform over the entire screen. Each water pixel
      // samples the sky several times, but only fades need both photographs.
      vec3 color;
      if (environmentReady > 0.0) {
        // Leave the horizon stationary as the high clouds drift overhead.
        vec3 drift = vec3(sin(cloudDrift.x * .003),0.0,sin(cloudDrift.y * .004)) * .14;
        vec3 overhead = normalize(ray - drift * ray.y);
        color = panorama(environmentB,overhead,environmentRotation.y,blur,environmentEncoding.y,environmentScale.y);
        if (environmentMix < 1.0) {
          vec3 from = panorama(environmentA,overhead,environmentRotation.x,blur,environmentEncoding.x,environmentScale.x);
          color = mix(from,color,environmentMix);
        }
        color *= mix(vec3(1.0),vec3(1.14,1.015,.84),mood.z);
        if (environmentReady < 1.0) color = mix(analyticSky(ray),color,environmentReady);
      } else {
        color = analyticSky(ray);
      }
      if (night > .0001) {
        float altitude = max(0.0,ray.y);
        vec3 lunar = mix(vec3(.012,.029,.082),vec3(.105,.172,.261),exp(-altitude * 5.0));
        lunar += min(color,vec3(.65)) * vec3(.04,.095,.20);
        float moonAngle = max(0.0,1.0 - dot(ray,sunDirection));
        lunar += vec3(.2,.3,.46) * (.30 * exp(-moonAngle * 40.0) + .8 * exp(-moonAngle * 1200.0));
        if (blur < .01 && altitude > .01) {
          vec2 cell = vec2(atan(ray.x,ray.z),asin(min(1.0,altitude))) * 70.0;
          vec3 star = texture2D(detailMap,(floor(cell) + .5) / 128.0).gba;
          vec2 offset = fract(cell) - (.22 + star.xy * .56);
          lunar += vec3(.62,.81,1.0) * smoothstep(.958,1.0,star.z) * exp(-dot(offset,offset) * 100.0)
            * smoothstep(.01,.21,altitude);
        }
        color = mix(color,lunar,night);
      }
      if (blur < .01) {
        // The photographic core was extracted into solarRadiance. Draw one
        // physical half-degree disk here; reflected light uses the water BRDF.
        float radius = mix(.00465,.0105,night);
        float angularPixel = 1.2 / max(1.0,resolution.y);
        float separation = 1.0 - clamp(dot(ray,sunDirection),-1.0,1.0);
        float edge = max(.000001,radius * angularPixel);
        float disk = 1.0 - smoothstep(radius * radius * .5 - edge,radius * radius * .5 + edge,separation);
        float horizon = smoothstep(-angularPixel,angularPixel,ray.y);
        color += min(solarRadiance,vec3(1200.0)) * disk * horizon;
      }
      if (weather.x > .125) {
        vec2 overhead = cameraPosition.xz + ray.xz * (215.0 / max(.045,ray.y));
        float cover = cloudCover(overhead);
        float daylight = mix(1.0,.18,night);
        vec3 cloud = mix(vec3(.79,.84,.89),vec3(.145,.19,.235),weather.y) * daylight;
        cloud *= (1.14 - .69 * cover) * (.76 + .24 * smoothstep(.05,.65,ray.y));
        float mask = clamp((weather.x - .125) * (.62 + cover * 1.13),0.0,1.0);
        color = mix(color,cloud,mask);
      }
      return color;
    }

    vec3 reflectedSky(vec3 direction, float roughness) {
      // Sample filtered photographic radiance; the solar core is accounted
      // for once by direct GGX lighting, rather than four shifted sun disks.
      vec3 axis = abs(direction.y) < .98 ? vec3(0.0,1.0,0.0) : vec3(1.0,0.0,0.0);
      vec3 tangent = normalize(cross(direction,axis));
      vec3 bitangent = cross(direction,tangent);
      float spread = roughness * roughness * .9;
      float blur = max(.25,log2(max(1.0,spread * 320.0)));
      return (sky(direction + tangent * spread, blur) + sky(direction - tangent * spread, blur)
        + sky(direction + bitangent * spread, blur) + sky(direction - bitangent * spread, blur)) * .25;
    }

    float traceTerrain(vec3 origin, vec3 direction, float limit) {
      // The camera and waves ride the water. Trace both the direct view and
      // its reflection in fixed terrain coordinates, relative to mean sea level.
      origin.y += tideLevel;
      float lowWater = min(tideLevel,0.0);
      float clearWater = min(lowWater / .085,-7.0);
      float travel = .3;
      float previous = 0.0;
      bool ultraCoast = OCEAN_ULTRA;
      // Only rays climbing toward the skyline need the longer search. A
      // prematurely exhausted grazing ray would leave gaps under the ridge.
      float budget = 80.0 + renderQuality * 36.0;
      float probes = ultraCoast ? 384.0 : (direction.y > .01 && origin.y > 1.0 ? max(144.0,budget) : budget);
      for (int i=0; i<384; i++) {
        if (float(i) >= probes) break;
        vec3 p = origin + direction * travel;
        if (travel >= limit || (p.y > (ultraCoast ? 96.0 : 58.0) && direction.y > 0.0)) break;
        vec2 coasts = shoreDistances(p.xz);
        float waterClearance = clearWater - max(coasts.x,coasts.y);
        if (p.y > lowWater && waterClearance > 1.0) {
          // Bound the skip by the exposed beach at low tide, and never
          // skip rocks on the original shoreline when the tide is high.
          previous = travel;
          travel += max(.35,waterClearance / (abs(direction.x) + 1.1 * abs(direction.z) + .001));
          continue;
        }
        float clearance = p.y - terrain(p.xz,coasts);
        if (clearance < 0.0) {
          float lo = previous, hi = travel;
          for (int j=0; j<16; j++) {
            if (float(j) >= (ultraCoast ? 16.0 : min(12.0,7.0 + renderQuality * 2.0))) break;
            float mid = (lo + hi) * .5;
            vec3 q = origin + direction * mid;
            if (q.y > terrain(q.xz)) lo = mid; else hi = mid;
          }
          return (lo + hi) * .5;
        }
        previous = travel;
        float minimumStep = ultraCoast ? .035 : mix(.48,.10,clamp(renderQuality / 3.0,0.0,1.0));
        float angularStep = ultraCoast ? .00012 : mix(.004,.0008,clamp(renderQuality / 3.0,0.0,1.0));
        if (abs(max(coasts.x,coasts.y)) < 11.0 && p.y < 2.0 && travel < 65.0) {
          minimumStep = min(minimumStep,.088);
          angularStep = min(angularStep,.0006);
        }
        if (!ultraCoast) minimumStep += smoothstep(80.0,220.0,travel) * .60
          + travel * .035 * smoothstep(.50,.92,float(i) / budget);
        // A steep shelf cannot use the gentle-hill clearance bound: shorter
        // advances prevent rays stepping over narrow rocks and cliff faces.
        float clearanceScale = ultraCoast ? max(1.5,4.0 - direction.y) : max(.6,1.52 - direction.y);
        travel += clamp(max(clearance / clearanceScale,minimumStep + travel * angularStep),minimumStep,50.0);
      }
      return limit;
    }

    float stoneTexture(vec3 p, vec3 weights) {
      // Stagger the projections so there is no common lattice across seams.
      float base = noise(rotate(p.yz,.39) * vec2(1.38,.9)) * weights.x
        + noise(rotate(p.zx,-.61)) * weights.y + noise(rotate(p.xy,.84)) * weights.z;
      if (OCEAN_ULTRA) {
        vec3 q = p * vec3(1.73,.83,1.31) + vec3(7.3,13.1,3.8);
        float fracture = noise(q.yz) * weights.x + noise(q.zx) * weights.y + noise(q.xy) * weights.z;
        float ridge = 1.0 - abs(fracture * 2.0 - 1.0);
        return clamp(base * .7 + ridge * ridge * .3,0.0,1.0);
      }
      return base;
    }

    // Randomly stranded branches and pebbles at two scales. Distance to
    // their outlines gives antialiased edges and a soft contact shadow.
    vec3 wrackLine(vec3 sand, vec2 p, float h, float footprint, float patch) {
      vec2 grid = rotate(p,.23) * vec2(.22,.18);
      vec2 cell = floor(grid);
      float seed = fract(sin(dot(cell,vec2(47.27,63.2))) * 1987.0);
      vec2 local = fract(grid) - .5 - (fract(seed * vec2(34.0,57.0)) - .5) * .25;
      vec2 wood = rotate(local,(seed - .5) * 1.2) * vec2(4.5,5.5);
      float bend = .047 * sin(wood.y * 3.0 + seed * 23.0);
      wood.x += bend;
      float radius = .105 - wood.y * .033;
      float stem = max(abs(wood.x) - radius,abs(wood.y) - (.85 + seed * .64));
      float twig = max(abs(wood.x - (wood.y + .13) * .38) - .036,abs(wood.y - .18) - .33);
      float edge = min(stem,twig);
      float aa = max(.012,footprint * .26);
      float woodAmount = smoothstep(.65,.71,seed) * smoothstep(.15,.45,h) * (1.0 - smoothstep(.18,.56,footprint));
      sand *= 1.0 - woodAmount * (1.0 - smoothstep(-aa,.13 + aa,edge)) * .38;
      vec3 branch = mix(vec3(.065,.037,.017),vec3(.34,.233,.138),
        clamp(.48 + wood.x * 3.8 + .12 * sin(wood.x * 78.0 + bend * 26.0),.0,1.0));
      sand = mix(sand,branch,woodAmount * (1.0 - smoothstep(-aa,aa,edge)));
      vec2 bed = rotate(p,-.69) * 2.7;
      vec2 id = floor(bed);
      vec3 hash = fract(id.xyx * vec3(.0247,.1963,.0857));
      hash += dot(hash,hash.zyx + 17.31);
      hash = fract((hash.xxy + hash.yzz) * hash.zyx);
      vec2 q = fract(bed) - .5 - (hash.xy - .5) * .57;
      vec2 stonePoint = rotate(q,hash.x * 5.0);
      float rim = max(length(stonePoint * vec2(1.7,1.0)),abs(stonePoint.x + stonePoint.y) * 1.18);
      float size = .038 + .17 * hash.y * hash.y;
      float density = smoothstep(.65,.79,hash.z * .64 + patch * .36) * (1.0 - smoothstep(.02,.23,footprint));
      float rock = 1.0 - smoothstep(size - aa * 2.0,size + aa * 2.0,rim);
      sand *= 1.0 - .47 * density * (1.0 - smoothstep(size * .64,size * 1.64 + aa,rim));
      return mix(sand,vec3(.27,.218,.164) * (.82 + .28 * sin(hash.x * 97.0) + q.y * 2.6),density * rock);
    }

    vec3 landRadiance(vec3 p, vec3 direction, float travel, float reflectionBlur) {
      p.y += tideLevel;
      bool ultraCoast = OCEAN_ULTRA;
      float epsilon = max(max(ultraCoast ? .012 : mix(.12,.025,clamp(renderQuality / 3.0,0.0,1.0)),
        travel / resolution.y * (ultraCoast ? .16 : .3)),reflectionBlur * .18);
      vec2 banks = shoreDistances(p.xz);
      float d = max(banks.x,banks.y);
      float h = terrain(p.xz,banks);
      vec2 outcrop = littoralRock(p.xz,d);
      float basalt = max(smoothstep(.003,.021,outcrop.x),smoothstep(.05,.67,outcrop.y));
      vec2 slopesX = vec2(terrain(p.xz - vec2(epsilon,0.0)),terrain(p.xz + vec2(epsilon,0.0)));
      vec2 slopesZ = vec2(terrain(p.xz - vec2(0.0,epsilon)),terrain(p.xz + vec2(0.0,epsilon)));
      vec3 n = normalize(vec3(slopesX.x - slopesX.y,2.0 * epsilon,slopesZ.x - slopesZ.y));
      float concavity = max(0.0,dot(slopesX + slopesZ,vec2(.25)) - h) / epsilon;
      vec3 geometricNormal = n;
      vec3 weights = pow(abs(n),vec3(4.0));
      weights /= max(.001,weights.x + weights.y + weights.z);
      // A beach seen at a grazing angle covers far more world-space ground
      // per pixel than distance alone suggests. Filter that actual footprint.
      float geometricFootprint = max(.008,travel / resolution.y / max(.08,abs(dot(n,-direction))));
      float footprint = geometricFootprint;
      // Neighbouring pixels can alternate between reflection and direct
      // terrain hits. Screen derivatives there introduce blocky 2x2 seams.
      // Reflected terrain covers the water's roughness lobe, not a pin-sharp
      // mirror texel. Filter soil and bump detail over that wider footprint.
      footprint = max(footprint,reflectionBlur);
      float patch = noise(rotate(p.xz,.67) * .058 + vec2(7.1,3.4)) * .63 + noise(p.xz * .17) * .37;
      float stone = stoneTexture(p * .72,weights);
      float baseStone = stone;
      float filteredFine = .5;
      if (footprint * 3.1 < 1.0) {
        filteredFine = mix(.5,stoneTexture(p * 3.1,weights),1.0 - smoothstep(.25,1.0,footprint * 3.1));
      }
      stone = mix(.5,stone,1.0 - smoothstep(.35,1.3,footprint * .72));
      float grain = stone * .56 + filteredFine * .44;
      if (renderQuality > 1.5) {
        float mineral = .5;
        if (footprint * 11.3 < .9) {
          mineral = mix(.5,stoneTexture(p * 11.3,weights),1.0 - smoothstep(.2,.9,footprint * 11.3));
        }
        grain = grain * .88 + mineral * .12;
      }
      // Independent grain channels in the mipmapped detail tile give
      // sand and rock texture without driving additional geometry probes.
      vec4 fleck = texture2D(detailMap,rotate(p.yz,.33) * .073) * weights.x
        + texture2D(detailMap,rotate(p.zx,.73) * .091) * weights.y
        + texture2D(detailMap,rotate(p.xy,-.46) * .086) * weights.z;
      vec4 grit = texture2D(detailMap,rotate(p.xz,.67) * .236);
      float sandGrain = mix(.5,noise(rotate(p.xz,.57) * 8.0),exp(-footprint * 4.0));
      vec3 sand = mix(vec3(.32,.224,.133),vec3(.6,.483,.335),patch * .59 + sandGrain * .41);
      sand *= 1.0 + .19 * (grit.y - .5) + .15 * (fleck.w - .5);
      float wash = h < 2.1 ? shoreWash(p.xz,time,waveHeight).x : 0.0;
      float dryHeight = h - tideLevel;
      // Recover when this elevation last emerged from a falling cosine tide.
      // Manual holds are independent of the previously visited tide level.
      float drying = 0.0;
      if (tideCycle.y > 0.0 && h < .9 && dryHeight > 0.0) {
        float emerged = 1.0 - acos(clamp(-h / .9,-1.0,1.0)) / TAU;
        float age = fract(tideCycle.x - emerged) * tideCycle.y;
        drying = exp(-age / 32.0) * (1.0 - smoothstep(.74,.9,h));
      }
      float wet = 1.0 - smoothstep(.03 + wash,.49 + min(waveHeight,3.0) * .11,dryHeight + (stone - .5) * .075);
      wet = max(wet,max(.81 * drying,.57 * weather.y));
      // Fine, wind-shaped ripples soften into the wet sand. Keep the stronger
      // stone relief above the tideline so a falling tide reveals a smooth beach.
      float beach = (1.0 - smoothstep(.58,1.43,h)) * (1.0 - basalt);
      float ripples = sin(dot(p.xz,vec2(19.5,3.2)) + 6.0 * filteredFine);
      sand *= 1.0 + .081 * beach * ripples * (1.0 - wet) * exp(-footprint * 4.0);
      if (beach > .0 && footprint < .56) sand = wrackLine(sand,p.xz,h,footprint,patch);
      sand *= mix(1.0,.42,wet);
      vec3 rock = mix(vec3(.103,.097,.081),vec3(.309,.269,.202),smoothstep(.08,.89,grain));
      rock = mix(rock,vec3(.39,.371,.309),smoothstep(.57,.79,stone) * (.18 + patch * .21));
      float steep = 1.0 - smoothstep(.55,.95,n.y);
      float rocky = smoothstep(.64,1.8,h + (patch - .5) * .63) * (.55 + steep * .45);
      vec3 vegetation = mix(vec3(.026,.059,.019),vec3(.146,.184,.063),smoothstep(.14,.85,patch * .6 + grain * .4));
      vegetation = mix(vegetation,vec3(.16,.132,.066),smoothstep(.63,.85,patch) * .6);
      float grass = smoothstep(1.1,3.3,h + (patch - .5) * 2.5) * smoothstep(.59,.94,n.y);
      grass *= smoothstep(.15,.49,patch + grain * .24);
      float joint = 0.0;
      float mineralSeam = 0.0;
      if (ultraCoast) {
        // Geological bedding lives in world space, crossing differently
        // oriented cliff faces consistently instead of repeating a flat decal.
        float tiltedHeight = p.y + p.x * .09 + sin(p.z * .047) * .72;
        float bedding = sin(tiltedHeight * 3.7 + stoneTexture(p * .11,weights) * 2.4);
        float beddingDetail = exp(-footprint * 3.0);
        mineralSeam = (1.0 - smoothstep(.035,.15,abs(bedding))) * beddingDetail;
        float layer = (.5 + .5 * bedding) * beddingDetail;
        float fractureField = stoneTexture(p * .43 + vec3(11.2,0.0,7.4),weights);
        joint = (1.0 - smoothstep(.018,.065,abs(fractureField - .51))) * exp(-footprint * 1.8);
        vec3 sandstone = mix(vec3(.145,.133,.108),vec3(.42,.377,.298),grain * .68 + layer * .32);
        vec3 slate = mix(vec3(.067,.077,.075),vec3(.245,.252,.224),grain);
        rock = mix(sandstone,slate,smoothstep(.42,.72,patch) * .66);
        rock = mix(rock,vec3(.47,.444,.355),mineralSeam * .38);
        rock *= 1.0 - joint * .38;
        float lichen = smoothstep(.55,.72,stoneTexture(p * .16,weights))
          * smoothstep(.22,.84,geometricNormal.y) * (1.0 - wet) * .36;
        rock = mix(rock,vec3(.207,.231,.133),lichen);
        // Steep talus and ledges remain rock; vegetation occupies flatter,
        // sheltered patches and retains exposed stony gaps between clumps.
        rocky = max(rocky,smoothstep(.12,.62,steep) * smoothstep(.3,1.15,h));
        grass *= .82 + .18 * smoothstep(.35,.68,stoneTexture(p * .52,weights));
        grass *= 1.0 - joint * .35;
        vegetation = mix(vec3(.035,.064,.024),vec3(.139,.172,.062),patch * .55 + grain * .45);
        float ripple = sin(dot(p.xz,vec2(2.8,.72)) + noise(p.xz * .65) * 1.8);
        sand *= 1.0 + ripple * .055 * exp(-footprint * 3.0) * (1.0 - wet);
      } else {
        // Tilted bedding breaks up broad slopes, disappearing at distance.
        float bands = sin(h * 5.4 + p.z * .62 + 7.0 * patch + filteredFine * 1.27);
        float crack = 1.0 - smoothstep(.025,.105,abs(stone - .54 + (filteredFine - .5) * .21));
        rock *= 1.0 + (.14 * bands - .36 * smoothstep(.82,1.0,bands) - crack * .29) * exp(-footprint * 2.8);
      }
      // Wind combs the dune grass. Displace only its fine grain, keeping
      // roots, cliff edges and the rock shadow fixed in world space.
      if (grass > .0 && footprint < .66) {
        float gust = sin(time * 1.94 - dot(p.xz,vec2(.77,.41)) + patch * 4.0);
        vec2 blade = p.xz + vec2(.021,.013) * gust * min(7.0,wind);
        float tuft = noise(rotate(blade,.31) * vec2(6.4,2.2));
        float detail = (1.0 - smoothstep(.08,.66,footprint));
        vegetation *= 1.0 + ((tuft - .5) * .48 + fleck.x - .5) * detail;
        vegetation += vec3(.049,.046,.019) * smoothstep(.61,.94,tuft) * detail;
      }
      rocky = max(rocky,basalt);
      grass *= 1.0 - basalt;
      rock = mix(rock,vec3(.052,.047,.038) + vec3(.19,.16,.119) * grain,basalt);
      rock *= 1.0 + .67 * (fleck.y - .5) + .42 * (grit.z - .5);
      rock *= mix(1.0,.57,wet);
      vec3 albedo = mix(mix(sand,rock,rocky),vegetation,grass * .96);
      // The geometry supplies the silhouette; centimetre-scale stone and soil
      // detail affects only the normal and fades before becoming subpixel.
      float bumpEpsilon = max(mix(.12,.035,clamp(renderQuality / 3.0,0.0,1.0)),footprint * .6);
      vec3 tangent = normalize(cross(n,vec3(.001,1.0,0.0)));
      vec3 bitangent = cross(n,tangent);
      vec3 materialPoint = p * .72;
      float bumpT = stoneTexture(materialPoint + tangent * bumpEpsilon,weights) - baseStone;
      float bumpB = stoneTexture(materialPoint + bitangent * bumpEpsilon,weights) - baseStone;
      float bump = mix(.14,.35,rocky) * mix(1.0,.58,grass) * exp(-footprint * .85);
      bump *= 1.0 - .9 * beach;
      n = normalize(n - (tangent * bumpT + bitangent * bumpB) * bump / bumpEpsilon);
      n = normalize(n + (tangent * (fleck.z - .5) + bitangent * (fleck.w - .5)) * (.49 * rocky + .23 * grass));
      vec3 ambient = clamp(sky(vec3(n.x * .45,.55 + n.y * .45,n.z * .45),3.0),vec3(.12),vec3(1.3));
      vec3 sunColor = mix(vec3(1.0,.73,.49),vec3(1.0,.97,.9),mood.y);
      float diffuse = max(0.0,dot(n,sunDirection));
      float terrainLight = 1.0;
      if (ultraCoast && diffuse > .0) {
        // Trace terrain toward the sun at growing distances. This gives
        // shelves and boulders real cast shadows, including low sunset light.
        float shadowDistance = .45;
        for (int i=0; i<9; i++) {
          if (float(i) >= renderQuality * 3.0) break;
          float blocker = terrain(p.xz + sunDirection.xz * shadowDistance) - h
            - sunDirection.y * shadowDistance;
          float penumbra = .06 + shadowDistance * .035;
          terrainLight = min(terrainLight,1.0 - smoothstep(.025,penumbra,blocker) * .9);
          shadowDistance = shadowDistance * 1.68 + .23;
          if (terrainLight < .12) break;
        }
      } else if (renderQuality > .5 && diffuse > .0) {
        float obstruction = terrain(p.xz + sunDirection.xz * 6.0) - h - sunDirection.y * 6.0;
        if (renderQuality > 1.5) obstruction = max(obstruction,
          (terrain(p.xz + sunDirection.xz * 18.0) - h - sunDirection.y * 18.0) * .5);
        terrainLight = 1.0 - smoothstep(.1,2.4,obstruction) * .7;
      }
      float occlusion = mix(.78,1.0,smoothstep(.15,.67,grain));
      occlusion = mix(occlusion,.95,beach);
      float shelter = max(outcrop.y * (1.0 - smoothstep(.0,.14,outcrop.x)),smoothstep(.02,.38,concavity));
      occlusion *= 1.0 - .64 * shelter;
      terrainLight *= 1.0 - .54 * shelter;
      if (h < 1.1 && renderQuality > .5 && !ultraCoast) {
        vec2 ahead = p.xz + sunDirection.xz * .53;
        vec2 coast = shoreDistances(ahead);
        float shadow = littoralRock(ahead,max(coast.x,coast.y)).x - outcrop.x - sunDirection.y * .53;
        terrainLight *= 1.0 - .8 * smoothstep(.0,.23,shadow);
      }
      if (ultraCoast) {
        float relief = 0.0;
        for (int i=0; i<4; i++) {
          if (float(i) >= renderQuality + 1.0) break;
          float angle = float(i) * 1.57079632679 + .39;
          vec2 offset = vec2(cos(angle),sin(angle)) * 2.3;
          float plane = -dot(geometricNormal.xz,offset) / max(.18,geometricNormal.y);
          relief += max(0.0,terrain(p.xz + offset) - h - plane - .12);
        }
        occlusion *= max(.4,exp(-relief * .17)) * (1.0 - joint * rocky * .2);
      }
      vec3 color = albedo * (ambient * .68 * occlusion + sunColor * diffuse * terrainLight * (.32 + solarStrength * .18));
      // Reflect the sky over the thin wash and isolated pools left behind
      // in shallow depressions. A pool is flatter than the sloping beach.
      if (beach > .0 && h < 1.0 && reflectionBlur <= 0.0) {
        vec2 basin = vec2(d * .56,p.z * .24);
        float hollow = noise(basin + (patch - .5) * 1.7) * .74 + stone * .22 + filteredFine * .04;
        float pool = smoothstep(.71,.79,hollow) * (1.0 - smoothstep(.28,.82,h)) * beach;
        float film = (1.0 - smoothstep(.02,.19,dryHeight - wash + (grain - .5) * .05)) * beach;
        float gloss = max(pool,max(film,wet * wet * .31 * beach));
        vec3 filmNormal = normalize(mix(n,vec3(.01 * sin(time + p.z * 8.0),1.0,.015 * (filteredFine - .5)),pool));
        vec3 mirror = reflect(direction,filmNormal);
        mirror.y = max(.015,mirror.y);
        float grazing = clamp(1.0 - dot(filmNormal,-direction),0.0,1.0);
        float sheen = .024 + .97 * pow(grazing,5.0);
        vec3 reflection = min(vec3(2.0),sky(mirror,2.7));
        color = mix(color,reflection,sheen * gloss * occlusion * .81);
      }
      if (ultraCoast) {
        vec3 halfVector = normalize(sunDirection - direction);
        float wetGlint = pow(max(0.0,dot(n,halfVector)),72.0) * wet * (1.0 - grass);
        color += sunColor * wetGlint * solarStrength * terrainLight * .055;
      }
      float foamEdge = (1.0 - smoothstep(.015,.095,abs(dryHeight - wash)))
        * smoothstep(.28,.68,noise(p.xz * 2.8 + vec2(time * .027,0.0))) * .5;
      color = mix(color,ambient * .66,foamEdge);
      vec3 haze = mix(horizonLight,vec3(.08,.14,.25),night) * (1.0 - .68 * weather.y);
      float sunward = pow(max(0.0,dot(normalize(direction.xz),normalize(sunDirection.xz))),8.0);
      haze = mix(haze,sunColor * .95,sunward * .12 * (1.0 - mood.w));
      color = mix(color,haze,1.0-exp(-travel * .0007));
      if (travel > 850.0) color = mix(color,sky(direction,0.0),smoothstep(850.0,1500.0,travel));
      return color;
    }

    vec3 filmic(vec3 x) {
      return clamp((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0.0, 1.0);
    }

    vec3 cameraRay(vec2 pixel) {
      vec2 uv = pixel / resolution;
      vec2 point = (uv * 2.0 - 1.0) * vec2(resolution.x / resolution.y, 1.0);
      vec3 ray = normalize(vec3(point * .531709, 1.0));
      ray.yz = mat2(cos(cameraAngle.y),-sin(cameraAngle.y),sin(cameraAngle.y),cos(cameraAngle.y)) * ray.yz;
      ray.xz = mat2(cos(cameraAngle.x),-sin(cameraAngle.x),sin(cameraAngle.x),cos(cameraAngle.x)) * ray.xz;
      return ray;
    }

    float streaks(vec2 pixel, float speed, vec2 density) {
      vec2 uv = pixel / resolution.y;
      uv.x -= uv.y * (.09 + wind * .013);
      uv *= density;
      uv.y += time * speed;
      vec2 id = floor(uv);
      vec3 seed = texture2D(detailMap,(id + .5) / 128.0).gba;
      vec2 local = fract(uv) - (.19 + seed.xy * .62);
      float width = clamp(density.x / resolution.y,.022,.15);
      return (1.0 - smoothstep(0.0,width,abs(local.x))) * (1.0 - smoothstep(.02,.23,abs(local.y)))
        * smoothstep(.46,.99,seed.z);
    }

    vec3 atmosphere(vec3 ray, vec3 color, float travel) {
      if (travel < 1600.0 && weather.x > .125) {
        vec3 p = cameraPosition + ray * travel;
        vec2 projected = p.xz + sunDirection.xz * ((215.0 - p.y) / max(.2,sunDirection.y));
        float shadow = cloudCover(projected);
        color *= 1.0 - (weather.x - .125) * (.14 + shadow * .55);
      }
      if (weather.z > .0001) {
        // A shallow layer of mist gathers at the waterline. Rays looking
        // upward leave the layer and retain the contrast of the high sky.
        float path = min(travel,14.0 / max(.008,ray.y));
        float fog = 1.0 - exp(-path * weather.z * weather.z * .014);
        vec3 mist = mix(vec3(.40,.51,.55),vec3(.104,.159,.21),night);
        mist *= (1.0 - weather.y * .64) * (1.0 + .18 * max(0.0,dot(ray,sunDirection)));
        color = mix(color,mist,fog);
      }
      if (weather.y > .001) {
        float rain = streaks(gl_FragCoord.xy,27.0,vec2(56.0,16.0))
          + streaks(gl_FragCoord.xy + 67.0,30.5,vec2(110.0,28.0)) * .69;
        color += vec3(.39,.52,.57) * rain * weather.y * (.16 - night * .08);
      }
      return color;
    }

    // The dive uses the same spectral textures, clock, sun and sloping seabed
    // as the surface view. Water absorbs reds before greens and blues.
    float bottomDepth(vec2 p) {
      if (sceneKind < .5) return 18.0;
      vec2 coast = shoreDistances(p);
      return min(24.0,tideLevel - .085 * max(coast.x,coast.y));
    }

    vec3 diveView(vec3 ray) {
      float depth = -cameraPosition.y;
      float up = max(.0,ray.y);
      float travel = min(70.0,depth / max(.001,ray.y));
      float floorDepth = bottomDepth(cameraPosition.xz);
      // Intersect a locally sloped beach, then refine it with the actual
      // curved shoreline. The open ocean has a flat, deeper floor.
      vec3 slope = shoreGeometry(cameraPosition.xz);
      float descent = -ray.y - (sceneKind > .5 ? dot(slope.yz,ray.xz) : 0.0);
      float bottom = min(70.0,(floorDepth - depth) / max(.001,descent));
      if (sceneKind > .5 && bottom < travel) {
        vec2 guess = cameraPosition.xz + ray.xz * bottom;
        float distanceToBed = bottomDepth(guess) + cameraPosition.y + ray.y * bottom;
        bottom = clamp(bottom + distanceToBed / max(.03,descent),0.0,70.0);
      }
      bool sand = bottom < travel;
      travel = min(bottom,travel);
      vec3 p = cameraPosition + ray * travel;
      vec3 sun = normalize(vec3(sunDirection.x,.84 + sunDirection.y,sunDirection.z));
      float light = (1.0 - weather.y * .74) * (1.0 - night * .8);
      float towardSun = pow(max(.0,dot(sun,ray)),6.0);
      vec3 deep = mix(vec3(.001,.016,.054),vec3(.003,.047,.060),sceneKind);
      vec3 water = mix(deep,vec3(.045,.32,.39),smoothstep(-.42,.75,ray.y));
      water *= (.32 + light * .75) * exp(-depth * .11);
      vec3 color = water;
      if (sand) {
        vec2 bed = p.xz;
        float ripple = dot(bed,vec2(22.3,5.2)) + 5.0 * noise(bed * .94);
        float fleck = texture2D(detailMap,bed * 1.4).g;
        float grain = noise(bed * 14.0) * .23 + noise(bed * .45) * .28 + fleck * .24;
        float ridges = (sin(ripple) * .135 + sin(ripple * 2.0 + .6) * .054) * exp(-.18 * travel);
        vec3 albedo = vec3(.54,.49,.34) * (.38 + grain + ridges);
        // Irregular drifts of shell gravel, with a lit edge and a shadow
        // on opposite sides of each pebble, anchored to the seabed.
        vec2 cells = rotate(bed,.27) * 11.0;
        vec3 seed = texture2D(detailMap,(floor(cells) + .5) / 128.0).gba;
        vec2 local = (fract(cells) - .5) - (seed.xy - .5) * .46;
        float span = .047 + .18 * seed.z;
        float spread = length(local * vec2(1.0,1.56));
        float rock = smoothstep(.49,.72,noise(bed * 1.36)) * (1.0 - smoothstep(span * .68,span,spread));
        rock *= 1.0 - smoothstep(1.3,4.0,travel);
        albedo = mix(albedo,vec3(.17,.19,.14) * (.36 + seed.x + local.x / span),rock);
        vec2 warp = texture2D(detailMap,bed * .078 + time * .002).rg - .5;
        float caustics = shoalCaustic(bed * 1.8 + warp * .18,time)
          * (.26 + .9 * shoalCaustic(bed * 1.17 - warp * .10,time + 9.2));
        float sunlight = .62 + (1.15 + .96 * solarStrength) * caustics * (1.0 - smoothstep(3.0,12.0,travel));
        color = max(vec3(.005),albedo) * exp(p.y * vec3(.5,.152,.094)) * (.15 + light * sunlight);
      } else if (travel < 70.0) {
        vec2 uv = p.xz;
        vec2 waves = vec2(.08 * sin(uv.x * 2.2 + time),.07 * cos(uv.y * 2.8 - time * 1.3));
        if (spectralReady > .5) {
          waves = sampleField(swellField,uv / fieldLengths.x,0.0,fieldSizes.x).yz
            + rotate(sampleField(rippleField,rotate(uv,.42) / fieldLengths.y + vec2(.173,.387),
              0.0,fieldSizes.y).yz,-.42);
        }
        vec2 detail = texture2D(detailMap,uv * .055 + time * .005).gb - .5;
        waves += .095 * detail * smoothstep(0.0,.7,waveHeight);
        vec3 normal = normalize(vec3(waves.x,-1.0,waves.y));
        vec3 outside = refract(ray,normal,1.333);
        // Facets on the inside of the interface reflect deeper water, or
        // the illuminated shallows when they tip towards the beach.
        vec3 mirrored = reflect(ray,normal);
        float ceiling = clamp(.28 + .67 * (mirrored.y + up) + waves.x * .84,.0,.96);
        vec3 bounce = mix(deep,vec3(.08,.40,.45),ceiling);
        color = bounce * (.5 + light * .95);
        float edge = 1.0 - smoothstep(.02,.24,abs(dot(ray,normal) + .662));
        color += vec3(.2,.44,.49) * light * edge * edge;
        if (outside.y > 0.0) {
          vec3 opening = sky(outside,1.0);
          color = mix(color,opening * vec3(.52,.84,.94),smoothstep(.0,.38,outside.y));
        }
        color += vec3(.13,.46,.48) * light * pow(max(0.0,dot(sun,ray) + waves.x * .1),32.0);
      }
      vec3 attenuation = exp(-travel * vec3(.34,.156,.119));
      color = mix(water,color,attenuation);
      // Sun shafts sample projected wave facets along the sight line.
      float shafts = 0.0;
      for (int i=0; i<4; i++) {
        vec3 q = cameraPosition + ray * (float(i) + .5) * min(3.0,travel * .25);
        vec2 above = q.xz - q.y * sun.xz / sun.y;
        vec2 stripe = rotate(above,.54) * vec2(.19,.031);
        shafts += smoothstep(.51,.82,texture2D(detailMap,stripe + cloudDrift * .00085).r);
      }
      color += vec3(.043,.145,.162) * (shafts * .21 + towardSun) * light * (.28 + up);
      // Two depths of suspended plankton move with the water. Project from
      // world space so looking around doesn't drag the motes with the lens.
      for (int i=0; i<2; i++) {
        float layer = .85 + float(i) * 1.65;
        vec3 q = cameraPosition + ray * layer;
        vec2 uv = vec2(q.x + q.z * .64,q.y - q.z * .39) * 7.0 + vec2(time * .13,time * .06);
        vec3 particle = texture2D(detailMap,(floor(uv) + .5) / 128.0).gba;
        vec2 d = fract(uv) - (.14 + particle.xy * .72);
        color += vec3(.38,.67,.63) * smoothstep(.79,1.0,particle.z)
          * exp(-dot(d,d) * 970.0) * smoothstep(layer,layer + .5,travel) * (.2 + light * .37);
      }
      return color;
    }

    void main() {
      vec3 ray = cameraRay(gl_FragCoord.xy);
      if (cameraPosition.y < 0.0) {
        vec3 submerged = max(vec3(0.0),diveView(ray)) * brightness * mix(.92,.48,night);
        gl_FragColor = vec4(pow(filmic(submerged),vec3(1.0/2.2)),1.0);
        return;
      }
      vec3 color = vec3(0.0);
      vec3 landPoint = vec3(0.0);
      vec3 landDirection = ray;
      float landDistance = 0.0;
      float landBlur = 0.0;
      float landWeight = 0.0;
      float terrainTravel = 1600.0;
      if (sceneKind > .5 && ray.y < .75) {
        float landLimit = ray.y < -.001 ? min(1600.0,(cameraPosition.y + max(.4,waveHeight)) / -ray.y) : 1600.0;
        float hit = traceTerrain(cameraPosition,ray,landLimit);
        if (hit < landLimit) terrainTravel = hit;
      }
      float waterTravel = 12000.0;
      float waterNearBound = max(0.0,(cameraPosition.y - max(.4,waveHeight * 1.6)) / max(.0002,-ray.y));
      if (ray.y < -.0002 && terrainTravel > max(1.0,waterNearBound)) {
        float travel = min(12000.0, cameraPosition.y / -ray.y);
        // Bracket the first surface crossing, then refine it. Translation moves
        // through a fixed world-space field rather than sliding the image.
        float extent = max(.4, waveHeight * 1.6);
        float nearT = max(.0, (cameraPosition.y - extent) / -ray.y);
        float farT = min(12000.0, (cameraPosition.y + extent) / -ray.y);
        if (OCEAN_ULTRA) {
          // Find the first crest crossing before refining. A single bisection
          // across several waves can select a hidden trough and draw seams.
          float start = nearT;
          float span = farT - start;
          float previous = start;
          for (int i=1; i<=24; i++) {
            if (float(i) > renderQuality * 8.0) break;
            float probe = start + span * float(i) / 24.0;
            float waterY = surface(cameraPosition.xz + ray.xz * probe,probe,1.0).x;
            if (cameraPosition.y + ray.y * probe <= waterY) {
              nearT = previous;
              farT = probe;
              break;
            }
            previous = probe;
          }
        }
        for (int i=0; i<13; i++) {
          if (float(i) >= 8.0 + max(0.0,renderQuality - 2.0) * 5.0) break;
          travel = (nearT + farT) * .5;
          float waterY = surface(cameraPosition.xz + ray.xz * travel,travel,1.0).x;
          float distanceY = cameraPosition.y + ray.y * travel - waterY;
          if (distanceY > 0.0) nearT = travel; else farT = travel;
        }
        travel = (nearT + farT) * .5;
        vec3 intersection = surface(cameraPosition.xz + ray.xz * travel,travel,1.0);
        float derivative = ray.y - dot(intersection.yz,ray.xz);
        if (derivative < -.0001) {
          travel = clamp(travel - (cameraPosition.y + ray.y * travel - intersection.x) / derivative,nearT,farT);
        }
        vec2 position = cameraPosition.xz + ray.xz * travel;
        waterTravel = travel;
        vec3 wave = surface(position,travel,2.0);
        // Anisotropic shading filters the slopes, while every depth/reflection
        // calculation stays attached to the surface intersection we solved.
        wave.x = cameraPosition.y + ray.y * travel;
        float footprint = travel * travel / max(.5,cameraPosition.y) / resolution.y;
        if (weather.y > .01 && footprint < .045) {
          // Each raindrop briefly pushes a circular wave outwards. Fade the
          // slope before the ring is smaller than a pixel at grazing angles.
          vec2 cell = position * 3.4;
          vec3 seed = texture2D(detailMap,(floor(cell) + .5) / 128.0).gba;
          vec2 delta = fract(cell) - .5 - (seed.xy - .5) * .22;
          float age = fract(time * 2.7 + seed.z);
          float r = length(delta);
          float ring = (r - age * .36) * 21.0;
          wave.yz += delta / max(.01,r) * ring * exp(-ring * ring) * (.23 * weather.y)
            * (1.0 - age) * (1.0 - smoothstep(.009,.045,footprint));
        }
        vec3 normal = normalize(vec3(-wave.y,1.0,-wave.z));
        vec3 view = -ray;
        normal = normalize(normal + view * max(0.0,.025 - dot(normal,view)));
        float ndotv = max(.001,dot(normal,view));
        vec3 reflected = reflect(ray,normal);
        reflected.y = max(.003,reflected.y);
        float fresnel = .0204 + .9796 * pow(1.0-clamp(ndotv,0.0,1.0),5.0);
        float distanceRoughness = smoothstep(30.0,500.0,travel) * .13;
        float roughness = .09 + wind / 20.0 * .10 + distanceRoughness
          + .055 * smoothstep(.12,2.8,footprint) + .09 * weather.y;
        vec3 reflectedLight = reflectedSky(reflected,roughness);
        // A grazing reflection still receives less light inside the cove,
        // even where a distant headland is too small to resolve distinctly.
        if (sceneKind > .5) reflectedLight *= .68 + .32 * smoothstep(.0,.22,reflected.y);
        if (sceneKind > .5 && renderQuality > .5 && reflected.y < .42) {
          vec3 reflectionOrigin = vec3(position.x,wave.x + .045,position.y);
          float landReflection = traceTerrain(reflectionOrigin,reflected,1200.0);
          if (landReflection < 1200.0) {
            landPoint = reflectionOrigin + reflected * landReflection;
            landDirection = reflected;
            landDistance = landReflection;
            landBlur = max(.03,landReflection * roughness * roughness * .55);
            // A rough surface samples a cone of sky and land. Taper the
            // reflection at the tracing bounds to soften hard horizon seams.
            float scatter = clamp(roughness * 2.4 + smoothstep(80.0,600.0,landReflection) * .12,.3,.75);
            float resolved = 1.0 - .85 * smoothstep(.10,.72,landBlur);
            landWeight = resolved * (1.0 - scatter) * (1.0 - smoothstep(.29,.42,reflected.y))
              * (1.0 - smoothstep(720.0,1200.0,landReflection));
            reflectedLight *= 1.0 - landWeight;
          }
        }
        // Diffuse sky irradiance must not accidentally sample the solar disk.
        vec3 ambient = clamp(sky(vec3(0.0,1.0,0.0),2.0),vec3(.05),vec3(1.5));
        vec3 deep = mix(vec3(.012,.060,.073), vec3(.008,.024,.044), mood.w);
        vec3 scatter = mix(vec3(.035,.16,.155), vec3(.021,.055,.094), mood.w);
        float crest = clamp(.45 + wave.x * 1.1,0.0,1.0);
        float backLight = pow(max(0.0,dot(view,-sunDirection)),3.0) * crest;
        vec3 transmitted = (deep + scatter * (.12 + backLight * .22)) * (ambient * .6 + .3);
        float waterDepth = 0.0;
        vec3 shore = vec3(0.0);
        float obstacle = 0.0;
        if (sceneKind > .5) {
          waterDepth = wave.x + tideLevel - terrain(position);
          shore = shoreGeometry(position);
          obstacle = smoothstep(.02,.22,shore.x + wave.x - waterDepth);
          float depth = max(.025,waterDepth);
          vec3 sand = vec3(.28,.246,.17) * (ambient * .6 + .3);
          if (depth < 12.0 && footprint < 2.0) {
            vec3 refracted = refract(ray,normal,.7502);
            vec2 bed = position + refracted.xz * depth / max(.25,-refracted.y);
            float bank = noise(bed * .28);
            float ridges = sin(dot(bed,vec2(5.6,1.1)) + bank * 4.0);
            float grain = .5;
            if (OCEAN_ULTRA) grain = noise(bed * 3.8) * .55 + noise(bed * 15.0) * .45;
            float flash = shoalCaustic(bed,time) * solarStrength * (1.0 - weather.x)
              * smoothstep(.03,.55,sunDirection.y) * exp(-depth * .32);
            sand *= 1.0 + (bank - .5) * .32 * (1.0 - smoothstep(.5,2.0,footprint))
              + (ridges * .10 + .65 * flash + (grain - .5) * .20) * exp(-footprint * 3.5);
          }
          sand = mix(sand,vec3(.069,.074,.062) * (ambient * .6 + .3),obstacle);
          vec3 attenuation = exp(-depth * vec3(.48,.20,.135) * (1.0 + .65 / max(.3,ndotv)));
          vec3 shallowScatter = vec3(.014,.165,.145) * (ambient * .55 + .4);
          transmitted = mix(transmitted,sand * attenuation + shallowScatter * (1.0 - attenuation),exp(-depth * .045));
        }
        transmitted *= 1.0 - .87 * night;
        color = mix(transmitted,reflectedLight,fresnel);
        landWeight *= fresnel;
        // The sky's solar core is integrated separately, so highlights retain
        // energy as ripples narrow them instead of clipping into flat patches.
        vec3 halfVector = normalize(sunDirection + view);
        float ndotl = max(.0,dot(normal,sunDirection));
        float ndoth = max(.0,dot(normal,halfVector));
        float vdoth = max(.0,dot(view,halfVector));
        float a = max(.018,roughness * roughness);
        float a2 = a * a;
        float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float distribution = a2 / max(.0000001,PI * denom * denom);
        float k = roughness * roughness * .5;
        float masking = ndotv / (ndotv * (1.0-k)+k) * ndotl / max(.001,ndotl*(1.0-k)+k);
        float solarFresnel = .0204 + .9796 * pow(1.0-vdoth,5.0);
        float specular = distribution * masking * solarFresnel / max(.01,4.0*ndotv);
        color += solarRadiance * .000068 * specular;
        // Calm seas have little foam; only steep, energetic crests catch it.
        float slope = length(wave.yz);
        float foam = smoothstep(.55,.95,slope) * smoothstep(5.0,15.0,wind) * .16;
        if (foamReady > .5) {
          vec2 foamUv = (position - foamMapping.xy) / max(1.0,foamMapping.z);
          vec2 edge = smoothstep(vec2(0.0),vec2(.06),foamUv)
            * (1.0 - smoothstep(vec2(.94),vec2(1.0),foamUv));
          float history = sampleFoam(clamp(foamUv,vec2(0.0),vec2(1.0)));
          vec2 drift = vec2(.436,.900) * time * (.035 + wind * .013);
          float lace = smoothstep(.18,.78,noise((position - drift) * 2.4));
          if (OCEAN_ULTRA) {
            float bubbles = noise((position - drift) * 13.0);
            float resolved = exp(-travel * travel / max(.5,cameraPosition.y) / resolution.y * 13.0);
            lace *= mix(1.0,smoothstep(.19,.69,bubbles) * .7 + .3,resolved);
          }
          foam = max(foam,history * edge.x * edge.y * (.22 + lace * .78) * .84);
          // Wind strips spray off breaking crests. Sample the upwind foam
          // through a thin layer above the surface, keeping spray attached
          // to its source even as the camera turns or the tide changes.
          if (wind > 6.0 && travel < 58.0) {
            float gust = smoothstep(6.0,18.0,wind) * (1.0 - smoothstep(24.0,58.0,travel));
            vec2 lifted = position - ray.xz * (.14 / max(.15,-ray.y));
            vec2 eddy = texture2D(detailMap,lifted * .27 - drift * .81).rg;
            vec2 source = lifted - vec2(.436,.900) * (.12 + gust * eddy.x);
            float spray = sampleFoam(clamp((source - foamMapping.xy) / max(1.0,foamMapping.z),vec2(0.0),vec2(1.0)));
            foam += (1.0 - foam) * spray * edge.x * edge.y * gust * (.10 + .31 * eddy.y);
          }
        }
        if (sceneKind > .5 && waterDepth < 2.5) {
          // Resolve the leading edge below the foam texture's texel size.
          // Compare the signed beach slope with the actual bed so the foam
          // clings to an individual rock or splits around a protruding shelf.
          float wash = shoreWashGeometry(position,shore,time,waveHeight).x;
          float height = min(3.0,waveHeight);
          float runup = smoothstep(-.04,.08 + .09 * height,wash);
          vec2 offshore = normalize(shore.yz);
          vec2 bubbly = position + offshore * (wash * 3.8 + wave.x * .75);
          float wobble = noise(bubbly * .91 + vec2(-.12,.056) * time);
          bubbly += obstacle * vec2(-offshore.y,offshore.x) * sin(time * 2.9 + position.y * 3.8) * .16;
          float lace = smoothstep(.21,.68,.64 * noise(bubbly * 4.9)
            + .36 * noise(bubbly * 13.7) + (wobble - .5) * .48);
          float width = .055 + runup * .072 + .05 * height + .055 * obstacle;
          float zone = (waterDepth - (.035 + .047 * wobble)) / width;
          float front = exp(-zone * zone);
          float curl = smoothstep(.01,.08,dot(offshore,wave.yz)) * smoothstep(.03,.18,wave.x);
          float spilling = curl * (1.0 - smoothstep(.14,.45 + height * .64,shore.x));
          float sheet = max(front * (.42 + .48 * runup + obstacle * .10),spilling * .85);
          float resolved = mix(lace,.48,smoothstep(.14,1.88,footprint));
          foam = max(foam,sheet * (.27 + resolved * .73) * smoothstep(-.12,-.02,waterDepth)
            * smoothstep(.0,.24,waveHeight));
        }
        vec3 froth = ambient * .52 + vec3(.87,.92,.94) * (.16 + mood.y * .55 + solarStrength * .21);
        froth *= (1.0 - weather.x * .25) * (1.0 - .85 * night);
        color = mix(color,froth,foam);
        landWeight *= 1.0 - foam;
        vec3 haze = sky(normalize(vec3(ray.x,.007,ray.z)),1.5);
        color = mix(color,haze,1.0-exp(-travel*.000075));
        color = mix(color,haze,smoothstep(-.0008,-.0002,ray.y));
        landWeight *= exp(-travel*.000075) * (1.0 - smoothstep(-.0008,-.0002,ray.y));
      } else if (terrainTravel >= 1600.0) color = sky(ray, 0.0);
      if (sceneKind > .5 && terrainTravel < min(waterTravel,1600.0)) {
        landPoint = cameraPosition + ray * terrainTravel;
        landDirection = ray;
        landDistance = terrainTravel;
        landBlur = 0.0;
        landWeight = 1.0;
        color = vec3(0.0);
      }
      // Both visible and reflected terrain share one shader call. Carry its
      // linear contribution through the water mix to avoid duplicating the
      // large material/shadow program in driver-generated shader code.
      if (landWeight > .0) color += landRadiance(landPoint,landDirection,landDistance,landBlur) * landWeight;
      color = atmosphere(ray,color,min(terrainTravel,waterTravel));
      color *= mix(vec3(1.0),vec3(.62,.91,1.25),night);
      color += night * vec3(.001,.003,.006);
      float sceneExposure = dot(mood,vec4(.95,1.0,.85,.38));
      color = pow(filmic(max(color,vec3(0.0)) * brightness * sceneExposure * .85),vec3(1.0/2.2));
      float dither = fract(dot(gl_FragCoord.xy,vec2(.75487766,.56984029))) - .5;
      gl_FragColor = vec4(clamp(color + dither/255.0,0.0,1.0),1.0);
    }
  `;
  // Strip the unreachable Ultra terrain and ray-tracing paths at compile
  // time, retaining the same Low, Medium and High math in both programs.
  const standardFragment = '#define OCEAN_STANDARD\n' + fragment;
  const leftBank = z => -25 - z * .18 + Math.exp(-(((z - 245) / 138) ** 2)) * 79
    + Math.sin(z * .025) * 4.5 + Math.sin(z * .083) * 1.25;
  const rightBank = z => 215 + z * .17 + Math.sin(z * .012 + 1.8) * 28;
  const constrainCoveCamera = (camera, tideLevel = 0) => {
    camera.z = Math.max(-180, Math.min(1250, camera.z));
    // Clear exposed sand at low water and the fixed cliff faces at high water.
    const margin = Math.max(2.5 - Math.min(0, tideLevel) / .085, camera.height < 0 ? (.86 - tideLevel) / .085 : 0);
    camera.x = Math.max(leftBank(camera.z) + margin, Math.min(rightBank(camera.z) - margin, camera.x));
  };
  const getWaterDepth = (x, z, tideLevel = 0) => Math.min(x - leftBank(z), rightBank(z) - x) * .085 + tideLevel;
  const getShoreProximity = (x, z, tideLevel = 0) => Math.exp(-Math.max(0, getWaterDepth(x, z, tideLevel)) / 2.5);
  const shorePan = ({ x, z, yaw }) => {
    const left = x - leftBank(z);
    const right = rightBank(z) - x;
    return Math.cos(yaw) * Math.tanh((left - right) / 14) * .86;
  };
  // Crest phase at the .24 m breaker band in shoreWashGeometry.
  const washStrength = (z, t) => .5 + .5 * Math.sin(t * 1.13 + z * .067 + .47 * Math.sin(t * .817 - z * .112) + 1.15);
  // One small, seamless tile. R stores the cloud octaves, GBA provide
  // independent particle positions and intensity. No per-frame uploads.
  const makeDetailMap = () => {
    const bytes = new Uint8Array(128 * 128 * 4);
    let seed = 0x53ac1;
    for (let i = 0; i < bytes.length; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      bytes[i] = seed >>> 24;
    }
    const smooth = t => t * t * (3 - 2 * t);
    const sample = (x, y, mask) => bytes[4 * ((x & mask) + (y & mask) * 128) + 1];
    for (let y = 0; y < 128; y++) {
      for (let x = 0; x < 128; x++) {
        let value = 0;
        let weight = .49;
        for (let stride = 16; stride >= 1; stride /= 2) {
          const mask = 128 / stride - 1;
          const u = Math.floor(x / stride), v = Math.floor(y / stride);
          const fx = smooth(x / stride - u), fy = smooth(y / stride - v);
          const a = sample(u,v,mask) * (1 - fx) + sample(u + 1,v,mask) * fx;
          const b = sample(u,v + 1,mask) * (1 - fx) + sample(u + 1,v + 1,mask) * fx;
          value += weight * (a * (1 - fy) + b * fy);
          weight *= .54;
        }
        bytes[(y * 128 + x) * 4] = Math.min(255,value);
      }
    }
    return bytes;
  };
  window.OceanWaveShaders = Object.freeze({ fragment, standardFragment, shoreSource, constrainCoveCamera, getWaterDepth, getShoreProximity, shorePan, washStrength, makeDetailMap });
})();
