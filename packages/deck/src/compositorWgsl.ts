// The volume compositor's march (ADR-0025, phase 1): one full-screen fragment pass,
// run after deck has drawn, over up to four dense fields at once. WGSL only.
//
// Per pixel, the line of sight runs from the near plane to whatever deck drew there: the opaque
// depth ends it. Along it the march steps half a voxel of the finest field. At each step every field
// is sampled, and every level whose field crossed it since the last step is a translucent shell met
// there. Shells met in one step are taken nearest first. Each is lit from the viewer and laid under
// what is already in front of it, so the pixel's colour builds up front to back. Outside its box a
// field is 0, so a shell cut by its box is closed by the box's faces.
//
// Fields are as `splatVolume` writes them: one f32 per voxel, x fastest, voxel (x, y, z) centred at
// `origin + (x + 0.5, y + 0.5, z + 0.5) * voxel`, interpolated between centres. Positions are in the
// coordinates deck's view projects from (for an OrbitView with the default coordinate system, the
// layers' own coordinates).
//
// Speed. Fields with the same box (dimensions, origin, voxel) share one: before the march, a compute
// pass copies them into the channels of one 3D texture, so one filtered read samples up to four
// fields, in place of eight loads each. It also records each brick's range per channel: the lowest
// and highest value over its BRICK³ voxels and the neighbours they are interpolated with. Where no
// level lies in the range of the brick the line is in, for any box, no shell can be met there, and
// the line jumps to just before the nearest brick's far face. The step across that face is taken
// as usual.
//
// Image (phase 3). One multiscale image, held as bricks in a `BrickAtlas`: up to four channels, each
// glowing with its own colour where it is above its window's low end, and absorbing what is behind
// in proportion (emission/absorption). Per step the page table names the brick drawn at the point
// (the brick the view asked for, or an ancestor standing in for it) and the atlas is sampled within
// it. Bricks are not padded with their neighbours' voxels, so filtering stops half a voxel inside
// each brick. A brick whose highest values are all below the low ends is skipped like an empty one.

/** Fields one pass marches through; also the most boxes, and the most fields sharing one. */
export const COMPOSITOR_MAX_SOURCES = 4;
/** Levels (shells) across all fields. */
export const COMPOSITOR_MAX_LEVELS = 8;
/** Bytes of the uniform block: frame (112) + boxes (4 × 32) + levels (8 × 32) + image (192). */
export const COMPOSITOR_UNIFORM_BYTES = 128 + COMPOSITOR_MAX_SOURCES * 32 + COMPOSITOR_MAX_LEVELS * 32 + 192;
/** The point texture's w where the image's glow, not a shell, was met first (see `Out`). */
export const COMPOSITOR_CLOUD = COMPOSITOR_MAX_LEVELS + 1;
/** Voxels along each edge of a brick, the unit of empty-space skipping. */
export const COMPOSITOR_BRICK = 8;

/** The texture a field is copied into: filterable, and writable from a compute pass. */
export const COMPOSITOR_FIELD_FORMAT: GPUTextureFormat = "rgba16float";
/** The texture of brick ranges: two texels per brick along x, (lowest, highest) of channels 0 and 1,
 *  then of 2 and 3. */
export const COMPOSITOR_BRICK_FORMAT: GPUTextureFormat = "rgba32float";

/** Prepares one box: `toTexture` copies its fields into channels, `brickRange` records its bricks'
 *  ranges. Channels past `dims.w` are left 0. */
export const COMPOSITOR_PREPARE_WGSL = /* wgsl */ `\
@group(0) @binding(0) var<storage, read> src0: array<f32>;
@group(0) @binding(1) var<storage, read> src1: array<f32>;
@group(0) @binding(2) var<storage, read> src2: array<f32>;
@group(0) @binding(3) var<storage, read> src3: array<f32>;
@group(0) @binding(4) var dst: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var bricks: texture_storage_3d<rgba32float, write>;
/** Voxels along x, y, z, and how many fields (channels). */
@group(0) @binding(6) var<uniform> dims: vec4<u32>;

const BRICK = ${COMPOSITOR_BRICK};

fn voxel(i: u32) -> vec4<f32> {
  var v = vec4<f32>(0.0);
  v.x = src0[i];
  if (dims.w > 1u) { v.y = src1[i]; }
  if (dims.w > 2u) { v.z = src2[i]; }
  if (dims.w > 3u) { v.w = src3[i]; }
  return v;
}

@compute @workgroup_size(4, 4, 4)
fn toTexture(@builtin(global_invocation_id) id: vec3<u32>) {
  if (all(id < dims.xyz)) {
    textureStore(dst, id, voxel(id.x + dims.x * (id.y + dims.y * id.z)));
  }
}

@compute @workgroup_size(4, 4, 4)
fn brickRange(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = vec3<i32>(dims.xyz);
  let count = (dims.xyz + vec3<u32>(BRICK - 1)) / vec3<u32>(BRICK);
  if (all(id < count)) {
    // Interpolating anywhere in the brick reads one voxel beyond it on each side (clamped at the box).
    let lo = max(vec3<i32>(id) * BRICK - vec3<i32>(1), vec3<i32>(0));
    let hi = min(vec3<i32>(id) * BRICK + vec3<i32>(BRICK), n - vec3<i32>(1));
    var low = vec4<f32>(3.4e38);
    var high = vec4<f32>(-3.4e38);
    for (var z = lo.z; z <= hi.z; z = z + 1) {
      for (var y = lo.y; y <= hi.y; y = y + 1) {
        for (var x = lo.x; x <= hi.x; x = x + 1) {
          let v = voxel(u32(x + n.x * (y + n.y * z)));
          low = min(low, v);
          high = max(high, v);
        }
      }
    }
    // The texture holds f16: widen by more than its rounding.
    low = low - abs(low) * 1e-3;
    high = high + abs(high) * 1e-3;
    let at = vec3<u32>(id.x * 2u, id.y, id.z);
    textureStore(bricks, at, vec4<f32>(low.x, high.x, low.y, high.y));
    textureStore(bricks, at + vec3<u32>(1u, 0u, 0u), vec4<f32>(low.z, high.z, low.w, high.w));
  }
}
`;

export const COMPOSITOR_WGSL = /* wgsl */ `\
struct Frame {
  /** Clip space (WebGL depth range, as deck's matrices are) to the fields' coordinates. */
  inverseViewProjection: mat4x4<f32>,
  /** The view's rectangle in framebuffer pixels: x, y, width, height. */
  rect: vec4<f32>,
  /** Most steps, shading (0 flat, 1 lit), boxes, levels. */
  march: vec4<f32>,
  /** Framebuffer pixels per pixel marched, along x and y: 1 at full resolution, more for a preview. */
  scale: vec4<f32>,
  /** Toward the light, in the fields' coordinates (unit length); and how far light reaches inside a
   *  shell before falling to 1/e, in the field's voxels (0: no light through shells). */
  light: vec4<f32>,
};
/** The box one to four fields share, one per channel of its texture. */
struct Box {
  /** Low corner, and the voxel's edge. */
  origin: vec4<f32>,
  /** Voxels along x, y, z. */
  dims: vec4<f32>,
};
struct Level {
  /** Straight (not premultiplied) colour, and opacity. */
  color: vec4<f32>,
  /** The level, its field's box and channel (as f32). */
  at: vec4<f32>,
};
/** The image (see \`BrickAtlas\`). */
struct Image {
  /** Level 0's low corner, and how many channels (0: no image). */
  origin: vec4<f32>,
  /** Level 0's voxel edge along x, y, z, and the step the image asks for. */
  voxel: vec4<f32>,
  /** Level 0's voxels along x, y, z. */
  dims: vec4<f32>,
  /** Voxels per brick along x, y, z. */
  brick: vec4<f32>,
  /** Texels of the atlas along x, y, z. */
  atlas: vec4<f32>,
  /** Per channel: the value that glows not at all, the value that glows fully, and the opacity per
   *  unit length when full. */
  low: vec4<f32>,
  high: vec4<f32>,
  opacity: vec4<f32>,
  /** Per channel, its colour (straight). */
  colors: array<vec4<f32>, 4>,
};
struct Uniforms {
  frame: Frame,
  boxes: array<Box, ${COMPOSITOR_MAX_SOURCES}>,
  levels: array<Level, ${COMPOSITOR_MAX_LEVELS}>,
  image: Image,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var opaqueDepth: texture_depth_2d;
@group(0) @binding(2) var box0: texture_3d<f32>;
@group(0) @binding(3) var box1: texture_3d<f32>;
@group(0) @binding(4) var box2: texture_3d<f32>;
@group(0) @binding(5) var box3: texture_3d<f32>;
// The preview's second pass (upsampleMain) reads what the march drew at the lower resolution.
@group(0) @binding(6) var preview: texture_2d<f32>;
@group(0) @binding(7) var previewSampler: sampler;
@group(0) @binding(8) var bricks0: texture_3d<f32>;
@group(0) @binding(9) var bricks1: texture_3d<f32>;
@group(0) @binding(10) var bricks2: texture_3d<f32>;
@group(0) @binding(11) var bricks3: texture_3d<f32>;
/** Trilinear, clamped to the edge: the same interpolation between voxel centres as before. */
@group(0) @binding(12) var fieldSampler: sampler;
@group(0) @binding(13) var imageAtlas: texture_3d<f32>;
@group(0) @binding(14) var pageTable: texture_3d<u32>;
@group(0) @binding(15) var imageRanges: texture_3d<f32>;

const NO_END = 1e30;
const BRICK = ${COMPOSITOR_BRICK}.0;
const CLOUD = ${COMPOSITOR_CLOUD}.0;
/** What the image reads where it has nothing: lower than any window. */
const NO_SAMPLE = -3.4e38;
/** Samples toward the light from each shell met, when light goes through shells. */
const LIGHT_SAMPLES = 8u;
/** The least opacity a glow lays for its pixel to have a point. */
const FAINT = 0.05;

@vertex
fn vertexMain(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

/** Box s's fields at p, interpolated between voxel centres; 0 outside the box. */
fn box_value(s: u32, p: vec3<f32>) -> vec4<f32> {
  let b = u.boxes[s];
  let g = (p - b.origin.xyz) / b.origin.w;
  if (any(g < vec3<f32>(0.0)) || any(g > b.dims.xyz)) {
    return vec4<f32>(0.0);
  }
  let at = g / b.dims.xyz;
  var v = vec4<f32>(0.0);
  switch s {
    case 0u: { v = textureSampleLevel(box0, fieldSampler, at, 0.0); }
    case 1u: { v = textureSampleLevel(box1, fieldSampler, at, 0.0); }
    case 2u: { v = textureSampleLevel(box2, fieldSampler, at, 0.0); }
    default: { v = textureSampleLevel(box3, fieldSampler, at, 0.0); }
  }
  return v;
}

/** Texel half of brick b of box s: (lowest, highest) of channels 0 and 1 (half 0), or 2 and 3. */
fn brick_ranges(s: u32, b: vec3<i32>, half: i32) -> vec4<f32> {
  let at = vec3<i32>(b.x * 2 + half, b.y, b.z);
  var r = vec4<f32>(0.0);
  switch s {
    case 0u: { r = textureLoad(bricks0, at, 0); }
    case 1u: { r = textureLoad(bricks1, at, 0); }
    case 2u: { r = textureLoad(bricks2, at, 0); }
    default: { r = textureLoad(bricks3, at, 0); }
  }
  return r;
}

/** Field (s, c) of per-box samples. Indexed by constants only, so the arrays can stay in registers. */
fn field_of(v: array<vec4<f32>, ${COMPOSITOR_MAX_SOURCES}>, s: u32, c: u32) -> f32 {
  var box = v[0];
  if (s == 1u) { box = v[1]; }
  if (s == 2u) { box = v[2]; }
  if (s == 3u) { box = v[3]; }
  return channel(box, c);
}

/** Picks channel c of v, without indexing a vector by a runtime value. */
fn channel(v: vec4<f32>, c: u32) -> f32 {
  return dot(v, vec4<f32>(vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(c)));
}

/** Every box's fields at p (boxes past count left 0). */
fn sample_boxes(count: u32, p: vec3<f32>) -> array<vec4<f32>, ${COMPOSITOR_MAX_SOURCES}> {
  var v: array<vec4<f32>, ${COMPOSITOR_MAX_SOURCES}>;
  v[0] = box_value(0u, p);
  if (count > 1u) { v[1] = box_value(1u, p); }
  if (count > 2u) { v[2] = box_value(2u, p); }
  if (count > 3u) { v[3] = box_value(3u, p); }
  return v;
}

fn unproject(ndc: vec2<f32>, z: f32) -> vec3<f32> {
  let p = u.frame.inverseViewProjection * vec4<f32>(ndc, z, 1.0);
  return p.xyz / p.w;
}

/** Where the line p0 + dir * t is inside box s: (enter, leave), empty when enter >= leave. */
fn box_span(s: u32, p0: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
  let b = u.boxes[s];
  return span_of(b.origin.xyz, b.origin.xyz + b.dims.xyz * b.origin.w, p0, dir);
}

fn image_span(p0: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
  let im = u.image;
  return span_of(im.origin.xyz, im.origin.xyz + im.dims.xyz * im.voxel.xyz, p0, dir);
}

/** The image's channels at p, from the brick drawn there. Outside the image or where no brick is,
 *  NO_SAMPLE: below any window, so it never glows (a held 0 still does, if a window starts below 0). */
fn image_value(p: vec3<f32>) -> vec4<f32> {
  let im = u.image;
  let g = (p - im.origin.xyz) / im.voxel.xyz;
  if (im.origin.w == 0.0 || any(g < vec3<f32>(0.0)) || any(g > im.dims.xyz)) {
    return vec4<f32>(NO_SAMPLE);
  }
  let pages = vec3<i32>(textureDimensions(pageTable));
  let cell = min(vec3<i32>(g / im.brick.xyz), pages - vec3<i32>(1));
  let e = textureLoad(pageTable, cell, 0);
  let drawn = e.w & 15u;
  if (drawn == 0u) {
    return vec4<f32>(NO_SAMPLE);
  }
  // The brick's level voxel is s of level 0's. Where it starts, and p within it, in its own voxels.
  let s = f32(1u << (drawn - 1u));
  let first = floor(vec3<f32>(cell) / s) * im.brick.xyz;
  let local = clamp(g / s - first, vec3<f32>(0.5), im.brick.xyz - vec3<f32>(0.5));
  return textureSampleLevel(imageAtlas, fieldSampler, (vec3<f32>(e.xyz) * im.brick.xyz + local) / im.atlas.xyz, 0.0);
}

/** Lays the image's glow over the stretch dt long that ends at p (sampled there), under what is in
 *  front. Where the pixel first passes half opaque is its point, if no shell came first: found
 *  within the stretch, as if the glow were even along it. */
fn lay_cloud(v: vec4<f32>, p: vec3<f32>, dir: vec3<f32>, dt: f32, acc: ptr<function, vec4<f32>>, hit: ptr<function, vec4<f32>>, glow: ptr<function, vec4<f32>>) {
  let im = u.image;
  let full = clamp((v - im.low) / max(im.high - im.low, vec4<f32>(1e-12)), vec4<f32>(0.0), vec4<f32>(1.0));
  let sigma = full * im.opacity;
  let total = sigma.x + sigma.y + sigma.z + sigma.w;
  if (total <= 0.0) {
    return;
  }
  let rgb = (sigma.x * im.colors[0].rgb + sigma.y * im.colors[1].rgb + sigma.z * im.colors[2].rgb + sigma.w * im.colors[3].rgb) / total;
  let a = 1.0 - exp(-total * dt);
  let before = (*acc).a;
  *acc = *acc + (1.0 - before) * vec4<f32>(rgb * a, a);
  // Where the glow's light comes from, weighted by what each stretch adds: the point of a faint one.
  *glow = *glow + (1.0 - before) * a * vec4<f32>(p - dir * (0.5 * dt), 1.0);
  if ((*hit).w == 0.0 && (*acc).a >= 0.5) {
    // 1 - (1 - before) * exp(-total * x) = 0.5.
    let x = clamp(log(2.0 * (1.0 - before)) / total, 0.0, dt);
    *hit = vec4<f32>(p - dir * (dt - x), CLOUD);
  }
}

/** How far the line goes (in t) before leaving the cell lo..hi, from g, moving step per t. */
fn cell_exit(g: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, step: vec3<f32>) -> f32 {
  let flat = abs(step) < vec3<f32>(1e-12);
  let far = select(lo, hi, step > vec3<f32>(0.0));
  // Along an axis the line does not move on, it never leaves the cell that way.
  let out = select((far - g) / select(step, vec3<f32>(1.0), flat), vec3<f32>(NO_END), flat);
  return min(out.x, min(out.y, out.z));
}

/** Where the line p0 + dir * t is inside the box lo..hi: (enter, leave), empty when enter >= leave. */
fn span_of(lo: vec3<f32>, hi: vec3<f32>, p0: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
  let safe = select(dir, vec3<f32>(1e-12), abs(dir) < vec3<f32>(1e-12));
  let ta = (lo - p0) / safe;
  let tb = (hi - p0) / safe;
  let near = min(ta, tb);
  let far = max(ta, tb);
  return vec2<f32>(max(near.x, max(near.y, near.z)), min(far.x, min(far.y, far.z)));
}

/** How far the line may jump from t without meeting a shell or a glow, when to ask again, and how
 *  long its steps may be until then. Where some field's brick holds one of its levels, or the image's
 *  brick glows: (t, where that brick ends or something else could start, whichever is nearer, half a
 *  voxel of the finest such brick), as the line cannot jump before then. Else the nearest point where some brick ends (or a box begins), twice, and
 *  NO_END. */
fn clear_until(p0: vec3<f32>, dir: vec3<f32>, t: f32) -> vec4<f32> {
  let boxes = u32(u.frame.march.z);
  let levels = u32(u.frame.march.w);
  let p = p0 + dir * t;
  var until = NO_END;
  var held = -1.0;
  var fine = NO_END;
  // The nearest point where something that does not hold or glow here could start to (a box or the
  // image entered, a brick or region left that holds nothing), counted only for a source whose own
  // step is finer than the steps taken here could be; and that finest such step.
  var enter = NO_END;
  var enterStep = NO_END;
  for (var s = 0u; s < boxes; s = s + 1u) {
    let b = u.boxes[s];
    let g = (p - b.origin.xyz) / b.origin.w;
    if (any(g < vec3<f32>(0.0)) || any(g >= b.dims.xyz)) {
      // Outside its box the field is 0: nothing until the box, if the line is headed into it.
      let span = box_span(s, p0, dir);
      if (span.x > t && span.x < span.y) {
        until = min(until, span.x);
        enter = min(enter, span.x);
        enterStep = min(enterStep, 0.5 * b.origin.w);
      }
      continue;
    }
    // Each channel's (lowest, highest); the second texel only for a box of more than two fields.
    let brick = vec3<i32>(floor(g / BRICK));
    let first = brick_ranges(s, brick, 0);
    var second = vec4<f32>(0.0);
    if (b.dims.w > 2.0) {
      second = brick_ranges(s, brick, 1);
    }
    let low = vec4<f32>(first.x, first.z, second.x, second.z);
    let high = vec4<f32>(first.y, first.w, second.y, second.w);
    var holds = false;
    for (var l = 0u; l < levels; l = l + 1u) {
      let level = u.levels[l];
      let c = u32(level.at.z);
      if (u32(level.at.y) == s && level.at.x >= channel(low, c) && level.at.x <= channel(high, c)) {
        holds = true;
      }
    }
    // Where the line leaves this brick (the box's face, if that is nearer).
    let lo = vec3<f32>(brick) * BRICK;
    let leaves = t + cell_exit(g, lo, min(lo + vec3<f32>(BRICK), b.dims.xyz), dir / b.origin.w);
    if (holds) {
      held = max(held, leaves);
      fine = min(fine, 0.5 * b.origin.w);
    } else {
      enter = min(enter, leaves);
      enterStep = min(enterStep, 0.5 * b.origin.w);
    }
    until = min(until, leaves);
  }
  if (u.image.origin.w > 0.0) {
    let im = u.image;
    let g = (p - im.origin.xyz) / im.voxel.xyz;
    if (any(g < vec3<f32>(0.0)) || any(g >= im.dims.xyz)) {
      let span = image_span(p0, dir);
      if (span.x > t && span.x < span.y) {
        until = min(until, span.x);
        enter = min(enter, span.x);
        enterStep = min(enterStep, 0.5 * min(im.voxel.x, min(im.voxel.y, im.voxel.z)));
      }
    } else {
      // The region of the brick the view asked for here, which shares one entry: dark if nothing is
      // drawn there, or the drawn brick's highest values are all below the low ends of the channels
      // that glow.
      let cell = vec3<i32>(floor(g / im.brick.xyz));
      let e = textureLoad(pageTable, cell, 0);
      let drawn = e.w & 15u;
      var glows = false;
      if (drawn != 0u) {
        let high = textureLoad(imageRanges, vec3<i32>(e.xyz), 0);
        glows = any((high > im.low) & (im.opacity > vec4<f32>(0.0)));
      }
      let cells = f32(1u << (e.w >> 4u));
      let lo = floor(vec3<f32>(cell) / cells) * cells * im.brick.xyz;
      let leaves = t + cell_exit(g, lo, min(lo + cells * im.brick.xyz, im.dims.xyz), dir / im.voxel.xyz);
      if (glows) {
        held = max(held, leaves);
        // Half a voxel of the level drawn here.
        fine = min(fine, 0.5 * min(im.voxel.x, min(im.voxel.y, im.voxel.z)) * f32(1u << (drawn - 1u)));
      } else {
        enter = min(enter, leaves);
        enterStep = min(enterStep, 0.5 * min(im.voxel.x, min(im.voxel.y, im.voxel.z)));
      }
      until = min(until, leaves);
    }
  }
  if (held >= 0.0) {
    // Ask again where the last brick that holds ends, or sooner where something else could start
    // (a finer field inside a coarse glowing brick must get its own step); w: steps must stop there.
    if (enter < held && enterStep < fine) {
      return vec4<f32>(t, enter, fine, 1.0);
    }
    return vec4<f32>(t, held, fine, 0.0);
  }
  return vec4<f32>(until, until, NO_END, 0.0);
}

/** Light through a shell: how much of the light reaches p, through what lies inside the level between
 *  p and the light, out to three times the reach. 1 where nothing is in the way; thin lobes and edges
 *  let more through than thick cores. Samples count as inside by how far above the level they are,
 *  over a tenth of it, so the answer is smooth. */
fn light_through(s: u32, c: u32, level: f32, p: vec3<f32>) -> f32 {
  let reach = u.frame.light.w * u.boxes[s].origin.w;
  let ds = 3.0 * reach / f32(LIGHT_SAMPLES);
  var inside = 0.0;
  for (var i = 0u; i < LIGHT_SAMPLES; i = i + 1u) {
    let v = channel(box_value(s, p + u.frame.light.xyz * ((f32(i) + 0.5) * ds)), c);
    inside = inside + clamp((v - level) / max(0.1 * abs(level), 1e-12) + 0.5, 0.0, 1.0);
  }
  return exp(-inside * ds / reach);
}

/** Lays shell \`which\`, met at p on its field, under what is already in front. The first shell met
 *  that shows at all is the pixel's point (see \`Out\`). */
fn lay_shell(which: u32, p: vec3<f32>, dir: vec3<f32>, acc: ptr<function, vec4<f32>>, hit: ptr<function, vec4<f32>>) {
  let level = u.levels[which];
  if ((*hit).w == 0.0 && level.color.a > 0.0) {
    *hit = vec4<f32>(p, f32(which + 1u));
  }
  var shade = 1.0;
  if (u.frame.march.y > 0.0) {
    let s = u32(level.at.y);
    let c = u32(level.at.z);
    let h = u.boxes[s].origin.w;
    let slope = vec3<f32>(
      channel(box_value(s, p + vec3<f32>(h, 0.0, 0.0)) - box_value(s, p - vec3<f32>(h, 0.0, 0.0)), c),
      channel(box_value(s, p + vec3<f32>(0.0, h, 0.0)) - box_value(s, p - vec3<f32>(0.0, h, 0.0)), c),
      channel(box_value(s, p + vec3<f32>(0.0, 0.0, h)) - box_value(s, p - vec3<f32>(0.0, 0.0, h)), c)
    );
    // Lit from the viewer, on whichever side of the shell faces them.
    let facing = select(abs(dot(normalize(slope), dir)), 1.0, dot(slope, slope) < 1e-20);
    shade = mix(1.0, 0.3 + 0.7 * facing, u.frame.march.y);
  }
  if (u.frame.light.w > 0.0) {
    // Light that came through the field to this point, over a little from all round.
    let through = light_through(u32(level.at.y), u32(level.at.z), level.at.x, p);
    shade = shade * (0.25 + 0.9 * through);
  }
  let a = level.color.a;
  let c = level.color.rgb * shade * a;
  *acc = *acc + (1.0 - (*acc).a) * vec4<f32>(c, a);
}

/** Every level crossed between two samples (before at t, after at t + dt), nearest first. */
fn lay_crossings(before: array<vec4<f32>, ${COMPOSITOR_MAX_SOURCES}>, after: array<vec4<f32>, ${COMPOSITOR_MAX_SOURCES}>, p0: vec3<f32>, dir: vec3<f32>, t: f32, dt: f32, acc: ptr<function, vec4<f32>>, hit: ptr<function, vec4<f32>>) {
  let levels = u32(u.frame.march.w);
  var done = 0u;
  for (var pick = 0u; pick < levels; pick = pick + 1u) {
    var best = 2.0;
    var which = ${COMPOSITOR_MAX_LEVELS}u;
    for (var l = 0u; l < levels; l = l + 1u) {
      let level = u.levels[l];
      let s = u32(level.at.y);
      let c = u32(level.at.z);
      let v0 = field_of(before, s, c);
      let v1 = field_of(after, s, c);
      if ((done & (1u << l)) == 0u && (v0 >= level.at.x) != (v1 >= level.at.x)) {
        let f = clamp((level.at.x - v0) / (v1 - v0), 0.0, 1.0);
        if (f < best) {
          best = f;
          which = l;
        }
      }
    }
    if (which == ${COMPOSITOR_MAX_LEVELS}u) {
      break;
    }
    done = done | (1u << which);
    lay_shell(which, p0 + dir * (t + best * dt), dir, acc, hit);
  }
}

/** The colour laid over deck's, and the pixel's point: where the first shell met is, w = 1 + its level;
 *  else where the image's glow first passes half opaque, w = CLOUD (one that stays fainter but lays at
 *  least FAINT: where its light comes from); else where deck's opaque surface
 *  is, w = -1; else 0. Read back for picking and the orbit pivot. */
struct Out {
  @location(0) color: vec4<f32>,
  @location(1) point: vec4<f32>,
};

@fragment
fn fragmentMain(@builtin(position) position: vec4<f32>) -> Out {
  // Where this pixel is on the framebuffer (for a preview, the middle of the block it stands for).
  let px = position.xy * u.frame.scale.xy;
  let r = u.frame.rect;
  let ndc = vec2<f32>((px.x - r.x) / r.z * 2.0 - 1.0, 1.0 - (px.y - r.y) / r.w * 2.0);
  // The line of sight from the near plane, measured in the fields' units.
  let p0 = unproject(ndc, -1.0);
  let dir = normalize(unproject(ndc, 0.0) - p0);
  // Deck's depth is WebGL's clip z mapped to 0..1. Where something opaque was drawn, the line ends.
  let d = textureLoad(opaqueDepth, vec2<i32>(px), 0);
  // Else at the far plane, as deck clips what it draws (unless the projection has none).
  let far = u.frame.inverseViewProjection * vec4<f32>(ndc, 1.0, 1.0);
  let farT = dot(far.xyz / far.w - p0, dir);
  var end = select(NO_END, farT, far.w > 0.0 && farT > 0.0 && farT < NO_END);
  var surface = vec4<f32>(0.0);
  if (d < 1.0) {
    let q = unproject(ndc, d * 2.0 - 1.0);
    end = dot(q - p0, dir);
    surface = vec4<f32>(q, -1.0);
  }

  let boxes = u32(u.frame.march.z);
  var enter = NO_END;
  var leave = 0.0;
  var step = NO_END;
  for (var s = 0u; s < boxes; s = s + 1u) {
    let span = box_span(s, p0, dir);
    let a = max(span.x, 0.0);
    let b = min(span.y, end);
    if (a < b) {
      enter = min(enter, a);
      leave = max(leave, b);
      step = min(step, 0.5 * u.boxes[s].origin.w);
    }
  }
  if (u.image.origin.w > 0.0) {
    let span = image_span(p0, dir);
    let a = max(span.x, 0.0);
    let b = min(span.y, end);
    if (a < b) {
      enter = min(enter, a);
      leave = max(leave, b);
      step = min(step, u.image.voxel.w);
    }
  }
  var acc = vec4<f32>(0.0);
  if (enter >= leave) {
    return Out(acc, surface);
  }
  var hit = vec4<f32>(0.0);
  var glow = vec4<f32>(0.0);
  let maxSteps = u32(u.frame.march.x);
  // The shortest step anywhere on the line: across the face after a jump, and the least any step is.
  let least = (leave - enter) / f32(maxSteps);
  let dt = max(step, least);
  // The step where the line is: half a voxel of the finest brick there that holds something.
  var here = dt;
  var before: array<vec4<f32>, ${COMPOSITOR_MAX_SOURCES}>;
  // A line that enters from outside every box starts at 0, and its first step is taken whatever the
  // bricks say: it crosses the box's face, where a shell may close. One that starts inside a box
  // (the near plane cuts it) starts where it is, and the shells around the viewer are not drawn there.
  var must_step = enter > 0.0;
  if (!must_step) {
    before = sample_boxes(boxes, p0);
  }
  var t = enter;
  // Until here the line is in a brick that holds a shell, and cannot jump.
  var held = t;
  // Where a step must stop, as something else could start there; NO_END when steps may run past.
  var stop = NO_END;
  for (var k = 0u; k < maxSteps && t < leave && acc.a <= 0.995; k = k + 1u) {
    if (!must_step && t >= held) {
      // Jump to just short of the next brick face; the step after crosses it.
      let clear = clear_until(p0, dir, t);
      held = clear.y;
      stop = select(NO_END, clear.y, clear.w > 0.0);
      here = max(select(clear.z, dt, clear.z >= NO_END), least);
      let land = min(clear.x, leave) - 0.05 * dt;
      if (land > t + dt) {
        t = land;
        before = sample_boxes(boxes, p0 + dir * t);
        must_step = true;
        continue;
      }
    }
    // A coarse step runs past its brick's face (stopping there costs more than it gains), but not past
    // where another source could start: a finer field inside a coarse glowing brick gets its step.
    let next = min(min(t + select(here, dt, must_step), leave), max(stop, t + least));
    must_step = false;
    let at = p0 + dir * next;
    let after = sample_boxes(boxes, at);
    lay_crossings(before, after, p0, dir, t, next - t, &acc, &hit);
    // The glow of the stretch just stepped, laid after its shells.
    lay_cloud(image_value(at), at, dir, next - t, &acc, &hit, &glow);
    before = after;
    t = next;
  }
  // Leaving the last box before the opaque surface: one more step, outside, closes the shells.
  if (t >= leave && leave < end && acc.a <= 0.995) {
    var outside: array<vec4<f32>, ${COMPOSITOR_MAX_SOURCES}>;
    // At the face itself: a shell closed by the box is met there.
    lay_crossings(before, outside, p0, dir, leave, 0.0, &acc, &hit);
  }
  // A glow that shows but never makes the pixel half opaque: the point its light comes from.
  if (hit.w == 0.0 && glow.w >= FAINT) {
    hit = vec4<f32>(glow.xyz / glow.w, CLOUD);
  }
  return Out(acc, select(hit, surface, hit.w == 0.0));
}

/** A preview's second pass: what the march drew at the lower resolution, stretched over the framebuffer
 *  (filtered) and laid over deck's picture. */
@fragment
fn upsampleMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let full = vec2<f32>(textureDimensions(preview)) * u.frame.scale.xy;
  return textureSampleLevel(preview, previewSampler, position.xy / full, 0.0);
}
`;
