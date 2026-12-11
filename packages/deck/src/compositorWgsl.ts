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

/** Fields one pass marches through (storage bindings; WebGPU guarantees 8 per stage). */
export const COMPOSITOR_MAX_SOURCES = 4;
/** Levels (shells) across all fields. */
export const COMPOSITOR_MAX_LEVELS = 8;
/** Bytes of the uniform block: frame (112) + boxes (4 × 32) + levels (8 × 32). */
export const COMPOSITOR_UNIFORM_BYTES = 112 + COMPOSITOR_MAX_SOURCES * 32 + COMPOSITOR_MAX_LEVELS * 32;

export const COMPOSITOR_WGSL = /* wgsl */ `\
struct Frame {
  /** Clip space (WebGL depth range, as deck's matrices are) to the fields' coordinates. */
  inverseViewProjection: mat4x4<f32>,
  /** The view's rectangle in framebuffer pixels: x, y, width, height. */
  rect: vec4<f32>,
  /** Most steps, shading (0 flat, 1 lit), fields, levels. */
  march: vec4<f32>,
  /** Framebuffer pixels per pixel marched, along x and y: 1 at full resolution, more for a preview. */
  scale: vec4<f32>,
};
struct Box {
  /** Low corner, and the voxel's edge. */
  origin: vec4<f32>,
  /** Voxels along x, y, z. */
  dims: vec4<f32>,
};
struct Level {
  /** Straight (not premultiplied) colour, and opacity. */
  color: vec4<f32>,
  /** The level, and which field (as f32). */
  at: vec4<f32>,
};
struct Uniforms {
  frame: Frame,
  boxes: array<Box, ${COMPOSITOR_MAX_SOURCES}>,
  levels: array<Level, ${COMPOSITOR_MAX_LEVELS}>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var opaqueDepth: texture_depth_2d;
@group(0) @binding(2) var<storage, read> field0: array<f32>;
@group(0) @binding(3) var<storage, read> field1: array<f32>;
@group(0) @binding(4) var<storage, read> field2: array<f32>;
@group(0) @binding(5) var<storage, read> field3: array<f32>;
// The preview's second pass (upsampleMain) reads what the march drew at the lower resolution.
@group(0) @binding(6) var preview: texture_2d<f32>;
@group(0) @binding(7) var previewSampler: sampler;

const NO_END = 1e30;

@vertex
fn vertexMain(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn voxel_of(s: u32, i: u32) -> f32 {
  var v = 0.0;
  switch s {
    case 0u: { v = field0[i]; }
    case 1u: { v = field1[i]; }
    case 2u: { v = field2[i]; }
    default: { v = field3[i]; }
  }
  return v;
}

fn voxel_at(s: u32, q: vec3<i32>) -> f32 {
  let n = vec3<i32>(u.boxes[s].dims.xyz);
  let c = clamp(q, vec3<i32>(0), n - vec3<i32>(1));
  return voxel_of(s, u32(c.x + n.x * (c.y + n.y * c.z)));
}

/** Field s at p, interpolated between voxel centres; 0 outside its box. */
fn field_value(s: u32, p: vec3<f32>) -> f32 {
  let b = u.boxes[s];
  let g = (p - b.origin.xyz) / b.origin.w;
  if (any(g < vec3<f32>(0.0)) || any(g > b.dims.xyz)) {
    return 0.0;
  }
  let h = g - vec3<f32>(0.5);
  let base = floor(h);
  let f = h - base;
  let i = vec3<i32>(base);
  let x00 = mix(voxel_at(s, i), voxel_at(s, i + vec3<i32>(1, 0, 0)), f.x);
  let x10 = mix(voxel_at(s, i + vec3<i32>(0, 1, 0)), voxel_at(s, i + vec3<i32>(1, 1, 0)), f.x);
  let x01 = mix(voxel_at(s, i + vec3<i32>(0, 0, 1)), voxel_at(s, i + vec3<i32>(1, 0, 1)), f.x);
  let x11 = mix(voxel_at(s, i + vec3<i32>(0, 1, 1)), voxel_at(s, i + vec3<i32>(1, 1, 1)), f.x);
  return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

fn unproject(ndc: vec2<f32>, z: f32) -> vec3<f32> {
  let p = u.frame.inverseViewProjection * vec4<f32>(ndc, z, 1.0);
  return p.xyz / p.w;
}

/** Where the line p0 + dir * t is inside box s: (enter, leave), empty when enter >= leave. */
fn box_span(s: u32, p0: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
  let b = u.boxes[s];
  let lo = b.origin.xyz;
  let hi = lo + b.dims.xyz * b.origin.w;
  let safe = select(dir, vec3<f32>(1e-12), abs(dir) < vec3<f32>(1e-12));
  let ta = (lo - p0) / safe;
  let tb = (hi - p0) / safe;
  let near = min(ta, tb);
  let far = max(ta, tb);
  return vec2<f32>(max(near.x, max(near.y, near.z)), min(far.x, min(far.y, far.z)));
}

/** Lays one shell, met at p on field s, under what is already in front. */
fn lay_shell(level: Level, s: u32, p: vec3<f32>, dir: vec3<f32>, acc: ptr<function, vec4<f32>>) {
  var shade = 1.0;
  if (u.frame.march.y > 0.0) {
    let h = u.boxes[s].origin.w;
    let slope = vec3<f32>(
      field_value(s, p + vec3<f32>(h, 0.0, 0.0)) - field_value(s, p - vec3<f32>(h, 0.0, 0.0)),
      field_value(s, p + vec3<f32>(0.0, h, 0.0)) - field_value(s, p - vec3<f32>(0.0, h, 0.0)),
      field_value(s, p + vec3<f32>(0.0, 0.0, h)) - field_value(s, p - vec3<f32>(0.0, 0.0, h))
    );
    // Lit from the viewer, on whichever side of the shell faces them.
    let facing = select(abs(dot(normalize(slope), dir)), 1.0, dot(slope, slope) < 1e-20);
    shade = mix(1.0, 0.3 + 0.7 * facing, u.frame.march.y);
  }
  let a = level.color.a;
  let c = level.color.rgb * shade * a;
  *acc = *acc + (1.0 - (*acc).a) * vec4<f32>(c, a);
}

/** Every level crossed between two samples (before at t, after at t + dt), nearest first. */
fn lay_crossings(before: array<f32, ${COMPOSITOR_MAX_SOURCES}>, after: array<f32, ${COMPOSITOR_MAX_SOURCES}>, p0: vec3<f32>, dir: vec3<f32>, t: f32, dt: f32, acc: ptr<function, vec4<f32>>) {
  let levels = u32(u.frame.march.w);
  var done = 0u;
  for (var pick = 0u; pick < levels; pick = pick + 1u) {
    var best = 2.0;
    var which = ${COMPOSITOR_MAX_LEVELS}u;
    for (var l = 0u; l < levels; l = l + 1u) {
      let level = u.levels[l];
      let s = u32(level.at.y);
      let v0 = before[s];
      let v1 = after[s];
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
    let level = u.levels[which];
    lay_shell(level, u32(level.at.y), p0 + dir * (t + best * dt), dir, acc);
  }
}

@fragment
fn fragmentMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  // Where this pixel is on the framebuffer (for a preview, the middle of the block it stands for).
  let px = position.xy * u.frame.scale.xy;
  let r = u.frame.rect;
  let ndc = vec2<f32>((px.x - r.x) / r.z * 2.0 - 1.0, 1.0 - (px.y - r.y) / r.w * 2.0);
  // The line of sight from the near plane, measured in the fields' units.
  let p0 = unproject(ndc, -1.0);
  let dir = normalize(unproject(ndc, 0.0) - p0);
  // Deck's depth is WebGL's clip z mapped to 0..1. Where something opaque was drawn, the line ends.
  let d = textureLoad(opaqueDepth, vec2<i32>(px), 0);
  var end = NO_END;
  if (d < 1.0) {
    end = dot(unproject(ndc, d * 2.0 - 1.0) - p0, dir);
  }

  let sources = u32(u.frame.march.z);
  var enter = NO_END;
  var leave = 0.0;
  var step = NO_END;
  for (var s = 0u; s < sources; s = s + 1u) {
    let span = box_span(s, p0, dir);
    let a = max(span.x, 0.0);
    let b = min(span.y, end);
    if (a < b) {
      enter = min(enter, a);
      leave = max(leave, b);
      step = min(step, 0.5 * u.boxes[s].origin.w);
    }
  }
  var acc = vec4<f32>(0.0);
  if (enter < leave) {
    let steps = u32(clamp(ceil((leave - enter) / step), 1.0, u.frame.march.x));
    let dt = (leave - enter) / f32(steps);
    // Leaving the last box before the opaque surface: one more step, outside, closes the shells.
    let extra = select(0u, 1u, leave < end);
    var before: array<f32, ${COMPOSITOR_MAX_SOURCES}>;
    // A line that enters from outside every box starts at 0; one that starts inside a box (the
    // near plane cuts it) starts where it is, and the shells around the viewer are not drawn there.
    if (enter <= 0.0) {
      for (var s = 0u; s < sources; s = s + 1u) {
        before[s] = field_value(s, p0);
      }
    }
    for (var k = 1u; k <= steps + extra; k = k + 1u) {
      let t = enter + dt * f32(k);
      var after: array<f32, ${COMPOSITOR_MAX_SOURCES}>;
      if (k <= steps) {
        for (var s = 0u; s < sources; s = s + 1u) {
          after[s] = field_value(s, p0 + dir * t);
        }
      }
      lay_crossings(before, after, p0, dir, t - dt, dt, &acc);
      before = after;
      if (acc.a > 0.995) {
        break;
      }
    }
  }
  return acc;
}

/** A preview's second pass: what the march drew at the lower resolution, stretched over the framebuffer
 *  (filtered) and laid over deck's picture. */
@fragment
fn upsampleMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let full = vec2<f32>(textureDimensions(preview)) * u.frame.scale.xy;
  return textureSampleLevel(preview, previewSampler, position.xy / full, 0.0);
}
`;
