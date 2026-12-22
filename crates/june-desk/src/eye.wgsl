// The eye, merged with its ground: design round 5's reference renderer in
// merge mode. `look.rs` computes the per-frame values. Lengths are in half
// the eye's box, origin at its centre, +y down. Three steps, as there:
// `layers` draws the glass and the halo's source at ss x ss samples a
// pixel into two textures; `blur` spreads both, one pass along each axis
// of three box blurs stacked into one kernel, for the focus and the halo;
// `composite` adds the glass's
// highlights, the ghosts and the housing, averages each pixel's samples,
// then scales down, never toward white, if a channel passes 1.

struct Eye {
    geo: vec4<f32>,       // n px, samples a side, core radius, blades
    opening: vec4<f32>,   // aperture radius, apothem, blade turn, close
    gaze: vec4<f32>,      // core offset x y, gaze direction x y
    misc: vec4<f32>,      // gaze squash, granule scale, seam leak, light
    ground: vec4<f32>,    // ground linear rgb, its OKLab lightness
    relief: vec4<f32>,    // headroom down, up, relief, sun
    core: vec4<f32>,      // core light linear rgb, corona
    glint: vec4<f32>,     // glint linear rgb, level
    glint_at: vec4<f32>,  // glint centre x y, radius, angle
    ring: vec4<f32>,      // OKLab, 1 when darker than the ground
    collar: vec4<f32>,    // OKLab, churn phase in turns
    centre: vec4<f32>,    // OKLab, pulse
    out: vec4<f32>,       // brightness, sRGB-encode flag, origin px x y
    glow: vec4<f32>,      // focus and halo box radii in samples, halo level, ghost level
    ghost_0: vec4<f32>,   // centre x y, apothem, blade turn
    light_0: vec4<f32>,   // linear rgb, edge width
    ghost_1: vec4<f32>,
    light_1: vec4<f32>,
    ghost_2: vec4<f32>,
    light_2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> eye: Eye;
// What a blur pass and the composite read: the glass with the iris's
// coverage, and the halo.
@group(1) @binding(0) var glass_layer: texture_2d<f32>;
@group(1) @binding(1) var halo_layer: texture_2d<f32>;

// Which way a blur pass runs, 0 along x.
override AXIS: u32 = 0u;

const PI: f32 = 3.14159265358979;
const GLASS: f32 = 0.88;
const BLADES: i32 = 7;

const OCCLUSION: f32 = -0.18;
const RIM: f32 = 0.10;
const OUTER: f32 = 0.05;
const OUTER_AT: f32 = 0.08;
const DEPTH: f32 = -0.04;
const VIGNETTE: f32 = -0.06;
const BLADE: f32 = 0.06;
const RADIAL: f32 = 0.025;
const UNDER: f32 = -0.07;
const SEAM: f32 = -0.13;
const EDGE: f32 = 0.08;
const LIP: f32 = 0.09;
const INTERIOR: f32 = -0.08;
const INTERIOR_LIP: f32 = -0.05;
const GRAIN: f32 = 0.006;
const IRIS_TEXTURE: f32 = 0.05;
const IRIS_FIBRE: f32 = 0.012;
const IRIS_SHADOW: f32 = 0.03;
const IRIS_CHROMA: f32 = 0.07;
const HUE_LOW: f32 = 47.0;
const HUE_HIGH: f32 = 328.0;
const SPILL: f32 = 0.30;
const GLINT_ASPECT: f32 = 1.6;
const HALO_GAIN: f32 = 0.38;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

struct Layers {
    @location(0) glass: vec4<f32>,
    @location(1) halo: vec4<f32>,
}

// One sample of the glass: the iris, interior and blades with their light,
// and the iris's coverage; and of the halo's source, the iris's glow.
@fragment
fn layers(@builtin(position) pos: vec4<f32>) -> Layers {
    let u = eye.geo.x * eye.geo.y * 0.5;
    let p = (pos.xy - u) / u;
    let px = 1.0 / u;
    let rc = eye.geo.z;
    let ra = eye.opening.x;
    let apo = eye.opening.y;
    let th = eye.opening.z;
    let close = eye.opening.w;
    let dn = eye.relief.x;
    let up = eye.relief.y;
    let k = eye.relief.z;
    let sn = eye.relief.w;
    let light = eye.misc.w;
    let cc = eye.core.rgb;
    let gr = eye.ground.rgb;
    let lg = eye.ground.w;
    let rp = length(p);
    let rn = rp / GLASS;

    // The core's frame: offset by the gaze and squashed along it.
    let d = p - eye.gaze.xy;
    let dir = eye.gaze.zw;
    let qu = dot(d, dir) / eye.misc.x;
    let qv = -d.x * dir.y + d.y * dir.x;
    let q = vec2<f32>(qu * dir.x - qv * dir.y, qu * dir.y + qv * dir.x);
    let r = length(q);

    let edge = clamp(0.5 - (r - rc) / px, 0.0, 1.0);
    let apo_s = apo + (rc - apo) * sn;
    let dpoly = polygon(q, th, apo_s) * (1.0 - sn) + (r - apo_s) * sn;
    var open = clamp(0.5 - dpoly / px, 0.0, 1.0);
    if ra < 0.5 * px && sn <= 0.0 {
        open = 0.0;
    }
    let ia = edge * open;
    var ic = vec3<f32>(0.0);
    if ia > 0.0 {
        ic = iris(q, r, dpoly, apo_s, px);
    }

    // Interior and blades: the ground, shaped by lightness steps.
    var d_in = 0.0;
    if open > 0.0 {
        d_in = INTERIOR * dn + INTERIOR_LIP * dn * exp(-max(0.0, -dpoly) / 0.025);
    }
    var d_blade = 0.0;
    var warm_light = vec3<f32>(0.0);
    if open < 1.0 {
        let bf = f32(BLADES);
        var bi = 0;
        var d_seam = 9.0;
        var d_start = 9.0;
        var d_end = 9.0;
        if r > 1e-6 {
            let phi = atan2(q.y, q.x) - acos(clamp(apo / max(r, 1e-6), -1.0, 1.0));
            let f = (phi - (th + PI / bf)) / (2.0 * PI / bf);
            let fl = floor(f);
            bi = ((i32(fl) % BLADES) + BLADES) % BLADES;
            let next = (bi + 1) % BLADES;
            let kb = select(next, bi, f - fl < 0.5);
            d_seam = abs(dot(q, unit(th + f32(2 * kb + 1) * PI / bf)) - apo);
            d_start = abs(dot(q, unit(th + f32(2 * bi + 1) * PI / bf)) - apo);
            d_end = abs(dot(q, unit(th + f32(2 * next + 1) * PI / bf)) - apo);
            if r <= apo {
                d_seam = 9.0;
                d_start = 9.0;
                d_end = 9.0;
            }
        }
        let blade_at = th + f32(2 * bi + 1) * PI / bf;
        let sw = max(px, 0.006);
        let seam = exp(-sq(d_seam / sw) * 0.8);
        let lip = exp(-sq((dpoly / sw - 1.3) / 0.7));
        let under = exp(-d_start / max(0.05, 2.0 * px));
        let edge_lit = exp(-sq((d_end / sw - 1.2) / 0.7));
        d_blade = step_on(BLADE * cos(blade_at + 2.3), dn, up)
            + step_on(RADIAL * (2.0 * clamp((r - apo) / GLASS, 0.0, 1.0) - 1.0), dn, up)
            + UNDER * under * dn + SEAM * seam * dn + EDGE * edge_lit * up + LIP * lip * up;
        let warm = 0.30 * exp(-max(0.0, dpoly) / (1.6 * px + 0.025));
        let inside = light * select(0.35, 1.0, r < rc);
        let leak = eye.misc.z * exp(-sq(d_seam / px) * 1.6);
        warm_light = (warm * cc * inside * 0.5 * (1.0 - close) + leak * cc * light) * (1.0 - open) * SPILL;
    }
    let d_m = (d_in * open + d_blade * (1.0 - open) + DEPTH * dn) * k
        + VIGNETTE * sq(sq(min(rn, 1.0))) * dn * k;
    let sc = cube(max(lg + d_m, 0.01) / lg);
    var corona = 0.0;
    let cor = eye.core.w;
    if r > rc * 0.98 && cor > 0.0 {
        let w = 0.04 + 0.30 * cor;
        corona = cor * 0.55 * exp(-max(0.0, r - rc) / w) * light * (1.0 - edge) * open * SPILL;
    }
    let a = ic * ia + gr * sc * (1.0 - ia) + warm_light + corona * cc;

    return Layers(vec4<f32>(a, ia), vec4<f32>(ic * ia * eye.glow.z, 0.0));
}

// One pass along AXIS over both layers, the focus's blur over the glass
// and the halo's over its source; the glass keeps its coverage unblurred.
@fragment
fn blur(@builtin(position) pos: vec4<f32>) -> Layers {
    let at = vec2<i32>(pos.xy);
    let glass = spread(glass_layer, at, i32(eye.glow.x));
    let halo = spread(halo_layer, at, i32(eye.glow.y));
    return Layers(vec4<f32>(glass, textureLoad(glass_layer, at, 0).a), vec4<f32>(halo, 0.0));
}

// Three box blurs of radius r along AXIS in one kernel, its edges clamped;
// radius 0 leaves the layer as it is.
fn spread(layer: texture_2d<f32>, at: vec2<i32>, r: i32) -> vec3<f32> {
    let last = vec2<i32>(i32(eye.geo.x * eye.geo.y) - 1);
    let step = select(vec2<i32>(1, 0), vec2<i32>(0, 1), AXIS == 1u);
    var sum = vec3<f32>(0.0);
    for (var k = -3 * r; k <= 3 * r; k++) {
        sum += boxes(k, r) * textureLoad(layer, clamp(at + step * k, vec2<i32>(0), last), 0).rgb;
    }
    return sum;
}

// The weight at offset k of three box blurs of radius r: of the ways to
// pick three offsets in [-r, r], the share that sum to k. Counted by
// inclusion and exclusion over the offsets past 2r once shifted to [0, 2r].
fn boxes(k: i32, r: i32) -> f32 {
    let w = 2 * r + 1;
    let s = k + 3 * r + 2;
    let ways = pairs(s) - 3 * pairs(s - w) + 3 * pairs(s - 2 * w) - pairs(s - 3 * w);
    return f32(ways) / f32(w * w * w);
}

// n choose 2, 0 below 2.
fn pairs(n: i32) -> i32 {
    return select(0, n * (n - 1) / 2, n >= 2);
}

// One pixel of the eye from its samples of the blurred layers.
@fragment
fn composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let n = eye.geo.x;
    let ss = i32(eye.geo.y);
    let pix = vec2<i32>(floor(pos.xy - eye.out.zw));
    let u = n * f32(ss) * 0.5;
    let px = 1.0 / u;
    let hh = hash(pix.x * 7 + 13, pix.y * 11 + 5);
    let grain = GRAIN * eye.relief.z * (2.0 * (f32(hh & 65535u) / 65535.0) - 1.0);
    var acc = vec3<f32>(0.0);
    for (var y = 0; y < ss; y++) {
        for (var x = 0; x < ss; x++) {
            let at = pix * ss + vec2<i32>(x, y);
            let glass = textureLoad(glass_layer, at, 0);
            let halo = textureLoad(halo_layer, at, 0).rgb;
            acc += finish((vec2<f32>(at) + 0.5 - u) / u, px, glass, halo, grain);
        }
    }
    var c = acc / f32(ss * ss);
    let m = max(c.r, max(c.g, c.b));
    if m > 1.0 {
        c = c / m;
    }
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    if eye.out.y > 0.5 {
        c = encode(c);
    }
    return vec4<f32>(c, 1.0);
}

// The glass over one sample with its highlights, glint, halo and ghosts,
// and the housing around it.
fn finish(p: vec2<f32>, px: f32, layer: vec4<f32>, halo: vec3<f32>, gn: f32) -> vec3<f32> {
    let dn = eye.relief.x;
    let up = eye.relief.y;
    let k = eye.relief.z;
    let sn = eye.relief.w;
    let gr = eye.ground.rgb;
    let lg = eye.ground.w;
    let rp = length(p);
    let rn = rp / GLASS;
    let a = layer.rgb;
    let ia = layer.a;
    let ang = atan2(p.y, p.x) * 180.0 / PI;
    let fres = 0.007 * cube(smoothstep(0.70, 1.0, rn)) * (0.3 + 0.7 * max(0.0, cos((ang - 48.0) * PI / 180.0)));
    let h1 = exp(-sq((rn - 0.72) / 0.05)) * exp(-sq((ang + 128.0) / 12.0));
    let gang = eye.glint_at.w;
    let grad = eye.glint_at.z;
    let gd = p - eye.glint_at.xy;
    let gt = dot(gd, vec2<f32>(-sin(gang), cos(gang))) / (grad * GLINT_ASPECT);
    let gn_ = dot(gd, unit(gang)) / grad;
    let h2 = 1.0 - smoothstep(0.25, 1.0, sqrt(gt * gt + gn_ * gn_));
    let h3 = exp(-sq((rn - 0.90) / 0.035)) * exp(-sq((ang - 48.0) / 17.0));
    let hl = (0.26 * h1 + 0.06 * h3 + fres + eye.glint.w * h2) * (1.0 - sn);

    let ca = -(p.x + p.y) / (1.41421 * max(rp, 1e-6));
    let wo = max(0.06, 1.5 * px);
    let wr = max(0.014, 0.8 * px);
    let wq = max(0.012, 0.8 * px);
    var d_h = (OCCLUSION * exp(-sq((rp - GLASS) / wo)) * dn
        + RIM * exp(-sq((rp - GLASS - wr) / wr)) * max(0.0, ca) * up
        + OUTER * exp(-sq((rp - GLASS - OUTER_AT) / wq)) * select(ca * dn, ca * up, ca > 0.0)) * k;
    if rp < GLASS {
        d_h = 0.0;
    }
    let fg = cube(max(lg + gn, 0.01) / lg);
    let fh = cube(max(lg + d_h + gn, 0.01) / lg);
    var ghosts = vec3<f32>(0.0);
    if eye.glow.w > 0.0 {
        ghosts = ghost(p, eye.ghost_0, eye.light_0) + ghost(p, eye.ghost_1, eye.light_1)
            + ghost(p, eye.ghost_2, eye.light_2);
    }
    let glass = a * (ia + (1.0 - ia) * fg) + hl * eye.glint.rgb + halo * HALO_GAIN + ghosts;
    let pan = gr * fh;
    let mg = clamp(0.5 - (rp - GLASS) / px, 0.0, 1.0);
    return glass * mg + pan * (1.0 - mg);
}

// One ghost: the aperture's image between the lens elements, a soft
// polygon with a brighter rim.
fn ghost(p: vec2<f32>, at: vec4<f32>, light: vec4<f32>) -> vec3<f32> {
    let d = polygon(p - at.xy, at.w, at.z);
    let inside = clamp(0.5 - d / light.w, 0.0, 1.0);
    let rim = exp(-sq(d / (light.w * 1.2)));
    return (inside * 0.35 + rim * 0.65) * light.rgb;
}

// The iris: ring, collar and warm centre laid out from the visible edge
// inward, with its texture, kept in hue and chroma and inside sRGB.
fn iris(q: vec2<f32>, r: f32, dpoly: f32, apo_s: f32, px: f32) -> vec3<f32> {
    let rc = eye.geo.z;
    let k = eye.relief.z;
    let sn = eye.relief.w;
    let gf = eye.misc.y;
    let churn = eye.collar.w;
    let e = min(-dpoly, rc - r);
    let rv = max(min(apo_s, rc), px);
    let fr = clamp(5.5 * eye.geo.y * px / rv, 0.30, 0.65);
    let tr = 1.0 - fr;
    let tc = 0.40 * tr / 0.70;
    let t = clamp(1.0 - e / rv, 0.0, 1.0);
    let w1 = smoothstep(tc - 0.10, tc + 0.10, t);
    let w2 = smoothstep(tr - 0.10, tr + 0.10, t);
    var ok = mix(mix(eye.centre.xyz, eye.collar.xyz, w1), eye.ring.xyz, w2);
    let g1 = worley(q * gf, churn);
    let g2 = worley(q * gf * 2.3 + vec2<f32>(17.0, 5.0), churn * 1.3);
    let g3 = worley(q * gf * 0.33 + vec2<f32>(3.0, 11.0), churn * 0.6);
    let tex = 0.65 * smoothstep(0.0, 0.38, g1) + 0.35 * smoothstep(0.0, 0.38, g2);
    ok.x += (1.0 - 0.6 * w2) * (IRIS_TEXTURE * (tex - 0.62) + IRIS_FIBRE * sin(atan2(q.y, q.x) * 23.0 + 6.2832 * g3) * t);
    ok.x += 0.10 * (eye.centre.w - 1.0) * (1.0 - w2);
    if eye.ring.w > 0.5 {
        ok.x -= IRIS_SHADOW * k * smoothstep(0.86, 1.0, t) * (1.0 - sn);
    }
    var ch = length(ok.yz);
    var hue = 74.0;
    if ch > 1e-3 {
        hue = atan2(ok.z, ok.y) * 180.0 / PI;
    }
    if hue < 0.0 {
        hue += 360.0;
    }
    hue = clamp_hue(hue);
    ch = max(ch, IRIS_CHROMA);
    ok = vec3<f32>(ok.x, ch * unit(hue * PI / 180.0));
    return into_gamut(ok);
}

fn clamp_hue(h: f32) -> f32 {
    if h >= HUE_LOW && h <= HUE_HIGH {
        return h;
    }
    let to_low = select(360.0 - h + HUE_LOW, HUE_LOW - h, h < HUE_LOW);
    let to_high = select(h + 360.0 - HUE_HIGH, h - HUE_HIGH, h > HUE_HIGH);
    return select(HUE_HIGH, HUE_LOW, to_low <= to_high);
}

// Into sRGB without moving the hue: chroma down toward the floor first,
// then lightness toward 0.6 if the floor is still outside.
fn into_gamut(colour: vec3<f32>) -> vec3<f32> {
    var ok = colour;
    if !in_gamut(ok) {
        let ab = ok.yz;
        var lo = min(1.0, IRIS_CHROMA / max(length(ab), 1e-6));
        var hi = 1.0;
        if in_gamut(vec3<f32>(ok.x, ab * lo)) {
            for (var i = 0; i < 16; i++) {
                let m = (lo + hi) * 0.5;
                if in_gamut(vec3<f32>(ok.x, ab * m)) {
                    lo = m;
                } else {
                    hi = m;
                }
            }
            ok = vec3<f32>(ok.x, ab * lo);
        } else {
            var l0 = ok.x;
            var l1 = 0.6;
            for (var i = 0; i < 16; i++) {
                let m = (l0 + l1) * 0.5;
                if in_gamut(vec3<f32>(m, ab * lo)) {
                    l1 = m;
                } else {
                    l0 = m;
                }
            }
            ok = vec3<f32>(l1, ab * lo);
        }
    }
    return clamp(to_rgb(ok), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn in_gamut(ok: vec3<f32>) -> bool {
    let c = to_rgb(ok);
    return all(c >= vec3<f32>(-1e-4)) && all(c <= vec3<f32>(1.0001));
}

fn to_rgb(ok: vec3<f32>) -> vec3<f32> {
    let l = cube(ok.x + 0.3963377774 * ok.y + 0.2158037573 * ok.z);
    let m = cube(ok.x - 0.1055613458 * ok.y - 0.0638541728 * ok.z);
    let s = cube(ok.x - 0.0894841775 * ok.y - 1.2914855480 * ok.z);
    return vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    );
}

// Signed distance-like value to a regular polygon of apothem `apo`.
fn polygon(q: vec2<f32>, th: f32, apo: f32) -> f32 {
    var d = -9.0;
    for (var k = 0; k < BLADES; k++) {
        d = max(d, dot(q, unit(th + f32(2 * k + 1) * PI / f32(BLADES))));
    }
    return d - apo;
}

// Worley F2 - F1 with feature points that orbit slowly: the churn.
fn worley(p: vec2<f32>, ph: f32) -> f32 {
    let ix = i32(floor(p.x));
    let iy = i32(floor(p.y));
    var f1 = 9.0;
    var f2 = 9.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let h = hash(ix + dx, iy + dy);
            let p0 = f32(h & 1023u) / 1023.0;
            let rad = 0.12 + 0.22 * f32((h >> 10u) & 1023u) / 1023.0;
            let dir = select(-1.0, 1.0, ((h >> 20u) & 1u) == 1u);
            let a = 2.0 * PI * (p0 + dir * ph * (0.7 + 0.6 * f32((h >> 21u) & 255u) / 255.0));
            let f = vec2<f32>(f32(ix + dx) + 0.5, f32(iy + dy) + 0.5) + rad * unit(a) - p;
            let d = length(f);
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    return f2 - f1;
}

fn hash(x: i32, y: i32) -> u32 {
    var h = bitcast<u32>(x) * 374761393u + bitcast<u32>(y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn encode(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn step_on(st: f32, dn: f32, up: f32) -> f32 {
    return select(st * up, st * dn, st < 0.0);
}

fn unit(a: f32) -> vec2<f32> {
    return vec2<f32>(cos(a), sin(a));
}

fn sq(x: f32) -> f32 {
    return x * x;
}

fn cube(x: f32) -> f32 {
    return x * x * x;
}
