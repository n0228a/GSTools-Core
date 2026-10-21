// f32 filter pass of the Direct Sampling TI scan.
// One invocation = one candidate (scan index) of one node. Every candidate gets
// a guaranteed interval [lo, hi] around the exact f64 distance of the CPU
// (`mps::candidate_distance`); mps_gpu.rs turns these intervals into the exact
// CPU selection with f64 checks.

const WG: u32 = 256u;
const NONE: u32 = 0xFFFFFFFFu;
const INF_BITS: u32 = 0x7F800000u;
const NODE_STRIDE: u32 = 32u;
const VAR_STRIDE: u32 = 8u;
const SHORTLIST_CAP: u32 = 4096u;
const U: f32 = 5.9604645e-8; // 2^-24, unit roundoff of f32
const TINY: f32 = 1e-30;
const EPS_SQRT: f32 = 1e-6;

// params: [dim, ti_size, lo, hi, x_offset, y_offset, mode, _, ti_stride[0..8]]
// mode (collect only): 2 = minimum shortlist (lo <= bound), 3 = possible acceptors in [range_lo, range_hi)
@group(0) @binding(0) var<storage, read> params: array<u32>;
// TI rows: categorical codes, or f32 bits of (value - row offset)
@group(0) @binding(1) var<storage, read> ti: array<u32>;
// node record: 0 start, 1 max_scan, 2 win_size, 3 var_begin, 4 n_vars,
// 5 t_up (f32), 6 inv_div (f32), 7 bound (f32 bits), 8 tile_base,
// 9..17 win_lo (i32), 17..25 win_stride, 25 t_down (f32), 26 dsbc,
// 27 range_lo, 28 range_hi
@group(0) @binding(2) var<storage, read> nodes: array<u32>;
// var record: 0 row, 1 ev_begin, 2 ev_end, 3 vw (f32), 4 kind (0 categorical, 1 Lp),
// 5 p (f32, 1 or 2), 6 inv_scale (f32, 1/d_max)
@group(0) @binding(3) var<storage, read> vars: array<u32>;
// event record: value (code or f32 bits of value - offset), flat lag (i32), node weight (f32)
@group(0) @binding(4) var<storage, read> events: array<u32>;
@group(0) @binding(5) var<storage, read> live: array<u32>;
@group(0) @binding(6) var<storage, read_write> first_poss: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> min_hi: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> tile_min: array<u32>;
@group(0) @binding(9) var<storage, read_write> short_count: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> shortlist: array<u32>;
@group(0) @binding(11) var<storage, read_write> first_sure: array<atomic<u32>>;

var<workgroup> wg_poss: atomic<u32>;
var<workgroup> wg_sure: atomic<u32>;
var<workgroup> wg_hi: atomic<u32>;
var<workgroup> wg_lo: atomic<u32>;

// One weighted term |x|^p (p = 1 or 2) and its absolute error, for a = |x| with error ea.
fn power_term(a: f32, ea: f32, w: f32, p: f32) -> vec2<f32> {
    if (p == 1.0) {
        let t = w * a;
        return vec2<f32>(t, w * ea + 3.0 * U * t);
    }
    let t = w * a * a;
    return vec2<f32>(t, w * (2.0 * a + ea) * ea + 4.0 * U * t);
}

// Interval [lo, hi] around the exact distance of candidate `si` of node `job`.
fn bounds(job: u32, si: u32) -> vec2<f32> {
    let nb = job * NODE_STRIDE;
    let dim = params[0];
    let ti_size = params[1];
    var rem = (nodes[nb] + si) % nodes[nb + 2u];
    var base: i32 = 0;
    for (var a = 0u; a < dim; a = a + 1u) {
        let ws = nodes[nb + 17u + a];
        let local = rem / ws;
        rem = rem % ws;
        base = base + (bitcast<i32>(nodes[nb + 9u + a]) + i32(local)) * bitcast<i32>(params[8u + a]);
    }
    var tot_lo: f32 = 0.0;
    var tot_hi: f32 = 0.0;
    let vb = nodes[nb + 3u];
    let nv = nodes[nb + 4u];
    for (var v = 0u; v < nv; v = v + 1u) {
        let vr = (vb + v) * VAR_STRIDE;
        let row_off = vars[vr] * ti_size;
        let e0 = vars[vr + 1u];
        let e1 = vars[vr + 2u];
        let kind = vars[vr + 4u];
        let p = bitcast<f32>(vars[vr + 5u]);
        let inv_scale = bitcast<f32>(vars[vr + 6u]);
        let k = f32(e1 - e0);
        var lo_v: f32 = 0.0;
        var hi_v: f32 = 0.0;
        if (kind == 0u) {
            var dv: f32 = 0.0;
            for (var i = e0; i < e1; i = i + 1u) {
                let er = i * 3u;
                if (ti[row_off + u32(base + bitcast<i32>(events[er + 1u]))] != events[er]) {
                    dv = dv + bitcast<f32>(events[er + 2u]);
                }
            }
            let err = (2.0 * k + 4.0) * U * dv + TINY;
            lo_v = max(dv - err, 0.0);
            hi_v = dv + err;
        } else {
            var sum: f32 = 0.0;
            var e: f32 = 0.0;
            for (var i = e0; i < e1; i = i + 1u) {
                let er = i * 3u;
                let z = bitcast<f32>(events[er]);
                let y = bitcast<f32>(ti[row_off + u32(base + bitcast<i32>(events[er + 1u]))]);
                let a = abs(z - y) * inv_scale;
                let ea = 4.0 * U * (abs(z) + abs(y)) * inv_scale + 3.0 * U * a + TINY;
                let term = power_term(a, ea, bitcast<f32>(events[er + 2u]), p);
                sum = sum + term.x;
                e = e + term.y;
            }
            e = e + 2.0 * k * U * sum + k * TINY;
            let a = max(sum - e, 0.0);
            let b = sum + e;
            if (p == 1.0) {
                lo_v = a * (1.0 - 4.0 * U);
                hi_v = b * (1.0 + 4.0 * U);
            } else {
                lo_v = sqrt(a) * (1.0 - EPS_SQRT);
                hi_v = sqrt(b) * (1.0 + EPS_SQRT);
            }
        }
        let vw = bitcast<f32>(vars[vr + 3u]);
        tot_lo = tot_lo + vw * lo_v;
        tot_hi = tot_hi + vw * hi_v;
    }
    let inv_div = bitcast<f32>(nodes[nb + 6u]);
    let slack = (4.0 * f32(nv) + 8.0) * U;
    return vec2<f32>(tot_lo * inv_div * (1.0 - slack), tot_hi * inv_div * (1.0 + slack) + TINY);
}

fn possible(nb: u32, lo: f32) -> bool {
    if (nodes[nb + 26u] != 0u) {
        return lo <= 0.0;
    }
    return lo < bitcast<f32>(nodes[nb + 5u]);
}

fn sure(nb: u32, hi: f32) -> bool {
    return nodes[nb + 26u] == 0u && hi < bitcast<f32>(nodes[nb + 25u]);
}

@compute @workgroup_size(256)
fn pass1(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    if (li == 0u) {
        atomicStore(&wg_poss, NONE);
        atomicStore(&wg_sure, NONE);
        atomicStore(&wg_hi, INF_BITS);
        atomicStore(&wg_lo, INF_BITS);
    }
    workgroupBarrier();
    let job = live[params[5] + wg.y];
    let nb = job * NODE_STRIDE;
    let max_scan = min(nodes[nb + 1u], params[3]);
    let tile_start = params[2] + (params[4] + wg.x) * WG;
    let si = tile_start + li;
    if (si < max_scan) {
        let b = bounds(job, si);
        atomicMin(&wg_lo, bitcast<u32>(b.x));
        atomicMin(&wg_hi, bitcast<u32>(b.y));
        if (possible(nb, b.x)) {
            atomicMin(&wg_poss, si);
        }
        if (sure(nb, b.y)) {
            atomicMin(&wg_sure, si);
        }
    }
    workgroupBarrier();
    if (li == 0u && tile_start < max_scan) {
        tile_min[nodes[nb + 8u] + tile_start / WG] = atomicLoad(&wg_lo);
        atomicMin(&min_hi[job], atomicLoad(&wg_hi));
        let a = atomicLoad(&wg_poss);
        if (a != NONE) {
            atomicMin(&first_poss[job], a);
        }
        let s = atomicLoad(&wg_sure);
        if (s != NONE) {
            atomicMin(&first_sure[job], s);
        }
    }
}

@compute @workgroup_size(256)
fn collect(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let job = live[params[5] + wg.y];
    let nb = job * NODE_STRIDE;
    let mode = params[6];
    let tile_start = params[2] + (params[4] + wg.x) * WG;
    let si = tile_start + li;
    var lo_si = 0u;
    var hi_si = min(nodes[nb + 1u], params[3]);
    if (mode == 3u) {
        lo_si = nodes[nb + 27u];
        hi_si = min(hi_si, nodes[nb + 28u]);
    }
    if (si < lo_si || si >= hi_si) {
        return;
    }
    let bound = nodes[nb + 7u];
    if (mode == 2u && tile_min[nodes[nb + 8u] + tile_start / WG] > bound) {
        return;
    }
    let b = bounds(job, si);
    var keep = false;
    if (mode == 2u) {
        keep = bitcast<u32>(b.x) <= bound;
    } else {
        keep = possible(nb, b.x);
    }
    if (keep) {
        let slot = atomicAdd(&short_count[job], 1u);
        if (slot < SHORTLIST_CAP) {
            shortlist[job * SHORTLIST_CAP + slot] = si;
        }
    }
}
