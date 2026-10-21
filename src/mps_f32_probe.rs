//! EXPERIMENT (f32-vs-f64 statistics study, 2026-10): naive f32 port of mps::scan_node. Delete after the study.

use crate::mps::{METRIC_CATEGORICAL, METRIC_LP};
use crate::mps_engine::ScanArgs;
use crate::mps::candidate_distance;
use ndarray::{Array1, ArrayView1, ArrayView2};
use std::sync::{Mutex, OnceLock};

/// True when env `GSTOOLS_MPS_F32_ONLY` is exactly "1" (read once).
pub(crate) fn enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("GSTOOLS_MPS_F32_ONLY").map(|v| v == "1").unwrap_or(false))
}

/// True when env `GSTOOLS_MPS_F32_DIAG` is exactly "1" and the f32-only probe is off (read once).
pub(crate) fn diag_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        !enabled() && std::env::var("GSTOOLS_MPS_F32_DIAG").map(|v| v == "1").unwrap_or(false)
    })
}

#[derive(Default, Clone, Copy)]
struct ClassStat {
    n: u64,
    sum_gap: f64,
    max_gap: f64,
    zero_gap: u64,
}

impl ClassStat {
    fn add(&mut self, gap: f64) {
        self.n += 1;
        self.sum_gap += gap.abs();
        self.max_gap = self.max_gap.max(gap.abs());
        if gap == 0.0 {
            self.zero_gap += 1;
        }
    }
    fn json(&self) -> String {
        let mean = if self.n > 0 { self.sum_gap / self.n as f64 } else { 0.0 };
        format!(
            "{{\"n\":{},\"mean_gap\":{:e},\"max_gap\":{:e},\"zero_gap\":{}}}",
            self.n, mean, self.max_gap, self.zero_gap
        )
    }
}

#[derive(Default)]
pub(crate) struct DiagCounters {
    scans: u64,
    same: u64,
    over_accept: ClassStat,
    under_accept: ClassStat,
    best_differs: ClassStat,
    impossible: u64,
    none_mismatch: u64,
}

static DIAG: Mutex<DiagCounters> = Mutex::new(DiagCounters {
    scans: 0,
    same: 0,
    over_accept: ClassStat { n: 0, sum_gap: 0.0, max_gap: 0.0, zero_gap: 0 },
    under_accept: ClassStat { n: 0, sum_gap: 0.0, max_gap: 0.0, zero_gap: 0 },
    best_differs: ClassStat { n: 0, sum_gap: 0.0, max_gap: 0.0, zero_gap: 0 },
    impossible: 0,
    none_mismatch: 0,
});

fn exact_dist(args: &ScanArgs, ti: ArrayView2<'_, f64>, coords: &Array1<i64>, awt: f64) -> f64 {
    let base: i64 = coords.iter().zip(args.ti_strides.iter()).map(|(&c, &s)| c * s).sum();
    candidate_distance(
        base,
        ti,
        ArrayView1::from(&args.active_rows),
        ArrayView1::from(&args.event_offsets),
        ArrayView1::from(&args.de_sim),
        ArrayView1::from(&args.lag_flat),
        ArrayView1::from(&args.node_weights),
        ArrayView1::from(&args.variable_weights),
        ArrayView1::from(&args.metric_kinds),
        ArrayView1::from(&args.has_nan),
        ArrayView1::from(&args.d_max),
        ArrayView1::from(&args.p_norm),
        awt,
    )
}

/// Classify the f32 anchor `b` against the f64 anchor `a` using exact f64 distances; record into `DIAG`.
pub(crate) fn record_comparison(
    args: &ScanArgs,
    ti: ArrayView2<'_, f64>,
    a: &Option<Array1<i64>>,
    b: &Option<Array1<i64>>,
) {
    let mut d = DIAG.lock().unwrap();
    d.scans += 1;
    match (a, b) {
        (None, None) => d.same += 1,
        (Some(x), Some(y)) if x == y => d.same += 1,
        (Some(x), Some(y)) => {
            let awt: f64 = args.variable_weights.iter().sum();
            let da = exact_dist(args, ti, x, awt);
            let db = exact_dist(args, ti, y, awt);
            let accepts = |dist: f64| if args.threshold <= 0.0 { dist <= 0.0 } else { dist < args.threshold };
            let thr = if args.threshold <= 0.0 { 0.0 } else { args.threshold };
            match (accepts(da), accepts(db)) {
                (true, false) => d.over_accept.add(db - thr),
                (true, true) => d.under_accept.add(if args.threshold <= 0.0 { da } else { thr - da }),
                (false, false) => d.best_differs.add(db - da),
                (false, true) => d.impossible += 1,
            }
        }
        _ => d.none_mismatch += 1,
    }
}

/// Print one `F32DIAG` JSON line to stderr and reset the counters (no-op when disabled or empty).
pub(crate) fn report_diag() {
    if !diag_enabled() {
        return;
    }
    let mut d = DIAG.lock().unwrap();
    if d.scans == 0 {
        return;
    }
    eprintln!(
        "F32DIAG {{\"scans\":{},\"same\":{},\"over_accept\":{},\"under_accept\":{},\"best_differs\":{},\"best_gap_zero\":{},\"impossible\":{},\"none_mismatch\":{}}}",
        d.scans, d.same, d.over_accept.json(), d.under_accept.json(), d.best_differs.json(),
        d.best_differs.zero_gap, d.impossible, d.none_mismatch
    );
    *d = DiagCounters::default();
}

/// Naive all-f32 port of `mps::scan_node` (positions = None); exact f64 scan for unsupported metrics.
pub(crate) fn scan_f32(args: &ScanArgs, ti: ArrayView2<'_, f64>) -> Option<Array1<i64>> {
    let n_var = args.active_rows.len();
    let supported = (0..n_var).all(|v| match args.metric_kinds[v] {
        METRIC_CATEGORICAL => true,
        METRIC_LP => args.p_norm[v] == 1.0 || args.p_norm[v] == 2.0,
        _ => false,
    });
    if !supported {
        return args.scan_f64(ti);
    }

    let dim = args.win_lo.len();
    let win_size: usize = args.win_shape.iter().map(|&s| s as usize).product();
    let mut win_strides = vec![1_usize; dim];
    for axis in (0..dim - 1).rev() {
        win_strides[axis] = win_strides[axis + 1] * args.win_shape[axis + 1] as usize;
    }

    let de_sim: Vec<f32> = args.de_sim.iter().map(|&x| x as f32).collect();
    let node_weights: Vec<f32> = args.node_weights.iter().map(|&x| x as f32).collect();
    let variable_weights: Vec<f32> = args.variable_weights.iter().map(|&x| x as f32).collect();
    let d_max: Vec<f32> = args.d_max.iter().map(|&x| x as f32).collect();
    let threshold = args.threshold as f32;
    let dsbc = threshold <= 0.0;
    let mut active_weight_total = 0.0_f32;
    for &w in &variable_weights {
        active_weight_total += w;
    }

    let mut best_distance = f32::INFINITY;
    let mut best_coords: Option<Vec<i64>> = None;

    for scan_index in 0..args.max_scan {
        let position = (args.start + scan_index) % win_size;
        let mut coords = vec![0_i64; dim];
        let mut remainder = position;
        for axis in 0..dim {
            let local = remainder / win_strides[axis];
            coords[axis] = args.win_lo[axis] + local as i64;
            remainder %= win_strides[axis];
        }
        let base: i64 = coords.iter().zip(args.ti_strides.iter()).map(|(&c, &s)| c * s).sum();

        if args.check_centers
            && args.target_rows.iter().any(|&row| !ti[(row as usize, base as usize)].is_finite())
        {
            continue;
        }

        let mut distance = 0.0_f32;
        for v in 0..n_var {
            let start = args.event_offsets[v] as usize;
            let end = args.event_offsets[v + 1] as usize;
            let ti_row = args.active_rows[v] as usize;
            let masked = args.has_nan[v] != 0;
            let var_dist = if args.metric_kinds[v] == METRIC_CATEGORICAL {
                let mut mismatch = 0.0_f32;
                let mut weight_sum = 0.0_f32;
                for i in start..end {
                    let ti_val = ti[(ti_row, (base + args.lag_flat[i]) as usize)] as f32;
                    if masked && ti_val.is_nan() {
                        continue;
                    }
                    if de_sim[i] != ti_val {
                        mismatch += node_weights[i];
                    }
                    weight_sum += node_weights[i];
                }
                if masked {
                    if weight_sum > 0.0 {
                        mismatch / weight_sum
                    } else {
                        f32::INFINITY
                    }
                } else {
                    mismatch
                }
            } else {
                let p = args.p_norm[v];
                let mut aggregate = 0.0_f32;
                let mut weight_sum = 0.0_f32;
                for i in start..end {
                    let ti_val = ti[(ti_row, (base + args.lag_flat[i]) as usize)] as f32;
                    if masked && ti_val.is_nan() {
                        continue;
                    }
                    let w = node_weights[i];
                    let contribution = if p == 1.0 {
                        w * (de_sim[i] - ti_val).abs() / d_max[v]
                    } else {
                        let d = (de_sim[i] - ti_val) / d_max[v];
                        w * d * d
                    };
                    aggregate += contribution;
                    weight_sum += w;
                }
                let normalized = if masked {
                    if weight_sum <= 0.0 {
                        f32::INFINITY
                    } else {
                        aggregate / weight_sum
                    }
                } else {
                    aggregate
                };
                if p == 1.0 {
                    normalized
                } else {
                    normalized.sqrt()
                }
            };
            distance += variable_weights[v] * var_dist;
        }
        if active_weight_total > 0.0 && active_weight_total < 1.0 {
            distance /= active_weight_total;
        }

        if (dsbc && distance <= 0.0) || (!dsbc && distance < threshold) {
            return Some(Array1::from_vec(coords));
        }
        if distance < best_distance {
            best_distance = distance;
            best_coords = Some(coords);
        }
    }
    best_coords.map(Array1::from_vec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn jobs(shape: &[i64], metric: i64, p: f64, n_jobs: usize, seed: u64) -> (Array2<f64>, Vec<ScanArgs>) {
        let mut rng = Lcg(seed);
        let ti_size: usize = shape.iter().map(|&s| s as usize).product();
        let levels = 4;
        let ti = Array2::from_shape_fn((1, ti_size), |(_, flat)| ((flat / 3) % 7 + rng.below(2)) as f64 % levels as f64);
        let mut strides = vec![1_i64; shape.len()];
        for axis in (0..shape.len() - 1).rev() {
            strides[axis] = strides[axis + 1] * shape[axis + 1];
        }
        let r = 2_i64;
        let mut out = Vec::new();
        for job in 0..n_jobs {
            let win_shape: Vec<i64> = shape.iter().map(|&s| s - 2 * r).collect();
            let win_size: usize = win_shape.iter().map(|&s| s as usize).product();
            let k = 1 + rng.below(60);
            let lag_flat: Vec<i64> = (0..k).map(|_| strides.iter().map(|&s| (rng.below(5) as i64 - 2) * s).sum()).collect();
            let de_sim: Vec<f64> = (0..k).map(|_| rng.below(levels) as f64).collect();
            let thresholds = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3];
            out.push(ScanArgs {
                win_lo: shape.iter().map(|_| r).collect(),
                win_shape,
                start: rng.below(win_size),
                max_scan: 1 + rng.below(win_size),
                threshold: thresholds[job % thresholds.len()],
                ti_strides: strides.clone(),
                active_rows: vec![0],
                event_offsets: vec![0, k as i64],
                de_sim,
                lag_flat,
                node_weights: (0..k).map(|_| 1.0 / k as f64).collect(),
                variable_weights: vec![1.0],
                metric_kinds: vec![metric],
                has_nan: vec![0],
                d_max: vec![(levels - 1) as f64],
                p_norm: vec![p],
                target_rows: vec![0],
                check_centers: false,
            });
        }
        (ti, out)
    }

    fn compare(label: &str, metric: i64, p: f64, seed: u64) {
        let (ti, jobs) = jobs(&[60, 60], metric, p, 300, seed);
        let mut differ = 0;
        for args in &jobs {
            let a = args.scan_f64(ti.view());
            let b = scan_f32(args, ti.view());
            assert_eq!(a.is_some(), b.is_some());
            if a != b {
                differ += 1;
            }
        }
        println!("{label}: {differ} / {} anchors differ between scan_f32 and scan_f64", jobs.len());
    }

    fn diag_compare(label: &str, metric: i64, p: f64, seed: u64) {
        let (ti, jobs) = jobs(&[60, 60], metric, p, 300, seed);
        for args in &jobs {
            let a = args.scan_f64(ti.view());
            let b = scan_f32(args, ti.view());
            record_comparison(args, ti.view(), &a, &b);
        }
        let mut d = DIAG.lock().unwrap();
        println!(
            "{label}: scans={} same={} over={} under={} best={} impossible={} none_mismatch={}",
            d.scans, d.same, d.over_accept.json(), d.under_accept.json(), d.best_differs.json(),
            d.impossible, d.none_mismatch
        );
        assert_eq!(d.impossible, 0);
        *d = DiagCounters::default();
    }

    #[test]
    fn f32_diag_counters() {
        let _g = TEST_LOCK.lock().unwrap();
        diag_compare("categorical", METRIC_CATEGORICAL, 1.0, 11);
        diag_compare("L2", METRIC_LP, 2.0, 12);
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn f32_vs_f64_anchor_differences() {
        compare("categorical", METRIC_CATEGORICAL, 1.0, 11);
        compare("L2", METRIC_LP, 2.0, 12);
    }
}
