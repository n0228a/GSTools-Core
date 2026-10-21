//! Rust-owned Direct Sampling simulation engine.
//!
//! Python intentionally keeps path and random-number generation during the
//! migration. This module owns the per-node computation and a
//! deterministic level scheduler: neighbour selection, search-window
//! construction, candidate scanning, retrieval, variation adjustment, and SG
//! writes. Nodes in one dependency level are independent and may be evaluated
//! by one simulation-local Rayon pool; their results are committed in path
//! order after the level completes.

use crate::mps::scan_node;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3};
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
use rayon::{ThreadPool, ThreadPoolBuilder};

/// Result and scheduler diagnostics from one Rust-owned simulation.
pub struct SimulationOutput {
    /// Simulated variables as C-order rows, shape `(n_variables, sg_size)`.
    pub fields: Array2<f64>,
    /// Number of strict windows that required the established partial fallback.
    pub strict_fallback_count: usize,
    /// Number of deterministic dependency levels executed.
    pub level_count: usize,
    /// Largest number of mutually independent nodes in one level.
    pub max_ready_width: usize,
    /// Effective Rayon worker count after the measured small-path cutoff.
    pub used_threads: usize,
    /// Transformed event lags removed because multiple SG lags collapsed.
    pub collapsed_lag_count: usize,
}

#[derive(Clone)]
struct Neighbor {
    flat: usize,
    lag: Vec<i64>,
}

struct CachedNode {
    by_variable: Vec<Vec<Neighbor>>,
    level: usize,
}

struct Event {
    values: Vec<f64>,
    conditioned: Vec<bool>,
    lags: Vec<Vec<i64>>,
    lag_norms: Vec<f64>,
}

impl Event {
    fn len(&self) -> usize {
        self.values.len()
    }

    fn truncate(&mut self, keep: usize) {
        self.values.truncate(keep);
        self.conditioned.truncate(keep);
        self.lags.truncate(keep);
        self.lag_norms.truncate(keep);
    }
}

pub(crate) struct NodeResult {
    flat: usize,
    values: Vec<(usize, f64)>,
    strict_fallback_count: usize,
    collapsed_lag_count: usize,
}

type WindowBounds = Option<(Vec<i64>, Vec<i64>, usize)>;

fn c_strides(shape: ArrayView1<'_, i64>) -> Vec<i64> {
    let mut strides = vec![1_i64; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

fn flat_index(coords: &[i64], strides: &[i64]) -> usize {
    flat_index_iter(coords.iter().copied(), strides)
}

fn flat_index_iter(coords: impl Iterator<Item = i64>, strides: &[i64]) -> usize {
    coords
        .zip(strides.iter())
        .map(|(coordinate, &stride)| coordinate * stride)
        .sum::<i64>() as usize
}

#[allow(clippy::too_many_arguments)]
fn build_neighbor_cache(
    path: ArrayView2<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    offsets: ArrayView2<'_, i64>,
    conditioned: ArrayView2<'_, u8>,
    n_neighbors: ArrayView1<'_, i64>,
    max_radius: ArrayView1<'_, f64>,
    post_pass: bool,
) -> Vec<CachedNode> {
    let variable_count = conditioned.nrows();
    let sg_size = sim_shape.iter().product::<i64>() as usize;
    let strides = c_strides(sim_shape);
    let path_flat: Vec<usize> = path
        .rows()
        .into_iter()
        .map(|coords| flat_index_iter(coords.iter().copied(), &strides))
        .collect();

    let mut path_maps = vec![vec![-1_i64; sg_size]; variable_count];
    for variable in 0..variable_count {
        for (index, &flat) in path_flat.iter().enumerate() {
            path_maps[variable][flat] = index as i64;
        }
        for flat in 0..sg_size {
            if conditioned[(variable, flat)] != 0 {
                path_maps[variable][flat] = -1;
            }
        }
    }

    let mut levels = vec![0_usize; path.nrows()];
    // Post pass: level floor from earlier nodes that read this node's old value.
    let mut reader_level = vec![0_usize; path.nrows()];
    let mut cache = Vec::with_capacity(path.nrows());
    for node in 0..path.nrows() {
        let coords = path.row(node);
        let mut by_variable = Vec::with_capacity(variable_count);
        let mut level = reader_level[node];
        let mut later_readers: Vec<usize> = Vec::new();
        for variable in 0..variable_count {
            let radius_sq = if max_radius[variable].is_finite() {
                Some(max_radius[variable] * max_radius[variable])
            } else {
                None
            };
            let mut selected = Vec::with_capacity(n_neighbors[variable] as usize);
            for offset in offsets.rows() {
                let distance_sq: f64 = offset
                    .iter()
                    .map(|&component| (component * component) as f64)
                    .sum();
                if radius_sq.is_some_and(|limit| distance_sq > limit) {
                    break;
                }
                let mut candidate = Vec::with_capacity(sim_shape.len());
                let mut in_bounds = true;
                for axis in 0..sim_shape.len() {
                    let coordinate = coords[axis] + offset[axis];
                    if coordinate < 0 || coordinate >= sim_shape[axis] {
                        in_bounds = false;
                        break;
                    }
                    candidate.push(coordinate);
                }
                if !in_bounds {
                    continue;
                }
                let flat = flat_index(&candidate, &strides);
                let dependency = path_maps[variable][flat];
                if post_pass || dependency == -1 || dependency < node as i64 {
                    if dependency >= 0 && dependency < node as i64 {
                        level = level.max(levels[dependency as usize] + 1);
                    } else if post_pass && dependency > node as i64 {
                        later_readers.push(dependency as usize);
                    }
                    selected.push(Neighbor {
                        flat,
                        lag: offset.to_vec(),
                    });
                    if selected.len() == n_neighbors[variable] as usize {
                        break;
                    }
                }
            }
            by_variable.push(selected);
        }
        levels[node] = level;
        for dependency in later_readers {
            reader_level[dependency] = reader_level[dependency].max(level + 1);
        }
        cache.push(CachedNode { by_variable, level });
    }
    cache
}

fn compute_node_weights(
    lag_norms: &[f64],
    conditioned: &[bool],
    distance_power: f64,
    cond_weight: f64,
) -> Vec<f64> {
    let mut weights = vec![1.0_f64; lag_norms.len()];
    if distance_power != 0.0 {
        for (weight, &norm) in weights.iter_mut().zip(lag_norms.iter()) {
            if norm != 0.0 {
                *weight = norm.powf(-distance_power);
            }
        }
    }
    for (weight, &is_conditioned) in weights.iter_mut().zip(conditioned.iter()) {
        if is_conditioned {
            *weight *= cond_weight;
        }
    }
    let total: f64 = weights.iter().sum();
    if total == 0.0 {
        weights.fill(0.0);
    } else if !total.is_finite() {
        let uniform = 1.0 / weights.len() as f64;
        weights.fill(uniform);
    } else {
        for weight in &mut weights {
            *weight /= total;
        }
    }
    weights
}

fn bounds_for_prefix(
    lags: &[Vec<i64>],
    keep: usize,
    ti_shape: ArrayView1<'_, i64>,
) -> Option<(Vec<i64>, Vec<i64>)> {
    let dim = ti_shape.len();
    let nonzero: Vec<&Vec<i64>> = lags[..keep]
        .iter()
        .filter(|lag| lag.iter().any(|&component| component != 0))
        .collect();
    if nonzero.is_empty() {
        return Some((
            vec![0_i64; dim],
            ti_shape.iter().map(|&size| size - 1).collect(),
        ));
    }
    let mut lo = vec![0_i64; dim];
    let mut hi: Vec<i64> = ti_shape.iter().map(|&size| size - 1).collect();
    for axis in 0..dim {
        let min_lag = nonzero.iter().map(|lag| lag[axis]).min().unwrap_or(0);
        let max_lag = nonzero.iter().map(|lag| lag[axis]).max().unwrap_or(0);
        lo[axis] = 0_i64.max(-min_lag);
        hi[axis] = (ti_shape[axis] - 1).min(ti_shape[axis] - 1 - max_lag);
    }
    lo.iter()
        .zip(hi.iter())
        .all(|(&lower, &upper)| lower <= upper)
        .then_some((lo, hi))
}

fn window_bounds(
    lags: &[Vec<i64>],
    ti_shape: ArrayView1<'_, i64>,
    partial_boundary: bool,
) -> (WindowBounds, bool) {
    if let Some((lo, hi)) = bounds_for_prefix(lags, lags.len(), ti_shape) {
        return (Some((lo, hi, lags.len())), false);
    }
    let strict_fallback = !partial_boundary;
    for keep in (1..lags.len()).rev() {
        if let Some((lo, hi)) = bounds_for_prefix(lags, keep, ti_shape) {
            return (Some((lo, hi, keep)), strict_fallback);
        }
    }
    (None, strict_fallback)
}

fn transform_and_reduce_event(
    event: &mut Event,
    matrix: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
) -> usize {
    let mut transformed = Vec::with_capacity(event.len());
    for lag in &event.lags {
        let mut mapped = vec![0_i64; lag.len()];
        for output_axis in 0..lag.len() {
            let value: f64 = (0..lag.len())
                .map(|input_axis| lag[input_axis] as f64 * matrix[(output_axis, input_axis)])
                .sum();
            mapped[output_axis] = value.round_ties_even() as i64;
        }
        transformed.push(mapped);
    }

    let mut keep = Vec::with_capacity(transformed.len());
    for index in 0..transformed.len() {
        if !keep
            .iter()
            .any(|&prior| transformed[prior] == transformed[index])
        {
            keep.push(index);
        }
    }
    let collapsed = transformed.len() - keep.len();
    if collapsed > 0 {
        event.values = keep.iter().map(|&index| event.values[index]).collect();
        event.conditioned = keep.iter().map(|&index| event.conditioned[index]).collect();
        event.lag_norms = keep.iter().map(|&index| event.lag_norms[index]).collect();
        transformed = keep
            .iter()
            .map(|&index| transformed[index].clone())
            .collect();
    }
    event.lags = transformed;

    loop {
        let nonzero: Vec<usize> = event
            .lags
            .iter()
            .enumerate()
            .filter_map(|(index, lag)| lag.iter().any(|&component| component != 0).then_some(index))
            .collect();
        if nonzero.is_empty() {
            break;
        }
        let mut over = vec![0_i64; ti_shape.len()];
        for axis in 0..ti_shape.len() {
            let min_lag = nonzero
                .iter()
                .map(|&index| event.lags[index][axis])
                .min()
                .unwrap_or(0)
                .min(0);
            let max_lag = nonzero
                .iter()
                .map(|&index| event.lags[index][axis])
                .max()
                .unwrap_or(0)
                .max(0);
            over[axis] = max_lag - min_lag - (ti_shape[axis] - 1);
        }
        if over.iter().all(|&amount| amount <= 0) {
            break;
        }
        let axis = over
            .iter()
            .enumerate()
            .max_by_key(|&(index, &amount)| (amount, std::cmp::Reverse(index)))
            .map(|(index, _)| index)
            .unwrap_or(0);
        let drop = nonzero
            .iter()
            .copied()
            .max_by_key(|&index| (event.lags[index][axis].abs(), std::cmp::Reverse(index)))
            .unwrap_or(0);
        event.values.remove(drop);
        event.conditioned.remove(drop);
        event.lags.remove(drop);
        event.lag_norms.remove(drop);
    }
    collapsed
}

fn nanmean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for value in values {
        if !value.is_nan() {
            sum += value;
            count += 1;
        }
    }
    (count > 0).then_some(sum / count as f64)
}

fn fallback_flat(
    node: usize,
    u_fallback: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    ti_strides: &[i64],
    finite_all: &[usize],
    ti_has_nan: bool,
) -> usize {
    if ti_has_nan {
        let index = (u_fallback[(node, 0)] * finite_all.len() as f64) as usize;
        finite_all[index]
    } else {
        let coords: Vec<i64> = (0..ti_shape.len())
            .map(|axis| (u_fallback[(node, axis)] * ti_shape[axis] as f64) as i64)
            .collect();
        flat_index(&coords, ti_strides)
    }
}

#[allow(clippy::too_many_arguments)]
fn fallback_result(
    node: usize,
    node_flat: usize,
    targets: &[usize],
    ti: ArrayView2<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    ti_strides: &[i64],
    finite_all: &[usize],
    ti_has_nan: bool,
    strict_fallback_count: usize,
) -> NodeResult {
    let source = fallback_flat(
        node, u_fallback, ti_shape, ti_strides, finite_all, ti_has_nan,
    );
    NodeResult {
        flat: node_flat,
        values: targets
            .iter()
            .map(|&variable| (variable, ti[(variable, source)]))
            .collect(),
        strict_fallback_count,
        collapsed_lag_count: 0,
    }
}

/// Exact arguments of one `scan_node` call (owned).
pub(crate) struct ScanArgs {
    pub win_lo: Vec<i64>,
    pub win_shape: Vec<i64>,
    pub start: usize,
    pub max_scan: usize,
    pub threshold: f64,
    pub ti_strides: Vec<i64>,
    pub active_rows: Vec<i64>,
    pub event_offsets: Vec<i64>,
    pub de_sim: Vec<f64>,
    pub lag_flat: Vec<i64>,
    pub node_weights: Vec<f64>,
    pub variable_weights: Vec<f64>,
    pub metric_kinds: Vec<i64>,
    pub has_nan: Vec<u8>,
    pub d_max: Vec<f64>,
    pub p_norm: Vec<f64>,
    pub target_rows: Vec<i64>,
    pub check_centers: bool,
}

impl ScanArgs {
    /// Run the CPU scan (EXPERIMENT: f32 probe when `GSTOOLS_MPS_F32_ONLY=1`).
    pub(crate) fn scan_cpu(&self, ti: ArrayView2<'_, f64>) -> Option<Array1<i64>> {
        if crate::mps_f32_probe::enabled() {
            crate::mps_f32_probe::scan_f32(self, ti)
        } else if crate::mps_f32_probe::diag_enabled() {
            let exact = self.scan_f64(ti);
            let approx = crate::mps_f32_probe::scan_f32(self, ti);
            crate::mps_f32_probe::record_comparison(self, ti, &exact, &approx);
            exact
        } else {
            self.scan_f64(ti)
        }
    }

    /// Run the exact f64 `scan_node` on these arguments.
    pub(crate) fn scan_f64(&self, ti: ArrayView2<'_, f64>) -> Option<Array1<i64>> {
        scan_node(
            ArrayView1::from(&self.win_lo[..]),
            ArrayView1::from(&self.win_shape[..]),
            self.start,
            self.max_scan,
            self.threshold,
            None,
            ti,
            ArrayView1::from(&self.ti_strides[..]),
            ArrayView1::from(&self.active_rows[..]),
            ArrayView1::from(&self.event_offsets[..]),
            ArrayView1::from(&self.de_sim[..]),
            ArrayView1::from(&self.lag_flat[..]),
            ArrayView1::from(&self.node_weights[..]),
            ArrayView1::from(&self.variable_weights[..]),
            ArrayView1::from(&self.metric_kinds[..]),
            ArrayView1::from(&self.has_nan[..]),
            ArrayView1::from(&self.d_max[..]),
            ArrayView1::from(&self.p_norm[..]),
            ArrayView1::from(&self.target_rows[..]),
            self.check_centers,
        )
    }
}

/// A node that still needs its TI scan; `args` is what `scan_node` receives.
pub(crate) struct ScanJob {
    pub args: ScanArgs,
    node_flat: usize,
    targets: Vec<usize>,
    events: Vec<Event>,
    strict_fallback_count: usize,
    collapsed_lag_count: usize,
}

/// Either a finished node or one that needs its TI scan.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Prepared {
    Done(NodeResult),
    Scan(ScanJob),
}

#[allow(clippy::too_many_arguments)]
fn prepare_node(
    node: usize,
    cached: &CachedNode,
    fields: ArrayView2<'_, f64>,
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    path: ArrayView2<'_, i64>,
    lag_matrices: ArrayView3<'_, f64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    threshold: f64,
    scan_fraction: f64,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    partial_boundary: bool,
    finite_all: &[usize],
    ti_has_nan: bool,
    post_pass: bool,
) -> Prepared {
    let ti_strides = c_strides(ti_shape);
    let sim_strides = c_strides(sim_shape);
    let node_coords = path.row(node);
    let node_flat = flat_index_iter(node_coords.iter().copied(), &sim_strides);
    let targets: Vec<usize> = (0..fields.nrows())
        .filter(|&variable| {
            fields[(variable, node_flat)].is_nan()
                || (post_pass && conditioned[(variable, node_flat)] == 0)
        })
        .collect();

    let mut events = Vec::with_capacity(fields.nrows());
    let mut collapsed_lag_count = 0_usize;
    for variable in 0..fields.nrows() {
        let collocated = !fields[(variable, node_flat)].is_nan()
            && (!post_pass || conditioned[(variable, node_flat)] != 0);
        let capacity = cached.by_variable[variable].len() + usize::from(collocated);
        let mut event = Event {
            values: Vec::with_capacity(capacity),
            conditioned: Vec::with_capacity(capacity),
            lags: Vec::with_capacity(capacity),
            lag_norms: Vec::with_capacity(capacity),
        };
        if collocated {
            event.values.push(fields[(variable, node_flat)]);
            event
                .conditioned
                .push(conditioned[(variable, node_flat)] != 0);
            event.lags.push(vec![0_i64; sim_shape.len()]);
            event.lag_norms.push(0.0);
        }
        for neighbor in &cached.by_variable[variable] {
            event.values.push(fields[(variable, neighbor.flat)]);
            event
                .conditioned
                .push(conditioned[(variable, neighbor.flat)] != 0);
            event.lags.push(neighbor.lag.clone());
            event.lag_norms.push(
                neighbor
                    .lag
                    .iter()
                    .map(|&component| (component * component) as f64)
                    .sum::<f64>()
                    .sqrt(),
            );
        }
        if !lag_matrices.is_empty() {
            collapsed_lag_count += transform_and_reduce_event(
                &mut event,
                lag_matrices.slice(ndarray::s![node, .., ..]),
                ti_shape,
            );
        }
        events.push(event);
    }

    if events.iter().all(|event| event.len() == 0) {
        let mut result = fallback_result(
            node,
            node_flat,
            &targets,
            ti,
            u_fallback,
            ti_shape,
            &ti_strides,
            finite_all,
            ti_has_nan,
            0,
        );
        result.collapsed_lag_count = collapsed_lag_count;
        return Prepared::Done(result);
    }

    let mut win_lo = vec![0_i64; ti_shape.len()];
    let mut win_hi: Vec<i64> = ti_shape.iter().map(|&size| size - 1).collect();
    let mut strict_fallback_count = 0_usize;
    for event in &mut events {
        let (bounds, strict_fallback) = window_bounds(&event.lags, ti_shape, partial_boundary);
        if strict_fallback {
            strict_fallback_count += 1;
        }
        let Some((lo, hi, keep)) = bounds else {
            let mut result = fallback_result(
                node,
                node_flat,
                &targets,
                ti,
                u_fallback,
                ti_shape,
                &ti_strides,
                finite_all,
                ti_has_nan,
                strict_fallback_count,
            );
            result.collapsed_lag_count = collapsed_lag_count;
            return Prepared::Done(result);
        };
        event.truncate(keep);
        for axis in 0..ti_shape.len() {
            win_lo[axis] = win_lo[axis].max(lo[axis]);
            win_hi[axis] = win_hi[axis].min(hi[axis]);
        }
    }
    if win_lo.iter().zip(win_hi.iter()).any(|(&lo, &hi)| lo > hi) {
        let mut result = fallback_result(
            node,
            node_flat,
            &targets,
            ti,
            u_fallback,
            ti_shape,
            &ti_strides,
            finite_all,
            ti_has_nan,
            strict_fallback_count,
        );
        result.collapsed_lag_count = collapsed_lag_count;
        return Prepared::Done(result);
    }

    let active: Vec<usize> = (0..events.len())
        .filter(|&variable| events[variable].len() > 0)
        .collect();
    let mut event_offsets = Vec::with_capacity(active.len() + 1);
    let mut de_sim = Vec::new();
    let mut lag_flat = Vec::new();
    let mut node_weights = Vec::new();
    event_offsets.push(0_i64);
    for &variable in &active {
        let event = &events[variable];
        de_sim.extend_from_slice(&event.values);
        lag_flat.extend(event.lags.iter().map(|lag| {
            lag.iter()
                .zip(ti_strides.iter())
                .map(|(&component, &stride)| component * stride)
                .sum::<i64>()
        }));
        node_weights.extend(compute_node_weights(
            &event.lag_norms,
            &event.conditioned,
            distance_power[variable],
            cond_weight[variable],
        ));
        event_offsets.push(de_sim.len() as i64);
    }

    let win_shape: Vec<i64> = win_lo
        .iter()
        .zip(win_hi.iter())
        .map(|(&lo, &hi)| hi - lo + 1)
        .collect();
    let win_size = win_shape.iter().product::<i64>() as usize;
    let ti_size = ti_shape.iter().product::<i64>() as usize;
    let max_scan = 1_usize.max(win_size.min((scan_fraction * ti_size as f64) as usize));
    let start = (u_start[node] * win_size as f64) as usize;

    let active_rows: Vec<i64> = active.iter().map(|&value| value as i64).collect();
    let active_variable_weights: Vec<f64> =
        active.iter().map(|&value| variable_weights[value]).collect();
    let active_metrics: Vec<i64> = active.iter().map(|&value| metric_kinds[value]).collect();
    let active_has_nan: Vec<u8> = active.iter().map(|&value| has_nan[value]).collect();
    let active_d_max: Vec<f64> = active.iter().map(|&value| d_max[value]).collect();
    let active_p_norm: Vec<f64> = active.iter().map(|&value| p_norm[value]).collect();
    let target_rows: Vec<i64> = targets.iter().map(|&value| value as i64).collect();

    Prepared::Scan(ScanJob {
        args: ScanArgs {
            win_lo,
            win_shape,
            start,
            max_scan,
            threshold,
            ti_strides,
            active_rows,
            event_offsets,
            de_sim,
            lag_flat,
            node_weights,
            variable_weights: active_variable_weights,
            metric_kinds: active_metrics,
            has_nan: active_has_nan,
            d_max: active_d_max,
            p_norm: active_p_norm,
            target_rows,
            check_centers: ti_has_nan,
        },
        node_flat,
        targets,
        events,
        strict_fallback_count,
        collapsed_lag_count,
    })
}

/// Retrieve the simulated values of a scanned node from its TI anchor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_node(
    job: ScanJob,
    anchor: Option<Array1<i64>>,
    node: usize,
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    u_fallback: ArrayView2<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    finite_all: &[usize],
    ti_has_nan: bool,
) -> NodeResult {
    let ScanJob {
        args,
        node_flat,
        targets,
        events,
        strict_fallback_count,
        collapsed_lag_count,
    } = job;
    let ti_strides = args.ti_strides;
    let Some(anchor) = anchor else {
        let mut result = fallback_result(
            node,
            node_flat,
            &targets,
            ti,
            u_fallback,
            ti_shape,
            &ti_strides,
            finite_all,
            ti_has_nan,
            strict_fallback_count,
        );
        result.collapsed_lag_count = collapsed_lag_count;
        return result;
    };
    let anchor_flat = flat_index(anchor.as_slice().expect("contiguous anchor"), &ti_strides);

    let values = targets
        .iter()
        .map(|&variable| {
            let center = ti[(variable, anchor_flat)];
            if metric_kinds[variable] != 2 || events[variable].len() == 0 {
                return (variable, center);
            }
            let ti_event = events[variable].lags.iter().map(|lag| {
                let lag_flat: i64 = lag
                    .iter()
                    .zip(ti_strides.iter())
                    .map(|(&component, &stride)| component * stride)
                    .sum();
                ti[(variable, (anchor_flat as i64 + lag_flat) as usize)]
            });
            let ti_values: Vec<f64> = ti_event.collect();
            let ti_mean = if ti_values.iter().any(|value| value.is_finite()) {
                nanmean(ti_values.iter().copied()).unwrap_or(0.0)
            } else {
                0.0
            };
            let sim_mean = nanmean(events[variable].values.iter().copied()).unwrap_or(0.0);
            (variable, center - ti_mean + sim_mean)
        })
        .collect();

    NodeResult {
        flat: node_flat,
        values,
        strict_fallback_count,
        collapsed_lag_count,
    }
}


#[allow(clippy::too_many_arguments)]
fn simulate_node(
    node: usize,
    cached: &CachedNode,
    fields: ArrayView2<'_, f64>,
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    path: ArrayView2<'_, i64>,
    lag_matrices: ArrayView3<'_, f64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    threshold: f64,
    scan_fraction: f64,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    partial_boundary: bool,
    finite_all: &[usize],
    ti_has_nan: bool,
    post_pass: bool,
) -> NodeResult {
    match prepare_node(
        node,
        cached,
        fields,
        ti,
        ti_shape,
        sim_shape,
        path,
        lag_matrices,
        u_start,
        u_fallback,
        conditioned,
        variable_weights,
        metric_kinds,
        has_nan,
        d_max,
        p_norm,
        threshold,
        scan_fraction,
        distance_power,
        cond_weight,
        partial_boundary,
        finite_all,
        ti_has_nan,
        post_pass,
    ) {
        Prepared::Done(result) => result,
        Prepared::Scan(job) => {
            let anchor = job.args.scan_cpu(ti);
            finish_node(
                job,
                anchor,
                node,
                ti,
                ti_shape,
                u_fallback,
                metric_kinds,
                finite_all,
                ti_has_nan,
            )
        }
    }
}

/// Compute every node of one dependency level (in `ready` order).
#[allow(clippy::too_many_arguments)]
fn run_level(
    ready: &[usize],
    cache: &[CachedNode],
    fields: ArrayView2<'_, f64>,
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    path: ArrayView2<'_, i64>,
    lag_matrices: ArrayView3<'_, f64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    threshold: f64,
    scan_fraction: f64,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    partial_boundary: bool,
    finite_all: &[usize],
    ti_has_nan: bool,
    post_pass: bool,
    pool: Option<&ThreadPool>,
) -> Vec<NodeResult> {
    let calculate = |node: &usize| {
        simulate_node(
            *node,
            &cache[*node],
            fields,
            ti,
            ti_shape,
            sim_shape,
            path,
            lag_matrices,
            u_start,
            u_fallback,
            conditioned,
            variable_weights,
            metric_kinds,
            has_nan,
            d_max,
            p_norm,
            threshold,
            scan_fraction,
            distance_power,
            cond_weight,
            partial_boundary,
            finite_all,
            ti_has_nan,
            post_pass,
        )
    };
    if let Some(pool) = pool {
        pool.install(|| ready.par_iter().map(calculate).collect())
    } else {
        ready.iter().map(calculate).collect()
    }
}

/// [`run_level`] with the TI scans of large levels batched on the GPU.
///
/// Prepare and finish are unchanged (Rayon); only eligible scans of a level with
/// enough scan work go through [`crate::mps_gpu::GpuScanner::scan_batch`], whose
/// anchors equal `scan_cpu`. Results stay in `ready` order.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn run_level_gpu(
    ready: &[usize],
    cache: &[CachedNode],
    fields: ArrayView2<'_, f64>,
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    path: ArrayView2<'_, i64>,
    lag_matrices: ArrayView3<'_, f64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    threshold: f64,
    scan_fraction: f64,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    partial_boundary: bool,
    finite_all: &[usize],
    ti_has_nan: bool,
    post_pass: bool,
    pool: Option<&ThreadPool>,
    scanner: &mut crate::mps_gpu::GpuScanner,
    min_work: f64,
) -> Vec<NodeResult> {
    use rayon::prelude::IntoParallelIterator;
    let prepare = |node: &usize| {
        prepare_node(
            *node,
            &cache[*node],
            fields,
            ti,
            ti_shape,
            sim_shape,
            path,
            lag_matrices,
            u_start,
            u_fallback,
            conditioned,
            variable_weights,
            metric_kinds,
            has_nan,
            d_max,
            p_norm,
            threshold,
            scan_fraction,
            distance_power,
            cond_weight,
            partial_boundary,
            finite_all,
            ti_has_nan,
            post_pass,
        )
    };
    let prepared: Vec<Prepared> = match pool {
        Some(pool) => pool.install(|| ready.par_iter().map(prepare).collect()),
        None => ready.iter().map(prepare).collect(),
    };

    let eligible: Vec<usize> = prepared
        .iter()
        .enumerate()
        .filter_map(|(index, item)| match item {
            Prepared::Scan(job) if scanner.eligible(&job.args) => Some(index),
            _ => None,
        })
        .collect();
    let scan_args = |index: usize| match &prepared[index] {
        Prepared::Scan(job) => &job.args,
        Prepared::Done(_) => unreachable!("only scan jobs are indexed"),
    };
    let work: f64 = eligible
        .iter()
        .map(|&index| (scan_args(index).max_scan * scan_args(index).de_sim.len()) as f64)
        .sum();
    let mut anchors: Vec<Option<Option<Array1<i64>>>> = vec![None; prepared.len()];
    if work >= min_work {
        let jobs: Vec<&ScanArgs> = eligible.iter().map(|&index| scan_args(index)).collect();
        for (index, anchor) in eligible.iter().zip(scanner.scan_batch(&jobs, ti)) {
            anchors[*index] = Some(anchor);
        }
    }
    let cpu: Vec<usize> = prepared
        .iter()
        .enumerate()
        .filter_map(|(index, item)| match item {
            Prepared::Scan(_) if anchors[index].is_none() => Some(index),
            _ => None,
        })
        .collect();
    let cpu_anchors: Vec<Option<Array1<i64>>> = match pool {
        Some(pool) => pool.install(|| cpu.par_iter().map(|&index| scan_args(index).scan_cpu(ti)).collect()),
        None => cpu.iter().map(|&index| scan_args(index).scan_cpu(ti)).collect(),
    };
    for (index, anchor) in cpu.into_iter().zip(cpu_anchors) {
        anchors[index] = Some(anchor);
    }

    let finish = |(node, item, anchor): (usize, Prepared, Option<Option<Array1<i64>>>)| match item {
        Prepared::Done(result) => result,
        Prepared::Scan(job) => finish_node(
            job,
            anchor.expect("every scan job has an anchor"),
            node,
            ti,
            ti_shape,
            u_fallback,
            metric_kinds,
            finite_all,
            ti_has_nan,
        ),
    };
    let items: Vec<_> = ready
        .iter()
        .copied()
        .zip(prepared)
        .zip(anchors)
        .map(|((node, item), anchor)| (node, item, anchor))
        .collect();
    match pool {
        Some(pool) => pool.install(|| items.into_par_iter().map(finish).collect()),
        None => items.into_iter().map(finish).collect(),
    }
}

/// Run one complete MPS simulation with a deterministic scheduler.
///
/// Python supplies the simulation path and per-node random values so seeded
/// behavior remains stable during migration. Rust owns all per-node work. The
/// path-derived neighbour graph is converted to fixed dependency levels;
/// nodes inside one level are independent, calculated in parallel, and then
/// committed in path order. Candidate/lag reductions remain sequential.
///
/// `max_radius` uses `NaN` to represent Python's `None`. `metric_kinds` uses
/// `0` for categorical, `1` for continuous Lp, and `2` for variation.
/// `partial_boundary == false` means strict mode with the established partial
/// fallback when the complete event cannot fit.
///
/// # Arguments
///
/// * `ti` – Float64 TI rows, shape `(n_variables, ti_size)`.
/// * `ti_shape` – Shared TI shape.
/// * `initial_fields` – Initial SG rows with unknown cells as `NaN`.
/// * `conditioned` – Conditioning mask, shape matching `initial_fields`.
/// * `sim_shape` – Shared SG shape.
/// * `path` – Pre-generated unknown-node path, shape `(n_nodes, dim)`.
/// * `lag_matrices` – Optional per-node SG-to-TI matrices, shape `(n_nodes, dim, dim)`;
///   an empty first axis selects the stationary identity path.
/// * `u_start` – Per-node scan-start uniforms.
/// * `u_fallback` – Per-node fallback uniforms, shape `(n_nodes, dim)`.
/// * `offsets` – Canonically ordered nonzero SG offsets.
/// * `n_neighbors` – Maximum event size per variable.
/// * `max_radius` – Radius per variable (`NaN` means unlimited).
/// * `variable_weights` – Normalized multivariate weights.
/// * `metric_kinds` – Distance kind per variable.
/// * `has_nan` – Per-variable masked-distance flags.
/// * `d_max` – Continuous normalization ranges.
/// * `p_norm` – Lp or variation exponent per variable.
/// * `threshold` – DSBC when nonpositive; strict DS threshold otherwise.
/// * `scan_fraction` – Fraction of full TI examined per node.
/// * `distance_power` – Per-variable spatial event-weight exponents.
/// * `cond_weight` – Per-variable conditioning-event weight multipliers.
/// * `partial_boundary` – Select partial instead of strict-first geometry.
/// * `num_threads` – Size of the one simulation-local Rayon pool.
/// * `post_pass` – Post-processing round: every in-bounds cell is a neighbour
///   and non-conditioned values at each node are erased and re-simulated.
///
/// # Returns
///
/// Simulated fields plus deterministic scheduler diagnostics, or an error for
/// inconsistent internal inputs or a generated `NaN` value.
#[allow(clippy::too_many_arguments)]
pub fn simulate_engine(
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    initial_fields: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    sim_shape: ArrayView1<'_, i64>,
    path: ArrayView2<'_, i64>,
    lag_matrices: ArrayView3<'_, f64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    offsets: ArrayView2<'_, i64>,
    n_neighbors: ArrayView1<'_, i64>,
    max_radius: ArrayView1<'_, f64>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    threshold: f64,
    scan_fraction: f64,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    partial_boundary: bool,
    num_threads: usize,
    post_pass: bool,
) -> Result<SimulationOutput, String> {
    let variable_count = ti.nrows();
    let ti_size = ti_shape.iter().product::<i64>() as usize;
    let sg_size = sim_shape.iter().product::<i64>() as usize;
    if variable_count == 0
        || ti.ncols() != ti_size
        || initial_fields.dim() != (variable_count, sg_size)
        || conditioned.dim() != initial_fields.dim()
        || path.ncols() != sim_shape.len()
        || (!lag_matrices.is_empty()
            && lag_matrices.dim() != (path.nrows(), sim_shape.len(), sim_shape.len()))
        || u_start.len() != path.nrows()
        || u_fallback.dim() != (path.nrows(), sim_shape.len())
        || offsets.ncols() != sim_shape.len()
        || n_neighbors.len() != variable_count
        || max_radius.len() != variable_count
        || variable_weights.len() != variable_count
        || metric_kinds.len() != variable_count
        || has_nan.len() != variable_count
        || d_max.len() != variable_count
        || p_norm.len() != variable_count
        || distance_power.len() != variable_count
        || cond_weight.len() != variable_count
    {
        return Err("inconsistent MPS simulation-engine array shapes".to_owned());
    }

    let ti_has_nan = ti.iter().any(|value| value.is_nan());
    let finite_all: Vec<usize> = (0..ti_size)
        .filter(|&flat| (0..variable_count).all(|variable| !ti[(variable, flat)].is_nan()))
        .collect();
    if ti_has_nan && finite_all.is_empty() {
        return Err("training image has no jointly defined cell".to_owned());
    }

    let cache = build_neighbor_cache(
        path,
        sim_shape,
        offsets,
        conditioned,
        n_neighbors,
        max_radius,
        post_pass,
    );
    let level_count = cache
        .iter()
        .map(|node| node.level)
        .max()
        .map_or(0, |level| level + 1);
    let mut levels = vec![Vec::new(); level_count];
    for (node, cached) in cache.iter().enumerate() {
        levels[cached.level].push(node);
    }
    let max_ready_width = levels.iter().map(Vec::len).max().unwrap_or(0);
    // Building/waking a pool regressed the measured 256-node small case. Keep
    // paths below 512 nodes serial; larger representative 2-D/3-D paths passed
    // the Action Plan 7 continuation gate.
    let used_threads = if num_threads > 1 && path.nrows() >= 512 {
        num_threads
    } else {
        1
    };
    let pool: Option<ThreadPool> = if used_threads > 1 {
        Some(
            ThreadPoolBuilder::new()
                .num_threads(used_threads)
                .build()
                .map_err(|error| format!("could not build MPS Rayon pool: {error}"))?,
        )
    } else {
        None
    };

    let mut fields = initial_fields.to_owned();
    let mut strict_fallback_count = 0_usize;
    let mut collapsed_lag_count = 0_usize;
    #[cfg(feature = "gpu")]
    let mut gpu = crate::mps_gpu::GpuScanner::from_env(ti, ti_shape, metric_kinds);
    #[cfg(feature = "gpu")]
    let gpu_min_work = crate::mps_gpu::min_level_work();
    for ready in &levels {
        #[cfg(feature = "gpu")]
        if let Some(scanner) = gpu.as_mut() {
            let results = run_level_gpu(
                ready,
                &cache,
                fields.view(),
                ti,
                ti_shape,
                sim_shape,
                path,
                lag_matrices,
                u_start,
                u_fallback,
                conditioned,
                variable_weights,
                metric_kinds,
                has_nan,
                d_max,
                p_norm,
                threshold,
                scan_fraction,
                distance_power,
                cond_weight,
                partial_boundary,
                &finite_all,
                ti_has_nan,
                post_pass,
                pool.as_ref(),
                scanner,
                gpu_min_work,
            );
            for result in results {
                strict_fallback_count += result.strict_fallback_count;
                collapsed_lag_count += result.collapsed_lag_count;
                for (variable, value) in result.values {
                    if value.is_nan() {
                        return Err(format!(
                            "simulation produced NaN for variable {variable} at flat node {}",
                            result.flat
                        ));
                    }
                    fields[(variable, result.flat)] = value;
                }
            }
            continue;
        }
        let results = run_level(
            ready,
            &cache,
            fields.view(),
            ti,
            ti_shape,
            sim_shape,
            path,
            lag_matrices,
            u_start,
            u_fallback,
            conditioned,
            variable_weights,
            metric_kinds,
            has_nan,
            d_max,
            p_norm,
            threshold,
            scan_fraction,
            distance_power,
            cond_weight,
            partial_boundary,
            &finite_all,
            ti_has_nan,
            post_pass,
            pool.as_ref(),
        );
        for result in results {
            strict_fallback_count += result.strict_fallback_count;
            collapsed_lag_count += result.collapsed_lag_count;
            for (variable, value) in result.values {
                if value.is_nan() {
                    return Err(format!(
                        "simulation produced NaN for variable {variable} at flat node {}",
                        result.flat
                    ));
                }
                fields[(variable, result.flat)] = value;
            }
        }
    }

    #[cfg(feature = "gpu")]
    if let Some(scanner) = &gpu {
        scanner.report();
    }
    crate::mps_f32_probe::report_diag();
    Ok(SimulationOutput {
        fields,
        strict_fallback_count,
        level_count,
        max_ready_width,
        used_threads,
        collapsed_lag_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array3};

    fn categorical_fixture(num_threads: usize) -> SimulationOutput {
        simulate_engine(
            array![[0.0, 1.0, 1.0, 0.0]].view(),
            array![4_i64].view(),
            array![[0.0, f64::NAN, f64::NAN]].view(),
            array![[1_u8, 0, 0]].view(),
            array![3_i64].view(),
            array![[1_i64], [2_i64]].view(),
            Array3::<f64>::zeros((0, 1, 1)).view(),
            array![0.0, 0.5].view(),
            array![[0.25], [0.75]].view(),
            array![[-1_i64], [1_i64]].view(),
            array![1_i64].view(),
            array![f64::NAN].view(),
            array![1.0].view(),
            array![0_i64].view(),
            array![0_u8].view(),
            array![1.0].view(),
            array![1.0].view(),
            0.0,
            1.0,
            array![0.0].view(),
            array![1.0].view(),
            false,
            num_threads,
            false,
        )
        .expect("valid fixture")
    }

    #[test]
    fn stationary_engine_preserves_conditioning_and_is_thread_independent() {
        let serial = categorical_fixture(1);
        let parallel = categorical_fixture(4);
        assert_eq!(serial.fields, parallel.fields);
        assert_eq!(serial.fields[(0, 0)], 0.0);
        assert!(serial.fields.iter().all(|value| value.is_finite()));
        assert_eq!(serial.level_count, parallel.level_count);
        assert_eq!(parallel.used_threads, 1);
    }

    #[test]
    fn transformed_event_keeps_first_duplicate_and_reduces_to_fit() {
        let mut event = Event {
            values: vec![5.0, 9.0, 12.0],
            conditioned: vec![true, false, false],
            lags: vec![vec![0, 1], vec![0, 2], vec![10, 0]],
            lag_norms: vec![1.0, 2.0, 10.0],
        };
        let collapsed = transform_and_reduce_event(
            &mut event,
            array![[1.0, 0.0], [0.0, 0.1]].view(),
            array![4_i64, 4_i64].view(),
        );
        assert_eq!(collapsed, 1);
        assert_eq!(event.lags, vec![vec![0, 0]]);
        assert_eq!(event.values, vec![5.0]);
        assert_eq!(event.conditioned, vec![true]);
    }

    #[test]
    fn strict_window_reports_fallback_even_when_no_prefix_fits() {
        let lags = vec![vec![10_i64]];
        let (bounds, strict_fallback) = window_bounds(&lags, array![4_i64].view(), false);
        assert!(bounds.is_none());
        assert!(strict_fallback);

        let (bounds, strict_fallback) = window_bounds(&lags, array![4_i64].view(), true);
        assert!(bounds.is_none());
        assert!(!strict_fallback);
    }

    #[test]
    fn variation_retrieval_applies_mean_shift() {
        let output = simulate_engine(
            array![[10.0, 11.0, 20.0, 21.0]].view(),
            array![4_i64].view(),
            array![[5.0, f64::NAN]].view(),
            array![[1_u8, 0]].view(),
            array![2_i64].view(),
            array![[1_i64]].view(),
            Array3::<f64>::zeros((0, 1, 1)).view(),
            array![0.0].view(),
            array![[0.0]].view(),
            array![[-1_i64], [1_i64]].view(),
            array![1_i64].view(),
            array![f64::NAN].view(),
            array![1.0].view(),
            array![2_i64].view(),
            array![0_u8].view(),
            array![11.0].view(),
            array![2.0].view(),
            1.0,
            1.0,
            array![0.0].view(),
            array![1.0].view(),
            false,
            1,
            false,
        )
        .expect("valid variation fixture");
        assert_eq!(output.fields[(0, 1)], 6.0);
    }

    #[test]
    fn engine_rejects_mismatched_per_variable_weight_lengths() {
        // One variable, but two distance_power entries.
        let result = simulate_engine(
            array![[0.0, 1.0, 1.0, 0.0]].view(),
            array![4_i64].view(),
            array![[0.0, f64::NAN, f64::NAN]].view(),
            array![[1_u8, 0, 0]].view(),
            array![3_i64].view(),
            array![[1_i64], [2_i64]].view(),
            Array3::<f64>::zeros((0, 1, 1)).view(),
            array![0.0, 0.5].view(),
            array![[0.25], [0.75]].view(),
            array![[-1_i64], [1_i64]].view(),
            array![1_i64].view(),
            array![f64::NAN].view(),
            array![1.0].view(),
            array![0_i64].view(),
            array![0_u8].view(),
            array![1.0].view(),
            array![1.0].view(),
            0.0,
            1.0,
            array![0.0, 0.0].view(),
            array![1.0].view(),
            false,
            1,
            false,
        );
        assert!(result.is_err());
    }
}
