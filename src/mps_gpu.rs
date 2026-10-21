//! Optional wgpu backend for the per-level Direct Sampling TI scan.
//!
//! The GPU computes, in f32, a guaranteed interval `[lo, hi]` around the exact
//! f64 distance of every candidate and is used only as a filter: the anchor is
//! decided on the CPU with the exact f64 [`candidate_distance`] in scan order,
//! so the result equals `scan_node` bit for bit (GSTools design doc
//! `docs/superpowers/specs/2026-10-04-mps-gpu-scan-design.md`).
//!
//! Scope: categorical and L1/L2 variables without NaN in the TI.

use crate::mps::{candidate_distance, METRIC_CATEGORICAL, METRIC_LP};
use crate::mps_engine::ScanArgs;
use ndarray::{Array1, ArrayView1, ArrayView2};
use std::time::Instant;
use wgpu::util::DeviceExt;

const WG: usize = 256;
const NONE: u32 = u32::MAX;
const MAX_DIM: usize = 8;
const NODE_STRIDE: usize = 32;
const VAR_STRIDE: usize = 8;
const SHORTLIST_CAP: usize = 4096;
const FIRST_WAVE: usize = 4096;
const MAX_GROUPS: usize = 65535;
const INF_BITS: u32 = 0x7F80_0000;
const MODE_SHORTLIST: u32 = 2;
const MODE_POSSIBLE: u32 = 3;
/// Code of a data-event label that does not occur in the TI (matches nothing).
const NO_CODE: u32 = u32::MAX;
/// Code of a NaN TI cell (never equal to an event code).
const NAN_CODE: u32 = u32::MAX - 1;

/// Counters of one simulation, printed when `GSTOOLS_MPS_GPU_STATS=1`.
#[derive(Default, Debug, Clone)]
pub(crate) struct GpuStats {
    pub levels: usize,
    pub nodes: usize,
    /// First possible candidate accepted by the exact check.
    pub accepted: usize,
    /// Nodes whose first possible candidate was an exact reject (threshold tie).
    pub tie_nodes: usize,
    pub tie_candidates: usize,
    pub best_of_scan: usize,
    pub shortlist_total: usize,
    /// Shortlist overflow: node resolved by the CPU `scan_node`.
    pub cpu_fallback: usize,
    /// A "sure" candidate failed the exact check (bound violation; CPU used).
    pub bound_violations: usize,
    pub submits: usize,
    pub gpu_seconds: f64,
    pub resolve_seconds: f64,
}

/// One wgpu device with the TI uploaded once per simulation.
pub(crate) struct GpuScanner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pass1: wgpu::ComputePipeline,
    collect: wgpu::ComputePipeline,
    ti_buf: wgpu::Buffer,
    ti_size: usize,
    ti_strides: Vec<i64>,
    /// Per TI row: label codebook (categorical) or `None` (continuous).
    codebooks: Vec<Option<Vec<f64>>>,
    /// Per TI row: value subtracted before rounding to f32 (continuous).
    offsets: Vec<f64>,
    pub(crate) adapter_name: String,
    pub(crate) stats: GpuStats,
}

struct LevelBuffers {
    nodes: wgpu::Buffer,
    vars: wgpu::Buffer,
    events: wgpu::Buffer,
    first_poss: wgpu::Buffer,
    first_sure: wgpu::Buffer,
    min_hi: wgpu::Buffer,
    tile_min: wgpu::Buffer,
    short_count: wgpu::Buffer,
    shortlist: wgpu::Buffer,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn c_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1_i64; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

fn label_code(book: &[f64], value: f64) -> u32 {
    if value.is_nan() {
        return NO_CODE;
    }
    match book.binary_search_by(|probe| probe.partial_cmp(&value).expect("finite codebook")) {
        Ok(index) => index as u32,
        Err(_) => NO_CODE,
    }
}

/// Absolute TI coordinates of scan index `si`, exactly as `scan_node` derives them.
fn coords_of(args: &ScanArgs, si: usize) -> Vec<i64> {
    let win_size: usize = args.win_shape.iter().map(|&size| size as usize).product();
    let strides = c_strides(&args.win_shape);
    let mut remainder = (args.start + si) % win_size;
    let mut coords = vec![0_i64; args.win_lo.len()];
    for axis in 0..coords.len() {
        let stride = strides[axis] as usize;
        coords[axis] = args.win_lo[axis] + (remainder / stride) as i64;
        remainder %= stride;
    }
    coords
}

fn exact_distance(args: &ScanArgs, ti: ArrayView2<'_, f64>, coords: &[i64], awt: f64) -> f64 {
    let base: i64 = coords
        .iter()
        .zip(args.ti_strides.iter())
        .map(|(&coordinate, &stride)| coordinate * stride)
        .sum();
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

fn accepts(args: &ScanArgs, distance: f64) -> bool {
    if args.threshold <= 0.0 {
        distance <= 0.0
    } else {
        distance < args.threshold
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| value == "1")
}

/// Minimum eligible scan work (`Σ max_scan · event size`) for a level to use the GPU.
pub(crate) fn min_level_work() -> f64 {
    std::env::var("GSTOOLS_MPS_GPU_MIN_WORK")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2.0e7)
}

/// Exact first-accept or first-minimum over sorted scan indices `indices`.
fn resolve_in_order(
    args: &ScanArgs,
    ti: ArrayView2<'_, f64>,
    awt: f64,
    indices: &[u32],
    want_accept: bool,
) -> Option<Vec<i64>> {
    let mut best = f64::INFINITY;
    let mut best_coords = None;
    for &si in indices {
        let coords = coords_of(args, si as usize);
        let distance = exact_distance(args, ti, &coords, awt);
        if want_accept {
            if accepts(args, distance) {
                return Some(coords);
            }
        } else if distance < best {
            best = distance;
            best_coords = Some(coords);
        }
    }
    best_coords
}

impl GpuScanner {
    /// Scanner for this simulation if `GSTOOLS_MPS_GPU=1` and an adapter exists.
    pub(crate) fn from_env(
        ti: ArrayView2<'_, f64>,
        ti_shape: ArrayView1<'_, i64>,
        metric_kinds: ArrayView1<'_, i64>,
    ) -> Option<Self> {
        if !env_flag("GSTOOLS_MPS_GPU") {
            return None;
        }
        let scanner = Self::new(ti, ti_shape, metric_kinds);
        if scanner.is_none() && env_flag("GSTOOLS_MPS_GPU_STATS") {
            eprintln!("gstools_core mps gpu: no usable adapter, running on the CPU");
        }
        scanner
    }

    /// Print the counters to stderr when `GSTOOLS_MPS_GPU_STATS=1`.
    pub(crate) fn report(&self) {
        if env_flag("GSTOOLS_MPS_GPU_STATS") {
            eprintln!("gstools_core mps gpu [{}]: {:?}", self.adapter_name, self.stats);
        }
    }

    /// Upload the TI; `None` if no hardware adapter or the TI does not fit the
    /// 32-bit index arithmetic of the shader.
    pub(crate) fn new(
        ti: ArrayView2<'_, f64>,
        ti_shape: ArrayView1<'_, i64>,
        metric_kinds: ArrayView1<'_, i64>,
    ) -> Option<Self> {
        let shape: Vec<i64> = ti_shape.to_vec();
        let ti_size: usize = shape.iter().map(|&size| size as usize).product();
        if shape.len() > MAX_DIM || ti.nrows() * ti_size >= i32::MAX as usize || metric_kinds.len() != ti.nrows() {
            return None;
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mps-gpu-scan"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;

        let mut codebooks = Vec::with_capacity(ti.nrows());
        let mut offsets = Vec::with_capacity(ti.nrows());
        let mut words = Vec::with_capacity(ti.nrows() * ti_size);
        for (row, &kind) in ti.rows().into_iter().zip(metric_kinds.iter()) {
            if kind == METRIC_CATEGORICAL {
                let mut book: Vec<f64> = row.iter().copied().filter(|value| !value.is_nan()).collect();
                book.sort_by(|a, b| a.partial_cmp(b).expect("finite labels"));
                book.dedup_by(|a, b| a == b);
                words.extend(row.iter().map(|&value| {
                    if value.is_nan() {
                        NAN_CODE
                    } else {
                        label_code(&book, value)
                    }
                }));
                codebooks.push(Some(book));
                offsets.push(0.0);
            } else {
                let offset = row.iter().copied().filter(|value| value.is_finite()).fold(f64::INFINITY, f64::min);
                let offset = if offset.is_finite() { offset } else { 0.0 };
                words.extend(row.iter().map(|&value| ((value - offset) as f32).to_bits()));
                codebooks.push(None);
                offsets.push(offset);
            }
        }
        let ti_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ti"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..12).map(|binding| storage_entry(binding, binding < 6)).collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mps-gpu-scan"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mps-gpu-scan"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::include_wgsl!("mps_gpu_scan.wgsl"));
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pass1 = pipeline("pass1");
        let collect = pipeline("collect");
        Some(Self {
            device,
            queue,
            layout,
            pass1,
            collect,
            ti_buf,
            ti_size,
            ti_strides: c_strides(&shape),
            codebooks,
            offsets,
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            stats: GpuStats::default(),
        })
    }

    /// Whether this backend can scan `args` (categorical and L1/L2, no NaN).
    pub(crate) fn eligible(&self, args: &ScanArgs) -> bool {
        let win_size: i64 = args.win_shape.iter().product();
        let variable_ok = |variable: usize| {
            let row = args.active_rows[variable] as usize;
            let weight = args.variable_weights[variable];
            let metric_ok = match args.metric_kinds[variable] {
                METRIC_CATEGORICAL => self.codebooks[row].is_some(),
                METRIC_LP => {
                    self.codebooks[row].is_none()
                        && (args.p_norm[variable] == 1.0 || args.p_norm[variable] == 2.0)
                        && args.d_max[variable].is_finite()
                        && args.d_max[variable] > 0.0
                }
                _ => false,
            };
            metric_ok && args.has_nan[variable] == 0 && weight.is_finite() && weight >= 0.0
        };
        !args.check_centers
            && !args.de_sim.is_empty()
            && args.max_scan >= 1
            && args.win_shape.len() == self.ti_strides.len()
            && win_size < i64::from(i32::MAX)
            && args.de_sim.iter().all(|value| value.is_finite())
            && (0..args.active_rows.len()).all(variable_ok)
    }

    fn storage(&self, label: &str, words: &[u32], writable: bool) -> wgpu::Buffer {
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if writable {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        // wgpu rejects zero-sized bindings.
        let fallback = [0_u32];
        let contents = if words.is_empty() { &fallback[..] } else { words };
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(contents),
            usage,
        })
    }

    /// Encode `pipeline` over scan indices `[lo, hi)` of the `live` nodes.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        level: &LevelBuffers,
        live: &[u32],
        lo: usize,
        hi: usize,
        mode: u32,
    ) {
        let live_buf = self.storage("live", live, false);
        let groups_x = (hi - lo).div_ceil(WG);
        for y_offset in (0..live.len()).step_by(MAX_GROUPS) {
            let groups_y = (live.len() - y_offset).min(MAX_GROUPS);
            for x_offset in (0..groups_x).step_by(MAX_GROUPS) {
                let chunk_x = (groups_x - x_offset).min(MAX_GROUPS);
                let mut params = vec![0_u32; 8 + MAX_DIM];
                params[0] = self.ti_strides.len() as u32;
                params[1] = self.ti_size as u32;
                params[2] = lo as u32;
                params[3] = hi.min(u32::MAX as usize) as u32;
                params[4] = x_offset as u32;
                params[5] = y_offset as u32;
                params[6] = mode;
                for (axis, &stride) in self.ti_strides.iter().enumerate() {
                    params[8 + axis] = stride as i32 as u32;
                }
                let params_buf = self.storage("params", &params, false);
                let buffers = [
                    &params_buf,
                    &self.ti_buf,
                    &level.nodes,
                    &level.vars,
                    &level.events,
                    &live_buf,
                    &level.first_poss,
                    &level.min_hi,
                    &level.tile_min,
                    &level.short_count,
                    &level.shortlist,
                    &level.first_sure,
                ];
                let entries: Vec<wgpu::BindGroupEntry> = buffers
                    .iter()
                    .enumerate()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mps-gpu-scan"),
                    layout: &self.layout,
                    entries: &entries,
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(chunk_x as u32, groups_y as u32, 1);
            }
        }
    }

    /// Submit `encoder` plus copies of `sources` and read them back.
    fn submit_and_read(&mut self, mut encoder: wgpu::CommandEncoder, sources: &[&wgpu::Buffer]) -> Vec<Vec<u32>> {
        let staging: Vec<wgpu::Buffer> = sources
            .iter()
            .map(|source| {
                let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback"),
                    size: source.size(),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(source, 0, &buffer, 0, source.size());
                buffer
            })
            .collect();
        self.queue.submit([encoder.finish()]);
        self.stats.submits += 1;
        for buffer in &staging {
            buffer.map_async(wgpu::MapMode::Read, .., |result| result.expect("map GPU readback"));
        }
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU poll");
        staging
            .iter()
            .map(|buffer| {
                let words = bytemuck::cast_slice::<u8, u32>(&buffer.get_mapped_range(..).expect("mapped range")).to_vec();
                buffer.unmap();
                words
            })
            .collect()
    }

    /// Run the `collect` kernel for `jobs` (with their node records updated) and
    /// return each job's sorted index list, or `None` on shortlist overflow.
    fn collect_lists(&mut self, level: &LevelBuffers, jobs: &[u32], reach: usize, mode: u32) -> Vec<Option<Vec<u32>>> {
        let started = Instant::now();
        self.queue.write_buffer(&level.short_count, 0, bytemuck::cast_slice(&vec![0_u32; level.short_count.size() as usize / 4]));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode(&mut encoder, &self.collect, level, jobs, 0, reach, mode);
        let read = self.submit_and_read(encoder, &[&level.short_count, &level.shortlist]);
        self.stats.gpu_seconds += started.elapsed().as_secs_f64();
        jobs.iter()
            .map(|&job| {
                let job = job as usize;
                let listed = read[0][job] as usize;
                (listed <= SHORTLIST_CAP).then(|| {
                    let mut indices = read[1][job * SHORTLIST_CAP..job * SHORTLIST_CAP + listed].to_vec();
                    indices.sort_unstable();
                    indices
                })
            })
            .collect()
    }

    fn write_node_word(&self, level: &LevelBuffers, job: usize, slot: usize, value: u32) {
        self.queue.write_buffer(&level.nodes, ((job * NODE_STRIDE + slot) * 4) as u64, bytemuck::bytes_of(&value));
    }

    /// Scan all `jobs` of one level; every result equals `job.scan_cpu(ti)`.
    pub(crate) fn scan_batch(&mut self, jobs: &[&ScanArgs], ti: ArrayView2<'_, f64>) -> Vec<Option<Array1<i64>>> {
        let started = Instant::now();
        let count = jobs.len();
        let mut nodes = vec![0_u32; count * NODE_STRIDE];
        let mut vars = Vec::new();
        let mut events = Vec::new();
        let mut awts = Vec::with_capacity(count);
        let mut tiles = 0_usize;
        for (job, args) in jobs.iter().enumerate() {
            let record = &mut nodes[job * NODE_STRIDE..(job + 1) * NODE_STRIDE];
            let win_size: usize = args.win_shape.iter().map(|&size| size as usize).product();
            let awt: f64 = ArrayView1::from(&args.variable_weights).sum();
            let inv_div = if awt > 0.0 && awt < 1.0 { (1.0 / awt) as f32 } else { 1.0 };
            let dsbc = args.threshold <= 0.0;
            let t32 = args.threshold as f32;
            record[0] = args.start as u32;
            record[1] = args.max_scan as u32;
            record[2] = win_size as u32;
            record[3] = (vars.len() / VAR_STRIDE) as u32;
            record[4] = args.active_rows.len() as u32;
            record[5] = t32.next_up().to_bits();
            record[6] = inv_div.to_bits();
            record[7] = INF_BITS;
            record[8] = tiles as u32;
            for (axis, stride) in c_strides(&args.win_shape).into_iter().enumerate() {
                record[9 + axis] = args.win_lo[axis] as i32 as u32;
                record[17 + axis] = stride as u32;
            }
            record[25] = t32.next_down().to_bits();
            record[26] = u32::from(dsbc);
            tiles += args.max_scan.div_ceil(WG);
            for variable in 0..args.active_rows.len() {
                let row = args.active_rows[variable] as usize;
                let lo = args.event_offsets[variable] as usize;
                let hi = args.event_offsets[variable + 1] as usize;
                let categorical = args.metric_kinds[variable] == METRIC_CATEGORICAL;
                vars.extend_from_slice(&[
                    row as u32,
                    (events.len() / 3) as u32,
                    (events.len() / 3 + hi - lo) as u32,
                    (args.variable_weights[variable] as f32).to_bits(),
                    u32::from(!categorical),
                    (args.p_norm[variable] as f32).to_bits(),
                    ((1.0 / args.d_max[variable]) as f32).to_bits(),
                    0,
                ]);
                for event in lo..hi {
                    let value = args.de_sim[event];
                    events.push(match &self.codebooks[row] {
                        Some(book) => label_code(book, value),
                        None => ((value - self.offsets[row]) as f32).to_bits(),
                    });
                    events.push(args.lag_flat[event] as i32 as u32);
                    events.push((args.node_weights[event] as f32).to_bits());
                }
            }
            awts.push(awt);
        }
        let level = LevelBuffers {
            nodes: self.storage("nodes", &nodes, false),
            vars: self.storage("vars", &vars, false),
            events: self.storage("events", &events, false),
            first_poss: self.storage("first_poss", &vec![NONE; count], true),
            first_sure: self.storage("first_sure", &vec![NONE; count], true),
            min_hi: self.storage("min_hi", &vec![INF_BITS; count], true),
            tile_min: self.storage("tile_min", &vec![INF_BITS; tiles], true),
            short_count: self.storage("short_count", &vec![0; count], true),
            shortlist: self.storage("shortlist", &vec![0; count * SHORTLIST_CAP], true),
        };

        // Pass 1 in growing waves. A node leaves once its first possible
        // candidate is exactly accepted; after an exact reject (threshold tie)
        // it keeps scanning until a "sure" candidate bounds the uncertain range.
        let mut results: Vec<Option<Option<Array1<i64>>>> = vec![None; count];
        let mut tie = vec![false; count];
        let mut first_poss = vec![NONE; count];
        let mut first_sure = vec![NONE; count];
        let mut min_hi = vec![INF_BITS; count];
        let mut live: Vec<u32> = (0..count as u32).collect();
        let (mut lo, mut wave) = (0_usize, FIRST_WAVE);
        let mut resolve = 0.0_f64;
        while !live.is_empty() {
            let reach = live.iter().map(|&job| jobs[job as usize].max_scan).max().unwrap_or(0);
            let hi = (lo + wave).min(reach);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.encode(&mut encoder, &self.pass1, &level, &live, lo, hi, 0);
            let read = self.submit_and_read(encoder, &[&level.first_poss, &level.first_sure, &level.min_hi]);
            first_poss.copy_from_slice(&read[0]);
            first_sure.copy_from_slice(&read[1]);
            min_hi.copy_from_slice(&read[2]);
            let resolve_start = Instant::now();
            live.retain(|&job| {
                let job = job as usize;
                let args = jobs[job];
                if first_poss[job] != NONE && !tie[job] {
                    let coords = coords_of(args, first_poss[job] as usize);
                    if accepts(args, exact_distance(args, ti, &coords, awts[job])) {
                        self.stats.accepted += 1;
                        results[job] = Some(Some(Array1::from_vec(coords)));
                        return false;
                    }
                    tie[job] = true;
                    self.stats.tie_nodes += 1;
                }
                let bounded = tie[job] && first_sure[job] != NONE;
                !bounded && args.max_scan > hi
            });
            resolve += resolve_start.elapsed().as_secs_f64();
            lo = hi;
            wave *= 4;
        }
        self.stats.gpu_seconds += started.elapsed().as_secs_f64() - resolve;
        self.stats.resolve_seconds += resolve;

        // Threshold ties: collect the possible candidates after the rejected
        // one (up to the first sure candidate) and check them exactly in order.
        let mut need_best: Vec<u32> = Vec::new();
        let tie_jobs: Vec<u32> = (0..count as u32).filter(|&job| results[job as usize].is_none() && tie[job as usize]).collect();
        if !tie_jobs.is_empty() {
            for &job in &tie_jobs {
                let job = job as usize;
                let end = if first_sure[job] != NONE { first_sure[job] } else { jobs[job].max_scan as u32 };
                self.write_node_word(&level, job, 27, first_poss[job] + 1);
                self.write_node_word(&level, job, 28, end);
            }
            let reach = tie_jobs.iter().map(|&job| jobs[job as usize].max_scan).max().unwrap_or(0);
            let lists = self.collect_lists(&level, &tie_jobs, reach, MODE_POSSIBLE);
            let resolve_start = Instant::now();
            for (&job, list) in tie_jobs.iter().zip(lists) {
                let job = job as usize;
                let args = jobs[job];
                let Some(list) = list else {
                    self.stats.cpu_fallback += 1;
                    results[job] = Some(args.scan_cpu(ti));
                    continue;
                };
                self.stats.tie_candidates += list.len();
                if let Some(coords) = resolve_in_order(args, ti, awts[job], &list, true) {
                    results[job] = Some(Some(Array1::from_vec(coords)));
                } else if first_sure[job] != NONE {
                    let coords = coords_of(args, first_sure[job] as usize);
                    if accepts(args, exact_distance(args, ti, &coords, awts[job])) {
                        results[job] = Some(Some(Array1::from_vec(coords)));
                    } else {
                        self.stats.bound_violations += 1;
                        results[job] = Some(args.scan_cpu(ti));
                    }
                } else {
                    need_best.push(job as u32);
                }
            }
            self.stats.resolve_seconds += resolve_start.elapsed().as_secs_f64();
        }

        // No acceptance anywhere: shortlist every candidate whose lower bound is
        // at most the smallest upper bound and take the first exact minimum.
        need_best.extend((0..count as u32).filter(|&job| results[job as usize].is_none() && !tie[job as usize]));
        if !need_best.is_empty() {
            for &job in &need_best {
                self.write_node_word(&level, job as usize, 7, min_hi[job as usize]);
            }
            let reach = need_best.iter().map(|&job| jobs[job as usize].max_scan).max().unwrap_or(0);
            let lists = self.collect_lists(&level, &need_best, reach, MODE_SHORTLIST);
            let resolve_start = Instant::now();
            for (&job, list) in need_best.iter().zip(lists) {
                let job = job as usize;
                let args = jobs[job];
                match list {
                    Some(list) if !list.is_empty() => {
                        self.stats.best_of_scan += 1;
                        self.stats.shortlist_total += list.len();
                        results[job] = Some(resolve_in_order(args, ti, awts[job], &list, false).map(Array1::from_vec));
                    }
                    _ => {
                        self.stats.cpu_fallback += 1;
                        results[job] = Some(args.scan_cpu(ti));
                    }
                }
            }
            self.stats.resolve_seconds += resolve_start.elapsed().as_secs_f64();
        }
        self.stats.levels += 1;
        self.stats.nodes += count;
        results.into_iter().map(|result| result.expect("every job resolved")).collect()
    }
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

    /// Per-variable metric of a fixture: categorical, or Lp with p in {1, 2}.
    #[derive(Clone, Copy)]
    enum Metric {
        Cat,
        Lp(f64),
    }

    /// Random TI rows plus random scan jobs inside a margin of 2 cells. Values are
    /// small integers (+ `offset` for continuous rows) so exact distance ties occur.
    fn fixture(shape: &[i64], metrics: &[Metric], labels: &[f64], offset: f64, jobs: usize, seed: u64) -> (Array2<f64>, Vec<ScanArgs>) {
        let mut rng = Lcg(seed);
        let n_var = metrics.len();
        let ti_size: usize = shape.iter().map(|&s| s as usize).product();
        let ti = Array2::from_shape_fn((n_var, ti_size), |(v, flat)| {
            let level = ((flat / (3 + v)) % 7 + rng.below(2)) % labels.len();
            match metrics[v] {
                Metric::Cat => labels[level],
                Metric::Lp(_) => offset + level as f64,
            }
        });
        let strides = c_strides(shape);
        let r = 2_i64;
        let mut out = Vec::new();
        for job in 0..jobs {
            let win_lo: Vec<i64> = shape.iter().map(|_| r).collect();
            let win_shape: Vec<i64> = shape.iter().map(|&s| s - 2 * r).collect();
            let win_size: usize = win_shape.iter().map(|&s| s as usize).product();
            let active: Vec<usize> = (0..n_var).filter(|_| n_var == 1 || rng.below(3) > 0).collect();
            let active = if active.is_empty() { vec![0] } else { active };
            let mut event_offsets = vec![0_i64];
            let (mut de_sim, mut lag_flat, mut node_weights) = (Vec::new(), Vec::new(), Vec::new());
            for &v in &active {
                let k = 1 + rng.below(30);
                for _ in 0..k {
                    lag_flat.push(strides.iter().map(|&s| (rng.below(5) as i64 - 2) * s).sum());
                    de_sim.push(match metrics[v] {
                        // Occasionally a label absent from the TI.
                        Metric::Cat => if rng.below(40) == 0 { 7.5 } else { labels[rng.below(labels.len())] },
                        Metric::Lp(_) => offset + rng.below(labels.len() + 1) as f64,
                    });
                    node_weights.push(1.0 / k as f64);
                }
                event_offsets.push(de_sim.len() as i64);
            }
            let thresholds = [0.0, 0.02, 0.05, 0.1, 0.2, 0.25, 0.3, 0.5];
            out.push(ScanArgs {
                win_lo,
                win_shape,
                start: rng.below(win_size),
                max_scan: 1 + rng.below(win_size),
                threshold: thresholds[job % thresholds.len()],
                ti_strides: strides.clone(),
                active_rows: active.iter().map(|&v| v as i64).collect(),
                event_offsets,
                de_sim,
                lag_flat,
                node_weights,
                variable_weights: active.iter().map(|_| [1.0, 0.5, 0.3, 2.0][rng.below(4)]).collect(),
                metric_kinds: active.iter().map(|&v| match metrics[v] { Metric::Cat => METRIC_CATEGORICAL, Metric::Lp(_) => METRIC_LP }).collect(),
                has_nan: vec![0; active.len()],
                d_max: active.iter().map(|_| (labels.len() - 1) as f64).collect(),
                p_norm: active.iter().map(|&v| match metrics[v] { Metric::Cat => 1.0, Metric::Lp(p) => p }).collect(),
                target_rows: active.iter().map(|&v| v as i64).collect(),
                check_centers: false,
            });
        }
        (ti, out)
    }

    fn check(shape: &[i64], metrics: &[Metric], labels: &[f64], offset: f64, jobs: usize, seed: u64) {
        let (ti, jobs) = fixture(shape, metrics, labels, offset, jobs, seed);
        let ti_shape = Array1::from_vec(shape.to_vec());
        let kinds = Array1::from_iter(metrics.iter().map(|m| match m { Metric::Cat => METRIC_CATEGORICAL, Metric::Lp(_) => METRIC_LP }));
        let Some(mut scanner) = GpuScanner::new(ti.view(), ti_shape.view(), kinds.view()) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let refs: Vec<&ScanArgs> = jobs.iter().collect();
        assert!(refs.iter().all(|args| scanner.eligible(args)));
        let gpu = scanner.scan_batch(&refs, ti.view());
        let mismatches = jobs.iter().zip(gpu.iter()).filter(|(args, got)| **got != args.scan_cpu(ti.view())).count();
        eprintln!("{shape:?} jobs={} stats={:?}", jobs.len(), scanner.stats);
        assert_eq!(scanner.stats.bound_violations, 0);
        assert_eq!(mismatches, 0, "GPU batch differs from scan_node for {mismatches} jobs");
    }

    #[test]
    fn gpu_batch_equals_cpu_scan_2d_categorical_ties() {
        check(&[100, 100], &[Metric::Cat], &[0.0, 1.0, 2.0], 0.0, 400, 1);
    }

    #[test]
    fn gpu_batch_equals_cpu_scan_3d_multivariate_noninteger_labels() {
        check(&[30, 30, 20], &[Metric::Cat, Metric::Cat], &[0.1, 0.2, 0.30000000000000004, 5.0], 0.0, 200, 2);
    }

    #[test]
    fn gpu_batch_equals_cpu_scan_1d_long_windows() {
        check(&[60000], &[Metric::Cat], &[0.0, 1.0], 0.0, 60, 3);
    }

    #[test]
    fn gpu_batch_equals_cpu_scan_l1_with_offset() {
        check(&[100, 100], &[Metric::Lp(1.0)], &[0.0, 1.0, 2.0, 3.0, 4.0], 1000.0, 400, 4);
    }

    #[test]
    fn gpu_batch_equals_cpu_scan_l2_3d() {
        check(&[30, 30, 20], &[Metric::Lp(2.0)], &[0.0, 1.0, 2.0, 3.0], -250.5, 300, 5);
    }

    #[test]
    fn gpu_batch_equals_cpu_scan_mixed_categorical_l2() {
        check(&[100, 100], &[Metric::Cat, Metric::Lp(2.0), Metric::Lp(1.0)], &[0.0, 1.0, 2.0], 10.0, 300, 6);
    }
}
