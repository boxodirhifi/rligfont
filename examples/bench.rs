// SPDX-License-Identifier: Apache-2.0
//! Release-only wall-clock benchmark for the two-pass resolver.
//!
//! Scope: resolver time only (font compilation, rasterization, and
//! harfrust are excluded from the resolver table). Single-threaded, no
//! rayon. Harfrust is measured separately with one cached `ShapePlan`
//! reused across every row and frame. Run with:
//!
//! ```text
//! RLIGFONT_CORPUS=<dir> cargo run --release --example bench
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::error::Error;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use harfrust::{Buffer, Direction, Feature, Script, ShapeOptions, ShapePlan, ShaperFont};
use read_fonts::types::Tag;
use read_fonts::{FontRef, TableProvider};
use rligfont::{CompileOptions, ResolverScratch, compile_font, compile_font_with_options};

const ROWS: usize = 50;
const COLS: usize = 200;
const CELLS: usize = ROWS * COLS;
const WARMUP_FRAMES: usize = 5;
const ITERATIONS: usize = 100;
const SOURCE_FOR_CODE_WORKLOAD: &str = include_str!("../src/compile.rs");

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

struct CountingAlloc;

// SAFETY: every operation forwards directly to the system allocator with
// the caller's allocator contract preserved, and only adds relaxed counting.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocations<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    f();
    COUNTING.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

#[derive(Clone)]
struct Workload {
    name: &'static str,
    rows: Vec<String>,
}

fn code_workload() -> Workload {
    // Real source file (src/compile.rs), normalized to one-byte ASCII so
    // each row is exactly COLS cells while retaining realistic code/prose.
    let mut chars: Vec<char> = SOURCE_FOR_CODE_WORKLOAD
        .chars()
        .map(|ch| {
            if ch == '\n' || ch == '\r' || ch == '\t' || ch == ' ' {
                ' '
            } else if ch.is_ascii_graphic() {
                ch
            } else {
                '?'
            }
        })
        .take(CELLS)
        .collect();
    if chars.len() < CELLS {
        let source: Vec<char> = SOURCE_FOR_CODE_WORKLOAD
            .chars()
            .map(|ch| {
                if ch.is_ascii_graphic() || ch == ' ' {
                    ch
                } else {
                    '?'
                }
            })
            .collect();
        let mut i = 0;
        while chars.len() < CELLS {
            chars.push(source.get(i).copied().unwrap_or(' '));
            i += 1;
        }
    }
    let mut rows = Vec::with_capacity(ROWS);
    for r in 0..ROWS {
        rows.push(chars[r * COLS..(r + 1) * COLS].iter().collect());
    }
    Workload { name: "code", rows }
}

fn fill_rows(text: &str) -> Vec<String> {
    let mut out = String::with_capacity(CELLS + text.len());
    while out.len() < CELLS {
        out.push_str(text);
    }
    let chars: Vec<char> = out.chars().take(CELLS).collect();
    let mut rows = Vec::with_capacity(ROWS);
    for r in 0..ROWS {
        rows.push(chars[r * COLS..(r + 1) * COLS].iter().collect());
    }
    rows
}

fn workloads() -> Vec<Workload> {
    let plain_text = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump! Bright vixens jump; dozy fowl quack. Sphinx of black quartz, judge my vow. The five boxing wizards jump quickly at dawn. ";
    let operators_text = "-> => == != :: <= >= && || += -= *= // /* */ ## << >> <=> === !== ++ -- &= |= ^= ~= ... <- <-> ==> !=== >>= <<= |>> <<| ";
    vec![
        Workload {
            name: "plain",
            rows: fill_rows(plain_text),
        },
        Workload {
            name: "operators",
            rows: fill_rows(operators_text),
        },
        code_workload(),
    ]
}

fn cpu_model() -> String {
    if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, value)) = rest.split_once(':') {
                    return value.trim().to_string();
                }
            }
        }
    }
    "unknown (no /proc/cpuinfo model name)".to_string()
}

fn summarize(mut times: Vec<Duration>) -> (f64, f64, f64) {
    times.sort_unstable();
    let n = times.len();
    let median = times[n / 2].as_secs_f64() * 1e3;
    let p99_idx = ((n as f64 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(n.saturating_sub(1));
    let p99 = times[p99_idx].as_secs_f64() * 1e3;
    let ns_per_cell = median * 1e6 / CELLS as f64;
    (median, p99, ns_per_cell)
}

fn shape_frame(
    shaper: &ShaperFont<'_, '_>,
    plan: &ShapePlan,
    features: &[Feature],
    buffer: &mut Buffer,
    rows: &[String],
) -> Result<(), Box<dyn Error>> {
    for row in rows {
        buffer.clear();
        buffer.set_direction(Direction::LeftToRight);
        buffer.set_script(Some(Script::LATIN));
        buffer.push_str(row);
        harfrust::shape(
            shaper,
            buffer,
            ShapeOptions::new().plan(Some(plan)).features(features),
        )?;
        black_box(buffer.glyph_infos().len());
    }
    Ok(())
}

struct BenchRow {
    font: String,
    workload: &'static str,
    med_ms: f64,
    p99_ms: f64,
    ns_per_cell: f64,
    rule_tests_per_cell: f64,
    exhausted_rows: usize,
    allocs_per_resolve: f64,
    harf_med_ms: f64,
    harf_p99_ms: f64,
    harf_ns_per_cell: f64,
    ratio: f64,
    compile_ms: f64,
    merged_cells: usize,
    mismatch_rows: usize,
}

fn corpus_roots(corpus: PathBuf) -> Vec<PathBuf> {
    let mut roots = vec![corpus];
    if let Ok(entries) = std::fs::read_dir(roots[0].clone()) {
        roots.extend(
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_dir()),
        );
    }
    roots
}

fn run() -> Result<(), Box<dyn Error>> {
    if cfg!(debug_assertions) {
        eprintln!("bench.rs is release-only; run with: cargo run --release --example bench");
        std::process::exit(2);
    }
    let corpus: PathBuf = env::var_os("RLIGFONT_CORPUS")
        .map(PathBuf::from)
        .ok_or("set RLIGFONT_CORPUS to the corpus directory")?;
    if !corpus.is_dir() {
        return Err(format!("RLIGFONT_CORPUS is not a directory: {}", corpus.display()).into());
    }
    let roots = corpus_roots(corpus);
    let font_names = [
        "FiraCodeNerdFontMono-Regular.ttf",
        "CascadiaCodeNF-Regular.otf",
        "FiraCode-Regular.ttf",
        "JetBrainsMono-Regular.ttf",
        "MonaspaceNeon-Regular.otf",
        "Iosevka-Regular.ttf",
    ];
    let workloads = workloads();

    println!("CPU model: {}", cpu_model());
    println!("mode: release (debug_assertions=false)");
    println!("threads: 1 (single-threaded, no rayon)");
    println!("frame: {ROWS} rows x {COLS} cells = {CELLS} cells");
    println!("iterations: {ITERATIONS} after {WARMUP_FRAMES} warmup frames");
    println!(
        "workloads: plain (prose), operators (operator tokens), code (src/compile.rs, 200x50 ASCII-normalized)"
    );
    println!("resolver scope: resolver only (font compile/rasterization/harfrust excluded)");
    println!(
        "harfrust: one cached ShapePlan per font reused across all rows and frames; Buffer reused"
    );
    println!();

    let mut results: Vec<BenchRow> = Vec::new();
    let mut machine_results: Vec<(String, String, f64, f64, u16, u16, usize)> = Vec::new();
    let mut found_fonts = 0usize;
    for name in font_names {
        let Some(path) = roots
            .iter()
            .map(|root| root.join(name))
            .find(|p| p.is_file())
        else {
            println!("SKIP {name}: not found under corpus");
            continue;
        };
        found_fonts += 1;
        let bytes = std::fs::read(&path)?;
        let mut compile_times: Vec<Duration> = Vec::new();
        let mut model_opt = None;
        for _ in 0..3 {
            let t0 = Instant::now();
            let m = compile_font(&bytes)?;
            compile_times.push(t0.elapsed());
            model_opt = Some(m);
        }
        compile_times.sort_unstable();
        let compile_ms = compile_times[compile_times.len() / 2].as_secs_f64() * 1e3;
        println!("compile {name}: {compile_ms:.3} ms (median of 3, default options)");
        let model = model_opt.expect("compiled at least once");
        let resolver = model.resolver.as_ref().ok_or_else(|| {
            format!(
                "{name}: compiled model has no resolver (tier {:?})",
                model.tier
            )
        })?;
        let font_ref = FontRef::new(&bytes)?;
        let cmap = font_ref.cmap()?;
        let subtable = cmap
            .best_subtable()
            .ok_or_else(|| format!("{name}: cmap has no best subtable"))?
            .2;

        let hfont = harfrust::Font::new(bytes.clone(), 0)
            .ok_or_else(|| format!("{name}: harfrust Font::new failed"))?;
        let shaper = ShaperFont::new(&hfont);
        let features: Vec<Feature> = [
            (b"calt", 1u32),
            (b"liga", 1),
            (b"clig", 1),
            (b"rlig", 1),
            (b"kern", 0),
            (b"locl", 0),
        ]
        .iter()
        .map(|&(tag, value)| Feature::new(Tag::new(tag), value, ..))
        .collect();
        let plan = ShapePlan::new(
            &hfont,
            Direction::LeftToRight,
            Some(Script::LATIN),
            None,
            &features,
        );
        let mut hbuffer = Buffer::new();
        // Flat machine (opt-in, experimental): compiled separately and
        // reported separately from the resolver; never mixed into the
        // resolver timing above.
        let machine_model = compile_font_with_options(
            &bytes,
            CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )?;
        let machine = machine_model.machine.as_ref();
        let machine_delay = machine_model.stats.right_radius;
        if let Some(m) = machine {
            println!(
                "machine {name}: states={} symbols={} table_bytes={}",
                m.n_states(),
                m.n_classes(),
                m.table_bytes()
            );
        }

        for workload in &workloads {
            let row_gids: Vec<Vec<u16>> = workload
                .rows
                .iter()
                .map(|row| {
                    row.chars()
                        .map(|ch| {
                            subtable
                                .map_codepoint(u32::from(ch))
                                .and_then(|g| u16::try_from(g.to_u32()).ok())
                                .unwrap_or(0)
                        })
                        .collect()
                })
                .collect();
            let breaks = vec![false; COLS];
            let mut scratch = ResolverScratch::default();

            // Warmup (also establishes reusable row-buffer capacities).
            for _ in 0..WARMUP_FRAMES {
                for row in &row_gids {
                    let out = resolver.resolve_row(row, &breaks, &mut scratch);
                    black_box(out);
                }
            }
            let stable_caps = scratch.row_buffer_capacities();
            assert!(
                stable_caps.0 >= COLS,
                "{name}/{}: warm prev row buffer too small: {stable_caps:?}",
                workload.name
            );

            let mut resolver_times = Vec::with_capacity(ITERATIONS);
            for _ in 0..ITERATIONS {
                let start = Instant::now();
                for row in &row_gids {
                    let out = resolver.resolve_row(row, &breaks, &mut scratch);
                    black_box(out);
                }
                resolver_times.push(start.elapsed());
                assert_eq!(
                    scratch.row_buffer_capacities(),
                    stable_caps,
                    "{name}/{}: row buffer capacities grew during timing",
                    workload.name
                );
            }
            let (med_ms, p99_ms, ns_per_cell) = summarize(resolver_times);

            // Rule-test count over one deterministic frame (not timed).
            let mut total_tests = 0usize;
            let mut exhausted_rows = 0usize;
            for row in &row_gids {
                let out = resolver.resolve_row(row, &breaks, &mut scratch);
                black_box(out);
                total_tests += scratch.stats.rule_tests;
                if scratch.stats.exhausted {
                    exhausted_rows += 1;
                }
            }
            assert_eq!(scratch.row_buffer_capacities(), stable_caps);
            let rule_tests_per_cell = total_tests as f64 / CELLS as f64;

            // Allocation probe after warmup: assert row-buffer capacities
            // do not grow and count allocations per resolve_row call.
            let alloc_count = measure_allocations(|| {
                for row in &row_gids {
                    let out = resolver.resolve_row(row, &breaks, &mut scratch);
                    black_box(&out);
                    assert_eq!(
                        scratch.row_buffer_capacities(),
                        stable_caps,
                        "{name}/{}: row buffer capacities grew during allocation probe",
                        workload.name
                    );
                }
            });
            let allocs_per_resolve = alloc_count as f64 / row_gids.len() as f64;

            // Harfrust separately, reusing the cached ShapePlan and Buffer.
            for _ in 0..WARMUP_FRAMES {
                shape_frame(&shaper, &plan, &features, &mut hbuffer, &workload.rows)?;
            }
            let mut harf_times = Vec::with_capacity(ITERATIONS);
            for _ in 0..ITERATIONS {
                let start = Instant::now();
                shape_frame(&shaper, &plan, &features, &mut hbuffer, &workload.rows)?;
                harf_times.push(start.elapsed());
            }
            let (harf_med_ms, harf_p99_ms, harf_ns_per_cell) = summarize(harf_times);

            if let Some(m) = machine {
                let run_machine = |m: &rligfont::Machine| {
                    for row in &row_gids {
                        let mut state = m.initial_state();
                        for &g in row {
                            let (o, ns) = m.step(state, m.class_of(g));
                            black_box(o);
                            state = ns;
                        }
                        for _ in 0..machine_delay {
                            let (o, ns) = m.step(state, m.pad_class());
                            black_box(o);
                            state = ns;
                        }
                    }
                };
                for _ in 0..WARMUP_FRAMES {
                    run_machine(m);
                }
                let mut mtimed = Vec::with_capacity(ITERATIONS);
                for _ in 0..ITERATIONS {
                    let start = Instant::now();
                    run_machine(m);
                    mtimed.push(start.elapsed());
                }
                let (m_med_ms, _m_p99_ms, m_ns) = summarize(mtimed);
                machine_results.push((
                    name.to_string(),
                    workload.name.to_string(),
                    m_med_ms,
                    m_ns,
                    m.n_states(),
                    m.n_classes(),
                    m.table_bytes(),
                ));
            }

            // Merged-cell and mismatch pass (one deterministic frame,
            // untimed): harfrust clusters spanning >1 char count as
            // merged cells; per-cell mismatches vs resolver counted on
            // single-char clusters, excluding budget-exhausted rows.
            let mut merged_cells = 0usize;
            let mut mismatch_rows = 0usize;
            for (row_text, row_gids) in workload.rows.iter().zip(&row_gids) {
                let plain = resolver.resolve_row(row_gids, &breaks, &mut scratch);
                let exhausted = scratch.stats.exhausted;
                hbuffer.clear();
                hbuffer.set_direction(Direction::LeftToRight);
                hbuffer.set_script(Some(Script::LATIN));
                hbuffer.push_str(row_text);
                harfrust::shape(
                    &shaper,
                    &mut hbuffer,
                    ShapeOptions::new().plan(Some(&plan)).features(&features),
                )?;
                let infos = hbuffer.glyph_infos();
                let mut expected: Vec<Option<u32>> = vec![None; row_gids.len()];
                for (gi, info) in infos.iter().enumerate() {
                    let start = info.cluster as usize;
                    let end = infos
                        .get(gi + 1)
                        .map(|n| n.cluster as usize)
                        .unwrap_or(row_text.len());
                    if end > start + 1 {
                        merged_cells += end - start;
                    } else if end == start + 1 && start < row_gids.len() {
                        expected[start] = Some(info.glyph_id);
                    }
                }
                if !exhausted {
                    let row_mismatch = (0..row_gids.len())
                        .any(|i| expected[i].is_some_and(|e| e != u32::from(plain[i])));
                    if row_mismatch {
                        mismatch_rows += 1;
                    }
                }
            }

            results.push(BenchRow {
                font: name.to_string(),
                workload: workload.name,
                med_ms,
                p99_ms,
                ns_per_cell,
                rule_tests_per_cell,
                exhausted_rows,
                allocs_per_resolve,
                harf_med_ms,
                harf_p99_ms,
                harf_ns_per_cell,
                ratio: med_ms / harf_med_ms,
                compile_ms,
                merged_cells,
                mismatch_rows,
            });
        }
    }
    if found_fonts == 0 {
        return Err("RLIGFONT_CORPUS contained none of the corpus fonts".into());
    }

    println!("== Resolver (median/p99; single frame = {ROWS}x{COLS} = {CELLS} cells) ==");
    println!(
        "{:<34} {:>9} {:>12} {:>12} {:>10} {:>13} {:>10} {:>14} {:>10} {:>10}",
        "font",
        "load",
        "res ms/frm",
        "res p99",
        "res ns/cell",
        "rule-tests/c",
        "exh rows",
        "alloc/resolve",
        "mismatch",
        "comp ms"
    );
    for r in &results {
        println!(
            "{:<34} {:>9} {:>12.4} {:>12.4} {:>10.2} {:>13.2} {:>10} {:>14.2} {:>10} {:>10.3}",
            r.font,
            r.workload,
            r.med_ms,
            r.p99_ms,
            r.ns_per_cell,
            r.rule_tests_per_cell,
            r.exhausted_rows,
            r.allocs_per_resolve,
            r.mismatch_rows,
            r.compile_ms
        );
    }
    println!();
    println!("== Harfrust (cached ShapePlan, separate timing; same 50x200-cell frames) ==");
    println!(
        "{:<34} {:>9} {:>12} {:>12} {:>10} {:>18} {:>10}",
        "font", "load", "med ms/frm", "p99 ms/frm", "ns/cell", "resolver:harfrust", "merged"
    );
    for r in &results {
        println!(
            "{:<34} {:>9} {:>12.4} {:>12.4} {:>10.2} {:>18.2} {:>10}",
            r.font,
            r.workload,
            r.harf_med_ms,
            r.harf_p99_ms,
            r.harf_ns_per_cell,
            r.ratio,
            r.merged_cells
        );
    }
    println!();
    println!("== Flat machine (opt-in, experimental/uncertified; separate from resolver) ==");
    println!(
        "{:<34} {:>9} {:>12} {:>12} {:>10} {:>8} {:>10}",
        "font", "load", "med ms/frm", "ns/cell", "states", "symbols", "bytes"
    );
    for (font, load, med_ms, ns_cell, states, symbols, bytes) in &machine_results {
        println!(
            "{:<34} {:>9} {:>12.4} {:>12.2} {:>10} {:>8} {:>10}",
            font, load, med_ms, ns_cell, states, symbols, bytes
        );
    }
    if machine_results.is_empty() {
        println!("(no flat machine built for any corpus font under the state cap)");
    }
    println!();
    println!(
        "notes: allocations/resolve is the average allocation calls per resolve_row across the 50 rows"
    );
    println!("       reusable row-buffer capacities (prev, cur) were asserted stable after warmup");
    println!(
        "       harfrust plan is cached: one ShapePlan per font reused across all rows/frames"
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("bench failed: {err}");
        std::process::exit(1);
    }
}
