// SPDX-License-Identifier: Apache-2.0
//! Phase 0 probe: prove the pinned `read-fonts` 0.47.0 GSUB API end to end.
//!
//! NOT a compiler. Loads one font and prints the GSUB lookup count, lookup
//! type distribution, chain-context format distribution, and whether the
//! ScriptList -> LangSys -> FeatureList -> LookupList path resolves.
//!
//! Security (ENDGOAL §7 SR-1): font bytes are untrusted. No unwrap/expect and
//! no indexing on font-derived data; counts saturate; errors propagate as
//! typed `ReadError` / `std::io::Error`.

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

use read_fonts::tables::gsub::{Gsub, SingleSubst, SubstitutionLookup, SubstitutionSubtables};
use read_fonts::tables::layout::{ChainedSequenceContext, ScriptTags, SequenceContext};
use read_fonts::types::Tag;
use read_fonts::{FontRef, TableProvider};

type ProbeResult<T> = Result<T, Box<dyn Error>>;

fn main() {
    if let Err(err) = run() {
        eprintln!("probe failed: {err}");
        std::process::exit(1);
    }
}

fn run() -> ProbeResult<()> {
    let path = match env::args_os()
        .nth(1)
        .or_else(|| env::var_os("RLIGFONT_FONT"))
    {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!(
                "usage: probe [FONT_PATH]\n  (or set RLIGFONT_FONT to the font file to probe)"
            );
            std::process::exit(1);
        }
    };
    let bytes = fs::read(&path)?;
    let font = FontRef::new(&bytes)?;
    println!("font: {}", path.display());
    println!(
        "num_glyphs (selected_maxp) = {}",
        font.selected_maxp()?.num_glyphs()
    );
    let gsub = font.gsub()?;
    probe_gsub(&gsub)?;
    probe_compiled(&bytes)
}

/// Phase 1: print the compiled transducer model for this font.
fn probe_compiled(bytes: &[u8]) -> ProbeResult<()> {
    println!("--- compiled model ---");
    match rligfont::compile_font(bytes) {
        Ok(model) => {
            let s = &model.stats;
            println!("tier = {:?}", model.tier);
            println!("states = {}", s.n_states);
            println!("classes = {}", s.n_classes);
            println!("closure lookups = {}", s.closure_size);
            println!(
                "compiled lookups = {} (rules {})",
                s.compiled_lookups, s.rules_compiled
            );
            println!("oracle-routed lookups = {}", s.oracle_lookups);
            println!(
                "radii: backtrack = {}, right (input-extra+lookahead) = {}",
                s.backtrack_radius, s.right_radius
            );
            println!(
                "data-flow self-feeding lookups = {}",
                s.dataflow_self_feed_lookups
            );
            println!(
                "pattern-state: ac_nodes = {}, pattern_len_total = {}, unminimized_states = {}, left_summaries = {}, raw_subsets = {}, queue_configs = {}, queue_sig_configs = {}",
                s.ac_nodes,
                s.pattern_len_total,
                s.unminimized_states,
                s.left_summaries,
                s.raw_subsets,
                s.queue_configs,
                s.queue_sig_configs
            );
            if let Some(reason) = &s.disabled_reason {
                println!("degradation reason = {reason}");
            }
            if let Some(r) = &model.resolver {
                println!(
                    "resolver: {} stages, {} rules, max_seq = {}",
                    r.stage_count(),
                    r.rule_count(),
                    r.max_seq()
                );
                // Step-0 instrumentation (untimed diagnostic): resolve a
                // few sample rows and aggregate the per-row counters.
                if let Ok(font) = FontRef::new(bytes) {
                    if let Ok(cmap) = font.cmap() {
                        if let Some((_, _, sub)) = cmap.best_subtable() {
                            let mut scratch = rligfont::ResolverScratch::default();
                            let (
                                mut indexed,
                                mut dense,
                                mut fb_no,
                                mut fb_den,
                                mut zero_ch,
                                mut always,
                                mut rt,
                                mut pt,
                            ) = (
                                0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize,
                            );
                            for text in ["----->", "=====>", "a->b == c", "aaaaaaaaaaaaaaaaaaaa"] {
                                let gids: Vec<u16> = text
                                    .chars()
                                    .map(|ch| {
                                        sub.map_codepoint(u32::from(ch))
                                            .and_then(|g| u16::try_from(g.to_u32()).ok())
                                            .unwrap_or(0)
                                    })
                                    .collect();
                                let breaks = vec![false; gids.len()];
                                let _ = r.resolve_row(&gids, &breaks, &mut scratch);
                                indexed += scratch.stats.rows_indexed;
                                dense += scratch.stats.rows_dense_bitset;
                                fb_no += scratch.stats.rows_fallback_no_index;
                                fb_den += scratch.stats.rows_fallback_density;
                                zero_ch += scratch.stats.stages_engaged_zero_changed_index;
                                always += scratch.stats.rule_tests_always;
                                rt += scratch.stats.rule_tests;
                                pt += scratch.stats.prefilter_tests;
                            }
                            println!(
                                "resolver stats (sample rows): indexed={indexed} dense_bitset={dense} fallback_no_index={fb_no} fallback_density={fb_den} engaged_zero_changed_index={zero_ch} rule_tests_always={always} rule_tests={rt} prefilter_tests={pt}"
                            );
                        }
                    }
                }
            }
            if let Some(m) = &model.machine {
                println!(
                    "machine: {} states, {} symbols (+pad), class_of table {} gids",
                    m.n_states(),
                    m.n_classes(),
                    s.num_glyphs
                );
            }
            let shown = model.oracle_routes.len().min(16);
            for r in model.oracle_routes.iter().take(shown) {
                println!("  oracle: lookup {} — {}", r.lookup, r.reason);
            }
            if model.oracle_routes.len() > shown {
                println!("  ... and {} more", model.oracle_routes.len() - shown);
            }
        }
        Err(e) => {
            println!("compile error = {e}");
        }
    }
    Ok(())
}

fn bump<K: Ord>(map: &mut BTreeMap<K, usize>, key: K) {
    let slot = map.entry(key).or_insert(0);
    *slot = slot.saturating_add(1);
}

fn probe_gsub(gsub: &Gsub<'_>) -> ProbeResult<()> {
    let lookup_list = gsub.lookup_list()?;
    let lookup_count = usize::from(lookup_list.lookup_count());
    println!("GSUB lookup_count = {lookup_count}");

    let mut raw_types: BTreeMap<u16, usize> = BTreeMap::new();
    let mut kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut chain_formats: BTreeMap<u16, usize> = BTreeMap::new();
    let mut single_formats: BTreeMap<u16, usize> = BTreeMap::new();
    let mut seq_formats: BTreeMap<u16, usize> = BTreeMap::new();
    let mut subtables_total = 0usize;

    // SelectedLookupList (Original 16-bit / Extended 32-bit) -> LayoutOffsetArray.
    for lookup in lookup_list.lookups().iter() {
        let lookup = lookup?;
        bump(&mut raw_types, lookup.lookup_type());
        let (kind, count) = classify(
            &lookup,
            &mut chain_formats,
            &mut single_formats,
            &mut seq_formats,
        )?;
        bump(&mut kinds, kind);
        subtables_total = subtables_total.saturating_add(count);
    }
    println!("raw lookup types (type 7 = Extension) = {raw_types:?}");
    println!("effective subtable kinds (extensions unwrapped by subtables()) = {kinds:?}");
    println!("subtables resolved = {subtables_total}");
    println!("ChainContext format distribution = {chain_formats:?}");
    println!("SingleSubst format distribution = {single_formats:?}");
    println!("SequenceContext format distribution = {seq_formats:?}");

    let script_list = gsub.script_list()?;
    let feature_list = gsub.feature_list()?;
    let tags = ScriptTags::from_unicode(Tag::new(b"Latn"));
    let Some(selected) = script_list.select(&tags) else {
        println!("selected script: NONE");
        return Ok(());
    };
    println!(
        "selected script: {} (index {}, fallback {})",
        selected.tag, selected.index, selected.is_fallback
    );
    let script = script_list.get(selected.index)?;
    let Some(lang_sys) = script.default_lang_sys() else {
        println!("default LangSys: NONE");
        return Ok(());
    };
    let lang_sys = lang_sys?;
    println!(
        "default LangSys: feature_index_count = {}",
        lang_sys.feature_index_count()
    );
    for bytes in [b"calt", b"liga", b"clig", b"rlig"] {
        let tag = Tag::new(bytes);
        let Some(feature_index) = lang_sys.feature_index_for_tag(&feature_list, tag) else {
            println!("  feature {tag}: not in LangSys");
            continue;
        };
        let feature = feature_list.get(feature_index)?;
        let indices = feature.lookup_list_indices();
        let mut in_range = 0usize;
        let mut out_of_range = 0usize;
        for raw in indices {
            if usize::from(raw.get()) < lookup_count {
                in_range = in_range.saturating_add(1);
            } else {
                out_of_range = out_of_range.saturating_add(1);
            }
        }
        println!(
            "  feature {tag}: index {feature_index}, lookups {in_range} in range, {out_of_range} out of range -> resolves: {}",
            out_of_range == 0
        );
    }
    Ok(())
}

/// Classify one lookup's subtables; `subtables()` has already unwrapped type 7.
fn classify(
    lookup: &SubstitutionLookup<'_>,
    chain_formats: &mut BTreeMap<u16, usize>,
    single_formats: &mut BTreeMap<u16, usize>,
    seq_formats: &mut BTreeMap<u16, usize>,
) -> ProbeResult<(&'static str, usize)> {
    Ok(match &lookup.subtables()? {
        SubstitutionSubtables::Single(subs) => {
            for sub in subs.iter() {
                match sub? {
                    SingleSubst::Format1(_) => bump(single_formats, 1),
                    SingleSubst::Format2(_) => bump(single_formats, 2),
                    SingleSubst::Format3(_) => bump(single_formats, 3),
                    SingleSubst::Format4(_) => bump(single_formats, 4),
                }
            }
            ("single", subs.len())
        }
        SubstitutionSubtables::Multiple(subs) => ("multiple", subs.len()),
        SubstitutionSubtables::Alternate(subs) => ("alternate", subs.len()),
        SubstitutionSubtables::Ligature(subs) => ("ligature", subs.len()),
        SubstitutionSubtables::Contextual(subs) => {
            for sub in subs.iter() {
                match sub? {
                    SequenceContext::Format1(_) => bump(seq_formats, 1),
                    SequenceContext::Format2(_) => bump(seq_formats, 2),
                    SequenceContext::Format3(_) => bump(seq_formats, 3),
                    SequenceContext::Format4(_) => bump(seq_formats, 4),
                    SequenceContext::Format5(_) => bump(seq_formats, 5),
                    SequenceContext::Format6(_) => bump(seq_formats, 6),
                }
            }
            ("contextual", subs.len())
        }
        SubstitutionSubtables::ChainContextual(subs) => {
            for sub in subs.iter() {
                match sub? {
                    ChainedSequenceContext::Format1(_) => bump(chain_formats, 1),
                    ChainedSequenceContext::Format2(_) => bump(chain_formats, 2),
                    ChainedSequenceContext::Format3(_) => bump(chain_formats, 3),
                    ChainedSequenceContext::Format4(_) => bump(chain_formats, 4),
                    ChainedSequenceContext::Format5(_) => bump(chain_formats, 5),
                }
            }
            ("chain_contextual", subs.len())
        }
        SubstitutionSubtables::Reverse(subs) => ("reverse", subs.len()),
        SubstitutionSubtables::EmptyExtension => ("empty_extension", 0),
    })
}
