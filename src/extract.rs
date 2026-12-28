// SPDX-License-Identifier: Apache-2.0
//! GSUB extraction: the SOLE owner of `read-fonts` types in this crate.
//! All version churn stays here; everything downstream sees the owned IR.
//!
//! Capability boundary (ENDGOAL §3b): accept SingleSubst 1|2,
//! ReverseChainSingleSubst 1 (type 8), Chained/SequenceContext 1|2|3,
//! Coverage/ClassDef 1|2. Everything else is a typed `UnsupportedFormat`
//! via a `_` guard arm — Format4/5/6 type names are never imported, so this
//! compiles however many variants the pinned crate exposes.
//!
//! Extension lookups (raw type 7) are auto-unwrapped by `subtables()`;
//! never hand-walked (§3d). The unwrapped body's format is still subject
//! to the capability boundary.

use std::collections::BTreeSet;

use read_fonts::tables::gsub::{
    ReverseChainSingleSubst, SingleSubst, SubstitutionLookup, SubstitutionSubtables,
};
use read_fonts::tables::layout::{
    ChainedSequenceContext, ClassDef, CoverageTable, ScriptTags, SequenceContext,
    SequenceLookupRecord,
};
use read_fonts::types::{GlyphId, Tag};
use read_fonts::{FontRef, TableProvider};

use crate::ir::{
    Action, ClassDefRanges, Coverage, Gid, Lookup, LookupBody, Pred, Program, ReverseSubtable, Rule,
};
use crate::{CompileError, Fuel, MAX_CLOSURE, MAX_CONTEXT, MAX_LOOKUPS, MAX_RULES};

fn read_err<E: std::fmt::Display>(e: E) -> CompileError {
    CompileError::ReadFonts(format!("{e}"))
}

fn unsupported(what: &'static str, format: u16, lookup: u16) -> CompileError {
    CompileError::UnsupportedFormat {
        what,
        format,
        lookup,
    }
}

/// Checked u32 -> Gid conversion (the one shim for all GID widening, §3a).
fn checked_gid(v: u32) -> Result<Gid, CompileError> {
    u16::try_from(v).map_err(|_| CompileError::ReadFonts(format!("glyph id {v} exceeds u16")))
}

fn gid_of(g: GlyphId) -> Result<Gid, CompileError> {
    checked_gid(g.to_u32())
}

fn records(
    recs: &[SequenceLookupRecord],
    lookup: u16,
    fuel: &mut Fuel,
) -> Result<Vec<Action>, CompileError> {
    let mut out = Vec::with_capacity(recs.len().min(64));
    for r in recs {
        fuel.spend(1)?;
        out.push(Action {
            sequence_index: r.sequence_index(),
            lookup: r.lookup_list_index(),
        });
    }
    let _ = lookup;
    Ok(out)
}

fn cov_ranges(
    cov: &CoverageTable<'_>,
    lookup: u16,
    fuel: &mut Fuel,
) -> Result<Coverage, CompileError> {
    match cov {
        CoverageTable::Format1(f) => {
            let mut pairs = Vec::new();
            for g in f.glyph_array() {
                fuel.spend(1)?;
                let gid = g.get().to_u16();
                pairs.push((gid, gid));
            }
            Ok(Coverage::from_ranges(pairs))
        }
        CoverageTable::Format2(f) => {
            let mut pairs = Vec::new();
            for r in f.range_records() {
                fuel.spend(1)?;
                let s = r.start_glyph_id().to_u16();
                let e = r.end_glyph_id().to_u16();
                if s > e {
                    return Err(CompileError::ReadFonts("coverage range start > end".into()));
                }
                pairs.push((s, e));
            }
            Ok(Coverage::from_ranges(pairs))
        }
        _ => Err(unsupported("coverage", cov.coverage_format(), lookup)),
    }
}

/// Coverage glyphs in coverage order (needed to index rule sets).
fn cov_glyph_list(
    cov: &CoverageTable<'_>,
    lookup: u16,
    fuel: &mut Fuel,
) -> Result<Vec<Gid>, CompileError> {
    let ranges = cov_ranges(cov, lookup, fuel)?;
    let mut out = Vec::new();
    for &(s, e) in &ranges.ranges {
        fuel.spend(u64::from(e) - u64::from(s) + 1)?;
        for g in u32::from(s)..=u32::from(e) {
            out.push(g as Gid);
            if out.len() > 65535 {
                return Err(CompileError::CapExceeded("coverage glyphs"));
            }
        }
    }
    Ok(out)
}

fn classdef_ranges(
    cd: &ClassDef<'_>,
    lookup: u16,
    fuel: &mut Fuel,
) -> Result<ClassDefRanges, CompileError> {
    match cd {
        ClassDef::Format1(f) => {
            fuel.spend(1)?;
            let start = u32::from(f.start_glyph_id().to_u16());
            let mut ranges: Vec<(Gid, Gid, u16)> = Vec::new();
            for (i, c) in f.class_value_array().iter().enumerate() {
                fuel.spend(1)?;
                let cls = c.get();
                if cls == 0 {
                    continue;
                }
                let g = checked_gid(start + i as u32)?;
                match ranges.last_mut() {
                    Some(last)
                        if last.2 == cls && u32::from(last.1).saturating_add(1) == u32::from(g) =>
                    {
                        last.1 = g;
                    }
                    _ => ranges.push((g, g, cls)),
                }
            }
            Ok(ClassDefRanges { ranges })
        }
        ClassDef::Format2(f) => {
            let mut ranges: Vec<(Gid, Gid, u16)> = Vec::new();
            for r in f.class_range_records() {
                fuel.spend(1)?;
                let cls = r.class();
                if cls == 0 {
                    continue;
                }
                let s = r.start_glyph_id().to_u16();
                let e = r.end_glyph_id().to_u16();
                if s > e {
                    return Err(CompileError::ReadFonts("class range start > end".into()));
                }
                ranges.push((s, e, cls));
            }
            ranges.sort_by_key(|&(s, _, _)| s);
            Ok(ClassDefRanges { ranges })
        }
        _ => Err(unsupported("classdef", cd.class_format(), lookup)),
    }
}

fn singleton_preds(glyphs: &[Gid]) -> Vec<Pred> {
    glyphs
        .iter()
        .map(|&g| Pred::Cov(Coverage::singleton(g)))
        .collect()
}

struct Ctx {
    rules_total: usize,
}

impl Ctx {
    fn rule(
        &mut self,
        anchor: Pred,
        input_extra: Vec<Pred>,
        backtrack: Vec<Pred>,
        lookahead: Vec<Pred>,
        actions: Vec<Action>,
        fuel: &mut Fuel,
    ) -> Result<Rule, CompileError> {
        fuel.spend(1)?;
        self.rules_total += 1;
        if self.rules_total > MAX_RULES {
            return Err(CompileError::CapExceeded("rules"));
        }
        let rule = Rule {
            anchor,
            input_extra,
            backtrack,
            lookahead,
            actions,
        };
        if rule.context_len() > MAX_CONTEXT {
            return Err(CompileError::CapExceeded("context"));
        }
        Ok(rule)
    }
}

fn chain_subtable(
    s: &ChainedSequenceContext<'_>,
    idx: u16,
    program: &mut Program,
    ctx: &mut Ctx,
    fuel: &mut Fuel,
) -> Result<Vec<Rule>, CompileError> {
    match s {
        ChainedSequenceContext::Format1(f) => {
            let cov = f.coverage().map_err(read_err)?;
            let glyphs = cov_glyph_list(&cov, idx, fuel)?;
            let mut rules = Vec::new();
            for (set_idx, item) in f.chained_seq_rule_sets().iter().enumerate() {
                let Some(item) = item else { continue };
                let set = item.map_err(read_err)?;
                let Some(&anchor_g) = glyphs.get(set_idx) else {
                    return Err(CompileError::ReadFonts(
                        "chain1 rule set without coverage glyph".into(),
                    ));
                };
                for r in set.chained_seq_rules().iter() {
                    let r = r.map_err(read_err)?;
                    let bt: Vec<Gid> = r
                        .backtrack_sequence()
                        .iter()
                        .map(|g| g.get().to_u16())
                        .collect();
                    let inp: Vec<Gid> = r
                        .input_sequence()
                        .iter()
                        .map(|g| g.get().to_u16())
                        .collect();
                    let la: Vec<Gid> = r
                        .lookahead_sequence()
                        .iter()
                        .map(|g| g.get().to_u16())
                        .collect();
                    rules.push(ctx.rule(
                        Pred::Cov(Coverage::singleton(anchor_g)),
                        singleton_preds(&inp),
                        singleton_preds(&bt),
                        singleton_preds(&la),
                        records(r.seq_lookup_records(), idx, fuel)?,
                        fuel,
                    )?);
                }
            }
            Ok(rules)
        }
        ChainedSequenceContext::Format2(f) => {
            let bt_def = classdef_ranges(&f.backtrack_class_def().map_err(read_err)?, idx, fuel)?;
            let in_def = classdef_ranges(&f.input_class_def().map_err(read_err)?, idx, fuel)?;
            let la_def = classdef_ranges(&f.lookahead_class_def().map_err(read_err)?, idx, fuel)?;
            let bt_id = program.class_defs.len();
            program.class_defs.push(bt_def);
            let in_id = program.class_defs.len();
            program.class_defs.push(in_def);
            let la_id = program.class_defs.len();
            program.class_defs.push(la_def);
            let cls_preds = |seq: &[read_fonts::types::BigEndian<u16>], def: usize| -> Vec<Pred> {
                seq.iter()
                    .map(|c| Pred::ClassEq {
                        def,
                        class: c.get(),
                    })
                    .collect()
            };
            let mut rules = Vec::new();
            for (set_idx, item) in f.chained_class_seq_rule_sets().iter().enumerate() {
                let Some(item) = item else { continue };
                let set = item.map_err(read_err)?;
                let anchor_class = u16::try_from(set_idx)
                    .map_err(|_| CompileError::ReadFonts("class rule set index overflow".into()))?;
                for r in set.chained_class_seq_rules().iter() {
                    let r = r.map_err(read_err)?;
                    rules.push(ctx.rule(
                        Pred::ClassEq {
                            def: in_id,
                            class: anchor_class,
                        },
                        cls_preds(r.input_sequence(), in_id),
                        cls_preds(r.backtrack_sequence(), bt_id),
                        cls_preds(r.lookahead_sequence(), la_id),
                        records(r.seq_lookup_records(), idx, fuel)?,
                        fuel,
                    )?);
                }
            }
            Ok(rules)
        }
        ChainedSequenceContext::Format3(f) => {
            let mut bt: Vec<Pred> = Vec::new();
            for c in f.backtrack_coverages().iter() {
                let c = c.map_err(read_err)?;
                bt.push(Pred::Cov(cov_ranges(&c, idx, fuel)?));
            }
            let mut inp: Vec<Pred> = Vec::new();
            for c in f.input_coverages().iter() {
                let c = c.map_err(read_err)?;
                inp.push(Pred::Cov(cov_ranges(&c, idx, fuel)?));
            }
            let mut la: Vec<Pred> = Vec::new();
            for c in f.lookahead_coverages().iter() {
                let c = c.map_err(read_err)?;
                la.push(Pred::Cov(cov_ranges(&c, idx, fuel)?));
            }
            let Some(anchor) = inp.first().cloned() else {
                return Err(CompileError::ReadFonts("chain3 with empty input".into()));
            };
            let extra = inp.into_iter().skip(1).collect();
            Ok(vec![ctx.rule(
                anchor,
                extra,
                bt,
                la,
                records(f.seq_lookup_records(), idx, fuel)?,
                fuel,
            )?])
        }
        _ => Err(unsupported("chained-context", s.format(), idx)),
    }
}

fn seq_subtable(
    s: &SequenceContext<'_>,
    idx: u16,
    program: &mut Program,
    ctx: &mut Ctx,
    fuel: &mut Fuel,
) -> Result<Vec<Rule>, CompileError> {
    match s {
        SequenceContext::Format1(f) => {
            let cov = f.coverage().map_err(read_err)?;
            let glyphs = cov_glyph_list(&cov, idx, fuel)?;
            let mut rules = Vec::new();
            for (set_idx, item) in f.seq_rule_sets().iter().enumerate() {
                let Some(item) = item else { continue };
                let set = item.map_err(read_err)?;
                let Some(&anchor_g) = glyphs.get(set_idx) else {
                    return Err(CompileError::ReadFonts(
                        "seq1 rule set without coverage glyph".into(),
                    ));
                };
                for r in set.seq_rules().iter() {
                    let r = r.map_err(read_err)?;
                    let inp: Vec<Gid> = r
                        .input_sequence()
                        .iter()
                        .map(|g| g.get().to_u16())
                        .collect();
                    rules.push(ctx.rule(
                        Pred::Cov(Coverage::singleton(anchor_g)),
                        singleton_preds(&inp),
                        vec![],
                        vec![],
                        records(r.seq_lookup_records(), idx, fuel)?,
                        fuel,
                    )?);
                }
            }
            Ok(rules)
        }
        SequenceContext::Format2(f) => {
            let in_def = classdef_ranges(&f.class_def().map_err(read_err)?, idx, fuel)?;
            let in_id = program.class_defs.len();
            program.class_defs.push(in_def);
            let mut rules = Vec::new();
            for (set_idx, item) in f.class_seq_rule_sets().iter().enumerate() {
                let Some(item) = item else { continue };
                let set = item.map_err(read_err)?;
                let anchor_class = u16::try_from(set_idx)
                    .map_err(|_| CompileError::ReadFonts("class rule set index overflow".into()))?;
                for r in set.class_seq_rules().iter() {
                    let r = r.map_err(read_err)?;
                    let extra: Vec<Pred> = r
                        .input_sequence()
                        .iter()
                        .map(|c| Pred::ClassEq {
                            def: in_id,
                            class: c.get(),
                        })
                        .collect();
                    rules.push(ctx.rule(
                        Pred::ClassEq {
                            def: in_id,
                            class: anchor_class,
                        },
                        extra,
                        vec![],
                        vec![],
                        records(r.seq_lookup_records(), idx, fuel)?,
                        fuel,
                    )?);
                }
            }
            Ok(rules)
        }
        SequenceContext::Format3(f) => {
            let mut inp: Vec<Pred> = Vec::new();
            for c in f.coverages().iter() {
                let c = c.map_err(read_err)?;
                inp.push(Pred::Cov(cov_ranges(&c, idx, fuel)?));
            }
            let Some(anchor) = inp.first().cloned() else {
                return Err(CompileError::ReadFonts("seq3 with empty input".into()));
            };
            Ok(vec![ctx.rule(
                anchor,
                inp.into_iter().skip(1).collect(),
                vec![],
                vec![],
                records(f.seq_lookup_records(), idx, fuel)?,
                fuel,
            )?])
        }
        _ => Err(unsupported("sequence-context", s.format(), idx)),
    }
}

fn single_subtable(
    s: &SingleSubst<'_>,
    idx: u16,
    fuel: &mut Fuel,
) -> Result<Vec<(Gid, Gid)>, CompileError> {
    match s {
        SingleSubst::Format1(f) => {
            let cov = f.coverage().map_err(read_err)?;
            let glyphs = cov_glyph_list(&cov, idx, fuel)?;
            let delta = i32::from(f.delta_glyph_id());
            let mut map = Vec::with_capacity(glyphs.len());
            for g in glyphs {
                fuel.spend(1)?;
                // Checked delta math (SR-1): overflow is a typed error,
                // never a silent wrap or `as u16` truncation.
                let v = i32::from(g)
                    .checked_add(delta)
                    .ok_or_else(|| CompileError::ReadFonts("single delta overflow".into()))?;
                let out = u16::try_from(v)
                    .map_err(|_| CompileError::ReadFonts("single delta out of gid range".into()))?;
                map.push((g, out));
            }
            Ok(map)
        }
        SingleSubst::Format2(f) => {
            let cov = f.coverage().map_err(read_err)?;
            let glyphs = cov_glyph_list(&cov, idx, fuel)?;
            let subs = f.substitute_glyph_ids();
            let mut map = Vec::new();
            for (i, &g) in glyphs.iter().enumerate() {
                fuel.spend(1)?;
                let Some(outp) = subs.get(i) else {
                    return Err(CompileError::ReadFonts(
                        "single2 glyph count mismatch".into(),
                    ));
                };
                map.push((g, outp.get().to_u16()));
            }
            Ok(map)
        }
        _ => Err(unsupported("single", s.subst_format(), idx)),
    }
}

fn reverse_subtable(
    s: &ReverseChainSingleSubst<'_>,
    idx: u16,
    fuel: &mut Fuel,
) -> Result<ReverseSubtable, CompileError> {
    match s {
        ReverseChainSingleSubst::Format1(f) => {
            let bt_count = usize::from(f.backtrack_glyph_count());
            let la_count = usize::from(f.lookahead_glyph_count());
            // Context cap checked before allocating the context arrays.
            let context_len = 1usize
                .checked_add(bt_count)
                .and_then(|n| n.checked_add(la_count))
                .ok_or(CompileError::CapExceeded("context"))?;
            if context_len > MAX_CONTEXT {
                return Err(CompileError::CapExceeded("context"));
            }
            let cov = f.coverage().map_err(read_err)?;
            let input_coverage = cov_ranges(&cov, idx, fuel)?;
            let mut backtrack_coverages = Vec::with_capacity(bt_count);
            for c in f.backtrack_coverages().iter() {
                fuel.spend(1)?;
                let c = c.map_err(read_err)?;
                backtrack_coverages.push(cov_ranges(&c, idx, fuel)?);
            }
            let mut lookahead_coverages = Vec::with_capacity(la_count);
            for c in f.lookahead_coverages().iter() {
                fuel.spend(1)?;
                let c = c.map_err(read_err)?;
                lookahead_coverages.push(cov_ranges(&c, idx, fuel)?);
            }
            let declared = usize::from(f.glyph_count());
            let raw_subs = f.substitute_glyph_ids();
            if declared != raw_subs.len() {
                return Err(CompileError::ReadFonts(
                    "reverse glyph count mismatch".into(),
                ));
            }
            let population = usize::try_from(input_coverage.population()).map_err(|_| {
                CompileError::ReadFonts("reverse coverage population overflow".into())
            })?;
            if population != raw_subs.len() {
                return Err(CompileError::ReadFonts(
                    "reverse substitute count mismatch".into(),
                ));
            }
            let mut substitutes = Vec::with_capacity(raw_subs.len());
            for g in raw_subs {
                fuel.spend(1)?;
                substitutes.push(g.get().to_u16());
            }
            let table = ReverseSubtable {
                input_coverage,
                backtrack_coverages,
                lookahead_coverages,
                substitutes,
            };
            table.validate()?;
            Ok(table)
        }
        _ => Err(unsupported("reverse-chain-single", s.subst_format(), idx)),
    }
}

fn parse_lookup(
    lookup: &SubstitutionLookup<'_>,
    idx: u16,
    program: &mut Program,
    ctx: &mut Ctx,
    fuel: &mut Fuel,
) -> Result<Lookup, CompileError> {
    fuel.spend(1)?;
    let raw_type = lookup.lookup_type();
    let flags = lookup.lookup_flag().to_bits();
    let body = match &lookup.subtables().map_err(read_err)? {
        SubstitutionSubtables::Single(subs) => {
            let mut maps = Vec::new();
            for sub in subs.iter() {
                let sub = sub.map_err(read_err)?;
                maps.push(single_subtable(&sub, idx, fuel)?);
            }
            LookupBody::Single(maps)
        }
        SubstitutionSubtables::Contextual(subs) => {
            let mut tables = Vec::new();
            for sub in subs.iter() {
                let sub = sub.map_err(read_err)?;
                tables.push(seq_subtable(&sub, idx, program, ctx, fuel)?);
            }
            LookupBody::Contextual(tables)
        }
        SubstitutionSubtables::ChainContextual(subs) => {
            let mut tables = Vec::new();
            for sub in subs.iter() {
                let sub = sub.map_err(read_err)?;
                tables.push(chain_subtable(&sub, idx, program, ctx, fuel)?);
            }
            LookupBody::Contextual(tables)
        }
        SubstitutionSubtables::Reverse(subs) => {
            let mut tables = Vec::new();
            for sub in subs.iter() {
                let sub = sub.map_err(read_err)?;
                tables.push(reverse_subtable(&sub, idx, fuel)?);
            }
            LookupBody::Reverse(tables)
        }
        SubstitutionSubtables::EmptyExtension => LookupBody::EmptyExtension,
        SubstitutionSubtables::Multiple(_)
        | SubstitutionSubtables::Alternate(_)
        | SubstitutionSubtables::Ligature(_) => LookupBody::NonPerCell { raw_type },
    };
    Ok(Lookup {
        index: idx,
        raw_type,
        flags,
        body,
    })
}

/// Extract the reachable GSUB closure for the enabled ligature features
/// (calt/liga/clig/rlig + required feature) from raw font bytes.
pub fn extract(font_bytes: &[u8], fuel: &mut Fuel) -> Result<Program, CompileError> {
    let font = FontRef::new(font_bytes).map_err(read_err)?;
    let num_glyphs = font.selected_maxp().map_err(read_err)?.num_glyphs();
    if num_glyphs > u32::from(u16::MAX) {
        return Err(CompileError::TooManyGlyphs(num_glyphs));
    }
    // cmap image: glyphs that can actually appear as raw terminal input.
    // Alternate/spacer glyphs (never in cmap) are excluded so the
    // pattern-state BFS alphabet stays small; .notdef (0) is included.
    let mut raw_set: BTreeSet<Gid> = BTreeSet::new();
    if let Ok(cmap) = font.cmap() {
        raw_set.insert(0);
        if let Some((_, _, sub)) = cmap.best_subtable() {
            // Iterate the subtable's actual mappings (pruned to valid
            // char/glyph ranges by read-fonts) and charge fuel per pair.
            let limits = read_fonts::tables::cmap::CmapIterLimits {
                max_char: 0x10FFFF,
                glyph_count: num_glyphs,
            };
            for (_cp, g) in sub.iter_with_limits(limits) {
                fuel.spend(1)?;
                if let Ok(gid) = checked_gid(g.to_u32()) {
                    raw_set.insert(gid);
                }
            }
        }
    }
    let raw_glyphs: Vec<Gid> = raw_set.into_iter().collect();
    let gsub = font.gsub().map_err(|_| CompileError::NoEnabledFeatures)?;
    let lookup_list = gsub.lookup_list().map_err(read_err)?;
    let lookup_count = usize::from(lookup_list.lookup_count());
    if lookup_count > MAX_LOOKUPS {
        return Err(CompileError::CapExceeded("lookups"));
    }
    let script_list = gsub.script_list().map_err(read_err)?;
    let feature_list = gsub.feature_list().map_err(read_err)?;
    let tags = ScriptTags::from_unicode(Tag::new(b"Latn"));
    let Some(selected) = script_list.select(&tags) else {
        return Err(CompileError::NoEnabledFeatures);
    };
    let script = script_list.get(selected.index).map_err(read_err)?;
    let Some(lang_sys) = script.default_lang_sys() else {
        return Err(CompileError::NoEnabledFeatures);
    };
    let lang_sys = lang_sys.map_err(read_err)?;

    // Enabled features, sorted ascending by lookup index (stage order).
    let mut seeds_set: BTreeSet<u16> = BTreeSet::new();
    let required = lang_sys.required_feature_index();
    if required != 0xFFFF {
        if let Ok(feat) = feature_list.get(required) {
            for x in feat.lookup_list_indices() {
                seeds_set.insert(x.get());
            }
        }
    }
    for tag in [b"calt", b"liga", b"clig", b"rlig"] {
        let tag = Tag::new(tag);
        if let Some(fi) = lang_sys.feature_index_for_tag(&feature_list, tag) {
            let feat = feature_list.get(fi).map_err(read_err)?;
            for x in feat.lookup_list_indices() {
                seeds_set.insert(x.get());
            }
        }
    }
    if seeds_set.is_empty() {
        return Err(CompileError::NoEnabledFeatures);
    }

    let mut program = Program {
        num_glyphs,
        class_defs: Vec::new(),
        lookups: vec![None; lookup_count],
        feature_lookups: seeds_set.iter().copied().collect(),
        raw_glyphs,
    };
    let mut ctx = Ctx { rules_total: 0 };

    // Iterative closure walk (explicit stack).
    let mut visited: BTreeSet<u16> = BTreeSet::new();
    let mut stack: Vec<u16> = program.feature_lookups.clone();
    while let Some(idx) = stack.pop() {
        if !visited.insert(idx) {
            continue;
        }
        if visited.len() > MAX_CLOSURE {
            return Err(CompileError::CapExceeded("closure"));
        }
        if usize::from(idx) >= lookup_count {
            return Err(CompileError::ReadFonts(format!(
                "lookup index {idx} out of range"
            )));
        }
        let lookup = lookup_list
            .lookups()
            .get(usize::from(idx))
            .map_err(read_err)?;
        let parsed = parse_lookup(&lookup, idx, &mut program, &mut ctx, fuel)?;
        if let LookupBody::Contextual(subs) = &parsed.body {
            for sub in subs {
                for rule in sub {
                    for a in &rule.actions {
                        fuel.spend(1)?;
                        stack.push(a.lookup);
                    }
                }
            }
        }
        program.lookups[usize::from(idx)] = Some(parsed);
    }
    Ok(program)
}

// Keep `gid_of` referenced under all cfgs (checked-conversion shim).
#[allow(dead_code)]
fn _gid_shim(g: GlyphId) -> Result<Gid, CompileError> {
    gid_of(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Tier, compile_font, compile_font_with_options};

    // ---- minimal synthetic font builder (crafted fixtures, Phase 1) ----
    fn w16(v: u16) -> Vec<u8> {
        v.to_be_bytes().to_vec()
    }
    fn w32(v: u32) -> Vec<u8> {
        v.to_be_bytes().to_vec()
    }
    fn w24(v: u32) -> Vec<u8> {
        vec![(v >> 16) as u8, (v >> 8) as u8, v as u8]
    }
    fn cat(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.iter().flatten().copied().collect()
    }
    fn offs_from(start: usize, blobs: &[Vec<u8>]) -> Vec<u16> {
        let mut out = Vec::new();
        let mut cur = start;
        for b in blobs {
            out.push(cur as u16);
            cur += b.len();
        }
        out
    }

    fn cov1(glyphs: &[u16]) -> Vec<u8> {
        let mut v = w16(1);
        v.extend(w16(glyphs.len() as u16));
        for g in glyphs {
            v.extend(w16(*g));
        }
        v
    }
    fn cov2(ranges: &[(u16, u16)]) -> Vec<u8> {
        let mut v = w16(2);
        v.extend(w16(ranges.len() as u16));
        for (i, &(s, e)) in ranges.iter().enumerate() {
            v.extend(w16(s));
            v.extend(w16(e));
            v.extend(w16(i as u16));
        }
        v
    }
    fn cov3(glyphs: &[u32]) -> Vec<u8> {
        let mut v = w16(3);
        v.extend(w24(glyphs.len() as u32));
        for g in glyphs {
            v.extend(w24(*g));
        }
        v
    }
    fn cov4_min() -> Vec<u8> {
        cat(&[w16(4), w24(0)])
    }
    fn classdef1(start: u16, classes: &[u16]) -> Vec<u8> {
        let mut v = w16(1);
        v.extend(w16(start));
        v.extend(w16(classes.len() as u16));
        for c in classes {
            v.extend(w16(*c));
        }
        v
    }
    fn classdef2(ranges: &[(u16, u16, u16)]) -> Vec<u8> {
        let mut v = w16(2);
        v.extend(w16(ranges.len() as u16));
        for &(s, e, c) in ranges {
            v.extend(w16(s));
            v.extend(w16(e));
            v.extend(w16(c));
        }
        v
    }
    fn classdef3_min() -> Vec<u8> {
        cat(&[w16(3), w24(10), w24(1), w24(1)])
    }
    fn classdef4_min() -> Vec<u8> {
        cat(&[w16(4), w24(0)])
    }
    fn rec_bytes(recs: &[(u16, u16)]) -> Vec<u8> {
        let mut v = Vec::new();
        for &(s, l) in recs {
            v.extend(w16(s));
            v.extend(w16(l));
        }
        v
    }
    fn single1(cov: Vec<u8>, delta: i16) -> Vec<u8> {
        cat(&[w16(1), w16(6), w16(delta as u16), cov])
    }
    fn single2(cov: Vec<u8>, subs: &[u16]) -> Vec<u8> {
        // layout: fmt, covOff, glyphCount, substituteGlyphIDs[], coverage
        let mut v = cat(&[
            w16(2),
            w16((6 + 2 * subs.len()) as u16),
            w16(subs.len() as u16),
        ]);
        for s in subs {
            v.extend(w16(*s));
        }
        v.extend(cov);
        v
    }
    fn single3(cov: Vec<u8>, delta: u32) -> Vec<u8> {
        cat(&[w16(3), w32(9), w24(delta), cov])
    }
    fn single4(cov: Vec<u8>, subs: &[u32]) -> Vec<u8> {
        let mut v = cat(&[
            w16(4),
            w32((9 + 3 * subs.len()) as u32),
            w24(subs.len() as u32),
        ]);
        for s in subs {
            v.extend(w24(*s));
        }
        v.extend(cov);
        v
    }
    fn reverse1(
        cov: Vec<u8>,
        backtrack: Vec<Vec<u8>>,
        lookahead: Vec<Vec<u8>>,
        subs: &[u16],
    ) -> Vec<u8> {
        // fmt, covOff, btCount, btOffs[], laCount, laOffs[], glyphCount,
        // substituteGlyphIDs[], then coverage tables.
        let bt_count = backtrack.len();
        let la_count = lookahead.len();
        let header = 10 + 2 * bt_count + 2 * la_count + 2 * subs.len();
        let mut blobs = Vec::new();
        blobs.push(cov);
        blobs.extend(backtrack);
        blobs.extend(lookahead);
        let offsets = offs_from(header, &blobs);
        let mut v = cat(&[w16(1), w16(offsets[0]), w16(bt_count as u16)]);
        for o in &offsets[1..1 + bt_count] {
            v.extend(w16(*o));
        }
        v.extend(w16(la_count as u16));
        for o in &offsets[1 + bt_count..1 + bt_count + la_count] {
            v.extend(w16(*o));
        }
        v.extend(w16(subs.len() as u16));
        for s in subs {
            v.extend(w16(*s));
        }
        for b in &blobs {
            v.extend(b);
        }
        v
    }
    fn ruleset(rules: &[Vec<u8>]) -> Vec<u8> {
        let mut v = w16(rules.len() as u16);
        let start = 2 + 2 * rules.len();
        for o in offs_from(start, rules) {
            v.extend(w16(o));
        }
        for r in rules {
            v.extend(r);
        }
        v
    }
    fn empty_ruleset() -> Vec<u8> {
        w16(0)
    }
    fn chain_rule(bt: &[u16], inp: &[u16], la: &[u16], recs: &[(u16, u16)]) -> Vec<u8> {
        let mut v = w16(bt.len() as u16);
        for g in bt {
            v.extend(w16(*g));
        }
        v.extend(w16(inp.len() as u16));
        for g in inp {
            v.extend(w16(*g));
        }
        v.extend(w16(la.len() as u16));
        for g in la {
            v.extend(w16(*g));
        }
        v.extend(w16(recs.len() as u16));
        v.extend(rec_bytes(recs));
        v
    }
    fn seq_rule(inp: &[u16], recs: &[(u16, u16)]) -> Vec<u8> {
        let mut v = w16(inp.len() as u16);
        v.extend(w16(recs.len() as u16));
        for g in inp {
            v.extend(w16(*g));
        }
        v.extend(rec_bytes(recs));
        v
    }
    fn chain1(cov: Vec<u8>, sets: Vec<Vec<u8>>) -> Vec<u8> {
        let header = 6 + 2 * sets.len();
        let mut v = cat(&[w16(1), w16(header as u16), w16(sets.len() as u16)]);
        let mut cur = header + cov.len();
        for s in &sets {
            v.extend(w16(cur as u16));
            cur += s.len();
        }
        v.extend(&cov);
        for s in &sets {
            v.extend(s);
        }
        v
    }
    fn chain2(
        cov: Vec<u8>,
        btcd: Vec<u8>,
        incd: Vec<u8>,
        lacd: Vec<u8>,
        sets: Vec<Vec<u8>>,
    ) -> Vec<u8> {
        let header = 12 + 2 * sets.len();
        let mut v = w16(2);
        let mut cur = header;
        for b in [&cov, &btcd, &incd, &lacd] {
            v.extend(w16(cur as u16));
            cur += b.len();
        }
        v.extend(w16(sets.len() as u16));
        for s in &sets {
            v.extend(w16(cur as u16));
            cur += s.len();
        }
        for b in [&cov, &btcd, &incd, &lacd] {
            v.extend(b);
        }
        for s in &sets {
            v.extend(s);
        }
        v
    }
    fn chain3(
        bt: Vec<Vec<u8>>,
        inp: Vec<Vec<u8>>,
        la: Vec<Vec<u8>>,
        recs: &[(u16, u16)],
    ) -> Vec<u8> {
        // layout: fmt, btCount, btOff[], inCount, inOff[], laCount, laOff[], seqCount, recs, blobs(bt,la,inp)
        let header = 10 + 2 * (bt.len() + inp.len() + la.len()) + 4 * recs.len();
        let mut v = w16(3);
        let blobs: Vec<Vec<u8>> = bt
            .iter()
            .chain(la.iter())
            .chain(inp.iter())
            .cloned()
            .collect();
        let mut off = header;
        let mut offs: Vec<u16> = Vec::new();
        for b in &blobs {
            offs.push(off as u16);
            off += b.len();
        }
        v.extend(w16(bt.len() as u16));
        for o in &offs[0..bt.len()] {
            v.extend(w16(*o));
        }
        v.extend(w16(inp.len() as u16));
        let inp_off_start = bt.len() + la.len();
        for o in &offs[inp_off_start..] {
            v.extend(w16(*o));
        }
        v.extend(w16(la.len() as u16));
        for o in &offs[bt.len()..bt.len() + la.len()] {
            v.extend(w16(*o));
        }
        v.extend(w16(recs.len() as u16));
        v.extend(rec_bytes(recs));
        for b in &blobs {
            v.extend(b);
        }
        v
    }
    fn seq1(cov: Vec<u8>, sets: Vec<Vec<u8>>) -> Vec<u8> {
        let header = 6 + 2 * sets.len();
        let mut v = cat(&[w16(1), w16(header as u16), w16(sets.len() as u16)]);
        let mut cur = header + cov.len();
        for s in &sets {
            v.extend(w16(cur as u16));
            cur += s.len();
        }
        v.extend(&cov);
        for s in &sets {
            v.extend(s);
        }
        v
    }
    fn seq2(cov: Vec<u8>, cd: Vec<u8>, sets: Vec<Vec<u8>>) -> Vec<u8> {
        let header = 8 + 2 * sets.len();
        let mut v = cat(&[
            w16(2),
            w16(header as u16),
            w16((header + cov.len()) as u16),
            w16(sets.len() as u16),
        ]);
        let mut cur = header + cov.len() + cd.len();
        for s in &sets {
            v.extend(w16(cur as u16));
            cur += s.len();
        }
        v.extend(&cov);
        v.extend(&cd);
        for s in &sets {
            v.extend(s);
        }
        v
    }
    fn seq3(covs: Vec<Vec<u8>>, recs: &[(u16, u16)]) -> Vec<u8> {
        let header = 6 + 2 * covs.len() + 4 * recs.len();
        let mut v = cat(&[w16(3), w16(covs.len() as u16), w16(recs.len() as u16)]);
        for o in offs_from(header, &covs) {
            v.extend(w16(o));
        }
        v.extend(rec_bytes(recs));
        for c in &covs {
            v.extend(c);
        }
        v
    }
    fn ext_subtable(inner: Vec<u8>, ty: u16) -> Vec<u8> {
        cat(&[w16(1), w16(ty), w32(8), inner])
    }
    fn lookup_blob(ty: u16, subs: Vec<Vec<u8>>) -> Vec<u8> {
        let header = 6 + 2 * subs.len();
        let mut v = cat(&[w16(ty), w16(0), w16(subs.len() as u16)]);
        for o in offs_from(header, &subs) {
            v.extend(w16(o));
        }
        for s in &subs {
            v.extend(s);
        }
        v
    }

    fn build_font(lookups: &[(u16, Vec<Vec<u8>>)], calt: &[u16], corrupt: bool) -> Vec<u8> {
        // LookupList
        let blobs: Vec<Vec<u8>> = lookups
            .iter()
            .map(|(t, s)| lookup_blob(*t, s.clone()))
            .collect();
        let mut lookup_list = w16(blobs.len() as u16);
        for o in offs_from(2 + 2 * blobs.len(), &blobs) {
            lookup_list.extend(w16(o));
        }
        if corrupt && !blobs.is_empty() {
            lookup_list[2] = 0xFF;
            lookup_list[3] = 0xF0;
        }
        for b in &blobs {
            lookup_list.extend(b);
        }
        // ScriptList -> Script -> LangSys
        let mut script_list = w16(1);
        script_list.extend(b"latn");
        script_list.extend(w16(8));
        let lang_sys = cat(&[w16(0), w16(0xFFFF), w16(1), w16(0)]);
        let mut script = cat(&[w16(4), w16(0), lang_sys]);
        script_list.append(&mut script);
        // FeatureList -> Feature(calt)
        let mut feature_list = w16(1);
        feature_list.extend(b"calt");
        feature_list.extend(w16(8));
        let mut feature = cat(&[w16(0), w16(calt.len() as u16)]);
        for i in calt {
            feature.extend(w16(*i));
        }
        feature_list.append(&mut feature);
        // GSUB header + tables
        let script_off = 10u16;
        let feature_off = script_off + script_list.len() as u16;
        let lookup_off = feature_off + feature_list.len() as u16;
        let mut gsub = cat(&[
            w16(1),
            w16(0),
            w16(script_off),
            w16(feature_off),
            w16(lookup_off),
        ]);
        gsub.extend(&script_list);
        gsub.extend(&feature_list);
        gsub.extend(&lookup_list);
        // maxp (v1.0, num_glyphs = 200)
        let mut maxp = vec![0u8; 34];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&200u16.to_be_bytes());
        // SFNT directory
        let dir_len = 12 + 16 * 2;
        let gsub_off = dir_len as u32;
        let maxp_off = gsub_off + gsub.len() as u32;
        let mut font = Vec::new();
        font.extend(w32(0x0001_0000));
        font.extend(w16(2));
        font.extend(w16(0));
        font.extend(w16(0));
        font.extend(w16(0));
        for (tag, off, len) in [
            (b"GSUB", gsub_off, gsub.len() as u32),
            (b"maxp", maxp_off, maxp.len() as u32),
        ] {
            font.extend(tag);
            font.extend(w32(0));
            font.extend(w32(off));
            font.extend(w32(len));
        }
        font.extend(&gsub);
        font.extend(&maxp);
        font
    }

    fn unsupported_font(sub: Vec<u8>, ty: u16) -> Vec<u8> {
        build_font(&[(ty, vec![sub])], &[0], false)
    }

    #[test]
    fn rejects_single_format3() {
        let bytes = unsupported_font(single3(cov1(&[10]), 5), 1);
        assert!(matches!(
            compile_font(&bytes),
            Err(CompileError::UnsupportedFormat { format: 3, .. })
        ));
    }

    #[test]
    fn rejects_single_format4() {
        let bytes = unsupported_font(single4(cov1(&[10]), &[100]), 1);
        assert!(matches!(
            compile_font(&bytes),
            Err(CompileError::UnsupportedFormat { format: 4, .. })
        ));
    }

    #[test]
    fn rejects_chain_format4_and_5() {
        let c4 = cat(&[w16(4), w32(0), w24(0)]);
        assert!(matches!(
            compile_font(&unsupported_font(c4, 6)),
            Err(CompileError::UnsupportedFormat { format: 4, .. })
        ));
        let c5 = cat(&[w16(5), w32(0), w32(0), w32(0), w32(0), w24(0)]);
        assert!(matches!(
            compile_font(&unsupported_font(c5, 6)),
            Err(CompileError::UnsupportedFormat { format: 5, .. })
        ));
    }

    #[test]
    fn rejects_sequence_format4_5_6() {
        let s4 = cat(&[w16(4), w32(0), w24(0)]);
        assert!(matches!(
            compile_font(&unsupported_font(s4, 5)),
            Err(CompileError::UnsupportedFormat { format: 4, .. })
        ));
        let s5 = cat(&[w16(5), w32(0), w32(0), w24(0)]);
        assert!(matches!(
            compile_font(&unsupported_font(s5, 5)),
            Err(CompileError::UnsupportedFormat { format: 5, .. })
        ));
        let s6 = cat(&[w16(6), w16(0), w16(0)]);
        assert!(matches!(
            compile_font(&unsupported_font(s6, 5)),
            Err(CompileError::UnsupportedFormat { format: 6, .. })
        ));
    }

    #[test]
    fn rejects_coverage_format3_via_chain3() {
        let sub = chain3(vec![cov3(&[11])], vec![cov1(&[10])], vec![], &[]);
        assert!(matches!(
            compile_font(&unsupported_font(sub, 6)),
            Err(CompileError::UnsupportedFormat {
                what: "coverage",
                format: 3,
                ..
            })
        ));
    }

    #[test]
    fn rejects_coverage_format4_via_chain3() {
        let sub = chain3(vec![cov4_min()], vec![cov1(&[10])], vec![], &[]);
        assert!(matches!(
            compile_font(&unsupported_font(sub, 6)),
            Err(CompileError::UnsupportedFormat {
                what: "coverage",
                format: 4,
                ..
            })
        ));
    }

    #[test]
    fn rejects_classdef_format3_via_chain2() {
        let sub = chain2(
            cov1(&[10]),
            classdef3_min(),
            classdef2(&[(10, 10, 1)]),
            classdef2(&[(12, 12, 1)]),
            vec![],
        );
        assert!(matches!(
            compile_font(&unsupported_font(sub, 6)),
            Err(CompileError::UnsupportedFormat {
                what: "classdef",
                format: 3,
                ..
            })
        ));
    }

    #[test]
    fn rejects_classdef_format4_via_chain2() {
        let sub = chain2(
            cov1(&[10]),
            classdef4_min(),
            classdef2(&[(10, 10, 1)]),
            classdef2(&[(12, 12, 1)]),
            vec![],
        );
        assert!(matches!(
            compile_font(&unsupported_font(sub, 6)),
            Err(CompileError::UnsupportedFormat {
                what: "classdef",
                format: 4,
                ..
            })
        ));
    }

    #[test]
    fn type7_in_calt_auto_unwraps() {
        // Raw type 7 wrapping an accepted SingleSubst Format2.
        let bytes = build_font(
            &[(7, vec![ext_subtable(single2(cov1(&[10]), &[100]), 1)])],
            &[0],
            false,
        );
        let model = compile_font_with_options(
            &bytes,
            crate::CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        let m = model.machine.unwrap();
        let (o, _) = m.step(m.initial_state(), m.class_of(10));
        assert_eq!(o, 100);
    }

    #[test]
    fn type7_wrapping_unsupported_format_rejected() {
        let c4 = cat(&[w16(4), w32(0), w24(0)]);
        let bytes = build_font(&[(7, vec![ext_subtable(c4, 6)])], &[0], false);
        assert!(matches!(
            compile_font(&bytes),
            Err(CompileError::UnsupportedFormat { format: 4, .. })
        ));
    }

    #[test]
    fn malformed_lookup_offset_is_typed_error() {
        let bytes = build_font(&[(1, vec![single2(cov1(&[10]), &[100])])], &[0], true);
        assert!(matches!(
            compile_font(&bytes),
            Err(CompileError::ReadFonts(_))
        ));
    }

    #[test]
    fn valid_accepted_formats_compile() {
        // ChainFormat3 -> SingleFormat2
        let bytes = build_font(
            &[
                (
                    6,
                    vec![chain3(
                        vec![cov1(&[11])],
                        vec![cov1(&[10])],
                        vec![cov1(&[12])],
                        &[(0, 1)],
                    )],
                ),
                (1, vec![single2(cov1(&[10]), &[100])]),
            ],
            &[0],
            false,
        );
        assert_eq!(compile_font(&bytes).unwrap().tier, Tier::Transducer);

        // ChainFormat1
        let bytes = build_font(
            &[
                (
                    6,
                    vec![chain1(
                        cov1(&[10]),
                        vec![ruleset(&[chain_rule(&[11], &[], &[12], &[(0, 1)])])],
                    )],
                ),
                (1, vec![single1(cov1(&[10]), 90)]),
            ],
            &[0],
            false,
        );
        assert_eq!(compile_font(&bytes).unwrap().tier, Tier::Transducer);

        // ChainFormat2 (class sets: glyph 10 is input-class 1 -> set index 1)
        let bytes = build_font(
            &[
                (
                    6,
                    vec![chain2(
                        cov1(&[10]),
                        classdef2(&[(11, 11, 1)]),
                        classdef2(&[(10, 10, 1)]),
                        classdef2(&[(12, 12, 1)]),
                        vec![
                            empty_ruleset(),
                            ruleset(&[chain_rule(&[1], &[], &[1], &[(0, 1)])]),
                        ],
                    )],
                ),
                (1, vec![single2(cov1(&[10]), &[100])]),
            ],
            &[0],
            false,
        );
        assert_eq!(compile_font(&bytes).unwrap().tier, Tier::Transducer);

        // SequenceContext Format3 (type 5, deferred write at index 1)
        let bytes = build_font(
            &[
                (5, vec![seq3(vec![cov1(&[10]), cov1(&[12])], &[(1, 1)])]),
                (1, vec![single2(cov1(&[12]), &[101])]),
            ],
            &[0],
            false,
        );
        assert_eq!(compile_font(&bytes).unwrap().tier, Tier::Transducer);

        // SequenceContext Format1
        let bytes = build_font(
            &[
                (
                    5,
                    vec![seq1(
                        cov1(&[10]),
                        vec![ruleset(&[seq_rule(&[12], &[(1, 1)])])],
                    )],
                ),
                (1, vec![single2(cov1(&[12]), &[101])]),
            ],
            &[0],
            false,
        );
        assert_eq!(compile_font(&bytes).unwrap().tier, Tier::Transducer);

        // SequenceContext Format2
        let bytes = build_font(
            &[
                (
                    5,
                    vec![seq2(
                        cov1(&[10]),
                        classdef1(10, &[1, 0, 1]),
                        vec![empty_ruleset(), ruleset(&[seq_rule(&[1], &[(1, 1)])])],
                    )],
                ),
                (1, vec![single2(cov1(&[12]), &[101])]),
            ],
            &[0],
            false,
        );
        assert_eq!(compile_font(&bytes).unwrap().tier, Tier::Transducer);
    }

    #[test]
    fn nested_contextual_record_backtrack_propagates() {
        // Outer contextual (lookup 0) matches [10, 11] and applies nested
        // contextual lookup 1 at sequence_index 1 (glyph 11). The nested
        // rule has backtrack [10] and applies single lookup 2 (11 -> 100).
        // The nested backtrack must be evaluated at the target position
        // (after glyph 10), not at the outer anchor's empty prefix.
        let bytes = build_font(
            &[
                (
                    6,
                    vec![chain3(
                        vec![],
                        vec![cov1(&[10]), cov1(&[11])],
                        vec![],
                        &[(1, 1)],
                    )],
                ),
                (
                    6,
                    vec![chain3(
                        vec![cov1(&[10])],
                        vec![cov1(&[11])],
                        vec![],
                        &[(0, 2)],
                    )],
                ),
                (1, vec![single2(cov1(&[11]), &[100])]),
            ],
            &[0],
            false,
        );
        let model = compile_font(&bytes).unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        let resolver = model.resolver.as_ref().expect("resolver present");
        let mut scratch = crate::resolver::ResolverScratch::default();
        let out = resolver.resolve_row(&[10, 11], &[false, false], &mut scratch);
        assert_eq!(out, vec![10, 100], "nested backtrack must propagate");

        // Negative control: nested backtrack [12] is not satisfied by the
        // preceding glyph 10, so the nested substitution must not fire.
        let bytes = build_font(
            &[
                (
                    6,
                    vec![chain3(
                        vec![],
                        vec![cov1(&[10]), cov1(&[11])],
                        vec![],
                        &[(1, 1)],
                    )],
                ),
                (
                    6,
                    vec![chain3(
                        vec![cov1(&[12])],
                        vec![cov1(&[11])],
                        vec![],
                        &[(0, 2)],
                    )],
                ),
                (1, vec![single2(cov1(&[11]), &[100])]),
            ],
            &[0],
            false,
        );
        let model = compile_font(&bytes).unwrap();
        let resolver = model.resolver.as_ref().expect("resolver present");
        let out = resolver.resolve_row(&[10, 11], &[false, false], &mut scratch);
        assert_eq!(out, vec![10, 11], "unsatisfied nested backtrack blocks");
    }

    #[test]
    fn reverse_chain_rejects_format2_and_bad_counts_and_cap() {
        // Format2 (ISO wide) is outside the capability boundary: typed
        // UnsupportedFormat, not a panic.
        let f2 = cat(&[w16(2), w32(13), w16(0), w16(0), w24(0)]);
        assert!(matches!(
            compile_font(&unsupported_font(f2, 8)),
            Err(CompileError::UnsupportedFormat {
                what: "reverse-chain-single",
                format: 2,
                lookup: 0
            })
        ));

        // Substitute count must equal input coverage population.
        let bad_count = build_font(
            &[(8, vec![reverse1(cov1(&[10, 11]), vec![], vec![], &[100])])],
            &[0],
            false,
        );
        assert!(matches!(
            compile_font(&bad_count),
            Err(CompileError::ReadFonts(_))
        ));

        // Context len > MAX_CONTEXT is a typed CapExceeded in extraction.
        let too_deep = build_font(
            &[(
                8,
                vec![reverse1(
                    cov1(&[10]),
                    vec![cov1(&[11]); MAX_CONTEXT],
                    vec![],
                    &[100],
                )],
            )],
            &[0],
            false,
        );
        let mut fuel = Fuel::new(crate::COMPILE_FUEL);
        assert!(matches!(
            extract(&too_deep, &mut fuel),
            Err(CompileError::CapExceeded("context"))
        ));
    }

    #[test]
    fn reverse_chain_first_subtable_with_matching_context_wins() {
        // Subtable 0 matches input 10 only with left backtrack 40.
        // Subtable 1 matches input 10 with no context. If subtable 0's
        // context fails (row [30, 10]), subtable 1 must still apply;
        // with row [40, 10], subtable 0 wins (50, not 100).
        let bytes = build_font(
            &[(
                8,
                vec![
                    reverse1(cov1(&[10]), vec![cov1(&[40])], vec![], &[50]),
                    reverse1(cov1(&[10]), vec![], vec![], &[100]),
                ],
            )],
            &[0],
            false,
        );
        let model = compile_font(&bytes).unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        let resolver = model.resolver.as_ref().expect("resolver present");
        let mut scratch = crate::resolver::ResolverScratch::default();
        assert_eq!(
            resolver.resolve_row(&[30, 10], &[false; 2], &mut scratch),
            vec![30, 100]
        );
        assert_eq!(
            resolver.resolve_row(&[40, 10], &[false; 2], &mut scratch),
            vec![40, 50]
        );
        // Context out of row bounds / break must simply not match.
        assert_eq!(
            resolver.resolve_row(&[10], &[false], &mut scratch),
            vec![100]
        );
        assert_eq!(
            resolver.resolve_row(&[40, 10], &[false, true], &mut scratch),
            vec![40, 100]
        );
    }

    #[test]
    fn reverse_chain_single_asymmetric_context_orientation() {
        // Input 10 -> 100 requires logical backtrack (left, unprocessed)
        // glyph 20 and logical lookahead (right, already processed) glyph 30.
        let bytes = build_font(
            &[(
                8,
                vec![reverse1(
                    cov1(&[10]),
                    vec![cov1(&[20])],
                    vec![cov1(&[30])],
                    &[100],
                )],
            )],
            &[0],
            false,
        );
        let model = compile_font(&bytes).unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        assert!(
            model.oracle_routes.is_empty(),
            "type 8 must not route Oracle"
        );
        let resolver = model.resolver.as_ref().expect("resolver present");
        let mut scratch = crate::resolver::ResolverScratch::default();

        // Logical row [20, 10, 30]: 20 is left (backtrack), 30 is right
        // (lookahead) -> 10 substitutes to 100.
        let out = resolver.resolve_row(&[20, 10, 30], &[false; 3], &mut scratch);
        assert_eq!(out, vec![20, 100, 30]);

        // Mirrored context [30, 10, 20] must NOT substitute; the flipped
        // orientation would have matched this row instead of the one above.
        let out = resolver.resolve_row(&[30, 10, 20], &[false; 3], &mut scratch);
        assert_eq!(out, vec![30, 10, 20]);
    }

    #[test]
    fn reverse_chain_single_processes_right_to_left_with_subtables() {
        // Subtable 0: 20 -> 30 with no context. Subtable 1: 10 -> 100
        // requiring lookahead (already-processed right cell) 30.
        // Right-to-left processing turns [10, 20] into [100, 30].
        let bytes = build_font(
            &[(
                8,
                vec![
                    reverse1(cov1(&[20]), vec![], vec![], &[30]),
                    reverse1(cov1(&[10]), vec![], vec![cov1(&[30])], &[100]),
                ],
            )],
            &[0],
            false,
        );
        let model = compile_font(&bytes).unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        let resolver = model.resolver.as_ref().expect("resolver present");
        let mut scratch = crate::resolver::ResolverScratch::default();
        let out = resolver.resolve_row(&[10, 20], &[false; 2], &mut scratch);
        assert_eq!(out, vec![100, 30]);
    }

    #[test]
    fn coverage_format2_ranges_compile() {
        // SingleFormat2 over a Format2 (range) coverage.
        let bytes = build_font(
            &[(1, vec![single2(cov2(&[(10, 12)]), &[100, 101, 102])])],
            &[0],
            false,
        );
        let model = compile_font_with_options(
            &bytes,
            crate::CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        let m = model.machine.unwrap();
        let (o, _) = m.step(m.initial_state(), m.class_of(11));
        assert_eq!(o, 101);
    }
}
