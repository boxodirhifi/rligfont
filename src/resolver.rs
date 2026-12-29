// SPDX-License-Identifier: Apache-2.0
//! Two-pass row resolver (rewritten inner loop).
//!
//! GSUB lookups apply as sequential full passes (stages in ascending
//! lookup order). For stage k, backtrack reads cells already rewritten
//! by stage k (left of the anchor, in `cur`), while input/lookahead
//! read cells still holding stage k-1's output (`prev`); reverse
//! stages run right-to-left with backtrack in `prev` (left, not yet
//! touched) and lookahead in `cur` (right, already rewritten).
//!
//! Load-time index (the only precomputation): for each lookup, a list
//! of rules for each starting glyph — the glyphs matched by each
//! rule's anchor predicate in stage-input (`prev`) space — plus a
//! per-stage candidate bitmap over glyph ids. Rules whose anchor
//! population is huge (or a class-0 complement) go on a per-lookup
//! always-check list instead of being enumerated per glyph; iteration
//! merges indexed and always rules in original rule order, preserving
//! first-match-wins. At runtime a stage scans its bitmap once to find
//! candidate anchor positions, then checks only those rules directly:
//! anchor on `cur`, input/lookahead on `prev` within the anchor's
//! break-segment, backtrack on `cur` nearest-first within the
//! enclosing anchor's segment. Nested contextual records recurse
//! (depth-capped) with the same direct checks at their target
//! position. No Aho-Corasick harvest, no backtrack-AC summary, and no
//! per-cell allocation: scratch (`prev`/`cur`/`seg_starts`/
//! `cand_positions`) is reused across rows; the only per-row allocation
//! is the returned output vector itself.
//!
//! Security (SR-3): a per-row work budget caps stage scans and rule
//! checks, plus a per-cell harvest-equivalent candidate cap. On
//! exhaustion the row renders plainly (raw glyphs) and logs once —
//! never panic, never hang. The pre-rewrite resolver is preserved
//! under `crate::resolver_old` (test-only) for output-equivalence
//! testing.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ir::{ClassDefRanges, Gid, LookupBody, Pred, Program, ReverseSubtable};
use crate::{CompileError, Fuel, MAX_CONTEXT, MAX_RULES};

/// Maximum nesting depth for contextual SequenceLookupRecords.
pub const MAX_NESTING_DEPTH: u32 = 4;
/// Per-row work budget: stage bitmap scans (prefilter) + direct rule
/// checks (rule tests).
pub const MAX_ROW_WORK: usize = 200_000;
/// Per-cell candidate cap: rules passing anchor+input/lookahead
/// checks at one anchor (harvest-equivalent count).
pub const MAX_CANDIDATES_PER_CELL: usize = 64;
/// Anchor populations above this go on the always-check list instead
/// of being enumerated into the per-glyph index.
const MAX_INDEXED_POPULATION: u64 = 4096;
/// Candidate bitmap words over the full u16 glyph space.
const BITMAP_WORDS: usize = 1024;

#[derive(Clone, Copy, Debug, Default)]
pub struct ResolveStats {
    /// Direct contextual rule checks (pass 2) + reverse context tests.
    pub rule_tests: usize,
    /// Stage bitmap scan tests (one per cell per scanned stage).
    pub prefilter_tests: usize,
    /// Stages considered / engaged (bitmap hit) by this row.
    pub stages_checked: usize,
    pub stages_engaged: usize,
    pub max_candidates: usize,
    pub exhausted: bool,
    /// Non-empty rows resolved via the sparse glyph-stage index path.
    pub rows_indexed: usize,
    /// Non-empty rows that used bitmap scans because the glyph-stage
    /// index (`glyph_stages`) was unavailable.
    pub rows_fallback_no_index: usize,
    /// Non-empty rows resolved via the dense candidate-bitset carrier.
    pub rows_dense_bitset: usize,
    /// Non-empty rows that used bitmap scans because the sparse index
    /// was too dense and the dense bitset carrier was below its minimum
    /// useful size or above its fixed cap.
    pub rows_fallback_density: usize,
    /// Engaged stages on the sparse-index or dense-bitset path where
    /// `scratch.changed` was empty after the stage completed.
    pub stages_engaged_zero_changed_index: usize,
    /// Rule tests contributed by always-check rules (subset of
    /// `rule_tests`).
    pub rule_tests_always: usize,
}

impl ResolveStats {
    fn over_budget(&self) -> bool {
        self.rule_tests > MAX_ROW_WORK
            || self.prefilter_tests > MAX_ROW_WORK
            || self.rule_tests.saturating_add(self.prefilter_tests) > MAX_ROW_WORK
    }
}

#[derive(Default)]
pub struct ResolverScratch {
    /// Row buffers: `prev` is stage k-1's output, `cur` stage k's work.
    prev: Vec<Gid>,
    cur: Vec<Gid>,
    /// Break-segment start per position for the current row.
    seg_starts: Vec<usize>,
    /// Candidate anchor positions for the current stage (scan path).
    cand_positions: Vec<usize>,
    /// Per-stage candidate positions maintained by the glyph index
    /// (sparse index path), sized to the plan count on first use.
    stage_cand: Vec<Vec<usize>>,
    /// Flat dense candidate arena: stage `s` owns
    /// `[s * dense_stride .. (s + 1) * dense_stride]`.
    stage_pos_bits: Vec<u64>,
    /// Number of u64 words per stage in `stage_pos_bits`.
    dense_stride: usize,
    /// Positions written by the current stage (deduped via marks).
    changed: Vec<usize>,
    changed_marks: Vec<u32>,
    changed_gen: u32,
    pub stats: ResolveStats,
}

impl ResolverScratch {
    fn reset(&mut self, n: usize) {
        let _ = n;
        self.prev.clear();
        self.cur.clear();
        self.seg_starts.clear();
        self.cand_positions.clear();
        self.changed.clear();
        self.stats = ResolveStats::default();
    }

    fn next_changed_gen(&mut self) -> u32 {
        self.changed_gen = self.changed_gen.wrapping_add(1);
        if self.changed_gen == 0 {
            self.changed_marks.iter_mut().for_each(|m| *m = 0);
            self.changed_gen = 1;
        }
        self.changed_gen
    }

    /// Capacities of the two reusable row buffers (`prev`, `cur`).
    /// Exposed for allocation-stability checks; both must stop growing
    /// once a row of a given length has been resolved.
    pub fn row_buffer_capacities(&self) -> (usize, usize) {
        (self.prev.capacity(), self.cur.capacity())
    }
}

#[derive(Debug, Clone)]
struct ResolverRule {
    anchor_pid: u16,
    /// Backtrack predicate ids, nearest-first (IR order).
    bt_pids: Vec<u16>,
    /// Input-extra predicate ids.
    input_pids: Vec<u16>,
    /// Lookahead predicate ids.
    la_pids: Vec<u16>,
    input_len: usize,
    reach: usize,
    actions: Vec<crate::ir::Action>,
}

#[derive(Debug, Clone)]
enum ResolverLookup {
    /// Sorted (input, output) pairs, first-subtable-wins deduped.
    Single(Vec<(Gid, Gid)>),
    /// Contextual lookup; rules live in `RowResolver::rules`,
    /// indexed per lookup in `lookup_index`.
    Contextual,
    Reverse(Vec<ReverseSubtable>),
}

/// Per-lookup index: rules by starting glyph (anchor-matched in
/// `prev` space), plus always-check rules (huge/class-0 anchors).
#[derive(Debug, Default, Clone)]
struct GlyphIndex {
    glyphs: Vec<Gid>,
    /// Parallel to `glyphs`: (start, len) into `flat`.
    ranges: Vec<(u32, u32)>,
    flat: Vec<u32>,
    always: Vec<u32>,
}

impl GlyphIndex {
    fn rules_for(&self, g: Gid) -> &[u32] {
        match self.glyphs.binary_search(&g) {
            Ok(i) => {
                let (start, len) = self.ranges[i];
                let start = start as usize;
                self.flat.get(start..start + len as usize).unwrap_or(&[])
            }
            Err(_) => &[],
        }
    }
}

/// Load-time CSR index: glyph -> stages whose candidate bitmap
/// contains the glyph, in ascending stage order. Used to maintain
/// per-stage candidate positions incrementally across stages.
/// `None` on the resolver means the index was too large (or fuel ran
/// out) and the scan fallback path is used for every row.
#[derive(Debug, Default)]
struct GlyphStages {
    glyphs: Vec<Gid>,
    ranges: Vec<(u32, u32)>,
    flat: Vec<u16>,
}

impl GlyphStages {
    fn stages_for(&self, g: Gid) -> &[u16] {
        match self.glyphs.binary_search(&g) {
            Ok(i) => {
                let (start, len) = self.ranges[i];
                let start = start as usize;
                self.flat.get(start..start + len as usize).unwrap_or(&[])
            }
            Err(_) => &[],
        }
    }
}

/// Cap on total glyph->stage index entries; above this the scan
/// fallback is used instead of building the index.
const MAX_GLYPH_STAGE_ENTRIES: u64 = 2_000_000;
/// Adaptive fallback: if building initial candidate lists would push
/// more than this many (cell, stage) pairs per cell on average, use the
/// dense bitset carrier when it fits, otherwise full bitmap scans.
const MAX_INDEX_PUSHES_PER_CELL: usize = 2;
/// Maximum number of u64 words in the reusable dense candidate arena.
/// 1,048,576 words = 8 MiB. Larger rows/stage sets use scan fallback.
const MAX_DENSE_BITSET_WORDS: usize = 1_048_576;
/// Below this many stage-words, bitset bookkeeping costs more than the
/// bitmap scans it replaces (measured on Monaspace texture rows).
const MIN_DENSE_BITSET_WORDS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageKind {
    Single,
    Contextual,
    Reverse,
}

/// One GSUB stage with its candidate-glyph bitmap.
#[derive(Debug)]
struct StagePlan {
    lookup: u16,
    kind: StageKind,
    bitmap: Vec<u64>,
    has_candidates: bool,
}

#[derive(Debug)]
pub struct RowResolver {
    stages: Vec<u16>,
    plans: Vec<StagePlan>,
    lookups: Vec<Option<ResolverLookup>>,
    lookup_index: Vec<Option<GlyphIndex>>,
    rules: Vec<ResolverRule>,
    class_defs: Vec<ClassDefRanges>,
    preds: Vec<Pred>,
    glyph_stages: Option<GlyphStages>,
    max_seq: u16,
    logged_exhaustion: AtomicBool,
}

fn bitmap_test(bitmap: &[u64], g: Gid) -> bool {
    match bitmap.get(usize::from(g) / 64) {
        Some(word) => (word >> (g & 63)) & 1 == 1,
        None => false,
    }
}

fn bitmap_set_range(bitmap: &mut [u64], s: Gid, e: Gid, value: bool) {
    let (s, e) = (usize::from(s), usize::from(e));
    if s > e {
        return;
    }
    let first = s / 64;
    let last = e / 64;
    for w in first..=last {
        let Some(word) = bitmap.get_mut(w) else { break };
        let lo = if w == first { s % 64 } else { 0 };
        let hi = if w == last { e % 64 } else { 63 };
        let mask: u64 = if lo == 0 && hi == 63 {
            u64::MAX
        } else {
            ((1u64 << (hi - lo + 1)) - 1) << lo
        };
        if value {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }
}

fn bitmap_set_pred(bitmap: &mut [u64], pred: &Pred, defs: &[ClassDefRanges]) {
    match pred {
        Pred::Cov(cov) => {
            for &(s, e) in &cov.ranges {
                bitmap_set_range(bitmap, s, e, true);
            }
        }
        Pred::ClassEq { def, class } => {
            let Some(d) = defs.get(*def) else { return };
            if *class == 0 {
                for word in bitmap.iter_mut() {
                    *word = u64::MAX;
                }
                for &(s, e, _c) in &d.ranges {
                    bitmap_set_range(bitmap, s, e, false);
                }
            } else {
                for &(s, e, c) in &d.ranges {
                    if c == *class {
                        bitmap_set_range(bitmap, s, e, true);
                    }
                }
            }
        }
    }
}

/// Population of an anchor predicate, or None for class-0 complements
/// (always-check list). Checked arithmetic; overflow means huge.
fn anchor_population(pred: &Pred, defs: &[ClassDefRanges]) -> Option<u64> {
    match pred {
        Pred::Cov(cov) => cov.ranges.iter().try_fold(0u64, |acc, &(s, e)| {
            acc.checked_add(u64::from(e) - u64::from(s) + 1)
        }),
        Pred::ClassEq { def, class } => {
            if *class == 0 {
                None
            } else {
                defs.get(*def).map(|d| {
                    d.ranges
                        .iter()
                        .filter(|r| r.2 == *class)
                        .map(|r| u64::from(r.1) - u64::from(r.0) + 1)
                        .sum()
                })
            }
        }
    }
}

/// Enumerate glyphs matching a predicate directly. Only called when
/// `anchor_population` is Some and <= MAX_INDEXED_POPULATION.
fn enumerate_anchor_glyphs(pred: &Pred, defs: &[ClassDefRanges], out: &mut Vec<Gid>) {
    match pred {
        Pred::Cov(cov) => {
            for &(s, e) in &cov.ranges {
                out.extend(
                    (u32::from(s)..=u32::from(e)).map(|g| u16::try_from(g).unwrap_or(u16::MAX)),
                );
            }
        }
        Pred::ClassEq { def, class } => {
            if let Some(d) = defs.get(*def) {
                for &(s, e, c) in &d.ranges {
                    if c == *class {
                        out.extend(
                            (u32::from(s)..=u32::from(e))
                                .map(|g| u16::try_from(g).unwrap_or(u16::MAX)),
                        );
                    }
                }
            }
        }
    }
}

fn record_changed(changed: &mut Vec<usize>, marks: &mut [u32], stamp: u32, pos: usize) {
    if let Some(m) = marks.get_mut(pos) {
        if *m != stamp {
            *m = stamp;
            changed.push(pos);
        }
    }
}

impl RowResolver {
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Maximum deferred-write depth (sequence_index) in this resolver.
    pub fn max_seq(&self) -> u16 {
        self.max_seq
    }

    fn pred_matches(&self, pid: u16, gid: Gid) -> bool {
        match self.preds.get(usize::from(pid)) {
            Some(p) => p.matches(&self.class_defs, gid),
            None => false,
        }
    }

    /// Resolve one row. `breaks[i] == true` resets every stage's
    /// context before cell i (missing entries count as false).
    /// Returns per-cell glyph ids; on work-budget exhaustion returns
    /// the raw row plainly.
    ///
    /// Candidate positions come from the glyph->stage index when it
    /// fits the row (maintained incrementally as stages rewrite
    /// cells), else from per-stage bitmap scans. Both paths execute
    /// stages identically given the same candidate positions.
    pub fn resolve_row(
        &self,
        glyphs: &[Gid],
        breaks: &[bool],
        scratch: &mut ResolverScratch,
    ) -> Vec<Gid> {
        let n = glyphs.len();
        scratch.reset(n);
        scratch.prev.extend_from_slice(glyphs);
        if n == 0 {
            return Vec::new();
        }
        scratch.seg_starts.reserve(n);
        let mut seg = 0usize;
        for i in 0..n {
            if breaks.get(i).copied().unwrap_or(false) {
                seg = i;
            }
            scratch.seg_starts.push(seg);
        }
        if scratch.changed_marks.len() < n {
            scratch.changed_marks.resize(n, 0);
        }
        if scratch.stage_cand.len() != self.plans.len() {
            scratch.stage_cand.resize_with(self.plans.len(), Vec::new);
        }

        let mut use_index = false;
        let mut use_bits = false;
        if self.glyph_stages.is_some() {
            match self.build_initial_candidates(scratch, n) {
                Ok(true) => {
                    use_index = true;
                    scratch.stats.rows_indexed += 1;
                }
                Ok(false) => match self.build_dense_bitsets(scratch, n) {
                    Ok(true) => {
                        use_bits = true;
                        scratch.stats.rows_dense_bitset += 1;
                    }
                    Ok(false) => {
                        scratch.stats.rows_fallback_density += 1;
                    }
                    Err(()) => return self.plain(glyphs, scratch),
                },
                Err(()) => return self.plain(glyphs, scratch),
            }
        } else {
            scratch.stats.rows_fallback_no_index += 1;
        }
        let track_changed = use_index || use_bits;

        for (k, plan) in self.plans.iter().enumerate() {
            scratch.stats.stages_checked += 1;
            let positions: Vec<usize> = if use_index {
                if scratch.stage_cand[k].is_empty() {
                    continue;
                }
                std::mem::take(&mut scratch.stage_cand[k])
            } else if use_bits {
                let base = k.saturating_mul(scratch.dense_stride);
                let end = base.saturating_add(scratch.dense_stride);
                let Some(bits) = scratch.stage_pos_bits.get(base..end) else {
                    return self.plain(glyphs, scratch);
                };
                if bits.iter().all(|&w| w == 0) {
                    continue;
                }
                scratch.cand_positions.clear();
                // All carriers store positions ascending. Reverse stages
                // reverse this slice inside `apply_reverse_stage`, so their
                // effective traversal remains right-to-left.
                for (wi, &word0) in bits.iter().enumerate() {
                    let mut word = word0;
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        let pos = wi * 64 + bit;
                        if pos < n {
                            scratch.cand_positions.push(pos);
                        }
                        word &= word - 1;
                    }
                }
                for word in &mut scratch.stage_pos_bits[base..end] {
                    *word = 0;
                }
                std::mem::take(&mut scratch.cand_positions)
            } else {
                if !plan.has_candidates {
                    continue;
                }
                scratch.cand_positions.clear();
                for i in 0..n {
                    scratch.stats.prefilter_tests += 1;
                    if scratch.stats.over_budget() {
                        return self.plain(glyphs, scratch);
                    }
                    if bitmap_test(&plan.bitmap, scratch.prev[i]) {
                        scratch.cand_positions.push(i);
                    }
                }
                if scratch.cand_positions.is_empty() {
                    continue;
                }
                std::mem::take(&mut scratch.cand_positions)
            };
            scratch.stats.stages_engaged += 1;
            scratch.cur.clear();
            scratch.cur.extend_from_slice(&scratch.prev);
            scratch.changed.clear();
            let stamp = scratch.next_changed_gen();

            match plan.kind {
                StageKind::Single => {
                    if let Some(Some(ResolverLookup::Single(pairs))) =
                        self.lookups.get(usize::from(plan.lookup))
                    {
                        for &i in &positions {
                            let g = scratch.cur[i];
                            if let Ok(pos) = pairs.binary_search_by_key(&g, |&(inp, _)| inp) {
                                let nv = pairs[pos].1;
                                if nv != g {
                                    scratch.cur[i] = nv;
                                    if track_changed {
                                        record_changed(
                                            &mut scratch.changed,
                                            &mut scratch.changed_marks,
                                            stamp,
                                            i,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                StageKind::Reverse => {
                    let ok = self.apply_reverse_stage(
                        plan.lookup,
                        &scratch.prev,
                        &mut scratch.cur,
                        breaks,
                        &mut scratch.stats,
                        &positions,
                        track_changed,
                        &mut scratch.changed,
                        &mut scratch.changed_marks,
                        stamp,
                    );
                    if !ok {
                        return self.plain(glyphs, scratch);
                    }
                }
                StageKind::Contextual => {
                    let mut skip_until = 0usize;
                    let mut cur_seg: Option<usize> = None;
                    for &i in &positions {
                        let seg = scratch.seg_starts[i];
                        if cur_seg != Some(seg) {
                            if cur_seg.is_some() {
                                // Discard deferred writes that crossed
                                // this break.
                                scratch.cur[seg..].copy_from_slice(&scratch.prev[seg..]);
                                skip_until = 0;
                            }
                            cur_seg = Some(seg);
                        }
                        if i < skip_until {
                            continue;
                        }
                        let outcome = self.apply_lookup(
                            &mut scratch.cur,
                            &scratch.prev,
                            &scratch.seg_starts,
                            &mut scratch.stats,
                            seg,
                            plan.lookup,
                            i,
                            0,
                            &mut skip_until,
                            track_changed,
                            &mut scratch.changed,
                            &mut scratch.changed_marks,
                            stamp,
                        );
                        if matches!(outcome, ApplyOutcome::BudgetOut) || scratch.stats.over_budget()
                        {
                            return self.plain(glyphs, scratch);
                        }
                    }
                    if let Some(final_seg) = scratch.seg_starts.last().copied() {
                        if cur_seg != Some(final_seg) {
                            scratch.cur[final_seg..].copy_from_slice(&scratch.prev[final_seg..]);
                        }
                    }
                }
            }

            if track_changed && scratch.changed.is_empty() {
                scratch.stats.stages_engaged_zero_changed_index += 1;
            }
            if use_index {
                scratch.stage_cand[k] = positions;
                if !self.update_future_candidates(scratch, k) {
                    return self.plain(glyphs, scratch);
                }
            } else if use_bits {
                scratch.cand_positions = positions;
                if !self.update_future_bitsets(scratch, k) {
                    return self.plain(glyphs, scratch);
                }
            } else {
                scratch.cand_positions = positions;
            }
            std::mem::swap(&mut scratch.prev, &mut scratch.cur);
        }
        scratch.prev.clone()
    }

    /// Build per-stage candidate position lists for the raw row from
    /// the glyph->stage index. Returns Ok(true) when the sparse index
    /// path is used, Ok(false) when the row is too dense for it (caller
    /// tries the dense bitset carrier), Err(()) on budget exhaustion.
    fn build_initial_candidates(
        &self,
        scratch: &mut ResolverScratch,
        n: usize,
    ) -> Result<bool, ()> {
        let Some(gs) = &self.glyph_stages else {
            return Ok(false);
        };
        for v in scratch.stage_cand.iter_mut() {
            v.clear();
        }
        let mut pushes = 0usize;
        let limit = MAX_INDEX_PUSHES_PER_CELL.saturating_mul(n);
        for i in 0..n {
            for &s in gs.stages_for(scratch.prev[i]) {
                pushes += 1;
                if pushes > limit {
                    return Ok(false);
                }
                scratch.stats.prefilter_tests += 1;
                if scratch.stats.over_budget() {
                    return Err(());
                }
                scratch.stage_cand[s as usize].push(i);
            }
        }
        Ok(true)
    }

    /// Build dense per-stage candidate bitsets from the raw row.
    /// Returns Ok(false) when the reusable arena is below the measured
    /// minimum useful size or above its fixed cap; the caller then uses
    /// bitmap scans.
    fn build_dense_bitsets(&self, scratch: &mut ResolverScratch, n: usize) -> Result<bool, ()> {
        self.build_dense_bitsets_capped(scratch, n, MAX_DENSE_BITSET_WORDS)
    }

    fn build_dense_bitsets_capped(
        &self,
        scratch: &mut ResolverScratch,
        n: usize,
        max_words: usize,
    ) -> Result<bool, ()> {
        let Some(gs) = &self.glyph_stages else {
            return Ok(false);
        };
        let words = n / 64 + usize::from(n % 64 != 0);
        let Some(total) = self.plans.len().checked_mul(words) else {
            return Ok(false);
        };
        if total < MIN_DENSE_BITSET_WORDS || total > max_words {
            return Ok(false);
        }
        scratch.dense_stride = words;
        if scratch.stage_pos_bits.len() < total {
            scratch.stage_pos_bits.resize(total, 0);
        } else {
            scratch.stage_pos_bits[..total].fill(0);
        }
        for i in 0..n {
            for &s in gs.stages_for(scratch.prev[i]) {
                scratch.stats.prefilter_tests += 1;
                if scratch.stats.over_budget() {
                    return Err(());
                }
                let sidx = s as usize;
                let Some(base) = sidx.checked_mul(words) else {
                    return Ok(false);
                };
                let Some(idx) = base.checked_add(i / 64) else {
                    return Ok(false);
                };
                if let Some(word) = scratch.stage_pos_bits.get_mut(idx) {
                    *word |= 1u64 << (i % 64);
                } else {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Update future-stage candidate bitsets for positions whose glyph
    /// changed. Returns false on budget exhaustion.
    fn update_future_bitsets(&self, scratch: &mut ResolverScratch, done_stage: usize) -> bool {
        let Some(gs) = &self.glyph_stages else {
            return true;
        };
        if done_stage + 1 >= self.plans.len() || scratch.dense_stride == 0 {
            return true;
        }
        let words = scratch.dense_stride;
        for ci in 0..scratch.changed.len() {
            let pos = scratch.changed[ci];
            let old_g = scratch.prev[pos];
            let new_g = scratch.cur[pos];
            if old_g == new_g {
                continue;
            }
            let old_stages = gs.stages_for(old_g);
            let new_stages = gs.stages_for(new_g);
            let (mut a, mut b) = (0usize, 0usize);
            while a < old_stages.len() || b < new_stages.len() {
                let s = if b >= new_stages.len()
                    || (a < old_stages.len() && old_stages[a] <= new_stages[b])
                {
                    let v = old_stages[a];
                    a += 1;
                    v
                } else {
                    let v = new_stages[b];
                    b += 1;
                    v
                };
                let sidx = s as usize;
                if sidx <= done_stage {
                    continue;
                }
                scratch.stats.prefilter_tests += 1;
                if scratch.stats.over_budget() {
                    return false;
                }
                let Some(plan) = self.plans.get(sidx) else {
                    continue;
                };
                let in_new = bitmap_test(&plan.bitmap, new_g);
                let Some(base) = sidx.checked_mul(words) else {
                    return false;
                };
                let Some(idx) = base.checked_add(pos / 64) else {
                    return false;
                };
                let Some(word) = scratch.stage_pos_bits.get_mut(idx) else {
                    return false;
                };
                let mask = 1u64 << (pos % 64);
                if in_new {
                    *word |= mask;
                } else {
                    *word &= !mask;
                }
            }
        }
        true
    }

    /// After stage `done`, update future stages' candidate lists for
    /// positions whose glyph changed. Returns false on budget
    /// exhaustion (caller renders plainly).
    fn update_future_candidates(&self, scratch: &mut ResolverScratch, done_stage: usize) -> bool {
        let Some(gs) = &self.glyph_stages else {
            return true;
        };
        for ci in 0..scratch.changed.len() {
            let pos = scratch.changed[ci];
            let old_g = scratch.prev[pos];
            let new_g = scratch.cur[pos];
            if old_g == new_g {
                continue;
            }
            let old_stages = gs.stages_for(old_g);
            let new_stages = gs.stages_for(new_g);
            let (mut a, mut b) = (0usize, 0usize);
            while a < old_stages.len() || b < new_stages.len() {
                let s = if b >= new_stages.len()
                    || (a < old_stages.len() && old_stages[a] <= new_stages[b])
                {
                    let v = old_stages[a];
                    a += 1;
                    v
                } else {
                    let v = new_stages[b];
                    b += 1;
                    v
                };
                // (Duplicates across the two lists are harmless:
                // insert/remove below are idempotent.)
                let sidx = s as usize;
                if sidx <= done_stage {
                    continue;
                }
                scratch.stats.prefilter_tests += 1;
                if scratch.stats.over_budget() {
                    return false;
                }
                let Some(plan) = self.plans.get(sidx) else {
                    continue;
                };
                let in_new = bitmap_test(&plan.bitmap, new_g);
                let list = &mut scratch.stage_cand[sidx];
                match list.binary_search(&pos) {
                    Ok(idx) if !in_new => {
                        list.remove(idx);
                    }
                    Err(idx) if in_new => {
                        list.insert(idx, pos);
                    }
                    _ => {}
                }
            }
        }
        true
    }

    /// Reverse-chain single-substitution stage over candidate
    /// positions, right-to-left. Backtrack reads left cells in `prev`
    /// (not yet processed); lookahead reads right cells in `cur`
    /// (already rewritten). Returns false on budget exhaustion.
    #[allow(clippy::too_many_arguments)]
    fn apply_reverse_stage(
        &self,
        lookup_idx: u16,
        prev: &[Gid],
        cur: &mut [Gid],
        breaks: &[bool],
        stats: &mut ResolveStats,
        positions: &[usize],
        track_changed: bool,
        changed: &mut Vec<usize>,
        changed_marks: &mut [u32],
        changed_gen: u32,
    ) -> bool {
        let n = cur.len();
        let Some(Some(ResolverLookup::Reverse(tables))) = self.lookups.get(usize::from(lookup_idx))
        else {
            return true;
        };
        for &i in positions.iter().rev() {
            for table in tables {
                if table.context_len() > MAX_CONTEXT {
                    continue;
                }
                stats.rule_tests += 1;
                if stats.over_budget() {
                    return false;
                }
                let Some(sub_index) = table.input_coverage.index(prev[i]) else {
                    continue;
                };
                let mut matched = true;
                for (j, cov) in table.backtrack_coverages.iter().enumerate() {
                    let Some(pos) = i.checked_sub(j + 1) else {
                        matched = false;
                        break;
                    };
                    if breaks.get(pos + 1).copied().unwrap_or(false) {
                        matched = false;
                        break;
                    }
                    stats.rule_tests += 1;
                    if stats.over_budget() {
                        return false;
                    }
                    if !cov.contains(prev[pos]) {
                        matched = false;
                        break;
                    }
                }
                if !matched {
                    continue;
                }
                for (j, cov) in table.lookahead_coverages.iter().enumerate() {
                    let Some(pos) = i.checked_add(1 + j) else {
                        matched = false;
                        break;
                    };
                    if pos >= n || breaks.get(pos).copied().unwrap_or(false) {
                        matched = false;
                        break;
                    }
                    stats.rule_tests += 1;
                    if stats.over_budget() {
                        return false;
                    }
                    if !cov.contains(cur[pos]) {
                        matched = false;
                        break;
                    }
                }
                if !matched {
                    continue;
                }
                let Some(&out) = table.substitutes.get(sub_index) else {
                    continue;
                };
                if track_changed && out != cur[i] {
                    record_changed(changed, changed_marks, changed_gen, i);
                }
                cur[i] = out;
                break; // first matching subtable wins
            }
        }
        true
    }

    /// Apply one lookup at `anchor` to `cur`, checking only rules
    /// indexed by (lookup, `prev[anchor]`) plus always-check rules, in
    /// original rule order. `base_seg_start` is the break-segment
    /// start of the enclosing (depth-0) anchor: nested backtrack is
    /// evaluated against `cur` within that segment, matching the old
    /// summary semantics. Returns Matched for guard hits too.
    #[allow(clippy::too_many_arguments)]
    fn apply_lookup(
        &self,
        cur: &mut [Gid],
        prev: &[Gid],
        seg_starts: &[usize],
        stats: &mut ResolveStats,
        base_seg_start: usize,
        lookup_idx: u16,
        anchor: usize,
        depth: u32,
        skip_until: &mut usize,
        track_changed: bool,
        changed: &mut Vec<usize>,
        changed_marks: &mut [u32],
        changed_gen: u32,
    ) -> ApplyOutcome {
        if anchor >= cur.len() {
            return ApplyOutcome::NoMatch;
        }
        let Some(Some(lookup)) = self.lookups.get(usize::from(lookup_idx)) else {
            return ApplyOutcome::NoMatch;
        };
        match lookup {
            ResolverLookup::Single(pairs) => {
                let val = cur[anchor];
                match pairs.binary_search_by_key(&val, |&(inp, _)| inp) {
                    Ok(pos) => {
                        let nv = pairs[pos].1;
                        if nv != val {
                            cur[anchor] = nv;
                            if track_changed {
                                record_changed(changed, changed_marks, changed_gen, anchor);
                            }
                        }
                        ApplyOutcome::Matched
                    }
                    Err(_) => ApplyOutcome::NoMatch,
                }
            }
            ResolverLookup::Reverse(_) => {
                // Reverse lookups run only as full stage passes.
                ApplyOutcome::NoMatch
            }
            ResolverLookup::Contextual => {
                if depth == 0 && anchor < *skip_until {
                    return ApplyOutcome::NoMatch;
                }
                let Some(Some(index)) = self.lookup_index.get(usize::from(lookup_idx)) else {
                    return ApplyOutcome::NoMatch;
                };
                let indexed = index.rules_for(prev[anchor]);
                let always: &[u32] = &index.always;
                let mut harvest_count = 0usize;
                let mut ai = 0usize;
                let mut bi = 0usize;
                while ai < indexed.len() || bi < always.len() {
                    let (rid, from_always) =
                        if bi >= always.len() || (ai < indexed.len() && indexed[ai] < always[bi]) {
                            let r = indexed[ai];
                            ai += 1;
                            (r, false)
                        } else {
                            let r = always[bi];
                            bi += 1;
                            (r, true)
                        };
                    stats.rule_tests += 1;
                    if from_always {
                        stats.rule_tests_always += 1;
                    }
                    if stats.rule_tests > MAX_ROW_WORK {
                        return ApplyOutcome::BudgetOut;
                    }
                    let Some(rule) = self.rules.get(rid as usize) else {
                        continue;
                    };
                    // Harvest-equivalence gate: anchor matched `prev`
                    // (indexed rules guarantee it; always rules check
                    // it here), then anchor re-checked on `cur`.
                    if from_always && !self.pred_matches(rule.anchor_pid, prev[anchor]) {
                        continue;
                    }
                    if !self.pred_matches(rule.anchor_pid, cur[anchor]) {
                        continue;
                    }
                    // Input-extra + lookahead against `prev`, within
                    // the anchor's break-segment and row bounds.
                    let Some(end) = anchor.checked_add(rule.reach) else {
                        continue;
                    };
                    if end >= prev.len() && rule.reach > 0 {
                        continue;
                    }
                    if seg_starts.get(end).copied() != seg_starts.get(anchor).copied() {
                        continue;
                    }
                    let mut ctx_ok = true;
                    for (k, &pid) in rule.input_pids.iter().enumerate() {
                        match prev.get(anchor + 1 + k) {
                            Some(&g) if self.pred_matches(pid, g) => {}
                            _ => {
                                ctx_ok = false;
                                break;
                            }
                        }
                    }
                    if !ctx_ok {
                        continue;
                    }
                    for (k, &pid) in rule.la_pids.iter().enumerate() {
                        match prev.get(anchor + rule.input_len + k) {
                            Some(&g) if self.pred_matches(pid, g) => {}
                            _ => {
                                ctx_ok = false;
                                break;
                            }
                        }
                    }
                    if !ctx_ok {
                        continue;
                    }
                    harvest_count += 1;
                    if harvest_count > MAX_CANDIDATES_PER_CELL {
                        return ApplyOutcome::BudgetOut;
                    }
                    if harvest_count > stats.max_candidates {
                        stats.max_candidates = harvest_count;
                    }
                    // Backtrack against `cur`, nearest-first, within
                    // the enclosing anchor's segment.
                    let mut bt_ok = true;
                    for (j, &pid) in rule.bt_pids.iter().enumerate() {
                        let Some(pos) = anchor.checked_sub(j + 1) else {
                            bt_ok = false;
                            break;
                        };
                        if pos < base_seg_start || !self.pred_matches(pid, cur[pos]) {
                            bt_ok = false;
                            break;
                        }
                    }
                    if !bt_ok {
                        continue;
                    }
                    if rule.actions.is_empty() {
                        if depth == 0 {
                            *skip_until = anchor.saturating_add(rule.input_len);
                        }
                        return ApplyOutcome::Matched; // guard blocks stage
                    }
                    for &a in &rule.actions {
                        let target_pos = anchor.saturating_add(usize::from(a.sequence_index));
                        if target_pos >= cur.len() {
                            continue;
                        }
                        let outcome = if depth >= MAX_NESTING_DEPTH {
                            match self.lookups.get(usize::from(a.lookup)) {
                                Some(Some(ResolverLookup::Single(_))) => self.apply_lookup(
                                    cur,
                                    prev,
                                    seg_starts,
                                    stats,
                                    base_seg_start,
                                    a.lookup,
                                    target_pos,
                                    depth,
                                    skip_until,
                                    track_changed,
                                    changed,
                                    changed_marks,
                                    changed_gen,
                                ),
                                _ => ApplyOutcome::NoMatch,
                            }
                        } else {
                            self.apply_lookup(
                                cur,
                                prev,
                                seg_starts,
                                stats,
                                base_seg_start,
                                a.lookup,
                                target_pos,
                                depth + 1,
                                skip_until,
                                track_changed,
                                changed,
                                changed_marks,
                                changed_gen,
                            )
                        };
                        if matches!(outcome, ApplyOutcome::BudgetOut) {
                            return ApplyOutcome::BudgetOut;
                        }
                    }
                    if depth == 0 {
                        *skip_until = anchor.saturating_add(rule.input_len);
                    }
                    return ApplyOutcome::Matched;
                }
                ApplyOutcome::NoMatch
            }
        }
    }

    fn plain(&self, glyphs: &[Gid], scratch: &mut ResolverScratch) -> Vec<Gid> {
        scratch.stats.exhausted = true;
        if !self.logged_exhaustion.swap(true, Ordering::Relaxed) {
            eprintln!("rligfont: row work budget exhausted; rendering row plainly");
        }
        glyphs.to_vec()
    }
}

enum ApplyOutcome {
    Matched,
    NoMatch,
    BudgetOut,
}

/// Build the glyph->stage CSR index from stage bitmaps. Returns
/// None (scan fallback) when the entry count exceeds the cap or the
/// fuel charge fails; never fails the resolver build.
fn build_glyph_stages(plans: &[StagePlan], fuel: &mut Fuel) -> Option<GlyphStages> {
    let mut total: u64 = 0;
    for plan in plans {
        for &w in &plan.bitmap {
            total = total.saturating_add(u64::from(w.count_ones()));
        }
    }
    if total > MAX_GLYPH_STAGE_ENTRIES || fuel.spend(total).is_err() {
        return None;
    }
    let mut map: BTreeMap<Gid, Vec<u16>> = BTreeMap::new();
    for (si, plan) in plans.iter().enumerate() {
        let s = u16::try_from(si).ok()?;
        for (wi, &word0) in plan.bitmap.iter().enumerate() {
            let mut word = word0;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let g = wi * 64 + tz;
                if g <= usize::from(u16::MAX) {
                    map.entry(g as u16).or_default().push(s);
                }
                word &= word - 1;
            }
        }
    }
    let mut glyphs: Vec<Gid> = Vec::with_capacity(map.len());
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(map.len());
    let mut flat: Vec<u16> = Vec::with_capacity(total as usize);
    for (g, stages) in map {
        glyphs.push(g);
        let start = u32::try_from(flat.len()).ok()?;
        let len = u32::try_from(stages.len()).ok()?;
        ranges.push((start, len));
        flat.extend(stages);
    }
    Some(GlyphStages {
        glyphs,
        ranges,
        flat,
    })
}

/// Build a row resolver from the extracted program. `compiled` marks
/// lookups eligible for the resolver; `stages` are feature lookups in
/// ascending order. Fuel is charged per rule, per indexed glyph, and
/// per pattern symbol.
pub fn build_resolver(
    program: &Program,
    compiled: &[bool],
    stages: &[u16],
    fuel: &mut Fuel,
) -> Result<RowResolver, CompileError> {
    let mut rules: Vec<ResolverRule> = Vec::new();
    let mut lookups: Vec<Option<ResolverLookup>> = vec![None; program.lookups.len()];
    let mut lookup_index: Vec<Option<GlyphIndex>> = vec![None; program.lookups.len()];
    let mut preds: Vec<Pred> = Vec::new();
    fn pred_id(pred: &Pred, preds: &mut Vec<Pred>) -> Result<u16, CompileError> {
        if let Some(p) = preds.iter().position(|q| q == pred) {
            return u16::try_from(p).map_err(|_| CompileError::CapExceeded("resolver predicates"));
        }
        let id = u16::try_from(preds.len())
            .map_err(|_| CompileError::CapExceeded("resolver predicates"))?;
        preds.push(pred.clone());
        Ok(id)
    }
    let mut pattern_len = 0usize;
    let mut max_seq = 0u16;
    for (idx, slot) in program.lookups.iter().enumerate() {
        if !compiled.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(l) = slot else { continue };
        match &l.body {
            LookupBody::Single(maps) => {
                let mut first_wins: BTreeMap<Gid, Gid> = BTreeMap::new();
                let mut pair_count = 0u64;
                for sub in maps {
                    for &(inp, out) in sub {
                        pair_count = pair_count.saturating_add(1);
                        first_wins.entry(inp).or_insert(out);
                    }
                }
                fuel.spend(pair_count)?;
                let pairs: Vec<(Gid, Gid)> = first_wins.into_iter().collect();
                lookups[idx] = Some(ResolverLookup::Single(pairs));
            }
            LookupBody::Reverse(tables) => {
                for table in tables {
                    table.validate()?;
                    fuel.spend(1u64 + table.context_len() as u64)?;
                    fuel.spend(table.substitutes.len() as u64)?;
                }
                lookups[idx] = Some(ResolverLookup::Reverse(tables.clone()));
            }
            LookupBody::Contextual(subs) => {
                let mut groups: BTreeMap<Gid, Vec<u32>> = BTreeMap::new();
                let mut always: Vec<u32> = Vec::new();
                let mut glyph_buf: Vec<Gid> = Vec::new();
                for sub in subs {
                    for rule in sub {
                        if rules.len() >= MAX_RULES {
                            return Err(CompileError::CapExceeded("resolver rules"));
                        }
                        let rid = u32::try_from(rules.len())
                            .map_err(|_| CompileError::CapExceeded("resolver rules"))?;
                        let anchor_pid = pred_id(&rule.anchor, &mut preds)?;
                        let bt_pids: Vec<u16> = rule
                            .backtrack
                            .iter()
                            .map(|p| pred_id(p, &mut preds))
                            .collect::<Result<_, _>>()?;
                        let input_pids: Vec<u16> = rule
                            .input_extra
                            .iter()
                            .map(|p| pred_id(p, &mut preds))
                            .collect::<Result<_, _>>()?;
                        let la_pids: Vec<u16> = rule
                            .lookahead
                            .iter()
                            .map(|p| pred_id(p, &mut preds))
                            .collect::<Result<_, _>>()?;
                        pattern_len += 1 + bt_pids.len() + input_pids.len() + la_pids.len();
                        for a in &rule.actions {
                            max_seq = max_seq.max(a.sequence_index);
                        }
                        // Index by starting glyphs matching the anchor
                        // in prev space (bounded enumeration), else
                        // always-check list.
                        match anchor_population(&rule.anchor, &program.class_defs) {
                            Some(pop) if pop <= MAX_INDEXED_POPULATION => {
                                fuel.spend(pop)?;
                                glyph_buf.clear();
                                enumerate_anchor_glyphs(
                                    &rule.anchor,
                                    &program.class_defs,
                                    &mut glyph_buf,
                                );
                                for g in glyph_buf.drain(..) {
                                    groups.entry(g).or_default().push(rid);
                                }
                            }
                            _ => {
                                fuel.spend(1)?;
                                always.push(rid);
                            }
                        }
                        rules.push(ResolverRule {
                            anchor_pid,
                            bt_pids,
                            input_pids,
                            la_pids,
                            input_len: rule.input_extra.len() + 1,
                            reach: rule.right_reach(),
                            actions: rule.actions.clone(),
                        });
                    }
                }
                let mut glyphs: Vec<Gid> = Vec::with_capacity(groups.len());
                let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(groups.len());
                let mut flat: Vec<u32> = Vec::new();
                for (g, rids) in groups {
                    glyphs.push(g);
                    let start = u32::try_from(flat.len())
                        .map_err(|_| CompileError::CapExceeded("resolver index"))?;
                    let len = u32::try_from(rids.len())
                        .map_err(|_| CompileError::CapExceeded("resolver index"))?;
                    ranges.push((start, len));
                    flat.extend(rids);
                }
                lookup_index[idx] = Some(GlyphIndex {
                    glyphs,
                    ranges,
                    flat,
                    always,
                });
                lookups[idx] = Some(ResolverLookup::Contextual);
            }
            _ => {}
        }
    }
    fuel.spend(pattern_len as u64)?;

    let mut stage_list: Vec<u16> = stages.to_vec();
    stage_list.sort_unstable();
    stage_list.dedup();
    let mut plans: Vec<StagePlan> = Vec::with_capacity(stage_list.len());
    for &stage_lookup in &stage_list {
        let mut kind = StageKind::Single;
        let mut bitmap = vec![0u64; BITMAP_WORDS];
        match lookups.get(usize::from(stage_lookup)) {
            Some(Some(ResolverLookup::Single(pairs))) => {
                fuel.spend(pairs.len() as u64)?;
                for &(inp, _) in pairs {
                    bitmap_set_range(&mut bitmap, inp, inp, true);
                }
            }
            Some(Some(ResolverLookup::Reverse(tables))) => {
                kind = StageKind::Reverse;
                let range_count: usize = tables.iter().map(|t| t.input_coverage.ranges.len()).sum();
                fuel.spend(range_count as u64)?;
                for table in tables {
                    for &(s, e) in &table.input_coverage.ranges {
                        bitmap_set_range(&mut bitmap, s, e, true);
                    }
                }
            }
            Some(Some(ResolverLookup::Contextual)) => {
                kind = StageKind::Contextual;
                let Some(Some(index)) = lookup_index.get(usize::from(stage_lookup)) else {
                    plans.push(StagePlan {
                        lookup: stage_lookup,
                        kind,
                        bitmap,
                        has_candidates: false,
                    });
                    continue;
                };
                fuel.spend((index.glyphs.len() + index.always.len()) as u64)?;
                for &g in &index.glyphs {
                    bitmap_set_range(&mut bitmap, g, g, true);
                }
                for &rid in &index.always {
                    if let Some(rule) = rules.get(rid as usize) {
                        if let Some(pred) = preds.get(usize::from(rule.anchor_pid)) {
                            bitmap_set_pred(&mut bitmap, pred, &program.class_defs);
                        }
                    }
                }
            }
            _ => {}
        }
        let has_candidates = bitmap.iter().any(|&w| w != 0);
        plans.push(StagePlan {
            lookup: stage_lookup,
            kind,
            bitmap,
            has_candidates,
        });
    }

    let glyph_stages = build_glyph_stages(&plans, fuel);
    Ok(RowResolver {
        stages: stage_list,
        plans,
        glyph_stages,
        lookups,
        lookup_index,
        rules,
        class_defs: program.class_defs.clone(),
        preds,
        max_seq,
        logged_exhaustion: AtomicBool::new(false),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Action, Coverage, Lookup, Rule};

    fn single_lookup(index: u16, pairs: Vec<(u16, u16)>) -> Lookup {
        Lookup {
            index,
            raw_type: 1,
            flags: 0,
            body: LookupBody::Single(vec![pairs]),
        }
    }

    fn program(lookups: Vec<Lookup>, stages: Vec<u16>) -> Program {
        let mut p = Program {
            num_glyphs: 6000,
            raw_glyphs: vec![10, 11, 20],
            ..Default::default()
        };
        p.lookups = lookups.into_iter().map(Some).collect();
        p.feature_lookups = stages;
        p
    }

    fn build(p: &Program) -> RowResolver {
        let compiled = vec![true; p.lookups.len()];
        let mut fuel = Fuel::new(crate::COMPILE_FUEL);
        build_resolver(p, &compiled, &p.feature_lookups, &mut fuel).unwrap()
    }

    /// Step-0/1 instrumentation: exactly one row-path counter per
    /// non-empty row, zero-changed and always-rule counters, and no
    /// counting for empty rows.
    #[test]
    fn step0_counters() {
        // Three single stages keyed on glyph 10: stages_for(10) has 3
        // entries, so a row of 10s exceeds the density threshold
        // (2 pushes/cell). The tiny arena stays on bitmap scans.
        let p = program(
            vec![
                single_lookup(0, vec![(10, 20)]),
                single_lookup(1, vec![(10, 21)]),
                single_lookup(2, vec![(10, 22)]),
            ],
            vec![0, 1, 2],
        );
        let res = build(&p);
        let mut scratch = ResolverScratch::default();

        let out = res.resolve_row(&[10u16; 65], &[], &mut scratch);
        assert_eq!(out, vec![20u16; 65]);
        assert_eq!(scratch.stats.rows_dense_bitset, 0);
        assert_eq!(scratch.stats.rows_fallback_density, 1);
        assert_eq!(scratch.stats.rows_indexed, 0);
        assert_eq!(scratch.stats.rows_fallback_no_index, 0);

        // Glyph 11 is in no stage bitmap: sparse index path, no stage
        // engages, so no zero-changed count either.
        let out = res.resolve_row(&[11, 11], &[], &mut scratch);
        assert_eq!(out, vec![11, 11]);
        assert_eq!(scratch.stats.rows_indexed, 1);
        assert_eq!(scratch.stats.stages_engaged_zero_changed_index, 0);

        // Empty rows return before path selection: nothing counted.
        let out = res.resolve_row(&[], &[], &mut scratch);
        assert!(out.is_empty());
        assert_eq!(scratch.stats.rows_indexed, 0);
        assert_eq!(scratch.stats.rows_dense_bitset, 0);
        assert_eq!(scratch.stats.rows_fallback_density, 0);
        assert_eq!(scratch.stats.rows_fallback_no_index, 0);

        // No glyph-stage index -> scan fallback counter.
        let mut res_no_index = build(&p);
        res_no_index.glyph_stages = None;
        let out = res_no_index.resolve_row(&[10], &[], &mut scratch);
        assert_eq!(out, vec![20]);
        assert_eq!(scratch.stats.rows_fallback_no_index, 1);
        assert_eq!(scratch.stats.rows_indexed, 0);
        assert_eq!(scratch.stats.rows_dense_bitset, 0);

        // Engaged stage with zero changed positions: identity single
        // mapping 10->10 engages (candidate present) but writes nothing.
        let p = program(vec![single_lookup(0, vec![(10, 10)])], vec![0]);
        let res = build(&p);
        let out = res.resolve_row(&[10, 11], &[], &mut scratch);
        assert_eq!(out, vec![10, 11]);
        assert_eq!(scratch.stats.rows_indexed, 1);
        assert_eq!(scratch.stats.stages_engaged, 1);
        assert_eq!(scratch.stats.stages_engaged_zero_changed_index, 1);

        // Always-check rule: anchor coverage wider than the indexed
        // population cap goes on the always list and is counted.
        let wide = Coverage::from_ranges(vec![(0, 5000)]);
        let p = program(
            vec![
                single_lookup(0, vec![(10, 100)]),
                Lookup {
                    index: 1,
                    raw_type: 6,
                    flags: 0,
                    body: LookupBody::Contextual(vec![vec![Rule {
                        anchor: Pred::Cov(wide),
                        input_extra: vec![Pred::Cov(Coverage::singleton(11))],
                        backtrack: vec![],
                        lookahead: vec![],
                        actions: vec![Action {
                            sequence_index: 0,
                            lookup: 0,
                        }],
                    }]]),
                },
            ],
            vec![1],
        );
        let res = build(&p);
        let out = res.resolve_row(&[10, 11], &[], &mut scratch);
        assert_eq!(out, vec![100, 11]);
        assert_eq!(scratch.stats.rule_tests_always, 1);
    }

    #[test]
    fn dense_bitset_threshold_and_cap() {
        // Exactly two pushes per cell stays on the sparse path.
        let p = program(
            vec![
                single_lookup(0, vec![(10, 20)]),
                single_lookup(1, vec![(10, 21)]),
            ],
            vec![0, 1],
        );
        let res = build(&p);
        let mut scratch = ResolverScratch::default();
        let out = res.resolve_row(&[10u16; 65], &[], &mut scratch);
        assert_eq!(out, vec![20u16; 65]);
        assert_eq!(scratch.stats.rows_indexed, 1);
        assert_eq!(scratch.stats.rows_dense_bitset, 0);

        // Three pushes per cell selects the dense carrier only when the
        // stage-word arena is large enough to amortize bookkeeping.
        let p = program(
            vec![
                single_lookup(0, vec![(10, 20)]),
                single_lookup(1, vec![(10, 21)]),
                single_lookup(2, vec![(10, 22)]),
            ],
            vec![0, 1, 2],
        );
        let res = build(&p);
        let out = res.resolve_row(&[10u16; 65], &[], &mut scratch);
        assert_eq!(out, vec![20u16; 65]);
        assert_eq!(scratch.stats.rows_dense_bitset, 0);
        assert_eq!(scratch.stats.rows_fallback_density, 1);

        let out = res.resolve_row(&[10u16; 3000], &[], &mut scratch);
        assert_eq!(out, vec![20u16; 3000]);
        assert_eq!(scratch.stats.rows_dense_bitset, 1);
        assert_eq!(scratch.stats.rows_fallback_density, 0);

        // A zero-word cap rejects the dense carrier without touching it.
        scratch.prev = vec![10u16; 3000];
        assert!(
            !res.build_dense_bitsets_capped(&mut scratch, 3000, 0)
                .unwrap()
        );
    }

    #[test]
    fn dense_bitset_updates_future_stages_and_reuses_arena() {
        // Initial glyph 10 belongs to stages 0..=2, selecting bitsets.
        // Stage 0 rewrites it to 20: stages 1/2 must lose the position and
        // stage 3 must gain it.
        let p = program(
            vec![
                single_lookup(0, vec![(10, 20)]),
                single_lookup(1, vec![(10, 12)]),
                single_lookup(2, vec![(10, 13)]),
                single_lookup(3, vec![(20, 21)]),
            ],
            vec![0, 1, 2, 3],
        );
        let res = build(&p);
        let mut scan = build(&p);
        scan.glyph_stages = None;
        let mut scratch = ResolverScratch::default();
        let mut scan_scratch = ResolverScratch::default();

        let out = res.resolve_row(&[10u16; 2049], &[], &mut scratch);
        let expected = scan.resolve_row(&[10u16; 2049], &[], &mut scan_scratch);
        assert_eq!(out, expected);
        assert_eq!(out, vec![21u16; 2049]);
        assert_eq!(scratch.stats.rows_dense_bitset, 1);
        let cap = scratch.stage_pos_bits.capacity();
        let out2 = res.resolve_row(&[10u16; 2049], &[], &mut scratch);
        assert_eq!(out2, out);
        assert_eq!(scratch.stage_pos_bits.capacity(), cap);
    }

    #[test]
    fn dense_bitset_reverse_iteration_is_descending_across_words() {
        let reverse = |index, out| Lookup {
            index,
            raw_type: 8,
            flags: 0,
            body: LookupBody::Reverse(vec![ReverseSubtable {
                input_coverage: Coverage::singleton(10),
                backtrack_coverages: vec![],
                lookahead_coverages: vec![],
                substitutes: vec![out],
            }]),
        };
        let lookups = (0..128).map(|i| reverse(i, 20 + i)).collect();
        let p = program(lookups, (0..128).collect());
        let res = build(&p);
        let mut scan = build(&p);
        scan.glyph_stages = None;
        let mut scratch = ResolverScratch::default();
        let mut scan_scratch = ResolverScratch::default();
        for n in [63usize, 64, 65, 128, 129] {
            let row = vec![10u16; n];
            let out = res.resolve_row(&row, &[], &mut scratch);
            let expected = scan.resolve_row(&row, &[], &mut scan_scratch);
            assert_eq!(out, expected, "n={n}");
            assert_eq!(out, vec![20u16; n], "n={n}");
            assert_eq!(scratch.stats.rows_dense_bitset, 1, "n={n}");
        }
    }

    #[test]
    fn dense_bitset_contextual_breaks_match_scan() {
        let contextual = |index| Lookup {
            index,
            raw_type: 6,
            flags: 0,
            body: LookupBody::Contextual(vec![vec![Rule {
                anchor: Pred::Cov(Coverage::singleton(10)),
                input_extra: vec![Pred::Cov(Coverage::singleton(11))],
                backtrack: vec![],
                lookahead: vec![],
                actions: vec![Action {
                    sequence_index: 0,
                    lookup: 4,
                }],
            }]]),
        };
        let p = program(
            vec![
                contextual(0),
                single_lookup(1, vec![(10, 10)]),
                single_lookup(2, vec![(10, 10)]),
                single_lookup(3, vec![(10, 10)]),
                single_lookup(4, vec![(10, 20)]),
                single_lookup(5, vec![(10, 10)]),
                single_lookup(6, vec![(10, 10)]),
                single_lookup(7, vec![(10, 10)]),
            ],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
        );
        let res = build(&p);
        let mut scan = build(&p);
        scan.glyph_stages = None;
        let mut row = [10u16, 11u16].repeat(544);
        let mut breaks = vec![false; row.len()];
        breaks[64] = true;
        breaks[65] = true;
        breaks[128] = true;
        breaks[129] = true;
        let mut scratch = ResolverScratch::default();
        let mut scan_scratch = ResolverScratch::default();
        let out = res.resolve_row(&row, &breaks, &mut scratch);
        let expected = scan.resolve_row(&row, &breaks, &mut scan_scratch);
        assert_eq!(out, expected);
        assert_eq!(scratch.stats.rows_dense_bitset, 1);

        // Same resolver/scratch with a different row length exercises arena
        // resizing and tail-word clearing.
        row.truncate(1024);
        breaks.truncate(1024);
        let out = res.resolve_row(&row, &breaks, &mut scratch);
        let expected = scan.resolve_row(&row, &breaks, &mut scan_scratch);
        assert_eq!(out, expected);
        assert_eq!(scratch.stats.rows_dense_bitset, 1);
    }
}
