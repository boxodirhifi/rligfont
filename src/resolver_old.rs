// SPDX-License-Identifier: Apache-2.0
//! TEST-ONLY reference copy of the pre-rewrite two-pass resolver
//! (AC harvest + backtrack-AC history). Kept so tests can require
//! byte-identical output from the rewritten `crate::resolver` on
//! thousands of real lines and random symbol strings. Not part of
//! the shipped resolution path.
//!
//! Two-pass row resolver (Phase 1c primary resolver).
//!
//! GSUB lookups apply as sequential full passes. For stage k, backtrack
//! matches cells already rewritten by stage k (left of the anchor), while
//! input/lookahead matches cells still holding stage k-1's output (anchor
//! and right). The resolver therefore loops stages in ascending lookup
//! order and, for each engaged stage, runs:
//!
//! - Pass 1 (right context, forward over `prev` = stage k-1's output): an
//!   Aho-Corasick subset over the stage's (anchor + input_extra +
//!   lookahead) patterns harvests per-position candidate rules. A stage
//!   whose input coverage matches no cell in `prev` is skipped outright.
//! - Pass 2 (left context + emission, forward over `cur` = copy of
//!   `prev`): a per-stage backtrack summary is advanced by `cur` (the
//!   same-stage intermediates, never the final row). Per position:
//!   filter candidates by backtrack against that summary, first match
//!   wins within the stage, empty actions block, apply substitutions to
//!   `cur`, advance the stage summary by `cur[i]`.
//!
//! Deferred writes (`sequence_index > 0`) write directly into `cur` at
//! `i + seq` within the stage. Breaks reset segmentation and every
//! stage's backtrack summary. Nested contextual records recurse with a
//! depth cap and use the backtrack summary at the target position. Two
//! row buffers are reused across stages and rows (transient, never a
//! persistent resolved layer — A6).
//!
//! Security (SR-3): a per-row work budget caps total rule/edge/prefilter
//! tests and per-cell candidate sets. On exhaustion the row renders
//! plainly (raw glyphs) and logs once — never panic, never hang.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ir::{ClassDefRanges, Coverage, Gid, LookupBody, Pred, Program, ReverseSubtable};
use crate::{CompileError, Fuel, MAX_CONTEXT, MAX_RULES};

/// Maximum nesting depth for contextual SequenceLookupRecords.
pub const MAX_NESTING_DEPTH: u32 = 4;
/// Per-row work budget: total pass-1 edge tests + pass-2 rule tests
/// (plus prefilter coverage tests).
pub const MAX_ROW_WORK: usize = 200_000;
/// Per-cell candidate-set cap (completions harvested for one anchor).
pub const MAX_CANDIDATES_PER_CELL: usize = 64;

#[derive(Clone, Copy, Debug, Default)]
pub struct ResolveStats {
    /// AC edge tests (pass 1) + contextual rule tests (pass 2).
    pub rule_tests: usize,
    /// Per-row prefilter predicate tests over the stage input coverage.
    pub prefilter_tests: usize,
    /// Stages considered / engaged (prefilter hit) by this row.
    pub stages_checked: usize,
    pub stages_engaged: usize,
    pub max_candidates: usize,
    pub exhausted: bool,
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
    /// Per-position harvested rule ids for the currently engaged stage.
    candidates: Vec<Vec<u16>>,
    /// Row buffers: `prev` is stage k-1's output, `cur` stage k's work.
    prev: Vec<Gid>,
    cur: Vec<Gid>,
    pub stats: ResolveStats,
}

impl ResolverScratch {
    fn reset(&mut self, n: usize) {
        self.candidates.clear();
        self.candidates.resize_with(n, Vec::new);
        self.prev.clear();
        self.cur.clear();
        self.stats = ResolveStats::default();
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
    bt_len: usize,
    reach: usize,
    input_len: usize,
    actions: Vec<crate::ir::Action>,
}

#[derive(Debug, Clone)]
enum ResolverLookup {
    Single(Vec<Vec<(Gid, Gid)>>),
    Contextual(Vec<u32>),
    Reverse(Vec<ReverseSubtable>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageKind {
    Single,
    Contextual,
    Reverse,
}

/// One GSUB stage: prefilter coverage plus the right-context AC over the
/// contextual rules reachable from this stage (its own lookup and any
/// nested contextual record targets). Reverse stages use direct coverage
/// matching and leave the AC tables empty.
#[derive(Debug)]
struct StagePlan {
    lookup: u16,
    kind: StageKind,
    input_preds: Vec<u16>,
    ac_edges: Vec<Vec<(u16, u16)>>,
    ac_term: Vec<Vec<u32>>,
}

#[derive(Debug)]
pub struct RowResolver {
    stages: Vec<u16>,
    plans: Vec<StagePlan>,
    lookups: Vec<Option<ResolverLookup>>,
    rules: Vec<ResolverRule>,
    class_defs: Vec<ClassDefRanges>,
    preds: Vec<Pred>,
    // Backtrack AC over effective-stream patterns (subset, failure links).
    bt_edges: Vec<BTreeMap<u16, usize>>,
    bt_fail: Vec<usize>,
    bt_term: Vec<Vec<u32>>,
    matched_words: usize,
    max_seq: u16,
    logged_exhaustion: AtomicBool,
}

fn single_map(maps: &[Vec<(Gid, Gid)>], g: Gid) -> Option<Gid> {
    for sub in maps {
        for &(inp, out) in sub {
            if inp == g {
                return Some(out);
            }
        }
    }
    None
}

fn ac_insert(
    mut node: u16,
    pid: u16,
    edges: &mut Vec<Vec<(u16, u16)>>,
    term: &mut Vec<Vec<u32>>,
) -> Result<u16, CompileError> {
    let existing = edges
        .get(usize::from(node))
        .and_then(|es| es.iter().find(|&&(p, _)| p == pid).map(|&(_, ch)| ch));
    if let Some(ch) = existing {
        node = ch;
    } else {
        if edges.len() > usize::from(u16::MAX) {
            return Err(CompileError::CapExceeded("resolver AC nodes"));
        }
        let node_idx = usize::from(node);
        if node_idx >= edges.len() {
            return Err(CompileError::InvalidTransition("resolver AC node"));
        }
        edges.push(Vec::new());
        term.push(Vec::new());
        let ch = u16::try_from(edges.len() - 1)
            .map_err(|_| CompileError::CapExceeded("resolver AC nodes"))?;
        edges[node_idx].push((pid, ch));
        node = ch;
    }
    Ok(node)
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

    /// Resolve one row. `breaks[i] == true` resets every stage's context
    /// before cell i (missing entries count as false). Returns per-cell
    /// glyph ids; on work-budget exhaustion returns the raw row plainly.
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
        let is_break = |i: usize| breaks.get(i).copied().unwrap_or(false);

        for plan in &self.plans {
            scratch.stats.stages_checked += 1;
            let Some(hit) = self.stage_hits(plan, &scratch.prev, &mut scratch.stats) else {
                return self.plain(glyphs, scratch);
            };
            if !hit {
                continue;
            }
            scratch.stats.stages_engaged += 1;
            scratch.cur.clear();
            scratch.cur.extend_from_slice(&scratch.prev);

            match plan.kind {
                StageKind::Single => {
                    if let Some(Some(ResolverLookup::Single(maps))) =
                        self.lookups.get(usize::from(plan.lookup))
                    {
                        for g in scratch.cur.iter_mut() {
                            if let Some(nv) = single_map(maps, *g) {
                                *g = nv;
                            }
                        }
                    }
                }
                StageKind::Reverse => {
                    if !self.apply_reverse_stage(
                        plan.lookup,
                        &scratch.prev,
                        &mut scratch.cur,
                        breaks,
                        &mut scratch.stats,
                    ) {
                        return self.plain(glyphs, scratch);
                    }
                }
                StageKind::Contextual => {
                    for cand in scratch.candidates.iter_mut() {
                        cand.clear();
                    }
                    if !self.harvest_stage(
                        plan,
                        &scratch.prev,
                        breaks,
                        &mut scratch.candidates,
                        &mut scratch.stats,
                    ) {
                        return self.plain(glyphs, scratch);
                    }
                    for cand in scratch.candidates.iter_mut() {
                        if cand.len() > 1 {
                            cand.sort_unstable();
                            cand.dedup();
                        }
                    }

                    let mut hist: BTreeSet<u16> = BTreeSet::from([0]);
                    let mut skip_until = 0usize;
                    for i in 0..n {
                        if is_break(i) {
                            hist = BTreeSet::from([0]);
                            skip_until = 0;
                            // Discard deferred writes that crossed a break.
                            scratch.cur[i..].copy_from_slice(&scratch.prev[i..]);
                        }
                        if i < skip_until {
                            let g = scratch.cur[i];
                            hist = self.bt_transition(&hist, g);
                            continue;
                        }
                        let outcome = self.apply_lookup(
                            &mut scratch.cur,
                            &scratch.candidates,
                            &mut scratch.stats.rule_tests,
                            &hist,
                            i,
                            plan.lookup,
                            i,
                            0,
                            &mut skip_until,
                        );
                        if matches!(outcome, ApplyOutcome::BudgetOut) || scratch.stats.over_budget()
                        {
                            return self.plain(glyphs, scratch);
                        }
                        let g = scratch.cur[i];
                        hist = self.bt_transition(&hist, g);
                    }
                }
            }
            std::mem::swap(&mut scratch.prev, &mut scratch.cur);
        }
        scratch.prev.clone()
    }

    /// Per-stage coverage prefilter: does any cell in `prev` match one of
    /// the stage's input predicates? Returns None on budget exhaustion.
    fn stage_hits(&self, plan: &StagePlan, row: &[Gid], stats: &mut ResolveStats) -> Option<bool> {
        if plan.input_preds.is_empty() {
            return Some(false);
        }
        for &gid in row {
            for &pid in &plan.input_preds {
                stats.prefilter_tests += 1;
                if stats.over_budget() {
                    return None;
                }
                if self.pred_matches(pid, gid) {
                    return Some(true);
                }
            }
        }
        Some(false)
    }

    /// Reverse-chain single-substitution stage: full right-to-left pass
    /// directly over the row. OpenType chain names are in logical LTR
    /// order: backtrack coverages read left cells (`prev` at `i-1-j`,
    /// not yet processed); lookahead coverages read right cells (`cur`
    /// at `i+1+j`, already processed/rewritten by this stage). Nearest
    /// first on both sides. No AC is built for reverse stages. Returns
    /// false on work-budget exhaustion.
    fn apply_reverse_stage(
        &self,
        lookup_idx: u16,
        prev: &[Gid],
        cur: &mut [Gid],
        breaks: &[bool],
        stats: &mut ResolveStats,
    ) -> bool {
        let n = cur.len();
        let Some(Some(ResolverLookup::Reverse(tables))) = self.lookups.get(usize::from(lookup_idx))
        else {
            return true;
        };
        for i in (0..n).rev() {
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
                // Backtrack: nearest-first to the left, still unprocessed
                // in `prev`.
                for (j, cov) in table.backtrack_coverages.iter().enumerate() {
                    let Some(dist) = j.checked_add(1) else {
                        matched = false;
                        break;
                    };
                    let Some(pos) = i.checked_sub(dist) else {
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
                // Lookahead: nearest-first to the right, in `cur`, already
                // processed/rewritten by this stage.
                for (j, cov) in table.lookahead_coverages.iter().enumerate() {
                    let Some(pos) = i.checked_add(1).and_then(|v| v.checked_add(j)) else {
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
                // Validate() at build time guarantees this index exists;
                // keep the runtime access panic-free regardless.
                let Some(&out) = table.substitutes.get(sub_index) else {
                    continue;
                };
                cur[i] = out;
                break; // first subtable whose input and context match wins
            }
        }
        true
    }

    /// Pass 1 for one stage: harvest candidate rules over `prev` (the
    /// previous stage's output), respecting break segmentation.
    fn harvest_stage(
        &self,
        plan: &StagePlan,
        row: &[Gid],
        breaks: &[bool],
        candidates: &mut [Vec<u16>],
        stats: &mut ResolveStats,
    ) -> bool {
        let mut seg_start = 0usize;
        let mut ac: BTreeSet<u16> = BTreeSet::new();
        for (i, &gid) in row.iter().enumerate() {
            if breaks.get(i).copied().unwrap_or(false) {
                ac.clear();
                seg_start = i;
            }
            let mut next: BTreeSet<u16> = BTreeSet::new();
            let mut sources: Vec<u16> = Vec::with_capacity(1 + ac.len());
            sources.push(0);
            sources.extend(ac.iter().copied());
            for node in sources {
                if let Some(edges) = plan.ac_edges.get(usize::from(node)) {
                    for &(pid, child) in edges {
                        stats.rule_tests += 1;
                        if stats.over_budget() {
                            return false;
                        }
                        if self.pred_matches(pid, gid) {
                            next.insert(child);
                        }
                    }
                }
            }
            for &node in &next {
                if let Some(terms) = plan.ac_term.get(usize::from(node)) {
                    for &rid in terms {
                        let Some(rule) = self.rules.get(rid as usize) else {
                            continue;
                        };
                        let Ok(rid16) = u16::try_from(rid) else {
                            continue;
                        };
                        let reach = rule.reach;
                        if i >= reach && i - reach >= seg_start {
                            let anchor = i - reach;
                            if let Some(cell) = candidates.get_mut(anchor) {
                                cell.push(rid16);
                                if cell.len() > MAX_CANDIDATES_PER_CELL {
                                    return false;
                                }
                                if cell.len() > stats.max_candidates {
                                    stats.max_candidates = cell.len();
                                }
                            }
                        }
                    }
                }
            }
            ac = next;
        }
        true
    }

    /// Backtrack summary at `anchor`, advanced from the stage's summary at
    /// `base_pos` over the current `cur` values in `base_pos..anchor`.
    fn matched_at(
        &self,
        hist: &BTreeSet<u16>,
        base_pos: usize,
        anchor: usize,
        cur: &[Gid],
    ) -> Vec<u64> {
        let mut h = hist.clone();
        for j in base_pos..anchor {
            let g = cur.get(j).copied().unwrap_or(0);
            h = self.bt_transition(&h, g);
        }
        let mut matched = vec![0u64; self.matched_words];
        for &node in &h {
            if let Some(terms) = self.bt_term.get(usize::from(node)) {
                for &rid in terms {
                    let w = (rid / 64) as usize;
                    if let Some(word) = matched.get_mut(w) {
                        *word |= 1u64 << (rid % 64);
                    }
                }
            }
        }
        matched
    }

    fn plain(&self, glyphs: &[Gid], scratch: &mut ResolverScratch) -> Vec<Gid> {
        scratch.stats.exhausted = true;
        if !self.logged_exhaustion.swap(true, Ordering::Relaxed) {
            eprintln!("rligfont: row work budget exhausted; rendering row plainly");
        }
        glyphs.to_vec()
    }

    fn bt_transition(&self, hist: &BTreeSet<u16>, gid: Gid) -> BTreeSet<u16> {
        let mut next: BTreeSet<u16> = BTreeSet::from([0]);
        for &v in hist {
            if let Some(edges) = self.bt_edges.get(usize::from(v)) {
                for (&pid, &child) in edges {
                    if self.pred_matches(pid, gid) {
                        let mut x = child;
                        loop {
                            next.insert(x as u16);
                            if x == 0 {
                                break;
                            }
                            x = self.bt_fail[x];
                        }
                    }
                }
            }
        }
        next
    }

    /// Apply one lookup at `anchor` to `cur`. Returns Matched if a rule
    /// matched (including guards, which leave the value unchanged but
    /// block the lookup). `base_hist`/`base_pos` locate the backtrack
    /// summary of the enclosing stage pass so nested records at later
    /// sequence indices evaluate backtrack at their own target position.
    #[allow(clippy::too_many_arguments)]
    fn apply_lookup(
        &self,
        cur: &mut [Gid],
        candidates: &[Vec<u16>],
        work: &mut usize,
        base_hist: &BTreeSet<u16>,
        base_pos: usize,
        lookup_idx: u16,
        anchor: usize,
        depth: u32,
        skip_until: &mut usize,
    ) -> ApplyOutcome {
        if anchor >= cur.len() {
            return ApplyOutcome::NoMatch;
        }
        let Some(Some(lookup)) = self.lookups.get(usize::from(lookup_idx)) else {
            return ApplyOutcome::NoMatch;
        };
        match lookup {
            ResolverLookup::Single(maps) => {
                let val = cur[anchor];
                if let Some(out) = single_map(maps, val) {
                    cur[anchor] = out;
                    ApplyOutcome::Matched
                } else {
                    ApplyOutcome::NoMatch
                }
            }
            ResolverLookup::Reverse(_) => {
                // Reverse lookups run only as full stage passes; nested
                // SequenceLookupRecord application is not defined for
                // type 8 (it has no records of its own).
                ApplyOutcome::NoMatch
            }
            ResolverLookup::Contextual(rule_ids) => {
                if depth == 0 && anchor < *skip_until {
                    return ApplyOutcome::NoMatch;
                }
                let matched = self.matched_at(base_hist, base_pos, anchor, cur);
                for &rid in rule_ids {
                    *work += 1;
                    if *work > MAX_ROW_WORK {
                        return ApplyOutcome::BudgetOut;
                    }
                    let rid16 = u16::try_from(rid).unwrap_or(u16::MAX);
                    let cand = candidates.get(anchor).map(|v| v.as_slice()).unwrap_or(&[]);
                    if cand.binary_search(&rid16).is_err() {
                        continue;
                    }
                    let Some(rule) = self.rules.get(rid as usize) else {
                        continue;
                    };
                    if !self.pred_matches(rule.anchor_pid, cur[anchor]) {
                        continue;
                    }
                    if rule.bt_len > 0 && !bit_set(&matched, rid) {
                        continue;
                    }
                    let input_len = rule.input_len;
                    if rule.actions.is_empty() {
                        if depth == 0 {
                            *skip_until = anchor.saturating_add(input_len);
                        }
                        return ApplyOutcome::Matched; // guard blocks stage
                    }
                    let actions = rule.actions.clone();
                    for a in &actions {
                        let target_pos = anchor.saturating_add(usize::from(a.sequence_index));
                        if target_pos >= cur.len() {
                            continue;
                        }
                        let outcome = if depth >= MAX_NESTING_DEPTH {
                            match self.lookups.get(usize::from(a.lookup)) {
                                Some(Some(ResolverLookup::Single(_))) => self.apply_lookup(
                                    cur, candidates, work, base_hist, base_pos, a.lookup,
                                    target_pos, depth, skip_until,
                                ),
                                _ => ApplyOutcome::NoMatch,
                            }
                        } else {
                            self.apply_lookup(
                                cur,
                                candidates,
                                work,
                                base_hist,
                                base_pos,
                                a.lookup,
                                target_pos,
                                depth + 1,
                                skip_until,
                            )
                        };
                        if matches!(outcome, ApplyOutcome::BudgetOut) {
                            return ApplyOutcome::BudgetOut;
                        }
                    }
                    if depth == 0 {
                        *skip_until = anchor.saturating_add(input_len);
                    }
                    return ApplyOutcome::Matched;
                }
                ApplyOutcome::NoMatch
            }
        }
    }
}

enum ApplyOutcome {
    Matched,
    NoMatch,
    BudgetOut,
}

fn bit_set(bits: &[u64], rid: u32) -> bool {
    let w = (rid / 64) as usize;
    match bits.get(w) {
        Some(word) => word & (1u64 << (rid % 64)) != 0,
        None => false,
    }
}

/// Build a two-pass resolver from the extracted program. `compiled`
/// marks lookups eligible for the resolver; `stages` are feature
/// lookups in ascending order. Fuel is charged per pattern symbol.
pub fn build_resolver(
    program: &Program,
    compiled: &[bool],
    stages: &[u16],
    fuel: &mut Fuel,
) -> Result<RowResolver, CompileError> {
    let mut rules: Vec<ResolverRule> = Vec::new();
    let mut lookups: Vec<Option<ResolverLookup>> = vec![None; program.lookups.len()];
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
    let mut bt_patterns: Vec<Vec<u16>> = Vec::new();
    let mut right_patterns: Vec<Vec<u16>> = Vec::new();
    let mut pattern_len = 0usize;
    let mut max_seq = 0u16;
    for (idx, slot) in program.lookups.iter().enumerate() {
        if !compiled.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(l) = slot else { continue };
        match &l.body {
            LookupBody::Single(maps) => {
                lookups[idx] = Some(ResolverLookup::Single(maps.clone()));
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
                let mut ids = Vec::new();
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
                            .rev()
                            .map(|p| pred_id(p, &mut preds))
                            .collect::<Result<_, _>>()?;
                        let right_pids: Vec<u16> = rule
                            .input_extra
                            .iter()
                            .chain(rule.lookahead.iter())
                            .map(|p| pred_id(p, &mut preds))
                            .collect::<Result<_, _>>()?;
                        pattern_len += 1 + bt_pids.len() + right_pids.len();
                        for a in &rule.actions {
                            max_seq = max_seq.max(a.sequence_index);
                        }
                        bt_patterns.push(bt_pids);
                        right_patterns.push(right_pids);
                        ids.push(rid);
                        rules.push(ResolverRule {
                            anchor_pid,
                            bt_len: rule.backtrack.len(),
                            reach: rule.right_reach(),
                            input_len: rule.input_extra.len() + 1,
                            actions: rule.actions.clone(),
                        });
                    }
                }
                lookups[idx] = Some(ResolverLookup::Contextual(ids));
            }
            _ => {}
        }
    }
    fuel.spend(pattern_len as u64)?;
    let matched_words = rules.len().div_ceil(64);

    let mut stage_list: Vec<u16> = stages.to_vec();
    stage_list.sort_unstable();
    stage_list.dedup();
    let mut plans: Vec<StagePlan> = Vec::with_capacity(stage_list.len());
    for &stage_lookup in &stage_list {
        let mut kind = StageKind::Single;
        let mut input_preds: Vec<u16> = Vec::new();
        let mut stage_rids: Vec<u32> = Vec::new();
        match lookups.get(usize::from(stage_lookup)) {
            Some(Some(ResolverLookup::Single(maps))) => {
                let pair_count: usize = maps.iter().map(Vec::len).sum();
                fuel.spend(pair_count as u64)?;
                let mut pairs: Vec<(Gid, Gid)> = Vec::with_capacity(pair_count);
                for sub in maps {
                    for &(inp, _) in sub {
                        pairs.push((inp, inp));
                    }
                }
                let cov = Coverage::from_ranges(pairs);
                input_preds.push(pred_id(&Pred::Cov(cov), &mut preds)?);
            }
            Some(Some(ResolverLookup::Reverse(tables))) => {
                kind = StageKind::Reverse;
                let range_count: usize = tables.iter().map(|t| t.input_coverage.ranges.len()).sum();
                fuel.spend(range_count as u64)?;
                let mut pairs: Vec<(Gid, Gid)> = Vec::with_capacity(range_count);
                for table in tables {
                    for &(s, e) in &table.input_coverage.ranges {
                        pairs.push((s, e));
                    }
                }
                let cov = Coverage::from_ranges(pairs);
                input_preds.push(pred_id(&Pred::Cov(cov), &mut preds)?);
            }
            Some(Some(ResolverLookup::Contextual(own_rids))) => {
                kind = StageKind::Contextual;
                for &rid in own_rids {
                    if let Some(rule) = rules.get(rid as usize) {
                        if !input_preds.contains(&rule.anchor_pid) {
                            input_preds.push(rule.anchor_pid);
                        }
                    }
                }
                // Include nested contextual record targets so their rules
                // are harvested against this stage's `prev` buffer.
                let mut visited: BTreeSet<u16> = BTreeSet::new();
                let mut stack: Vec<u16> = vec![stage_lookup];
                while let Some(li) = stack.pop() {
                    fuel.spend(1)?;
                    if !visited.insert(li) {
                        continue;
                    }
                    if let Some(Some(ResolverLookup::Contextual(rids))) =
                        lookups.get(usize::from(li))
                    {
                        for &rid in rids {
                            fuel.spend(1)?;
                            stage_rids.push(rid);
                            if let Some(rule) = rules.get(rid as usize) {
                                for a in &rule.actions {
                                    fuel.spend(1)?;
                                    if matches!(
                                        lookups.get(usize::from(a.lookup)),
                                        Some(Some(ResolverLookup::Contextual(_)))
                                    ) {
                                        stack.push(a.lookup);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        let mut ac_edges: Vec<Vec<(u16, u16)>> = vec![Vec::new()];
        let mut ac_term: Vec<Vec<u32>> = vec![Vec::new()];
        for &rid in &stage_rids {
            let ridus = rid as usize;
            let Some(rule) = rules.get(ridus) else {
                continue;
            };
            let right_len = right_patterns.get(ridus).map_or(0, Vec::len);
            fuel.spend(1u64 + right_len as u64)?;
            let mut node = 0u16;
            node = ac_insert(node, rule.anchor_pid, &mut ac_edges, &mut ac_term)?;
            if let Some(right) = right_patterns.get(ridus) {
                for &pid in right {
                    node = ac_insert(node, pid, &mut ac_edges, &mut ac_term)?;
                }
            }
            if let Some(terms) = ac_term.get_mut(usize::from(node)) {
                terms.push(rid);
            }
        }
        plans.push(StagePlan {
            lookup: stage_lookup,
            kind,
            input_preds,
            ac_edges,
            ac_term,
        });
    }

    // Backtrack AC trie over effective-stream patterns (stream order).
    let mut bt_edges: Vec<BTreeMap<u16, usize>> = vec![BTreeMap::new()];
    let mut bt_term: Vec<Vec<u32>> = vec![Vec::new()];
    for (rid, pat) in bt_patterns.iter().enumerate() {
        if pat.is_empty() {
            continue;
        }
        let mut node = 0usize;
        for &pid in pat {
            let next = match bt_edges[node].get(&pid) {
                Some(&n) => n,
                None => {
                    bt_edges.push(BTreeMap::new());
                    bt_term.push(Vec::new());
                    let n = bt_edges.len() - 1;
                    bt_edges[node].insert(pid, n);
                    n
                }
            };
            node = next;
        }
        bt_term[node].push(rid as u32);
    }
    let n_nodes = bt_edges.len();
    let mut bt_fail = vec![0usize; n_nodes];
    {
        let mut queue: Vec<usize> = Vec::new();
        let root_children: Vec<usize> = bt_edges[0].values().copied().collect();
        for ch in root_children {
            bt_fail[ch] = 0;
            queue.push(ch);
        }
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let children: Vec<(u16, usize)> = bt_edges[u].iter().map(|(&p, &c)| (p, c)).collect();
            for (pid, child) in children {
                let mut f = bt_fail[u];
                let target = loop {
                    if let Some(&g) = bt_edges[f].get(&pid) {
                        break g;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = bt_fail[f];
                };
                bt_fail[child] = target;
                queue.push(child);
            }
        }
    }

    Ok(RowResolver {
        stages: stage_list,
        plans,
        lookups,
        rules,
        class_defs: program.class_defs.clone(),
        preds,
        bt_edges,
        bt_fail,
        bt_term,
        matched_words,
        max_seq,
        logged_exhaustion: AtomicBool::new(false),
    })
}
