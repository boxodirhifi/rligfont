// SPDX-License-Identifier: Apache-2.0
//! Two-pass row resolver (Phase 1c primary resolver).
//!
//! A terminal row is ~200 cells; two linear passes over it are free and
//! nothing is enumerated ahead of time, so nothing can explode:
//!
//! - Pass 1 (right context, forward over the RAW row): an
//!   Aho-Corasick subset over (anchor + input_extra + lookahead)
//!   patterns at natural depth records, per position, which rules'
//!   right-patterns completed with that anchor. No delay line, no
//!   per-position signature window.
//! - Pass 2 (left context + emission, forward): carry the
//!   effective-stream backtrack summary (backtrack-AC subset over
//!   emitted glyphs, A1). Per position: filter candidates by
//!   backtrack satisfaction against the summary, apply stages in
//!   ascending lookup order (first match per stage; empty-action
//!   guards block their stage), emit, advance the summary by the
//!   emitted glyph.
//!
//! Deferred writes (`sequence_index > 0`) go through a bounded
//! pending-write map keyed by absolute position, applied on arrival.
//! Nested contextual records recurse with a depth cap. Breaks reset
//! both passes. One reusable scratch buffer per resolver serves all
//! rows (transient, never a persistent resolved layer — A6).
//!
//! Security (SR-3): a per-row work budget caps total rule/edge tests
//! and per-cell candidate sets. On exhaustion the row renders plainly
//! (raw glyphs) and logs once — never panic, never hang.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ir::{ClassDefRanges, Gid, LookupBody, Pred, Program};
use crate::{CompileError, Fuel};

/// Maximum nesting depth for contextual SequenceLookupRecords.
pub const MAX_NESTING_DEPTH: u32 = 4;
/// Per-row work budget: total pass-1 edge tests + pass-2 rule tests.
pub const MAX_ROW_WORK: usize = 200_000;
/// Per-cell candidate-set cap (completions harvested for one anchor).
pub const MAX_CANDIDATES_PER_CELL: usize = 64;

#[derive(Clone, Copy, Debug, Default)]
pub struct ResolveStats {
    pub rule_tests: usize,
    pub max_candidates: usize,
    pub exhausted: bool,
}

#[derive(Default)]
pub struct ResolverScratch {
    /// Per-position harvested rule ids (pass 1 output).
    candidates: Vec<Vec<u16>>,
    /// Working glyph buffer (raw copy mutated by pending writes).
    buffer: Vec<Gid>,
    /// Effective-stream backtrack summary (bt-AC subset node set).
    hist: BTreeSet<u16>,
    /// Pending deferred writes by absolute position.
    pending: BTreeMap<usize, Gid>,
    pass1_state: BTreeSet<u16>,
    pub stats: ResolveStats,
}

impl ResolverScratch {
    fn reset(&mut self, n: usize) {
        self.candidates.clear();
        self.candidates.resize_with(n, Vec::new);
        self.buffer.clear();
        self.hist.clear();
        self.pending.clear();
        self.pass1_state.clear();
        self.stats = ResolveStats::default();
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
}

#[derive(Debug)]
pub struct RowResolver {
    stages: Vec<u16>,
    lookups: Vec<Option<ResolverLookup>>,
    rules: Vec<ResolverRule>,
    class_defs: Vec<ClassDefRanges>,
    preds: Vec<Pred>,
    // Raw AC over (anchor + right) patterns, subset construction.
    ac_edges: Vec<Vec<(u16, u16)>>,
    ac_term: Vec<Vec<u32>>,
    // Backtrack AC over the effective stream (subset, failure links).
    bt_edges: Vec<BTreeMap<u16, usize>>,
    bt_fail: Vec<usize>,
    bt_term: Vec<Vec<u32>>,
    matched_words: usize,
    max_seq: u16,
    logged_exhaustion: AtomicBool,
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

    /// Resolve one row. `breaks[i] == true` resets both passes before
    /// cell i (missing entries count as false). Returns per-cell glyph
    /// ids; on work-budget exhaustion returns the raw row plainly.
    pub fn resolve_row(
        &self,
        glyphs: &[Gid],
        breaks: &[bool],
        scratch: &mut ResolverScratch,
    ) -> Vec<Gid> {
        let n = glyphs.len();
        scratch.reset(n);
        scratch.buffer.extend_from_slice(glyphs);
        if n == 0 {
            return Vec::new();
        }
        let is_break = |i: usize| breaks.get(i).copied().unwrap_or(false);

        // Pass 1: raw AC subset, harvest completions per anchor.
        let mut seg_start = 0usize;
        let mut ac: BTreeSet<u16> = BTreeSet::new();
        for i in 0..n {
            if is_break(i) {
                ac.clear();
                seg_start = i;
            }
            let gid = glyphs[i];
            let mut next: BTreeSet<u16> = BTreeSet::new();
            let mut sources: Vec<u16> = vec![0];
            sources.extend(ac.iter().copied());
            for node in sources {
                if let Some(edges) = self.ac_edges.get(usize::from(node)) {
                    for &(pid, child) in edges {
                        scratch.stats.rule_tests += 1;
                        if self.pred_matches(pid, gid) {
                            next.insert(child);
                        }
                    }
                }
            }
            if scratch.stats.rule_tests > MAX_ROW_WORK {
                return self.plain(glyphs, scratch);
            }
            for &node in &next {
                if let Some(terms) = self.ac_term.get(usize::from(node)) {
                    for &rid in terms {
                        let reach = self.rules[rid as usize].reach;
                        if i >= reach && i - reach >= seg_start {
                            let anchor = i - reach;
                            scratch.candidates[anchor].push(rid as u16);
                            if scratch.candidates[anchor].len() > MAX_CANDIDATES_PER_CELL {
                                return self.plain(glyphs, scratch);
                            }
                            if scratch.candidates[anchor].len() > scratch.stats.max_candidates {
                                scratch.stats.max_candidates = scratch.candidates[anchor].len();
                            }
                        }
                    }
                }
            }
            ac = next;
        }
        scratch.pass1_state = ac;
        for cand in scratch.candidates.iter_mut() {
            cand.sort_unstable();
            cand.dedup();
        }

        // Pass 2: decisions in stream order per segment.
        let mut skip_until: BTreeMap<u16, usize> = BTreeMap::new();
        let mut hist: BTreeSet<u16> = BTreeSet::from([0]);
        let mut seg_start = 0usize;
        for i in 0..n {
            if is_break(i) {
                hist = BTreeSet::from([0]);
                scratch.pending.clear();
                skip_until.clear();
                seg_start = i;
            }
            let _ = seg_start;
            // Backtrack-matched rule bitset from the summary.
            let mut matched = vec![0u64; self.matched_words];
            for &node in &hist {
                if let Some(terms) = self.bt_term.get(usize::from(node)) {
                    for &rid in terms {
                        let w = (rid / 64) as usize;
                        if let Some(word) = matched.get_mut(w) {
                            *word |= 1u64 << (rid % 64);
                        }
                    }
                }
            }
            let cand = scratch.candidates[i].clone();
            let mut val = scratch.pending.remove(&i).unwrap_or(scratch.buffer[i]);
            let mut ctx = SimCtx {
                resolver: self,
                buffer: &mut scratch.buffer,
                pending: &mut scratch.pending,
                candidates: &scratch.candidates,
                matched: &matched,
                work: &mut scratch.stats.rule_tests,
                skip_until: &mut skip_until,
            };
            for &stage_lookup in &self.stages {
                match ctx.apply_lookup(stage_lookup, i, val, &cand, 0) {
                    ApplyOutcome::Matched(new_val) => {
                        val = new_val;
                    }
                    ApplyOutcome::NoMatch | ApplyOutcome::BudgetOut => {}
                }
                if *ctx.work > MAX_ROW_WORK {
                    return self.plain(glyphs, scratch);
                }
            }
            scratch.buffer[i] = val;
            // Advance the backtrack summary by the emitted glyph.
            hist = self.bt_transition(&hist, val);
        }
        scratch.buffer.clone()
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
}

enum ApplyOutcome {
    Matched(Gid),
    NoMatch,
    BudgetOut,
}

struct SimCtx<'a> {
    resolver: &'a RowResolver,
    buffer: &'a mut [Gid],
    pending: &'a mut BTreeMap<usize, Gid>,
    candidates: &'a [Vec<u16>],
    matched: &'a [u64],
    work: &'a mut usize,
    /// Per-lookup skip-ahead frontier (GSUB input-span advance).
    skip_until: &'a mut BTreeMap<u16, usize>,
}

impl<'a> SimCtx<'a> {
    fn bit_set(&self, rid: u32) -> bool {
        let w = (rid / 64) as usize;
        match self.matched.get(w) {
            Some(word) => word & (1u64 << (rid % 64)) != 0,
            None => false,
        }
    }

    fn effective_at(&self, pos: usize) -> Gid {
        self.pending
            .get(&pos)
            .copied()
            .unwrap_or_else(|| self.buffer.get(pos).copied().unwrap_or(0))
    }

    /// Apply one lookup at anchor `anchor` to value `val_in`.
    /// Returns the new value if a rule matched (including guards,
    /// which leave the value unchanged but block the lookup).
    fn apply_lookup(
        &mut self,
        lookup_idx: u16,
        anchor: usize,
        val_in: Gid,
        cand: &[u16],
        depth: u32,
    ) -> ApplyOutcome {
        let Some(Some(lookup)) = self.resolver.lookups.get(usize::from(lookup_idx)) else {
            return ApplyOutcome::NoMatch;
        };
        match lookup {
            ResolverLookup::Single(maps) => {
                for sub in maps.iter() {
                    for &(inp, out) in sub {
                        if inp == val_in {
                            return ApplyOutcome::Matched(out);
                        }
                    }
                }
                ApplyOutcome::NoMatch
            }
            ResolverLookup::Contextual(rule_ids) => {
                if depth == 0
                    && matches!(self.skip_until.get(&lookup_idx), Some(&until) if anchor < until)
                {
                    return ApplyOutcome::NoMatch;
                }
                let rule_ids: Vec<u32> = rule_ids.clone();
                let mut val = val_in;
                for rid in rule_ids {
                    *self.work += 1;
                    if *self.work > MAX_ROW_WORK {
                        return ApplyOutcome::BudgetOut;
                    }
                    let rid16 = u16::try_from(rid).unwrap_or(u16::MAX);
                    if cand.binary_search(&rid16).is_err() {
                        continue;
                    }
                    let Some(rule) = self.resolver.rules.get(rid as usize) else {
                        continue;
                    };
                    if !self.resolver.pred_matches(rule.anchor_pid, val) {
                        continue;
                    }
                    if rule.bt_len > 0 && !self.bit_set(rid) {
                        continue;
                    }
                    let input_len = rule.input_len;
                    if rule.actions.is_empty() {
                        if depth == 0 {
                            self.skip_until.insert(lookup_idx, anchor + input_len);
                        }
                        return ApplyOutcome::Matched(val); // guard blocks stage
                    }
                    let actions = rule.actions.clone();
                    for a in &actions {
                        let target_pos = anchor.saturating_add(usize::from(a.sequence_index));
                        let base_val = if target_pos == anchor {
                            val
                        } else {
                            self.effective_at(target_pos)
                        };
                        let new_val = if depth >= MAX_NESTING_DEPTH {
                            match self.resolver.lookups.get(usize::from(a.lookup)) {
                                Some(Some(ResolverLookup::Single(_))) => {
                                    self.apply_lookup(a.lookup, target_pos, base_val, &[], depth)
                                }
                                _ => ApplyOutcome::NoMatch,
                            }
                        } else {
                            let tcand: &[u16] = self
                                .candidates
                                .get(target_pos)
                                .map(|v| v.as_slice())
                                .unwrap_or(&[]);
                            self.apply_lookup(a.lookup, target_pos, base_val, tcand, depth + 1)
                        };
                        if let ApplyOutcome::Matched(nv) = new_val {
                            if target_pos == anchor {
                                val = nv;
                            } else {
                                self.pending.insert(target_pos, nv);
                            }
                        }
                    }
                    if depth == 0 {
                        self.skip_until.insert(lookup_idx, anchor + input_len);
                    }
                    return ApplyOutcome::Matched(val);
                }
                ApplyOutcome::NoMatch
            }
        }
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
    fn pred_id(pred: &Pred, preds: &mut Vec<Pred>) -> u16 {
        if let Some(p) = preds.iter().position(|q| q == pred) {
            return p as u16;
        }
        preds.push(pred.clone());
        (preds.len() - 1) as u16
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
            LookupBody::Contextual(subs) => {
                let mut ids = Vec::new();
                for sub in subs {
                    for rule in sub {
                        let anchor_pid = pred_id(&rule.anchor, &mut preds);
                        let bt_pids: Vec<u16> = rule
                            .backtrack
                            .iter()
                            .rev()
                            .map(|p| pred_id(p, &mut preds))
                            .collect();
                        let right_pids: Vec<u16> = rule
                            .input_extra
                            .iter()
                            .chain(rule.lookahead.iter())
                            .map(|p| pred_id(p, &mut preds))
                            .collect();
                        pattern_len += 1 + bt_pids.len() + right_pids.len();
                        for a in &rule.actions {
                            max_seq = max_seq.max(a.sequence_index);
                        }
                        bt_patterns.push(bt_pids);
                        right_patterns.push(right_pids);
                        ids.push(rules.len() as u32);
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

    // Raw AC trie over [anchor] + right patterns (natural depth).
    let mut ac_edges: Vec<Vec<(u16, u16)>> = vec![Vec::new()];
    let mut ac_term: Vec<Vec<u32>> = vec![Vec::new()];
    for (rid, rule) in rules.iter().enumerate() {
        let mut node: u16 = 0;
        let insert = |pid: u16,
                      node: &mut u16,
                      ac_edges: &mut Vec<Vec<(u16, u16)>>,
                      ac_term: &mut Vec<Vec<u32>>| {
            *node = match ac_edges[usize::from(*node)]
                .iter()
                .find(|&&(p, _)| p == pid)
                .map(|&(_, ch)| ch)
            {
                Some(ch) => ch,
                None => {
                    ac_edges.push(Vec::new());
                    ac_term.push(Vec::new());
                    let ch = (ac_edges.len() - 1) as u16;
                    ac_edges[usize::from(*node)].push((pid, ch));
                    ch
                }
            };
        };
        insert(rule.anchor_pid, &mut node, &mut ac_edges, &mut ac_term);
        for &pid in &right_patterns[rid] {
            insert(pid, &mut node, &mut ac_edges, &mut ac_term);
        }
        ac_term[usize::from(node)].push(rid as u32);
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

    let mut stage_list: Vec<u16> = stages.to_vec();
    stage_list.sort_unstable();
    stage_list.dedup();
    Ok(RowResolver {
        stages: stage_list,
        lookups,
        rules,
        class_defs: program.class_defs.clone(),
        preds,
        ac_edges,
        ac_term,
        bt_edges,
        bt_fail,
        bt_term,
        matched_words,
        max_seq,
        logged_exhaustion: AtomicBool::new(false),
    })
}
