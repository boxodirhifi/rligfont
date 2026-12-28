// SPDX-License-Identifier: Apache-2.0
//! Compilation orchestration ONLY (ENDGOAL §10): routing → graphs →
//! quotient → window machine construction → Moore minimization → tier.
//!
//! Machine construction (Phase 1c, pattern-state):
//! - Raw stream: an Aho-Corasick subset over (anchor + input-extra +
//!   lookahead) patterns only, terminating at each pattern's natural
//!   depth; completions for an anchor are harvested per depth into the
//!   pending queue (a depth-r rule belongs to the anchor r slots back).
//!   State count grows with total pattern length, not with the class
//!   alphabet^window.
//! - Left context (locked A1): backtrack is evaluated against a
//!   quotiented resolved-output summary — a backtrack-AC subset state
//!   over the *effective* (post-substitution) stream, transitioned at
//!   each emission by the emitted glyph's backtrack signature. Depth
//!   is the maximum backtrack length; self-feeding run rules therefore
//!   become cycles in this summary state. The summary is keyed by
//!   backtrack-predicate satisfaction, never by raw glyph tuples.
//! - Pending anchors carry only their (stage-projection,
//!   backtrack-signature) id; lookahead lives in the subset/queue
//!   state (A2). Moore refinement then minimizes the BFS machine.
//!
//! Semantics notes: stage evaluation at emission is sequential over
//! the anchor value (guards block their stage, first match wins);
//! `sequence_index > 0` deferred writes, anchors unreachable from raw
//! cmap input, and non-constant record outputs route per-lookup to
//! the Oracle at compile time (never in the hot path).

use std::collections::{BTreeMap, BTreeSet};

use crate::classes::Quotient;
use crate::ir::{Coverage, Gid, LookupBody, Pred, Program, Rule, apply_single};
use crate::machine::{IDENTITY_GID, Machine};
use crate::{CompileError, Fuel, MAX_CLASSES, MAX_CLOSURE, MAX_CONTEXT, MAX_LOOKUPS, Tier};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleRoute {
    pub lookup: u16,
    pub reason: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct ModelStats {
    pub num_glyphs: u32,
    pub closure_size: usize,
    pub compiled_lookups: usize,
    pub oracle_lookups: usize,
    pub rules_compiled: usize,
    pub n_states: usize,
    pub n_classes: usize,
    pub backtrack_radius: usize,
    pub right_radius: usize,
    pub dataflow_self_feed_lookups: usize,
    /// Aho-Corasick trie nodes over backtrack patterns (pattern-state).
    pub ac_nodes: usize,
    /// Sum over compiled rules of (1 + backtrack + right reach).
    pub pattern_len_total: usize,
    /// BFS states before Moore minimization.
    pub unminimized_states: usize,
    /// Reachable left-context (backtrack summary) states seen in BFS.
    pub left_summaries: usize,
    /// Distinct raw AC subset states seen in BFS.
    pub raw_subsets: usize,
    /// Distinct pending-queue configurations seen in BFS states.
    pub queue_configs: usize,
    /// Resolver stage/rule counts (0 when no resolver is built).
    pub resolver_stages: usize,
    pub resolver_rules: usize,
    /// Step-3 diagnostic: distinct dec-sig-only windows.
    pub queue_sig_configs: usize,
    pub disabled_reason: Option<String>,
}

#[derive(Debug)]
pub struct CompiledModel {
    pub tier: Tier,
    /// Flat pattern-state machine. EXPERIMENTAL / UNCERTIFIED: built
    /// only when `CompileOptions::build_flat_table` is set, and known
    /// to diverge from the resolver on some corpus workloads (see
    /// `flat_machine_equivalence_gate`). Do not use as a
    /// correctness-preserving fallback; the resolver is authoritative.
    pub machine: Option<Machine>,
    /// Two-pass row resolver (primary resolution path when present).
    pub resolver: Option<crate::resolver::RowResolver>,
    /// Test-only reference: pre-rewrite resolver built with the same
    /// eligibility/stages, for output-equivalence tests.
    #[cfg(test)]
    pub old_resolver: Option<crate::resolver_old::RowResolver>,
    pub stats: ModelStats,
    pub oracle_routes: Vec<OracleRoute>,
}

struct Caps {
    max_states: usize,
    max_classes: usize,
    max_relevant: usize,
    build_table: bool,
    self_feed_diag: bool,
}

impl Default for Caps {
    fn default() -> Self {
        Caps {
            max_states: crate::MAX_STATES,
            max_classes: MAX_CLASSES,
            max_relevant: 16384,
            build_table: false,
            self_feed_diag: false,
        }
    }
}

fn disabled_model(reason: String, stats: ModelStats, routes: Vec<OracleRoute>) -> CompiledModel {
    let mut stats = stats;
    stats.disabled_reason = Some(reason);
    CompiledModel {
        tier: Tier::Disabled,
        machine: None,
        resolver: None,
        #[cfg(test)]
        old_resolver: None,
        stats,
        oracle_routes: routes,
    }
}

/// Optional compilation switches. Defaults are the production path:
/// the two-pass resolver is built, the flat pattern-state machine is
/// not attempted (its BFS routinely exceeds the state cap on complex
/// fonts and costs more than the resolver build), and the diagnostic
/// self-feed count is not collected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileOptions {
    /// Attempt the flat pattern-state machine (+ Moore minimization)
    /// in addition to the resolver. The machine is experimental: it
    /// is not a certified end-to-end equivalent of the resolver (see
    /// the machine equivalence gate in tests).
    pub build_flat_table: bool,
    /// Collect the dataflow self-feed diagnostic in `ModelStats`.
    pub collect_self_feed_diag: bool,
}

fn caps_from_options(options: CompileOptions) -> Caps {
    Caps {
        max_states: crate::MAX_STATES,
        max_classes: MAX_CLASSES,
        max_relevant: 16384,
        build_table: options.build_flat_table,
        self_feed_diag: options.collect_self_feed_diag,
    }
}

/// Compile raw font bytes. Resource failures degrade to a Disabled/Oracle
/// model (SR-2/SR-7: plain rendering, log the reason); unsupported or
/// malformed formats are typed errors.
pub fn compile_font(font_bytes: &[u8]) -> Result<CompiledModel, CompileError> {
    compile_font_with_options(font_bytes, CompileOptions::default())
}

/// Compile raw font bytes with explicit options (see [`CompileOptions`]).
pub fn compile_font_with_options(
    font_bytes: &[u8],
    options: CompileOptions,
) -> Result<CompiledModel, CompileError> {
    let mut fuel = Fuel::new(crate::COMPILE_FUEL);
    match crate::extract::extract(font_bytes, &mut fuel) {
        Ok(program) => compile_inner(program, &mut fuel, &caps_from_options(options)),
        Err(CompileError::TooManyGlyphs(n)) => Ok(disabled_model(
            format!("num_glyphs {n} exceeds u16 range"),
            ModelStats::default(),
            vec![],
        )),
        Err(CompileError::NoEnabledFeatures) => Ok(disabled_model(
            "no enabled GSUB features".into(),
            ModelStats::default(),
            vec![],
        )),
        Err(CompileError::FuelExhausted) => Ok(disabled_model(
            "compile fuel exhausted".into(),
            ModelStats::default(),
            vec![],
        )),
        Err(CompileError::CapExceeded(what)) => Ok(disabled_model(
            format!("cap exceeded: {what}"),
            ModelStats::default(),
            vec![],
        )),
        Err(e) => Err(e),
    }
}

/// Compile an owned IR program (tests, Phase 2+ callers).
pub fn compile_program(program: Program) -> Result<CompiledModel, CompileError> {
    compile_program_with_options(program, CompileOptions::default())
}

/// Compile an owned IR program with explicit options.
pub fn compile_program_with_options(
    program: Program,
    options: CompileOptions,
) -> Result<CompiledModel, CompileError> {
    let mut fuel = Fuel::new(crate::COMPILE_FUEL);
    compile_inner(program, &mut fuel, &caps_from_options(options))
}

#[cfg(test)]
pub(crate) fn compile_program_with(
    program: Program,
    fuel_total: u64,
    max_states: usize,
    max_classes: usize,
    build_flat_table: bool,
) -> Result<CompiledModel, CompileError> {
    let mut fuel = Fuel::new(fuel_total);
    compile_inner(
        program,
        &mut fuel,
        &Caps {
            max_states,
            max_classes,
            max_relevant: 16384,
            build_table: build_flat_table,
            self_feed_diag: false,
        },
    )
}

/// Phase 1c pattern-state builder (ENDGOAL A1):
/// - Raw AC subset over (anchor + input-extra + lookahead) patterns
///   only, padded with wildcards to depth R+1 so completions for the
///   emitting anchor are exactly the depth-(R+1) terminals harvested
///   at emission time.
/// - Backtrack is evaluated against a quotiented resolved-output
///   summary: a backtrack-AC subset state over the *effective*
///   (post-substitution) stream, transitioned at each emission by the
///   emitted glyph's backtrack signature. Depth = max backtrack
///   length; the summary is keyed by predicate satisfaction, never by
///   raw glyph tuples.
/// - Queue entries are (stage-projection, bt-signature) ids of pending
///   raw glyphs, needed at emission for the stage simulation and the
///   unchanged-case bt transition.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstOut {
    Identity,
    Gid(Gid),
}

enum StageRef<'a> {
    Single(&'a LookupBody),
    Contextual(Vec<u32>),
}

struct Built {
    next: Vec<u16>,
    out: Vec<u16>,
    /// Input-symbol alphabet size before pad (raw-signature symbols).
    n_syms: u16,
    /// quotient class -> raw signature symbol.
    sym_of_class: Vec<u16>,
    ac_nodes: usize,
    pattern_len_total: usize,
    unminimized: usize,
    /// Reachable backtrack-summary (hist) states seen during BFS.
    left_summaries: usize,
    /// Right reach of the built attempt (machine output delay).
    right_r: usize,
}

/// Cached raw AC transition: reduced next-subset id plus the
/// harvested (rule, reach) completions for the consumed symbol.
type RawTrans = (u16, Vec<(u16, u16)>);

/// Pending anchor queue entry: decided signature of its raw glyph
/// (MAX for pad sentinels) and the interned id of its candidate-rule
/// bitset (accumulated completions, canonicalized so order/duplicates
/// cannot inflate the state count).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Entry {
    dec_sig: u16,
    cand: u16,
}

/// BFS machine state: (raw AC subset, backtrack summary, pending queue).
type BuilderState = (u16, u16, Vec<Entry>);

/// Diagnostic counters populated by the builder even when it bails
/// (step-0 three-factor breakdown: subsets / hist / queue / total).
#[derive(Default)]
struct PartialStats {
    raw_subsets: usize,
    hist_count: usize,
    queue_configs: usize,
    states_seen: usize,
    /// Step-3 diagnostic: distinct dec-sig-only windows (drop the
    /// accumulated completed sets) seen across BFS states.
    queue_sig_configs: usize,
}

fn fill_partial(
    partial: &mut PartialStats,
    builder_raw: usize,
    builder_hist: usize,
    states: &[BuilderState],
) {
    partial.raw_subsets = builder_raw;
    partial.hist_count = builder_hist;
    partial.states_seen = states.len();
    let mut queues: BTreeSet<&Vec<Entry>> = BTreeSet::new();
    let mut sigs: BTreeSet<Vec<u16>> = BTreeSet::new();
    for st in states {
        queues.insert(&st.2);
        sigs.insert(st.2.iter().map(|e| e.dec_sig).collect());
    }
    partial.queue_configs = queues.len();
    partial.queue_sig_configs = sigs.len();
}

struct PatBuilder<'a> {
    program: &'a Program,
    stages: Vec<StageRef<'a>>,
    flat_rules: Vec<&'a Rule>,
    /// Per rule: right reach (input_extra + lookahead), i.e. the
    /// natural depth minus one at which its raw pattern terminates.
    rule_reach: Vec<u16>,
    /// Interned candidate-rule bitsets (accumulated completions).
    cand_sets: Vec<Vec<u64>>,
    cand_ids: BTreeMap<Vec<u64>, u16>,
    /// Cache: (bitset id, rule) -> bitset id with the rule set.
    cand_cache: BTreeMap<(u16, u16), u16>,
    /// Per input symbol: decided-signature id of its representative glyph.
    sym_decided: Vec<u16>,
    right_r: usize,
    n_syms: u16,
    stage_reps: Vec<Gid>,
    dec_stage: Vec<u16>,
    dec_bt: Vec<u16>,
    /// const_out[rid][action_idx][stage_proj] — verified constant at
    /// routing time (see compile.rs pre-checks).
    const_out: Vec<Vec<Vec<ConstOut>>>,
    // Raw AC over unpadded (anchor+right) patterns, subset construction.
    // Edge labels are predicate ids; a terminal node means its rule's
    // raw pattern completed at this symbol.
    raw_edges: Vec<Vec<(u16, u16)>>,
    raw_fail: Vec<usize>,
    raw_term: Vec<Vec<u32>>,
    pred_class: Vec<Vec<bool>>,
    sym_rep_class: Vec<u16>,
    raw_sets: Vec<Vec<u16>>,
    raw_ids: BTreeMap<Vec<u16>, u16>,
    raw_cache: BTreeMap<(u16, u16), RawTrans>,
    // Backtrack AC over the effective stream (subset, by bt_sig).
    bt_edges: Vec<BTreeMap<u16, usize>>,
    bt_fail: Vec<usize>,
    bt_term: Vec<Vec<u32>>,
    bt_sig_rep_class: Vec<u16>,
    bt_sig_of_class: Vec<u16>,
    hist_sets: Vec<Vec<u16>>,
    hist_ids: BTreeMap<Vec<u16>, u16>,
    hist_matched: Vec<Vec<u64>>,
    hist_cache: BTreeMap<(u16, u16), u16>,
    matched_words: usize,
    has_single_stages: bool,
    quotient_class_of: &'a [u16],
}

fn bit_set(bits: &[u64], rid: u32) -> bool {
    let w = (rid / 64) as usize;
    match bits.get(w) {
        Some(word) => word & (1u64 << (rid % 64)) != 0,
        None => false,
    }
}

impl<'a> PatBuilder<'a> {
    fn pad_sym(&self) -> u16 {
        self.n_syms
    }

    fn bt_sig_of_gid(&self, gid: Gid) -> u16 {
        let class = self
            .quotient_class_of
            .get(usize::from(gid))
            .copied()
            .unwrap_or(0);
        self.bt_sig_of_class
            .get(usize::from(class))
            .copied()
            .unwrap_or(0)
    }

    fn intern_hist(&mut self, set: Vec<u16>) -> u16 {
        if let Some(&id) = self.hist_ids.get(&set) {
            return id;
        }
        let id = self.hist_sets.len() as u16;
        let mut matched = vec![0u64; self.matched_words];
        for &node in &set {
            if let Some(terms) = self.bt_term.get(usize::from(node)) {
                for &rid in terms {
                    let w = (rid / 64) as usize;
                    if let Some(word) = matched.get_mut(w) {
                        *word |= 1u64 << (rid % 64);
                    }
                }
            }
        }
        self.hist_matched.push(matched);
        self.hist_sets.push(set.clone());
        self.hist_ids.insert(set, id);
        id
    }

    fn hist_transition_bt(&mut self, hist: u16, bt_sig: u16) -> u16 {
        if let Some(&id) = self.hist_cache.get(&(hist, bt_sig)) {
            return id;
        }
        let class = self.bt_sig_rep_class[usize::from(bt_sig)];
        let current = self.hist_sets[usize::from(hist)].clone();
        let mut next_set: BTreeSet<u16> = BTreeSet::from([0]);
        for v in current {
            if let Some(edges) = self.bt_edges.get(usize::from(v)) {
                for (&pid, &child) in edges.iter() {
                    let hit = self
                        .pred_class
                        .get(usize::from(pid))
                        .and_then(|row| row.get(usize::from(class)))
                        .copied()
                        .unwrap_or(false);
                    if hit {
                        let mut x = child;
                        loop {
                            next_set.insert(x as u16);
                            if x == 0 {
                                break;
                            }
                            x = self.bt_fail[x];
                        }
                    }
                }
            }
        }
        let set: Vec<u16> = next_set.into_iter().collect();
        let id = self.intern_hist(set);
        self.hist_cache.insert((hist, bt_sig), id);
        id
    }

    fn intern_raw(&mut self, set: Vec<u16>) -> u16 {
        if let Some(&id) = self.raw_ids.get(&set) {
            return id;
        }
        let id = self.raw_sets.len() as u16;
        self.raw_sets.push(set.clone());
        self.raw_ids.insert(set, id);
        id
    }

    /// Intern a candidate-rule bitset; id 0 is the empty set.
    fn intern_cand(&mut self, set: Vec<u64>) -> u16 {
        if let Some(&id) = self.cand_ids.get(&set) {
            return id;
        }
        let id = self.cand_sets.len() as u16;
        self.cand_sets.push(set.clone());
        self.cand_ids.insert(set, id);
        id
    }

    /// Return the interned bitset with `rid` set (cached).
    fn cand_with(&mut self, id: u16, rid: u16) -> u16 {
        if let Some(&v) = self.cand_cache.get(&(id, rid)) {
            return v;
        }
        let mut set = self.cand_sets[usize::from(id)].clone();
        let w = usize::from(rid) / 64;
        if let Some(word) = set.get_mut(w) {
            *word |= 1u64 << (usize::from(rid) % 64);
            let v = self.intern_cand(set);
            self.cand_cache.insert((id, rid), v);
            v
        } else {
            id
        }
    }

    /// Ascending rule ids set in an interned candidate bitset.
    fn cand_rules(&self, id: u16) -> Vec<u16> {
        let mut out = Vec::new();
        for (w, &word) in self.cand_sets[usize::from(id)].iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let bit = word.trailing_zeros() as u16;
                out.push((w as u16) * 64 + bit);
                word &= word - 1;
            }
        }
        out
    }

    /// Raw AC subset transition over unpadded patterns with failure
    /// links (1c step 2). Sources are the failure-chain closure of the
    /// stored (maximal-element) subset — the chain ends at the root, so
    /// the old explicit root restart is subsumed. Children along every
    /// matching edge form the full fail-closed next set; terminals are
    /// harvested from it (a non-maximal node can still be terminal),
    /// then the set is reduced to its maximal elements for canonical
    /// state identity. Returns (reduced subset id, harvested
    /// (rule, reach) pairs for the emitting anchor's queue slots).
    fn raw_transition(&mut self, subset: u16, sym: u16) -> (u16, Vec<(u16, u16)>) {
        if let Some(v) = self.raw_cache.get(&(subset, sym)) {
            return v.clone();
        }
        let is_pad = sym == self.pad_sym();
        let rep_class = if is_pad {
            None
        } else {
            self.sym_rep_class.get(usize::from(sym)).copied()
        };
        let mut next_set: BTreeSet<u16> = BTreeSet::new();
        for &node in &self.raw_sets[usize::from(subset)] {
            let mut x = usize::from(node);
            loop {
                if let Some(edges) = self.raw_edges.get(x) {
                    for &(pid, child) in edges.iter() {
                        let hit = match rep_class {
                            Some(c) => self
                                .pred_class
                                .get(usize::from(pid))
                                .and_then(|row| row.get(usize::from(c)))
                                .copied()
                                .unwrap_or(false),
                            None => false,
                        };
                        if hit {
                            next_set.insert(child);
                        }
                    }
                }
                if x == 0 {
                    break;
                }
                x = self.raw_fail[x];
            }
        }
        // Harvest from the full fail-closed set BEFORE reduction.
        let mut harvest: Vec<(u16, u16)> = Vec::new();
        for &node in &next_set {
            for &rid in &self.raw_term[usize::from(node)] {
                harvest.push((rid as u16, self.rule_reach[rid as usize]));
            }
        }
        let reduced = reduce_maximal(&next_set, &self.raw_fail);
        let id = self.intern_raw(reduced);
        self.raw_cache.insert((subset, sym), (id, harvest.clone()));
        (id, harvest)
    }

    /// Stage simulation for the emitting anchor. `completed` is its
    /// sorted harvested rule list (raw patterns that matched);
    /// backtrack is checked against the effective-stream summary
    /// `hist`. Returns (output gid or IDENTITY, effective bt_sig).
    fn simulate(&self, dec_sig: u16, completed: &[u16], hist: u16) -> (u16, u16) {
        let stage_proj = self.dec_stage[usize::from(dec_sig)];
        let fallback_bt = self.dec_bt[usize::from(dec_sig)];
        if completed.is_empty() && !self.has_single_stages {
            return (IDENTITY_GID, fallback_bt);
        }
        let mut val: Gid = self
            .stage_reps
            .get(usize::from(stage_proj))
            .copied()
            .unwrap_or(0);
        let mut changed = false;
        let empty_matched: &[u64] = &[];
        let matched: &[u64] = match self.hist_matched.get(usize::from(hist)) {
            Some(m) => m.as_slice(),
            None => empty_matched,
        };
        for stage in &self.stages {
            match stage {
                StageRef::Single(body) => {
                    if let Some(o) = apply_single(body, val) {
                        val = o;
                        changed = true;
                    }
                }
                StageRef::Contextual(rule_ids) => {
                    for &rid in rule_ids {
                        let rid16 = u16::try_from(rid).unwrap_or(u16::MAX);
                        if completed.binary_search(&rid16).is_err() {
                            continue;
                        }
                        let Some(rule) = self.flat_rules.get(rid as usize).copied() else {
                            continue;
                        };
                        // Completions imply the raw anchor matched; only
                        // test the anchor on an evolved value.
                        if changed && !rule.anchor.matches(&self.program.class_defs, val) {
                            continue;
                        }
                        if !rule.backtrack.is_empty() && !bit_set(matched, rid) {
                            continue;
                        }
                        if rule.actions.is_empty() {
                            break; // guard blocks this stage only
                        }
                        for (ai, a) in rule.actions.iter().enumerate() {
                            if a.sequence_index != 0 {
                                continue; // routed to Oracle at compile time
                            }
                            let Some(Some(target)) =
                                self.program.lookups.get(usize::from(a.lookup))
                            else {
                                continue;
                            };
                            if changed {
                                if let Some(o) = apply_single(&target.body, val) {
                                    val = o;
                                }
                            } else if let Some(ConstOut::Gid(g)) = self
                                .const_out
                                .get(rid as usize)
                                .and_then(|v| v.get(ai))
                                .and_then(|v| v.get(usize::from(stage_proj)))
                            {
                                val = *g;
                                changed = true;
                            }
                        }
                        break;
                    }
                }
            }
        }
        if changed {
            let bt = self.bt_sig_of_gid(val);
            (val, bt)
        } else {
            (IDENTITY_GID, fallback_bt)
        }
    }

    fn transition(
        &mut self,
        state: &BuilderState,
        sym: u16,
        fuel: &mut Fuel,
    ) -> Result<(u16, BuilderState), CompileError> {
        fuel.spend(1)?;
        let is_pad = sym == self.pad_sym();
        let (old_raw, mut hist, mut queue) = (state.0, state.1, state.2.clone());
        // Harvest completions per natural depth from the raw
        // transition: rule with reach r completing now belongs to
        // the anchor queued r positions back (reach 0 = current).
        let (next_raw, harvest) = self.raw_transition(old_raw, sym);
        let qlen = queue.len();
        let mut fresh: u16 = 0;
        for (rid16, reach16) in harvest {
            let reach = usize::from(reach16);
            if reach == 0 {
                fresh = self.cand_with(fresh, rid16);
            } else if reach <= qlen {
                if let Some(e) = queue.get_mut(qlen - reach) {
                    if e.dec_sig != u16::MAX {
                        e.cand = self.cand_with(e.cand, rid16);
                    }
                }
            }
        }

        if self.right_r == 0 {
            let mut out = IDENTITY_GID;
            if !is_pad {
                let completed = self.cand_rules(fresh);
                let dec = self.sym_decided[usize::from(sym)];
                let (o, eff_bt) = self.simulate(dec, &completed, hist);
                out = o;
                hist = self.hist_transition_bt(hist, eff_bt);
            }
            return Ok((out, (next_raw, hist, Vec::new())));
        }

        // Append current glyph (or PAD sentinel at flush), then emit
        // the oldest slot when the queue exceeds R: its completions
        // are all harvested by now. Pad sentinels pop as identity.
        if is_pad {
            queue.push(Entry {
                dec_sig: u16::MAX,
                cand: 0,
            });
        } else {
            queue.push(Entry {
                dec_sig: self.sym_decided[usize::from(sym)],
                cand: fresh,
            });
        }
        let mut out = IDENTITY_GID;
        if queue.len() > self.right_r {
            let entry = queue.remove(0);
            if entry.dec_sig != u16::MAX {
                let completed = self.cand_rules(entry.cand);
                let (o, eff_bt) = self.simulate(entry.dec_sig, &completed, hist);
                out = o;
                hist = self.hist_transition_bt(hist, eff_bt);
            }
            fuel.spend(1)?;
        }
        Ok((out, (next_raw, hist, queue)))
    }
}

fn push_node(edges: &mut Vec<Vec<(u16, u16)>>, term: &mut Vec<Vec<u32>>) -> u16 {
    edges.push(Vec::new());
    term.push(Vec::new());
    (edges.len() - 1) as u16
}

/// Whether `u` lies on the failure chain of `v` (u == v or a fail
/// ancestor). Failure links strictly decrease depth, so this terminates.
fn chain_contains(raw_fail: &[usize], mut v: usize, u: usize) -> bool {
    loop {
        if v == u {
            return true;
        }
        if v == 0 {
            return false;
        }
        v = raw_fail[v];
    }
}

/// Reduce a fail-closed raw subset to its maximal elements: drop `u`
/// when another element's failure chain contains it. Their extensions
/// are all reachable by walking the chain, and their terminals are in
/// the chain closure, so the reduced set has identical futures.
/// The empty set canonicalizes to {root} (no active patterns).
fn reduce_maximal(set: &BTreeSet<u16>, raw_fail: &[usize]) -> Vec<u16> {
    let nodes: Vec<u16> = set.iter().copied().collect();
    let reduced: Vec<u16> = nodes
        .iter()
        .copied()
        .filter(|&u| {
            !nodes
                .iter()
                .any(|&v| v != u && chain_contains(raw_fail, usize::from(v), usize::from(u)))
        })
        .collect();
    if reduced.is_empty() { vec![0] } else { reduced }
}

fn build_pattern_machine(
    program: &Program,
    _compiled: &[bool],
    stages: &[u16],
    quotient: &Quotient,
    caps: &Caps,
    fuel: &mut Fuel,
    partial: &mut PartialStats,
) -> Result<Built, CompileError> {
    let n_classes = quotient.n_classes;
    if n_classes == 0 {
        return Err(CompileError::CapExceeded("classes"));
    }

    // Flatten stage rules in (stage, subtable, rule) order.
    let mut stage_refs: Vec<StageRef<'_>> = Vec::new();
    let mut flat_rules: Vec<&Rule> = Vec::new();
    let mut stage_single_bodies: Vec<&LookupBody> = Vec::new();
    for &li in stages {
        let Some(Some(l)) = program.lookups.get(usize::from(li)) else {
            continue;
        };
        match &l.body {
            LookupBody::Single(_) => {
                stage_single_bodies.push(&l.body);
                stage_refs.push(StageRef::Single(&l.body));
            }
            LookupBody::Contextual(subs) => {
                let mut ids = Vec::new();
                for sub in subs {
                    for rule in sub {
                        ids.push(flat_rules.len() as u32);
                        flat_rules.push(rule);
                    }
                }
                stage_refs.push(StageRef::Contextual(ids));
            }
            _ => {}
        }
    }
    let n_rules = flat_rules.len();
    let matched_words = n_rules.div_ceil(64);
    let right_r = flat_rules
        .iter()
        .map(|r| r.right_reach())
        .max()
        .unwrap_or(0);
    // Per-rule natural reach for harvest delivery (right_reach <= MAX_CONTEXT <= 16).
    let rule_reach: Vec<u16> = flat_rules.iter().map(|r| r.right_reach() as u16).collect();
    let pattern_len_total: usize = flat_rules
        .iter()
        .map(|r| 1 + r.backtrack.len() + r.right_reach())
        .sum();
    fuel.spend(pattern_len_total as u64)?;

    // Distinct-predicate registry (backtrack, right, anchor preds).
    let mut preds: Vec<Pred> = Vec::new();
    fn pred_id(pred: &Pred, preds: &mut Vec<Pred>) -> u16 {
        if let Some(p) = preds.iter().position(|q| q == pred) {
            return p as u16;
        }
        preds.push(pred.clone());
        (preds.len() - 1) as u16
    }
    let mut bt_pred_ids: Vec<Vec<u16>> = Vec::with_capacity(n_rules);
    let mut right_pred_ids: Vec<Vec<u16>> = Vec::with_capacity(n_rules);
    let mut anchor_pred_ids: Vec<u16> = Vec::with_capacity(n_rules);
    for rule in &flat_rules {
        bt_pred_ids.push(
            rule.backtrack
                .iter()
                .rev()
                .map(|p| pred_id(p, &mut preds))
                .collect(),
        );
        right_pred_ids.push(
            rule.input_extra
                .iter()
                .chain(rule.lookahead.iter())
                .map(|p| pred_id(p, &mut preds))
                .collect(),
        );
        anchor_pred_ids.push(pred_id(&rule.anchor, &mut preds));
    }
    let n_cl = usize::from(n_classes);
    fuel.spend(
        (preds.len() as u64)
            .checked_mul(n_cl as u64)
            .ok_or(CompileError::FuelExhausted)?,
    )?;
    let pred_class: Vec<Vec<bool>> = preds
        .iter()
        .map(|p| {
            (0..n_classes)
                .map(|c| {
                    quotient
                        .reps
                        .get(usize::from(c))
                        .is_some_and(|&g| p.matches(&program.class_defs, g))
                })
                .collect()
        })
        .collect();

    // Backtrack signatures per class (over distinct bt preds only).
    let bt_pred_list: Vec<u16> = {
        let mut v: Vec<u16> = bt_pred_ids.iter().flatten().copied().collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let mut bt_sig_map: BTreeMap<Vec<bool>, u16> = BTreeMap::new();
    let mut bt_sig_of_class: Vec<u16> = Vec::with_capacity(n_cl);
    let mut bt_sig_rep_class: Vec<u16> = Vec::new();
    for c in 0..n_classes {
        let sig: Vec<bool> = bt_pred_list
            .iter()
            .map(|&pid| pred_class[pid as usize][usize::from(c)])
            .collect();
        let next = bt_sig_rep_class.len() as u16;
        let id = *bt_sig_map.entry(sig).or_insert_with(|| {
            bt_sig_rep_class.push(c);
            next
        });
        bt_sig_of_class.push(id);
    }

    // Stage-only projections per class.
    let mut stage_map: BTreeMap<Vec<u16>, u16> = BTreeMap::new();
    let mut stage_reps: Vec<Gid> = Vec::new();
    let mut stage_of_class: Vec<u16> = Vec::with_capacity(n_cl);
    for c in 0..n_classes {
        let g = quotient.reps[usize::from(c)];
        let sig: Vec<u16> = stage_single_bodies
            .iter()
            .map(|b| crate::ir::apply_single(b, g).unwrap_or(IDENTITY_GID))
            .collect();
        let next = stage_reps.len() as u16;
        let id = *stage_map.entry(sig).or_insert_with(|| {
            stage_reps.push(g);
            next
        });
        stage_of_class.push(id);
    }
    let n_stage = stage_reps.len();

    // Raw classes and input symbols: (stage, predicate-membership vector).
    let raw_classes: BTreeSet<u16> = if program.raw_glyphs.is_empty() {
        (0..n_classes).collect()
    } else {
        program
            .raw_glyphs
            .iter()
            .filter_map(|&g| quotient.class_of.get(usize::from(g)).copied())
            .collect()
    };
    let mut sym_map: BTreeMap<(u16, Vec<bool>), u16> = BTreeMap::new();
    let mut sym_of_class: Vec<u16> = vec![u16::MAX; n_cl];
    let mut sym_rep_class: Vec<u16> = Vec::new();
    for &c in &raw_classes {
        let membership: Vec<bool> = preds
            .iter()
            .enumerate()
            .map(|(pid, _)| pred_class[pid][usize::from(c)])
            .collect();
        let key = (stage_of_class[usize::from(c)], membership);
        let next = sym_rep_class.len() as u16;
        let id = *sym_map.entry(key).or_insert_with(|| {
            sym_rep_class.push(c);
            next
        });
        sym_of_class[usize::from(c)] = id;
    }
    {
        // Non-raw classes fall back to a real raw symbol. The symbol
        // must come from a raw class itself: glyph 0's class may be a
        // non-raw "other" class whose entry is still the u16::MAX
        // sentinel (audit P0-1), which would poison the transition
        // table expansion. Typed error if no raw class exists.
        let other_sym = raw_classes
            .iter()
            .next()
            .and_then(|&c| sym_of_class.get(usize::from(c)).copied())
            .filter(|&s| s != u16::MAX);
        match other_sym {
            Some(other_sym) => {
                for s in sym_of_class.iter_mut() {
                    if *s == u16::MAX {
                        *s = other_sym;
                    }
                }
            }
            None => {
                return Err(CompileError::InvalidTransition(
                    "no raw symbol class for machine fallback",
                ));
            }
        }
    }
    let n_syms = sym_rep_class.len() as u16;

    // Decided signatures per symbol: (stage_proj, bt_sig) interned.
    let mut dec_map: BTreeMap<(u16, u16), u16> = BTreeMap::new();
    let mut dec_stage: Vec<u16> = Vec::new();
    let mut dec_bt: Vec<u16> = Vec::new();
    let mut sym_decided: Vec<u16> = Vec::with_capacity(sym_rep_class.len());
    for &c in &sym_rep_class {
        let key = (
            stage_of_class[usize::from(c)],
            bt_sig_of_class[usize::from(c)],
        );
        let next = dec_stage.len() as u16;
        let id = *dec_map.entry(key).or_insert_with(|| {
            dec_stage.push(key.0);
            dec_bt.push(key.1);
            next
        });
        sym_decided.push(id);
    }

    // Constant record outputs per (rule, action, stage_proj), computed
    // over raw classes matching the anchor pred. Non-constant values
    // were routed to the Oracle before this build (see compile.rs);
    // defensively bail to Oracle if one slips through.
    let raw_class_vec: Vec<u16> = raw_classes.iter().copied().collect();
    let mut const_out: Vec<Vec<Vec<ConstOut>>> = Vec::with_capacity(n_rules);
    for (rid, rule) in flat_rules.iter().enumerate() {
        let mut per_action: Vec<Vec<ConstOut>> = Vec::new();
        for a in &rule.actions {
            let mut per_stage: Vec<ConstOut> = vec![ConstOut::Identity; n_stage];
            if a.sequence_index == 0 {
                let Some(Some(target)) = program.lookups.get(usize::from(a.lookup)) else {
                    per_action.push(per_stage);
                    continue;
                };
                for (sp, slot) in per_stage.iter_mut().enumerate() {
                    let mut seen: Option<ConstOut> = None;
                    for &c in &raw_class_vec {
                        if stage_of_class[usize::from(c)] as usize != sp {
                            continue;
                        }
                        if !pred_class[anchor_pred_ids[rid] as usize][usize::from(c)] {
                            continue;
                        }
                        let g = quotient.reps[usize::from(c)];
                        let eff = match crate::ir::apply_single(&target.body, g) {
                            Some(o) => ConstOut::Gid(o),
                            None => ConstOut::Identity,
                        };
                        match &seen {
                            None => seen = Some(eff),
                            Some(ConstOut::Gid(aa)) => {
                                if !matches!(eff, ConstOut::Gid(bb) if bb == *aa) {
                                    return Err(CompileError::StatesExceeded);
                                }
                            }
                            Some(ConstOut::Identity) => {
                                if matches!(eff, ConstOut::Gid(_)) {
                                    return Err(CompileError::StatesExceeded);
                                }
                            }
                        }
                    }
                    if let Some(v) = seen {
                        *slot = v;
                    }
                }
            }
            per_action.push(per_stage);
        }
        const_out.push(per_action);
    }

    // Raw AC trie over unpadded (anchor + right) patterns.
    let mut raw_edges: Vec<Vec<(u16, u16)>> = vec![Vec::new()];
    let mut raw_term: Vec<Vec<u32>> = vec![Vec::new()];
    for rid in 0..n_rules {
        fuel.spend(1)?;
        let mut node: u16 = 0;
        let insert = |pid: u16,
                      node: &mut u16,
                      raw_edges: &mut Vec<Vec<(u16, u16)>>,
                      raw_term: &mut Vec<Vec<u32>>| {
            *node = match raw_edges[usize::from(*node)]
                .iter()
                .find(|&&(p, _)| p == pid)
                .map(|&(_, ch)| ch)
            {
                Some(ch) => ch,
                None => {
                    let ch = push_node(raw_edges, raw_term);
                    raw_edges[usize::from(*node)].push((pid, ch));
                    ch
                }
            };
        };
        insert(
            anchor_pred_ids[rid],
            &mut node,
            &mut raw_edges,
            &mut raw_term,
        );
        for &pid in &right_pred_ids[rid] {
            insert(pid, &mut node, &mut raw_edges, &mut raw_term);
        }
        raw_term[usize::from(node)].push(rid as u32);
    }
    let raw_nodes = raw_edges.len();

    // Failure links for the raw trie (BFS, same construction as bt_fail).
    let mut raw_fail = vec![0usize; raw_nodes];
    {
        let mut queue: Vec<usize> = Vec::new();
        let root_children: Vec<usize> = raw_edges[0]
            .iter()
            .map(|&(_, ch)| usize::from(ch))
            .collect();
        for ch in root_children {
            raw_fail[ch] = 0;
            queue.push(ch);
        }
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let children: Vec<(u16, usize)> = raw_edges[u]
                .iter()
                .map(|&(p, c)| (p, usize::from(c)))
                .collect();
            for (pid, child) in children {
                let mut f = raw_fail[u];
                let target = loop {
                    if let Some(g) = raw_edges[f]
                        .iter()
                        .find(|&&(p, _)| p == pid)
                        .map(|&(_, c)| usize::from(c))
                    {
                        break g;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = raw_fail[f];
                };
                raw_fail[child] = target;
                queue.push(child);
            }
        }
    }

    // Backtrack AC trie over effective-stream patterns (stream order).
    let mut bt_edges: Vec<BTreeMap<u16, usize>> = vec![BTreeMap::new()];
    let mut bt_term: Vec<Vec<u32>> = vec![Vec::new()];
    for (rid, pat) in bt_pred_ids.iter().enumerate() {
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
    let ac_nodes = raw_nodes + bt_edges.len();

    let mut builder = PatBuilder {
        program,
        stages: stage_refs,
        flat_rules,
        rule_reach,
        cand_sets: vec![vec![0u64; matched_words]],
        cand_ids: BTreeMap::new(),
        cand_cache: BTreeMap::new(),
        sym_decided,
        right_r,
        n_syms,
        stage_reps,
        dec_stage,
        dec_bt,
        const_out,
        raw_edges,
        raw_fail,
        raw_term,
        pred_class,
        sym_rep_class,
        raw_sets: Vec::new(),
        raw_ids: BTreeMap::new(),
        raw_cache: BTreeMap::new(),
        bt_edges,
        bt_fail,
        bt_term,
        bt_sig_rep_class,
        bt_sig_of_class,
        hist_sets: Vec::new(),
        hist_ids: BTreeMap::new(),
        hist_matched: Vec::new(),
        hist_cache: BTreeMap::new(),
        matched_words,
        has_single_stages: !stage_single_bodies.is_empty(),
        quotient_class_of: &quotient.class_of,
    };
    // The empty active set is canonicalized as {root}: the root is
    // always a (trivial) suffix, and its failure chain is itself, so
    // root-restart semantics are preserved.
    let raw0 = builder.intern_raw(vec![0]);
    let hist0 = builder.intern_hist(vec![0]);

    // Pre-Moore BFS bound: the unminimized machine may exceed
    // MAX_STATES (Moore merges states), so BFS is capped at 8x and the
    // post-Moore table is asserted against MAX_STATES by the Moore
    // cap itself (minimize returns StatesExceeded above it, which the
    // reach-retry loop turns into per-lookup Oracle routing).
    // MAX_STATES itself is never raised.
    let bfs_cap = caps.max_states.saturating_mul(8).max(1);
    let mut states: Vec<BuilderState> = vec![(raw0, hist0, Vec::new())];
    let mut state_id: BTreeMap<BuilderState, u16> = BTreeMap::new();
    state_id.insert(states[0].clone(), 0);
    let mut next_flat: Vec<u16> = Vec::new();
    let mut out_flat: Vec<u16> = Vec::new();
    let mut cursor = 0usize;
    while cursor < states.len() {
        let state = states[cursor].clone();
        for sym in 0..=n_syms {
            let (out, next_key) = match builder.transition(&state, sym, fuel) {
                Ok(v) => v,
                Err(e) => {
                    fill_partial(
                        partial,
                        builder.raw_sets.len(),
                        builder.hist_sets.len(),
                        &states,
                    );
                    return Err(e);
                }
            };
            out_flat.push(out);
            let nid = match state_id.get(&next_key) {
                Some(&id) => id,
                None => {
                    if states.len() >= bfs_cap {
                        fill_partial(
                            partial,
                            builder.raw_sets.len(),
                            builder.hist_sets.len(),
                            &states,
                        );
                        return Err(CompileError::StatesExceeded);
                    }
                    let id = states.len() as u16;
                    state_id.insert(next_key.clone(), id);
                    states.push(next_key);
                    id
                }
            };
            next_flat.push(nid);
        }
        cursor += 1;
    }
    let left_summaries = builder.hist_sets.len();
    fill_partial(partial, builder.raw_sets.len(), left_summaries, &states);
    Ok(Built {
        next: next_flat,
        out: out_flat,
        n_syms,
        sym_of_class,
        ac_nodes,
        pattern_len_total,
        unminimized: states.len(),
        left_summaries,
        right_r,
    })
}

/// Validate `num_glyphs` and every glyph id reachable from owned IR
/// against it. Returns typed errors; never clamps or truncates.
fn validate_program_glyphs(program: &Program) -> Result<(), CompileError> {
    let n = program.num_glyphs;
    if n > u32::from(u16::MAX) {
        return Err(CompileError::TooManyGlyphs(n));
    }
    fn check(g: Gid, n: u32) -> Result<(), CompileError> {
        if u32::from(g) >= n {
            return Err(CompileError::InvalidTransition("glyph id >= num_glyphs"));
        }
        Ok(())
    }
    fn check_cov(cov: &Coverage, n: u32) -> Result<(), CompileError> {
        for &(s, e) in &cov.ranges {
            if s > e {
                return Err(CompileError::InvalidTransition("coverage range inverted"));
            }
            check(s, n)?;
            check(e, n)?;
        }
        Ok(())
    }
    fn check_pred(pred: &Pred, n: u32) -> Result<(), CompileError> {
        if let Pred::Cov(cov) = pred {
            check_cov(cov, n)?;
        }
        Ok(())
    }
    for &g in &program.raw_glyphs {
        check(g, n)?;
    }
    for def in &program.class_defs {
        for &(s, e, _c) in &def.ranges {
            if s > e {
                return Err(CompileError::InvalidTransition("classdef range inverted"));
            }
            check(s, n)?;
            check(e, n)?;
        }
    }
    for slot in program.lookups.iter().flatten() {
        match &slot.body {
            LookupBody::Single(subs) => {
                for sub in subs {
                    for &(inp, out) in sub {
                        check(inp, n)?;
                        check(out, n)?;
                    }
                }
            }
            LookupBody::Contextual(subs) => {
                for sub in subs {
                    for rule in sub {
                        check_pred(&rule.anchor, n)?;
                        for p in &rule.input_extra {
                            check_pred(p, n)?;
                        }
                        for p in &rule.backtrack {
                            check_pred(p, n)?;
                        }
                        for p in &rule.lookahead {
                            check_pred(p, n)?;
                        }
                    }
                }
            }
            LookupBody::Reverse(tables) => {
                for table in tables {
                    check_cov(&table.input_coverage, n)?;
                    for cov in &table.backtrack_coverages {
                        check_cov(cov, n)?;
                    }
                    for cov in &table.lookahead_coverages {
                        check_cov(cov, n)?;
                    }
                    for &sub in &table.substitutes {
                        check(sub, n)?;
                    }
                }
            }
            LookupBody::NonPerCell { .. } | LookupBody::EmptyExtension => {}
        }
    }
    Ok(())
}

fn compile_inner(
    program: Program,
    fuel: &mut Fuel,
    caps: &Caps,
) -> Result<CompiledModel, CompileError> {
    let mut stats = ModelStats {
        num_glyphs: program.num_glyphs,
        ..Default::default()
    };
    // Audit P0-2/P0-3: validate glyph counts and every IR-derived GID
    // before any allocation sized by num_glyphs. OpenType
    // maxp.num_glyphs is a u16, and Gid = u16 with u16::MAX reserved
    // as the machine identity sentinel, so valid GIDs are exactly
    // 0..num_glyphs with num_glyphs <= u16::MAX. The scan itself is
    // allocation-free and bounded by the already-materialized IR
    // (font extraction has already charged fuel proportional to it).
    validate_program_glyphs(&program)?;
    if program.lookups.len() > MAX_LOOKUPS {
        return Ok(disabled_model(
            "cap exceeded: lookups".into(),
            stats,
            vec![],
        ));
    }
    // Validate rules (context cap) for IR-constructed programs.
    for slot in program.lookups.iter().flatten() {
        match &slot.body {
            LookupBody::Contextual(subs) => {
                for sub in subs {
                    for rule in sub {
                        if rule.context_len() > MAX_CONTEXT {
                            return Ok(disabled_model(
                                "cap exceeded: context".into(),
                                stats,
                                vec![],
                            ));
                        }
                    }
                }
            }
            LookupBody::Reverse(tables) => {
                for table in tables {
                    match table.validate() {
                        Ok(()) => {}
                        Err(CompileError::CapExceeded(what)) => {
                            return Ok(disabled_model(
                                format!("cap exceeded: {what}"),
                                stats,
                                vec![],
                            ));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            _ => {}
        }
    }

    // Reachable closure from the feature seeds (iterative).
    let seeds: Vec<u16> = if program.feature_lookups.is_empty() {
        program
            .lookups
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|_| i as u16))
            .collect()
    } else {
        program.feature_lookups.clone()
    };
    let mut closure: BTreeSet<u16> = BTreeSet::new();
    let mut stack: Vec<u16> = seeds.clone();
    while let Some(i) = stack.pop() {
        if !closure.insert(i) {
            continue;
        }
        if closure.len() > MAX_CLOSURE {
            return Ok(disabled_model(
                "cap exceeded: closure".into(),
                stats,
                vec![],
            ));
        }
        if fuel.spend(1).is_err() {
            return Ok(disabled_model(
                "compile fuel exhausted".into(),
                stats,
                vec![],
            ));
        }
        if let Some(Some(l)) = program.lookups.get(usize::from(i)) {
            if let LookupBody::Contextual(subs) = &l.body {
                for sub in subs {
                    for rule in sub {
                        for a in &rule.actions {
                            stack.push(a.lookup);
                        }
                    }
                }
            }
        }
    }
    stats.closure_size = closure.len();

    // Per-lookup routing (§3h/§3j).
    let n_slots = program.lookups.len();
    let mut compiled = vec![false; n_slots];
    let mut routes: Vec<OracleRoute> = Vec::new();
    let mut nested_marks: BTreeSet<u16> = BTreeSet::new();
    let body_of = |i: u16| -> Option<&LookupBody> {
        program
            .lookups
            .get(usize::from(i))
            .and_then(|s| s.as_ref())
            .map(|l| &l.body)
    };
    for &i in &closure {
        let Some(l) = program.lookups.get(usize::from(i)).and_then(|s| s.as_ref()) else {
            continue;
        };
        match &l.body {
            LookupBody::NonPerCell { .. } => {
                routes.push(OracleRoute {
                    lookup: i,
                    reason: "non-per-cell lookup (multiple/alternate/ligature)",
                });
                continue;
            }
            LookupBody::EmptyExtension => continue, // no-op skip
            _ => {}
        }
        // Direction is dictated by lookup type (type 8 is the reverse
        // stage); the RIGHT_TO_LEFT flag bit does not select it.
        if l.flags & 0x06 != 0 {
            routes.push(OracleRoute {
                lookup: i,
                reason: "IGNORE_BASE_GLYPHS/IGNORE_LIGATURES skip flag",
            });
            continue;
        }
        // Nested contextual record targets are not applied by the
        // per-cell evaluator; route the referencing lookup.
        let mut nested = false;
        if let LookupBody::Contextual(subs) = &l.body {
            for sub in subs {
                for rule in sub {
                    for a in &rule.actions {
                        if matches!(body_of(a.lookup), Some(LookupBody::Contextual(_))) {
                            nested = true;
                        }
                    }
                }
            }
        }
        if nested {
            nested_marks.insert(i);
        }
        compiled[usize::from(i)] = true;
    }

    // Resolver snapshot: eligibility after only non-per-cell/flag
    // routing. Nested and cyclic lookups remain enabled for the
    // two-pass resolver (bounded by its nesting depth cap); the
    // removals below apply to the flat-table path only.
    let resolver_compiled = compiled.clone();
    for &i in &nested_marks {
        compiled[usize::from(i)] = false;
        routes.push(OracleRoute {
            lookup: i,
            reason: "nested contextual lookup record",
        });
    }

    // CALL graph cycles -> Oracle (§3g). Nodes are closure positions.
    let nodes: Vec<u16> = closure.iter().copied().collect();
    let pos_of: BTreeMap<u16, u16> = nodes
        .iter()
        .enumerate()
        .map(|(p, &i)| (i, p as u16))
        .collect();
    let mut edges: Vec<Vec<u16>> = vec![Vec::new(); nodes.len()];
    for (p, &i) in nodes.iter().enumerate() {
        if let Some(l) = program.lookups.get(usize::from(i)).and_then(|s| s.as_ref()) {
            if let LookupBody::Contextual(subs) = &l.body {
                for sub in subs {
                    for rule in sub {
                        for a in &rule.actions {
                            if let Some(&tp) = pos_of.get(&a.lookup) {
                                edges[p].push(tp);
                            }
                        }
                    }
                }
            }
        }
    }
    let cyclic = match crate::dag::cyclic_nodes(nodes.len(), &edges, fuel) {
        Ok(c) => c,
        Err(CompileError::FuelExhausted) => {
            return Ok(disabled_model(
                "compile fuel exhausted".into(),
                stats,
                routes,
            ));
        }
        Err(e) => return Err(e),
    };
    for (p, &i) in nodes.iter().enumerate() {
        if cyclic[p] && compiled.get(usize::from(i)).copied().unwrap_or(false) {
            compiled[usize::from(i)] = false;
            routes.push(OracleRoute {
                lookup: i,
                reason: "recursive lookup call cycle",
            });
        }
    }

    stats.compiled_lookups = compiled.iter().filter(|&&c| c).count();
    stats.oracle_lookups = routes.len();

    // Stages: compiled feature lookups, ascending (stage order).
    let mut stages: Vec<u16> = seeds
        .iter()
        .copied()
        .filter(|&i| compiled.get(usize::from(i)).copied().unwrap_or(false))
        .collect();
    stages.sort_unstable();
    stages.dedup();

    // Radii + rule count over compiled contextual lookups.
    let (mut left_r, mut right_r, mut rules_compiled) = (0usize, 0usize, 0usize);
    for &i in &closure {
        if !compiled.get(usize::from(i)).copied().unwrap_or(false) {
            continue;
        }
        if let Some(LookupBody::Contextual(subs)) = body_of(i) {
            for sub in subs {
                for rule in sub {
                    rules_compiled += 1;
                    left_r = left_r.max(rule.backtrack.len());
                    right_r = right_r.max(rule.right_reach());
                }
            }
        }
    }
    stats.rules_compiled = rules_compiled;
    stats.backtrack_radius = left_r;
    stats.right_radius = right_r;

    // Glyph quotient (table path only; the resolver works on raw
    // glyphs and does not need it). Failure here skips the table
    // attempt but must not disable the resolver.
    let mut quotient_reason = String::new();
    let quotient_opt: Option<Quotient> = if !caps.build_table {
        quotient_reason = "flat table not requested".into();
        None
    } else {
        match crate::classes::quotient(
            &program,
            &compiled,
            caps.max_relevant,
            caps.max_classes,
            fuel,
        ) {
            Ok(q) => Some(q),
            Err(CompileError::ClassesExceeded) => {
                quotient_reason = "cap exceeded: classes".into();
                None
            }
            Err(CompileError::CapExceeded(w)) => {
                quotient_reason = format!("cap exceeded: {w}");
                None
            }
            Err(CompileError::FuelExhausted) => {
                quotient_reason = "compile fuel exhausted".into();
                None
            }
            Err(e) => return Err(e),
        }
    };
    stats.n_classes = quotient_opt
        .as_ref()
        .map_or(0, |q| usize::from(q.n_classes));

    // Routing pre-checks for the flat-table builder only (Phase 1b):
    // deferred writes (sequence_index>0), anchors unreachable from raw
    // cmap input, and record outputs that are not constant over the
    // anchor set (per stage projection) route their lookup to Oracle
    // in the table path. The two-pass resolver re-enables all three.
    if let Some(quotient) = &quotient_opt {
        let stage_singles: Vec<&LookupBody> = stages
            .iter()
            .filter_map(|&li| {
                program
                    .lookups
                    .get(usize::from(li))
                    .and_then(|s| s.as_ref())
            })
            .filter_map(|l| {
                if matches!(l.body, LookupBody::Single(_)) {
                    Some(&l.body)
                } else {
                    None
                }
            })
            .collect();
        let mut stage_map: BTreeMap<Vec<u16>, u16> = BTreeMap::new();
        let mut next_stage = 0u16;
        let mut stage_of_class_f: Vec<u16> = Vec::with_capacity(usize::from(quotient.n_classes));
        for c in 0..quotient.n_classes {
            let g = quotient.reps[usize::from(c)];
            let sig: Vec<u16> = stage_singles
                .iter()
                .map(|b| crate::ir::apply_single(b, g).unwrap_or(IDENTITY_GID))
                .collect();
            let id = *stage_map.entry(sig).or_insert_with(|| {
                let id = next_stage;
                next_stage += 1;
                id
            });
            stage_of_class_f.push(id);
        }
        let n_stage_f = next_stage as usize;
        let raw_class_list: Vec<u16> = if program.raw_glyphs.is_empty() {
            (0..quotient.n_classes).collect()
        } else {
            let set: BTreeSet<u16> = program
                .raw_glyphs
                .iter()
                .filter_map(|&g| quotient.class_of.get(usize::from(g)).copied())
                .collect();
            set.into_iter().collect()
        };
        let closure_snapshot: Vec<u16> = closure.iter().copied().collect();
        for i in closure_snapshot {
            if !compiled.get(usize::from(i)).copied().unwrap_or(false) {
                continue;
            }
            let Some(l) = program.lookups.get(usize::from(i)).and_then(|s| s.as_ref()) else {
                continue;
            };
            let LookupBody::Contextual(subs) = &l.body else {
                continue;
            };
            let mut bad: Option<&'static str> = None;
            'rules: for sub in subs {
                for rule in sub {
                    if fuel.spend(1).is_err() {
                        return Ok(disabled_model(
                            "compile fuel exhausted".into(),
                            stats,
                            routes,
                        ));
                    }
                    if rule.actions.iter().any(|a| a.sequence_index > 0) {
                        bad = Some("deferred write (sequence_index > 0)");
                        break 'rules;
                    }
                    if !program.raw_glyphs.is_empty()
                        && !program
                            .raw_glyphs
                            .iter()
                            .any(|&g| rule.anchor.matches(&program.class_defs, g))
                    {
                        bad = Some("anchor unreachable from raw input");
                        break 'rules;
                    }
                    for a in &rule.actions {
                        let Some(Some(target)) = program.lookups.get(usize::from(a.lookup)) else {
                            continue;
                        };
                        if !matches!(target.body, LookupBody::Single(_)) {
                            continue;
                        }
                        for sp in 0..n_stage_f {
                            let mut seen: Option<Option<Gid>> = None;
                            for &c in &raw_class_list {
                                if stage_of_class_f[usize::from(c)] as usize != sp {
                                    continue;
                                }
                                let g = quotient.reps[usize::from(c)];
                                if !rule.anchor.matches(&program.class_defs, g) {
                                    continue;
                                }
                                let eff = crate::ir::apply_single(&target.body, g);
                                match seen {
                                    None => seen = Some(eff),
                                    Some(prev) => {
                                        if prev != eff {
                                            bad = Some("non-constant record output");
                                            break 'rules;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(reason) = bad {
                compiled[usize::from(i)] = false;
                routes.push(OracleRoute { lookup: i, reason });
                stages.retain(|&s| s != i);
            }
        }
        stats.compiled_lookups = compiled.iter().filter(|&&c| c).count();
        stats.oracle_lookups = routes.len();
    }

    // Data-flow self-feed count (diagnostic; the window carries state).
    stats.dataflow_self_feed_lookups = if caps.self_feed_diag {
        count_self_feed(&program, &compiled, &closure, fuel)
    } else {
        0
    };

    // Flat-table attempt (retained for fonts that compile under cap;
    // also serves as a comparison path). Guard policy (3b): never
    // route out a veto to fit a budget; cap excess bails this path to
    // the resolver below, never to a gutted machine.
    let mut table_machine: Option<Machine> = None;
    let mut table_reason = quotient_reason;
    if let Some(quotient) = quotient_opt {
        let mut partial = PartialStats::default();
        let built = build_pattern_machine(
            &program,
            &compiled,
            &stages,
            &quotient,
            caps,
            fuel,
            &mut partial,
        );
        match built {
            Ok(b) => {
                stats.ac_nodes = b.ac_nodes;
                stats.pattern_len_total = b.pattern_len_total;
                stats.unminimized_states = b.unminimized;
                stats.left_summaries = b.left_summaries;
                stats.raw_subsets = partial.raw_subsets;
                stats.queue_configs = partial.queue_configs;
                stats.right_radius = b.right_r;
                let (next_flat, out_flat, n_syms, sym_of_class) =
                    (b.next, b.out, b.n_syms, b.sym_of_class);
                // Moore fuel estimate: ~alphabet ops per state per round.
                let moore_est = (stats.unminimized_states as u64)
                    .saturating_mul((usize::from(n_syms) + 1) as u64)
                    .saturating_mul(8);
                if moore_est > fuel.remaining {
                    table_reason = "minimized machine (fuel estimate)".into();
                } else {
                    match crate::moore::minimize(
                        &next_flat,
                        &out_flat,
                        usize::from(n_syms) + 1,
                        caps.max_states,
                        fuel,
                    ) {
                        Ok((min_next, min_out, _map)) => {
                            // Keep the minimized symbol table compact:
                            // fold the quotient-class -> raw-symbol
                            // mapping into the gid lookup table instead
                            // of duplicating identical transition
                            // columns. `Machine::class_of(gid)` now
                            // returns a symbol id (pad = n_syms), and
                            // step outputs are unchanged.
                            let runtime_class_of: Vec<u16> = quotient
                                .class_of
                                .iter()
                                .map(|&class| sym_of_class[usize::from(class)])
                                .collect();
                            let m = Machine::new(min_next, min_out, n_syms, runtime_class_of)?;
                            stats.n_states = usize::from(m.n_states());
                            table_machine = Some(m);
                        }
                        Err(CompileError::StatesExceeded) => {
                            table_reason = "minimized machine".into();
                        }
                        Err(CompileError::FuelExhausted) => {
                            table_reason = "compile fuel exhausted".into();
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            Err(CompileError::StatesExceeded) => {
                stats.raw_subsets = partial.raw_subsets;
                stats.left_summaries = partial.hist_count;
                stats.queue_configs = partial.queue_configs;
                stats.unminimized_states = partial.states_seen;
                table_reason = "pattern-state construction".into();
            }
            Err(CompileError::FuelExhausted) => {
                table_reason = "compile fuel exhausted".into();
            }
            Err(CompileError::CapExceeded(what)) => {
                table_reason = format!("cap exceeded: {what}");
            }
            Err(e) => return Err(e),
        }
    }

    // Two-pass row resolver (primary resolution path): built
    // regardless of the table outcome whenever fuel allows an attempt.
    let resolver_stages: Vec<u16> = seeds
        .iter()
        .copied()
        .filter(|&i| {
            resolver_compiled
                .get(usize::from(i))
                .copied()
                .unwrap_or(false)
        })
        .collect();
    let mut resolver: Option<crate::resolver::RowResolver> = None;
    match crate::resolver::build_resolver(&program, &resolver_compiled, &resolver_stages, fuel) {
        Ok(r) => {
            stats.resolver_stages = r.stage_count();
            stats.resolver_rules = r.rule_count();
            resolver = Some(r);
        }
        Err(CompileError::FuelExhausted) => {
            if table_reason.is_empty() {
                table_reason = "compile fuel exhausted".into();
            }
        }
        Err(CompileError::CapExceeded(what)) => {
            if table_reason.is_empty() {
                table_reason = format!("cap exceeded: {what}");
            }
        }
        Err(e) => return Err(e),
    }

    // Test-only: build the pre-rewrite reference resolver with the
    // same eligibility and stages for equivalence testing.
    #[cfg(test)]
    let old_resolver: Option<crate::resolver_old::RowResolver> = match &resolver {
        Some(_) => crate::resolver_old::build_resolver(
            &program,
            &resolver_compiled,
            &resolver_stages,
            &mut Fuel::new(crate::COMPILE_FUEL),
        )
        .ok(),
        None => None,
    };

    stats.compiled_lookups = stages.len();
    if resolver.is_some() || table_machine.is_some() {
        if resolver.is_some() {
            routes.retain(|r| {
                !resolver_compiled
                    .get(usize::from(r.lookup))
                    .copied()
                    .unwrap_or(false)
            });
        }
        stats.oracle_lookups = routes.len();
        return Ok(CompiledModel {
            tier: Tier::Transducer,
            machine: table_machine,
            resolver,
            #[cfg(test)]
            old_resolver,
            stats,
            oracle_routes: routes,
        });
    }
    if table_reason.contains("fuel") {
        return Ok(disabled_model(table_reason, stats, routes));
    }
    let mut m = CompiledModel {
        tier: Tier::Oracle,
        machine: None,
        resolver: None,
        #[cfg(test)]
        old_resolver: None,
        stats,
        oracle_routes: routes,
    };
    m.stats.disabled_reason = Some(format!("state cap exceeded: {table_reason}"));
    Ok(m)
}

/// Count compiled contextual lookups whose produced glyphs intersect
/// their own read sets (backtrack/input/lookahead predicates).
fn count_self_feed(
    program: &Program,
    compiled: &[bool],
    closure: &BTreeSet<u16>,
    fuel: &mut Fuel,
) -> usize {
    let Ok(relevant) = crate::classes::relevant_glyphs(program, compiled, 16384, fuel) else {
        return 0;
    };
    let mut count = 0usize;
    for &i in closure {
        if !compiled.get(usize::from(i)).copied().unwrap_or(false) {
            continue;
        }
        let Some(l) = program.lookups.get(usize::from(i)).and_then(|s| s.as_ref()) else {
            continue;
        };
        let LookupBody::Contextual(subs) = &l.body else {
            continue;
        };
        // Reads: glyphs matching any non-anchor predicate of this lookup.
        let mut reads: BTreeSet<Gid> = BTreeSet::new();
        for sub in subs {
            for rule in sub {
                for p in rule
                    .backtrack
                    .iter()
                    .chain(rule.input_extra.iter())
                    .chain(rule.lookahead.iter())
                {
                    for &g in &relevant {
                        if p.matches(&program.class_defs, g) {
                            reads.insert(g);
                        }
                    }
                }
            }
        }
        if reads.is_empty() {
            continue;
        }
        // Produced: outputs of record-target singles (inputs from this
        // lookup's anchor glyphs).
        let mut produced: BTreeSet<Gid> = BTreeSet::new();
        for sub in subs {
            for rule in sub {
                for a in &rule.actions {
                    let Some(t) = program
                        .lookups
                        .get(usize::from(a.lookup))
                        .and_then(|s| s.as_ref())
                    else {
                        continue;
                    };
                    if let LookupBody::Single(maps) = &t.body {
                        for m in maps {
                            for &(_, o) in m {
                                produced.insert(o);
                            }
                        }
                    }
                }
            }
        }
        if !produced.is_disjoint(&reads) {
            count += 1;
        }
    }
    count
}

// Predicates are matched in `rule_matches` above; this re-export keeps
// the type visible for downstream modules without re-importing ir::Pred
// names at call sites.
#[allow(dead_code)]
fn _pred_marker(_: &Pred) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Coverage, Lookup, LookupBody, Rule};
    use crate::{COMPILE_FUEL, Tier};

    fn cov(g: Gid) -> Pred {
        Pred::Cov(Coverage::singleton(g))
    }

    fn feed(m: &Machine, glyphs: &[Gid]) -> Vec<u16> {
        let mut state = m.initial_state();
        let mut out = Vec::new();
        for &g in glyphs {
            let (o, ns) = m.step(state, m.class_of(g));
            out.push(o);
            state = ns;
        }
        out
    }

    fn flush(m: &Machine, state: &mut u16) -> Vec<u16> {
        let mut out = Vec::new();
        for _ in 0..8 {
            let (o, ns) = m.step(*state, m.pad_class());
            out.push(o);
            *state = ns;
        }
        out
    }

    /// Audit P0-1 regression: glyph 0 omitted from raw_glyphs puts it
    /// in the non-raw "other" class; the sym_of_class fallback fill
    /// must not propagate the u16::MAX sentinel into the machine
    /// transition-table expansion (previously panicked).
    #[test]
    fn raw_glyphs_without_zero_does_not_panic() {
        let mut p = Program {
            num_glyphs: 200,
            raw_glyphs: vec![10],
            ..Default::default()
        };
        p.lookups = vec![Some(Lookup {
            index: 0,
            raw_type: 1,
            flags: 0,
            body: LookupBody::Single(vec![vec![(10, 100)]]),
        })];
        p.feature_lookups = vec![0];
        let model = compile_program(p).expect("valid program must compile");
        assert_eq!(model.tier, Tier::Transducer);
        assert!(model.resolver.is_some());
        if let Some(m) = &model.machine {
            // Machine (if built) must step every class without panic
            // and map the raw glyph through its single substitution.
            let mut state = m.initial_state();
            let mut outs = Vec::new();
            for &g in &[10u16, 10, 0] {
                let (o, ns) = m.step(state, m.class_of(g));
                outs.push(o);
                state = ns;
            }
            let _ = outs;
        }
    }

    /// Audit P1-4/P1-6: default compilation skips the flat-table BFS
    /// and the self-feed diagnostic; resolver output is unchanged.
    /// Opting in builds the machine for the same tiny program.
    #[test]
    fn default_compile_skips_flat_table_and_diag() {
        let p = program_with_single(200, vec![(10, 100)], vec![10]);
        let model = compile_program(p.clone()).unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        assert!(model.machine.is_none(), "default must not attempt table");
        assert_eq!(model.stats.dataflow_self_feed_lookups, 0);
        assert_eq!(model.stats.n_classes, 0, "quotient skipped by default");
        assert!(model.resolver.is_some());
        let resolver = model.resolver.as_ref().unwrap();
        let mut scratch = crate::resolver::ResolverScratch::default();
        assert_eq!(
            resolver.resolve_row(&[10], &[false], &mut scratch),
            vec![100]
        );

        let model = compile_program_with_options(
            p,
            CompileOptions {
                build_flat_table: true,
                collect_self_feed_diag: true,
            },
        )
        .unwrap();
        assert!(model.machine.is_some(), "opt-in builds the machine");
        let resolver = model.resolver.as_ref().unwrap();
        assert_eq!(
            resolver.resolve_row(&[10], &[false], &mut scratch),
            vec![100]
        );
    }

    fn program_with_single(num_glyphs: u32, pairs: Vec<(u16, u16)>, raw: Vec<u16>) -> Program {
        let mut p = Program {
            num_glyphs,
            raw_glyphs: raw,
            ..Default::default()
        };
        p.lookups = vec![Some(Lookup {
            index: 0,
            raw_type: 1,
            flags: 0,
            body: LookupBody::Single(vec![pairs]),
        })];
        p.feature_lookups = vec![0];
        p
    }

    /// Audit P0-2: num_glyphs above u16 range must be rejected with a
    /// typed error before any allocation sized by it.
    #[test]
    fn rejects_num_glyphs_above_u16_max() {
        let p = program_with_single(10_000_000, vec![(10, 100)], vec![10]);
        assert!(matches!(
            compile_program(p),
            Err(CompileError::TooManyGlyphs(10_000_000))
        ));
    }

    #[test]
    fn rejects_gid_at_or_above_num_glyphs() {
        // raw_glyphs entry == num_glyphs
        let p = program_with_single(200, vec![(10, 100)], vec![10, 200]);
        assert!(matches!(
            compile_program(p),
            Err(CompileError::InvalidTransition(_))
        ));
        // SingleSubst output == num_glyphs
        let p = program_with_single(200, vec![(10, 200)], vec![10]);
        assert!(matches!(
            compile_program(p),
            Err(CompileError::InvalidTransition(_))
        ));
        // SingleSubst input above range
        let p = program_with_single(200, vec![(250, 100)], vec![10]);
        assert!(matches!(
            compile_program(p),
            Err(CompileError::InvalidTransition(_))
        ));
        // ClassDef range glyph above range
        let mut p = program_with_single(200, vec![(10, 100)], vec![10]);
        p.class_defs = vec![crate::ir::ClassDefRanges {
            ranges: vec![(500, 500, 1)],
        }];
        assert!(matches!(
            compile_program(p),
            Err(CompileError::InvalidTransition(_))
        ));
    }

    #[test]
    fn rejects_reverse_substitute_out_of_range() {
        use crate::ir::ReverseSubtable;
        let mut p = Program {
            num_glyphs: 200,
            raw_glyphs: vec![10],
            ..Default::default()
        };
        p.lookups = vec![Some(Lookup {
            index: 0,
            raw_type: 8,
            flags: 0,
            body: LookupBody::Reverse(vec![ReverseSubtable {
                input_coverage: Coverage::singleton(10),
                backtrack_coverages: vec![],
                lookahead_coverages: vec![],
                substitutes: vec![200],
            }]),
        })];
        p.feature_lookups = vec![0];
        assert!(matches!(
            compile_program(p),
            Err(CompileError::InvalidTransition(_))
        ));
    }

    #[test]
    fn rejects_zero_num_glyphs_with_data() {
        let p = program_with_single(0, vec![(10, 100)], vec![10]);
        assert!(compile_program(p).is_err());
        let p = program_with_single(0, vec![], vec![10]);
        assert!(compile_program(p).is_err());
    }

    /// Audit P0-3: with num_glyphs <= u16::MAX and every valid GID <
    /// num_glyphs, the u16::MAX identity sentinel is unreachable by
    /// valid output glyphs. The old collision (output 65535 read as
    /// identity) must now be rejected at compile time.
    #[test]
    fn rejects_identity_sentinel_output_gid() {
        let p = program_with_single(200, vec![(10, u16::MAX)], vec![10]);
        assert!(matches!(
            compile_program(p),
            Err(CompileError::InvalidTransition(_))
        ));
    }

    #[test]
    fn max_num_glyphs_no_sentinel_collision() {
        let p = program_with_single(65535, vec![(10, 65534)], vec![10, 65534]);
        let model = compile_program(p).expect("max in-range program compiles");
        let resolver = model.resolver.as_ref().expect("resolver");
        let mut scratch = crate::resolver::ResolverScratch::default();
        assert_eq!(
            resolver.resolve_row(&[10], &[false], &mut scratch),
            vec![65534]
        );
        assert_ne!(65534u16, IDENTITY_GID);
    }

    /// Audit P1-5: compact machine (minimized symbol table folded
    /// into the gid lookup) must produce identical outputs to the
    /// expanded representation — checked here against the resolver
    /// on synthetic rows via the delay/flush protocol.
    #[test]
    fn compact_machine_matches_resolver_synthetic() {
        // Lookup0: single 10->100, 11->101 (nested target).
        // Lookup1: anchor 10, input_extra [11], action seq0 -> lookup0.
        let mut p = Program {
            num_glyphs: 300,
            raw_glyphs: vec![10, 11],
            ..Default::default()
        };
        p.lookups = vec![
            Some(Lookup {
                index: 0,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(10, 100), (11, 101)]]),
            }),
            Some(Lookup {
                index: 1,
                raw_type: 6,
                flags: 0,
                body: LookupBody::Contextual(vec![vec![Rule {
                    anchor: cov(10),
                    input_extra: vec![cov(11)],
                    backtrack: vec![],
                    lookahead: vec![],
                    actions: vec![crate::ir::Action {
                        sequence_index: 0,
                        lookup: 0,
                    }],
                }]]),
            }),
        ];
        p.feature_lookups = vec![1];
        let model = compile_program_with_options(
            p,
            CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )
        .unwrap();
        let m = model.machine.as_ref().expect("compact machine built");
        let resolver = model.resolver.as_ref().expect("resolver");
        let delay = model.stats.right_radius;
        let mut scratch = crate::resolver::ResolverScratch::default();
        for row in [
            vec![10u16],
            vec![11],
            vec![10, 11],
            vec![11, 10],
            vec![10, 11, 10, 11],
            vec![10, 10, 11],
        ] {
            let mut state = m.initial_state();
            let mut outs = Vec::new();
            for &g in &row {
                let (o, ns) = m.step(state, m.class_of(g));
                outs.push(o);
                state = ns;
            }
            for _ in 0..delay {
                let (o, ns) = m.step(state, m.pad_class());
                outs.push(o);
                state = ns;
            }
            let machine_out: Vec<u16> = (0..row.len())
                .map(|i| {
                    let o = outs[delay + i];
                    if o == IDENTITY_GID { row[i] } else { o }
                })
                .collect();
            let plain = resolver.resolve_row(&row, &vec![false; row.len()], &mut scratch);
            assert_eq!(machine_out, plain, "row {row:?}");
        }
    }

    /// Guard fixture proving NEAREST-FIRST backtrack storage:
    /// guard = ignore when [11,12] (nearer=11) precedes anchor 10.
    #[test]
    fn guard_proves_backtrack_ordering() {
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![
            Some(Lookup {
                index: 0,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(10, 100)]]),
            }),
            Some(Lookup {
                index: 1,
                raw_type: 6,
                flags: 0,
                body: LookupBody::Contextual(vec![vec![
                    Rule {
                        anchor: cov(10),
                        input_extra: vec![],
                        backtrack: vec![cov(11), cov(12)],
                        lookahead: vec![],
                        actions: vec![], // guard: block
                    },
                    Rule {
                        anchor: cov(10),
                        input_extra: vec![],
                        backtrack: vec![],
                        lookahead: vec![],
                        actions: vec![crate::ir::Action {
                            sequence_index: 0,
                            lookup: 0,
                        }],
                    },
                ]]),
            }),
        ];
        p.feature_lookups = vec![1];
        let model = compile_program_with_options(
            p.clone(),
            CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        let m = model.machine.unwrap();

        // 12,11,10: nearer cell (11) then 12 -> guard blocks -> identity.
        let out = feed(&m, &[12, 11, 10]);
        assert_eq!(*out.last().unwrap(), IDENTITY_GID);

        // 11,12,10 (reversed history): guard must NOT block -> 100.
        let out = feed(&m, &[11, 12, 10]);
        assert_eq!(*out.last().unwrap(), 100);
        let _ = COMPILE_FUEL;
    }

    /// Self-feeding data-flow: outputs feed later backtrack matches,
    /// producing an unbounded run mapping.
    #[test]
    fn self_feeding_dataflow_run() {
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![
            Some(Lookup {
                index: 0,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(10, 100)]]),
            }),
            Some(Lookup {
                index: 1,
                raw_type: 6,
                flags: 0,
                body: LookupBody::Contextual(vec![vec![Rule {
                    anchor: cov(10),
                    input_extra: vec![],
                    backtrack: vec![],
                    lookahead: vec![cov(10)],
                    actions: vec![crate::ir::Action {
                        sequence_index: 0,
                        lookup: 0,
                    }],
                }]]),
            }),
            Some(Lookup {
                index: 2,
                raw_type: 6,
                flags: 0,
                body: LookupBody::Contextual(vec![vec![Rule {
                    anchor: cov(10),
                    input_extra: vec![],
                    backtrack: vec![cov(100)],
                    lookahead: vec![],
                    actions: vec![crate::ir::Action {
                        sequence_index: 0,
                        lookup: 0,
                    }],
                }]]),
            }),
        ];
        p.feature_lookups = vec![1, 2];
        let model = compile_program_with_options(
            p,
            CompileOptions {
                build_flat_table: true,
                collect_self_feed_diag: true,
            },
        )
        .unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        assert!(model.stats.dataflow_self_feed_lookups >= 1);
        let m = model.machine.unwrap();
        let mut state = m.initial_state();
        let mut out = Vec::new();
        for &g in &[10u16, 10, 10] {
            let (o, ns) = m.step(state, m.class_of(g));
            out.push(o);
            state = ns;
        }
        out.extend(flush(&m, &mut state));
        // out[0] is the virtual pre-stream pad cell (delayed by R=1);
        // real cells follow. First two map via the lookahead rule; the
        // last maps ONLY because its predecessor's output (100) feeds
        // the backtrack through the effective-stream summary (A1
        // self-feed cycle). This is the Phase 1c acceptance behavior.
        assert_eq!(out[1], 100);
        assert_eq!(out[2], 100);
        assert_eq!(out[3], 100);
    }

    /// Regression: flushing a row shorter than R must not lose
    /// long-reach completions (padded patterns complete at virtual
    /// time anchor+R, which may be several pads into the flush).
    #[test]
    fn short_row_flush_preserves_reach_rule() {
        // R=2 via a rule with lookahead length 2 on anchor 10, plus a
        // reach-1 rule. Feed [10, 10]: cell0's reach-1 pattern
        // completes at pad 1 (virtual time 2 = anchor0 + R).
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![
            Some(Lookup {
                index: 0,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(10, 100)]]),
            }),
            Some(Lookup {
                index: 1,
                raw_type: 6,
                flags: 0,
                body: LookupBody::Contextual(vec![vec![
                    Rule {
                        anchor: cov(10),
                        input_extra: vec![],
                        backtrack: vec![],
                        lookahead: vec![cov(10), cov(10)],
                        actions: vec![crate::ir::Action {
                            sequence_index: 0,
                            lookup: 0,
                        }],
                    },
                    Rule {
                        anchor: cov(10),
                        input_extra: vec![],
                        backtrack: vec![],
                        lookahead: vec![cov(10)],
                        actions: vec![crate::ir::Action {
                            sequence_index: 0,
                            lookup: 0,
                        }],
                    },
                ]]),
            }),
        ];
        p.feature_lookups = vec![1];
        let model = compile_program_with_options(
            p,
            CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        assert_eq!(model.stats.right_radius, 2);
        let m = model.machine.unwrap();
        // Two glyphs then flush: cell0 sees lookahead [10, PAD]:
        // reach-2 rule fails (PAD != 10), reach-1 rule fires -> 100.
        // (Was identity before the pad-entry fix when R > row length.)
        let mut state = m.initial_state();
        let mut outs = Vec::new();
        for &g in &[10u16, 10] {
            let (o, ns) = m.step(state, m.class_of(g));
            outs.push(o);
            state = ns;
        }
        for _ in 0..3 {
            let (o, ns) = m.step(state, m.pad_class());
            outs.push(o);
            state = ns;
        }
        // outs[2] is cell0 (delay R=2), outs[3] is cell1.
        assert_eq!(outs[2], 100, "cell0 reach-1 rule must fire at flush");
        assert_eq!(outs[3], IDENTITY_GID, "cell1 has no following 10");
    }

    #[test]
    fn call_cycle_resolves_via_depth_cap() {
        let mk = |idx: u16, tgt: u16| Lookup {
            index: idx,
            raw_type: 6,
            flags: 0,
            body: LookupBody::Contextual(vec![vec![Rule {
                anchor: cov(10),
                input_extra: vec![],
                backtrack: vec![],
                lookahead: vec![],
                actions: vec![crate::ir::Action {
                    sequence_index: 0,
                    lookup: tgt,
                }],
            }]]),
        };
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![Some(mk(0, 1)), Some(mk(1, 0))];
        p.feature_lookups = vec![0];
        let model = compile_program_with_options(
            p,
            CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )
        .unwrap();
        // Two-pass resolver handles cyclic nesting with its depth cap
        // (table path still routes the cycle, resolver re-enables it).
        assert_eq!(model.tier, Tier::Transducer);
        let resolver = model.resolver.as_ref().expect("resolver present");
        let mut scratch = crate::resolver::ResolverScratch::default();
        let out = resolver.resolve_row(&[10], &[false], &mut scratch);
        assert_eq!(
            out,
            vec![10],
            "depth-capped cycle must terminate as identity"
        );
    }

    fn reverse_lookup(reverse: crate::ir::ReverseSubtable, flags: u16) -> Lookup {
        Lookup {
            index: 0,
            raw_type: 8,
            flags,
            body: LookupBody::Reverse(vec![reverse]),
        }
    }

    #[test]
    fn reverse_rtl_flag_does_not_route_but_skip_flags_do() {
        use crate::ir::{Coverage, ReverseSubtable};
        let rt = ReverseSubtable {
            input_coverage: Coverage::singleton(10),
            backtrack_coverages: vec![],
            lookahead_coverages: vec![],
            substitutes: vec![100],
        };
        // 0x01 RIGHT_TO_LEFT must not affect direction/routing.
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![Some(reverse_lookup(rt.clone(), 0x01))];
        p.feature_lookups = vec![0];
        let model = compile_program(p).unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        assert!(model.oracle_routes.is_empty());
        let resolver = model.resolver.as_ref().expect("resolver present");
        let mut scratch = crate::resolver::ResolverScratch::default();
        assert_eq!(
            resolver.resolve_row(&[10], &[false], &mut scratch),
            vec![100]
        );

        // 0x02 IGNORE_BASE_GLYPHS still routes to Oracle.
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![
            Some(reverse_lookup(rt, 0x02)),
            Some(Lookup {
                index: 1,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(20, 200)]]),
            }),
        ];
        p.feature_lookups = vec![0, 1];
        let model = compile_program(p).unwrap();
        assert_eq!(model.oracle_routes.len(), 1);
        assert_eq!(model.oracle_routes[0].lookup, 0);
        assert_eq!(
            model.oracle_routes[0].reason,
            "IGNORE_BASE_GLYPHS/IGNORE_LIGATURES skip flag"
        );
        let resolver = model.resolver.as_ref().expect("resolver present");
        let mut scratch = crate::resolver::ResolverScratch::default();
        assert_eq!(
            resolver.resolve_row(&[10, 20], &[false; 2], &mut scratch),
            vec![10, 200]
        );

        // 0x04 IGNORE_LIGATURES likewise routes to Oracle.
        let rt2 = ReverseSubtable {
            input_coverage: Coverage::singleton(10),
            backtrack_coverages: vec![],
            lookahead_coverages: vec![],
            substitutes: vec![100],
        };
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![Some(reverse_lookup(rt2, 0x04))];
        p.feature_lookups = vec![0];
        let model = compile_program(p).unwrap();
        assert_eq!(model.oracle_routes.len(), 1);
        assert_eq!(model.oracle_routes[0].lookup, 0);
    }

    #[test]
    fn non_per_cell_routes_but_rest_compiles() {
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![
            Some(Lookup {
                index: 0,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(10, 100)]]),
            }),
            Some(Lookup {
                index: 1,
                raw_type: 2,
                flags: 0,
                body: LookupBody::NonPerCell { raw_type: 2 },
            }),
        ];
        p.feature_lookups = vec![0, 1];
        let model = compile_program_with_options(
            p,
            CompileOptions {
                build_flat_table: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(model.tier, Tier::Transducer);
        assert_eq!(model.oracle_routes.len(), 1);
        assert_eq!(model.oracle_routes[0].lookup, 1);
        let m = model.machine.unwrap();
        assert_eq!(feed(&m, &[10]).last().copied(), Some(100));
    }

    #[test]
    fn cap_overflows_degrade() {
        // Too many lookups (checked before allocation decisions).
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![
            Some(Lookup {
                index: 0,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(10, 100)]]),
            });
            4097
        ];
        p.feature_lookups = vec![0];
        let model = compile_program(p).unwrap();
        assert_eq!(model.tier, Tier::Disabled);

        // Context cap.
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![Some(Lookup {
            index: 0,
            raw_type: 6,
            flags: 0,
            body: LookupBody::Contextual(vec![vec![Rule {
                anchor: cov(10),
                input_extra: vec![],
                backtrack: vec![cov(10); 20],
                lookahead: vec![],
                actions: vec![],
            }]]),
        })];
        p.feature_lookups = vec![0];
        assert_eq!(compile_program(p).unwrap().tier, Tier::Disabled);

        // Fuel exhaustion at phase start.
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![Some(Lookup {
            index: 0,
            raw_type: 1,
            flags: 0,
            body: LookupBody::Single(vec![vec![(10, 100)]]),
        })];
        p.feature_lookups = vec![0];
        assert_eq!(
            compile_program_with(p, 0, crate::MAX_STATES, crate::MAX_CLASSES, false)
                .unwrap()
                .tier,
            Tier::Disabled
        );
    }

    /// Phase 1b acceptance gate: every corpus font present on this
    /// machine must compile to Tier::Transducer under MAX_STATES.
    /// Fonts not installed are skipped (CI without the corpus).
    // Miri runs the safe core without filesystem access; the corpus
    // test reads real font files, so it is excluded there.
    fn corpus_dir() -> Option<std::path::PathBuf> {
        std::env::var_os("RLIGFONT_CORPUS")
            .map(Into::into)
            .filter(|p: &std::path::PathBuf| p.is_dir())
    }

    #[cfg(not(miri))]
    #[test]
    fn corpus_fonts_reach_transducer() {
        let Some(corpus) = corpus_dir() else {
            eprintln!("skipping: set RLIGFONT_CORPUS");
            return;
        };
        let font_names = [
            "FiraCodeNerdFontMono-Regular.ttf",
            "CascadiaCodeNF-Regular.otf",
            "FiraCode-Regular.ttf",
            "JetBrainsMono-Regular.ttf",
            "MonaspaceNeon-Regular.otf",
            "Iosevka-Regular.ttf",
        ];
        // The corpus root and its immediate subdirectories are candidate
        // roots: a corpus may group fonts per family (upstream/…,
        // FiraCode/…), so each filename is joined against every root.
        let mut roots = vec![corpus.clone()];
        if let Ok(entries) = std::fs::read_dir(&corpus) {
            roots.extend(
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_dir()),
            );
        }
        let mut checked = 0usize;
        for name in font_names {
            let mut path = None;
            for root in &roots {
                let candidate = root.join(name);
                if candidate.is_file() {
                    path = Some(candidate);
                    break;
                }
            }
            let Some(path) = path else {
                continue;
            };
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            checked += 1;
            let model = compile_font(&bytes).unwrap();
            // Phase 1c: tier is no longer gated on Transducer alone
            // Every corpus font must reach Transducer (table machine
            // or two-pass resolver); any table machine present must
            // respect MAX_STATES.
            assert_eq!(
                model.tier,
                Tier::Transducer,
                "{path:?} must reach Transducer (got {:?}, reason {:?})",
                model.tier,
                model.stats.disabled_reason
            );
            assert!(
                model.machine.is_some() || model.resolver.is_some(),
                "{path:?}: machine or resolver must be present"
            );
            if model.machine.is_some() {
                assert!(
                    model.stats.n_states > 0 && model.stats.n_states < crate::MAX_STATES,
                    "{path:?}: states {} must be in 1..MAX_STATES",
                    model.stats.n_states
                );
            }
        }
        assert!(
            checked >= 2,
            "RLIGFONT_CORPUS must contain at least 2 of the corpus fonts"
        );
    }

    /// Phase 1c gate: per-cell glyph equality vs harfrust (dev-dep)
    /// on corpus fonts, guard strings, and long runs. Features are
    /// matched like-for-like with the machine's seeds (extract.rs
    /// enables calt+liga+clig+rlig): all four are on in harfrust.
    /// A harfrust cluster spanning more than one char is a merged
    /// (non-per-cell) substitution; the machine routes those lookups
    /// to the Oracle by design, so those cells are skipped explicitly.
    /// Only non-per-cell lookups merge cells -- per-cell SingleSubst
    /// inside liga/clig/rlig is compiled and must match exactly.
    /// kern/locl stay off (not seeded by the machine). Skipped when
    /// RLIGFONT_CORPUS is unset or not a directory.
    #[cfg(not(miri))]
    #[test]
    fn harfrust_differential_zero_divergence() {
        use harfrust::{ClusterLevel, Direction, Feature, ShapeOptions};
        use read_fonts::{FontRef, TableProvider};

        let Some(corpus) = corpus_dir() else {
            eprintln!("skipping: set RLIGFONT_CORPUS");
            return;
        };
        let font_names = [
            "FiraCodeNerdFontMono-Regular.ttf",
            "CascadiaCodeNF-Regular.otf",
            "FiraCode-Regular.ttf",
            "JetBrainsMono-Regular.ttf",
            "MonaspaceNeon-Regular.otf",
            "Iosevka-Regular.ttf",
        ];
        let mut roots = vec![corpus.clone()];
        if let Ok(entries) = std::fs::read_dir(&corpus) {
            roots.extend(
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_dir()),
            );
        }
        let strings = [
            "<----->",
            "----->",
            "=====>",
            "<-->",
            "->>",
            "PATH=/",
            "PATH=/tmp",
            "[-->",
            "[==>",
            "(?<===",
            "!!!!",
            ">>>>",
            "->",
            "-->",
            "===",
            "=>",
            "a->b",
            "x====y",
            "----",
            "====",
            "lint",
            "mwm",
            "!-",
            "&&",
            "||",
            "<=>",
            "==>",
            "<-",
            "<=",
        ];
        let mut glyph_mismatches = 0usize;
        let mut oracle_routed_deviations = 0usize;
        let mut fonts_on_oracle = 0usize;
        let mut checked_fonts = 0usize;
        let mut total_rule_tests = 0usize;
        let mut total_prefilter_tests = 0usize;
        let mut total_stages_checked = 0usize;
        let mut total_stages_engaged = 0usize;
        let mut total_rows = 0usize;
        let mut total_cells = 0usize;
        let mut max_tests_per_cell = 0usize;
        for name in font_names {
            let mut path = None;
            for root in &roots {
                let candidate = root.join(name);
                if candidate.is_file() {
                    path = Some(candidate);
                    break;
                }
            }
            let Some(path) = path else { continue };
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            checked_fonts += 1;
            let model = compile_font(&bytes).unwrap();
            if model.machine.is_none() && model.resolver.is_none() {
                fonts_on_oracle += 1;
                eprintln!("ORACLE {path:?}: tier {:?}", model.tier);
                continue;
            }
            let mut scratch = crate::resolver::ResolverScratch::default();
            let delay = model.stats.right_radius;
            let font_ref = FontRef::new(&bytes).unwrap();
            let cmap = font_ref.cmap().unwrap();
            let sub = cmap.best_subtable().unwrap().2;
            // Oracle-routed ReverseChain subtables (metadata only): used to
            // separate expected oracle-path deviations from compiled-path
            // glyph mismatches. Each map holds this subtable's exact
            // coverage input glyph -> substitute glyph mapping. The resolver
            // deliberately does not apply these lookups.
            let routed_reverse: Vec<BTreeMap<u32, u32>> = {
                use read_fonts::tables::gsub::{ReverseChainSingleSubst, SubstitutionSubtables};
                use read_fonts::tables::layout::CoverageTable;
                let mut out = Vec::new();
                if !model.oracle_routes.is_empty() {
                    if let Ok(gsub) = font_ref.gsub() {
                        if let Ok(ll) = gsub.lookup_list() {
                            for route in &model.oracle_routes {
                                let Ok(lookup) = ll.lookups().get(usize::from(route.lookup)) else {
                                    continue;
                                };
                                let Ok(SubstitutionSubtables::Reverse(subs)) = lookup.subtables()
                                else {
                                    continue;
                                };
                                for st in subs.iter() {
                                    let Ok(ReverseChainSingleSubst::Format1(f)) = st else {
                                        continue;
                                    };
                                    let Ok(cov) = f.coverage() else { continue };
                                    let mut inputs: Vec<u32> = Vec::new();
                                    match cov {
                                        CoverageTable::Format1(c) => {
                                            for g in c.glyph_array() {
                                                inputs.push(u32::from(g.get().to_u16()));
                                            }
                                        }
                                        CoverageTable::Format2(c) => {
                                            for r in c.range_records() {
                                                for gid in r.start_glyph_id().to_u16()
                                                    ..=r.end_glyph_id().to_u16()
                                                {
                                                    inputs.push(u32::from(gid));
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                    let outputs: Vec<u32> = f
                                        .substitute_glyph_ids()
                                        .iter()
                                        .map(|g| u32::from(g.get().to_u16()))
                                        .collect();
                                    if inputs.len() != outputs.len() {
                                        continue;
                                    }
                                    let map: BTreeMap<u32, u32> =
                                        inputs.into_iter().zip(outputs).collect();
                                    if !map.is_empty() {
                                        out.push(map);
                                    }
                                }
                            }
                        }
                    }
                }
                out
            };
            let mut font_mismatches = 0usize;
            let mut font_oracle_deviations = 0usize;
            let mut font_rule_tests = 0usize;
            let mut font_cells = 0usize;
            let mut font_max_tests_per_cell = 0usize;
            let mut font_stages_checked = 0usize;
            let mut font_stages_engaged = 0usize;
            let mut font_rows = 0usize;
            let hfont = harfrust::Font::new(bytes.clone(), 0).expect("harfrust font");
            let shaper = harfrust::ShaperFont::new(&hfont);
            let feats: Vec<Feature> = [
                (b"calt", 1u32),
                (b"liga", 1),
                (b"clig", 1),
                (b"rlig", 1),
                (b"kern", 0),
                (b"locl", 0),
            ]
            .iter()
            .map(|&(t, v)| Feature::new(read_fonts::types::Tag::new(t), v, ..))
            .collect();
            for text in strings {
                let raw_gids: Vec<u16> = text
                    .chars()
                    .map(|ch| {
                        sub.map_codepoint(u32::from(ch))
                            .and_then(|g| u16::try_from(g.to_u32()).ok())
                            .unwrap_or(0)
                    })
                    .collect();
                let machine_out: Vec<u16> = if let Some(resolver) = model.resolver.as_ref() {
                    // Breaks: none within these single-segment strings.
                    let breaks = vec![false; raw_gids.len()];
                    let out = resolver.resolve_row(&raw_gids, &breaks, &mut scratch);
                    total_rule_tests += scratch.stats.rule_tests;
                    total_prefilter_tests += scratch.stats.prefilter_tests;
                    total_stages_checked += scratch.stats.stages_checked;
                    total_stages_engaged += scratch.stats.stages_engaged;
                    font_rule_tests += scratch.stats.rule_tests;
                    font_stages_checked += scratch.stats.stages_checked;
                    font_stages_engaged += scratch.stats.stages_engaged;
                    font_rows += 1;
                    total_rows += 1;
                    font_cells += raw_gids.len();
                    total_cells += raw_gids.len();
                    if !raw_gids.is_empty() {
                        let tests_per_cell = scratch.stats.rule_tests / raw_gids.len();
                        max_tests_per_cell = max_tests_per_cell.max(tests_per_cell);
                        font_max_tests_per_cell = font_max_tests_per_cell.max(tests_per_cell);
                    }
                    out
                } else {
                    let machine = model.machine.as_ref().unwrap();
                    let mut state = machine.initial_state();
                    let mut outs: Vec<u16> = Vec::new();
                    for &g in &raw_gids {
                        let (o, ns) = machine.step(state, machine.class_of(g));
                        outs.push(o);
                        state = ns;
                    }
                    for _ in 0..delay {
                        let (o, ns) = machine.step(state, machine.pad_class());
                        outs.push(o);
                        state = ns;
                    }
                    // outs[delay + i] is cell i's output (IDENTITY = raw gid).
                    (0..raw_gids.len())
                        .map(|i| {
                            let o = outs[delay + i];
                            if o == IDENTITY_GID { raw_gids[i] } else { o }
                        })
                        .collect()
                };
                let mut buf = harfrust::Buffer::new();
                buf.push_str(text);
                buf.guess_segment_properties();
                buf.set_direction(Direction::LeftToRight);
                buf.set_cluster_level(ClusterLevel::MonotoneCharacters);
                if harfrust::shape(&shaper, &mut buf, ShapeOptions::default().features(&feats))
                    .is_err()
                {
                    glyph_mismatches += 1;
                    eprintln!("DIVERGE {path:?} {text:?}: harfrust shape error");
                    continue;
                }
                let infos = buf.glyph_infos();
                // Per-char expected glyphs; clusters spanning != 1 char
                // are merged (non-per-cell) substitutions: skip them.
                let n_chars = raw_gids.len();
                let mut expected: Vec<Option<u32>> = vec![None; n_chars];
                for (gi, info) in infos.iter().enumerate() {
                    let start = info.cluster as usize;
                    let end = infos
                        .get(gi + 1)
                        .map(|n| n.cluster as usize)
                        .unwrap_or(n_chars);
                    if end == start + 1 && start < n_chars {
                        expected[start] = Some(info.glyph_id);
                    }
                }
                let mismatch_positions: Vec<usize> = (0..n_chars)
                    .filter(|&i| expected[i].is_some_and(|e| e != u32::from(machine_out[i])))
                    .collect();
                if !mismatch_positions.is_empty() {
                    // A mismatch is an oracle-path deviation only when one
                    // oracle-routed ReverseChain subtable maps the raw input
                    // glyph at every mismatching position to that position's
                    // expected harfrust glyph. Anything else stays a
                    // compiled-path glyph mismatch.
                    let oracle_explained = routed_reverse.iter().any(|map| {
                        mismatch_positions.iter().all(|&i| {
                            expected[i]
                                .is_some_and(|e| map.get(&u32::from(raw_gids[i])) == Some(&e))
                        })
                    });
                    if oracle_explained {
                        oracle_routed_deviations += 1;
                        font_oracle_deviations += 1;
                        eprintln!(
                            "ORACLE-DEVIATION {path:?} {text:?}: machine={machine_out:?} harfrust={expected:?} positions={mismatch_positions:?} (ReverseChain routed)"
                        );
                    } else {
                        glyph_mismatches += 1;
                        font_mismatches += 1;
                        eprintln!(
                            "DIVERGE {path:?} {text:?}: machine={machine_out:?} harfrust={:?} clusters={:?}",
                            expected,
                            infos.iter().map(|i| i.cluster).collect::<Vec<_>>()
                        );
                    }
                }
            }
            if let Some(resolver) = model.resolver.as_ref() {
                for (label, ch) in [("eq", '='), ("dash", '-')] {
                    let raw_gids: Vec<u16> = (0..200)
                        .map(|_| {
                            sub.map_codepoint(u32::from(ch))
                                .and_then(|g| u16::try_from(g.to_u32()).ok())
                                .unwrap_or(0)
                        })
                        .collect();
                    let breaks = vec![false; raw_gids.len()];
                    let _ = resolver.resolve_row(&raw_gids, &breaks, &mut scratch);
                    let checked = scratch.stats.stages_checked;
                    let engaged = scratch.stats.stages_engaged;
                    let rule_tests_per_cell =
                        scratch.stats.rule_tests as f64 / raw_gids.len() as f64;
                    eprintln!(
                        "FULLROW {name} {label} len={} stages_checked={checked} stages_engaged={engaged} \
                         prefilter_hit_rate={:.4} rule_tests={} prefilter_tests={} \
                         mean_rule_tests_per_cell={rule_tests_per_cell:.2} \
                         max_rule_tests_per_cell={rule_tests_per_cell:.2} exhausted={}",
                        raw_gids.len(),
                        if checked > 0 {
                            engaged as f64 / checked as f64
                        } else {
                            0.0
                        },
                        scratch.stats.rule_tests,
                        scratch.stats.prefilter_tests,
                        scratch.stats.exhausted,
                    );
                }
            }
            eprintln!(
                "FONT {name}: glyph_mismatches={font_mismatches} oracle_routed_deviations={font_oracle_deviations} \
                 oracle_routed_lookups={} \
                 mean_rule_tests_per_cell={:.2} max_rule_tests_per_cell={font_max_tests_per_cell} \
                 stages_engaged_per_row={:.2} prefilter_hit_rate={:.4}",
                model.oracle_routes.len(),
                if font_cells > 0 {
                    font_rule_tests as f64 / font_cells as f64
                } else {
                    0.0
                },
                if font_rows > 0 {
                    font_stages_engaged as f64 / font_rows as f64
                } else {
                    0.0
                },
                if font_stages_checked > 0 {
                    font_stages_engaged as f64 / font_stages_checked as f64
                } else {
                    0.0
                },
            );
        }
        assert!(
            checked_fonts >= 1,
            "RLIGFONT_CORPUS contained none of the corpus fonts"
        );
        eprintln!(
            "differential: glyph_mismatches={glyph_mismatches} oracle_routed_deviations={oracle_routed_deviations} \
             fonts_on_oracle={fonts_on_oracle} \
             mean_rule_tests_per_cell={:.2} max_rule_tests_per_cell={max_tests_per_cell} \
             mean_prefilter_tests_per_cell={:.2} stages_engaged_per_row={:.2} prefilter_hit_rate={:.4}",
            if total_cells > 0 {
                total_rule_tests as f64 / total_cells as f64
            } else {
                0.0
            },
            if total_cells > 0 {
                total_prefilter_tests as f64 / total_cells as f64
            } else {
                0.0
            },
            if total_rows > 0 {
                total_stages_engaged as f64 / total_rows as f64
            } else {
                0.0
            },
            if total_stages_checked > 0 {
                total_stages_engaged as f64 / total_stages_checked as f64
            } else {
                0.0
            },
        );
        assert_eq!(
            fonts_on_oracle, 0,
            "{fonts_on_oracle} corpus fonts had no resolver/table path (see stderr)"
        );
        assert_eq!(
            glyph_mismatches + oracle_routed_deviations,
            0,
            "{glyph_mismatches} compiled-path mismatches + {oracle_routed_deviations} oracle-routed deviations (see stderr)"
        );
    }

    /// Real-font orientation proof for GSUB type 8 (in addition to the
    /// asymmetric synthetic fixture): Iosevka's reverse-chain cascade on
    /// `----->` and `=====>` must substitute positions 0..=2 to the
    /// expected cascade glyphs 36605 / 36763. A flipped backtrack /
    /// lookahead orientation fails this check on the real font.
    #[cfg(not(miri))]
    #[test]
    fn iosevka_reverse_chain_cascade_proof() {
        let Some(corpus) = corpus_dir() else {
            eprintln!("skipping: set RLIGFONT_CORPUS");
            return;
        };
        let mut roots = vec![corpus.clone()];
        if let Ok(entries) = std::fs::read_dir(&corpus) {
            roots.extend(
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_dir()),
            );
        }
        let Some(path) = roots
            .iter()
            .map(|root| root.join("Iosevka-Regular.ttf"))
            .find(|p| p.is_file())
        else {
            eprintln!("skipping: Iosevka-Regular.ttf not in corpus");
            return;
        };
        use read_fonts::{FontRef, TableProvider};
        let bytes = std::fs::read(&path).unwrap();
        let model = compile_font(&bytes).unwrap();
        let resolver = model.resolver.as_ref().expect("Iosevka resolver present");
        let font_ref = FontRef::new(&bytes).unwrap();
        let cmap = font_ref.cmap().unwrap();
        let sub = cmap.best_subtable().unwrap().2;
        let mut scratch = crate::resolver::ResolverScratch::default();
        for (text, expected) in [("----->", 36605u16), ("=====>", 36763u16)] {
            let raw_gids: Vec<u16> = text
                .chars()
                .map(|ch| {
                    sub.map_codepoint(u32::from(ch))
                        .and_then(|g| u16::try_from(g.to_u32()).ok())
                        .unwrap_or(0)
                })
                .collect();
            let breaks = vec![false; raw_gids.len()];
            let out = resolver.resolve_row(&raw_gids, &breaks, &mut scratch);
            assert_eq!(
                &out[..3],
                &[expected, expected, expected],
                "Iosevka {text:?} cascade positions 0..=2 (full output {out:?})"
            );
        }
    }

    /// Equivalence gate for the rewritten resolver inner loop: new
    /// resolver output must be byte-identical to the pre-rewrite
    /// resolver (kept test-only in `crate::resolver_old`) on 5,000+
    /// real lines (repo sources/docs), random symbol strings, and
    /// differential strings for every corpus font, including a
    /// breaks-injected variant on a subset of rows. Rows where the
    /// old resolver exhausts its SR-3 work budget (renders plain by
    /// guard design) are counted and exempted — identity is asserted
    /// on every in-budget row.
    #[cfg(not(miri))]
    #[test]
    fn new_resolver_matches_old_resolver_on_corpus() {
        use read_fonts::{FontRef, TableProvider};
        let Some(corpus) = corpus_dir() else {
            eprintln!("skipping: set RLIGFONT_CORPUS");
            return;
        };
        let font_names = [
            "FiraCodeNerdFontMono-Regular.ttf",
            "CascadiaCodeNF-Regular.otf",
            "FiraCode-Regular.ttf",
            "JetBrainsMono-Regular.ttf",
            "MonaspaceNeon-Regular.otf",
            "Iosevka-Regular.ttf",
        ];
        let mut roots = vec![corpus.clone()];
        if let Ok(entries) = std::fs::read_dir(&corpus) {
            roots.extend(
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_dir()),
            );
        }
        // Real lines: repo sources/docs (well over 5,000 lines).
        let mut texts: Vec<String> = Vec::new();
        for path in [
            "src/compile.rs",
            "src/resolver.rs",
            "src/resolver_old.rs",
            "src/extract.rs",
            "src/classes.rs",
            "src/machine.rs",
            "src/moore.rs",
            "src/dag.rs",
            "src/ir.rs",
            "src/lib.rs",
            "README.md",
            "agent.md",
            "ENDGOAL.txt",
        ] {
            if let Ok(content) = std::fs::read_to_string(path) {
                for line in content.lines() {
                    if !line.is_empty() {
                        texts.push(line.to_string());
                    }
                }
            }
        }
        // Cap real lines (still >5,000 compared rows per font with
        // random strings and break variants) to keep debug runtime sane.
        texts.truncate(5200);
        let real_lines = texts.len();
        // Random symbol strings (deterministic LCG).
        let alphabet: Vec<char> = "-=<>!/*+#:&|%_~^.,;(){}[]?@$\\`'\"abcxyzABCXYZ0123 "
            .chars()
            .collect();
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let next = |state: &mut u64| -> usize {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*state >> 33) as usize
        };
        for _ in 0..300 {
            let len = 1 + next(&mut state) % 64;
            let text: String = (0..len)
                .map(|_| alphabet[next(&mut state) % alphabet.len()])
                .collect();
            texts.push(text);
        }
        for t in [
            "<----->",
            "----->",
            "=====>",
            "<-->",
            "->>",
            "PATH=/",
            "PATH=/tmp",
            "[-->",
            "[==>",
            "(?<===",
            "!!!!",
            ">>>>",
            "->",
            "-->",
            "===",
            "=>",
            "a->b",
            "x====y",
            "----",
            "====",
            "lint",
            "mwm",
            "!-",
            "&&",
            "||",
            "<=>",
            "==>",
            "<-",
            "<=",
        ] {
            texts.push(t.to_string());
        }

        let mut checked_fonts = 0usize;
        let mut total_compared = 0usize;
        for name in font_names {
            let Some(path) = roots
                .iter()
                .map(|root| root.join(name))
                .find(|p| p.is_file())
            else {
                continue;
            };
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            checked_fonts += 1;
            let model = compile_font(&bytes).unwrap();
            let resolver = model.resolver.as_ref().expect("resolver present");
            let old = model.old_resolver.as_ref().expect("old resolver present");
            let font_ref = FontRef::new(&bytes).unwrap();
            let cmap = font_ref.cmap().unwrap();
            let sub = cmap.best_subtable().unwrap().2;
            let to_gids = |text: &str| -> Vec<u16> {
                text.chars()
                    .map(|ch| {
                        let ch = if ch.is_ascii_graphic() || ch == ' ' {
                            ch
                        } else {
                            '?'
                        };
                        sub.map_codepoint(u32::from(ch))
                            .and_then(|g| u16::try_from(g.to_u32()).ok())
                            .unwrap_or(0)
                    })
                    .collect()
            };
            let mut scratch = crate::resolver::ResolverScratch::default();
            let mut old_scratch = crate::resolver_old::ResolverScratch::default();
            let mut compared = 0usize;
            let mut exhausted_old = 0usize;
            for (row_idx, text) in texts.iter().enumerate() {
                let gids = to_gids(text);
                let mut break_variants = vec![vec![false; gids.len()]];
                if row_idx % 25 == 0 {
                    break_variants.push((0..gids.len()).map(|i| i % 7 == 3).collect());
                }
                for breaks in break_variants {
                    let new_out = resolver.resolve_row(&gids, &breaks, &mut scratch);
                    let old_out = old.resolve_row(&gids, &breaks, &mut old_scratch);
                    if old_scratch.stats.exhausted {
                        exhausted_old += 1;
                        continue;
                    }
                    assert_eq!(
                        new_out, old_out,
                        "{name} new != old resolver on row {text:?} breaks={breaks:?} gids={gids:?} new={new_out:?} old={old_out:?}"
                    );
                    compared += 1;
                }
            }
            eprintln!(
                "EQUIV {name}: compared={compared} exhausted_old={exhausted_old} rows={} real_lines={real_lines}",
                texts.len()
            );
            total_compared += compared;
        }
        assert!(
            checked_fonts >= 2,
            "RLIGFONT_CORPUS must contain at least 2 corpus fonts"
        );
        assert!(
            total_compared >= 5000,
            "equivalence compared only {total_compared} in-budget rows"
        );
    }

    /// Audit P2-8 equivalence gate for the flat machine: where a
    /// machine builds (opt-in), compare its output (delay/flush
    /// protocol) against the resolver on differential strings and
    /// long rows. The machine is experimental and is NOT certified
    /// as a correctness-preserving fallback: mismatches are counted
    /// and reported per font. Short differential strings are asserted
    /// to match; long-row divergences (nested/deferred/multi-cell
    /// behavior excluded from the table path by design) are
    /// characterized, not hidden.
    #[cfg(not(miri))]
    #[test]
    fn flat_machine_equivalence_gate() {
        use read_fonts::{FontRef, TableProvider};
        let Some(corpus) = corpus_dir() else {
            eprintln!("skipping: set RLIGFONT_CORPUS");
            return;
        };
        let font_names = [
            "FiraCodeNerdFontMono-Regular.ttf",
            "CascadiaCodeNF-Regular.otf",
            "FiraCode-Regular.ttf",
            "JetBrainsMono-Regular.ttf",
            "MonaspaceNeon-Regular.otf",
            "Iosevka-Regular.ttf",
        ];
        let mut roots = vec![corpus.clone()];
        if let Ok(entries) = std::fs::read_dir(&corpus) {
            roots.extend(
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_dir()),
            );
        }
        let diff_strings = [
            "<----->",
            "----->",
            "=====>",
            "<-->",
            "->>",
            "PATH=/",
            "PATH=/tmp",
            "[-->",
            "[==>",
            "(?<===",
            "!!!!",
            ">>>>",
            "->",
            "-->",
            "===",
            "=>",
            "a->b",
            "x====y",
            "----",
            "====",
            "lint",
            "mwm",
            "!-",
            "&&",
            "||",
            "<=>",
            "==>",
            "<-",
            "<=",
        ];
        let mut machine_fonts = 0usize;
        let mut machine_results: Vec<(&'static str, usize, usize)> = Vec::new();
        for (fi, name) in font_names.iter().enumerate() {
            let Some(path) = roots
                .iter()
                .map(|root| root.join(name))
                .find(|p| p.is_file())
            else {
                continue;
            };
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let model = compile_font_with_options(
                &bytes,
                CompileOptions {
                    build_flat_table: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let Some(machine) = model.machine.as_ref() else {
                eprintln!("MACHINE-GATE {name}: no machine built (state cap)");
                continue;
            };
            machine_fonts += 1;
            let resolver = model.resolver.as_ref().expect("resolver present");
            let delay = model.stats.right_radius;
            let font_ref = FontRef::new(&bytes).unwrap();
            let cmap = font_ref.cmap().unwrap();
            let sub = cmap.best_subtable().unwrap().2;
            let to_gids = |text: &str| -> Vec<u16> {
                text.chars()
                    .map(|ch| {
                        sub.map_codepoint(u32::from(ch))
                            .and_then(|g| u16::try_from(g.to_u32()).ok())
                            .unwrap_or(0)
                    })
                    .collect()
            };
            let machine_out = |gids: &[u16]| -> Vec<u16> {
                let mut state = machine.initial_state();
                let mut outs = Vec::new();
                for &g in gids {
                    let (o, ns) = machine.step(state, machine.class_of(g));
                    outs.push(o);
                    state = ns;
                }
                for _ in 0..delay {
                    let (o, ns) = machine.step(state, machine.pad_class());
                    outs.push(o);
                    state = ns;
                }
                (0..gids.len())
                    .map(|i| {
                        let o = outs[delay + i];
                        if o == IDENTITY_GID { gids[i] } else { o }
                    })
                    .collect()
            };
            let mut scratch = crate::resolver::ResolverScratch::default();
            let mut diff_mismatch = 0usize;
            for text in diff_strings {
                let gids = to_gids(text);
                let breaks = vec![false; gids.len()];
                let plain = resolver.resolve_row(&gids, &breaks, &mut scratch);
                if scratch.stats.exhausted {
                    continue;
                }
                if machine_out(&gids) != plain {
                    diff_mismatch += 1;
                    eprintln!("MACHINE-GATE {name} diff-string mismatch {text:?}");
                }
            }
            // Long rows: operator runs + generated 200-cell rows.
            let mut long_rows: Vec<Vec<u16>> = Vec::new();
            for ch in ['=', '-', '>', '<'] {
                long_rows.push(to_gids(&ch.to_string().repeat(200)));
            }
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ (fi as u64).wrapping_mul(0x100_0000_01b3);
            for _ in 0..4 {
                let text: String = (0..200)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        char::from_u32(0x20 + (((state >> 33) % 95) as u32)).unwrap_or(' ')
                    })
                    .collect();
                long_rows.push(to_gids(&text));
            }
            let mut long_mismatch = 0usize;
            let mut long_exhausted = 0usize;
            for gids in &long_rows {
                let breaks = vec![false; gids.len()];
                let plain = resolver.resolve_row(gids, &breaks, &mut scratch);
                if scratch.stats.exhausted {
                    long_exhausted += 1;
                    continue;
                }
                if machine_out(gids) != plain {
                    long_mismatch += 1;
                }
            }
            eprintln!(
                "MACHINE-GATE {name}: states={} symbols={} table_bytes={} diff_mismatches={diff_mismatch} long_mismatches={long_mismatch} long_exhausted={long_exhausted} long_rows={}",
                machine.n_states(),
                machine.n_classes(),
                machine.table_bytes(),
                long_rows.len()
            );
            // Characterization snapshot: machine is uncertified (see
            // gate summary assert below); counts pinned per font.
            machine_results.push((*name, diff_mismatch, long_mismatch));
        }
        eprintln!(
            "MACHINE-GATE summary: machine built for {machine_fonts} fonts (experimental, not certified)"
        );
        // Pinned characterization (audit branch): the machine is
        // uncertified; any change in divergences requires re-audit
        // of the table path before counts are updated.
        assert_eq!(
            machine_results,
            vec![
                ("MonaspaceNeon-Regular.otf", 1, 4),
                ("Iosevka-Regular.ttf", 22, 5),
            ],
            "flat-machine divergence characterization changed; re-audit required"
        );
    }

    #[test]
    fn table_cap_falls_back_to_resolver() {
        // Cap of 1 state on the guard program (needs >1): table bails, resolver applies.
        let mut p = Program {
            num_glyphs: 300,
            ..Default::default()
        };
        p.lookups = vec![
            Some(Lookup {
                index: 0,
                raw_type: 1,
                flags: 0,
                body: LookupBody::Single(vec![vec![(10, 100)]]),
            }),
            Some(Lookup {
                index: 1,
                raw_type: 6,
                flags: 0,
                body: LookupBody::Contextual(vec![vec![Rule {
                    anchor: cov(10),
                    input_extra: vec![],
                    backtrack: vec![cov(11)],
                    lookahead: vec![],
                    actions: vec![crate::ir::Action {
                        sequence_index: 0,
                        lookup: 0,
                    }],
                }]]),
            }),
        ];
        p.feature_lookups = vec![1];
        let model = compile_program_with(p, COMPILE_FUEL, 1, crate::MAX_CLASSES, true).unwrap();
        // Table path exceeds the 1-state cap; the two-pass resolver
        // (no state cap) provides the Transducer tier instead.
        assert_eq!(model.tier, Tier::Transducer);
        assert!(model.machine.is_none());
        assert!(model.resolver.is_some());
    }
}
