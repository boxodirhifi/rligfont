// SPDX-License-Identifier: Apache-2.0
//! Owned intermediate representation of the reachable GSUB closure.
//!
//! This module owns no `read-fonts` types (that is `extract.rs`'s job).
//!
//! Conventions (ENDGOAL §3f, locked):
//! - `Gid = u16`. All conversions from the font's u32 glyph ids happen in
//!   `extract.rs` via checked `u16::try_from`.
//! - Backtrack arrays are stored NEAREST-FIRST exactly as in the font:
//!   `backtrack[0]` is the cell immediately before the anchor, `[1]` the
//!   one before that, and so on. NEVER reversed.
//! - `input_extra[0]` (if present) is the cell immediately after the
//!   anchor; `lookahead[0]` follows the last input cell.
//! - ClassDef class 0 means "every glyph not listed". It is a complement
//!   predicate ([`Pred::ClassEq`] with class 0), never a materialized set.
//! - Coverage is stored as sorted, merged, disjoint ranges — never flat
//!   glyph lists (a rangeless coverage can be 65535 glyphs wide).
//! - Rules keep (subtable, rule) order; an empty action list is an
//!   `ignore sub` guard that matches first and blocks.

use crate::{CompileError, MAX_CONTEXT};

pub type Gid = u16;

/// Sorted, merged, disjoint glyph ranges (inclusive bounds).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    pub ranges: Vec<(Gid, Gid)>,
}

impl Coverage {
    /// Build from unsorted (start, end) pairs; merges overlaps/adjacency.
    /// Caller guarantees `start <= end` per pair (checked at extraction).
    pub fn from_ranges(mut pairs: Vec<(Gid, Gid)>) -> Coverage {
        pairs.sort_unstable();
        let mut ranges: Vec<(Gid, Gid)> = Vec::with_capacity(pairs.len());
        for (s, e) in pairs {
            if let Some(last) = ranges.last_mut() {
                let ls = last.0;
                let le = last.1;
                // Merge if overlapping or adjacent (checked arithmetic).
                if u32::from(s) <= u32::from(le).saturating_add(1) {
                    if e > le {
                        last.1 = e;
                    }
                    continue;
                }
                let _ = ls;
            }
            ranges.push((s, e));
        }
        Coverage { ranges }
    }

    pub fn singleton(g: Gid) -> Coverage {
        Coverage {
            ranges: vec![(g, g)],
        }
    }

    pub fn contains(&self, g: Gid) -> bool {
        self.ranges
            .binary_search_by(|&(s, e)| {
                if g < s {
                    core::cmp::Ordering::Greater
                } else if g > e {
                    core::cmp::Ordering::Less
                } else {
                    core::cmp::Ordering::Equal
                }
            })
            .is_ok()
    }

    /// Coverage index of `g` (number of covered glyphs before it), or
    /// `None` if `g` is not covered. Used to index substitute glyph arrays.
    pub fn index(&self, g: Gid) -> Option<usize> {
        let mut index: u64 = 0;
        for &(s, e) in &self.ranges {
            if g < s {
                return None;
            }
            if g <= e {
                let offset = u64::from(g) - u64::from(s);
                return usize::try_from(index.checked_add(offset)?).ok();
            }
            index = index.saturating_add(u64::from(e) - u64::from(s) + 1);
        }
        None
    }

    /// Total glyph population (checked; saturating only as a last resort —
    /// extraction caps expansion before calling this on font-derived data).
    pub fn population(&self) -> u64 {
        self.ranges
            .iter()
            .map(|&(s, e)| u64::from(e) - u64::from(s) + 1)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

/// A ClassDef converted to owned ranges: glyph -> class for class != 0
/// only. Absence means class 0 (the complement predicate).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassDefRanges {
    /// (start, end, class), sorted by start, disjoint, class != 0.
    pub ranges: Vec<(Gid, Gid, u16)>,
}

impl ClassDefRanges {
    /// Class of `g` (0 if not listed — the complement case).
    pub fn class_of(&self, g: Gid) -> u16 {
        let mut lo = 0usize;
        let mut hi = self.ranges.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (s, e, c) = self.ranges[mid];
            if g < s {
                hi = mid;
            } else if g > e {
                lo = mid + 1;
            } else {
                return c;
            }
        }
        0
    }
}

/// One position predicate in a rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pred {
    /// Membership in a coverage (sorted ranges).
    Cov(Coverage),
    /// ClassDef equality. `class == 0` is the complement predicate:
    /// matches every glyph NOT listed with a nonzero class in that def.
    ClassEq { def: usize, class: u16 },
}

impl Pred {
    pub fn matches(&self, defs: &[ClassDefRanges], g: Gid) -> bool {
        match self {
            Pred::Cov(cov) => cov.contains(g),
            Pred::ClassEq { def, class } => {
                // Out-of-range def index cannot occur in a validated
                // program; treat as non-matching rather than panicking.
                match defs.get(*def) {
                    Some(d) => d.class_of(g) == *class,
                    None => false,
                }
            }
        }
    }
}

/// A `SequenceLookupRecord`: after the rule matches, apply lookup
/// `lookup` to the glyph at `sequence_index` within the input span
/// (0 = anchor). `sequence_index > 0` is a bounded deferred write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    pub sequence_index: u16,
    pub lookup: u16,
}

/// One contextual rule. Order within a subtable is match order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    /// Anchor predicate (input[0]).
    pub anchor: Pred,
    /// Predicates for input cells after the anchor (may be empty —
    /// the overwhelmingly common case in real calt fonts).
    pub input_extra: Vec<Pred>,
    /// NEAREST-FIRST: index 0 = cell immediately before the anchor.
    pub backtrack: Vec<Pred>,
    /// Index 0 = cell immediately after the last input cell.
    pub lookahead: Vec<Pred>,
    /// Empty = `ignore sub` guard: matches first and blocks.
    pub actions: Vec<Action>,
}

impl Rule {
    pub fn context_len(&self) -> usize {
        // Small counts only (validated <= MAX_CONTEXT at construction).
        self.backtrack.len() + 1 + self.input_extra.len() + self.lookahead.len()
    }

    pub fn validate(&self) -> Result<(), CompileError> {
        if self.context_len() > MAX_CONTEXT {
            return Err(CompileError::CapExceeded("context"));
        }
        Ok(())
    }

    /// Right reach: how far past the anchor this rule can look.
    pub fn right_reach(&self) -> usize {
        self.input_extra.len() + self.lookahead.len()
    }
}

/// One ReverseChainSingleSubst (GSUB type 8, Format1) subtable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReverseSubtable {
    pub input_coverage: Coverage,
    /// Logical-order backtrack: nearest-first to the left. Index 0
    /// matches the cell immediately before the input (not yet touched
    /// by this stage's right-to-left pass).
    pub backtrack_coverages: Vec<Coverage>,
    /// Logical-order lookahead: nearest-first to the right. Index 0
    /// matches the cell immediately after the input (already rewritten
    /// by this stage's right-to-left pass).
    pub lookahead_coverages: Vec<Coverage>,
    /// Output glyphs indexed by `input_coverage.index(input)`.
    pub substitutes: Vec<Gid>,
}

impl ReverseSubtable {
    pub fn context_len(&self) -> usize {
        1 + self.backtrack_coverages.len() + self.lookahead_coverages.len()
    }

    pub fn validate(&self) -> Result<(), CompileError> {
        if self.context_len() > MAX_CONTEXT {
            return Err(CompileError::CapExceeded("context"));
        }
        let population = usize::try_from(self.input_coverage.population())
            .map_err(|_| CompileError::ReadFonts("reverse coverage population overflow".into()))?;
        if population != self.substitutes.len() {
            return Err(CompileError::ReadFonts(
                "reverse substitute count mismatch".into(),
            ));
        }
        Ok(())
    }
}

/// Body of one GSUB lookup reachable from the enabled features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LookupBody {
    /// One substitution map per subtable, in subtable order. First
    /// subtable covering the glyph wins within this lookup.
    Single(Vec<Vec<(Gid, Gid)>>),
    /// Contextual (type 5) and chained contextual (type 6) unified:
    /// subtables in order, rules in order, first match wins. Type 5 is
    /// the same IR with empty backtrack/lookahead.
    Contextual(Vec<Vec<Rule>>),
    /// Reverse-chain single substitution (type 8, Format1): subtables in
    /// order, first subtable whose input coverage and context match wins.
    /// Processed as a full right-to-left stage pass.
    Reverse(Vec<ReverseSubtable>),
    /// Multiple/Alternate/Ligature subst: outside the per-cell path;
    /// routed to the oracle per-lookup (§3j).
    NonPerCell { raw_type: u16 },
    /// Extension lookup with no effective subtable: no-op skip (§3d).
    EmptyExtension,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lookup {
    pub index: u16,
    /// Raw lookupType as stored (7 = extension, already unwrapped into
    /// `body` by extraction via `subtables()`).
    pub raw_type: u16,
    /// Raw LookupFlag bits (RIGHT_TO_LEFT 0x01, IGNORE_BASE_GLYPHS 0x02,
    /// IGNORE_LIGATURES 0x04, IGNORE_MARKS 0x08, USE_MARK_FILTERING_SET
    /// 0x10, mark class in the high byte).
    pub flags: u16,
    pub body: LookupBody,
}

/// The owned program handed from extraction to compilation.
#[derive(Clone, Debug, Default)]
pub struct Program {
    pub num_glyphs: u32,
    /// ClassDefs referenced by `Pred::ClassEq`, by index.
    pub class_defs: Vec<ClassDefRanges>,
    /// All extracted (reachable-closure) lookups, by lookup index.
    /// `None` = not in the reachable closure / not extracted.
    pub lookups: Vec<Option<Lookup>>,
    /// Enabled-feature lookup indices, sorted ascending (stage order).
    pub feature_lookups: Vec<u16>,
    /// Glyph ids reachable from cmap (raw terminal input), sorted.
    /// Empty means "unknown" (no cmap): compilation then treats every
    /// quotient class as potentially raw. Used only to bound the
    /// pattern-state BFS alphabet; the runtime machine still accepts
    /// every class (non-cmap classes share the .notdef symbol).
    pub raw_glyphs: Vec<Gid>,
}

/// Glyphs one lookup can substitute (single maps), as a coverage.
pub fn single_input_coverage(body: &LookupBody) -> Coverage {
    match body {
        LookupBody::Single(subs) => {
            let mut pairs = Vec::new();
            for sub in subs {
                for &(i, _) in sub {
                    pairs.push((i, i));
                }
            }
            Coverage::from_ranges(pairs)
        }
        _ => Coverage::default(),
    }
}

/// Apply a single-subst lookup body to `g` (first covering subtable).
pub fn apply_single(body: &LookupBody, g: Gid) -> Option<Gid> {
    let LookupBody::Single(subs) = body else {
        return None;
    };
    for sub in subs {
        for &(i, o) in sub {
            if i == g {
                return Some(o);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_merges_ranges() {
        let cov = Coverage::from_ranges(vec![(5, 9), (3, 4), (20, 20), (8, 12)]);
        assert_eq!(cov.ranges, vec![(3, 12), (20, 20)]);
        assert!(cov.contains(3) && cov.contains(12) && cov.contains(20));
        assert!(!cov.contains(2) && !cov.contains(13));
        assert_eq!(cov.population(), 11);
    }

    #[test]
    fn class_zero_is_complement() {
        let defs = vec![ClassDefRanges {
            ranges: vec![(10, 12, 3), (20, 20, 1)],
        }];
        let zero = Pred::ClassEq { def: 0, class: 0 };
        assert!(zero.matches(&defs, 0));
        assert!(zero.matches(&defs, 999));
        assert!(!zero.matches(&defs, 11));
        assert!(Pred::ClassEq { def: 0, class: 3 }.matches(&defs, 11));
        assert!(!Pred::ClassEq { def: 0, class: 3 }.matches(&defs, 0));
    }

    #[test]
    fn reverse_subtable_validation_typed_errors() {
        let mut t = ReverseSubtable {
            input_coverage: Coverage::from_ranges(vec![(10, 10), (11, 11)]),
            backtrack_coverages: vec![],
            lookahead_coverages: vec![],
            substitutes: vec![100],
        };
        assert!(matches!(t.validate(), Err(CompileError::ReadFonts(_))));
        t.substitutes = vec![100, 101];
        assert_eq!(t.validate(), Ok(()));
        t.backtrack_coverages = vec![Coverage::singleton(1); MAX_CONTEXT];
        assert_eq!(t.validate(), Err(CompileError::CapExceeded("context")));
        // Coverage::index matches population order across merged ranges.
        let cov = Coverage::from_ranges(vec![(5, 7), (10, 10), (20, 21)]);
        assert_eq!(cov.population(), 6);
        assert_eq!(cov.index(5), Some(0));
        assert_eq!(cov.index(7), Some(2));
        assert_eq!(cov.index(10), Some(3));
        assert_eq!(cov.index(21), Some(5));
        assert_eq!(cov.index(22), None);
        assert_eq!(cov.index(9), None);
    }

    #[test]
    fn context_cap_enforced() {
        let bad = Rule {
            anchor: Pred::Cov(Coverage::singleton(1)),
            input_extra: vec![],
            backtrack: vec![Pred::Cov(Coverage::singleton(1)); 20],
            lookahead: vec![],
            actions: vec![],
        };
        assert_eq!(bad.validate(), Err(CompileError::CapExceeded("context")));
    }
}
