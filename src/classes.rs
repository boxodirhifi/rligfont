// SPDX-License-Identifier: Apache-2.0
//! Glyph quotient (ENDGOAL §3k): partition glyphs by their full
//! behavioral signature — membership in every predicate used by the
//! compiled program, plus the output of every single-subst lookup on
//! that glyph. Glyphs with different outputs stay distinct.
//!
//! Identity matters: a glyph no single maps produces itself, so its
//! signature encodes `None` (identity) rather than its own id — all such
//! glyphs with equal predicates share one class whose machine output is
//! the identity sentinel (see `machine::IDENTITY_GID`).
//!
//! Keys are font-derived, so the map is a `BTreeMap` (SR-6: no FxHash).

use std::collections::BTreeMap;

use crate::ir::{Gid, LookupBody, Pred, Program};
use crate::machine::IDENTITY_GID;
use crate::{CompileError, Fuel};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quotient {
    pub n_classes: u16,
    /// Representative glyph per class.
    pub reps: Vec<Gid>,
    /// gid -> class for every gid in `0..num_glyphs`.
    pub class_of: Vec<u16>,
}

/// All predicates whose membership can influence matching, in a stable
/// order (lookup order, then subtable, then rule, then position:
/// anchor, input_extra, backtrack, lookahead).
pub fn collect_predicates(program: &Program, compiled: &[bool]) -> Vec<Pred> {
    let mut preds: Vec<Pred> = Vec::new();
    for (i, slot) in program.lookups.iter().enumerate() {
        if !compiled.get(i).copied().unwrap_or(false) {
            continue;
        }
        let Some(l) = slot else { continue };
        if let LookupBody::Contextual(subs) = &l.body {
            for sub in subs {
                for rule in sub {
                    preds.push(rule.anchor.clone());
                    for p in &rule.input_extra {
                        preds.push(p.clone());
                    }
                    for p in &rule.backtrack {
                        preds.push(p.clone());
                    }
                    for p in &rule.lookahead {
                        preds.push(p.clone());
                    }
                }
            }
        }
    }
    preds
}

/// Single-subst bodies (in lookup order) whose outputs form part of the
/// signature.
pub fn single_bodies<'a>(program: &'a Program, compiled: &[bool]) -> Vec<&'a LookupBody> {
    let mut out = Vec::new();
    for (i, slot) in program.lookups.iter().enumerate() {
        if !compiled.get(i).copied().unwrap_or(false) {
            continue;
        }
        if let Some(l) = slot {
            if matches!(l.body, LookupBody::Single(_)) {
                out.push(&l.body);
            }
        }
    }
    out
}

/// Glyphs that appear (by value) in any predicate range, class-def
/// nonzero range, or single map. Everything else shares the "other"
/// signature — this is how class-0 complements stay unmaterialized:
/// complement glyphs are simply not enumerated individually.
pub fn relevant_glyphs(
    program: &Program,
    compiled: &[bool],
    max_relevant: usize,
    fuel: &mut Fuel,
) -> Result<Vec<Gid>, CompileError> {
    let mut set: std::collections::BTreeSet<Gid> = std::collections::BTreeSet::new();
    fn add_range(
        s: Gid,
        e: Gid,
        set: &mut std::collections::BTreeSet<Gid>,
        max_relevant: usize,
        fuel: &mut Fuel,
    ) -> Result<(), CompileError> {
        // Expansion is capped by the caller-visible budget: a coverage
        // claiming 65535 glyphs charges fuel per glyph and aborts past
        // max_relevant instead of allocating unboundedly (SR-2).
        let count = u64::from(e) - u64::from(s) + 1;
        fuel.spend(count)?;
        if set.len() + count as usize > max_relevant {
            return Err(CompileError::CapExceeded("relevant glyphs"));
        }
        for g in u32::from(s)..=u32::from(e) {
            set.insert(g as Gid);
        }
        Ok(())
    }
    fn add_cov(
        cov: &crate::ir::Coverage,
        set: &mut std::collections::BTreeSet<Gid>,
        max_relevant: usize,
        fuel: &mut Fuel,
    ) -> Result<(), CompileError> {
        for &(s, e) in &cov.ranges {
            add_range(s, e, set, max_relevant, fuel)?;
        }
        Ok(())
    }
    fn add_pred(
        pred: &Pred,
        program: &Program,
        set: &mut std::collections::BTreeSet<Gid>,
        max_relevant: usize,
        fuel: &mut Fuel,
    ) -> Result<(), CompileError> {
        match pred {
            Pred::Cov(cov) => add_cov(cov, set, max_relevant, fuel),
            Pred::ClassEq { def, class } => {
                // Enumerate only glyphs the def lists with a nonzero
                // class. For class==0 those are exactly the glyphs the
                // complement EXCLUDES — they still need signatures.
                match program.class_defs.get(*def) {
                    Some(d) => {
                        for &(s, e, _c) in &d.ranges {
                            add_range(s, e, set, max_relevant, fuel)?;
                        }
                        if *class != 0 {
                            fuel.spend(1)?;
                        }
                        Ok(())
                    }
                    None => Ok(()),
                }
            }
        }
    }

    for (i, slot) in program.lookups.iter().enumerate() {
        if !compiled.get(i).copied().unwrap_or(false) {
            continue;
        }
        let Some(l) = slot else { continue };
        match &l.body {
            LookupBody::Single(subs) => {
                for sub in subs {
                    for &(inp, outp) in sub {
                        fuel.spend(2)?;
                        set.insert(inp);
                        set.insert(outp);
                    }
                }
            }
            LookupBody::Contextual(subs) => {
                for sub in subs {
                    for rule in sub {
                        add_pred(&rule.anchor, program, &mut set, max_relevant, fuel)?;
                        for p in &rule.input_extra {
                            add_pred(p, program, &mut set, max_relevant, fuel)?;
                        }
                        for p in &rule.backtrack {
                            add_pred(p, program, &mut set, max_relevant, fuel)?;
                        }
                        for p in &rule.lookahead {
                            add_pred(p, program, &mut set, max_relevant, fuel)?;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(set.into_iter().collect())
}

fn signature(
    g: Gid,
    preds: &[Pred],
    defs: &[crate::ir::ClassDefRanges],
    singles: &[&LookupBody],
) -> Vec<u16> {
    let mut sig: Vec<u16> = Vec::with_capacity(preds.len() + singles.len());
    for p in preds {
        sig.push(u16::from(p.matches(defs, g)));
    }
    for body in singles {
        sig.push(crate::ir::apply_single(body, g).unwrap_or(IDENTITY_GID));
    }
    sig
}

/// Build the quotient. `max_classes` is enforced before returning
/// `ClassesExceeded`; fuel is charged per glyph signature.
pub fn quotient(
    program: &Program,
    compiled: &[bool],
    max_relevant: usize,
    max_classes: usize,
    fuel: &mut Fuel,
) -> Result<Quotient, CompileError> {
    let preds = collect_predicates(program, compiled);
    let singles = single_bodies(program, compiled);
    let relevant = relevant_glyphs(program, compiled, max_relevant, fuel)?;

    let mut map: BTreeMap<Vec<u16>, u16> = BTreeMap::new();
    let mut reps: Vec<Gid> = Vec::new();
    let mut class_of_gid: BTreeMap<Gid, u16> = BTreeMap::new();

    let mut intern = |g: Gid,
                      map: &mut BTreeMap<Vec<u16>, u16>,
                      reps: &mut Vec<Gid>|
     -> Result<u16, CompileError> {
        fuel.spend(1)?;
        let sig = signature(g, &preds, &program.class_defs, &singles);
        let next = reps.len();
        let id = *map.entry(sig).or_insert_with(|| {
            reps.push(g);
            next as u16
        });
        if reps.len() > max_classes {
            return Err(CompileError::ClassesExceeded);
        }
        Ok(id)
    };

    for &g in &relevant {
        let id = intern(g, &mut map, &mut reps)?;
        class_of_gid.insert(g, id);
    }

    // "Other" class for glyphs never mentioned: signature of the first
    // unmentioned glyph (in practice: class-0 complements true, every
    // listed predicate false, identity everywhere).
    let mut other: Option<u16> = None;
    let n = program.num_glyphs.min(u32::from(u16::MAX) + 1);
    let mut g: u32 = 0;
    while g < n {
        let gid = g as Gid;
        if !class_of_gid.contains_key(&gid) {
            let id = intern(gid, &mut map, &mut reps)?;
            other = Some(id);
            break;
        }
        g += 1;
    }

    let mut class_of: Vec<u16> = vec![0; program.num_glyphs as usize];
    let fallback = other.unwrap_or(0);
    for slot in class_of.iter_mut() {
        *slot = fallback;
    }
    for (&gid, &cls) in &class_of_gid {
        if let Some(slot) = class_of.get_mut(usize::from(gid)) {
            *slot = cls;
        }
    }

    Ok(Quotient {
        n_classes: reps.len() as u16,
        reps,
        class_of,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::COMPILE_FUEL;
    use crate::ir::{Coverage, Lookup, LookupBody, Rule};

    fn prog_with_single_and_rule() -> Program {
        // Lookup0: single {10->100, 11->101}
        // Lookup1: contextual guard: anchor 10, backtrack [11]
        let mut p = Program {
            num_glyphs: 200,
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
                    anchor: Pred::Cov(Coverage::singleton(10)),
                    input_extra: vec![],
                    backtrack: vec![Pred::Cov(Coverage::singleton(11))],
                    lookahead: vec![],
                    actions: vec![],
                }]]),
            }),
        ];
        p
    }

    #[test]
    fn different_outputs_stay_distinct() {
        let p = prog_with_single_and_rule();
        let q = quotient(&p, &[true, true], 1024, 1024, &mut Fuel::new(COMPILE_FUEL)).unwrap();
        assert_ne!(
            q.class_of[10], q.class_of[11],
            "10,11 map to different outputs"
        );
        assert_ne!(
            q.class_of[10], q.class_of[100],
            "input vs output glyphs differ"
        );
    }

    #[test]
    fn equivalent_glyphs_merge() {
        let p = prog_with_single_and_rule();
        let q = quotient(&p, &[true, true], 1024, 1024, &mut Fuel::new(COMPILE_FUEL)).unwrap();
        // 50 and 60: unmentioned glyphs -> one "other" class.
        assert_eq!(q.class_of[50], q.class_of[60]);
        // Unmentioned classes get identity behavior in the machine.
        let sig_glyph = q.reps[usize::from(q.class_of[50])];
        assert!(sig_glyph == 50 || sig_glyph >= 12);
    }

    #[test]
    fn class_cap_enforced() {
        let p = prog_with_single_and_rule();
        assert_eq!(
            quotient(&p, &[true, true], 1024, 1, &mut Fuel::new(COMPILE_FUEL)),
            Err(CompileError::ClassesExceeded)
        );
    }

    #[test]
    fn complement_not_materialized_but_distinguished() {
        // ClassDef: glyphs 10,11 in class 1; a rule uses class==0.
        let mut p = Program {
            num_glyphs: 200,
            class_defs: vec![crate::ir::ClassDefRanges {
                ranges: vec![(10, 11, 1)],
            }],
            ..Default::default()
        };
        p.lookups = vec![Some(Lookup {
            index: 0,
            raw_type: 6,
            flags: 0,
            body: LookupBody::Contextual(vec![vec![Rule {
                anchor: Pred::ClassEq { def: 0, class: 0 },
                input_extra: vec![],
                backtrack: vec![],
                lookahead: vec![],
                actions: vec![],
            }]]),
        })];
        let q = quotient(&p, &[true], 1024, 1024, &mut Fuel::new(COMPILE_FUEL)).unwrap();
        assert_ne!(
            q.class_of[10], q.class_of[50],
            "listed vs complement class differ"
        );
        assert_eq!(
            q.class_of[50], q.class_of[60],
            "two complement glyphs merge"
        );
    }
}
