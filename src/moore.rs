// SPDX-License-Identifier: Apache-2.0
//! Moore-style fixed-point partition refinement (ENDGOAL §3k, A3).
//!
//! Signature of a state = (output row, successor block per input class).
//! Iterate to stable. Fuel is charged per state per round (§3l) and the
//! block count is hard-capped at `max_states`.
//!
//! Tables are flat row-major: `next[state * alphabet + class]`, likewise
//! `out`. Callers pass the already-validated shape; this function still
//! validates defensively (SR-1: no panics on bad tables).

use std::collections::BTreeMap;

use crate::{CompileError, Fuel, MAX_STATES};

/// (minimized transitions, minimized outputs, old-state -> new-state map).
pub type MinimizeResult = (Vec<u16>, Vec<u16>, Vec<u16>);

/// Minimize a Mealy table. Returns (min_next, min_out, old_to_new).
pub fn minimize(
    next: &[u16],
    out: &[u16],
    alphabet: usize,
    max_states: usize,
    fuel: &mut Fuel,
) -> Result<MinimizeResult, CompileError> {
    if alphabet == 0 || next.len() != out.len() || next.len() % alphabet != 0 {
        return Err(CompileError::InvalidTransition("shape"));
    }
    let n = next.len() / alphabet;
    if n == 0 {
        return Err(CompileError::InvalidTransition("empty"));
    }
    if n > usize::from(u16::MAX) {
        return Err(CompileError::InvalidTransition("too many states"));
    }
    for &t in next {
        if usize::from(t) >= n {
            return Err(CompileError::InvalidTransition("target out of range"));
        }
    }
    let cap = max_states.clamp(1, MAX_STATES);

    // Initial partition by output row alone.
    let mut block_of: Vec<u16> = vec![0; n];
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    {
        let mut map: BTreeMap<Vec<u16>, usize> = BTreeMap::new();
        for s in 0..n {
            fuel.spend(alphabet as u64)?;
            let row = &out[s * alphabet..(s + 1) * alphabet];
            let id = *map.entry(row.to_vec()).or_insert_with(|| {
                blocks.push(Vec::new());
                blocks.len() - 1
            });
            block_of[s] = id as u16;
            blocks[id].push(s);
        }
    }

    loop {
        // Signature key: output row ids are already encoded by the
        // current block (blocks are output-homogeneous by induction),
        // so the successor-block vector refines them further.
        let mut sig_map: BTreeMap<Vec<u16>, Vec<usize>> = BTreeMap::new();
        let mut new_blocks: Vec<Vec<usize>> = Vec::new();
        let mut changed = false;
        for (bid, members) in blocks.iter().enumerate() {
            let mut local: BTreeMap<Vec<u16>, Vec<usize>> = BTreeMap::new();
            for &s in members {
                fuel.spend(alphabet as u64)?;
                let mut sig: Vec<u16> = Vec::with_capacity(alphabet);
                for c in 0..alphabet {
                    sig.push(block_of[usize::from(next[s * alphabet + c])]);
                }
                local.entry(sig).or_default().push(s);
            }
            if local.len() > 1 {
                changed = true;
            }
            for (_sig, group) in local {
                let id = new_blocks.len();
                for &s in &group {
                    block_of[s] = id as u16;
                }
                new_blocks.push(group);
                let _ = bid;
            }
            if new_blocks.len() > cap {
                return Err(CompileError::StatesExceeded);
            }
        }
        let _ = &mut sig_map;
        blocks = new_blocks;
        // Sort by smallest member and remap unconditionally: the block
        // containing old state 0 must become new state 0 (callers treat
        // new state 0 as the initial state).
        blocks.sort_by_key(|g| g.first().copied().unwrap_or(usize::MAX));
        for (id, g) in blocks.iter().enumerate() {
            for &s in g {
                block_of[s] = id as u16;
            }
        }
        if !changed {
            break;
        }
    }

    let m = blocks.len();
    let mut min_next = vec![0u16; m * alphabet];
    let mut min_out = vec![0u16; m * alphabet];
    for (id, g) in blocks.iter().enumerate() {
        let rep = g[0]; // groups are never empty by construction
        for c in 0..alphabet {
            min_next[id * alphabet + c] = block_of[usize::from(next[rep * alphabet + c])];
            min_out[id * alphabet + c] = out[rep * alphabet + c];
        }
    }
    Ok((min_next, min_out, block_of))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::COMPILE_FUEL;

    fn run(
        next: &[u16],
        out: &[u16],
        alpha: usize,
        cap: usize,
    ) -> Result<MinimizeResult, CompileError> {
        minimize(next, out, alpha, cap, &mut Fuel::new(COMPILE_FUEL))
    }

    #[test]
    fn merges_equivalent_states() {
        // 3 states, alphabet 2. States 1 and 2 are identical twins.
        // s0: -a->s1(out 10), -b->s2(out 20)
        // s1: -a->s1(out 30), -b->s1(out 40)
        // s2: -a->s2(out 30), -b->s2(out 40)
        let next = vec![1, 2, 1, 1, 2, 2];
        let out = vec![10, 20, 30, 40, 30, 40];
        let (mn, mo, map) = run(&next, &out, 2, 4096).unwrap();
        assert_eq!(map[1], map[2], "twins must merge");
        assert_eq!(mn.len() / 2, 2, "3 states minimize to 2");
        assert_eq!(mo, vec![10, 20, 30, 40]);
        assert_eq!(mn, vec![map[1], map[1], map[1], map[1]]);
    }

    #[test]
    fn preserves_distinct_outputs() {
        // States 1 and 2 differ only in output on class 1: must not merge.
        let next = vec![1, 2, 1, 1, 2, 2];
        let out = vec![10, 20, 30, 40, 30, 99];
        let (_mn, mo, map) = run(&next, &out, 2, 4096).unwrap();
        assert_ne!(map[1], map[2]);
        assert!(mo.contains(&99));
    }

    #[test]
    fn distinguishes_by_successor_outputs() {
        // s1 and s2 have same outputs but go to different-output states.
        // s0 -> s1/s2; s1 ->(a) s3(out 7); s2 ->(a) s4(out 8); s3,s4 absorbing distinct.
        let next = vec![1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5];
        let out = vec![0, 0, 1, 1, 1, 1, 7, 7, 8, 8, 9, 9];
        let (_mn, _mo, map) = run(&next, &out, 2, 4096).unwrap();
        assert_ne!(map[1], map[2], "successor-output difference must split");
        assert_ne!(map[3], map[4]);
    }

    #[test]
    fn honors_state_cap() {
        // 4 pairwise-distinct states, cap 2 -> StatesExceeded.
        let next = vec![0, 1, 2, 3];
        let out = vec![10, 20, 30, 40];
        assert_eq!(run(&next, &out, 1, 2), Err(CompileError::StatesExceeded));
    }

    #[test]
    fn rejects_invalid_transitions() {
        assert_eq!(
            run(&[0, 9], &[1, 2], 2, 4096),
            Err(CompileError::InvalidTransition("target out of range"))
        );
        assert!(matches!(
            run(&[0], &[1, 2], 2, 4096),
            Err(CompileError::InvalidTransition(_))
        ));
        assert!(matches!(
            run(&[], &[], 2, 4096),
            Err(CompileError::InvalidTransition(_))
        ));
        assert!(matches!(
            run(&[0], &[1], 0, 4096),
            Err(CompileError::InvalidTransition(_))
        ));
    }

    #[test]
    fn fuel_exhaustion_is_typed() {
        let next = vec![1, 2, 1, 1, 2, 2];
        let out = vec![10, 20, 30, 40, 30, 40];
        let mut fuel = Fuel::new(0);
        assert_eq!(
            minimize(&next, &out, 2, 4096, &mut fuel),
            Err(CompileError::FuelExhausted)
        );
    }

    #[test]
    fn initial_state_stays_zero() {
        let next = vec![1, 2, 1, 1, 2, 2];
        let out = vec![10, 20, 30, 40, 30, 40];
        let (_mn, _mo, map) = run(&next, &out, 2, 4096).unwrap();
        assert_eq!(map[0], 0);
    }
}
