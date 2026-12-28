// SPDX-License-Identifier: Apache-2.0
//! Runtime Mealy table + `step()`.
//!
//! EXPERIMENTAL: machines built by `compile` are not certified
//! end-to-end equivalents of the resolver (see the
//! `flat_machine_equivalence_gate` test for characterized
//! divergences). The resolver in `crate::resolver` is authoritative.
//!
//! Zero allocation, no font types, no `read-fonts` dependency: this module
//! is independently fuzzable (SR-3). `step` is a single bounds-checked
//! table index — O(1) worst case, no hashing, no memoization.
//!
//! Alphabet: glyph-quotient class ids `0..n_classes`, plus `PAD_CLASS`
//! (`n_classes`) fed at row ends / breaks to flush the bounded lookahead
//! window held in the state. Lookahead lives in the state, never as a
//! step argument (A2).

use crate::CompileError;

/// Output sentinel meaning "emit the input glyph unchanged". Safe because
/// fonts with `num_glyphs > u16::MAX` are disabled (§3c), so no real gid
/// equals `u16::MAX` in a compiled machine... except `num_glyphs ==
/// 65536` is rejected and 65535 glyphs use gids `0..=65534`.
pub const IDENTITY_GID: u16 = u16::MAX;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Machine {
    /// Flat row-major transitions: index `state * alphabet + class`.
    next: Vec<u16>,
    /// Flat row-major outputs, same layout.
    out: Vec<u16>,
    /// Number of real alphabet symbols (excluding the pad column).
    /// For compact machines built by `compile`, symbols are minimized
    /// raw-symbol ids and `class_of` maps gid -> symbol id directly.
    n_classes: u16,
    n_states: u16,
    /// gid -> class/symbol table, length == num_glyphs (load-time
    /// array; the runtime caller does one index to feed `step`).
    class_of: Vec<u16>,
}

impl Machine {
    /// Build from flat tables. Validates shape and targets — invalid
    /// tables are a typed error, never a panic, never a silent clamp.
    pub fn new(
        next: Vec<u16>,
        out: Vec<u16>,
        n_classes: u16,
        class_of: Vec<u16>,
    ) -> Result<Machine, CompileError> {
        let alphabet = usize::from(n_classes) + 1; // + pad column
        if next.len() != out.len() {
            return Err(CompileError::InvalidTransition("next/out length mismatch"));
        }
        if alphabet == 0 || next.len() % alphabet != 0 {
            return Err(CompileError::InvalidTransition("table not rectangular"));
        }
        let n_states = next.len() / alphabet;
        if n_states == 0 || n_states > usize::from(u16::MAX) {
            return Err(CompileError::InvalidTransition("bad state count"));
        }
        let n_states_u16 = n_states as u16;
        for &t in &next {
            if t >= n_states_u16 {
                return Err(CompileError::InvalidTransition(
                    "transition target out of range",
                ));
            }
        }
        for &c in &class_of {
            if c >= n_classes {
                return Err(CompileError::InvalidTransition(
                    "class_of exceeds n_classes",
                ));
            }
        }
        Ok(Machine {
            next,
            out,
            n_classes,
            n_states: n_states_u16,
            class_of,
        })
    }

    /// One-state identity machine (used when nothing is compiled but the
    /// program is valid: every glyph passes through unchanged).
    pub fn identity(n_classes: u16, class_of: Vec<u16>) -> Result<Machine, CompileError> {
        let alphabet = usize::from(n_classes) + 1;
        Machine::new(
            vec![0; alphabet],
            vec![IDENTITY_GID; alphabet],
            n_classes,
            class_of,
        )
    }

    pub fn n_states(&self) -> u16 {
        self.n_states
    }

    pub fn n_classes(&self) -> u16 {
        self.n_classes
    }

    /// Total bytes of the flat tables (transitions + outputs +
    /// gid lookup), for size reporting/compaction checks.
    pub fn table_bytes(&self) -> usize {
        (self.next.len() + self.out.len() + self.class_of.len()) * core::mem::size_of::<u16>()
    }

    /// Alphabet symbol for padding at row end / break: flushes the
    /// delayed-output window (feed it `right_reach` times at row end).
    pub fn pad_class(&self) -> u16 {
        self.n_classes
    }

    pub fn initial_state(&self) -> u16 {
        0
    }

    /// Reset token for breaks / row boundaries (include WRAPLINE, A13).
    pub fn reset_state(&self) -> u16 {
        0
    }

    /// Map a raw glyph id to its quotient class. Out-of-range gids (the
    /// caller must never feed those; defense in depth) map to the pad
    /// class, and gids past the table cannot panic.
    pub fn class_of(&self, gid: u16) -> u16 {
        match self.class_of.get(usize::from(gid)) {
            Some(&c) => c,
            None => self.pad_class(),
        }
    }

    /// The hot path: `step(state, class) -> (variant_gid, next_state)`.
    /// `variant_gid == IDENTITY_GID` means "use the raw glyph". Unknown
    /// state/class combinations degrade to identity+reset instead of
    /// panicking (the caller owns state, but SR-1 forbids panics).
    #[inline]
    pub fn step(&self, state: u16, class: u16) -> (u16, u16) {
        let alphabet = usize::from(self.n_classes) + 1;
        let idx = usize::from(state)
            .checked_mul(alphabet)
            .and_then(|b| b.checked_add(usize::from(class)));
        let Some(idx) = idx else {
            return (IDENTITY_GID, 0);
        };
        let (Some(&o), Some(&n)) = (self.out.get(idx), self.next.get(idx)) else {
            return (IDENTITY_GID, 0);
        };
        (o, n)
    }

    /// Direct table accessors (testing / Phase 2 introspection).
    pub fn transition(&self, state: u16, class: u16) -> Option<(u16, u16)> {
        let alphabet = usize::from(self.n_classes) + 1;
        let idx = usize::from(state)
            .checked_mul(alphabet)?
            .checked_add(usize::from(class))?;
        Some((*self.out.get(idx)?, *self.next.get(idx)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CompileError;

    fn tiny() -> Machine {
        // 2 states, 1 class + pad. State0: class0 -> (identity, 1); pad -> (identity,0)
        // State1: class0 -> (42, 0); pad -> (43, 0)
        Machine::new(
            vec![1, 0, 0, 0],
            vec![IDENTITY_GID, IDENTITY_GID, 42, 43],
            1,
            vec![0, 0],
        )
        .unwrap()
    }

    #[test]
    fn step_is_table_lookup() {
        let m = tiny();
        assert_eq!(m.step(0, 0), (IDENTITY_GID, 1));
        assert_eq!(m.step(1, 0), (42, 0));
        assert_eq!(m.step(1, m.pad_class()), (43, 0));
        // Out-of-range inputs degrade, never panic.
        assert_eq!(m.step(99, 0), (IDENTITY_GID, 0));
        assert_eq!(m.step(0, 99), (IDENTITY_GID, 0));
    }

    #[test]
    fn rejects_invalid_transitions() {
        // Target beyond state count.
        assert_eq!(
            Machine::new(vec![5, 0], vec![1, 1], 1, vec![0]),
            Err(CompileError::InvalidTransition(
                "transition target out of range"
            ))
        );
        // Non-rectangular.
        assert!(matches!(
            Machine::new(vec![0], vec![1, 2], 1, vec![0]),
            Err(CompileError::InvalidTransition(_))
        ));
        // class_of beyond n_classes.
        assert!(matches!(
            Machine::new(vec![0, 0], vec![1, 1], 1, vec![7]),
            Err(CompileError::InvalidTransition(_))
        ));
        // Empty table.
        assert!(matches!(
            Machine::new(vec![], vec![], 1, vec![0]),
            Err(CompileError::InvalidTransition("bad state count"))
        ));
    }

    #[test]
    fn gid_class_mapping_safe() {
        let m = tiny();
        assert_eq!(m.class_of(0), 0);
        assert_eq!(m.class_of(12345), m.pad_class());
    }
}
