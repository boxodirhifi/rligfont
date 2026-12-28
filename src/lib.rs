// SPDX-License-Identifier: Apache-2.0
//! Terminal ligature transducer: compile a font's OpenType GSUB into a
//! minimized Mealy transducer for per-cell glyph-alternate resolution.
//!
//! Phase 1 (see `ENDGOAL.txt` §10): standalone compiler crate, no terminal
//! dependency. Entry points: [`compile_font`] (font bytes) and
//! [`compile_program`] (owned IR, used by tests and later phases).
//!
//! Security model: fonts are untrusted input. Caps and a deterministic fuel
//! counter (ENDGOAL §7 SR-1/SR-2) bound allocation and work; malformed or
//! unsupported constructs yield typed [`CompileError`]s, never panics.

pub mod classes;
pub mod compile;
pub mod dag;
pub mod extract;
pub mod ir;
pub mod machine;
pub mod moore;
pub mod resolver;

/// Pre-rewrite resolver kept test-only as the equivalence reference.
#[cfg(test)]
pub(crate) mod resolver_old;

pub use compile::{
    CompileOptions, CompiledModel, ModelStats, OracleRoute, compile_font,
    compile_font_with_options, compile_program, compile_program_with_options,
};
pub use machine::Machine;
pub use resolver::{ResolveStats, ResolverScratch, RowResolver};

/// Resource budgets (ENDGOAL §7 SR-2). Checked BEFORE allocating.
pub const MAX_LOOKUPS: usize = 4096;
pub const MAX_RULES: usize = 16384;
pub const MAX_STATES: usize = 4096;
pub const MAX_CLASSES: usize = 1024;
pub const MAX_CLOSURE: usize = 2048;
pub const MAX_CONTEXT: usize = 16;
pub const COMPILE_FUEL: u64 = 5_000_000;

/// Compilation outcome tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// A minimized Mealy transducer is available in [`CompiledModel::machine`].
    Transducer,
    /// The font needs the gated cold-miss oracle (harfrust, Phase 5) for at
    /// least part of its GSUB; no safe per-cell machine covers everything.
    Oracle,
    /// Compilation was aborted (fuel/caps/too many glyphs); render plainly
    /// via cmap. Never the oracle (SR-2).
    Disabled,
}

/// Deterministic operation counter (not wall-clock, SR-2/§3l).
#[derive(Clone, Copy, Debug)]
pub struct Fuel {
    pub remaining: u64,
}

impl Fuel {
    pub fn new(total: u64) -> Self {
        Fuel { remaining: total }
    }

    /// Charge `n` operations; typed error on exhaustion.
    pub fn spend(&mut self, n: u64) -> Result<(), CompileError> {
        if n > self.remaining {
            return Err(CompileError::FuelExhausted);
        }
        self.remaining -= n;
        Ok(())
    }
}

/// Typed compilation failures. Resource exhaustion is reported here at the
/// phase level and mapped by [`compile_font`] to a [`Tier::Disabled`] /
/// [`Tier::Oracle`] model where the spec requires degradation instead of a
/// hard error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// The pinned read-fonts parser rejected the bytes (malformed offsets,
    /// truncated tables, invalid format word, ...).
    ReadFonts(String),
    /// A subtable format outside the accepted capability boundary
    /// (Single 1|2, ReverseChain 1, Chain/Sequence 1|2|3, Coverage/ClassDef 1|2).
    UnsupportedFormat {
        what: &'static str,
        format: u16,
        lookup: u16,
    },
    /// `selected_maxp().num_glyphs() > u16::MAX`: Gid=u16 cannot represent
    /// this font; ligatures are disabled (never truncated, §3c).
    TooManyGlyphs(u32),
    /// No GSUB table, no Latin script/LangSys, or no enabled ligature
    /// features: nothing to compile.
    NoEnabledFeatures,
    /// A §7 SR-2 cap was exceeded (`what` names it, e.g. "lookups").
    CapExceeded(&'static str),
    /// Deterministic fuel exhausted (SR-2).
    FuelExhausted,
    /// Moore/BFS state count would exceed `MAX_STATES`.
    StatesExceeded,
    /// Glyph quotient would exceed `MAX_CLASSES`.
    ClassesExceeded,
    /// Invalid transition table handed to the minimizer/machine builder.
    InvalidTransition(&'static str),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::ReadFonts(m) => write!(f, "read-fonts error: {m}"),
            CompileError::UnsupportedFormat {
                what,
                format,
                lookup,
            } => write!(f, "unsupported {what} format {format} in lookup {lookup}"),
            CompileError::TooManyGlyphs(n) => {
                write!(
                    f,
                    "num_glyphs {n} exceeds u16 glyph range; ligatures disabled"
                )
            }
            CompileError::NoEnabledFeatures => write!(f, "no enabled GSUB features to compile"),
            CompileError::CapExceeded(what) => write!(f, "cap exceeded: {what}"),
            CompileError::FuelExhausted => write!(f, "compile fuel exhausted"),
            CompileError::StatesExceeded => write!(f, "state cap exceeded (MAX_STATES)"),
            CompileError::ClassesExceeded => write!(f, "class cap exceeded (MAX_CLASSES)"),
            CompileError::InvalidTransition(m) => write!(f, "invalid transition table: {m}"),
        }
    }
}

impl std::error::Error for CompileError {}
