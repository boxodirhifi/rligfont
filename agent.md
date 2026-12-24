# agent.md — session state & next steps

Companion to `endgoal.txt` (canonical spec, v3.3). Read that first for
architecture, security requirements, and rejected paths. This file tracks
only: where we are, what's verified, and what to do next.

## Project
Terminal ligature transducer: compile a font's OpenType GSUB into a minimized
Mealy transducer at load; resolve per-cell glyph alternates at draw time with
an O(1) step. No hot-path shaper, no grid rewrite. Target: Alacritty.
Standalone Rust crate first; integration later.

## Current state — 2026-12-24 (Phase 1c)
- Phase 1 COMPLETE: all modules built (`extract`/`ir`/`dag`/`classes`/
  `moore`/`compile`/`machine`/`lib`), 40 tests passing, zero warnings.
- Files: `endgoal.txt` (v3.3), `agent.md`, `Cargo.toml`, `src/*.rs`,
  `examples/probe.rs` (Phase 0 section + compiled-model section).
- `read-fonts = "=0.47.0"` pinned. No other deps (smallvec/arraydeque
  turned out unnecessary). No git repo yet.
- Phase 1b: pattern-state builder10 in compile.rs (combined-pattern
  AC subset over raw stream + harvest queue + decision frontier +
  cap-driven reach-retry routing). ALL corpus fonts reach
  Tier::Transducer under cap (regression test
  compile::tests::corpus_fonts_reach_transducer). Upstream fonts in
  ~/.local/share/fonts/upstream/: FiraCode 6.2, JetBrainsMono 2.304,
  Monaspace Neon 1.400, Iosevka 34.9.2 (TTC carved to TTF).
  Lookup 260 (multiple) exists in UPSTREAM Fira too — not an NF
  patcher artifact (GSUB identical; only num_glyphs differs).
  Deviations: backtrack matched over raw stream (not post-substitution
  effective stream — bt-alternate self-feed patterns are trie-resident
  but unreachable from raw input); high-reach lookups routed Oracle by
  retry cap when needed; seq>0 / anchor-unreachable / non-constant
  record outputs routed Oracle per-lookup. Tooling: fmt/clippy/test/
  audit/deny/miri green (justfile added); udeps not run (install
  aborted by user) — dependency tree is read-fonts only by inspection.
- Synthetic-font fixture builder lives in extract.rs tests (13 tests:
  every ISO reject arm, type-7 unwrap accept/reject, malformed offset,
  all accepted formats). IR-level tests cover caps, fuel, call cycle,
  non-per-cell routing, guard backtrack ordering, self-feed data-flow,
  deep iterative Tarjan (65k chain).

## Verified facts (Phase 0, against the pinned crate)
- read-fonts 0.47.0, published 2026-11-10, MSRV 1.85. Toolchain 1.100.1.
- font-types 0.12.7 transitive only, via `read_fonts::types`
  (lib.rs:101). NOT version-locked to read-fonts. Never a direct dep.
- SingleSubst Format1-4; ChainedSequenceContext Format1-5;
  SequenceContext Format1-6; CoverageTable/ClassDef Format1-4.
  Higher formats = ISO/IEC 14496-22:2026 24-bit/Offset32, unconditional.
- GlyphId = u32; GlyphId16 = u16; GlyphId24 exists.
- lookup_list() -> Result<SelectedLookupList> (Original | Extended).
- SubstitutionSubtables has EmptyExtension; subtables() auto-unwraps type 7.
- gsub()/maxp()/gdef() -> Result, not Option. selected_maxp() exists.
- Format3 accessors: backtrack_coverages / input_coverages /
  lookahead_coverages / seq_lookup_records. Formats 1/2 expose rule sets only.

## Probe results
- FiraCodeNerdFontMono: 12402 glyphs, 403 lookups,
  raw {1:268, 2:1, 3:1, 4:4, 6:129}, ChainContext {1:90, 2:11, 3:207},
  SingleSubst {1:119, 2:149}, calt = 101 lookups. liga/clig/rlig absent
  from that LangSys.
- CascadiaCodeNF: 304 lookups, ChainContext {1:95, 2:1, 3:203},
  SequenceContext {3:3}. Type 5 IS present.
- DroidSansFallbackFull: raw {7:1} -> single:1. Auto-unwrap proven.
- No installed font uses raw type 7 in calt or ISO formats. Reject arms
  are UNTESTED.

## CORRECTIONS TO THE SPEC AUTHOR (do not "fix" these back)
Earlier spec revisions asserted two things that Phase 0 disproved. They are
corrected in endgoal.txt v3.3 §1b/§3b. Do not revert them:
1. "SingleSubst Format3/4 was a hallucination" — WRONG. The crate exposes
   Format1-4. The author reasoned from the Microsoft OT spec; read-fonts
   generates from ISO/IEC 14496-22:2026. The DECISION (accept 1|2 only)
   stands; the RATIONALE changed to a capability boundary (24-bit GIDs
   exceed Gid=u16).
2. "read-fonts and font-types are versioned together, so 0.12 is wrong" —
   WRONG. font-types 0.12.7 pairs with read-fonts 0.47.0. The ADVICE
   (use read_fonts::types, no direct dep) was right; the reason was not.

## Decided (do not re-litigate — see endgoal.txt §2, §9)
- Mealy transducer, lookahead folded into state.
- Font is source of truth; harfrust is a cold-miss oracle only.
- Extend crossfont; never replace it or mix rasterizers.
- Reset state at every visual row boundary incl. WRAPLINE.
- Backtrack stored NEAREST-FIRST, as-is. DO NOT REVERSE.
- Type 5 SequenceContext formats 1-3 are IN SCOPE (Cascadia).
- Security first-class: compiler = DoS boundary, rasterizer = RCE boundary.
  Caps + fuel + iterative graphs + fuzz gate. Default OFF until gate passes.

## NEXT ACTION — Phase 2
1. Pattern-state machine construction in compile.rs (replace/augment the
   window BFS): states = rule-match progress (AC-style) over the effective
   stream + pending-anchor queue summaries, so Fira/Cascadia fit under
   MAX_STATES. Until then both installed fonts compile to Tier::Oracle.
2. crossfont FFI patch (get_glyph_by_index + cache-key enum) per §5.
3. Alacritty resolved-cell iterator adapter (ring buffer, break mask).
Decisions already locked in Phase 1 (do not re-litigate):
- Seeds = calt/liga/clig/rlig + required feature (ccmp excluded: it would
  rewrite base glyphs the terminal must render).
- IGNORE_MARKS / USE_MARK_FILTERING_SET compile as identity on the
  mark-free base stream; RTL / IGNORE_BASE / IGNORE_LIGATURES route Oracle.
- Nested contextual records route the referencing lookup to Oracle.
- Fuel is charged per rule/record/glyph/transition/refinement-state
  (op abstraction), covering extraction + quotient + Moore + BFS.

## Open questions
- Upstream (unpatched) font corpus needed; installed fonts are NF-patched.
- Are Cascadia's 3 SequenceContext subtables reachable from calt/rlig?
- WRAPLINE reset vs carry: validate visually against Kitty.
- crossfont GlyphKey/Rasterize shape (Phase 2).

## Changelog
- 2026-12-21: project created; endgoal.txt v3.2 + security written.
- 2026-12-21: Phase 0 complete. read-fonts pinned =0.47.0. Probe run on three
  fonts. Two spec-author errors corrected. endgoal.txt bumped to v3.3.
  Next: Phase 1.
- 2026-12-21: Phase 1 complete. Compiler modules + 40 tests + probe compiled
  -model section. Fira/Cascadia -> Tier::Oracle (window product > MAX_STATES;
  95/197 classes, radii 3+4); Droid -> Disabled (no calt/liga/clig/rlig).
  Next: Phase 2 (pattern-state construction, then crossfont).
- 2026-12-22: Phase 1b pattern-state (raw-backtrack deviation, since reverted).
- 2026-12-24: Phase 1c: Apache-2.0 licensing, repo hygiene (squash to one
  commit on main), effective-stream backtrack restored (builder11: padded
  raw AC over anchor+right + backtrack-AC summary over effective stream),
  guard-preserving cap policy (no reach-retry routing), harfrust
  differential gate (26 divergences: Fira/JetBrains/Cascadia at Oracle tier
  over state cap, Monaspace 1 string, Iosevka 22 strings — gate NOT met;
  exact-semantics BFS enumeration exceeds cap at depth 4 in all builders
  tried, subsets alone 12.6k for Fira).
