# agent.md — session state & next steps

Companion to `endgoal.txt` (canonical spec, v3.3). Read that first for
architecture, security requirements, and rejected paths. This file tracks
only: where we are, what's verified, and what to do next.

## Project
Terminal ligature transducer: compile a font's OpenType GSUB into a minimized
Mealy transducer at load; resolve per-cell glyph alternates at draw time with
an O(1) step. No hot-path shaper, no grid rewrite. Target: Alacritty.
Standalone Rust crate first; integration later.

## Current state — 2026-12-28 (Phase 1c rewritten resolver inner loop)
- Phase 1 COMPLETE: all modules built (`extract`/`ir`/`dag`/`classes`/
  `moore`/`compile`/`machine`/`resolver`/`lib`), 51 tests passing, zero
  warnings. Files: `ENDGOAL.txt` (v3.3), `agent.md`, `Cargo.toml`,
  `src/*.rs`, `examples/probe.rs`, `examples/bench.rs`.
- Resolver: accepted per-stage two-pass representation kept. `prev` = stage
  k-1 output; per-stage plan prefilter input coverage over `prev`; per-stage
  AC harvest over `prev` (own + nested contextual rules); copy `prev` to
  `cur`; contextual stages walk left-to-right with per-stage hist over
  `cur[0..i]`, first-match-wins, empty-action guards block, deferred writes
  directly into `cur[i+seq]`, advance hist with `cur[i]`; swap buffers.
  Breaks reset hist/skip and discard cross-break deferred writes. Nested
  contextual backtrack is recomputed at the target position from current
  `cur` using the stage hist base. Budget includes prefilter work; row
  exhaustion still returns the plain row and logs once. Hardening preserved:
  caps on rules/predicates/stage-AC nodes, fuel charged per stage plan
  symbol/scan, checked u16 conversions, BTreeMap/BTreeSet for font-derived
  keys. `machine.rs` and retained table path unchanged.
- Resolver inner loop rewritten (2026-12-28; hybrid fast table dropped):
  load-time per-(lookup, starting glyph) rule lists + per-stage glyph
  bitmaps; runtime checks only indexed rules directly (anchor on cur,
  input/lookahead on prev within segment, backtrack on cur
  nearest-first within the enclosing anchor's segment). AC harvest and
  BTreeSet backtrack history removed; nested records, breaks (segment
  starts + cross-break deferred-write discard), reverse stages, and
  the per-row work budget kept. Scratch reuses prev/cur/seg_starts/
  cand_positions — zero internal allocations per row after warmup
  (alloc/resolve = 1.00 in bench = returned output Vec only).
  Huge/class-0 anchor populations go on an always-check list merged in
  rule order (corpus anchors are all small: max population 157).
  Pre-rewrite resolver preserved test-only in `src/resolver_old.rs`;
  `new_resolver_matches_old_resolver_on_corpus` requires byte-identical
  output on 5,200 real lines (repo sources/docs) + 300 random symbol
  strings + differential strings per font (5,751 compared rows/font,
  0 exhausted exemptions needed on those rows). Strict harfrust
  differential unchanged and green.
- Audit fixes on branch `fix/audit-ec5750c` (not pushed):
  P0: sym_of_class fallback fixed (real raw symbol or typed error;
  regression test reproduced panic first). `compile_program`
  validates num_glyphs <= u16::MAX (TooManyGlyphs) and every IR GID
  < num_glyphs (InvalidTransition) before allocation — also makes
  the u16::MAX identity sentinel unreachable by valid outputs.
  P1: flat-table attempt + quotient + self-feed count are opt-in via
  `CompileOptions` (default off; machine tests opt in explicitly).
  Compact machine representation applied (Monaspace 208,644 -> 10,644
  bytes; Iosevka 118,192 -> 99,356 bytes). Resolver: CSR glyph->stage
  index with incrementally maintained per-stage candidate positions
  (changed-position tracking, adaptive scan fallback for dense rows,
  threshold 2 pushes/cell); bench code 26-51 ns/cell all fonts,
  plain 9-50, operators 27-493 (within ~5% of scan-only on dense
  rows); still 1 alloc/resolve. P2: flat-machine equivalence gate
  pins divergences (Monaspace diff 1/long 4; Iosevka diff 22/long 5);
  machine marked EXPERIMENTAL/UNCERTIFIED, opt-in only, reported
  separately in bench (~2.2 ns/cell where built). Results in
  `bench-results.csv` (5 release runs, median-of-medians).
- GSUB type 8 (`ReverseChainSingleSubst` Format1) implemented as a resolver
  stage:
  - IR: `LookupBody::Reverse(Vec<ReverseSubtable>)`; `ReverseSubtable` has
    `input_coverage`, `backtrack_coverages`, `lookahead_coverages`,
    `substitutes` (indexed by `Coverage::index`). Removed from `NonPerCell`;
    Multiple/Alternate/Ligature remain routed Oracle unchanged.
  - Extraction rejects Format2 with typed
    `UnsupportedFormat { what: "reverse-chain-single", format: 2, lookup }`;
    checks context cap (`1 + bt + la <= MAX_CONTEXT`) before allocating;
    rejects declared/glyph-count/population/substitute mismatches with typed
    `ReadFonts` errors. `Coverage::index` uses checked arithmetic.
  - Confirmed orientation (flipped after real differential initially failed
    with the opposite assumption; matches harfrust
    `ReverseChainSubst1::apply`, `match_backtrack` leftward and
    `match_lookahead` from `idx+1` rightward):
    - full pass right-to-left (`i` from `n-1` down to `0`);
    - logical **backtrack** coverages are nearest-first to the **left** in
      `prev[i-1-j]` (not yet processed by this stage), with break check at
      `pos+1`;
    - logical **lookahead** coverages are nearest-first to the **right** in
      `cur[i+1+j]` (already processed/rewritten by this stage), with break
      check at `pos` and `pos < n`;
    - full match writes `cur[i] = substitutes[input_coverage.index(prev[i])]`;
      out-of-row/bracket no match; substitute index bounds-checked by
      validation and runtime `get` (no panic);
    - first matching subtable wins; no SequenceLookupRecord/nested/deferred/
      empty-action form; nested reverse target returns `NoMatch`;
    - no mirrored AC; direct matching only and bounded by `MAX_CONTEXT`;
      reverse stages do not use forward bt-AC hist. Direction is selected by
      lookup type 8, not `RIGHT_TO_LEFT` flag 0x01; flags 0x02
      (`IGNORE_BASE_GLYPHS`) and 0x04 (`IGNORE_LIGATURES`) still route Oracle.
  - Independent orientation proofs (both pass):
    - synthetic `extract::tests::reverse_chain_single_asymmetric_context_orientation`:
      row `[20,10,30]` -> `[20,100,30]`; mirrored `[30,10,20]` unchanged;
    - real `compile::tests::iosevka_reverse_chain_cascade_proof`:
      Iosevka `----->` positions 0..=2 -> `36605`, `=====>` positions 0..=2
      -> `36763`; full differential has no Iosevka divergence.
    - Additional synthetic tests: right-to-left cascade/subtables
      (`[10,20]` -> `[100,30]`), first matching subtable wins with context
      fallback, reject format2/bad counts/cap, RTL flag does not route while
      skip flags do, IR validation typed errors.
- Verified `read-fonts =0.47.0` API accessors (exact pinned crate):
  - `src/tables/gsub.rs:126`: `SubstitutionSubtables::Reverse(SubSubtables<'a, ReverseChainSingleSubst<'a>>)`;
    extension auto-unwrapped by `lookup.subtables()` (generated extension
    arm `ExtensionSubtable::Reverse` at `generated/generated_gsub.rs:1519`).
  - `generated/generated_gsub.rs:3140`: `pub enum ReverseChainSingleSubst<'a>`
    (`Format1`, `Format2`).
  - Format1 `ReverseChainSingleSubstFormat1`: `subst_format()` :1629,
    `coverage_offset()` :1635, `coverage()` :1640,
    `backtrack_glyph_count()` :1646, `backtrack_coverage_offsets()` :1652,
    `backtrack_coverages()` :1661, `lookahead_glyph_count()` :1668,
    `lookahead_coverage_offsets()` :1678, `lookahead_coverages()` :1687,
    `glyph_count()` :1694, `substitute_glyph_ids()` :1703 (returns
    `&[BigEndian<GlyphId16>]`, ordered by Coverage index).
- Differential (6 corpus fonts, 30 strings; harfrust calt/liga/clig/rlig on,
  kern/locl off, merged clusters skipped explicitly). Strict gate:
  `assert_eq!(glyph_mismatches + oracle_routed_deviations, 0)` and
  `assert_eq!(fonts_on_oracle, 0)` (separate diagnostics kept; a font with
  no machine/resolver counts as on Oracle and fails the test until a runtime
  oracle exists). Current output: `glyph_mismatches=0
  oracle_routed_deviations=0 fonts_on_oracle=0
  mean_rule_tests_per_cell=171.72 max_rule_tests_per_cell=643
  mean_prefilter_tests_per_cell=145.02 stages_engaged_per_row=18.05
  prefilter_hit_rate=0.1973`.
- Per-font differential results (all `glyph_mismatches=0`,
  `oracle_routed_deviations=0`, `fonts_on_oracle=0`):
  - FiraCodeNerdFontMono-Regular.ttf: oracle_routed_lookups=1,
    mean_rule_tests_per_cell=214.18, max=374, stages_engaged_per_row=21.93,
    prefilter_hit_rate=0.2193.
  - CascadiaCodeNF-Regular.otf: routed_lookups=0, mean=213.80, max=359,
    engaged=25.07, hit=0.2218.
  - FiraCode-Regular.ttf: routed_lookups=1, mean=214.18, max=374,
    engaged=21.93, hit=0.2193.
  - JetBrainsMono-Regular.ttf: routed_lookups=0, mean=310.18, max=643,
    engaged=32.03, hit=0.2080.
  - MonaspaceNeon-Regular.otf: routed_lookups=2, mean=4.77, max=31,
    engaged=1.17, hit=0.0617.
  - Iosevka-Regular.ttf: routed_lookups=0 (was 6 reverse-chain lookups
    46,61,72,83,88,93), mean=73.24, max=165, engaged=6.17, hit=0.0980.
- Full 200-cell rows after reverse implementation (all `exhausted=false`,
  engaged/checked, hit rate, rule_tests, prefilter_tests, rule_tests/cell):
  - `=` FiraCodeNF 13/100 0.1300 22056 30422 110.28; Cascadia 20/113 0.1770
    27440 34030 137.20; FiraCode 13/100 0.1300 22056 30423 110.28; JetBrains
    35/154 0.2273 59189 44049 295.94; Monaspace 0/19 0.0000 0 4400 0.00;
    Iosevka 5/63 0.0794 11582 19405 57.91.
  - `-` FiraCodeNF 5/100 0.0500 7628 33807 38.14; Cascadia 7/113 0.0619 10227
    39610 51.13; FiraCode 5/100 0.0500 7628 33807 38.14; JetBrains 27/154
    0.1753 46577 46834 232.88; Monaspace 0/19 0.0000 0 4400 0.00; Iosevka
    5/63 0.0794 9985 20405 49.92.
- Baseline 36 -> 44 explanation and exact current corpus:
  - Current six-file corpus baseline BEFORE reverse-chain implementation was
    44 glyph mismatches, with per-font counts FiraCodeNerdFontMono 5,
    CascadiaCodeNF 8, FiraCode 5, JetBrainsMono 11, MonaspaceNeon 0,
    Iosevka 15 (sum 44).
  - The earlier reported 36 baseline and its different per-font split
    (Fira 6, Iosevka ~19, Monaspace 1) came from a different corpus
    set/version selection; repository history contains no record of 36 and
    no old corpus snapshot, so the old exact bytes cannot be reconstructed.
    The current exact corpus is the six files below (symlinked under
    `RLIGFONT_CORPUS=/tmp/opencode/corpus`):
    - `FiraCodeNerdFontMono-Regular.ttf` <- `~/.local/share/fonts/FiraCode/FiraCodeNerdFontMono-Regular.ttf`
      sha256 `25e08bcd4ce0273c388458fc07b01fa2216fc7e867d37f997482803312764e5d`
    - `CascadiaCodeNF-Regular.otf` <- `/usr/share/fonts/cascadia-code-nf-fonts/CascadiaCodeNF-Regular.otf`
      sha256 `cb55c7fc28a43cdc4a83fe88843eca7742958053c90b7587e8053826da954466`
    - `FiraCode-Regular.ttf` <- `~/.local/share/fonts/upstream/FiraCode-Regular.ttf`
      sha256 `5992ab9640e2df491b2f609467b1de60e8bc39b2c28db184342a0592d98f6117`
    - `JetBrainsMono-Regular.ttf` <- `~/.local/share/fonts/upstream/JetBrainsMono-Regular.ttf`
      sha256 `a0bf60ef0f83c5ed4d7a75d45838548b1f6873372dfac88f71804491898d138f`
    - `MonaspaceNeon-Regular.otf` <- `~/.local/share/fonts/upstream/MonaspaceNeon-Regular.otf`
      sha256 `0daf2cd6cbd780b1a9426cb25c17e80f22844051f988a5133ad54b2751b0b8af`
    - `Iosevka-Regular.ttf` <- `~/.local/share/fonts/upstream/Iosevka-Regular.ttf`
      sha256 `9e3983da5a3846956801d63c780fb3aaea89234ae11b7522a49ac6dc2f1b8f03`
  - No remaining differential deviation strings; the three non-Iosevka
    oracle_routed_lookups (FiraCodeNF 1, FiraCode 1, Monaspace 2) are
    non-per-cell lookups (Multiple/Alternate/Ligature), not type 8.
- Synthetic fixtures retained/extended: nested contextual-record backtrack
  propagation positive/negative, reverse orientation/cascade/subtable tests,
  reject arms and typed-error/cap tests; existing IR/hardening tests intact.
- Upstream fonts in ~/.local/share/fonts/upstream/: FiraCode 6.2,
  JetBrainsMono 2.304, Monaspace Neon 1.400, Iosevka 34.9.2 (TTC carved to
  TTF). Corpus/NF facts from Phase 0/1b retained below (lookup 260 multiple
  in upstream Fira too; GSUB identical to NF, only num_glyphs differs).
- Release-only benchmark: `examples/bench.rs` (run `RLIGFONT_CORPUS=... cargo
  run --release --example bench`; debug build exits with message). Single
  threaded, resolver-only timing, 50x200 = 10,000 cells, 5 warmup frames + 100
  timed iterations, median/p99; workloads plain (prose), operators (operator
  tokens), code (ASCII-normalized first 10k chars of `src/compile.rs`).
  Harfrust measured separately with one cached `ShapePlan` per font and reused
  `Buffer`; flat machine (opt-in compile) reported separately. Compile ms
  (median of 3, default options), merged-cell counts, and in-budget
  mismatch rows are reported per workload. Five-run medians are committed in
  `bench-results.csv`. CPU: `AMD Ryzen 5 7535HS with Radeon Graphics`.
  Final medians: resolver plain 9-50 ns/cell, operators 27-493, code
  26-51 (all code under 100 ns/cell target); resolver:harfrust 0.04-0.80
  (resolver faster than cached-plan HarfBuzz on all 18 combos in the
  5-run medians except none — ratios all <1). Compile 0.55-1.67 ms/font
  default path. Mismatches 0, exhausted rows 0, alloc/resolve 1.00.
- Tooling: cargo fmt --check, clippy -D warnings, cargo test --all (51 tests
  with RLIGFONT_CORPUS, including corpus+differential), cargo audit, cargo
  deny check, cargo +nightly miri test (2 known deep tests skipped) all green
  (final gates re-run 2026-12-27). `just` binary is absent in this
  environment, so recipe commands were run individually.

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
- Type 8 ReverseChainSingleSubst Format1 is IN SCOPE as a reverse resolver
  stage (confirmed logical left-backtrack / right-lookahead).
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
  mark-free base stream; IGNORE_BASE / IGNORE_LIGATURES route Oracle.
- ReverseChain type 8 uses resolver type-selected direction (not the RTL
  flag bit 0x01).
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
- 2026-12-25: Phase 1c resolver correction (commit 2539973 kept): per-stage
  full passes with per-stage backtrack/harvest/skip frontier; nested
  contextual backtrack recomputed at target position from current cur; added
  synthetic nested-record backtrack fixture. Differential baseline in this
  environment 44 glyph mismatches -> 0 compiled-path mismatches (2 Iosevka
  `----->`/`=====>` oracle-routed ReverseChain deviations reported separately;
  Iosevka split (a) 13 fixed, (b) 2 ReverseChain routed, (c) 0 other;
  Monaspace PATH=/tmp remains 0). Mean rule tests/cell 515.17 -> 171.83, max
  839 -> 643; prefilter hit rate 19.90%; full-row `=`/`-` work measured (no
  optimization). SR-2 hardening extended to per-stage plan fuel/caps. All gates
  green.
- 2026-12-27: ReverseChainSingleSubst type 8 Format1 implemented as reverse
  resolver stage; extraction/IR validation/caps and direct coverage matching
  added; orientation confirmed vs harfrust after real differential proved
  logical backtrack-left/lookahead-right (synthetic + Iosevka cascade
  proofs); Iosevka routed lookups 6 -> 0, differential strict gate restored
  glyph_mismatches=0 + oracle_routed_deviations=0 + fonts_on_oracle=0;
  baseline 36->44 explained with exact six-font corpus hashes; release-only
  benchmark added with allocations/harfrust cached-plan ratio; 51 tests and
  all gates green.
- 2026-12-28: Hybrid fast table (previous entry) dropped at user direction;
  resolver inner loop rewritten instead: per-(stage, starting glyph) rule
  lists + candidate bitmaps, direct rule checks, AC harvest and BTreeSet
  history removed, zero internal per-row allocations after warmup. Old
  resolver kept test-only (`src/resolver_old.rs`); equivalence test
  (5,200 real lines + random symbol strings, 5,751 compared rows/font,
  byte-identical) green. Bench: 35-490 ns/cell across workloads (code
  47-200), resolver:harfrust 0.25-3.63 with cached plan. 52 tests + all
  gates green (fmt/clippy/audit/deny/miri).
- 2026-12-28 (audit branch fix/audit-ec5750c): P0 panic + glyph-count/GID
  validation (typed errors, sentinel collision closed); flat-table and
  self-feed diagnostic made opt-in via CompileOptions (compile 25-37ms ->
  0.55-1.67ms on complex fonts); compact machine tables (19.6x Monaspace,
  1.19x Iosevka); resolver CSR glyph->stage index with incremental
  candidate maintenance (code 26-51 ns/cell, plain 9-50, operators
  27-493); flat-machine equivalence gate pins uncertified divergences.
  Gates: fmt/clippy/build-release/test-release (62, corpus, single-thread)
  /audit/deny/miri (55) all green. Not pushed.
