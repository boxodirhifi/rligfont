# rligfont

Compile a font's OpenType GSUB layout rules into a minimized Mealy
transducer for terminal ligature / contextual-alternate resolution at
draw time: one O(1) table step per cell produces the per-cell glyph
alternate, with no general shaper on the hot path and no rewrite of
the terminal cell grid. The compiler treats font files as untrusted
input (deterministic fuel, caps checked before allocation, typed
errors). See `ENDGOAL.txt` for the canonical specification.

## Build and test

```sh
cargo build --all-targets
cargo test --all
cargo run --example probe -- /path/to/font.ttf   # or set RLIGFONT_FONT
```

Tooling gate (see `justfile`): `just check` runs fmt, clippy, tests,
cargo audit, and cargo deny.

## License

Licensed under the Apache License, Version 2.0 (the "License"); you
may not use this file except in compliance with the License. You may
obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Copyright 2026 the rligfont contributors.
