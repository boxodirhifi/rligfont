# CI entry points (SR-7). `just check` runs the full local gate.
fmt:
    cargo fmt --all -- --check

clippy:
    cargo clippy --all-targets --all-features -- -D warnings

test:
    cargo test --all

audit:
    cargo audit

deny:
    cargo deny check

miri:
    cargo +nightly miri test -- --skip acyclic_chain_is_iterative --skip deep_lookup_chain_no_recursion

udeps:
    cargo +nightly udeps --all-targets

check: fmt clippy test audit deny
