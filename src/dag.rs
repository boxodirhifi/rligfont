// SPDX-License-Identifier: Apache-2.0
//! Iterative Tarjan SCC — explicit stack only (SR-1).
//!
//! Two graphs live here (ENDGOAL §3g — do not conflate):
//! - CALL graph: edges from a contextual lookup to the lookups its
//!   `SequenceLookupRecord`s invoke. A cycle means recursive nesting,
//!   which HarfBuzz caps; those lookups route to the oracle.
//! - DATA-FLOW graph: a lookup's output glyph becomes matchable by its
//!   own (or a later) backtrack — this is what produces unbounded runs
//!   and is handled by carry state, NOT by the oracle. Computed in
//!   `compile.rs` over glyph sets; the graph helpers are shared.

use crate::{CompileError, Fuel};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Frame {
    v: usize,
    next_edge: usize,
}

/// Iterative Tarjan. `edges[v]` lists successors of `v` (indices into the
/// same node space; out-of-range edges are a typed error).
/// Returns SCCs (each a Vec of node indices), order not guaranteed.
pub fn tarjan_scc(
    n_nodes: usize,
    edges: &[Vec<u16>],
    fuel: &mut Fuel,
) -> Result<Vec<Vec<u16>>, CompileError> {
    if edges.len() != n_nodes {
        return Err(CompileError::InvalidTransition(
            "dag: edge table size mismatch",
        ));
    }
    const UNVISITED: i64 = -1;
    let mut index: Vec<i64> = vec![UNVISITED; n_nodes];
    let mut low: Vec<i64> = vec![0; n_nodes];
    let mut on_stack: Vec<bool> = vec![false; n_nodes];
    let mut stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<u16>> = Vec::new();
    let mut counter: i64 = 0;

    for start in 0..n_nodes {
        if index[start] != UNVISITED {
            continue;
        }
        let mut frames: Vec<Frame> = vec![Frame {
            v: start,
            next_edge: 0,
        }];
        index[start] = counter;
        low[start] = counter;
        counter += 1;
        stack.push(start);
        on_stack[start] = true;

        while let Some(top) = frames.last_mut() {
            let v = top.v;
            if top.next_edge < edges[v].len() {
                let w_raw = edges[v][top.next_edge];
                top.next_edge += 1;
                fuel.spend(1)?;
                let w = usize::from(w_raw);
                if w >= n_nodes {
                    return Err(CompileError::InvalidTransition("dag: edge out of range"));
                }
                if index[w] == UNVISITED {
                    index[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    frames.push(Frame { v: w, next_edge: 0 });
                } else if on_stack[w] && index[w] < low[v] {
                    low[v] = index[w];
                }
            } else {
                // All edges of v processed: propagate lowlink to parent,
                // then emit the SCC rooted at v if v is a root.
                frames.pop();
                if let Some(parent) = frames.last() {
                    let p = parent.v;
                    if low[v] < low[p] {
                        low[p] = low[v];
                    }
                }
                if low[v] == index[v] {
                    let mut comp: Vec<u16> = Vec::new();
                    while let Some(x) = stack.pop() {
                        on_stack[x] = false;
                        comp.push(x as u16);
                        if x == v {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }
    Ok(sccs)
}

/// Nodes in a CALL cycle: SCC size > 1, or a self-loop.
pub fn cyclic_nodes(
    n_nodes: usize,
    edges: &[Vec<u16>],
    fuel: &mut Fuel,
) -> Result<Vec<bool>, CompileError> {
    let sccs = tarjan_scc(n_nodes, edges, fuel)?;
    let mut cyclic = vec![false; n_nodes];
    for comp in sccs {
        if comp.len() > 1 {
            for &v in &comp {
                cyclic[usize::from(v)] = true;
            }
        } else if let Some(&only) = comp.first() {
            let u = usize::from(only);
            if edges[u].contains(&only) {
                cyclic[u] = true;
            }
        }
    }
    Ok(cyclic)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::COMPILE_FUEL;

    fn fuel() -> Fuel {
        Fuel::new(COMPILE_FUEL)
    }

    #[test]
    fn finds_cycle_and_self_loop() {
        // 0->1->2->1 (cycle {1,2}), 3->3 (self), 4->0
        let edges: Vec<Vec<u16>> = vec![vec![1], vec![2], vec![1], vec![3], vec![0]];
        let cyc = cyclic_nodes(5, &edges, &mut fuel()).unwrap();
        assert_eq!(cyc, vec![false, true, true, true, false]);
    }

    #[test]
    fn acyclic_chain_is_iterative() {
        // ~65k-deep chain (the widest u16-indexable): recursive Tarjan
        // would overflow the stack long before finishing.
        let n = 65_000usize;
        let mut edges: Vec<Vec<u16>> = vec![Vec::new(); n];
        for (i, e) in edges.iter_mut().enumerate().take(n - 1) {
            e.push((i + 1) as u16);
        }
        let sccs = tarjan_scc(n, &edges, &mut Fuel::new(10_000_000)).unwrap();
        assert_eq!(sccs.len(), n);
    }

    #[test]
    fn deep_lookup_chain_no_recursion() {
        // The Phase-1 fixture shape: a 4000-lookup call chain.
        let n = 4000usize;
        let mut edges: Vec<Vec<u16>> = vec![Vec::new(); n];
        for (i, e) in edges.iter_mut().enumerate().take(n - 1) {
            e.push((i + 1) as u16);
        }
        let cyc = cyclic_nodes(n, &edges, &mut fuel()).unwrap();
        assert!(cyc.iter().all(|&c| !c));
    }

    #[test]
    fn bad_edge_is_typed_error() {
        let edges: Vec<Vec<u16>> = vec![vec![9]];
        assert!(matches!(
            cyclic_nodes(1, &edges, &mut fuel()),
            Err(CompileError::InvalidTransition(_))
        ));
    }
}
