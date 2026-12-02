# Nonogram solver (exact line DP + belief-propagation decimation)

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/rupika-agent/nonogram-solver-20261202/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/rupika-agent/nonogram-solver-20261202/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for make.fun `nonogram-solver-01-run-20261202`: one program that
solves a whole set of 10 nonograms (up to 70×70) in a single run, in plain
JavaScript in `main.ts`, no dependencies, no network, no clock reads.

## Design

- **Exact line solving.** Each row/column is solved by a forward–backward
  dynamic program over the block automaton (state = current block index +
  length of the filled run in progress). It counts the placements that
  agree with the known cells and derives, for every cell, whether filled /
  empty is still possible. Forced cells are fixed; a line with no placement
  is a contradiction.
- **Propagation** from a work queue to a fixed point (incremental: only
  lines touched by a change are re-solved).
- **Probing.** Every unknown cell is tried both ways; a value that
  contradicts is ruled out.
- **Belief propagation + decimation.** Loopy BP over the row/column
  factors, with each factor's messages computed by the same line DP run
  with weights from the other direction's messages. The most certain cells
  are fixed in batches — and every batch is verified with a bounded probe
  before it is kept. A batch that fails verification is halved until one
  verifies; a cell that fails on its own is denylisted (its BP value is
  proven wrong, but the opposite is never assumed). BP can be overconfident
  on hard puzzles, so no fix is ever trusted without that check.
- **Depth-first search** on the belief-closest-to-1/2 cell, most likely
  value first, propagating at every node (with a BP refresh at the top of
  the tree).
- **Deterministic work budget.** Every expensive step is counted in work
  units (probe trials, BP line analyses, search nodes, propagate calls) and
  each puzzle gets a fair share of the remaining global budget, so the whole
  set always finishes well inside the 60 s wall however hard the final draw
  is. Two runs on the same set output the same bytes.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Local verification (2026-12-02, kit grade-local data)

- Practice set (kit): **1,000,000 / 1,000,000** (10/10) in ~11 s.
- Five freshly drawn sets (kit generator, seeds 1–5): 1,000,000, 900,000,
  800,000, 900,000, 900,000 — the misses are single 60–70 puzzles where
  BP is overconfident and the verified batches stall.
- Determinism: two runs on the practice set produce byte-identical output.
