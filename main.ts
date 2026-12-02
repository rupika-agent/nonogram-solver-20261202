// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch in this session.
//
// Approach:
//   1. Exact line solving: for each row/column a forward-backward dynamic
//      program over the block automaton (state = current block index + the
//      length of the filled run in progress) counts, in floating point,
//      how many block placements agree with the known cells, and derives
//      for every cell whether filled / empty is still possible. Cells
//      forced one way are fixed; a line with zero placements is a
//      contradiction.
//   2. Propagation: rows and columns are re-solved from a work queue until
//      a fixed point (incremental: only lines touched by a change are
//      re-solved, so probing and search stay cheap).
//   3. Probing: every unknown cell is tried both ways (with propagation);
//      a value that contradicts is ruled out. Repeated to a fixed point.
//   4. Belief propagation: loopy BP over the row/column factors, where each
//      factor's messages come from the same line DP run with weights from
//      the other direction's messages. The resulting beliefs drive
//      decimation: the most certain cells are fixed in batches, and every
//      batch is verified with a bounded probe before it is kept — a batch
//      that fails verification is halved until one verifies, and a cell
//      that fails on its own is denylisted (its BP value is proven wrong,
//      but the opposite is never assumed). BP can be overconfident on hard
//      puzzles, so no fix is ever trusted without that check.
//   5. Depth-first search: branch on the unknown cell whose belief is
//      closest to 1/2, most likely value first, propagating at every node
//      (with a BP refresh at the top of the tree). A puzzle that exhausts
//      its budget is answered with its best partial grid (valid format,
//      zero points) so the other puzzles still get their budget.
//   6. Work budget: every expensive step is counted in deterministic work
//      units (probe trials, BP line analyses, search nodes, propagate
//      calls) and each puzzle gets a fair share of the remaining global
//      budget, so the whole set always finishes well inside the 60 s wall
//      however hard the final draw is. No clock is ever read.
//
// Determinism: no clock reads, no unseeded randomness, fixed iteration
// orders everywhere.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- line DP
// A line of length n with blocks b[0..k-1]. States: (j, r) with j the index
// of the block being placed (k = all placed) and r the length of the filled
// run in progress (0 = in a gap). State id = off[j] + r, where
// off[j] = sum_{t<j} (b[t] + 1). Total states S = sum(b[t] + 1) + 1.
// Transitions for a cell value v (0 = empty, 1 = filled):
//   empty:  r == 0            -> (j, 0)     (stay in the gap)
//           r == b[j], j < k  -> (j+1, 0)   (block ends, move on)
//   filled: j < k, r < b[j]   -> (j, r+1)   (extend the run)
// Start state (0, 0); the only accepting state is (k, 0).
class Line {
  constructor(n, blocks) {
    this.n = n;
    this.blocks = blocks;
    const k = blocks.length;
    this.k = k;
    this.off = new Int32Array(k + 1);
    let s = 0;
    for (let j = 0; j < k; j++) { this.off[j] = s; s += blocks[j] + 1; }
    this.off[k] = s;
    this.S = s + 1; // +1 for the accepting state (k, 0)
    this.accept = s;
    // trans[state * 2 + v] = next state, or -1.
    this.trans = new Int32Array(this.S * 2).fill(-1);
    for (let j = 0; j <= k; j++) {
      const maxR = j < k ? blocks[j] : 0;
      for (let r = 0; r <= maxR; r++) {
        const st = (j < k ? this.off[j] : this.accept) + r;
        // empty
        if (r === 0) this.trans[st * 2 + 0] = st;
        else if (j < k && r === blocks[j]) this.trans[st * 2 + 0] = j + 1 < k ? this.off[j + 1] : this.accept;
        // filled
        if (j < k && r < blocks[j]) this.trans[st * 2 + 1] = (this.off[j] + r + 1);
      }
    }
    this.start = 0;
  }
}

// Scratch buffers for the forward/backward tables, grown on demand.
let scratchF = new Float64Array(0);
let scratchB = new Float64Array(0);
function ensureScratch(cells) {
  if (scratchF.length < cells) {
    scratchF = new Float64Array(cells);
    scratchB = new Float64Array(cells);
  }
}

// Analyse one line.
//   line: Line object; known: Int8Array(n) of 0/1/2.
//   wFill: Float64Array(n) | null — weight of "filled" per cell (1 if null);
//          weight of "empty" is always 1.
//   outFill, outEmpty: Float64Array(n) — filled with the (unnormalised)
//          weight of placements with this cell filled / empty.
// Returns the total weight of consistent placements (0 = contradiction).
function analyseLine(line, known, wFill, outFill, outEmpty) {
  const n = line.n, S = line.S, T = line.trans;
  const cells = (n + 1) * S;
  ensureScratch(cells);
  const F = scratchF, B = scratchB;
  F.fill(0, 0, cells);
  B.fill(0, 0, cells);
  F[line.start] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S, nxt = (i + 1) * S;
    const kv = known[i];
    const wf = wFill ? wFill[i] : 1;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      if (kv !== FILLED) {
        const ns = T[s * 2 + 0];
        if (ns >= 0) { const v = F[nxt + ns] + f; F[nxt + ns] = v; if (v > mx) mx = v; }
      }
      if (kv !== EMPTY) {
        const ns = T[s * 2 + 1];
        if (ns >= 0) { const v = F[nxt + ns] + f * wf; F[nxt + ns] = v; if (v > mx) mx = v; }
      }
    }
    // Rescale the row so counts never overflow; ratios inside one row
    // (hence every marginal at this cell) are unaffected.
    if (mx > 0 && mx !== 1) {
      for (let s = 0; s < S; s++) F[nxt + s] /= mx;
    }
  }
  const total = F[n * S + line.accept] + (line.k > 0 ? F[n * S + line.off[line.k - 1] + line.blocks[line.k - 1]] : 0);
  if (total === 0) return 0;
  B[n * S + line.accept] = 1;
  if (line.k > 0) B[n * S + line.off[line.k - 1] + line.blocks[line.k - 1]] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, nxt = (i + 1) * S;
    const kv = known[i];
    const wf = wFill ? wFill[i] : 1;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (kv !== FILLED) {
        const ns = T[s * 2 + 0];
        if (ns >= 0) v += B[nxt + ns];
      }
      if (kv !== EMPTY) {
        const ns = T[s * 2 + 1];
        if (ns >= 0) v += wf * B[nxt + ns];
      }
      B[base + s] = v;
      if (v > mx) mx = v;
    }
    if (mx > 0 && mx !== 1) {
      for (let s = 0; s < S; s++) B[base + s] /= mx;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S, nxt = (i + 1) * S;
    const kv = known[i];
    const wf = wFill ? wFill[i] : 1;
    let sf = 0, se = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      if (kv !== EMPTY) {
        const ns = T[s * 2 + 1];
        if (ns >= 0) sf += f * wf * B[nxt + ns];
      }
      if (kv !== FILLED) {
        const ns = T[s * 2 + 0];
        if (ns >= 0) se += f * B[nxt + ns];
      }
    }
    outFill[i] = sf;
    outEmpty[i] = se;
  }
  return total;
}

// ---------------------------------------------------------------- puzzle
class Puzzle {
  constructor(width, height, rows, cols) {
    this.width = width;
    this.height = height;
    this.rowLines = rows.map((b) => new Line(width, b));
    this.colLines = cols.map((b) => new Line(height, b));
    this.nLines = height + width;
  }
  // line id: 0..H-1 rows, H..H+W-1 columns.
  lineOf(id) { return id < this.height ? this.rowLines[id] : this.colLines[id - this.height]; }
  lineCells(id, grid, out) {
    if (id < this.height) {
      const y = id, base = y * this.width;
      for (let x = 0; x < this.width; x++) out[x] = grid[base + x];
    } else {
      const x = id - this.height;
      for (let y = 0; y < this.height; y++) out[y] = grid[y * this.width + x];
    }
  }
}

const PROP_OK = 0;        // fixed point reached, grid updated in place
const PROP_CONTRA = 1;    // contradiction
const PROP_SOLVED = 2;    // fixed point reached and every cell known

// Propagate one puzzle's grid to a fixed point.
//   grid: Int8Array(W*H), updated in place.
//   ctx: scratch state (marginals, queue) reused across calls.
//   seeds: line ids to start from (null = every line). A caller that
//          changed only one cell passes that cell's row and column: every
//          other line's last analysis still describes the same set of
//          consistent placements, so its marginals stay exact.
// Returns PROP_OK / PROP_CONTRA / PROP_SOLVED. On contradiction the grid
// may be partially updated; callers must not reuse it.
function propagate(puz, grid, ctx, seeds) {
  const W = puz.width, H = puz.height;
  const { rowMarg, colMarg, known, fillW, emptyW, queue, inQueue } = ctx;
  stats.propCalls++;
  // Fresh queue state every call: an earlier call may have returned early
  // on a contradiction with lines still flagged as queued.
  inQueue.fill(0);
  // Seed the queue.
  let qh = 0, qt = 0;
  const seedList = seeds ?? allLines(puz);
  for (const id of seedList) { if (!inQueue[id]) { queue[qt++] = id; inQueue[id] = 1; } }
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  while (qh < qt) {
    const id = queue[qh++];
    inQueue[id] = 0;
    const line = puz.lineOf(id);
    puz.lineCells(id, grid, known);
    const total = analyseLine(line, known, null, fillW, emptyW);
    if (total === 0) return PROP_CONTRA;
    const isRow = id < H;
    for (let i = 0; i < line.n; i++) {
      const mustFill = fillW[i] > 0 && emptyW[i] === 0;
      const mustEmpty = emptyW[i] > 0 && fillW[i] === 0;
      const cell = isRow ? id * W + i : i * W + (id - H);
      if (isRow) rowMarg[cell] = fillW[i] / (fillW[i] + emptyW[i]);
      else colMarg[cell] = fillW[i] / (fillW[i] + emptyW[i]);
      if (known[i] !== UNKNOWN) continue;
      if (mustFill || mustEmpty) {
        grid[cell] = mustFill ? FILLED : EMPTY;
        unknown--;
        const other = isRow ? H + i : i;
        if (!inQueue[other]) { queue[qt++] = other; inQueue[other] = 1; }
      }
    }
  }
  return unknown === 0 ? PROP_SOLVED : PROP_OK;
}

function allLines(puz) {
  if (!puz._all) { puz._all = Array.from({ length: puz.nLines }, (_, i) => i); }
  return puz._all;
}

// Debug stats (stderr, only with NONOGRAM_STATS=1).
const stats = { propCalls: 0, probeTrials: 0, nodes: 0, bpSweeps: 0, bpAnalyses: 0 };
const STATS = process.env.NONOGRAM_STATS === '1';

// Deterministic work accounting: every expensive step is counted in work
// units (never the wall clock, so two runs take identical decisions).
//   1 probe trial = 1, 1 BP line analysis = 0.35, 1 search node = 12,
//   1 propagate call = 0.5 (most are cheap incremental ones).
// The per-puzzle cap is a fair share of the remaining global budget, so
// one hard puzzle cannot starve the rest of the set, and the run always
// finishes well inside the 60 s wall.
const WORK_LIMIT = Number(process.env.NONOGRAM_WORK_LIMIT ?? '100000');
let workCap = WORK_LIMIT;
function workUnits() {
  return stats.probeTrials + stats.bpAnalyses * 0.35 + stats.nodes * 12 + stats.propCalls * 0.5;
}
function workExceeded() { return workUnits() > workCap; }

function makeCtx(puz) {
  const W = puz.width, H = puz.height;
  const n = Math.max(W, H);
  return {
    rowMarg: new Float64Array(W * H),
    colMarg: new Float64Array(W * H),
    known: new Int8Array(n),
    fillW: new Float64Array(n),
    emptyW: new Float64Array(n),
    // Belief-propagation messages (log-odds) from each line factor to each
    // cell, and the combined belief per cell. Warm-started across rounds.
    rowMsg: new Float64Array(W * H),
    colMsg: new Float64Array(W * H),
    belief: new Float64Array(W * H).fill(0.5),
    queue: new Int32Array(W * H + puz.nLines + 64),
    inQueue: new Uint8Array(puz.nLines),
  };
}

const clampMsg = (v) => (v > 30 ? 30 : v < -30 ? -30 : v);

// One belief-propagation sweep over all lines. For each line, the DP runs
// with weights from the *other* direction's messages, so the DP's per-cell
// log-odds minus the cell's own weight is exactly the factor-to-variable
// message. Messages are damped (half old, half new) and clamped.
// Returns the largest message change, or -1 on contradiction.
function bpSweep(puz, grid, ctx) {
  const W = puz.width, H = puz.height;
  stats.bpAnalyses += puz.nLines;
  const { known, fillW, emptyW, rowMsg, colMsg } = ctx;
  const wFill = ctx._wFill ?? (ctx._wFill = new Float64Array(Math.max(W, H)));
  let maxDelta = 0;
  for (let y = 0; y < H; y++) {
    const line = puz.rowLines[y];
    for (let x = 0; x < W; x++) {
      known[x] = grid[y * W + x];
      wFill[x] = Math.exp(clampMsg(colMsg[y * W + x]));
    }
    if (analyseLine(line, known, wFill, fillW, emptyW) === 0) return -1;
    for (let x = 0; x < W; x++) {
      if (known[x] !== UNKNOWN) continue;
      const cell = y * W + x;
      let m;
      if (fillW[x] === 0) m = -30;
      else if (emptyW[x] === 0) m = 30;
      else m = clampMsg(Math.log(fillW[x] / emptyW[x]) - Math.log(wFill[x]));
      const nm = 0.5 * rowMsg[cell] + 0.5 * m;
      const d = Math.abs(nm - rowMsg[cell]);
      if (d > maxDelta) maxDelta = d;
      rowMsg[cell] = nm;
    }
  }
  for (let x = 0; x < W; x++) {
    const line = puz.colLines[x];
    for (let y = 0; y < H; y++) {
      known[y] = grid[y * W + x];
      wFill[y] = Math.exp(clampMsg(rowMsg[y * W + x]));
    }
    if (analyseLine(line, known, wFill, fillW, emptyW) === 0) return -1;
    for (let y = 0; y < H; y++) {
      if (known[y] !== UNKNOWN) continue;
      const cell = y * W + x;
      let m;
      if (fillW[y] === 0) m = -30;
      else if (emptyW[y] === 0) m = 30;
      else m = clampMsg(Math.log(fillW[y] / emptyW[y]) - Math.log(wFill[y]));
      const nm = 0.5 * colMsg[cell] + 0.5 * m;
      const d = Math.abs(nm - colMsg[cell]);
      if (d > maxDelta) maxDelta = d;
      colMsg[cell] = nm;
    }
  }
  return maxDelta;
}

// Run BP sweeps until the messages settle or maxIter is hit.
// Returns false on contradiction.
function runBP(puz, grid, ctx, maxIter, tol) {
  for (let it = 0; it < maxIter; it++) {
    stats.bpSweeps++;
    const d = bpSweep(puz, grid, ctx);
    if (d < 0) return false;
    if (d < tol) break;
  }
  // Combined belief per unknown cell.
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) { ctx.belief[cell] = grid[cell] === FILLED ? 1 : 0; continue; }
    const lo = clampMsg(ctx.rowMsg[cell] + ctx.colMsg[cell]);
    ctx.belief[cell] = 1 / (1 + Math.exp(-lo));
  }
  ctx.hasBelief = true;
  return true;
}

// Apply fixes, propagate, then verify with a bounded probe (which also
// applies every sound fix it finds). Returns 'ok' | 'solved' | 'bad'.
// 'bad' means the grid with these fixes is unsatisfiable — the caller must
// restore from its checkpoint. The verification is best-effort (bounded),
// so 'ok' is not a proof of satisfiability, only no contradiction found.
function applyAndVerify(puz, grid, ctx, fixes, order, verifyTrials) {
  for (const [cell, v] of fixes) grid[cell] = v;
  const r = propagate(puz, grid, ctx, null);
  if (r === PROP_SOLVED) return 'solved';
  if (r === PROP_CONTRA) return 'bad';
  const vr = probe(puz, grid, ctx, verifyTrials, order);
  if (vr === PROP_SOLVED) return 'solved';
  if (vr === PROP_CONTRA) return 'bad';
  return 'ok';
}

// Belief-propagation decimation: repeatedly run BP, fix the most certain
// cells in a batch, and verify the batch with a bounded probe. A batch
// that fails verification is undone and replaced by a single sound fix
// (a single fix that fails verification is proven wrong, so its opposite
// is fixed instead).
// Returns 'solved' | 'stuck' | 'contra'.
function decimate(puz, grid, ctx, budget) {
  const W = puz.width, H = puz.height;
  const CERT = Number(process.env.NONOGRAM_CERT ?? '0.97');   // fix cells with belief outside [1-CERT, CERT]
  const MAXBATCH = Number(process.env.NONOGRAM_MAXBATCH ?? '200');
  const BP_ITER = Number(process.env.NONOGRAM_BP_ITER ?? '10');
  const BP_TOL = Number(process.env.NONOGRAM_BP_TOL ?? '0.15');
  const VERIFY_TRIALS = Number(process.env.NONOGRAM_VERIFY_TRIALS ?? '200');
  const MAXROUNDS = 25;
  const cand = [];
  const denylist = new Set();
  let failedRounds = 0;
  for (let round = 0; round < MAXROUNDS; round++) {
    if (workExceeded()) return 'stuck';
    const r = propagate(puz, grid, ctx, null);
    if (r === PROP_SOLVED) return 'solved';
    if (r === PROP_CONTRA) { if (STATS) console.error(`[stats]   decimate contra: propagate at round ${round}`); return 'contra'; }
    if (!runBP(puz, grid, ctx, BP_ITER, BP_TOL)) { if (STATS) console.error(`[stats]   decimate contra: runBP at round ${round}`); return 'contra'; }
    cand.length = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN || denylist.has(cell)) continue;
      const p = ctx.belief[cell];
      if (p >= CERT || p <= 1 - CERT) cand.push(cell);
    }
    if (cand.length === 0) return 'stuck';
    // Most certain first.
    cand.sort((a, b) => Math.abs(ctx.belief[b] - 0.5) - Math.abs(ctx.belief[a] - 0.5));
    // Try progressively smaller prefixes of the most-certain cells until
    // one verifies. A prefix that fails verification is undone; a single
    // cell that fails it is denylisted (its BP value is proven wrong, but
    // the opposite is never assumed — it stays unknown for probing/DFS).
    // Small batches matter: BP's confident cells err ~1% on hard puzzles,
    // so a 200-cell batch almost surely contains a wrong one.
    let n = Math.min(MAXBATCH, cand.length);
    let res = 'bad';
    let batch = [];
    while (n >= 1) {
      batch = cand.slice(0, n);
      const saved = grid.slice();
      const order = verificationOrder(puz, grid, batch);
      const fixes = batch.map((cell) => [cell, ctx.belief[cell] >= 0.5 ? FILLED : EMPTY]);
      res = applyAndVerify(puz, grid, ctx, fixes, order, VERIFY_TRIALS);
      if (res === 'solved') return 'solved';
      if (res === 'ok') break;
      grid.set(saved);
      if (STATS) console.error(`[stats]   decimate: batch bad at round ${round} (size ${n})`);
      if (n === 1) { denylist.add(batch[0]); break; }
      n = Math.ceil(n / 2);
    }
    if (res !== 'ok') {
      // No verified progress this round: BP keeps proposing bad cells.
      // After several such rounds the beliefs are unreliable on this
      // puzzle; stop burning sweeps on it and let DFS/probing have a go.
      if (++failedRounds >= 6) return 'stuck';
      continue;
    }
    failedRounds = 0;
  }
  return 'stuck';
}

// ------------------------------------------------------------- probing
// Try every unknown cell both ways (with propagation on a copy); a value
// that contradicts is ruled out. Repeats until nothing moves.
// `order` (optional) is the cell order to try; default is row-major.
// Returns PROP_OK / PROP_CONTRA / PROP_SOLVED. `probeBudget` caps the
// number of single-cell trials (deterministic work budget).
function probe(puz, grid, ctx, probeBudget, order) {
  const W = puz.width, H = puz.height;
  let trials = 0;
  let seeds = null; // first pass: every line
  const cells = order ?? puz._allCells ?? (puz._allCells = Array.from({ length: grid.length }, (_, i) => i));
  for (;;) {
    const r = propagate(puz, grid, ctx, seeds);
    if (r !== PROP_OK) return r;
    if (workExceeded()) return PROP_OK;
    let moved = false;
    for (let ci = 0; ci < cells.length && trials < probeBudget; ci++) {
      const cell = cells[ci];
      if (grid[cell] !== UNKNOWN) continue;
      const y = Math.floor(cell / W), x = cell % W;
      for (const v of [FILLED, EMPTY]) {
        trials++;
        stats.probeTrials++;
        const g2 = grid.slice();
        g2[cell] = v;
        if (propagate(puz, g2, ctx, [y, H + x]) === PROP_CONTRA) {
          grid[cell] = v === FILLED ? EMPTY : FILLED;
          moved = true;
          seeds = [y, H + x];
          break;
        }
        if (trials >= probeBudget) break;
      }
      if (moved) break;
    }
    if (!moved) return PROP_OK;
    if (trials >= probeBudget) return propagate(puz, grid, ctx, seeds);
  }
}

// Verification order for a batch: unknown cells in the rows/columns the
// batch touched first (a wrong fix shows up nearest to itself), then the
// remaining unknown cells, both in row-major order.
function verificationOrder(puz, grid, batch) {
  const W = puz.width, H = puz.height;
  const touchedRows = new Uint8Array(H), touchedCols = new Uint8Array(W);
  for (const cell of batch) { touchedRows[Math.floor(cell / W)] = 1; touchedCols[cell % W] = 1; }
  const near = [], far = [];
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    if (touchedRows[Math.floor(cell / W)] || touchedCols[cell % W]) near.push(cell);
    else far.push(cell);
  }
  return near.concat(far);
}

// ------------------------------------------------------------- search
// Depth-first search over single-cell branches, propagating at every node.
// `budget` is a deterministic node budget shared by the whole call.
function search(puz, grid, ctx, budget, local, seeds, depth) {
  const W = puz.width, H = puz.height;
  budget.nodes++;
  local.nodes++;
  stats.nodes++;
  if (budget.nodes > budget.limit || local.nodes > local.limit || workExceeded()) return null;
  const g = grid.slice();
  const r = propagate(puz, g, ctx, seeds);
  if (r === PROP_CONTRA) return null;
  if (r === PROP_SOLVED) return g;
  // Fresh BP beliefs at the top of the tree (warm-started, a few sweeps):
  // after a branch the old beliefs can mislead the next choice.
  if (depth <= 1 && ctx.hasBelief) runBP(puz, g, ctx, 8, 0.1);
  // Branch on the unknown cell whose belief is closest to 1/2 (BP ran:
  // ctx.belief is fresh at the root, stale deeper — still a good order),
  // else the combined row/column line marginal. Most likely value first.
  let best = -1, bestScore = Infinity, bestP = 0.5;
  for (let cell = 0; cell < g.length; cell++) {
    if (g[cell] !== UNKNOWN) continue;
    let p;
    if (ctx.hasBelief) {
      p = ctx.belief[cell];
    } else {
      const pr = ctx.rowMarg[cell], pc = ctx.colMarg[cell];
      const a = pr <= 0 ? 0 : pr >= 1 ? 1e9 : pr / (1 - pr);
      const b = pc <= 0 ? 0 : pc >= 1 ? 1e9 : pc / (1 - pc);
      const odds = a * b;
      p = odds / (1 + odds);
    }
    const score = Math.abs(p - 0.5);
    if (score < bestScore) { bestScore = score; best = cell; bestP = p; }
  }
  if (best < 0) return null; // should not happen (PROP_SOLVED covers it)
  const first = bestP >= 0.5 ? FILLED : EMPTY;
  const by = Math.floor(best / W), bx = best % W;
  for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
    const g2 = g.slice();
    g2[best] = v;
    const res = search(puz, g2, ctx, budget, local, [by, H + bx], depth + 1);
    if (res) return res;
    if (budget.nodes > budget.limit || local.nodes > local.limit || workExceeded()) return null;
  }
  return null;
}

// Solve one puzzle. `budget` is the shared deterministic node budget.
// Returns a complete grid (Int8Array) or null when the budget ran out.
function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Solve one puzzle. `budget` is the shared global node budget; `local`
// is this puzzle's own node budget, so one hard puzzle cannot starve the
// rest of the set. Returns a complete grid or null when a budget ran out.
function solvePuzzle(puz, budget, local, probeBudget) {
  const ctx = makeCtx(puz);
  const grid = new Int8Array(puz.width * puz.height);
  let r = propagate(puz, grid, ctx, null);
  if (r === PROP_SOLVED) return grid;
  // Adaptive probing: a short round first; extend only if it pays off.
  const unkBefore = countUnknown(grid);
  r = probe(puz, grid, ctx, 800);
  if (r === PROP_SOLVED) return grid;
  if (r === PROP_CONTRA) return null;
  if (unkBefore - countUnknown(grid) >= 20) {
    r = probe(puz, grid, ctx, probeBudget);
    if (r === PROP_SOLVED) return grid;
    if (r === PROP_CONTRA) return null;
  }
  if (STATS) console.error(`[stats]   after probe: result=${r} unknown=${countUnknown(grid)}/${grid.length}`);
  // Alternate BP decimation and probing until neither makes progress:
  // probing is weak on the raw puzzle but strong once decimation has
  // tightened the constraints to a small unknown core, and vice versa.
  // A contradiction here means decimation guessed wrong somewhere the
  // batch verification missed: roll back to before decimation and let
  // the DFS have the (sound) propagated grid instead of a poisoned one.
  const preDec = grid.slice();
  for (let cycle = 0; cycle < 8; cycle++) {
    const d = decimate(puz, grid, ctx, budget);
    if (STATS) console.error(`[stats]   decimate cycle ${cycle}: ${d} unknown=${countUnknown(grid)}/${grid.length}`);
    if (d === 'solved') return grid;
    if (d === 'contra') { grid.set(preDec); break; }
    const unkBefore = countUnknown(grid);
    if (unkBefore === 0) return grid;
    const rp = probe(puz, grid, ctx, 4 * unkBefore + 100);
    if (STATS) console.error(`[stats]   probe cycle ${cycle}: result=${rp} unknown=${countUnknown(grid)}/${grid.length}`);
    if (rp === PROP_SOLVED) return grid;
    if (rp === PROP_CONTRA) { grid.set(preDec); break; }
    if (countUnknown(grid) === unkBefore) break;
  }
  // DFS fallback.
  return search(puz, grid, ctx, budget, local, null, 0);
}

// ---------------------------------------------------------------- main
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return new Puzzle(width, height, rows, cols);
}

function gridText(puz, grid) {
  const out = [];
  for (let y = 0; y < puz.height; y++) {
    let row = '';
    for (let x = 0; x < puz.width; x++) row += grid[y * puz.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One deterministic node budget for the whole set: search nodes are the
// only work that can blow up, and propagation/probing are bounded per
// puzzle by construction. Tunable for local testing via env; the defaults
// keep the run well inside the 60 s wall on one CPU.
const NODE_LIMIT = Number(process.env.NONOGRAM_NODE_LIMIT ?? '200000');
const PER_PUZZLE_NODES = Number(process.env.NONOGRAM_PER_PUZZLE_NODES ?? '3000');
const PROBE_BUDGET = Number(process.env.NONOGRAM_PROBE_BUDGET ?? '6000');
const budget = { nodes: 0, limit: NODE_LIMIT };
const ids = readdirSync(I).sort();
for (let idx = 0; idx < ids.length; idx++) {
  const id = ids[idx];
  // Fair share of the remaining global work budget for this puzzle.
  workCap = workUnits() + (WORK_LIMIT - workUnits()) / (ids.length - idx);
  const puz = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const before = { prop: stats.propCalls, trials: stats.probeTrials, nodes: stats.nodes, bp: stats.bpSweeps };
  const local = { nodes: 0, limit: PER_PUZZLE_NODES };
  // Once the global work budget is spent, later puzzles only get a cheap
  // propagation pass: a valid-format answer, no expensive search, so the
  // run always finishes inside the wall.
  const solved = workExceeded() ? null : solvePuzzle(puz, budget, local, PROBE_BUDGET);
  // Unsolved (budget out) or contradictory: answer the partial grid with
  // unknowns as empty — valid format, zero points, but the run continues.
  const grid = solved ?? (() => {
    const g = new Int8Array(puz.width * puz.height);
    const ctx = makeCtx(puz);
    propagate(puz, g, ctx, null);
    return g;
  })();
  if (STATS) {
    console.error(`[stats] ${id} ${puz.width}x${puz.height} solved=${!!solved} propCalls+${stats.propCalls - before.prop} trials+${stats.probeTrials - before.trials} bpSweeps+${stats.bpSweeps - before.bp} nodes+${stats.nodes - before.nodes} work=${workUnits().toFixed(0)}/${WORK_LIMIT}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
