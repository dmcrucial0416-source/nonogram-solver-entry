// Nonogram solver for make.fun's nonogram-solver-01: exact line deduction by dynamic programming over block
// placements, constraint propagation over rows and columns, and depth-first search with propagation at every
// node. Deterministic by construction: no clock, no randomness; the search is bounded by a fixed node budget
// counted in work, so two executions on the same set write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// Work budget, counted in line analyses (one analyzeLine call = one unit). Counting work, not nodes or
// time, keeps the cut-off identical on every machine and every run: a search that reaches the limit stops,
// and the puzzle is answered with the partial grid, exactly as the house baseline answers unsolved puzzles.
let workUsed = 0;
let workLimit = Infinity;

// ---- Line analysis -------------------------------------------------------------
// For one line (cells: UNKNOWN/FILLED/EMPTY, clue: block lengths), compute with a forward/backward DP over
// states (position, blocks placed) whether the line is feasible, and for every cell whether some feasible
// completion fills it and whether some feasible completion leaves it empty.
// Returns null on contradiction, else { fill: Uint8Array, empty: Uint8Array } of per-cell possibilities.
function analyzeLine(cells, clue) {
  workUsed++;
  const n = cells.length, k = clue.length;
  // Prefix counts so "no EMPTY in [a,b)" and "no FILLED in [a,b)" are O(1).
  const badFill = new Int32Array(n + 1); // cells marked EMPTY block a filled run
  const badEmpty = new Int32Array(n + 1); // cells marked FILLED block an empty cell
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (cells[i] === EMPTY ? 1 : 0);
    badEmpty[i + 1] = badEmpty[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => badFill[b] - badFill[a] === 0;
  const noFilled = (a, b) => badEmpty[b] - badEmpty[a] === 0;
  const W = k + 1;
  const f = new Uint8Array((n + 1) * W); // f[i*W+j]: prefix cells[0..i) consistent with first j blocks, block may start at i
  const g = new Uint8Array((n + 1) * W); // g[i*W+j]: suffix cells[i..n) consistent with blocks j..k-1, block may start at i
  f[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!f[i * W + j]) continue;
      if (i < n && cells[i] !== FILLED) f[(i + 1) * W + j] = 1; // cell i empty
      if (j < k) {
        const L = clue[j], e = i + L;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) f[n * W + j + 1] = 1;
          else if (cells[e] !== FILLED) f[(e + 1) * W + j + 1] = 1; // separator cell e empty
        }
      }
    }
  }
  if (!f[n * W + k]) return null;
  g[n * W + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let ok = false;
      if (i < n && cells[i] !== FILLED && g[(i + 1) * W + j]) ok = true; // cell i empty
      if (!ok && j < k) {
        const L = clue[j], e = i + L;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) { if (g[n * W + j + 1]) ok = true; }
          else if (cells[e] !== FILLED && g[(e + 1) * W + j + 1]) ok = true;
        }
      }
      if (ok) g[i * W + j] = 1;
    }
  }
  const fill = new Uint8Array(n), empty = new Uint8Array(n);
  // Empty possibilities: cell i is the empty step of a feasible path, or the separator after a placed block.
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (f[i * W + j] && g[(i + 1) * W + j]) { empty[i] = 1; break; }
    }
    if (!empty[i]) {
      for (let j = 0; j < k; j++) {
        const s = i - clue[j]; // block j occupies s..i-1, cell i is its separator
        if (s < 0) continue;
        const e = s + clue[j];
        if (e === i && noEmpty(s, e) && f[s * W + j] && g[(e + 1) * W + j + 1]) { empty[i] = 1; break; }
      }
    }
  }
  // Fill possibilities: cell i is covered by block j placed at s on a feasible path.
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (!f[s * W + j] || !noEmpty(s, s + L)) continue;
      const e = s + L;
      const after = e === n ? g[n * W + j + 1] : (cells[e] !== FILLED && g[(e + 1) * W + j + 1]);
      if (!after) continue;
      for (let i = s; i < e; i++) fill[i] = 1;
    }
  }
  return { fill, empty };
}

// Count of feasible completions of a line, capped: used only to pick the most constrained line to branch on.
function countLine(cells, clue, cap) {
  const n = cells.length, k = clue.length;
  const badFill = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) badFill[i + 1] = badFill[i] + (cells[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => badFill[b] - badFill[a] === 0;
  const W = k + 1;
  let cur = new Float64Array(W), nxt = new Float64Array(W);
  // Process position by position with explicit state (pos, blocks placed, prevFilled?) via two layers:
  // layer A: block may start at pos; layer B handled implicitly by block placement jumps. Use DP over (i,j) full table.
  const dp = new Float64Array((n + 1) * W);
  dp[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const v = dp[i * W + j];
      if (!v) continue;
      if (i < n && cells[i] !== FILLED) dp[(i + 1) * W + j] = Math.min(cap, dp[(i + 1) * W + j] + v);
      if (j < k) {
        const L = clue[j], e = i + L;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) dp[n * W + j + 1] = Math.min(cap, dp[n * W + j + 1] + v);
          else if (cells[e] !== FILLED) dp[(e + 1) * W + j + 1] = Math.min(cap, dp[(e + 1) * W + j + 1] + v);
        }
      }
    }
  }
  return dp[n * W + k];
}

// ---- Propagation ---------------------------------------------------------------
// grid: Int8Array(width*height). rows/cols clues. Worklist propagation; returns false on contradiction.
function propagate(grid, W, H, rowClues, colClues, rowDirty, colDirty) {
  const rowLine = new Int8Array(W), colLine = new Int8Array(H);
  while (true) {
    let anyRow = false, anyCol = false;
    for (let y = 0; y < H; y++) if (rowDirty[y]) { anyRow = true; break; }
    for (let x = 0; x < W; x++) if (colDirty[x]) { anyCol = true; break; }
    if (!anyRow && !anyCol) return true;
    if (anyRow) {
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        if (workUsed > workLimit) return false;
        rowDirty[y] = 0;
        for (let x = 0; x < W; x++) rowLine[x] = grid[y * W + x];
        const a = analyzeLine(rowLine, rowClues[y]);
        if (!a) return false;
        for (let x = 0; x < W; x++) {
          if (rowLine[x] !== UNKNOWN) continue;
          let v = UNKNOWN;
          if (a.fill[x] && !a.empty[x]) v = FILLED;
          else if (a.empty[x] && !a.fill[x]) v = EMPTY;
          if (v !== UNKNOWN) { grid[y * W + x] = v; colDirty[x] = 1; }
          else if (!a.fill[x] && !a.empty[x]) return false;
        }
      }
    }
    if (anyCol) {
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        if (workUsed > workLimit) return false;
        colDirty[x] = 0;
        for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
        const a = analyzeLine(colLine, colClues[x]);
        if (!a) return false;
        for (let y = 0; y < H; y++) {
          if (colLine[y] !== UNKNOWN) continue;
          let v = UNKNOWN;
          if (a.fill[y] && !a.empty[y]) v = FILLED;
          else if (a.empty[y] && !a.fill[y]) v = EMPTY;
          if (v !== UNKNOWN) { grid[y * W + x] = v; rowDirty[y] = 1; }
          else if (!a.fill[y] && !a.empty[y]) return false;
        }
      }
    }
  }
}

// Enumerate a line's feasible completions (each a full FILLED/EMPTY pattern), in a fixed order, up to cap.
// Uses the same backward DP as analyzeLine to prune dead ends, so generation never walks an infeasible path.
function enumerateLine(cells, clue, cap) {
  const n = cells.length, k = clue.length;
  const badFill = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) badFill[i + 1] = badFill[i] + (cells[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => badFill[b] - badFill[a] === 0;
  const Wd = k + 1;
  const g = new Uint8Array((n + 1) * Wd);
  g[n * Wd + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let ok = false;
      if (i < n && cells[i] !== FILLED && g[(i + 1) * Wd + j]) ok = true;
      if (!ok && j < k) {
        const L = clue[j], e = i + L;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) { if (g[n * Wd + j + 1]) ok = true; }
          else if (cells[e] !== FILLED && g[(e + 1) * Wd + j + 1]) ok = true;
        }
      }
      if (ok) g[i * Wd + j] = 1;
    }
  }
  const out = [];
  const pat = new Int8Array(n);
  const gen = (i, j) => {
    if (out.length >= cap) return;
    if (i === n) { if (j === k) out.push(Int8Array.from(pat)); return; }
    if (j < k) {
      const L = clue[j], e = i + L;
      if (e <= n && noEmpty(i, e)) {
        const sepOk = e === n || cells[e] !== FILLED;
        const afterOk = e === n ? g[n * Wd + j + 1] : g[(e + 1) * Wd + j + 1];
        if (sepOk && afterOk) {
          for (let t = i; t < e; t++) pat[t] = FILLED;
          if (e < n) pat[e] = EMPTY;
          gen(e === n ? n : e + 1, j + 1);
          if (out.length >= cap) return;
        }
      }
    }
    if (cells[i] !== FILLED && g[(i + 1) * Wd + j]) { pat[i] = EMPTY; gen(i + 1, j); }
  };
  gen(0, 0);
  return out;
}

// ---- Search --------------------------------------------------------------------
// Depth-first: propagate, then branch over every feasible completion of the most constrained line (fewest
// completions, counted by DP with a cap). budget is a shared {nodes} counter; exceeding it aborts the search
// deterministically (same count on every run).
const BRANCH_CAP = 64;
function solve(grid, W, H, rowClues, colClues, budget) {
  const rowDirty = new Uint8Array(H).fill(1), colDirty = new Uint8Array(W).fill(1);
  if (!propagate(grid, W, H, rowClues, colClues, rowDirty, colDirty)) return false;
  let firstUnknown = -1;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { firstUnknown = i; break; }
  if (firstUnknown === -1) return true;
  if (workUsed > workLimit) return false;
  // Find the most constrained line cheaply: the one with the fewest unknown cells (a full completion count
  // for every line at every node costs more than the search it saves). Its completions are counted once,
  // for that line alone, when deciding how to branch on it.
  let best = null; // {unknowns, isRow, index}
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0 && (!best || u < best.unknowns)) best = { unknowns: u, isRow: true, index: y };
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0 && (!best || u < best.unknowns)) best = { unknowns: u, isRow: false, index: x };
  }
  const saved = Int8Array.from(grid);
  let bestCount = Infinity;
  if (best) {
    const cells = new Int8Array(best.isRow ? W : H);
    if (best.isRow) { for (let x = 0; x < W; x++) cells[x] = grid[best.index * W + x]; }
    else { for (let y = 0; y < H; y++) cells[y] = grid[y * W + best.index]; }
    bestCount = countLine(cells, best.isRow ? rowClues[best.index] : colClues[best.index], BRANCH_CAP + 1);
  }
  if (best && bestCount <= BRANCH_CAP) {
    // Branch over the line's completions.
    const cells = new Int8Array(best.isRow ? W : H);
    if (best.isRow) { for (let x = 0; x < W; x++) cells[x] = grid[best.index * W + x]; }
    else { for (let y = 0; y < H; y++) cells[y] = grid[y * W + best.index]; }
    const patterns = enumerateLine(cells, best.isRow ? rowClues[best.index] : colClues[best.index], BRANCH_CAP);
    for (const pat of patterns) {
      grid.set(saved);
      if (best.isRow) { for (let x = 0; x < W; x++) grid[best.index * W + x] = pat[x]; }
      else { for (let y = 0; y < H; y++) grid[y * W + best.index] = pat[y]; }
      if (solve(grid, W, H, rowClues, colClues, budget)) return true;
      if (workUsed > workLimit) { grid.set(saved); return false; }
    }
    grid.set(saved);
    return false;
  }
  // Fallback: every line has many completions; branch on one cell of the line with fewest unknowns.
  let bestUnknowns = Infinity, branchIdx = firstUnknown;
  for (let y = 0; y < H; y++) {
    let u = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { u++; if (first < 0) first = y * W + x; }
    if (u > 0 && u < bestUnknowns) { bestUnknowns = u; branchIdx = first; }
  }
  for (const v of [FILLED, EMPTY]) {
    grid.set(saved);
    grid[branchIdx] = v;
    if (solve(grid, W, H, rowClues, colClues, budget)) return true;
    if (workUsed > workLimit) { grid.set(saved); return false; }
  }
  grid.set(saved);
  return false;
}

// ---- Entry ---------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  const rowClues = lines.slice(1, 1 + H).map(clue);
  const colClues = lines.slice(1 + H, 1 + H + W).map(clue);
  const grid = new Int8Array(W * H);
  // A fixed work budget per puzzle (90,000 line analyses): the puzzles this search can solve, it solves
  // far inside the budget; the budget only bounds the time spent on the rest, so the whole set stays well
  // inside the 60-second wall on any machine, identically on every run.
  workUsed = 0;
  workLimit = 90000;
  const budget = { nodes: 0, max: 0 };
  solve(grid, W, H, rowClues, colClues, budget);
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
