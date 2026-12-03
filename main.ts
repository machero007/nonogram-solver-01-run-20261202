// Nonogram solver — written from scratch for the make.fun bounty
// "Build the best nonogram solver, 2 December 2026".
//
// Approach (designed for this entry):
//  * Grid cells: 0 = unknown, 1 = filled, 2 = empty.
//  * Line solver: for one line, two small dynamic programs decide, for
//    every cell, whether it can be filled and whether it can be empty in
//    some placement consistent with the clue and the known cells. A cell
//    that can only take one value is forced. This is polynomial, so even
//    the 70-cell lines stay cheap no matter how many placements exist.
//  * Propagation: a worklist iterates rows and columns to a fixed point
//    and reports contradictions.
//  * Search: when propagation stalls, branch on the most constrained line
//    (fewest consistent placements, counted by a capped DP). If the count
//    is small, try each of its placements in deterministic order; if it is
//    large, branch on a single cell instead. Before branching, probe the
//    chosen line: try both values of each unknown cell with propagation
//    only, and force the value whose opposite contradicts. Probing runs
//    at every search node, since on these puzzles it is what makes the
//    search move at all.
//  * Determinism: the search is cut off by a fixed node budget per puzzle
//    (a function of puzzle size only). No clock, no randomness anywhere, so
//    two runs write byte-identical outputs. The only environment read is
//    where the input/output mounts live (see below); it never changes
//    what the solver computes.
//
// Input/output locations. The grader mounts the set at /input and takes
// answers from /output; under the kit's process driver (and the harness's
// other local runs) the same mounts arrive as environment variables
// instead (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR), with /input and
// /output as the fallback.
//
// Run: node main.ts — reads <input>/i001..i010/puzzle.txt, writes
// <output>/<id>/solution.txt. Node 22+ with native type stripping;
// erasable TypeScript only, node built-ins only.

import * as fs from "node:fs";
import * as path from "node:path";

const INPUT_DIR: string = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const IDS: string[] = [
  "i001", "i002", "i003", "i004", "i005",
  "i006", "i007", "i008", "i009", "i010",
];

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text: string): Puzzle {
  const lines: string[] = text.split(/\r?\n/);
  let at = 0;
  while (at < lines.length && lines[at].trim() === "") at++;
  const head: string[] = lines[at++].trim().split(/\s+/);
  const w: number = parseInt(head[0], 10);
  const h: number = parseInt(head[1], 10);
  const clue = (s: string): number[] => {
    const t: string = s.trim();
    if (t === "" || t === "0") return [];
    return t.split(/\s+/).map((x: string): number => parseInt(x, 10));
  };
  const rows: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(clue(lines[at++] ?? "0"));
  const cols: number[][] = [];
  for (let c = 0; c < w; c++) cols.push(clue(lines[at++] ?? "0"));
  return { w, h, rows, cols };
}

function cluesOf(grid: Uint8Array, w: number, h: number, row: boolean, idx: number): number[] {
  const out: number[] = [];
  let run = 0;
  const n: number = row ? w : h;
  for (let i = 0; i < n; i++) {
    const v: number = row ? grid[idx * w + i] : grid[i * w + idx];
    if (v === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verify(grid: Uint8Array, p: Puzzle): boolean {
  for (let r = 0; r < p.h; r++) {
    if (!sameClue(cluesOf(grid, p.w, p.h, true, r), p.rows[r])) return false;
  }
  for (let c = 0; c < p.w; c++) {
    if (!sameClue(cluesOf(grid, p.w, p.h, false, c), p.cols[c])) return false;
  }
  return true;
}

// Reusable scratch for the line DP tables. solveLine is never re-entered
// (propagation calls it strictly sequentially), so one shared set of
// buffers is safe and avoids allocating four tables per line solve —
// which, at hundreds of line solves per propagation, was the dominant
// cost. The caller (propagate) consumes `forced` before the next call.
const LS: {
  pref: Uint8Array; prefC: Uint8Array; suff: Uint8Array; suffC: Uint8Array;
  canEmpty: Uint8Array; canFill: Uint8Array; forced: Uint8Array;
  tableCap: number; lineCap: number;
} = {
  pref: new Uint8Array(0), prefC: new Uint8Array(0),
  suff: new Uint8Array(0), suffC: new Uint8Array(0),
  canEmpty: new Uint8Array(0), canFill: new Uint8Array(0),
  forced: new Uint8Array(0), tableCap: 0, lineCap: 0,
};
const CNT: { buf: Float64Array; cap: number } = { buf: new Float64Array(0), cap: 0 };

function ensureLineScratch(n: number, m: number): void {
  const needTable: number = (n + 1) * (m + 1);
  if (needTable > LS.tableCap) {
    LS.tableCap = needTable;
    LS.pref = new Uint8Array(needTable);
    LS.prefC = new Uint8Array(needTable);
    LS.suff = new Uint8Array(needTable);
    LS.suffC = new Uint8Array(needTable);
  } else {
    LS.pref.fill(0);
    LS.prefC.fill(0);
    LS.suff.fill(0);
    LS.suffC.fill(0);
  }
  if (n > LS.lineCap) {
    LS.lineCap = n;
    LS.canEmpty = new Uint8Array(n);
    LS.canFill = new Uint8Array(n);
    LS.forced = new Uint8Array(n);
  } else {
    LS.canEmpty.fill(0);
    LS.canFill.fill(0);
    LS.forced.fill(0);
  }
}
//
// Tables (m = number of blocks, n = line length):
//   pref[i][j]  = first j blocks fit in cells [0, i) (any ending)
//   prefC[i][j] = first j blocks fit in cells [0, i) and cell i-1 is empty
//                 (i == 0: vacuously true for j == 0)
//   suff[i][j]  = blocks j..m-1 fit in cells [i, n) (any starting)
//   suffC[i][j] = blocks j..m-1 fit in cells [i, n) and cell i is empty
//                 (i == n: vacuously true for j == m)
// A cell p can be empty iff some j has pref[p][j] && suff[p+1][j].
// A cell p can be filled iff some block j placed at [s, s+c) covers p,
// with prefC[s][j] (clean gap before) and suffC[s+c][j+1] (clean gap
// after), and no known cell inside the block contradicts it.

interface LineResult {
  contradiction: boolean;
  // forced[i]: 0 = no info, FILLED, EMPTY
  forced: Uint8Array;
}

function solveLine(n: number, clue: number[], known: Uint8Array): LineResult {
  const m: number = clue.length;
  const W: number = m + 1;
  ensureLineScratch(n, m);
  const forced: Uint8Array = LS.forced;
  const pref: Uint8Array = LS.pref;
  const prefC: Uint8Array = LS.prefC;
  const suff: Uint8Array = LS.suff;
  const suffC: Uint8Array = LS.suffC;
  const canEmpty: Uint8Array = LS.canEmpty;
  const canFill: Uint8Array = LS.canFill;

  pref[0] = 1;
  prefC[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * W] = known[i - 1] !== FILLED && pref[(i - 1) * W] ? 1 : 0;
    prefC[i * W] = known[i - 1] !== FILLED && prefC[(i - 1) * W] ? 1 : 0;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      let v = 0;
      if (known[i - 1] !== FILLED && pref[(i - 1) * W + j]) v = 1;
      if (!v) {
        const c: number = clue[j - 1];
        if (i - c >= 0) {
          let ok = true;
          for (let t = i - c; t < i; t++) {
            if (known[t] === EMPTY) { ok = false; break; }
          }
          if (ok) {
            // prefix before the gap cell at i-c-1 (empty prefix when the
            // block starts at 0, which needs j-1 == 0)
            const before: number = i - c === 0
              ? (j - 1 === 0 ? 1 : 0)
              : (known[i - c - 1] !== FILLED ? pref[(i - c - 1) * W + (j - 1)] : 0);
            if (before) v = 1;
          }
        }
      }
      pref[i * W + j] = v;
    }
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      let v = 0;
      // cell i-1 empty, prefix before it clean
      if (known[i - 1] !== FILLED && prefC[(i - 1) * W + j]) v = 1;
      if (!v) {
        // block j-1 ends at i-1: occupies [s, i-1), cell i-1 empty (gap)
        const c: number = clue[j - 1];
        const s: number = i - 1 - c;
        if (s >= 0 && known[i - 1] !== FILLED) {
          let ok = true;
          for (let t = s; t < i - 1; t++) {
            if (known[t] === EMPTY) { ok = false; break; }
          }
          if (ok && prefC[s * W + (j - 1)]) v = 1;
        }
      }
      prefC[i * W + j] = v;
    }
  }
  suff[n * W + m] = 1;
  suffC[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= m; j++) {
      let v = 0;
      // cell i empty, rest of the suffix after it
      if (known[i] !== FILLED && suff[(i + 1) * W + j]) v = 1;
      if (!v && j < m) {
        // block j starts at i: occupies [i, i+c)
        const c: number = clue[j];
        const e: number = i + c;
        if (e <= n) {
          let ok = true;
          for (let t = i; t < e; t++) {
            if (known[t] === EMPTY) { ok = false; break; }
          }
          if (ok) {
            const after: number = e === n
              ? (j + 1 === m ? 1 : 0)
              : (known[e] !== FILLED ? suff[(e + 1) * W + (j + 1)] : 0);
            if (after) v = 1;
          }
        }
      }
      suff[i * W + j] = v;
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= m; j++) {
      let v = 0;
      // cell i empty, suffix after it clean
      if (known[i] !== FILLED && suffC[(i + 1) * W + j]) v = 1;
      if (!v && j < m) {
        // block j starts at i+1: occupies [i+1, i+1+c), cell i empty (gap)
        const c: number = clue[j];
        const s: number = i + 1;
        const e: number = s + c;
        if (e <= n && known[i] !== FILLED) {
          let ok = true;
          for (let t = s; t < e; t++) {
            if (known[t] === EMPTY) { ok = false; break; }
          }
          if (ok && suffC[e * W + (j + 1)]) v = 1;
        }
      }
      suffC[i * W + j] = v;
    }
  }

  if (!pref[n * W + m]) return { contradiction: true, forced };

  // canEmpty[p]: some j with pref[p][j] && suff[p+1][j] — the first j
  // blocks fit before p and the rest fit after p (either side may end or
  // start right at p, since p itself is the empty gap).
  for (let p = 0; p < n; p++) {
    if (known[p] === FILLED) continue;
    for (let j = 0; j <= m; j++) {
      if (pref[p * W + j] && suff[(p + 1) * W + j]) { canEmpty[p] = 1; break; }
    }
  }
  // canFill[p]: some block j placed at [s, s+c) covering p
  for (let j = 0; j < m; j++) {
    const c: number = clue[j];
    for (let s = 0; s + c <= n; s++) {
      if (!prefC[s * W + j] || !suffC[(s + c) * W + (j + 1)]) continue;
      let ok = true;
      for (let t = s; t < s + c; t++) {
        if (known[t] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      for (let t = s; t < s + c; t++) canFill[t] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    if (known[p] !== UNKNOWN) continue;
    if (canFill[p] && !canEmpty[p]) forced[p] = FILLED;
    else if (canEmpty[p] && !canFill[p]) forced[p] = EMPTY;
    else if (!canFill[p] && !canEmpty[p]) return { contradiction: true, forced };
  }
  return { contradiction: false, forced };
}

// Count consistent placements of a line, capped at cap (saturating).
function countPlacements(n: number, clue: number[], known: Uint8Array, cap: number): number {
  const m: number = clue.length;
  const W: number = m + 1;
  const need: number = (n + 1) * W;
  if (need > CNT.cap) {
    CNT.cap = need;
    CNT.buf = new Float64Array(need);
  } else {
    CNT.buf.fill(0);
  }
  const cnt: Float64Array = CNT.buf;
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    cnt[i * W] = known[i - 1] !== FILLED ? cnt[(i - 1) * W] : 0;
    if (cnt[i * W] > cap) cnt[i * W] = cap;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      let v = 0;
      if (known[i - 1] !== FILLED) v += cnt[(i - 1) * W + j];
      const c: number = clue[j - 1];
      if (i - c >= 0) {
        let ok = true;
        for (let t = i - c; t < i; t++) {
          if (known[t] === EMPTY) { ok = false; break; }
        }
        if (ok) {
          const before: number = i - c === 0
            ? (j - 1 === 0 ? 1 : 0)
            : (known[i - c - 1] !== FILLED ? cnt[(i - c - 1) * W + (j - 1)] : 0);
          v += before;
        }
      }
      cnt[i * W + j] = v > cap ? cap : v;
    }
  }
  return cnt[n * W + m];
}

// Enumerate all consistent placements of a line (full 0/1 rows), in
// deterministic leftmost-first order. Caller guarantees the count is
// small. Each placement is a Uint8Array of length n (1 filled, 0 empty).
function enumPlacements(n: number, clue: number[], known: Uint8Array, cap: number): Uint8Array[] {
  const m: number = clue.length;
  const out: Uint8Array[] = [];
  const cur: Uint8Array = new Uint8Array(n);
  // suffix sums of remaining block lengths, for the loop bound
  const remMin: number[] = new Array<number>(m + 1).fill(0);
  // remMin[j] = shortest span of blocks j..m-1 including the gaps between
  // them, but no trailing gap after the last block.
  for (let j = m - 1; j >= 0; j--) {
    remMin[j] = clue[j] + (j + 1 < m ? 1 + remMin[j + 1] : 0);
  }
  const rec = (j: number, pos: number): void => {
    if (out.length >= cap) return;
    if (j === m) {
      for (let t = pos; t < n; t++) {
        if (known[t] === FILLED) return;
      }
      out.push(cur.slice());
      return;
    }
    const c: number = clue[j];
    // block j starts at s; must leave room for the rest: s + remMin[j] <= n
    // (remMin includes this block plus one gap per later block)
    for (let s = pos; s + remMin[j] <= n; s++) {
      // cells [pos, s) become empty: none may be known filled
      let ok = true;
      for (let t = pos; t < s; t++) {
        if (known[t] === FILLED) { ok = false; break; }
      }
      if (!ok) break; // any larger s still covers this filled cell
      for (let t = s; t < s + c; t++) {
        if (known[t] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (s + c < n && known[s + c] === FILLED) continue; // gap after block
      for (let t = s; t < s + c; t++) cur[t] = 1;
      rec(j + 1, s + c + 1);
      for (let t = s; t < s + c; t++) cur[t] = 0;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation (worklist to a fixed point)
// ---------------------------------------------------------------------------

// Read one line out of the grid into a scratch buffer.
function readLine(grid: Uint8Array, p: Puzzle, isRow: boolean, idx: number, buf: Uint8Array): void {
  if (isRow) {
    for (let i = 0; i < p.w; i++) buf[i] = grid[idx * p.w + i];
  } else {
    for (let i = 0; i < p.h; i++) buf[i] = grid[i * p.w + idx];
  }
}

function writeLine(grid: Uint8Array, p: Puzzle, isRow: boolean, idx: number, line: Uint8Array): void {
  if (isRow) {
    for (let i = 0; i < p.w; i++) grid[idx * p.w + i] = line[i];
  } else {
    for (let i = 0; i < p.h; i++) grid[i * p.w + idx] = line[i];
  }
}

// Propagate to a fixed point. Returns false on contradiction.
// `seeds` lists the lines to start from (null = all lines). A line only
// needs re-solving when one of its cells changed, so after a single-cell
// change only the two lines through that cell are seeded; the fixed point
// reached is the same as from a full sweep, but far cheaper.
// `scratch` is a reusable line buffer of length max(w, h).
function propagate(grid: Uint8Array, p: Puzzle, scratch: Uint8Array, seeds: number[] | null): boolean {
  const totalLines: number = p.h + p.w;
  const queue: number[] = [];
  const inQueue: Uint8Array = new Uint8Array(totalLines);
  const seedList: number[] | null = seeds;
  if (seedList === null) {
    for (let i = 0; i < totalLines; i++) { queue.push(i); inQueue[i] = 1; }
  } else {
    for (const i of seedList) {
      if (!inQueue[i]) { queue.push(i); inQueue[i] = 1; }
    }
  }
  let head = 0;
  while (head < queue.length) {
    const li: number = queue[head++];
    inQueue[li] = 0;
    const isRow: boolean = li < p.h;
    const idx: number = isRow ? li : li - p.h;
    const n: number = isRow ? p.w : p.h;
    const clue: number[] = isRow ? p.rows[idx] : p.cols[idx];
    readLine(grid, p, isRow, idx, scratch);
    const res: LineResult = solveLine(n, clue, scratch);
    if (res.contradiction) return false;
    for (let i = 0; i < n; i++) {
      if (res.forced[i] !== UNKNOWN && scratch[i] === UNKNOWN) {
        const pos: number = isRow ? idx * p.w + i : i * p.w + idx;
        grid[pos] = res.forced[i];
        const other: number = isRow ? p.h + i : i;
        if (!inQueue[other]) { queue.push(other); inQueue[other] = 1; }
      }
    }
  }
  return true;
}

function countUnknown(grid: Uint8Array): number {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  return u;
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

// Branch-line choice must see the TRUE placement counts (up to 1e8), not
// a small cap that ties every hard line together and makes the choice
// degenerate to the first line scanned.
const BRANCH_COUNT_CAP = 100000000;
const PROBE_CELLS_PER_NODE = 40;
// Branch on line placements when the line has at most this many
// placements. A whole-line placement sets dozens of cells at once, so a
// wrong one is usually refuted by a single propagation — but only when
// the line is genuinely constrained; with hundreds of placements the
// enumeration order dominates and single-cell branching with probing
// does better. Above this cap the line is left to single-cell branching.
const PLACEMENT_CAP = 256;

interface SearchState {
  nodes: number; // deterministic work counter
  budget: number; // max nodes for this puzzle
  exhausted: boolean;
}

function budgetFor(p: Puzzle): number {
  const cells: number = p.w * p.h;
  let b: number = 2500 + Math.floor(cells / 2);
  if (b > 7000) b = 7000;
  return b;
}

// Pick the most constrained line that still has unknown cells.
// Returns { isRow, idx, count } or null when no unknown cells remain.
// Two passes: first find the smallest unknown count over all lines, then
// count placements only for lines near that minimum (placement counts are
// what we branch on, but counting every line at every node is wasteful).
function pickBranchLine(grid: Uint8Array, p: Puzzle, scratch: Uint8Array): { isRow: boolean; idx: number; count: number } | null {
  let minUnknown = Number.POSITIVE_INFINITY;
  const unknowns: number[] = new Array<number>(p.h + p.w).fill(0);
  for (let li = 0; li < p.h + p.w; li++) {
    const isRow: boolean = li < p.h;
    const idx: number = isRow ? li : li - p.h;
    const n: number = isRow ? p.w : p.h;
    readLine(grid, p, isRow, idx, scratch);
    let u = 0;
    for (let i = 0; i < n; i++) if (scratch[i] === UNKNOWN) u++;
    unknowns[li] = u;
    if (u > 0 && u < minUnknown) minUnknown = u;
  }
  if (minUnknown === Number.POSITIVE_INFINITY) return null;
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  for (let li = 0; li < p.h + p.w; li++) {
    const u: number = unknowns[li];
    if (u === 0 || u > minUnknown + 4) continue;
    const isRow: boolean = li < p.h;
    const idx: number = isRow ? li : li - p.h;
    const n: number = isRow ? p.w : p.h;
    const clue: number[] = isRow ? p.rows[idx] : p.cols[idx];
    readLine(grid, p, isRow, idx, scratch);
    const c: number = countPlacements(n, clue, scratch, BRANCH_COUNT_CAP);
    if (best === null || c < best.count) {
      best = { isRow, idx, count: c };
      if (c <= 2) break; // cannot do better than a forced binary choice
    }
  }
  return best;
}

// Try both values of one cell with propagation only; returns
// FILLED/EMPTY if one side contradicts (so the other is forced),
// UNKNOWN if neither contradicts, or -1 if both contradict.
function probeCell(grid: Uint8Array, p: Puzzle, pos: number, st: SearchState, scratch: Uint8Array): number {
  let contradictionFilled = false;
  let contradictionEmpty = false;
  const rowLine: number = Math.floor(pos / p.w);
  const colLine: number = p.h + (pos % p.w);
  for (const v of [FILLED, EMPTY]) {
    if (st.nodes >= st.budget) { st.exhausted = true; return UNKNOWN; }
    st.nodes++;
    const trial: Uint8Array = grid.slice();
    trial[pos] = v;
    if (!propagate(trial, p, scratch, [rowLine, colLine])) {
      if (v === FILLED) contradictionFilled = true;
      else contradictionEmpty = true;
    }
  }
  if (contradictionFilled && contradictionEmpty) return -1;
  if (contradictionFilled) return EMPTY;
  if (contradictionEmpty) return FILLED;
  return UNKNOWN;
}

function search(grid: Uint8Array, p: Puzzle, st: SearchState, scratch: Uint8Array, seeds: number[] | null, depth: number): Uint8Array | null {
  // Safety valve: the grader runs plain `node main.ts`, so the call stack
  // is limited; never let recursion run away (a crash scores zero on
  // everything). Depth counts branching levels, not cells. Single-cell
  // guesses barely constrain these puzzles, so dives hundreds deep find
  // no contradiction; cap depth so the search backtracks to try the next
  // option instead. This only prunes this branch (plain return null) — it
  // must NOT set exhausted, or one deep dive would abort the whole search.
  if (depth > 200) return null;
  if (st.nodes >= st.budget) { st.exhausted = true; return null; }
  st.nodes++;
  if (!propagate(grid, p, scratch, seeds)) return null;
  if (countUnknown(grid) === 0) {
    return verify(grid, p) ? grid : null;
  }
  if (st.nodes >= st.budget) { st.exhausted = true; return null; }

  // At the root, measure how constrained this puzzle is: the smallest
  // placement count over all lines. When every line has tens of thousands
  // of placements, line-placement branching cannot reach the planted
  // placement within any affordable budget, so cap this puzzle's budget
  // low and fail fast — the wall budget is shared by all ten puzzles.
  if (depth === 0) {
    let minCount = Number.POSITIVE_INFINITY;
    for (let li = 0; li < p.h + p.w; li++) {
      const isRow: boolean = li < p.h;
      const idx: number = isRow ? li : li - p.h;
      const n: number = isRow ? p.w : p.h;
      const clue: number[] = isRow ? p.rows[idx] : p.cols[idx];
      readLine(grid, p, isRow, idx, scratch);
      const c: number = countPlacements(n, clue, scratch, 100000);
      if (c < minCount) minCount = c;
    }
    if (minCount > 50000 && st.budget > 1200) st.budget = 1200;
  }

  // Probing: on the most constrained line, try both values of each
  // unknown cell; a one-sided contradiction forces the other value.
  // Repeat while probes keep forcing cells (bounded by the node budget).
  // Probing runs at every search node: on these puzzles it is what makes
  // the search move at all, and capping it to the root alone leaves the
  // search diving without guidance. At most PROBE_CELLS_PER_NODE cells
  // per node.
  for (;;) {
    const branch = pickBranchLine(grid, p, scratch);
    if (branch === null) {
      return verify(grid, p) ? grid : null;
    }
    const n: number = branch.isRow ? p.w : p.h;
    let forcedAny = false;
    let bothDead = false;
    let probed = 0;
    for (let i = 0; i < n; i++) {
      const pos: number = branch.isRow ? branch.idx * p.w + i : i * p.w + branch.idx;
      if (grid[pos] !== UNKNOWN) continue;
      if (probed >= PROBE_CELLS_PER_NODE) break;
      probed++;
      const r: number = probeCell(grid, p, pos, st, scratch);
      if (r === -1) { bothDead = true; break; }
      if (r !== UNKNOWN) {
        grid[pos] = r;
        forcedAny = true;
        if (!propagate(grid, p, scratch, [Math.floor(pos / p.w), p.h + (pos % p.w)])) return null;
        break; // line changed; re-pick the branch line
      }
      if (st.exhausted) return null;
    }
    if (bothDead) return null;
    if (!forcedAny) break;
    if (st.nodes >= st.budget) { st.exhausted = true; return null; }
  }

  // Branch on the most constrained line.
  const branch = pickBranchLine(grid, p, scratch);
  if (branch === null) return verify(grid, p) ? grid : null;
  const isRow: boolean = branch.isRow;
  const idx: number = branch.idx;
  const n: number = isRow ? p.w : p.h;
  const clue: number[] = isRow ? p.rows[idx] : p.cols[idx];
  readLine(grid, p, isRow, idx, scratch);

  if (branch.count <= PLACEMENT_CAP) {
    const placements: Uint8Array[] = enumPlacements(n, clue, scratch, PLACEMENT_CAP);
    for (const pl of placements) {
      if (st.nodes >= st.budget) { st.exhausted = true; return null; }
      const next: Uint8Array = grid.slice();
      // Seed only the perpendicular lines through cells this placement
      // actually changes (the branch line itself is fully set and was
      // enumerated consistent with its clue).
      const seeds: number[] = [];
      for (let i = 0; i < n; i++) {
        const pos: number = isRow ? idx * p.w + i : i * p.w + idx;
        if (grid[pos] === UNKNOWN) {
          seeds.push(isRow ? p.h + i : i);
        }
      }
      writeLine(next, p, isRow, idx, pl);
      const solved: Uint8Array | null = search(next, p, st, scratch, seeds, depth + 1);
      if (solved !== null) return solved;
      if (st.exhausted) return null;
    }
    return null;
  }

  // Too many placements: branch on a single cell of this line.
  let cellPos = -1;
  for (let i = 0; i < n; i++) {
    const pos: number = isRow ? idx * p.w + i : i * p.w + idx;
    if (grid[pos] === UNKNOWN) { cellPos = pos; break; }
  }
  if (cellPos < 0) return verify(grid, p) ? grid : null;
  for (const v of [FILLED, EMPTY]) {
    if (st.nodes >= st.budget) { st.exhausted = true; return null; }
    const next: Uint8Array = grid.slice();
    next[cellPos] = v;
    const solved: Uint8Array | null = search(next, p, st, scratch, [Math.floor(cellPos / p.w), p.h + (cellPos % p.w)], depth + 1);
    if (solved !== null) return solved;
    if (st.exhausted) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function solvePuzzle(p: Puzzle): { grid: Uint8Array; solved: boolean; nodes: number; exhausted: boolean; unknownLeft: number } {
  const grid: Uint8Array = new Uint8Array(p.w * p.h);
  const scratch: Uint8Array = new Uint8Array(Math.max(p.w, p.h));
  const st: SearchState = { nodes: 0, budget: budgetFor(p), exhausted: false };
  const solvedGrid: Uint8Array | null = search(grid, p, st, scratch, null, 0);
  if (solvedGrid !== null) {
    return { grid: solvedGrid, solved: true, nodes: st.nodes, exhausted: false, unknownLeft: 0 };
  }
  // Best effort: propagate the fresh grid once more and complete unknowns
  // with '.' so the output is always in the required format.
  const best: Uint8Array = grid;
  propagate(best, p, scratch, null);
  const unknownLeft: number = countUnknown(best);
  return { grid: best, solved: false, nodes: st.nodes, exhausted: st.exhausted, unknownLeft };
}

function writeSolution(id: string, p: Puzzle, grid: Uint8Array): void {
  const dir: string = path.join(OUTPUT_DIR, id);
  fs.mkdirSync(dir, { recursive: true });
  const lines: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s = "";
    for (let c = 0; c < p.w; c++) {
      s += grid[r * p.w + c] === FILLED ? "#" : ".";
    }
    lines.push(s);
  }
  fs.writeFileSync(path.join(dir, "solution.txt"), lines.join("\n") + "\n", "utf8");
}

function main(): void {
  for (const id of IDS) {
    let text: string;
    try {
      text = fs.readFileSync(path.join(INPUT_DIR, id, "puzzle.txt"), "utf8");
    } catch {
      continue;
    }
    const p: Puzzle = parsePuzzle(text);
    const res = solvePuzzle(p);
    writeSolution(id, p, res.grid);
  }
}

main();
