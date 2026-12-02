// Nonogram solver — written from scratch.
// Input : $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  (default /input)
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
//
// Two engines, both deterministic (no clock, no unseeded randomness):
//  1. Exact: DP line solving (intersection over all consistent placements),
//     row/column propagation to a fixpoint, failed-literal probing, then
//     DFS backtracking branching on the line with the fewest valid
//     placements (fallback: MRV cell). Solves small puzzles fast.
//  2. Stochastic: simulated annealing on the min-flips energy
//     (sum over lines of the minimum flips needed to satisfy the clue),
//     with cached min-plus forward/backward tables giving O(n) flip
//     deltas. Used for large puzzles where exact search explodes.
//     Seeded PRNG (mulberry32) with fixed seeds; fixed step budgets.

import * as fs from 'node:fs';
import * as path from 'node:path';

// Cell states: 0 = unknown, 1 = filled, 2 = empty.
type Clue = number[];

function parsePuzzle(text: string): { w: number; h: number; rowClues: Clue[]; colClues: Clue[] } {
  const lines: string[] = [];
  for (const raw of text.split('\n')) {
    const t = raw.trim();
    if (t.length > 0) lines.push(t);
  }
  const parts = lines[0].split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const rowClues: Clue[] = [];
  for (let i = 0; i < h; i++) {
    const s = lines[1 + i];
    rowClues.push(s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  const colClues: Clue[] = [];
  for (let j = 0; j < w; j++) {
    const s = lines[1 + h + j];
    colClues.push(s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  return { w, h, rowClues, colClues };
}

// Exact line solver.
// known: length n, values 0/1/2. clues: block lengths.
// forced: output array length n; 0 = not forced, else 1/2.
// Returns false on contradiction.
function lineSolve(known: Int8Array, clues: number[], forced: Int8Array): boolean {
  const n = known.length;
  const k = clues.length;
  const stride = n + 1;
  const fwd = new Uint8Array((k + 1) * stride);
  const bwd = new Uint8Array((k + 1) * stride);

  // fwd[j][i]: first j blocks placed inside [0, i), trailing cells empty.
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) fwd[i] = fwd[i - 1] !== 0 && known[i - 1] !== 1 ? 1 : 0;
  // Prefix counts of known-empty cells, for O(1) block checks.
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === 2 ? 1 : 0);

  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (fwd[base + i - 1] !== 0 && known[i - 1] !== 1) {
        v = 1;
      } else if (i >= len) {
        const s = i - len;
        if (emptyPref[i] - emptyPref[s] === 0) {
          if (s === 0) {
            if (fwd[prev] !== 0) v = 1;
          } else if (fwd[prev + s - 1] !== 0 && known[s - 1] !== 1) {
            v = 1;
          }
        }
      }
      fwd[base + i] = v;
    }
  }

  // bwd[j][i]: last j blocks (clues[k-j..k-1]) placed inside [i, n),
  // leading cells empty.
  bwd[n] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bwd[i] = bwd[i + 1] !== 0 && known[i] !== 1 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clues[k - j];
    const brow = j * stride;
    const nrow = (j - 1) * stride;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (bwd[brow + i + 1] !== 0 && known[i] !== 1) {
        v = 1;
      } else if (i + len <= n && emptyPref[i + len] - emptyPref[i] === 0) {
        if (i + len === n) {
          if (bwd[nrow + n] !== 0) v = 1;
        } else if (known[i + len] !== 1 && bwd[nrow + i + len + 1] !== 0) {
          v = 1;
        }
      }
      bwd[brow + i] = v;
    }
  }

  if (fwd[k * stride + n] === 0) return false;

  // Possibly-filled via coverage of all valid block starts.
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = clues[j];
    for (let s = 0; s + len <= n; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      // Prefix: first j blocks inside [0, s-1), cell s-1 empty (the gap).
      // fwd[j][s] would wrongly allow the previous block to end at s-1.
      if (s === 0) {
        if (j !== 0) continue;
      } else if (fwd[j * stride + s - 1] === 0 || known[s - 1] === 1) {
        continue;
      }
      // Suffix: remaining blocks inside [e+2, n), cell e+1 empty.
      const e = s + len - 1;
      if (e + 1 < n) {
        if (known[e + 1] === 1) continue;
        if (bwd[(k - j - 1) * stride + e + 2] === 0) continue;
      } else if (k - j - 1 !== 0) {
        continue;
      }
      diff[s] += 1;
      diff[s + len] -= 1;
    }
  }
  // Possibly-empty: cell p is the gap between first j and last k-j blocks.
  let cov = 0;
  for (let p = 0; p < n; p++) {
    cov += diff[p];
    const mayFill = cov > 0;
    let mayEmpty = false;
    if (known[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * stride + p] !== 0 && bwd[(k - j) * stride + p + 1] !== 0) {
          mayEmpty = true;
          break;
        }
      }
    }
    if (!mayFill && !mayEmpty) return false;
    forced[p] = mayFill && !mayEmpty ? 1 : !mayFill && mayEmpty ? 2 : 0;
  }
  return true;
}

// Count valid placements of a line (capped at cap). Same validity rules
// as lineSolve: blocks separated by >= 1 empty cell, consistent with known.
function countPlacements(known: Int8Array, clues: number[], cap: number): number {
  const n = known.length;
  const k = clues.length;
  const stride = n + 1;
  const cnt = new Int32Array((k + 1) * stride);
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === 2 ? 1 : 0);
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) cnt[i] = known[i - 1] !== 1 ? cnt[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== 1) v += cnt[base + i - 1];
      if (i >= len) {
        const s = i - len;
        if (emptyPref[i] - emptyPref[s] === 0) {
          if (s === 0) v += cnt[prev];
          else if (known[s - 1] !== 1) v += cnt[prev + s - 1];
        }
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * stride + n];
}

// Enumerate all valid placements of a line (up to cap), in deterministic
// lexicographic order of block starts. Each placement is a full line of
// 1 (filled) / 2 (empty).
function enumeratePlacements(known: Int8Array, clues: number[], cap: number): Int8Array[] {
  const n = known.length;
  const k = clues.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const suffixLen: number[] = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) suffixLen[j] = suffixLen[j + 1] + clues[j] + 1;
  function rec(pos: number, bi: number): void {
    if (out.length >= cap) return;
    if (bi === k) {
      for (let i = pos; i < n; i++) {
        if (known[i] === 1) return;
        cur[i] = 2;
      }
      out.push(cur.slice());
      return;
    }
    const len = clues[bi];
    // Min cells needed after this block (gap + remaining blocks).
    const after = bi + 1 < k ? 1 + (suffixLen[bi + 1] - 1) : 0;
    for (let s = pos; s + len + after <= n; s++) {
      let blocked = false;
      for (let i = pos; i < s; i++) {
        if (known[i] === 1) { blocked = true; break; }
      }
      if (blocked) break;
      let ok = true;
      for (let p = s; p < s + len; p++) {
        if (known[p] === 2) { ok = false; break; }
      }
      if (!ok) continue;
      if (s + len < n && known[s + len] === 1) continue;
      const save = cur.slice();
      for (let i = pos; i < s; i++) cur[i] = 2;
      for (let p = s; p < s + len; p++) cur[p] = 1;
      if (s + len < n) cur[s + len] = 2;
      rec(s + len + 1, bi + 1);
      cur.set(save);
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

class Nonogram {
  w: number;
  h: number;
  rowClues: Clue[];
  colClues: Clue[];
  grid: Int8Array; // 0 unknown, 1 filled, 2 empty
  nodes: number;
  nodeBudget: number;

  constructor(w: number, h: number, rowClues: Clue[], colClues: Clue[]) {
    this.w = w;
    this.h = h;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(w * h);
    this.nodes = 0;
    this.nodeBudget = 200000;
  }

  // Propagate rows/cols to a fixpoint. Mutates this.grid.
  // Returns 'solved' | 'stuck' | 'contradiction'.
  propagate(): string {
    const w = this.w;
    const h = this.h;
    const total = h + w;
    const queue: number[] = [];
    const inQueue = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      queue.push(i);
      inQueue[i] = 1;
    }
    const lineBuf = new Int8Array(Math.max(w, h));
    const forced = new Int8Array(Math.max(w, h));
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      const isRow = id < h;
      const len = isRow ? w : h;
      const clues = isRow ? this.rowClues[id] : this.colClues[id - h];
      for (let i = 0; i < len; i++) {
        lineBuf[i] = isRow ? this.grid[id * w + i] : this.grid[i * w + (id - h)];
      }
      const known = lineBuf.subarray(0, len);
      if (!lineSolve(known, clues, forced)) return 'contradiction';
      for (let i = 0; i < len; i++) {
        const f = forced[i];
        if (f === 0) continue;
        const idx = isRow ? id * w + i : i * w + (id - h);
        if (this.grid[idx] === 0) {
          this.grid[idx] = f;
          // Enqueue the crossing line.
          const cross = isRow ? h + i : i;
          if (inQueue[cross] === 0) {
            queue.push(cross);
            inQueue[cross] = 1;
          }
        } else if (this.grid[idx] !== f) {
          return 'contradiction';
        }
      }
    }
    for (let i = 0; i < w * h; i++) {
      if (this.grid[i] === 0) return 'stuck';
    }
    return 'solved';
  }

  unknownCount(): number {
    let c = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === 0) c++;
    return c;
  }

  // Most constrained line: fewest unknown cells (>0). Returns
  // { isRow, idx, unknowns: number[] } or null when solved.
  mostConstrainedLine(): { isRow: boolean; idx: number; unknowns: number[] } | null {
    let best: { isRow: boolean; idx: number; unknowns: number[] } | null = null;
    for (let r = 0; r < this.h; r++) {
      const unknowns: number[] = [];
      for (let c = 0; c < this.w; c++) if (this.grid[r * this.w + c] === 0) unknowns.push(c);
      if (unknowns.length > 0 && (best === null || unknowns.length < best.unknowns.length)) {
        best = { isRow: true, idx: r, unknowns };
      }
    }
    for (let c = 0; c < this.w; c++) {
      const unknowns: number[] = [];
      for (let r = 0; r < this.h; r++) if (this.grid[r * this.w + c] === 0) unknowns.push(r);
      if (unknowns.length > 0 && (best === null || unknowns.length < best.unknowns.length)) {
        best = { isRow: false, idx: c, unknowns };
      }
    }
    return best;
  }

  // Failed-literal probing on the most constrained line's unknown cells.
  // Mutates this.grid. Returns false on contradiction.
  probe(): boolean {
    const PROBE_CELLS = 16;
    const ROUNDS = 8;
    for (let round = 0; round < ROUNDS; round++) {
      const st = this.propagate();
      if (st === 'contradiction') return false;
      if (st === 'solved') return true;
      const line = this.mostConstrainedLine();
      if (line === null) return true;
      const cells = line.unknowns.slice(0, PROBE_CELLS);
      let forcedAny = false;
      for (const pos of cells) {
        const idx = line.isRow ? line.idx * this.w + pos : pos * this.w + line.idx;
        if (this.grid[idx] !== 0) continue;
        let contradictionFilled = false;
        let contradictionEmpty = false;
        for (const val of [1, 2]) {
          const trial = new Nonogram(this.w, this.h, this.rowClues, this.colClues);
          trial.grid = this.grid.slice();
          trial.grid[idx] = val;
          if (trial.propagate() === 'contradiction') {
            if (val === 1) contradictionFilled = true;
            else contradictionEmpty = true;
          }
        }
        if (contradictionFilled && contradictionEmpty) return false;
        if (contradictionFilled) {
          this.grid[idx] = 2;
          forcedAny = true;
        } else if (contradictionEmpty) {
          this.grid[idx] = 1;
          forcedAny = true;
        }
      }
      if (!forcedAny) return true;
    }
    return true;
  }

  // DFS with propagation + probing at the root. Returns solved grid or null.
  search(depth: number): Int8Array | null {
    this.nodes++;
    if (this.nodes > this.nodeBudget) return null;
    const st = this.propagate();
    if (st === 'contradiction') return null;
    if (st === 'solved') return this.grid;
    if (depth === 0) {
      if (!this.probe()) return null;
      const st2 = this.propagate();
      if (st2 === 'contradiction') return null;
      if (st2 === 'solved') return this.grid;
    }
    // Branch on the line with the fewest valid placements (>1).
    // Counts are exact only below CAP; at CAP the true count may be
    // larger, so such lines are never chosen for placement branching.
    const CAP = 24;
    const lineBuf = new Int8Array(Math.max(this.w, this.h));
    let bestIsRow = true;
    let bestIdx = -1;
    let bestCount = CAP;
    for (let r = 0; r < this.h; r++) {
      let unknowns = 0;
      for (let c = 0; c < this.w; c++) {
        lineBuf[c] = this.grid[r * this.w + c];
        if (lineBuf[c] === 0) unknowns++;
      }
      if (unknowns === 0) continue;
      const cnt = countPlacements(lineBuf.subarray(0, this.w), this.rowClues[r], CAP);
      if (cnt > 1 && cnt < bestCount) {
        bestCount = cnt;
        bestIsRow = true;
        bestIdx = r;
        if (cnt === 2) break;
      }
    }
    if (bestCount > 2) {
      for (let c = 0; c < this.w; c++) {
        let unknowns = 0;
        for (let r = 0; r < this.h; r++) {
          lineBuf[r] = this.grid[r * this.w + c];
          if (lineBuf[r] === 0) unknowns++;
        }
        if (unknowns === 0) continue;
        const cnt = countPlacements(lineBuf.subarray(0, this.h), this.colClues[c], CAP);
        if (cnt > 1 && cnt < bestCount) {
          bestCount = cnt;
          bestIsRow = false;
          bestIdx = c;
          if (cnt === 2) break;
        }
      }
    }
    if (bestIdx !== -1) {
      const len = bestIsRow ? this.w : this.h;
      for (let i = 0; i < len; i++) {
        lineBuf[i] = bestIsRow
          ? this.grid[bestIdx * this.w + i]
          : this.grid[i * this.w + bestIdx];
      }
      const clues = bestIsRow ? this.rowClues[bestIdx] : this.colClues[bestIdx];
      const placements = enumeratePlacements(lineBuf.subarray(0, len), clues, bestCount);
      for (const p of placements) {
        const child = new Nonogram(this.w, this.h, this.rowClues, this.colClues);
        child.grid = this.grid.slice();
        child.nodes = this.nodes;
        child.nodeBudget = this.nodeBudget;
        for (let i = 0; i < len; i++) {
          const idx = bestIsRow ? bestIdx * this.w + i : i * this.w + bestIdx;
          child.grid[idx] = p[i];
        }
        const res = child.search(depth + 1);
        this.nodes = child.nodes;
        if (res !== null) return res;
        if (this.nodes > this.nodeBudget) return null;
      }
      return null;
    }
    // Fallback: single-cell branching on the most constrained line.
    const line = this.mostConstrainedLine();
    if (line === null) return this.grid;
    const pos = line.unknowns[0];
    const idx = line.isRow ? line.idx * this.w + pos : pos * this.w + line.idx;
    // Filled first: puzzle density is above 0.5.
    for (const val of [1, 2]) {
      const child = new Nonogram(this.w, this.h, this.rowClues, this.colClues);
      child.grid = this.grid.slice();
      child.nodes = this.nodes;
      child.nodeBudget = this.nodeBudget;
      child.grid[idx] = val;
      const res = child.search(depth + 1);
      this.nodes = child.nodes;
      if (res !== null) return res;
      if (this.nodes > this.nodeBudget) return null;
    }
    return null;
  }

  solve(): Int8Array {
    const res = this.search(0);
    if (res !== null) return res;
    // Fallback: format-valid grid (should not happen on valid puzzles).
    return new Int8Array(this.w * this.h);
  }
}

// ---------- Simulated annealing (fast, cached tables) ----------

function mulberry32(a: number): () => number {
  return function (): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Min-plus forward/backward tables for one line's min-flips cost.
class LineTables {
  n: number;
  clues: number[];
  k: number;
  stride: number;
  F: Float64Array;
  B: Float64Array;
  costFill: Float64Array;
  costEmpty: Float64Array;
  prefFill: Float64Array;

  constructor(n: number, clues: number[]) {
    this.n = n;
    this.clues = clues;
    this.k = clues.length;
    this.stride = n + 1;
    this.F = new Float64Array((this.k + 1) * this.stride);
    this.B = new Float64Array((this.k + 1) * this.stride);
    this.costFill = new Float64Array(n);
    this.costEmpty = new Float64Array(n);
    this.prefFill = new Float64Array(n + 1);
  }

  rebuild(cells: Int8Array): void {
    const n = this.n;
    const k = this.k;
    const stride = this.stride;
    const INF = 1e9;
    const F = this.F;
    const B = this.B;
    for (let i = 0; i < n; i++) {
      this.costFill[i] = cells[i] === 2 ? 1 : 0;
      this.costEmpty[i] = cells[i] === 1 ? 1 : 0;
    }
    const pref = this.prefFill;
    pref[0] = 0;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + this.costFill[i];
    F.fill(INF);
    F[0] = 0;
    for (let i = 1; i <= n; i++) F[i] = F[i - 1] + this.costEmpty[i - 1];
    for (let j = 1; j <= k; j++) {
      const len = this.clues[j - 1];
      const base = j * stride;
      const prev = (j - 1) * stride;
      for (let i = 1; i <= n; i++) {
        let v = F[base + i - 1] + this.costEmpty[i - 1];
        if (i >= len) {
          const s = i - len;
          const blockCost = pref[i] - pref[s];
          let cand = INF;
          if (s === 0) cand = F[prev] + blockCost;
          else cand = F[prev + s - 1] + this.costEmpty[s - 1] + blockCost;
          if (cand < v) v = cand;
        }
        F[base + i] = v;
      }
    }
    B.fill(INF);
    B[n] = 0;
    for (let i = n - 1; i >= 0; i--) B[i] = B[i + 1] + this.costEmpty[i];
    for (let j = 1; j <= k; j++) {
      const len = this.clues[k - j];
      const brow = j * stride;
      const nrow = (j - 1) * stride;
      for (let i = n - 1; i >= 0; i--) {
        let v = B[brow + i + 1] + this.costEmpty[i];
        if (i + len <= n) {
          const blockCost = pref[i + len] - pref[i];
          let cand = INF;
          if (i + len === n) cand = B[nrow + n] + blockCost;
          else cand = B[nrow + i + len + 1] + this.costEmpty[i + len] + blockCost;
          if (cand < v) v = cand;
        }
        B[brow + i] = v;
      }
    }
  }

  cost(): number {
    return this.F[this.k * this.stride + this.n];
  }

  // Min cost over placements with cell p = value (1 filled / 2 empty),
  // w.r.t. the line values used in rebuild().
  costWithCell(p: number, value: number): number {
    const n = this.n;
    const k = this.k;
    const stride = this.stride;
    const INF = 1e9;
    const F = this.F;
    const B = this.B;
    const pref = this.prefFill;
    if (value === 2) {
      let best = INF;
      for (let j = 0; j <= k; j++) {
        const v = F[j * stride + p] + this.costEmpty[p] + B[(k - j) * stride + p + 1];
        if (v < best) best = v;
      }
      return best;
    }
    let best = INF;
    for (let j = 0; j < k; j++) {
      const len = this.clues[j];
      const sMin = Math.max(0, p - len + 1);
      const sMax = Math.min(p, n - len);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + len - 1;
        const blockCost = pref[s + len] - pref[s];
        let pre: number;
        if (s === 0) {
          if (j !== 0) continue;
          pre = 0;
        } else {
          pre = F[j * stride + s - 1] + this.costEmpty[s - 1];
          if (pre >= INF) continue;
        }
        let suf: number;
        if (e + 1 < n) {
          suf = this.costEmpty[e + 1] + B[(k - j - 1) * stride + e + 2];
        } else {
          if (k - j - 1 !== 0) continue;
          suf = 0;
        }
        if (suf >= INF) continue;
        const v = pre + blockCost + suf;
        if (v < best) best = v;
      }
    }
    return best;
  }

  // Cost of this line AFTER flipping cell p (old value -> other value),
  // using the tables built on the old values. No rebuild needed.
  costAfterFlip(p: number, oldVal: number): number {
    const newVal = oldVal === 1 ? 2 : 1;
    return Math.min(this.costWithCell(p, newVal) - 1, this.costWithCell(p, oldVal) + 1);
  }
}

// Random valid placement (seeded): pick block starts uniformly among feasible.
function randomPlacement(n: number, clues: number[], rng: () => number): Int8Array {
  const out = new Int8Array(n).fill(2);
  const k = clues.length;
  const suffix: number[] = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) suffix[j] = suffix[j + 1] + clues[j] + 1;
  function rec(pos: number, bi: number): void {
    if (bi === k) return;
    const len = clues[bi];
    const after = bi + 1 < k ? suffix[bi + 1] : 0;
    const maxS = n - len - after;
    const s = pos + Math.floor(rng() * (maxS - pos + 1));
    for (let p = s; p < s + len; p++) out[p] = 1;
    rec(s + len + 1, bi + 1);
  }
  rec(0, 0);
  return out;
}

// Simulated annealing on the min-flips energy. Returns the best grid found
// and its cost (0 = valid solution). Deterministic: fixed seeds and step
// budgets, no wall clock.
function solveAnnealing(
  w: number,
  h: number,
  rowClues: Clue[],
  colClues: Clue[],
  seedBase: number,
  stepsPerCycle: number,
  cycles: number,
  t0: number,
  t1: number,
): { grid: Int8Array; cost: number } {
  const rng = mulberry32(seedBase);
  const grid = new Int8Array(w * h);
  for (let r = 0; r < h; r++) {
    const p = randomPlacement(w, rowClues[r], rng);
    for (let c = 0; c < w; c++) grid[r * w + c] = p[c];
  }
  const rowT: LineTables[] = [];
  const colT: LineTables[] = [];
  const line = new Int8Array(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    const t = new LineTables(w, rowClues[r]);
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    t.rebuild(line.subarray(0, w));
    rowT.push(t);
  }
  for (let c = 0; c < w; c++) {
    const t = new LineTables(h, colClues[c]);
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    t.rebuild(line.subarray(0, h));
    colT.push(t);
  }
  const rowCost = new Float64Array(h);
  const colCost = new Float64Array(w);
  let total = 0;
  for (let r = 0; r < h; r++) {
    rowCost[r] = rowT[r].cost();
    total += rowCost[r];
  }
  for (let c = 0; c < w; c++) {
    colCost[c] = colT[c].cost();
    total += colCost[c];
  }
  let best = total;
  let bestGrid = grid.slice();
  function rebuildLine(isRow: boolean, idx: number): void {
    if (isRow) {
      for (let c = 0; c < w; c++) line[c] = grid[idx * w + c];
      rowT[idx].rebuild(line.subarray(0, w));
      rowCost[idx] = rowT[idx].cost();
    } else {
      for (let r = 0; r < h; r++) line[r] = grid[r * w + idx];
      colT[idx].rebuild(line.subarray(0, h));
      colCost[idx] = colT[idx].cost();
    }
  }
  for (let cycle = 0; cycle < cycles; cycle++) {
    for (let step = 0; step < stepsPerCycle; step++) {
      if (total === 0) return { grid, cost: 0 };
      const T = t0 * Math.pow(t1 / t0, step / stepsPerCycle);
      // Pick a random violated line (reservoir sampling, deterministic order).
      let violCount = 0;
      let pick = -1;
      for (let r = 0; r < h; r++) {
        if (rowCost[r] > 0) {
          violCount++;
          if (rng() < 1 / violCount) pick = r;
        }
      }
      for (let c = 0; c < w; c++) {
        if (colCost[c] > 0) {
          violCount++;
          if (rng() < 1 / violCount) pick = h + c;
        }
      }
      if (pick < 0) break;
      const isRow = pick < h;
      const idx = isRow ? pick : pick - h;
      const len = isRow ? w : h;
      const i = Math.floor(rng() * len);
      const r = isRow ? idx : i;
      const c = isRow ? i : idx;
      const oldVal = grid[r * w + c];
      const newRowCost = rowT[r].costAfterFlip(c, oldVal);
      const newColCost = colT[c].costAfterFlip(r, oldVal);
      const delta = newRowCost - rowCost[r] + (newColCost - colCost[c]);
      if (delta <= 0 || rng() < Math.exp(-delta / T)) {
        grid[r * w + c] = oldVal === 1 ? 2 : 1;
        total += delta;
        rebuildLine(true, r);
        rebuildLine(false, c);
        if (total < best) {
          best = total;
          bestGrid = grid.slice();
        }
      }
    }
    if (total === 0) break;
    // Reheat from the best grid found, with a small random kick.
    grid.set(bestGrid);
    total = 0;
    for (let r = 0; r < h; r++) {
      rebuildLine(true, r);
      total += rowCost[r];
    }
    for (let c = 0; c < w; c++) {
      rebuildLine(false, c);
      total += colCost[c];
    }
    best = total;
    // Kick size scales with the board so a reheat actually moves a
    // large puzzle instead of nudging a dozen cells out of thousands.
    const kick = Math.max(12, Math.floor((w * h) / 100));
    for (let k = 0; k < kick; k++) {
      const r = Math.floor(rng() * h);
      const c = Math.floor(rng() * w);
      grid[r * w + c] = grid[r * w + c] === 1 ? 2 : 1;
      rebuildLine(true, r);
      rebuildLine(false, c);
    }
    total = 0;
    for (let rr = 0; rr < h; rr++) total += rowCost[rr];
    for (let cc = 0; cc < w; cc++) total += colCost[cc];
    if (total < best) {
      best = total;
      bestGrid = grid.slice();
    }
  }
  if (best === 0) return { grid: bestGrid, cost: 0 };
  return { grid: bestGrid, cost: best };
}

function gridToText(grid: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let r = 0; r < h; r++) {
    let s = '';
    for (let c = 0; c < w; c++) s += grid[r * w + c] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function solveInstance(text: string, instanceNum: number): string {
  const { w, h, rowClues, colClues } = parsePuzzle(text);
  // Phase 1: exact propagation + DFS. Fast for small puzzles.
  const solver = new Nonogram(w, h, rowClues, colClues);
  const prop = solver.propagate();
  if (prop === 'solved') return gridToText(solver.grid, w, h);
  const cells = w * h;
  if (cells <= 1600) {
    solver.nodeBudget = 20000;
    const res = solver.search(0);
    if (res !== null) return gridToText(res, w, h);
  }
  // Large puzzles: exact search explodes (random noise, huge placement
  // counts), so go straight to annealing.
  // Phase 2: simulated annealing. Step budget scales with puzzle size so
  // the whole set stays well inside the wall limit.
  const longSide = Math.max(w, h);
  const stepsPerCycle = longSide <= 50 ? 200000 : 150000;
  const cycles = 2;
  const sa = solveAnnealing(
    w,
    h,
    rowClues,
    colClues,
    1000 + instanceNum * 7919,
    stepsPerCycle,
    cycles,
    1.2,
    0.01,
  );
  // sa.grid is a valid solution when cost is 0; otherwise it is a
  // format-valid fallback (the closest grid found).
  return gridToText(sa.grid, w, h);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = fs
    .readdirSync(inputDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  for (let n = 0; n < ids.length; n++) {
    const id = ids[n];
    const puzzlePath = path.join(inputDir, id, 'puzzle.txt');
    const text = fs.readFileSync(puzzlePath, 'utf8');
    const solution = solveInstance(text, n);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.chmodSync(outDir, 0o755);
    fs.writeFileSync(path.join(outDir, 'solution.txt'), solution);
  }
}

main();
