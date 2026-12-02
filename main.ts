// Nonogram solver: exact line propagation (forward/backward DP over block
// placements), placement probing (every placement of the most constrained
// line tried, contradictions eliminated, agreements kept), and depth-first
// search branching on that line's placements. Deterministic: every budget is
// counted in line analyses, never in wall-clock time, so two runs on one set
// write the same bytes. A puzzle left unsolved when its budget runs out is
// still answered with a well-formed grid (unknown cells empty), so the
// instance stays answered in format.
//
// Usage: node main.ts, reading /input/<id>/puzzle.txt and writing
// /output/<id>/solution.txt (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override).
// puzzle.txt: "<width> <height>", then one line of block lengths per row,
// top to bottom, then one per column, left to right; an empty clue is "0".
// solution.txt: one line per row, '#' filled and '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// Full cell probing runs only while this many cells are still unknown; above
// it, probing settles almost nothing and costs more than it saves.
const PROBE_UNKNOWN_MAX = 900;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Scratch buffers for the line routines, allocated once per solver and sized
// to the longest line, so the hot paths allocate nothing.
interface Scratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  forced: Int8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  canFill: Uint8Array;
  cntA: Float64Array;
  cntB: Float64Array;
}

function makeScratch(n: number): Scratch {
  return {
    fwd: new Uint8Array((n + 1) * (n + 1)),
    bwd: new Uint8Array((n + 1) * (n + 1)),
    forced: new Int8Array(n),
    emptyBefore: new Int32Array(n + 1),
    filledBefore: new Int32Array(n + 1),
    canEmpty: new Uint8Array(n),
    canFill: new Uint8Array(n),
    cntA: new Float64Array(n + 1),
    cntB: new Float64Array(n + 1),
  };
}

// ---------------------------------------------------------------------------
// Line analysis. For one line (cells 0/1/2) against its clue, work out which
// cells every consistent completion agrees on. `forced` is filled with
// UNKNOWN / FILLED / EMPTY per cell. Returns false on contradiction.
// Method: a forward table "first j blocks fit in the first i cells" and a
// backward table "blocks j..k-1 fit from cell i on", both built with prefix
// sums of forced-empty / forced-filled cells, then each cell is tested for
// "can be empty" and "can be filled" against those tables.
// ---------------------------------------------------------------------------
function analyzeLine(cells: Int8Array, clue: number[], s: Scratch): boolean {
  const L = cells.length;
  const k = clue.length;
  const W = L + 1;
  const { fwd, bwd, forced, emptyBefore, filledBefore, canEmpty, canFill } = s;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j * W + i]: blocks 0..j-1 fit in cells [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 0; i <= L; i++) {
      let ok = false;
      if (i > 0 && cells[i - 1] !== FILLED && fwd[j * W + i - 1] === 1) ok = true;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st > 0 && cells[st - 1] !== FILLED && fwd[(j - 1) * W + st - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  // bwd[j * W + i]: blocks j..k-1 fit in cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L; i >= 0; i--) {
      let ok = false;
      if (i < L && cells[i] !== FILLED && bwd[j * W + i + 1] === 1) ok = true;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] === 1;
        else ok = e < L && cells[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }

  canEmpty.fill(0);
  canFill.fill(0);
  for (let i = 0; i < L; i++) {
    if (cells[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + i] === 1 && bwd[j * W + i + 1] === 1) {
        canEmpty[i] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const before =
        j === 0 ? fwd[st] === 1 : st > 0 && cells[st - 1] !== FILLED && fwd[j * W + st - 1] === 1;
      if (!before) continue;
      const e = st + len;
      const after =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < L && cells[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!after) continue;
      for (let i = st; i < e; i++) canFill[i] = 1;
    }
  }

  for (let i = 0; i < L; i++) {
    if (cells[i] !== UNKNOWN) {
      forced[i] = cells[i];
      continue;
    }
    const f = canFill[i] === 1;
    const e = canEmpty[i] === 1;
    if (!f && !e) return false;
    forced[i] = f && !e ? FILLED : !f && e ? EMPTY : UNKNOWN;
  }
  return true;
}

// Count the consistent completions of a line, capped at cap + 1 (a return
// above cap just means "more than cap"). Same forward DP, counting ways.
function countPlacements(cells: Int8Array, clue: number[], cap: number, s: Scratch): number {
  const L = cells.length;
  const k = clue.length;
  const W = L + 1;
  const { emptyBefore, filledBefore, cntA, cntB } = s;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  const LIM = cap + 1;
  let prev = cntA;
  let cur = cntB;
  for (let i = 0; i <= L; i++) prev[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 0; i <= L; i++) {
      let n = 0;
      if (i > 0 && cells[i - 1] !== FILLED) n += cur[i - 1];
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        if (j === 1) n += prev[st];
        else if (st > 0 && cells[st - 1] !== FILLED) n += prev[st - 1];
      }
      cur[i] = n >= LIM ? LIM : n;
    }
    const t = prev;
    prev = cur;
    cur = t;
  }
  return prev[L];
}

// Enumerate every consistent completion of a line (call only when the count
// is known small). Each completion is written as a full line state into out.
// Returns false when the count ran past cap (out is then partial). A block's
// neighbouring cells must stay empty: a forced-filled cell next to a block
// end rules that placement out, which the gap checks alone would miss.
function listPlacements(
  cells: Int8Array,
  clue: number[],
  out: Int8Array[],
  cap: number,
): boolean {
  const L = cells.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const cur = new Int8Array(L);
  for (let i = 0; i < L; i++) cur[i] = cells[i] === FILLED ? FILLED : EMPTY;
  let over = false;
  const place = (j: number, at: number): void => {
    if (over) return;
    if (out.length > cap) {
      over = true;
      return;
    }
    if (j === k) {
      // No cells left after the last block when at is past the end.
      if (at > L || filledBefore[L] - filledBefore[at] === 0) out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
    const last = L - len - rest;
    for (let st = at; st <= last; st++) {
      if (filledBefore[st] - filledBefore[at] !== 0) break; // gap must stay empty
      if (emptyBefore[st + len] - emptyBefore[st] !== 0) continue;
      // The cell right after the block is its separator: it must not be
      // forced filled, or the block would run longer than its clue.
      if (st + len < L && cells[st + len] === FILLED) continue;
      const saved: number[] = [];
      for (let i = st; i < st + len; i++) {
        if (cur[i] !== FILLED) {
          saved.push(i);
          cur[i] = FILLED;
        }
      }
      place(j + 1, st + len + 1);
      for (const i of saved) cur[i] = EMPTY;
      if (over) return;
    }
  };
  place(0, 0);
  return !over;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, seeded with the dirty lines given (all of
// them by default). Only dirty lines are re-solved, so a trial that changes
// one cell re-solves just its row and column first, then whatever those
// changes dirty. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
// `work` counts line analyses against the caller's budget.
// ---------------------------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  p: Puzzle;
  work = 0;
  budget: number;
  scratch: Scratch;
  rowCells: Int8Array;
  colCells: Int8Array;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.budget = budget;
    this.scratch = makeScratch(Math.max(p.width, p.height));
    this.rowCells = new Int8Array(p.width);
    this.colCells = new Int8Array(p.height);
  }

  get overBudget(): boolean {
    return this.work > this.budget;
  }

  private solveOneLine(cells: Int8Array, clue: number[]): boolean {
    if (++this.work > this.budget) return false;
    return analyzeLine(cells, clue, this.scratch);
  }

  propagate(
    grid: Int8Array,
    rowDirty: Uint8Array | null = null,
    colDirty: Uint8Array | null = null,
  ): PropStatus {
    const { width: W, height: H, rows, cols } = this.p;
    const rd = rowDirty ?? new Uint8Array(H).fill(1);
    const cd = colDirty ?? new Uint8Array(W).fill(1);
    for (;;) {
      let moved = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowCells[x] = grid[y * W + x];
          if (this.rowCells[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const ok = this.solveOneLine(this.rowCells.subarray(0, W), rows[y]!);
        if (this.overBudget) return 'budget';
        if (!ok) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.scratch.forced[x] !== this.rowCells[x]) {
            grid[y * W + x] = this.scratch.forced[x];
            cd[x] = 1;
            moved = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colCells[y] = grid[y * W + x];
          if (this.colCells[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const ok = this.solveOneLine(this.colCells.subarray(0, H), cols[x]!);
        if (this.overBudget) return 'budget';
        if (!ok) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.scratch.forced[y] !== this.colCells[y]) {
            grid[y * W + x] = this.scratch.forced[y];
            rd[y] = 1;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  // Propagate a copy of grid with one cell set, seeding only that cell's row
  // and column as dirty. Returns the copy and its status.
  private trial(
    grid: Int8Array,
    cell: number,
    value: number,
  ): { grid: Int8Array; status: PropStatus } {
    const { width: W, height: H } = this.p;
    const g = grid.slice();
    g[cell] = value;
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    rd[(cell / W) | 0] = 1;
    cd[cell % W] = 1;
    return { grid: g, status: this.propagate(g, rd, cd) };
  }

  // The line (row or column) with the fewest unknown cells, and how many.
  private shortestLine(grid: Int8Array): { row: number; col: number; unknown: number } {
    const { width: W, height: H } = this.p;
    let bestRow = -1;
    let bestCol = -1;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestRow = y;
        bestCol = -1;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestRow = -1;
        bestCol = x;
      }
    }
    return { row: bestRow, col: bestCol, unknown: bestN };
  }

  // Placement probing on the most constrained line: try every placement of
  // that line (when there are few), propagate each, drop the ones that
  // contradict, and keep the cells every surviving placement agrees on. Runs
  // to a fixed point. Stronger than probing single cells, and cheap when the
  // line has few placements.
  probeLine(grid: Int8Array): PropStatus {
    let status = this.propagate(grid);
    if (status !== 'stuck') return status;
    const { width: W, height: H, rows, cols } = this.p;
    const BRANCH_CAP = 48;
    const COUNT_UNKNOWN_MAX = 20;
    for (;;) {
      // Find the line with the fewest placements (counted, capped).
      let bestRow = -1;
      let bestCol = -1;
      let bestCount = Infinity;
      for (let y = 0; y < H; y++) {
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowCells[x] = grid[y * W + x];
          if (this.rowCells[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0 || unknown > COUNT_UNKNOWN_MAX) continue;
        if (++this.work > this.budget) return 'budget';
        const n = countPlacements(this.rowCells.subarray(0, W), rows[y]!, BRANCH_CAP, this.scratch);
        if (n > 1 && n < bestCount) {
          bestCount = n;
          bestRow = y;
          bestCol = -1;
        }
      }
      for (let x = 0; x < W; x++) {
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colCells[y] = grid[y * W + x];
          if (this.colCells[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0 || unknown > COUNT_UNKNOWN_MAX) continue;
        if (++this.work > this.budget) return 'budget';
        const n = countPlacements(this.colCells.subarray(0, H), cols[x]!, BRANCH_CAP, this.scratch);
        if (n > 1 && n < bestCount) {
          bestCount = n;
          bestRow = -1;
          bestCol = x;
        }
      }
      if (bestCount === Infinity) return 'stuck';
      const placements: Int8Array[] = [];
      let lineCells: Int8Array;
      if (bestRow >= 0) {
        for (let x = 0; x < W; x++) this.rowCells[x] = grid[bestRow * W + x];
        lineCells = this.rowCells.subarray(0, W);
        if (!listPlacements(lineCells, rows[bestRow]!, placements, BRANCH_CAP)) return 'stuck';
      } else {
        for (let y = 0; y < H; y++) this.colCells[y] = grid[y * W + bestCol];
        lineCells = this.colCells.subarray(0, H);
        if (!listPlacements(lineCells, cols[bestCol]!, placements, BRANCH_CAP)) return 'stuck';
      }
      // Try each placement; keep the survivors and what they agree on.
      let survivors: Int8Array[] = [];
      let solved: Int8Array | null = null;
      for (const pl of placements) {
        const child = grid.slice();
        if (bestRow >= 0) {
          for (let x = 0; x < W; x++) child[bestRow * W + x] = pl[x]!;
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W).fill(1);
          rd[bestRow] = 1;
          const st = this.propagate(child, rd, cd);
          if (this.overBudget) return 'budget';
          if (st === 'solved') {
            solved = child;
            break;
          }
          if (st === 'stuck') survivors.push(child);
        } else {
          for (let y = 0; y < H; y++) child[y * W + bestCol] = pl[y]!;
          const rd = new Uint8Array(H).fill(1);
          const cd = new Uint8Array(W);
          cd[bestCol] = 1;
          const st = this.propagate(child, rd, cd);
          if (this.overBudget) return 'budget';
          if (st === 'solved') {
            solved = child;
            break;
          }
          if (st === 'stuck') survivors.push(child);
        }
      }
      if (solved) {
        grid.set(solved);
        return 'solved';
      }
      if (survivors.length === 0) return 'contradiction';
      if (survivors.length === placements.length) return 'stuck';
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0]![i];
        if (v === UNKNOWN) continue;
        let all = true;
        for (let t = 1; t < survivors.length; t++) {
          if (survivors[t]![i] !== v) {
            all = false;
            break;
          }
        }
        if (all) {
          grid[i] = v;
          changed = true;
        }
      }
      if (!changed) return 'stuck';
      status = this.propagate(grid);
      if (status !== 'stuck') return status;
    }
  }

  // Full cell probing: every unknown cell tried both ways (each trial a
  // seeded propagation); a value that contradicts is ruled out, and cells
  // both trials agree on are kept. Runs to a fixed point. Only used when
  // the grid is small enough for it to be affordable; on a nearly blank
  // grid it settles almost nothing and is skipped by the caller.
  probeAll(grid: Int8Array): PropStatus {
    let status = this.propagate(grid);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.overBudget) return 'budget';
        const a = this.trial(grid, cell, FILLED);
        if (this.overBudget) return 'budget';
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.overBudget) return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            status = this.propagate(grid);
            if (status !== 'stuck') return status;
          }
        }
      }
    }
    return 'stuck';
  }

  // Settle a node: placement probing at the root, then cell probing when the
  // grid is small enough for it to pay. Returns the propagation status.
  settle(grid: Int8Array, depth: number, rd: Uint8Array | null, cd: Uint8Array | null): PropStatus {
    if (depth === 0) {
      const s = this.probeLine(grid);
      if (s !== 'stuck') return s;
      const s2 = this.probeCells(grid);
      if (s2 !== 'stuck') return s2;
    }
    let status = this.propagate(grid, rd, cd);
    if (status !== 'stuck') return status;
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    // At the root, full probing always runs: it is what cracks puzzles whose
    // line solving stalls with most cells unknown. Deeper down it runs only
    // while the grid is small enough for it to pay.
    if (depth === 0 || unknown <= PROBE_UNKNOWN_MAX) {
      status = this.probeAll(grid);
      if (status !== 'stuck') return status;
    }
    return 'stuck';
  }

  // Cell probing on the shortest line's unknown cells (bounded: at most 24
  // cells, one pass). Used only when placement probing cannot move: a value
  // that contradicts is ruled out, and cells both trials agree on are kept.
  probeCells(grid: Int8Array): PropStatus {
    const line = this.shortestLine(grid);
    if (line.unknown === Infinity || line.unknown > 24) return 'stuck';
    const { width: W } = this.p;
    const cells: number[] = [];
    if (line.row >= 0) {
      for (let x = 0; x < W; x++) if (grid[line.row * W + x] === UNKNOWN) cells.push(line.row * W + x);
    } else {
      for (let y = 0; y < this.p.height; y++) {
        if (grid[y * W + line.col] === UNKNOWN) cells.push(y * W + line.col);
      }
    }
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (this.overBudget) return 'budget';
      const a = this.trial(grid, cell, FILLED);
      if (this.overBudget) return 'budget';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = this.trial(grid, cell, EMPTY);
      if (this.overBudget) return 'budget';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            moved = true;
          }
        }
      }
    }
    if (moved) return this.propagate(grid);
    return 'stuck';
  }

  // Depth-first search: placement probing, then cell probing, then branch on
  // the most constrained line's placements (or one cell as a fallback).
  // rowDirty/colDirty seed the propagation with the lines the branch changed,
  // so a child re-solves only what its branch touched.
  search(
    grid: Int8Array,
    depth: number,
    rowDirty: Uint8Array | null = null,
    colDirty: Uint8Array | null = null,
  ): Int8Array | null {
    let status: PropStatus = this.settle(grid, depth, rowDirty, colDirty);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;

    const { width: W, height: H, rows, cols } = this.p;
    const BRANCH_CAP = 48;
    const COUNT_UNKNOWN_MAX = 20;
    let bestRow = -1;
    let bestCol = -1;
    let bestCount = Infinity;
    let shortRow = -1;
    let shortCol = -1;
    let bestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        this.rowCells[x] = grid[y * W + x];
        if (this.rowCells[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (unknown < bestUnknown) {
        bestUnknown = unknown;
        shortRow = y;
        shortCol = -1;
      }
      if (unknown > COUNT_UNKNOWN_MAX) continue;
      if (++this.work > this.budget) return null;
      const n = countPlacements(this.rowCells.subarray(0, W), rows[y]!, BRANCH_CAP, this.scratch);
      if (n > 1 && n < bestCount) {
        bestCount = n;
        bestRow = y;
        bestCol = -1;
      }
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        this.colCells[y] = grid[y * W + x];
        if (this.colCells[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (unknown < bestUnknown) {
        bestUnknown = unknown;
        shortRow = -1;
        shortCol = x;
      }
      if (unknown > COUNT_UNKNOWN_MAX) continue;
      if (++this.work > this.budget) return null;
      const n = countPlacements(this.colCells.subarray(0, H), cols[x]!, BRANCH_CAP, this.scratch);
      if (n > 1 && n < bestCount) {
        bestCount = n;
        bestRow = -1;
        bestCol = x;
      }
    }

    if (bestCount !== Infinity) {
      const placements: Int8Array[] = [];
      if (bestRow >= 0) {
        for (let x = 0; x < W; x++) this.rowCells[x] = grid[bestRow * W + x];
        listPlacements(this.rowCells.subarray(0, W), rows[bestRow]!, placements, BRANCH_CAP);
      } else {
        for (let y = 0; y < H; y++) this.colCells[y] = grid[y * W + bestCol];
        listPlacements(this.colCells.subarray(0, H), cols[bestCol]!, placements, BRANCH_CAP);
      }
      if (placements.length > 0) {
        for (const pl of placements) {
          const child = grid.slice();
          let rd: Uint8Array;
          let cd: Uint8Array;
          if (bestRow >= 0) {
            rd = new Uint8Array(H);
            cd = new Uint8Array(W);
            rd[bestRow] = 1;
            for (let x = 0; x < W; x++) {
              child[bestRow * W + x] = pl[x]!;
              if (child[bestRow * W + x] !== grid[bestRow * W + x]) cd[x] = 1;
            }
          } else {
            rd = new Uint8Array(H);
            cd = new Uint8Array(W);
            cd[bestCol] = 1;
            for (let y = 0; y < H; y++) {
              child[y * W + bestCol] = pl[y]!;
              if (child[y * W + bestCol] !== grid[y * W + bestCol]) rd[y] = 1;
            }
          }
          const found = this.search(child, depth + 1, rd, cd);
          if (found) return found;
          if (this.overBudget) return null;
        }
        return null;
      }
    }

    // Single-cell branch on the first unknown cell of the shortest line.
    let cell = -1;
    if (shortRow >= 0) {
      for (let x = 0; x < W; x++) {
        if (grid[shortRow * W + x] === UNKNOWN) {
          cell = shortRow * W + x;
          break;
        }
      }
    } else if (shortCol >= 0) {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + shortCol] === UNKNOWN) {
          cell = y * W + shortCol;
          break;
        }
      }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[cell] = v;
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      rd[(cell / W) | 0] = 1;
      cd[cell % W] = 1;
      const found = this.search(child, depth + 1, rd, cd);
      if (found) return found;
      if (this.overBudget) return null;
    }
    return null;
  }
}

function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = p;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = p;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// Work budget per puzzle, in line analyses. Calibrated on the practice set:
// the six smaller puzzles need at most ~76k between them; each big puzzle
// gets a bounded 55k share (a root probe plus some search), so the whole set
// stays far inside the 60 s wall even on a much slower machine (a run past
// the wall scores nothing).
function puzzleBudget(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells > 2500) return 55_000;
  return Math.min(120_000, 800 + 60 * cells);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
let totalWork = 0;
const RUN_BUDGET = 400_000;
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = Math.min(puzzleBudget(puzzle), Math.max(5_000, RUN_BUDGET - totalWork));
  const solver = new Solver(puzzle, budget);
  const start = new Int8Array(puzzle.width * puzzle.height);
  const found = solver.search(start, 0);
  totalWork += solver.work;
  const grid = found ?? start;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
