// Strandweave: a nonogram solver in three layers.
// 1) Exact line dynamic programming: forward/backward placement tables over
//    preallocated buffers, propagated slack-first through a dirty queue.
// 2) Loopy belief propagation over the same line tables in probability
//    form, damped, whose marginals drive decimation in recorded batches.
//    A bounded exact search checks the board after decimation; when it
//    proves the board unsatisfiable, a poison hunt bisects the batch
//    history, flips the culprit cell of the poisoned batch, or bans the
//    batch's cells from later batches when no single flip clears it.
// 3) Two-sided probing plus conflict search as the finisher.
// All budgets count work, never the clock, so two executions of the same
// set write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_ROOT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_ROOT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const OPEN = 0;
const INK = 1;
const BLANK = 2;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].split(' ').map(Number);
  const W = head[0];
  const H = head[1];
  const one = (s) => {
    const t = s.trim();
    return t === '0' ? new Int32Array(0) : Int32Array.from(t.split(' ').map(Number));
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(one(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(one(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function solveBoard(W, H, rowClues, colClues) {
  const grid = new Int8Array(W * H);
  const maxSide = Math.max(W, H);
  let maxBlocks = 1;
  for (const clue of rowClues) maxBlocks = Math.max(maxBlocks, clue.length);
  for (const clue of colClues) maxBlocks = Math.max(maxBlocks, clue.length);
  const stride = maxSide + 1;
  const prefInk = new Int32Array(stride);
  const prefBlank = new Int32Array(stride);
  const fwd = new Uint8Array((maxBlocks + 1) * stride);
  const bwd = new Uint8Array((maxBlocks + 1) * stride);
  const coverDiff = new Int32Array(stride);
  const strand = new Int8Array(maxSide);
  const touched = new Int32Array(maxSide);
  const trail = [];
  const rowHit = new Uint8Array(H);
  const colHit = new Uint8Array(W);
  const queue = [];
  let qHead = 0;
  let work = 0;
  const workCap = 400000 + 60 * W * H;
  let softCap = workCap;

  const slackOf = (clue, L) => {
    let need = Math.max(0, clue.length - 1);
    for (const n of clue) need += n;
    return L - need;
  };
  const rowSlack = rowClues.map((c) => slackOf(c, W));
  const colSlack = colClues.map((c) => slackOf(c, H));

  // Exact sweep of one line held in strand[0..L): applies every forced cell
  // in place, records their positions in touched, returns their count, or
  // -1 when the line admits no placement at all.
  function sweep(clue, L) {
    work++;
    const k = clue.length;
    prefInk[0] = 0;
    prefBlank[0] = 0;
    for (let i = 0; i < L; i++) {
      prefInk[i + 1] = prefInk[i] + (strand[i] === INK ? 1 : 0);
      prefBlank[i + 1] = prefBlank[i] + (strand[i] === BLANK ? 1 : 0);
    }
    const fitsAt = (j, s) => prefBlank[s + clue[j]] - prefBlank[s] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = prefInk[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * stride;
      const prev = (j - 1) * stride;
      for (let i = 0; i <= L; i++) {
        let ok = 0;
        if (i > 0 && fwd[base + i - 1] === 1 && strand[i - 1] !== INK) ok = 1;
        const s = i - len;
        if (ok === 0 && s >= 0 && fitsAt(j - 1, s)) {
          let left = 0;
          if (j === 1 && prefInk[s] === 0) left = 1;
          if (j > 1 && s >= 1 && fwd[prev + s - 1] === 1 && strand[s - 1] !== INK) left = 1;
          if (left === 1) ok = 1;
        }
        fwd[base + i] = ok;
      }
    }
    for (let i = 0; i <= L; i++) bwd[k * stride + i] = prefInk[L] - prefInk[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * stride;
      const next = (j + 1) * stride;
      for (let i = L; i >= 0; i--) {
        let ok = 0;
        if (i < L && bwd[base + i + 1] === 1 && strand[i] !== INK) ok = 1;
        const e = i + len;
        if (ok === 0 && e <= L && fitsAt(j, i)) {
          let right = 0;
          if (j === k - 1 && prefInk[L] - prefInk[e] === 0) right = 1;
          if (j < k - 1 && e < L && strand[e] !== INK && bwd[next + e + 1] === 1) right = 1;
          if (right === 1) ok = 1;
        }
        bwd[base + i] = ok;
      }
    }
    if (fwd[k * stride + L] !== 1) return -1;
    for (let i = 0; i < L; i++) coverDiff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * stride;
      const next = (j + 1) * stride;
      for (let s = 0; s + len <= L; s++) {
        let place = 0;
        if (fitsAt(j, s)) {
          let left = 0;
          if (j === 0 && prefInk[s] === 0) left = 1;
          if (j > 0 && s >= 1 && fwd[prev + s - 1] === 1 && strand[s - 1] !== INK) left = 1;
          const e = s + len;
          let right = 0;
          if (left === 1 && j === k - 1 && prefInk[L] - prefInk[e] === 0) right = 1;
          if (left === 1 && j < k - 1 && e < L && strand[e] !== INK && bwd[next + e + 1] === 1) right = 1;
          if (right === 1) place = 1;
        }
        if (place === 1) {
          coverDiff[s] += 1;
          coverDiff[s + len] -= 1;
        }
      }
    }
    let cover = 0;
    let nTouched = 0;
    for (let p = 0; p < L; p++) {
      cover += coverDiff[p];
      const canInk = cover > 0;
      let canBlank = false;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * stride + p] === 1 && bwd[j * stride + p + 1] === 1) canBlank = true;
      }
      const cur = strand[p];
      if (cur === INK && !canInk) return -1;
      if (cur === BLANK && !canBlank) return -1;
      if (cur === OPEN) {
        if (!canInk && !canBlank) return -1;
        if (!canBlank) {
          strand[p] = INK;
          touched[nTouched] = p;
          nTouched++;
        }
        if (!canInk) {
          strand[p] = BLANK;
          touched[nTouched] = p;
          nTouched++;
        }
      }
    }
    return nTouched;
  }

  function markLine(id) {
    if (id < H && rowHit[id] === 0) {
      rowHit[id] = 1;
      queue.push(id);
    }
    if (id >= H && colHit[id - H] === 0) {
      colHit[id - H] = 1;
      queue.push(id);
    }
  }

  function propagate() {
    while (qHead < queue.length) {
      const id = queue[qHead];
      qHead++;
      const isRow = id < H;
      if (isRow) rowHit[id] = 0;
      if (!isRow) colHit[id - H] = 0;
      const clue = isRow ? rowClues[id] : colClues[id - H];
      const L = isRow ? W : H;
      for (let p = 0; p < L; p++) strand[p] = isRow ? grid[id * W + p] : grid[p * W + (id - H)];
      const n = sweep(clue, L);
      if (n === -1) return false;
      for (let t = 0; t < n; t++) {
        const p = touched[t];
        const idx = isRow ? id * W + p : p * W + (id - H);
        grid[idx] = strand[p];
        trail.push(idx);
        markLine(isRow ? H + p : p);
      }
    }
    return true;
  }

  function assign(idx, val) {
    grid[idx] = val;
    trail.push(idx);
    markLine(Math.floor(idx / W));
    markLine(H + (idx % W));
  }

  function undoTo(mark) {
    while (trail.length > mark) {
      const idx = trail.pop();
      grid[idx] = OPEN;
    }
    queue.length = 0;
    qHead = 0;
    rowHit.fill(0);
    colHit.fill(0);
  }

  // ---- Probing + conflict search -------------------------------------
  // Sound and complete within its work budget: a false return with work
  // still under the cap is a proof that the current board has no solution.
  function probe(idx, val) {
    const mark = trail.length;
    assign(idx, val);
    const ok = propagate();
    const forced = [];
    if (ok) {
      for (let t = mark; t < trail.length; t++) forced.push(trail[t] * 4 + grid[trail[t]]);
    }
    undoTo(mark);
    return { ok, forced };
  }

  function candidates() {
    const list = [];
    for (let idx = 0; idx < W * H; idx++) {
      if (grid[idx] === OPEN) {
        const y = Math.floor(idx / W);
        const x = idx % W;
        list.push({ idx, key: Math.min(rowSlack[y], colSlack[x]) * 1000000 + idx });
      }
    }
    list.sort((a, b) => a.key - b.key);
    return list.map((entry) => entry.idx);
  }

  function dive() {
    for (;;) {
      if (trail.length === W * H) return true;
      if (work > softCap) return false;
      let moved = false;
      const cand = candidates();
      for (const idx of cand) {
        if (!moved && work <= softCap && grid[idx] === OPEN) {
          const inkTry = probe(idx, INK);
          if (!inkTry.ok) {
            assign(idx, BLANK);
            if (!propagate()) return false;
            moved = true;
          }
          if (inkTry.ok && !moved) {
            const blankTry = probe(idx, BLANK);
            if (!blankTry.ok) {
              assign(idx, INK);
              if (!propagate()) return false;
              moved = true;
            }
            if (blankTry.ok) {
              const seen = new Set(inkTry.forced);
              const shared = blankTry.forced.filter((code) => seen.has(code));
              if (shared.length > 0) {
                for (const code of shared) assign(Math.floor(code / 4), code % 4);
                if (!propagate()) return false;
                moved = true;
              }
            }
          }
        }
      }
      if (!moved) break;
    }
    if (trail.length === W * H) return true;
    if (work > softCap) return false;
    const cand = candidates();
    if (cand.length === 0) return true;
    const idx = cand[0];
    const order = [INK, BLANK];
    for (const val of order) {
      const mark = trail.length;
      assign(idx, val);
      const ok = propagate();
      if (ok && dive()) return true;
      undoTo(mark);
    }
    return false;
  }

  // Bounded exact check of the current board; the board is restored
  // before returning. 'solved' stashes the found grid in `rescued`.
  let rescued = null;
  function satCheck(budget) {
    const snap = grid.slice();
    const tlen = trail.length;
    rescued = null;
    softCap = work + budget;
    const ok = dive();
    let verdict = 'unknown';
    if (ok) {
      rescued = grid.slice();
      verdict = 'solved';
    }
    if (!ok && work <= softCap) verdict = 'unsat';
    softCap = workCap;
    undoTo(tlen);
    grid.set(snap);
    return verdict;
  }

  // ---- Belief propagation layer -------------------------------------
  // rowMsg[y * W + x] and colMsg[x * H + y] hold factor-to-cell log-odds.
  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  const bpA = new Float64Array(stride);
  const bpE = new Float64Array(stride);
  const bpPrefA = new Float64Array(stride);
  const bpPrefE = new Float64Array(stride);
  const bpAlpha = new Float64Array((maxBlocks + 1) * stride);
  const bpBeta = new Float64Array((maxBlocks + 1) * stride);
  const bpG = new Float64Array(stride);
  const bpGPref = new Float64Array(stride + 1);
  const bpM1 = new Float64Array(maxSide);
  const bpCav = new Float64Array(maxSide);
  const bpFixed = new Int8Array(maxSide);
  const bpOut = new Float64Array(maxSide);
  let bpWork = 0;
  const bpCap = 60000 * (W + H);
  let bpRate = 0.65;
  let bpSwap = false;

  const sigmoid = (v) => 1 / (1 + Math.exp(-v));

  // One line's messages. cav[p] is the cell-to-factor filled probability,
  // fixed[p] the decided state (OPEN when free). Writes log-odds into out.
  // Returns false when the line's total placement weight vanished.
  function bpLine(clue, L, cav, fixed, out) {
    bpWork++;
    const k = clue.length;
    for (let p = 0; p < L; p++) {
      let a = cav[p];
      if (fixed[p] === INK) a = 0.999999;
      if (fixed[p] === BLANK) a = 0.000001;
      if (a < 0.000001) a = 0.000001;
      if (a > 0.999999) a = 0.999999;
      bpA[p] = a;
      bpE[p] = 1 - a;
    }
    bpPrefA[0] = 1;
    bpPrefE[0] = 1;
    for (let i = 0; i < L; i++) {
      bpPrefA[i + 1] = bpPrefA[i] * bpA[i];
      bpPrefE[i + 1] = bpPrefE[i] * bpE[i];
    }
    const segProd = (s, len) => {
      const base = bpPrefA[s];
      if (base > 0) return bpPrefA[s + len] / base;
      let prod = 1;
      for (let p = s; p < s + len; p++) prod *= bpA[p];
      return prod;
    };
    const sufEmpty = (from) => {
      const base = bpPrefE[from];
      if (base > 0) return bpPrefE[L] / base;
      let prod = 1;
      for (let p = from; p < L; p++) prod *= bpE[p];
      return prod;
    };
    for (let i = 0; i <= L; i++) bpAlpha[i] = bpPrefE[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * stride;
      const prev = (j - 1) * stride;
      bpAlpha[base] = 0;
      for (let i = 1; i <= L; i++) {
        let sum = bpAlpha[base + i - 1] * bpE[i - 1];
        const s = i - len;
        if (s >= 0) {
          let left = 0;
          if (j === 1) left = bpPrefE[s];
          if (j > 1 && s >= 1) left = bpAlpha[prev + s - 1] * bpE[s - 1];
          sum += left * segProd(s, len);
        }
        bpAlpha[base + i] = sum;
      }
    }
    for (let i = 0; i <= L; i++) bpBeta[k * stride + i] = sufEmpty(i);
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * stride;
      const next = (j + 1) * stride;
      bpBeta[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let sum = bpBeta[base + i + 1] * bpE[i];
        const e = i + len;
        if (e <= L) {
          let right = 0;
          if (j === k - 1) right = sufEmpty(e);
          if (j < k - 1 && e < L) right = bpBeta[next + e + 1] * bpE[e];
          sum += segProd(i, len) * right;
        }
        bpBeta[base + i] = sum;
      }
    }
    const total = bpAlpha[k * stride + L];
    if (!(total > 0) || !Number.isFinite(total)) return false;
    for (let p = 0; p < L; p++) bpM1[p] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * stride;
      const next = (j + 1) * stride;
      const lastStart = L - len;
      for (let s = 0; s <= lastStart; s++) {
        let left = 0;
        if (j === 0) left = bpPrefE[s];
        if (j > 0 && s >= 1) left = bpAlpha[prev + s - 1] * bpE[s - 1];
        const e = s + len;
        let right = 0;
        if (j === k - 1) right = sufEmpty(e);
        if (j < k - 1 && e < L) right = bpBeta[next + e + 1] * bpE[e];
        bpG[s] = left * segProd(s, len) * right;
      }
      bpGPref[0] = 0;
      for (let s = 0; s <= lastStart; s++) bpGPref[s + 1] = bpGPref[s] + bpG[s];
      for (let p = 0; p < L; p++) {
        const lo = Math.max(0, p - len + 1);
        const hi = Math.min(p, lastStart);
        if (hi >= lo) bpM1[p] += bpGPref[hi + 1] - bpGPref[lo];
      }
    }
    for (let p = 0; p < L; p++) {
      let m0 = 0;
      for (let j = 0; j <= k; j++) m0 += bpAlpha[j * stride + p] * bpBeta[j * stride + p + 1];
      const m1 = bpM1[p] / bpA[p];
      let msg = 0;
      if (m1 > 0 && m0 > 0) msg = Math.log(m1) - Math.log(m0);
      if (m1 === 0 && m0 > 0) msg = -30;
      if (m0 === 0 && m1 > 0) msg = 30;
      if (msg > 30) msg = 30;
      if (msg < -30) msg = -30;
      out[p] = msg;
    }
    return true;
  }

  function bpRows() {
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        bpCav[x] = sigmoid(colMsg[x * H + y]);
        bpFixed[x] = grid[y * W + x];
      }
      if (bpLine(rowClues[y], W, bpCav, bpFixed, bpOut)) {
        for (let x = 0; x < W; x++) {
          const slot = y * W + x;
          if (bpFixed[x] === OPEN) {
            const merged = rowMsg[slot] + bpRate * (bpOut[x] - rowMsg[slot]);
            const d = Math.abs(merged - rowMsg[slot]);
            if (d > maxDelta) maxDelta = d;
            rowMsg[slot] = merged;
          }
        }
      }
    }
    return maxDelta;
  }

  function bpCols() {
    let maxDelta = 0;
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        bpCav[y] = sigmoid(rowMsg[y * W + x]);
        bpFixed[y] = grid[y * W + x];
      }
      if (bpLine(colClues[x], H, bpCav, bpFixed, bpOut)) {
        for (let y = 0; y < H; y++) {
          const slot = x * H + y;
          if (bpFixed[y] === OPEN) {
            const merged = colMsg[slot] + bpRate * (bpOut[y] - colMsg[slot]);
            const d = Math.abs(merged - colMsg[slot]);
            if (d > maxDelta) maxDelta = d;
            colMsg[slot] = merged;
          }
        }
      }
    }
    return maxDelta;
  }

  function bpPass() {
    if (bpSwap) return Math.max(bpCols(), bpRows());
    return Math.max(bpRows(), bpCols());
  }

  function beliefOf(idx) {
    const y = Math.floor(idx / W);
    const x = idx % W;
    return rowMsg[y * W + x] + colMsg[x * H + y];
  }

  // Per-attempt decimation record: batchMarks[i] is the trail length
  // before batch i, batchCells[i] its cells in confidence order.
  let batchMarks = [];
  let batchCells = [];
  let banSet = new Set();

  // One decimation run under a parameter set. Returns 'full', 'stall'
  // or 'fail' (the last recorded batch contradicted; already undone).
  function decimateRun(par) {
    let ti = 0;
    while (trail.length < W * H && bpWork <= bpCap) {
      if (par.stopAt > 0 && trail.length >= par.stopAt) return 'stall';
      let delta = 1;
      let passes = 0;
      while (delta > par.deltaStop && passes < par.passCap && bpWork <= bpCap) {
        delta = bpPass();
        passes++;
      }
      if (trail.length === W * H) return 'full';
      const ranked = [];
      for (let idx = 0; idx < W * H; idx++) {
        if (grid[idx] === OPEN && !banSet.has(idx)) ranked.push({ idx, b: beliefOf(idx) });
      }
      if (ranked.length === 0) return 'stall';
      ranked.sort((a, b) => Math.abs(b.b) - Math.abs(a.b) || (par.tieDesc ? b.idx - a.idx : a.idx - b.idx));
      const thr = ti < par.thresholds.length ? par.thresholds[ti] : 0;
      const batch = [];
      for (const cell of ranked) {
        if (Math.abs(cell.b) >= thr && batch.length < par.batchCap) {
          batch.push({ idx: cell.idx, val: cell.b > 0 ? INK : BLANK });
        }
      }
      if (batch.length === 0) {
        ti++;
        if (ti > par.thresholds.length) {
          const top = ranked[0];
          batch.push({ idx: top.idx, val: top.b > 0 ? INK : BLANK });
        }
      }
      if (batch.length > 0) {
        const mark = trail.length;
        batchMarks.push(mark);
        batchCells.push(batch);
        for (const cell of batch) {
          grid[cell.idx] = cell.val;
          trail.push(cell.idx);
          markLine(Math.floor(cell.idx / W));
          markLine(H + (cell.idx % W));
        }
        if (!propagate()) {
          undoTo(mark);
          return 'fail';
        }
        if (thr > 0) ti = Math.max(0, ti - 1);
      }
    }
    return trail.length === W * H ? 'full' : 'stall';
  }

  // The board is proven unsatisfiable: find the poisoned batch (bisect
  // the recorded history unless it is known), then flip one of its cells
  // or ban the whole batch. Returns 'solved', 'fixed', 'banned', 'giveup'.
  function poisonHunt(knownBatch) {
    let bi = knownBatch;
    if (bi < 0) {
      // Undo only moves backward, so the recorded states are scanned
      // from the newest down: the first state that is not proven
      // unsatisfiable sits right before the poisoned batch.
      const marks2 = [...batchMarks, trail.length];
      bi = -1;
      for (let i = batchMarks.length - 1; i >= 0; i--) {
        undoTo(marks2[i]);
        const c = satCheck(8000);
        if (c === 'solved') {
          grid.set(rescued);
          return 'solved';
        }
        if (c !== 'unsat') {
          bi = i;
          break;
        }
      }
      if (bi < 0) return 'giveup';
    }
    if (bi < 0 || bi >= batchCells.length) return 'giveup';
    const mark = batchMarks[bi];
    const cells = batchCells[bi];
    for (let ci = cells.length - 1; ci >= 0; ci--) {
      undoTo(mark);
      for (let cj = 0; cj < cells.length; cj++) {
        if (cj !== ci) {
          const cell = cells[cj];
          grid[cell.idx] = cell.val;
          trail.push(cell.idx);
          markLine(Math.floor(cell.idx / W));
          markLine(H + (cell.idx % W));
        }
      }
      assign(cells[ci].idx, cells[ci].val === INK ? BLANK : INK);
      if (propagate()) {
        const c = satCheck(4000);
        if (c === 'solved') {
          grid.set(rescued);
          return 'solved';
        }
        if (c !== 'unsat') {
          cells[ci] = { idx: cells[ci].idx, val: cells[ci].val === INK ? BLANK : INK };
          batchMarks.length = bi + 1;
          batchCells.length = bi + 1;
          return 'fixed';
        }
      }
    }
    undoTo(mark);
    batchMarks.length = bi;
    batchCells.length = bi;
    for (const cell of cells) banSet.add(cell.idx);
    return 'banned';
  }

  function bpAttempt(par) {
    bpRate = par.rate;
    bpSwap = par.swap;
    batchMarks = [];
    batchCells = [];
    banSet = new Set();
    let hunts = 0;
    for (;;) {
      const res = decimateRun(par);
      if (res === 'full') return true;
      if (res === 'fail') {
        hunts++;
        if (hunts > 8) return false;
        const h = poisonHunt(batchCells.length - 1);
        if (h === 'solved') return true;
        if (h === 'giveup') return false;
      }
      if (res === 'stall') {
        if (dive()) return true;
        if (work > softCap) return false;
        // dive proved the current board unsatisfiable: hunt the poison
        hunts++;
        if (hunts > 8) return false;
        const h = poisonHunt(-1);
        if (h === 'solved') return true;
        if (h === 'giveup') return false;
      }
    }
  }

  const attempts = [
    { rate: 0.65, swap: false, tieDesc: false, passCap: 24, deltaStop: 0.03, batchCap: 100000, stopAt: 3700, thresholds: [7, 5, 3.5, 2.5, 1.8, 1.2, 0.8, 0.5, 0.3, 0.15] },
    { rate: 0.5, swap: true, tieDesc: true, passCap: 24, deltaStop: 0.03, batchCap: 48, stopAt: 3400, thresholds: [9, 6, 4, 2.8, 2, 1.4, 0.9, 0.6, 0.35, 0.2] },
    { rate: 0.8, swap: false, tieDesc: true, passCap: 20, deltaStop: 0.04, batchCap: 24, stopAt: 0, thresholds: [5, 3, 2, 1.4, 1, 0.7, 0.45, 0.3, 0.18, 0.1] },
  ];

  const opening = [];
  for (let id = 0; id < H + W; id++) opening.push(id);
  opening.sort((a, b) => {
    const sa = a < H ? rowSlack[a] : colSlack[a - H];
    const sb = b < H ? rowSlack[b] : colSlack[b - H];
    return sa - sb || a - b;
  });
  for (const id of opening) markLine(id);
  if (propagate()) {
    const baseMark = trail.length;
    let solved = trail.length === W * H;
    for (const par of attempts) {
      if (solved) break;
      undoTo(baseMark);
      rowMsg.fill(0);
      colMsg.fill(0);
      if (bpAttempt(par)) solved = true;
    }
    if (!solved) {
      undoTo(baseMark);
      dive();
    }
  }
  return grid;
}

for (const id of readdirSync(IN_ROOT).sort()) {
  const text = readFileSync(join(IN_ROOT, id, 'puzzle.txt'), 'utf8');
  const pz = readPuzzle(text);
  const grid = solveBoard(pz.W, pz.H, pz.rows, pz.cols);
  const lines = [];
  for (let y = 0; y < pz.H; y++) {
    let row = '';
    for (let x = 0; x < pz.W; x++) row += grid[y * pz.W + x] === INK ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUT_ROOT, id), { recursive: true });
  writeFileSync(join(OUT_ROOT, id, 'solution.txt'), lines.join('\n') + '\n');
}
