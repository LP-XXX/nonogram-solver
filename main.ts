import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

function parsePuzzle(text) {
  const lines = text.trimStart().split(/\r?\n/);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  function clue(line) {
    const s = line.trim();
    return s === '0' || !s ? [] : s.split(/\s+/).map(Number);
  }
  const rows = lines.slice(1, height + 1).map(clue);
  const cols = lines.slice(height + 1, height + width + 1).map(clue);
  return { width, height, rows, cols };
}

function formatGrid(width, height, grid) {
  let out = '';
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) out += grid[y * width + x] === FILLED ? '#' : '.';
    out += '\n';
  }
  return out;
}

function lineClueMatches(grid, start, stride, length, clue) {
  let block = 0, run = 0;
  for (let i = 0; i <= length; i++) {
    const value = i === length ? EMPTY : grid[start + i * stride];
    if (value === UNKNOWN) return false;
    if (value === FILLED) run++;
    else if (run) {
      if (run !== clue[block++]) return false;
      run = 0;
    }
  }
  return block === clue.length;
}

function verify({ width, height, rows, cols }, grid) {
  return rows.every((c, y) => lineClueMatches(grid, y * width, 1, width, c))
    && cols.every((c, x) => lineClueMatches(grid, x, width, height, c));
}

function clamp(p) { return Math.min(1-1e-7, Math.max(1e-7,p)); }

function dampMsg(old, raw, damp, temp, linear) {
  const v = clamp(raw);
  if (linear) {
    const odds = (v/(1-v))**temp;
    return damp*old + (1-damp)*(temp === 1 ? v : odds/(1+odds));
  }
  if (damp === 0.5 && temp === 1) {
    const a = Math.sqrt(old*v);
    return a/(a+Math.sqrt((1-old)*(1-v)));
  }
  // Tempering multiplies log odds. Geometric damping combines them linearly.
  const odds = v/(1-v), prior = old/(1-old);
  const ratio = damp === 0.5 ? Math.sqrt(prior * odds**temp)
    : prior**damp * odds**(temp*(1-damp));
  return ratio/(1+ratio);
}

const CORE = [[0.49999,4],[0.4999,12],[0.4999,4],[0.499,3]];
const CASCADE = [[0.49999,4],[0.4999,4],[0.499,3],[0.49,3]];
const MASK = 0x3fffffff;

function runWeight(black, pos, run) {
  const first = black[pos];
  switch (run) {
    case 1: return first;
    case 2: return first * black[pos+1];
    case 3: return first * black[pos+1] * black[pos+2];
    default: {
      let weight = first;
      for (let x = pos+1; x < pos+run; x++) weight *= black[x];
      return weight;
    }
  }
}

function addRunMass(post, pos, run, mass) {
  switch (run) {
    case 1: post[pos] += mass; break;
    case 2: post[pos] += mass; post[pos+1] += mass; break;
    case 3: post[pos] += mass; post[pos+1] += mass; post[pos+2] += mass; break;
    default:
      for (let x = pos; x < pos+run; x++) post[x] += mass;
  }
}

function compileClue(clue, length) {
  const sum = clue.reduce((a, b) => a + b, 0);
  if (sum + Math.max(0, clue.length - 1) > length ||
      clue.some(n => !Number.isSafeInteger(n) || n < 1)) return { impossible: true };
  const M = sum + clue.length + 1;
  const type = new Uint8Array(M);
  let s = 0;
  for (const n of clue) {
    type[s++] = 0; // Leading gap; empty loops, filled advances.
    for (let r = 1; r < n; r++) type[s++] = 1;
    type[s++] = 2; // Completed block; empty advances.
  }
  type[s] = 3;
  const fill = [0,0,0], stay = [0,0,0], step = [0,0,0], accept = [0,0,0];
  for (let j = 0; j < Math.min(M, 90); j++) {
    const k = (j / 30) | 0, bit = 1 << (j % 30);
    if (type[j] < 2) fill[k] |= bit;
    if (type[j] === 0 || type[j] === 3) stay[k] |= bit;
    if (type[j] === 2) step[k] |= bit;
    if (j >= M - 2) accept[k] |= bit;
  }
  return { M, type, fill, stay, step, accept };
}

class Solver {
  constructor(puzzle) {
    const { width: W, height: H, rows, cols } = puzzle;
    const N = W * H, L = Math.max(W, H);
    Object.assign(this, { puzzle, W, H, N, top: 0, units: 0, limit: Infinity });
    this.lines = [...rows, ...cols].map((c, id) => compileClue(c, id < H ? W : H));
    this.grid = new Int8Array(N);
    this.boundDirty = new Uint8Array(W + H).fill(1);
    this.boundPrefix = new Uint32Array(L + 1);
    this.boundFixed = new Int8Array(L + 1);
    this.boundReach = new Uint8Array(L + 1);
    this.boundPlace = new Uint8Array((L + 1) * (L + 1));
    this.trail = new Int32Array(N);
    this.F = Array.from({length: 3}, () => new Int32Array(L + 1));
    this.dirty = new Int32Array(Math.max(W + H, 2 * N));
    this.inQ = new Uint8Array(W + H);
    let cap = 256;
    while (cap <= W + H) cap *= 2;
    this.queue = new Int32Array(cap);
    this.firstIdx = new Int32Array(N);
    this.firstVal = new Int8Array(N);
    this.agreed = new Int32Array(N);
    this.agreeVal = new Int8Array(N);
    this.rowUnk = new Int32Array(H);
    this.colUnk = new Int32Array(W);
    this.candidates = new Int32Array(N);
    this.neighbors = new Int8Array(N);
    this.r2c = new Float64Array(N); this.c2r = new Float64Array(N);
    this.marg = new Float64Array(N); this.streak = new Uint16Array(N);
    this.frontDistance = new Uint16Array(N); this.frontRank = new Float64Array(N);
    this.rounded = new Int8Array(N); this.input = new Float64Array(L);
    this.ext = new Float64Array(L); this.post = new Float64Array(L);
    this.alpha = new Float64Array((L+1)*(L+2));
    this.beta = new Float64Array(L+3);
    this.lo = new Int32Array(L+1); this.hi = new Int32Array(L+1);
    this.tail = 0;
  }

  assign(i, value) {
    this.grid[i] = value;
    this.trail[this.top++] = i;
    this.boundDirty[(i / this.W) | 0] = 1;
    this.boundDirty[this.H + i % this.W] = 1;
  }

  undoMain(mark) {
    while (this.top > mark) {
      const i = this.trail[--this.top];
      this.grid[i] = UNKNOWN;
      this.boundDirty[(i / this.W) | 0] = 1;
      this.boundDirty[this.H + i % this.W] = 1;
    }
  }

  enqueue(id) {
    if (this.inQ[id]) return;
    this.inQ[id] = 1;
    this.queue[this.tail++ & (this.queue.length - 1)] = id;
  }

  solveLineDirect(id) {
    const c = this.lines[id];
    if (c.impossible) return -1;
    const row = id < this.H;
    const start = row ? id * this.W : id - this.H, stride = row ? 1 : this.W;
    const length = row ? this.W : this.H, cross = row ? this.H : 0;
    if (c.M > 90) return this.scalarLine(c, start, stride, length, cross);
    const before = this.top, { grid } = this;
    const [F0,F1,F2] = this.F;
    const [f0,f1,f2] = c.fill, [s0,s1,s2] = c.stay, [t0,t1,t2] = c.step;
    let a0 = 1, a1 = 0, a2 = 0;
    F0[0] = 1; F1[0] = F2[0] = 0;
    for (let i = 0, j = start; i < length; j += stride) {
      const v = grid[j], f = v === EMPTY ? 0 : MASK, e = v === FILLED ? 0 : MASK;
      const m0 = a0 & ((f0 & f) | (t0 & e));
      const m1 = a1 & ((f1 & f) | (t1 & e));
      const m2 = a2 & ((f2 & f) | (t2 & e));
      i++;
      F0[i] = a0 = (a0 & s0 & e) | ((m0 << 1) & MASK);
      F1[i] = a1 = (a1 & s1 & e) | ((m1 << 1) & MASK) | (m0 >>> 29);
      F2[i] = a2 = (a2 & s2 & e) | ((m2 << 1) & MASK) | (m1 >>> 29);
      if (!(a0 | a1 | a2)) return -1;
    }
    let b0 = a0 & c.accept[0], b1 = a1 & c.accept[1], b2 = a2 & c.accept[2];
    if (!(b0 | b1 | b2)) return -1;
    for (let i = length - 1, j = start + i * stride; i >= 0; i--, j -= stride) {
      const v = grid[j], f = v === EMPTY ? 0 : MASK, e = v === FILLED ? 0 : MASK;
      const r0 = (b0 >>> 1) | ((b1 & 1) << 29);
      const r1 = (b1 >>> 1) | ((b2 & 1) << 29), r2 = b2 >>> 1;
      const u0 = F0[i] & r0 & f0 & f, u1 = F1[i] & r1 & f1 & f, u2 = F2[i] & r2 & f2 & f;
      const v0 = F0[i] & ((b0 & s0) | (r0 & t0)) & e;
      const v1 = F1[i] & ((b1 & s1) | (r1 & t1)) & e;
      const v2 = F2[i] & ((b2 & s2) | (r2 & t2)) & e;
      b0 = u0 | v0; b1 = u1 | v1; b2 = u2 | v2;
      if (!v && (!(u0 | u1 | u2) || !(v0 | v1 | v2))) {
        this.assign(j, (u0 | u1 | u2) ? FILLED : EMPTY);
        this.enqueue(cross + i);
      }
    }
    return this.top - before;
  }

  // Same DFA with byte states for oversized synthetic lines.
  scalarLine({M, type}, start, stride, length, cross) {
    const F = new Uint8Array((length + 1) * M);
    let back = new Uint8Array(M + 1), prev = new Uint8Array(M + 1);
    F[0] = 1;
    for (let i = 0; i < length; i++) {
      const value = this.grid[start + i * stride], dest = (i + 1) * M;
      for (let s = 0; s < M; s++) if (F[i * M + s]) {
        if (value !== EMPTY && type[s] < 2) F[dest + s + 1] = 1;
        if (value !== FILLED && type[s] !== 1) F[dest + s + (type[s] === 2)] = 1;
      }
    }
    back[M - 1] = F[length * M + M - 1];
    back[M - 2] = F[length * M + M - 2];
    if (!back[M - 1] && !back[M - 2]) return -1;
    const before = this.top;
    for (let i = length - 1; i >= 0; i--) {
      const j = start + i * stride, v = this.grid[j];
      let canF = false, canE = false;
      for (let s = 0; s < M; s++) {
        const f = v !== EMPTY && type[s] < 2 && back[s + 1];
        const e = v !== FILLED && type[s] !== 1 && back[s + (type[s] === 2)];
        prev[s] = (f || e) && F[i * M + s];
        if (prev[s]) { canF ||= f; canE ||= e; }
      }
      if (!v && (!canF || !canE)) {
        this.assign(j, canF ? FILLED : EMPTY);
        this.enqueue(cross + i);
      }
      [back, prev] = [prev, back];
    }
    return this.top - before;
  }

  propagate(count, stop = this.limit) {
    this.tail = 0;
    this.inQ.fill(0);
    for (let i = 0; i < count; i++) this.enqueue(this.dirty[i]);
    for (let head = 0; head < this.tail; head++) {
      if (this.units >= stop) return -2;
      const id = this.queue[head & (this.queue.length - 1)];
      this.inQ[id] = 0;
      this.units++;
      if (this.solveLineDirect(id) < 0) return -1;
    }
    return 1;
  }

  initial() {
    for (let i = 0; i < this.lines.length; i++) this.dirty[i] = i;
    const status = this.propagate(this.lines.length);
    if (status !== 1) this.undoMain(0);
    this.root = this.top;
    return status;
  }

  dirtyCell(i, pos = 0) {
    this.dirty[pos] = (i / this.W) | 0;
    this.dirty[pos + 1] = this.H + i % this.W;
  }

  guess(i, v, stop) {
    this.assign(i, v);
    this.dirtyCell(i);
    return this.propagate(2, stop);
  }

  selectProbeCandidates(frontierOnly) {
    const { W, H, N, grid, rowUnk, colUnk, candidates, neighbors } = this;
    rowUnk.fill(0); colUnk.fill(0);
    let count = 0;
    const frontier = frontierOnly && N - this.top > 480;
    for (let i = 0; i < N; i++) if (!grid[i]) {
      const y = (i / W) | 0, x = i % W;
      rowUnk[y]++; colUnk[x]++;
      neighbors[i] = +(x === 0 || !!grid[i-1]) + +(x+1 === W || !!grid[i+1])
          + +(y === 0 || !!grid[i-W]) + +(y+1 === H || !!grid[i+W]);
      if (frontier && !neighbors[i]) continue;
      candidates[count++] = i;
    }
    const tight = i => Math.min(rowUnk[(i / W) | 0], colUnk[i % W]);
    candidates.subarray(0,count).sort((a,b) => neighbors[b]-neighbors[a] || tight(a)-tight(b) || a-b);
    return frontier ? Math.min(count, 48) : count;
  }

  exactFP1DFS(nodeLim, unitBudget, frontierOnly) {
    const stop = Math.min(this.limit, this.units + unitBudget);
    const { grid, trail, firstIdx, firstVal, agreed, agreeVal, N } = this;
    let nodes = 0;
    const dfs = () => {
      if (this.top === N) return verify(this.puzzle, grid);
      if (++nodes > nodeLim || this.units >= stop) return false;
      let count = 0, cursor = 0, rankedUnknown = 0;
      while (this.top < N && this.units < stop) {
        const passStart = this.top, unknown = N - passStart;
        if (!count || 5 * unknown <= 4 * rankedUnknown || frontierOnly) {
          count = this.selectProbeCandidates(frontierOnly);
          rankedUnknown = unknown;
          cursor = 0;
        }
        let best = -1, product = -1, balance = -1, tightness = Infinity, pref = FILLED;
        let moved = false;
        for (let n = 0; n < count; n++) {
          const i = this.candidates[cursor], mark = this.top;
          if (++cursor === count) cursor = 0;
          if (grid[i]) continue;
          const r1 = this.guess(i, FILLED, stop);
          if (r1 === 1 && this.top === N && verify(this.puzzle, grid)) return true;
          if (r1 !== 1 || this.top === N) {
            this.undoMain(mark);
            if (r1 === -2 || this.guess(i, EMPTY, stop) !== 1) return false;
            moved = true; break;
          }
          const g1 = this.top - mark;
          for (let k = 0; k < g1; k++) {
            const j = firstIdx[k] = trail[mark+k];
            firstVal[j] = grid[j];
          }
          this.undoMain(mark);
          const r0 = this.guess(i, EMPTY, stop), g0 = this.top - mark;
          if (r0 === 1 && this.top === N && verify(this.puzzle, grid)) {
            for (let k = 0; k < g1; k++) firstVal[firstIdx[k]] = UNKNOWN;
            return true;
          }
          let shared = 0;
          for (let k = mark; k < this.top; k++) {
            const j = trail[k];
            if (grid[j] === firstVal[j]) {
              agreed[shared] = j; agreeVal[shared++] = grid[j];
            }
          }
          const failed = r0 === -1 || this.top === N;
          this.undoMain(mark);
          for (let k = 0; k < g1; k++) {
            const j = firstIdx[k];
            if (failed && r0 !== -2) this.assign(j, firstVal[j]);
            firstVal[j] = UNKNOWN;
          }
          if (r0 === -2) return false;
          if (failed) { moved = true; break; }
          if (shared) {
            for (let k = 0; k < shared; k++) {
              this.assign(agreed[k], agreeVal[k]); this.dirtyCell(agreed[k], 2*k);
            }
            if (this.propagate(2*shared, stop) !== 1) return false;
            moved = true; break;
          }
          const score = (1+g1)*(1+g0), min = Math.min(g1,g0);
          const tight = Math.min(this.rowUnk[(i / this.W) | 0], this.colUnk[i % this.W]);
          if (score > product || (score === product && (min > balance ||
              (min === balance && (tight < tightness || (tight === tightness && i < best)))))) {
            best = i; product = score; balance = min; tightness = tight;
            pref = g1 >= g0 ? FILLED : EMPTY;
          }
        }
        if (moved) {
          // Preserve the gain tie-break based on the current unknown counts.
          for (let k = passStart; k < this.top; k++) {
            const j = trail[k];
            this.rowUnk[(j / this.W) | 0]--;
            this.colUnk[j % this.W]--;
          }
          continue;
        }
        if (best < 0) return false;
        const mark = this.top;
        for (const v of [pref, 3-pref]) {
          if (this.guess(best, v, stop) === 1 && dfs()) return true;
          this.undoMain(mark);
          if (nodes > nodeLim || this.units >= stop) break;
        }
        return false;
      }
      return this.top === N && verify(this.puzzle, grid);
    };
    const saved = this.top;
    if (dfs()) return true;
    this.exactTruncated = nodes > nodeLim || this.units >= stop;
    this.undoMain(saved);
    return false;
  }

  // Displacement g counts surplus whites before block k. Mark each possible
  // placement reached from the left, then retain those that reach the end.
  rebuildBounds(id, plan, length) {
    const { runs, starts, span, rMin, rMax } = plan;
    const { boundFixed: fixed, boundPrefix: prefix, boundReach: reach,
            boundPlace: supported } = this;
    this.boundDirty[id] = 0;
    plan.clipped = false;
    if (!runs.length || span === 1) return;
    const row = id < this.H, start = row ? id * this.W : id - this.H;
    const stride = row ? 1 : this.W;
    let known = 0;
    for (let i = 0, j = start; i < length; i++, j += stride) {
      const v = fixed[i] = this.grid[j];
      known += +(v !== UNKNOWN);
      prefix[i+1] = prefix[i] + +(v === EMPTY);
    }
    if (!known || known === length) return;
    reach.fill(0, 0, span);
    reach[0] = 1;
    for (let k = 0; k < runs.length; k++) {
      const start = starts[k], run = runs[k], base = k * span, sep = k+1 < runs.length;
      let waiting = 0;
      for (let g = 0; g < span; g++) {
        const pos = start + g, end = pos + run;
        waiting = reach[g] || (waiting && fixed[pos-1] !== FILLED);
        reach[g] = supported[base+g] = +(waiting && prefix[end] === prefix[pos] &&
                                          (!sep || fixed[end] !== FILLED));
      }
    }
    const slack = span - 1, tail = starts[runs.length];
    reach[slack] = 1;
    for (let g = slack-1; g >= 0; g--)
      reach[g] = +(reach[g+1] && fixed[tail+g] !== FILLED);
    let kept = 0;
    for (let k = runs.length-1; k >= 0; k--) {
      const base = k * span, start = starts[k];
      let lo = span, hi = -1, waiting = 0;
      for (let g = slack; g >= 0; g--) {
        const active = supported[base+g] && reach[g];
        if (active) {
          lo = g;
          if (hi < 0) hi = g;
        }
        waiting = reach[g] = +(active || (waiting && fixed[start+g] !== FILLED));
      }
      if (hi < 0) return;
      rMin[k] = lo; rMax[k] = hi;
      kept += hi - lo + 1;
    }
    plan.clipped = kept < runs.length * span;
  }

  clippedMass(plan) {
    const { runs, starts, span, forward, placement, backward, black, white, rMin, rMax } = plan;
    const { post, ext } = this, count = runs.length, slack = span - 1;
    forward[0] = 1;
    for (let g = 1; g <= rMax[0]; g++) forward[g] = forward[g-1] * white[g-1];
    for (let k = 0; k < count; k++) {
      const lo = rMin[k], hi = rMax[k], base = k*span, next = base+span;
      const start = starts[k], run = runs[k], nextStart = starts[k+1];
      const sepWeight = k+1 < count ? white : plan.unitWeight;
      const first = runWeight(black, start+lo, run) * sepWeight[start+lo+run];
      placement[base+lo] = first;
      let previous = forward[next+lo] = forward[base+lo] * first;
      for (let g = lo+1; g <= hi; g++) {
        const pos = start+g, j = base+g;
        const weight = runWeight(black, pos, run) * sepWeight[pos+run];
        placement[j] = weight;
        previous = forward[next+g] = forward[j]*weight + previous*white[nextStart+g-1];
      }
      // Beyond this block's last placement the next row can only take whites.
      const nextHi = k+1 < count ? rMax[k+1] : slack;
      for (let g = hi+1; g <= nextHi; g++)
        previous = forward[next+g] = previous * white[nextStart+g-1];
    }
    const total = forward[count*span+slack];
    if (!(total > 1e-190) || !Number.isFinite(total)) return false;
    backward[slack] = 1;
    for (let g = slack-1; g >= rMin[count-1]; g--) {
      const pos = starts[count]+g;
      backward[g] = white[pos]*backward[g+1];
      ext[pos] += forward[count*span+g]*backward[g];
    }
    for (let k = count-1; k >= 0; k--) {
      const base = k*span, start = starts[k], run = runs[k], lo = rMin[k], hi = rMax[k];
      let nextBack = 0;
      for (let g = hi; g >= lo; g--) {
        const pos = start+g, j = base+g;
        const fillEdge = placement[j]*backward[g], emptyEdge = white[pos]*nextBack;
        nextBack = backward[g] = fillEdge + emptyEdge;
        const mass = placement[j] = forward[j]*fillEdge;
        ext[pos] += forward[j]*emptyEdge;
        if (mass) addRunMass(post, pos, run, mass);
      }
      // A preceding placement may arrive before this block's first position.
      const prevLo = k ? rMin[k-1] : 0;
      for (let g = lo-1; g >= prevLo; g--) {
        const pos = start+g;
        nextBack = backward[g] = white[pos]*nextBack;
        ext[pos] += forward[base+g]*nextBack;
      }
      if (k+1 < count) {
        for (let g = hi; g >= lo; g--) ext[start+g+run] += placement[base+g];
      }
    }
    return true;
  }

  bpLine(line, length, repeatId = -1) {
    const { input, ext, post } = this;
    let plan = line.runPlan;
    if (!plan) {
      // A gap and the following internal states encode one whole filled run.
      const runs = [], starts = [];
      let first = 0, occupied = 0;
      for (let state = 0; state < line.M; state++) if (line.type[state] === 2) {
        const run = state - first;
        runs.push(run); starts.push(occupied);
        occupied += run + 1;
        first = state + 1;
      }
      const minimum = Math.max(0, occupied - 1);
      const span = length - minimum + 1;
      if (!line.M || span < 1) return false;
      starts.push(minimum);
      plan = line.runPlan = { runs, starts, span, clipped: false,
        rMin: new Int32Array(runs.length), rMax: new Int32Array(runs.length),
        forward: new Float64Array((runs.length + 1) * span),
        placement: new Float64Array(runs.length * span), backward: new Float64Array(span+1),
        unitWeight: new Float64Array(length+1).fill(1),
        black: new Float64Array(length), white: new Float64Array(length) };
    }
    const { runs, starts, span, forward, placement, backward, black, white } = plan;
    const count = runs.length, slack = span - 1;
    for (let i = 0; i < length; i++) {
      const p = input[i], e = 1 - p, scale = 1 / Math.max(p, e);
      black[i] = p * scale; white[i] = e * scale;
      ext[i] = 0; post[i] = 0;
    }
    if (repeatId >= 0 && this.boundDirty[repeatId]) this.rebuildBounds(repeatId, plan, length);
    if (repeatId >= 0 && plan.clipped) {
      if (!this.clippedMass(plan)) return this.dfaLine(line, length);
      return this.finishMass(line, length);
    }
    // At (k,g), k runs and g surplus whites have been consumed. Every
    // arrangement is a unique path of surplus-white and whole-run edges.
    forward[0] = 1;
    for (let g = 1; g <= slack; g++) forward[g] = forward[g-1] * white[g-1];
    for (let k = 0; k < count; k++) {
      const base = k * span, next = base + span, start = starts[k], run = runs[k];
      const sepWeight = k+1 < count ? white : plan.unitWeight;
      const first = runWeight(black, start, run) * sepWeight[start+run];
      placement[base] = first;
      let previous = forward[next] = forward[base] * first;
      for (let g = 1; g < span; g++) {
        const pos = start + g, end = pos + run, j = base + g;
        const weight = runWeight(black, pos, run) * sepWeight[end];
        placement[j] = weight;
        const incoming = forward[j] * weight;
        previous = forward[next + g] = incoming + previous * white[starts[k+1] + g - 1];
      }
    }
    const total = forward[count * span + slack];
    if (!(total > 1e-190) || !Number.isFinite(total)) return this.dfaLine(line, length);
    // Sum edge masses into both colors independently. This preserves a rare
    // color even when subtracting its complement from the partition sum rounds to zero.
    const tail = starts[count];
    backward[slack] = 1;
    for (let g = slack-1; g >= 0; g--) {
      const pos = tail + g;
      backward[g] = white[pos] * backward[g+1];
      ext[pos] += forward[count * span + g] * backward[g];
    }
    // The permanent zero sentinel at slack+1 supplies the empty right edge.
    for (let k = count-1; k >= 0; k--) {
      const base = k * span, start = starts[k], run = runs[k];
      for (let g = slack; g >= 0; g--) {
        const pos = start + g, j = base + g;
        const fillEdge = placement[j] * backward[g];
        const emptyEdge = white[pos] * backward[g+1];
        backward[g] = fillEdge + emptyEdge;
        const mass = forward[j] * fillEdge;
        // Reuse this consumed weight until the separator pass below.
        placement[j] = mass;
        ext[pos] += forward[j] * emptyEdge;
        if (mass) addRunMass(post, pos, run, mass);
      }
      // For a given cell its empty edge precedes its separator edge
      // in the original descending scan since every run has positive length.
      if (k+1 < count) {
        for (let g = slack; g >= 0; g--) ext[start+g+run] += placement[base+g];
      }
    }
    return this.finishMass(line, length);
  }

  finishMass(line, length) {
    const { input, post, ext } = this;
    for (let i = 0; i < length; i++) {
      const p = input[i];
      if (p === 0 || p === 1) { ext[i] = post[i] = p; continue; }
      const fill = post[i], empty = ext[i];
      const cavityFill = fill * (1-p), denominator = cavityFill + empty*p;
      if (!(denominator > 0)) return this.dfaLine(line, length);
      post[i] = fill / (fill + empty);
      ext[i] = cavityFill / denominator;
    }
    return true;
  }

  dfaLine({M, type}, length) {
    const { alpha, beta, lo, hi, input, ext, post } = this;
    const last = M-1, end = Math.max(0, last-1);
    let low = 0, high = 0;
    lo[0] = hi[0] = 0; alpha[0] = 1;
    for (let i = 0; i < length; i++) {
      const base = i*M, next = base+M, pf = input[i], pe = 1-pf;
      const left = Math.max(low, end-length+i+1), right = Math.min(last,high+1);
      let sum = 0, advance = 0;
      if (left > low) {
        const t = type[left-1];
        advance = alpha[base+left-1] * (t < 2 ? pf : t === 2 ? pe : 0);
      }
      for (let s = left; s <= right; s++) {
        const t = type[s], a = s <= high ? alpha[base+s] : 0;
        const mass = advance + (t === 0 || t === 3 ? a*pe : 0);
        advance = a * (t < 2 ? pf : t === 2 ? pe : 0);
        alpha[next+s] = mass; sum += mass;
      }
      if (!(sum > 0)) return false;
      low = left; high = right;
      while (!alpha[next+low]) low++;
      while (!alpha[next+high]) high--;
      const inv = 1/sum;
      for (let s = low; s <= high; s++) alpha[next+s] *= inv;
      lo[i+1] = low; hi[i+1] = high;
    }
    beta.fill(0,0,M+1);
    beta[last] = 1; beta[end] = 1;
    for (let i = length-1; i >= 0; i--) {
      const pf = input[i], pe = 1-pf, base = i*M;
      const left = lo[i], right = hi[i];
      // Ascending update preserves the two successor masses until consumed.
      for (let s = left; s < lo[i+1]; s++) beta[s] = 0;
      for (let s = hi[i+1]+1; s <= right+1; s++) beta[s] = 0;
      let wF = 0, wE = 0, sum = 0;
      for (let s = left; s <= right; s++) {
        const t = type[s], next = beta[s+1], a = alpha[base+s];
        const f = t < 2 ? next : 0;
        const e = t === 2 ? next : t === 1 ? 0 : beta[s];
        wF += a*f; wE += a*e;
        sum += (beta[s] = pf*f + pe*e);
      }
      const weighted = pf*wF + pe*wE;
      if (!(weighted > 0) || !(sum > 0)) return false;
      ext[i] = wF/(wF+wE); post[i] = pf*wF/weighted;
      const inv = 1/sum;
      for (let s = left; s <= right; s++) beta[s] *= inv;
    }
    return true;
  }

  resetBP() {
    this.r2c.fill(0.5); this.c2r.fill(0.5);
    this.marg.fill(0.5); this.streak.fill(0);
  }

  rememberNear(rounded) {
    const {W, H, puzzle} = this;
    let errors = 0;
    const previous = this.nearErrors ?? W + H + 1;
    for (let y = 0; y < H; y++) {
      if (!lineClueMatches(rounded, y*W, 1, W, puzzle.rows[y])) errors++;
      if (errors >= previous) return;
    }
    for (let x = 0; x < W; x++) {
      if (!lineClueMatches(rounded, x, W, H, puzzle.cols[x])) errors++;
      if (errors >= previous) return;
    }
    this.nearErrors = errors;
    this.near = rounded.slice();
    this.nearConfidence = this.marg.slice();
  }

  repairBadLines() {
    if (!this.near) return false;
    this.undoMain(this.root);
    const {W, H, N, puzzle, near, nearConfidence} = this;
    const rows = new Uint8Array(H), cols = new Uint8Array(W);
    for (let y = 0; y < H; y++)
      rows[y] = +!lineClueMatches(near, y*W, 1, W, puzzle.rows[y]);
    for (let x = 0; x < W; x++)
      cols[x] = +!lineClueMatches(near, x, W, H, puzzle.cols[x]);
    for (const radius of [0, 1, 2]) {
      let count = 0;
      for (let i = 0; i < N; i++) if (!this.grid[i]) {
        const x = i%W, y = (i/W)|0;
        let badRow = false, badCol = false;
        for (let d = -radius; d <= radius; d++) {
          badRow ||= !!rows[y+d];
          badCol ||= !!cols[x+d];
        }
        // With the wider shell allow a confident crossing with one sound line.
        const fixed = radius === 1 ? !(badRow && badCol) && Math.abs(nearConfidence[i]-0.5) > 0.499
                                   : !(badRow || badCol);
        if (!fixed) continue;
        this.assign(i, near[i]); this.dirtyCell(i, 2*count++);
      }
      this.limit = this.units + 90000;
      if (count && this.propagate(2*count) === 1 && N-this.top < 800 &&
          this.exactFP1DFS(220, 85000, false)) return true;
      this.undoMain(this.root);
    }
    return false;
  }

  checkRounded() {
    const { rounded, grid, marg } = this;
    for (let i = 0; i < grid.length; i++)
      rounded[i] = grid[i] || (marg[i] >= 0.5 ? FILLED : EMPTY);
    if (!verify(this.puzzle, rounded)) {
      this.rememberNear(rounded);
      return false;
    }
    for (let i = 0; i < grid.length; i++) if (!grid[i]) this.assign(i, rounded[i]);
    return true;
  }

  runBP(iters, damp, temp, linear, every, stop) {
    const { grid, W, H, marg, streak, input, ext, post } = this;
    for (let it = 1; it <= iters; it++) {
      let delta = 0;
      for (let id = 0; id < H+W; id++) {
        const row = id < H, len = row ? W : H, stride = row ? 1 : W;
        const start = row ? id*W : id-H;
        const source = row ? this.c2r : this.r2c, dest = row ? this.r2c : this.c2r;
        let unknown = false;
        for (let k = 0, j = start; k < len; k++, j += stride) {
          if (grid[j]) input[k] = grid[j] === FILLED ? 1 : 0;
          else { input[k] = source[j]; unknown = true; }
        }
        if (!unknown) continue;
        if (this.units + 20 > stop) return 'budget';
        this.units += 20;
        if (!this.bpLine(this.lines[id], len, iters > 1 ? id : -1)) return 'contra';
        for (let k = 0, j = start; k < len; k++, j += stride) if (!grid[j]) {
          const old = dest[j];
          const raw = this.softChannel ? Math.max(0.0001, Math.min(0.9999, ext[k])) : ext[k];
          const v = dampMsg(old, raw, damp, temp, linear);
          delta = Math.max(delta, Math.abs(v-old)); dest[j] = v;
          if (!row) {
            const m = clamp(post[k]), prev = marg[j];
            const stable = (m >= 0.5) === (prev >= 0.5) && Math.abs(m-prev) < 0.001;
            streak[j] = stable && Math.abs(m-0.5) >= (this.strictStreak ? 0.4999 : 0.45) ? Math.min(65000,streak[j]+1) : 0;
            marg[j] = m;
          }
        }
      }
      if ((every && it % every === 0) || delta < 1e-4) {
        if (this.tryStableCore()) return 'solved';
        if (delta < 1e-4) return 'converged';
      } else if (it % 10 === 0 && this.checkRounded()) return 'solved';
    }
    return 'done';
  }

  lockBatch(threshold, minStreak) {
    let count = 0;
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] || this.streak[i] < minStreak || Math.abs(this.marg[i]-0.5) < threshold) continue;
      this.assign(i, this.marg[i] >= 0.5 ? FILLED : EMPTY);
      this.dirtyCell(i, 2*count++);
    }
    return count;
  }

  tryStableCore() {
    if (this.checkRounded()) return true;
    // A lower threshold and shorter streak include every lock in the proof.
    // Both limits apply: CORE's first two threshold pairs are incomparable.
    const proven = [];
    for (const [th, st] of CORE) {
      if (proven.some(([t, s]) => th <= t && st <= s && (th < t || st < s))) continue;
      const mark = this.top, count = this.lockBatch(th, st);
      if (count) {
        const status = this.propagate(2*count, this.cap(25000));
        if (status === -1) proven.push([th, st]);
        if (status === 1 && this.N-this.top <= 550) {
          if (this.exactFP1DFS(360, 360000, false)) return true;
          if (!this.exactTruncated) proven.push([th, st]);
        }
      }
      this.undoMain(mark);
    }
    return false;
  }

  cap(units) { return Math.min(this.limit, this.units+units); }

  // Advance a small region of reliable guesses. Recompute messages after each
  // batch so a distant polarized island can still change as the boundary moves.
  advanceFront(budget) {
    this.undoMain(this.root);
    this.limit = this.units + budget;
    this.resetBP();
    this.strictStreak = true;
    try {
      const { W, H, N, grid, marg, streak } = this;
      for (let step = 0; step < 260 && this.units < this.limit; step++) {
        const status = this.runBP(step ? 5 : 48, 0.5, 0.85, false, 0, this.limit);
        if (status === 'solved') return true;
        if (status === 'contra' || status === 'budget') break;
        const unresolved = N - this.top;
        if (unresolved <= 240 && this.exactFP1DFS(240, 90000, false)) return true;
        const pool = [];
        let first = Infinity;
        for (let i = 0; i < N; i++) if (!grid[i]) {
          const x=i%W, y=Math.floor(i/W);
          const distance = Math.min(x,W-1-x,y,H-1-y);
          this.frontDistance[i]=distance;
          first=Math.min(first,distance);
          pool.push(i);
        }
        const zone = first + Math.max(4, Math.floor(Math.min(W,H)/6));
        const rank = i => Math.min(14,-Math.log(Math.max(1e-7,Math.min(marg[i],1-marg[i]))))
          + (streak[i]>=4 ? 1 : 0) - 0.8*Math.max(0,this.frontDistance[i]-zone);
        for (const i of pool) this.frontRank[i]=rank(i);
        pool.sort((a,b)=>this.frontRank[b]-this.frontRank[a] || a-b);
        const cap = Math.max(2, Math.min(45, Math.ceil(unresolved/36)));
        let guesses = 0;
        for (const i of pool) {
          if (grid[i]) continue;
          if (guesses && (streak[i]<4 || this.frontDistance[i]>zone)) break;
          const mark=this.top, v=marg[i]>=0.5 ? FILLED : EMPTY;
          const res=this.guess(i,v,this.limit);
          if (res!==1) {
            this.undoMain(mark);
            if (res===-2 || this.guess(i,3-v,this.limit)!==1) return false;
            break;
          }
          if (++guesses===cap) break;
        }
        if (this.top===N) return verify(this.puzzle,grid);
      }
      return false;
    } finally {
      this.strictStreak=false;
    }
  }


  runStage(initIt, stepIt, damp, temp, linear, cascade) {
    this.resetBP();
    const bp = (n, every) => this.runBP(n, damp, temp, linear, every, this.limit);
    let status = bp(initIt, 25);
    if (status === 'solved') return true;
    if (status === 'budget' || status === 'contra') return false;
    if (this.tryStableCore()) return true;
    for (let step = 0; step < 320 && this.units < this.limit; step++) {
      const rem = this.N-this.top;
      if (this.softChannel) {
        // Extend a promising trajectory only after it has substantially reduced the board.
        if (rem <= 700 || rem < 0.35*(this.N-this.root)) this.limit = this.extendedLimit;
        if (rem <= 520) {
          if (this.exactFP1DFS(600, 400000, false)) return true;
          if (!this.exactTruncated || rem <= 140) return false;
        }
      } else if (rem <= 420) return this.exactFP1DFS(400, 440000, false);
      let locked = false;
      if (cascade) {
        for (const [th, st] of CASCADE) {
          const mark = this.top, count = this.lockBatch(th, st);
          if (count >= 10 && this.propagate(2*count, this.cap(60000)) === 1) {
            locked = true; break;
          }
          this.undoMain(mark);
          if (count >= 10) break;
        }
      }
      if (!locked) {
        const n = cascade ? 1 : Math.max(1,Math.min(32,rem >> 5));
        for (let f = 0; f < n && this.top < this.N; f++) {
          let best = -1, score = -1;
          for (let i = 0; i < this.N; i++) if (!this.grid[i]) {
            const s = Math.abs(this.marg[i]-0.5) + (cascade && this.streak[i] >= 3 ? 0.5 : 0);
            if (s > score) { best = i; score = s; }
          }
          if (f && score < 0.35) break;
          const v = this.marg[best] >= 0.5 ? FILLED : EMPTY, mark = this.top;
          const result = this.guess(best, v, this.cap(40000));
          if (result !== 1) {
            this.undoMain(mark);
            if (result === -2 || this.guess(best, 3-v, this.cap(40000)) !== 1) return false;
            break;
          }
        }
      }
      if (this.top === this.N) return verify(this.puzzle, this.grid);
      status = bp(locked ? (this.softChannel ? 12 : 10) : stepIt, 0);
      if (status === 'solved') return true;
      if (status === 'budget' || status === 'contra') return false;
      if (cascade && (locked || step % 4 === 3) && this.tryStableCore()) return true;
    }
    return false;
  }

  // Project a field of cell weights onto the nearest clue-valid row or column.
  // A run's displacement from its left-packed position is nondecreasing.
  // Prefix maxima over these displacements recover the optimum in O(runs * slack).
  projectLines(rows, field, out, work) {
    const { W, H, grid, puzzle } = this;
    const clues = rows ? puzzle.rows : puzzle.cols;
    const length = rows ? W : H, stride = rows ? 1 : W;
    const { prefix, best, path, packed } = work;
    for (let line = 0; line < clues.length; line++) {
      const start = rows ? line * W : line, clue = clues[line];
      let used = -1;
      for (let r = 0; r < clue.length; r++) {
        packed[r] = used + 1;
        used += 1 + clue[r];
      }
      const slack = length - used;
      prefix[0] = 0;
      for (let i = 0, j = start; i < length; i++, j += stride) {
        const weight = grid[j] ? (grid[j] === FILLED ? 1e6 : -1e6) : field[j];
        prefix[i+1] = prefix[i] + weight;
        out[j] = -1;
      }
      if (!clue.length) continue;
      best.fill(0, 0, slack + 1);
      for (let r = 0; r < clue.length; r++) {
        const left = packed[r], right = left + clue[r], offset = r * (length+1);
        let high = -Infinity, winner = 0;
        for (let d = 0; d <= slack; d++) {
          const score = best[d] + prefix[right+d] - prefix[left+d];
          if (score > high) { high = score; winner = d; }
          best[d] = high;
          path[offset+d] = winner;
        }
      }
      let d = slack;
      for (let r = clue.length-1; r >= 0; r--) {
        d = path[r*(length+1)+d];
        let j = start + (packed[r]+d)*stride;
        for (let k = 0; k < clue[r]; k++, j += stride) out[j] = 1;
      }
    }
  }


  // Relaxed row/column reflections retain a continuous disagreement field.
  // Free unstable cells and their neighborhoods before an exact repair.
  reflectRepair(iterations = 160) {
    this.undoMain(this.root);
    const {W, H, N, grid, marg} = this;
    const length = Math.max(W, H);
    const work = {prefix: new Float64Array(length+1), best: new Float64Array(length+1),
      path: new Int32Array((length+1)*(length+1)), packed: new Int32Array(length+1)};
    const field = new Float64Array(N), reflected = new Float64Array(N);
    const row = new Int8Array(N), col = new Int8Array(N);
    const witness = new Int8Array(N), stability = new Uint16Array(N);
    const distance = new Int32Array(N);
    for (let i = 0; i < N; i++) field[i] = 2*marg[i]-1;
    const unknown = N - this.root;
    let best = unknown+1;
    for (let step = 1; step <= iterations; step++) {
      this.projectLines(true, field, row, work);
      for (let i = 0; i < N; i++) reflected[i] = 2*row[i]-field[i];
      this.projectLines(false, reflected, col, work);
      let errors = 0;
      for (let i = 0; i < N; i++) {
        const vote = row[i] === col[i] ? row[i] : 0;
        if (!vote) errors++;
        stability[i] = vote && vote === witness[i] ? stability[i]+1 : 0;
        witness[i] = vote;
        field[i] = 0.97*field[i] + 0.03*row[i] + 0.8*(col[i]-row[i]);
      }
      if (!errors) {
        for (let i = 0; i < N; i++) this.rounded[i] = row[i]>0 ? FILLED : EMPTY;
        if (verify(this.puzzle, this.rounded)) {
          for (let i = 0; i < N; i++) if (!grid[i]) this.assign(i, this.rounded[i]);
          return true;
        }
      }
      const canRepair = errors <= Math.max(16, unknown/10) && step >= 8 &&
        (step % 24 === 0 || step === iterations);
      if (!canRepair || errors > best+8) continue;
      best = Math.min(best, errors);
      // Manhattan distance from the current disagreements and recently changed
      // votes. Expand the free region if the first shell is inconsistent.
      for (let i = 0; i < N; i++) {
        let d = stability[i] >= 5 || grid[i] ? W+H : 0;
        if (i%W) d = Math.min(d, distance[i-1]+1);
        if (i>=W) d = Math.min(d, distance[i-W]+1);
        distance[i] = d;
      }
      for (let i=N-1; i>=0; i--) {
        if (i%W<W-1) distance[i] = Math.min(distance[i], distance[i+1]+1);
        if (i+W<N) distance[i] = Math.min(distance[i], distance[i+W]+1);
      }
      for (const radius of [1,3]) {
        let count = 0;
        for (let i=0; i<N; i++) if (!grid[i] && distance[i]>radius && witness[i]) {
          this.assign(i, witness[i]>0 ? FILLED : EMPTY);
          this.dirtyCell(i, 2*count++);
        }
        this.limit = this.units + 14000;
        if (count && this.propagate(2*count) === 1 && N-this.top <= 320 &&
            this.exactFP1DFS(64, 12000, false)) return true;
        this.undoMain(this.root);
      }
    }
    return false;
  }

  solvePuzzle() {
    const unknown = this.N - this.root;
    if (unknown <= 250 && this.exactFP1DFS(800, 160000, false)) return true;
    this.softChannel = true;
    this.limit = this.units + Math.min(1000000, 230000 + 245*unknown);
    this.extendedLimit = this.limit + Math.min(1050000, 250*unknown);
    if (this.runStage(140, 6, 0.50, 1, false, true)) return true;
    this.undoMain(this.root);
    this.softChannel = false;
    const firstErrors = this.nearErrors ?? Infinity;
    this.limit = this.units + Math.min(740000, 120000 + 165*unknown);
    if (this.runStage(100, 5, 0.50, 0.92, false, false)) return true;
    if (this.reflectRepair(96)) return true;
    if ((!this.near || this.nearErrors < firstErrors) &&
        this.advanceFront(Math.min(870000, 110000 + 185*unknown))) return true;
    this.undoMain(this.root);
    this.softChannel = true;
    const beforeLinear = this.nearErrors ?? Infinity;
    this.limit = this.units + Math.min(1020000, 160000 + 220*unknown);
    this.extendedLimit = this.limit + 280000;
    if (this.runStage(120, 6, 0.70, 1, true, true)) return true;
    this.undoMain(this.root);
    this.softChannel = false;
    this.limit = this.units + Math.min(560000, 110000 + 112*unknown);
    if ((!this.near || this.nearErrors < beforeLinear) &&
        this.runStage(72, 5, 0.50, 0.70, false, false)) return true;
    this.undoMain(this.root);
    this.limit = this.units + Math.min(760000, 180000 + 160*unknown);
    if (this.runStage(140, 6, 0.50, 1, false, true)) return true;
    this.undoMain(this.root);
    if (this.repairBadLines()) return true;
    if (!this.near) return false;
    const repair = new ConflictSearch(this.puzzle);
    const solved = repair.search(this.near, this.nearConfidence);
    this.conflictStats = repair.stats;
    if (solved) {
      for (let i = 0; i < this.N; i++) if (!this.grid[i]) this.assign(i, repair.grid[i]);
    }
    return solved;
  }
}

// Each deduction depends only on older fixed cells on its source line.
class ConflictSearch extends Solver {
  solveLineDirect(id) {
    const before = this.top;
    const result = super.solveLineDirect(id);
    for (let k = before; k < this.top; k++) this.reason[this.trail[k]] = id;
    if (result < 0) this.failedLine = id;
    return result;
  }

  decisionsForConflict() {
    const needed = new Uint8Array(this.lines.length);
    needed[this.failedLine] = 1;
    const decisions = new Set();
    for (let k = this.top - 1; k >= this.root; k--) {
      const i = this.trail[k], y = Math.floor(i / this.W), col = this.H + i % this.W;
      if (!needed[y] && !needed[col]) continue;
      const reason = this.reason[i];
      if (reason < 0) decisions.add(i);
      else needed[reason] = 1;
    }
    return decisions;
  }

  search(near, confidence) {
    this.reason = new Int32Array(this.N);
    if (this.initial() !== 1) return false;
    const order = Array.from(this.grid.keys()).filter(i => !this.grid[i]);
    order.sort((a,b) => Math.abs(confidence[b]-0.5) - Math.abs(confidence[a]-0.5) || a-b);
    this.limit = this.units + 65000;
    const stats = this.stats = {decisions:0, conflicts:0, skipped:0, minUnknown:order.length, exit:'limit'};
    const stack = [];
    let cursor = 0, status = 1;
    while (this.units < this.limit && stats.conflicts < 200) {
      if (status === 1) {
        stats.minUnknown = Math.min(stats.minUnknown, this.N-this.top);
        if (this.top === this.N) {
          stats.exit = 'complete';
          return verify(this.puzzle, this.grid);
        }
        while (this.grid[order[cursor]]) cursor++;
        const i = order[cursor];
        stack.push({i, cursor, mark:this.top, firstConflict:null});
        this.reason[i] = -1;
        stats.decisions++;
        status = this.guess(i, near[i], this.limit);
        continue;
      }
      if (status === -2) break;
      stats.conflicts++;
      let causes = this.decisionsForConflict();
      while (stack.length) {
        const frame = stack[stack.length-1];
        this.undoMain(frame.mark);
        if (causes.delete(frame.i)) {
          if (!frame.firstConflict) {
            frame.firstConflict = causes;
            cursor = frame.cursor + 1;
            this.reason[frame.i] = -1;
            status = this.guess(frame.i, 3-near[frame.i], this.limit);
            break;
          }
          for (const i of frame.firstConflict) causes.add(i);
        } else stats.skipped++;
        stack.pop();
      }
      if (!stack.length) { stats.exit = 'exhausted'; return false; }
    }
    return false;
  }
}

// Directory driver
const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(input).sort().filter(id => existsSync(join(input, id, 'puzzle.txt')));
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(input,id,'puzzle.txt'),'utf8'));
  const s = new Solver(puzzle);
  if (s.initial() === 1 && s.top < s.N) s.solvePuzzle();
  mkdirSync(join(output,id), {recursive:true});
  writeFileSync(join(output,id,'solution.txt'),formatGrid(s.W,s.H,s.grid));
}
