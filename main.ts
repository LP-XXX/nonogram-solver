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

function channel(p) { return Math.max(1e-4, Math.min(1-1e-4,p)); }

function dampMsg(old, v, damp, temp, linear) {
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
    this.rounded = new Int8Array(N); this.input = new Float64Array(L);
    this.ext = new Float64Array(L); this.post = new Float64Array(L);
    this.tail = 0;
  }

  assign(i, value) {
    this.grid[i] = value;
    this.trail[this.top++] = i;
  }

  undoMain(mark) {
    while (this.top > mark) this.grid[this.trail[--this.top]] = UNKNOWN;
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
      while (this.top < N && this.units < stop) {
        const count = this.selectProbeCandidates(frontierOnly);
        let best = -1, product = -1, balance = -1, tightness = Infinity, pref = FILLED;
        let moved = false;
        for (let n = 0; n < count; n++) {
          const i = this.candidates[n], mark = this.top;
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
        if (moved) continue;
        if (best < 0) {
          best = grid.indexOf(UNKNOWN);
          if (best < 0) return verify(this.puzzle, grid);
        }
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
    if (dfs()) return 1;
    this.undoMain(saved);
    return nodes > nodeLim || this.units >= stop ? 0 : -1;
  }

  // Compile the feasible part of the line automaton once per fixed-cell pattern.
  // Index zero has zero mass and represents a missing edge in both passes.
  prepareBP(line, length) {
    const {M, type} = line, {input} = this;
    const fixed = line.bpFixed ??= new Uint8Array(length);
    let changed = !line.graph;
    for (let k = 0; k < length; k++) {
      const value = input[k] === 1 ? FILLED : input[k] === 0 ? EMPTY : UNKNOWN;
      if (fixed[k] !== value) changed = true;
      fixed[k] = value;
    }
    if (!changed) return;
    const index = new Int32Array((length+1)*M);
    index[length*M+M-1] = 1;
    if (M > 1) index[length*M+M-2] = 1;
    // Backward reachability discards prefixes that cannot possibly finish.
    for (let k = length-1; k >= 0; k--) {
      const here = k*M, next = here+M;
      for (let i = 0; i < M; i++) {
        const t = type[i];
        if ((t < 2 && fixed[k] !== EMPTY && index[next+i+1]) ||
            (t !== 1 && fixed[k] !== FILLED && index[next+i+(t===2)])) index[here+i]=1;
      }
    }
    let count = 1;
    const starts = new Int32Array(length+2);
    // Positive states can finish; negative states also have a reachable prefix.
    if (index[0]) index[0] = -1;
    for (let k = 0; k <= length; k++) {
      starts[k] = count;
      for (let i = 0; i < M; i++) {
        const pos = k*M+i;
        if (index[pos] !== -1) { index[pos]=0; continue; }
        index[pos] = count++;
        if (k === length) continue;
        const next = pos+M, t=type[i];
        if (t < 2 && fixed[k] !== EMPTY && index[next+1]) index[next+1]=-1;
        if (t !== 1 && fixed[k] !== FILLED && index[next+(t===2)]) index[next+(t===2)]=-1;
      }
    }
    starts[length+1] = count;
    const fill = new Int32Array(count), empty = new Int32Array(count);
    for (let k = 0; k < length; k++) for (let i = 0; i < M; i++) {
      const pos = k*M+i, id=index[pos];
      if (!id) continue;
      const t=type[i], next=pos+M;
      if (t < 2 && fixed[k] !== EMPTY) fill[id]=index[next+1];
      if (t !== 1 && fixed[k] !== FILLED) empty[id]=index[next+(t===2)];
    }
    line.graph = {starts,fill,empty,alpha:new Float64Array(count),beta:new Float64Array(count)};
  }

  bpLine(line, length) {
    const {starts,fill,empty,alpha,beta} = line.graph;
    const {input,ext,post} = this;
    if (starts[1] === 1) return false;
    alpha.fill(0);
    alpha[1]=1;
    for (let k=0; k<length; k++) {
      const pf=input[k], pe=1-pf;
      let mass=0;
      for (let j=starts[k]; j<starts[k+1]; j++) {
        const a=alpha[j];
        alpha[fill[j]] += a*pf;
        alpha[empty[j]] += a*pe;
        mass += a;
      }
      // A common scale per position cancels in all marginal ratios.
      if (mass < 1e-65) {
        if (mass === 0) return false;
        for (let j=starts[k+1]; j<starts[k+2]; j++) alpha[j] /= mass;
      }
    }
    beta.fill(1,starts[length]);
    for (let k=length-1; k>=0; k--) {
      const pf=input[k], pe=1-pf;
      let wF=0, wE=0;
      for (let j=starts[k]; j<starts[k+1]; j++) {
        const f=beta[fill[j]], e=beta[empty[j]], a=alpha[j];
        wF += a*f; wE += a*e;
        beta[j]=pf*f+pe*e;
      }
      const weighted=pf*wF+pe*wE;
      if (!(weighted > 0)) return false;
      ext[k]=wF/(wF+wE); post[k]=pf*wF/weighted;
      if (weighted < 1e-60) {
        let peak=0;
        for (let j=starts[k]; j<starts[k+1]; j++) peak=Math.max(peak,beta[j]);
        if (peak < 1e-65 && peak > 0)
          for (let j=starts[k]; j<starts[k+1]; j++) beta[j] /= peak;
      }
    }
    return true;
  }

  resetBP(seed) {
    this.r2c.fill(0.5); this.c2r.fill(0.5); this.marg.fill(0.5); this.streak.fill(0);
    for (let i = 0; seed && i < this.N; i++) {
      const h = Math.imul(i+1, 2654435761 ^ Math.imul(seed,97531));
      const d = ((h & 1023)/1023 - 0.5)*0.04;
      this.r2c[i] += d; this.c2r[i] -= d;
    }
  }

  checkRounded() {
    const { rounded, grid, marg } = this;
    for (let i = 0; i < grid.length; i++)
      rounded[i] = grid[i] || (marg[i] >= 0.5 ? FILLED : EMPTY);
    if (!verify(this.puzzle, rounded)) return false;
    for (let i = 0; i < grid.length; i++) if (!grid[i]) this.assign(i, rounded[i]);
    return true;
  }

  runBP(iters, damp, temp, linear, every, stop) {
    const r3 = this.r3;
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
          else { input[k] = r3 ? source[j] : channel(source[j]); unknown = true; }
        }
        if (!unknown) continue;
        if (this.units + 20 > stop) return 'budget';
        this.units += 20;
        if (it === 1) this.prepareBP(this.lines[id], len);
        if (!this.bpLine(this.lines[id], len)) {
          if (r3) return 'contra';
          if (this.units + 21 > stop) return 'budget';
          const mark = this.top;
          this.units++;
          const feasible = this.solveLineDirect(id) >= 0;
          this.undoMain(mark);
          if (!feasible) return 'contra';
          for (let k = 0; k < len; k++) if (input[k] > 0 && input[k] < 1)
            input[k] = Math.max(0.001,Math.min(0.999,input[k]));
          this.units += 20;
          if (!this.bpLine(this.lines[id], len)) return 'numeric';
        }
        for (let k = 0, j = start; k < len; k++, j += stride) if (!grid[j]) {
          const old = dest[j], v = dampMsg(old, r3 ? clamp(ext[k]) : channel(ext[k]), damp, temp, linear);
          delta = Math.max(delta, Math.abs(v-old)); dest[j] = v;
          if (!row) {
            const m = clamp(post[k]), prev = marg[j];
            const stable = (m >= 0.5) === (prev >= 0.5) && Math.abs(m-prev) < 0.001;
            streak[j] = stable && Math.abs(m-0.5) >= 0.45 ? Math.min(65000,streak[j]+1) : 0;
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
    if (this.r3) {
      for (const [th, st] of CORE) {
        const mark = this.top, count = this.lockBatch(th, st);
        if (count && this.N-this.top <= 450 && this.propagate(2*count, this.cap(60000)) === 1
            && this.exactFP1DFS(360,360000,false) === 1) return true;
        this.undoMain(mark);
      }
      return false;
    }
    const refuted = [];
    for (const [th, st] of CORE) {
      if (refuted.some(([t,s]) => th <= t && st <= s)) continue;
      const mark = this.top, count = this.lockBatch(th, st);
      if (count) {
        const propagation = this.propagate(2*count, this.cap(25000));
        let result = propagation === -1 ? -1 : 0;
        if (propagation === 1 && this.N-this.top <= 550)
          result = this.exactFP1DFS(350,280000,false);
        if (result === 1) return true;
        if (result === -1) refuted.push([th,st]);
      }
      this.undoMain(mark);
    }
    return false;
  }

  cap(units) { return Math.min(this.limit, this.units+units); }

  runStage(initIt, stepIt, damp, temp, linear, seed, cascade) {
    this.resetBP(seed);
    const bp = (n, every) => this.runBP(n, damp, temp, linear, every, this.limit);
    let status = bp(initIt, this.r3 ? 40 : 25);
    if (status === 'solved') return true;
    if (status === 'budget' || (status === 'contra' || status === 'numeric')) return false;
    if (this.tryStableCore()) return true;
    for (let step = 0; step < (this.r3 ? 320 : 240) && this.units < this.limit; step++) {
      const rem = this.N-this.top;
      if (this.r3 && rem <= 420) return this.exactFP1DFS(400,440000,false) === 1;
      if (!this.r3 && rem <= 520) {
        const result = this.exactFP1DFS(600,400000,false);
        if (result !== 0 || rem <= 140) return result === 1;
      }
      let locked = false;
      if (cascade) {
        for (const [th, st] of CASCADE) {
          const mark = this.top, count = this.lockBatch(th, st);
          if (count >= 10 && this.propagate(2*count, this.cap(this.r3 ? 60000 : 15000)) === 1) {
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
          const result = this.guess(best, v, this.cap(this.r3 ? 40000 : 10000));
          if (result !== 1) {
            this.undoMain(mark);
            if (result === -2 || this.guess(best, 3-v, this.cap(this.r3 ? 40000 : 10000)) !== 1) return false;
            break;
          }
        }
      }
      if (this.top === this.N) return verify(this.puzzle, this.grid);
      status = bp(locked ? (this.r3 ? 48 : 12) : stepIt, 0);
      if (status === 'solved') return true;
      if (status === 'budget' || (status === 'contra' || status === 'numeric')) return false;
      if (cascade && (locked || step % 4 === 3) && this.tryStableCore()) return true;
    }
    return false;
  }

  solvePuzzle() {
    if (this.initial() !== 1 || this.top === this.N) return;
    if (this.N-this.root <= 250 && this.exactFP1DFS(200,120000,false) === 1) return;
    for (const stage of PORTFOLIO) {
      this.undoMain(this.root);
      this.r3 = stage.r3;
      this.limit = this.units + stage.units;
      if (this.runStage(...stage.args) && verify(this.puzzle,this.grid)) return;
    }
    this.undoMain(this.root);
  }
}

// Each restart begins at the propagated root with fresh BP messages.
// args: initial sweeps, warm sweeps, damping, temperature, linear, bias, cascade.
const PORTFOLIO = [
  {r3:false, units:1800000, args:[140,6,0.5,1,false,0,true]},
  {r3:true,  units:650000,  args:[320,24,0.5,1,false,0,true]},
  {r3:false, units:1050000, args:[120,6,0.7,1,true,0,true]},
  {r3:true,  units:1500000, args:[192,20,0.5,0.92,false,0,false]},
  {r3:false, units:650000,  args:[120,4,0.5,0.80,false,1,false]},
];

// Directory driver
const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(input).sort().filter(id => existsSync(join(input, id, 'puzzle.txt')));
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(input,id,'puzzle.txt'),'utf8'));
  const s = new Solver(puzzle);
  s.solvePuzzle();
  mkdirSync(join(output,id), {recursive:true});
  writeFileSync(join(output,id,'solution.txt'),formatGrid(s.W,s.H,s.grid));
}
