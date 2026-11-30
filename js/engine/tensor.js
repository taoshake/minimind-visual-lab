/**
 * 行主序 Float32 张量、自动求导与 MiniMind 的数学算子，无第三方依赖。
 * MM.engine.Tensor(data, shape, requiresGrad=false) 支持数组、Float32Array 或标量。
 * backward(seed?) 对标量默认传入 1；向量输出可传入等长的梯度数组。
 * backwardSteps(seed?) 每处理一个算子暂停一次，便于浏览器主动让出主线程。
 * 重复 backward 会累积叶节点的梯度。zeroGrad() 清零，detach() 共享数据并切断梯度。
 * noGrad(fn) 的作用域是一次同步调用。算子同时挂在 MM.engine 和 MM.engine.ops 下。
 * 自定义算子用 Tensor.operation(data, shape, parents, backward)；backward(dy)
 * 需把梯度加到 requiresGrad 为真的父节点 .grad（调用前已分配）中。
 */
(() => {
  'use strict';
  const MM = globalThis.MM ||= {};
  const E = MM.engine ||= {};
  const sizeOf = shape => shape.reduce((a, b) => a * b, 1);
  const equalShape = (a, b) => a.length === b.length && a.every((d, i) => d === b[i]);
  let recording = true;

  function noGrad(fn) {
    const previous = recording;
    recording = false;
    try { return fn(); } finally { recording = previous; }
  }

  class Tensor {
    constructor(data, shape, requiresGrad = false) {
      if (typeof data === 'number') data = [data];
      this.data = data instanceof Float32Array ? data : Float32Array.from(data);
      this.shape = shape === undefined ? [this.data.length] : Array.from(shape);
      if (!this.shape.every(d => Number.isInteger(d) && d >= 0) ||
          sizeOf(this.shape) !== this.data.length) throw new RangeError('张量形状与数据长度不符');
      this.requiresGrad = requiresGrad;
      this.grad = null;
      this.parents = [];
      this._backward = null;
    }

    static operation(data, shape, parents, backward) {
      const out = new Tensor(data, shape);
      if (recording && parents.some(p => p.requiresGrad)) {
        out.requiresGrad = true;
        out.parents = parents.filter(p => p.requiresGrad);
        out._backward = backward;
      }
      return out;
    }

    zeroGrad() { if (this.grad) this.grad.fill(0); }
    detach() { return new Tensor(this.data, this.shape); }
    item() {
      if (this.data.length !== 1) throw new RangeError('item 需要单元素张量');
      return this.data[0];
    }

    *backwardSteps(seed) {
      if (!this.requiresGrad) throw new Error('此张量未跟踪梯度');
      const start = seed instanceof Tensor ? seed.data : seed;
      if (start === undefined ? this.data.length !== 1 :
          typeof start === 'number' ? this.data.length !== 1 : start.length !== this.data.length) {
        throw new RangeError('反向传播需要与输出同形状的初始梯度');
      }
      // 迭代 DFS，保证共用权重或残差分支的贡献全部到齐再反传。
      const seen = new Set(), order = [], stack = [[this, 0]];
      seen.add(this);
      while (stack.length) {
        const entry = stack[stack.length - 1], node = entry[0];
        if (entry[1] < node.parents.length) {
          const parent = node.parents[entry[1]++];
          if (!seen.has(parent)) {
            seen.add(parent);
            stack.push([parent, 0]);
          }
        } else {
          if (node._backward) node.zeroGrad();
          order.push(node);
          stack.pop();
        }
      }
      this.grad ||= new Float32Array(this.data.length);
      if (start === undefined || typeof start === 'number') this.grad[0] += start ?? 1;
      else for (let i = 0; i < start.length; i++) this.grad[i] += start[i];
      for (let i = order.length - 1; i >= 0; i--) {
        const node = order[i];
        if (!node._backward) continue;
        for (const p of node.parents) p.grad ||= new Float32Array(p.data.length);
        node._backward(node.grad);
        yield;
      }
    }

    backward(seed) { for (const _ of this.backwardSteps(seed)) { /* 同步执行 */ } }
  }
  const op = Tensor.operation;

  function axisOf(axis, rank) {
    if (axis < 0) axis += rank;
    if (!Number.isInteger(axis) || axis < 0 || axis >= rank) throw new RangeError('维度越界');
    return axis;
  }

  function strides(shape) {
    const result = Array(shape.length);
    let stride = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
      result[i] = stride;
      stride *= shape[i];
    }
    return result;
  }

  function reshape(x, shape) {
    const dims = Array.from(shape);
    const infer = dims.indexOf(-1);
    if (infer !== -1) {
      if (dims.lastIndexOf(-1) !== infer) throw new RangeError('仅可推断一个维度');
      dims[infer] = 1;
      dims[infer] = x.data.length / sizeOf(dims);
    }
    return op(x.data, dims, [x], dy => {
      for (let i = 0; i < dy.length; i++) x.grad[i] += dy[i];
    });
  }

  function permute(x, dims) {
    const order = Array.from(dims, d => axisOf(d, x.shape.length));
    if (order.length !== x.shape.length || new Set(order).size !== order.length) {
      throw new RangeError('维度排列无效');
    }
    const shape = order.map(d => x.shape[d]);
    const sourceStride = strides(x.shape), stride = order.map(d => sourceStride[d]);
    const index = new Int32Array(shape.length), out = new Float32Array(x.data.length);
    // 最后一组不变的维度可作为连续的一段拷贝（例如 B,T,H,D -> B,H,T,D）。
    let block = 1, last = shape.length - 1;
    while (last >= 0 && order[last] === last) block *= shape[last--];
    function walk(grad) {
      index.fill(0);
      let src = 0;
      for (let dst = 0; dst < out.length; dst += block) {
        if (grad) for (let j = 0; j < block; j++) x.grad[src + j] += grad[dst + j];
        else for (let j = 0; j < block; j++) out[dst + j] = x.data[src + j];
        for (let a = last; a >= 0; a--) {
          src += stride[a];
          if (++index[a] < shape[a]) break;
          src -= index[a] * stride[a];
          index[a] = 0;
        }
      }
    }
    walk(null);
    return op(out, shape, [x], walk);
  }

  function transpose(x, a = -2, b = -1) {
    if (Array.isArray(a)) return permute(x, a);
    a = axisOf(a, x.shape.length);
    b = axisOf(b, x.shape.length);
    const order = x.shape.map((_, i) => i);
    [order[a], order[b]] = [b, a];
    return permute(x, order);
  }

  // 广播映射只用于非同形状路径，同形状的残差相加和 SwiGLU 乘法走连续数组循环。
  function broadcastShape(a, b) {
    const n = Math.max(a.length, b.length), out = [];
    for (let i = 0; i < n; i++) {
      const da = a[a.length - n + i] ?? 1, db = b[b.length - n + i] ?? 1;
      if (da !== db && da !== 1 && db !== 1) throw new RangeError('无法广播张量');
      out.push(da === 1 ? db : da);
    }
    return out;
  }

  function broadcastMap(source, shape) {
    if (equalShape(source, shape)) return i => i;
    if (sizeOf(source) === 1) return () => 0;
    const sourceStride = strides(source), targetStride = strides(shape);
    const shift = shape.length - source.length;
    if (source.every((d, j) => d === shape[j + shift])) {
      const len = sizeOf(source);
      return i => i % len;
    }
    return i => {
      let address = 0;
      for (let j = 0; j < source.length; j++) {
        if (source[j] !== 1) address += Math.floor(i / targetStride[shift + j]) % source[j] * sourceStride[j];
      }
      return address;
    };
  }

  function binary(a, b, product) {
    if (typeof a === 'number') a = new Tensor(a, []);
    if (typeof b === 'number') b = new Tensor(b, []);
    const shape = broadcastShape(a.shape, b.shape), out = new Float32Array(sizeOf(shape));
    const ai = broadcastMap(a.shape, shape), bi = broadcastMap(b.shape, shape);
    if (equalShape(a.shape, b.shape)) {
      if (product) for (let i = 0; i < out.length; i++) out[i] = a.data[i] * b.data[i];
      else for (let i = 0; i < out.length; i++) out[i] = a.data[i] + b.data[i];
      return op(out, shape, [a,b], dy => {
        if (a.requiresGrad) for (let i = 0; i < dy.length; i++) a.grad[i] += product ? dy[i] * b.data[i] : dy[i];
        if (b.requiresGrad) for (let i = 0; i < dy.length; i++) b.grad[i] += product ? dy[i] * a.data[i] : dy[i];
      });
    }
    for (let i = 0; i < out.length; i++) {
      const av = a.data[ai(i)], bv = b.data[bi(i)];
      out[i] = product ? av * bv : av + bv;
    }
    return op(out, shape, [a,b], dy => {
      for (let i = 0; i < dy.length; i++) {
        const ia = ai(i), ib = bi(i);
        if (a.requiresGrad) a.grad[ia] += product ? dy[i] * b.data[ib] : dy[i];
        if (b.requiresGrad) b.grad[ib] += product ? dy[i] * a.data[ia] : dy[i];
      }
    });
  }

  const add = (a, b) => binary(a, b, false);
  const mul = (a, b) => binary(a, b, true);
  function scale(x, factor) {
    const out = new Float32Array(x.data.length);
    for (let i = 0; i < out.length; i++) out[i] = factor * x.data[i];
    return op(out, x.shape, [x], dy => {
      for (let i = 0; i < out.length; i++) x.grad[i] += factor * dy[i];
    });
  }

  function reduce(x, axis, keepDim, average) {
    const shape = x.shape.slice();
    let width = x.data.length, stride = 1;
    if (axis == null) {
      if (keepDim) shape.fill(1); else shape.length = 0;
    } else {
      axis = axisOf(axis, shape.length);
      width = shape[axis];
      stride = sizeOf(shape.slice(axis + 1));
      if (keepDim) shape[axis] = 1; else shape.splice(axis, 1);
    }
    const out = new Float32Array(sizeOf(shape)), factor = average ? 1 / width : 1;
    for (let i = 0; i < out.length; i++) {
      const start = Math.floor(i / stride) * width * stride + i % stride;
      let value = 0;
      for (let j = 0; j < width; j++) value += x.data[start + j * stride];
      out[i] = value * factor;
    }
    return op(out, shape, [x], dy => {
      for (let i = 0; i < out.length; i++) {
        const start = Math.floor(i / stride) * width * stride + i % stride;
        for (let j = 0; j < width; j++) x.grad[start + j * stride] += dy[i] * factor;
      }
    });
  }
  const sum = (x, axis, keepDim = false) => reduce(x, axis, keepDim, false);
  const mean = (x, axis, keepDim = false) => reduce(x, axis, keepDim, true);

  // C += A @ B，行主序 i-k-j。跨四个 k 复用 C，减少 Float32Array 读写。
  function gemm(a, ia, b, ib, c, ic, m, k, n) {
    for (let i = 0; i < m; i++) {
      const row = ia + i * k, dst = ic + i * n;
      let p = 0;
      for (; p + 3 < k; p += 4) {
        const a0 = a[row + p], a1 = a[row + p + 1], a2 = a[row + p + 2], a3 = a[row + p + 3];
        const b0 = ib + p * n, b1 = b0 + n, b2 = b1 + n, b3 = b2 + n;
        for (let j = 0; j < n; j++) {
          c[dst+j] += a0*b[b0+j] + a1*b[b1+j] + a2*b[b2+j] + a3*b[b3+j];
        }
      }
      for (; p < k; p++) {
        const av = a[row + p], br = ib + p * n;
        for (let j = 0; j < n; j++) c[dst+j] += av * b[br+j];
      }
    }
  }

  function transposeMatrix(src, offset, rows, cols, out = new Float32Array(rows * cols)) {
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) out[j * rows + i] = src[offset + i * cols + j];
    }
    return out;
  }

  function matmul(a, b) {
    if (a.shape.length < 2 || b.shape.length < 2) throw new RangeError('matmul 需要矩阵');
    const [m,k] = a.shape.slice(-2), [kb,n] = b.shape.slice(-2);
    const batch = a.shape.slice(0, -2), shared = b.shape.length === 2;
    if (k !== kb || (!shared && !equalShape(batch, b.shape.slice(0,-2)))) {
      throw new RangeError('matmul 维度不匹配');
    }
    const count = sizeOf(batch), shape = [...batch, m, n], out = new Float32Array(sizeOf(shape));
    for (let g = 0; g < count; g++) {
      gemm(a.data, g*m*k, b.data, shared ? 0 : g*k*n, out, g*m*n, m,k,n);
    }
    return op(out, shape, [a,b], dy => {
      const bt = a.requiresGrad ? new Float32Array(k*n) : null;
      const at = b.requiresGrad ? new Float32Array(m*k) : null;
      if (shared && bt) transposeMatrix(b.data,0,k,n,bt);
      for (let g = 0; g < count; g++) {
        const bo = shared ? 0 : g*k*n;
        if (a.requiresGrad) {
          if (!shared) transposeMatrix(b.data,bo,k,n,bt);
          gemm(dy,g*m*n, bt,0, a.grad,g*m*k, m,n,k);
        }
        if (b.requiresGrad) {
          transposeMatrix(a.data,g*m*k,m,k,at);
          gemm(at,0, dy,g*m*n, b.grad,bo, k,m,n);
        }
      }
    });
  }

  // nn.Linear 的权重沿用 PyTorch [out,in]，反传 dX = dY W，dW = dYᵀ X。
  function linear(x, w) {
    const k = x.shape.at(-1), [n, kw] = w.shape;
    if (w.shape.length !== 2 || k !== kw || k < 1) throw new RangeError('Linear 维度不匹配');
    const m = x.data.length / k, shape = x.shape.slice();
    shape[shape.length - 1] = n;
    const out = new Float32Array(m*n);
    if (m === 1) {
      for (let j = 0; j < n; j++) {
        let dot = 0;
        for (let i = 0; i < k; i++) dot += x.data[i] * w.data[j*k+i];
        out[j] = dot;
      }
    } else {
      const wt = transposeMatrix(w.data,0,n,k);
      gemm(x.data,0, wt,0, out,0, m,k,n);
    }
    return op(out, shape, [x,w], dy => {
      if (x.requiresGrad) gemm(dy,0, w.data,0, x.grad,0, m,n,k);
      if (w.requiresGrad) {
        const yt = transposeMatrix(dy,0,m,n);
        gemm(yt,0, x.data,0, w.grad,0, n,m,k);
      }
    });
  }

  function checkRows(rows, count) {
    for (let i = 0; i < rows.length; i++) {
      if (!Number.isInteger(rows[i]) || rows[i] < 0 || rows[i] >= count) {
        throw new RangeError('行索引越界');
      }
    }
  }

  function embedding(w, ids, idsShape) {
    if (ids instanceof Tensor) { idsShape ||= ids.shape; ids = ids.data; }
    const [count, dim] = w.shape;
    if (w.shape.length !== 2) throw new RangeError('查表需要二维权重矩阵');
    checkRows(ids, count);
    const out = new Float32Array(ids.length * dim);
    for (let i = 0; i < ids.length; i++) {
      const start = ids[i] * dim;
      for (let j = 0; j < dim; j++) out[i * dim + j] = w.data[start + j];
    }
    return op(out, [...(idsShape || [ids.length]), dim], [w], dy => {
      for (let i = 0; i < ids.length; i++) {
        const start = ids[i] * dim;
        for (let j = 0; j < dim; j++) w.grad[start + j] += dy[i * dim + j];
      }
    });
  }

  function gatherRows(x, rows) { return embedding(x, rows); }

  // model/model_minimind.py 第 169–173 行，重复的 token 行索引累加梯度。
  function indexAdd(base, rows, src) {
    const [count, dim] = base.shape;
    if (base.shape.length !== 2 || !equalShape(src.shape, [rows.length,dim])) {
      throw new RangeError('indexAdd 行数或行宽不匹配');
    }
    checkRows(rows, count);
    const out = new Float32Array(base.data);
    for (let i = 0; i < rows.length; i++) {
      for (let j = 0; j < dim; j++) out[rows[i]*dim+j] += src.data[i*dim+j];
    }
    return op(out, base.shape, [base,src], dy => {
      if (base.requiresGrad) for (let i = 0; i < dy.length; i++) base.grad[i] += dy[i];
      if (src.requiresGrad) for (let i = 0; i < rows.length; i++) {
        for (let j = 0; j < dim; j++) src.grad[i*dim+j] += dy[rows[i]*dim+j];
      }
    });
  }

  // model/model_minimind.py 第 51–61 行：对最后一维算均方根，再乘逐维可学习权重。
  function rmsnorm(x, w, eps = 1e-5) {
    const dim = x.shape.at(-1), n = x.data.length / dim;
    if (!equalShape(w.shape,[dim]) || !(dim > 0)) throw new RangeError('RMSNorm 维度不匹配');
    const out = new Float32Array(x.data.length);
    const invRms = recording && (x.requiresGrad || w.requiresGrad) ? new Float32Array(n) : null;
    for (let i = 0; i < n; i++) {
      const offset = i*dim;
      let squares = 0;
      for (let j = 0; j < dim; j++) squares += x.data[offset+j] ** 2;
      const inv = 1 / Math.sqrt(squares / dim + eps);
      if (invRms) invRms[i] = inv;
      for (let j = 0; j < dim; j++) out[offset+j] = x.data[offset+j] * inv * w.data[j];
    }
    return op(out, x.shape, [x,w], dy => {
      for (let i = 0; i < n; i++) {
        const offset = i*dim, inv = invRms[i];
        if (x.requiresGrad) {
          let dot = 0;
          for (let j = 0; j < dim; j++) dot += dy[offset+j] * w.data[j] * x.data[offset+j];
          const correction = dot * inv * inv / dim;
          for (let j = 0; j < dim; j++) {
            x.grad[offset+j] += inv * (dy[offset+j] * w.data[j] - correction * x.data[offset+j]);
          }
        }
        if (w.requiresGrad) for (let j = 0; j < dim; j++) w.grad[j] += dy[offset+j] * x.data[offset+j] * inv;
      }
    });
  }

  // model/model_minimind.py 第 143–146 行：SiLU(x) = x·sigmoid(x)。
  function silu(x) {
    const out = new Float32Array(x.data.length);
    const cache = recording && x.requiresGrad ? new Float32Array(out.length) : null;
    for (let i = 0; i < out.length; i++) {
      const value = x.data[i], sigmoid = 1 / (1 + Math.exp(-value));
      out[i] = value * sigmoid;
      if (cache) cache[i] = sigmoid;
    }
    return op(out, x.shape, [x], dy => {
      for (let i = 0; i < dy.length; i++) x.grad[i] += dy[i] * (cache[i] + out[i] * (1 - cache[i]));
    });
  }

  // 最后一维 softmax。causal 按 Q,K 维遮蔽；offset 是 KV 缓存里已有的位置数。
  // mask 为可广播加性张量（例如 [B,1,1,K]），与 model/model_minimind.py 第 128–131 行对应。
  function softmax(x, {causal = false, offset, mask = null} = {}) {
    if (mask) {
      const masked = add(x, mask);
      if (!equalShape(masked.shape, x.shape)) throw new RangeError('掩码不能改变分数形状');
      return softmax(masked, {causal, offset});
    }
    const k = x.shape.at(-1), q = x.shape.at(-2) ?? 1;
    if (!k) throw new RangeError('softmax 最后一维需非空');
    offset ??= k - q;
    const rows = x.data.length / k, out = new Float32Array(x.data.length);
    for (let i = 0; i < rows; i++) {
      const start = i*k, width = causal ? Math.max(0, Math.min(k, offset + i % q + 1)) : k;
      let max = -Infinity;
      for (let j = 0; j < width; j++) max = Math.max(max,x.data[start+j]);
      let total = 0;
      for (let j = 0; j < width; j++) total += (out[start+j] = Math.exp(x.data[start+j] - max));
      for (let j = 0; j < width; j++) out[start+j] /= total;
    }
    return op(out, x.shape, [x], dy => {
      for (let i = 0; i < rows; i++) {
        const start = i*k;
        let dot = 0;
        for (let j = 0; j < k; j++) dot += dy[start+j] * out[start+j];
        for (let j = 0; j < k; j++) x.grad[start+j] += out[start+j] * (dy[start+j] - dot);
      }
    });
  }

  // model/model_minimind.py 第 255–257 行：上层完成位移，此处按有效标签数取均值。
  function crossEntropy(logits, targets, ignoreIndex = -100) {
    if (targets instanceof Tensor) targets = targets.data;
    const dim = logits.shape.at(-1);
    if (!(dim > 0) || targets.length * dim !== logits.data.length) throw new RangeError('交叉熵标签数量不匹配');
    const probs = recording && logits.requiresGrad ? new Float32Array(logits.data.length) : null;
    let loss = 0, count = 0;
    for (let i = 0; i < targets.length; i++) {
      const target = targets[i], offset = i*dim;
      if (target === ignoreIndex) continue;
      if (!Number.isInteger(target) || target < 0 || target >= dim) throw new RangeError('交叉熵标签越界');
      let max = -Infinity;
      for (let j = 0; j < dim; j++) max = Math.max(max,logits.data[offset+j]);
      let denom = 0;
      for (let j = 0; j < dim; j++) {
        const num = Math.exp(logits.data[offset+j] - max);
        denom += num;
        if (probs) probs[offset+j] = num;
      }
      loss += (max - logits.data[offset+target]) + Math.log(denom);
      if (probs) {
        for (let j = 0; j < dim; j++) probs[offset+j] /= denom;
        probs[offset+target] -= 1;
      }
      count++;
    }
    return op([loss/count], [], [logits], dy => {
      if (count === 0) return; // PyTorch 的全忽略均值为 NaN，梯度全零。
      const factor = dy[0] / count;
      for (let i = 0; i < probs.length; i++) logits.grad[i] += factor * probs[i];
    });
  }

  // 第 80–86 行 rotate_half：前半分量与后半分量成对旋转，cos/sin 表沿头和批次广播。
  function ropeApply(x, cos, sin) {
    const [batch, seq, heads, dim] = x.shape, half = dim / 2;
    if (x.shape.length !== 4 || !Number.isInteger(half) || !equalShape(cos.shape,[seq,dim]) ||
        !equalShape(cos.shape,sin.shape)) throw new RangeError('RoPE 需要 [B,T,H,D] 与 [T,D] 频率表，D 为偶数');
    const out = new Float32Array(x.data.length), rows = batch*seq*heads;
    for (let row = 0; row < rows; row++) {
      const start = row*dim, pos = (Math.floor(row/heads) % seq)*dim;
      for (let j = 0; j < half; j++) {
        const a = x.data[start+j], b = x.data[start+j+half];
        out[start+j] = a*cos.data[pos+j] - b*sin.data[pos+j];
        out[start+j+half] = b*cos.data[pos+j+half] + a*sin.data[pos+j+half];
      }
    }
    return op(out, x.shape, [x,cos,sin], dy => {
      for (let row = 0; row < rows; row++) {
        const start = row*dim, pos = (Math.floor(row/heads) % seq)*dim;
        for (let j = 0; j < half; j++) {
          const i = start+j, p = pos+j, da = dy[i], db = dy[i+half];
          if (x.requiresGrad) {
            x.grad[i] += da*cos.data[p] + db*sin.data[p+half];
            x.grad[i+half] += db*cos.data[p+half] - da*sin.data[p];
          }
          if (cos.requiresGrad) {
            cos.grad[p] += da*x.data[i];
            cos.grad[p+half] += db*x.data[i+half];
          }
          if (sin.requiresGrad) {
            sin.grad[p] -= da*x.data[i+half];
            sin.grad[p+half] += db*x.data[i];
          }
        }
      }
    });
  }

  // model/model_minimind.py 第 86–89 行：连续 nRep 个 Q 头共用同一个 KV 头。
  function repeatKV(x, nRep) {
    if (x.shape.length !== 4 || !Number.isInteger(nRep) || nRep < 1) throw new RangeError('repeatKV 输入无效');
    if (nRep === 1) return recording ? x : x.detach();
    const [batch,seq,heads,dim] = x.shape;
    const out = new Float32Array(x.data.length*nRep), rows = batch*seq*heads;
    for (let i = 0; i < rows; i++) {
      for (let r = 0; r < nRep; r++) {
        const dest = (i*nRep+r)*dim;
        for (let j = 0; j < dim; j++) out[dest+j] = x.data[i*dim+j];
      }
    }
    return op(out, [batch,seq,heads*nRep,dim], [x], dy => {
      for (let i = 0; i < rows; i++) {
        for (let r = 0; r < nRep; r++) {
          const src = (i*nRep+r)*dim;
          for (let j = 0; j < dim; j++) x.grad[i*dim+j] += dy[src+j];
        }
      }
    });
  }

  function concat(xs, axis = 0) {
    if (!xs.length) throw new RangeError('concat 输入为空');
    const shape = xs[0].shape.slice(), rank = shape.length;
    axis = axisOf(axis, rank);
    const stride = sizeOf(shape.slice(axis + 1)), outer = sizeOf(shape.slice(0,axis));
    shape[axis] = 0;
    for (const x of xs) {
      if (x.shape.length !== rank || x.shape.some((d,i) => i !== axis && d !== shape[i])) {
        throw new RangeError('concat 维度不匹配');
      }
      shape[axis] += x.shape[axis];
    }
    const out = new Float32Array(sizeOf(shape));
    function copy(grad) {
      let dst = 0;
      for (let i = 0; i < outer; i++) {
        for (const x of xs) {
          const width = stride*x.shape[axis], offset = width*i;
          if (grad) {
            if (x.requiresGrad) for (let j = 0; j < width; j++) x.grad[offset+j] += grad[dst+j];
          } else out.set(x.data.subarray(offset, offset + width), dst);
          dst += width;
        }
      }
    }
    copy(null);
    return op(out, shape, xs, copy);
  }

  function sliceLastToken(x) {
    const [batch,seq,dim] = x.shape;
    if (x.shape.length !== 3 || seq < 1) throw new RangeError('sliceLastToken 需要 [B,T,D]');
    const out = new Float32Array(batch*dim);
    for (let b = 0; b < batch; b++) {
      const offset = ((b+1)*seq-1)*dim;
      for (let j = 0; j < dim; j++) out[b*dim+j] = x.data[offset+j];
    }
    return op(out, [batch,1,dim], [x], dy => {
      for (let b = 0; b < batch; b++) {
        const offset = ((b+1)*seq-1)*dim;
        for (let j = 0; j < dim; j++) x.grad[offset+j] += dy[b*dim+j];
      }
    });
  }

  function dropout(x, p = 0, training = true, rng = Math.random) {
    if (!(p >= 0 && p <= 1)) throw new RangeError('dropout 概率应在 [0,1] 内');
    if (!training || p === 0) return recording ? x : x.detach();
    if (p === 1) return scale(x,0);
    const factor = 1/(1-p), out = new Float32Array(x.data.length);
    const mask = recording && x.requiresGrad ? new Uint8Array(out.length) : null;
    for (let i = 0; i < out.length; i++) {
      const keep = rng() >= p;
      if (mask) mask[i] = keep;
      if (keep) out[i] = x.data[i]*factor;
    }
    return op(out, x.shape, [x], dy => {
      for (let i = 0; i < dy.length; i++) if (mask[i]) x.grad[i] += dy[i]*factor;
    });
  }

  const ops = {add, mul, scale, sum, mean, matmul, linear, transpose, permute, reshape, view: reshape,
    embedding, rmsnorm, silu, softmax, crossEntropy, ropeApply, repeatKV, concat, sliceLastToken,
    dropout, gatherRows, indexAdd};
  Object.assign(E, ops, {Tensor, ops, noGrad});
})();
