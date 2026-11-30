/**
 * MiniMind 的 Float32 前向传播、路由和可视化数据。对应 model/model_minimind.py。
 *
 * MM.engine 公共接口（先加载 tensor.js）
 *   config = new MiniMindConfig({hidden_size, num_hidden_layers, ...}) 接受 Python 字段名。
 *   countParams(config) 返回 {total, active, embedding, lmHead, finalNorm, perLayer}；
 *     perLayer 含 attention、norms、ffn、router、expert、total、active（单位均为参数个数）。
 *   model = new MiniMindForCausalLM(config, seed=42)。model.train() / .eval() 切换模式。
 *   model.forward(ids, {labels, collect=false, ablate, pastKV, useCache=false,
 *     training=model.training, attentionMask, causal=true, attentionScale, rng, lastTokenOnly=false})
 *     接受单行 ID 或等长的多行 ID（含 TypedArray）；labels 同形，模型内部移位。
 *     attentionMask 是含缓存前缀的 [B,K] 0/1 矩阵。attentionScale 默认为 1/√head_dim。
 *     ablate 的 skipLayer / skipAttention / skipFFN 可为从 0 开始的层号或层号数组。
 *     返回 {logits:[B,T,V], loss, auxLoss, pastKV, trace}。loss 为 CE + auxLoss；
 *     无 labels 时为 null。损失均为标量 Tensor，用 .data[0] 读数，.backward() 反传。
 *     lastTokenOnly 仅用于推理，返回 [B,1,V]。缓存按层保存 [key,value]，形状 [B,K,Hkv,D]。
 *   trace 在 collect=true 时含 embedding、layers、finalHidden、hiddenStates、hiddenNorms。
 *     后两个数组依次记录嵌入、每层残差输出、最终归一化输出。范数按 token 保存为 [B,T]。
 *     层内 input、afterAttention、hidden 是残差流；attention.q/k/v 和 context 以头为第 2 维，
 *     rawScores / scores / maskedScores / probs 均为 [B,Hq,T,K]，依次是点积、缩放、掩码、概率。
 *     ffn.gate / gateActivation / up / product / output 对应 SwiGLU 的各步。
 *     MoE 的 ffn 含 routerProbs [B*T,E]、choices（扁平 Int32Array，行宽 top-k）、
 *     weights [B*T,k]、counts、auxLoss、experts。专家的 tokenIndices 可映射回原始 token。
 *   model.parameters() 是去重的 Tensor 数组。model.namedParameters() 用 PyTorch 名称索引，
 *     包含共享的两个名称，Linear 权重为 [out,in]。各模块与 Python 同名，可通过 .model.layers 访问。
 *   单个模块也可调用：RMSNorm.forward(x)，FeedForward / MOEFeedForward.forward(x,{trace:{}})，
 *     Attention.forward(x,{cos,sin},{pastKV,useCache,causal,training,trace:{}}) 返回 {output,pastKV}。
 *     指定 trace 对象会原地填写中间张量。MoE 的 .aux_loss 保存最近一次调用的辅助损失。
 *     路由 choices 按概率递减排列，同分优先选择编号较小的专家，PyTorch 的同分顺序依后端而定。
 *   model.generate(ids, options) 转给 sampling.js；E.noGrad(() => model.forward(...)) 关闭自动求导。
 *   model.forwardSteps(ids, options) 为协作式生成器，每次 next() 推进一段，结束时返回同一结果。
 *   precomputeFreqsCis(dim,end,base,scaling) 返回 {cos,sin,freqs}，前两项为 [end,dim]
 *     的 Tensor，freqs 为各维对的角频率 Float32Array，可独立用于 RoPE / YaRN 实验。
 *   seededRng(seed) 创建返回 [0,1) 随机数的可复现函数。
 */
(() => {
  'use strict';
  const MM = globalThis.MM ||= {};
  const E = MM.engine ||= {};
  const {Tensor} = E;

  function positiveInteger(value, name) {
    if (!Number.isSafeInteger(value) || value < 1) throw new RangeError(name + ' 必须是正整数');
  }

  class MiniMindConfig {
    constructor(fields = {}) {
      Object.assign(this, {
        model_type: 'minimind', hidden_size: 768, num_hidden_layers: 8, use_moe: false,
        dropout: 0, vocab_size: 6400, bos_token_id: 1, eos_token_id: 2, flash_attn: true,
        num_attention_heads: 8, num_key_value_heads: 4, hidden_act: 'silu',
        max_position_embeddings: 32768, rms_norm_eps: 1e-6, rope_theta: 1e6,
        tie_word_embeddings: true, inference_rope_scaling: false, num_experts: 4,
        num_experts_per_tok: 1, norm_topk_prob: true, router_aux_loss_coef: 5e-4,
      }, fields);
      if (this.num_key_value_heads === null) this.num_key_value_heads = this.num_attention_heads;
      this.head_dim ??= Math.floor(this.hidden_size / this.num_attention_heads);
      this.intermediate_size ??= Math.ceil(this.hidden_size * Math.PI / 64) * 64;
      this.moe_intermediate_size ??= this.intermediate_size;
      this.rope_scaling ??= this.inference_rope_scaling ? {
        beta_fast: 32, beta_slow: 1, factor: 16, original_max_position_embeddings: 2048,
        attention_factor: 1, type: 'yarn',
      } : null;
      for (const name of ['hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads',
        'head_dim', 'vocab_size', 'intermediate_size', 'max_position_embeddings']) {
        positiveInteger(this[name], name);
      }
      if (this.hidden_size % this.num_attention_heads || this.num_attention_heads % this.num_key_value_heads) {
        throw new RangeError('hidden_size 必须能被 Q 头数整除，Q 头数必须能被 KV 头数整除');
      }
      if (this.head_dim % 2) throw new RangeError('RoPE 的 head_dim 必须是偶数');
      if (this.use_moe) {
        for (const name of ['moe_intermediate_size', 'num_experts', 'num_experts_per_tok']) positiveInteger(this[name], name);
        if (this.num_experts_per_tok > this.num_experts) throw new RangeError('top-k 超过专家总数');
      }
      if (this.hidden_act !== 'silu' && this.hidden_act !== 'swish') throw new RangeError('SwiGLU 需要 silu 激活');
      if (!(this.dropout >= 0 && this.dropout <= 1)) throw new RangeError('dropout 超出 [0,1]');
      if (!(this.rms_norm_eps > 0 && this.rope_theta > 0)) throw new RangeError('eps 和 rope_theta 必须为正');
    }
  }

  function configOf(value) {
    return value instanceof MiniMindConfig ? value : new MiniMindConfig(value);
  }

  function countParams(fields) {
    const c = configOf(fields), h = c.hidden_size, d = c.head_dim, n = c.num_hidden_layers;
    const embedding = c.vocab_size * h, lmHead = c.tie_word_embeddings ? 0 : embedding;
    const attention = 2 * h * d * (c.num_attention_heads + c.num_key_value_heads) + 2 * d;
    const norms = 2 * h;
    const expert = 3 * h * (c.use_moe ? c.moe_intermediate_size : c.intermediate_size);
    const ffn = expert * (c.use_moe ? c.num_experts : 1);
    const router = c.use_moe ? h * c.num_experts : 0;
    const total = attention + norms + router + ffn;
    const active = attention + norms + router + expert * (c.use_moe ? c.num_experts_per_tok : 1);
    const base = embedding + lmHead + h;
    return {total: base + n * total, active: base + n * active, embedding, lmHead, finalNorm: h,
      perLayer: {attention, norms, ffn, router, expert, total, active}};
  }

  // mulberry32 使模型初始化和 dropout 可复现。实验室还可为单次 forward 传入自己的 rng。
  function seeded(seed) {
    let state = seed >>> 0;
    return () => {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), state | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function weight(out, input, rng) {
    const values = new Float32Array(out * input);
    // 依规格使用 transformers post_init 的 normal(0, 0.02)，Box–Muller 一次生成两个值。
    for (let i = 0; i < values.length; i += 2) {
      const radius = .02 * Math.sqrt(-2 * Math.log(1 - rng()));
      const phi = 2 * Math.PI * rng();
      values[i] = radius * Math.cos(phi);
      if (i + 1 < values.length) values[i + 1] = radius * Math.sin(phi);
    }
    return new Tensor(values, [out, input], true);
  }

  function scalar(value) { return new Tensor([value], []); }

  function finish(generator) {
    let result;
    do { result = generator.next(); } while (!result.done);
    return result.value;
  }

  class Module {
    constructor() { this.training = true; }
    *children() {
      for (const [name, field] of Object.entries(this)) {
        if (field instanceof Module) yield [name, field];
        else if (Array.isArray(field) && field[0] instanceof Module) {
          for (let i = 0; i < field.length; i++) yield [name + '.' + i, field[i]];
        }
      }
    }
    namedParameters() {
      const output = {};
      function visit(module, prefix) {
        if (module.weight instanceof Tensor) output[prefix + 'weight'] = module.weight;
        for (const [name, child] of module.children()) visit(child, prefix + name + '.');
      }
      visit(this, '');
      return output;
    }
    parameters() { return [...new Set(Object.values(this.namedParameters()))]; }
    train(value = true) {
      this.training = value;
      for (const [, child] of this.children()) child.train(value);
      return this;
    }
    eval() { return this.train(false); }
  }

  class Linear extends Module {
    constructor(input, out, rng, shared) {
      super();
      this.weight = shared || weight(out, input, rng);
    }
    forward(x) { return E.linear(x, this.weight); }
  }

  class Embedding extends Module {
    constructor(vocab, hidden, rng) { super(); this.weight = weight(vocab, hidden, rng); }
    forward(tokens) { return E.embedding(this.weight, tokens.data, tokens.shape); }
  }

  class RMSNorm extends Module {
    constructor(dim, eps = 1e-5) {
      super();
      this.weight = new Tensor(new Float32Array(dim).fill(1), [dim], true);
      this.eps = eps;
    }
    forward(x) { return E.rmsnorm(x, this.weight, this.eps); } // model_minimind.py 50–60
  }

  // model_minimind.py 62–78。YaRN 的阈值取配置的最大上下文，和本次请求的长度无关。
  function frequencies(dim, end, base, scaling) {
    positiveInteger(dim, 'dim');
    if (dim % 2) throw new RangeError('RoPE 的维数必须是偶数');
    const values = new Float32Array(dim / 2);
    const {factor = 16, beta_fast = 32, beta_slow = 1, original_max_position_embeddings: orig = 2048} = scaling || {};
    const useRamp = scaling && end > orig;
    const invDim = b => dim * Math.log(orig / (b * 2 * Math.PI)) / (2 * Math.log(base));
    const low = useRamp ? Math.max(0, Math.floor(invDim(beta_fast))) : 0;
    const high = useRamp ? Math.min(dim / 2 - 1, Math.ceil(invDim(beta_slow))) : 0;
    for (let i = 0; i < values.length; i++) {
      const ramp = useRamp ? Math.min(1, Math.max(0, (i - low) / Math.max(high - low, .001))) : 0;
      values[i] = base ** (-2 * i / dim) * (1 - ramp + ramp / factor);
    }
    return values;
  }

  function frequencyTable(freqs, end, strength) {
    const half = freqs.length, dim = 2 * half;
    const cos = new Float32Array(end * dim), sin = new Float32Array(end * dim);
    for (let pos = 0; pos < end; pos++) {
      for (let i = 0; i < half; i++) {
        const angle = Math.fround(pos * freqs[i]), j = pos * dim + i;
        cos[j] = cos[j + half] = Math.cos(angle) * strength;
        sin[j] = sin[j + half] = Math.sin(angle) * strength;
      }
    }
    return {cos: new Tensor(cos, [end, dim]), sin: new Tensor(sin, [end, dim]), freqs};
  }

  function precomputeFreqsCis(dim, end = 32768, base = 1e6, scaling = null) {
    return frequencyTable(frequencies(dim, end, base, scaling), end, scaling?.attention_factor ?? 1);
  }

  function matrixIds(input, name) {
    const validRow = a => Array.isArray(a) || ArrayBuffer.isView(a) && Number.isSafeInteger(a.length);
    if (!validRow(input) || !input.length) throw new RangeError(name + ' 不能为空');
    const rows = validRow(input[0]) ? input : [input];
    const cols = rows[0].length;
    if (!cols) throw new RangeError(name + ' 序列不能为空');
    const data = new Int32Array(rows.length * cols);
    for (let b = 0; b < rows.length; b++) {
      const row = rows[b];
      if (!validRow(row) || row.length !== cols) throw new RangeError(name + ' 需要等长的行');
      for (let s = 0; s < cols; s++) {
        if (!Number.isInteger(row[s]) || row[s] !== (row[s] | 0)) throw new TypeError(name + ' 需要整数 ID');
        data[b * cols + s] = row[s];
      }
    }
    return {data, shape: [rows.length, cols]};
  }

  function makeMask(input, batch, keys) {
    if (!input) return null;
    const ids = matrixIds(input, 'attentionMask');
    if (ids.shape[0] !== batch || ids.shape[1] !== keys) throw new RangeError('attentionMask 形状应为 [B,K]');
    return new Tensor(Float32Array.from(ids.data, v => (1 - v) * -1e9), [batch, 1, 1, keys]);
  }

  // 仅在收集 trace 时物化此矩阵；正常训练直接在 softmax 中应用掩码。
  function maskedScores(scores, mask, causal) {
    const [batch, heads, queries, keys] = scores.shape;
    const values = scores.data.slice();
    for (let b = 0; b < batch; b++) for (let h = 0; h < heads; h++) {
      for (let t = 0; t < queries; t++) for (let s = 0; s < keys; s++) {
        const i = ((b * heads + h) * queries + t) * keys + s;
        if (causal && s > keys - queries + t) values[i] = -Infinity;
        else if (mask) values[i] += mask.data[b * keys + s];
      }
    }
    return new Tensor(values, scores.shape);
  }

  class Attention extends Module {
    constructor(fields, rng = Math.random) {
      super();
      const c = this.config = configOf(fields);
      const h = c.hidden_size, d = c.head_dim;
      this.q_proj = new Linear(h, c.num_attention_heads * d, rng);
      this.k_proj = new Linear(h, c.num_key_value_heads * d, rng);
      this.v_proj = new Linear(h, c.num_key_value_heads * d, rng);
      this.o_proj = new Linear(c.num_attention_heads * d, h, rng);
      this.q_norm = new RMSNorm(d, c.rms_norm_eps);
      this.k_norm = new RMSNorm(d, c.rms_norm_eps);
    }
    forward(...args) { return finish(this.forwardSteps(...args)); }
    *forwardSteps(x, positions, options = {}) {
      const c = this.config, [batch, seq] = x.shape, d = c.head_dim;
      const heads = c.num_attention_heads, kv = c.num_key_value_heads;
      const {cos, sin} = positions;
      const {pastKV, useCache, training = this.training, causal = true, rng = Math.random, trace, mask} = options;
      // model_minimind.py 111–126：先做每个头内部的 RMSNorm 和 RoPE，再缓存紧凑的 KV。
      let q = E.reshape(this.q_proj.forward(x), [batch, seq, heads, d]);
      let k = E.reshape(this.k_proj.forward(x), [batch, seq, kv, d]);
      let v = E.reshape(this.v_proj.forward(x), [batch, seq, kv, d]);
      yield;
      q = E.ropeApply(this.q_norm.forward(q), cos, sin);
      k = E.ropeApply(this.k_norm.forward(k), cos, sin);
      if (pastKV) {
        k = E.concat([pastKV[0], k], 1);
        v = E.concat([pastKV[1], v], 1);
      }
      const present = useCache ? [k, v] : null;
      q = E.transpose(q, 1, 2);
      k = E.transpose(E.repeatKV(k, heads / kv), 1, 2);
      v = E.transpose(E.repeatKV(v, heads / kv), 1, 2);
      const rawScores = E.matmul(q, E.transpose(k, 2, 3));
      const scores = E.scale(rawScores, options.attentionScale ?? 1 / Math.sqrt(d));
      const probs = E.softmax(scores, {causal, offset: k.shape[2] - seq, mask});
      yield;
      const context = E.matmul(E.dropout(probs, c.dropout, training, rng), v);
      const output = E.dropout(this.o_proj.forward(E.reshape(E.transpose(context, 1, 2),
        [batch, seq, heads * d])), c.dropout, training, rng);
      if (trace) Object.assign(trace, {q, k, v, rawScores, scores, maskedScores: maskedScores(scores, mask, causal), probs, context, output});
      return {output, pastKV: present};
    }
  }

  class FeedForward extends Module {
    constructor(fields, intermediateSize, rng = Math.random) {
      super();
      const c = configOf(fields), hidden = c.hidden_size, inner = intermediateSize ?? c.intermediate_size;
      this.gate_proj = new Linear(hidden, inner, rng);
      this.down_proj = new Linear(inner, hidden, rng);
      this.up_proj = new Linear(hidden, inner, rng);
    }
    forward(...args) { return finish(this.forwardSteps(...args)); }
    *forwardSteps(x, options = {}) {
      // model_minimind.py 136–146：SiLU(gate(x)) 与 up(x) 逐元素相乘。
      const gate = this.gate_proj.forward(x);
      const gateActivation = E.silu(gate);
      yield;
      const up = this.up_proj.forward(x);
      const product = E.mul(gateActivation, up);
      yield;
      const output = this.down_proj.forward(product);
      if (options.trace) Object.assign(options.trace, {gate, gateActivation, up, product, output});
      return output;
    }
  }

  function topExperts(scores, k) {
    const [tokens, experts] = scores.shape, choices = new Int32Array(tokens * k);
    const counts = new Int32Array(experts);
    const tokenRows = Array.from({length: experts}, () => []);
    const weightRows = Array.from({length: experts}, () => []);
    for (let t = 0; t < tokens; t++) {
      const start = t * k, row = t * experts;
      // k 通常为 1–4；只维护当前行的 k 个位置，无需给每个 token 分配排序数组。
      for (let e = 0; e < experts; e++) {
        let j = Math.min(e, k);
        while (j > 0 && scores.data[row + e] > scores.data[row + choices[start + j - 1]]) {
          if (j < k) choices[start + j] = choices[start + j - 1];
          j--;
        }
        if (j < k) choices[start + j] = e;
      }
      for (let j = 0; j < k; j++) {
        const e = choices[start + j];
        counts[e]++;
        tokenRows[e].push(t);
        weightRows[e].push(start + j);
      }
    }
    return {choices, counts, tokenRows, weightRows};
  }

  // model_minimind.py 160–166。选择是离散的；只对选中位置的连续概率传梯度。
  function routeWeights(scores, choices, k, normalize) {
    const [tokens, experts] = scores.shape;
    const weights = new Float32Array(choices.length);
    const normalized = normalize && k > 1, straightThrough = normalize && k === 1;
    const denominators = normalized ? new Float32Array(tokens) : null;
    for (let t = 0; t < tokens; t++) {
      const start = t * k, row = t * experts;
      let total = 1e-20;
      for (let s = start; s < start + k; s++) {
        const score = scores.data[row + choices[s]];
        weights[s] = straightThrough ? 1 : score;
        total += score;
      }
      if (normalized) {
        denominators[t] = total;
        for (let s = start; s < start + k; s++) weights[s] /= total;
      }
    }
    return Tensor.operation(weights, [tokens, k], [scores], upstream => {
      for (let t = 0; t < tokens; t++) {
        const start = t * k, row = t * experts;
        let dot = 0;
        if (normalized) for (let s = start; s < start + k; s++) dot += upstream[s] * weights[s];
        for (let s = start; s < start + k; s++) {
          scores.grad[row + choices[s]] += normalized ? (upstream[s] - dot) / denominators[t] : upstream[s];
        }
      }
    });
  }

  // model_minimind.py 174–175：未分配 token 的专家也收到零梯度，AdamW 仍会衰减其权重。
  function linkUnusedExperts(output, unused) {
    if (!unused.length) return output;
    return Tensor.operation(output.data, output.shape, [output, ...unused], upstream => {
      if (output.requiresGrad) for (let i = 0; i < upstream.length; i++) output.grad[i] += upstream[i];
    });
  }

  class MOEFeedForward extends Module {
    constructor(fields, rng = Math.random) {
      super();
      const c = this.config = configOf(fields);
      this.gate = new Linear(c.hidden_size, c.num_experts, rng);
      this.experts = Array.from({length: c.num_experts}, () => new FeedForward(c, c.moe_intermediate_size, rng));
      this.aux_loss = scalar(0);
    }
    forward(...args) { return finish(this.forwardSteps(...args)); }
    *forwardSteps(x, options = {}) {
      const {training = this.training, trace} = options, c = this.config;
      const hidden = c.hidden_size, tokens = x.data.length / hidden, k = c.num_experts_per_tok;
      const flat = E.reshape(x, [tokens, hidden]);
      const routerProbs = E.softmax(this.gate.forward(flat));
      const routes = topExperts(routerProbs, k);
      // top-1 的主损失通过 router 参数传梯度，输入处 detach。aux_loss 始终使用原始分支。
      let selectedScores = routerProbs;
      if (c.norm_topk_prob && k === 1 && routerProbs.requiresGrad) {
        selectedScores = E.softmax(this.gate.forward(flat.detach()));
      }
      const weights = routeWeights(selectedScores, routes.choices, k, c.norm_topk_prob);
      const weightColumn = E.reshape(weights, [tokens * k, 1]);
      const expertTraces = trace ? new Array(c.num_experts).fill(null) : null;
      const unused = [];
      let output = new Tensor(new Float32Array(tokens * hidden), [tokens, hidden]);
      for (let i = 0; i < this.experts.length; i++) {
        const rows = routes.tokenRows[i], expert = this.experts[i];
        if (!rows.length) {
          if (training) unused.push(expert.gate_proj.weight, expert.up_proj.weight, expert.down_proj.weight);
          continue;
        }
        const expertTrace = trace ? {tokenIndices: Int32Array.from(rows)} : null;
        const activations = yield* expert.forwardSteps(E.gatherRows(flat, rows), {trace: expertTrace});
        const coeff = E.gatherRows(weightColumn, routes.weightRows[i]);
        output = E.indexAdd(output, rows, E.mul(activations, coeff));
        if (trace) expertTraces[i] = expertTrace;
        yield;
      }
      this.aux_loss = scalar(0);
      if (training && c.router_aux_loss_coef > 0) {
        // model_minimind.py 176–178。按 token 数归一化；top-k 总负载是 k。
        const load = new Tensor(Float32Array.from(routes.counts, n => n / tokens), [c.num_experts]);
        this.aux_loss = E.scale(E.sum(E.mul(load, E.mean(routerProbs, 0))), c.num_experts * c.router_aux_loss_coef);
      }
      output = E.reshape(linkUnusedExperts(output, unused), x.shape);
      if (trace) Object.assign(trace, {routerProbs, choices: routes.choices, counts: routes.counts, weights,
        experts: expertTraces, auxLoss: this.aux_loss, output});
      return output;
    }
  }

  function skip(selector, layer) {
    return selector === true || selector === layer || (Array.isArray(selector) && selector.includes(layer));
  }

  function hiddenNorms(x) {
    const width = x.shape[x.shape.length - 1], norms = new Float32Array(x.data.length / width);
    for (let r = 0; r < norms.length; r++) {
      let squared = 0;
      for (let j = 0; j < width; j++) squared += x.data[r * width + j] ** 2;
      norms[r] = Math.sqrt(squared);
    }
    return new Tensor(norms, x.shape.slice(0, -1));
  }

  class MiniMindBlock extends Module {
    constructor(layerId, fields, rng = Math.random) {
      super();
      const c = configOf(fields);
      this.layerId = layerId;
      this.self_attn = new Attention(c, rng);
      this.input_layernorm = new RMSNorm(c.hidden_size, c.rms_norm_eps);
      this.post_attention_layernorm = new RMSNorm(c.hidden_size, c.rms_norm_eps);
      this.mlp = c.use_moe ? new MOEFeedForward(c, rng) : new FeedForward(c, c.intermediate_size, rng);
    }
    forward(...args) { return finish(this.forwardSteps(...args)); }
    *forwardSteps(input, positions, options = {}) {
      const ablate = options.ablate || {}, trace = options.trace, id = this.layerId;
      const skipLayer = skip(ablate.skipLayer, id);
      let hidden = input, present = null, auxLoss = scalar(0);
      if (trace) Object.assign(trace, {input, attention: null, ffn: null});
      if (!skipLayer && !skip(ablate.skipAttention, id)) {
        const normalized = this.input_layernorm.forward(input);
        if (trace) { trace.attention = {}; trace.attentionInput = normalized; }
        const result = yield* this.self_attn.forwardSteps(normalized, positions, {...options, trace: trace?.attention});
        present = result.pastKV;
        hidden = E.add(result.output, input); // model_minimind.py 191–199 两个 Pre-Norm 残差
        yield;
      }
      if (trace) trace.afterAttention = hidden;
      if (!skipLayer && !skip(ablate.skipFFN, id)) {
        const normalized = this.post_attention_layernorm.forward(hidden);
        if (trace) { trace.ffn = {}; trace.ffnInput = normalized; }
        const ffnOut = yield* this.mlp.forwardSteps(normalized, {...options, trace: trace?.ffn});
        auxLoss = this.mlp.aux_loss ?? auxLoss;
        hidden = E.add(hidden, ffnOut);
      }
      if (trace) Object.assign(trace, {hidden, hiddenNorms: hiddenNorms(hidden)});
      return {hidden, pastKV: present, auxLoss};
    }
  }

  class MiniMindModel extends Module {
    constructor(fields, rng = Math.random) {
      super();
      const c = this.config = configOf(fields);
      this.embed_tokens = new Embedding(c.vocab_size, c.hidden_size, rng);
      this.layers = Array.from({length: c.num_hidden_layers}, (_, i) => new MiniMindBlock(i, c, rng));
      this.norm = new RMSNorm(c.hidden_size, c.rms_norm_eps);
      this.rng = rng;
      this.freqs = frequencies(c.head_dim, c.max_position_embeddings, c.rope_theta, c.rope_scaling);
      this.ropeTable = null;
    }
    positions(start, seq) {
      const end = start + seq, c = this.config;
      if (end > c.max_position_embeddings) throw new RangeError('序列超过 max_position_embeddings');
      if (!this.ropeTable || this.ropeTable.cos.shape[0] < end) {
        const capacity = Math.min(c.max_position_embeddings, Math.max(end, (this.ropeTable?.cos.shape[0] ?? 0) * 2));
        this.ropeTable = frequencyTable(this.freqs, capacity, c.rope_scaling?.attention_factor ?? 1);
      }
      const d = c.head_dim, shape = [seq, d];
      const window = tensor => new Tensor(tensor.data.subarray(start * d, end * d), shape);
      return {cos: window(this.ropeTable.cos), sin: window(this.ropeTable.sin)};
    }
    forward(...args) { return finish(this.forwardSteps(...args)); }
    *forwardSteps(ids, options = {}) {
      const tokens = matrixIds(ids, 'ids'), [batch, seq] = tokens.shape;
      const {pastKV, useCache, collect, training = this.training, rng = this.rng} = options;
      if (pastKV && pastKV.length !== this.layers.length) throw new RangeError('KV 缓存层数不匹配');
      const firstCache = pastKV?.find(pair => pair);
      const start = firstCache ? firstCache[0].shape[1] : (pastKV?.position ?? 0);
      const positions = this.positions(start, seq), mask = makeMask(options.attentionMask, batch, start + seq);
      let hidden = E.dropout(this.embed_tokens.forward(tokens), this.config.dropout, training, rng);
      const present = useCache ? [] : null;
      let auxLoss = scalar(0);
      const trace = collect ? {embedding: hidden, layers: [], hiddenStates: [hidden], hiddenNorms: [hiddenNorms(hidden)]} : null;
      yield;
      for (let i = 0; i < this.layers.length; i++) {
        const cached = pastKV?.[i], layerTrace = collect ? {} : null;
        const layer = this.layers[i];
        if (cached) {
          for (const x of cached) {
            const s = x.shape;
            if (s.length !== 4 || s[0] !== batch || s[1] !== start || s[2] !== this.config.num_key_value_heads || s[3] !== this.config.head_dim) {
              throw new RangeError('KV 缓存形状不匹配');
            }
          }
        } else if (start && !skip(options.ablate?.skipLayer, i) && !skip(options.ablate?.skipAttention, i)) {
          throw new RangeError('当前注意力层缺少历史 KV 缓存');
        }
        const result = yield* layer.forwardSteps(hidden, positions, {...options, training, rng, mask, trace: layerTrace, pastKV: cached});
        hidden = result.hidden;
        if (this.config.use_moe) auxLoss = E.add(auxLoss, result.auxLoss);
        if (useCache) present.push(result.pastKV);
        if (trace) {
          trace.layers.push(layerTrace);
          trace.hiddenStates.push(hidden);
          trace.hiddenNorms.push(layerTrace.hiddenNorms);
        }
        yield;
      }
      hidden = this.norm.forward(hidden);
      if (trace) {
        trace.finalHidden = hidden;
        trace.hiddenStates.push(hidden);
        trace.hiddenNorms.push(hiddenNorms(hidden));
      }
      if (present) present.position = start + seq;
      return {hidden, pastKV: present, auxLoss, trace};
    }
  }

  class MiniMindForCausalLM extends Module {
    constructor(fields, seed = fields?.seed ?? 42) {
      super();
      this.config = configOf(fields);
      this.rng = typeof seed === 'function' ? seed : seeded(seed);
      const c = this.config;
      this.model = new MiniMindModel(c, this.rng);
      this.lm_head = new Linear(c.hidden_size, c.vocab_size, this.rng, c.tie_word_embeddings && this.model.embed_tokens.weight);
    }
    forward(...args) { return finish(this.forwardSteps(...args)); }
    *forwardSteps(ids, options = {}) {
      const {labels, lastTokenOnly, training = this.training} = options;
      if (labels && lastTokenOnly) throw new RangeError('计算序列损失需要所有位置的 logits');
      const {hidden, pastKV, auxLoss, trace} = yield* this.model.forwardSteps(ids, {...options, training});
      const logits = this.lm_head.forward(lastTokenOnly ? E.sliceLastToken(hidden) : hidden);
      let loss = null;
      if (labels != null) {
        yield;
        const [batch, seq] = hidden.shape, targets = matrixIds(labels, 'labels');
        if (targets.shape[0] !== batch || targets.shape[1] !== seq) throw new RangeError('labels 和 ids 形状不匹配');
        // model_minimind.py 255–257。最后一列的目标设 -100，等价于切掉 logits 的最后一列。
        for (let b = 0; b < batch; b++) {
          const start = b * seq;
          targets.data.copyWithin(start, start + 1, start + seq);
          targets.data[start + seq - 1] = -100;
        }
        loss = E.add(E.crossEntropy(logits, targets.data, -100), auxLoss);
      }
      return {logits, loss, auxLoss, pastKV, trace};
    }
    generate(ids, options) { return E.generate(this, ids, options); }
  }

  Object.assign(E, {MiniMindConfig, RMSNorm, Attention, FeedForward, MOEFeedForward, MiniMindBlock,
    MiniMindModel, MiniMindForCausalLM, countParams, precomputeFreqsCis, seededRng: seeded});
})();
