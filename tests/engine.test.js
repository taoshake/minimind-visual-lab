/* MiniMind P2 引擎的独立数值验算。直接运行 node visual_lab/tests/engine.test.js。 */
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
for (const name of ["tensor", "minimind", "optim", "sampling", "trainer"]) {
  const file = path.join(__dirname, "../js/engine", name + ".js");
  vm.runInThisContext(fs.readFileSync(file, "utf8"), {filename: file});
}
const E = globalThis.MM.engine;
const tests = [];
function test(name, run) { tests.push({name, run}); }
function near(actual, expected, tol = 1e-6) {
  assert.ok(Math.abs(actual - expected) <= tol,
    `expected ${expected} ± ${tol}, received ${actual}`);
}
function nearArray(actual, expected, tol) {
  assert.equal(actual.length, expected.length);
  expected.forEach((v, i) => near(actual[i], v, tol));
}
function tensor(values, shape, grad = true) { return new E.Tensor(values, shape, grad); }
function values(shape, phase = 0) {
  const size = shape.reduce((a, b) => a * b, 1);
  return Float32Array.from({length: size}, (_, i) => 0.2 + 0.9 * Math.sin((i + 1) * 1.31 + phase));
}
function dot(a, b) {
  let result = 0;
  for (let i = 0; i < a.length; i++) result += a[i] * b[i];
  return result;
}
function probabilities(logits) {
  const max = Math.max(...logits);
  const exps = Array.from(logits, v => Math.exp(v - max));
  const total = exps.reduce((a, b) => a + b);
  return exps.map(x => x / total);
}
function rng(seed) {
  return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
}
function centralDifference(param, index, h, objective) {
  const original = param.data[index];
  try {
    param.data[index] = original + h;
    const upper = param.data[index], plus = objective();
    param.data[index] = original - h;
    const lower = param.data[index], minus = objective();
    return (plus - minus) / (upper - lower);
  } finally {
    param.data[index] = original;
  }
}
let opChecks = 0, modelChecks = 0;
function checkOp(name, shapes, forward) {
  test("gradient / " + name, () => {
    const inputs = shapes.map((s, i) => tensor(values(s, i), s));
    const output = forward(...inputs);
    const upstream = values(output.shape, 1.7);
    output.backward(upstream);
    const objective = () => E.noGrad(() => dot(forward(...inputs).data, upstream));
    for (const input of inputs) {
      let err2 = 0, reference2 = 0;
      assert.ok(input.grad instanceof Float32Array);
      for (let i = 0; i < input.data.length; i++) {
        const fd = centralDifference(input, i, 0.003, objective);
        const grad = input.grad[i];
        // 对单个接近零的导数给 float32 留出绝对舍入误差，再检查整个输入的相对误差。
        near(grad, fd, 8e-5 + 0.009 * Math.max(Math.abs(fd), Math.abs(grad)));
        err2 += (fd - grad) ** 2;
        reference2 += Math.max(fd * fd, grad * grad);
        opChecks++;
      }
      assert.ok(Math.sqrt(err2 / Math.max(reference2, 1e-20)) < 0.01, name);
    }
  });
}
checkOp("add / broadcast bias", [[2, 2, 3], [3]], E.add);
checkOp("mul / elementwise", [[2, 3], [2, 3]], E.mul);
checkOp("mul / broadcast", [[2, 1], [2, 3]], E.mul);
checkOp("scale", [[2, 3]], x => E.scale(x, -0.7));
checkOp("matmul / shared weight", [[2, 2, 3], [3, 4]], E.matmul);
checkOp("matmul / batched", [[2, 2, 2, 3], [2, 2, 3, 4]], E.matmul);
checkOp("linear / PyTorch weight orientation", [[2, 3, 4], [5, 4]], E.linear);
checkOp("permute", [[2, 3, 4]], x => E.permute(x, [2, 0, 1]));
checkOp("transpose", [[2, 3, 4]], x => E.transpose(x, 0, 2));
checkOp("reshape / view", [[2, 3, 4]], x => E.reshape(x, [3, 8]));
checkOp("embedding / repeated ids", [[5, 3]], w => E.embedding(w, [4, 1, 4, 2], [2, 2]));
checkOp("RMSNorm", [[2, 2, 4], [4]], (x, w) => E.rmsnorm(x, w, 1e-4));
checkOp("SiLU", [[2, 4]], E.silu);
checkOp("softmax / causal + broadcast additive mask", [[1, 2, 2, 4], [4]],
  (x, mask) => E.softmax(x, {causal: true, offset: 2, mask}));
checkOp("cross entropy / ignored labels", [[2, 2, 4]], x => E.crossEntropy(x, [0, 1, -100, 3]));
checkOp("RoPE / input and position tables", [[2, 2, 2, 4], [2, 4], [2, 4]], E.ropeApply);
checkOp("repeatKV", [[2, 3, 2, 2]], x => E.repeatKV(x, 3));
checkOp("concat", [[2, 2, 2], [2, 1, 2]], (a, b) => E.concat([a, b], 1));
checkOp("sliceLastToken", [[2, 3, 4]], E.sliceLastToken);
checkOp("dropout / fixed mask", [[3, 4]], x => E.dropout(x, 0.3, true, rng(42)));
checkOp("sum", [[2, 3]], x => E.sum(x));
checkOp("mean", [[2, 3]], x => E.mean(x));
checkOp("sum / axis", [[2, 3, 4]], x => E.sum(x, 1, true));
checkOp("mean / axis", [[2, 3, 4]], x => E.mean(x, -1));
checkOp("gather rows / repeated ids", [[5, 3]], x => E.gatherRows(x, [1, 4, 1]));
checkOp("index_add / collisions", [[3, 2], [4, 2]], (x, s) => E.indexAdd(x, [2, 1, 2, 0], s));

test("autograd / shared parents, accumulation, noGrad", () => {
  const x = tensor([2, 3], [2]);
  function loss() {
    const square = E.mul(x, x);
    return E.sum(E.add(square, square));
  }
  loss().backward();
  nearArray(x.grad, [8, 12]);
  loss().backward();
  nearArray(x.grad, [16, 24]);
  x.zeroGrad();
  assert.ok(x.grad === null || x.grad.every(g => g === 0));
  assert.equal(E.noGrad(() => E.noGrad(loss)).requiresGrad, false);
  assert.throws(() => E.noGrad(() => { throw new Error("restore"); }), /restore/);
  assert.equal(loss().requiresGrad, true);
});

test("independent forward values / linear, norms, attention mask, CE", () => {
  const x = tensor([1, 2, 3, 4], [2, 2], false);
  const w = tensor([1, -1, 2, 4, 0, 3], [3, 2], false);
  nearArray(E.linear(x, w).data, [-1, 10, 6, -1, 22, 12]);
  nearArray(E.rmsnorm(x, tensor([2, -1], [2]), 0.5).data,
    [2 / Math.sqrt(3), -2 / Math.sqrt(3), 6 / Math.sqrt(13), -4 / Math.sqrt(13)]);
  const logits = tensor([0, 1, 1000, 1, 2, 3], [2, 3]);
  const p = E.softmax(logits, {causal: true, offset: 1});
  nearArray(p.data, [...probabilities([0, 1]), 0, ...probabilities([1, 2, 3])]);
  near(E.crossEntropy(logits, [-100, 1]).data[0], -Math.log(probabilities([1, 2, 3])[1]));
  const ignored = E.crossEntropy(logits, [-100, -100]);
  assert.ok(Number.isNaN(ignored.data[0]));
  ignored.backward();
  nearArray(logits.grad, Array(6).fill(0), 0);
});

test("RoPE / half-pairs, relative position, YaRN extension and ramp", () => {
  const dim = 8, base = 10000, orig = 8;
  const scaling = {original_max_position_embeddings: orig, factor: 4,
    beta_fast: 32, beta_slow: 0.02, attention_factor: 1.25};
  for (const end of [orig, 32]) {
    const {cos, sin} = E.precomputeFreqsCis(dim, end, base, scaling);
    const q = values([dim]), k = values([dim], 0.8);
    const invDim = beta => dim * Math.log(orig / (beta * 2 * Math.PI)) / (2 * Math.log(base));
    const low = Math.max(0, Math.floor(invDim(scaling.beta_fast)));
    const high = Math.min(dim / 2 - 1, Math.ceil(invDim(scaling.beta_slow)));
    function rotate(v, pos) {
      const start = pos * dim;
      const row = t => tensor(t.data.subarray(start, start + dim), [1, dim], false);
      return E.ropeApply(tensor(v, [1, 1, 1, dim], false), row(cos), row(sin)).data;
    }
    const rotated = rotate(q, 3);
    for (let i = 0; i < dim / 2; i++) {
      const ramp = Math.min(1, Math.max(0, (i - low) / Math.max(high - low, 0.001)));
      const frequency = base ** (-2 * i / dim) * (end > orig ? 1 - ramp + ramp / scaling.factor : 1);
      const c = Math.cos(3 * frequency) * scaling.attention_factor;
      const s = Math.sin(3 * frequency) * scaling.attention_factor;
      near(rotated[i], q[i] * c - q[i + dim / 2] * s);
      near(rotated[i + dim / 2], q[i + dim / 2] * c + q[i] * s);
    }
    near(dot(rotate(q, 1), rotate(k, 5)), dot(rotate(q, 3), rotate(k, 7)), 2e-6);
  }
});

const tiny = {hidden_size: 8, num_hidden_layers: 1, num_attention_heads: 2,
  num_key_value_heads: 1, intermediate_size: 9, vocab_size: 7, max_position_embeddings: 32,
  num_experts: 3, moe_intermediate_size: 8, router_aux_loss_coef: 0.05};
function makeModel(opts = {}) {
  const m = new E.MiniMindForCausalLM({...tiny, ...opts}, 123);
  // 放大微型模型的非归一化权重，让有限差分中的 FFN 更新远高于 float32 舍入误差。
  const weights = new Set();
  for (const [name, p] of Object.entries(m.namedParameters())) {
    if (!weights.has(p) && !name.includes("norm.weight")) {
      for (let j = 0; j < p.data.length; j++) p.data[j] *= 7;
    }
    weights.add(p);
  }
  return m;
}

// 单序列、单层的普通数组对照计算。按 Python 源码顺序逐头、逐位置点乘，独立于自动求导算子。
function referenceLogits(m, ids) {
  const c = m.config, p = m.namedParameters(), path = "model.layers.0.";
  const D = c.head_dim, H = c.num_attention_heads, KV = c.num_key_value_heads;
  const weights = name => p[name + ".weight"].data;
  function linear(row, name) {
    const w = weights(name);
    return Array.from({length: w.length / row.length}, (_, i) =>
      dot(row, w.subarray(i * row.length, (i + 1) * row.length)));
  }
  function norm(row, name) {
    const w = weights(name), rms = Math.sqrt(dot(row, row) / row.length + c.rms_norm_eps);
    return row.map((v, i) => v * w[i] / rms);
  }
  function rotary(row, pos) {
    return row.map((v, i) => {
      const phase = pos * c.rope_theta ** (-2 * (i % (D / 2)) / D);
      const other = i < D / 2 ? -row[i + D / 2] : row[i - D / 2];
      return v * Math.cos(phase) + other * Math.sin(phase);
    });
  }
  const residual = ids.map(id => Array.from(weights("model.embed_tokens")
    .subarray(id * c.hidden_size, (id + 1) * c.hidden_size)));
  const x = residual.map(row => norm(row, path + "input_layernorm"));
  function heads(kind, count) {
    return x.map((row, t) => {
      const proj = linear(row, path + "self_attn." + kind + "_proj");
      return Array.from({length: count}, (_, h) => {
        const head = proj.slice(h * D, (h + 1) * D);
        return kind === "v" ? head : rotary(norm(head, path + "self_attn." + kind + "_norm"), t);
      });
    });
  }
  const q = heads("q", H), k = heads("k", KV), v = heads("v", KV);
  return residual.flatMap((row, t) => {
    const context = [];
    for (let h = 0; h < H; h++) {
      const kh = Math.floor(h * KV / H);
      const prob = probabilities(k.slice(0, t + 1).map(ks => dot(q[t][h], ks[kh]) / Math.sqrt(D)));
      for (let d = 0; d < D; d++) context.push(prob.reduce((a, w, s) => a + w * v[s][kh][d], 0));
    }
    const attn = linear(context, path + "self_attn.o_proj").map((v, i) => v + row[i]);
    const mlpInput = norm(attn, path + "post_attention_layernorm");
    function expert(prefix) {
      const up = linear(mlpInput, prefix + "up_proj");
      const gate = linear(mlpInput, prefix + "gate_proj");
      return linear(gate.map((v, i) => v / (1 + Math.exp(-v)) * up[i]), prefix + "down_proj");
    }
    const prefix = path + "mlp.";
    let ffn;
    if (c.use_moe) {
      const probs = probabilities(linear(mlpInput, prefix + "gate"));
      const selected = probs.map((_, i) => i).sort((i, j) => probs[j] - probs[i]).slice(0, c.num_experts_per_tok);
      const divisor = c.norm_topk_prob ? selected.reduce((a, e) => a + probs[e], 0) : 1;
      ffn = Array(c.hidden_size).fill(0);
      for (const e of selected) {
        const output = expert(prefix + "experts." + e + ".");
        output.forEach((v, i) => { ffn[i] += v * probs[e] / divisor; });
      }
    } else {
      ffn = expert(prefix);
    }
    const hidden = norm(attn.map((v, i) => v + ffn[i]), "model.norm");
    return linear(hidden, "lm_head");
  });
}
function shiftedCE(logits, labels) {
  const [B, T, V] = logits.shape;
  let loss = 0, count = 0;
  for (let b = 0; b < B; b++) for (let t = 0; t < T - 1; t++) {
    const target = labels[b][t + 1];
    if (target === -100) continue;
    const start = (b * T + t) * V;
    loss -= Math.log(probabilities(logits.data.subarray(start, start + V))[target]);
    count++;
  }
  return loss / count;
}
function routerAux(ffn, config) {
  const [N, experts] = ffn.routerProbs.shape;
  const counts = Array(experts).fill(0);
  for (const id of ffn.choices) counts[id]++;
  let sum = 0;
  for (let i = 0; i < N * experts; i++) sum += counts[i % experts] * ffn.routerProbs.data[i];
  return config.router_aux_loss_coef * experts * sum / (N * N);
}
for (const [description, options] of [
  ["dense tied", {}], ["dense untied", {tie_word_embeddings: false}],
  ["MoE top-2 normalized tied", {use_moe: true, num_experts_per_tok: 2}],
  ["MoE top-1 unnormalized untied", {use_moe: true, norm_topk_prob: false, tie_word_embeddings: false}],
  ["MoE top-1 straight-through", {use_moe: true}]
]) test("full model / " + description, () => {
  const m = makeModel(options), c = m.config;
  const ids = [[1, 4, 1, 5], [3, 2, 6, 1]], labels = [[-100, 4, -100, 5], [2, -100, 6, 3]];
  const run = () => m.forward(ids, {labels, collect: true, training: true});
  const result = run();
  assert.deepEqual(result.logits.shape, [2, 4, 7]);
  nearArray(result.logits.data, ids.flatMap(row => referenceLogits(m, row)), 4e-5);
  function objective(r) {
    let aux = 0;
    if (c.use_moe) for (const layer of r.trace.layers) aux += routerAux(layer.ffn, c);
    near(r.auxLoss.data[0], aux, 2e-6);
    const total = aux + shiftedCE(r.logits, labels);
    near(r.loss.data[0], total, 2e-6);
    return total;
  }
  objective(result);
  result.loss.backward();
  const seen = new Set();
  let nonZero = 0;
  for (const [name, p] of Object.entries(m.namedParameters())) {
    if (seen.has(p)) continue;
    seen.add(p);
    assert.ok(p.grad instanceof Float32Array, name + " lacks a gradient");
    // top-1 直通分支对路由器人为指定了导数，下面单独手算。其余参数仍可作中心差分。
    if (c.use_moe && c.norm_topk_prob && c.num_experts_per_tok === 1 && name.endsWith("mlp.gate.weight")) continue;
    let j = 0;
    for (let i = 1; i < p.grad.length; i++) if (Math.abs(p.grad[i]) > Math.abs(p.grad[j])) j = i;
    const fd = centralDifference(p, j, 0.0008, () => E.noGrad(() => objective(run())));
    const relativeError = Math.abs(p.grad[j] - fd) / Math.max(Math.abs(p.grad[j]), Math.abs(fd), 1e-8);
    assert.ok(relativeError < 0.01, `${description} ${name}[${j}]: grad=${p.grad[j]}, numerical=${fd}`);
    modelChecks++;
    if (p.grad[j] !== 0) nonZero++;
  }
  assert.ok(nonZero >= 10);
  assert.equal(E.countParams(c).total, [...seen].reduce((n, p) => n + p.data.length, 0));
  const names = m.namedParameters();
  assert.equal(names["lm_head.weight"] === names["model.embed_tokens.weight"], c.tie_word_embeddings);
  assert.equal(m.parameters().length, seen.size);
});

test("MoE top-1 / straight-through weight and detached input", () => {
  const m = makeModel({use_moe: true, router_aux_loss_coef: 0});
  const mlp = m.model.layers[0].mlp, x = tensor(values([1, 1, 8]), [1, 1, 8]);
  const row = x.data, w = mlp.gate.weight;
  const p = probabilities(Array.from({length: 3}, (_, i) => dot(row, w.data.subarray(8 * i, 8 * i + 8))));
  const id = p.indexOf(Math.max(...p));
  const expected = mlp.experts[id].forward(x);
  const output = mlp.forward(x, {training: true});
  nearArray(output.data, expected.data, 1e-6);
  const upstream = values([8], 2.3);
  output.backward(upstream);
  const a = dot(expected.data, upstream);
  for (let e = 0; e < 3; e++) for (let d = 0; d < 8; d++) {
    near(w.grad[e * 8 + d], a * p[id] * (Number(e === id) - p[e]) * row[d], 5e-7);
  }
  for (let d = 0; d < 8; d++) {
    const fd = centralDifference(x, d, 0.002, () => E.noGrad(() => dot(mlp.experts[id].forward(x).data, upstream)));
    near(x.grad[d], fd, 5e-6);
  }
  // Python 给空闲专家挂零梯度：AdamW 仍会对这批没接到 token 的专家做权重衰减。
  for (let e = 0; e < 3; e++) if (e !== id) {
    for (const proj of ["gate_proj", "down_proj", "up_proj"]) {
      const w = mlp.experts[e][proj].weight;
      assert.ok(w.grad instanceof Float32Array && w.grad.every(g => g === 0));
    }
  }
});

test("default parameter counts / dense and four experts", () => {
  const dense = E.countParams({}), moe = E.countParams({use_moe: true});
  assert.equal(dense.total, 63912192);
  assert.equal(dense.active, dense.total);
  assert.equal(moe.total, 198416640);
  assert.equal(moe.active, 63936768);
});

test("visualization trace / shapes, causal mask, residuals, ablation", () => {
  const m = makeModel({num_hidden_layers: 2});
  function run(ablate) {
    return E.noGrad(() => m.forward([[2, 5, 1, 4]], {collect: true, training: false, ablate}));
  }
  const trace = run().trace;
  assert.deepEqual(trace.embedding.shape, [1, 4, 8]);
  for (const layer of trace.layers) {
    assert.deepEqual(layer.hidden.shape, [1, 4, 8]);
    assert.deepEqual(layer.ffn.gateActivation.shape, [1, 4, 9]);
    const {gate, gateActivation, up, product} = layer.ffn;
    gate.data.forEach((g, j) => {
      near(gateActivation.data[j], g / (1 + Math.exp(-g)));
      near(product.data[j], gateActivation.data[j] * up.data[j]);
    });
    const {q, k, probs, rawScores, scores, maskedScores} = layer.attention;
    assert.deepEqual(probs.shape, [1, 2, 4, 4]);
    assert.deepEqual(scores.shape, probs.shape);
    for (let r = 0; r < 8; r++) {
      const head = Math.floor(r / 4), query = r % 4;
      const qrow = q.data.subarray(r * 4, (r + 1) * 4);
      for (let key = 0; key < 4; key++) {
        const i = r * 4 + key, ki = (head * 4 + key) * 4;
        near(rawScores.data[i], dot(qrow, k.data.subarray(ki, ki + 4)));
        near(scores.data[i], rawScores.data[i] / 2);
        assert.equal(maskedScores.data[i], key > query ? -Infinity : scores.data[i]);
      }
      const row = probs.data.subarray(r * 4, r * 4 + 4);
      near(row.reduce((a, b) => a + b), 1);
      assert.ok(row.subarray(r % 4 + 1).every(p => p === 0));
    }
    assert.deepEqual(layer.hiddenNorms.shape, [1, 4]);
    for (let t = 0; t < 4; t++) {
      near(layer.hiddenNorms.data[t], Math.hypot(...layer.hidden.data.subarray(t * 8, (t + 1) * 8)));
    }
    assert.equal(layer.hidden.requiresGrad, false);
  }
  const skipped = run({skipLayer: 0}).trace;
  nearArray(skipped.layers[0].hidden.data, trace.embedding.data);
  const attn = run({skipAttention: 1}).trace.layers[1];
  nearArray(attn.afterAttention.data, attn.input.data);
  const ffn = run({skipFFN: 0}).trace.layers[0];
  nearArray(ffn.hidden.data, ffn.afterAttention.data);
  const moe = makeModel({use_moe: true});
  near(moe.forward([1, 3], {training: false}).auxLoss.data[0], 0);
});

test("sampling / transforms, top-k ties, nucleus threshold, argmax", () => {
  const scores = [3, 2, 1.5, -2, -4];
  const options = {temperature: 2, repetitionPenalty: 3, topK: 3, topP: 0.6, seenIds: [0, 3, 0]};
  const stages = E.explainSteps(scores, options);
  nearArray(stages.raw, probabilities(scores));
  nearArray(stages.temperature, probabilities([1.5, 1, 0.75, -1, -2]));
  nearArray(stages.repetitionPenalty, probabilities([0.5, 1, 0.75, -3, -2]));
  nearArray(stages.topK, probabilities([0.5, 1, 0.75, -Infinity, -Infinity]));
  nearArray(stages.topP, probabilities([-Infinity, 1, 0.75, -Infinity, -Infinity]));
  nearArray(stages.normalized, stages.topP);
  assert.equal(E.sampleNext(scores, {...options, rng: () => 0}), 1);
  assert.equal(E.sampleNext(scores, {...options, rng: () => 0.99}), 2);
  assert.equal(E.sampleNext(scores, {...options, doSample: false}), 1);
  assert.equal(E.sampleNext(scores, {temperature: 1e-5, rng: () => 0.999}), 0);
  assert.equal(E.sampleNext(scores, {topK: 1, rng: () => 0.999}), 0);
  nearArray(E.explainSteps([2, 2, 0], {temperature: 1, topK: 1, topP: 1}).normalized, [0.5, 0.5, 0]);
  assert.deepEqual(scores, [3, 2, 1.5, -2, -4]);
});

test("KV cache / batched multi-token suffix logits and generation", () => {
  const m = makeModel({use_moe: true, num_hidden_layers: 2, num_experts_per_tok: 2});
  const ids = [[1, 4, 3, 5, 6], [1, 2, 5, 3, 2]];
  const forward = (ids, opts) => E.noGrad(() => m.forward(ids, {training: false, ...opts}));
  const prefill = forward(ids.map(row => row.slice(0, 3)), {useCache: true});
  const suffix = forward(ids.map(row => row.slice(3)), {pastKV: prefill.pastKV, useCache: true});
  for (const [k, v] of suffix.pastKV) {
    assert.deepEqual(k.shape, [2, 5, 1, 4]);
    assert.deepEqual(v.shape, k.shape);
  }
  const full = forward(ids).logits.data;
  for (let b = 0; b < 2; b++) nearArray(suffix.logits.data.subarray(b * 14, (b + 1) * 14),
    full.subarray((b * 5 + 3) * 7, (b * 5 + 5) * 7), 3e-5);
  for (const doSample of [false, true]) {
    const opts = {doSample, maxNewTokens: 7, topK: 4, eosTokenId: null, repetitionPenalty: 1.3};
    const withCache = E.generate(m, ids, {...opts, useCache: true, rng: rng(91)});
    const withoutCache = E.generate(m, ids, {...opts, useCache: false, rng: rng(91)});
    assert.deepEqual(withCache, withoutCache);
    for (let b = 0; b < 2; b++) {
      assert.deepEqual(withCache[b].slice(0, 5), ids[b]);
      assert.equal(withCache[b].length, 12);
    }
  }
});

test("KV cache / masked prompts, all attention ablated, position limit", () => {
  const m = makeModel({num_hidden_layers: 2, max_position_embeddings: 4});
  const ids = [[0, 4], [2, 3]], attentionMask = [[0, 1], [1, 1]];
  const masked = m.forward(ids, {attentionMask, collect: true, training: false});
  for (const layer of masked.trace.layers) {
    // 两个 Q 头在第二个位置都应只看到第 2 个 key。
    nearArray(layer.attention.probs.data.subarray(2, 4), [0, 1]);
    nearArray(layer.attention.probs.data.subarray(6, 8), [0, 1]);
  }
  for (const ablate of [undefined, {skipAttention: [0, 1]}]) {
    const opts = {maxNewTokens: 3, doSample: false, eosTokenId: null, returnKV: true, attentionMask, ablate};
    const cached = E.generate(m, ids, {...opts, useCache: true});
    const baseline = E.generate(m, ids, {...opts, useCache: false});
    assert.deepEqual(cached.generatedIds, baseline.generatedIds);
    assert.equal(cached.generatedIds[0].length, 5);
    assert.equal(cached.pastKV.position, 4);
    assert.throws(() => m.forward([[1], [1]], {pastKV: cached.pastKV, useCache: true, ablate}), RangeError);
  }
});

test("AdamW / two updates, clipped gradient norm and cosine schedule", () => {
  const p = tensor([2, -3], [2]), opt = new E.AdamW([p], {lr: 0.02});
  const expected = Array.from(p.data), mean = [0, 0], variance = [0, 0];
  for (const [t, gradient] of [[1, [3, -4]], [2, [-0.5, 0.2]]]) {
    p.grad = Float32Array.from(gradient);
    const norm = Math.hypot(...gradient);
    near(E.clipGradNorm([p], 1), norm);
    const clip = Math.min(1, 1 / (norm + 1e-6));
    for (let i = 0; i < 2; i++) {
      const g = gradient[i] * clip;
      near(p.grad[i], g);
      mean[i] = 0.9 * mean[i] + 0.1 * g;
      variance[i] = 0.999 * variance[i] + 0.001 * g * g;
      expected[i] *= 1 - 0.02 * 0.01;
      expected[i] -= 0.02 * (mean[i] / (1 - 0.9 ** t)) / (Math.sqrt(variance[i] / (1 - 0.999 ** t)) + 1e-8);
    }
    opt.step();
    nearArray(p.data, expected, 4e-7);
    opt.zeroGrad();
    assert.ok(p.grad === null || p.grad.every(g => g === 0));
  }
  near(E.getLr(0, 40, 0.1), 0.1);
  near(E.getLr(20, 40, 0.1), 0.055);
  near(E.getLr(40, 40, 0.1), 0.01);
});

test("batch construction / BOS EOS, end window, padding and -100", () => {
  const batch = E.makeBatches([3, 4], 6, 2, rng(2));
  assert.deepEqual(Array.from(batch.inputIds[0]), [1, 3, 4, 2, 0, 0]);
  assert.deepEqual(Array.from(batch.labels[1]), [1, 3, 4, 2, -100, -100]);
  const last = E.makeBatches([3, 4, 5, 6, 7, 8], 5, 1, () => 0.999);
  assert.deepEqual(Array.from(last.inputIds[0]), [1, 6, 7, 8, 2]);
});

test("shifted loss / padding in differently sized rows", () => {
  const ids = [[1, 3, 2, 0, 0], [1, 4, 5, 6, 2]];
  const labels = [[1, 3, 2, -100, -100], [1, 4, 5, 6, 2]];
  const m = makeModel();
  const out = m.forward(ids, {labels});
  near(out.loss.data[0], shiftedCE(out.logits, labels));
  out.loss.backward();
  const grad = out.logits.grad;
  for (const row of [2, 3, 4, 9]) {
    assert.ok(grad.subarray(row * 7, (row + 1) * 7).every(x => x === 0));
  }
});

test("trainer / overfit a short text in 200 steps and reset", () => {
  const corpus = Array.from("我爱数学", (_, i) => i + 3);
  const m = new E.MiniMindForCausalLM({...tiny, hidden_size: 16, intermediate_size: 24}, 46);
  const initial = m.parameters()[0].data.slice();
  const curve = [];
  const tr = new E.Trainer(m, corpus, {seqLen: 7, batchSize: 2, learningRate: 0.02,
    totalSteps: 200, seed: 17, onStep: entry => curve.push(entry)});
  tr.step(200);
  assert.equal(tr.stepCount, 200);
  assert.equal(curve.length, 200);
  const first = curve[0], last = curve.at(-1);
  near(first.lr, E.getLr(1, 200, 0.02));
  assert.ok(first.loss > 1 && last.loss < 0.08, `overfit loss ${first.loss} → ${last.loss}`);
  assert.ok(last.tokensPerSec > 0 && last.gradNorm >= 0);
  assert.deepEqual(E.generate(m, [1], {maxNewTokens: 6, doSample: false}), [1, ...corpus, 2]);
  console.log(`  overfit: ${first.loss.toFixed(5)} -> ${last.loss.toFixed(5)} (200 updates)`);
  tr.reset();
  assert.equal(tr.stepCount, 0);
  nearArray(m.parameters()[0].data, initial, 0);
  tr.step();
  near(curve.at(-1).loss, first.loss, 1e-6);
});

async function until(predicate, context) {
  const deadline = performance.now() + 5000;
  while (!predicate()) {
    if (performance.now() > deadline) throw new Error("timeout waiting for " + context);
    await new Promise(resolve => setTimeout(resolve, 2));
  }
}
test("trainer / async start, pause, resume and sample callbacks", async () => {
  const m = new E.MiniMindForCausalLM(tiny, 8);
  const samples = [];
  let tr;
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => { tr.pause(); reject(new Error("training did not finish")); }, 5000);
    tr = new E.Trainer(m, [3, 4, 5], {seqLen: 6, batchSize: 1, totalSteps: 4, sliceMs: 1,
      seed: 9, sampleEvery: 2, promptIds: [1], maxNewTokens: 2,
      decode: ids => ids.join(","), onSample: text => samples.push(text),
      onStep(event) {
        if (event.step === 1) {
          tr.pause();
          setTimeout(() => {
            try { assert.equal(tr.stepCount, 1); tr.start(); }
            catch (error) { clearTimeout(timer); reject(error); }
          }, 10);
        }
        if (event.step === 4) {
          clearTimeout(timer);
          resolve();
        }
      }});
    tr.start();
  });
  await until(() => !tr.running, "final sample");
  assert.equal(tr.running, false);
  assert.equal(samples.length, 2);
  assert.ok(samples.every(s => typeof s === "string"));
});

for (const action of ["resume", "reset"]) test("trainer / " + action + " mid-backward matches synchronous MoE dropout", async () => {
  const cfg = {...tiny, dropout: 0.2, use_moe: true, num_experts_per_tok: 2};
  const corpus = [3, 6, 5, 4, 3, 4, 5, 6], options = {totalSteps: 3, seqLen: 6, batchSize: 2, seed: 31, sliceMs: 1};
  const reference = new E.MiniMindForCausalLM(cfg, 73);
  const expected = new E.Trainer(reference, corpus, options);
  expected.step(3);
  const model = new E.MiniMindForCausalLM(cfg, 73), tr = new E.Trainer(model, corpus, options);
  const forward = model.forwardSteps.bind(model);
  let interrupted = false;
  // 在真实的第一个非零参数梯度写入之后暂停。下一次 tick 才恢复/重置，避开机器速度和计时抖动。
  model.forwardSteps = function* (...args) {
    const out = yield* forward(...args);
    if (!interrupted && out.loss) {
      const original = out.loss.backwardSteps.bind(out.loss);
      out.loss.backwardSteps = function* (...args) {
        for (const stage of original(...args)) {
          if (!interrupted && model.parameters().some(p => p.grad?.some(g => g !== 0))) {
            interrupted = true;
            tr.pause();
          }
          yield stage;
        }
      };
    }
    return out;
  };
  tr.start();
  await until(() => interrupted, "partial gradient");
  assert.equal(tr.stepCount, 0);
  assert.equal(tr.running, false);
  if (action === "reset") tr.reset();
  tr.start();
  await until(() => !tr.running, "sliced optimizer updates");
  assert.equal(tr.stepCount, 3);
  near(tr.lastMetrics.loss, expected.lastMetrics.loss, 0);
  const refParams = reference.parameters();
  model.parameters().forEach((p, i) => nearArray(p.data, refParams[i].data, 0));
});

function benchmark() {
  const model = new E.MiniMindForCausalLM({hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4,
    num_key_value_heads: 2, vocab_size: 200}, 42);
  const corpus = Array.from({length: 2048}, (_, i) => (i * 13) % 197 + 3);
  const warmup = 5, steps = 20;
  const tr = new E.Trainer(model, corpus, {seqLen: 32, batchSize: 8, totalSteps: warmup + steps, seed: 42});
  tr.step(warmup);
  const start = performance.now();
  tr.step(steps);
  const seconds = (performance.now() - start) / 1000;
  assert.equal(tr.stepCount, warmup + steps);
  console.log(`Node ${process.version}, h64 L2 heads4 kv2 FFN${model.config.intermediate_size} seq32 batch8 vocab200`);
  console.log(`${warmup} warm-up + ${steps} timed updates in ${seconds.toFixed(3)} s: ${(steps / seconds).toFixed(2)} steps/s, ${Math.round(steps * 256 / seconds)} input tokens/s`);
}
async function main() {
  if (process.argv.includes("--bench")) { benchmark(); return; }
  for (const {name, run} of tests) {
    try { await run(); }
    catch (error) { console.error("FAIL", name); throw error; }
    console.log("PASS", name);
  }
  console.log(`${tests.length} tests passed; ${opChecks} tensor and ${modelChecks} full-model finite differences.`);
}
main().catch(error => { console.error(error); process.exitCode = 1; });
