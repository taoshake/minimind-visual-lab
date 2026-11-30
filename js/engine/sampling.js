/* 生成与逐步采样。对应 model/model_minimind.py:262–291。
 * sampleNext(logits, opts) 返回下一个 token id。explainSteps 输入相同，返回各阶段
 * 按词表顺序排列的概率向量 raw、temperature、repetitionPenalty、topK、topP、normalized。
 * generate(model, ids, opts) 接受单行或等长批次，返回包含 prompt 的完整序列。
 * opts 支持 temperature、topK、topP、repetitionPenalty、doSample、rng、maxNewTokens、
 * eosTokenId（null 表示不停）、useCache、attentionMask、pastKV、returnKV 和对应 Python 字段。
 * 与 Python 的 inference_mode 一样，采样期间关闭自动求导，dropout 服从模型模式。
 * model.eval() 或 opts.training=false 可关闭 dropout。小词表将 topK 上限设为词表大小。
 */
(() => {
  "use strict";
  const MM = globalThis.MM ??= {};
  const E = MM.engine ??= {};

  function probabilities(logits) {
    let max = -Infinity;
    for (const x of logits) if (x > max) max = x;
    if (!Number.isFinite(max)) throw new RangeError("至少需要一个有限候选分数");
    const result = new Float32Array(logits.length);
    let total = 0;
    for (let i = 0; i < logits.length; i++) {
      result[i] = Math.exp(logits[i] - max);
      total += result[i];
    }
    for (let i = 0; i < result.length; i++) result[i] /= total;
    return result;
  }

  function filtered(logits, opts, trace) {
    const doSample = opts.doSample ?? opts.do_sample ?? true;
    const temperature = opts.temperature ?? 0.85;
    const penalty = opts.repetitionPenalty ?? opts.repetition_penalty ?? 1;
    const topK = opts.topK ?? opts.top_k ?? 50;
    const topP = opts.topP ?? opts.top_p ?? 0.85;
    const scores = Float32Array.from(logits.data ?? logits);
    if (!scores.length) throw new RangeError("词表不能为空");
    if (trace) trace.raw = probabilities(scores);
    if (doSample) {
      if (!(temperature > 0 && Number.isFinite(temperature))) throw new RangeError("采样温度必须是有限正数");
      for (let i = 0; i < scores.length; i++) scores[i] /= temperature;
    }
    if (trace) trace.temperature = probabilities(scores);
    if (penalty !== 1) {
      if (!(penalty > 0 && Number.isFinite(penalty))) throw new RangeError("重复惩罚必须是有限正数");
      for (const id of new Set(opts.seenIds ?? [])) {
        if (!Number.isInteger(id) || id < 0 || id >= scores.length) throw new RangeError("历史 token 超出词表");
        scores[id] = scores[id] > 0 ? scores[id] / penalty : scores[id] * penalty;
      }
    }
    if (trace) trace.repetitionPenalty = probabilities(scores);
    let order;
    if (doSample && ((topK > 0 && topK < scores.length) || topP < 1)) {
      order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]);
    }
    if (doSample && topK > 0 && topK < scores.length) {
      if (!Number.isInteger(topK)) throw new RangeError("topK 必须是整数");
      const cutoff = scores[order[topK - 1]];
      for (let i = 0; i < scores.length; i++) if (scores[i] < cutoff) scores[i] = -Infinity;
    }
    if (trace) trace.topK = probabilities(scores);
    if (doSample && topP < 1) {
      const probs = trace ? trace.topK : probabilities(scores);
      let mass = 0;
      // 源码先计算累计概率再右移掩码，因此首次超过 topP 的 token 也保留。
      for (let rank = 0; rank < order.length; rank++) {
        const id = order[rank];
        if (rank && Math.fround(mass) > Math.fround(topP)) scores[id] = -Infinity;
        mass += probs[id];
      }
    }
    if (trace) trace.topP = trace.normalized = probabilities(scores);
    return scores;
  }

  function explainSteps(logits, opts = {}) {
    const trace = {};
    filtered(logits, opts, trace);
    return trace;
  }

  function sampleNext(logits, opts = {}) {
    const scores = filtered(logits, opts, null);
    if (!(opts.doSample ?? opts.do_sample ?? true)) {
      let best = 0;
      for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
      return best;
    }
    const probs = probabilities(scores);
    const draw = (opts.rng ?? Math.random)();
    let mass = 0, last = 0;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] > 0) last = i;
      mass += probs[i];
      if (draw < mass) return i;
    }
    return last; // 概率写回 float32 后，总和偶尔会比 1 小几个 ulp。
  }

  const isRow = value => Array.isArray(value) || ArrayBuffer.isView(value);
  function* generateSteps(model, ids, opts = {}) {
    const batched = isRow(ids[0]);
    const prompts = batched ? ids : [ids];
    const numReturns = opts.numReturnSequences ?? opts.num_return_sequences ?? 1;
    const limit = opts.maxNewTokens ?? opts.max_new_tokens ?? 8192;
    if (!Number.isInteger(numReturns) || numReturns < 1 || !Number.isInteger(limit) || limit < 0) {
      throw new RangeError("生成序列数或长度无效");
    }
    const sequences = [];
    const masks = [];
    const givenMask = opts.attentionMask ?? opts.attention_mask;
    const maskRows = givenMask && (isRow(givenMask[0]) ? givenMask : [givenMask]);
    for (let repeat = 0; repeat < numReturns; repeat++) {
      for (let b = 0; b < prompts.length; b++) {
        if (!prompts[b].length || prompts[b].length !== prompts[0].length) throw new RangeError("prompt 要等长且非空");
        sequences.push(Array.from(prompts[b]));
        if (maskRows) masks.push(Array.from(maskRows[b]));
      }
    }
    const useCache = opts.useCache ?? opts.use_cache ?? true;
    const eos = opts.eosTokenId !== undefined ? opts.eosTokenId :
      opts.eos_token_id !== undefined ? opts.eos_token_id : 2;
    const finished = new Uint8Array(sequences.length);
    let pastKV = useCache ? opts.pastKV ?? opts.past_key_values ?? null : null;
    for (let step = 0; step < limit; step++) {
      const cachedLength = pastKV?.position ?? pastKV?.find(layer => layer != null)?.[0].shape[1] ?? 0;
      const inputs = cachedLength ? sequences.map(row => row.slice(cachedLength)) : sequences;
      const forwardOpts = { training: opts.training ?? model.training, useCache, pastKV, attentionMask: maskRows ? masks : undefined,
        lastTokenOnly: true, ablate: opts.ablate };
      let out;
      if (model.forwardSteps) {
        const forward = model.forwardSteps(inputs, forwardOpts);
        // 每次推进后立即恢复 noGrad 上下文，允许页面在两次生成之间执行训练。
        let part;
        while (!(part = E.noGrad(() => forward.next())).done) yield;
        out = part.value;
      } else {
        out = E.noGrad(() => model.forward(inputs, forwardOpts));
      }
      const [, seq, vocab] = out.logits.shape;
      for (let b = 0; b < sequences.length; b++) {
        const end = (b + 1) * seq * vocab;
        const scores = out.logits.data.subarray(end - vocab, end);
        const token = sampleNext(scores, { ...opts, seenIds: sequences[b] });
        const next = finished[b] ? eos : token;
        sequences[b].push(next);
        if (maskRows) masks[b].push(1);
        if (eos != null && next === eos) finished[b] = 1;
      }
      pastKV = useCache ? out.pastKV : null;
      if (finished.every(Boolean)) break;
      yield;
    }
    const generatedIds = batched || numReturns > 1 ? sequences : sequences[0];
    return (opts.returnKV ?? opts.return_kv) ? { generatedIds, pastKV } : generatedIds;
  }

  function generate(model, ids, opts) {
    const steps = generateSteps(model, ids, opts);
    let part;
    do { part = steps.next(); } while (!part.done);
    return part.value;
  }

  Object.assign(E, { sampleNext, explainSteps, generate, generateSteps });
})();
