/* 浏览器训练循环与预训练样本，公开 API 均在 MM.engine 下。
 *
 * makeBatches(tokenIds, seqLen, batchSize, rng?, {bosId=1,eosId=2,padId=0}?)
 *   从一段 token 或多篇文档中随机取窗口，返回等长的 {inputIds, labels} 二维数组。
 *   tokenIds 是未加特殊标记的正文。设 bosId/eosId 为 null 可关闭相应标记。
 *   labels 与输入对齐，pad 为 -100；预测目标的移位只在模型内部做一次。
 *
 * const trainer = new MM.engine.Trainer(model, tokenIds, {
 *   seqLen:32, batchSize:8, totalSteps:1000, learningRate:5e-4, weightDecay:0.01,
 *   gradClip:1, seed:42, sliceMs:16, onStep: m => console.log(m.loss), onSample: console.log,
 *   sampleEvery:50, promptIds:[1], maxNewTokens:16, decode: ids => ids.join(" ")
 * });
 * trainer.start() 异步开始或继续；pause() 保留当前批次的计算进度；
 * reset() 暂停并原地恢复构造时的权重、优化器及随机序列，已持有的 model 引用仍有效。
 * trainer.step(n=1) 同步完成 n 个优化步骤（受 totalSteps 限制），返回最近指标或 null。
 * trainer.running / stepCount / lastMetrics 可读取；每步指标含 step、loss（含 auxLoss）、
 * auxLoss、lr、gradNorm（裁剪前）、tokensPerSec（含 padding 的处理位置数/秒）。
 * sampleEvery 默认 0；采样可另传 sampleOptions，decode 收到包含 prompt 的完整 token 列表。
 * 每步更新使用整个 minibatch。异步路径在前向与反向算子之间让出主线程。
 */
(() => {
  "use strict";
  const MM = globalThis.MM ??= {};
  const E = MM.engine ??= {};
  const now = () => globalThis.performance?.now() ?? Date.now();
  const rowLike = row => Array.isArray(row) || ArrayBuffer.isView(row);

  function makeBatches(tokenIds, seqLen, batchSize, rng = Math.random, { bosId = 1, eosId = 2, padId = 0 } = {}) {
    const markers = Number(bosId !== null) + Number(eosId !== null);
    if (!Number.isInteger(seqLen) || seqLen < Math.max(1, markers) || !Number.isInteger(batchSize) || batchSize < 1) {
      throw new RangeError("样本长度须容纳特殊标记，批大小须是正整数");
    }
    const documents = rowLike(tokenIds[0]);
    const inputIds = [], labels = [];
    for (let b = 0; b < batchSize; b++) {
      const doc = documents ? tokenIds[Math.floor(rng() * tokenIds.length)] : tokenIds;
      const size = Math.min(doc.length, seqLen - markers);
      const start = Math.floor(rng() * (doc.length - size + 1));
      const row = new Array(seqLen).fill(padId);
      let pos = 0;
      if (bosId !== null) row[pos++] = bosId;
      for (let i = 0; i < size; i++) row[pos++] = doc[start + i];
      if (eosId !== null) row[pos] = eosId;
      // dataset/lm_dataset.py:50–57 对所有值等于 pad_token_id 的位置做掩码。
      inputIds.push(row);
      labels.push(row.map(id => id === padId ? -100 : id));
    }
    return { inputIds, labels };
  }

  class Trainer {
    constructor(model, tokenIds, options = {}) {
      this.model = model;
      this.tokenIds = tokenIds;
      this.options = {
        seqLen: 32, batchSize: 8, totalSteps: 1000, learningRate: 5e-4, weightDecay: 0.01,
        gradClip: 1, seed: 42, sliceMs: 16, sampleEvery: 0, maxNewTokens: 16,
        bosId: model.config.bos_token_id, eosId: model.config.eos_token_id, padId: model.config.pad_token_id ?? 0,
        decode: ids => ids.join(" "), ...options
      };
      const o = this.options;
      if (!(Number.isInteger(o.seqLen) && o.seqLen >= 2 && Number.isInteger(o.totalSteps) &&
          o.totalSteps >= 1 && o.sliceMs > 0 && Number.isFinite(o.sliceMs))) throw new RangeError("训练步数、序列长度或分片时间无效");
      this.onStep = o.onStep;
      this.onSample = o.onSample;
      this.params = model.parameters();
      this._initial = this.params.map(p => p.data.slice());
      this.reset();
    }

    reset() {
      this.pause();
      this._job = null;
      this._pendingSample = false;
      this._idleSince = null;
      this.stepCount = 0;
      this.lastMetrics = null;
      this.params.forEach((p, i) => { p.data.set(this._initial[i]); });
      const o = this.options;
      this.optimizer = new E.AdamW(this.params, { lr: o.learningRate, weightDecay: o.weightDecay,
        betas: o.betas, eps: o.eps });
      this.optimizer.zeroGrad();
      this._rng = E.seededRng(o.seed);
      this._sampleRng = E.seededRng(o.seed ^ 0x51fabc27);
      return this;
    }

    *_update() {
      const o = this.options;
      const { inputIds, labels } = makeBatches(this.tokenIds, o.seqLen, o.batchSize, this._rng, o);
      this.optimizer.zeroGrad();
      const out = yield* this.model.forwardSteps(inputIds, { labels, training: true, rng: this._rng });
      const loss = out.loss.data[0];
      if (!Number.isFinite(loss)) throw new RangeError("训练损失无效，请检查有效标签和学习率");
      yield* out.loss.backwardSteps();
      const gradNorm = E.clipGradNorm(this.params, o.gradClip);
      const step = this.stepCount + 1;
      const lr = E.getLr(step, o.totalSteps, o.learningRate);
      this.optimizer.step(lr);
      return { step, loss, auxLoss: out.auxLoss.data[0], lr, gradNorm,
        tokensPerSec: o.batchSize * o.seqLen * 1000 / Math.max(0.001, now() - this._stepStart) };
    }

    *_sample() {
      const o = this.options;
      const firstDoc = rowLike(this.tokenIds[0]) ? this.tokenIds[0] : this.tokenIds;
      const prompt = o.promptIds ?? [o.bosId ?? firstDoc[0]];
      const ids = yield* E.generateSteps(this.model, prompt, {
        maxNewTokens: o.maxNewTokens, eosTokenId: o.eosId, rng: this._sampleRng, training: false,
        ...o.sampleOptions, returnKV: false
      });
      return o.decode(ids);
    }

    _advance() {
      if (!this._job) {
        if (this._pendingSample) {
          this._job = this._sample();
        } else {
          this._stepStart = now();
          this._job = this._update();
        }
      }
      const result = this._job.next();
      if (!result.done) return;
      this._job = null;
      if (this._pendingSample) {
        this._pendingSample = false;
        this.onSample?.(result.value);
      } else {
        this.lastMetrics = result.value;
        this.stepCount = result.value.step;
        const every = this.options.sampleEvery;
        this._pendingSample = Boolean(this.onSample && every > 0 && this.stepCount % every === 0);
        this.onStep?.(result.value);
      }
    }

    _resumeClock() {
      if (this._idleSince != null) this._stepStart += now() - this._idleSince;
      this._idleSince = null;
    }

    step(n = 1) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError("步数必须是非负整数");
      if (!n) return this.lastMetrics;
      this._resumeClock();
      const target = Math.min(this.stepCount + n, this.options.totalSteps);
      const generation = this._generation;
      while (generation === this._generation && (this.stepCount < target || this._pendingSample)) this._advance();
      return this.lastMetrics;
    }

    start() {
      if (this.running || (this.stepCount >= this.options.totalSteps && !this._pendingSample)) return this;
      this.running = true;
      this._resumeClock();
      const generation = this._generation;
      const tick = () => {
        if (generation !== this._generation || !this.running) return;
        const deadline = now() + Math.min(30, this.options.sliceMs);
        try {
          do {
            if (this.stepCount >= this.options.totalSteps && !this._pendingSample) { this.pause(); return; }
            this._advance();
          } while (this.running && generation === this._generation && now() < deadline);
        } catch (error) {
          this._job = null;
          this.pause();
          if (this.options.onError) { this.options.onError(error); return; }
          throw error;
        }
        if (this.running && generation === this._generation) this._timer = setTimeout(tick, 0);
      };
      this._timer = setTimeout(tick, 0);
      return this;
    }

    pause() {
      if (this._job && !this._pendingSample && this._idleSince == null) this._idleSince = now();
      this._generation = (this._generation ?? 0) + 1;
      this.running = false;
      clearTimeout(this._timer);
      this._timer = null;
      return this;
    }
  }

  Object.assign(E, { makeBatches, Trainer });
})();
