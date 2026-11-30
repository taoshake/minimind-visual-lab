/* 预训练优化器。学习率对应 trainer/trainer_utils.py:42，梯度裁剪和 AdamW 对应
 * trainer/train_pretrain.py:29–49、130。参数列表可以包含共享权重，内部按对象去重。 */
(() => {
  "use strict";
  const MM = globalThis.MM ??= {};
  const E = MM.engine ??= {};

  function getLr(step, total, lr) {
    if (!(total > 0)) throw new RangeError("总步数必须大于 0");
    return lr * (0.1 + 0.45 * (1 + Math.cos(Math.PI * step / total)));
  }

  function clipGradNorm(parameters, maxNorm = 1) {
    if (!(maxNorm >= 0)) throw new RangeError("梯度裁剪阈值必须非负");
    const unique = new Set(parameters);
    let squares = 0;
    for (const { grad } of unique) {
      if (grad) for (let i = 0; i < grad.length; i++) squares += grad[i] * grad[i];
    }
    const norm = Math.sqrt(squares);
    const coefficient = maxNorm / (norm + 1e-6);
    if (coefficient < 1) {
      for (const { grad } of unique) {
        if (grad) for (let i = 0; i < grad.length; i++) grad[i] *= coefficient;
      }
    }
    return norm;
  }

  class AdamW {
    constructor(parameters, options = {}) {
      this.params = [...new Set(parameters)];
      this.lr = options.lr ?? 5e-4;
      this.betas = options.betas ?? [0.9, 0.999];
      this.eps = options.eps ?? 1e-8;
      this.weightDecay = options.weightDecay ?? options.weight_decay ?? 0.01;
      if (!(this.lr >= 0 && this.eps >= 0 && this.weightDecay >= 0) ||
          this.betas.length !== 2 || !this.betas.every(b => b >= 0 && b < 1)) {
        throw new RangeError("AdamW 超参数无效");
      }
      this.state = new Map();
    }

    zeroGrad() {
      for (const p of this.params) p.grad = null;
    }

    step(lr = this.lr) {
      const [b1, b2] = this.betas;
      const decay = 1 - lr * this.weightDecay;
      for (const p of this.params) {
        if (p.grad === null) continue;
        let state = this.state.get(p);
        const { data, grad } = p;
        if (!state) {
          state = { m: new Float32Array(data.length), v: new Float32Array(data.length), t: 0 };
          this.state.set(p, state);
        }
        const { m, v } = state;
        const t = ++state.t;
        const stepSize = lr / (1 - b1 ** t);
        const sigmaCorrection = Math.sqrt(1 - b2 ** t);
        for (let i = 0; i < data.length; i++) {
          const g = grad[i];
          m[i] += (1 - b1) * (g - m[i]);
          v[i] = b2 * v[i] + (1 - b2) * g * g;
          data[i] = Math.fround(data[i] * decay) - stepSize * m[i] / (Math.sqrt(v[i]) / sigmaCorrection + this.eps);
        }
      }
    }
  }

  Object.assign(E, { AdamW, clipGradNorm, getLr });
})();
