// 给教学图表使用的无梯度数值工具；浏览器与 Node 都可调用。
(() => {
  'use strict';
  const MM = globalThis.MM ||= {};

  function mulberry32(seed = 1) {
    let state = Number(seed) >>> 0;
    return () => {
      state = (state + 0x6D2B79F5) >>> 0;
      let bits = Math.imul(state ^ state >>> 15, state | 1);
      bits ^= bits + Math.imul(bits ^ bits >>> 7, bits | 61);
      return ((bits ^ bits >>> 14) >>> 0) / 4294967296;
    };
  }

  function softmax(values) {
    if (!values.length) return [];
    let max = -Infinity;
    for (const x of values) max = Math.max(max, x);
    if (max === Infinity) {
      const winners = values.reduce((n, x) => n + (x === Infinity), 0);
      return Array.from(values, x => x === Infinity ? 1 / winners : 0);
    }
    if (max === -Infinity) return Array.from(values, () => 0);
    // 对应 model/model_minimind.py 第 131 行。统一平移分数，避免指数溢出。
    const exps = Array.from(values, x => Math.exp(x - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(x => x / sum);
  }

  function matmul(a, b) {
    // 对应 model/model_minimind.py 第 128 行：逐行与逐列相乘，再求和。
    if (!a.length || !b.length || !b[0].length ||
        a.some(row => row.length !== b.length) || b.some(row => row.length !== b[0].length)) {
      throw new RangeError('矩阵须为非空矩形，左边的列数需等于右边的行数。');
    }
    return a.map(row => {
      const out = new Array(b[0].length).fill(0);
      for (let k = 0; k < row.length; k++) {
        for (let j = 0; j < out.length; j++) out[j] += row[k] * b[k][j];
      }
      return out;
    });
  }

  function stats(values) {
    if (!values.length) return { count: 0, min: NaN, max: NaN, mean: NaN, variance: NaN, std: NaN, rms: NaN };
    let min = Infinity, max = -Infinity, mean = 0, m2 = 0, count = 0;
    for (const x of values) {
      min = Math.min(min, x);
      max = Math.max(max, x);
      const delta = x - mean;
      mean += delta / ++count;
      m2 += delta * (x - mean);
    }
    const variance = m2 / count;
    return { count, min, max, mean, variance, std: Math.sqrt(variance), rms: Math.sqrt(variance + mean * mean) };
  }

  MM.math = { softmax, matmul, mulberry32, stats };
})();
