// 无依赖的 Canvas 图表：曲线、柱形、热力图、向量、散点及二维箭头。
(() => {
  'use strict';
  const MM = globalThis.MM;
  const { el } = MM.ui;
  const palette = ['#6ce4c3', '#91a4fa', '#e9b982', '#ba9ada', '#76bfe0'];
  const ink = '#a7b4c5', grid = '#2b3746';
  const fmt = value => Number(value.toPrecision(4)).toLocaleString('zh-CN', { maximumSignificantDigits: 4 });

  function bounds(values, fixed) {
    if (fixed) values = fixed;
    let lo = Infinity, hi = -Infinity;
    for (const value of values) {
      if (Number.isFinite(value)) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
    }
    if (lo === Infinity) return [0, 1];
    if (lo === hi) {
      const pad = Math.abs(lo) * .1 || 1;
      return [lo - pad, hi + pad];
    }
    return [lo, hi];
  }

  function line(ctx, x, y, x2, y2, color, width = 1) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }

  function label(ctx, text, x, y, align = 'center') {
    ctx.fillStyle = ink;
    ctx.textAlign = align;
    ctx.fillText(text, x, y);
  }

  // 所有坐标均使用 CSS 像素，按屏幕密度放大画布，避免缩放时文字模糊。
  function chart(data, options, draw) {
    const figure = el('figure', 'mm-chart');
    const canvas = el('canvas');
    const legend = el('figcaption', 'chart-legend');
    const tooltip = el('output', 'chart-tooltip');
    tooltip.hidden = true;
    figure.append(canvas, legend, tooltip);
    let hitTest;
    let lastWidth = 0;

    function render() {
      const w = Math.round(figure.clientWidth || options.width || 560);
      const h = options.height || 235;
      const dpr = Math.min(globalThis.devicePixelRatio || 1, 3);
      lastWidth = w;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.height = h + 'px';
      canvas.setAttribute('aria-label', options.title || '数值图表');
      canvas.setAttribute('role', 'img');
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.font = '11px "Segoe UI", "Microsoft YaHei", sans-serif';
      legend.replaceChildren();
      tooltip.hidden = true;
      const box = { l: 56, r: Math.max(65, w - 18), t: 18, b: h - (options.xLabel ? 45 : 31) };
      hitTest = draw(ctx, box, data, options, legend);
      if (options.xLabel) label(ctx, options.xLabel, (box.l + box.r) / 2, h - 5);
      if (options.yLabel) label(ctx, options.yLabel, 4, 11, 'left');
    }

    canvas.addEventListener('pointermove', e => {
      if (!hitTest) return;
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left, y = e.clientY - rect.top;
      const text = hitTest(x, y);
      tooltip.hidden = !text;
      if (text) {
        tooltip.textContent = text;
        tooltip.style.left = Math.max(0, Math.min(x + 10, rect.width - tooltip.offsetWidth)) + 'px';
        tooltip.style.top = Math.max(0, y - tooltip.offsetHeight - 6) + 'px';
      }
    });
    canvas.addEventListener('pointerleave', () => { tooltip.hidden = true; });
    const observer = new ResizeObserver(() => {
      if (figure.clientWidth && lastWidth !== Math.round(figure.clientWidth)) render();
    });
    observer.observe(figure);
    figure.update = (newData, changes = {}) => {
      data = newData;
      options = { ...options, ...changes };
      render();
    };
    figure.destroy = () => observer.disconnect();
    render();
    return figure;
  }

  function axes(ctx, b, xd, yd, categories) {
    const x = v => b.l + (v - xd[0]) / (xd[1] - xd[0]) * (b.r - b.l);
    const y = v => b.b - (v - yd[0]) / (yd[1] - yd[0]) * (b.b - b.t);
    for (let j = 0; j <= 4; j++) {
      const v = yd[0] + (yd[1] - yd[0]) * j / 4;
      line(ctx, b.l, y(v), b.r, y(v), grid);
      label(ctx, fmt(v), b.l - 7, y(v) + 4, 'right');
    }
    if (categories) {
      const skip = Math.max(1, Math.ceil(categories.length * 40 / (b.r - b.l)));
      categories.forEach((s, i) => { if (i % skip === 0) label(ctx, s, x(i + .5), b.b + 17); });
    } else {
      for (let j = 0; j <= 4; j++) {
        const v = xd[0] + (xd[1] - xd[0]) * j / 4;
        label(ctx, fmt(v), x(v), b.b + 17);
      }
    }
    return { x, y };
  }

  function key(legend, name, color) {
    if (!name) return;
    const item = el('span');
    const swatch = el('i');
    swatch.style.backgroundColor = color;
    item.append(swatch, name);
    legend.append(item);
  }

  function seriesChart(kind, data, options) {
    return chart(data, options, (ctx, b, series, opts, legend) => {
      const groups = series.map(s => ({
        ...s, points: Array.from(s.values, (v, i) => typeof v === 'number' ? [i, v] : v)
      }));
      const all = groups.flatMap(s => s.points);
      const { x, y } = axes(ctx, b, bounds(all.map(p => p[0]), opts.xDomain), bounds(all.map(p => p[1]), opts.yDomain));
      for (const [i, s] of groups.entries()) {
        const color = s.color || palette[i % palette.length];
        key(legend, s.name, color);
        let prev;
        for (const p of s.points) {
          if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) { prev = undefined; continue; }
          if (kind === 'scatter' || s.points.length === 1) {
            ctx.beginPath();
            ctx.arc(x(p[0]), y(p[1]), 3, 0, 2 * Math.PI);
            ctx.fillStyle = color;
            ctx.fill();
          } else if (prev) line(ctx, x(prev[0]), y(prev[1]), x(p[0]), y(p[1]), color, 2);
          prev = p;
        }
      }
    });
  }

  function bars(values, options = {}) {
    return chart(values, options, (ctx, b, data, opts) => {
      const names = opts.labels || Array.from(data, (_, i) => String(i));
      const yd = bounds([0, ...data], opts.yDomain);
      const { x, y } = axes(ctx, b, [0, data.length || 1], yd, names);
      const unit = (b.r - b.l) / (data.length || 1);
      data.forEach((v, i) => {
        ctx.fillStyle = opts.colors?.[i] || (v < 0 ? palette[1] : palette[0]);
        ctx.fillRect(x(i + .14), Math.min(y(0), y(v)), unit * .72, Math.max(1, Math.abs(y(v) - y(0))));
      });
      return (px, py) => {
        const i = Math.floor((px - b.l) / unit);
        return i >= 0 && i < data.length && py >= b.t && py <= b.b ? names[i] + ' · ' + fmt(data[i]) : '';
      };
    });
  }

  function heatmap(matrix, options = {}) {
    return chart(matrix, options, (ctx, b, rows, opts) => {
      const cols = rows[0]?.length || 0;
      if (!rows.length || !cols) return;
      const cw = (b.r - b.l) / cols, ch = (b.b - b.t) / rows.length;
      const [min, max] = bounds(rows.flatMap(row => Array.from(row)), opts.domain);
      const rowNames = opts.rowLabels || rows.map((_, i) => i);
      const colNames = opts.colLabels || Array.from({ length: cols }, (_, i) => i);
      rows.forEach((row, r) => {
        row.forEach((value, c) => {
          const t = Math.max(0, Math.min(1, (value - min) / (max - min || 1)));
          ctx.fillStyle = Number.isFinite(value) ? 'rgb(' + [36 + 61*t, 47 + 178*t, 68 + 126*t].join(',') + ')' : grid;
          ctx.fillRect(b.l + c*cw, b.t + r*ch, Math.max(1, cw - 1), Math.max(1, ch - 1));
        });
        if (r % Math.ceil(15 / ch) === 0) label(ctx, rowNames[r], b.l - 6, b.t + (r + .5)*ch + 4, 'right');
      });
      colNames.forEach((name, i) => {
        if (i % Math.ceil(30 / cw) === 0) label(ctx, name, b.l + (i + .5)*cw, b.b + 16);
      });
      return (px, py) => {
        const r = Math.floor((py - b.t) / ch), c = Math.floor((px - b.l) / cw);
        return r >= 0 && c >= 0 && r < rows.length && c < cols ?
          '行 ' + rowNames[r] + ' · 列 ' + colNames[c] + ' · ' + fmt(rows[r][c]) : '';
      };
    });
  }

  function plane(arrows, options = {}) {
    return chart(arrows, options, (ctx, b, list, opts, legend) => {
      let extent = 1;
      for (const a of list) for (const v of [...(a.from || [0, 0]), ...a.to]) extent = Math.max(extent, Math.abs(v));
      extent *= 1.15;
      const half = Math.min(b.r - b.l, b.b - b.t) / 2, cx = (b.l + b.r) / 2, cy = (b.t + b.b) / 2;
      const square = { l: cx-half, r: cx+half, t: cy-half, b: cy+half };
      const domain = opts.domain || [-extent, extent];
      const { x, y } = axes(ctx, square, domain, domain);
      line(ctx, square.l, y(0), square.r, y(0), ink);
      line(ctx, x(0), square.t, x(0), square.b, ink);
      list.forEach((a, i) => {
        const [x0, y0] = a.from || [0, 0], [x1, y1] = a.to;
        const color = a.color || palette[i % palette.length];
        key(legend, a.label, color);
        line(ctx, x(x0), y(y0), x(x1), y(y1), color, 2);
        if (x0 === x1 && y0 === y1) return;
        const angle = Math.atan2(y(y1) - y(y0), x(x1) - x(x0));
        for (const d of [-.5, .5]) line(ctx, x(x1), y(y1), x(x1) - 8*Math.cos(angle+d), y(y1) - 8*Math.sin(angle+d), color, 2);
      });
    });
  }

  MM.charts = {
    line: (series, opts = {}) => seriesChart('line', series, opts),
    scatter: (series, opts = {}) => seriesChart('scatter', series, opts),
    bar: bars, vector: bars, heatmap, plane
  };
})();
