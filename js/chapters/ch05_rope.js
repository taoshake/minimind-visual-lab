// 用坐标时钟、点积与频谱，拆解 MiniMind 的旋转位置编码和 YaRN 长上下文缩放。
(() => {
  'use strict';
  const { ui, charts, engine } = MM;
  const { el } = ui;
  const SOURCE = 'model/model_minimind.py';
  const TABLE_LENGTH = 32768;
  const TAU = 2 * Math.PI;
  const MAX_DISTANCE = 96;
  const number = new Intl.NumberFormat('zh-CN', { maximumSignificantDigits: 4 });
  const fmt = value => number.format(value);
  let cleanup;

  function installStyle() {
    if (document.getElementById('style-rope')) return;
    const style = el('style');
    style.id = 'style-rope';
    style.textContent = `
      .rope-page{display:grid;gap:20px;min-width:0}
      .rope-page>*,.rope-grid>*,.rope-frequency>*{min-width:0}
      .rope-intro{background:linear-gradient(105deg,var(--subtle),var(--panel));border-left:3px solid var(--mint)}
      .rope-intro h2{font-size:13px;color:var(--mint)}
      .rope-intro p{font-size:clamp(17px,1.8vw,24px);line-height:1.6}
      .rope-pairs{display:inline-flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:9px}
      .rope-pairs code,.rope-pair-name{font-family:var(--mono);background:var(--panel);border-radius:5px;padding:2px 8px}
      .rope-pairs b,.rope-note{color:var(--muted);font-size:13px}
      .rope-grid{display:grid;grid-template-columns:minmax(210px,.8fr) minmax(300px,1.6fr);gap:18px;margin-top:15px}
      .rope-controls,.rope-readouts{display:grid;align-content:start;gap:15px}
      .rope-controls small,.rope-note,.rope-page p.rope-note{color:var(--muted);line-height:1.6}
      .rope-controls .field{gap:2px}
      .rope-controls small{font-weight:400;font-size:12px}
      .rope-controls .actions{margin:0}
      .rope-stage,.rope-frequency,.rope-readouts>div{background:var(--panel);border:1px solid var(--border);border-radius:9px}
      .rope-stage{padding:14px 16px}
      .rope-clock-main{display:grid;grid-template-columns:minmax(125px,1fr) minmax(142px,1fr);align-items:center;gap:12px}
      .rope-clock-main svg{width:100%;max-height:205px;color:var(--mint)}
      .rope-clock-info{display:grid;justify-items:start;gap:5px}
      .rope-clock-info strong{font:600 clamp(21px,2.2vw,34px)/1.25 var(--mono);color:var(--mint)}
      .rope-clock-info small,.rope-readouts small{color:var(--muted)}
      .rope-dial-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-top:10px}
      .rope-dial-button{display:grid;justify-items:center;gap:2px;min-width:0;padding:6px;border:1px solid var(--border);border-radius:7px;background:var(--surface);color:var(--body);font-size:11px}
      .rope-dial-button svg{width:38px;height:38px;color:var(--blue)}
      .rope-dial-button[aria-pressed=true],.rope-dial-button:hover{border-color:var(--mint)}
      .rope-dial-button[aria-pressed=true] svg{color:var(--mint)}
      .rope-frequency{padding:12px;margin:10px 0}
      .rope-frequency svg{display:block;width:100%;height:auto;max-height:260px}
      .rope-frequency figcaption{display:flex;gap:18px;flex-wrap:wrap;justify-content:center;font-size:12px;color:var(--muted)}
      .rope-key{display:inline-flex;align-items:center;gap:5px}
      .rope-key::before{content:"";width:17px;border-top:3px solid var(--mint)}
      .rope-key-raw::before{border-top:3px dashed var(--violet)}
      .rope-frequency text{fill:var(--muted);font:13px var(--sans)}
      .rope-readouts{grid-template-columns:1fr 1fr;gap:10px}
      .rope-readouts>div{display:grid;padding:10px 14px;gap:3px}
      .rope-readouts strong{font:600 22px/1.2 var(--mono);color:var(--mint)}
      .rope-yarn-fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 22px;margin-top:12px}
      .rope-page .ui-toggle{margin-top:10px}
      .rope-yarn-note{margin-top:7px}
      .rope-source details{margin-top:12px}
      .rope-source details>.codeview{margin-top:8px}
      @media(max-width:980px){.rope-grid{grid-template-columns:1fr}.rope-dial-grid{gap:8px}.rope-controls{gap:10px}}
      @media(max-width:550px){.rope-yarn-fields,.rope-clock-main{grid-template-columns:1fr}.rope-dial-grid{grid-template-columns:repeat(2,1fr)}}
    `;
    document.head.append(style);
  }

  function svg(tag, attrs, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(label, onClick, classes = 'btn') {
    const node = el('button', classes, label);
    node.type = 'button';
    node.addEventListener('click', onClick);
    return node;
  }

  function slider(options, hint) {
    const field = ui.slider(options);
    field.append(el('small', '', hint));
    return field;
  }

  function setSlider(field, value, max, format = String) {
    const input = field.querySelector('input');
    if (max !== undefined) input.max = max;
    input.value = value;
    field.querySelector('output').value = format(value);
  }

  // model/model_minimind.py 第 62–73 行。只取一个位置的基础频率，再复现源码的斜坡。
  // end 是整张表的配置长度。逐次拖动不必分配 32768 行的正弦、余弦表。
  function frequencies(s) {
    const raw = engine.precomputeFreqsCis(s.dim, 1, s.base).freqs;
    const invDim = beta => s.dim * Math.log(s.original / (beta * TAU)) / (2 * Math.log(s.base));
    const low = Math.max(Math.floor(invDim(s.fast)), 0);
    const high = Math.min(Math.ceil(invDim(s.slow)), s.dim / 2 - 1);
    const enabled = s.yarn && TABLE_LENGTH / s.original > 1;
    const active = raw.map((value, i) => {
      const ramp = enabled ? Math.max(0, Math.min(1, (i - low) / Math.max(high - low, .001))) : 0;
      return value * (1 - ramp + ramp / s.factor);
    });
    return { raw, active, low, high, enabled };
  }

  function dial(detailed) {
    const graphic = svg('svg', { viewBox: '-61 -61 122 122', 'aria-hidden': 'true' });
    graphic.append(svg('circle', { r: 46, fill: 'var(--surface)', stroke: 'var(--border)' }));
    if (detailed) {
      for (let i = 0; i < 24; i++) {
        const angle = i * TAU / 24, inner = i % 6 === 0 ? 40 : 43;
        graphic.append(svg('line', { x1: inner * Math.cos(angle), y1: inner * Math.sin(angle),
          x2: 46 * Math.cos(angle), y2: 46 * Math.sin(angle), stroke: 'var(--muted)', 'stroke-width': .8 }));
      }
      graphic.append(svg('path', { d: 'M-39 0H39 M0 -39V39', stroke: 'var(--border)', fill: 'none' }));
    }
    const arc = svg('path', { stroke: 'currentColor', 'stroke-width': 3, opacity: .52, fill: 'none' });
    const arrow = svg('g', {});
    arrow.append(svg('path', { d: 'M0 0H39 M33 -3.5L40 0 33 3.5', 'stroke-linecap': 'round',
      'stroke-linejoin': 'round', stroke: 'currentColor', 'stroke-width': detailed ? 2.7 : 5, fill: 'none' }));
    graphic.append(svg('path', { d: 'M0 0H41', stroke: 'var(--violet)', 'stroke-width': 2, 'stroke-dasharray': '3 3' }),
      arc, arrow, svg('circle', { r: 3, fill: 'currentColor' }));
    return { graphic, set(angle) {
      const phase = angle % TAU;
      arrow.setAttribute('transform', 'rotate(' + (-phase * 360 / TAU) + ')');
      arc.setAttribute('d', 'M50 0 A50 50 0 ' + (phase > Math.PI ? 1 : 0) + ' 0 ' +
        (50 * Math.cos(phase)) + ' ' + (-50 * Math.sin(phase)));
    } };
  }

  function rotationPanel(s, changeParameters, changePair) {
    const section = ui.card('把词元沿着句子移动');
    section.append(el('p', '', '每个时钟从正右方出发。位置为 m 时，总转角是 m × θᵢ，也就是走过的格数乘以每格转过的角度。点下方的小钟，可以放大其中一对坐标。'));
    const grid = el('div', 'rope-grid'), controls = el('div', 'rope-controls'), stage = el('div', 'rope-stage');
    const main = dial(true), info = el('div', 'rope-clock-info'), mainRow = el('div', 'rope-clock-main');
    const pairName = el('code', 'rope-pair-name'), angleText = el('strong'), phaseText = el('small'), vector = el('small');
    const angleCalculation = el('small');
    info.append(pairName, angleText, angleCalculation, phaseText, vector);
    mainRow.append(main.graphic, info);
    const smallRow = el('div', 'rope-dial-grid');
    const smallDials = Array.from({ length: 4 }, (_, j) => {
      const clock = dial(false), name = el('span'), rate = el('small');
      const b = button('', () => changePair(indexAt(j)), 'rope-dial-button');
      b.append(clock.graphic, name, rate);
      smallRow.append(b);
      return { clock, name, rate, b };
    });
    function indexAt(j) {
      const last = s.dim / 2 - 1;
      return j === 1 ? Math.max(1, Math.round(last / 5)) : Math.round(j * last / 3);
    }
    stage.append(mainRow, smallRow);
    let timer = null;
    const position = slider({ label: '词元位置 m', min: 0, max: 256, value: s.position,
      onChange: value => { stop(); s.position = value; refresh(); } }, '向右拖动，沿句子前进。');
    const pair = slider({ label: '观察的坐标对 i', min: 0, max: s.dim / 2 - 1, value: s.pair, onChange: changePair },
      '编号从 0 开始，越靠后的时钟通常转得越慢。');
    const play = button('播放旋转', () => {
      if (timer !== null) { stop(); return; }
      if (s.position >= 256) moveTo(0);
      timer = setInterval(() => { moveTo(s.position + 1); if (s.position >= 256) stop(); }, 150);
      play.textContent = '暂停旋转';
    }, 'btn btn-primary');
    function stop() {
      if (timer !== null) clearInterval(timer);
      timer = null;
      play.textContent = '播放旋转';
    }
    function moveTo(value) { s.position = value; setSlider(position, value); refresh(); }
    const actions = el('div', 'actions');
    actions.append(play, button('前进一步', () => { stop(); moveTo(Math.min(s.position + 1, 256)); }),
      button('回到起点', () => { stop(); moveTo(0); }));
    const baseField = slider({ label: '频率底数（rope_theta）', min: 10000, max: 1000000, step: 10000, value: s.base,
      format: fmt, onChange: value => { s.base = value; changeParameters(); } }, '增大底数，比较快钟和慢钟的变化。');
    controls.append(position, pair, baseField,
      slider({ label: '每个头的维数（head_dim）', min: 8, max: 128, step: 2, value: s.dim,
        onChange: value => { s.dim = value; s.pair = Math.min(s.pair, value / 2 - 1); changeParameters(); } },
      '每增加两个坐标，就多出一个时钟。'), actions);
    grid.append(controls, stage);
    section.append(grid);
    function refresh() {
      const angle = s.position * s.freq.active[s.pair], phase = angle % TAU;
      main.set(angle);
      pairName.textContent = '坐标 ' + s.pair + ' 与 ' + (s.pair + s.dim / 2);
      angleText.textContent = (phase * 360 / TAU).toFixed(1) + '°';
      angleCalculation.textContent = s.position + ' 步 × 每步 ' + fmt(s.freq.active[s.pair]) + ' 弧度 ≈ ' + fmt(angle) + ' 弧度';
      phaseText.textContent = '已转 ' + fmt(angle / TAU) + ' 圈 · 角度按一圈折回';
      vector.textContent = '当前位置的坐标 (' + Math.cos(angle).toFixed(3) + ', ' + Math.sin(angle).toFixed(3) + ')';
      setSlider(pair, s.pair, s.dim / 2 - 1);
      setSlider(baseField, s.base, undefined, fmt);
      smallDials.forEach(({ clock, name, rate, b }, j) => {
        const i = indexAt(j);
        clock.set(s.position * s.freq.active[i]);
        name.textContent = '坐标对 ' + i;
        rate.textContent = fmt(s.freq.active[i] * 360 / TAU) + '°/格';
        b.setAttribute('aria-pressed', String(i === s.pair));
        b.setAttribute('aria-label', '放大坐标对 ' + i);
      });
    }
    return { section, refresh, stop };
  }

  // model/model_minimind.py 第 75–83、117–119 行。用引擎分别旋转 Q 和 K，再计算点积。
  function rotatedVector(freqs, position, initialPhase) {
    const half = freqs.length, dim = 2 * half;
    const input = new Float32Array(dim), cos = new Float32Array(dim), sin = new Float32Array(dim);
    const radius = 1 / Math.sqrt(half);
    for (let i = 0; i < half; i++) {
      input[i] = radius * Math.cos(initialPhase);
      input[i + half] = radius * Math.sin(initialPhase);
      const angle = Math.fround(position * freqs[i]);
      cos[i] = cos[i + half] = Math.cos(angle);
      sin[i] = sin[i + half] = Math.sin(angle);
    }
    const { Tensor } = engine;
    return engine.noGrad(() => engine.ropeApply(new Tensor(input, [1, 1, 1, dim]),
      new Tensor(cos, [1, dim]), new Tensor(sin, [1, dim])).data);
  }

  function scoreAt(s, start) {
    const q = rotatedVector(s.freq.active, start + s.distance, 0);
    const k = rotatedVector(s.freq.active, start, s.initialPhase);
    return q.reduce((sum, value, i) => sum + value * k[i], 0);
  }

  function distancePanel(s, changeParameters) {
    const section = ui.card('把两个词一起移走，匹配分数会变吗？');
    section.append(el('p', '', '查询（Query，Q）与键（Key，K）的点积就是把对应坐标相乘再相加。这里固定两根长度为 1 的示例向量，每对坐标贡献相同的权重。曲线描出 Q 在 K 后面不同距离时的点积。'));
    const grid = el('div', 'rope-grid'), controls = el('div', 'rope-controls'), right = el('div');
    const plot = charts.line([], { title: '点积随相对距离的变化', xLabel: 'Q 在 K 后面的位置数 Δ',
      yLabel: '点积', xDomain: [0, MAX_DISTANCE], yDomain: [-1, 1], height: 215 });
    const readouts = el('div', 'rope-readouts');
    function readout(label, className) {
      const box = el('div'), value = el('strong', className), positions = el('small');
      box.append(el('span', '', label), value, positions);
      readouts.append(box);
      return { value, positions };
    }
    const before = readout('平移前的点积', 'rope-score-before'), after = readout('平移后的点积', 'rope-score-after');
    const baseField = slider({ label: '调整底数，观察点积', min: 10000, max: 1000000, step: 10000, value: s.base,
      format: fmt, onChange: value => { s.base = value; changeParameters(); } }, '与上方的频率底数联动。观察哪些波峰发生了移动。');
    controls.append(
      slider({ label: '相对距离 Δ', min: 0, max: MAX_DISTANCE, value: s.distance,
        onChange: value => { s.distance = value; refresh(); } }, '拉开 Q 和 K，圆点会沿曲线移动。'),
      slider({ label: '共同平移的位置数', min: 0, max: 256, value: s.offset,
        onChange: value => { s.offset = value; refreshScores(); } }, '保持间隔，把两个词一起向后移动。'), baseField,
      ui.select({ label: '两根向量的初始方向', options: [
        { value: 'parallel', label: '每对坐标同向' }, { value: 'quarter', label: '每对坐标相差四分之一圈' }
      ], value: 'parallel', onChange: value => { s.initialPhase = value === 'parallel' ? 0 : Math.PI / 2; refresh(); } }));
    right.append(plot, readouts);
    grid.append(controls, right);
    section.append(grid, el('p', 'rope-note', '同一对时钟一起转，夹角就会保留。所有坐标对都保留夹角，它们贡献的点积之和也相同。引擎分别计算两次点积，数值舍入偶尔会影响末一位。'));
    function refreshScores() {
      for (const [view, start] of [[before, 0], [after, s.offset]]) {
        const value = scoreAt(s, start);
        view.value.textContent = (Math.abs(value) < .00005 ? 0 : value).toFixed(4);
        view.positions.textContent = 'K 在 ' + start + '，Q 在 ' + (start + s.distance);
      }
    }
    function refresh() {
      setSlider(baseField, s.base, undefined, fmt);
      const freqs = s.freq.active;
      const curve = Array.from({ length: MAX_DISTANCE + 1 }, (_, delta) =>
        freqs.reduce((sum, f) => sum + Math.cos(delta * f - s.initialPhase), 0) / freqs.length);
      plot.update([{ name: '固定内容的点积', values: curve },
        { name: '选中距离', values: [[s.distance, curve[s.distance]]] }]);
      refreshScores();
    }
    return { section, refresh, destroy: () => plot.destroy() };
  }

  // 对数纵轴能同时看清一弧度和百万分之一弧度量级的频率。
  function frequencyPlot(s) {
    const graph = svg('svg', { viewBox: '0 0 680 210', role: 'img', 'aria-label': '各坐标对每步旋转的弧度，对数纵轴' });
    const legend = el('figcaption'), rawKey = el('span', 'rope-key rope-key-raw', '缩放前'), key = el('span', 'rope-key', '当前频率');
    legend.append(key, rawKey);
    const figure = el('figure', 'rope-frequency');
    figure.append(graph, legend);
    const x = i => 65 + 585 * i / (s.dim / 2 - 1), y = f => 22 - 16.5 * Math.log10(f);
    function refresh() {
      graph.replaceChildren();
      for (const [j, label] of ['1', '10⁻²', '10⁻⁴', '10⁻⁶', '10⁻⁸'].entries()) {
        const yTick = y(10 ** (-2 * j));
        graph.append(svg('path', { d: 'M65 ' + yTick + ' H650', stroke: 'var(--border)' }),
          svg('text', { x: 53, y: yTick + 4, 'text-anchor': 'end' }, label));
      }
      const last = s.dim / 2 - 1;
      const ticks = new Set(Array.from({ length: 5 }, (_, i) => Math.round(i * last / 4)));
      for (const i of ticks) graph.append(svg('text', { x: x(i), y: 174, 'text-anchor': 'middle' }, i));
      graph.append(svg('text', { x: 357, y: 199, 'text-anchor': 'middle' }, '坐标对编号 i（从快到慢）'));
      const makeLine = (values, color, dashed) => svg('polyline', {
        points: Array.from(values, (v, i) => x(i) + ',' + y(v)).join(' '), fill: 'none', stroke: color,
        'stroke-width': 2.7, 'stroke-linejoin': 'round', 'stroke-dasharray': dashed ? '5 5' : 'none'
      });
      graph.append(makeLine(s.freq.active, 'var(--mint)', false));
      rawKey.hidden = !s.yarn;
      if (s.yarn) graph.append(makeLine(s.freq.raw, 'var(--violet)', true));
      const px = x(s.pair), py = y(s.freq.active[s.pair]);
      graph.append(svg('line', { x1: px, x2: px, y1: 15, y2: 155, stroke: 'var(--muted)', 'stroke-dasharray': '2 5' }),
        svg('circle', { cx: px, cy: py, r: 4.5, fill: 'var(--mint)', stroke: 'var(--panel)', 'stroke-width': 2 }));
    }
    return { figure, refresh };
  }

  function yarnPanel(s, changeParameters) {
    const section = ui.card('长上下文缩放（YaRN）怎样调整各个时钟？');
    section.append(el('p', '', '频率 θᵢ = 底数^(−2i/d)，表示这一对坐标每走一格会转多少弧度，2π 弧度是一圈。图中每往下一条横线，转速就降到原来的百分之一。'));
    const fields = el('div', 'rope-yarn-fields rope-controls');
    const toggle = ui.toggle({ label: '启用长上下文缩放（YaRN）', onChange: value => { s.yarn = value; changeParameters(); } });
    const knobs = [
      ['factor', '伸展倍数（factor）', 1, 32, 1, '放大倍数，让慢钟用更多位置转完一圈。'],
      ['original', '原始长度（original_max_position_embeddings）', 512, TABLE_LENGTH, 512, '决定原窗口能容纳多少位置。拖到最大，观察缩放的启用条件。'],
      ['fast', '高频边界（beta_fast）', 8, 64, 1, '在原窗口里能转这么多圈的快钟，保留原来的速度。'],
      ['slow', '低频边界（beta_slow）', 1, 8, 1, '在原窗口里转得比这个圈数还少的慢钟，使用完整的伸展倍数。']
    ];
    for (const [key, label, min, max, step, hint] of knobs) {
      fields.append(slider({ label, min, max, step, value: s[key],
        onChange: value => { s[key] = value; changeParameters(); } }, hint));
    }
    const plot = frequencyPlot(s), note = el('p', 'rope-note rope-yarn-note'), selection = el('p', 'rope-note');
    section.append(toggle, fields, note, plot.figure, selection);
    function refresh() {
      fields.hidden = !s.yarn;
      const { low, high, raw, active } = s.freq;
      if (!s.yarn) note.textContent = '位置表长 32,768。打开开关，可叠加原频率和调整后的频率。';
      else if (!s.freq.enabled) note.textContent = '位置表与原始长度都是 32,768，源码只在位置表更长时应用缩放。两条线重合。';
      else note.textContent = '位置表 32,768 超过原始长度 ' + fmt(s.original) + '。斜坡从坐标对 ' + low + ' 到 ' + high + '，过渡区按比例逐步减速。';
      selection.textContent = '坐标对 ' + s.pair + ' 原来每步转 ' + fmt(raw[s.pair]) + ' 弧度，当前每步转 ' +
        fmt(active[s.pair]) + ' 弧度，走完一圈约需 ' + fmt(TAU / active[s.pair]) + ' 个位置。' +
        (s.yarn && s.freq.enabled && s.pair < low ? '（当前选中的是高频快钟，YaRN 故意保留它的原转速；点选后方的慢钟如「坐标对 5」即可看到转速放缓。）' : '');
      plot.refresh();
    }
    return { section, refresh };
  }

  function sourcePanel() {
    const section = ui.card('对应源码', MM.codeview.create(SOURCE, { start: 80, end: 84, highlight: [81, 82, 83],
      notes: { 81: '把后半段取负移到前面，让每对坐标能在自己的平面上旋转。', 83: '键和查询都按自己的位置旋转。' } }));
    section.classList.add('rope-source');
    const details = el('details');
    details.append(el('summary', '', '展开频率与 YaRN 斜坡的计算'), MM.codeview.create(SOURCE, {
      start: 62, end: 78, highlight: [63, 69, 71, 72, 73, 76],
      notes: { 63: '按坐标对的编号分配基础转速。', 69: '用整张表的长度判断是否进入扩展区间。',
        73: '斜坡为 0 时保留原频率，为 1 时将频率除以伸展倍数。', 76: '把同一套余弦系数放到两半，使配对的坐标使用同一角度。' }
    }));
    section.append(details);
    return section;
  }

  function render(container) {
    cleanup?.();
    installStyle();
    const s = { dim: 16, base: 1000000, position: 6, pair: 1, distance: 8, offset: 32, initialPhase: 0,
      yarn: false, factor: 16, original: 2048, fast: 32, slow: 1 };
    s.freq = frequencies(s);
    const root = el('div', 'rope-page');
    const intro = ui.card('一句话理解', el('p', '', '想象每个词都带着一排快慢不同的指针。两个词隔了几步，就在对应指针之间留下多少转角。'));
    intro.classList.add('rope-intro');
    const principle = ui.card('两个坐标组成一只钟', el('p', '', '旋转位置编码（Rotary Position Embedding，RoPE）把一个注意力头里的向量从中间分成两半，同一列的两个坐标组成指针。以下面这个四维向量为例，a 和 c 一起转，b 和 d 一起转。'));
    const pairs = el('div', 'rope-pairs');
    pairs.append(el('code', '', '[ a, b | c, d ]'), el('b', '', '配成'), el('code', '', '(a, c)'), el('code', '', '(b, d)'));
    principle.append(pairs);
    const rotation = rotationPanel(s, updateAll, updatePair);
    const distance = distancePanel(s, updateAll);
    const yarn = yarnPanel(s, updateAll);
    function updateAll() { s.freq = frequencies(s); rotation.refresh(); distance.refresh(); yarn.refresh(); }
    function updatePair(value) { s.pair = value; rotation.refresh(); yarn.refresh(); }
    root.append(intro, principle, rotation.section, distance.section, yarn.section, sourcePanel(), ui.tasks([
      { question: '把位置放回 0，再前进一步，哪只钟转得最快？', answer: '编号 0 的时钟每步转 1 弧度，约 57.3°。它的频率公式中指数是 0，所以改变底数也不会改变这个速度。' },
      { question: '固定相对距离，把 Q 和 K 一起后移，再改变初始方向，会看到什么？', answer: '一起移动时两个点积读数始终吻合。把原向量改成相差四分之一圈后，整个点积曲线会变，可见内容方向也参与打分。' },
      { question: '开启 YaRN，增大伸展倍数。曲线的哪一端变化明显？', answer: '右端的慢钟通常走完整段斜坡，频率被除以伸展倍数。左端的快钟保留原速，中间的时钟逐渐过渡。' },
      { question: '把原始长度拖到 32,768，为什么两条频率曲线重合？', answer: '这时原始长度已经覆盖整张位置表。源码只在位置表长度大于原始长度时调整频率。' }
    ]), ui.next('attention', '现在可以用旋转后的查询和键计算匹配分数了。下一章会把这些分数变成注意力权重。'));
    container.append(root);
    updateAll();
    cleanup = () => { rotation.stop(); distance.destroy(); cleanup = null; };
  }

  MM.registerChapter({ id: 'rope', order: 5, group: '模型结构', title: '旋转位置编码 RoPE / YaRN',
    subtitle: '用一组快慢不同的时钟，看见两个词之间的距离。', render, destroy() { cleanup?.(); } });
})();
