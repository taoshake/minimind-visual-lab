// 用八维向量演示 MiniMind 的均方根归一化、逐维权重和层归一化对照。
(() => {
  'use strict';
  const { ui, engine } = globalThis.MM;
  const { el } = ui;
  const example = [-1, 2, -0.5, 1, 0.5, 1.5, -1, 1.5];
  const dimension = example.length;
  const indices = Array.from(example.keys());
  const presets = [
    ['初始输入', example],
    ['示例放大两倍', example.map(v => v * 2)],
    ['示例每维加 2', example.map(v => v + 2)],
    ['八维都取 2', example.map(() => 2)],
    ['微弱输入', [-0.01, 0.02, 0, 0.01, 0, 0.02, -0.01, 0.01]]
  ];

  function installStyle() {
    if (document.getElementById('style-rmsnorm')) return;
    const style = el('style');
    style.id = 'style-rmsnorm';
    style.textContent = `
      .rmsnorm-intro { border-left: 3px solid var(--mint); }
      .rmsnorm-intro p { font-size: clamp(17px,1.45vw,23px); line-height: 1.6; }
      .rmsnorm-steps { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); margin: 0; }
      .rmsnorm-step { padding: 2px 16px; border-left: 1px solid var(--border); }
      .rmsnorm-step:first-child { border-left: 0; padding-left: 0; }
      .rmsnorm-step dt { color: var(--mint); font-weight: 650; }
      .rmsnorm-step dd { margin: 4px 0 0; color: var(--body); font-size: 13px; }
      .rmsnorm-experiment { container-type: inline-size; }
      .rmsnorm-presets, .rmsnorm-modes, .rmsnorm-sources { display: flex; flex-wrap: wrap; gap: 6px; }
      .rmsnorm-presets { align-items: center; margin: 12px 0 16px; }
      .rmsnorm-presets > span { font-size: 12px; color: var(--muted); margin-right: 4px; }
      .rmsnorm-choice { padding: 5px 10px; border: 1px solid var(--border); border-radius: 6px; color: var(--body); background: var(--panel); font: inherit; font-size: 12px; cursor: pointer; }
      .rmsnorm-choice:hover { border-color: var(--mint); }
      .rmsnorm-choice[aria-pressed="true"] { color: var(--mint); border-color: var(--mint); background: color-mix(in srgb,var(--mint) 9%,var(--panel)); }
      .rmsnorm-desk { display: grid; grid-template-columns: minmax(210px,.78fr) minmax(0,1.72fr); gap: 15px; align-items: start; }
      .rmsnorm-controls, .rmsnorm-display { border: 1px solid var(--border); background: var(--panel); border-radius: 10px; min-width: 0; padding: 14px; }
      .rmsnorm-controls h3 { font-size: 15px; margin-bottom: 8px; }
      .rmsnorm-controls p, .rmsnorm-display p { font-size: 12px; }
      .rmsnorm-controls .rmsnorm-help { color: var(--muted); margin: 8px 0 10px; }
      .rmsnorm-fields { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 9px 12px; }
      .rmsnorm-fields .field { min-width: 0; }
      .rmsnorm-fields .field-head { font-size: 12px; gap: 3px; }
      .rmsnorm-fields input[type=range] { margin: 1px 0; }
      .rmsnorm-epsilon { margin-top: 16px; border-top: 1px solid var(--border); padding-top: 12px; }
      .rmsnorm-metrics { margin: 0; display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 6px; }
      .rmsnorm-metrics > div { padding: 6px 10px; border-left: 2px solid var(--border); }
      .rmsnorm-metrics dt, .rmsnorm-scale { color: var(--muted); font-size: 12px; }
      .rmsnorm-metrics dd { margin: 0; font: 600 clamp(17px,1.35vw,22px)/1.6 var(--mono); color: var(--mint); }
      .rmsnorm-scale { margin: 8px 0; }
      .rmsnorm-dimensions, .rmsnorm-bars { display: grid; grid-template-columns: repeat(8,minmax(0,1fr)); gap: 2px; }
      .rmsnorm-dimensions .rmsnorm-choice { padding: 2px 0; }
      .rmsnorm-strip { --rmsnorm-ink: var(--blue); margin: 8px 0 0; }
      .rmsnorm-strip:nth-of-type(2) { --rmsnorm-ink: var(--mint); }
      .rmsnorm-strip:nth-of-type(3) { --rmsnorm-ink: var(--violet); }
      .rmsnorm-strip:nth-of-type(4) { --rmsnorm-ink: var(--amber); }
      .rmsnorm-strip figcaption { color: var(--rmsnorm-ink); font-size: 12px; font-weight: 620; }
      .rmsnorm-cell { min-width: 0; padding-top: 3px; text-align: center; border-radius: 4px; }
      .rmsnorm-cell.rmsnorm-selected { background: color-mix(in srgb,var(--rmsnorm-ink) 10%,var(--panel)); }
      .rmsnorm-cell output { display: block; color: var(--body); font: 11px/1.6 var(--mono); }
      .rmsnorm-track { width: 100%; height: 38px; display: block; }
      .rmsnorm-track line { stroke: var(--border); vector-effect: non-scaling-stroke; }
      .rmsnorm-track rect { fill: var(--rmsnorm-ink); }
      .rmsnorm-calculation { margin: 12px 0 0; padding-top: 8px; border-top: 1px solid var(--border); }
      .rmsnorm-calculation b { color: var(--violet); font-family: var(--mono); }
      .rmsnorm-display .rmsnorm-comparison { margin-top: 5px; color: var(--muted); }
      .rmsnorm-sources { margin: 12px 0; }
      .rmsnorm-source-note { font-size: 14px; margin-bottom: 12px; }
      @container (max-width: 680px) {
        .rmsnorm-desk { grid-template-columns: 1fr; }
        .rmsnorm-fields { grid-template-columns: repeat(4,minmax(0,1fr)); }
      }
      @media (max-width: 650px) {
        .rmsnorm-steps { grid-template-columns: 1fr; gap: 10px; }
        .rmsnorm-step, .rmsnorm-step:first-child { border: 0; padding: 0; }
        .rmsnorm-metrics > div { padding: 4px; }
        .rmsnorm-fields { grid-template-columns: repeat(2,minmax(0,1fr)); }
        .rmsnorm-display { padding: 8px; }
      }
    `;
    document.head.append(style);
  }

  function choice(label, action) {
    const button = el('button', 'rmsnorm-choice', label);
    button.type = 'button';
    button.addEventListener('click', action);
    return button;
  }

  function format(value) {
    if (Math.abs(value) < 1e-12) return '0';
    return String(Number(value.toPrecision(3)));
  }

  function principle() {
    const steps = el('dl', 'rmsnorm-steps');
    for (const [name, description] of [
      ['测出整体强度', '对一个词元（Token）的八个数分别平方、取平均、再开方，得到均方根（Root Mean Square，简称 RMS）。负数也会贡献强度。'],
      ['用同一把尺子量', '先在平方的平均值上加一个很小的稳定项 ε，再开方。把每一维都除以这个数，原有的正负号和各维之间的比例得以保留。'],
      ['逐维调节音量', '每一维再乘自己的权重（weight）。权重起初都是 1，训练可以学会放大、收小甚至反转某一维。']
    ]) {
      const step = el('div', 'rmsnorm-step');
      step.append(el('dt', '', name), el('dd', '', description));
      steps.append(step);
    }
    return ui.card('一行向量怎样调好尺度', steps);
  }

  function chartPart(tag, attributes) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
  }

  function results() {
    const display = el('div', 'rmsnorm-display');
    const metrics = el('dl', 'rmsnorm-metrics');
    const readings = ['输入均值', '输入均方根 RMS', '实际除数'].map(name => {
      const item = el('div');
      const reading = el('dd');
      item.append(el('dt', '', name), reading);
      metrics.append(item);
      return reading;
    });
    const scale = el('p', 'rmsnorm-scale');
    const dimensions = el('div', 'rmsnorm-dimensions');
    display.append(metrics, scale, dimensions);
    const strips = ['原始输入', '除以同一尺度后 · RMSNorm', '再乘各维权重后 · 最终输出', '层归一化（LayerNorm）对照 · 乘权重前'].map(title => {
      const figure = el('figure', 'rmsnorm-strip');
      const bars = el('div', 'rmsnorm-bars');
      const cells = indices.map(i => {
        const cell = el('div', 'rmsnorm-cell');
        const track = chartPart('svg', { class: 'rmsnorm-track', viewBox: '0 0 100 100', preserveAspectRatio: 'none', 'aria-hidden': 'true' });
        const bar = chartPart('rect', { x: 27, width: 46, rx: 2 });
        const value = el('output');
        value.setAttribute('aria-label', '第 ' + (i + 1) + ' 维');
        track.append(chartPart('line', { x1: 0, x2: 100, y1: 50, y2: 50 }), bar);
        cell.append(track, value);
        bars.append(cell);
        return { cell, bar, value };
      });
      figure.append(el('figcaption', '', title), bars);
      display.append(figure);
      return cells;
    });
    const calculation = el('p', 'rmsnorm-calculation');
    display.append(calculation, el('p', 'rmsnorm-comparison', '比较第二行与第四行。层归一化先求每一维与均值的差，再用这些差的平方平均值加 ε、开方作除数。'));
    return { display, readings, scale, dimensions, strips, calculation };
  }

  // model/model_minimind.py:54–60，权重全 1 时可取出逐维乘权重之前的中间值。
  function evaluate(input, weights, eps) {
    const x = new engine.Tensor(input);
    const ones = new engine.Tensor(new Float32Array(dimension).fill(1));
    const mean = x.data.reduce((total, v) => total + v, 0) / dimension;
    const squares = x.data.reduce((total, v) => total + v * v, 0) / dimension;
    const centered = new engine.Tensor(x.data.map(v => v - mean));
    // 对中心化的向量做相同的尺度调整，就是 LayerNorm 逐维乘权重和加偏置之前的结果。
    return {
      mean, rms: Math.sqrt(squares), divisor: Math.sqrt(squares + eps),
      rows: [x.data, engine.rmsnorm(x, ones, eps).data,
        engine.rmsnorm(x, new engine.Tensor(weights), eps).data, engine.rmsnorm(centered, ones, eps).data]
    };
  }

  function experiment() {
    const panel = ui.card('动手调一行八维向量');
    panel.classList.add('rmsnorm-experiment');
    const presetsBar = el('div', 'rmsnorm-presets');
    presetsBar.append(el('span', '', '切换输入'));
    const desk = el('div', 'rmsnorm-desk');
    const controls = el('div', 'rmsnorm-controls');
    const modes = el('div', 'rmsnorm-modes');
    const fields = el('div', 'rmsnorm-fields');
    const help = el('p', 'rmsnorm-help');
    const epsilon = el('div', 'rmsnorm-epsilon');
    const view = results();
    let input = example.slice(), eps = 1e-6, selected = 1, editingWeights = false;
    const weights = example.map(() => 1);

    function update() {
      const { mean, rms, divisor, rows } = evaluate(input, weights, eps);
      [mean, rms, divisor].forEach((v, i) => { view.readings[i].textContent = format(v); });
      const extent = Math.max(1, Math.ceil(Math.max(...rows.flatMap(row => Array.from(row, Math.abs)))));
      view.scale.textContent = '四行共用 ±' + extent + ' 的刻度，从中线向上为正、向下为负。点维度看计算。';
      rows.forEach((row, stage) => row.forEach((v, i) => {
        const { cell, bar, value } = view.strips[stage][i];
        cell.classList.toggle('rmsnorm-selected', i === selected);
        const height = Math.abs(v) / extent * 50;
        bar.setAttribute('height', height);
        bar.setAttribute('y', v >= 0 ? 50 - height : 50);
        value.textContent = format(v);
        value.title = String(v);
      }));
      view.calculation.replaceChildren('第 ' + (selected + 1) + ' 维的输入 ÷ 实际除数 × 权重 ≈ 输出　',
        el('b', '', [format(input[selected]), '÷', format(divisor), '×', format(weights[selected]), '≈', format(rows[2][selected])].join(' ')));
      dimensionButtons.forEach((btn, i) => btn.setAttribute('aria-pressed', String(i === selected)));
      presetButtons.forEach((btn, i) => btn.setAttribute('aria-pressed', String(input.every((v, j) => v === presets[i][1][j]))));
    }

    function showFields() {
      const values = editingWeights ? weights : input;
      const name = editingWeights ? '权重' : '输入';
      help.textContent = editingWeights ? '拖动一维权重，观察第三行。权重取 0 时，这一维输出为 0。' : '拖动一维输入，看共用的除数和其他维的输出怎样变化。';
      fields.replaceChildren(...values.map((value, i) => ui.slider({
        label: name + '第 ' + (i + 1) + ' 维', min: editingWeights ? -2 : -6, max: editingWeights ? 2 : 6,
        step: editingWeights ? 0.1 : 0.01, value, format, onChange(v) {
          values[i] = v;
          selected = i;
          update();
        }
      })));
      modeButtons.forEach((btn, i) => btn.setAttribute('aria-pressed', String(i === Number(editingWeights))));
    }

    const dimensionButtons = indices.map(i => choice('维 ' + (i + 1), () => { selected = i; update(); }));
    view.dimensions.append(...dimensionButtons);
    const modeButtons = ['编辑输入', '编辑权重'].map((label, i) => choice(label, () => {
      editingWeights = Boolean(i);
      showFields();
    }));
    modes.append(...modeButtons);
    const presetButtons = presets.map(([label, values]) => choice(label, () => {
      input = values.slice();
      editingWeights = false;
      showFields();
      update();
    }));
    presetsBar.append(...presetButtons);
    epsilon.append(ui.slider({
      label: '稳定项 ε', min: -9, max: 0, value: -6, format: n => (10 ** n).toFixed(-n),
      onChange(n) { eps = 10 ** n; update(); }
    }), el('p', 'rmsnorm-help', '每向右一格，ε 增大十倍。试选“微弱输入”，看除数如何影响输出。模型默认取百万分之一。'));
    controls.append(el('h3', '', '调整分量'), modes, help, fields, epsilon);
    desk.append(controls, view.display);
    panel.append(presetsBar, desk);
    showFields();
    update();
    return panel;
  }

  function sources() {
    const panel = ui.card('对应源码');
    const buttons = el('div', 'rmsnorm-sources');
    const explanation = el('p', 'rmsnorm-source-note');
    const code = el('div');
    const excerpts = [
      ['计算与权重', 'RMSNorm 沿最后一维计算。一个词元的各个分量共用同一个除数，每个分量各有一个权重。', 50, 60,
        { 54: '每个权重从 1 开始。', 57: '平方、平均，加上 ε，再乘平方根的倒数。', 60: '先用 32 位浮点数归一化，逐维乘权重后再转回输入类型。' }],
      ['层内两条分支', '注意力入口用 input_layernorm，前馈网络入口用 post_attention_layernorm。两次都是先归一化，再交给分支处理。原信号沿另一条路直接相加，这条路叫残差连接（Residual Connection）。', 185, 199,
        { 194: '把归一化的信号送入注意力。', 197: '把注意力的结果加回原输入。', 198: '将更新后的信号归一化，送入前馈网络，再加回。' }],
      ['注意力头内', '注意力把每个位置投影为查询（Query，Q）、键（Key，K）和值（Value，V）。q_norm 和 k_norm 分别作用于每个头内的 Q 和 K，然后才注入位置信息。V 直接沿用投影值。', 112, 119,
        { 117: 'Q 和 K 各自按头内的分量归一化。', 119: '接下来用旋转位置编码写入位置信息。' }],
      ['模型出口', '经过最后一层，模型对每个词元的整行表示再做一次最终归一化（norm），才把它交给输出头给候选词元打分。', 232, 237,
        { 235: '用最终归一化处理经过所有层的信号。' }]
    ];
    function select(i) {
      const [, description, start, end, notes] = excerpts[i];
      explanation.textContent = description;
      code.replaceChildren(MM.codeview.create('model/model_minimind.py', {
        start, end, highlight: Object.keys(notes).map(Number), notes
      }));
      choices.forEach((btn, j) => btn.setAttribute('aria-pressed', String(i === j)));
    }
    const choices = excerpts.map(([label], i) => choice(label, () => select(i)));
    buttons.append(...choices);
    panel.append(el('p', '', 'MiniMind 在注意力与前馈网络的入口都先归一化，这种安排叫前置归一化（Pre-Norm）。点下面的位置，可以沿着信号找到具体代码。'), buttons, explanation, code);
    select(0);
    return panel;
  }

  MM.registerChapter({
    id: 'rmsnorm', order: 4, group: '模型结构', title: '归一化 RMSNorm',
    subtitle: '改变一维输入，看看其他七维为什么也会跟着变化。',
    render(container) {
      installStyle();
      const intro = ui.card('一句话理解', el('p', '', '均方根归一化（RMSNorm）像调音台的总音量旋钮，先按整体强弱一起调，再用八个小旋钮分别调各路声音。'));
      intro.classList.add('rmsnorm-intro');
      container.append(intro, principle(), experiment(), sources(), ui.tasks([
        { question: '从“初始输入”切到“示例放大两倍”，第二行会怎样？', answer: '在默认 ε 下，输入和实际除数几乎同时翻倍，两者相除后各维几乎回到原值。输入的整体强度变了，各维的比例保留下来。' },
        { question: '切换“初始输入”和“示例每维加 2”，哪一行能抵消整体平移？', answer: '层归一化先减掉八维的平均值。每维加 2，平均值也加 2，相减就会抵消。均方根归一化直接从原值算强度，第二行会随平移改变。选“八维都取 2”时，第四行全为 0。' },
        { question: '在“初始输入”上把第 2 维权重调到 −1，哪几根柱子会翻转？', answer: '第 2 维的输入与实际除数保持原值。第三行中，只有第 2 维被乘以 −1，柱子翻到中线下方。其余维仍用各自的权重。' },
        { question: '切到“微弱输入”，把 ε 向右拖到 1，为什么第二行几乎贴着中线？', answer: '这些输入的平方本来就很小，加上 1 再开方，除数就接近 1，原来很小的数除完依然很小。即使八维都取 0，正的 ε 也能让分母大于 0。' }
      ]), ui.next('rope', '现在每个位置都有了尺度稳定的表示。下一章看模型怎样让相同的向量在不同位置转过不同角度。'));
    },
    destroy() {}
  });
})();
