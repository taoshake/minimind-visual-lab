// 第七章：逐通道查看 SwiGLU 的两条支路、激活曲线，以及改变前馈层宽度的代价。
(() => {
  'use strict';
  const {el, card, slider, select, toggle, metric, link} = MM.ui;
  const path = 'model/model_minimind.py';
  const signed = n => (n > 0 ? '+' : '') + Number(n.toPrecision(3)).toString();
  const count = n => n.toLocaleString('zh-CN');
  let dispose = () => {};

  function styles() {
    if (document.getElementById('style-ffn')) return;
    const style = el('style');
    style.id = 'style-ffn';
    style.textContent = `
      .ffn-hero {background:linear-gradient(115deg,var(--subtle),var(--panel));border-left:3px solid var(--mint)}
      .ffn-hero > h2 {color:var(--mint);font-size:.84rem}
      .ffn-hero > p {font-size:clamp(17px,1.6vw,24px);color:var(--text);line-height:1.6}
      .ffn-flow {display:flex;align-items:center;gap:clamp(6px,1.4vw,22px);margin:16px 0;flex-wrap:wrap}
      .ffn-node,.ffn-rack,.ffn-detail,.ffn-bound {background:var(--panel);border:1px solid var(--border);border-radius:9px}
      .ffn-node {padding:8px 12px;line-height:1.5;color:var(--body)}
      .ffn-node small,.ffn-node b {display:block}.ffn-node small {color:var(--muted);font:11px var(--mono)}
      .ffn-branches {display:grid;gap:5px}.ffn-branches .ffn-node:first-child {border-left:3px solid var(--violet)}
      .ffn-branches .ffn-node:last-child {border-left:3px solid var(--blue)}
      .ffn-arrow {color:var(--muted);font-size:20px}
      .ffn-controls,.ffn-metrics,.ffn-dims,.ffn-sliders {display:grid;gap:12px}
      .ffn-controls {grid-template-columns:minmax(190px,1fr) minmax(210px,2fr);align-items:end;margin:15px 0}
      .ffn-sliders,.ffn-dims {grid-template-columns:repeat(auto-fit,minmax(114px,1fr))}
      .ffn-sliders {padding:12px 15px;background:var(--panel);border-radius:9px;margin-top:5px}
      .ffn-meta,.ffn-page,.ffn-functions {display:flex;align-items:center;gap:8px 16px;flex-wrap:wrap}
      .ffn-meta {font-size:13px;color:var(--muted)}.ffn-page {justify-content:space-between;margin:17px 0 7px}
      .ffn-page > div {display:flex;align-items:center;gap:7px}.ffn-page button {min-height:29px;padding:3px 10px}
      .ffn-caption {font-size:12px;color:var(--muted);line-height:1.55}
      .ffn-rack {overflow-x:auto}.ffn-rack table {border-collapse:collapse;width:100%;min-width:425px;font-variant-numeric:tabular-nums}
      .ffn-rack th {text-align:left;font-size:12px;padding:8px;color:var(--muted);font-weight:500}
      .ffn-rack th small {display:block;font:10px var(--mono)}.ffn-rack td {padding:4px 8px;border-top:1px solid var(--line-soft)}
      .ffn-rack tr[aria-current=true] {background:var(--subtle)}.ffn-pick {border:1px solid transparent;background:transparent;color:var(--body);padding:3px 9px;border-radius:5px;font:13px var(--mono)}
      .ffn-pick[aria-pressed=true] {background:var(--panel);color:var(--mint);border-color:var(--mint)}
      .ffn-cell {display:grid;grid-template-columns:minmax(24px,1fr) auto;align-items:center;gap:6px}
      .ffn-value {text-align:right;font:12px var(--mono);color:var(--text);min-width:4em}
      .ffn-track {display:block;position:relative;background:var(--bg);height:10px;border-radius:2px;min-width:22px}
      .ffn-track::after {content:'';position:absolute;top:-2px;bottom:-2px;left:50%;border-left:1px solid var(--muted);opacity:.55}
      .ffn-track i {position:absolute;top:2px;bottom:2px;border-radius:2px;background:var(--mint)}
      .ffn-rack td:nth-child(2) i {background:var(--violet)}.ffn-rack td:nth-child(3) i {background:var(--pink)}
      .ffn-rack td:nth-child(4) i {background:var(--blue)}
      .ffn-detail {display:grid;gap:6px;margin:10px 0 14px;padding:12px 15px;border-left:3px solid var(--mint)}
      .ffn-detail strong {font:600 15px var(--mono);color:var(--mint)}
      .ffn-dims {margin:7px 0 9px}.ffn-dim {padding:9px;border-top:2px solid var(--border);background:var(--panel)}
      .ffn-dim > small {font-size:11px;color:var(--muted)}.ffn-dim .ffn-cell {margin-top:5px}
      .ffn-functions {margin:15px 0 10px}.ffn-options {border-bottom:2px solid var(--border);padding:6px 0;display:flex;align-items:center;gap:7px}
      .ffn-curve-plot .chart-legend {display:none}
      .ffn-options output {font:12px var(--mono);color:var(--text)}
      .ffn-metrics {grid-template-columns:repeat(auto-fit,minmax(155px,1fr));margin-top:12px}
      .ffn-bound {padding:12px 15px;margin-top:12px}
      .ffn-segment {height:8px;border-radius:5px;overflow:hidden;background:var(--amber);margin:7px 0}
      .ffn-segment i {display:block;height:100%;background:var(--mint)}
      .ffn-bound-foot {display:flex;justify-content:space-between;color:var(--muted);font:12px var(--mono)}
      .ffn-source > section + section {margin-top:12px}
      @media(max-width:850px){.ffn-controls{grid-template-columns:1fr}.ffn-arrow{font-size:15px}.ffn-node{padding:5px 8px}}
    `;
    document.head.append(style);
  }

  function principle() {
    const node = (name, code) => {
      const box = el('div', 'ffn-node');
      box.append(el('b', '', name), el('small', '', code));
      return box;
    };
    const branches = el('div', 'ffn-branches');
    branches.append(node('门支路 · 算出每路的倍率', 'gate_proj → SiLU'), node('内容支路 · 提取每路的线索', 'up_proj'));
    const flow = el('div', 'ffn-flow');
    const arrow = () => el('span', 'ffn-arrow', '→');
    flow.append(node('同一份输入', 'x'), arrow(), branches, arrow(), node('逐通道相乘', '×'), arrow(), node('合回原宽度', 'down_proj'));
    return card('一个词元，分成两路',
      el('p', '', '注意力已经把前文的信息带到当前词元。前馈网络（Feed-Forward Network，FFN）逐个处理这些词元，同一层的每个位置共用三套权重。'),
      flow, el('p', '', 'SwiGLU 是一种门控结构。每个通道都拿自己的内容乘以自己的门值。门值接近零时，线索变弱。门值大于一时，线索会放大。'));
  }

  // 可手算的固定教学权重。计算调用引擎的 FeedForward，三个矩阵均按 [输出维, 输入维] 存放。
  function teachingModule() {
    const ffn = new MM.engine.FeedForward({
      hidden_size: 4, intermediate_size: 6, num_attention_heads: 1, num_key_value_heads: 1
    }, 6, MM.engine.seededRng(7));
    ffn.gate_proj.weight.data.set([1,0,0,0, -1,0,0,0, 0,0,1,0, 0,0,0,1, .5,0,.5,0, 0,.5,0,-.5]);
    ffn.up_proj.weight.data.set([0,1,0,0, 0,1,0,0, 0,0,0,1, 0,0,1,0, 0,.5,0,.5, .5,0,-.5,0]);
    ffn.down_proj.weight.data.set([1,.25,0,0,.5,0, -.5,.5,1,0,0,0, 0,1,0,.5,0,.25, .5,0,.5,0,1,1]);
    return ffn;
  }

  function bar(value, limit) {
    const track = el('span', 'ffn-track'), fill = el('i');
    const width = Math.min(50, 50 * Math.abs(value) / (limit || 1));
    fill.style.left = (value < 0 ? 50 - width : 50) + '%';
    fill.style.width = width + '%';
    track.append(fill);
    const cell = el('span', 'ffn-cell');
    cell.append(track, el('span', 'ffn-value', signed(value)));
    return cell;
  }

  function vector(values, label, limit) {
    const row = el('div', 'ffn-dims');
    Array.from(values.slice(0, 4)).forEach((value, i) => {
      const dim = el('div', 'ffn-dim');
      dim.append(el('small', '', label + '第 ' + (i + 1) + ' 维'), bar(value, limit));
      row.append(dim);
    });
    return row;
  }

  function channelLab() {
    const panel = card('拨动输入，看哪一路通过');
    const fixed = teachingModule();
    const input = [-3, 2, 1, -.5];
    let entry = MM.lab.get(), mode = 'example', picked = 0, page = 0, muted = false;
    const sharedModule = () => {
      const layer = entry?.model.model.layers[0].mlp;
      return layer?.experts ? layer.experts[0] : layer;
    };
    const activeModule = () => mode === 'model' && sharedModule() ? sharedModule() : fixed;
    const modelLabel = el('span');
    const modelMeta = el('div', 'ffn-meta');
    modelMeta.append(modelLabel, link('trainlab', '打开训练实验室'));
    const source = select({label: '选择投影权重', value: mode, options: [
      {value: 'example', label: '手算示例 · 4 → 6 → 4'}, {value: 'model', label: '当前模型 · 第一层'}
    ], onChange: value => { mode = value; page = picked = 0; configure(); }});
    const controls = el('div', 'ffn-controls');
    controls.append(source, modelMeta);
    const prompt = el('p'), sliders = el('div', 'ffn-sliders'), inputBars = el('div');
    const pager = el('div', 'ffn-page'), pageActions = el('div'), pageLabel = el('span', 'ffn-caption');
    const prev = el('button', 'btn', '上一组'), next = el('button', 'btn', '下一组');
    pageActions.append(prev, pageLabel, next);
    pager.append(el('h3', '', '两条支路逐通道相乘'), pageActions);
    const rack = el('div', 'ffn-rack'), table = el('table'), head = el('thead'), titles = el('tr');
    for (const [name, code] of [['通道',''],['门的原始分','gate_proj'],['门的倍率','SiLU'],['内容','up_proj'],['相乘后','SiLU × 内容']]) {
      const th = el('th', '', name);
      th.scope = 'col';
      if (code) th.append(el('small', '', code));
      titles.append(th);
    }
    const body = el('tbody');
    head.append(titles); table.append(head, body); rack.append(table);
    const detail = el('div', 'ffn-detail'), equation = el('strong'), effect = el('span', 'ffn-caption');
    const mute = toggle({label: '暂时关掉选中通道，观察输出', onChange: checked => { muted = checked; update(); }});
    detail.append(equation, mute, effect);
    const outputBars = el('div'), caption = el('p', 'ffn-caption');
    panel.append(controls, prompt, sliders, inputBars, pager, rack, el('p', 'ffn-caption', '点通道编号查看乘法。每格中线是零，左右分别表示负值与正值。本页四列共用同一刻度。'),
      detail, el('h3', '', '降维后的输出'), outputBars, caption);

    function configure() {
      const ffn = activeModule();
      const hidden = ffn.gate_proj.weight.shape[1];
      modelLabel.textContent = entry ? '实验室模型 · ' + (entry.trained ? '训练了 ' + count(entry.steps) + ' 步' : '随机初始化') : '实验室模型暂不可用';
      prompt.textContent = ffn === fixed ?
        '通道 1、2 的内容都取自输入第 2 维，两道门的原始分符号相反。把输入第 1 维从 −3 拉到 3，观察哪一路变弱、哪一路放大。' :
        '使用当前模型第一层' + (entry.config.use_moe ? '第一个专家的前馈权重' : '的前馈权重') + '。给一个词元设置前 ' + Math.min(4, hidden) + ' 维输入，其余输入均取零。';
      sliders.replaceChildren(...input.slice(0, hidden).map((v, i) => slider({
        label: '输入第 ' + (i + 1) + ' 维', min: -4, max: 4, step: .1, value: v, format: signed,
        onChange: n => { input[i] = n; update(); }
      })));
      update();
    }

    function turnPage(delta) { page += delta; picked = page * 6; update(); }
    prev.addEventListener('click', () => { if (!prev.disabled) turnPage(-1); });
    next.addEventListener('click', () => { if (!next.disabled) turnPage(1); });

    function update() {
      const ffn = activeModule(), [inner, hidden] = ffn.gate_proj.weight.shape;
      const x = new Float32Array(hidden);
      x.set(input.slice(0, hidden));
      const trace = {};
      MM.engine.noGrad(() => ffn.forward(new MM.engine.Tensor(x, [1, hidden]), {trace}));
      const start = page * 6, end = Math.min(inner, start + 6);
      const stages = [trace.gate.data, trace.gateActivation.data, trace.up.data, trace.product.data];
      const peak = Math.max(...stages.flatMap(v => Array.from(v.slice(start, end), Math.abs)));
      inputBars.replaceChildren(vector(x, '输入', 4));
      prev.disabled = start === 0; next.disabled = end === inner;
      pageActions.hidden = inner <= 6;
      pageLabel.textContent = (start + 1) + '–' + end + ' / ' + inner;
      const rows = [];
      for (let i = start; i < end; i++) {
        const row = el('tr'), index = el('td'), pick = el('button', 'ffn-pick', String(i + 1));
        pick.setAttribute('aria-label', '追踪通道 ' + (i + 1));
        pick.setAttribute('aria-pressed', String(i === picked));
        row.setAttribute('aria-current', String(i === picked));
        pick.addEventListener('click', () => {
          picked = i; update();
          body.rows?.[i - start]?.cells[0]?.firstElementChild?.focus();
        });
        index.append(pick); row.append(index);
        for (const values of stages) {
          const cell = el('td');
          cell.append(bar(values[i], peak)); row.append(cell);
        }
        rows.push(row);
      }
      body.replaceChildren(...rows);
      const [gate, factor, up, product] = stages.map(v => v[picked]);
      equation.textContent = '通道 ' + (picked + 1) + '　SiLU(' + signed(gate) + ') × ' + signed(up) + ' ≈ ' + signed(factor) + ' × ' + signed(up) + ' ≈ ' + signed(product);
      // model/model_minimind.py 第 140–146 行：down_proj 将各通道的乘积线性组合。
      const baseline = trace.output.data, weight = ffn.down_proj.weight.data[picked];
      let output = baseline;
      if (muted) {
        const ablated = trace.product.data.slice();
        ablated[picked] = 0;
        output = MM.engine.noGrad(() => ffn.down_proj.forward(new MM.engine.Tensor(ablated, [1, inner]))).data;
      }
      effect.textContent = '降维时，这一路对输出第 1 维的贡献为 ' + signed(product) + ' × 权重 ' + signed(weight) + ' ≈ ' + signed(product * weight) + '。' +
        (muted ? '关掉这一路后，第 1 维由 ' + signed(baseline[0]) + ' 变为 ' + signed(output[0]) + '。' : '关掉它，就可以量出这项贡献。');
      const limit = Math.max(...Array.from(baseline.slice(0, 4), Math.abs), ...Array.from(output.slice(0, 4), Math.abs));
      outputBars.replaceChildren(vector(output, '输出', limit));
      caption.textContent = '完整计算了 ' + inner + ' 条中间通道，输出共 ' + hidden + ' 维' + (hidden > 4 ? '，图中展示前 4 维' : '') + '。模型随后会把这个结果加回原来的词元向量。';
    }
    configure();
    const unsubscribe = MM.lab.onChange(fresh => { entry = fresh; page = picked = 0; configure(); });
    return {panel, unsubscribe};
  }

  // 仅用于曲线对照。GELU = x·Φ(x)，此处用误差函数数值近似，误差远小于图中一像素。
  function gelu(x) {
    const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + .3275911 * z);
    const polynomial = (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - .284496736)*t + .254829592)*t;
    return x * (1 + Math.sign(x) * (1 - polynomial * Math.exp(-z*z))) / 2;
  }

  function curves() {
    const sigmoid = x => 1 / (1 + Math.exp(-x));
    const functions = [
      {name:'平滑门控 SiLU', color:'--mint', f:x => x * sigmoid(x)},
      {name:'线性整流 ReLU', color:'--amber', f:x => Math.max(0, x)},
      {name:'高斯门控 GELU', color:'--violet', f:gelu},
      {name:'S 形 Sigmoid', color:'--blue', f:sigmoid}
    ];
    const theme = globalThis.getComputedStyle?.(document.documentElement);
    const controls = el('div', 'ffn-functions'), note = el('p', 'ffn-caption');
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', '激活曲线图例，勾选要比较的函数');
    let probe = -1, chart;
    for (const fn of functions) {
      fn.active = true;
      fn.ink = theme?.getPropertyValue(fn.color).trim() || undefined;
      fn.values = Array.from({length:121}, (_, i) => { const x = i / 12 - 5; return [x, fn.f(x)]; });
      fn.readout = el('output');
      const field = el('div', 'ffn-options');
      field.style.borderColor = 'var(' + fn.color + ')';
      field.append(toggle({label:fn.name, checked:true, onChange:checked => { fn.active = checked; update(); }}), fn.readout);
      controls.append(field);
    }
    chart = MM.charts.line([], {height:235, xDomain:[-5,5], yDomain:[-.5,5], xLabel:'门的原始分', yLabel:'激活后的数值', title:'四种激活函数对同一输入的响应'});
    chart.classList.add('ffn-curve-plot');
    function update() {
      const selected = functions.filter(f => f.active);
      const series = [{color:theme?.getPropertyValue('--border').trim(), values:[[probe,-.5],[probe,5]]}];
      for (const fn of functions) {
        fn.readout.textContent = fn.active ? signed(fn.f(probe)) : '—';
        if (fn.active) series.push({color:fn.ink, values:fn.values}, {color:fn.ink, values:[[probe,fn.f(probe)]]});
      }
      chart.update(series);
      note.textContent = selected.length ? '竖线标出当前输入，各色圆点与开关旁的数字一一对应。' : '勾选任意函数，即可查看它的曲线。';
    }
    update();
    const probeSlider = slider({label:'移动取样点，同时读出四种结果', min:-5, max:5, step:.1, value:probe, format:signed,
      onChange:value => { probe = value; update(); }});
    const panel = card('负数经过一道门，会剩下多少？',
      el('p', '', '激活函数（Activation Function）把原始分数变成门的倍率。MiniMind 选用的 SiLU 先用 S 形函数 Sigmoid 算出 0 到 1 之间的比例，再乘以原始分数。试着在零点左侧比较四条曲线。'),
      controls, chart, probeSlider, note);
    return {panel, destroy:() => chart.destroy()};
  }

  function widths() {
    const metrics = el('div', 'ffn-metrics'), box = el('div', 'ffn-bound');
    const text = el('p'), segment = el('div', 'ffn-segment'), filled = el('i'), ticks = el('div', 'ffn-bound-foot');
    segment.append(filled); box.append(text, segment, ticks);
    function update(h) {
      // model/model_minimind.py 第 26、140–142 行：向上对齐 64，三个无偏置矩阵各有 h × m 项。
      const target = h * Math.PI, m = Math.ceil(target / 64) * 64;
      metrics.replaceChildren(metric('希望展开到', target.toFixed(2), h + ' × π'), metric('对齐后的中间宽度', count(m), count(m / 64) + ' 组，每组 64 个通道'),
        metric('一层前馈网络的参数', count(3 * h * m), '三个矩阵，各有 ' + count(h * m) + ' 个权重'));
      text.textContent = '下图放大了最后一组。绿色是目标用到的部分，橙色是向上取整补足的 ' + (m - target).toFixed(2) + '。';
      filled.style.width = ((target - m + 64) / 64 * 100) + '%';
      ticks.replaceChildren(el('span', '', count(m - 64)), el('span', '', count(m)));
    }
    const width = slider({label:'输入宽度（hidden_size），用方向键可逐维调整', min:16, max:1536, value:768, onChange:update});
    update(768);
    return card('中间层为什么有 2,432 个通道？', el('p', '', 'MiniMind 默认先把输入宽度乘 π，给每个词元约 3.14 倍的空间来组合线索，再取能装下它的最小 64 的倍数。抓住滑块后按方向键，看看中间宽度什么时候才跳一次。'),
      width, metrics, box);
  }

  MM.registerChapter({
    id:'ffn', order:7, group:'模型结构', title:'前馈网络 SwiGLU FFN',
    subtitle:'拆开门控乘法，查看一条线索如何被削弱、翻转或放大。',
    render(container) {
      dispose();
      styles();
      const hero = card('一句话理解', el('p', '', '前馈层像一排调音台推子，同一个词元既提供各路信号，也决定每一路该调多响。'));
      hero.classList.add('ffn-hero');
      const lab = channelLab(), curvesLab = curves();
      const source = card('对应源码', MM.codeview.create(path, {start:136,end:146,highlight:[140,141,142,146],
        notes:{140:'门支路把输入映射到中间宽度，第 142 行的内容支路有独立的权重。',146:'先激活门，再逐项乘内容，最后混合各通道并降回原宽度。'}}),
        MM.codeview.create(path, {start:25,end:26,highlight:[25,26],notes:{26:'默认中间宽度等于 ceil(输入宽度 × π / 64) × 64，也就是向上补齐一组。'}}));
      source.classList.add('ffn-source');
      container.append(hero, principle(), lab.panel, curvesLab.panel, widths(), source, MM.ui.tasks([
        {question:'在手算示例中，让通道 1 的内容保留为 2，怎样把这路信号完全关掉？', answer:'保持输入第 2 维等于 2，把第 1 维拖到零。门的倍率 SiLU(0) 正好为零，两者相乘也得到零。'},
        {question:'把输入第 1 维分别调到 −3、+3，通道 1、2 的结果怎样互换？', answer:'两路内容相同，两个门的原始分互为相反数。SiLU(−3) 约为 −0.14，SiLU(3) 约为 2.86，翻转输入就交换了衰减和放大这两种作用。'},
        {question:'把取样点放在 −1，哪条曲线给出零？哪两条会改变正数内容的符号？', answer:'ReLU 给出零。SiLU 约为 −0.269，GELU 约为 −0.159，两者乘正数时都会翻转符号。Sigmoid 给出约 0.269。'},
        {question:'用方向键把输入宽度从 768 加到 775。哪一步需要新增一整组通道？', answer:'宽度 774 乘 π 仍低于 2,432，775 乘 π 已超过 2,432。中间宽度从 2,432 跳到 2,496，三张投影表都会增大。'}
      ]), MM.ui.next('moe', '前馈层用两条支路决定每个通道的贡献。下一章把多套前馈网络放在一起，看看每个词元怎样挑选自己的专家。'));
      dispose = () => { lab.unsubscribe(); curvesLab.destroy(); dispose = () => {}; };
    },
    destroy() { dispose(); }
  });
})();
