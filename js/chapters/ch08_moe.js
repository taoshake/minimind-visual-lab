// 混合专家实验：用真实词嵌入作输入，逐词检查专家选择、加权合成和训练时的负载损失。
(() => {
  'use strict';
  const {ui, engine: E} = MM;
  const {el} = ui;
  const batchSize = 16, hidden = 8, inner = 16;
  const percent = x => (100 * x).toFixed(1) + '%';
  const count = x => x.toLocaleString('zh-CN');
  const number = x => Number(x.toPrecision(4)).toString();
  const name = e => '专家 ' + (e + 1);
  let dispose = () => {};

  function addStyle() {
    if (document.getElementById('style-moe')) return;
    const style = el('style');
    style.id = 'style-moe';
    style.textContent = `
      .moe-intro {border-left:3px solid var(--mint);background:linear-gradient(110deg,color-mix(in srgb,var(--mint) 7%,var(--panel)),var(--panel))}
      .moe-intro>p {font-size:clamp(17px,1.5vw,22px);line-height:1.65;color:var(--text)}
      .moe-process,.moe-controls,.moe-graphs,.moe-budget {display:grid;gap:14px}
      .moe-process {grid-template-columns:repeat(3,minmax(0,1fr));margin-top:18px}
      .moe-process div {border-top:1px solid var(--border);padding-top:10px}
      .moe-process strong {color:var(--mint)}
      .moe-process small,.moe-controls small {display:block;color:var(--muted);font-size:12px;line-height:1.6}
      .moe-source {display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:8px 0 16px;color:var(--muted);font-size:13px}
      .moe-controls {grid-template-columns:repeat(4,minmax(0,1fr));padding:16px;background:var(--panel);border:1px solid var(--border);border-radius:10px}
      .moe-controls small {margin-top:4px}
      .moe-switch {display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:16px 0 20px}
      .moe-switch small,.moe-plots-note {color:var(--muted);font-size:12px}
      .moe-graphs {grid-template-columns:minmax(0,1.3fr) minmax(230px,.8fr);align-items:start}
      .moe-panel {min-width:0;border:1px solid var(--border);border-radius:10px;background:var(--panel);padding:15px}
      .moe-panel h3,.moe-inspector h3 {margin-bottom:6px}
      .moe-matrix {margin-top:8px;display:grid;gap:3px}
      .moe-row {display:grid;align-items:stretch;grid-template-columns:3.8rem repeat(var(--moe-experts),minmax(0,1fr));gap:3px;border:0;background:transparent;padding:0;width:100%;color:var(--body);text-align:center}
      .moe-row span {align-content:center}
      .moe-row:not(.moe-head) {grid-template-columns:3.8rem minmax(0,1fr)}
      .moe-row > svg {display:block;width:100%;height:22px}
      .moe-row svg text {fill:var(--text);font:11px var(--mono)}
      .moe-head {font-size:11px;color:var(--muted);padding-bottom:3px}
      .moe-row .moe-token {overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:left;padding:1px 4px;border-radius:4px;font-size:12px}
      .moe-row[aria-pressed="true"] .moe-token {color:var(--bg);background:var(--mint);font-weight:650}
      .moe-cell {fill:color-mix(in srgb,var(--mint) var(--moe-intensity),var(--panel))}
      .moe-winner {stroke:var(--mint);stroke-width:1.25px}
      .moe-row:hover .moe-token {box-shadow:inset 0 0 0 1px var(--mint)}
      .moe-aside {display:grid;gap:12px;min-width:0}
      .moe-loss {font:600 clamp(22px,2.5vw,32px)/1.4 var(--mono);color:var(--amber);display:block}
      .moe-aside p {font-size:13px;margin-top:8px}
      .moe-inspector {margin-top:16px}
      .moe-table-scroll {overflow-x:auto;margin:8px 0}
      .moe-table {width:100%;text-align:right;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
      .moe-table th,.moe-table td {border-bottom:1px solid var(--border);padding:6px 7px;white-space:nowrap}
      .moe-table th {font-weight:500;color:var(--muted)}
      .moe-table th:first-child,.moe-table td:first-child {text-align:left}
      .moe-result {color:var(--mint);font-family:var(--mono)}
      .moe-budget {grid-template-columns:1fr 1fr;margin-top:14px}
      .moe-track {height:7px;background:var(--border);border-radius:5px;overflow:hidden;margin:10px 0 4px}
      .moe-fill {display:block;height:100%;background:var(--violet)}
      .moe-fill-active {background:var(--mint)}
      .moe-budget .metric {min-width:0}
      .moe-equation {font-size:14px;margin:10px 0;color:var(--body)}
      @media(max-width:1120px){.moe-controls{grid-template-columns:repeat(2,minmax(0,1fr))}.moe-graphs{grid-template-columns:minmax(0,1.2fr) minmax(210px,.8fr)}}
      @media(max-width:760px){.moe-graphs,.moe-process,.moe-budget{grid-template-columns:1fr}.moe-controls{gap:10px}.moe-panel{padding:10px}.moe-row{gap:2px;grid-template-columns:3rem repeat(var(--moe-experts),minmax(0,1fr))}.moe-row:not(.moe-head){grid-template-columns:3rem minmax(0,1fr)}}
    `;
    document.head.append(style);
  }

  // 取共享嵌入表中每个词元的前七维，逐行调整均方根，附一维常量供可控偏好使用。
  function makeBatch(entry) {
    const {tokenizer, model} = entry;
    const embedding = model.model.embed_tokens.weight;
    const text = MM.lab.corpusText(entry.corpusId).slice(0, 240);
    const ids = tokenizer.encode(text).filter(id => id > 2 && tokenizer.tokenText(id).trim());
    if (!ids.length) for (let id = 3; id < Math.min(3 + batchSize, tokenizer.vocabSize); id++) ids.push(id);
    if (!ids.length) ids.push(tokenizer.eosId);
    const width = embedding.shape[1], dims = Math.min(width, hidden - 1);
    const values = new Float32Array(batchSize * hidden), labels = [];
    for (let row = 0; row < batchSize; row++) {
      const id = ids[row % ids.length], offset = row * hidden;
      labels.push(tokenizer.tokenText(id).replace(/\s/g, '␣'));
      let sum = 0;
      for (let j = 0; j < dims; j++) sum += embedding.data[id * width + j] ** 2;
      const rms = Math.sqrt(sum / dims + 1e-6);
      for (let j = 0; j < dims; j++) values[offset + j] = embedding.data[id * width + j] / rms;
      values[offset + hidden - 1] = 1;
    }
    return {labels, x: new E.Tensor(values, [1, batchSize, hidden])};
  }

  // 单独的一小层保留同一批专家，用种子仅更换路由，用恒为 1 的输入调节专家一的得分。
  function makeExperiment() {
    const block = new E.MOEFeedForward({use_moe:true, hidden_size:hidden, num_attention_heads:2,
      num_key_value_heads:1, num_experts:8, moe_intermediate_size:inner}, E.seededRng(804));
    const bank = block.experts;
    return (state, x) => {
      const {experts, k, norm, seed, bias} = state;
      Object.assign(block.config, {num_experts:experts, num_experts_per_tok:k, norm_topk_prob:norm});
      block.experts = bank.slice(0, experts);
      const rng = E.seededRng(seed), weights = new Float32Array(experts * hidden);
      for (let e = 0; e < experts; e++) {
        for (let j = 0; j < hidden - 1; j++) weights[e * hidden + j] = (rng() * 2 - 1) * .7;
      }
      weights[hidden - 1] = bias;
      block.gate.weight = new E.Tensor(weights, [experts, hidden]);
      return E.noGrad(() => {
        const trace = {};
        // model/model_minimind.py 159–180：借用引擎一次完成 softmax、top-k、合成及训练模式的 aux_loss。
        block.forward(x, {training:true, trace});
        trace.logits = block.gate.forward(x);
        return trace;
      });
    };
  }

  function makeIntro() {
    const steps = el('div', 'moe-process');
    for (const [title, detail] of [
      ['路由器打分', '路由器（Router）读一个词元的向量，给每位专家打分。Softmax 把这些分数换算成总和为 1 的概率。'],
      ['选出前几名', '每位专家都是上一章的前馈网络。每个词元只交给概率最高的 k 位，称为前 k 名选择（Top-k）。'],
      ['按权重合成', '入选专家分别加工同一个词元。把各自的输出乘上分得的权重，再逐维相加。']
    ]) {
      const step = el('div');
      step.append(el('strong', '', title), el('small', '', detail));
      steps.append(step);
    }
    const intro = ui.card('一句话理解', el('p', '', '混合专家（Mixture of Experts，MoE）像一间会分工的工作室，每个词元都能找到自己的几位搭档。'), steps);
    intro.classList.add('moe-intro');
    return intro;
  }

  function svg(tag, attrs = {}) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
    return node;
  }

  function drawMatrix(grid, state, batch, trace, selectRow) {
    grid.style.setProperty('--moe-experts', String(state.experts));
    const head = el('div', 'moe-row moe-head');
    head.append(el('span', '', '词元'));
    for (let e = 0; e < state.experts; e++) head.append(el('span', '', String(e + 1) + ' 号'));
    const rows = batch.labels.map((token, t) => {
      const row = el('button', 'moe-row');
      row.type = 'button';
      row.setAttribute('aria-pressed', String(state.token === t));
      const picked = trace.choices.subarray(t * state.k, (t + 1) * state.k);
      row.setAttribute('aria-label', `第 ${t + 1} 个词元「${token}」，入选${Array.from(picked, name).join('、')}。查看加权结果`);
      const label = el('span', 'moe-token', (t + 1) + ' ' + token);
      label.title = label.textContent;
      row.append(label);
      const strip = svg('svg', {'aria-hidden':'true'});
      for (let e = 0; e < state.experts; e++) {
        const index = t * state.experts + e, p = trace.routerProbs.data[index];
        const cell = svg('svg', {x:(100 * e / state.experts) + '%', width:(100 / state.experts) + '%', height:22});
        const tile = svg('rect', {x:'1.5%', width:'97%', y:1, height:20, rx:3,
          class:'moe-cell' + (picked.includes(e) ? ' moe-winner' : '')});
        tile.style.setProperty('--moe-intensity', (4 + 39 * p).toFixed(2) + '%');
        const label = svg('text', {x:'50%', y:15, 'text-anchor':'middle'});
        label.textContent = Math.round(p * 100) + '%';
        const tip = svg('title');
        tip.textContent = `${name(e)} · 打分 ${number(trace.logits.data[index])} · 概率 ${percent(p)}`;
        cell.append(tip, tile, label);
        strip.append(cell);
      }
      row.append(strip);
      row.addEventListener('click', () => {
        rows[state.token].setAttribute('aria-pressed', 'false');
        state.token = t;
        row.setAttribute('aria-pressed', 'true');
        selectRow();
      });
      return row;
    });
    grid.replaceChildren(head, ...rows);
  }

  function drawInspector(panel, state, batch, trace) {
    const {token, k, experts} = state;
    const table = el('table', 'moe-table'), heading = el('tr');
    for (const text of ['入选专家', '原始打分', '路由概率', '合成权重', '专家输出', '加权贡献']) heading.append(el('th', '', text));
    const tbody = el('tbody');
    let weightSum = 0;
    // 专家输出未加权；为便于读数统一乘 10⁵，只展示输出向量的第一维（源码第 173 行逐维相加）。
    for (let j = 0; j < k; j++) {
      const slot = token * k + j, e = trace.choices[slot], record = trace.experts[e];
      const offset = token * experts + e, weight = trace.weights.data[slot];
      const value = record.output.data[record.tokenIndices.indexOf(token) * hidden] * 1e5;
      weightSum += weight;
      const row = el('tr');
      const cells = [name(e), number(trace.logits.data[offset]), percent(trace.routerProbs.data[offset]),
        number(weight), number(value), number(weight * value)];
      cells.forEach((text, i) => row.append(el('td', i === cells.length - 1 ? 'moe-result' : '', text)));
      tbody.append(row);
    }
    const thead = el('thead');
    thead.append(heading);
    table.append(thead, tbody);
    const scroll = el('div', 'moe-table-scroll');
    scroll.append(table);
    const total = number(trace.output.data[token * hidden] * 1e5);
    const result = el('p');
    result.append('合成权重之和 ', el('b', 'moe-result', number(weightSum)), '，贡献相加得到 ', el('b', 'moe-result', total), '（四舍五入显示）。');
    panel.replaceChildren(el('h3', '', `跟踪第 ${token + 1} 个词元「${batch.labels[token]}」`),
      el('p', 'moe-plots-note', '只展开输出向量的第一维。为看清小数，专家输出、加权贡献和它们的和都放大十万倍。'), scroll, result);
  }

  function drawBudget(holder, experts, k) {
    const {total, active} = E.countParams({use_moe:true, num_experts:experts, num_experts_per_tok:k});
    const make = (label, value, hint, activePart) => {
      const metric = ui.metric(label, (value / 1e6).toFixed(2) + ' 百万', hint);
      const track = el('div', 'moe-track'), fill = el('i', 'moe-fill' + (activePart ? ' moe-fill-active' : ''));
      fill.style.width = (100 * value / total) + '%';
      track.append(fill);
      metric.append(track);
      metric.title = count(value) + ' 个参数';
      return metric;
    };
    holder.replaceChildren(make('模型总参数', total, `每层存有 ${experts} 套专家权重`),
      make('每个词元的激活参数', active, `每层用到其中 ${k} 套，占总参数的 ${percent(active / total)}`, true));
  }

  function sourceCard() {
    return ui.card('对应源码', MM.codeview.create('model/model_minimind.py', {
      start:152, end:181, highlight:[159,160,163,165,166,173,177,178], notes:{
        152:'每位专家有一行路由权重，源码的线性层没有偏置参数。',
        159:'把同一词元对所有专家的打分变成一行概率。', 160:'留下概率最高的 k 位专家。',
        163:'每个入选概率除以入选概率之和。', 165:'固定这条权重分支的输入，路由器的参数仍能学。',
        166:'前向数值为 1，反向变化经第一项的概率回传。', 173:'把每位专家的加权输出累加回原词元。',
        177:'对词元这一维取平均，保留 k 个入选位置。', 178:'跨入选位置、跨专家求和，再乘专家数和损失系数。'
      }
    }));
  }

  function render(container) {
    dispose();
    addStyle();
    const state = {experts:4, k:2, norm:true, seed:17, bias:0, token:0};
    const run = makeExperiment();
    let batch, trace;
    const source = el('div', 'moe-source'), sourceText = el('span');
    source.append(sourceText, ui.link('trainlab', '打开训练实验室', 'btn', 'arrow'));
    const controls = el('div', 'moe-controls'), kHolder = el('div');
    function slider(label, min, max, key, description, afterChange, step = 1) {
      const box = el('div');
      box.append(ui.slider({label, min, max, step, value:state[key], onChange(value) {
        state[key] = value;
        afterChange?.();
        update();
      }}), el('small', '', description));
      return box;
    }
    function setKRange() {
      state.k = Math.min(state.k, state.experts);
      kHolder.replaceChildren(slider('每个词元选几位专家', 1, Math.min(4, state.experts), 'k', '增大 k，每行会亮起更多边框。'));
    }
    setKRange();
    controls.append(slider('专家总数', 2, 8, 'experts', '增加专家，相当于增加一列候选人。', setKRange),
      kHolder, slider('路由随机种子', 1, 100, 'seed', '只重抽打分规则，保留词元和专家。'),
      slider('给专家一的额外得分', 0, 6, 'bias', '向右拖，让更多任务集中到一号。', null, .1));
    const switches = el('div', 'moe-switch');
    switches.append(ui.toggle({label:'归一化入选权重', checked:true, onChange(value) {state.norm = value; update();}}),
      el('small', '', '开启后，入选专家分摊合计 1 份的权重。'));

    const grid = el('div', 'moe-matrix'), map = el('div', 'moe-panel');
    map.append(el('h3', '', '词元 × 专家 · 路由概率'), el('p', 'moe-plots-note', '每行概率在取整前合计 100%。颜色越亮概率越高，绿框表示入选。点击一行查看加权结果。'), grid);
    const loadChart = MM.charts.bar([], {title:'每位专家接到的词元数', yDomain:[0,batchSize], yLabel:'词元数', height:170});
    const loadText = el('p'), loadPanel = el('div', 'moe-panel');
    loadPanel.append(el('h3', '', '专家负载'), loadChart, loadText);
    const loss = el('strong', 'moe-loss'), lossHint = el('p'), lossPanel = el('div', 'moe-panel');
    lossPanel.append(el('h3', '', '训练时的辅助损失'), loss, lossHint);
    const aside = el('div', 'moe-aside'), graphs = el('div', 'moe-graphs');
    aside.append(loadPanel, lossPanel);
    graphs.append(map, aside);
    const inspect = el('div', 'moe-inspector moe-panel'), budget = el('div', 'moe-budget');
    const experiments = ui.card('把 16 个词元交给专家', source, controls, switches, graphs, inspect);
    const selected = () => drawInspector(inspect, state, batch, trace);
    function update() {
      if (!batch) return;
      trace = run(state, batch.x);
      drawMatrix(grid, state, batch, trace, selected);
      selected();
      const counts = Array.from(trace.counts), busiest = counts.indexOf(Math.max(...counts));
      let mean = 0;
      for (let t = 0; t < batchSize; t++) mean += trace.routerProbs.data[t * state.experts + busiest] / batchSize;
      loadChart.update(counts, {labels:counts.map((_, i) => (i + 1) + ' 号')});
      loadText.textContent = `共分派 ${batchSize * state.k} 次。${name(busiest)} 接到 ${counts[busiest]}/${batchSize} 个词元，它在全批的平均路由概率为 ${percent(mean)}。`;
      loss.textContent = trace.auxLoss.data[0].toFixed(6);
      lossHint.textContent = `同一 k 下，负载均分时为 ${(.0005 * state.k).toFixed(6)}。当已很忙的专家还占据很高的概率时，损失通常会升高。`;
      drawBudget(budget, state.experts, state.k);
    }
    function setEntry(entry) {
      if (!entry) return;
      batch = makeBatch(entry);
      sourceText.textContent = '输入取自' + (entry.trained ? '训练了 ' + entry.steps + ' 步的模型' : '随机初始化的小模型') + '的词嵌入。';
      update();
    }
    const aux = ui.card('为什么训练要照顾闲着的专家？',
      el('p', '', '路由器越偏爱繁忙的专家，训练时增加的辅助损失（Auxiliary Loss）通常越大。这会给路由器一个重新分配任务的学习信号。'),
      el('div', 'moe-equation', '辅助损失 = 专家数 × 0.0005 × 各专家「入选比例 × 平均路由概率」之和。'),
      el('p', '', '入选比例是该专家接到的词元数除以 16。一个词元可以同时交给多位专家，所以各专家入选比例相加等于 k。平均概率来自选择前的整张热力图。推理时这一损失为 0。'));
    const straight = ui.card('只选一位时，路由器怎样学？',
      el('p', '', '令 k = 1 并打开归一化。表里的路由概率会随种子变化，合成权重始终为 1，专家的答案会完整保留。直接把权重写成常数，路由器就收不到这条路径的学习信号。'),
      el('div', 'moe-equation', '直通估计（Straight-through）用 p − p.detach() + 1 算权重。'),
      el('p', '', '两份 p 的数值一样，前向相减得到 0。反向训练时，detach() 让第二份 p 固定，梯度可以沿第一份 p 更新路由器。源码还在这次打分前固定了输入，使这条权重路径的梯度停在路由器。关掉归一化后，权重直接等于入选概率。'));
    const params = ui.card('存下多少参数，每个词元用到多少？',
      el('p', '', '把上面的专家数和 k 用到 MiniMind-3 的 8 层、768 维配置。共享部分和路由器始终计入，每位入选专家额外用一套前馈权重。'), budget);
    const details = el('details', 'task');
    details.append(el('summary', '', '本实验怎样构造输入和专家？'), el('p', '', '从当前词表和语料取 16 个词元位置，截取每行嵌入的前七维，按均方根调整尺度，补一维常数 1。独立的小实验使用 8 维输入、16 维专家中间层。偏好滑块调节一号专家在常数维的权重，仍按源码的无偏置线性层打分。专家权重由固定种子初始化。'));
    experiments.append(details);
    container.append(makeIntro(), experiments, aux, straight, params, sourceCard(),
      ui.tasks([
        {question:'先选一位专家，把额外得分拖到 6。任务和辅助损失去了哪里？', answer:'一号的原始打分对每个词元都提高了 6。观察热力图、任务计数和均衡参考值，多数任务会集中到一号，辅助损失随之升高。'},
        {question:'回到零偏好，选两位专家。切换归一化，哪些数字变了？', answer:'入选名单、各专家负载和辅助损失相同。打开归一化会按原来两者的比例重新分配权重，使合计为 1，输出也随权重改变。'},
        {question:'只选一位，打开归一化。它的概率只有四成，最后乘上的权重是多少？', answer:'权重为 1。直通估计在前向把唯一专家的输出完整传过去，训练仍通过它的路由概率更新打分规则。'},
        {question:'设两位专家，k 也设为 2。再拖动偏好，还能让一位专家闲下来吗？', answer:'每个词元都请两位，因此两根柱子都到 16。偏好可以改变混合比例。每位专家的入选比例恒为 1，辅助损失恒为 2 × 0.0005。'}
      ]), ui.next('forward', '路由决定谁来加工，权重决定各占多少。下一章把专家或普通前馈网络接回残差流，看一个词元如何走完整个模型。'));
    const unsubscribe = MM.lab.onChange(setEntry);
    dispose = () => {unsubscribe(); loadChart.destroy(); dispose = () => {};};
    setEntry(MM.lab.get());
  }

  MM.registerChapter({id:'moe', order:8, group:'模型结构', title:'混合专家 MoE',
    subtitle:'跟踪一个词元的分工，再看整批任务有没有挤在同一位专家身上。', render, destroy() {dispose();}});
})();
