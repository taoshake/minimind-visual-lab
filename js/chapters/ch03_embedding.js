// 词嵌入实验：从实验室模型取出真实的权重，用编号查行、主成分投影和共享参数计数观察它。
(() => {
  'use strict';
  const {ui} = MM;
  const {el} = ui;
  const modelPath = 'model/model_minimind.py';
  const int = n => n.toLocaleString('zh-CN');
  const countVisibleColumns = 8;
  let leaveChapter = () => {};

  function addStyle() {
    if (document.getElementById('style-embedding')) return;
    const style = el('style');
    style.id = 'style-embedding';
    style.textContent = `
      .embedding-page,.embedding-lab{display:grid;gap:20px;min-width:0}
      .embedding-page .card,.embedding-panel{min-width:0}
      .embedding-hero{border-color:color-mix(in srgb,var(--mint) 32%,var(--border));background:linear-gradient(110deg,color-mix(in srgb,var(--mint) 10%,var(--surface)),var(--surface))}
      .embedding-hero h2{font-size:13px;color:var(--mint)}
      .embedding-hero p{font-size:clamp(17px,1.5vw,22px);color:var(--text);line-height:1.65}
      .embedding-toolbar{display:flex;align-items:center;gap:9px;flex-wrap:wrap;justify-content:space-between;margin:12px 0}
      .embedding-model{border:1px solid var(--border);border-radius:9px;background:var(--panel);padding:12px 14px}
      .embedding-model b{color:var(--mint)}
      .embedding-model .field{min-width:min(100%,225px)}
      .embedding-sub{font-size:13px;color:var(--muted);line-height:1.7}
      .embedding-page .embedding-sub{color:var(--muted)}
      .embedding-pickers{display:grid;grid-template-columns:minmax(165px,1fr) minmax(210px,1fr);gap:18px;align-items:center;margin:18px 0}
      .embedding-buttons{display:flex;gap:6px;flex-wrap:wrap}
      .embedding-token,.embedding-head-button{cursor:pointer;color:var(--body);background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:4px 10px;font:inherit}
      .embedding-token[aria-pressed=true],.embedding-token:hover,.embedding-head-button:hover{color:var(--mint);border-color:var(--mint)}
      .embedding-flow{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:8px}
      .embedding-stage{display:grid;gap:3px;border:1px solid var(--border);border-radius:8px;padding:10px 14px;background:var(--panel);transition:background-color .16s,border-color .16s}
      .embedding-stage small{color:var(--muted);font-size:12px}
      .embedding-stage strong{color:var(--text);font-size:16px;overflow-wrap:anywhere}
      .embedding-stage[data-active=true]{border-color:var(--mint);background:color-mix(in srgb,var(--mint) 10%,var(--panel))}
      .embedding-arrow{color:var(--mint)}
      .embedding-boxes{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:12px}
      .embedding-panel{background:var(--panel);border:1px solid var(--border);border-radius:9px;padding:13px}
      .embedding-panel h3,.embedding-panel .embedding-sub{margin:0 0 5px}
      .embedding-heat{width:100%;border-collapse:separate;border-spacing:2px;table-layout:fixed;font:11px/1.4 var(--mono)}
      .embedding-heat th{font-weight:500;color:var(--muted)}
      .embedding-heat th:first-child{width:82px;text-align:left}
      .embedding-heat th button{width:100%;text-align:left;padding:3px 4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:11px}
      .embedding-heat td{height:20px;border-radius:2px}
      .embedding-heat tr[data-selected=true] th button{color:var(--mint);border-color:var(--mint)}
      .embedding-heat tr[data-selected=true] td{box-shadow:inset 0 2px 0 var(--mint),inset 0 -2px 0 var(--mint)}
      .embedding-heat[data-finding=true] tr[data-selected=true] td{animation:embedding-found .6s ease-out}
      @keyframes embedding-found{0%,45%{box-shadow:inset 0 0 0 3px var(--text)}}
      @media(prefers-reduced-motion:reduce){.embedding-heat[data-finding=true] tr[data-selected=true] td{animation:none}.embedding-stage{transition:none}}
      .embedding-legend{display:inline-flex;align-items:center;gap:6px;font:11px var(--mono);color:var(--body)}
      .embedding-legend i{display:inline-block;width:55px;height:7px;border-radius:4px;background:linear-gradient(90deg,var(--violet),var(--subtle),var(--mint))}
      .embedding-pager{margin-top:8px;display:flex;justify-content:space-between;align-items:center;gap:4px}
      .embedding-pager button{min-height:28px;padding:2px 6px}
      .embedding-map{min-height:200px;width:100%;display:block;background:var(--panel);border:1px solid var(--border);border-radius:9px;margin-top:10px}
      .embedding-grid{stroke:var(--line-soft)}.embedding-axis{stroke:var(--muted);stroke-width:1}
      .embedding-map text{fill:var(--muted);font:11px var(--sans)}
      .embedding-dot{fill:var(--blue);opacity:.75;cursor:pointer;stroke:transparent;stroke-width:5;paint-order:stroke}
      .embedding-dot:hover{fill:var(--mint);opacity:1;stroke:color-mix(in srgb,var(--mint) 30%,transparent)}
      .embedding-mark{stroke:var(--mint);fill:var(--panel);stroke-width:2;pointer-events:none}
      .embedding-map .embedding-tag{fill:var(--mint);paint-order:stroke;stroke:var(--panel);stroke-width:4px;stroke-linejoin:round;font:bold 12px var(--sans);pointer-events:none}
      .embedding-share{display:grid;gap:12px;margin-top:14px}
      .embedding-share .embedding-block{display:grid;gap:3px;padding:10px 13px;border-left:3px solid var(--mint);background:var(--panel)}
      .embedding-share .embedding-block[data-tied=false]{border-color:var(--violet)}
      .embedding-totals{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}
      .embedding-source{display:grid;gap:12px}.embedding-source h2{margin:0}
      @media(max-width:1100px){.embedding-boxes{grid-template-columns:1fr}}
      @media(max-width:660px){.embedding-pickers{grid-template-columns:1fr}.embedding-stage{padding:7px}.embedding-flow{gap:4px}.embedding-heat th:first-child{width:70px}}
    `;
    document.head.append(style);
  }

  function button(text, action, classes = 'btn btn-quiet') {
    const node = el('button', classes, text);
    node.type = 'button';
    node.addEventListener('click', action);
    return node;
  }

  function rowOf(table, id) {
    // model/model_minimind.py 第 206、219 行。编号就是行下标，每行连续保存 hidden_size 个分量。
    const width = table.shape[1];
    return table.data.subarray(id * width, (id + 1) * width);
  }

  function word(tokenizer, id) {
    const special = ['填充', '开头', '结尾'];
    if (id < special.length) return special[id];
    if (tokenizer.realIdOf) {
      const info = MM.tokenizer.tokenInfo(tokenizer.realIdOf(id));
      if (info.text === null) return '字节 ' + info.bytes.map(b => b.toString(16).padStart(2, '0')).join(' ');
    }
    return tokenizer.tokenText(id).replace(/ /g, '␠').replace(/\n/g, '↵').replace(/\r/g, '␍').replace(/\t/g, '⇥');
  }

  function dot(a, b) {
    let sum = 0;
    for (let j = 0; j < a.length; j++) sum += a[j] * b[j];
    return sum;
  }

  function principalAxis(rows, previous, seed) {
    // 对中心化矩阵 X，直接算 Xᵀ(Xv)，无需为整张词表分配协方差矩阵。
    const width = rows[0].length;
    const rng = MM.math.mulberry32(seed);
    let axis = Float64Array.from({length: width}, () => rng() - 0.5);
    const next = new Float64Array(width);
    for (let iteration = 0; iteration < 60; iteration++) {
      next.fill(0);
      for (const row of rows) {
        const score = dot(row, axis);
        for (let j = 0; j < width; j++) next[j] += score * row[j];
      }
      const overlap = previous ? dot(previous, next) : 0;
      if (previous) for (let j = 0; j < width; j++) next[j] -= overlap * previous[j];
      const length = Math.sqrt(dot(next, next));
      if (length < 1e-15) return new Float64Array(width);
      for (let j = 0; j < width; j++) next[j] /= length;
      const agreement = Math.abs(dot(axis, next));
      axis.set(next);
      if (iteration && 1 - agreement < 1e-9) break;
    }
    return axis;
  }

  function fitPca(table) {
    const [vocab, width] = table.shape;
    const size = Math.min(vocab, 96);
    const ids = Array.from({length: size}, (_, i) => Math.floor(i * (vocab - 1) / Math.max(1, size - 1)));
    const mean = new Float64Array(width);
    const rows = ids.map(id => Float64Array.from(rowOf(table, id)));
    for (const row of rows) for (let j = 0; j < width; j++) mean[j] += row[j] / size;
    let variance = 0;
    for (const row of rows) {
      for (let j = 0; j < width; j++) row[j] -= mean[j];
      variance += dot(row, row);
    }
    const first = principalAxis(rows, null, 179);
    const second = principalAxis(rows, first, 431);
    const offsets = [dot(mean, first), dot(mean, second)];
    const captured = rows.reduce((sum, row) => sum + dot(row, first) ** 2 + dot(row, second) ** 2, 0);
    return {ids, first, second, offsets, fraction: variance ? Math.min(1, captured / variance) : 0};
  }

  const plot = {x: 325, y: 113, halfX: 273, halfY: 86};

  function measureRows(table, fit, stats, begin, end) {
    const width = table.shape[1];
    let {extent, heatBound} = stats;
    for (let id = begin; id < end; id++) {
      let x = -fit.offsets[0], y = -fit.offsets[1];
      const start = id * width;
      for (let j = 0; j < width; j++) {
        const value = table.data[start + j];
        x += value * fit.first[j];
        y += value * fit.second[j];
        heatBound = Math.max(heatBound, Math.abs(value));
      }
      stats.coordinates[id * 2] = x;
      stats.coordinates[id * 2 + 1] = y;
      extent = Math.max(extent, Math.abs(x) / plot.halfX, Math.abs(y) / plot.halfY);
    }
    stats.extent = extent;
    stats.heatBound = heatBound;
  }

  // 大词表分片建立对照并求范围；已访问的每一行坐标只算一次。
  function prepareTables(entry, ready, setCleanup) {
    const embedding = entry.model.model.embed_tokens;
    const live = embedding.weight;
    const [vocab, width] = live.shape;
    const fit = fitPca(live);
    const stats = () => ({coordinates: new Float64Array(2 * vocab), heatBound: 0, extent: 0});
    const currentStats = stats();
    const baseline = entry.trained ? new MM.engine.Tensor(new Float32Array(live.data.length), live.shape) : null;
    const baselineStats = baseline ? stats() : currentStats;
    const rng = MM.engine.seededRng(42);
    // 保持中间块有偶数行，Box–Muller 成对产生的权重与整表一次初始化相同。
    const batch = Math.max(2, 2 * Math.floor(16384 / width));
    let row = 0, timer;
    setCleanup(() => clearTimeout(timer));
    function advance() {
      const start = performance.now();
      do {
        const end = Math.min(vocab, row + batch);
        if (baseline) {
          const part = new embedding.constructor(end - row, width, rng).weight;
          baseline.data.set(part.data, row * width);
          measureRows(baseline, fit, baselineStats, row, end);
        }
        measureRows(live, fit, currentStats, row, end);
        row = end;
      } while (row < vocab && (live.data.length <= 65536 || performance.now() - start < 9));
      if (row < vocab) timer = setTimeout(advance, 0);
      else ready({live, fit, currentStats, baseline, baselineStats});
    }
    advance();
  }

  function svgNode(tag, attrs, content) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, String(value));
    if (content !== undefined) node.textContent = content;
    return node;
  }

  function makeMap(holder, ids, coordinates, tokenizer, choose, extent) {
    const svg = svgNode('svg', {viewBox: '0 0 640 236', class: 'embedding-map', role: 'img', 'aria-label': '词元向量的二维主成分散点图，绿色圆环标出当前词元'});
    const pixelX = x => plot.x + x / extent;
    const pixelY = y => plot.y - y / extent;
    for (const sign of [-1, 0, 1]) {
      const offset = sign * plot.halfY;
      const css = sign ? 'embedding-grid' : 'embedding-axis';
      svg.append(svgNode('line', {x1: 28, y1: plot.y + offset, x2: 616, y2: plot.y + offset, class: css}));
      for (const x of sign ? [plot.x + offset, plot.x + 2 * offset, plot.x + 3 * offset] : [plot.x]) {
        svg.append(svgNode('line', {x1: x, y1: 15, x2: x, y2: 205, class: css}));
      }
    }
    svg.append(svgNode('text', {x: 335, y: 15}, '主轴二 ↑'),
      svgNode('text', {x: 611, y: 226, 'text-anchor': 'end'}, '主轴一 →'),
      svgNode('text', {x: plot.x + 4, y: 219}, '0'),
      svgNode('text', {x: plot.x - 3 * plot.halfY, y: 219, 'text-anchor': 'middle'}, (-(3 * plot.halfY * extent)).toFixed(3)),
      svgNode('text', {x: plot.x + 2 * plot.halfY, y: 219, 'text-anchor': 'middle'}, (2 * plot.halfY * extent).toFixed(3)));
    ids.forEach(id => {
      const x = coordinates[2 * id], y = coordinates[2 * id + 1];
      const point = svgNode('circle', {cx: pixelX(x), cy: pixelY(y), r: 3.6, class: 'embedding-dot'});
      point.append(svgNode('title', {}, '编号 ' + id + ' · ' + word(tokenizer, id)));
      point.addEventListener('click', () => choose(id));
      svg.append(point);
    });
    const ring = svgNode('circle', {r: 6, class: 'embedding-mark'});
    const tag = svgNode('text', {class: 'embedding-tag'});
    svg.append(ring, tag);
    holder.replaceChildren(svg);
    return {mark(id) {
      const x = coordinates[2 * id], y = coordinates[2 * id + 1];
      const px = pixelX(x), py = pixelY(y);
      ring.setAttribute('cx', px);
      ring.setAttribute('cy', py);
      const left = px > 480;
      tag.setAttribute('x', px + (left ? -10 : 10));
      tag.setAttribute('y', py < 24 ? py + 14 : py - 8);
      tag.setAttribute('text-anchor', left ? 'end' : 'start');
      tag.textContent = word(tokenizer, id);
      return [x, y];
    }};
  }

  function dataReadout(entry, prepared, setCleanup) {
    const {tokenizer} = entry;
    const {live, fit, currentStats, baseline, baselineStats} = prepared;
    const [vocab, width] = live.shape;
    const extent = Math.max(currentStats.extent, baselineStats.extent, 1e-9);
    const heatBound = Math.max(currentStats.heatBound, baselineStats.heatBound) || 1;
    let table = live, map, fromColumn = 0, timer;
    const examples = [];
    const text = MM.lab.corpusText(entry.corpusId).slice(0, 80);
    for (const id of tokenizer.encode(text)) {
      if (id > 2 && !examples.includes(id) && /[\p{L}\p{N}]/u.test(word(tokenizer, id))) examples.push(id);
      if (examples.length === 4) break;
    }
    if (!examples.length) examples.push(Math.min(3, vocab - 1));
    let selected = examples[0];

    const lookup = ui.card('按编号取出一行');
    const modelBar = el('div', 'embedding-toolbar embedding-model');
    const modelInfo = el('div');
    const current = el('b');
    modelInfo.append(current, el('p', 'embedding-sub', tokenizer.name + '词表 · ' + int(vocab) + ' 行 × ' + width + ' 列'));
    modelBar.append(modelInfo);
    if (entry.trained) {
      modelBar.append(ui.select({label: '切换嵌入表，比较同一批词元', value: 'trained', options: [
        {value: 'trained', label: '训练实验室的权重'}, {value: 'random', label: '随机对照（种子 42）'}
      ], onChange(mode) {
        table = mode === 'random' ? baseline : live;
        changeTable();
      }}));
    }
    modelBar.append(ui.link('trainlab', '前往训练实验室', 'btn btn-quiet', 'arrow'));
    const slider = ui.slider({label: '词元编号', min: 0, max: vocab - 1, value: selected, onChange: selectId});
    const range = slider.querySelector('input'), output = slider.querySelector('output');
    const examplesBar = el('div', 'embedding-buttons');
    const exampleButtons = examples.map(id => {
      const b = button(word(tokenizer, id), () => selectId(id), 'embedding-token');
      b.title = '查找编号 ' + id;
      examplesBar.append(b);
      return b;
    });
    const controls = el('div', 'embedding-pickers');
    const quick = el('div');
    quick.append(el('p', 'embedding-sub', '也可以直接选一个词元'), examplesBar);
    controls.append(slider, quick);
    const flow = el('div', 'embedding-flow');
    const labels = ['读到词元', '找到表中对应行', '送出一行向量'];
    const stages = labels.map((label, index) => {
      if (index) flow.append(el('span', 'embedding-arrow', '→'));
      const node = el('div', 'embedding-stage');
      const strong = el('strong');
      node.append(el('small', '', label), strong);
      flow.append(node);
      return {node, strong};
    });
    const play = button('播放查表', () => {
      stop();
      phase(0);
      timer = setTimeout(() => {
        phase(1);
        timer = setTimeout(() => { phase(2); timer = null; }, 560);
      }, 560);
    });
    const above = el('div', 'embedding-toolbar');
    above.append(el('p', 'embedding-sub', '拖动编号或点选表中行名，追踪同一个词元。表的首行编号为 0。'), play);
    const boxes = el('div', 'embedding-boxes');
    const left = el('div', 'embedding-panel'), right = el('div', 'embedding-panel');
    const heat = el('table', 'embedding-heat');
    heat.setAttribute('aria-label', '嵌入权重热力图');
    const legend = el('span', 'embedding-legend');
    legend.append('负', el('i'), '正');
    const leftHead = el('div', 'embedding-toolbar');
    leftHead.append(el('h3', '', '嵌入表 · 局部热力图'), legend);
    const pager = el('div', 'embedding-pager');
    const earlier = button('前一组列', () => { fromColumn -= countVisibleColumns; drawHeat(); });
    const later = button('后一组列', () => { fromColumn += countVisibleColumns; drawHeat(); });
    const rangeText = el('span', 'embedding-sub');
    pager.append(earlier, rangeText, later);
    left.append(leftHead, heat, pager);
    const chartTitle = el('h3');
    const vector = MM.charts.vector([], {height: 183, xLabel: '分量编号（从 1 开始）', yLabel: '权重', title: '当前词元的完整嵌入向量'});
    right.append(chartTitle, el('p', 'embedding-sub', '每根柱子是一列的值，指向柱子可读数。'), vector);
    boxes.append(left, right);
    lookup.append(modelBar, controls, flow, above, boxes);

    const mapHolder = el('div'), mapNote = el('p', 'embedding-sub'), coordinate = el('p', 'embedding-sub');
    const projection = ui.card('把高维向量画成一张地图',
      el('p', '', '主成分分析（PCA）先找到词元分布最分散的方向，再找一条与它垂直、又能显出差别的方向。把这两个方向当成坐标轴，每一行数字就能投成一个点。'),
      mapHolder, coordinate, mapNote);

    function stop() {
      clearTimeout(timer);
      timer = null;
    }

    function phase(index) {
      stages.forEach(({node}, i) => node.setAttribute('data-active', String(i === index)));
      heat.setAttribute('data-finding', String(index === 1));
      right.style.opacity = index === 2 ? '1' : '.55';
    }

    function drawHeat() {
      const head = el('tr');
      head.append(el('th', '', '编号 · 词元'));
      const end = Math.min(width, fromColumn + countVisibleColumns);
      for (let col = fromColumn; col < end; col++) head.append(el('th', '', col + 1));
      const start = Math.max(0, Math.min(selected - 3, vocab - 7));
      const body = el('tbody');
      for (let id = start; id < Math.min(vocab, start + 7); id++) {
        const tr = el('tr'), th = el('th');
        tr.setAttribute('data-selected', String(id === selected));
        const label = id + ' · ' + word(tokenizer, id);
        const b = button(label, () => selectId(id), 'embedding-head-button');
        b.title = label;
        b.setAttribute('aria-pressed', String(id === selected));
        th.append(b);
        tr.append(th);
        const row = rowOf(table, id);
        for (let col = fromColumn; col < end; col++) {
          const cell = el('td'), value = row[col];
          const color = value < 0 ? '--violet' : '--mint';
          const strength = Math.min(100, Math.round(100 * Math.abs(value) / (heatBound || 1)));
          cell.style.backgroundColor = 'color-mix(in srgb,var(' + color + ') ' + strength + '%,var(--subtle))';
          cell.title = '编号 ' + id + ' · 第 ' + (col + 1) + ' 维 · ' + value.toFixed(5);
          cell.setAttribute('aria-label', cell.title);
          tr.append(cell);
        }
        body.append(tr);
      }
      const thead = el('thead');
      thead.append(head);
      heat.replaceChildren(thead, body);
      earlier.disabled = fromColumn === 0;
      later.disabled = end === width;
      rangeText.textContent = '列 ' + (fromColumn + 1) + '–' + end + ' / ' + width;
    }

    function selectId(id) {
      stop();
      selected = id;
      const name = word(tokenizer, id);
      range.value = String(id);
      output.value = String(id);
      const row = rowOf(table, id);
      const preview = Array.from(row.subarray(0, Math.min(2, width)), v => v.toFixed(3)).join('，');
      stages[0].strong.textContent = '「' + name + '」';
      stages[1].strong.textContent = '编号 ' + id;
      stages[2].strong.textContent = '[' + preview + (width > 2 ? '，…' : '') + ']';
      phase(2);
      examples.forEach((item, i) => exampleButtons[i].setAttribute('aria-pressed', String(item === id)));
      drawHeat();
      chartTitle.textContent = '「' + name + '」的 ' + width + ' 维向量';
      vector.update(row, {labels: Array.from({length: width}, (_, j) => String(j + 1)), yDomain: [-heatBound, heatBound]});
      const [x, y] = map.mark(id);
      coordinate.textContent = '绿圈为「' + name + '」（编号 ' + id + '），横坐标 ' + x.toFixed(4) + '，纵坐标 ' + y.toFixed(4) + '。点选蓝点也能查回原来的向量。';
    }

    function changeTable() {
      current.textContent = table !== live ? '随机初始化对照 · 种子 42' : entry.trained ? '当前模型 · 训练了 ' + int(entry.steps) + ' 步' : '当前模型 · 随机初始化';
      // 样本与投影轴均来自当前实验室模型；切换随机对照时也沿用同一中心和坐标方向。
      const stats = table === live ? currentStats : baselineStats;
      map = makeMap(mapHolder, fit.ids, stats.coordinates, tokenizer, selectId, extent);
      mapNote.textContent = '从 ' + int(vocab) + ' 行中等间距选出 ' + fit.ids.length + ' 行，用全部 ' + width + ' 个分量定轴。两轴合计保留这批' + (entry.trained ? '训练后' : '随机') + '向量差异的 ' + (100 * fit.fraction).toFixed(1) + '%。图上的邻居在其他方向仍可能相隔很远。' +
        (entry.trained ? ' 随机对照用固定种子 42 另行生成，可以与当前权重比较。两张表共用投影坐标轴和热力图色标。' : ' 随机初始化时，点的位置由随机数决定。');
      selectId(selected);
    }

    setCleanup(() => { stop(); vector.destroy(); });
    changeTable();
    return [lookup, projection, sharing(entry, vocab, width)];
  }

  function sharing(entry, vocab, width) {
    // model/model_minimind.py 第 246–247、253 行：无偏置线性层按行点积；共享后两端只占一份参数。
    const tied = entry.model.lm_head.weight === entry.model.model.embed_tokens.weight;
    const diagram = el('div', 'embedding-block');
    const metrics = el('div', 'embedding-totals');
    function draw(on) {
      diagram.setAttribute('data-tied', String(on));
      diagram.replaceChildren(el('strong', '', on ? '读入 → 表 E ← 输出打分' : '读入 → 表 E　　输出打分 → 表 W'),
        el('small', 'embedding-sub', on ? '读到一个词元时取 E 的一行。预测时，E 的每一行都给对应的候选词元打分。' : '读入时用 E 查行。预测时用另一张同样大小的 W 打分，两张表各自学习。'));
      const size = vocab * width;
      metrics.replaceChildren(ui.metric('输入表与输出头合计', int(size * (on ? 1 : 2)), (on ? '1 张' : '2 张') + ' × ' + int(vocab) + ' 行 × ' + width + ' 列'),
        ui.metric('相对两张独立表省下', int(on ? size : 0), '个可训练参数'));
    }
    const panel = el('div', 'embedding-share');
    panel.append(ui.toggle({label: '模拟共享输入与输出权重', checked: tied, onChange: draw}), diagram, metrics);
    draw(tied);
    return ui.card('输入的词典，也能给输出打分',
      el('p', '', '输出头（lm_head）拿到读完整段上下文后的向量，让它与每个候选词元的一行数字做点积（Dot Product）。对应分量两两相乘再加起来，就是那个候选词元的分数。'),
      panel, el('p', 'embedding-sub', '真实模型当前' + (tied ? '开启' : '关闭') + '权重共享（tie_word_embeddings）。开关只演算参数量。MiniMind 默认的 6,400 行 × 768 列共享后能省下 4,915,200 个参数。'));
  }

  function sources() {
    const box = ui.card('对应源码');
    box.classList.add('embedding-source');
    box.append(MM.codeview.create(modelPath, {start: 204, end: 207, highlight: [206], notes: {206: '为每个词元编号分配一行，列数等于模型宽度。'}}),
      MM.codeview.create(modelPath, {start: 217, end: 219, highlight: [219], notes: {219: '拿输入编号查表，取出各位置的起始向量。'}}),
      MM.codeview.create(modelPath, {start: 245, end: 253, highlight: [246, 247, 253],
        notes: {247: '开启共享时，输入表与输出头引用同一个权重。', 253: '用输出头逐个为候选词元打分。'}}));
    return box;
  }

  MM.registerChapter({
    id: 'embedding', order: 3, group: '模型结构', title: '词嵌入 Embedding',
    subtitle: '用一个词元编号查出一行数字，再看这行数字怎样参与预测。',
    render(container) {
      leaveChapter();
      addStyle();
      const page = el('article', 'embedding-page');
      const hero = ui.card('一句话理解', el('p', '', '词嵌入（Embedding）像一本按编号翻页的词典，每个词元都能翻到自己的一页，上面写着模型在训练中学习的一串数字。'));
      hero.classList.add('embedding-hero');
      const work = el('div', 'embedding-lab');
      page.append(hero, ui.card('编号怎样变成向量？',
        el('p', '', '分词器给每个词元（Token）一个编号。嵌入表（Embedding Table）有“词表大小 × 模型宽度”这么多格子。拿编号取出一整行，这行有次序的数字叫向量（Vector）。同一个词元出现在句中两次，就会查到同一行。后面的注意力层再把上下文的信息加进来。')),
        work, sources(), ui.tasks([
          {question: '选一个词元，换到别处，再回来。向量会变吗？', answer: '只要还是同一张嵌入表，同一个编号每次取出的整行数字都一样。点击“播放查表”，可以看到词元、编号、向量的对应顺序。'},
          {question: '换到后一组列，为什么词元和散点都留在原位？', answer: '翻页只换了热力图显示的列。完整向量的全部分量始终参与二维投影，坐标也就相同。'},
          {question: '两个邻近的点，一定就是意思相近的词吗？', answer: '二维图只保留一部分差异。对照热力图和完整向量能检查其他分量。随机表还没有从语料中学过用法，所以随机的邻近也很常见。'},
          {question: '打开权重共享，为什么正好能省下一整张表？', answer: '读入要查行，输出要用每行打分。共享后两个操作指向同一块权重，省下的参数量就是词元个数乘以每行宽度。'}
        ]), ui.next('rmsnorm', '编号选出一行数字。下一章把这行数的整体大小调到相近尺度，看看哪些差别还能保留。'));
      container.append(page);
      let release = () => {};
      function load(entry) {
        release();
        release = () => {};
        work.replaceChildren();
        if (!entry) {
          work.append(ui.card('实验模型尚未就绪', ui.link('trainlab', '前往训练实验室', 'btn btn-quiet', 'arrow')));
          return;
        }
        const setCleanup = cleanup => { release = cleanup; };
        work.append(ui.card('正在计算词元的投影坐标…'));
        prepareTables(entry, prepared => work.replaceChildren(...dataReadout(entry, prepared, setCleanup)), setCleanup);
      }
      const unsubscribe = MM.lab.onChange(load);
      leaveChapter = () => { unsubscribe(); release(); };
      load(MM.lab.get());
    },
    destroy() { leaveChapter(); leaveChapter = () => {}; }
  });
})();
