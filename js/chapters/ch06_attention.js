// 注意力实验：读取共享模型的真实逐头矩阵，对比分组查询的成本，并逐词元验证键值缓存。
(() => {
  'use strict';
  const {ui, engine} = MM;
  const {el} = ui;
  const sourcePath = 'model/model_minimind.py';
  const limit = 12;
  const format = n => n.toLocaleString('zh-CN');
  const pct = n => (n * 100).toFixed(1) + '%';
  const valueText = n => n === -Infinity ? '−∞' : Number(n.toPrecision(5)).toString();
  const byteText = n => n < 1024 ? n + ' B' : n < 1048576 ? +(n / 1024).toFixed(2) + ' KiB' : +(n / 1048576).toFixed(2) + ' MiB';
  const visible = s => s.replace(/ /g, '␠').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '␍');
  const steps = [
    ['q', '查询 Q', '查询（Query）表示这个位置想找什么。输入经 Q 投影、头内归一化和旋转位置编码后，得到这里的一行。'],
    ['k', '键 K', '键（Key）是供查询匹配的线索，也经过头内归一化和位置旋转。同一组查询头在这里读到完全相同的键。'],
    ['v', '值 V', '值（Value）是匹配成功后实际取回的内容。V 由输入单独投影得到，保留自己的数值。'],
    ['rawScores', '点积', '横向选一个位置，把它的键与纵向位置的查询逐项相乘，再把乘积加起来。分数越高，两个向量就越匹配。'],
    ['scores', '缩放', '点积除以头宽的平方根，避免许多维相加后分数拉开得太远。温度实验再把分数除以 T，T = 1 时与源码一致。'],
    ['maskedScores', '因果掩码', '开启因果掩码（Causal Mask）时，右上方的未来位置一律记为负无穷。下一步会把这些位置的权重变成零。'],
    ['probs', '注意力权重', '逐行做指数归一化（Softmax），每个提问位置都有 100% 的注意力可分。点一格，看这一份给了谁。'],
    ['context', '加权取值', '把每个位置的值向量乘上分给它的权重，再逐维相加。每个头都得到一份带有上文信息的向量。'],
    ['output', '合并输出', '拼起同一位置各个头取回的向量，再经过输出投影。现在每行恢复到模型宽度，可以加回残差流。']
  ];
  let dispose;

  function styleOnce() {
    if (document.getElementById('style-attention')) return;
    const style = el('style');
    style.id = 'style-attention';
    style.textContent = `
      .attention-intro{background:linear-gradient(115deg,color-mix(in srgb,var(--mint) 9%,var(--surface)),var(--surface) 75%)}
      .attention-intro h2{font-size:13px;color:var(--mint)}.attention-intro .attention-lead{font-size:clamp(19px,2vw,25px);font-weight:600;line-height:1.55;color:var(--text)}
      .attention-principle{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-top:12px;color:var(--muted);font-size:13px}
      .attention-principle b,.attention-tag{padding:3px 9px;border-radius:5px;background:var(--subtle);font-weight:600;color:var(--body)}
      .attention-lab,.attention-groups,.attention-cache{display:grid;gap:14px;min-width:0}.attention-lab>h2,.attention-groups>h2,.attention-cache>h2{margin:0}
      .attention-note,.attention-meta,.attention-axis{font-size:13px;color:var(--muted)}.attention-meta{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
      .attention-note:empty{display:none}.attention-settings{display:grid;grid-template-columns:1fr 1fr 1.3fr auto;align-items:center;gap:14px}
      .attention-stagebar,.attention-tools,.attention-track{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
      .attention-stagebar{border-block:1px solid var(--line-soft);padding:10px 0}
      .attention-step{border:1px solid transparent;background:transparent;border-radius:5px;color:var(--muted);padding:5px 8px;font-size:13px}
      .attention-step:hover{background:var(--subtle);color:var(--text)}.attention-step[aria-pressed=true]{border-color:var(--mint);color:var(--mint);background:color-mix(in srgb,var(--mint) 8%,var(--panel))}
      .attention-inspect{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(235px,.95fr);gap:14px;align-items:start}
      .attention-sheet,.attention-focus{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:14px;min-width:0}
      .attention-sheet h3,.attention-focus h3{font-size:15px}.attention-sheet header,.attention-focus header{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
      .attention-matrix svg{display:block;width:100%;max-height:430px;min-height:100px;color:var(--body);font:11px var(--mono);cursor:crosshair;touch-action:manipulation}
      .attention-matrix{margin:12px 0 6px}.attention-readout{padding:9px 11px;margin:8px 0;background:var(--subtle);border-left:2px solid var(--mint);border-radius:4px;overflow-wrap:anywhere;font:13px/1.7 var(--mono)}
      .attention-focus .field{margin:9px 0}.attention-focus .mm-chart{margin-bottom:0}
      .attention-legend{display:flex;align-items:center;gap:7px;flex-wrap:wrap;color:var(--muted);font-size:11px}
      .attention-gradient{width:58px;height:7px;border-radius:3px;background:linear-gradient(90deg,var(--violet),var(--subtle),var(--mint))}
      .attention-gradient[data-prob=true]{background:linear-gradient(90deg,var(--subtle),var(--mint))}
      .attention-page .btn,.attention-tools .btn{font-size:12px;min-height:30px;padding:3px 10px}.attention-page{display:flex;gap:8px;align-items:center;justify-content:flex-end;margin-top:6px}
      .attention-settings3,.attention-metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.attention-routes{display:flex;flex-wrap:wrap;gap:10px}
      .attention-route{flex:1 1 92px;min-width:0;padding:8px;border:1px solid var(--border);border-top:2px solid var(--attention-route-color);border-radius:7px;text-align:center;background:var(--panel)}
      .attention-route strong{font:600 14px var(--mono);color:var(--attention-route-color)}.attention-queries{display:flex;gap:4px;justify-content:center;flex-wrap:wrap;margin-top:6px;border-top:1px solid var(--border);padding-top:8px}
      .attention-queries span{padding:1px 6px;background:var(--subtle);border-radius:4px;font:12px/1.8 var(--mono)}
      .attention-tablewrap{overflow-x:auto}.attention-compare{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
      .attention-compare th,.attention-compare td{padding:7px 9px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
      .attention-compare th:first-child{text-align:left}.attention-compare tr[data-match=true]{color:var(--mint);background:color-mix(in srgb,var(--mint) 5%,var(--surface))}
      .attention-cache-row{display:flex;align-items:center;gap:8px;margin:8px 0}.attention-cache-row>b{flex:0 0 54px;color:var(--body);font:600 13px var(--mono)}
      .attention-slot{min-width:32px;text-align:center;padding:4px 7px;color:var(--muted);border:1px dashed var(--border);border-radius:5px;font-size:13px}
      .attention-slot[data-state=old]{color:var(--blue);background:color-mix(in srgb,var(--blue) 10%,var(--panel));border:1px solid var(--border)}
      .attention-slot[data-state=new]{color:var(--mint);background:color-mix(in srgb,var(--mint) 14%,var(--panel));border:1px solid var(--mint)}
      .attention-source details+details{margin-top:8px}.attention-source summary{padding:5px 0}.attention-source .codeview{margin-top:7px}
      @media(max-width:1050px){.attention-settings{grid-template-columns:1fr 1fr}.attention-inspect{grid-template-columns:minmax(0,1.45fr) minmax(195px,1fr)}}
      @media(max-width:700px){.attention-inspect,.attention-settings3{grid-template-columns:1fr}.attention-metrics{grid-template-columns:repeat(auto-fit,minmax(125px,1fr))}}
    `;
    document.head.append(style);
  }

  function button(label, fn, cls = 'btn btn-quiet') {
    const b = el('button', cls, label);
    b.type = 'button';
    b.addEventListener('click', fn);
    return b;
  }

  function svg(tag, attributes, label) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, v] of Object.entries(attributes)) node.setAttribute(key, String(v));
    if (label !== undefined) node.textContent = label;
    return node;
  }

  function intro() {
    const flow = el('div', 'attention-principle');
    flow.append(el('b', '', '查询 Q 与键 K 做点积'), '→ 决定读谁 →', el('b', '', '注意力权重 × 值 V'), '→ 取回各处的信息');
    const card = ui.card('一句话理解', el('p', 'attention-lead', '每个词元都能提一个问题，再按匹配程度，从上文各取一份答案。'), flow);
    card.classList.add('attention-intro');
    return card;
  }

  // 常用小配置直接前向。大模型在算子之间让出主线程，切换输入时丢弃旧任务。
  function inference(entry) {
    const {model, config} = entry;
    let timer;
    function cancel() { clearTimeout(timer); }
    function run(ids, options, done) {
      cancel();
      const opts = {...options, training: false, lastTokenOnly: true};
      const h = config.hidden_size, inner = config.use_moe ? config.moe_intermediate_size * config.num_experts_per_tok : config.intermediate_size;
      const work = ids.length * h * (4 * h + 3 * inner) * config.num_hidden_layers + h * config.vocab_size;
      if (work < 3500000) {
        done(engine.noGrad(() => model.forward(ids, opts)));
        return;
      }
      const job = model.forwardSteps(ids, opts);
      function advance() {
        const start = performance.now();
        let result;
        engine.noGrad(() => {
          do { result = job.next(); } while (!result.done && performance.now() - start < 10);
        });
        if (result.done) done(result.value);
        else timer = setTimeout(advance, 0);
      }
      advance();
    }
    return {run, cancel};
  }

  // 第 113–134 行：引擎的跟踪张量已按头排列；最后的输出投影已经合并所有头。
  function matrixRows(tensor, head) {
    const [rows, cols] = tensor.shape.slice(-2);
    const offset = tensor.shape.length === 4 ? head * rows * cols : 0;
    return Array.from({length: rows}, (_, i) => tensor.data.subarray(offset + i * cols, offset + (i + 1) * cols));
  }

  function extent(matrix) {
    let maximum = 0;
    for (const row of matrix) for (const n of row) if (Number.isFinite(n)) maximum = Math.max(maximum, Math.abs(n));
    return maximum;
  }

  function shortToken(s) {
    const chars = Array.from(s);
    return chars.length <= 3 ? s : chars.slice(0, 2).join('') + '…';
  }

  // 格子显示真实值；有掩码的格子单列处理，以便与恰好为零的点积区分。
  function drawMatrix(matrix, {labels, pair, prob, peak, row, col, first, last, onPick}) {
    const x0 = 51, y0 = 27, dx = 48, dy = 29;
    const width = x0 + dx * (last - first), height = y0 + dy * labels.length + 4;
    const graph = svg('svg', {viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': '热力图，行是句中位置，颜色深浅表示数值大小'});
    graph.append(svg('title', {}, '点击格子查看它的数值与计算含义'));
    for (let c = first; c < last; c++) {
      graph.append(svg('text', {x: x0 + (c - first + .5) * dx, y: 17, 'text-anchor': 'middle', fill: 'currentColor'}, pair ? (c + 1) + '·' + shortToken(labels[c]) : c + 1));
    }
    matrix.forEach((values, r) => {
      graph.append(svg('text', {x: x0 - 5, y: y0 + (r + .64) * dy, 'text-anchor': 'end',
        fill: r === row ? 'var(--mint)' : 'currentColor'}, (r + 1) + '·' + shortToken(labels[r])));
      for (let c = first; c < last; c++) {
        const n = values[c], masked = !Number.isFinite(n), strength = Math.min(1, Math.abs(n) / (peak || 1));
        const x = x0 + (c - first) * dx, y = y0 + r * dy;
        const group = svg('g', {});
        const title = (r + 1) + '·' + labels[r] + ' × ' + (pair ? (c + 1) + '·' + labels[c] : '第 ' + (c + 1) + ' 维') + ' = ' + valueText(n);
        group.append(svg('title', {}, title));
        // 使用主题色叠加透明度，在所有矩阵中保持零点和正负颜色一致。
        group.append(svg('rect', {x, y, width: dx-2, height: dy-2, rx: 3, fill: 'var(--subtle)'}));
        if (!masked) group.append(svg('rect', {x, y, width: dx-2, height: dy-2, rx: 3,
          fill: n < 0 ? 'var(--violet)' : 'var(--mint)', opacity: strength}));
        const compact = masked ? '−∞' : prob ? (n * 100).toFixed(n === 0 || n === 1 ? 0 : 1) + '%' :
          (Math.abs(n) < .01 && n !== 0 ? n.toExponential(0) : n.toFixed(2));
        group.append(svg('text', {x: x + dx/2-1, y: y+18, 'text-anchor': 'middle', fill: !masked && strength > .55 ? 'var(--bg)' : 'var(--text)'}, compact));
        if (r === row && c === col) group.append(svg('rect', {x: x+.8, y: y+.8, width: dx-3.6, height: dy-3.6, rx: 3,
          fill: 'none', stroke: 'var(--amber)', 'stroke-width': 2.3}));
        group.addEventListener('click', () => onPick(r, c));
        graph.append(group);
      }
    });
    return graph;
  }

  function inspector(entry) {
    const {config, tokenizer} = entry, job = inference(entry);
    let ids = [], labels = [], traces, layer = 0, head = 0, step = 6, row = 0, col = 0, temperature = 1, causal = true;
    let keyColumn = 0, featureColumn = 0;
    const isPositionMatrix = index => index >= 3 && index <= 6;
    const settings = el('div', 'attention-settings'), stages = el('div', 'attention-stagebar');
    const sheet = el('div', 'attention-sheet'), matrix = el('div', 'attention-matrix');
    matrix.tabIndex = 0;
    matrix.setAttribute('aria-label', '矩阵读数。方向键可选择相邻格子。');
    const matrixName = el('h3'), shape = el('span', 'attention-tag'), axes = el('p', 'attention-axis');
    const heading = el('header'), legend = el('div', 'attention-legend'), page = el('div', 'attention-page');
    heading.append(matrixName, shape);
    sheet.append(heading, axes, matrix, legend, page);
    const focus = el('div', 'attention-focus'), rowChoice = el('div'), readout = el('p', 'attention-readout'), meaning = el('p', 'attention-note');
    const weights = MM.charts.bar([], {title: '选中位置给各词元的注意力', height: 145, yDomain: [0, 100]});
    focus.append(el('h3', '', '读一个格子'), rowChoice, readout, meaning, el('h3', '', '这一行的注意力（%）'), weights);
    const desk = el('div', 'attention-inspect'), description = el('p', 'attention-note'), message = el('p', 'attention-note');
    desk.append(sheet, focus);
    const numbered = (n, prefix, suffix = '') => Array.from({length:n}, (_, i) => ({value:i, label:prefix + (i + 1) + suffix}));
    settings.append(
      ui.select({label:'观察哪一层', options:numbered(config.num_hidden_layers, '第 ', ' 层'), value:0, onChange:v => { layer=Number(v); refresh(); }}),
      ui.select({label:'观察哪个查询头', options:numbered(config.num_attention_heads, 'Q'), value:0, onChange:v => { head=Number(v); refresh(); }}),
      ui.slider({label:'注意力温度 T', min:.25, max:3, step:.05, value:1, format:v => Number(v).toFixed(2), onChange:v => { temperature=v; calculate(); }}),
      ui.toggle({label:'因果掩码 · 遮住未来', checked:true, onChange:v => { causal=v; calculate(); }})
    );
    const stageButtons = steps.map(([,name], index) => button(name, () => {
      // 沿点积、缩放、遮挡、权重追踪同一个词对；回到向量时保留原先的维度。
      if (isPositionMatrix(step)) keyColumn = col;
      else featureColumn = col;
      step = index;
      col = isPositionMatrix(step) ? keyColumn : featureColumn;
      refresh();
    }, 'attention-step'));
    stages.append(...stageButtons);
    const help = el('p', 'attention-note', '温度作用于每一层。在第一层可以单独看分数缩放；后面的层还会收到上游改变后的向量。关闭遮挡，看句首能否读到句尾。');
    const controls = el('div', 'attention-lab');
    controls.append(settings, help, stages, description, message, desk);

    function pick(r, c) {
      row = r; col = c;
      const select = rowChoice.querySelector('select');
      if (select) select.value = String(row);
      refresh();
    }

    function refresh() {
      stageButtons.forEach((b,i) => b.setAttribute('aria-pressed', String(i === step)));
      description.textContent = steps[step][2];
      if (!traces) return;
      const trace = traces[layer].attention, key = steps[step][0];
      const values = matrixRows(trace[key], head);
      const pair = isPositionMatrix(step), prob = key === 'probs';
      col = Math.min(col, values[0].length-1);
      const span = pair ? values[0].length : 8;
      const first = Math.floor(col / span) * span, last = Math.min(first+span, values[0].length);
      const queriesPerKV = config.num_attention_heads / config.num_key_value_heads;
      const kv = Math.floor(head / queriesPerKV) + 1;
      const peak = prob ? 1 : extent(values);
      const scale = !prob && pair ? Math.max(extent(matrixRows(trace.rawScores, head)), extent(matrixRows(trace.scores, head))) : peak;
      matrixName.textContent = steps[step][1] + (step === 8 ? ' · 全部头' : [1,2].includes(step) ? ' · KV' + kv : ' · Q' + (head+1));
      shape.textContent = values.length + ' × ' + values[0].length;
      axes.textContent = pair ? '纵向是提问的位置，横向是被读取的位置。' : '纵向是词元位置，横向是向量的各个维度。';
      matrix.replaceChildren(drawMatrix(values, {labels, pair, prob, peak:scale, row, col, first, last, onPick:pick}));
      const gradient = el('i', 'attention-gradient');
      gradient.setAttribute('data-prob', String(prob));
      legend.replaceChildren(el('span', '', prob ? '0%' : valueText(-scale)), gradient, el('span', '', prob ? '100%' : valueText(scale)),
        el('span', '', '金框为选中格 · 方向键可移动'));
      page.replaceChildren();
      if (values[0].length > span) {
        const prev = button('前一组维度', () => pick(row, first - span)), next = button('后一组维度', () => pick(row, last));
        prev.disabled = first === 0; next.disabled = last === values[0].length;
        page.append(prev, el('span','attention-note', (first+1) + '–' + last + ' 维'), next);
      }
      const actual = values[row][col], who = '第 ' + (row+1) + ' 格「' + labels[row] + '」';
      const from = '第 ' + (col+1) + ' 格「' + labels[col] + '」';
      readout.textContent = who + (pair ? ' → ' + from : ' · 第 ' + (col+1) + ' 维') + ' = ' + (prob ? pct(actual) : valueText(actual));
      const probabilities = matrixRows(trace.probs, head)[row];
      const factor = 1/(Math.sqrt(config.head_dim)*temperature);
      if (pair) {
        const raw = matrixRows(trace.rawScores, head)[row][col];
        const scaled = matrixRows(trace.scores, head)[row][col];
        if (key === 'rawScores') {
          const q = matrixRows(trace.q,head)[row], k = matrixRows(trace.k,head)[col];
          meaning.textContent = '第一维贡献 ' + valueText(q[0]) + ' × ' + valueText(k[0]) + '。全部 ' + q.length + ' 维的乘积相加，得到 ' + valueText(raw) + '。';
        } else if (key === 'scores') {
          meaning.textContent = '把点积 ' + valueText(raw) + ' 乘以 1 / (√' + config.head_dim + ' × ' + temperature + ') ≈ ' + valueText(factor) + '，就得到 ' + valueText(scaled) + '。';
        } else if (causal && col > row) meaning.textContent = '这个键在提问位置之后。缩放分数 ' + valueText(scaled) + ' 被遮成 −∞，因此分到的权重为 0%。';
        else meaning.textContent = '这个位置可见。它的缩放分数为 ' + valueText(scaled) + '，与同一行的其他可见位置竞争后，分到 ' + pct(probabilities[col]) + '。';
      } else if (key === 'context') {
        const strongest = probabilities.indexOf(Math.max(...probabilities)), v = matrixRows(trace.v,head)[strongest][col];
        meaning.textContent = '权重最高的是第 ' + (strongest+1) + ' 格，它贡献 ' + pct(probabilities[strongest]) + ' × ' + valueText(v) + '。把每格在这一维的贡献加起来，得到 ' + valueText(actual) + '。';
      } else if (key === 'output') meaning.textContent = '输出投影把各个头的特征重新组合。上面的格子是这一位置送回残差流的第 ' + (col+1) + ' 维。';
      else if (key === 'q') meaning.textContent = '这个数属于 Q' + (head+1) + '。它会与每个键在同一维的数相乘，参与点积。';
      else {
        const group = queriesPerKV === 1 ? 'Q' + (head+1) + ' 单独读取这份数值。' :
          '从 Q' + ((kv-1)*queriesPerKV+1) + ' 到 Q' + (kv*queriesPerKV) + ' 共享它。切换到同组的另一个查询头，再读同一格。';
        meaning.textContent = '这个数来自 KV' + kv + '。' + group;
      }
      weights.update(Array.from(probabilities, n=>100*n), {labels:labels.map((s,i)=>(i+1)+'·'+shortToken(s))});
    }

    matrix.addEventListener('keydown', e => {
      if (!traces) return;
      const width = traces[layer].attention[steps[step][0]].shape.at(-1);
      const moves = {ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]};
      if (!moves[e.key]) return;
      e.preventDefault();
      const [dr,dc] = moves[e.key];
      pick(Math.max(0, Math.min(labels.length-1,row+dr)), Math.max(0, Math.min(width-1,col+dc)));
    });

    function calculate() {
      job.cancel();
      traces = null;
      desk.hidden = true;
      if (!ids.length) { message.textContent = '请写下词表里有的词元，或点“换成语料示例”。'; refresh(); return; }
      message.textContent = '正在计算当前句子的注意力…';
      // 第 128 行的标准缩放再除以实验温度；显式关闭 dropout，以便可靠地比较。
      job.run(ids, {collect:true, causal, attentionScale:1/(temperature*Math.sqrt(config.head_dim))}, result => {
        traces = result.trace.layers;
        desk.hidden = false; message.textContent = '';
        refresh();
      });
    }

    function setIds(next) {
      ids = next; labels = ids.map(id => visible(tokenizer.tokenText(id)) || '空');
      row = Math.floor(ids.length/2);
      col = keyColumn = featureColumn = 0;
      rowChoice.replaceChildren(ui.select({label:'选择词元位置', options:labels.map((s,i)=>({value:i,label:(i+1)+' · '+s})), value:row,
        onChange:v=>{row=Number(v);refresh();}}));
      calculate();
    }
    return {controls, setIds, destroy(){job.cancel(); weights.destroy();}};
  }

  function structure(config) {
    const width = config.hidden_size, layers = config.num_hidden_layers;
    const choices = Array.from({length: Math.max(16,config.num_attention_heads)}, (_,i)=>i+1)
      .filter(n => width % (2*n) === 0 || n === config.num_attention_heads);
    const divisors = n => Array.from({length:n}, (_,i)=>i+1).filter(k=>n%k===0);
    let heads = config.num_attention_heads, kv = config.num_key_value_heads, length = 128;
    const headWidth = () => heads === config.num_attention_heads ? config.head_dim : width / heads;
    const kvField = el('div'), settings = el('div','attention-settings3'), diagram = el('div','attention-routes');
    const metrics = el('div','attention-metrics'), table = el('div','attention-tablewrap'), caption = el('p','attention-note');
    const groupCard = ui.card('多少个查询头共读一份键和值？',
      el('p','attention-note', '分组查询注意力（Grouped Query Attention，GQA）让多个查询头共享一组键和值。拖动滑块重新分组，下表按同一模型宽度和层数比较开销。上面的热力图使用当前模型的原始权重。'),
      settings, diagram, caption, metrics, table);
    groupCard.classList.add('attention-groups');
    function discrete(label, choices, value, onChange) {
      const field = ui.slider({label, min:0, max:choices.length-1, value:choices.indexOf(value),
        format:i=>String(choices[i]), onChange:i=>onChange(choices[i])});
      const input = field.querySelector('input');
      input.disabled = choices.length === 1;
      input.setAttribute('aria-valuetext', String(value));
      input.addEventListener('input', ()=>input.setAttribute('aria-valuetext',String(choices[input.valueAsNumber])));
      return field;
    }
    function setKVField() {
      const options = divisors(heads);
      if (!options.includes(kv)) kv = options.filter(n=>n<=kv).at(-1);
      kvField.replaceChildren(discrete('独立的键值头数 KV', options, kv, n=>{kv=n; draw();}));
    }
    settings.append(discrete('查询头数 Q', choices, heads, n=>{heads=n; setKVField(); draw();}), kvField,
      ui.slider({label:'估算缓存的词元数', min:1,max:1024,step:1,value:length,onChange:n=>{length=n;draw();}}));
    // 第 100–105 行包括 q_norm/k_norm 各 d 个参数；第 120–124 行在 repeat_kv 以前缓存。
    function cost(k) {
      const d = headWidth();
      const count = engine.countParams({...config, num_attention_heads:heads, num_key_value_heads:k, head_dim:d});
      return {params:count.perLayer.attention, bytes:2*layers*length*k*d*2};
    }
    function draw() {
      const rep = heads / kv, d = headWidth(), palette = ['mint','blue','violet','amber','pink'];
      diagram.replaceChildren();
      for (let g=0; g<kv; g++) {
        const block = el('div','attention-route'), list = el('div','attention-queries');
        block.style.setProperty('--attention-route-color','var(--'+palette[g%palette.length]+')');
        block.append(el('strong','','KV'+(g+1)),list);
        for (let n=0; n<rep; n++) list.append(el('span','','Q'+(g*rep+n+1)));
        diagram.append(block);
      }
      caption.textContent = '每个 KV 头供 '+rep+' 个连续的 Q 头读取（'+heads+' ÷ '+kv+'）。源码用 repeat_kv 展开给各个头，缓存里只存 '+kv+' 份。';
      const current = cost(kv);
      const projections = 'Q 与输出 ' + format(2 * width * heads * d) + '，K 与 V ' + format(2 * width * kv * d) +
        '，归一化 ' + format(2 * d);
      const cacheShape = layers + ' 层 × ' + length + ' 个词元 × ' + kv + ' 组 × ' + d + ' 维，键和值各一份，每个数占 2 字节（FP16）。';
      metrics.replaceChildren(ui.metric('每个头的宽度',d+' 维','模型宽度 '+width),
        ui.metric('每层注意力参数',format(current.params),projections),
        ui.metric('单条序列的全部层 KV 缓存',byteText(current.bytes),cacheShape));
      const grid=el('table','attention-compare'), header=el('tr');
      for (const h of ['注意力结构','键值头数','每层注意力参数','全部层 KV 缓存']) header.append(el('th','',h));
      grid.append(header);
      const middle=divisors(heads).filter(n=>n>1&&n<heads);
      const gqa=kv>1&&kv<heads ? kv : middle.at(-1);
      for (const [name,k] of [['多头（MHA）',heads],['分组查询（GQA）',gqa],['多查询（MQA）',1]]) {
        const row=el('tr');
        row.setAttribute('data-match',String(k===kv)); row.append(el('th','',name));
        if (k) { const v=cost(k); for (const cell of [k,format(v.params),byteText(v.bytes)]) row.append(el('td','',cell)); }
        else { const cell=el('td','','当前查询头数无法分出介于两者之间的组');cell.colSpan=3;row.append(cell); }
        grid.append(row);
      }
      table.replaceChildren(grid);
    }
    setKVField(); draw();
    return groupCard;
  }

  function cacheExperiment(entry) {
    const job = inference(entry);
    let ids=[], past=null, seen=0, difference=null, playing=false, busy=false, timer;
    const track=el('div','attention-sheet'), stats=el('div','attention-metrics'), report=el('p','attention-note');
    const progress=el('p','attention-note'), tools=el('div','attention-tools');
    const advance=button('读入下一个词元', next, 'btn btn-primary');
    const auto=button('自动播放', togglePlay), reset=button('从头开始', ()=>setIds(ids));
    tools.append(advance,auto,reset);
    const panel=ui.card('键值缓存（KV Cache）怎样逐格增长？',
      el('p','attention-note','让刚才的句子逐个词元到达，模拟生成时的读入顺序。此处固定开启因果掩码、温度为 1，旧位置的键和值可以留到下一步继续使用。'),
      tools, track, progress, stats, report);
    panel.classList.add('attention-cache');
    function paint() {
      const tags=ids.map(id=>visible(entry.tokenizer.tokenText(id)));
      track.replaceChildren();
      for (const [kind,name] of [['q','本次 Q'],['k','缓存 K'],['v','缓存 V']]) {
        const line=el('div','attention-cache-row'), slots=el('div','attention-track');
        line.append(el('b','',name),slots);
        tags.forEach((token,i)=>{
          const fresh=i===seen-1, old=i<seen-1&&kind!=='q';
          const slot=el('span','attention-slot',fresh||old ? shortToken(token) : '·');
          slot.setAttribute('data-state',fresh?'new':old?'old':'empty');
          slot.title='第 '+(i+1)+' 格「'+token+'」 · '+(fresh?'本步新算':old?'复用旧值':'本步未计算');
          slots.append(slot);
        });
        track.append(line);
      }
      progress.textContent = seen ? '已读 '+seen+' / '+ids.length+' 格。蓝色格沿用旧值，绿色格是新写入的值；新查询读取从第 1 格到第 '+seen+' 格的键。'
        : ids.length ? '缓存为空。点击“读入下一个词元”，观察第一个查询、键和值同时出现。' : '输入有词元的句子后即可开始。';
      // 第 128 行先算完整点积矩阵，再加掩码。这里精确数一层所有头的 Q·K 点积，而非整网耗时。
      const heads=entry.config.num_attention_heads;
      const bytes=past ? past.reduce((sum,pair)=>sum+pair[0].data.byteLength+pair[1].data.byteLength,0) : 0;
      stats.replaceChildren(ui.metric('本步有缓存',format(heads*seen)+' 次点积','每头 '+(seen ? 1 : 0)+' 个新查询 × '+seen+' 个键'),
        ui.metric('本步无缓存',format(heads*seen*seen)+' 次点积','每头 '+seen+' 个查询 × '+seen+' 个键'),
        ui.metric('当前实际缓存',byteText(bytes),'所有层的 K、V · 浏览器使用 32 位浮点数'));
      report.textContent = '点积次数按一层全部 '+heads+' 个头、加掩码前的打分矩阵计算。';
      if (difference !== null) {
        report.textContent += '把两种算法对下一个词元的打分逐项比较，差距最大的一项相差 '+valueText(difference)+'。';
      }
      advance.disabled=busy||seen>=ids.length||playing;
      auto.disabled=!ids.length||(!playing&&busy);
      auto.textContent=playing?'暂停':seen===ids.length&&seen?'重新播放':'自动播放';
      reset.disabled=!seen&&!busy&&!playing;
    }
    function next() {
      if (busy||seen>=ids.length) return;
      busy=true; paint();
      // model_minimind.py 第 120–124、270–271 行：只输入新增位置，传回上一次紧凑的 K/V。
      job.run([ids[seen]], {pastKV:past, useCache:true, causal:true}, cached=>{
        job.run(ids.slice(0,seen+1), {causal:true}, full=>{
          past=cached.pastKV; seen++; busy=false; difference=0;
          for (let i=0; i<full.logits.data.length; i++) {
            difference=Math.max(difference,Math.abs(full.logits.data[i]-cached.logits.data[i]));
          }
          if (seen===ids.length) playing=false;
          paint();
          if (playing) timer=setTimeout(next,750);
        });
      });
    }
    function stop() {
      playing=false; clearTimeout(timer);
    }
    function togglePlay() {
      if (playing) {stop();paint();return;}
      if (seen===ids.length) setIds(ids);
      playing=true; next();
    }
    function setIds(nextIds) {
      stop(); job.cancel(); busy=false; ids=nextIds; seen=0; past=null; difference=null; paint();
    }
    return {panel, setIds, destroy(){stop();job.cancel();past=null;}};
  }

  function sources() {
    const block=ui.card('对应源码'); block.classList.add('attention-source');
    function add(title,start,end,highlight,notes,open=false) {
      const fold=el('details'); fold.open=open;
      fold.append(el('summary','',title),MM.codeview.create(sourcePath,{start,end,highlight,notes}));
      block.append(fold);
    }
    add('从 Q、K、V 到注意力输出',111,134,[113,117,119,128,129,131,133],
      {119:'Q 和 K 进入位置旋转；V 保留投影结果。',128:'点积除以每头维数的平方根。',131:'把每行分数转成概率，再按概率汇合 V。'},true);
    add('键值头如何提供给多个查询头',86,105,[89,97,101,102,104,105],
      {89:'每份键和值连续展开给同一组查询头。',105:'两套头内归一化权重各自只占一个头的宽度。'});
    add('生成时下一步读入什么',269,272,[270,271],{271:'从缓存长度开始切输入，只对新增的位置做前向计算。'});
    return block;
  }

  function mount(container, entry, sentence) {
    if (!entry) {
      container.replaceChildren(ui.card('当前模型尚未就绪',ui.link('trainlab','打开训练实验室')));
      return {sentence:()=>sentence,destroy(){}};
    }
    const {tokenizer,config}=entry;
    const explorer=inspector(entry), cache=cacheExperiment(entry);
    const maxTokens = Math.min(limit, config.max_position_embeddings);
    const input=el('input'), inputLabel=el('label','field','输入一句话（最多展示前 '+maxTokens+' 个词元）');
    input.type='text';input.maxLength=256;input.value=sentence??'小禾推开木窗';
    inputLabel.append(input);
    const tag=el('div','attention-meta'), tools=el('div','attention-tools'), status=el('p','attention-note');
    tag.append(el('span','attention-tag',(entry.trained?'已训练 '+entry.steps+' 步':'随机初始化')+' · '+tokenizer.name+'分词器'),
      ui.link('trainlab','打开训练实验室','btn btn-quiet','arrow'));
    function example() {
      const sample=MM.lab.corpusText(entry.corpusId).split(/[。！？\n]/u).find(s=>tokenizer.encode(s).length>=2);
      input.value=sample?.slice(0,40) || Array.from({length:Math.min(6,tokenizer.vocabSize-3)},(_,i)=>tokenizer.tokenText(i+3)).join('');
      update();
    }
    tools.append(button('换成语料示例',example),status);
    const card=ui.card('一句话怎样变成一张注意力图？',tag,inputLabel,tools,explorer.controls);
    card.classList.add('attention-lab');
    const tasks=ui.tasks([
      {question:'选第一行，开关因果掩码。为什么第一格的权重会变？',answer:'开启时，第一个位置只能读自己，权重是 100%。关闭后，后面的词元也能分走注意力。'},
      {question:'选第一层的最后一行，把温度从 3 降到 0.25。注意力会集中到哪里？',answer:'第一层的查询和键保持原值。降低温度会拉大原有的打分差距，让注意力集中到最高分的位置。并列最高分的位置仍会获得相同份额。'},
      {question:'在结构草图上保留 4 个查询头，把键值头从 4 减到 1，会省掉多少缓存？',answer:'每个位置只保存 1 组键和值，缓存变成原来的四分之一。Q 和输出投影仍在，因此注意力参数量缩减的比例更小。'},
      {question:'逐格读入到第 4 步，为什么有缓存时仍要打 4 次分（每头）？',answer:'四份键都能从缓存取得，新查询还得逐一与它们比较。无缓存时连前三个查询也会重算，整块打分矩阵有 16 格。'}
    ]);
    container.replaceChildren(intro(),card,structure(config),cache.panel,sources(),tasks,
      ui.next('ffn','注意力把不同位置的信息汇到一起。下一章沿着其中一个位置，看前馈网络如何选择并加工它的特征。'));
    function update() {
      const original=input.value;
      const all=tokenizer.encode(original);
      const ids=all.slice(0,maxTokens);
      const total=tokenizer.kind==='bpe-subset'?MM.tokenizer.encode(original).length:Array.from(original).length;
      const skipped=Math.max(0,total-all.length);
      const fragments=[ids.length+' 个词元参与计算'];
      if (all.length>maxTokens) fragments.push('已取前 '+maxTokens+' 个');
      if (skipped) fragments.push('词表外跳过 '+skipped+' 个'+(tokenizer.kind==='char'?'字符':'词元'));
      status.textContent=fragments.join(' · ');
      cache.setIds(ids); explorer.setIds(ids);
    }
    input.addEventListener('input',update);
    if (sentence===undefined && tokenizer.encode(input.value).length<2) example(); else update();
    return {sentence:()=>input.value,destroy(){ explorer.destroy();cache.destroy(); }};
  }

  MM.registerChapter({
    id:'attention', order:6, group:'模型结构', title:'注意力 Attention · GQA · KV Cache',
    subtitle:'沿着一个查询头追踪每一份权重，再看看分组和缓存各省下了什么。',
    render(container) {
      dispose?.(); styleOnce();
      let page=mount(container,MM.lab.get());
      const unsubscribe=MM.lab.onChange(entry=>{const sentence=page.sentence(); page.destroy();page=mount(container,entry,sentence);});
      dispose=()=>{unsubscribe();page.destroy();};
    },
    destroy(){dispose?.();dispose=null;}
  });
})();
