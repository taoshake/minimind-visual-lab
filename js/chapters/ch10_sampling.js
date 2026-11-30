// 第 10 章：用同一组候选观察采样各步；也可接入共享模型，逐词元续写并回看每一步。
(() => {
  'use strict';
  const {ui, engine: E} = MM;
  const {el} = ui;
  const words = '山间 河面 树梢 田野 溪边 窗前 小路 屋顶 竹林 湖畔 村口 林间 草地 石桥 花园 长街 麦田 谷底 水面 雨巷'.split(' ');
  const example = [3.3, 2.9, 2.7, 2.4, 2.1, 1.7, 1.6, 1.3, 1.1, 1, .9, .7, .6, .4, .3, .1, -.3, -.5, -.8, -1.2];
  const stages = ['原始', '温度', '重复惩罚', '前 K 名', '累计截断', '归一化', '选出词元'];
  const descriptions = [
    '模型先为每个词元打分。归一化指数函数（Softmax）把这些分数换算成概率。分数越高，占的份额越大，所有份额加起来是 100%。',
    '把每个分数除以温度。温度低于 1 时，分数差距拉大，领先者分到更多机会。高于 1 时，靠后的词元也有更多机会。',
    '对上文出现过的每种词元调整一次。正分除以惩罚系数，负分乘以惩罚系数。系数越大，它们的分数越低。',
    '从高到低取前 K 名，低于第 K 名的候选出局。和第 K 名同分的词元也保留。图中保留者暂时沿用截断前的概率。',
    '在前 K 名中按概率从高到低累加，以这一组为 100%。保留到累计值首次超过门槛的那个词元，余下的出局。',
    '把保留下来的每一份都除以剩余总量，让所有候选重新分满 100%。仍在名单里的词元，彼此间的概率比例保持一致。',
    '随机抽样时，机会大的词元更容易被选中。这一栏只记录这一次的结果，可以与上一步的概率对照。'
  ];
  const pct = p => p > 0 && p < .0001 ? '<0.01%' : (100 * p).toFixed(p > 0 && p < .01 ? 2 : 1) + '%';
  const sum = values => values.reduce((a, b) => a + b, 0);
  const bestFirst = probs => Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]);
  const btn = (label, fn, cls = 'btn') => {
    const b = el('button', cls, label);
    b.type = 'button';
    b.addEventListener('click', fn);
    return b;
  };

  function styles() {
    if (document.getElementById('style-sampling')) return;
    const s = el('style');
    s.id = 'style-sampling';
    s.textContent = `
      .sampling-intro{display:grid;grid-template-columns:1.6fr 1fr;gap:24px;align-items:center;background:linear-gradient(110deg,var(--panel),var(--surface))}
      .sampling-intro h2{font-size:13px;color:var(--mint);margin-bottom:6px}
      .sampling-intro .sampling-lead{font-size:clamp(16px,1.4vw,21px);line-height:1.6;color:var(--text)}
      .sampling-ticket{display:flex;height:21px;overflow:hidden;border-radius:5px;margin:6px 0;gap:2px}
      .sampling-ticket span:nth-child(1){background:var(--mint);flex:5}.sampling-ticket span:nth-child(2){background:var(--blue);flex:3}.sampling-ticket span:nth-child(3){background:var(--violet);flex:2}
      .sampling-caption,.sampling-quiet{font-size:12px;color:var(--muted)}.sampling-caption{display:block}
      .sampling-header,.sampling-actions,.sampling-pages,.sampling-legend{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
      .sampling-header{justify-content:space-between;margin-bottom:10px}.sampling-header h2,.sampling-header h3{margin:0}
      .sampling-switch{display:flex;gap:4px;flex-wrap:wrap}.sampling-switch .btn[aria-pressed=true],.sampling-stage[aria-pressed=true]{color:var(--mint);border-color:var(--mint);background:var(--subtle)}
      .sampling-share{display:flex;align-items:center;gap:9px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
      .sampling-source{padding:13px 16px;margin:12px 0;background:var(--panel);border:1px solid var(--border);border-radius:9px}
      .sampling-source p{margin:4px 0}.sampling-source summary,.sampling-history summary,.sampling-hist summary{cursor:pointer;color:var(--blue);font-size:13px}
      .sampling-editor{margin-top:9px}.sampling-edit-fields{display:grid;grid-template-columns:minmax(100px,.7fr) minmax(155px,1.3fr) auto auto;align-items:center;gap:12px;margin:10px 0}
      .sampling-prompt{width:100%;min-width:0;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px 10px}
      .sampling-context{white-space:pre-wrap;overflow-wrap:anywhere;font-size:18px;color:var(--mint);line-height:1.6}
      .sampling-live{display:grid;grid-template-columns:minmax(175px,.72fr) minmax(0,2.45fr);gap:22px;align-items:start;margin-top:16px}
      .sampling-settings{display:grid;gap:14px;padding-right:17px;border-right:1px solid var(--border)}
      .sampling-settings small{display:block;color:var(--muted);font-size:11px;font-weight:400;line-height:1.4}
      .sampling-settings h3{font-size:14px}.sampling-figure{min-width:0}
      .sampling-strip{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:4px;margin-bottom:12px}
      .sampling-stage{overflow:hidden;min-width:0;border:1px solid var(--border);background:var(--panel);border-radius:6px;padding:5px 2px;color:var(--muted);font:inherit;font-size:11px;text-align:center}
      .sampling-stage strong{display:block;font:inherit;font-weight:650;white-space:nowrap}.sampling-stage svg{width:88%;height:19px;display:block;margin:5px auto 0;fill:var(--blue)}
      .sampling-stage[aria-pressed=true] svg{fill:var(--mint)}.sampling-stage:disabled{opacity:.45}
      .sampling-figure h3{color:var(--text);margin:8px 0 4px}.sampling-figure p{font-size:13px;line-height:1.6}
      .sampling-stat{margin:8px 0;font:12px/1.6 var(--mono);color:var(--mint)}
      .sampling-legend{color:var(--muted);font-size:11px;margin-top:8px}.sampling-legend i{width:13px;height:5px;border-radius:3px;display:inline-block}
      .sampling-bars{display:grid;gap:4px;margin:10px 0}.sampling-row{display:grid;grid-template-columns:minmax(48px,1fr) minmax(45px,4fr) minmax(49px,auto);gap:8px;align-items:center;line-height:1.5;font-size:12px}
      .sampling-word{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.sampling-word[data-seen=true]{color:var(--amber)}
      .sampling-track{display:flex;flex-direction:column;justify-content:center;gap:2px;min-height:17px;padding:1px 0;background:var(--panel);border-left:1px solid var(--border)}
      .sampling-track i{display:block;height:3px;background:var(--blue)}.sampling-track b{display:block;height:6px;background:var(--mint);border-radius:0 2px 2px 0}
      .sampling-value{font:12px var(--mono);color:var(--body);text-align:right}.sampling-pages{justify-content:space-between}
      .sampling-pages .btn{min-height:26px;padding:1px 7px;font-size:12px}.sampling-actions{margin-top:10px}
      .sampling-hist{margin-top:14px}.sampling-hist .mm-chart{margin-top:9px}.sampling-hist table{width:100%;text-align:left;font-size:12px}
      .sampling-history{display:grid;gap:5px;margin-top:8px}.sampling-history details{border-top:1px solid var(--border);padding:5px 0}
      .sampling-history p{font-size:12px}.sampling-result{color:var(--mint);font-size:13px}.sampling-source label.field{max-width:620px}
      @media(max-width:1000px){.sampling-live{grid-template-columns:minmax(150px,.65fr) minmax(0,2fr);gap:12px}.sampling-edit-fields{grid-template-columns:1fr 1fr}}
      @media(max-width:740px){.sampling-intro,.sampling-live{grid-template-columns:1fr}.sampling-settings{grid-template-columns:1fr 1fr;padding:0;border:0}.sampling-settings h3{grid-column:1/-1}.sampling-strip{grid-template-columns:repeat(4,1fr)}}
    `;
    document.head.append(s);
  }

  function tokenLabel(tok, id) {
    if (id === tok.bosId) return '开头标记';
    if (id === tok.eosId) return '结束标记';
    if (id === tok.padId) return '填充标记';
    let label = tok.tokenText(id);
    if (tok.kind === 'bpe-subset' && label.includes('�')) {
      const info = MM.tokenizer.tokenInfo(tok.realIdOf(id));
      if (info.text === null) label = '字节 ' + info.bytes.map(b => b.toString(16).padStart(2, '0')).join(' ');
    }
    return label.replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '␍');
  }

  function makeIntro() {
    const message = el('div');
    message.append(el('h2', '', '一句话理解'), el('p', 'sampling-lead', '把下一段文字想成一盒抽签。模型给每个词元（token）打分，采样规则决定每种签能分到多少机会。'));
    const sketch = el('div');
    const band = el('div', 'sampling-ticket');
    band.setAttribute('aria-hidden', 'true');
    band.append(el('span'), el('span'), el('span'));
    sketch.append(el('strong', '', '假如盒子里有 100 张签'), band, el('span', 'sampling-caption', '雨占 50 张，风占 30 张，雾占 20 张。只抽一张，三者都有机会。'));
    const card = ui.card('', message, sketch);
    card.classList.add('sampling-intro');
    return card;
  }

  // model/model_minimind.py 273–283。explainSteps 给出按阶段归一的快照；
  // 暂用截断前的分母画筛选两步，让移除的质量与最后的重新分配可见。
  function analyse(scores, opts, draw) {
    const t = E.explainSteps(scores, opts);
    const keep = mask => t.repetitionPenalty.map((p, id) => mask[id] > 0 ? p : 0);
    const chosen = E.sampleNext(scores, {...opts, rng: () => draw});
    const one = new Float32Array(scores.length);
    one[chosen] = 1;
    const vectors = [t.raw, t.temperature, t.repetitionPenalty, keep(t.topK), keep(t.topP), t.normalized, one];
    const ids = Array.from(scores.keys()).sort((a,b) => t.normalized[b] - t.normalized[a] || t.raw[b] - t.raw[a] || a - b);
    return {scores, opts, chosen, vectors, ids, masses: vectors.map(sum), seen: new Set(opts.seenIds)};
  }

  function miniBars(values, ids, peak) {
    const ns = 'http://www.w3.org/2000/svg';
    const graph = document.createElementNS(ns, 'svg');
    graph.setAttribute('viewBox', '0 0 72 18');
    graph.setAttribute('preserveAspectRatio', 'none');
    graph.setAttribute('aria-hidden', 'true');
    ids.forEach((id, i) => {
      const h = 17 * values[id] / peak;
      const bar = document.createElementNS(ns, 'rect');
      bar.setAttribute('x', i * 72 / ids.length);
      bar.setAttribute('width', 72 / ids.length * .75);
      bar.setAttribute('y', 18 - h);
      bar.setAttribute('height', h);
      graph.append(bar);
    });
    return graph;
  }

  // 等价于 generate 第 283 行的有放回多项抽样。复用同一分布的累积和，
  // 因而 100 次抽签不必把整个词表重新筛选、排序 100 遍。
  function hundred(report) {
    const probs = report.vectors[5];
    const counts = new Uint16Array(probs.length);
    if (!report.opts.doSample) {
      counts[report.chosen] = 100;
      return counts;
    }
    const cdf = new Float64Array(probs.length);
    let total = 0, last = 0;
    probs.forEach((p, i) => { cdf[i] = total += p; if (p > 0) last = i; });
    for (let draw = 0; draw < 100; draw++) {
      const u = Math.random();
      let lo = 0, hi = cdf.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (u < cdf[mid]) hi = mid;
        else lo = mid + 1;
      }
      counts[lo < cdf.length ? lo : last]++;
    }
    return counts;
  }

  // model/model_minimind.py 269–273、285–286。长开头分块建立 KV 缓存，
  // 续写时只送入新增的词元。每个小块的运算还能在引擎算子之间暂停。
  function* scoreContext(model, ids, past) {
    let out;
    for (let start = past?.position || 0; start < ids.length; start += 8) {
      const block = ids.slice(start, start + 8);
      out = yield* model.forwardSteps(block, {pastKV: past, useCache: true, lastTokenOnly: true, training: false});
      past = out.pastKV;
      yield;
    }
    return {scores: out.logits.data, past};
  }

  function histogram(report, counts, name, showAll) {
    const observed = bestFirst(counts).filter(id => counts[id] > 0);
    const ids = showAll ? report.ids : [...new Set([...report.ids.slice(0, 6), ...observed.slice(0, 6)])].slice(0, 10);
    const rows = ids.map(id => ({name: name(id), count: counts[id], prob: report.opts.doSample ? report.vectors[5][id] : Number(id === report.chosen)}));
    if (counts.length > ids.length) rows.push({name: '其余合计', count: 100 - sum(rows.map(r=>r.count)), prob: Math.max(0, 1 - sum(rows.map(r=>r.prob)))});
    const figure = MM.charts.bar(rows.map(r=>r.count), {labels: rows.map(r=>r.name), height: 160, title: '固定条件下抽 100 次的频数直方图', yLabel: '次数'});
    const detail = el('details');
    detail.append(el('summary', '', '对照抽中次数与理论机会'));
    const table = el('table');
    const header = el('tr');
    for (const text of ['词元', '抽中次数', '理论机会']) header.append(el('th', '', text));
    table.append(header);
    rows.forEach(r => {
      const tr = el('tr');
      tr.append(el('td', '', r.name), el('td', '', r.count + ' 次'), el('td', '', pct(r.prob)));
      table.append(tr);
    });
    detail.append(table);
    return {figure, detail, summary: '100 次共选中 ' + observed.length + ' 种词元，其中「' + name(observed[0]) + '」出现 ' + counts[observed[0]] + ' 次。'};
  }

  function render(container) {
    cleanup?.();
    styles();
    let entry = MM.lab.get();
    let mode = 'toy', stage = 0, page = 0, toyId = 0;
    let toyScores = Float32Array.from(example);
    const toySeen = new Set([0, 7]);
    const settings = {temperature: .85, repetitionPenalty: 1.25, topK: 8, topP: .85, doSample: true};
    let draw = Math.random(), report = null, histChart = null;
    let ids = [], modelScores = null, past = null, timer = null, message = '';
    let history = [], stop = '', disposed = false;
    const pageSize = 7;
    const name = id => mode === 'toy' ? words[id] : tokenLabel(entry.tokenizer, id);

    const title = el('div', 'sampling-header');
    const share = el('div', 'sampling-share');
    title.append(el('h2', '', '下一词元的抽签台'), share);
    const modes = el('div', 'sampling-switch');
    const toyMode = btn('20 个手调候选', () => chooseMode('toy'));
    const labMode = btn('实验室模型续写', () => chooseMode('model'));
    modes.append(toyMode, labMode);
    const experiment = ui.card('', title, modes);
    const toy = el('div', 'sampling-source');
    const seenNote = el('p', 'sampling-quiet');
    const editor = el('details', 'sampling-editor');
    const editorFields = el('div', 'sampling-edit-fields');
    editor.append(el('summary', '', '编辑候选分数和出现记录'), editorFields);
    toy.append(el('strong', '', '“清晨，风吹过……” 你想接哪个词？'), el('p', '', '这里的 20 个候选由你打分。分数（logits）越高，这个词元越有机会被抽到。'), seenNote, editor);
    const modelBox = el('div', 'sampling-source');
    const promptLabel = el('label', 'field');
    const prompt = el('input', 'sampling-prompt');
    prompt.type = 'text';
    prompt.value = '山上的风';
    prompt.addEventListener('input', () => restartModel());
    promptLabel.append(el('span', '', '输入开头，观察模型会接什么'), prompt);
    const context = el('p', 'sampling-context');
    const modelNote = el('p', 'sampling-quiet');
    const gen = btn('生成下一个词元', generateOne, 'btn btn-primary');
    const restart = btn('重新开始', restartModel);
    const genActions = el('div', 'sampling-actions');
    genActions.append(gen, restart);
    const historyBox = el('div', 'sampling-history');
    modelBox.append(promptLabel, context, modelNote, genActions, historyBox);
    experiment.append(toy, modelBox);

    const controls = el('div', 'sampling-settings');
    controls.append(el('h3', '', '调节采样规则'));
    const controlInputs = {};
    const sliders = [
      ['temperature', '温度（Temperature）', .1, 2.5, .05, '调低会拉开候选的概率差距。'],
      ['repetitionPenalty', '重复惩罚', 1, 3, .05, '调高会压低上文出现过的词，对应 Repetition Penalty。'],
      ['topK', '候选上限（Top-K）', 0, 20, 1, '缩小 K，靠后的候选会出局。0 表示放行全部。'],
      ['topP', '累计概率（Top-P）', .01, 1, .01, '缩小 P，只保留概率最集中的一组。']
    ];
    for (const [i, [key, label, min, max, step, help]] of sliders.entries()) {
      const format = key === 'topK' ? n => n === 0 ? '全部' : String(n) : n => n.toFixed(2);
      const field = ui.slider({label, value: settings[key], min, max, step, format, onChange: n => {
        settings[key] = n; stage = i + 1; page = 0; refresh();
      }});
      field.append(el('small', '', help));
      controls.append(field);
      controlInputs[key] = field.querySelector('input');
    }
    controls.append(ui.toggle({label: '按概率抽样', checked: true, onChange: v => {settings.doSample = v; stage = 6; updateControls(); refresh();}}),
      el('small', '', '关掉后，每次都取惩罚后分数最高的词元。'));

    const stagesBox = el('div', 'sampling-strip');
    const stageButtons = stages.map((label, i) => {
      const b = btn(label, () => {
        stage = i;
        if (stage === 6 && report) page = Math.floor(report.ids.indexOf(report.chosen) / pageSize);
        showStage();
      }, 'sampling-stage');
      b.setAttribute('aria-label', '第 ' + (i+1) + ' 步 · ' + label);
      stagesBox.append(b);
      return b;
    });
    const heading = el('h3'), explanation = el('p'), stageStat = el('div', 'sampling-stat');
    const bars = el('div', 'sampling-bars');
    const legend = el('div', 'sampling-legend');
    for (const [color, text] of [['var(--blue)', '上一步'], ['var(--mint)', '这一步']]) {
      const swatch = el('i'); swatch.style.backgroundColor = color;
      legend.append(swatch, el('span', '', text));
    }
    const pages = el('div', 'sampling-pages');
    const pageText = el('small', 'sampling-quiet');
    const back = btn('上一组', () => {page--; showStage();});
    const more = btn('下一组', () => {page++; showStage();});
    const pageNav = el('div', 'sampling-actions'); pageNav.append(back, more);
    pages.append(pageText, pageNav);
    const single = btn('抽一次', () => {draw = Math.random(); stage = 6; refresh(false);});
    const many = btn('抽 100 次', showHundred, 'btn btn-primary');
    const result = el('span', 'sampling-result');
    const actions = el('div', 'sampling-actions'); actions.append(single, many, result);
    const hist = el('div', 'sampling-hist');
    const viz = el('div', 'sampling-figure');
    viz.append(stagesBox, heading, explanation, stageStat, legend, bars, pages, actions, hist);
    const live = el('div', 'sampling-live'); live.append(controls, viz);
    experiment.append(live);
    container.append(makeIntro(), experiment, source(), ui.tasks(tasks), ui.next('trainlab', '模型给分，采样规则分配机会。下一章可以亲手训练这台模型，再带着新的打分习惯回来续写。'));

    function shareStatus() {
      const status = entry ? ((entry.trained ? '训练了 ' + entry.steps + ' 步' : '随机初始化') + ' · ' + entry.tokenizer.name + ' · ' + entry.tokenizer.vocabSize + ' 个词元') : '模型尚未就绪';
      share.replaceChildren(el('span', '', '共享模型 · ' + status), ui.link('trainlab', '训练实验室 ↗', ''));
      labMode.disabled = !entry;
    }

    function updateControls() {
      for (const k of ['temperature', 'topK', 'topP']) controlInputs[k].disabled = !settings.doSample;
      const max = mode === 'toy' ? words.length : entry.tokenizer.vocabSize;
      const k = controlInputs.topK;
      k.max = max;
      if (settings.topK > max) {
        settings.topK = max;
        k.value = max;
        k.parentNode.querySelector('output').value = String(max);
      }
    }

    function populateEditor() {
      const choose = ui.select({label: '选择词元', value: toyId, options: words.map((label,i)=>({label, value:i})), onChange: id => {toyId = Number(id); populateEditor();}});
      const score = ui.slider({label:'这个词元的原始分数', min:-6, max:6, step:.1, value:toyScores[toyId], format:n=>n.toFixed(1), onChange: n => {
        toyScores[toyId] = n; stage = 0; refresh(true, toyId);
      }});
      const seen = ui.toggle({label:'上文出现过', checked:toySeen.has(toyId), onChange: checked => {
        if (checked) toySeen.add(toyId); else toySeen.delete(toyId);
        stage = 2; refresh(true, toyId);
      }});
      editorFields.replaceChildren(choose, score, seen, btn('随机打分', () => {
        toyScores = Float32Array.from(words, () => Math.round(Math.random()*60 - 30)/10);
        stage = 0; page = 0; populateEditor(); refresh();
      }));
    }

    function clearHist() {
      histChart?.destroy();
      histChart = null;
      hist.replaceChildren();
    }

    function refresh(resetHist = true, focusId = null) {
      if (resetHist) clearHist();
      const toyActive = mode === 'toy';
      const scores = toyActive ? toyScores : modelScores;
      if (toyActive) seenNote.textContent = '上文出现过的候选（琥珀色） · ' + ([...toySeen].map(id=>words[id]).join('、') || '无');
      report = scores ? analyse(scores, {...settings, seenIds: toyActive ? [...toySeen] : ids}, draw) : null;
      if (report && (focusId !== null || stage === 6)) {
        page = Math.floor(report.ids.indexOf(focusId ?? report.chosen) / pageSize);
      }
      if (!toyActive) {
        const decoded = entry.tokenizer.decode(ids);
        context.textContent = ids.length ? '模型读到的文字　' + (decoded || '（仅开头标记）') : '';
        modelNote.textContent = [message, stop || (!modelScores ? '正在计算候选概率…' : '已生成 ' + history.length + ' 个词元。点击按钮，把当前选中的词元接到句末。')].filter(Boolean).join('　');
      }
      gen.disabled = mode !== 'model' || !report || !!stop;
      many.disabled = single.disabled = !report;
      showStage();
    }

    function showStage() {
      const r = report;
      let preview = [], peak = 1;
      if (r) {
        preview = r.ids.slice(0, 12);
        if (!preview.includes(r.chosen)) preview[preview.length - 1] = r.chosen;
        peak = Math.max(...r.vectors.slice(0, 6).flatMap(v => preview.map(id => v[id])), 1e-10);
      }
      stageButtons.forEach((b, i) => {
        b.setAttribute('aria-pressed', String(stage === i));
        b.disabled = !r;
        b.replaceChildren(el('strong', '', stages[i]));
        if (r) b.append(miniBars(r.vectors[i], preview, i === 6 ? 1 : peak));
      });
      if (!r) {
        heading.textContent = stop ? '本次续写已停止' : '等待模型给分';
        explanation.textContent = stop || '模型按顺序读入开头，算好后即可查看每一步。';
        stageStat.textContent = result.textContent = '';
        bars.replaceChildren(); pages.hidden = legend.hidden = true;
        return;
      }
      const greedy = !r.opts.doSample;
      heading.textContent = '第 ' + (stage + 1) + ' 步 · ' + stages[stage];
      if (greedy && [1,3,4].includes(stage)) explanation.textContent = '关闭了按概率抽样，源码会跳过这一步。';
      else if (greedy && stage === 5) explanation.textContent = '这里将惩罚后的分数换算成概率供比较。贪心选择（greedy）直接比较分数大小。';
      else if (greedy && stage === 6) explanation.textContent = '每次都取惩罚后分数最高的词元。选中者在这一栏占 100%。';
      else if (stage === 3 && (settings.topK === 0 || settings.topK >= r.scores.length)) explanation.textContent = '当前的候选上限允许整个词表通过，每个词元都保留原来的份额。';
      else if (stage === 4 && settings.topP === 1) explanation.textContent = '当前累计门槛是 100%，通过上一关的词元全部留下。';
      else if (stage === 4) explanation.textContent = descriptions[4] + ' 这次留下前一组的 ' + pct(Math.min(1, r.masses[4] / r.masses[3])) + '。';
      else if (stage === 5) explanation.textContent = '筛选后还剩 ' + pct(r.masses[4]) + ' 的概率。' + descriptions[5];
      else explanation.textContent = descriptions[stage];
      const current = r.vectors[stage], previous = r.vectors[Math.max(0, stage-1)];
      const positive = current.reduce((n, v) => n + Number(v > 0), 0);
      stageStat.textContent = stage === 6 ? '选中了「' + name(r.chosen) + '」 · 本轮选择机会 ' + pct(greedy ? 1 : r.vectors[5][r.chosen]) :
        '有机会的词元 ' + positive + ' / ' + current.length + '　·　图中总量 ' + pct(r.masses[stage]);
      const shown = r.ids.slice(page * pageSize, (page+1) * pageSize);
      let scale = 1e-10;
      current.forEach((p, i) => {scale = Math.max(scale, p, previous[i]);});
      bars.replaceChildren();
      shown.forEach(id => {
        const row = el('div', 'sampling-row');
        const label = el('span', 'sampling-word', name(id));
        label.setAttribute('data-seen', String(r.seen.has(id)));
        const track = el('div', 'sampling-track');
        const prev = el('i'), now = el('b');
        prev.style.width = 100 * previous[id] / scale + '%';
        now.style.width = 100 * current[id] / scale + '%';
        if (stage > 0) track.append(prev);
        track.append(now);
        row.title = name(id) + ' · 起始分数 ' + r.scores[id].toFixed(3) + (r.seen.has(id) ? ' · 上文出现过' : '') + ' · 上一步 ' + pct(previous[id]) + ' → 这一步 ' + pct(current[id]);
        row.append(label, track, el('span', 'sampling-value', pct(current[id])));
        bars.append(row);
      });
      pages.hidden = false; legend.hidden = stage === 0;
      pageText.textContent = '按最终概率排列 · 琥珀色字表示上文出现过 · ' + (page*pageSize+1) + '–' + (page*pageSize+shown.length) + ' / ' + current.length;
      back.disabled = page === 0; more.disabled = (page+1)*pageSize >= current.length;
      result.textContent = '本轮' + (greedy ? '选定' : '抽中') + '「' + name(r.chosen) + '」';
    }

    function showHundred() {
      if (!report) return;
      clearHist();
      const h = histogram(report, hundred(report), name, mode === 'toy');
      histChart = h.figure;
      hist.append(el('h3', '', '固定当前条件，独立抽 100 次'), el('p', '', h.summary), h.figure, h.detail);
    }

    function chooseMode(next) {
      if (next === 'model' && !entry) return;
      const changed = mode !== next;
      mode = next; page = 0;
      toy.hidden = mode !== 'toy';
      modelBox.hidden = mode !== 'model';
      toyMode.setAttribute('aria-pressed', String(!toy.hidden));
      labMode.setAttribute('aria-pressed', String(!modelBox.hidden));
      updateControls();
      if (mode === 'model' && !ids.length && !stop) restartModel();
      else if (mode === 'model' && !stop && !modelScores) compute();
      else {if (changed) cancelCompute(); refresh();}
    }

    function cancelCompute() {clearTimeout(timer); timer = null;}

    function compute() {
      cancelCompute();
      modelScores = null;
      refresh();
      const steps = scoreContext(entry.model, ids, past);
      const advance = () => {
        if (disposed || mode !== 'model') return;
        const until = performance.now() + 11;
        let part;
        do {part = E.noGrad(() => steps.next());} while (!part.done && performance.now() < until);
        if (!part.done) {timer = setTimeout(advance, 0); return;}
        timer = null;
        ({scores: modelScores, past} = part.value);
        refresh();
      };
      timer = setTimeout(advance, 0);
    }

    function restartModel() {
      cancelCompute();
      history = []; historyBox.replaceChildren();
      modelScores = past = null; stop = ''; page = 0;
      const tok = entry.tokenizer;
      const raw = prompt.value;
      if (raw.length > 2048) {
        ids = []; message = '';
        stop = '这段开头太长，请先截取一小段文字（最多 2048 个文本单元，一个常见汉字占一个）。';
        refresh(); return;
      }
      const encoded = tok.encode(raw);
      ids = [tok.bosId, ...encoded];
      const total = tok.kind === 'bpe-subset' ? MM.tokenizer.encode(raw).length : Array.from(raw).length;
      const omitted = total - encoded.length;
      message = '开头标记 + ' + encoded.length + ' 个输入词元。' + (omitted ? '有 ' + omitted + ' 个词元不在训练词表中，已略过。' : '');
      if (ids.length > entry.config.max_position_embeddings) {
        stop = '开头超过 ' + entry.config.max_position_embeddings + ' 个位置（含开头标记），请缩短文字。';
        refresh(); return;
      }
      compute();
    }

    function generateOne() {
      if (!report || stop || mode !== 'model') return;
      const r = report, id = r.chosen;
      const greedy = !r.opts.doSample;
      const record = el('details');
      const selected = name(id);
      const preview = r.ids.filter(k => r.vectors[5][k] > 0).slice(0,5);
      if (!preview.includes(id)) preview.push(id);
      const number = history.length + 1;
      record.append(el('summary', '', '第 ' + number + ' 步 · 选中「' + selected + '」 · 选择机会 ' + pct(greedy ? 1 : r.vectors[5][id])),
        el('p', '', '当时的上下文　' + (entry.tokenizer.decode(ids) || '（仅开头标记）')),
        el('p', '', '当时的候选概率　' + preview.map(k=>'「' + name(k) + '」' + pct(r.vectors[5][k])).join('　')),
        el('p', '', greedy ? '选择方式为贪心，直接取最高分。' : '温度 ' + settings.temperature + ' · 重复惩罚 ' + settings.repetitionPenalty + ' · K ' + settings.topK + ' · P ' + settings.topP));
      if (history.length) history[history.length-1].open = false;
      record.open = true;
      history.push(record); historyBox.prepend(record);
      ids = ids.concat(id); draw = Math.random(); page = 0;
      modelScores = null;
      if (id === entry.tokenizer.eosId) stop = '抽到了结束标记，这段续写到此结束。';
      else if (ids.length > entry.config.max_position_embeddings) stop = '已用完模型的上下文位置，可缩短开头或重新开始。';
      if (stop) refresh();
      else compute();
    }

    populateEditor(); shareStatus(); chooseMode('toy');
    const unsubscribe = MM.lab.onChange(() => {
      entry = MM.lab.get();
      cancelCompute(); modelScores = past = null; ids = []; history = []; stop = '';
      historyBox.replaceChildren(); shareStatus(); chooseMode(mode === 'model' && entry ? 'model' : 'toy');
    });
    cleanup = () => {disposed = true; cancelCompute(); clearHist(); unsubscribe();};
  }

  function source() {
    return ui.card('对应源码', MM.codeview.create('model/model_minimind.py', {
      start:269, end:290, highlight:[271,273,276,278,281,282,283,285,289],
      notes:{273:'只在随机抽样时才用温度缩放最后一个位置的分数。',276:'每种已出现的词元只处理一次，根据分数正负选择除法或乘法。',282:'把截断标记向后移一位，第一个超过累计门槛的词元因此留下。',283:'随机模式按概率抽签，贪心模式直接取最高分。',285:'把选中的词元接回输入，下一轮基于更长的上文打分。'}
    }));
  }

  const tasks = [
    {question:'把温度从 0.5 拖到 2，哪几根柱子变长了？', answer:'先看温度这一步。升温缩小分数差距，原本落后的词元往往分到更多概率。回到原始一步，可以看到原始分数对应的概率。'},
    {question:'给两个候选设相同的最高分，把惩罚调到 1，再把 K 调到 1，会留下几个？', answer:'并列第一的词元都会通过前 K 名筛选。第 278 行只去掉低于门槛的分数。将累计概率调到 1，就能在最终分布中看到它们。'},
    {question:'把累计概率调到 0.6，为什么留下的概率可能超过 60%？', answer:'累计门槛以通过前 K 名筛选后的候选为基准。把候选一个个加入时，需要把第一个让总量超过 60% 的词元整个留下。'},
    {question:'关掉按概率抽样，抽 100 次。然后打开，比较两张直方图。', answer:'关闭时每次取同一个最高分词元。打开后，若有多个候选通过筛选，它们都可能出现，观测到的次数会围绕理论概率波动。'}
  ];
  let cleanup = null;
  MM.registerChapter({id:'sampling', order:10, group:'推理', title:'生成与采样',
    subtitle:'改一份分数表，看每道采样规则怎样改变下一个词元的机会。',
    render, destroy() {cleanup?.(); cleanup = null;}
  });
})();
