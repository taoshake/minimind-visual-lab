// 训练流水线：用真实分词器检查标签，用可调的小例子逐项复算训练脚本的目标。
(function (MM) {
  'use strict';
  const ui = MM.ui, el = ui.el;
  const DATA = 'dataset/lm_dataset.py', MODEL = 'model/model_minimind.py';
  const LORA = 'model/model_lora.py', DPO = 'trainer/train_dpo.py', PPO = 'trainer/train_ppo.py';
  const GRPO = 'trainer/train_grpo.py', DISTILL = 'trainer/train_distillation.py';
  const fmt = n => n.toLocaleString('zh-CN');
  const dec = n => n.toFixed(3);
  const signed = n => (n > 0 ? '+' : '') + dec(n);
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  let release = () => {};

  function addStyle() {
    if (document.getElementById('style-pipeline')) return;
    const style = el('style');
    style.id = 'style-pipeline';
    style.textContent = `
      .pipeline-lead {
        border-left: 3px solid var(--mint); padding: 8px 20px; max-width: 78ch; color: var(--body);
        line-height: 1.8;
      }
      .pipeline-lead strong { color: var(--text); }
      .pipeline-tabs {
        display: grid; grid-template-columns: repeat(6,minmax(0,1fr)); padding: 5px;
        border: 1px solid var(--border); background: var(--panel); border-radius: 12px; gap: 3px;
      }
      .pipeline-tabs button {
        background: transparent; color: var(--body); border: 1px solid transparent;
        padding: 9px 3px; border-radius: 8px; line-height: 1.4;
      }
      .pipeline-tabs button:hover { background: var(--subtle); }
      .pipeline-tabs button[aria-selected=true] {
        background: var(--subtle); border-color: var(--mint); color: var(--mint);
      }
      .pipeline-tabs b, .pipeline-tabs small { display: block; }
      .pipeline-tabs small { font: 11px var(--mono); margin-top: 4px; }
      .pipeline-stage, .pipeline-stack { display: grid; gap: 15px; min-width: 0; }
      .pipeline-stage { gap: 20px; }
      .pipeline-lab { display: grid; gap: 14px; min-width: 0; }
      .pipeline-stage>*, .pipeline-stack>*, .pipeline-lab>* { min-width: 0; }
      .pipeline-lab>h2 { margin: 0; }
      .pipeline-grid {
        display: grid; grid-template-columns: minmax(205px,.85fr) minmax(0,1.9fr); gap: 18px;
        align-items: start;
      }
      .pipeline-controls, .pipeline-display {
        display: grid; gap: 13px; min-width: 0; padding: 16px; border: 1px solid var(--border);
        border-radius: 10px;
      }
      .pipeline-controls { background: var(--panel); }
      .pipeline-display { background: var(--bg); }
      .pipeline-display h3, .pipeline-controls h3 { font-size: 14px; }
      .pipeline-display .mm-chart { margin: 0; min-width: 0; }
      .pipeline-data {
        font: 13px/1.65 var(--mono); white-space: pre-wrap; overflow-wrap: anywhere;
        color: var(--blue); margin: 5px 0 0;
      }
      .pipeline-note { color: var(--muted); font-size: 13px; line-height: 1.7; }
      .pipeline-controls textarea { font: 14px/1.6 var(--sans); }
      .pipeline-equation {
        border-left: 2px solid var(--violet); padding: 8px 12px; background: var(--panel);
        font: 13px/1.7 var(--mono); color: var(--text); overflow-wrap: anywhere;
      }
      .pipeline-metrics { display: grid; grid-template-columns: repeat(auto-fit,minmax(110px,1fr)); gap: 8px; }
      .pipeline-metrics .metric { padding: 8px 11px; }
      .pipeline-metrics strong { font-size: 17px; overflow-wrap: anywhere; }
      .pipeline-tokens { display: flex; gap: 5px; flex-wrap: wrap; align-items: flex-start; }
      .pipeline-token {
        display: grid; gap: 2px; text-align: center; min-width: 43px; max-width: 100%;
        border: 1px solid var(--border); border-radius: 6px; background: var(--panel);
        color: var(--muted); padding: 5px 7px;
      }
      .pipeline-token b { font: 600 13px var(--mono); }
      .pipeline-token small { font: 10px var(--mono); }
      .pipeline-token[data-scored=true] {
        color: var(--mint); background: color-mix(in srgb,var(--mint) 9%,var(--bg));
        border-color: color-mix(in srgb,var(--mint) 35%,var(--border));
      }
      .pipeline-token[aria-pressed=true] { outline: 2px solid var(--amber); outline-offset: 0; }
      .pipeline-detail { min-height: 2.7em; color: var(--body); font-size: 13px; }
      .pipeline-fold summary { padding: 7px 0; color: var(--body); font-size: 13px; }
      .pipeline-fold .codeview { margin: 5px 0 12px; }
      .pipeline-legend { font-size: 12px; color: var(--muted); }
      .pipeline-legend b { color: var(--mint); }
      .pipeline-flow, .pipeline-matrices {
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
        gap: 8px;
      }
      .pipeline-flow>div, .pipeline-role {
        padding: 9px 11px; background: var(--panel); border: 1px solid var(--border);
        border-radius: 7px;
      }
      .pipeline-flow b, .pipeline-flow small, .pipeline-role small { display: block; }
      .pipeline-flow b { color: var(--blue); }
      .pipeline-flow small, .pipeline-role small { color: var(--muted); font-size: 12px; }
      .pipeline-matrix { display: grid; gap: 5px; justify-items: center; }
      .pipeline-matrix figcaption { font-size: 12px; color: var(--body); }
      .pipeline-cells { display: grid; grid-template-columns: repeat(3,minmax(29px,1fr)); gap: 2px; }
      .pipeline-cells span {
        text-align: center; color: var(--text); padding: 4px 3px; font: 11px var(--mono);
        border-radius: 2px;
      }
      .pipeline-pair { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 8px; }
      .pipeline-role { display: grid; align-content: start; gap: 4px; }
      .pipeline-role b { font-size: 13px; color: var(--blue); }
      .pipeline-role span { font-size: 14px; }
      .pipeline-reward {
        display: grid;
        grid-template-columns: minmax(140px,1.3fr) minmax(75px,1fr) minmax(86px,1fr) 54px;
        align-items: center; gap: 12px; font-size: 13px;
      }
      .pipeline-reward .field { font-size: 11px; }
      .pipeline-reward strong { text-align: right; font: 13px var(--mono); }
      .pipeline-axis { position: relative; height: 16px; border-radius: 2px; background: var(--subtle); }
      .pipeline-axis:before {
        content: ""; position: absolute; left: 50%; top: -2px; bottom: -2px;
        border-left: 1px solid var(--muted);
      }
      .pipeline-axis i { position: absolute; top: 4px; height: 8px; background: var(--mint); border-radius: 2px; }
      .pipeline-network {
        display: grid;
        grid-template-columns: minmax(100px,.9fr) 1.7em minmax(200px,2fr) 1.7em minmax(110px,1fr);
        align-items: center; padding: 14px; background: var(--bg); border-radius: 9px;
      }
      .pipeline-branches { display: grid; gap: 8px; }
      .pipeline-connector {
        position: relative; height: 67%; border-block: 1px solid var(--border);
        background: linear-gradient(var(--border),var(--border)) center / 100% 1px no-repeat;
      }
      .pipeline-network>.pipeline-connector:nth-child(2) { border-left: 1px solid var(--border); }
      .pipeline-network>.pipeline-connector:nth-child(4) { border-right: 1px solid var(--border); }
      .pipeline-network .pipeline-role b { color: var(--mint); }
      .pipeline-branches .pipeline-role b { color: var(--blue); }
      .pipeline-prob { display: grid; grid-template-columns: 85px 1fr; gap: 5px 9px; align-items: center; }
      .pipeline-prob>strong { grid-row: span 2; font-size: 13px; }
      .pipeline-bars {
        display: grid; grid-template-columns: 1fr 55px; align-items: center; gap: 6px;
        font: 12px var(--mono);
      }
      .pipeline-track { height: 9px; background: var(--subtle); overflow: hidden; border-radius: 3px; }
      .pipeline-track i { display: block; height: 100%; }
      .pipeline-table { overflow-x: auto; }
      .pipeline-table table { width: 100%; border-collapse: collapse; font-size: 13px; }
      .pipeline-table td, .pipeline-table th {
        text-align: left; padding: 8px; border-bottom: 1px solid var(--border);
      }
      .pipeline-table th { color: var(--muted); }
      .pipeline-table code { font-family: var(--mono); overflow-wrap: anywhere; }
      .pipeline-inline { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
      @media(max-width:750px) {
        .pipeline-network { grid-template-columns: 1fr; gap: 6px; }
        .pipeline-network>.pipeline-connector {
          height: 12px; border: 0!important;
          background: linear-gradient(var(--border),var(--border)) center / 1px 100% no-repeat;
        }
      }
      @media(max-width:1000px) {
        .pipeline-grid { grid-template-columns: 1fr; }
        .pipeline-tabs { grid-template-columns: repeat(3,minmax(0,1fr)); }
      }
      @media(max-width:660px) {
        .pipeline-reward { grid-template-columns: 1.5fr 1fr; }
        .pipeline-pair { grid-template-columns: 1fr; }
        .pipeline-matrices { justify-content: flex-start; }
        .pipeline-tabs small { font-size: 10px; }
      }
    `;
    document.head.append(style);
  }

  function group(cls, ...children) {
    const node = el('div', 'pipeline-' + cls);
    node.append(...children);
    return node;
  }
  const note = text => el('p', 'pipeline-note', text);
  const equation = text => el('div', 'pipeline-equation', text);
  const title = text => el('h3', '', text);
  function laboratory(heading, intro, ...children) {
    const box = ui.card(heading, el('p', '', intro), ...children);
    box.classList.add('pipeline-lab');
    return box;
  }
  function mark(field, selector, key) {
    field.querySelector(selector).dataset.control = key;
    return field;
  }
  function slider(key, label, min, max, step, value, onChange) {
    return mark(ui.slider({label, min, max, step, value, onChange}), 'input', key);
  }
  function toggle(key, label, checked, onChange) {
    return mark(ui.toggle({label, checked, onChange}), 'input', key);
  }
  function select(key, label, options, value, onChange) {
    return mark(ui.select({label, options, value, onChange}), 'select', key);
  }
  function edit(key, label, value, onChange) {
    const box = el('label', 'field'), input = el('textarea');
    Object.assign(input, {value, rows:2, maxLength:400});
    input.dataset.control = key;
    input.addEventListener('input', () => onChange(input.value));
    box.append(el('span', '', label), input);
    return box;
  }
  function metric(label, key) {
    const box = ui.metric(label, '—');
    const value = box.querySelector('strong');
    value.dataset.result = key;
    return {box, set: text => { value.textContent = text; }};
  }
  function fold(label, ...children) {
    const box = el('details', 'pipeline-fold');
    box.append(el('summary', '', label), ...children);
    return box;
  }
  function sources(rows) {
    const block = ui.card('对应源码');
    for (const [path, start, end, notes] of rows) {
      const numbers = Object.keys(notes).map(Number);
      const detail = fold(Object.values(notes)[0] + '　·　第 ' + start + '–' + end + ' 行');
      let loaded = false;
      function show() {
        if (loaded || !detail.open) return;
        detail.append(MM.codeview.create(path, {start, end, highlight:numbers, notes}));
        loaded = true;
      }
      detail.addEventListener('toggle', show);
      if (block.children.length === 1) { detail.open = true; show(); }
      block.append(detail);
    }
    return block;
  }
  function graph(opts) { return MM.charts.line([], {height:205, ...opts}); }
  function curve(lo, hi, fn) {
    return Array.from({length:101}, (_, i) => {
      const x = lo + (hi - lo) * i / 100;
      return [x, fn(x)];
    });
  }
  function extra(text, action) {
    const button = el('button', 'btn btn-quiet', text);
    button.type = 'button';
    button.addEventListener('click', action);
    return button;
  }

  const tokenName = id => {
    if (id === 0) return '填充';
    if (id === 1) return '开始';
    if (id === 2) return '结束';
    const info = MM.tokenizer.tokenInfo(id);
    return info.text === null ? info.bytes.map(b => b.toString(16).padStart(2, '0')).join(' ') :
      info.text.replace(/ /g, '␠').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '␍');
  };

  // model/model_minimind.py 255–257：先对齐 input_ids 和 labels，再用上一格预测当前格。
  function tokenInspector(initialIndex) {
    const tokens = group('tokens'), detail = el('p', 'pipeline-detail');
    const valid = metric('计入损失的目标', 'valid'), ignored = metric('被忽略的标签', 'ignored');
    const legend = el('div', 'pipeline-legend');
    legend.append(el('b', '', '绿色 · 计分'), '　灰色 · 跳过　每格下方是「输入编号 / 标签」');
    const box = group('display', title('逐格查看训练目标'), legend, tokens, detail, group('metrics', valid.box, ignored.box));
    let selected = initialIndex;
    function update(ids, labels) {
      selected = selected == null ? Math.max(0, labels.findIndex((label,i) => i > 0 && label !== -100)) : Math.min(selected, ids.length - 1);
      let currentButton;
      function choose(i, button) {
        selected = i;
        currentButton?.setAttribute('aria-pressed', 'false');
        button.setAttribute('aria-pressed', 'true');
        currentButton = button;
        const offset = '第 ' + (i + 1) + ' 格';
        if (i === 0) detail.textContent = offset + '在句首，没有上一格能预测它。训练时会从第二格标签开始对齐。';
        else if (labels[i] === -100) detail.textContent = offset + '的输入是「' + tokenName(ids[i]) + '」，标签为 −100。这一格跳过评分。';
        else detail.textContent = offset + '由前一格「' + tokenName(ids[i-1]) + '」的输出预测。正确答案是「' + tokenName(ids[i]) + '」（编号 ' + ids[i] + '）。';
        if (i+1 < ids.length && labels[i+1] !== -100) detail.textContent += '读到本格后，下一次要猜「' + tokenName(ids[i+1]) + '」。';
      }
      const chips = ids.map((id, i) => {
        const scored = i > 0 && labels[i] !== -100;
        const chip = el('button', 'pipeline-token');
        chip.type = 'button';
        Object.assign(chip.dataset, {id:String(id), label:String(labels[i]), scored:String(scored)});
        chip.setAttribute('aria-pressed', 'false');
        chip.title = '第 ' + (i + 1) + ' 格 · ' + MM.tokenizer.tokenInfo(id).token + ' · ' + (scored ? '计分' : '跳过');
        chip.append(el('b', '', tokenName(id)), el('small', '', id + ' / ' + labels[i]));
        chip.addEventListener('click', () => choose(i, chip));
        return chip;
      });
      // 重复的填充折叠显示，保留每一格的真实编号和可检查标签。
      let firstPad = ids.length;
      while (firstPad > 0 && ids[firstPad-1] === 0 && labels[firstPad-1] === -100) firstPad--;
      if (ids.length - firstPad > 4) {
        const pads = fold('展开末尾 ' + (ids.length - firstPad) + ' 格填充', group('tokens', ...chips.slice(firstPad)));
        if (selected >= firstPad) pads.open = true;
        tokens.replaceChildren(...chips.slice(0, firstPad), pads);
      } else tokens.replaceChildren(...chips);
      choose(selected, chips[selected]);
      valid.set(labels.slice(1).filter(x => x !== -100).length);
      ignored.set(labels.filter(x => x === -100).length);
    }
    return {box, update};
  }

  function pretrain() {
    let text = '我爱数学', length = 8;
    const inspector = tokenInspector(3), sample = el('pre', 'pipeline-data'), status = note('');
    const controls = group('controls', edit('text', '修改样本文本', text, v => {text = v; update();}),
      slider('length', '演示窗口能装多少格', 2, 32, 1, length, v => {length = v; update();}),
      status, fold('查看对应的一条数据', sample));
    function update() {
      // dataset/lm_dataset.py 52–57：先给首尾留位，再截断和补齐。
      const body = MM.tokenizer.encode(text);
      const ids = [1, ...body.slice(0, length - 2), 2];
      const clipped = body.length - (ids.length - 2), pads = length - ids.length;
      ids.push(...Array(pads).fill(0));
      inspector.update(ids, ids.map(id => id === 0 ? -100 : id));
      sample.textContent = JSON.stringify({text});
      status.textContent = '首尾各留一格。' + (clipped ? '正文末尾截掉 ' + clipped + ' 个词元。' : '正文完整，末尾补 ' + pads + ' 格。') + '实际脚本默认 340 格。';
    }
    update();
    return group('stage', laboratory('用前文猜下一个词元', '预训练（Pretraining）只需一段原文。读到“我爱”时，下一格的“数学”就是标准答案。点下面任意一格，看谁在预测它。',
      group('grid', controls, inspector.box),
      equation('交叉熵（Cross Entropy）= 有效目标上 −ln P(正确词元) 的平均值。给正确词元的概率越高，扣分越少。')),
      sources([[DATA,50,58,{52:'给首尾标记各预留一格。',57:'填充编号的标签改为 −100。'}],
        [MODEL,253,258,{256:'把前一格输出和后一格标签配对。',257:'交叉熵只统计有效目标。'}],
        ['trainer/train_pretrain.py',31,37,{35:'混合专家模型还会加上路由辅助损失，默认稠密模型的这一项为零。'}],
        ['trainer/train_pretrain.py',89,93,{90:'预训练脚本的窗口默认设为 340 格。'}]]));
  }

  // model/tokenizer_config.json 的普通对话分支；训练数据以已有回复结尾。无工具调用。
  function chatPrompt(messages, keepEmpty) {
    const wrap = (role, body) => '<|im_start|>' + role + '\n' + body + '<|im_end|>\n';
    const templated = messages.map(({role, content}) => {
      if (role !== 'assistant') return wrap(role, content);
      let reasoning = '', answer = content;
      if (content.includes('</think>')) {
        const parts = content.split('</think>');
        reasoning = parts[0].replace(/\n+$/, '').split('<think>').pop().replace(/^\n+|\n+$/g, '');
        answer = parts[parts.length - 1];
      }
      return wrap(role, '<think>\n' + reasoning + '\n</think>\n\n' + answer.replace(/^\n+/, ''));
    }).join('');
    return keepEmpty ? templated : templated.replaceAll('<think>\n\n</think>\n\n', '');
  }
  function sftLabels(ids) {
    // dataset/lm_dataset.py 68–69、91–107：按编号匹配整段边界，末尾标记及其换行也受监督。
    const start = MM.tokenizer.encode('<|im_start|>assistant\n'), stop = MM.tokenizer.encode('<|im_end|>\n');
    const match = (pos, pattern) => pattern.every((id, i) => ids[pos+i] === id);
    const labels = Array(ids.length).fill(-100);
    let pos = 0;
    while (pos < ids.length) {
      if (!match(pos, start)) { pos++; continue; }
      const body = pos + start.length;
      pos = body;
      while (pos < ids.length && !match(pos, stop)) pos++;
      const end = Math.min(pos + stop.length, ids.length);
      for (let i = body; i < end; i++) labels[i] = ids[i];
      pos = end;
    }
    return labels;
  }
  function sft() {
    let user = '一小时有多少分钟？', assistant = '六十分钟。', length = 48, keep = false, multi = false;
    const inspector = tokenInspector(), prompt = el('pre', 'pipeline-data'), sample = el('pre', 'pipeline-data'), status = note('');
    const controls = group('controls', edit('user', '用户提问', user, v => {user = v; update();}),
      edit('assistant', '助手回复', assistant, v => {assistant = v; update();}),
      slider('length', '演示窗口保留前多少格', 4, 96, 1, length, v => {length = v; update();}),
      toggle('think', '保留空思考段', keep, v => {keep = v; update();}),
      toggle('multiturn', '再问一轮「半小时呢？」', multi, v => {multi = v; update();}), status);
    function update() {
      const messages = [{role:'user', content:user}, {role:'assistant', content:assistant}];
      if (multi) messages.push({role:'user', content:'半小时呢？'}, {role:'assistant', content:'三十分钟。'});
      const text = chatPrompt(messages, keep), all = MM.tokenizer.encode(text);
      const ids = all.slice(0, length);
      ids.push(...Array(length - ids.length).fill(0));
      inspector.update(ids, sftLabels(ids));
      sample.textContent = JSON.stringify({conversations:messages}, null, 2);
      prompt.textContent = text;
      status.textContent = all.length > length ? '完整模板有 ' + all.length + ' 格，末尾 ' + (all.length-length) + ' 格已截断。' :
        '完整模板占 ' + all.length + ' 格，末尾补 ' + (length - all.length) + ' 格。';
    }
    update();
    return group('stage', laboratory('找出该由助手学会的那几格', '监督微调（Supervised Fine-Tuning，SFT）从一问一答学习。用户的话提供上下文，助手要学会生成回复，也要学会在结束标记后换行。',
      group('grid', controls, inspector.box), fold('查看套用对话模板后的原文', prompt), fold('查看对话数据', sample),
      equation('损失 = 助手目标上的平均交叉熵。试着缩短窗口，直到有效目标变成 0，这条样本就提供不了回复监督。'),
      note('这里用短窗口查看普通文本对话，固定使用你写的角色。全量微调脚本默认保留 768 格。实际数据会随机补系统提示，并以 80% 概率移除空思考段。')),
      sources([[DATA,91,107,{95:'识别完整的助手开头。',102:'标记回复，连同结束符和换行。'}],
        [DATA,66,69,{68:'把助手开头和消息结尾分别编码为编号序列。'}],
        [DATA,83,89,{84:'训练使用分词器自带的对话模板。'}],
        [DATA,109,116,{114:'套模板和处理空思考段后，先截断补齐，再生成标签。'}],
        [DATA,31,38,{35:'随机决定是否去掉空思考段。'}],
        ['trainer/train_full_sft.py',32,36,{35:'用有效回复的交叉熵和路由辅助损失更新模型。'}],
        ['trainer/train_full_sft.py',90,95,{91:'全量微调脚本的窗口默认设为 768 格。'}]]));
  }

  function matrix(name, values, unit) {
    const fig = el('figure', 'pipeline-matrix'), cells = group('cells');
    for (const row of values) for (const v of row) {
      const cell = el('span', '', v.toFixed(2));
      const pct = Math.min(65, Math.abs(v) / unit * 65);
      cell.style.background = 'color-mix(in srgb,var(--' + (v < 0 ? 'violet' : 'mint') + ') ' + pct + '%, var(--subtle))';
      cells.append(cell);
    }
    fig.append(cells, el('figcaption', '', name));
    return fig;
  }
  function flowNode(label, shape) {
    const node = el('div');
    node.append(el('b', '', label), el('small', '', shape));
    return node;
  }
  function lora() {
    const config = new MM.engine.MiniMindConfig();
    const h = config.hidden_size, count = MM.engine.countParams(config).total, layers = 2 * config.num_hidden_layers;
    let rank = 16, alpha = 'auto', changed = false;
    const scope = metric('可训练参数', 'trainable'), full = metric('全量微调参数', 'full');
    const share = metric('挂载后可训练占比', 'share'), scale = metric('增量缩放', 'scale');
    const flow = group('flow'), matrices = group('matrices'), explanation = note('');
    const controls = group('controls',
      slider('rank', '秩（rank）· 中间通道数', 1, 64, 1, rank, v => {rank = v; update();}),
      select('lora-alpha', '缩放系数 α 的取值', [{value:'auto', label:'跟随秩（源码默认）'},
        ...[8,16,32].map(n => ({value:String(n), label:'固定为 ' + n}))], alpha, v => {alpha = v; update();}),
      toggle('lora-update', '给 B 加入示例更新', changed, v => {changed = v; update();}),
      note('先打开 B 的更新，再改秩。观察新增通道怎样改变矩阵里的数字。'));
    // model/model_lora.py 9–20、65–68。只需切片 B 的三行与 A 的三列，仍对全部 rank 个通道求和。
    const W = [[.14,-.08,.04],[.02,.10,-.03],[-.05,.07,.12]];
    const rng = MM.math.mulberry32(12);
    const A = Array.from({length:64}, () => Array.from({length:3}, () =>
      .02 * Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng())));
    const B = Array.from({length:3}, () => Array.from({length:64}, () => (rng() - .5) * 1.2));
    function update() {
      const scaling = alpha === 'auto' ? 1 : Number(alpha)/rank, trainable = layers * (h+h) * rank;
      scope.set(fmt(trainable)); full.set(fmt(count)); share.set((100*trainable/(count+trainable)).toFixed(2)+'%'); scale.set(scaling.toFixed(2));
      flow.replaceChildren(flowNode('输入', h + ' 维'), '→', flowNode('A 压缩', rank + ' × ' + h), '→',
        flowNode('B 展开', h + ' × ' + rank), '→', flowNode('加回原输出', h + ' 维'));
      const delta = MM.math.matmul(B.map(row => row.slice(0, rank)), A.slice(0, rank))
        .map(row => row.map(v => changed ? v * scaling : 0));
      const merged = W.map((row, i) => row.map((v, j) => v + delta[i][j]));
      matrices.replaceChildren(matrix('冻结的 W', W, .25), '+', matrix('增量 (B × A) × 缩放', delta, .25), '=', matrix('合并后的权重', merged, .25));
      explanation.textContent = layers + ' 处 ×（' + h + ' × ' + rank + ' + ' + rank + ' × ' + h + '）= ' + fmt(trainable) +
        '。占比的分母是原模型加适配器，共 ' + fmt(count + trainable) + ' 个参数。';
    }
    update();
    return group('stage', laboratory('只学一张低秩补丁', '低秩适配（Low-Rank Adaptation，LoRA）保留原权重 W，在旁边接两张窄表 A 和 B。仍然用领域问答的助手标签算交叉熵，优化器只更新这两张表。',
      fold('看一条用来学习自我介绍的对话', el('pre','pipeline-data',JSON.stringify({conversations:[
        {role:'user',content:'你叫什么名字？'},{role:'assistant',content:'您好，我名叫 MiniMind，是由 Jingyao Gong 开发的人工智能助手。'}
      ]},null,2))),
      group('grid', controls, group('display', title('minimind-3 · 每个适配器的支路'), flow,
        group('metrics', scope.box, full.box, share.box, scale.box), explanation)),
      title('一个 768 × 768 投影的左上角'), note('下图取三行三列，用教学数值演示合并。源码让 A 从小随机数起步，B 从全零起步，所以接上支路的那一刻，输出和原模型完全相同。'),
      matrices, equation('新权重 = W + (B × A) × (α / rank)。α 留空时取 rank，缩放等于 1。'),
      note('默认模型有 8 层。每层的查询投影 q_proj 和输出投影 o_proj 都是 768 × 768，共挂载 16 处。键和值投影是 384 × 768，前馈投影与词表输出也都是长方形，均保留原权重。')),
      sources([[LORA,7,20,{10:'缺省时令 α 等于秩。',15:'A 用标准差 0.02 的正态随机数初始化。',17:'B 从零开始。'}],
        [LORA,23,34,{25:'筛选输入和输出宽度相同的线性层。',32:'把支路加回原输出。'}],
        [MODEL,98,105,{100:'默认查询投影和输出投影都是方阵。'}],
        [LORA,63,69,{67:'先算 B 乘 A，再乘缩放并加回原权重。'}],
        ['trainer/train_lora.py',72,74,{72:'脚本默认秩为 16。'}],
        ['trainer/train_lora.py',125,145,{130:'按挂载后的总数计算占比。',139:'原模型参数在这里被冻结。',142:'沿用监督微调的对话数据格式。'}]]));
  }

  function roleBox(label, main, sub) {
    const node = group('role', el('b', '', label), el('span', '', main));
    if (sub) node.append(el('small', '', sub));
    return node;
  }
  function dpo() {
    let policy = 2, reference = 1, beta = .15, axis = 'beta';
    const gap = metric('相对偏好差 m', 'margin'), loss = metric('这一对的损失', 'loss');
    const plot = graph({title:'偏好差与 β 怎样改变 DPO 损失', yLabel:'损失（越低越好）'});
    const controls = group('controls', slider('policy', '当前模型 · 好答减差答', -6, 6, .25, policy, v => {policy = v; update();}),
      slider('reference', '参考模型 · 好答减差答', -6, 6, .25, reference, v => {reference = v; update();}),
      slider('beta', '偏好强度 β', .05, 1, .01, beta, v => {beta = v; update();}),
      select('dpo-axis', '曲线的横轴', [{value:'beta', label:'偏好强度 β'}, {value:'margin', label:'相对偏好差 m'}],
        axis, v => {axis = v; update();}));
    function update() {
      // trainer/train_dpo.py 34–50。输入范围有界，log1p(exp(-βm)) 等于 -logsigmoid(βm)。
      const m = policy - reference, calculate = (b, diff) => Math.log1p(Math.exp(-b*diff));
      const value = calculate(beta, m), onBeta = axis === 'beta';
      gap.set(signed(m)); loss.set(dec(value));
      const domain = onBeta ? [0,1] : [-12,12];
      const series = onBeta ?
        [{name:'当前偏好差', values:curve(...domain, x => calculate(x,m))},
         {name:'好坏颠倒后', values:curve(...domain, x => calculate(x,-m))}] :
        [{name:'当前 β = ' + beta, values:curve(...domain, x => calculate(beta,x))},
         {name:'默认 β = 0.15', values:curve(...domain, x => calculate(.15,x))}];
      series.push({name:'当前取值', values:[[onBeta ? beta : m, value]]});
      plot.update(series, {xLabel:onBeta ? '偏好强度 β' : '当前差值 − 参考差值', xDomain:domain});
    }
    update();
    return group('stage', laboratory('同一道题，比较两份回答', '直接偏好优化（Direct Preference Optimization，DPO）给每个问题配一份被选中的好答和一份落选的差答。它比较当前模型和冻结参考模型各自有多偏爱好答。',
      title('问题 · 一小时有多少分钟？'),
      group('pair', roleBox('选中（chosen）', '“一小时有六十分钟。”'), roleBox('落选（rejected）', '“一小时有十分钟。”')),
      note('两份回答的提问相同。每份的分数是所有受监督词元的对数概率之和。差值为正，表示该模型更偏爱选中的回答。拖滑块可以模拟不同模型。'),
      group('grid', controls, group('display', title('偏好如何变成损失'), plot, group('metrics', gap.box, loss.box))),
      equation('m = 当前模型的差值 − 参考模型的差值。损失 = −ln sigmoid(β × m)。当两者偏好一样，损失恒为 ln 2 ≈ 0.693。')),
      sources([[DPO,34,50,{36:'先把有效回复位置的对数概率相加。',48:'当前偏好差减去参考偏好差。',49:'由 β 调整损失对差值的敏感程度。'}],
        [DPO,140,143,{143:'命令行默认 β 为 0.15。'}],[DPO,209,214,{214:'启动脚本把命令行的 β 传入训练循环。'}]]));
  }

  function rewardGroup() {
    // trainer/train_grpo.py 123–126：unbiased=False 用总体标准差，稳定项加在标准差外面。
    const rewards = [2,1,1.5,0,-1,.5], defaults = rewards.slice();
    const answers = ['六十分钟。','60 分钟。','一小时就是六十分钟。','大约一百分钟。','十分钟。','六十。'];
    const mean = metric('组内均值', 'mean'), std = metric('总体标准差', 'std');
    const rows = rewards.map((r,i) => {
      const field = slider('reward-'+i, '回答 ' + (i+1) + ' 的奖励', -3, 3, .25, r, v => {rewards[i] = v; update();});
      const bar = el('i'), axis = group('axis', bar), value = el('strong');
      value.dataset.result = 'adv-'+i;
      return {node:group('reward', el('span', '', answers[i]), field, axis, value), field, bar, value};
    });
    function update() {
      const stats = MM.math.stats(rewards);
      mean.set(dec(stats.mean)); std.set(dec(stats.std));
      rows.forEach(({bar,value},i) => {
        const a = (rewards[i]-stats.mean)/(stats.std+1e-4);
        value.textContent = signed(a);
        // N=6 时单个标准化值的绝对值不超过 √5。保持每次拖动的横轴刻度相同。
        const width = Math.abs(a)/Math.sqrt(5)*50;
        bar.style.width = width+'%';
        bar.style.left = (a < 0 ? 50-width : 50)+'%';
        bar.style.background = a < 0 ? 'var(--violet)' : 'var(--mint)';
      });
    }
    function preset(values) {
      values.forEach((v,i) => {
        rewards[i] = v;
        rows[i].field.querySelector('input').value = String(v);
        rows[i].field.querySelector('output').value = String(v);
      });
      update();
    }
    update();
    return group('display', title('组相对策略优化（GRPO）· 为同一题的六个回答打分'),
      note('题目是“一小时有多少分钟？”每个滑块代表整份回答得到的示例奖励。实际脚本把奖励模型的评分与长度、思考格式、重复等规则合在一起。'),
      ...rows.map(r => r.node), note('中线是优势 0。右边表示高于组均值，左边表示低于组均值，数字给出方向和大小。'),
      group('inline', extra('让六个奖励相同', () => preset(Array(6).fill(1))), extra('恢复示例奖励', () => preset(defaults))),
      group('metrics', mean.box, std.box),
      equation('优势 A = (奖励 − 组均值) / (组内总体标准差 + 0.0001)。同一份回答得分不变，也会因为同组其他回答的分数改变而升降。'));
  }

  function clipLab() {
    let epsilon = .2, ratio = 1.2, advantage = 1;
    const goal = metric('裁剪后的目标', 'objective'), raw = metric('原始目标', 'raw');
    const plot = graph({title:'PPO 近端策略目标的裁剪', xDomain:[0,2], xLabel:'新概率 / 采样时的旧概率', yLabel:'目标（越高越好）'});
    function update() {
      const clipped = x => Math.min(x*advantage, clamp(x,1-epsilon,1+epsilon)*advantage);
      raw.set(dec(ratio*advantage)); goal.set(dec(clipped(ratio)));
      plot.update([{name:'原始目标', values:curve(0,2,x => x*advantage)},
        {name:'取较小值后', values:curve(0,2,clipped)}, {name:'当前取值', values:[[ratio,clipped(ratio)]]}]);
    }
    const controls = group('controls',
      slider('epsilon', '裁剪宽度 ε', .05, .5, .01, epsilon, v => {epsilon = v; update();}),
      slider('ratio', '新旧概率比 r', 0, 2, .02, ratio, v => {ratio = v; update();}),
      slider('advantage', '这个词元的优势 A', -2, 2, .1, advantage, v => {advantage = v; update();}),
      note('A 为正时看曲线右侧，A 为负时看左侧。试着找出从哪里开始，沿有利方向再改概率也得不到更大的目标值。'));
    update();
    return group('stack', title('新策略可以走多远？'), group('grid', controls,
      group('display', plot, group('metrics', raw.box, goal.box))),
      equation('目标 = min(r × A, clip(r, 1−ε, 1+ε) × A)。clip 把概率比限制在区间内，然后选择较保守的一项。训练最小化这个目标的负值，并加上参考模型惩罚。'));
  }

  function klLab() {
    let gap = 0;
    const kl = metric('单个词元的惩罚估计', 'kl'), ppo = metric('PPO 加入损失', 'ppo-kl'), grpo = metric('GRPO 加入损失', 'grpo-kl');
    const plot = graph({title:'参考模型的 KL 惩罚估计', xDomain:[-2,2], xLabel:'参考对数概率 − 当前对数概率', yLabel:'单词元估计值'});
    const estimate = x => Math.expm1(x)-x; // train_grpo.py 134–135；train_ppo.py 206–207。
    const line = {name:'exp(d) − d − 1', values:curve(-2,2,estimate)};
    function update() {
      const value = estimate(gap);
      kl.set(dec(value)); ppo.set((.02*value).toFixed(4)); grpo.set((.1*value).toFixed(4));
      plot.update([line,{name:'当前取值', values:[[gap,value]]}]);
    }
    update();
    return group('stack', title('离参考模型多远？'), group('grid', group('controls',
      slider('kl-gap', '参考与当前的对数概率差 d', -2, 2, .05, gap, v => {gap = v; update();}),
      note('这里比较冻结的参考模型和当前模型。d = 0 时两者给该词元的概率相同。')),
      group('display', plot, group('metrics', kl.box, ppo.box, grpo.box))),
      equation('KL 散度（Kullback–Leibler divergence）的单词元估计 = exp(d) − d − 1。概率越偏离参考值，惩罚越大；两侧增长速度不同。系数默认是 PPO 0.02、GRPO 0.1。'));
  }

  function rl() {
    const roles = group('network',
      roleBox('策略模型（Actor）', '提问 → 采样回答', '记录旧概率，把同一回答交给右侧三个模型。'),
      group('connector'),
      group('branches', roleBox('奖励模型（Reward）', '读问题与回答 → 整体奖励', '评分与格式等奖励一起加到回答末尾。'),
        roleBox('价值模型（Critic）', '读回答前缀 → 预计回报', '把估值和实际奖励合起来，从后往前估算优势。'),
        roleBox('参考模型（Reference）', '读同一回答 → 参考概率', '冻结参数，与当前策略的概率一起算 KL 惩罚。')),
      group('connector'), roleBox('更新参数', '优势、概率比与 KL → 更新策略', '用估算的回报同时训练价值模型。'));
    return group('stage', laboratory('一个问题，多次作答，再按反馈调整', '近端策略优化（PPO）和组相对策略优化（GRPO）先让模型作答，再根据反馈调整下次生成这些词元的概率。优势衡量的是回答比预期好多少。',
      rewardGroup(), title('PPO 的四个模型怎样配合'), roles,
      equation('奖励 + 价值估计 → 每步优势 → 更新策略。参考概率 → KL 惩罚 → 约束策略。PPO 同时拟合价值模型；GRPO 直接从组内回答的相对得分估计优势。'),
      clipLab(), klLab(),
      ui.tip('仓库的 train_grpo.py 默认用 CISPO，截断比率的上限为 5.0。选择 --loss_type grpo 才会使用上图的双侧裁剪。两种模式共用六个回答、组内优势和 KL 估计。')),
      sources([[GRPO,123,126,{125:'按同一题的全部回答求总体标准差。',126:'标准差加 0.0001，奖励全相等时优势为零。'}],
        [GRPO,134,145,{135:'以参考对数概率减当前对数概率来估计 KL。',139:'默认 CISPO 用截断且停止求导的权重乘对数概率。',144:'经典 GRPO 用裁剪目标加 KL 惩罚。'}],
        [GRPO,220,225,{221:'每题默认采样六次。',222:'默认 KL 系数为 0.1。',223:'默认策略目标是 CISPO。',224:'经典 GRPO 的 ε 默认是 0.2。'}],
        [PPO,132,149,{140:'整段回答的外部奖励加在末尾。',146:'用价值估计从后往前算每步优势。'}],
        [PPO,203,215,{206:'参考概率决定 KL 惩罚。',208:'最小化裁剪后目标的负值。',212:'价值模型另外拟合回报。'}],
        [PPO,328,334,{329:'PPO 的裁剪宽度默认为 0.2。',331:'PPO 的参考 KL 系数默认为 0.02。'}],
        [PPO,379,390,{383:'冻结参考模型。',387:'创建价值模型。',390:'加载奖励模型。'}]]));
  }

  function distill() {
    let temperature = 1.5, alpha = .5, student = 'uncertain', target = 0;
    const options = ['六','三','十','二'], teacherLogits = [3.1,1.6,.7,-.3];
    const students = {uncertain:[1,1.3,.4,.1], close:[2.8,1.5,.6,-.2], match:teacherLogits};
    const display = group('display'), bars = group('stack');
    const ce = metric('标准答案 CE', 'ce'), kl = metric('分布差 KL', 'kl'), scaled = metric('T² × KL', 'soft'), mixed = metric('混合损失', 'mixed');
    const controls = group('controls',
      slider('temperature', '蒸馏温度 T', .5, 5, .1, temperature, v => {temperature = v; update();}),
      slider('alpha', '标准答案权重 α', 0, 1, .05, alpha, v => {alpha = v; update();}),
      select('student', '学生当前的判断', [{value:'uncertain',label:'拿不准答案'}, {value:'close',label:'和教师接近'},
        {value:'match',label:'与教师完全相同'}], student, v => {student = v; update();}),
      select('target', '样本里的正确下一词元', options.map((s,i) => ({value:String(i),label:s})), String(target), v => {target = Number(v); update();}));
    function bar(value, color, name) {
      const fill = el('i');
      fill.style.width = (100*value)+'%';
      fill.style.background = 'var(--'+color+')';
      const row = group('bars', group('track',fill), (100*value).toFixed(1)+'%');
      row.setAttribute('aria-label', name+' '+(100*value).toFixed(1)+'%');
      return row;
    }
    function update() {
      // trainer/train_distillation.py 25–38、68–93。CE 单独用原温度，KL 的目标方向是教师到学生。
      const logits = students[student], tempSoft = xs => MM.math.softmax(xs.map(x => x/temperature));
      const t = tempSoft(teacherLogits), s = tempSoft(logits);
      const divergence = t.reduce((sum,p,i) => sum+p*Math.log(p/s[i]), 0);
      const hard = -Math.log(MM.math.softmax(logits)[target]), soft = temperature**2*divergence;
      ce.set(dec(hard)); kl.set(dec(divergence)); scaled.set(dec(soft)); mixed.set(dec(alpha*hard+(1-alpha)*soft));
      bars.replaceChildren(...options.map((word,i) => group('prob', el('strong', '', word + (target===i ? '（答案）' : '')),
        bar(t[i], 'mint','教师'), bar(s[i],'violet','学生'))));
    }
    display.append(title('「一小时有＿」的四个候选'), note('每行上条为教师（绿色），下条为学生（紫色）。条长和右侧数字都是当前温度下的概率。'), bars);
    update();
    return group('stage', laboratory('观察老师给第二名多少机会', '知识蒸馏（Knowledge Distillation）让学生同时学习正确回复和教师对其他候选词的判断。这里取一个受监督位置，用四个候选的教学分数演示白盒蒸馏。脚本默认由 MoE 教师指导稠密学生。',
      group('grid', controls, display), group('metrics', ce.box, kl.box, scaled.box, mixed.box),
      equation('总损失 = α × CE + (1−α) × T² × KL(教师 ∥ 学生)。CE 用学生原始分数检查标准答案；KL 先把双方分数除以 T，再比较整张概率表。'),
      note('升温会让原本靠后的候选也获得明显的概率。源码乘 T² 补偿温度缩放对梯度大小的影响。把学生切到“与教师完全相同”，看看还有哪一项能继续教它。')),
      sources([[DISTILL,25,38,{29:'教师分数除以温度后转成概率。',31:'学生得到对数概率。',38:'教师到学生的 KL 乘温度平方。'}],
        [DISTILL,68,80,{72:'用原始学生分数算标准答案交叉熵。',79:'MoE 学生还会计入路由辅助损失。'}],
        [DISTILL,83,93,{85:'仅在有监督的位置比较教师和学生。',93:'α 乘标准答案损失，剩余权重乘蒸馏损失。'}],
        [DISTILL,160,166,{160:'默认搭配稠密学生和 MoE 教师。',165:'α 默认 0.5。',166:'温度默认 1.5。'}]]));
  }

  function table(headers, rows) {
    const root = el('table');
    const tr = el('tr');
    for (const text of headers) { const th = el('th','',text); th.scope = 'col'; tr.append(th); }
    const head = el('thead'); head.append(tr);
    const body = el('tbody');
    rows.forEach(row => {
      const line = el('tr');
      row.forEach(value => { const td = el('td'); td.append(value); line.append(td); });
      body.append(line);
    });
    root.append(head,body);
    return group('table', root);
  }
  function trainingGuide() {
    const commands = [
      ['预训练','train_pretrain.py','pretrain_t2t_mini.jsonl · 从头训练',682],
      ['监督微调','train_full_sft.py','sft_t2t_mini.jsonl · 读取预训练权重',712],
      ['低秩适配','train_lora.py','lora_medical.jsonl · 读取监督微调权重',770],
      ['直接偏好优化','train_dpo.py','dpo.jsonl · 同题两份回答',969],
      ['近端策略优化','train_ppo.py','rlaif.jsonl · 提示词与奖励模型',1110],
      ['组内奖励训练','train_grpo.py','rlaif.jsonl · 默认 CISPO，经典 GRPO 加 --loss_type grpo',1146],
      ['白盒蒸馏','train_distillation.py','sft_t2t_mini.jsonl · 读取教师与学生的监督微调权重',757]
    ];
    const commandView = group('stack');
    function showCommand(value) {
      const line = Number(value);
      commandView.replaceChildren(MM.codeview.create('README.md',{start:line-3,end:line,highlight:[line],
        notes:{[line]:'这一行是原仓库给出的单进程启动方式。'}}));
    }
    const picker = select('source-command','选择要核对的命令', commands.map(([label,,,line]) => ({label,value:String(line)})),
      String(commands[0][3]),showCommand);
    const commandSource = fold('核对 README 中的训练命令', picker, commandView);
    commandSource.addEventListener('toggle', () => {
      if (commandSource.open && !commandView.children.length) showCommand(picker.querySelector('select').value);
    });
    const box = ui.card('在 MiniMind 仓库里怎样训练',
      note('下面是原仓库的 Python 命令。准备相应的数据、环境和权重后，在仓库根目录执行 cd trainer，再按目的选择一行。预训练接监督微调可以得到基础对话模型，后续方法可以分别从相应权重开始。'),
      table(['训练方法','单进程命令','默认数据与起点'], commands.map(([label,script,data]) => [label,el('code','','python '+script),data])),
      commandSource,
      title('单张 NVIDIA 3090 的耗时估算'), 
      table(['模型','预训练','监督微调','两项合计¹','工具调用','AI 反馈强化学习（RLAIF）'],[
        ['minimind-3','1.21 小时','1.10 小时','2.31 小时','0.90 小时','1.10 小时'],
        ['minimind-3-moe','1.69 小时','1.54 小时','3.23 小时','1.26 小时','1.54 小时']]),
      note('¹ README 按对应 mini 数据各训练一轮估算。工具调用与 RLAIF 是单列实验，表中没有分别给出 LoRA、DPO、PPO、GRPO 或蒸馏的耗时。'),
      fold('核对 README 中的开销原表', MM.codeview.create('README.md',{start:616,end:624,highlight:[619,623,624],
        notes:{619:'这些是单卡 3090 的经验估算，硬件与数据规模都会影响用时。'}})));
    box.classList.add('pipeline-lab');
    return box;
  }

  const stages = [
    ['pretrain','预训练','Pretrain',pretrain],['sft','监督微调','SFT',sft],
    ['lora','低秩适配','LoRA',lora],['dpo','偏好学习','DPO',dpo],
    ['rl','强化学习','PPO / GRPO',rl],['distill','知识蒸馏','Distillation',distill]
  ];

  MM.registerChapter({
    id:'pipeline', order:12, group:'进阶训练', title:'训练流水线：Pretrain→SFT→LoRA→DPO→RL→蒸馏',
    subtitle:'从读懂一句话到根据反馈改进回答，比较六种训练方法怎样给模型出题、评分。',
    render(container) {
      release();
      addStyle();
      const lead = el('p', 'pipeline-lead');
      lead.append(el('strong','','把训练想成批改作业。'), '预训练让模型猜下一个词元，监督微调给出示范回答。改动下面的题目、评分规则或可训练参数，看看模型收到的学习信号怎样变化。');
      const tabs = group('tabs'), panel = el('div'), pages = new Map();
      tabs.setAttribute('role','tablist');
      tabs.setAttribute('aria-label','选择训练方法');
      panel.id = 'pipeline-panel';
      panel.setAttribute('role','tabpanel');
      let current = -1;
      const buttons = stages.map(([key,label,en], index) => {
        const button = el('button');
        button.type = 'button';
        button.id = 'pipeline-tab-'+key;
        button.dataset.stage = key;
        button.setAttribute('role','tab');
        button.setAttribute('aria-controls',panel.id);
        button.append(el('b','',label),el('small','',en));
        button.addEventListener('click', () => show(index));
        button.addEventListener('keydown', e => {
          const dest = {ArrowLeft:(index+stages.length-1)%stages.length,ArrowRight:(index+1)%stages.length,Home:0,End:stages.length-1}[e.key];
          if (dest === undefined) return;
          e.preventDefault(); show(dest); buttons[dest].focus();
        });
        return button;
      });
      function show(index) {
        if (current === index) return;
        current = index;
        buttons.forEach((b,i) => { b.setAttribute('aria-selected', String(i===index)); b.tabIndex = i===index ? 0 : -1; });
        if (!pages.has(index)) pages.set(index, stages[index][3]());
        panel.setAttribute('aria-labelledby',buttons[index].id);
        panel.replaceChildren(pages.get(index));
      }
      tabs.append(...buttons);
      container.append(lead,tabs,panel,trainingGuide(),ui.tasks([
        {question:'在预训练页把“我爱数学”的窗口从 8 格改为 4 格，哪些目标留下？',answer:'开始和结束标记各占一格，只剩两格给正文。“数学”被截掉，有效目标是“我”“爱”和结束标记。'},
        {question:'监督微调页打开第二轮对话，第二个问题和第二个回答各是什么颜色？',answer:'第二个问题仍提供上下文，标签是灰色的 −100。扫描器会重新寻找助手开头，因此第二个回答、结束符及随后的换行，只要留在窗口内都会变绿。'},
        {question:'把 LoRA 的秩从 16 调到 32，再打开 B 的示例更新，会看到什么？',answer:'每张窄表都有一条边随秩增长，可训练参数从 393,216 翻到 786,432。B 全零时合并矩阵等于原矩阵，打开示例更新后才出现可见差值。'},
        {question:'为什么 DPO 的两份偏好差相等时，调 β 也改变不了损失？',answer:'两者相减给出零，乘任何 β 仍是零。sigmoid(0) 为 0.5，所以损失始终是 −ln(0.5)，约为 0.693。'},
        {question:'在强化学习页让所有奖励相同，再给其中一个回答加分，其余回答的优势会怎样？',answer:'同分时每个分子都是零。单独给一份加分后，组均值也会上升，其他五份回答的奖励没变，却都低于新均值，于是得到负优势。'}
      ]),ui.next('glossary','你可以沿着三个问题读训练脚本：数据给了什么，哪些输出计分，哪些参数会更新。下一章可以按术语或张量形状回查。'));
      release = () => {
        for (const page of pages.values()) page.querySelectorAll('.mm-chart').forEach(chart => chart.destroy());
        pages.clear();
      };
      show(0);
    },
    destroy() { release(); release = () => {}; }
  });
})(globalThis.MM);




