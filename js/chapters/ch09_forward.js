// 第九章：读取共享模型的真实前向轨迹，让读者沿一个词元追踪残差加法并比较消融前后的预测。
(() => {
  'use strict';
  const {ui, charts, engine, math, lab} = MM;
  const {el} = ui;
  const modelSource = 'model/model_minimind.py';
  let dispose = () => {};

  function addStyle() {
    if (document.getElementById('style-forward')) return;
    const style = el('style');
    style.id = 'style-forward';
    style.textContent = `
      .forward-wrap,.forward-results{display:grid;gap:18px;min-width:0}
      .forward-wrap .card,.forward-grid>*{min-width:0}
      .forward-wrap .forward-intro{border-color:color-mix(in srgb,var(--mint) 30%,var(--border));background:linear-gradient(110deg,color-mix(in srgb,var(--mint) 9%,var(--surface)),var(--surface))}
      .forward-intro h2{color:var(--mint);font-size:13px}
      .forward-intro strong{display:block;margin-bottom:9px;font-size:clamp(19px,2vw,26px);line-height:1.45}
      .forward-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
      .forward-tools{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin:10px 0}
      .forward-wrap .forward-note{font-size:13px;color:var(--muted);line-height:1.65}
      .forward-status{min-height:1.6em;margin:7px 0}
      .forward-tokens{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
      .forward-chip{padding:4px 9px;border:1px solid var(--border);border-radius:6px;background:var(--panel);color:var(--body);font-size:13px}
      .forward-chip[aria-pressed=true]{border-color:var(--mint);color:var(--mint);background:color-mix(in srgb,var(--mint) 11%,var(--panel))}
      .forward-svg{display:block;width:100%;height:auto;max-height:163px;margin:12px 0;background:var(--panel);border-radius:10px}
      .forward-svg text{font:13px var(--sans);fill:var(--body)}
      .forward-svg .forward-number{font:600 15px var(--mono);fill:var(--text)}
      .forward-flow{stroke-dasharray:2 17;animation:forward-current 1.45s linear infinite}
      .forward-still .forward-flow{animation-play-state:paused}
      @keyframes forward-current{to{stroke-dashoffset:-38}}
      @media(prefers-reduced-motion:reduce){.forward-flow{animation:none}}
      .forward-reading{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:18px}
      .forward-reading>*,.forward-attn-card{min-width:0}
      .forward-reading h3,.forward-attn-card h3{font-size:14px}
      .forward-thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(208px,100%),1fr));gap:10px;margin-top:12px}
      .forward-attn-card{border:1px solid var(--border);border-radius:9px;padding:11px;background:var(--panel)}
      .forward-skipped{display:grid;min-height:120px;place-items:center;color:var(--muted);font-size:13px}
      .forward-bars{display:grid;gap:7px;margin-top:13px}
      .forward-rank{display:grid;align-items:center;grid-template-columns:minmax(70px,1fr) minmax(74px,3fr) minmax(64px,.65fr);gap:10px;line-height:1.25;font-size:13px}
      .forward-rank.forward-paired{grid-template-columns:minmax(60px,.9fr) minmax(70px,2fr) minmax(62px,.7fr) minmax(62px,.7fr) minmax(70px,1fr)}
      .forward-rank strong{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
      .forward-rank small{justify-self:end;font:12px var(--mono);color:var(--body)}
      .forward-bar-head{margin-bottom:4px;color:var(--muted);font-size:11px}
      .forward-bar-head span:nth-child(n+3){text-align:right}
      .forward-track{height:14px;display:flex;flex-direction:column;justify-content:center;gap:2px;border-right:1px solid var(--border);background:var(--panel);overflow:hidden}
      .forward-track i{display:block;height:5px;background:var(--mint);border-radius:0 3px 3px 0}
      .forward-track .forward-reference{background:var(--violet)}
      .forward-table-wrap{overflow-x:auto}
      .forward-table{width:100%;border-collapse:collapse;margin-top:10px;text-align:left;font-size:13px}
      .forward-table td,.forward-table th{padding:7px 9px;border-bottom:1px solid var(--line-soft)}
      .forward-table th{color:var(--muted)}
      .forward-table td:nth-child(n+2){font-family:var(--mono)}
      .forward-table td:nth-child(2){color:var(--mint)}
      .forward-source summary{color:var(--mint);margin-top:12px}
      @media(max-width:1020px){.forward-reading{grid-template-columns:1fr}}
      @media(max-width:620px){.forward-grid{grid-template-columns:1fr}.forward-rank.forward-paired{grid-template-columns:1fr 1.3fr 1fr 1fr 1fr;gap:3px}.forward-rank small{font-size:10px}}
    `;
    document.head.append(style);
  }

  function button(label, handler, classes = 'btn btn-quiet') {
    const node = el('button', classes, label);
    node.type = 'button';
    node.addEventListener('click', handler);
    return node;
  }
  const note = text => el('p', 'forward-note', text);
  const percent = p => (100 * p).toLocaleString('zh-CN', {minimumFractionDigits:2,maximumFractionDigits:3}) + '%';
  const signed = x => (x > 0 ? '+' : '') + Number(x.toPrecision(3));

  function tokenName(tokenizer, id) {
    if (id === tokenizer.padId) return '填充符';
    if (id === tokenizer.bosId) return '开头符';
    if (id === tokenizer.eosId) return '结束符';
    if (tokenizer.realIdOf) {
      const info = MM.tokenizer.tokenInfo(tokenizer.realIdOf(id));
      if (info.text === null) return '字节 ' + info.bytes.map(b => b.toString(16).padStart(2,'0')).join(' ');
    }
    return tokenizer.tokenText(id).replace(/ /g,'␠').replace(/\n/g,'↵').replace(/\r/g,'␍').replace(/\t/g,'⇥');
  }

  function svg(tag, attributes, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attributes).forEach(([key,value]) => node.setAttribute(key,value));
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function riverGraphic(trace, pos, layer, channel, moving) {
    // model/model_minimind.py 第 197–198 行：残差的每一个坐标都经历两次加法。
    const offset = pos * trace.input.shape[2] + channel;
    const graphic = svg('svg',{class:'forward-svg' + (moving ? '' : ' forward-still'),
      viewBox:'0 0 650 132', role:'img','aria-label':'第' + (layer+1) + '层的残差流与两个分支的真实贡献'});
    function stream(d, color, width, active = true) {
      const shape = {d,fill:'none','stroke-linecap':'round'};
      graphic.append(svg('path',{...shape,stroke:active ? color : 'var(--border)','stroke-width':width,opacity:'.46'}));
      if (active) graphic.append(svg('path',{...shape,class:'forward-flow',stroke:color,'stroke-width':2}));
    }
    stream('M29 86 C130 78 158 96 236 86 S395 78 449 86 S561 94 621 86','var(--mint)',10);
    stream('M209 36 C209 65 225 69 257 85','var(--blue)',6,!!trace.attention);
    stream('M412 36 C412 65 431 73 458 86','var(--amber)',6,!!trace.ffn);
    function caption(x,y,label,number) {
      graphic.append(svg('text',{x,y,'text-anchor':'middle',class:number?'forward-number':''},label));
    }
    const a = trace.attention?.output.data[offset] ?? 0, f = trace.ffn?.output.data[offset] ?? 0;
    caption(67,66,'进入本层'); caption(67,116,signed(trace.input.data[offset]),true);
    caption(209,22,trace.attention ? '注意力' : '注意力已跳过'); caption(266,55,signed(a),true);
    caption(412,22,trace.ffn ? '前馈' : '前馈已跳过'); caption(469,55,signed(f),true);
    caption(586,66,'流向下一站'); caption(586,116,signed(trace.hidden.data[offset]),true);
    return graphic;
  }

  function probabilityBars(entry, full, active, host) {
    // model/model_minimind.py 第 253、273、283 行：只从最后位置的全词表分数换算候选概率。
    const V = entry.config.vocab_size;
    const left = math.softmax(full.logits.data.subarray(-V));
    const paired = full !== active;
    const right = paired ? math.softmax(active.logits.data.subarray(-V)) : left;
    const best = right.map((p,i) => i).sort((a,b) => right[b] - right[a]).slice(0,10);
    const peak = left.reduce((bestId,p,i) => p > left[bestId] ? i : bestId,0);
    const scale = Math.max(left[peak],right[best[0]]);
    const rowClass = 'forward-rank' + (paired ? ' forward-paired' : '');
    const bars = el('div','forward-bars');
    const header = el('div',rowClass+' forward-bar-head');
    const labels = paired ? ['候选','紫色为完整模型，绿色为消融后','完整','消融后','变化（百分点）'] :
      ['候选','概率（最长条对应第一名）','完整模型'];
    header.append(...labels.map(label => el('span','',label)));
    bars.append(header);
    for (const id of best) {
      const row = el('div',rowClass);
      const label = el('strong','',tokenName(entry.tokenizer,id));
      label.title = label.textContent + ' · 编号 ' + id;
      const track = el('span','forward-track');
      function stripe(p,cls) {
        const stripe = el('i',cls);
        stripe.style.width = 100*p/scale + '%';
        track.append(stripe);
      }
      if (paired) stripe(left[id],'forward-reference');
      stripe(right[id],'');
      row.append(label,track,el('small','',percent(left[id])));
      if (paired) row.append(el('small','',percent(right[id])),el('small','',signed((right[id]-left[id])*100)));
      bars.append(row);
    }
    let summary = '条形按全词表概率从高到低排列，展示前 ' + best.length + ' 名。';
    if (paired) {
      const shift = right.reduce((total,p,i) => total + Math.abs(p-left[i]),0)/2;
      summary = '完整模型首选「' + tokenName(entry.tokenizer,peak) + '」，消融后首选「' + tokenName(entry.tokenizer,best[0]) +
        '」。全词表有 ' + percent(shift) + ' 的概率份额换了归属。下方按消融后的概率排序。';
    }
    host.replaceChildren(note(summary),bars);
  }

  function shapeTable(cfg, trace, result, seq, index) {
    // 第 113–124、146、159、191–198、235、253 行。真实配置只计算形状，无须分配 64M 模型。
    const real = new engine.MiniMindConfig();
    const layer = trace.layers[index], R = real.hidden_size, sq = [1,seq];
    const dims = a => Array.isArray(a) ? '['+a.join(', ')+']' : a;
    const layerRows = [
      ['词元编号',sq,sq], ['查表取得向量',trace.embedding.shape,[...sq,R]],
      ['注意力入口归一化',layer.attentionInput?.shape,[...sq,R]],
      ['查询分头（重排前）',layer.attention && [...sq,cfg.num_attention_heads,cfg.head_dim],[...sq,real.num_attention_heads,real.head_dim]],
      ['键 / 值分头（复制前）',layer.attention && [...sq,cfg.num_key_value_heads,cfg.head_dim],[...sq,real.num_key_value_heads,real.head_dim]],
      ['各头的注意力概率',layer.attention?.probs.shape,[1,real.num_attention_heads,seq,seq]],
      ['第一次残差相加后',layer.afterAttention.shape,[...sq,R]],
      ['前馈入口归一化',layer.ffnInput?.shape,[...sq,R]]
    ];
    if (cfg.use_moe) {
      layerRows.push(['专家路由概率',layer.ffn?.routerProbs.shape,'稠密前馈，无路由'],
        ['前馈展开（首个收到词元的专家）',layer.ffn?.experts.find(Boolean)?.gate.shape,[...sq,real.intermediate_size]]);
    } else layerRows.push(['前馈展开',layer.ffn?.gate.shape,[...sq,real.intermediate_size]]);
    layerRows.push(['第二次残差相加后',layer.hidden.shape,[...sq,R]],['末端归一化',trace.finalHidden.shape,[...sq,R]],
      ['全词表分数',result.logits.shape,[...sq,real.vocab_size]]);
    const table = el('table','forward-table'), header = el('tr');
    header.append(...['经过的位置','当前小模型（'+cfg.num_hidden_layers+' 层）','MiniMind-3（'+real.num_hidden_layers+' 层）'].map(h=>el('th','',h)));
    const head = el('thead'), body = el('tbody');
    head.append(header);
    for (const [stage,local,ref] of layerRows) {
      const row = el('tr');
      row.append(el('td','',stage),el('td','',dims(local) || '已跳过'),el('td','',dims(ref)));
      body.append(row);
    }
    table.append(head,body);
    return table;
  }

  function sources() {
    const extra = el('details','forward-source');
    extra.append(el('summary','','查看层的堆叠与输出头'),
      MM.codeview.create(modelSource,{start:225,end:235,highlight:[226,235],notes:{226:'把上一层的输出交给下一层。',235:'最后一次归一化整理所有位置的向量。'}}),
      MM.codeview.create(modelSource,{start:245,end:253,highlight:[247,253],notes:{253:'每个位置的向量都在这里变成全词表分数。'}}));
    return ui.card('对应源码',MM.codeview.create(modelSource,{start:191,end:199,highlight:[192,197,198],
      notes:{197:'先把注意力读到的线索加回输入。',198:'再把前馈网络整理出的特征加回刚更新的向量。'}}),extra);
  }

  function render(container) {
    dispose();
    addStyle();
    const root = el('div','forward-wrap');
    const intro = ui.card('一句话理解',el('strong','','把一行数字想成一条河。每层有两条支流，把新线索加进主河道。'),
      el('p','','模型把一句话拆成词元（Token），给每个位置一行数字。注意力（Attention）从前文和当前位置取线索，前馈网络（FFN）再整理这个位置的特征。一路往下传的数字叫残差流（Residual Stream）。'));
    intro.classList.add('forward-intro');
    const modelChoice = ui.select({label:'模型来源',value:'lab',options:[
      {value:'lab',label:'训练实验室当前模型'},{value:'random',label:'随机初始化的对照模型（默认结构）'}],
      onChange:value => {mode = value; changeModel();}});
    const prompt = el('input');
    prompt.type = 'text'; prompt.maxLength = 512;
    prompt.setAttribute('aria-label','输入文本');
    const inputLabel = el('label','field');
    inputLabel.append(el('span','','输入文本'),prompt);
    const inputs = el('div','forward-grid'); inputs.append(modelChoice,inputLabel);
    const modelNote = note('');
    const links = el('div','forward-tools');
    links.append(modelNote,ui.link('trainlab','去训练实验室','btn btn-quiet','arrow'));
    const positionNote = note(''); positionNote.classList.add('forward-status');
    positionNote.setAttribute('role','status');
    const tokens = el('div','forward-tokens');
    const layerField = el('div');
    const ablation = ui.select({label:'消融方式',value:'none',options:[
      {value:'none',label:'保留全部计算'},{value:'skipLayer',label:'跳过整层'},
      {value:'skipAttention',label:'仅跳过注意力'},{value:'skipFFN',label:'仅跳过前馈网络'}],
      onChange:value => {skip = value; compute();}});
    const experiment = el('div','forward-grid'); experiment.append(layerField,ablation);
    const sample = button('填入词表示例',() => {prompt.value = example(entry); readText();});
    const tools = el('div','forward-tools'); tools.append(note('点击词元切换观察位置。下一个词元的预测始终取句尾。'),sample);
    const controls = ui.card('把一句话送进模型',inputs,links,positionNote,tokens,tools,experiment,
      note('消融（Ablation）会暂时跳过所选层的某项计算。用同一句话和同一套权重再跑一次，就能量出这一改动对预测的影响。'));

    const panel = el('div','forward-results');
    const river = el('div'), channelField = el('div'), riverLabel = el('h3');
    const play = button('暂停水流',() => {moving = !moving; drawRiver();});
    const riverHeader = el('div','forward-tools');
    riverHeader.append(riverLabel,play);
    const riverPanel = ui.card('残差怎样相加',riverHeader,river,channelField,
      note('拖动通道，追踪同一个坐标上的两次加法。图上显示约三位有效数字。支流的数值可正可负。'));
    const heat = el('div'), curve = el('div'), hiddenCaption = note('');
    heat.append(el('h3','','隐藏状态（Hidden State）'));
    curve.append(el('h3','','向量长度（L2 范数）'));
    const heatHost = el('div'), normHost = el('div'), selectedNorm = note('');
    heat.append(heatHost); curve.append(normHost,selectedNorm);
    const reading = el('div','forward-reading'); reading.append(heat,curve);
    const residualPanel = ui.card('沿着同一个词元看每一层',hiddenCaption,reading,
      note('热力图的每列是一个通道，同一颜色对应同一数值。曲线衡量整行数字离全零有多远。横轴的 0 表示刚查完嵌入表。'));
    const thumbs = el('div','forward-thumbs'), headField = el('div');
    const attentionPanel = ui.card('每一层都在看谁',note('每行是发起查询的位置，每列是它能看到的位置。越亮表示分给那一列的注意力越多。所有小图共用 0 到 1 的色标。'),headField,thumbs);
    const prediction = el('div'), predictionTitle = el('h3');
    const outputPanel = ui.card('下一个词元的前十名',predictionTitle,
      note('输出头给词表里的每一项打分（Logits）。用 Softmax 把所有分数一起换成概率，再挑出前十名。'),prediction);
    const dimensions = el('div','forward-table-wrap'), shapeNote = note('');
    const shapePanel = ui.card('张量形状追踪器',shapeNote,dimensions);
    panel.append(riverPanel,residualPanel,attentionPanel,outputPanel,shapePanel);
    root.append(intro,controls,panel,sources(),ui.tasks([
      {question:'选同一层，先跳过注意力，再跳过前馈。两条支流的数字怎样变？',answer:'被跳过的支流贡献变成 0。跳过注意力时，前馈收到的输入也变了，所以它的贡献可能跟着变。'},
      {question:'跳过整层时，在热力图里寻找两行完全相同的颜色。它们是哪两行？',answer:'被跳过的层直接传递输入。这一层的输出与上一行逐个通道相同，范数曲线上这段也变成水平线。'},
      {question:'点第一个词元，再点句尾。注意力图中，两者分别能读到多少位置？',answer:'第一个词元只能读到自己，第一行第一个格子为 1。句尾可以读自己和此前所有位置，各格的概率加起来约为 1。'},
      {question:'如果跳过一层以后，首选词元没变，怎样看出这一层仍有作用？',answer:'看每个候选的概率变化和全词表转移的概率份额。首选词元可以保持第一名，但各候选得到的概率已经重新分配。'}
    ]),ui.next('sampling','句尾向量已经变成全词表概率。下一章可以调节温度，亲手从这些候选中抽出下一个词元。'));
    container.append(root);
    const palette = globalThis.getComputedStyle?.(root);
    const mint = palette?.getPropertyValue('--mint').trim();
    const violet = palette?.getPropertyValue('--violet').trim();

    let mode = 'lab', entry, randomEntry, layer = 0, channel = 0, head = 0, pos = 0, skip = 'none', moving = true;
    let ids = [], baseline = null, result = null, timer, revision = 0, selectionNote = '';
    let stateCharts = [], attentionCharts = [];
    function clean(list) { for (const chart of list) chart.destroy(); list.length = 0; }
    function example(e) {
      if (!e) return '';
      const tok = e.tokenizer;
      const first = Array.from(lab.corpusText(e.corpusId)).slice(0,7).join('');
      for (const text of [first,'山上的风','我爱数学']) {
        if (text && tok.decode(tok.encode(text)) === text) return text;
      }
      for (let id = 3; id < tok.vocabSize; id++) {
        const text = tok.decode([id]);
        if (text.trim() && tok.encode(text).length) return text;
      }
      return '';
    }
    function choices(n, label, fn, value) {
      return ui.select({label,value:String(value),options:Array.from({length:n},(_,i)=>({value:String(i),label:'第 '+(i+1)+' '+(label==='注意力头'?'个头':'层')})),
        onChange:v=>fn(Number(v))});
    }
    function changeModel() {
      const current = lab.get();
      if (mode === 'random' && !randomEntry) randomEntry = lab.createEntry({seed:19});
      entry = mode === 'lab' ? current : randomEntry;
      if (!entry) {
        ++revision; clearTimeout(timer); result = baseline = null; panel.hidden = true;
        modelNote.textContent = '当前没有可用的实验模型。';
        return;
      }
      const {config:c,tokenizer:t} = entry;
      modelNote.textContent = (entry.trained ? '训练了 '+entry.steps+' 步' : '随机初始化')+' · '+t.name+'词表 · '+c.vocab_size+' 项 · '+c.num_hidden_layers+' 层 · '+c.hidden_size+' 个通道';
      layer = Math.min(layer,c.num_hidden_layers-1); head = Math.min(head,c.num_attention_heads-1); channel = Math.min(channel,c.hidden_size-1);
      layerField.replaceChildren(choices(c.num_hidden_layers,'观察哪一层',i=>{
        layer=i;
        if (skip !== 'none') compute(); else if (result) {drawRiver(); drawShapes(); drawNormValue();}
      },layer));
      headField.replaceChildren(choices(c.num_attention_heads,'注意力头',i=>{head=i; if(result) drawAttention();},head));
      channelField.replaceChildren(ui.slider({label:'观察向量的通道',min:1,max:c.hidden_size,value:channel+1,
        onChange:v=>{channel=v-1; if(result) drawRiver();}}));
      readText();
    }
    function readText() {
      if (!entry) return;
      const tok = entry.tokenizer, text = prompt.value;
      const all = tok.encode(text);
      const total = tok.kind === 'bpe-subset' ? MM.tokenizer.encode(text).length : Array.from(text).length;
      const limit = Math.min(16, entry.config.max_position_embeddings);
      ids = all.slice(-limit); pos = Math.max(ids.length-1,0); baseline = null;
      selectionNote = ids.length ? '模型读入 '+ids.length+' 个词元。' :
        (text ? '这段文字没有匹配的词元。请换一段文字，或填入词表示例。' : '输入几个字，或填入词表示例开始观察。');
      if (all.length > limit) selectionNote += '长句取末尾 '+limit+' 个已识别词元。';
      if (total > all.length) selectionNote += '本词表略过了 '+(total-all.length)+' 个'+(tok.kind==='bpe-subset'?'原始词元。':'字符。');
      tokens.replaceChildren();
      ids.forEach((id,i) => {
        const chip = button((i+1)+' · '+tokenName(tok,id),()=>{
          pos=i; markTokens();
          if (result) {drawRiver(); drawHidden(); drawAttention();}
        },'forward-chip');
        chip.title='位置 '+(i+1)+'，词表编号 '+id;
        tokens.append(chip);
      });
      markTokens(); compute();
    }
    function markTokens() {
      Array.from(tokens.children).forEach((chip,i)=>chip.setAttribute('aria-pressed',String(i===pos)));
    }
    function compute() {
      const version = ++revision;
      clearTimeout(timer);
      result = null;
      positionNote.textContent = selectionNote;
      if (!ids.length) {
        panel.hidden = true; clean(stateCharts); clean(attentionCharts); return;
      }
      panel.hidden = true;
      positionNote.textContent += ' 正在计算各层。';
      function* passes() {
        const options = {collect:true,training:false};
        if (!baseline) baseline = yield* entry.model.forwardSteps(ids,options);
        if (skip === 'none') return baseline;
        return yield* entry.model.forwardSteps(ids,{...options,ablate:{[skip]:layer}});
      }
      const work = passes();
      function advance() {
        if (version !== revision) return;
        const start = performance.now();
        let part;
        do { part = engine.noGrad(()=>work.next()); } while (!part.done && performance.now()-start < 12);
        if (!part.done) {timer=setTimeout(advance,0); return;}
        result = part.value;
        positionNote.textContent = selectionNote;
        panel.hidden = false;
        drawRiver(); drawHidden(); drawAttention(); drawShapes();
        predictionTitle.textContent = '接在「'+tokenName(entry.tokenizer,ids[ids.length-1])+'」之后';
        probabilityBars(entry,baseline,result,prediction);
      }
      advance();
    }

    function drawRiver() {
      if (!result) return;
      riverLabel.textContent = '第 '+(layer+1)+' 层 · 位置 '+(pos+1)+'「'+tokenName(entry.tokenizer,ids[pos])+'」 · 通道 '+(channel+1);
      play.textContent = moving ? '暂停水流' : '播放水流';
      river.replaceChildren(riverGraphic(result.trace.layers[layer],pos,layer,channel,moving));
    }
    function drawHidden() {
      clean(stateCharts);
      const trace = result.trace, N = trace.layers.length, H = entry.config.hidden_size;
      const row = t=>t.data.subarray(pos*H,(pos+1)*H);
      const matrices = trace.hiddenStates.slice(0,N+1).map(row);
      const original = baseline.trace.hiddenStates.slice(0,N+1).map(row);
      let extent=0;
      for (const r of [...matrices,...original]) for (const v of r) extent=Math.max(extent,Math.abs(v));
      extent ||= 1;
      const labels=matrices.map((r,i)=>i ? '第'+i+'层' : '嵌入');
      const heatmap=charts.heatmap(matrices,{rowLabels:labels,colLabels:Array.from({length:H},(_,i)=>i+1),
        domain:[-extent,extent],height:Math.max(145,70+25*labels.length),title:'所选词元的逐层隐藏状态',xLabel:'通道编号'});
      const norms = tr => tr.hiddenNorms.slice(0,N+1).map(t=>t.data[pos]);
      const paired = result !== baseline;
      const series = [{name:'完整模型',values:norms(baseline.trace),color:paired ? violet : mint}];
      if (paired) series.push({name:'消融后',values:norms(trace),color:mint});
      const line=charts.line(series,{height:Math.max(145,70+25*labels.length),xLabel:'经过的层数',yLabel:'向量长度',title:'所选词元的逐层向量长度'});
      stateCharts.push(heatmap,line); heatHost.replaceChildren(heatmap); normHost.replaceChildren(line);
      hiddenCaption.textContent = '位置 '+(pos+1)+'「'+tokenName(entry.tokenizer,ids[pos])+'」。颜色从暗到亮，对应 '+signed(-extent)+' 到 '+signed(extent)+
        '。曲线追踪到最后一层残差相加处。末端再做一次归一化，向量长度为 '+Number(trace.hiddenNorms[N+1].data[pos].toPrecision(4))+'。';
      drawNormValue();
    }
    function drawNormValue() {
      const length = run => Number(run.trace.layers[layer].hiddenNorms.data[pos].toPrecision(5));
      selectedNorm.textContent = '第 '+(layer+1)+' 层的长度 · 完整模型 '+length(baseline)+
        (result === baseline ? '' : '，消融后 '+length(result))+'。';
    }
    function drawAttention() {
      clean(attentionCharts); thumbs.replaceChildren();
      const seq=ids.length, names=ids.map((_,i)=>String(i+1));
      result.trace.layers.forEach((layerTrace,i)=>{
        const box=el('section','forward-attn-card');
        box.append(el('h3','','第 '+(i+1)+' 层 · 第 '+(head+1)+' 个头'));
        const probs=layerTrace.attention?.probs;
        if (probs) {
          // 第 128–131 行：每行只对当前位置及此前的词元分配概率。
          const matrix=Array.from({length:seq},(_,p)=>{
            const start=(head*seq+p)*seq;
            return probs.data.subarray(start,start+seq);
          });
          const chart=charts.heatmap(matrix,{rowLabels:names,colLabels:names,domain:[0,1],height:192,title:'第'+(i+1)+'层注意力',xLabel:'被读到的位置',yLabel:'查询位置'});
          const focus=matrix[pos], best=focus.indexOf(Math.max(...focus));
          box.append(chart,note('位置 '+(pos+1)+' 最关注第 '+(best+1)+' 位「'+tokenName(entry.tokenizer,ids[best])+'」，占 '+percent(focus[best])+'。'));
          attentionCharts.push(chart);
        } else box.append(el('p','forward-skipped','该层注意力已跳过'));
        thumbs.append(box);
      });
    }
    function drawShapes() {
      const {hidden_size:width,vocab_size:vocab} = entry.config;
      shapeNote.textContent = '查表后的 [1, '+ids.length+', '+width+'] 表示 1 句话、'+ids.length+' 个词元，每个词元用 '+width+' 个数表示。输出时，每个位置换成 '+vocab+' 个候选分数。'+
        '中间步骤取小模型第 '+(layer+1)+' 层。右栏按相同位置数和 MiniMind-3 默认结构推算，实际给同一句话分词时，位置数可能不同。';
      dimensions.replaceChildren(shapeTable(entry.config,result.trace,result,ids.length,layer));
    }
    prompt.value = example(lab.get());
    prompt.addEventListener('input',readText);
    const unsubscribe=lab.onChange(()=>{if(mode==='lab') changeModel();});
    dispose = () => {
      ++revision; clearTimeout(timer); unsubscribe(); clean(stateCharts); clean(attentionCharts);
      river.replaceChildren(); dispose=()=>{};
    };
    changeModel();
  }

  MM.registerChapter({id:'forward',order:9,group:'推理',title:'完整前向传播 · 残差流',
    subtitle:'跟着一句话，从输入编号一直走到下一个词元的分数。',render,destroy(){dispose();}});
})();
