// 训练实验室：用同一台微型 MiniMind 做数据拆解、分片训练、权重观察和对照实验。
(() => {
  'use strict';
  const {ui, engine: E, lab, charts} = MM;
  const {el} = ui;
  const fieldNames = {
    corpus: '练习语料', tokenizer: '分词方式', validation:'留出验证文本', hidden_size: '每个词的宽度', num_hidden_layers: '模型层数',
    num_attention_heads: '查询头数', num_key_value_heads: '键值头数', intermediate_size: '前馈中间宽度',
    use_moe: '混合专家', num_experts: '专家总数', num_experts_per_tok: '每个词选几位专家',
    tie_word_embeddings: '共享输入和输出词表', dropout: '随机丢弃比例', rope_theta: '旋转位置编码底数',
    learning_rate: '起始学习率', batch_size: '每批样本数', seq_len: '每条样本长度', total_steps: '总步数',
    weight_decay: '权重衰减', grad_clip: '梯度裁剪阈值', seed: '随机种子', sample_every: '每隔几步留样'
  };
  // [最小值，最大值，步长] 同时用于编辑与文件导入的校验；头的整除关系另行检查。
  const limits = {
    hidden_size: [16,128,1], num_hidden_layers: [1,6,1], num_attention_heads: [1,16,1],
    num_key_value_heads: [1,16,1], intermediate_size: [8,512,1], num_experts: [2,8,1],
    num_experts_per_tok: [1,8,1], dropout: [0,0.9,0.01], rope_theta: [100,1000000,1],
    learning_rate: [0.00001,1,0.00001], batch_size: [1,8,1], seq_len: [3,64,1],
    total_steps: [1,3000,1], weight_decay: [0,1,0.001], grad_clip: [0.01,20,0.01],
    seed: [0,2147483647,1], sample_every: [1,500,1]
  };
  const structureKeys = ['hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads',
    'intermediate_size','use_moe','num_experts','num_experts_per_tok','tie_word_embeddings','dropout','rope_theta'];
  const practice = [
    {id:'seasons', title:'四季接龙', prompt:'春风吹，', text:[
      '春风吹，夏雨落，秋叶飘，冬雪飞。', '夏雨落，秋叶飘，冬雪飞，春风吹。',
      '秋叶飘，冬雪飞，春风吹，夏雨落。', '冬雪飞，春风吹，夏雨落，秋叶飘。'
    ].join('\n')},
    {id:'numbers', title:'顺着数一数', prompt:'一二三', text:[
      '一二三四五六七八九十。','二三四五六七八九十。','三四五六七八九十。',
      '四五六七八九十。','五六七八九十。'
    ].join('\n')}
  ];
  function defaults() {
    const base = lab.defaultConfig();
    return {...Object.fromEntries(structureKeys.map(k => [k, base[k]])), corpus:'seasons', tokenizer:'char', validation:false,
      learning_rate:0.004, batch_size:8, seq_len:32, total_steps:500,
      weight_decay:0.01, grad_clip:1, seed:42, sample_every:10};
  }
  function validateSettings(s) {
    for (const [key, [lo, hi, step]] of Object.entries(limits)) {
      if (!Number.isFinite(s[key]) || s[key] < lo || s[key] > hi || (step === 1 && !Number.isInteger(s[key]))) {
        throw Error(fieldNames[key] + '应在 ' + lo + ' 到 ' + hi + ' 之间' + (step === 1 ? '，并取整数。' : '。'));
      }
    }
    if (!['char','bpe-subset'].includes(s.tokenizer)) throw Error('请选择一种分词方式。');
    if ([s.use_moe,s.tie_word_embeddings,s.validation].some(value => typeof value !== 'boolean')) throw Error('实验开关的值无效。');
    if (s.hidden_size % s.num_attention_heads) throw Error('每个查询头要分到一样多的维度。请让模型宽度能被查询头数整除。');
    if ((s.hidden_size / s.num_attention_heads) % 2) throw Error('旋转位置编码把维度两两配对。请让每个头分到偶数个维度。');
    if (s.num_attention_heads % s.num_key_value_heads) throw Error('每组键值头要服务一样多的查询头。请让查询头数能被键值头数整除。');
    if (s.use_moe && s.num_experts_per_tok > s.num_experts) throw Error('一个词能请到的专家人数最多等于专家总数。');
  }
  function prepareData(s, text) {
    if (typeof text !== 'string' || !text.trim()) throw Error('先写下至少一句练习文本。');
    if (text.length > 20000) throw Error('这段文字超过 20,000 个文本单位，请截取一小段做实验。');
    const tokenizer = s.tokenizer === 'char' ? lab.makeCharTokenizer(text) : lab.makeBpeSubsetTokenizer(text);
    const lines = text.split(/\r?\n/).filter(line => line.trim());
    let docs = lines.map(line => tokenizer.encode(line));
    // BPE 有时会把换行和相邻文字合并。整段分词能完整保留这些真实编号。
    const continuous = s.tokenizer === 'bpe-subset' && docs.some((ids, i) => tokenizer.decode(ids) !== lines[i]);
    if (continuous) docs = [tokenizer.encode(text)];
    let validDocs = [];
    if (s.validation) {
      if (docs.length > 1) {
        validDocs = docs.splice(-Math.max(1,Math.floor(docs.length/5)));
      } else {
        if (docs[0].length < 5) throw Error('留出验证文本需要至少两行正文，或至少五个词元。');
        const split = Math.floor(docs[0].length*.8);
        validDocs = [docs[0].slice(split)]; docs = [docs[0].slice(0,split)];
      }
    }
    return {tokenizer, docs, validDocs, continuous};
  }
  function modelConfig(s, tok) {
    return {...Object.fromEntries(structureKeys.map(k => [k,s[k]])), vocab_size:tok.vocabSize,
      max_position_embeddings:256, pad_token_id:tok.padId, bos_token_id:tok.bosId, eos_token_id:tok.eosId};
  }
  function outputWorkLimit(s,tok) {
    // 共享 Trainer 能在算子之间让出页面。一张很宽的输出表本身是一个不可分的矩阵乘法。
    // 在极大自定义词表下随 B×T×H×V 增长，先给出可实际运行的批大小或窗口长度。
    const positions = Math.floor((32 * 1024 * 1024) / (s.hidden_size * tok.vocabSize));
    if (s.batch_size*s.seq_len <= positions) return '';
    const batch = Math.floor(positions/s.seq_len);
    const change = batch > 0 ? '把每批样本数降到 '+batch+' 或更少' :
      '把每批样本数设为 1，并把样本长度降到 '+positions+' 或更短';
    return '这个词表在当前批次中一次要给太多候选词打分，单次计算会长时间占用页面。请在“训练”里'+change+'。';
  }
  const number = n => n.toLocaleString('zh-CN');
  const box = (...children) => { const node = el('div'); node.append(...children); return node; };
  const para = text => el('p','trainlab-note',text);
  function row(...nodes) { const node = el('div','trainlab-row'); node.append(...nodes); return node; }
  function goTo(section) {
    section.tabIndex = -1;
    section.focus?.({preventScroll:true});
    section.scrollIntoView?.({block:'start'});
  }
  function button(text, action, fn, primary = false) {
    const node = el('button',primary ? 'btn btn-primary' : 'btn',text);
    node.type = 'button'; node.dataset.action = action; node.addEventListener('click',fn);
    return node;
  }
  function selectNode(key, options, value, update) {
    const field = ui.select({label:fieldNames[key] || key, options, value, onChange:update});
    const input = field.querySelector('select');
    input.dataset.field = key;
    return {field, input};
  }
  function tokenLabel(tok, id) {
    return id === tok.bosId ? '句首' : id === tok.eosId ? '句末' : id === tok.padId ? '补齐' :
      tok.tokenText(id).replace(/\n/g,'↵').replace(/ /g,'␣');
  }
  function options(values) { return values.map((label,i) => ({label,value:String(i)})); }
  let view = null;
  const desk = {settings:defaults(), custom:'', prompt:practice[0].prompt, name:'四季 · 基准', run:null};
  const catalog = () => [...practice,...lab.corpusList()];
  const corpusInfo = () => catalog().find(d => d.id === desk.settings.corpus) ||
    {id:'custom',title:'我的文本',text:desk.custom};

  // 只读取权重；共享词表在 parameters() 中只计一次。大模型用等距样本控制画图开销。
  function distribution(params) {
    const total = params.reduce((n,p) => n + p.data.length,0);
    const stride = Math.max(1,Math.ceil(total / 8192));
    const values = [];
    let offset = 0;
    for (const p of params) {
      for (let j = (stride - offset % stride) % stride; j < p.data.length; j += stride) values.push(p.data[j]);
      offset += p.data.length;
    }
    values.sort((a,b) => a-b);
    const low = values[Math.floor((values.length-1)*.01)], high = values[Math.floor((values.length-1)*.99)];
    const width = (high-low || 0.02)/14;
    const bins = new Array(16).fill(0), labels = ['<' + low.toFixed(2)];
    for (let i=0;i<14;i++) labels.push((low + (i + .5)*width).toFixed(3));
    labels.push('>' + high.toFixed(2));
    for (const x of values) {
      const bin = x < low ? 0 : x > high ? 15 : 1 + Math.min(13,Math.floor((x-low)/width));
      bins[bin]++;
    }
    return {bins,labels,total,n:values.length,low:values[0],high:values.at(-1)};
  }
  function promptFor(run, requested) {
    const tok = run.entry.tokenizer, raw = tok.encode(requested);
    const kept = raw.slice(0,Math.min(24,run.settings.seq_len-1));
    return {ids:[tok.bosId,...kept], text:tok.decode(kept),
      filtered:tok.decode(raw) !== requested, shortened:kept.length !== raw.length};
  }
  // 模型固定在同一个优化步骤，依次量权重、读注意力、再逐词生成。每段推理后恢复梯度上下文。
  function* observe(run, withSample, requested) {
    const {model,tokenizer:tok} = run.entry;
    const ids = [tok.bosId,...run.docs[0].slice(0,Math.min(10,run.settings.seq_len-2))];
    const forward = model.forwardSteps(ids,{collect:true,training:false});
    let part;
    while (!(part = E.noGrad(() => forward.next())).done) yield;
    // model/model_minimind.py 128–131：取因果遮罩与 softmax 之后、乘 V 之前的真实注意力。
    const layers = part.value.trace.layers.map(layer => layer.attention.probs.data);
    const hist = [distribution([model.model.embed_tokens.weight])];
    yield;
    hist.push(distribution([model.model.layers[0].self_attn.q_proj.weight]));
    yield;
    hist.push(distribution(model.parameters()));
    run.scene = {layers, ids, hist, step:run.entry.steps};
    yield;
    // 固定一道未参与更新的题。验证时关闭 dropout 与专家辅助项，只量下一词交叉熵。
    if (run.validDocs?.length && run.validation.at(-1)?.[0] !== run.entry.steps) {
      const batch = E.makeBatches(run.validDocs,run.settings.seq_len,1,E.seededRng(run.settings.seed));
      const check = model.forwardSteps(batch.inputIds,{labels:batch.labels,training:false});
      while (!(part = E.noGrad(() => check.next())).done) yield;
      run.validation.push([run.entry.steps,part.value.loss.data[0]]);
      yield;
    }
    if (withSample) {
      const prompt = promptFor(run,requested);
      const generated = yield* E.generateSteps(model,prompt.ids,{training:false, doSample:false,
        maxNewTokens:18, eosTokenId:tok.eosId, useCache:true});
      const tail = generated.slice(prompt.ids.length);
      const text = tok.decode(tail);
      const sample = {step:run.entry.steps, prompt, text, ended:tail.at(-1) === tok.eosId};
      run.samples.push(sample);
    }
  }
  function makeRun(s,text,data) {
    const entry = lab.createEntry({config:modelConfig(s,data.tokenizer), tokenizer:data.tokenizer,
      seed:s.seed, corpusId:s.corpus,label:'随机初始化 · ' + corpusInfo().title});
    const run = {settings:{...s},entry,text,title:corpusInfo().title,prompt:desk.prompt,docs:data.docs,
      samples:[],metrics:[],validDocs:data.validDocs,validation:[],scene:null,status:'paused',single:false};
    run.trainer = new E.Trainer(entry.model,run.docs,{
      seqLen:s.seq_len,batchSize:s.batch_size,totalSteps:s.total_steps,learningRate:s.learning_rate,
      weightDecay:s.weight_decay,gradClip:s.grad_clip,seed:s.seed,sliceMs:8,
      onStep:metric => afterStep(run,metric), onError:error => fail(run,error)
    });
    return run;
  }
  function fail(run,error) {
    run.trainer?.pause();
    run.status = 'error';
    if (view && desk.run === run) { view.sync(); view.say('训练已停下。' + error.message,true); }
  }
  function publish(run) {
    const source = run.entry;
    let entry = source;
    // 暂停时发布独立权重，继续训练不会悄悄改变其它章节看到的这一步。
    if (run.trainer && source.steps < run.settings.total_steps) {
      const model = new E.MiniMindForCausalLM(source.config,run.settings.seed).eval();
      const from = source.model.parameters();
      model.parameters().forEach((p,i) => p.data.set(from[i].data));
      entry = {...source,model};
    }
    entry.label = run.title + ' · 已训练 ' + number(entry.steps) + ' 步';
    entry.model.eval();
    MM.state.currentModel = entry.model;
    lab.set(entry);
  }
  function afterStep(run,metric) {
    if (!view || desk.run !== run) { run.trainer.pause(); return; }
    run.metrics.push(metric);
    Object.assign(run.entry,{trained:true,steps:metric.step});
    const finished = metric.step === run.settings.total_steps;
    const single = run.single;
    if (finished || single || metric.step % run.settings.sample_every === 0) {
      run.trainer.pause();
      run.single = false;
      if (finished) {
        run.status = 'done';
        run.trainer.optimizer.zeroGrad();
        run.trainer = null;
        publish(run);
      }
      else if (single) run.status = 'paused';
      view.sync();
      view.observe(true);
    } else view.tick();
  }
  const presets = [
    ['深而窄，还是浅而宽？','沿用 README 中 MobileLLM 的问题。两组的主体参数预算接近，看看层数能否弥补宽度。',[
      ['深窄 4 × 32',{hidden_size:32,num_hidden_layers:4,intermediate_size:96,use_moe:false,num_attention_heads:4,num_key_value_heads:2}],
      ['浅宽 1 × 64',{hidden_size:64,num_hidden_layers:1,intermediate_size:192,use_moe:false,num_attention_heads:4,num_key_value_heads:2}]]],
    ['每步迈多大？','只换起始学习率。一起看损失和裁剪前的梯度，留意大步更新何时出现反复。',[
      ['小步 0.004',{learning_rate:.004}],['大步 0.15',{learning_rate:.15}]]],
    ['一组网络，还是多位专家？','保持每位专家的宽度相同。比较存下的参数、每个词用到的参数，以及实际处理速度。',[
      ['稠密网络',{use_moe:false,num_experts:4,num_experts_per_tok:1}],
      ['四位专家选一位',{use_moe:true,num_experts:4,num_experts_per_tok:1}]]],
    ['四个头怎样共用记忆？','固定四个查询头。把四份键和值合成一份，先预测参数量，再看曲线。',[
      ['共用 1 个键值头',{num_attention_heads:4,num_key_value_heads:1}],
      ['各用 1 个键值头',{num_attention_heads:4,num_key_value_heads:4}]]]
  ];
  function setup(onEdit) {
    const fields = {}, pages = [], tabs = [], presetsButtons = [];
    const s = desk.settings, selection = el('div','trainlab-tabs');
    const panel = ui.card('实验设置',selection);
    const status = el('div','trainlab-configmeta'), error = el('p','trainlab-error');
    error.setAttribute('role','status');
    const count = el('strong','trainlab-param'), active = para(''), stack = el('div','trainlab-stack');
    const legend = para(''), layers = el('div','trainlab-layers');
    status.append(el('small','','可学习参数'),box(count),active,stack,legend,layers,error);
    function addPage(title) {
      const i = pages.length, page = el('div','trainlab-fields');
      const tab = button(title,'tab-'+i,() => show(i));
      tabs.push(tab); pages.push(page); selection.append(tab); panel.append(page);
      return page;
    }
    function show(i) {
      pages.forEach((page,n) => { page.hidden = n !== i; tabs[n].setAttribute('aria-pressed',String(i === n)); });
    }
    function update(key,value) { s[key] = value; onEdit(key); }
    function dropdown(key,items) {
      const control = selectNode(key,items,s[key],v => update(key,v));
      fields[key] = control.input;
      return control.field;
    }
    function numeric(key,slide = false) {
      const [min,max,step] = limits[key];
      if (slide) {
        const field = ui.slider({label:fieldNames[key],min,max,step,value:s[key],onChange:v => update(key,v)});
        const input = field.querySelector('input'); input.dataset.field = key;
        fields[key] = input;
        return field;
      }
      const field = el('label','field'), input = el('input');
      Object.assign(input,{type:'number',min,max,step,value:s[key]}); input.dataset.field = key;
      input.addEventListener('input',() => update(key,input.valueAsNumber));
      field.append(el('span','',fieldNames[key]),input); fields[key] = input; return field;
    }
    function toggle(key) {
      const field = ui.toggle({label:fieldNames[key],checked:s[key],onChange:v => update(key,v)});
      fields[key] = field.querySelector('input'); fields[key].dataset.field = key; return field;
    }
    function pair(...children) { const node = box(...children); node.className = 'trainlab-pair'; return node; }
    const data = addPage('语料'), structure = addPage('结构'), hyper = addPage('训练');
    const custom = el('textarea'); custom.dataset.field = 'custom_text'; custom.maxLength = 20000;
    custom.value = desk.custom; custom.placeholder = '每行一句，例如 春风吹，夏雨落。';
    const customLabel = el('label','field'); customLabel.append(el('span','','我的练习文本'),custom);
    custom.addEventListener('input',() => { desk.custom = custom.value; onEdit('custom_text'); });
    const excerpt = para(''), tokenCount = para('');
    data.append(dropdown('corpus',[...catalog().map(d => ({value:d.id,label:d.title})),{value:'custom',label:'粘贴我的文本'}]),
      customLabel,excerpt,dropdown('tokenizer',[{value:'char',label:'字符级 · 每个字单独编号'},
        {value:'bpe-subset',label:'MiniMind BPE · 真实词表子集'}]),tokenCount,
      para('词元（Token）是模型一次读的一小块文字。BPE 会合并常相邻的片段，这里只给语料用到的编号重新排号。'),
      toggle('validation'),para('打开后，末尾一部分正文只做考题。每次留样都评同一条考题，看模型能不能猜对没练过的文字。'));
    structure.append(numeric('hidden_size',true),numeric('num_hidden_layers',true),
      pair(numeric('num_attention_heads'),numeric('num_key_value_heads')),
      para('宽度平均分给查询头（Q）。多个查询头可以共用一组键和值（KV）。'),numeric('intermediate_size'),
      toggle('use_moe'),pair(numeric('num_experts'),numeric('num_experts_per_tok')),toggle('tie_word_embeddings'),
      pair(numeric('dropout'),numeric('rope_theta')),para('扩大中间宽度会增加前馈参数。混合专家（MoE）让每个词只经过选中的专家。'));
    hyper.append(pair(numeric('learning_rate'),numeric('total_steps')),pair(numeric('batch_size'),numeric('seq_len')),
      pair(numeric('weight_decay'),numeric('grad_clip')),pair(numeric('seed'),numeric('sample_every')),
      para('学习率决定每步改多少。源代码用余弦曲线逐步降到起始值的十分之一，没有预热阶段。'),
      para('梯度（Gradient）告诉模型往哪个方向改能减小误差。范数是这组数的总长度，超过阈值就按比例缩短。AdamW 根据梯度调整权重。'),
      para('固定随机种子（Seed），可重现相同配置的起点和抽题顺序。'));
    panel.append(status); show(0);
    const presetPanel = ui.card('做一组对照实验',para('先选左边条件训练并保存，再重置、选右边条件。两次使用同一语料、种子和步数。'));
    panel.append(button('选一组对照实验','show-presets',() => goTo(presetPanel)));
    const cards = el('div','trainlab-presets'); presetPanel.append(cards);
    presets.forEach(([title,desc,arms],n) => {
      const card = el('div','trainlab-preset'), buttons = row();
      arms.forEach(([label,changes],i) => {
        const b = button(label,'preset-'+n+'-'+i,() => {
          if (desk.run) return;
          Object.assign(s,changes); desk.name = label; onEdit('preset');
          show(n === 1 ? 2 : 1); goTo(panel);
        });
        presetsButtons.push(b); buttons.append(b);
      });
      card.append(el('h3','',title),para(desc),buttons); cards.append(card);
    });
    function sync(data,errorText,workHint = '') {
      const locked = Boolean(desk.run);
      for (const [key,input] of Object.entries(fields)) {
        if (input.type === 'checkbox') input.checked = s[key];
        else if (document.activeElement !== input || locked) input.value = Number.isNaN(s[key]) ? '' : s[key];
        if (input.type === 'range') input.parentNode.querySelector('output').value = s[key];
        input.disabled = locked || (!s.use_moe && ['num_experts','num_experts_per_tok'].includes(key));
      }
      presetsButtons.forEach(b => { b.disabled = locked; });
      customLabel.hidden = s.corpus !== 'custom'; custom.disabled = locked;
      if (custom.value !== desk.custom) custom.value = desk.custom;
      const info = corpusInfo(); excerpt.hidden = s.corpus === 'custom';
      excerpt.textContent = '「' + info.text.trim().split(/\r?\n/)[0].slice(0,95) + '」';
      tokenCount.textContent = data ? '词表 ' + number(data.tokenizer.vocabSize) + ' 项（含 3 个特殊标记），' + number(data.docs.length) + ' 段训练文本' +
        (data.validDocs.length ? '，另留 '+data.validDocs.length+' 段作考题。' : '。') : '';
      error.textContent = errorText || workHint; count.textContent = '—'; active.textContent = ''; legend.textContent = '';
      stack.replaceChildren(); layers.replaceChildren();
      if (!data || errorText) return;
      const p = E.countParams(modelConfig(s,data.tokenizer));
      count.textContent = number(p.total); active.textContent = '每个词激活 ' + number(p.active) + ' 个参数';
      const L = s.num_hidden_layers, parts = [p.embedding+p.lmHead,p.perLayer.attention*L,p.perLayer.ffn*L,
        p.total-(p.embedding+p.lmHead+p.perLayer.attention*L+p.perLayer.ffn*L)];
      const names = ['词表','注意力','前馈','归一化与路由'];
      parts.forEach((value,i) => {
        const seg = el('i'); seg.style.flexGrow = value; seg.style.backgroundColor = 'var(--'+['mint','blue','violet','amber'][i]+')';
        seg.title = names[i] + ' ' + number(value); stack.append(seg);
      });
      legend.textContent = parts.map((v,i) => names[i] + ' ' + Math.round(100*v/p.total) + '%').join(' · ');
      layers.append(el('small','','词表 →'));
      for (let i=0;i<L;i++) layers.append(el('span','','第 '+(i+1)+' 层'));
      layers.append(el('small','','→ 打分'));
    }
    return {panel,presetPanel,sync};
  }
  function dataPreview(refresh) {
    const scroll = el('div','trainlab-scroll'), info = para('');
    let variant = 0, short = false;
    const shortButton = button('用短句看补齐','short',() => { short = !short; refresh(); });
    const next = button('换一条样本','next-example',() => { variant++; refresh(); });
    const panel = ui.card('拆开一条训练样本',para('沿同一列从上往下读。当前词的得分和右邻词的编号配对，最后一个位置没有下一词可猜。'),
      row(next,shortButton),scroll,info);
    function draw(s,data) {
      scroll.replaceChildren(); info.textContent = ''; shortButton.setAttribute('aria-pressed',String(short));
      if (!data || !Number.isInteger(s.seq_len) || s.seq_len<3 || s.seq_len>64) return;
      const docs = short ? [data.docs[variant % data.docs.length].slice(0,Math.min(3,s.seq_len-3))] : data.docs;
      const batch = E.makeBatches(docs,s.seq_len,1,E.seededRng((s.seed+variant)>>>0));
      const ids = batch.inputIds[0], labels = batch.labels[0], targets = [...labels.slice(1),-100];
      const table = el('table','trainlab-table'), tok = data.tokenizer;
      function add(label,values) {
        const r = el('tr'); r.append(el('th','',label));
        values.forEach((v,i) => {
          const muted = label === '下一词目标' ? targets[i] === -100 : ids[i] === tok.padId;
          r.append(el('td',muted ? 'trainlab-pad' : label === '下一词目标' ? 'trainlab-target' : '',v));
        });
        table.append(r);
      }
      add('词元',ids.map(id => tokenLabel(tok,id))); add('输入 input_ids',ids); add('标签 labels',labels); add('下一词目标',targets);
      scroll.append(table);
      const scored = targets.filter(v => v !== -100).length;
      info.textContent = (short ? '补齐演示把正文截成短句。' : data.continuous ? '此语料按完整 BPE 词流抽窗。' : '训练从各行正文中随机抽窗。') +
        '本行有 ' + scored + ' 个位置计分。标签先复制输入，补齐处标为 −100；模型内部再把目标错开一格。';
    }
    return {panel,draw};
  }
  function monitor(commands) {
    const start = button('开始训练','start',() => commands.start(false),true);
    const step = button('只走一步','step',() => commands.start(true));
    const pause = button('暂停','pause',commands.pause), reset = button('重置本轮','reset',commands.reset);
    const state = el('p','trainlab-state'); state.setAttribute('role','status');
    const seeSamples = button('看续写样例','show-samples',commands.samples);
    const progress = el('progress'); progress.setAttribute('aria-label','本轮训练进度');
    const metrics = el('div','trainlab-metrics');
    const values = ['完成步数','训练损失','每秒训练步数'].map(label => {
      const metric = ui.metric(label,'—'); metrics.append(metric); return metric.querySelector('strong');
    });
    const plots = [];
    function plot(title,yLabel,height) {
      const canvas = charts.line([],{height,title,xLabel:'步数',yLabel});
      plots.push(canvas);
      const plot = el('div','trainlab-plot'); plot.append(el('h3','',title),canvas); return plot;
    }
    const main = plot('训练损失（Loss）','损失',180), minis = el('div','trainlab-minis');
    minis.append(plot('学习率','',110),plot('梯度范数 · 裁剪前','',110),plot('处理速度 · 词元/秒','',110));
    const hint = para('开始后，比较损失和均匀猜词基线。越能猜准下一词，损失通常越低。');
    const panel = ui.card('训练观测',row(start,pause,step,reset),state,progress,metrics,main,minis,hint,seeSamples);
    function controls(invalid,busy) {
      const run = desk.run, running = run?.status === 'running';
      start.textContent = run ? '继续训练' : '开始训练';
      start.disabled = invalid || busy || !!run && run.status !== 'paused';
      step.disabled = start.disabled;
      pause.disabled = !running || busy; reset.disabled = !run || busy;
      seeSamples.hidden = !run?.samples.length;
      const labels = {running:'正在训练',paused:'已暂停 · 可从当前进度继续',done:'训练完成 · 已发布到其它章节',
        imported:'已导入权重 · 可查看和发布',error:'训练已停止'};
      state.textContent = run ? labels[run.status] : invalid ? '请先修正实验设置' : '准备就绪 · 可直接使用当前设置';
    }
    function draw(data) {
      const run = desk.run, s = desk.settings, last = run?.metrics.at(-1), n = run?.entry.steps || 0;
      progress.max = s.total_steps || 1; progress.value = n;
      values[0].textContent = number(n) + ' / ' + (s.total_steps || '—');
      values[1].textContent = last ? last.loss.toFixed(3) : '—';
      const recent = (run?.metrics || []).slice(-5);
      const avgTokensPerSec = recent.length ? recent.reduce((acc, m) => acc + m.tokensPerSec, 0) / recent.length : 0;
      values[2].textContent = last ? (avgTokensPerSec/(s.batch_size*s.seq_len)).toFixed(1) : '—';
      const history = run?.metrics || [];
      const stride = Math.max(1,Math.ceil(history.length/480));
      const points = history.filter((_,i) => i%stride === 0 || i === history.length-1);
      const vocab = data?.tokenizer.vocabSize, baseline = Math.log(vocab || 1), end = Math.max(2,n);
      const series = key => points.map(m => [m.step,m[key]]);
      const loss = [];
      if (history.length) loss.push({name:'本轮损失',values:series('loss')});
      if (run?.validation.length) loss.push({name:'留出考题',values:run.validation,color:themeColor('--violet')});
      const begin = s.validation ? 0 : 1;
      if (vocab) loss.push({name:'均匀猜词',values:[[begin,baseline],[end,baseline]],color:themeColor('--amber')});
      plots[0].update(loss,{xDomain:[begin,end]});
      for (const [i,key] of ['lr','gradNorm','tokensPerSec'].entries()) {
        const group = points.length ? [{values:series(key)}] : [];
        if (key === 'gradNorm' && points.length) group.push({color:themeColor('--amber'),values:[[1,s.grad_clip],[end,s.grad_clip]]});
        plots[i+1].update(group,{xDomain:[1,end]});
      }
      hint.textContent = last ? '最近一步学习率 ' + last.lr.toPrecision(3) + '，梯度范数 ' + last.gradNorm.toFixed(3) +
        '（黄线为裁剪阈值），处理 ' + number(Math.round(last.tokensPerSec)) + ' 个位置/秒，含补齐位置。' +
        (s.use_moe ? '其中专家负载辅助损失为 ' + last.auxLoss.toPrecision(3) + '。' : '') +
        (run?.validation.length ? '留出考题最近的猜词损失为 '+run.validation.at(-1)[1].toFixed(3)+'。' : '') :
        run?.status === 'imported' ? '权重文件保留了这一步的模型。历史曲线可在保存的对照实验中查看。' :
        '如果每个词的机会一样，损失约为 ' + (vocab ? baseline.toFixed(3) : '—') + '。训练曲线可以和这条黄线对照。';
    }
    return {panel,controls,draw,destroy:() => plots.forEach(p => p.destroy())};
  }
  function microscope(resample) {
    const promptInput = el('input'); promptInput.type = 'text'; promptInput.value = desk.prompt;
    promptInput.maxLength = 128; promptInput.dataset.field = 'prompt';
    promptInput.addEventListener('input',() => { desk.prompt = promptInput.value; updatePrompt(); });
    const promptLabel = el('label','field'); promptLabel.append(el('span','','续写开头'),promptInput);
    const again = button('用这个开头续写','sample',resample);
    const log = el('div','trainlab-log'), promptHint = para('');
    let viewedRun, selectedSample = null;
    const history = ui.slider({label:'拖动回看各次留样',min:1,max:1,value:1,onChange:value => {
      selectedSample = value === desk.run?.samples.length ? null : value;
      drawSamples();
    }});
    const historyInput = history.querySelector('input'), historyOutput = history.querySelector('output');
    const samples = ui.card('同一个开头，模型怎样续写？',
      para('每次取模型打分最高的下一词，最多续写 18 个词元。紫色是给定开头，后面是模型自己写的文字。'),
      row(promptLabel,again),promptHint,history,log);
    const hist = charts.bar([],{height:194,title:'权重直方图',yLabel:'个数'});
    const heat = charts.heatmap([],{height:215,title:'各位置的注意力权重',domain:[0,1]});
    const histInfo = para(''), attInfo = para(''), histStep = para('');
    let histGroup = 0, layerId = 0, headId = 0, lastArch = '';
    const group = selectNode('观察哪一组权重',options(['输入词嵌入表','首层查询投影','全部参数（共享权重只数一次）']),'0',v => {
      histGroup = Number(v); drawPlots();
    });
    const layer = selectNode('模型层',[],null,v => { layerId = Number(v); drawPlots(); });
    const head = selectNode('查询头',[],null,v => { headId = Number(v); drawPlots(); });
    const left = el('div','trainlab-inset'), right = el('div','trainlab-inset');
    left.append(el('h3','','参数分布'),group.field,hist,histInfo);
    right.append(el('h3','','注意力（Attention）'),row(layer.field,head.field),heat,attInfo);
    const duo = el('div','trainlab-duo'); duo.append(left,right);
    const panel = ui.card('观察模型内部',histStep,duo);
    function updatePrompt() {
      const run = desk.run;
      if (!run) { promptHint.textContent = '从第 0 步开始留样，可以随训练比较。'; return; }
      const p = promptFor(run,desk.prompt);
      promptHint.textContent = (p.filtered ? '词表外的片段已略过。' : '') + (p.shortened ? '开头已截到窗口可容纳的长度。' : '') +
        '实际开头为' + (p.text ? '「' + p.text + '」' : '句首标记') + '。每 ' + run.settings.sample_every + ' 步及结束时留样。';
    }
    function drawSamples() {
      const run = desk.run;
      if (promptInput.value !== desk.prompt) promptInput.value = desk.prompt;
      again.disabled = !run || run.status === 'running' || run.status === 'error';
      updatePrompt(); log.replaceChildren();
      if (run !== viewedRun) { viewedRun = run; selectedSample = null; }
      history.hidden = !run || run.samples.length < 2;
      if (!run?.samples.length) {log.append(para('样例将在开始训练后出现。')); return;}
      const end = selectedSample ?? run.samples.length;
      historyInput.max = run.samples.length; historyInput.value = end;
      historyOutput.value = '第 '+run.samples[end-1].step+' 步 · '+end+'/'+run.samples.length+' 条';
      const first = run.samples[0], hasBaseline = first.step === 0;
      const ordered = run.samples.slice(Math.max(hasBaseline ? 1 : 0,end-6),end).reverse();
      if (hasBaseline) ordered.unshift(first);
      ordered.forEach(sample => {
        const item = el('div','trainlab-sample'), text = el('span');
        text.append(el('em','',sample.prompt.text || '〈句首〉'),sample.text || '（没有生成可见文字）');
        item.append(el('b','','第 '+sample.step+' 步'),text,el('small','',sample.ended?'句末停下':'达到长度上限'));
        log.append(item);
      });
    }
    function fill(input,n,value) {
      input.replaceChildren();
      for (let i=0;i<n;i++) { const opt=el('option','','第 '+(i+1)+' 个'); opt.value=String(i); input.append(opt); }
      input.value = String(value);
    }
    function drawPlots() {
      const run = desk.run, scene = run?.scene;
      const s = desk.settings, shape = s.num_hidden_layers + '/' + s.num_attention_heads;
      if (lastArch !== shape) {
        layerId=0; headId=0; lastArch=shape;
        fill(layer.input,Math.min(6,s.num_hidden_layers),0); fill(head.input,Math.min(16,s.num_attention_heads),0);
      }
      histStep.textContent = scene ? '第 '+number(scene.step)+' 步的权重快照，每次留样时更新。' : '开始训练后先看随机初始化的权重，再观察它们随学习发生的变化。';
      if (!scene) { hist.update([]); heat.update([]); histInfo.textContent=''; attInfo.textContent=''; return; }
      const dist = scene.hist[histGroup];
      hist.update(dist.bins,{labels:dist.labels});
      histInfo.textContent = '横轴是权重值，柱高是数量。'+(dist.n===dist.total?'统计全部 '+number(dist.total)+' 个数。':
        '从 '+number(dist.total)+' 个数中等距取 '+number(dist.n)+' 个。') + ' 两端收纳尾部，观测范围 '+dist.low.toFixed(3)+' 至 '+dist.high.toFixed(3)+'。';
      const ids = scene.ids, T = ids.length, offset = headId*T*T, values = scene.layers[layerId];
      const matrix = ids.map((_,i) => values.subarray(offset+i*T,offset+(i+1)*T));
      const names = ids.map((id,i) => (i+1)+'·'+tokenLabel(run.entry.tokenizer,id).slice(0,3));
      heat.update(matrix,{rowLabels:names,colLabels:names});
      attInfo.textContent = '行是正在读的词，列是它回看的位置。每行之和约为 1，越亮表示分到的注意力越多。指向方格可读数值。';
    }
    return {samples,panel,drawSamples,drawPlots,destroy() { hist.destroy(); heat.destroy(); }};
  }
  function installStyle() {
    if (document.getElementById('style-trainlab')) return;
    const style = el('style'); style.id = 'style-trainlab';
    style.textContent = `
    .trainlab-root{display:grid;gap:20px;min-width:0}.trainlab-root>*{min-width:0}
    .trainlab-intro{display:grid;grid-template-columns:1.3fr 1fr;gap:20px;align-items:center;background:linear-gradient(115deg,color-mix(in srgb,var(--mint) 9%,var(--surface)),var(--panel));border-color:color-mix(in srgb,var(--mint) 24%,var(--border))}
    .trainlab-intro h2{color:var(--mint);font-size:13px;margin-bottom:7px}.trainlab-intro strong{font-size:clamp(18px,1.6vw,25px);line-height:1.5}.trainlab-intro .trainlab-note{margin-top:9px}
    .trainlab-lesson{border-left:2px solid var(--mint);padding-left:17px}.trainlab-lesson b{color:var(--mint)}
    .trainlab-root .trainlab-note,.trainlab-root small{color:var(--muted);font-size:12px;line-height:1.65}
    .trainlab-work{display:grid;grid-template-columns:minmax(245px,.8fr) minmax(0,1.65fr);gap:16px;align-items:start}
    .trainlab-root .card{min-width:0}.trainlab-row,.trainlab-tabs{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
    .trainlab-tabs{gap:3px;padding:3px;background:var(--bg);border-radius:8px;margin:13px 0}
    .trainlab-tabs .btn{flex:1;background:transparent;border:0;min-height:30px;padding:4px;font-size:12px}
    .trainlab-tabs [aria-pressed=true]{background:var(--subtle);color:var(--mint)}
    .trainlab-fields{display:grid;gap:10px}.trainlab-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
    .trainlab-root input:not([type=range]):not([type=checkbox]):not([type=file]),.trainlab-root textarea,.trainlab-root select{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:5px 8px;min-width:0;max-width:100%}
    .trainlab-root .field{margin:0;min-width:0}.trainlab-root .field input,.trainlab-root .field select,.trainlab-root textarea{width:100%}
    .trainlab-root textarea{resize:vertical;min-height:85px}.trainlab-root .field>span{font-size:12px}
    .trainlab-configmeta{border-top:1px solid var(--border);margin-top:15px;padding-top:12px}
    .trainlab-param{font:650 22px var(--mono);color:var(--mint)}.trainlab-stack{display:flex;gap:2px;height:7px;background:var(--bg);border-radius:4px;overflow:hidden;margin:7px 0}
    .trainlab-layers{display:flex;flex-wrap:wrap;gap:3px;align-items:center;margin-top:8px}.trainlab-layers span{font:11px var(--sans);padding:3px 6px;color:var(--violet);background:var(--subtle);border-radius:3px}
    .trainlab-root .trainlab-error{color:var(--red);font-size:13px}.trainlab-state{color:var(--mint);font-size:13px}
    .trainlab-metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;margin:14px 0}
    .trainlab-metrics .metric{min-width:0;padding:9px}.trainlab-metrics strong{font:650 clamp(13px,1.5vw,21px) var(--mono)}
    .trainlab-plot{min-width:0;background:var(--panel);border:1px solid var(--border);border-radius:9px;padding:8px}
    .trainlab-plot h3{font-size:13px;padding:4px 5px}.trainlab-plot .mm-chart{background:transparent;border:0;margin:0}
    .trainlab-minis{display:grid;gap:8px;grid-template-columns:repeat(3,minmax(0,1fr));margin-top:9px}
    .trainlab-minis .trainlab-plot{padding:2px}.trainlab-minis h3{font-size:11px}.trainlab-minis .chart-legend:empty{display:none}
    .trainlab-scroll{overflow:auto;max-width:100%;margin:10px 0}.trainlab-table{border-collapse:collapse;font-size:12px;width:100%;font-variant-numeric:tabular-nums}
    .trainlab-table td,.trainlab-table th{padding:6px 9px;text-align:center;white-space:nowrap;border-bottom:1px solid var(--line-soft)}
    .trainlab-table th:first-child{position:sticky;left:0;text-align:left;background:var(--surface);color:var(--body)}
    .trainlab-pad{color:var(--muted);background:var(--bg)}.trainlab-target,.trainlab-changed{color:var(--mint);background:color-mix(in srgb,var(--mint) 7%,var(--panel))}
    .trainlab-duo,.trainlab-presets{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.trainlab-presets{margin-top:12px}
    .trainlab-inset,.trainlab-preset{padding:13px;background:var(--panel);border:1px solid var(--border);border-radius:9px;min-width:0}
    .trainlab-inset .trainlab-row,.trainlab-preset .trainlab-row{margin:8px 0}.trainlab-preset h3{font-size:15px}
    .trainlab-log{display:grid;gap:6px;max-height:270px;overflow-y:auto;margin-top:12px}
    .trainlab-sample{display:grid;grid-template-columns:60px minmax(0,1fr) auto;gap:8px;align-items:baseline;padding:7px 10px;background:var(--panel);border-left:2px solid var(--violet);border-radius:3px;font-size:13px;overflow-wrap:anywhere}
    .trainlab-sample b{color:var(--muted);font:11px var(--mono)}.trainlab-sample em{color:var(--violet);font-style:normal}.trainlab-sample small{font-size:10px}
    .trainlab-root details>summary{color:var(--blue);padding:6px 0}.trainlab-root .trainlab-row+.trainlab-note{margin-top:6px}
    .trainlab-file{display:inline-flex;align-items:center;cursor:pointer;position:relative}.trainlab-file input{position:absolute;inset:0;opacity:0;width:100%;cursor:pointer}.trainlab-file:focus-within{outline:2px solid var(--mint)}
    @media(max-width:1150px){.trainlab-work{grid-template-columns:minmax(225px,.8fr) minmax(0,1.55fr)}.trainlab-minis{grid-template-columns:repeat(2,minmax(0,1fr))}.trainlab-minis>:last-child{grid-column:1/-1}}
    @media(max-width:850px){.trainlab-work,.trainlab-intro,.trainlab-duo,.trainlab-presets{grid-template-columns:1fr}.trainlab-lesson{margin:2px 0}.trainlab-minis{grid-template-columns:repeat(3,minmax(0,1fr))}.trainlab-minis>:last-child{grid-column:auto}}
    @media(max-width:550px){.trainlab-minis{grid-template-columns:1fr}.trainlab-sample{grid-template-columns:48px 1fr}.trainlab-sample small{display:none}}
    `;
    document.head.append(style);
  }
  function themeColor(variable) { return globalThis.getComputedStyle?.(document.documentElement).getPropertyValue(variable).trim(); }
  // 权重文件连同分词映射一起保存，嵌入表的行号才会继续指向同一个词元。
  function makeWeightIO(isActive = () => true) {
    const signature = 'minimind-trainlab-weights-v1';
    const chunkFloats = 8192;
    const maxFileBytes = 256 * 1024 * 1024;
    const reject = message => { throw new Error(message); };
    function ensureActive() {
      if (!isActive()) reject('已离开训练实验室，文件处理已停止。');
    }
    function clock() { return globalThis.performance?.now() ?? Date.now(); }
    function sliceClock() {
      let start = clock();
      return async () => {
        ensureActive();
        if (clock() - start < 10) return;
        await new Promise(resolve => setTimeout(resolve, 0));
        ensureActive();
        start = clock();
      };
    }
    function knownSettings(source) {
      if (!source || typeof source !== 'object') reject('权重文件缺少实验设置。');
      const settings = defaults();
      for (const key of Object.keys(settings)) {
        if (key === 'validation' && !Object.hasOwn(source,key)) continue;
        if (!Object.prototype.hasOwnProperty.call(source, key)) reject('权重文件缺少一项实验设置。');
        settings[key] = source[key];
      }
      if (typeof settings.corpus !== 'string' || !settings.corpus) reject('语料名称无效。');
      validateSettings(settings);
      return settings;
    }
    function vocabOf(tok) {
      return Array.from({length: tok.vocabSize - 3}, (_, i) =>
        tok.kind === 'bpe-subset' ? tok.realIdOf(i + 3) : tok.tokenText(i + 3));
    }
    function tensorsOf(model) {
      const tensors = new Map(), seen = new Set();
      // model/model_minimind.py 第 246–247 行：共享输出和嵌入权重时只存一份。
      for (const [name, tensor] of Object.entries(model.namedParameters())) {
        if (seen.has(tensor)) continue;
        seen.add(tensor);
        tensors.set(name, tensor);
      }
      return tensors;
    }
    function encodeChunk(data) {
      const bytes = new Uint8Array(4 * data.length), view = new DataView(bytes.buffer);
      for (let i = 0; i < data.length; i++) {
        if (!Number.isFinite(data[i])) reject('参数中出现无效数值，请使用之前保存的模型。');
        view.setFloat32(i * 4, data[i], true);
      }
      return btoa(String.fromCharCode(...bytes));
    }
    function decodeChunk(encoded, target) {
      if (typeof encoded !== 'string' || encoded.length !== 4 * Math.ceil(target.byteLength / 3))
        reject('权重数据块长度不匹配。');
      let raw;
      try { raw = atob(encoded); } catch { reject('权重数据块含有无法解码的字符。'); }
      if (raw.length !== target.byteLength) reject('权重数据块不完整。');
      const bytes = Uint8Array.from(raw, ch => ch.charCodeAt(0)), view = new DataView(bytes.buffer);
      for (let i = 0; i < target.length; i++) {
        const value = view.getFloat32(i * 4, true);
        if (!Number.isFinite(value)) reject('权重中出现无效数值。');
        target[i] = value;
      }
    }
    async function save(run) {
      ensureActive();
      const {entry, text, prompt} = run;
      const settings = knownSettings(run.settings);
      const meta = {format: signature, settings, text, prompt, steps: entry.steps,
        vocabulary: vocabOf(entry.tokenizer)};
      // 先复制同一步的权重。即使界面随后继续训练，文件中的各层也来自同一时刻。
      const snapshot = Array.from(tensorsOf(entry.model), ([name, p]) => ({name, shape: p.shape, data: p.data.slice()}));
      const parts = ['{"meta":', JSON.stringify(meta), ',"weights":['];
      const yieldIfNeeded = sliceClock();
      for (let j = 0; j < snapshot.length; j++) {
        const {name, shape, data} = snapshot[j];
        if (j) parts.push(',');
        parts.push('{"name":', JSON.stringify(name), ',"shape":', JSON.stringify(shape), ',"chunks":[');
        for (let at = 0; at < data.length; at += chunkFloats) {
          if (at) parts.push(',');
          parts.push('"', encodeChunk(data.subarray(at, at + chunkFloats)), '"');
          await yieldIfNeeded();
        }
        parts.push(']}');
      }
      parts.push(']}');
      return new Blob(parts, {type: 'application/json'});
    }
    async function load(file) {
      ensureActive();
      if (!file || file.size > maxFileBytes) reject('权重文件过大，单个文件上限为 256 MiB。');
      let pack;
      try { pack = JSON.parse(await file.text()); }
      catch { reject('无法读取 JSON，请选择从训练实验室导出的权重文件。'); }
      ensureActive();
      const meta = pack?.meta;
      if (meta?.format !== signature || !Array.isArray(pack.weights)) reject('无法识别这个版本的权重文件。');
      if (typeof meta.text !== 'string' || typeof meta.prompt !== 'string' ||
          !Number.isSafeInteger(meta.steps) || meta.steps < 0) reject('权重文件的语料或训练记录有误。');
      const settings = knownSettings(meta.settings);
      if (meta.steps > settings.total_steps || meta.prompt.length > 128) reject('权重文件的步数或续写开头有误。');
      const {tokenizer} = prepareData(settings, meta.text);
      const vocab = vocabOf(tokenizer);
      if (tokenizer.kind !== settings.tokenizer || !Array.isArray(meta.vocabulary) ||
          vocab.length !== meta.vocabulary.length || vocab.some((v, i) => v !== meta.vocabulary[i]))
        reject('文件中的词表与语料不匹配，无法确定每行权重对应的词元。');
      const config = modelConfig(settings, tokenizer);
      const entry = MM.lab.createEntry({config, tokenizer, seed: settings.seed, corpusId: settings.corpus});
      const expected = tensorsOf(entry.model), yieldIfNeeded = sliceClock();
      if (pack.weights.length !== expected.size) reject('文件中的参数组数量与模型结构不匹配。');
      for (const item of pack.weights) {
        const p = expected.get(item?.name);
        if (!p || !expected.delete(item.name)) reject('参数名称缺失、重复或与模型结构不匹配。');
        if (!Array.isArray(item.shape) || item.shape.length !== p.shape.length ||
            item.shape.some((n, i) => n !== p.shape[i]) || !Array.isArray(item.chunks) ||
            item.chunks.length !== Math.ceil(p.data.length / chunkFloats)) reject('参数形状或数据块数量与模型结构不匹配。');
        for (let i = 0; i < item.chunks.length; i++) {
          const at = i * chunkFloats;
          decodeChunk(item.chunks[i], p.data.subarray(at, at + chunkFloats));
          await yieldIfNeeded();
        }
      }
      entry.steps = meta.steps;
      entry.trained = meta.steps > 0;
      entry.label = entry.trained ? '导入的模型 · 已训练 ' + entry.steps + ' 步' : '导入的随机初始化模型';
      return {settings, text: meta.text, entry, prompt: meta.prompt};
    }
    return {save, load};
  }
  function makeNotebook() {
    const storageKey = 'minimind.visual-lab.trainlab.notebook.v1';
    if (!makeNotebook.memory) {
      let records = [];
      try {
        const saved = JSON.parse(localStorage.getItem(storageKey) || '[]');
        if (Array.isArray(saved)) records = saved.filter(r =>
          typeof r?.name === 'string' && typeof r.text === 'string' && r.settings &&
          [r.total, r.active, r.vocabSize].every(Number.isSafeInteger) &&
          Array.isArray(r.curve) && r.curve.length && r.curve.every(p =>
            Array.isArray(p) && Number.isSafeInteger(p[0]) && Number.isFinite(p[1])));
      } catch { /* 禁用本地存储时，本页内仍可比较。 */ }
      makeNotebook.memory = {records, selected: new Set(records.map(r => r.name))};
    }
    const {records, selected} = makeNotebook.memory;
    const panel = MM.ui.card('实验记录与对照');
    const hint = el('p', 'muted');
    const choices = el('div', 'trainlab-row');
    const plot = MM.charts.line([], {title: '已选实验的训练损失', xLabel: '训练步数', yLabel: '损失', height: 235});
    const ruler = el('div');
    const comparison = el('div');
    let showValidation = false;
    const heldOut = ui.toggle({label:'同时叠加各次实验的留出考题损失',onChange:value => {
      showValidation = value; drawComparison();
    }});
    panel.append(hint, choices, heldOut, plot, ruler, comparison);

    // 仅把高密度曲线按区间取极值用于绘图，读数尺和保存记录保留每一步。
    function drawPoints(curve) {
      if (curve.length <= 800) return curve;
      const points = [curve[0]];
      const width = Math.ceil(curve.length / 360);
      for (let start = 1; start < curve.length - 1; start += width) {
        const end = Math.min(start + width, curve.length - 1);
        let lo = start, hi = start;
        for (let i = start + 1; i < end; ++i) {
          if (curve[i][1] < curve[lo][1]) lo = i;
          if (curve[i][1] > curve[hi][1]) hi = i;
        }
        points.push(curve[Math.min(lo, hi)]);
        if (hi !== lo) points.push(curve[Math.max(lo, hi)]);
      }
      points.push(curve[curve.length - 1]);
      return points;
    }

    function stepRuler(shown) {
      ruler.replaceChildren();
      if (!shown.length) return;
      const low = Math.max(...shown.map(r => r.curve[0][0]));
      const high = Math.min(...shown.map(r => r.curve[r.curve.length - 1][0]));
      if (low > high) {
        ruler.append(el('p', 'muted', '这些实验覆盖的步数没有交集，可分别查看曲线。'));
        return;
      }
      const result = el('p');
      function read(step) {
        result.textContent = shown.map(r => {
          const p = r.curve[step - r.curve[0][0]];
          const point = p?.[0] === step ? p : r.curve.find(item => item[0] === step);
          return r.name + ' · ' + (point ? point[1].toFixed(3) : '该步无记录');
        }).join('　／　');
      }
      if (low < high) {
        ruler.append(MM.ui.slider({label: '拖到同一步，读取各实验的损失', min: low, max: high, value: high,
          format: n => '第 ' + n + ' 步', onChange: read}));
      } else ruler.append(el('strong', '', '第 ' + high + ' 步的损失'));
      ruler.append(result);
      read(high);
    }

    function settingsTable(shown) {
      comparison.replaceChildren();
      if (!shown.length) return;
      const texts = [...new Set(shown.map(r => r.text))];
      const mixedTokens = new Set(shown.map(r => r.settings.tokenizer)).size > 1;
      if (texts.length > 1 || mixedTokens) {
        comparison.append(MM.ui.tip(mixedTokens ?
          '分词方式不同，一次猜测可能覆盖不同数量的字。请结合各自的续写和曲线走势解读损失。' :
          '这些实验使用了不同的练习文本。语料的难度也会改变损失，想单看结构的影响，可以让两次训练使用同一份文本。'));
      }
      const scroll = el('div', 'trainlab-scroll');
      const table = el('table', 'trainlab-table');
      const header = el('tr');
      for (const name of ['设置', ...shown.map(r => r.name)]) {
        const th = el('th', '', name);
        th.scope = 'col';
        header.append(th);
      }
      const headings = el('thead');
      headings.append(header);
      const body = el('tbody');
      const rows = [];
      function addRow(label, values, display = value => String(value ?? '—')) {
        const changed = new Set(values).size > 1;
        const row = el('tr', changed ? 'trainlab-changed' : '');
        const key = el('th', '', label + (changed ? ' · 不同' : ''));
        key.scope = 'row';
        row.append(key);
        values.forEach((v, i) => row.append(el('td', '', display(v, i))));
        rows.push({row, changed});
      }
      addRow('语料来源', shown.map(r => r.settings.corpus), (_, i) => shown[i].title);
      addRow('练习文本', shown.map(r => r.text), v => {
        const chars = Array.from(v);
        const group = texts.length > 1 ? '文本 ' + (texts.indexOf(v) + 1) + ' · ' : '';
        return group + chars.length + ' 字符 · ' + chars.slice(0, 10).join('') + (chars.length > 10 ? '…' : '');
      });
      addRow('词表大小', shown.map(r => r.vocabSize));
      addRow('总参数量', shown.map(r => r.total), n => n.toLocaleString('zh-CN'));
      addRow('每个词元激活的参数', shown.map(r => r.active), n => n.toLocaleString('zh-CN'));
      for (const [key, label] of Object.entries(fieldNames)) {
        if (key === 'corpus' || !shown.some(r => Object.hasOwn(r.settings, key))) continue;
        addRow(label, shown.map(r => r.settings[key]), value => {
          if (key === 'tokenizer') return value === 'char' ? '逐字切分' : 'MiniMind BPE 子集';
          if (typeof value === 'boolean') return value ? '启用' : '关闭';
          return String(value ?? '—');
        });
      }
      addRow('续写开头', shown.map(r => r.prompt || '从句首开始'));
      const differences = rows.filter(item => item.changed);
      const same = rows.filter(item => !item.changed);
      const title = shown.length === 1 ? '本次实验的设置' : '配置对照 · ' + differences.length + ' 项不同';
      comparison.append(el('h3', '', title));
      body.append(...differences.concat(same).map(item => item.row));
      table.append(headings, body);
      scroll.append(table);
      comparison.append(scroll);
    }

    const colors = ['--mint', '--blue', '--amber', '--violet', '--pink', '--coral'];
    const theme = globalThis.getComputedStyle?.(document.documentElement);
    function drawComparison() {
      const shown = records.filter(r => selected.has(r.name));
      plot.hidden = !shown.length;
      heldOut.hidden = !shown.some(r => r.validation?.length);
      const series = [];
      for (const r of shown) {
        const color = theme?.getPropertyValue(colors[records.indexOf(r) % colors.length]).trim();
        series.push({name:r.name,values:drawPoints(r.curve),color});
        if (showValidation && r.validation?.length) series.push({name:r.name+' · 考题',values:drawPoints(r.validation),
          color:/^#[\da-f]{6}$/i.test(color) ? color+'99' : undefined});
      }
      plot.update(series);
      stepRuler(shown);
      settingsTable(shown);
    }
    function refresh() {
      hint.textContent = !records.length ? '训练几步后，给实验起名并保存。第二次只改一项设置，就能在这里叠看两条曲线。' :
        '勾选要叠看的实验。横轴上的一步代表一次权重更新，设置不同的项目会排在表格最前面。';
      choices.replaceChildren();
      for (const rec of records) {
        choices.append(MM.ui.toggle({label: rec.name + ' · ' + rec.curve[rec.curve.length - 1][0] + ' 步',
          checked: selected.has(rec.name), onChange(checked) {
            if (checked) selected.add(rec.name); else selected.delete(rec.name);
            drawComparison();
          }}));
      }
      drawComparison();
    }

    function save(run, name) {
      if (!run?.metrics?.length) return '请先完成至少一步训练。';
      const base = String(name || '').trim() || '实验 ' + (records.length + 1);
      let unique = base, n = 2;
      while (records.some(r => r.name === unique)) unique = base + '（' + n++ + '）';
      const counts = MM.engine.countParams(run.entry.config);
      const curve = run.metrics.map(m => [m.step, m.loss, m.lr, m.gradNorm, m.tokensPerSec]);
      records.push({name: unique, title: run.title, text: run.text, settings: {...run.settings}, prompt: run.prompt,
        validation:run.validation.map(point => [...point]),
        vocabSize: run.entry.tokenizer.vocabSize, total: counts.total, active: counts.active, curve});
      selected.add(unique);
      let message = '已保存「' + unique + '」，可在实验记录里勾选对照。';
      try { localStorage.setItem(storageKey, JSON.stringify(records)); }
      catch { message = '已在本次打开的页面保存「' + unique + '」。浏览器本地存储不可用，刷新后这条记录会消失。'; }
      refresh();
      return message;
    }
    refresh();
    return {panel, save, refresh, destroy: () => plot.destroy()};
  }

  function sourcePanel() {
    const snippets = [
      ['准备输入和标签','dataset/lm_dataset.py',50,58,{53:'句首和句末标出一条样本的边界。',57:'补齐的位置标为 −100，训练评分会跳过它。'}],
      ['对照下一词评分','model/model_minimind.py',249,258,{256:'左边取当前及之前的位置，右边从下一词开始，两者逐格配对。',257:'交叉熵衡量模型给正确词分了多少概率。'}],
      ['沿余弦曲线降低学习率','trainer/trainer_utils.py',42,43,{43:'从初始学习率逐渐落到它的十分之一，让后段更新更细。'}],
      ['由失分更新参数','trainer/train_pretrain.py',29,47,{35:'训练总损失包括猜词误差和专家负载的辅助项。',42:'限制梯度总长度，避免某一步迈得过大。',44:'优化器按这次的梯度更新权重。'}],
      ['为什么比较深窄与浅宽','README.md',597,602,{599:'在接近的参数预算下对照深度和宽度。这里的小语料实验只检验这份练习上的表现。'}]
    ];
    const holder = box(), choice = selectNode('查看训练环节',options(snippets.map(s => s[0])),'0',v => draw(Number(v)));
    function draw(i) {
      const [,path,start,end,notes] = snippets[i];
      holder.replaceChildren(MM.codeview.create(path,{start,end,highlight:Object.keys(notes).map(Number),notes}));
    }
    draw(0);
    return ui.card('对应源码',choice.field,holder);
  }
  function render(container) {
    view?.destroy();
    installStyle();
    const root = el('div','trainlab-root'), s = desk.settings;
    let closed = false, reading = null, observationTimer, paintTimer, lastPaint = 0, fileBusy = false;
    let data = null, dataText, dataKind, dataValidation, invalid = '', workHint = '';
    const downloads = new Map();
    const io = makeWeightIO(() => !closed);
    const notice = el('p','trainlab-note'); notice.setAttribute('role','status');
    function say(message,isError = false) {
      notice.textContent = message; notice.className = isError ? 'trainlab-error' : 'trainlab-note';
    }
    const intro = ui.card('一句话理解');
    intro.classList.add('trainlab-intro');
    const heading = intro.querySelector('h2');
    intro.replaceChildren(box(heading,el('strong','','把一句话遮住后半截，让模型猜下一个词。'),
      para('每猜一次，把它给正确答案的分数记下来。许多次小调整之后，再让它自己接着写。')));
    const lesson = el('div','trainlab-lesson');
    lesson.append(el('b','','春风吹， → 夏'),para('训练时，模型能用逗号及其左边的字来猜“夏”。如果“夏”分到的概率很小，这一格的损失就大。'));
    intro.append(lesson);
    const config = setup(edit);
    const preview = dataPreview(() => preview.draw(s,data));
    const notebook = makeNotebook();
    const instruments = microscope(() => { if (desk.run && desk.run.status !== 'running') takeReading(true); });
    const dashboard = monitor({start,pause,reset,samples:() => goTo(instruments.samples)});
    const work = el('div','trainlab-work'); work.append(config.panel,dashboard.panel);
    const shared = para('');
    const unsubscribe = lab.onChange(sharedStatus);
    function sharedStatus(entry = lab.get()) {
      shared.textContent = '其它章节当前使用' + (entry?.trained ? '「'+entry.label+'」' : '随机初始化的小模型') + '。';
    }
    const name = el('input'); name.type = 'text'; name.value = desk.name; name.maxLength = 60; name.dataset.field = 'run_name';
    name.addEventListener('input',() => { desk.name = name.value; });
    const nameLabel = el('label','field'); nameLabel.append(el('span','','实验名称'),name);
    const save = button('保存这次实验','save',() => say(notebook.save(desk.run,desk.name)));
    const publishBtn = button('发布到其它章节','publish',() => {
      if (!desk.run?.entry.trained || desk.run.status === 'running') return;
      publish(desk.run); say('模型已发布。可以前往完整前向传播或生成与采样，使用这一步的权重。');
    });
    const exportBtn = button('导出权重 JSON','export',exportWeights);
    const file = el('input'); file.type='file'; file.accept='.json,application/json'; file.dataset.action='import';
    const fileLabel = el('label','btn trainlab-file','导入权重 JSON'); fileLabel.append(file);
    file.addEventListener('change',importWeights);
    const transfer = ui.card('保留实验与模型',row(nameLabel,save,button('查看曲线对照','show-records',() => goTo(notebook.panel))),row(publishBtn,exportBtn,fileLabel),shared,
      para('保存实验会在本机保留曲线和设置。权重文件含练习原文和词表，可在另一次打开页面时恢复模型做推理。'),
      row(ui.link('forward','用这个模型看前向传播'),ui.link('sampling','用这个模型逐词生成')),notice);
    root.append(intro,work,preview.panel,instruments.samples,instruments.panel,transfer,config.presetPanel,notebook.panel,
      sourcePanel(),ui.tasks([
        {question:'先训练四季接龙，再对照第 0 步和第 20 步的续写。模型什么时候开始按顺序写季节？',answer:'比较同一个紫色开头之后的文字。最初模型可能连续重复同一字；当“春风吹”后面开始稳定出现“夏雨落”时，它已经学到这段练习里的顺序。'},
        {question:'点“用短句看补齐”。句末的词要猜吗？补齐的位置也要猜吗？',answer:'句末标记是上一个正文词的有效目标，模型要学会何时停下。下一词目标为 −100 的位置跳过计分。'},
        {question:'把起始学习率从 0.004 换成 0.15，哪条曲线先发生变化？',answer:'两次从相同种子出发，第一步算出的损失相同。第一次更新的幅度已经不同，随后可能出现损失抖动和更大的梯度。请用记录区的读数尺比较同一步。'},
        {question:'固定四个查询头，把键值头从 4 改到 1，观察哪个数字先变。',answer:'开始训练之前，总参数量就会减小，因为键和值的投影更窄。学习速度和续写效果需要在相同语料上实际训练后再比较。'}
      ]),ui.next('pipeline','你已经让一个小模型学会接着写。下一章将改变训练数据和评分方式，看模型怎样学会回答问题和遵循偏好。'));
    container.append(root);
    function configure() {
      const text = corpusInfo().text;
      invalid = '';
      try {
        if (!data || dataText !== text || dataKind !== s.tokenizer || dataValidation !== s.validation) {
          data = null; data = prepareData(s,text); dataText = text; dataKind = s.tokenizer; dataValidation = s.validation;
        }
        validateSettings(s);
      } catch (err) { invalid = err.message; }
      workHint = invalid || !data ? '' : outputWorkLimit(s,data.tokenizer);
      config.sync(data,invalid,workHint); preview.draw(s,data); sync();
    }
    function edit(key) {
      if (desk.run) return;
      if (key === 'corpus') {
        const info = corpusInfo();
        desk.prompt = info.prompt ?? Array.from(info.text.trim()).slice(0,3).join('');
        desk.name = info.title + ' · 基准';
      }
      if (key === 'preset' || key === 'corpus') name.value = desk.name;
      say(''); configure();
    }
    function controls() {
      const run = desk.run, running = run?.status === 'running';
      dashboard.controls(!!(invalid || workHint),fileBusy);
      save.disabled = !run?.metrics.length || fileBusy;
      publishBtn.disabled = !run?.entry.trained || running || fileBusy;
      exportBtn.disabled = !run || running || fileBusy;
      file.disabled = running || fileBusy;
    }
    function sync() {
      clearTimeout(paintTimer); paintTimer = null;
      lastPaint = performance.now();
      controls(); dashboard.draw(data); instruments.drawPlots(); instruments.drawSamples();
    }
    function tick() {
      if (paintTimer != null) return;
      paintTimer = setTimeout(() => {
        paintTimer = null; lastPaint = performance.now(); dashboard.draw(data);
        controls();
      },Math.max(0,120-(performance.now()-lastPaint)));
    }
    function stopReading() { clearTimeout(observationTimer); observationTimer = null; reading = null; }
    function takeReading(withSample) {
      stopReading();
      const run = desk.run;
      if (!run || closed) return;
      run.prompt = desk.prompt; run.observationPending = true;
      reading = observe(run,withSample,desk.prompt);
      function advance() {
        if (!reading || closed || desk.run !== run) return;
        try {
          const deadline = performance.now()+8;
          do {
            if (reading.next().done) {
              reading = null; observationTimer = null; run.observationPending = false;
              sync();
              if (run.status === 'running') run.trainer.start();
              return;
            }
          } while (performance.now()<deadline);
          observationTimer = setTimeout(advance,0);
        } catch (err) { stopReading(); fail(run,err); }
      }
      observationTimer = setTimeout(advance,0);
    }
    function start(single) {
      if (invalid || workHint || fileBusy || desk.run && desk.run.status !== 'paused') return;
      try {
        if (!desk.run) desk.run = makeRun(s,corpusInfo().text,data);
        const run = desk.run;
        run.single = single; run.status = 'running';
        say(''); config.sync(data,invalid); sync();
        if (!reading) {
          if (!run.scene || !run.samples.length) takeReading(true);
          else run.trainer.start();
        }
      } catch (err) {
        if (desk.run) fail(desk.run,err);
        else say(err.message,true);
      }
    }
    function pause() {
      const run = desk.run;
      if (run?.status !== 'running') return;
      run.trainer.pause(); run.status = 'paused'; run.single = false;
      if (!reading && run.entry.steps !== run.scene?.step) takeReading(false);
      sync();
    }
    function reset() {
      if (fileBusy) return;
      desk.run?.trainer?.pause(); stopReading(); desk.run = null;
      say('本轮已重置，可以改设置再训练。已保存的实验可继续对照。'); configure();
    }
    async function exportWeights() {
      if (!desk.run || desk.run.status === 'running' || fileBusy) return;
      fileBusy = true; controls(); say('正在整理权重文件…');
      try {
        const run = desk.run, blob = await io.save(run);
        if (closed) return;
        const url = URL.createObjectURL(blob), link = el('a');
        link.href = url; link.download = 'MiniMind-训练-'+run.entry.steps+'步.json';
        root.append(link); link.click(); link.remove();
        const timer = setTimeout(() => { URL.revokeObjectURL(url); downloads.delete(url); },1000);
        downloads.set(url,timer);
        say('已生成第 '+run.entry.steps+' 步的权重文件。');
      } catch (err) { if (!closed) say('导出失败。'+err.message,true); }
      finally { if (!closed) { fileBusy = false; controls(); } }
    }
    async function importWeights() {
      const selected = file.files?.[0]; file.value = '';
      if (!selected || fileBusy || desk.run?.status === 'running') return;
      fileBusy = true; controls(); say('正在核对权重文件与词表…');
      try {
        const pack = await io.load(selected);
        if (closed) return;
        const {settings,text,entry,prompt} = pack;
        const previous = catalog().find(d => d.id === settings.corpus);
        if (previous?.text !== text) { settings.corpus = 'custom'; desk.custom = text; entry.corpusId = 'custom'; }
        const restored = prepareData(settings,text);
        stopReading(); desk.run?.trainer?.pause();
        Object.assign(s,settings); desk.prompt = prompt; desk.name = '导入 · '+entry.steps+' 步'; name.value = desk.name;
        desk.run = {settings:{...s},text,title:corpusInfo().title,entry,prompt,docs:restored.docs,
          metrics:[],samples:[],validDocs:restored.validDocs,validation:[],scene:null,status:'imported'};
        MM.state.currentModel = entry.model; lab.set(entry);
        data = restored; dataText = text; dataKind = s.tokenizer; dataValidation = s.validation;
        configure(); takeReading(true); say('已恢复并发布权重。可查看注意力，也可到采样章节继续写。');
      } catch (err) { if (!closed) say('导入失败。'+err.message,true); }
      finally { if (!closed) { fileBusy = false; controls(); } }
    }
    function destroy() {
      closed = true; stopReading(); clearTimeout(paintTimer);
      if (desk.run?.status === 'running') desk.run.status = 'paused';
      desk.run?.trainer?.pause();
      for (const [url,timer] of downloads) { clearTimeout(timer); URL.revokeObjectURL(url); }
      unsubscribe(); notebook.destroy(); dashboard.destroy(); instruments.destroy();
      view = null;
    }
    view = {destroy,observe:takeReading,tick,sync,say};
    sharedStatus(); configure();
    if (desk.run && (desk.run.observationPending || !desk.run.scene || desk.run.scene.step !== desk.run.entry.steps)) takeReading(true);
  }
  MM.registerChapter({
    id: 'trainlab', order: 11, group: '训练', title: '训练实验室（核心）',
    subtitle: '给微型模型一些例句，观察它怎样从预测误差中学习。',
    render,
    destroy() { view?.destroy(); }
  });
})();
