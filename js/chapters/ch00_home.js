// 首页学习地图、模型剖面示意与两个可直接开始的入门实验。
(() => {
  'use strict';
  const { el, icon, link, tasks, next } = MM.ui;
  const stages = [
    ['data', '数据', '准备语料', 'trainlab', '文字成为训练用的例子。'],
    ['tokenizer', '分词', '文字编号', 'tokenizer', '把文字切分成带编号的小块。'],
    ['overview', '模型', '逐层计算', 'overview', '查看模型里传递信息的各层。'],
    ['trainlab', '训练', '调整参数', 'trainlab', '预测下一个词元，再根据误差更新参数。'],
    ['align', '对齐', '学习偏好', 'pipeline', '用回答示例和偏好教模型回应人。'],
    ['sampling', '推理', '生成文字', 'sampling', '从模型给出的分数选出下一个词元。']
  ];

  // 以八个透视切片对应默认八层 MiniMindBlock（model/model_minimind.py 第 12、208 行）。
  function modelDrawing() {
    const ribs = [];
    for (let i = 7; i >= 0; i--) {
      const y = i * 9;
      const face = i < 2 ? '#225451' : i < 5 ? '#193e43' : '#172f3d';
      const stroke = i < 2 ? '#70dabc' : i < 5 ? '#458b87' : '#3a606d';
      ribs.push('<g transform="translate(0 ' + y + ')" stroke-linejoin="round">' +
        '<path d="M92 95l128 59 124-68v6l-124 68L92 101z" fill="' + face + '" stroke="' + stroke + '"/>' +
        '<path d="m92 95 124-66 128 57-124 68z" fill="' + face + '" stroke="' + stroke + '"/>' +
        '<path d="m101 101 30 14 m5 2 6 3" stroke="#92e9c8" opacity=".65"/></g>');
    }
    let traces = '';
    // 同一块顶板上的格点代表一组隐向量，坐标随透视平面映射。
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 9; c++) {
        const x = 123 + c * 12 + r * 13, y = 95 - c * 6.4 + r * 5.8;
        const bright = (c === 4 || r === 3 || (c + 2*r) % 7 === 0);
        traces += '<path d="M' + x + ' ' + y.toFixed(1) + 'l8-4.3 8.2 3.7-8 4.3z" fill="' +
          (bright ? '#80edc6' : '#387469') + '" fill-opacity="' + (bright ? .8 : .65) + '"/>';
      }
    }
    const ns = 'http://www.w3.org/2000/svg';
    const drawing = document.createElementNS(ns, 'svg');
    drawing.setAttribute('viewBox', '0 0 438 254');
    drawing.setAttribute('role', 'img');
    drawing.setAttribute('aria-label', 'MiniMind-3 八层模型剖面，默认模型宽度为 768。');
    drawing.innerHTML = '<defs><pattern id="home-dots" width="13" height="13" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".75" fill="#80d6cf" opacity=".4"/></pattern></defs>' +
      '<rect x="4" y="2" width="430" height="248" fill="url(#home-dots)" opacity=".42"/>' +
      '<g fill="none" stroke="#456473" stroke-dasharray="3 5"><path d="m38 172 180 79 178-97 M53 113l170 78 154-83 M215 7v29 M220 206v39"/></g>' +
      '<path d="m89 175 128 61 132-72-129-57z" fill="#09151f" stroke="#2d4b56"/>' +
      ribs.join('') + traces +
      '<g fill="none" stroke="#91d9c5"><path d="m266 50 22-17h44"/><circle cx="266" cy="50" r="2.6" fill="#9aeacb"/></g>' +
      '<text x="292" y="26" fill="#abcec6" font-size="11">隐藏宽度 768</text>' +
      '<g fill="none" stroke="#809ba5"><path d="m130 170-30 15H46"/><circle cx="130" cy="170" r="2.5" fill="#8bafb6"/></g>' +
      '<text x="47" y="201" fill="#acc6ce" font-size="11">8 层计算</text>' +
      '<g fill="none" stroke="#4f707a"><path d="M25 32v-8h8 M406 207v8h-8"/></g>';
    return drawing;
  }

  function hero() {
    const section = el('section', 'home-hero');
    const copy = el('div', 'hero-copy');
    const tag = el('div', 'hero-tag');
    tag.append(icon('compass', 14), '入门导览');
    const heading = el('h1');
    heading.append('大模型怎样', el('br'), el('em', '', '读懂一句话？'));
    const actions = el('div', 'actions');
    actions.append(link('overview', '开始探索', 'btn btn-primary', 'arrow'), link('tokenizer', '打开分词实验', 'btn hero-secondary'));
    copy.append(tag, heading, el('p', '', '从「我爱数学」开始，看文字怎样变成数字，再动手拆开 MiniMind 的结构。'), actions);
    const figure = el('figure', 'hero-model');
    const caption = el('figcaption');
    caption.append(el('span', 'model-light'), el('b', '', 'MiniMind-3'), document.createTextNode('模型剖面'));
    figure.append(modelDrawing(), caption);
    section.append(copy, figure);
    return section;
  }

  function sectionTitle(title, desc) {
    const head = el('header', 'home-section-head');
    head.append(el('h2', '', title), el('p', '', desc));
    return head;
  }

  function routeMap() {
    const section = el('section', 'home-section');
    const route = el('ol', 'route-map');
    for (const [name, title, label, id, desc] of stages) {
      const li = el('li');
      const a = link(id, '', 'route-node route-' + name);
      a.title = desc;
      a.setAttribute('aria-label', title + ' · ' + desc);
      const glyph = el('span', 'route-icon');
      glyph.append(icon(name, 21));
      a.append(glyph, el('strong', '', title), el('small', '', label));
      li.append(a);
      route.append(li);
    }
    section.append(sectionTitle('学习路线图', '沿着一段文字的旅程，点击任一环节查看对应章节。'), route);
    return section;
  }

  function experiment(id, label, title, summary, preview) {
    const a = link(id, '', 'experiment exp-' + id);
    const body = el('div', 'exp-body');
    const intro = el('span', 'exp-tag');
    intro.append(icon(id, 15), label);
    const go = el('span', 'exp-arrow');
    go.append(icon('diagonal', 16));
    body.append(intro, el('h3', '', title), el('p', '', summary));
    a.append(body, go, preview);
    return a;
  }

  function experiments() {
    const section = el('section', 'home-section');
    const pair = el('div', 'experiment-grid');
    const params = el('div', 'parameter-preview');
    const caption = el('span', '', '默认模型');
    caption.append(el('b', '', '63.91'), 'M 参数');
    const stack = el('span', 'preview-stack');
    stack.setAttribute('aria-hidden', 'true');
    stack.append(el('i'), el('i'), el('i'));
    params.append(caption, stack);
    const tokens = el('div', 'token-preview');
    for (const [word, id] of [['我', 463], ['爱', 2043], ['数学', 2977]]) {
      const chip = el('span', '', word);
      chip.append(el('small', '', id));
      tokens.append(chip);
    }
    pair.append(
      experiment('overview', '模型结构', '参数计算器', '改变层数、宽度、GQA 头数与专家数，实时看总参数量与缓存变化。', params),
      experiment('tokenizer', '文字编码', '分词工作台', '输入自己的句子，逐步播放字节合并与对话模板编码。', tokens),
      experiment('attention', '核心机制', '注意力与缓存', '逐格查看 Q/K/V 打分矩阵、因果掩码，单步回放 KV Cache 省算力过程。',
        (() => { const p = el('div', 'token-preview'); for (const [k, v] of [['Q×Kᵀ', '打分'], ['Mask', '遮未来'], ['Cache', '省算力']]) { const c = el('span', '', k); c.append(el('small', '', v)); p.append(c); } return p; })()),
      experiment('trainlab', '亲手训练', '训练实验室', '在浏览器里从零训练一台迷你 MiniMind，对比不同结构的损失曲线与续写变化。',
        (() => { const p = el('div', 'parameter-preview'); const c = el('span', '', '损失下降'); c.append(el('b', '', '2.99→0.08'), '实时续写'); p.append(c); return p; })())
    );
    section.append(sectionTitle('动手实验', '全套 14 章交互实验均已开放 · 推荐先试这 4 个工作台'), pair);
    return section;
  }

  MM.registerChapter({
    id: 'home', order: 0, group: '入门', title: '首页 · 学习地图', subtitle: '跟着一段文字学习 MiniMind。',
    render(container) {
      const source = el('details', 'home-source card');
      const heading = el('summary');
      heading.append(icon('code'), el('strong', '', '对应源码'), el('span', '', '模型在哪里读取文字编号？'), icon('chevron', 15));
      source.append(heading, MM.codeview.create('model/model_minimind.py', { start: 214, end: 219, highlight: [219],
        notes: { 219: '分词得到的编号在这里查词嵌入表，每个位置都取出一行数字。' } }));
      container.append(hero(), routeMap(), experiments(), source, tasks([
        { question: '猜一猜，“我爱数学”会给模型几个编号？', answer: '打开分词工作台。四个汉字对应三个编号，“数学”在这本词典里占一项。' },
        { question: '同样一本词表，把模型层数翻倍，参数会恰好翻倍吗？', answer: '在参数计算器里把 8 层改成 16 层。每层的参数随层数增加，词嵌入表和最终归一化只需要各存一份，所以总参数量略小于原来的两倍。' },
        { question: '下次打开实验室，怎样找到自己访问过的章节？', answer: '查看左侧目录里的勾号。它记录你在这个浏览器打开过的章节，可以随时点回去复习。' }
      ]), next('overview', '先找到词元经过的各个模块，再改一个参数，观察整台模型如何变化。'));
    },
    destroy() {}
  });
})();
