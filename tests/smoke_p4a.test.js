// 第十一章冒烟测试：在无浏览器、无外部包的环境中走真实路由、训练、比较和权重往返。
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const labDir = path.join(__dirname, '..');
const index = fs.readFileSync(path.join(labDir, 'index.html'), 'utf8');
const downloads = [];
const blobs = new Map();

function dataKey(attr) {
  return attr.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
}

class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attrs = {};
    this.dataset = {};
    this.style = {setProperty(name, value) { this[name] = value; }};
    this.className = '';
    this.classList = {
      contains: name => this.className.split(/\s+/).includes(name),
      add: (...names) => { this.className = [...new Set(this.className.split(/\s+/).concat(names))].filter(Boolean).join(' '); },
      remove: (...names) => { this.className = this.className.split(/\s+/).filter(n => !names.includes(n)).join(' '); },
      toggle: (name, force) => {
        const enabled = force ?? !this.classList.contains(name);
        this.classList[enabled ? 'add' : 'remove'](name);
        return enabled;
      }
    };
    this.listeners = new Map();
    this.clientWidth = 500;
  }
  get firstChild() { return this.children[0] ?? null; }
  get lastChild() { return this.children.at(-1) ?? null; }
  get parentElement() { return this.parentNode; }
  get isConnected() {
    for (let node = this; node; node = node.parentNode) if (node === document.documentElement) return true;
    return false;
  }
  get value() { return this._value ?? (this.tagName === 'SELECT' ? this.firstChild?.value : '') ?? ''; }
  set value(value) { this._value = String(value); }
  get valueAsNumber() { return this.value === '' ? NaN : Number(this.value); }
  get textContent() { return this._text ?? this.children.map(node => node.textContent).join(''); }
  set textContent(text) { this.children = []; this._text = String(text ?? ''); }
  setAttribute(name, value) {
    this.attrs[name] = String(value);
    if (name.startsWith('data-')) this.dataset[dataKey(name)] = String(value);
    else if (name === 'class') this.className = String(value);
    else if (name === 'id') this.id = String(value);
  }
  getAttribute(name) {
    if (name.startsWith('data-')) return this.dataset[dataKey(name)] ?? null;
    return this.attrs[name] ?? this[name] ?? null;
  }
  appendChild(child) { this.append(child); return child; }
  append(...nodes) {
    if (this._text) this.children.push(document.createTextNode(this._text));
    this._text = undefined;
    for (let node of nodes) {
      if (!(node instanceof Element)) node = document.createTextNode(String(node));
      if (node.tagName === '#FRAGMENT') { this.append(...node.children); continue; }
      node.remove();
      node.parentNode = this;
      this.children.push(node);
    }
  }
  prepend(...nodes) { const rest = [...this.children]; this.replaceChildren(...nodes, ...rest); }
  replaceChildren(...nodes) {
    this.children.forEach(node => { node.parentNode = null; });
    this.children = [];
    this._text = undefined;
    this.append(...nodes);
  }
  remove() {
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(n => n !== this);
    this.parentNode = null;
  }
  matches(selector) {
    if (selector[0] === '#') return this.id === selector.slice(1);
    if (selector[0] === '.') return this.classList.contains(selector.slice(1));
    const attr = /^(\w*)\[([\w-]+)(?:=["']?([^"'\]]+)["']?)?\]$/.exec(selector);
    if (attr) return (!attr[1] || this.tagName === attr[1].toUpperCase()) && (attr[3] === undefined
      ? this.getAttribute(attr[2]) !== null : this.getAttribute(attr[2]) === attr[3]);
    return this.tagName === selector.toUpperCase();
  }
  *descendants() { for (const node of this.children) { yield node; yield* node.descendants(); } }
  querySelectorAll(selector) { return [...this.descendants()].filter(n => n.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  addEventListener(name, callback) {
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(callback);
  }
  dispatchEvent(event) {
    for (let node = this; node; node = node.parentNode) {
      event.currentTarget = node;
      for (const callback of node.listeners.get(event.type) || []) callback.call(node, event);
      node['on' + event.type]?.call(node, event);
    }
  }
  fire(type) { this.dispatchEvent({type, target: this, currentTarget: this, preventDefault() {}}); }
  click() {
    if (this.disabled) return;
    if (this.tagName === 'A' && this.download) downloads.push(blobs.get(this.href));
    this.fire('click');
  }
  focus() {}
  getBoundingClientRect() { return {left: 0, top: 0, width: this.clientWidth, height: 200}; }
  getContext() { return new Proxy({}, {get: () => () => {}}); }
}

function installDom() {
  const html = new Element('html'), head = new Element('head'), body = new Element('body');
  html.append(head, body);
  global.document = {
    head, body, documentElement: html, createElement: tag => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
    createDocumentFragment: () => new Element('#fragment'),
    createTextNode(text) { const node = new Element('#text'); node.textContent = text; return node; },
    getElementById: id => html.querySelector('#' + id),
    querySelector: selector => html.querySelector(selector)
  };
  for (const match of index.matchAll(/<(\w+)[^>]*\bid="([^"]+)"[^>]*>/g)) {
    const element = document.createElement(match[1]);
    element.id = match[2];
    body.append(element);
  }
  const skip = new Element('a');
  skip.className = 'skip-link';
  body.append(skip);
  const storage = new Map();
  Object.assign(global, {
    window: global, location: {hash: '#/trainlab'}, addEventListener() {}, scrollTo() {},
    localStorage: {getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, String(v))},
    ResizeObserver: class { observe() {} disconnect() {} },
    requestAnimationFrame: cb => setTimeout(() => cb(performance.now()), 2),
    cancelAnimationFrame: clearTimeout
  });
  URL.createObjectURL = blob => { const id = 'blob:smoke-' + blobs.size; blobs.set(id, blob); return id; };
  URL.revokeObjectURL = id => blobs.delete(id);
}

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(condition, message) {
  const deadline = Date.now() + 5000;
  while (!condition()) {
    assert.ok(Date.now() < deadline, message);
    await wait(5);
  }
}

async function main() {
  installDom();
  const trainers = [];
  const initialEmbeddings = new WeakMap();
  const chartData = new Map();
  for (const match of index.matchAll(/<script\s+src="([^"]+)"/g)) {
    require(path.join(labDir, match[1]));
    if (match[1] === 'js/core/charts.js') {
      for (const kind of ['line', 'bar', 'heatmap']) {
        const create = MM.charts[kind];
        MM.charts[kind] = (data, options) => {
          const figure = create(data, options);
          const update = figure.update;
          figure.update = (data, changes) => {
            chartData.set(options.title, data);
            update(data, changes);
          };
          return figure;
        };
      }
    }
    if (match[1] === 'js/engine/trainer.js') {
      // 仅记录页面创建的训练器。模型、自动求导、优化器和分片调度均来自正式引擎。
      const Trainer = MM.engine.Trainer;
      MM.engine.Trainer = class extends Trainer {
        constructor(...args) {
          super(...args);
          trainers.push(this);
          initialEmbeddings.set(this, this.model.model.embed_tokens.weight.data.slice());
        }
      };
    }
  }
  const chapter = MM.chapters.find(ch => ch.id === 'trainlab');
  const root = document.getElementById('main-content');
  assert.equal(MM.state.chapter, 'trainlab');
  assert.ok(root.querySelector('.trainlab-root'), '离线路由应渲染第十一章');
  const control = (attribute, name) => {
    const element = root.querySelector('[data-' + attribute + '="' + name + '"]');
    assert.ok(element, '找不到控件 ' + name);
    return element;
  };
  const field = name => control('field', name);
  const action = name => control('action', name);
  function edit(name, value) {
    const input = field(name);
    assert.ok(!input.disabled, '控件应可编辑 ' + name);
    if (input.type === 'checkbox') input.checked = value;
    else input.value = value;
    input.fire('input');
    input.fire('change');
  }

  try {
    const count = root.querySelector('.trainlab-param');
    const initialCount = count.textContent;
    action('tab-1').click();
    edit('hidden_size', 16);
    assert.notEqual(count.textContent, initialCount, '拖动宽度应立即重算参数量');
    edit('num_hidden_layers', 1);
    edit('num_attention_heads', 64);
    assert.ok(field('查询头').children.length <= 16, '无效头数不应扩大注意力选择列表');
    edit('num_attention_heads', 3);
    assert.ok(action('start').disabled, '头数不能整除宽度时应拦住启动');
    edit('num_attention_heads', 4);
    action('tab-2').click();
    edit('seq_len', 8);
    edit('batch_size', 1);
    edit('total_steps', 4);
    edit('sample_every', 2);
    action('short').click();
    const preview = root.querySelectorAll('table').find(table => table.textContent.includes('input_ids'));
    assert.ok(preview?.textContent.includes('-100'), '短样本的补齐标签应为 -100');
    assert.ok(!action('start').disabled, '修复结构后应可启动');
    action('start').click();
    await until(() => trainers.length > 0, '页面应在启动时创建真实训练器');
    action('pause').click();
    const first = trainers.at(-1);
    assert.ok(first, '页面启动时应创建真实 Trainer');
    const pausedStep = first.stepCount;
    await wait(20);
    assert.equal(first.stepCount, pausedStep, '暂停后不再更新参数');
    action('start').click();
    await until(() => first.stepCount === 4 && !first.running, '四步训练应在切片中自动完成');
    await until(() => root.querySelectorAll('.trainlab-sample').some(row => row.textContent.includes('第 4 步')),
      '最后一步应生成一条可见续写');
    assert.ok(root.querySelectorAll('.trainlab-sample').some(row => row.textContent.includes('第 0 步')), '应保留初始续写供比较');
    assert.ok(root.querySelectorAll('.trainlab-sample').some(row => row.textContent.includes('第 2 步')), '训练中途应留样');
    const validationCurve = () => chartData.get('训练损失（Loss）').find(series => series.name === '留出考题')?.values;
    assert.equal(validationCurve(), undefined, '默认不显示留出考题的损失');
    const attention = chartData.get('各位置的注意力权重');
    assert.ok(attention?.length > 1, '注意力图应展示多个词元');
    attention.forEach((probs, rowIndex) => {
      assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-5);
      assert.ok(probs.every((v, i) => i <= rowIndex || v === 0), '未来位置应被因果掩码遮住');
    });
    const hist = chartData.get('权重直方图');
    assert.equal(hist.reduce((a, b) => a + b, 0), first.model.model.embed_tokens.weight.data.length,
      '直方图应包含每个已训练的嵌入参数');
    assert.equal(first.model.config.hidden_size, 16);
    assert.ok(Number.isFinite(first.lastMetrics.loss));
    assert.ok(first.lastMetrics.tokensPerSec > 0);
    const initial = initialEmbeddings.get(first);
    assert.ok(first.model.model.embed_tokens.weight.data.some((x, i) => x !== initial[i]), '嵌入表应经过真实更新');
    edit('run_name', '字符组');
    action('save').click();
    action('publish').click();
    const published = MM.lab.get();
    assert.equal(published.steps, 4);
    assert.equal(published.trained, true);
    assert.ok(published.model instanceof MM.engine.MiniMindForCausalLM);
    assert.equal(MM.state.currentModel, published.model);

    action('export').click();
    await until(() => downloads.length > 0, '点击导出应下载训练快照');
    const json = await downloads[0].text();
    assert.ok(json.length > 100);
    JSON.parse(json);
    const ids = [published.tokenizer.bosId, 3];
    const predict = entry => {
      const out = MM.engine.noGrad(() => entry.model.forward(ids, {training: false}));
      return Array.from(out.logits.data);
    };
    const oldLogits = predict(published);
    const file = new File([json], '第十一章权重.json', {type: 'application/json'});
    const upload = action('import');
    upload.files = [file];
    upload.fire('change');
    await until(() => MM.lab.get().model !== published.model, '导入应发布恢复出的模型');
    const restored = MM.lab.get();
    assert.equal(restored.steps, 4);
    assert.deepEqual(predict(restored), oldLogits, '写回 Float32 权重后的预测应逐位相同');
    upload.files = [new File(['{"meta":'], '不完整.json', {type: 'application/json'})];
    upload.fire('change');
    await until(() => root.querySelectorAll('.trainlab-error').some(note => note.textContent.includes('导入失败')),
      '截断的文件应给出可见错误');
    assert.equal(MM.lab.get(), restored, '导入失败后应保留当前共享模型');

    action('reset').click();
    edit('tokenizer', 'bpe-subset');
    edit('total_steps', 3);
    action('start').click();
    await until(() => trainers.at(-1) !== first && trainers.at(-1).stepCount === 3 && !trainers.at(-1).running,
      '第二组应按新的分词设置完成三个优化步骤');
    assert.equal(MM.lab.get().tokenizer.kind, 'bpe-subset');
    edit('run_name', '分词合并组');
    action('save').click();
    assert.ok(root.querySelectorAll('.chart-legend').some(legend =>
      legend.textContent.includes('字符组') && legend.textContent.includes('分词合并组')), '两组损失曲线应同图对照');
    assert.ok(root.querySelectorAll('table').some(table =>
      table.textContent.includes('字符组') && table.textContent.includes('分词合并组')), '配置差异表应保留两组的快照');
    assert.ok(root.querySelectorAll('.trainlab-changed').some(row => row.textContent.includes('分词方式')),
      '分词方式随实验改变时，表格应标出差异');

    action('reset').click();
    const texts = ['春春春。','风风风。','雨雨雨。','云云云。','考考考。'];
    edit('corpus', 'custom');
    edit('custom_text', texts.join('\n'));
    edit('tokenizer', 'char');
    edit('validation', true);
    edit('total_steps', 100);
    edit('sample_every', 100);
    action('step').click();
    const last = trainers.at(-1);
    await until(() => last.stepCount === 1 && !last.running && validationCurve()?.at(-1)[0] === 1,
      '训练一次应暂停在第一步并算出独立验证损失');
    action('publish').click();
    const oneStepModel = MM.lab.get();
    assert.equal(oneStepModel.steps, 1);
    assert.notEqual(oneStepModel.model, last.model, '提前发布时应保留独立的权重快照');
    const trainingTexts = last.tokenIds.map(ids => oneStepModel.tokenizer.decode(ids));
    assert.deepEqual(trainingTexts, texts.slice(0, 4), '最后一行不应进入任何训练窗口');
    const validationBatch = MM.engine.makeBatches([oneStepModel.tokenizer.encode(texts[4])], 8, 1, () => 0);
    const actualLoss = MM.engine.noGrad(() => last.model.forward(validationBatch.inputIds, {
      training: false, labels: validationBatch.labels
    })).loss.data[0];
    assert.deepEqual(validationCurve().map(([step]) => step), [0, 1]);
    assert.equal(validationCurve().at(-1)[1], actualLoss, '验证曲线应使用留出原文算出的真实损失');
    const savedPrediction = predict(oneStepModel);
    assert.deepEqual(savedPrediction, predict({model:last.model}));
    action('step').click();
    await until(() => last.stepCount === 2 && !last.running, '再次单步时只应更新一次');
    assert.equal(MM.lab.get(), oneStepModel, '未重新发布时其它章节应继续使用先前的条目');
    assert.equal(oneStepModel.steps, 1);
    assert.deepEqual(predict(oneStepModel), savedPrediction, '继续训练不能改变已发布快照的预测');
    assert.notDeepEqual(predict({model:last.model}), savedPrediction, '本轮训练的权重应已继续更新');
    action('start').click();
    await until(() => last.stepCount > 2 && last.running, '应在训练尚未完成时离开页面');
    chapter.destroy();
    const stoppedStep = last.stepCount;
    await wait(30);
    assert.equal(last.running, false);
    assert.equal(last.stepCount, stoppedStep, '离章后不得继续更新权重');
    console.log('第十一章冒烟测试通过：已验证分片和单步训练、独立验证损失、发布快照、权重往返、曲线对比及离章清理。');
  } finally {
    chapter.destroy();
    trainers.forEach(t => t.pause());
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
