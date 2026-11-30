// 在最小 DOM 中按离线首页的顺序加载脚本，验证词嵌入、归一化和旋转位置编码的交互。
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const noop = () => {};
const context = new Proxy({}, {get: (obj, key) => obj[key] ?? noop});

// 只模拟章节用到的 DOM 操作。图表仍执行真正的布局、坐标和绘制逻辑。
class Element extends EventTarget {
  constructor(tag) {
    super();
    this.localName = tag;
    this.tagName = tag.toUpperCase();
    this.childNodes = [];
    this.attributes = new Map();
    this.className = '';
    this.text = '';
    this.style = {setProperty(name, value) { this[name] = value; }};
    this.dataset = {};
    this.clientWidth = 560;
    this.classList = {
      contains: name => this.className.split(/\s+/).includes(name),
      add: (...names) => { this.className = [...new Set([...this.className.split(/\s+/), ...names])].join(' ').trim(); },
      remove: (...names) => { this.className = this.className.split(/\s+/).filter(s => !names.includes(s)).join(' '); },
      toggle: (name, force = !this.classList.contains(name)) => {
        this.classList[force ? 'add' : 'remove'](name);
        return force;
      }
    };
  }
  get children() { return this.childNodes.filter(node => node instanceof Element); }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children.at(-1) || null; }
  get textContent() { return this.text + this.childNodes.map(node => node.textContent ?? node).join(''); }
  set textContent(text) { this.text = String(text); this.childNodes.length = 0; }
  get valueAsNumber() { return Number(this.value); }
  append(...nodes) {
    for (const node of nodes) {
      if (node instanceof Element && node.localName === '#fragment') {
        this.append(...node.childNodes);
        node.childNodes.length = 0;
      } else {
        if (node instanceof Element) node.parentElement = this;
        this.childNodes.push(node);
      }
    }
  }
  appendChild(node) { this.append(node); return node; }
  prepend(...nodes) { this.childNodes.unshift(...nodes); }
  replaceChildren(...nodes) { this.textContent = ''; this.append(...nodes); }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    if (name === 'class') this.className = String(value);
    if (name === 'id') this.id = String(value);
  }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  matches(selector) {
    if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
    if (selector.startsWith('#')) return this.id === selector.slice(1);
    return this.localName === selector;
  }
  querySelectorAll(selector) {
    const found = [];
    for (const node of this.children) {
      if (node.matches(selector)) found.push(node);
      found.push(...node.querySelectorAll(selector));
    }
    return found;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  getBoundingClientRect() { return {left: 0, top: 0, width: this.clientWidth, height: 235}; }
  getContext() { return context; }
  focus() {}
}

const doc = new Element('html');
doc.head = new Element('head');
doc.body = new Element('body');
doc.append(doc.head, doc.body);
doc.createElement = tag => new Element(tag);
doc.createElementNS = (_, tag) => new Element(tag);
doc.createTextNode = text => String(text);
doc.createDocumentFragment = () => new Element('#fragment');
doc.getElementById = id => doc.querySelector('#' + id);
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
for (const [, tag, id] of html.matchAll(/<(\w+)\b[^>]*?\sid="([^"]+)"/g)) {
  const element = new Element(tag);
  element.id = id;
  doc.body.append(element);
}
const skip = new Element('a');
skip.className = 'skip-link';
doc.body.append(skip);
globalThis.document = doc;
globalThis.window = globalThis;
const events = new EventTarget();
globalThis.addEventListener = events.addEventListener.bind(events);
globalThis.scrollTo = noop;
globalThis.location = {hash: '#/home'};
globalThis.localStorage = {getItem: () => null, setItem: noop};
const observers = new Set();
globalThis.ResizeObserver = class {
  observe() { observers.add(this); }
  disconnect() { observers.delete(this); }
};

// 让动画时钟受测试驱动，也能检查切章时是否遗漏了定时任务。
let nextId = 0;
const pending = new Map();
function schedule(fn, repeat = false) {
  const id = ++nextId;
  pending.set(id, () => {
    if (!repeat) pending.delete(id);
    fn(performance.now());
  });
  return id;
}
globalThis.requestAnimationFrame = fn => schedule(fn);
globalThis.setTimeout = fn => schedule(fn);
globalThis.setInterval = fn => schedule(fn, true);
globalThis.cancelAnimationFrame = globalThis.clearInterval = globalThis.clearTimeout = id => pending.delete(id);

for (const [, src] of html.matchAll(/<script\s+src="([^"]+)"/g)) require(path.join(root, src));
assert.equal(MM.state.chapter, 'home', '首页路由应在全部章节登记后启动');

function slider(container, label, value) {
  const input = container.querySelectorAll('input').find(item => item.getAttribute('aria-label')?.includes(label));
  assert.ok(input, '找不到滑块 ' + label);
  input.value = value;
  input.dispatchEvent(new Event('input'));
  return input;
}

function click(container, label) {
  const button = container.querySelectorAll('button').find(item => item.textContent.includes(label));
  assert.ok(button, '找不到按钮 ' + label);
  button.dispatchEvent(new Event('click'));
}

function toggle(container, label, checked) {
  const field = container.querySelectorAll('label').find(node => node.textContent.includes(label));
  const input = field?.querySelector('input');
  assert.equal(input?.type, 'checkbox', '找不到开关 ' + label);
  input.checked = checked;
  input.dispatchEvent(new Event('change'));
}

function open(id) {
  globalThis.location.hash = '#/' + id;
  events.dispatchEvent(new Event('hashchange'));
  assert.equal(MM.state.chapter, id);
  const content = doc.getElementById('main-content').querySelector('.chapter-content');
  assert.ok(content.querySelectorAll('.codeview').length, '需要真实源码 ' + id);
  assert.ok(content.querySelectorAll('.task').length >= 3, '需要引导练习 ' + id);
  return content;
}

function checkEmbedding() {
  const content = open('embedding');
  const initial = MM.lab.get();
  assert.match(content.querySelector('.embedding-model').textContent, /随机初始化/);
  assert.ok(content.querySelectorAll('a').some(a => a.href === '#/trainlab'));
  function checkRow(id, table) {
    slider(content, '词元编号', id);
    const row = content.querySelectorAll('tr').find(tr => tr.getAttribute('data-selected') === 'true');
    const cells = row.querySelectorAll('td');
    assert.ok(cells.length);
    cells.forEach((cell, j) => {
      const value = Number(cell.title.split(' · ').at(-1));
      assert.ok(Math.abs(value - table.data[id * table.shape[1] + j]) <= 0.0000051, '热力图必须来自对应行');
    });
    assert.ok(Number.isFinite(Number(content.querySelector('.embedding-mark').getAttribute('cx'))));
  }
  checkRow(0, initial.model.model.embed_tokens.weight);
  checkRow(initial.tokenizer.vocabSize - 1, initial.model.model.embed_tokens.weight);
  const ring = content.querySelector('.embedding-mark');
  const marker = [ring.getAttribute('cx'), ring.getAttribute('cy')];
  click(content, '后一组列');
  assert.match(content.querySelector('td').title, /第 9 维/);
  assert.deepEqual([ring.getAttribute('cx'), ring.getAttribute('cy')], marker);
  content.querySelector('.embedding-dot').dispatchEvent(new Event('click'));
  assert.equal(content.querySelectorAll('.embedding-stage')[1].querySelector('strong').textContent, '编号 0');
  click(content, '播放查表');
  const stages = content.querySelectorAll('.embedding-stage');
  assert.equal(stages[0].getAttribute('data-active'), 'true');
  for (const i of [1, 2]) {
    assert.equal(pending.size, 1);
    pending.values().next().value();
    assert.equal(stages[i].getAttribute('data-active'), 'true');
  }
  toggle(content, '模拟共享', false);
  const size = initial.config.vocab_size * initial.config.hidden_size;
  const counts = () => content.querySelector('.embedding-totals').querySelectorAll('strong')
    .map(v => Number(v.textContent.replaceAll(',', '')));
  assert.deepEqual(counts(), [2 * size, 0]);
  toggle(content, '模拟共享', true);
  assert.deepEqual(counts(), [size, size]);

  const text = '我爱数学，数学有趣。';
  const tokenizer = MM.lab.makeBpeSubsetTokenizer(text);
  const entry = MM.lab.createEntry({tokenizer, config: {hidden_size: 16, intermediate_size: 32, num_hidden_layers: 1}});
  const trainer = new MM.engine.Trainer(entry.model, tokenizer.encode(text), {seqLen: 8, batchSize: 1, totalSteps: 1});
  trainer.step();
  entry.trained = true;
  entry.steps = trainer.stepCount;
  MM.lab.set(entry);
  assert.match(content.querySelector('.embedding-model').textContent, /训练了 1 步/);
  const id = tokenizer.encode('数学')[0];
  checkRow(id, entry.model.model.embed_tokens.weight);
  const select = content.querySelector('select');
  const liveCells = () => content.querySelectorAll('td').map(cell => cell.title);
  const live = liveCells();
  select.value = 'random';
  select.dispatchEvent(new Event('change'));
  assert.notDeepEqual(liveCells(), live, '切换到随机对照应真正换一张表');
  select.value = 'trained';
  select.dispatchEvent(new Event('change'));
  assert.deepEqual(liveCells(), live, '切回训练表应恢复同一行');

  // 一个已知的二维子空间，两个方向都放在后几维，可发现误把前两列当成 PCA 的实现。
  const calibration = MM.lab.createEntry({tokenizer: MM.lab.makeCharTokenizer('甲乙丙丁戊'), config: {hidden_size: 16}});
  const table = calibration.model.model.embed_tokens.weight;
  table.data.fill(0);
  for (let i = 0; i < table.shape[0]; i++) {
    table.data[(i + 1) * 16 - 2] = [-3, -1, 1, 3][i % 4];
    table.data[(i + 1) * 16 - 1] = i < 4 ? -1 : 1;
  }
  MM.lab.set(calibration);
  const points = content.querySelectorAll('.embedding-dot');
  assert.equal(points.length, 8);
  const coords = attr => points.map(point => Number(point.getAttribute(attr)));
  const [x, y] = [coords('cx'), coords('cy')];
  assert.ok(Math.abs(x[0] - x[3]) > 1 && Math.abs(y[0] - y[4]) > 1, '主轴可辨别两个有变化的方向');
  assert.ok(Math.abs(x[0] - x[4]) < 0.1 && Math.abs(y[0] - y[3]) < 0.1, '投影应把两条正交主轴分开');
  click(content, '播放查表');
  return content;
}

function checkRmsnorm() {
  const content = open('rmsnorm');
  const readRows = () => content.querySelectorAll('.rmsnorm-bars')
    .map(strip => strip.querySelectorAll('output').map(item => Number(item.textContent)));
  click(content, '八维都取 2');
  const [inputs, normalized, weighted, centered] = readRows();
  assert.deepEqual(inputs, Array(8).fill(2));
  assert.deepEqual(normalized, Array(8).fill(1));
  assert.deepEqual(weighted, normalized);
  assert.deepEqual(centered, Array(8).fill(0), '相同的八个数经过 LayerNorm 应全为零');
  slider(content, '输入第 1 维', 0);
  const expected = 2 / Math.sqrt(7 * 4 / 8 + 1e-6);
  assert.ok(Math.abs(readRows()[1][1] - expected) < 0.005, '改一维输入会改变其他七维共用的除数');
  click(content, '编辑权重');
  slider(content, '权重第 2 维', -1);
  const [, beforeWeight, afterWeight] = readRows();
  assert.equal(afterWeight[1], -beforeWeight[1]);
  assert.deepEqual(afterWeight.slice(2), beforeWeight.slice(2));
  click(content, '微弱输入');
  slider(content, '稳定项 ε', 0); // 滑块采用十进制指数，最右端是 ε = 1。
  assert.ok(Math.abs(readRows()[1][0] + 0.01) < 0.0001);
  click(content, '模型出口');
  assert.match(content.querySelector('.codeview').textContent, /self\.norm\(hidden_states\)/);
}

function checkRope() {
  const content = open('rope');
  const score = selector => Number(content.querySelector(selector).textContent);
  const distance = 31, dim = 24, base = 10000;
  slider(content, 'head_dim', dim);
  slider(content, 'rope_theta', base);
  slider(content, '相对距离', distance);
  function checkScore(freqs, phase = 0) {
    const expected = freqs.reduce((sum, f) => sum + Math.cos(distance * f - phase), 0) / freqs.length;
    for (const css of ['.rope-score-before', '.rope-score-after']) {
      assert.ok(Math.abs(score(css) - expected) < 0.00006, '点积应与独立的相对角度计算吻合');
    }
  }
  const raw = MM.engine.precomputeFreqsCis(dim, 1, base).freqs;
  checkScore(raw);
  slider(content, '共同平移', 199);
  checkScore(raw);
  slider(content, '观察的坐标对', 4);
  assert.match(content.querySelector('.rope-pair-name').textContent, /4 与 16/);
  toggle(content, '启用长上下文缩放', true);
  slider(content, 'factor', 8);
  slider(content, 'original_max', 512);
  slider(content, 'beta_fast', 8);
  slider(content, 'beta_slow', 2);
  const scaled = MM.engine.precomputeFreqsCis(dim, 513, base, {
    original_max_position_embeddings: 512, factor: 8, beta_fast: 8, beta_slow: 2
  }).freqs;
  checkScore(scaled);
  const curves = () => content.querySelector('.rope-frequency').querySelectorAll('polyline').map(line => line.getAttribute('points'));
  const [adjusted, original] = curves();
  assert.ok(original && adjusted !== original, '启用 YaRN 后原频率与调整后的频率都应可见');
  slider(content, 'original_max', 32768);
  assert.equal(curves()[0], curves()[1], '原始长度覆盖整张表时，两条频率线重合');
  checkScore(raw);
  const orientation = content.querySelector('select');
  orientation.value = 'quarter';
  orientation.dispatchEvent(new Event('change'));
  checkScore(raw, Math.PI / 2);
  slider(content, '观察的坐标对', 0);
  slider(content, '词元位置', 0);
  assert.equal(content.querySelector('.rope-clock-info').querySelector('strong').textContent, '0.0°');
  click(content, '播放旋转');
  assert.equal(pending.size, 1);
  pending.values().next().value();
  const position = content.querySelectorAll('input').find(input => input.getAttribute('aria-label') === '词元位置 m');
  assert.equal(Number(position.value), 1);
  assert.equal(content.querySelector('.rope-clock-info').querySelector('strong').textContent, '57.3°', '最快时钟每步转一弧度');
}

const detached = checkEmbedding();
checkRmsnorm();
assert.equal(pending.size, 0, '离开嵌入章节应取消查表动画');
const oldModelText = detached.querySelector('.embedding-model').textContent;
MM.lab.set(null);
assert.equal(detached.querySelector('.embedding-model')?.textContent, oldModelText, '离开章节应取消模型订阅');
checkRope();
open('embedding'); // 正在播放时离开，不应带着定时器去下一章。
assert.equal(pending.size, 0, '离开旋转位置编码章节应停止计时器');
open('rmsnorm');
assert.equal(observers.size, 0, '离开图表应释放尺寸监听器');
open('rope');
for (const id of ['embedding', 'rmsnorm', 'rope']) assert.equal(doc.head.querySelectorAll('#style-' + id).length, 1);
MM.chapters.find(chapter => chapter.id === 'rope').destroy();
assert.equal(observers.size, 0);
console.log('p3a 通过：真实权重查表、训练模型切换、PCA、共享参数量、RMSNorm、LayerNorm、RoPE 相对距离、YaRN 和切章清理。');
