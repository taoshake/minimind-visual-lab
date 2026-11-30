// 在最小浏览器环境中打开训练流水线与术语表，验证实页交互、源码行号和关键数值。
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const lab = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(lab, 'index.html'), 'utf8');
const noop = () => {};
const drawing = new Proxy({measureText: s => ({width: String(s).length * 7})}, {
  get: (object, key) => object[key] ?? noop
});
const dataKey = name => name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());

// 用字符串表示文本节点；保留页面读取的节点顺序、属性与真实的 input/change 回调。
class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.childNodes = [];
    this.className = '';
    this.dataset = {};
    this.style = {setProperty(name, value) { this[name] = value; }};
    this.attrs = new Map();
    this.events = new Map();
    const classes = () => this.className.split(/\s+/).filter(Boolean);
    this.classList = {
      contains: name => classes().includes(name),
      add: (...names) => { this.className = [...new Set(classes().concat(names))].join(' '); },
      remove: (...names) => { this.className = classes().filter(name => !names.includes(name)).join(' '); },
      toggle: (name, enabled = !this.classList.contains(name)) => {
        this.classList[enabled ? 'add' : 'remove'](name);
        return enabled;
      }
    };
  }
  get children() { return this.childNodes.filter(n => n instanceof Element); }
  get firstElementChild() { return this.children[0] ?? null; }
  get lastElementChild() { return this.children.at(-1) ?? null; }
  get textContent() { return this.childNodes.map(n => n.textContent ?? n).join(''); }
  set textContent(value) { this.replaceChildren(String(value ?? '')); }
  get value() {
    if (this.formValue !== undefined) return this.formValue;
    if (this.tagName === 'SELECT') return this.firstElementChild?.value ?? '';
    if (this.tagName === 'OPTION' || this.tagName === 'OUTPUT') return this.textContent;
    return '';
  }
  set value(value) {
    this.formValue = String(value);
    if (this.tagName === 'OUTPUT') this.textContent = this.formValue;
  }
  get valueAsNumber() { return Number(this.value); }
  append(...nodes) {
    for (const node of nodes) {
      if (node?.tagName === '#FRAGMENT') {
        this.append(...node.childNodes);
        node.childNodes = [];
      } else {
        if (node instanceof Element) { node.remove(); node.parentElement = this; }
        this.childNodes.push(node);
      }
    }
  }
  appendChild(node) { this.append(node); return node; }
  prepend(...nodes) { this.replaceChildren(...nodes, ...this.childNodes); }
  remove() {
    if (this.parentElement) {
      const siblings = this.parentElement.childNodes;
      siblings.splice(siblings.indexOf(this), 1);
      this.parentElement = null;
    }
  }
  replaceChildren(...nodes) {
    this.children.forEach(n => { n.parentElement = null; });
    this.childNodes = [];
    this.append(...nodes);
  }
  setAttribute(name, value) {
    if (name.startsWith('data-')) this.dataset[dataKey(name)] = String(value);
    else if (name === 'class') this.className = String(value);
    else if (name === 'id') this.id = String(value);
    else this.attrs.set(name, String(value));
  }
  getAttribute(name) {
    if (name.startsWith('data-')) return this.dataset[dataKey(name)] ?? null;
    if (name === 'class') return this.className;
    return this.attrs.get(name) ?? this[name] ?? null;
  }
  matches(selector) {
    if (selector.startsWith('#')) return this.id === selector.slice(1);
    if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
    const attr = /^(\w*)\[([\w-]+)(?:="([^"]*)")?\]$/.exec(selector);
    if (attr) return (!attr[1] || this.tagName === attr[1].toUpperCase()) &&
      (attr[3] === undefined ? this.getAttribute(attr[2]) !== null : this.getAttribute(attr[2]) === attr[3]);
    return this.tagName === selector.toUpperCase();
  }
  *descendants() { for (const node of this.children) { yield node; yield* node.descendants(); } }
  querySelectorAll(selector) { return [...this.descendants()].filter(n => n.matches(selector)); }
  querySelector(selector) { for (const n of this.descendants()) if (n.matches(selector)) return n; return null; }
  addEventListener(type, fn) {
    if (!this.events.has(type)) this.events.set(type, []);
    this.events.get(type).push(fn);
  }
  fire(type) {
    const event = {type, target: this, currentTarget: this, preventDefault: noop};
    for (const fn of this.events.get(type) || []) fn.call(this, event);
  }
  click() { this.fire('click'); }
  focus() {}
  getContext() { return drawing; }
  getBoundingClientRect() { return {width: 560, height: 220, left: 0, top: 0}; }
}

const doc = new Element('html');
doc.head = new Element('head');
doc.body = new Element('body');
doc.append(doc.head, doc.body);
doc.createElement = tag => new Element(tag);
doc.createElementNS = (_, tag) => new Element(tag);
doc.createTextNode = String;
doc.createDocumentFragment = () => new Element('#fragment');
doc.getElementById = id => doc.querySelector('#' + id);
for (const [, tag, id] of html.matchAll(/<(\w+)\b[^<>]*?\sid="([^"]+)"/g)) {
  const node = new Element(tag);
  node.id = id;
  doc.body.append(node);
}
const skipLink = new Element('a');
skipLink.className = 'skip-link';
doc.body.append(skipLink);
const browser = new Element('window'), observers = new Set();
Object.assign(globalThis, {
  window: globalThis, document: doc, location: {hash: '#/pipeline'},
  scrollTo: noop, addEventListener: browser.addEventListener.bind(browser),
  localStorage: {getItem: () => null, setItem: noop},
  ResizeObserver: class {
    observe() { observers.add(this); }
    disconnect() { observers.delete(this); }
  }
});

for (const [, src] of html.matchAll(/<script\s+src="([^"]+)"/g)) {
  vm.runInThisContext(fs.readFileSync(path.join(lab, src), 'utf8'), {filename: src});
}
const root = doc.getElementById('main-content');

function find(selector, container = root) {
  const node = container.querySelector(selector);
  assert.ok(node, '页面缺少 ' + selector);
  return node;
}
function change(input, value) {
  assert.ok(!input.disabled, '控件应可用');
  if (input.type === 'checkbox') input.checked = value;
  else input.value = String(value);
  input.fire(input.tagName === 'SELECT' || input.type === 'checkbox' ? 'change' : 'input');
}
const control = key => find('[data-control="' + key + '"]');
const edit = (key, value) => change(control(key), value);
const result = key => Number(find('[data-result="' + key + '"]').textContent.replaceAll(',', ''));
function near(actual, expected, label, tolerance = 0.0011) {
  assert.ok(Math.abs(actual - expected) < tolerance, label + '，实际 ' + actual + '，预期 ' + expected);
}
function route(id) {
  location.hash = '#/' + id;
  browser.fire('hashchange');
  assert.equal(MM.state.chapter, id);
}
function tab(stage) {
  const button = find('[data-stage="' + stage + '"]');
  button.click();
  assert.equal(button.getAttribute('aria-selected'), 'true');
}
function chips(key) {
  return root.querySelectorAll('[data-label]').map(n => Number(n.dataset[key]));
}

// 对照本地 Python 原文；源码窗即使折叠，也要能打开并显示准确的行号。
function checkSources(...requiredPaths) {
  for (const detail of root.querySelectorAll('details')) {
    detail.open = true;
    detail.fire('toggle');
  }
  const files = new Set();
  for (const view of root.querySelectorAll('.codeview')) {
    const filename = find('strong', find('.code-head', view)).textContent;
    files.add(filename);
    const rawFile = path.join(lab, '..', filename);
    const lines = fs.existsSync(rawFile)
      ? fs.readFileSync(rawFile, 'utf8').split(/\r?\n/)
      : globalThis.MM_DATA.sources[filename].lines;
    const marked = view.querySelectorAll('.marked');
    assert.ok(marked.length > 0, '源码应有重点行 ' + filename);
    for (const row of marked) {
      const number = Number(find('.line-number', row).textContent);
      assert.equal(find('code', row).textContent, lines[number - 1], filename + ' 第 ' + number + ' 行');
    }
  }
  for (const filename of requiredPaths) assert.ok(files.has(filename), '缺少对应源码 ' + filename);
}

function testPretrain() {
  tab('pretrain');
  edit('text', '我爱数学');
  edit('length', 8);
  assert.deepEqual(chips('id'), [1,463,2043,2977,2,0,0,0]);
  assert.deepEqual(chips('label'), [1,463,2043,2977,2,-100,-100,-100]);
  assert.equal(result('valid'), 4, '第一格没有上一格可用于预测');
  edit('length', 3);
  assert.deepEqual(chips('id'), [1,463,2], '截断时保留结尾标记');
  edit('text', '');
  assert.deepEqual(chips('label'), [1,2,-100]);
  checkSources('dataset/lm_dataset.py', 'model/model_minimind.py');
}

function testSft() {
  tab('sft');
  edit('user', '我爱什么？');
  edit('assistant', '数学');
  edit('length', 96);
  const enc = MM.tokenizer.encode;
  const prefix = '<|im_start|>user\n我爱什么？<|im_end|>\n<|im_start|>assistant\n';
  const stop = '<|im_end|>\n';
  const expectedIds = enc(prefix + '数学' + stop);
  assert.deepEqual(chips('id'), [...expectedIds, ...Array(96 - expectedIds.length).fill(0)]);
  const expected = Array(96).fill(-100);
  for (let i = enc(prefix).length; i < expectedIds.length; i++) expected[i] = expectedIds[i];
  assert.deepEqual(chips('label'), expected, '助手正文、结束符和换行必须全部计分');
  edit('think', true);
  assert.deepEqual(chips('label').filter(x => x !== -100), enc('<think>\n\n</think>\n\n数学' + stop));
  edit('think', false);
  edit('multiturn', true);
  assert.deepEqual(chips('label').filter(x => x !== -100), enc('数学' + stop).concat(enc('三十分钟。' + stop)));
  edit('length', expectedIds.length - 1);
  assert.deepEqual(chips('label'), expected.slice(0, expectedIds.length - 1), '截断至结束符，仍保留已有回复标签');
  edit('length', 4);
  assert.equal(result('valid'), 0, '截到用户提问时整段无监督目标');
  checkSources('dataset/lm_dataset.py', 'trainer/train_full_sft.py');
}

function testLora() {
  tab('lora');
  assert.equal(Number(control('rank').value), 16);
  assert.equal(result('trainable'), 393216);
  edit('rank', 4);
  assert.equal(result('trainable'), 8 * 2 * (768 + 768) * 4);
  assert.equal(result('full'), MM.engine.countParams(new MM.engine.MiniMindConfig()).total);
  assert.equal(result('scale'), 1);
  edit('lora-alpha', 8);
  assert.equal(result('scale'), 2);
  function matrixSlices() {
    return root.querySelectorAll('.pipeline-cells').map(matrix =>
      matrix.querySelectorAll('span').map(cell => Number(cell.textContent)));
  }
  const [weight, initialDelta, initialMerged] = matrixSlices();
  assert.ok(initialDelta.every(x => x === 0), 'B 全零时支路没有输出');
  assert.deepEqual(initialMerged, weight, '初始化的适配器应原样保留权重');
  edit('lora-update', true);
  const [, delta, merged] = matrixSlices();
  assert.ok(delta.some(x => x !== 0));
  merged.forEach((v,i) => near(v, weight[i] + delta[i], '合并矩阵的格子', 0.011));
  checkSources('model/model_lora.py', 'trainer/train_lora.py');
}

function testDpo() {
  tab('dpo');
  assert.equal(Number(control('beta').value), 0.15);
  edit('policy', 1);
  edit('reference', 1);
  near(result('loss'), Math.log(2), '偏好与参考相同');
  edit('beta', 0.5);
  for (const policy of [-2, 3]) {
    edit('policy', policy);
    near(result('loss'), Math.log1p(Math.exp(-0.5 * (policy - 1))), '单对回答的 DPO 损失');
  }
  checkSources('trainer/train_dpo.py');
}

function testRl() {
  tab('rl');
  const rewards = [0, 0, 0, 0, 0, 3];
  rewards.forEach((r, i) => edit('reward-' + i, r));
  const mean = 0.5, populationStd = Math.sqrt(1.25);
  rewards.forEach((r, i) => near(result('adv-' + i), (r - mean) / (populationStd + 1e-4), '组内优势 ' + i));
  edit('reward-5', 0);
  rewards.forEach((_, i) => assert.equal(result('adv-' + i), 0, '全部同分时优势为零'));
  assert.equal(Number(control('epsilon').value), 0.2);
  edit('epsilon', 0.1);
  for (const advantage of [-1, 1]) {
    edit('advantage', advantage);
    for (const ratio of [0.6, 1.4]) {
      edit('ratio', ratio);
      const clipped = Math.min(1.1, Math.max(0.9, ratio));
      near(result('objective'), Math.min(advantage * ratio, advantage * clipped), '正负优势的裁剪方向');
    }
  }
  for (const gap of [-1, 0, 1]) {
    edit('kl-gap', gap);
    near(result('kl'), Math.exp(gap) - gap - 1, 'KL 惩罚');
  }
  checkSources('trainer/train_grpo.py', 'trainer/train_ppo.py');
}

function testDistill() {
  tab('distill');
  assert.equal(Number(control('temperature').value), 1.5);
  assert.equal(Number(control('alpha').value), 0.5);
  function probabilities() {
    return root.querySelectorAll('.pipeline-prob').map(row =>
      row.querySelectorAll('.pipeline-bars').map(bar => Number.parseFloat(bar.textContent) / 100));
  }
  edit('temperature', 1);
  const hard = result('ce'), cold = probabilities();
  assert.ok(cold.length > 1);
  near(hard, -Math.log(cold[0][1]), '交叉熵来自原温度的正确词元概率', 0.006);
  edit('temperature', 2);
  assert.equal(result('ce'), hard, '蒸馏温度不应改变硬标签的损失');
  const hot = probabilities();
  for (const axis of [0,1]) {
    const softened = cold.map(row => Math.sqrt(row[axis]));
    const sum = softened.reduce((a,b) => a + b);
    hot.forEach((row,i) => near(row[axis], softened[i] / sum, '升温后的分布', 0.003));
  }
  // 柱条只显示到 0.1%，由显示值反算 KL 时留出相应的舍入误差。
  const kl = hot.reduce((sum, [teacher, student]) => sum + teacher * Math.log(teacher / student), 0);
  near(result('kl'), kl, 'KL 的方向是教师到学生', 0.004);
  near(result('soft'), 4 * result('kl'), '温度平方缩放', 0.003);
  for (const alpha of [0, 0.35, 1]) {
    edit('alpha', alpha);
    near(result('mixed'), alpha * hard + (1 - alpha) * result('soft'), '硬标签与蒸馏的混合');
  }
  edit('student', 'match');
  near(result('soft'), 0, '师生分布重合时蒸馏损失为零');
  checkSources('trainer/train_distillation.py');
}

function testGlossary() {
  route('glossary');
  const search = find('#glossary-search');
  const entries = () => root.querySelectorAll('.glossary-entry').filter(n => !n.hidden);
  const count = entries().length;
  assert.ok(count >= 40, '应有至少四十个指向章节的词条');
  const routes = new Set(MM.chapters.map(ch => '#/' + ch.id));
  for (const entry of entries()) {
    const links = entry.querySelectorAll('a');
    assert.ok(links.length && links.every(a => routes.has(a.href)), '每个词条应能直达对应章节');
    assert.match(find('small', entry).textContent, /[A-Za-z]/, '词条应给出英文名称');
    assert.ok(find('p', entry).textContent.length > 0, '每个词条都应有解释');
  }
  change(search, 'gQa');
  assert.ok(entries().length && entries().length < count, '按缩写检索，忽略大小写');
  assert.ok(entries().some(n => n.querySelectorAll('a').some(a => a.href === '#/attention')));
  change(search, '注意力');
  assert.ok(entries().length > 0 && entries().length < count, '按中文检索');
  change(search, '找不到的术语987xyz');
  assert.equal(entries().length, 0);
  change(search, '');
  assert.equal(entries().length, count);
  find('#glossary-shapes-tab').click();
  function dims(key) {
    const row = find('[data-tensor="' + key + '"]');
    return JSON.parse(find('.glossary-dims', row).textContent);
  }
  assert.deepEqual(dims('q'), [1,5,8,96]);
  assert.deepEqual(dims('cache'), [1,5,4,96]);
  assert.deepEqual(dims('scores'), [1,8,5,5]);
  assert.deepEqual(dims('logits'), [1,5,6400]);
  assert.deepEqual(dims('wordtable'), [6400,768]);
  change(find('[aria-label="批大小 B"]'), 2);
  change(find('[aria-label="序列长度 T"]'), 8);
  assert.deepEqual(dims('scores'), [2,8,8,8]);
  const cacheSwitch = root.querySelectorAll('input').find(n => n.type === 'checkbox' &&
    n.parentElement?.textContent.includes('缓存'));
  assert.ok(cacheSwitch, '需要已有缓存时的续写切换');
  change(cacheSwitch, true);
  assert.deepEqual(dims('cache'), [2,9,4,96]);
  assert.deepEqual(dims('scores'), [2,8,1,9]);
  assert.deepEqual(dims('logits'), [2,1,6400]);
  assert.deepEqual(dims('wordtable'), [6400,768], '权重形状不随输入长度、缓存模式和批大小改变');
  find('button', find('[data-tensor="cache"]')).click();
  assert.match(find('.glossary-src').textContent, /123/, '形状行应能跳到缓存的源码');
  checkSources('model/model_minimind.py');
}

assert.equal(MM.state.chapter, 'pipeline', '离线入口直接打开训练流水线');
assert.equal(root.querySelectorAll('[role="tab"]').length, 6);
assert.ok(root.querySelectorAll('.task').length >= 3);
for (const script of ['train_pretrain','train_full_sft','train_lora','train_dpo','train_ppo','train_grpo','train_distillation']) {
  assert.ok(root.textContent.includes('python ' + script + '.py'), '命令速查应收录 ' + script);
}
for (const run of [testPretrain, testSft, testLora, testDpo, testRl, testDistill]) run();
testGlossary();
// 经真实路由重进两章，触发每章的 destroy，并检查没有重复样式或残留图表监听器。
route('pipeline');
route('glossary');
assert.equal(doc.head.querySelectorAll('#style-pipeline').length, 1);
assert.equal(doc.head.querySelectorAll('#style-glossary').length, 1);
MM.chapters.find(ch => ch.id === 'glossary').destroy();
assert.equal(observers.size, 0, '离开实验应释放图表监听器');
console.log('p5 冒烟测试通过。已核验六个训练阶段、术语搜索与章节链接、缓存形状变化和真实源码行号。');
