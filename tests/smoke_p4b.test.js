// 在离线入口的真实脚本顺序下，模拟操作前向传播和采样两章。运行：node visual_lab/tests/smoke_p4b.test.js
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const noop = () => {};
const observers = new Set();
const pending = new Map();
let ticket = 0;

function schedule(callback) {
  pending.set(++ticket, callback);
  return ticket;
}

function settle() {
  for (let round = 0; pending.size; round++) {
    assert.ok(round < 2000, '后台绘制或计算应当完成');
    for (const [id, callback] of [...pending]) {
      if (pending.delete(id)) callback(performance.now());
    }
  }
}

class Element {
  constructor(tag, text = '') {
    this.tagName = tag.toUpperCase();
    this.className = '';
    this.attributes = new Map();
    this.dataset = {};
    this.childNodes = [];
    this.listeners = new Map();
    this.ownText = text;
    this.parentNode = null;
    this.style = { setProperty(key, value) { this[key] = value; } };
    this.classList = {
      contains: name => this.className.split(/\s+/).includes(name),
      add: (...names) => { this.className = [...new Set([...this.className.split(/\s+/), ...names])].filter(Boolean).join(' '); },
      remove: (...names) => { this.className = this.className.split(/\s+/).filter(n => !names.includes(n)).join(' '); },
      toggle: (name, force = !this.classList.contains(name)) => {
        this.classList[force ? 'add' : 'remove'](name);
        return force;
      }
    };
  }
  get children() { return this.childNodes.filter(child => child.tagName !== '#TEXT'); }
  get firstChild() { return this.childNodes[0] || null; }
  get parentElement() { return this.parentNode; }
  get textContent() { return this.ownText + this.childNodes.map(n => n.textContent).join(''); }
  set textContent(text) { this.replaceChildren(); this.ownText = String(text ?? ''); }
  set value(v) { this.inputValue = String(v); }
  get value() { return this.inputValue ?? (this.tagName === 'SELECT' ? this.children[0]?.value : '') ?? ''; }
  get valueAsNumber() { return Number(this.value); }
  setAttribute(key, value) {
    this.attributes.set(key, String(value));
    if (key === 'class') this.className = String(value);
    if (key === 'id') this.id = String(value);
  }
  getAttribute(key) { return this.attributes.get(key) ?? null; }
  append(...items) {
    for (const item of items) {
      const child = item instanceof Element ? item : new Element('#text', String(item));
      if (child.tagName === '#FRAGMENT') {
        this.append(...child.childNodes);
      } else {
        child.remove();
        this.childNodes.push(child);
        child.parentNode = this;
      }
    }
  }
  appendChild(child) { this.append(child); return child; }
  prepend(child) { this.append(child); this.childNodes.unshift(this.childNodes.pop()); }
  remove() {
    if (this.parentNode) this.parentNode.childNodes.splice(this.parentNode.childNodes.indexOf(this), 1);
    this.parentNode = null;
  }
  replaceChildren(...items) {
    this.childNodes.forEach(child => { child.parentNode = null; });
    this.childNodes = [];
    this.ownText = '';
    this.append(...items);
  }
  matches(selector) {
    if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
    if (selector.startsWith('#')) return this.id === selector.slice(1);
    return this.tagName === selector.toUpperCase();
  }
  *descendants() {
    for (const child of this.children) { yield child; yield* child.descendants(); }
  }
  querySelector(selector) { return [...this.descendants()].find(child => child.matches(selector)) ?? null; }
  querySelectorAll(selector) { return [...this.descendants()].filter(child => child.matches(selector)); }
  addEventListener(type, cb) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(cb);
  }
  fire(type, drain = true) {
    assert.ok(!this.disabled, '该控件当前禁用');
    const event = { type, target: this, preventDefault: noop };
    for (let node = this; node; node = node.parentNode) {
      event.currentTarget = node;
      node.listeners.get(type)?.forEach(cb => cb.call(node, event));
    }
    if (drain) settle();
  }
  focus() {}
  getContext() {
    return new Proxy({ measureText: t => ({ width: String(t).length * 8 }) }, {
      get: (obj, key) => obj[key] ?? noop
    });
  }
}

const document = new Element('html');
document.head = new Element('head');
document.body = new Element('body');
document.append(document.head, document.body);
document.createElement = tag => new Element(tag);
document.createElementNS = (_, tag) => new Element(tag);
document.createDocumentFragment = () => new Element('#fragment');
document.createTextNode = text => new Element('#text', text);
document.getElementById = id => document.querySelector('#' + id);
const browserEvents = new Element('window');
Object.assign(globalThis, {
  document, window: globalThis, location: { hash: '#/home' }, scrollTo: noop,
  addEventListener: browserEvents.addEventListener.bind(browserEvents),
  localStorage: { getItem: () => null, setItem: noop },
  setTimeout: schedule, clearTimeout: id => pending.delete(id),
  requestAnimationFrame: schedule, cancelAnimationFrame: id => pending.delete(id),
  ResizeObserver: class {
    observe() { observers.add(this); }
    disconnect() { observers.delete(this); }
  }
});

const root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
// 路由只需要外壳上的具名节点和跳转链接；章节内容由被测脚本自行构建。
for (const [, tag, id] of html.matchAll(/<(\w+)\b[^<>]*?\sid="([^"]+)"/g)) {
  const node = document.createElement(tag);
  node.id = id;
  document.body.append(node);
}
const skip = document.createElement('a');
skip.className = 'skip-link';
document.body.append(skip);
const forwardRuns = [], explanations = [], barCharts = [];
let subscriptions = 0;
function observeLab() {
  const lab = MM.lab;
  const subscribe = lab.onChange;
  lab.onChange = cb => {
    const cancel = subscribe(cb);
    subscriptions++;
    return () => { subscriptions--; cancel(); };
  };
  // 包装真实引擎，不替换计算；记录界面用到的输入、输出和图表数据用于断言。
  const engine = MM.engine;
  const forward = engine.MiniMindForCausalLM.prototype.forwardSteps;
  engine.MiniMindForCausalLM.prototype.forwardSteps = function* (ids, opts = {}) {
    const result = yield* forward.call(this, ids, opts);
    forwardRuns.push({ model: this, ids, opts, result });
    return result;
  };
  const explain = engine.explainSteps;
  engine.explainSteps = (logits, opts = {}) => {
    const result = explain(logits, opts);
    explanations.push({ logits: Array.from(logits.data ?? logits), opts, result });
    return result;
  };
  const bar = MM.charts.bar;
  MM.charts.bar = (data, opts) => {
    const chart = bar(data, opts);
    const update = chart.update;
    barCharts.push(Array.from(data));
    chart.update = (values, ...args) => {
      barCharts.push(Array.from(values));
      return update(values, ...args);
    };
    return chart;
  };
}
for (const [, src] of html.matchAll(/<script\s+src="([^"]+)"\s*>/g)) {
  const filename = path.join(root, src);
  vm.runInThisContext(fs.readFileSync(filename, 'utf8'), { filename });
  if (src === 'js/core/lab.js') observeLab();
}

const content = () => document.getElementById('main-content');
function openChapter(id) {
  location.hash = '#/' + id;
  browserEvents.fire('hashchange');
  assert.equal(MM.state.chapter, id);
}

function control(tag, condition, description) {
  const node = content().querySelectorAll(tag).find(condition);
  assert.ok(node, '找不到' + description);
  return node;
}
function button(label) {
  return control('button', n => n.textContent.includes(label), label);
}
function selectField(label) {
  return control('select', n => n.parentElement.textContent.includes(label), label);
}
function slider(label) {
  return control('input', n => n.type === 'range' && n.getAttribute('aria-label')?.includes(label), label);
}
function change(node, value, type = 'input') {
  node.value = value;
  node.fire(type);
}
function ensureStructure(id, next) {
  assert.equal(subscriptions, 1, '本章应订阅当前实验模型');
  assert.equal(document.head.querySelectorAll('#style-' + id).length, 1);
  assert.ok(content().querySelectorAll('.code-row').length > 0, '真实源码可以打开');
  assert.ok(content().querySelectorAll('.task').length >= 3, '至少三道实验任务');
  const links = content().querySelectorAll('a').map(a => a.href);
  for (const chapter of ['trainlab', next]) assert.ok(links.includes('#/' + chapter));
}

function trainedEntry() {
  const text = '我爱数学，你好世界。山间春风，天空晴朗。';
  const tokenizer = MM.lab.makeBpeSubsetTokenizer(text);
  const entry = MM.lab.createEntry({ tokenizer, seed: 17, config: {
    hidden_size: 16, intermediate_size: 32, num_hidden_layers: 2,
    num_attention_heads: 2, num_key_value_heads: 1, use_moe: true, num_experts: 2
  } });
  const trainer = new MM.engine.Trainer(entry.model, tokenizer.encode(text), { seqLen: 4, batchSize: 1, totalSteps: 1 });
  trainer.step(1);
  return { ...entry, trained: true, steps: trainer.stepCount, label: '冒烟测试小模型' };
}

const shared = MM.lab.get();
const trained = trainedEntry();
Math.random = MM.engine.seededRng(321); // 让直方图和“随机打分”的操作可复现。

function checkRanks(entry, baseline, active = baseline) {
  const size = entry.tokenizer.vocabSize;
  const previous = MM.math.softmax(baseline.result.logits.data.subarray(-size));
  const current = MM.math.softmax(active.result.logits.data.subarray(-size));
  const ids = Array.from(current.keys()).sort((a, b) => current[b] - current[a]).slice(0, 10);
  const rows = content().querySelectorAll('.forward-rank').filter(row => row.querySelector('strong'));
  assert.equal(rows.length, ids.length);
  rows.forEach((row, rank) => {
    const id = ids[rank];
    assert.match(row.querySelector('strong').title, new RegExp('编号 ' + id + '$'));
    const numbers = row.querySelectorAll('small').map(cell => parseFloat(cell.textContent));
    assert.ok(Math.abs(numbers[0] - 100 * previous[id]) < 0.001, '完整模型概率与引擎输出一致');
    if (baseline !== active) assert.ok(Math.abs(numbers[1] - 100 * current[id]) < 0.001, '消融概率与引擎输出一致');
  });
}

openChapter('forward');
ensureStructure('forward', 'sampling');
assert.equal(forwardRuns.at(-1).model, shared.model, '默认展示共享实验模型');
MM.lab.set(trained);
settle();
assert.equal(forwardRuns.at(-1).model, trained.model, '训练后的模型应替换随机模型');
assert.match(content().textContent, /1\s*步/);
const prompt = control('input', n => n.getAttribute('aria-label') === '输入文本', '前向输入框');
change(prompt, '我爱数学');
const complete = forwardRuns.at(-1);
assert.equal(complete.result.trace.layers.length, trained.config.num_hidden_layers);
checkRanks(trained, complete);
assert.ok(content().textContent.includes('6400'), '形状对照包含 MiniMind-3 的 6400 项词表');
assert.equal(content().querySelectorAll('.forward-attn-card').filter(card => card.querySelector('canvas')).length, 2);
const firstToken = content().querySelector('.forward-chip');
firstToken.fire('click');
assert.equal(firstToken.getAttribute('aria-pressed'), 'true');
change(selectField('注意力头'), 1, 'change');
assert.ok(content().querySelectorAll('.forward-attn-card').every(card => card.querySelector('h3').textContent.includes('第 2 个头')));
change(slider('通道'), 2);
assert.match(content().querySelector('.forward-svg').getAttribute('aria-label'), /第1层/);
for (const kind of ['skipAttention', 'skipFFN', 'skipLayer']) {
  change(selectField('消融方式'), kind, 'change');
  const run = forwardRuns.at(-1);
  assert.equal(run.opts.ablate[kind], 0);
  const layer = run.result.trace.layers[0];
  if (kind !== 'skipFFN') assert.equal(layer.attention, null);
  if (kind !== 'skipAttention') assert.equal(layer.ffn, null);
  assert.notDeepEqual(run.result.logits.data, complete.result.logits.data);
  checkRanks(trained, complete, run);
}
change(selectField('观察哪一层'), '1', 'change');
assert.equal(forwardRuns.at(-1).opts.ablate.skipLayer, 1);
change(slider('通道'), 1);
change(prompt, '');
assert.equal(content().querySelectorAll('.forward-chip').length, 0);
assert.equal(content().querySelector('.forward-results').hidden, true);
change(prompt, '我爱数学');
change(selectField('模型来源'), 'random', 'change');
assert.notEqual(forwardRuns.at(-1).model, trained.model);
assert.equal(MM.lab.get(), trained, '随机对照不能覆盖共享的训练结果');
console.log('通过 前向传播、三种消融、形状对照和模型切换');

openChapter('sampling');
ensureStructure('sampling', 'trainlab');
button('20 个手调候选').fire('click');
change(selectField('选择词元'), 7, 'change');
change(slider('原始分数'), -2);
assert.equal(explanations.at(-1).logits[7], -2);
change(slider('温度'), 0.5);
const lowTemp = explanations.at(-1);
assert.equal(lowTemp.logits.length, 20);
assert.equal(lowTemp.opts.temperature, 0.5);
assert.ok(Math.max(...lowTemp.result.temperature) > Math.max(...lowTemp.result.raw));
change(slider('重复惩罚'), 2);
change(slider('累计概率'), 0.6);
const pipeline = explanations.at(-1);
assert.equal(pipeline.opts.repetitionPenalty, 2);
assert.equal(pipeline.opts.topP, 0.6);
const stages = content().querySelectorAll('.sampling-stage');
assert.deepEqual(stages.map(node => node.textContent), ['原始','温度','重复惩罚','前 K 名','累计截断','归一化','选出词元']);
const t = pipeline.result;
// 第 4、5 栏采用截断前的分母保留剩余概率，第 6 栏才将总和重新分到 100%。
const remaining = mask => t.repetitionPenalty.reduce((s, p, i) => s + (mask[i] > 0 ? p : 0), 0);
const expectedMass = [1, 1, 1, remaining(t.topK), remaining(t.topP), 1];
for (let i = 0; i < expectedMass.length; i++) {
  stages[i].fire('click');
  const stat = content().querySelector('.sampling-stat').textContent;
  const percent = Number(stat.match(/([\d.]+)%/)[1]);
  assert.ok(Math.abs(100 * expectedMass[i] - percent) < 0.051, '第 ' + (i+1) + ' 阶段的总量');
}
change(slider('候选上限'), 1);
const top = explanations.at(-1).result;
assert.ok(top.topK.filter(x => x > 0).length < 20);
button('抽 100 次').fire('click');
assert.ok(barCharts.some(values => values.reduce((a, b) => a + b, 0) === 100), '直方图应正好记录 100 次抽样');
button('随机打分').fire('click');
assert.notDeepEqual(explanations.at(-1).logits, lowTemp.logits);
console.log('通过 20 项分数、温度、候选截断与 100 次抽样');

button('实验室模型续写').fire('click');
change(content().querySelector('.sampling-prompt'), '我爱数学'.repeat(trained.config.max_position_embeddings));
assert.equal(button('生成下一个词元').disabled, true, '超过上下文长度时不能继续采样');
change(content().querySelector('.sampling-prompt'), '我爱数学');
const modelTrace = explanations.at(-1);
assert.equal(modelTrace.logits.length, trained.tokenizer.vocabSize);
const modelOut = forwardRuns.at(-1).result.logits;
assert.deepEqual(modelTrace.logits, Array.from(modelOut.data.slice(-trained.tokenizer.vocabSize)));
const toggle = control('input', n => n.type === 'checkbox' && n.parentElement.textContent.includes('按概率抽样'), '抽样开关');
toggle.checked = false;
toggle.fire('change');
const greedy = explanations.at(-1);
assert.deepEqual(greedy.result.raw, greedy.result.temperature);
assert.deepEqual(greedy.result.topK, greedy.result.repetitionPenalty);
button('抽 100 次').fire('click');
assert.deepEqual(barCharts.at(-1).filter(count => count > 0), [100], '贪心模式应 100 次选到同一项');
const greedyId = greedy.result.normalized.indexOf(Math.max(...greedy.result.normalized));
button('生成下一个词元').fire('click');
assert.ok(content().querySelector('.sampling-history').querySelector('details'), '每一步保留了当时的候选分布');
if (greedyId !== trained.tokenizer.eosId) {
  const nextRun = forwardRuns.at(-1);
  assert.deepEqual(nextRun.ids, [greedyId], '下一步只补算新选中的词元');
  assert.equal(nextRun.opts.pastKV.position, modelTrace.opts.seenIds.length);
}
button('重新开始').fire('click');
assert.equal(content().querySelector('.sampling-history').querySelector('details'), null);
MM.lab.set(shared);
settle();
assert.equal(explanations.at(-1).logits.length, shared.tokenizer.vocabSize);
assert.equal(forwardRuns.at(-1).model, shared.model);
console.log('通过 模型真实分数、贪心选择、单步生成、重置与模型变更');

for (const id of ['forward', 'sampling']) {
  openChapter(id);
  ensureStructure(id, id === 'forward' ? 'sampling' : 'trainlab');
}
const beforeExit = forwardRuns.length;
button('实验室模型续写').fire('click', false);
openChapter('home');
assert.equal(forwardRuns.length, beforeExit, '离开后不应执行排队中的模型计算');
assert.equal(subscriptions, 0, '离开两章应解除模型订阅');
assert.equal(observers.size, 0, '离开章节应释放图表');
const before = forwardRuns.length;
MM.lab.set(trained);
settle();
assert.equal(forwardRuns.length, before, '已销毁的章节不能再计算');
console.log('通过 路由离开、重新进入和资源清理');
