// 在 Node 内按页面的脚本顺序启动实验室，用真实路由、控件和模型检查第六至八章。
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const directory = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(directory, 'index.html'), 'utf8');
const nothing = () => {};

// 只模拟这些页面真正读取的 DOM 能力。图表仍调用共享的绘图函数。
class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attributes = new Map();
    this.listeners = new Map();
    this.className = '';
    this.value = '';
    this.dataset = {};
    this.style = {setProperty(key, value) { this[key] = value; }};
    this.classList = {
      contains: key => this.className.split(/\s+/u).includes(key),
      add: (...keys) => { this.className = [...new Set([this.className, ...keys].join(' ').trim().split(/\s+/u))].join(' '); },
      remove: (...keys) => { this.className = this.className.split(/\s+/u).filter(key => !keys.includes(key)).join(' '); },
      toggle: (key, enabled = !this.classList.contains(key)) => {
        if (enabled) this.classList.add(key); else this.classList.remove(key);
        return enabled;
      }
    };
  }
  get valueAsNumber() { return this.value === '' ? NaN : Number(this.value); }
  get childNodes() { return this.children; }
  get firstChild() { return this.children[0] ?? null; }
  get lastChild() { return this.children.at(-1) ?? null; }
  get textContent() { return this.children.map(node => node instanceof Element ? node.textContent : node).join(''); }
  set textContent(text) { this.replaceChildren(String(text)); }
  appendChild(node) { this.append(node); return node; }
  append(...nodes) {
    for (const node of nodes) {
      if (node instanceof Element) {
        if (node.tagName === '#FRAGMENT') {
          this.append(...node.children.slice());
          node.children.length = 0;
          continue;
        }
        node.remove();
        node.parentNode = node.parentElement = this;
      }
      this.children.push(node);
    }
  }
  prepend(...nodes) {
    const old = this.children.slice();
    this.replaceChildren(...nodes, ...old);
  }
  replaceChildren(...nodes) {
    for (const child of this.children) if (child instanceof Element) child.parentElement = child.parentNode = null;
    this.children.length = 0;
    this.append(...nodes);
  }
  remove() {
    if (this.parentNode) {
      const list = this.parentNode.children;
      list.splice(list.indexOf(this), 1);
      this.parentNode = this.parentElement = null;
    }
  }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    if (name === 'class') this.className = String(value);
    if (['id', 'href', 'type', 'min', 'max', 'step', 'value'].includes(name)) this[name] = String(value);
  }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  addEventListener(type, cb) {
    const callbacks = this.listeners.get(type) || [];
    callbacks.push(cb);
    this.listeners.set(type, callbacks);
  }
  emit(type) {
    const event = {type, target: this, currentTarget: this, preventDefault: nothing};
    for (const cb of this.listeners.get(type) || []) cb(event);
    this['on' + type]?.(event);
  }
  findAll(predicate) {
    const found = [];
    for (const node of this.children) {
      if (!(node instanceof Element)) continue;
      if (predicate(node)) found.push(node);
      found.push(...node.findAll(predicate));
    }
    return found;
  }
  querySelectorAll(selector) {
    return this.findAll(node => {
      if (selector.startsWith('.')) return node.classList.contains(selector.slice(1));
      if (selector.startsWith('#')) return node.id === selector.slice(1);
      return node.tagName === selector.toUpperCase();
    });
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  focus() {}
  getBoundingClientRect() { return {left: 0, top: 0, width: 560, height: 235}; }
  getContext() { return canvas; }
}
const canvas = Object.fromEntries(['setTransform', 'beginPath', 'moveTo', 'lineTo', 'stroke', 'fillRect',
  'fillText', 'arc', 'fill', 'save', 'restore', 'clearRect', 'setLineDash', 'closePath'].map(key => [key, nothing]));
const observers = new Set();
const document = new Element('#document');
document.head = new Element('head');
document.body = new Element('body');
document.append(document.head, document.body);
document.createElement = tag => new Element(tag);
document.createElementNS = (_, tag) => new Element(tag);
document.createTextNode = String;
document.createDocumentFragment = () => new Element('#fragment');
document.getElementById = id => document.querySelector('#' + id);
for (const [, tag, id] of html.matchAll(/<(\w+)\b[^>]*?\sid="([^"]+)"/gu)) {
  const node = new Element(tag);
  node.id = id;
  document.body.append(node);
}
const skipLink = new Element('a');
skipLink.className = 'skip-link';
document.body.append(skipLink);

// 虚拟计时器既可推进一帧，又能检测离开章节后是否有动画继续运行。
let time = 0, serial = 0;
const timers = new Map();
function schedule(fn, delay, repeat = false) {
  const id = ++serial;
  timers.set(id, {fn, due: time + delay, delay, repeat});
  return id;
}
function advance(ms = 100) {
  const until = time + ms;
  for (let i = 0; i < 300; i++) {
    const next = [...timers.entries()].sort((a, b) => a[1].due - b[1].due)[0];
    if (!next || next[1].due > until) { time = until; return; }
    const [id, task] = next;
    time = task.due;
    if (task.repeat) task.due += task.delay; else timers.delete(id);
    task.fn(time);
  }
  assert.fail('同一小段虚拟时间内调度次数异常');
}
const events = new Element('window');
Object.assign(globalThis, {
  window: globalThis, document, location: {hash: '#/home'},
  localStorage: {getItem: () => null, setItem: nothing}, scrollTo: nothing,
  addEventListener: events.addEventListener.bind(events),
  ResizeObserver: class {
    observe() { observers.add(this); }
    disconnect() { observers.delete(this); }
  },
  getComputedStyle: () => ({getPropertyValue: () => ''}),
  requestAnimationFrame: callback => schedule(callback, 16),
  cancelAnimationFrame: id => timers.delete(id),
  setTimeout: (fn, delay = 0) => schedule(fn, delay),
  clearTimeout: id => timers.delete(id),
  setInterval: (fn, delay) => schedule(fn, delay, true),
  clearInterval: id => timers.delete(id)
});

for (const [, script] of html.matchAll(/<script\s+src="([^"]+)"/gu)) require(path.join(directory, script));
const main = document.getElementById('main-content');
const subscriptions = new Set(), listen = MM.lab.onChange;
MM.lab.onChange = callback => {
  subscriptions.add(callback);
  const unsubscribe = listen(callback);
  return () => { subscriptions.delete(callback); unsubscribe(); };
};
function visit(id) {
  globalThis.location.hash = '#/' + id;
  events.emit('hashchange');
  advance();
  assert.equal(MM.state.chapter, id);
}
function leave() {
  visit('home');
  assert.equal(timers.size, 0, '离开章节后仍有计时器');
  assert.equal(observers.size, 0, '离开章节后仍有图表尺寸监听器');
  assert.equal(subscriptions.size, 0, '离开章节后仍有共享模型监听器');
}
function verifyChapter(id, next) {
  visit(id);
  const tasks = main.querySelector('.tasks')?.querySelectorAll('.task').length;
  assert.ok(tasks >= 3 && tasks <= 5, id + ' 须有 3 至 5 项可展开的练习');
  assert.ok(main.querySelector('.marked'), id + ' 缺少高亮的真实源码');
  assert.ok(main.findAll(node => node.href === '#/' + next).length, id + ' 缺少下一章链接');
  assert.doesNotMatch(main.textContent, /本章建设中|未找到这个文件|NaN/);
}
function findControl(predicate, description) {
  const control = main.findAll(predicate)[0];
  assert.ok(control, '缺少' + description);
  return control;
}
function setRange(input, value) {
  assert.ok(value >= Number(input.min) && value <= Number(input.max), '滑块值须在范围内');
  input.value = String(value);
  input.emit('input');
  advance();
}

function range(label) {
  return findControl(node => node.type === 'range' && label.test(node.getAttribute('aria-label') || ''), String(label));
}
function checkbox(label) {
  return findControl(node => node.type === 'checkbox' && label.test(node.parentNode.textContent), String(label));
}
function toggle(input) {
  input.checked = !input.checked;
  input.emit('change');
  advance();
}
function watchForward(module) {
  const recent = [];
  const original = module.forwardSteps;
  module.forwardSteps = function* (input, options) {
    const result = yield* original.call(this, input, options);
    recent.push({input, options, result});
    if (recent.length > 2) recent.shift();
    return result;
  };
  return (previous = 0) => recent.at(-1 - previous);
}
function testAttention() {
  const entry = MM.lab.get();
  const forward = watchForward(entry.model);
  verifyChapter('attention', 'ffn');
  assert.ok(forward()?.result.trace, '页面必须读取共享模型的实际前向结果');
  const input = findControl(node => node.tagName === 'TEXTAREA' || node.type === 'text', '句子输入框');
  // 选用当前小词表内的字符，让测试的每一个位置都有预期编号。
  const sentence = entry.tokenizer.decode([12, 15, 17, 15]);
  input.value = sentence;
  input.emit('input');
  advance();
  const call = forward();
  const ids = call.input[0]?.length ? call.input[0] : call.input;
  const knownIds = entry.tokenizer.encode(sentence);
  assert.deepEqual(Array.from(ids).slice(-knownIds.length), knownIds, '输入新句子后需重新分词和前向');
  const fields = ['q', 'k', 'v', 'rawScores', 'scores', 'maskedScores', 'probs', 'context', 'output'];
  const buttons = main.querySelectorAll('.attention-step');
  assert.equal(buttons.length, fields.length);
  const head = findControl(n => n.tagName === 'SELECT' && n.parentNode.textContent.includes('查询头'), '查询头选择器');
  head.value = '3';
  head.emit('change');
  buttons.forEach((button, i) => {
    button.emit('click');
    const first = main.querySelector('.attention-matrix').querySelector('g').querySelector('title');
    const value = Number(first.textContent.split(' = ').at(-1));
    const tensor = call.result.trace.layers[0].attention[fields[i]];
    const offset = tensor.shape.length === 4 ? 3 * tensor.shape[2] * tensor.shape[3] : 0;
    const expected = tensor.data[offset];
    assert.ok(Math.abs(value - expected) <= 1e-4 * Math.max(1, Math.abs(expected)), fields[i] + ' 图中的数值须来自引擎');
  });
  // 同一个未来位置应能从有限的点积，追到遮挡后的负无穷以及零概率。
  buttons[3].emit('click');
  main.querySelector('.attention-matrix').querySelectorAll('g')[1].emit('click');
  const readout = main.querySelector('.attention-readout');
  const pair = readout.textContent.split(' = ')[0];
  const expectedDot = call.result.trace.layers[0].attention.rawScores;
  const offset = 3 * expectedDot.shape[2] * expectedDot.shape[3] + 1;
  assert.ok(Math.abs(Number(readout.textContent.split(' = ').at(-1)) - expectedDot.data[offset]) < .001);
  buttons[4].emit('click');
  assert.equal(readout.textContent.split(' = ')[0], pair);
  buttons[5].emit('click');
  assert.equal(readout.textContent, pair + ' = −∞');
  buttons[6].emit('click');
  assert.equal(readout.textContent, pair + ' = 0.0%');
  const mask = checkbox(/未来/);
  toggle(mask);
  assert.equal(forward().options.causal, false, '关掉掩码需传入引擎');
  assert.ok(forward().result.trace.layers[0].attention.probs.data[1] > 0, '关掉掩码后第一行可读未来位置');
  const before = forward().options.attentionScale ?? 1 / Math.sqrt(entry.config.head_dim);
  const temperature = range(/温度/);
  setRange(temperature, Number(temperature.value) === Number(temperature.max) ? Number(temperature.min) : Number(temperature.max));
  assert.ok(Number.isFinite(forward().options.attentionScale));
  assert.notEqual(forward().options.attentionScale, before);
  toggle(mask);
  assert.equal(forward().result.trace.layers[0].attention.probs.data[1], 0);
  const q = range(/查询头数/);
  setRange(q, Number(q.max));
  const kv = range(/键值头数/);
  setRange(kv, Number(kv.max));
  assert.equal(main.querySelectorAll('.attention-route').length, Number(q.getAttribute('aria-valuetext')));
  const manyHeads = main.querySelector('.attention-groups').querySelector('.attention-metrics').textContent;
  setRange(kv, 0);
  assert.equal(main.querySelectorAll('.attention-route').length, 1);
  assert.notEqual(main.querySelector('.attention-groups').querySelector('.attention-metrics').textContent, manyHeads);
  const next = findControl(n => n.tagName === 'BUTTON' && n.textContent === '读入下一个词元', '缓存单步按钮');
  next.emit('click');
  next.emit('click');
  advance();
  const cached = forward(1), full = forward();
  assert.equal(cached.input.length, 1);
  assert.equal(cached.options.pastKV[0][0].shape[1], 1);
  assert.equal(cached.result.pastKV[0][0].shape[1], 2);
  assert.equal(full.input.length, 2);
  assert.ok(full.result.logits.data.every((n, i) => Math.abs(n - cached.result.logits.data[i]) < 1e-5));
  findControl(n => n.tagName === 'BUTTON' && n.textContent === '自动播放', '缓存播放按钮').emit('click');
  assert.ok(timers.size > 0, '自动播放须安排下一词元');
  // 模拟训练实验室发布新模型。旧的定时器、图表及权重都应随页面切换更新。
  const trained = MM.lab.createEntry({seed: 13, tokenizer: MM.lab.makeBpeSubsetTokenizer('我爱数学')});
  trained.trained = true; trained.steps = 37;
  MM.lab.set(trained);
  const rerun = watchForward(trained.model);
  const freshInput = findControl(n => n.type === 'text', '模型切换后的句子输入框');
  freshInput.value = '我爱数学';
  freshInput.emit('input');
  advance();
  assert.deepEqual(Array.from(rerun().input), trained.tokenizer.encode('我爱数学'));
  assert.match(main.textContent, /37\s*步/u);
  assert.equal(timers.size, 0, '更换模型后须停止旧播放');
  leave();
  MM.lab.set(entry);
  console.log('注意力通过：九步矩阵、温度和掩码、头分组、缓存一致性、模型切换及销毁');
}

function testFFN() {
  verifyChapter('ffn', 'moe');
  const gate = range(/输入第 1 维/);
  setRange(gate, 0);
  const equation = main.querySelector('.ffn-detail').querySelector('strong');
  assert.match(equation.textContent, /≈\s*[+−-]?0(?:\.0+)?$/u, '门输入为零时，通道乘积应为零');
  setRange(gate, 3);
  assert.ok(Number(equation.textContent.split('≈').at(-1)) > 5, '开门后应看到相同内容被放大');
  toggle(checkbox(/暂时关掉/));
  toggle(checkbox(/SiLU/));
  const width = range(/hidden_size/);
  setRange(width, 775);
  const expected = 3 * 775 * 2496;
  assert.ok(main.querySelector('.ffn-metrics').textContent.includes(expected.toLocaleString('zh-CN')));
  const selection = findControl(node => node.tagName === 'SELECT', '模型权重选择器');
  selection.value = 'model';
  selection.emit('change');
  advance();
  assert.match(main.textContent, /使用当前模型第一层/);
  leave();
  console.log('前馈通过：开关门、曲线选择、宽度跨过 64 对齐边界及共享权重');
}

function testMoE() {
  const forward = watchForward(MM.engine.MOEFeedForward.prototype);
  verifyChapter('moe', 'forward');
  function check(k, experts, norm) {
    const trace = forward().options.trace;
    const [tokens, columns] = trace.routerProbs.shape;
    assert.equal(columns, experts);
    const loads = Array(experts).fill(0), means = Array(experts).fill(0);
    for (let row = 0; row < tokens; row++) {
      const p = trace.routerProbs.data.subarray(row * experts, (row + 1) * experts);
      const ranked = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, k);
      const sum = ranked.reduce((total, e) => total + p[e], 0);
      for (let e = 0; e < experts; e++) means[e] += p[e] / tokens;
      const actual = trace.choices.subarray(row * k, (row + 1) * k);
      assert.equal(new Set(actual).size, k, '同一词元选中的专家各不相同');
      for (let j = 0; j < k; j++) {
        const e = actual[j];
        assert.ok(ranked.includes(e));
        loads[e]++;
        const expected = norm ? p[e] / sum : p[e];
        assert.ok(Math.abs(trace.weights.data[row * k + j] - expected) < 1e-6);
      }
    }
    assert.deepEqual(Array.from(trace.counts), loads);
    // 源码第 177–178 行按词元数取平均，随后对 k 个位置求和。
    const aux = loads.reduce((total, n, e) => total + n / tokens * means[e], 0) * experts * .0005;
    assert.equal(main.querySelector('.moe-loss').textContent, aux.toFixed(6));
    assert.equal(main.querySelectorAll('.moe-winner').length, k * tokens);
    const selectedRow = tokens - 1;
    main.querySelectorAll('.moe-row').at(-1).emit('click');
    const shown = main.querySelector('.moe-table').querySelector('tbody').querySelectorAll('tr');
    assert.equal(shown.length, k);
    for (let j = 0; j < k; j++) {
      const index = selectedRow * k + j, cells = shown[j].querySelectorAll('td');
      assert.equal(cells[0].textContent, '专家 ' + (1 + trace.choices[index]));
      assert.ok(Math.abs(Number(cells[3].textContent) - trace.weights.data[index]) < .0005);
    }
    return aux;
  }
  check(2, 4, true);
  const seed = range(/随机种子/);
  const oldSeed = seed.valueAsNumber, probabilities = Array.from(forward().options.trace.routerProbs.data);
  setRange(seed, oldSeed + 1);
  assert.notDeepEqual(Array.from(forward().options.trace.routerProbs.data), probabilities);
  check(2, 4, true);
  setRange(seed, oldSeed);
  assert.deepEqual(Array.from(forward().options.trace.routerProbs.data), probabilities, '恢复种子后应重现原路由');
  toggle(checkbox(/归一化/));
  check(2, 4, false);
  setRange(range(/每个词元选几位/), 1);
  check(1, 4, false);
  toggle(checkbox(/归一化/));
  const baseline = check(1, 4, true);
  setRange(range(/额外得分/), 6);
  assert.ok(check(1, 4, true) > baseline);
  setRange(range(/专家总数/), 8);
  setRange(range(/每个词元选几位/), 4);
  check(4, 8, true);
  setRange(range(/专家总数/), 2);
  assert.equal(range(/每个词元选几位/).valueAsNumber, 2, '减少专家总数时须同步限制 k');
  assert.ok(Math.abs(check(2, 2, true) - .001) < 1e-9, '全选时每个专家覆盖全部词元');
  leave();
  console.log('混合专家通过：top-k、两种权重、负载计数、偏置与辅助损失');
}

testAttention();
testFFN();
testMoE();
