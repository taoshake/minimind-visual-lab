// 章节共用的界面组件、图标与离线脚本的注册队列。
(() => {
  'use strict';
  const MM = globalThis.MM ||= {};
  MM.state ||= {};
  MM.chapters ||= [];
  // 章节脚本先登记，最后由 app.js 接手并启动路由。
  MM.registerChapter = chapter => MM.chapters.push(chapter);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  const paths = {
    home: 'M3 10 12 3l9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z',
    overview: 'm3 7 9-4.5L21 7l-9 4.5z M3 12l9 4.5 9-4.5 M3 17l9 4.5 9-4.5',
    tokenizer: 'M3 6V4h10v2 M8 4v14 M5 18h6 M15 10h6 M15 14h4 M15 18h6',
    embedding: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
    rmsnorm: 'M3 8h18 M3 16h18 M7 5v6 M16 13v6',
    rope: 'M3 18C6-1 10 1 13 13s6 13 8-7 M3 6c2 18 6 18 10 5s6-12 8 7',
    attention: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0z',
    ffn: 'M3 5h5v5H3z M16 14h5v5h-5z M8 7.5h4v9h4',
    moe: 'M9 3h6v5H9z M2 16h6v5H2z M16 16h6v5h-6z M12 8v4 M5 16v-4h14v4',
    forward: 'M3 7h15m-4-4 4 4-4 4 M6 17h15m-4-4 4 4-4 4',
    sampling: 'M2 18h4l4-11 4 14 4-13 2 5h2',
    trainlab: 'M9 3h6 M10 3v7L4 19a1.3 1.3 0 0 0 1 2h14a1.3 1.3 0 0 0 1-2l-6-9V3 M8 15h8',
    pipeline: 'M3 3h6v5H3z M15 16h6v5h-6z M9 5h5a4 4 0 0 1 0 8h-4a3 3 0 0 0 0 6h5',
    glossary: 'M3 4c3-1 6-1 9 1 3-2 6-2 9-1v15c-3-1-6-1-9 1-3-2-6-2-9-1z M12 5v15',
    data: 'M20 6c0 2-3.6 3-8 3S4 8 4 6s3.6-3 8-3 8 1 8 3z M4 6v12c0 4 16 4 16 0V6 M4 12c0 4 16 4 16 0',
    align: 'M12 3v18 M5 21h14 M3 7l18-3 M6 7l-4 7h8z M18 5l-4 7h8z',
    route: 'M6 6h10a4 4 0 0 1 0 8H8a3 3 0 0 0 0 6h10 M3 6a2 2 0 1 0 4 0 2 2 0 0 0-4 0z',
    arrow: 'M4 12h15 M13 6l6 6-6 6',
    diagonal: 'M6 18 18 6 M7 6h11v11',
    chevron: 'm9 5 7 7-7 7',
    check: 'm5 12 4 4L19 6',
    close: 'm6 6 12 12 M18 6 6 18',
    menu: 'M3 6h18 M3 12h18 M3 18h18',
    code: 'm8 7-5 5 5 5 M16 7l5 5-5 5 M14 4l-4 16',
    lamp: 'M9 18h6 M10 21h4 M9 15c0-2-3-3-3-7a6 6 0 0 1 12 0c0 4-3 5-3 7z',
    compass: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0z M16 8l-3 5-5 3 3-5z',
    cursor: 'm5 3 14 10-7 1-3 7z',
    wrench: 'M7 8a5 5 0 0 0 6 5l6 6a2 2 0 0 0 3-3l-6-6a5 5 0 0 0-6-6l3 3-3 3-3-3z'
  };

  function icon(name, size = 18) {
    const ns = 'http://www.w3.org/2000/svg';
    const node = document.createElementNS(ns, 'svg');
    const path = document.createElementNS(ns, 'path');
    const attrs = { viewBox: '0 0 24 24', width: size, height: size, fill: 'none', stroke: 'currentColor',
      'stroke-width': 1.65, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true' };
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    path.setAttribute('d', paths[name] || paths.overview);
    node.append(path);
    return node;
  }

  function link(id, label, classes = 'btn', iconName) {
    const a = el('a', classes, label);
    a.href = '#/' + id;
    if (iconName) a.append(icon(iconName, 16));
    return a;
  }

  function card(title, ...children) {
    const section = el('section', 'card');
    if (title) section.append(el('h2', '', title));
    section.append(...children);
    return section;
  }

  function tip(text) {
    const note = el('aside', 'ui-tip');
    note.append(icon('lamp'), el('span', '', text));
    return note;
  }

  function term(label, definition) {
    const wrapper = el('span', 'ui-term');
    const button = el('button', 'term-trigger', label);
    button.type = 'button';
    const bubble = el('span', 'term-bubble', definition);
    bubble.id = 'term-' + (++termIndex);
    bubble.setAttribute('role', 'tooltip');
    button.setAttribute('aria-describedby', bubble.id);
    wrapper.append(button, bubble);
    return wrapper;
  }
  let termIndex = 0;

  function slider({ label, min, max, step = 1, value = min, onChange, format = String }) {
    const field = el('label', 'field');
    const row = el('span', 'field-head');
    const output = el('output', '', format(value));
    const input = el('input');
    Object.assign(input, { type: 'range', min, max, step, value });
    input.id = 'mm-slider-' + (++sliderIndex);
    field.htmlFor = input.id;
    output.setAttribute('for', input.id);
    input.setAttribute('aria-label', label);
    input.addEventListener('input', () => {
      output.value = format(input.valueAsNumber);
      onChange?.(input.valueAsNumber);
    });
    row.append(el('span', '', label), output);
    field.append(row, input);
    return field;
  }
  let sliderIndex = 0;

  function select({ label, options, value, onChange }) {
    const field = el('label', 'field');
    const input = el('select');
    for (const item of options) {
      const option = el('option', '', item.label ?? String(item));
      option.value = item.value ?? item;
      input.append(option);
    }
    if (value !== undefined) input.value = value;
    input.addEventListener('change', () => onChange?.(input.value));
    field.append(el('span', '', label), input);
    return field;
  }

  function toggle({ label, checked = false, onChange }) {
    const field = el('label', 'ui-toggle');
    const input = el('input');
    Object.assign(input, { type: 'checkbox', checked });
    input.setAttribute('role', 'switch');
    input.addEventListener('change', () => onChange?.(input.checked));
    field.append(input, el('span', '', label));
    return field;
  }

  function metric(label, value, hint) {
    const box = el('div', 'metric');
    box.append(el('span', 'metric-label', label), el('strong', '', value));
    if (hint) box.append(el('small', '', hint));
    return box;
  }

  function tasks(items) {
    const block = card('动手试试');
    block.classList.add('tasks');
    for (const { question, answer } of items) {
      const detail = el('details', 'task');
      const heading = el('summary');
      heading.append(icon('cursor', 16), el('span', '', question), icon('chevron', 14));
      detail.append(heading, el('p', '', answer));
      block.append(detail);
    }
    return block;
  }

  function next(id, summary) {
    const foot = el('footer', 'next-chapter');
    const text = el('div');
    text.append(el('h2', '', '小结'), el('p', '', summary));
    const chapter = MM.chapters.find(c => c.id === id);
    foot.append(text, link(id, '下一章 · ' + (chapter?.title || id), 'btn btn-primary', 'arrow'));
    return foot;
  }

  function placeholder(container) {
    const block = el('section', 'placeholder card');
    const marker = el('div', 'placeholder-icon');
    marker.append(icon('wrench', 27));
    block.append(marker, el('h2', '', '本章建设中'),
      el('p', 'muted', '你可以先在全景图里找到这个环节，或用分词器观察一句话怎样进入模型。'));
    const actions = el('div', 'actions');
    actions.append(link('overview', '查看全景图', 'btn btn-primary', 'arrow'), link('home', '返回学习地图'));
    block.append(actions);
    container.append(block);
  }

  MM.ui = { el, icon, link, card, tip, term, slider, select, toggle, metric, tasks, next, placeholder };
})();
