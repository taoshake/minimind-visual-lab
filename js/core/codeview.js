// 从随页面分发的源码快照读取原行，标出讲解位置并给 Python 着色。
(() => {
  'use strict';
  const MM = globalThis.MM;
  const { el, icon } = MM.ui;
  const keywords = new Set('and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '));
  const builtins = new Set('self super range int str float bool len sum zip list dict enumerate True False None'.split(' '));

  function colorize(line) {
    const fragment = document.createDocumentFragment();
    const tokens = /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b[A-Za-z_]\w*\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/gi;
    let start = 0;
    for (const match of line.matchAll(tokens)) {
      fragment.append(line.slice(start, match.index));
      const word = match[0];
      let kind = '';
      if (word.startsWith('#')) kind = 'comment';
      else if (/^['"]/.test(word)) kind = 'string';
      else if (keywords.has(word)) kind = 'keyword';
      else if (builtins.has(word)) kind = 'name';
      else if (/^\d/.test(word)) kind = 'number';
      fragment.append(kind ? el('span', 'py-' + kind, word) : word);
      start = match.index + word.length;
    }
    fragment.append(line.slice(start));
    return fragment;
  }

  function create(path, { start = 1, end, highlight = [], notes = {} } = {}) {
    const block = el('section', 'codeview');
    const header = el('div', 'code-head');
    header.append(icon('code', 18), el('strong', '', path));
    block.append(header);
    const lines = globalThis.MM_DATA?.sources?.[path]?.lines;
    if (!lines?.length) {
      block.append(el('p', 'muted', '未找到这个文件的本地源码快照。'));
      return block;
    }
    const first = Math.max(1, Math.floor(start));
    const last = Math.min(end ?? lines.length, lines.length);
    const marked = new Set(Array.isArray(highlight) ? highlight : [highlight]);
    header.append(el('small', '', '第 ' + first + '–' + last + ' 行'));
    const code = el('div', 'code-lines');
    code.tabIndex = 0;
    code.setAttribute('aria-label', path + ' 源码');
    for (let n = first; n <= last; n++) {
      const row = el('div', 'code-row' + (marked.has(n) ? ' marked' : ''));
      const number = el('span', 'line-number', n);
      const source = el('code');
      source.append(colorize(lines[n - 1]));
      row.append(number, source);
      code.append(row);
    }
    block.append(code);
    for (const [n, description] of Object.entries(notes)) {
      const note = el('p', 'code-note');
      note.append(el('strong', '', '第 ' + n + ' 行'), document.createTextNode(description));
      block.append(note);
    }
    return block;
  }

  MM.codeview = { create };
})();
