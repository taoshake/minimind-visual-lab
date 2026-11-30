// 用真实词表的已知编号、完整字节和逐步回放验证离线分词器。运行方式见 README。
'use strict';

const assert = require('node:assert/strict');
require('../js/data/tokenizer_data.js');
require('../js/tokenizer/bpe.js');
const bpe = globalThis.MM.tokenizer;
const data = globalThis.MM_DATA.tokenizer;

const known = [
  ['我爱数学', [463, 2043, 2977]],
  ['Hello, world!', [1602, 47, 1707, 36]],
  ["can't I'll", [102, 325, 1445, 442, 2860]],
  [' hello\n world', [582, 111, 722, 234, 1707]],
  ['A\t B', [68, 233, 978]],
  ['   end', [332, 3525]],
  ['💡', [4544, 276, 130]],
  ['<|im_start|>我爱数学<|im_end|>', [1, 463, 2043, 2977, 2]],
  ['<|endoftext|><think></think>', [0, 25, 26]],
  ['', []],
];
assert.equal(bpe.vocabSize, 6400);
assert.equal(data.merges.length, 6108);
for (const [text, ids] of known) assert.deepEqual(bpe.encode(text), ids, text);

const examples = [
  ...known.map(([text]) => text),
  '小禾问：“数学和音乐有什么共同点？”',
  'Newlines:\r\none\n\n two\t!\n',
  '  前后空格都要保留   ',
  '🍵👩🏽‍💻 🇨🇳 🤝\n𠮷野家',
  'Unicode：e\u0301、é、⊗、Ω、مرحبا',
  '\uFEFF开头的字符也要保留\u0000\u0085\u00a0',
  'constructor __proto__ toString',
  '半个标记 <|im_star 接普通文本',
  'red redder reddest 中文中文中文',
  'aaaaa我我我我我!',
];

for (const text of examples) {
  const ids = bpe.encode(text);
  assert.equal(bpe.decode(ids), text, text);
  const bytes = ids.flatMap(id => bpe.tokenInfo(id).bytes);
  assert.deepEqual(bytes, [...Buffer.from(text)], '词元字节与原文 UTF-8 不一致');
  const {initial, steps, ids: finalIds} = bpe.trace(text);
  const state = initial.slice();
  for (const id of initial) {
    const item = bpe.tokenInfo(id);
    assert.ok(item.added || item.bytes.length === 1, '回放必须从原始字节或登记的标记开始');
  }
  for (const {index, left, right, result, rank} of steps) {
    assert.deepEqual(state.slice(index, index + 2), [left, right]);
    const pair = data.merges[rank];
    assert.deepEqual(pair.map(name => data.vocab[name]), [left, right]);
    assert.equal(data.vocab[pair.join('')], result);
    state.splice(index, 2, result);
  }
  assert.deepEqual(state, ids, '逐步回放的终点应与一次性编码相同');
  assert.deepEqual(finalIds, ids);
}

assert.deepEqual(bpe.tokenInfo(463).bytes, [0xE6, 0x88, 0x91]);
assert.equal(bpe.tokenInfo(463).text, '我');
assert.equal(bpe.tokenInfo(4544).text, null, '部分表情字节不可以独自显示为一个字符');
assert.equal(bpe.addedTokens.length, 36);
assert.equal(bpe.addedTokens.filter(item => item.special).length, 21);
for (const {id, content, special} of bpe.addedTokens) {
  assert.deepEqual(bpe.encode(content), [id]);
  assert.equal(bpe.decode([id]), content);
  assert.equal(bpe.decode([id], {skipSpecialTokens: true}), special ? '' : content);
  assert.deepEqual(bpe.trace(content), {initial: [id], steps: [], ids: [id]});
}
assert.throws(() => bpe.decode([6400]), RangeError);
console.log('分词器通过：' + known.length + ' 组固定编号、' + examples.length +
  ' 组往返与合并回放、全部 36 个添加标记。');
