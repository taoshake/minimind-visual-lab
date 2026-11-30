// 用 MiniMind 的真实字节词表与合并顺序进行编码、解码，并记录可逐步回放的合并。
(function (root) {
  'use strict';

  const data = root.MM_DATA.tokenizer;
  const addedTokens = data.added_tokens;
  const vocabSize = Object.keys(data.vocab).length;
  const names = new Array(vocabSize);
  for (const [name, id] of Object.entries(data.vocab)) names[id] = name;
  const addedById = new Map(addedTokens.map(item => [item.id, item]));
  const encoder = new TextEncoder();
  // 文本本身可能以 U+FEFF 开头，解码时也要把这个字符交还给用户。
  const decoder = new TextDecoder('utf-8', {ignoreBOM: true});
  const strictDecoder = new TextDecoder('utf-8', {ignoreBOM: true, fatal: true});

  // 与 trainer/train_tokenizer.py:45–47 使用的 ByteLevel 字节字母表一致。
  // 可以直接显示的拉丁字符保留原码位，空格等其余字节依次借用从 U+0100 起的字符。
  function byteAlphabet() {
    let extra = 256;
    return Array.from({length: 256}, (_, byte) => {
      const visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
      return String.fromCharCode(visible ? byte : extra++);
    });
  }

  const alphabet = byteAlphabet();
  const byteIds = alphabet.map(letter => data.vocab[letter]);
  const byteForLetter = new Map(alphabet.map((letter, byte) => [letter, byte]));
  const tokenBytes = names.map((name, id) => addedById.has(id)
    ? encoder.encode(name)
    : Uint8Array.from(name, letter => byteForLetter.get(letter)));
  const rules = new Map();
  data.merges.forEach(([left, right], rank) => {
    const key = data.vocab[left] * vocabSize + data.vocab[right];
    rules.set(key, {rank, result: data.vocab[left + right]});
  });

  const markers = addedTokens.map(item => item.content).sort((a, b) => b.length - a.length);
  const escaped = markers.map(marker => marker.replace(/[.*+?^()|[\]{}\\$]/g, '\\$&'));
  const addedPattern = new RegExp(escaped.join('|'), 'gu');
  // ByteLevel 的 GPT-2 预切分。只允许一个普通空格跟在下一个词前，保留全部换行。
  const wordPattern = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?![^\p{White_Space}])|\p{White_Space}+/gu;

  function* ordinaryPieces(text) {
    for (const match of text.matchAll(wordPattern)) yield match[0];
  }

  function* pieces(text) {
    let start = 0;
    for (const match of text.matchAll(addedPattern)) {
      yield* ordinaryPieces(text.slice(start, match.index));
      yield data.vocab[match[0]];
      start = match.index + match[0].length;
    }
    yield* ordinaryPieces(text.slice(start));
  }

  // 小顶堆挑出合并表中最靠前的一条；同一条规则优先处理较左的那一对。
  function precedes(a, b) {
    return a.rank < b.rank || (a.rank === b.rank && a.pos < b.pos);
  }

  function push(heap, item) {
    let pos = heap.length;
    heap.push(item);
    while (pos > 0) {
      const parent = (pos - 1) >> 1;
      if (!precedes(item, heap[parent])) break;
      heap[pos] = heap[parent];
      pos = parent;
    }
    heap[pos] = item;
  }

  function pop(heap) {
    const first = heap[0];
    const last = heap.pop();
    if (!heap.length) return first;
    let pos = 0;
    while (2 * pos + 1 < heap.length) {
      let child = 2 * pos + 1;
      if (child + 1 < heap.length && precedes(heap[child + 1], heap[child])) child++;
      if (!precedes(heap[child], last)) break;
      heap[pos] = heap[child];
      pos = child;
    }
    heap[pos] = last;
    return first;
  }

  function mergePiece(text, outputOffset, trace) {
    const ids = Array.from(encoder.encode(text), byte => byteIds[byte]);
    if (trace) for (const id of ids) trace.initial.push(id);
    if (ids.length < 2) return ids;

    const previous = Int32Array.from(ids, (_, i) => i - 1);
    const next = Int32Array.from(ids, (_, i) => i + 1);
    next[ids.length - 1] = -1;
    const heap = [];
    function offer(pos) {
      if (pos < 0 || next[pos] < 0) return;
      const rule = rules.get(ids[pos] * vocabSize + ids[next[pos]]);
      if (rule) push(heap, {pos, rank: rule.rank});
    }
    for (let i = 0; i < ids.length - 1; i++) offer(i);
    while (heap.length) {
      const {pos, rank} = pop(heap);
      const rightPos = next[pos];
      if (ids[pos] < 0 || rightPos < 0) continue;
      const left = ids[pos];
      const right = ids[rightPos];
      const rule = rules.get(left * vocabSize + right);
      if (!rule || rule.rank !== rank) continue; // 某个邻居已被另一对合并。
      if (trace) {
        let index = outputOffset;
        for (let i = 0; i !== pos; i = next[i]) index++;
        trace.steps.push({index, left, right, result: rule.result, rank});
      }
      ids[pos] = rule.result;
      ids[rightPos] = -1;
      next[pos] = next[rightPos];
      if (next[pos] >= 0) previous[next[pos]] = pos;
      offer(previous[pos]);
      offer(pos);
    }
    return ids.filter(id => id >= 0);
  }

  const cache = new Map();
  function tokenize(text, trace) {
    const output = [];
    for (const piece of pieces(text)) {
      if (typeof piece === 'number') {
        output.push(piece);
        if (trace) trace.initial.push(piece);
        continue;
      }
      let ids = !trace && cache.get(piece);
      if (!ids) {
        ids = mergePiece(piece, output.length, trace);
        if (!trace && piece.length <= 128) {
          if (cache.size >= 2048) cache.delete(cache.keys().next().value);
          cache.set(piece, ids);
        }
      }
      for (const id of ids) output.push(id);
    }
    return output;
  }

  function encode(text) {
    return tokenize(text, null);
  }

  function trace(text) {
    const result = {initial: [], steps: [], ids: []};
    result.ids = tokenize(text, result);
    return result;
  }

  function checkedBytes(id) {
    if (!Number.isInteger(id) || id < 0 || id >= vocabSize) {
      throw new RangeError('词元编号超出词表范围：' + id);
    }
    return tokenBytes[id];
  }

  function decode(ids, {skipSpecialTokens = false} = {}) {
    // 相邻两个词元可能各带半个汉字，先拼完整字节流，再按 UTF-8 解码。
    const chunks = [];
    let length = 0;
    for (const id of ids) {
      if (skipSpecialTokens && addedById.get(id)?.special) continue;
      const chunk = checkedBytes(id);
      chunks.push(chunk);
      length += chunk.length;
    }
    const bytes = new Uint8Array(length);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
    return decoder.decode(bytes);
  }

  function tokenInfo(id) {
    const bytes = checkedBytes(id);
    let text = null;
    try {
      text = strictDecoder.decode(bytes);
    } catch (error) {
      if (!(error instanceof TypeError)) throw error;
      // 此词元含有部分 UTF-8 字符，保留 null 让界面展示其字节。
    }
    return {id, token: names[id], bytes: Array.from(bytes), text,
      added: addedById.has(id), special: Boolean(addedById.get(id)?.special)};
  }

  root.MM = root.MM || {};
  root.MM.tokenizer = {encode, decode, trace, tokenInfo, addedTokens, vocabSize};
})(globalThis);
