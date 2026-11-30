// 共享“当前实验模型”中心：训练实验室训练出的模型放在这里，其它章节（嵌入、注意力、前向、采样）读取同一个模型。
// 由总控（非 Codex）编写，作为各章节之间的统一约定。不依赖 DOM 之外的任何东西。
//
// 公共接口 MM.lab：
//   MM.lab.get()                  -> 当前条目；若还没有，则自动创建一个“随机初始化”的小模型（字符级分词，默认语料）。
//   MM.lab.set(entry)             -> 替换当前条目并通知订阅者。entry 结构见下。
//   MM.lab.onChange(cb)           -> 订阅变化，返回取消订阅函数（章节 destroy 时务必调用）。
//   MM.lab.createEntry({config, tokenizer, seed, label, corpusId}) -> 新建条目（随机初始化）。
//   MM.lab.makeCharTokenizer(text)      -> 字符级分词器（0=pad, 1=bos, 2=eos，其余为语料中出现的字符）。
//   MM.lab.makeBpeSubsetTokenizer(text) -> 真实 MiniMind BPE 分词，但只保留语料出现过的 token 并重映射编号，缩小词表。
//   MM.lab.corpusList()                 -> [{id, title, text}]（来自 js/data/corpus.js 的 datasets）
//   MM.lab.corpusText(id)               -> 文本
//   MM.lab.defaultConfig()              -> 默认小模型配置（不含 vocab_size）
//
// entry = { model, config, tokenizer, trained: bool, steps: number, label: string, corpusId: string, createdAt }
// tokenizer = { kind: 'char'|'bpe-subset', name, vocabSize, padId:0, bosId:1, eosId:2,
//               encode(text) -> number[] （不含特殊 token）, decode(ids) -> string, tokenText(id) -> string }
(() => {
  'use strict';
  const MM = globalThis.MM = globalThis.MM || {};
  const listeners = new Set();
  let current = null;

  const SPECIALS = ['<pad>', '<bos>', '<eos>'];

  function corpusList() {
    const data = (globalThis.MM_DATA && globalThis.MM_DATA.corpus && globalThis.MM_DATA.corpus.datasets) || [];
    return data.map(d => ({ id: d.id, title: d.title, text: d.text || '' }));
  }

  function corpusText(id) {
    const list = corpusList();
    const found = list.find(d => d.id === id) || list[0];
    return found ? found.text : '你好，世界。这是一个很小的语料。';
  }

  function makeCharTokenizer(text) {
    const chars = Array.from(new Set(Array.from(text))).sort();
    const idOf = new Map(chars.map((ch, i) => [ch, i + SPECIALS.length]));
    const names = SPECIALS.concat(chars);
    return {
      kind: 'char', name: '字符级', vocabSize: names.length, padId: 0, bosId: 1, eosId: 2,
      encode: s => Array.from(s).map(ch => idOf.get(ch)).filter(id => id !== undefined),
      decode: ids => Array.from(ids).filter(id => id > 2 && id < names.length).map(id => names[id]).join(''),
      tokenText: id => names[id] ?? '?'
    };
  }

  function makeBpeSubsetTokenizer(text) {
    const T = MM.tokenizer;
    if (!T) return makeCharTokenizer(text);
    const realIds = T.encode(text);
    const uniq = Array.from(new Set(realIds)).sort((a, b) => a - b);
    const toLocal = new Map(uniq.map((id, i) => [id, i + SPECIALS.length]));
    const toReal = SPECIALS.map(() => -1).concat(uniq);
    return {
      kind: 'bpe-subset', name: 'MiniMind BPE（子集）', vocabSize: toReal.length, padId: 0, bosId: 1, eosId: 2,
      realIdOf: local => toReal[local],
      encode: s => T.encode(s).map(id => toLocal.get(id)).filter(id => id !== undefined),
      decode: ids => T.decode(Array.from(ids).filter(id => id > 2 && id < toReal.length).map(id => toReal[id])),
      tokenText: id => id < SPECIALS.length ? SPECIALS[id] : T.decode([toReal[id]])
    };
  }

  function defaultConfig() {
    return {
      hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4, num_key_value_heads: 2,
      intermediate_size: 192, max_position_embeddings: 256, use_moe: false, num_experts: 4,
      num_experts_per_tok: 1, dropout: 0, rope_theta: 1e6, tie_word_embeddings: true
    };
  }

  function createEntry({ config, tokenizer, seed = 42, label = '随机初始化的小模型', corpusId } = {}) {
    const E = MM.engine;
    if (!E || !E.MiniMindForCausalLM) throw new Error('引擎未加载');
    const corpus = corpusId || (corpusList()[0] || {}).id;
    const tok = tokenizer || makeCharTokenizer(corpusText(corpus));
    const fields = Object.assign({}, defaultConfig(), config || {}, {
      vocab_size: tok.vocabSize, bos_token_id: tok.bosId, eos_token_id: tok.eosId, pad_token_id: tok.padId
    });
    const cfg = new E.MiniMindConfig(fields);
    const model = new E.MiniMindForCausalLM(cfg, seed);
    if (model.eval) model.eval();
    return { model, config: cfg, tokenizer: tok, trained: false, steps: 0, label, corpusId: corpus, createdAt: Date.now() };
  }

  function emit() {
    for (const cb of Array.from(listeners)) {
      try { cb(current); } catch (err) { console.error('[MM.lab] listener error', err); }
    }
  }

  MM.lab = {
    get() {
      if (!current) {
        try { current = createEntry({}); } catch (err) { console.warn('[MM.lab]', err); return null; }
      }
      return current;
    },
    set(entry) { current = entry; emit(); },
    onChange(cb) { listeners.add(cb); return () => listeners.delete(cb); },
    createEntry, makeCharTokenizer, makeBpeSubsetTokenizer, corpusList, corpusText, defaultConfig
  };
})();
