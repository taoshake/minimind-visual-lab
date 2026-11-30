// 分词器实验：对照文字、字节和词表编号，逐步播放合并，并查看普通对话的模板。
(() => {
  "use strict";
  const { ui } = MM;
  const examples = {
    zh: "我爱数学",
    en: "I love math",
    mix: "我爱数学 🧮\nI love math!"
  };
  const pageSize = 24;
  const excerptLength = 48;
  let stopPlayback = () => {};

  function hex(bytes) {
    return Array.from(bytes, byte => byte.toString(16).toUpperCase().padStart(2, "0")).join(" ");
  }

  function visible(text) {
    return text.replace(/ /g, "␠").replace(/\t/g, "⇥").replace(/\n/g, "↵").replace(/\r/g, "␍");
  }

  function makeButton(label, className, action) {
    const button = ui.el("button", className, label);
    button.type = "button";
    button.addEventListener("click", action);
    return button;
  }

  function article() {
    const chapter = ui.el("div", "tok-section");
    chapter.innerHTML = `
      <section class="card tok-intro" aria-label="一句话理解">
        <p class="eyebrow">一句话理解</p>
        <h2>四个字，为什么只占三个位置？</h2>
        <p>把分词器（Tokenizer）想成一盒带编号的活字。“我”和“爱”各取一枚，“数学”有一枚现成的。每一枚叫一个词元（token），模型收到的是它们的编号。</p>
      </section>
      <section class="card" aria-labelledby="tok-lab-title">
        <div class="section-head"><h2 id="tok-lab-title">把一句话拆给模型看</h2><span class="chip" data-vocab></span></div>
        <label class="field" for="tok-text">输入原文</label>
        <textarea id="tok-text" rows="2" spellcheck="false" placeholder="写一句话，或从下面选一个例子"></textarea>
        <div class="tok-toolbar" aria-label="替换输入示例">
          <button type="button" class="btn btn-quiet" data-example="zh">中文示例</button>
          <button type="button" class="btn btn-quiet" data-example="en">英文示例</button>
          <button type="button" class="btn btn-quiet" data-example="mix">表情与换行</button>
        </div>
        <div class="tok-metrics">
          <div class="metric"><strong data-chars></strong><span>字符数</span></div>
          <div class="metric"><strong data-count></strong><span>词元数</span></div>
          <div class="metric"><strong data-ratio></strong><span>压缩率（字符 / 词元）</span></div>
        </div>
        <p class="muted tok-hint">压缩率表示平均一个词元装下多少个字符。字符数按 Unicode 码点计算，有些组合表情会算作多个字符。</p>
        <h3>分词结果</h3>
        <p class="muted tok-hint">每块从上到下依次是文字、编号和字节（byte）。指向或点选一块，能看到词表用哪些可打印符号保存这串字节。</p>
        <div class="tok-output" data-pieces></div>
        <p class="muted tok-hint" data-inspect></p>
        <div class="tok-pager tok-toolbar" data-token-pager hidden>
          <button class="btn btn-quiet" type="button" data-prev-page>上一页</button><span data-page></span>
          <button class="btn btn-quiet" type="button" data-next-page>下一页</button>
        </div>
        <pre class="tok-sequence" data-ids aria-label="词元编号序列"></pre>
        <details><summary>把编号还原成文字</summary><pre class="tok-sequence" data-roundtrip></pre></details>
      </section>
      <section class="card" aria-labelledby="tok-merge-title">
        <div class="section-head"><h2 id="tok-merge-title">逐步合并</h2></div>
        <p>一个“我”写成 UTF-8 字节是 E6、88、91。字节对编码（Byte Pair Encoding，BPE）先把普通文字拆成字节，再在各个文本片段内，按词表规则的优先顺序把相邻两块拼起来。训练时常一起出现的组合，就有机会成为一块活字。</p>
        <div data-excerpts hidden>
          <label class="field" for="tok-excerpt">选择动画演示的片段（每段单独分词，全文结果见上方）</label>
          <div class="tok-toolbar"><button class="btn btn-quiet" type="button" data-back-excerpt>上一段</button>
            <output id="tok-excerpt"></output><button class="btn btn-quiet" type="button" data-forward-excerpt>下一段</button></div>
          <pre class="tok-sequence" data-excerpt-text></pre>
        </div>
        <div class="panel">
          <div class="section-head"><h3 data-step-label></h3><span class="chip" data-step-count></span></div>
          <div class="tok-track" data-track aria-label="合并后片段"></div>
          <p class="tok-hint" data-recipe></p>
          <div class="tok-toolbar">
            <button type="button" class="btn btn-primary" data-step>下一步</button>
            <button type="button" class="btn" data-play>自动播放</button>
            <button type="button" class="btn btn-quiet" data-back>上一步</button>
            <button type="button" class="btn btn-quiet" data-rewind>回到起点</button>
          </div>
        </div>
      </section>
      <section class="card" aria-labelledby="tok-chat-title">
        <h2 id="tok-chat-title">给对话加上说话人的名牌</h2>
        <p>聊天模板（Chat Template）把角色和内容排成一串文字，再一起分词。这里用简化模板演示单轮纯文字对话，包含系统、用户和助手三个角色。</p>
        <div class="tok-roles">
          <label class="field">系统设定（system）<textarea data-system rows="2" spellcheck="false"></textarea></label>
          <label class="field">用户提问（user）<textarea data-user rows="2" spellcheck="false"></textarea></label>
          <label class="field">助手回复（assistant）<textarea data-assistant rows="2" spellcheck="false"></textarea></label>
        </div>
        <p class="muted tok-hint">系统或助手留空即可省略该条消息。助手的 &lt;think&gt; 标签保留了模板里的思考位置。</p>
        <div class="tok-templates">
          <div><h3>套用模板后的原文</h3><pre class="tok-sequence" data-template></pre></div>
          <div><h3>发给模型的编号 <span class="chip" data-chat-count></span></h3><pre class="tok-sequence" data-chat-ids></pre></div>
        </div>
        <h3>特殊词元</h3>
        <p class="muted tok-hint">这些标记可以整块识别。点击一个标记，把它插入上方的分词实验。</p>
        <div class="tok-special-list" data-special></div>
        <details><summary data-special-summary></summary><div class="tok-special-list" data-other-special></div></details>
      </section>
      <section class="card" aria-labelledby="tok-source-title">
        <h2 id="tok-source-title">对应源码</h2>
        <p>训练分词器时，MiniMind 先准备全套字节，再用语料学习合并顺序。这里可以对照源码看这些规则从哪里来。</p>
        <div data-source></div>
      </section>`;
    return chapter;
  }

  function initTokenPages(root, tokenizer) {
    const find = key => root.querySelector(`[data-${key}]`);
    const pieces = find("pieces");
    const inspect = find("inspect");
    let ids = [];
    let page = 0;

    function draw() {
      const first = page * pageSize;
      const pageIds = ids.slice(first, first + pageSize);
      const fragment = document.createDocumentFragment();
      inspect.textContent = "";
      pageIds.forEach((id, offset) => {
        const info = tokenizer.tokenInfo(id);
        const label = info.text === null ? "部分字节" : visible(info.text);
        const readable = info.text === null ? "单块不足一个完整字符" : `文字「${visible(info.text)}」`;
        const raw = `${readable} · 编号 ${id} · UTF-8 字节 [${hex(info.bytes)}]（词表底层把每个字节记成可打印符号「${info.token}」，并非乱码）`;
        const show = () => { inspect.textContent = raw; };
        const button = makeButton("", `tok-piece tok-color-${(first + offset) % 5}`, show);
        button.title = raw;
        button.addEventListener("focus", show);
        button.addEventListener("mouseenter", show);
        button.append(ui.el("strong", "", label), ui.el("code", "", `编号 ${id}`), ui.el("small", "", hex(info.bytes)));
        fragment.append(button);
        if (offset === 0) inspect.textContent = raw;
      });
      if (!ids.length) fragment.append(ui.el("p", "muted", "输入文字后，词元会出现在这里。"));
      pieces.replaceChildren(fragment);
      find("token-pager").hidden = ids.length <= pageSize;
      find("page").textContent = `${page + 1} / ${Math.ceil(ids.length / pageSize)} 页`;
      find("prev-page").disabled = page === 0;
      find("next-page").disabled = first + pageSize >= ids.length;
      const prefix = ids.length > pageSize ? `第 ${first + 1}–${first + pageIds.length} 个编号\n` : "";
      find("ids").textContent = prefix + "[" + pageIds.join(", ") + "]";
    }

    find("prev-page").addEventListener("click", () => { page--; draw(); });
    find("next-page").addEventListener("click", () => { page++; draw(); });
    return values => { ids = values; page = 0; draw(); };
  }

  function initPlayer(root, tokenizer) {
    const find = key => root.querySelector(`[data-${key}]`);
    let frames, current, timer, characters;
    let step = 0;
    let excerpt = 0;
    const labelFor = id => {
      const info = tokenizer.tokenInfo(id);
      return info.text === null ? hex(info.bytes) : visible(info.text);
    };

    function stop() {
      clearInterval(timer);
      timer = null;
      find("play").textContent = "自动播放";
      find("play").setAttribute("aria-pressed", "false");
    }

    function draw() {
      const merged = frames.steps[step - 1];
      const count = frames.steps.length;
      const track = document.createDocumentFragment();
      current.forEach((id, index) => {
        const info = tokenizer.tokenInfo(id);
        const active = merged && index === merged.index;
        const chip = ui.el("span", "tok-byte" + (active ? " is-merged" : ""), labelFor(id));
        chip.title = (active ? "刚拼成 · " : "") + `编号 ${id} · 字节 ${hex(info.bytes)}`;
        track.append(chip);
      });
      find("track").replaceChildren(track);
      find("step-count").textContent = `${step} / ${count} 次合并`;
      find("step-label").textContent = step === 0 ? "起点 · 字节与已有标记" :
        step === count ? "终点 · 得到词元" : `第 ${step} 次合并`;
      let recipe = "每块代表一个字节或一个完整标记。点“下一步”，看哪两个邻居先拼起来。";
      if (merged) {
        recipe = `按合并表第 ${merged.rank + 1} 条规则，把 ${labelFor(merged.left)} 和 ${labelFor(merged.right)} 拼成 ${labelFor(merged.result)}。`;
        if (step === count) recipe += " 剩下的每块现在各占一个词元位置。";
      } else if (!count) {
        recipe = current.length ? "这些单元已经各占一个词元位置，没有相邻的组合可以继续拼接。" : "在上面的输入框写一些文字，即可开始。";
      }
      find("recipe").textContent = recipe;
      find("back").disabled = find("rewind").disabled = step === 0;
      find("step").disabled = step >= count;
      find("play").disabled = !count;
    }

    function advance() {
      const rule = frames.steps[step];
      if (!rule) return;
      current.splice(rule.index, 2, rule.result);
      step++;
      if (step === frames.steps.length) stop();
      draw();
    }

    function loadExcerpt() {
      stop();
      const start = excerpt * excerptLength;
      const sample = characters.slice(start, start + excerptLength).join("");
      const pages = Math.ceil(characters.length / excerptLength);
      find("excerpts").hidden = pages <= 1;
      root.querySelector("#tok-excerpt").textContent = `第 ${excerpt + 1} / ${pages} 段`;
      find("back-excerpt").disabled = excerpt === 0;
      find("forward-excerpt").disabled = excerpt + 1 >= pages;
      find("excerpt-text").textContent = sample;
      frames = tokenizer.trace(sample);
      current = frames.initial.slice();
      step = 0;
      draw();
    }

    find("step").addEventListener("click", () => { stop(); advance(); });
    find("back").addEventListener("click", () => {
      stop();
      const old = frames.steps[--step];
      current.splice(old.index, 1, old.left, old.right);
      draw();
    });
    find("rewind").addEventListener("click", loadExcerpt);
    find("play").addEventListener("click", () => {
      if (timer) { stop(); return; }
      if (step === frames.steps.length) loadExcerpt();
      find("play").setAttribute("aria-pressed", "true");
      find("play").textContent = "暂停播放";
      timer = setInterval(advance, 700);
      advance();
    });
    find("back-excerpt").addEventListener("click", () => { excerpt--; loadExcerpt(); });
    find("forward-excerpt").addEventListener("click", () => { excerpt++; loadExcerpt(); });
    stopPlayback = stop;
    return chars => { characters = chars; excerpt = 0; loadExcerpt(); };
  }

  // 对应 model/tokenizer_config.json 的 chat_template 普通对话分支，保留助手思考段和空行。
  function chatText(system, user, assistant) {
    const wrap = (role, body) => `<|im_start|>${role}\n${body}<|im_end|>\n`;
    let text = system ? wrap("system", system) : "";
    text += wrap("user", user);
    if (assistant) {
      let reasoning = "";
      let answer = assistant;
      if (assistant.includes("</think>")) {
        const parts = assistant.split("</think>");
        reasoning = parts[0].replace(/\n+$/, "").split("<think>").pop().replace(/^\n+|\n+$/g, "");
        answer = parts[parts.length - 1];
      }
      text += wrap("assistant", `<think>\n${reasoning}\n</think>\n\n${answer.replace(/^\n+/, "")}`);
    }
    return text;
  }

  function initChat(root, tokenizer, insertMark) {
    const find = key => root.querySelector(`[data-${key}]`);
    const fields = ["system", "user", "assistant"].map(find);
    const defaults = ["你是一位数学老师。", "一加一等于几？", "等于二。"];
    function update() {
      const text = chatText(...fields.map(field => field.value));
      const ids = tokenizer.encode(text);
      find("template").textContent = text;
      find("chat-ids").textContent = "[" + ids.join(", ") + "]";
      find("chat-count").textContent = `${ids.length} 个词元`;
    }
    fields.forEach((field, index) => {
      field.value = defaults[index];
      field.addEventListener("input", update);
    });
    update();
    const specials = tokenizer.addedTokens.filter(token => token.special);
    const descriptions = ["填充位置", "消息开头", "消息结尾"];
    find("special-summary").textContent = `查看其余 ${specials.length - 3} 个特殊词元`;
    specials.forEach(({ content, id }) => {
      const button = makeButton("", "btn btn-quiet", () => insertMark(content));
      button.append(ui.el("code", "", content), ui.el("small", "", ` ${id} · ${descriptions[id] || "特殊标记"}`));
      find(id < 3 ? "special" : "other-special").append(button);
    });
  }

  function addSources(root) {
    const sources = root.querySelector("[data-source]");
    sources.append(MM.codeview.create("trainer/train_tokenizer.py", {
      start: 64, end: 73, highlight: [67, 71, 72],
      notes: {67: "把全部字节加入起始字母表。", 71: "从语料学习合并规则。", 72: "把字节序列还原为文字。"}
    }));
    const extra = ui.el("details");
    extra.append(ui.el("summary", "", "对照训练数据怎样套用聊天模板"), MM.codeview.create("dataset/lm_dataset.py", {
      start: 83, end: 89, highlight: [84, 86, 87],
      notes: {84: "使用分词器自带的聊天模板。", 86: "先得到模板文本，再在后续步骤分词。", 87: "训练样本已有回答，结尾无需追加助手开场。"}
    }));
    sources.append(extra);
  }

  MM.registerChapter({
    id: "tokenizer", order: 2, group: "入门", title: "分词器 Tokenizer",
    subtitle: "从一句“我爱数学”开始，追踪文字怎样变成模型读得懂的编号。",
    render(container) {
      const root = article();
      const tokenizer = MM.tokenizer;
      const text = root.querySelector("#tok-text");
      const find = key => root.querySelector(`[data-${key}]`);
      const renderPage = initTokenPages(root, tokenizer);
      const renderPlayer = initPlayer(root, tokenizer);
      find("vocab").textContent = `词表 ${tokenizer.vocabSize.toLocaleString("zh-CN")} 项`;
      function update() {
        const chars = Array.from(text.value);
        const ids = tokenizer.encode(text.value);
        find("chars").textContent = chars.length.toLocaleString("zh-CN");
        find("count").textContent = ids.length.toLocaleString("zh-CN");
        find("ratio").textContent = ids.length ? (chars.length / ids.length).toFixed(2) : "—";
        find("roundtrip").textContent = tokenizer.decode(ids);
        renderPage(ids);
        renderPlayer(chars);
      }
      text.value = examples.zh;
      text.addEventListener("input", update);
      root.querySelectorAll("[data-example]").forEach(button => button.addEventListener("click", () => {
        text.value = examples[button.dataset.example];
        update();
      }));
      initChat(root, tokenizer, mark => {
        text.setRangeText(mark, text.selectionStart, text.selectionEnd, "end");
        update();
        text.focus();
      });
      addSources(root);
      root.append(ui.tasks([
        { question: "“我爱数学”的 12 个字节，最后对应哪三个编号？", answer: "回到中文示例，逐步播放到终点。“我”是 463，“爱”是 2043，“数学”是 2977。两个汉字合用一个编号，所以 4 个字符占 3 个词元位置。" },
        { question: "换成英文示例，空格去了哪里？", answer: "查看带有 ␠ 的词元，空格保留在字节里（十六进制 20）。展开“把编号还原成文字”，原句中的空格会一起回来。" },
        { question: "表情被拆成几个词元时，还能还原吗？", answer: "表情的 UTF-8 字节有时分散在几块里，单看一块只能读到部分字节。按原顺序把它们接回来，解码器就能读出完整表情。" },
        { question: "把助手回复清空，对话结尾怎样变化？", answer: "最后一条消息现在停在用户提问后的 <|im_end|>。重新输入助手回复，模板又会加上角色、思考位置和消息结束标记，编号也会随之增加。" }
      ]), ui.next("embedding", "现在你能从编号还原整句话。接下来，用每个编号去词嵌入表里取出一行数字。"));
      container.append(root);
      update();
    },
    destroy() { stopPlayback(); stopPlayback = () => {}; }
  });
})();
