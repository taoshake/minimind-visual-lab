// 全景图与参数计算器：沿着一个词元查看真实源码，估算模型大小和推理缓存。
(function (MM) {
  "use strict";

  const { el } = MM.ui;
  const modelPath = "model/model_minimind.py";
  const formatInt = value => value.toLocaleString("zh-CN");
  const millions = value => (value / 1e6).toFixed(2) + " M";
  const mebibytes = bytes => (bytes / 1048576).toFixed(2) + " MiB";
  const autoWidth = hidden => Math.ceil(hidden * Math.PI / 64) * 64; // model_minimind.py 第 26 行

  const defaults = {
    vocab_size: 6400, hidden_size: 768, num_hidden_layers: 8, num_attention_heads: 8,
    num_key_value_heads: 4, use_moe: false, num_experts: 4, num_experts_per_tok: 1,
    tie_word_embeddings: true
  };
  const presets = [
    { name: "minimind-3", label: "64M", config: {} },
    { name: "minimind-3-moe", label: "198M-A64M", config: { use_moe: true } },
    { name: "minimind2-small", label: "26M", config: { hidden_size: 512, num_key_value_heads: 2, intermediate_size: 1408 } },
    { name: "minimind2", label: "104M", config: { num_hidden_layers: 16, num_key_value_heads: 2, intermediate_size: 2048 } }
  ];
  const fields = [
    ["vocab_size", "词表大小", 1, 131072, "词表中一共有多少个可用编号。"],
    ["hidden_size", "模型宽度", 1, 4096, "每个词元用多少个数字记录自己的特征。"],
    ["num_hidden_layers", "重复层数", 1, 128, "同一份笔记依次通过多少层独立的加工。"],
    ["num_attention_heads", "查询头数 Q", 1, 128, "把特征分给几个头，从几个角度寻找相关位置。"],
    ["num_key_value_heads", "键值头数 KV", 1, 128, "为查询头准备多少组检索用的键和保存内容的值。"],
    ["intermediate_size", "前馈中间宽度", 1, 65536, "前馈网络在整理笔记时，临时把特征展开到多宽。"],
    ["num_experts", "专家总数", 1, 64, "每层准备多少个可供选择的前馈网络。"],
    ["num_experts_per_tok", "每个词元选几位专家", 1, 64, "每读一个词元，路由门实际选中多少位专家。"]
  ];
  const colors = [
    "var(--mint, #64e3c0)", "var(--blue, #6eaefb)", "var(--violet, #ab9af2)",
    "var(--amber, #e7ba73)", "var(--pink, #ea92ad)"
  ];

  function countParts(c) {
    const h = c.hidden_size, layers = c.num_hidden_layers;
    const d = h / c.num_attention_heads;
    const kv = c.num_key_value_heads * d;
    const experts = c.use_moe ? c.num_experts : 1;
    const chosen = c.use_moe ? c.num_experts_per_tok : 1;
    // model_minimind.py 第 100–105 行：投影均无偏置，两套头内归一化分别只占 d 个参数。
    const oneExpert = 3 * h * c.intermediate_size; // 第 139–146 行，门、上投影、下投影
    // 单件参数、件数。独立的输出表仅在解除共享后计入（第 246–247 行）。
    const rows = [
      ["词嵌入表", h * c.vocab_size, 1, 0],
      ["输出表（独立部分）", c.tie_word_embeddings ? 0 : h * c.vocab_size, 1, 0],
      ["查询 Q 与输出 O 投影", 2 * h * h, layers, 1],
      ["键 K 与值 V 投影", 2 * h * kv, layers, 1],
      ["查询与键的归一化", 2 * d, layers, 1],
      ["前馈网络（含全部专家）", oneExpert * experts, layers, 2],
      ["专家路由门", c.use_moe ? h * experts : 0, layers, 3], // 第 152–153 行
      ["层内两次归一化", 2 * h, layers, 4], // 第 187–188 行
      ["最终归一化", h, 1, 4] // 第 209 行
    ];
    const groups = [0, 0, 0, 0, 0];
    rows.forEach(([, amount, copies, group]) => { groups[group] += amount * copies; });
    const localTotal = groups.reduce((sum, amount) => sum + amount, 0);
    const engineCount = MM.engine?.countParams?.(c);
    const total = typeof engineCount === "number" ? engineCount : engineCount?.total ?? localTotal;
    const active = engineCount?.active ?? total - (experts - chosen) * oneExpert * layers;
    // model_minimind.py 第 120–124 行：键、值在复制给其他查询头之前就存进缓存。
    const cache = 2 * layers * kv * c.sequence * 2;
    return { rows, groups, total, active, cache };
  }

  function configError(c) {
    for (const [key, label, min, max] of fields) {
      if (!c.use_moe && (key === "num_experts" || key === "num_experts_per_tok")) continue;
      if (!Number.isInteger(c[key]) || c[key] < min || c[key] > max) {
        return [key, label + "需要是 " + min + " 至 " + formatInt(max) + " 的整数。"];
      }
    }
    if (c.hidden_size % c.num_attention_heads) {
      return ["num_attention_heads", "模型宽度必须能被查询头数整除，每个头才能分到相同数量的特征。"];
    }
    if (c.num_attention_heads % c.num_key_value_heads) {
      return ["num_key_value_heads", "查询头数必须是键值头数的整数倍，每个键值头才能分给同样多的查询头。"];
    }
    if ((c.hidden_size / c.num_attention_heads) % 2) {
      return ["num_attention_heads", "每个头的宽度必须是偶数，旋转位置编码要将前后两半的特征配对。"];
    }
    if (c.use_moe && c.num_experts_per_tok > c.num_experts) {
      return ["num_experts_per_tok", "每个词元选出的专家数不能超过专家总数。"];
    }
    return null;
  }

  // 每个节点都对应 model/model_minimind.py 中的实际位置，元组末尾是显示范围和重点行。
  const modules = {
    embedding: ["词嵌入", "Embedding", "embedding", "每个词元编号像一张借书证。模型拿着编号，去同一张表里取出代表这个词元的一行数字。", 203, 210, 206],
    norm1: ["归一化", "RMSNorm", "rmsnorm", "像把声音调到相近的音量，先稳住每行数字的大小，再送进注意力。", 191, 198, 194],
    attention: ["注意力", "Attention", "attention", "把当前位置当作提问者。Q 提问，K 帮它找到相关位置，V 提供内容，O 把各头的结果汇合。", 98, 105, 100],
    headnorm: ["头内归一化", "q_norm · k_norm", "rmsnorm", "提问与检索之前，Q 和 K 各自调节尺度。一个查询头里的所有位置共用同一组刻度。", 113, 119, 117],
    rope: ["位置旋转", "RoPE", "rope", "像给每个词元配一根指针，位置越靠后，指针按频率转得越远。两根指针之间的夹角带有距离信息。", 117, 123, 119],
    add1: ["加回原信息", "残差连接", "forward", "注意力交回一份补充意见，加到原先的记录上，下一道工序仍能读到之前的内容。", 191, 199, 197],
    norm2: ["再归一化", "RMSNorm", "rmsnorm", "进入前馈网络前再调整一次尺度。这次有自己的一套刻度，可以在训练时单独学习。", 185, 189, 188],
    ffn: ["前馈网络", "SwiGLU FFN", "ffn", "每个位置独立整理自己的笔记。一路提取特征，另一路像门一样决定保留多少，再把结果收回原来的宽度。", 139, 146, 146],
    moe: ["混合专家", "MoE", "moe", "路由门像分诊台，给每个词元挑几位专家。所有专家都占存储，只有当次被选中的专家参与整理这份笔记。", 149, 160, 160],
    add2: ["再次相加", "残差连接", "forward", "把前馈网络整理出的内容加回主记录。一层至此完成，后续层各自带着另一组学到的参数继续。", 191, 199, 198],
    finalnorm: ["最终归一化", "RMSNorm", "rmsnorm", "走完所有层，再统一一次刻度，为词表中的下一词候选打分做准备。", 226, 236, 235],
    head: ["词表打分", "lm_head", "embedding", "把当前记录与词表中每个候选比较，得出一列分数。默认和入口共用一张表，一份参数承担查词和打分两项工作。", 241, 248, 247]
  };
  const lineNotes = {
    100: "查询投影的输出宽度等于头数乘每头宽度，bias=False 表示这张表没有额外偏置。",
    117: "q_norm 和 k_norm 分别处理查询和键的最后一维，每个模块只学每头宽度那么多个数。",
    119: "把相应位置的余弦和正弦传给旋转函数，同时处理查询和键。",
    146: "逐项相乘实现门控，最后的 down_proj 把特征收回模型宽度。",
    160: "topk 按路由分数选出指定数量的专家编号，并保留它们的权重。",
    188: "这一行创建第二套 RMSNorm 权重，和进入注意力前的那一套分别学习。",
    194: "先把主记录交给 input_layernorm，再将结果送进注意力。",
    197: "注意力的输出与先前保存的 residual 逐项相加。",
    198: "前馈分支接收归一化后的记录。它的输出再加回原记录，且维度保持一致。",
    206: "nn.Embedding 的两个参数决定表有几行，以及每行有几个数字。",
    235: "循环走完所有层，立刻对最终的隐藏向量做一次归一化。",
    247: "打开共享开关时，这行赋值让词嵌入表与输出头指向同一份权重。"
  };
  function svg(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function architecture(onSource, showSource) {
    const panel = MM.ui.card("一个词元怎样穿过模型");
    panel.append(el("p", "muted", "顺着箭头读。点选模块可以看到它处理什么，也可以沿下方入口深入这一章。"));
    const wrap = el("div", "ov-map-wrap");
    const drawing = svg("svg", { viewBox: "0 0 842 278", role: "group", "aria-label": "MiniMind 结构图", class: "ov-map" });
    wrap.append(drawing);
    const detail = el("div", "ov-details panel");
    const copy = el("div"), title = el("strong"), explanation = el("p");
    copy.append(title, explanation);
    const link = el("a", "btn btn-quiet", "前往模块章节 →");
    const sourceButton = el("button", "btn btn-quiet", "查看这段源码 ↓");
    sourceButton.type = "button";
    sourceButton.addEventListener("click", () => {
      select(current);
      showSource();
    });
    const actions = el("div", "ov-presets");
    actions.append(link, sourceButton);
    detail.append(copy, actions);
    panel.append(wrap, detail);

    const lineColor = "var(--muted, #95a9af)";
    const nodeFill = "var(--panel, #19252d)";
    const textColor = "var(--text, #eaf4f4)";
    const group = svg("rect", { x: 171, y: 12, width: 660, height: 209, rx: 14, fill: nodeFill, "fill-opacity": ".55", stroke: lineColor, "stroke-opacity": ".42", "stroke-dasharray": "5 4" });
    const layerLabel = svg("text", { x: 189, y: 34, fill: colors[0], "font-size": 13, "font-weight": 650 });
    drawing.append(group, layerLabel);
    const defs = svg("defs", {});
    const marker = svg("marker", { id: "ov-arrow", markerWidth: 7, markerHeight: 7, refX: 6, refY: 3.5, orient: "auto" });
    marker.append(svg("path", { d: "M0 0 7 3.5 0 7", fill: lineColor }));
    defs.append(marker);
    drawing.append(defs);
    ["M147 81 H187", "M320 81 H350", "M609 81 H660", "M730 108 V148",
      "M664 177 H562", "M409 177 H324", "M189 177 H149", "M82 205 V225"].forEach(d =>
      drawing.append(svg("path", { d, stroke: lineColor, fill: "none", "stroke-width": 1.6, "marker-end": "url(#ov-arrow)" }))
    );
    const nodes = new Map();
    let current = "embedding", expertMode = false;
    function select(name) {
      current = name;
      const [label, code, chapter, description, start, end, line] = modules[name];
      for (const [id, button] of nodes) {
        const selected = id === name || (id === "ffn" && name === "moe");
        button.classList.toggle("selected", selected);
        button.setAttribute("aria-pressed", String(selected));
      }
      title.textContent = label + " · " + code;
      explanation.textContent = description;
      link.href = "#/" + chapter;
      link.setAttribute("aria-label", "前往" + label + "对应章节");
      onSource(start, end, line, lineNotes[line]);
    }
    function node(key, x, y, width, height, color, compact = false) {
      const [label, code] = modules[key];
      const button = svg("g", { class: "ov-module", role: "button", tabindex: 0, "aria-label": label + " " + code });
      button.append(svg("title", {}, label + " · " + code));
      button.append(svg("rect", { x, y, width, height, rx: compact ? 6 : 9, fill: nodeFill, stroke: color, "stroke-opacity": ".73" }));
      const middle = x + width / 2;
      const labelNode = svg("text", { x: middle, y: y + (compact ? 14 : 23), fill: compact ? color : textColor, "font-size": compact ? 12 : 15, "font-weight": 650, "text-anchor": "middle" }, compact ? code : label);
      const codeNode = svg("text", { x: middle, y: y + 42, fill: color, "font-size": 11, "text-anchor": "middle" }, code);
      button.append(labelNode);
      if (!compact) button.append(codeNode);
      const choose = () => select(key === "ffn" && expertMode ? "moe" : key);
      button.addEventListener("click", choose);
      button.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          choose();
        }
      });
      drawing.append(button);
      nodes.set(key, button);
      return [labelNode, codeNode];
    }
    node("embedding", 17, 54, 130, 54, colors[0]);
    node("norm1", 190, 54, 130, 54, colors[4]);
    const [, projections] = node("attention", 353, 46, 256, 54, colors[1]);
    projections.textContent = "Attention · Q / K / V / O";
    node("headnorm", 353, 104, 160, 20, colors[4], true);
    node("rope", 518, 104, 91, 20, colors[3], true);
    node("add1", 664, 54, 132, 54, colors[0]);
    node("norm2", 664, 150, 132, 54, colors[4]);
    const [ffnLabel, ffnCode] = node("ffn", 409, 150, 150, 54, colors[2]);
    node("add2", 190, 150, 130, 54, colors[0]);
    node("finalnorm", 17, 150, 130, 54, colors[4]);
    node("head", 17, 226, 130, 50, colors[0]);
    const sharing = svg("text", { x: 174, y: 256, fill: lineColor, "font-size": 13 });
    drawing.append(sharing);
    select(current);
    return {
      panel,
      update(c) {
        layerLabel.textContent = "重复计算层 × " + (c.num_hidden_layers || "…");
        sharing.textContent = c.tie_word_embeddings ? "输出头和词嵌入共用同一张表" : "输出头和词嵌入各用一张表";
        if (expertMode === c.use_moe) return;
        expertMode = c.use_moe;
        const [label, code] = modules[expertMode ? "moe" : "ffn"];
        ffnLabel.textContent = label;
        ffnCode.textContent = code;
        const button = nodes.get("ffn");
        button.setAttribute("aria-label", label + " " + code);
        button.querySelector("title").textContent = label + " · " + code;
        if (current === "ffn" || current === "moe") select(expertMode ? "moe" : "ffn");
      }
    };
  }

  function numberField(key, title, min, max, explanation) {
    const label = el("label", "field ov-control");
    const input = el("input");
    Object.assign(input, { name: key, type: "number", min, max, step: 1, title: explanation });
    const hint = el("small", "muted", key);
    label.append(el("span", "", title), input, hint);
    return { label, input };
  }

  function resultsArea() {
    const section = el("div", "ov-results");
    const metrics = el("div", "ov-metrics");
    const stack = el("div", "ov-stack");
    stack.setAttribute("aria-hidden", "true");
    const legend = el("div", "ov-legend");
    const cacheNote = el("p", "muted");
    const tableBox = el("details", "ov-table");
    tableBox.append(el("summary", "", "展开每层参数明细"));
    const table = el("table", "ov-breakdown");
    const header = table.createTHead().insertRow();
    for (const name of ["模块", "单层或单表", "份数", "合计"]) {
      const th = el("th", "", name);
      th.scope = "col";
      header.append(th);
    }
    const body = table.createTBody();
    tableBox.append(el("p", "muted", "各个重复层结构相同。“份数”是这个模块在整台模型里出现的次数。"), table);
    section.append(metrics, cacheNote, el("h3", "", "参数用在哪里"), stack, legend, tableBox);
    return {
      section,
      update(c) {
        const { rows, groups, total, active, cache } = countParts(c);
        metrics.replaceChildren(
          MM.ui.metric("总参数量", millions(total), formatInt(total) + " 个参数"),
          MM.ui.metric("每个词元的激活参数量", millions(active), formatInt(active) + " 个参数"),
          MM.ui.metric("权重显存", mebibytes(total * 2), "半精度 FP16，每个参数 2 字节"),
          MM.ui.metric("键值缓存 KV Cache", mebibytes(cache), "单条序列 · " + formatInt(c.sequence) + " 个词元")
        );
        const d = c.hidden_size / c.num_attention_heads;
        const sharing = c.num_attention_heads / c.num_key_value_heads;
        cacheNote.textContent = "每组 " + sharing + " 个查询头使用一份键和值，减少键值头就能让多个查询头共享缓存，这叫分组查询注意力 (GQA)。每个头有 " + d +
          " 个数，缓存按键、值两份 × 层数 × 序列长度 × 键值头数 × 每头宽度 × 2 字节估算。";
        stack.replaceChildren();
        legend.replaceChildren();
        const names = ["词表", "注意力", c.use_moe ? "专家网络" : "前馈网络", "路由门", "层归一化"];
        groups.forEach((amount, index) => {
          if (!amount) return;
          const percent = 100 * amount / total;
          const segment = el("span");
          segment.style.background = colors[index];
          segment.style.width = percent + "%";
          stack.append(segment);
          const item = el("span");
          const dot = el("i", "ov-swatch");
          dot.style.background = colors[index];
          const share = percent < .01 ? "小于 0.01%" : percent.toFixed(percent < 1 ? 2 : 1) + "%";
          item.append(dot, document.createTextNode(names[index] + " " + share));
          legend.append(item);
        });
        body.replaceChildren();
        rows.forEach(([label, value, copies]) => {
          const row = body.insertRow();
          const th = el("th", "", label);
          th.scope = "row";
          row.append(th);
          [value, copies, value * copies].forEach(number => {
            row.insertCell().textContent = formatInt(number);
          });
        });
      }
    };
  }

  function calculator(map, onCountSource, onPresetSource) {
    const panel = MM.ui.card("参数计算器");
    panel.append(el("p", "muted", "参数是训练时能被调节的数字。先选一个仓库里的模型，再改一项，看看哪部分变大。M 表示一百万。"));
    const presetBar = el("div", "ov-presets");
    const reference = el("p", "muted");
    const readme = el("button", "btn btn-quiet", "查看仓库参数表 ↓");
    readme.type = "button";
    readme.addEventListener("click", () => onPresetSource(currentPreset));
    const references = el("div", "ov-reference");
    references.append(reference, readme);
    const controls = el("div", "ov-fields");
    const inputs = {};
    for (const [name, title, min, max, explanation] of fields) {
      const { label, input } = numberField(name, title, min, max, explanation);
      controls.append(label);
      inputs[name] = input;
    }
    let auto = true, useMoE = false, tie = true, sequence = 1024, currentPreset = 0;
    const switches = el("div", "ov-presets");
    const toggle = (label, checked, change) => {
      const field = MM.ui.toggle({ label, checked, onChange(value) { change(value); update(); } });
      switches.append(field);
      return field.querySelector("input");
    };
    const autoBox = toggle("随模型宽度自动计算前馈宽度", auto, value => { auto = value; });
    const moeBox = toggle("启用混合专家 (MoE)", useMoE, value => { useMoE = value; });
    const tieBox = toggle("输入与输出共享词表权重", tie, value => { tie = value; });
    const sequenceSlider = MM.ui.slider({
      label: "缓存模拟 · 序列长度（词元数）", min: 1, max: 32768, value: sequence,
      format: formatInt, onChange(value) { sequence = value; update(); }
    });
    const errorNode = el("p", "ov-error");
    errorNode.id = "ov-error";
    errorNode.setAttribute("role", "alert");
    const results = resultsArea();
    const sourceButton = el("button", "btn btn-quiet", "查看激活参数的计数源码 ↓");
    sourceButton.type = "button";
    sourceButton.addEventListener("click", onCountSource);
    panel.append(presetBar, references, controls, switches, sequenceSlider, errorNode, results.section, sourceButton);
    function applyPreset(index) {
      currentPreset = index;
      const spec = { ...defaults, ...presets[index].config };
      auto = spec.intermediate_size === undefined;
      autoBox.checked = auto;
      useMoE = moeBox.checked = spec.use_moe;
      tie = tieBox.checked = spec.tie_word_embeddings;
      for (const [name] of fields) inputs[name].value = spec[name] ?? autoWidth(spec.hidden_size);
      update();
    }
    const buttons = presets.map((preset, index) => {
      const button = el("button", "btn", preset.name + " · " + preset.label);
      button.type = "button";
      button.addEventListener("click", () => applyPreset(index));
      presetBar.append(button);
      return button;
    });
    Object.entries(inputs).forEach(([key, input]) => {
      input.addEventListener("input", () => {
        if (key === "intermediate_size") auto = autoBox.checked = false;
        update();
      });
    });
    function update() {
      if (auto) {
        const hidden = inputs.hidden_size.valueAsNumber;
        inputs.intermediate_size.value = Number.isFinite(hidden) && hidden > 0 ? autoWidth(hidden) : "";
      }
      inputs.num_experts.disabled = inputs.num_experts_per_tok.disabled = !useMoE;
      const c = { use_moe: useMoE, tie_word_embeddings: tie, sequence };
      for (const [key] of fields) {
        c[key] = inputs[key].valueAsNumber;
        inputs[key].removeAttribute("aria-invalid");
        inputs[key].removeAttribute("aria-describedby");
      }
      const preset = presets[currentPreset];
      const expected = { ...defaults, ...preset.config };
      expected.intermediate_size ??= autoWidth(expected.hidden_size);
      const same = Object.keys(expected).every(key => expected[key] === c[key]);
      buttons.forEach((button, index) => {
        const selected = same && index === currentPreset;
        button.setAttribute("aria-pressed", String(selected));
        button.classList.toggle("btn-primary", selected);
      });
      reference.textContent = (same ? "仓库参数表列出 " : "已调整。参考预设为 ") + preset.name + "（" + preset.label + "）。" +
        (currentPreset >= 2 ?
          "这里用中间宽度 " + formatInt(expected.intermediate_size) + " 对照历史规格，并用当前源码计数。" :
          "默认前馈宽度取模型宽度的 π 倍，再向上凑到 64 的倍数。");
      map.update(c);
      const error = configError(c);
      errorNode.hidden = !error;
      results.section.hidden = Boolean(error);
      errorNode.textContent = error?.[1] || "";
      if (error) {
        inputs[error[0]].setAttribute("aria-invalid", "true");
        inputs[error[0]].setAttribute("aria-describedby", errorNode.id);
      } else {
        results.update(c);
      }
    }
    applyPreset(0);
    return panel;
  }

  MM.registerChapter({
    id: "overview", order: 1, group: "入门", title: "全景图 & 参数计算器",
    subtitle: "跟着一个词元穿过整台模型，数一数每道工序需要多少参数。",
    render(container) {
      const main = el("div", "ov-main");
      const analogy = MM.ui.card("一句话理解",
        el("p", "ov-analogy", "把模型想成一间接力编辑室。每一层先翻阅上文，再修改手里的笔记，最后交给词表，给可能接下去的词元 (token) 逐个打分。词元是模型一次读的一小段文字。")
      );
      const code = el("div");
      const source = MM.ui.card("对应源码", code);
      source.tabIndex = -1;
      const map = architecture((start, end, line, note) => {
        code.replaceChildren(MM.codeview.create(modelPath, { start, end, highlight: [line], notes: { [line]: note } }));
      }, () => source.focus());
      const parameters = calculator(map, () => {
        code.replaceChildren(MM.codeview.create("trainer/trainer_utils.py", {
          start: 20, end: 30, highlight: [21, 27, 28],
          notes: { 21: "遍历模型里的参数，把每一份权重的大小相加。", 28: "保留公共部分，再加上本次被选中的专家参数。" }
        }));
        source.focus();
      }, index => {
        const line = [577, 578, 579, 581][index];
        code.replaceChildren(MM.codeview.create("README.md", {
          start: 575, end: 581, highlight: [line],
          notes: { [line]: "仓库在这里列出 " + presets[index].name + " 的参数规模、词表大小、层数与注意力头数。" }
        }));
        source.focus();
      });
      main.append(analogy, map.panel, parameters, source, MM.ui.tasks([
        { question: "从 minimind-3 出发，把键值头数从 4 改到 1，缓存怎样变化？",
          answer: "序列长度固定时，每层保存的键和值都只剩原来的四分之一。查询头仍有 8 个，现在它们共用 1 组键和值。" },
        { question: "选中四专家预设，把每个词元选的专家数从 1 改到 2。哪个计数会变？",
          answer: "专家已经全部装进模型，总参数量保持原值。每个词元多经过一位专家，激活参数量随之上升。" },
        { question: "选回 minimind-3，再关掉词表共享，要多存多少个数字？",
          answer: "输出端需要单独建表，多出 6,400 × 768 = 4,915,200 个参数。半精度下每个数占 2 字节，权重多占约 9.38 MiB。" }
      ]), MM.ui.next("tokenizer", "词元从词表出发，经过一层层整理，回到词表打分。下一章从一句真实的中文开始，看它是怎样变成编号的。"));
      container.append(main);
    },
    destroy() {}
  });
})(globalThis.MM);
