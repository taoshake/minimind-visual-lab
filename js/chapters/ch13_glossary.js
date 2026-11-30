// 第十三章：检索中英文术语，用同一套 MiniMind-3 权重对照整段阅读与缓存续写的张量形状。
(() => {
  'use strict';
  const MM = globalThis.MM;
  const { el, icon, card, link, slider, toggle, select, tasks } = MM.ui;
  const modelPath = 'model/model_minimind.py';
  const chapterNames = {
    tokenizer: '分词器', embedding: '词嵌入', rmsnorm: '归一化', rope: '旋转位置编码',
    attention: '注意力与缓存', ffn: '前馈网络', moe: '混合专家', forward: '前向传播',
    overview: '全景图与参数', sampling: '生成与采样', trainlab: '训练实验室', pipeline: '训练流水线'
  };

  // 顺序沿学习路线排列；每项给出中文、英文、直观解释、主讲章节，可额外列出可检索的源码拼写。
  const terms = [
    ['词元', 'Token', '模型一次读取或生成的文字单位，可以是一个词、半个词，甚至只是一个字节。', 'tokenizer', '标记'],
    ['分词器', 'Tokenizer', '把文字拆成词元并换成编号，生成后再把一串编号拼回文字。', 'tokenizer'],
    ['词表', 'Vocabulary', '分词器的编号簿，每个词元有一个固定位置，模型最后也按这个顺序给候选打分。', 'tokenizer', 'vocab_size'],
    ['字节对编码', 'Byte Pair Encoding · BPE', '从字节出发，按学到的合并顺序，把相邻的小片段拼成词表里的大片段。', 'tokenizer'],
    ['特殊词元', 'Special Token', '有些编号专门做标记，例如 <|im_end|> 告诉模型这一条消息结束了。', 'tokenizer', 'BOS EOS'],
    ['聊天模板', 'Chat Template', '给每条消息添上角色和边界，让同一句话作为提问或回答时有不同的上下文。', 'tokenizer', 'chat_template'],
    ['填充', 'Padding · PAD', '把较短的样本补到同一长度，方便多条样本排成一批。', 'pipeline', 'pad_token_id'],
    ['词嵌入', 'Embedding', '用词元编号去学习得到的表里取一行数字，作为这个位置进入模型时的第一份记录。', 'embedding', 'embed_tokens'],
    ['向量', 'Vector', '一串有固定顺序的数字，可以记录同一个词元的许多不同特征。', 'embedding'],
    ['权重共享', 'Weight Tying', 'MiniMind 的输入端和输出端共用一张表，训练一次更新会同时影响查词和打分。', 'embedding', 'tie_word_embeddings'],
    ['张量', 'Tensor', '按一个或多个方向排列的数字容器，例如两句话各有五个编号，就能排成两行五列。', 'forward'],
    ['张量形状', 'Shape', '方括号里从左到右写出每个方向的长度，例如 [2, 5, 768] 表示两条样本、各五个位置、每处 768 个数。', 'forward', '维度 轴'],
    ['隐藏状态', 'Hidden State', '一个词元经过当前层时携带的数字记录，会随它读到的上文改变。', 'forward', 'hidden_states'],
    ['隐藏宽度', 'Hidden Size', '每个位置能携带多少个特征，默认 MiniMind-3 的一份记录有 768 个数。', 'overview', 'hidden_size'],
    ['均方根归一化', 'Root Mean Square Normalization · RMSNorm', '先按一行数字的均方根调节整体幅度，再用每个维度学到的系数调整它。', 'rmsnorm', 'rms_norm_eps'],
    ['预归一化', 'Pre-Norm', '先调整一份记录的数值尺度，再让它进入注意力或前馈分支。', 'rmsnorm', 'input_layernorm post_attention_layernorm'],
    ['旋转位置编码', 'Rotary Position Embedding · RoPE', '用所在位置决定旋转角，让查询与键的相似程度含有两者相距多远的信息。', 'rope', 'rope_theta'],
    ['长上下文缩放', 'YaRN', '按频率调整旋转的快慢，让部分维度在更长的文本中仍能区分位置。', 'rope', 'rope_scaling'],
    ['自注意力', 'Self-Attention', '同一句话里，每个位置按相关程度从可见位置取回信息。', 'attention'],
    ['查询', 'Query · Q', '当前位置发出的检索向量，拿它与各个可见位置的键比较，就知道该多看哪里。', 'attention', 'q_proj xq'],
    ['键', 'Key · K', '每个位置提供的检索线索，用来和查询计算匹配分数。', 'attention', 'k_proj xk'],
    ['值', 'Value · V', '每个位置实际提供的内容，最后按各处的注意力权重加在一起。', 'attention', 'v_proj xv'],
    ['注意力头', 'Attention Head', '一组独立的查询通道可以寻找一种关联，多组头从不同角度读取同一段话。', 'attention', 'head_dim num_attention_heads'],
    ['分组查询注意力', 'Grouped Query Attention · GQA', '让多个查询头共用一组键和值，MiniMind-3 每两个查询头共用一组。', 'attention', 'repeat_kv num_key_value_heads'],
    ['因果掩码', 'Causal Mask', '计算某个位置的预测时，把它后面的词元遮住，使它只能读到自己和上文。', 'attention'],
    ['键值缓存', 'KV Cache', '续写时把每层已算好的键和值留下，新词元直接读取上文并把自己的键值接在末尾。', 'attention', 'past_key_values cache 缓存推理'],
    ['概率归一化', 'Softmax', '把各候选分数换成总和为 1 的概率，分数越高的候选得到的份额越大。', 'attention'],
    ['前馈网络', 'Feed-Forward Network · FFN', '在每个词元自己的记录内展开、筛选并组合特征，然后收回原来的宽度。', 'ffn', 'mlp FeedForward'],
    ['门控激活', 'SwiGLU', '一条支路产生经过 SiLU 的门值，逐项乘到另一条支路上，决定每个通道传出多少。', 'ffn', 'gate_proj up_proj down_proj'],
    ['平滑激活函数', 'SiLU · Swish', '把每个数乘以一个随它增大的开门系数，让小的负数也能传过去一部分。', 'ffn'],
    ['中间宽度', 'Intermediate Size', '前馈网络暂时展开的通道数，MiniMind-3 默认把每个位置从 768 维展开到 2432 维。', 'ffn', 'intermediate_size'],
    ['混合专家', 'Mixture of Experts · MoE', '让不同词元走进被选中的前馈网络，再按分配的权重合并专家的输出。', 'moe', 'use_moe'],
    ['路由器', 'Router', '给每个词元在各专家处打分，按分数选出要请的专家。', 'moe', 'gate'],
    ['负载均衡损失', 'Load-Balancing Auxiliary Loss', '当路由概率和实际分配都集中在少数专家时，会增加训练代价，促使分工更均衡。', 'moe', 'aux_loss'],
    ['激活参数量', 'Active Parameters', '单个词元走过一条处理路径时实际涉及的参数量，在混合专家模型里通常只涉及部分专家。', 'overview'],
    ['残差连接', 'Residual Connection', '把分支算出的补充信息逐项加回原来的记录，让每层都能在已有内容上修改。', 'forward', 'residual'],
    ['前向传播', 'Forward Pass', '让词元编号依次经过各层，最终得到每个位置对下一词元的分数。', 'forward', 'forward'],
    ['输出头', 'Language Modeling Head', '将最后一层的记录投向整张词表，为每一个可能的下一词元产生一个分数。', 'forward', 'lm_head'],
    ['候选分数', 'Logits', '模型对词表中各候选给出的原始分数，经概率归一化后才能读成概率。', 'sampling', '对数几率'],
    ['采样温度', 'Temperature', '抽样前先将每个候选的分数除以温度，温度低时高分候选更突出，温度高时机会更分散。', 'sampling'],
    ['前 k 项采样', 'Top-k Sampling', '以第 k 高的分数为门槛，去掉更低的候选，再从留下的候选抽样。', 'sampling', 'top_k'],
    ['核采样', 'Top-p · Nucleus Sampling', '从高到低累加候选概率，保留到累计概率跨过设定门槛的那个候选。', 'sampling', 'top_p'],
    ['重复惩罚', 'Repetition Penalty', '系数大于 1 时调低已经出现过的词元分数，减少续写重复用词的倾向。', 'sampling', 'repetition_penalty'],
    ['贪心解码', 'Greedy Decoding', '每一步都挑当前分数最高的词元接在末尾。', 'sampling', 'argmax do_sample'],
    ['批大小', 'Batch Size', '一次训练或推理同时处理多少条样本，通常用 B 表示。', 'trainlab', 'batch_size'],
    ['序列长度', 'Sequence Length', '一条记录沿文字方向有多少个词元位置，常用 T 表示。', 'trainlab', 'seq_len'],
    ['交叉熵', 'Cross-Entropy · CE', '看模型分给正确词元的概率来计错，给正确答案的概率越低，损失越大。', 'trainlab', 'cross_entropy'],
    ['梯度', 'Gradient', '描述每个参数稍微改变时损失会怎样变，优化器据此决定下次把参数往哪里调。', 'trainlab', 'grad'],
    ['学习率', 'Learning Rate', '控制一次参数更新能迈多大一步，仓库用余弦曲线在训练过程中逐渐缩小步幅。', 'trainlab', 'get_lr'],
    ['梯度裁剪', 'Gradient Clipping', '当整体梯度过大时，把所有梯度按同一比例缩小，使这一步更平稳。', 'trainlab', 'grad_clip'],
    ['自适应优化器', 'AdamW', '参照过去多步的梯度调整各参数的步幅，并单独施加权重衰减。', 'trainlab'],
    ['预训练', 'Pretraining', '读大量文本并反复猜下一个词元，从预测错误中学习语言规律。', 'pipeline', 'Pretrain'],
    ['监督微调', 'Supervised Fine-Tuning · SFT', '把示范对话交给模型，对助手应该接着生成的词元逐个计算损失。', 'pipeline', 'Full SFT'],
    ['损失掩码', 'Loss Mask', '给每个目标位置标出是否计分，训练标签里的 -100 表示这道题跳过。', 'pipeline', 'labels ignore_index'],
    ['低秩适配', 'Low-Rank Adaptation · LoRA', '冻结原有权重，只学习两张小表叠加出的修正，秩越高可调整的方向越多。', 'pipeline', 'rank'],
    ['直接偏好优化', 'Direct Preference Optimization · DPO', '比较同题的优选与落选回答，让模型相对参考模型更偏向优选一方。', 'pipeline', 'chosen rejected beta'],
    ['近端策略优化', 'Proximal Policy Optimization · PPO', '一边估计回答的预期收益，一边根据实际表现调整策略，用裁剪限制过大的更新动机。', 'pipeline', 'clip_epsilon'],
    ['组相对策略优化', 'Group Relative Policy Optimization · GRPO', '给同一问题的多条回答打分，用组内相对表现决定哪些回答值得加强。', 'pipeline', 'grouped_rewards'],
    ['优势', 'Advantage', '表示一个选择比参照水平好多少，正值通常鼓励模型更常作出这个选择。', 'pipeline', 'advantages'],
    ['参考模型', 'Reference Model', '保留一份固定策略，训练时用它衡量当前模型对回答的偏好偏移了多少。', 'pipeline', 'ref_model'],
    ['相对熵', 'Kullback–Leibler Divergence · KL', '衡量用一种概率分布代替另一种的代价，交换两者的次序可能得到不同结果。', 'pipeline', 'KL散度'],
    ['知识蒸馏', 'Knowledge Distillation', '让学生学习教师对多个候选的概率分配，从正确答案之外的候选也获得线索。', 'pipeline', 'teacher student']
  ];

  // 尺寸按 model/model_minimind.py:12–30 的默认配置填写，张量轴序按下列每行引用的前向实现。
  // N 是本次查询长度，K 是可读的全部位置。每行单独解释它们，避免把缓存长度错当成查询长度。
  const tensors = [
    ['input', '输入编号', 'input_ids', 'B N', 215, '每条样本本次送入几个编号。'],
    ['padding', '输入可见标记（可选）', 'attention_mask', 'B K', 130, '标出各样本哪些位置属于正文。续写时也包含缓存里的位置。'],
    ['hidden', '词嵌入输出', 'hidden_states', 'B N H', 219, '每个编号查得一行 768 维记录。'],
    ['qproj', '尚未分头的查询', 'q_proj(x)', 'B N H', 113, '每个位置产生 768 个数，再分成 8 组。'],
    ['kvproj', '尚未分头的键、值（各一份）', 'k_proj(x) / v_proj(x)', 'B N C', 113, '每个位置产生两份 384 维记录，两份都各自分成 4 组。'],
    ['q', '分头后的查询', 'xq', 'B N Q D', 114, '末两轴是 8 个查询头、每头 96 个数。'],
    ['kv', '新算的键、值（各一份）', 'xk / xv', 'B N G D', 115, '每个新位置只计算 4 个键头和 4 个值头。'],
    ['rope', '本次用的位置表（各一份）', 'cos / sin', 'N D', 224, '按本次位置取行，同一张小表用于所有样本和头。'],
    ['cache', '每层缓存的键、值（各一份）', 'past_kv', 'B K G D', 123, '缓存取自扩展头数之前，存下上文和本次输入的键值。'],
    ['qhead', '交换轴后的查询', 'xq.transpose', 'B Q N D', 124, '把头轴移到第二位，让每个头各自计算。'],
    ['repeat', '扩展并换轴的键、值（各一份）', 'repeat_kv', 'B Q K D', 124, '每个键值头供两个查询头读取，计算时头数对齐。'],
    ['scores', '注意力分数与概率（各一份）', 'scores / softmax', 'B Q N K', 128, '每个新位置有一行，对可读的每个位置有一列。'],
    ['mask', '本段的因果掩码', 'torch.full(...).triu(1)', 'N N', 129, '同一张上三角遮罩加到分数的末尾几列，已缓存的上文仍然可见。'],
    ['context', '各头读回的内容', 'softmax(scores) @ xv', 'B Q N D', 131, '用每行注意力权重把所有可见位置的值加在一起。'],
    ['merged', '合头与输出投影', 'o_proj(output)', 'B N H', 133, '把八份 96 维结果拼回 768 维，再投影。'],
    ['ffn', '门值、上投影及其乘积（各一份）', 'gate_proj / up_proj', 'B N I', 146, '前馈支路把每个位置临时展开到 2432 维。'],
    ['residual', '两次相加后的残差流', 'hidden_states', 'B N H', 198, '每个分支交回同样宽的向量，才能逐项加回原记录。'],
    ['final', '最终归一化输出', 'self.norm', 'B N H', 235, '八层之后再调节每个位置的尺度。'],
    ['logits', '词表候选分数', 'logits', 'B N V', 253, '每个新位置都给 6400 个词元打分，生成时读取末行。'],
    ['next', '生成时末位的分数', 'outputs.logits[:, -1]', 'B V', 273, '取最后一个位置后，每条样本只剩一行候选分数。'],
    ['labels', '训练标签', 'labels', 'B N', 256, '训练时每个位置配一个目标，模型内部把目标向后取一位。'],
    ['shiftlogits', '移位后的候选分数', 'logits[..., :-1, :]', 'B S V', 256, '末位后面已经没有目标，去掉末位的分数再计训练损失。'],
    ['shift', '移位后的目标', 'labels[..., 1:]', 'B S', 256, '丢掉首个标签，与去掉末行的预测逐位对应。'],
    ['loss', '交叉熵损失', 'loss', '', 257, '有效位置的损失取平均，得到一个标量。']
  ];
  const weights = [
    ['wordtable', '共享的查词表与输出权重', 'embed_tokens / lm_head', 'V H', 247, '6400 个词元各占一行，入口查词与出口打分用同一份参数。'],
    ['wqo', '查询与输出投影（各一份）', 'q_proj / o_proj', 'H H', 100, '每层各有两张方表，输入和输出宽度都是 768。'],
    ['wkv', '键与值投影（各一份）', 'k_proj / v_proj', 'C H', 101, '4 个键值头各宽 96，故每张表有 384 行。'],
    ['wnorm', '头内归一化权重（各一份）', 'q_norm / k_norm', 'D', 104, '沿每个头的最后一维缩放，所有同类头共用 96 个刻度。'],
    ['wnorm2', '层内归一化权重（各一份）', 'input_layernorm / post_attention_layernorm', 'H', 188, '每层各有两条 768 维的缩放向量。'],
    ['wnorm3', '最终归一化权重', 'model.norm', 'H', 209, '所有层处理完之后再用一条独立的缩放向量。'],
    ['wup', '门控与上投影（各一份）', 'gate_proj / up_proj', 'I H', 140, 'PyTorch 按「输出宽度、输入宽度」排列线性层的权重。'],
    ['wdown', '下投影', 'down_proj', 'H I', 141, '把前馈分支的 2432 个通道重新组合成 768 个。'],
    ['ropebuffer', '旋转位置缓冲表（各一份）', 'freqs_cos / freqs_sin', 'M D', 210, '提前算好每个位置的旋转刻度，训练不会更新这两张表。']
  ];

  function addStyle() {
    if (document.getElementById('style-glossary')) return;
    const style = el('style');
    style.id = 'style-glossary';
    style.textContent = `
      .glossary-intro {background:linear-gradient(110deg,color-mix(in srgb,var(--mint) 8%,var(--surface)),var(--surface))}
      .glossary-intro h2 {font-size:12px;color:var(--mint);letter-spacing:.05em}
      .glossary-intro p {font-size:clamp(16px,1.5vw,20px);line-height:1.65}
      .glossary-workbench {padding:0;overflow:hidden}
      .glossary-modes {display:flex;gap:6px;padding:10px 14px;background:var(--panel);border-bottom:1px solid var(--border)}
      .glossary-mode {display:inline-flex;align-items:center;gap:8px;border:1px solid transparent;border-radius:7px;padding:8px 15px;background:transparent;color:var(--muted);font:600 14px var(--sans);cursor:pointer}
      .glossary-mode[aria-pressed=true] {border-color:color-mix(in srgb,var(--mint) 38%,var(--border));background:color-mix(in srgb,var(--mint) 10%,var(--panel));color:var(--mint)}
      .glossary-panel {padding:clamp(16px,2vw,26px)}
      .glossary-panel h2 {margin:0 0 7px}
      .glossary-panel > p {margin:0 0 15px;color:var(--muted)}
      .glossary-search-controls {display:grid;grid-template-columns:2fr 1fr;align-items:end;gap:16px}
      .glossary-results {display:flex;justify-content:space-between;align-items:center;gap:12px;margin:12px 0 7px;color:var(--muted);font-size:13px;min-height:32px}
      .glossary-reset,.glossary-line {background:transparent;color:var(--mint);cursor:pointer;font:inherit;border:0;padding:3px 4px}
      .glossary-reset:hover,.glossary-line:hover,.glossary-jump:hover {text-decoration:underline}
      .glossary-list,.glossary-table-wrap {max-height:34rem;overflow:auto;scrollbar-width:thin;scrollbar-color:var(--border) var(--panel);border:1px solid var(--border);border-radius:9px}
      .glossary-entry {display:grid;grid-template-columns:minmax(170px,1.05fr) minmax(180px,2fr) auto;align-items:center;gap:16px;padding:13px 15px;border-bottom:1px solid var(--line-soft)}
      .glossary-entry:last-child {border:0}
      .glossary-entry:nth-child(odd),.glossary-table tbody tr:nth-child(odd) {background:var(--panel)}
      .glossary-word {display:grid;gap:2px}
      .glossary-word strong {color:var(--text);font-size:15px}
      .glossary-word small,.glossary-symbol {font:12px/1.4 var(--mono);color:var(--muted);overflow-wrap:anywhere}
      .glossary-entry p {font-size:13px;line-height:1.65}
      .glossary-jump {display:inline-flex;align-items:center;gap:5px;font-size:12px;white-space:nowrap}
      .glossary-empty {padding:20px;color:var(--muted)}
      .glossary-controls {display:grid;grid-template-columns:1fr 1.5fr 1.3fr;gap:22px;align-items:center;margin:13px 0}
      .glossary-controls .ui-toggle {font-size:13px}
      .glossary-plot-grid {display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:16px;margin:13px 0 18px}
      .glossary-figure,.glossary-compare {min-width:0;padding:14px 16px;border:1px solid var(--border);border-radius:9px;background:var(--panel)}
      .glossary-figure h3,.glossary-compare h3,.glossary-subhead {font-size:15px;margin:0 0 7px}
      .glossary-figure small,.glossary-compare small {display:block;color:var(--muted);font-size:12px}
      .glossary-figure .mm-chart {margin:0;padding:0;border:0;background:transparent}
      .glossary-stat {margin:10px 0;display:grid;grid-template-columns:1fr auto;gap:0 12px;align-items:baseline;border-top:1px solid var(--line-soft);padding-top:8px}
      .glossary-stat span {color:var(--body);font-size:13px}.glossary-stat strong {font:600 17px var(--mono);color:var(--mint)}
      .glossary-stat small {grid-column:1/-1}
      .glossary-compare p {font-size:13px;margin-top:10px;color:var(--body)}
      .glossary-table-wrap {max-height:32rem;margin-bottom:12px}
      .glossary-table {width:100%;border-collapse:separate;border-spacing:0;font-size:13px;line-height:1.55}
      .glossary-table th,.glossary-table td {text-align:left;padding:8px 10px;border-bottom:1px solid var(--line-soft);vertical-align:middle}
      .glossary-table thead th {position:sticky;top:0;background:var(--subtle);z-index:1;color:var(--text);font-weight:550}
      .glossary-table tbody th {min-width:130px;font-weight:550}
      .glossary-symbol {display:block;font-weight:400;font-size:11px}
      .glossary-dims {color:var(--blue);font:600 13px var(--mono);white-space:nowrap}
      .glossary-line {white-space:nowrap;font:12px var(--mono)}
      .glossary-weights > summary {padding:5px 0 10px;cursor:pointer;color:var(--mint)}
      .glossary-src > p {margin:0 0 12px}.glossary-title-note {font-size:13px;color:var(--muted)}
      @media(max-width:1050px){.glossary-entry{grid-template-columns:minmax(125px,1fr) minmax(170px,1.6fr) auto;gap:10px}.glossary-plot-grid{grid-template-columns:1fr 1fr}}
      @media(max-width:750px){.glossary-entry{grid-template-columns:minmax(0,1fr) auto}.glossary-entry p{grid-column:1/-1;grid-row:2}.glossary-entry .glossary-jump{grid-column:2;grid-row:1}.glossary-search-controls,.glossary-plot-grid,.glossary-controls{grid-template-columns:1fr;gap:10px}}
    `;
    document.head.append(style);
  }

  function button(label, className, action) {
    const control = el('button', className, label);
    control.type = 'button';
    control.addEventListener('click', action);
    return control;
  }

  function normalize(text) {
    return text.normalize('NFKC').toLowerCase().replace(/[\s_.·–—-]+/g, '');
  }

  function makeDictionary() {
    const panel = el('section', 'glossary-panel');
    panel.append(el('h2', '', '术语索引'), el('p', '', '输入中文、英文或源码中的名称，点词条右侧的章节就能回到对应实验。'));
    const controls = el('div', 'glossary-search-controls');
    const field = el('label', 'field');
    const search = el('input');
    Object.assign(search, { id: 'glossary-search', type: 'search', value: '', placeholder: '例如「缓存」、GQA 或 q_proj' });
    field.htmlFor = search.id;
    field.append(el('span', '', '搜索术语'), search);
    let chapter = '';
    const filter = select({
      label: '按相关章节筛选', options: [{label: '全部章节', value: ''}, ...Object.entries(chapterNames).map(([value, label]) => ({value, label}))],
      value: '', onChange(value) { chapter = value; update(); }
    });
    controls.append(field, filter);
    const feedback = el('div', 'glossary-results');
    const count = el('output');
    count.setAttribute('aria-live', 'polite');
    const reset = button('清除筛选', 'glossary-reset', () => {
      filter.querySelector('select').value = chapter = '';
      search.value = '';
      update();
      search.focus();
    });
    feedback.append(count, reset);
    const list = el('div', 'glossary-list');
    list.tabIndex = 0;
    list.setAttribute('aria-label', '匹配的术语与章节');
    const entries = terms.map(([chinese, english, definition, route, aliases = '']) => {
      const item = el('article', 'glossary-entry');
      const name = el('div', 'glossary-word');
      name.append(el('strong', '', chinese), el('small', '', english));
      const anchor = link(route, chapterNames[route], 'glossary-jump', 'diagonal');
      anchor.setAttribute('aria-label', '到' + chapterNames[route] + '一章学习' + chinese);
      item.append(name, el('p', '', definition), anchor);
      return { route, item, text: normalize([chinese, english, aliases, definition].join(' ')) };
    });
    function update() {
      const words = search.value.trim().split(/\s+/).map(normalize);
      const matches = entries.filter(entry => (!chapter || entry.route === chapter) && words.every(word => entry.text.includes(word)));
      list.replaceChildren(...matches.map(entry => entry.item));
      list.scrollTop = 0;
      if (!matches.length) list.append(el('p', 'glossary-empty', '没有匹配的术语。可以缩短关键词，或清除筛选再查。'));
      count.textContent = '找到 ' + matches.length + ' 条，共 ' + terms.length + ' 条';
      reset.hidden = !chapter && !search.value;
    }
    search.addEventListener('input', update);
    update();
    panel.append(controls, feedback, list);
    return panel;
  }

  function makeSource() {
    const body = el('div');
    const title = el('p', 'glossary-title-note');
    const section = card('对应源码', title, body);
    section.classList.add('glossary-src');
    section.tabIndex = -1;
    title.textContent = 'MiniMind-3 的默认宽度、词表和头数决定了形状表里的固定维度。';
    body.append(MM.codeview.create(modelPath, {
      start:12, end:26, highlight:[12,18,22,23,24,26],
      notes:{24:'768 个通道分给 8 个查询头，每头有 96 个通道。',26:'默认中间宽度是 768 乘 π，再向上对齐至 64 的整数倍，得到 2432。'}
    }));
    return {section, show(row) {
      const [, name, , , line, note] = row;
      title.textContent = '正在查看「' + name + '」。';
      body.replaceChildren(MM.codeview.create(modelPath, {
        start:Math.max(1, line - 3), end:line + 3, highlight:[line], notes:{[line]:note}
      }));
      section.focus();
      section.scrollIntoView?.({block:'start'});
    }};
  }

  function makeTable(title, definitions, showSource) {
    const table = el('table', 'glossary-table glossary-shape-table');
    table.setAttribute('aria-label', title);
    const header = el('tr');
    for (const heading of ['张量与源码名称', '当前形状', '如何读', '源码行号']) {
      const cell = el('th', '', heading);
      cell.scope = 'col';
      header.append(cell);
    }
    const thead = el('thead');
    thead.append(header);
    const tbody = el('tbody');
    const rows = definitions.map(definition => {
      const [id, name, symbol, dims, line, note] = definition;
      const row = el('tr');
      row.setAttribute('data-tensor', id);
      const label = el('th', '', name);
      label.scope = 'row';
      label.append(el('code', 'glossary-symbol', symbol));
      const dimensions = el('td', 'glossary-dims');
      const code = el('td');
      const jump = button('第 ' + line + ' 行', 'glossary-line', () => showSource(definition));
      jump.setAttribute('aria-label', '查看' + name + '的源码，第 ' + line + ' 行');
      code.append(jump);
      row.append(label, dimensions, el('td', '', note), code);
      tbody.append(row);
      return {id, row, dimensions, axes:dims ? dims.split(' ') : []};
    });
    table.append(thead, tbody);
    const wrap = el('div', 'glossary-table-wrap');
    wrap.tabIndex = 0;
    wrap.setAttribute('aria-label', title + '，可上下滚动');
    wrap.append(table);
    return {wrap, update(sizes, decoding) {
      for (const {id, row, dimensions, axes} of rows) {
        row.hidden = decoding && ['labels', 'shiftlogits', 'shift', 'loss'].includes(id);
        dimensions.textContent = '[' + axes.map(axis => sizes[axis]).join(', ') + ']';
      }
    }};
  }

  function makeShapes(showSource) {
    const config = new MM.engine.MiniMindConfig();
    const panel = el('section', 'glossary-panel');
    panel.append(el('h2', '', 'MiniMind-3 张量形状速查'),
      el('p', '', '这套模型有 8 层，每层用 8 个查询头、4 个键值头。调节输入规模，观察哪些数跟着变；展开权重表，可以和训练得到的固定大小对照。'));
    let batch = 1, length = 5, decoding = false;
    const controls = el('div', 'glossary-controls');
    controls.append(
      slider({label:'批大小 B', min:1, max:8, value:batch, format:v => v + ' 条样本', onChange:v => { batch = v; update(); }}),
      slider({label:'序列长度 T', min:2, max:32, value:length, format:v => v + ' 个位置', onChange:v => { length = v; update(); }}),
      toggle({label:'使用缓存续写一个词元', onChange:v => { decoding = v; update(); }})
    );
    const modeNote = el('p');
    const grid = el('div', 'glossary-plot-grid');
    const figure = el('div', 'glossary-figure');
    const matrixSlot = el('div');
    figure.append(el('h3', '', '一个查询头能读哪些位置？'), matrixSlot,
      el('small', '', '亮格可以读取，深色格被遮住。每个格子表示一个位置配对。'));
    const comparison = el('div', 'glossary-compare');
    comparison.append(el('h3', '', '本次输入需要多少数字？'));
    function statistic(name, hint) {
      const row = el('div', 'glossary-stat');
      const value = el('strong');
      row.append(el('span', '', name), value, el('small', '', hint));
      comparison.append(row);
      return value;
    }
    const scores = statistic('一层的分数格数', '按完整分数矩阵形状计数，包含遮住的格子。');
    const footprint = statistic('八层键值缓存', '按半精度每个数 2 字节计，每层各存一份键和值。');
    const explanation = el('p');
    comparison.append(explanation);
    grid.append(figure, comparison);
    const activations = makeTable('输入、中间结果与输出', tensors, showSource);
    const parameters = makeTable('权重与预计算表', weights, showSource);
    const reference = el('details', 'glossary-weights');
    reference.append(el('summary', '', '展开权重与预计算表'), parameters.wrap);
    panel.append(controls, modeNote, grid, el('h3', 'glossary-subhead', '输入、中间结果与输出'), activations.wrap, reference);
    let chart;
    function update() {
      // model/model_minimind.py:120–129、269–273：前缀存在时只投影新位置，K/V 沿序列轴拼接。
      const n = decoding ? 1 : length, k = decoding ? length + 1 : length;
      const sizes = {B:batch, N:n, K:k, S:n-1, V:config.vocab_size, H:config.hidden_size,
        Q:config.num_attention_heads, G:config.num_key_value_heads, D:config.head_dim, I:config.intermediate_size,
        C:config.num_key_value_heads * config.head_dim, M:config.max_position_embeddings};
      activations.update(sizes, decoding);
      parameters.update(sizes, decoding);
      modeNote.textContent = decoding
        ? '缓存里已有每条样本的 ' + length + ' 个词元。这一步只送入 1 个新词元，合起来可读取 ' + k + ' 个位置。'
        : '本次把每条样本的 ' + length + ' 个词元一起送入，读完时可保存这些位置的键值，供下一步续写。';
      const scoreCount = batch * sizes.Q * n * k;
      scores.textContent = scoreCount.toLocaleString('zh-CN');
      // model/model_minimind.py:121–124：缓存保存的是尚未扩展到查询头数的 K、V。
      const kib = batch * config.num_hidden_layers * 2 * k * sizes.G * sizes.D * 2 / 1024;
      footprint.textContent = kib.toLocaleString('zh-CN') + ' KiB';
      explanation.textContent = batch + ' 条样本 × ' + sizes.Q + ' 个查询头 × ' + n + ' 行 × ' + k +
        ' 列，共有 ' + scoreCount.toLocaleString('zh-CN') + ' 个分数位置。';
      const matrix = Array.from({length:n}, (_, r) => Array.from({length:k}, (_, c) => Number(c <= k - n + r)));
      const options = {height:164, title:'单个查询头可见的位置，亮格为可见', domain:[0,1],
        xLabel:'被读取的位置', yLabel:'查询位置', rowLabels:matrix.map((_, r) => k-n+r+1),
        colLabels:Array.from({length:k}, (_, c) => c+1)};
      if (chart) chart.update(matrix, options);
      else { chart = MM.charts.heatmap(matrix, options); matrixSlot.append(chart); }
    }
    return {panel, update, destroy() { chart?.destroy(); }};
  }

  let destroyShapes;
  MM.registerChapter({
    id:'glossary', order:13, group:'进阶训练', title:'术语表 & 张量形状速查',
    subtitle:'查一个术语，或沿着一个词元，核对它在模型每一站的形状。',
    render(container) {
      destroyShapes?.();
      addStyle();
      const intro = card('一句话理解', el('p', '', '把张量（Tensor）想成一叠表格。形状 [1, 5, 768] 告诉你，这叠表里有 1 条样本、5 个词元位置，每个位置记着 768 个数。'));
      intro.classList.add('glossary-intro');
      const source = makeSource();
      const dictionary = makeDictionary();
      const sheet = makeShapes(source.show);
      destroyShapes = sheet.destroy;
      dictionary.id = 'glossary-terms-panel';
      sheet.panel.id = 'glossary-shapes-panel';
      const bench = card('');
      bench.classList.add('glossary-workbench');
      const modes = el('div', 'glossary-modes');
      modes.setAttribute('role', 'group');
      modes.setAttribute('aria-label', '选择速查工具');
      const chooseTerms = button('查术语', 'glossary-mode', () => show(false));
      const chooseShapes = button('查张量形状', 'glossary-mode', () => show(true));
      chooseTerms.prepend(icon('glossary', 16));
      chooseShapes.prepend(icon('embedding', 16));
      chooseTerms.setAttribute('aria-controls', dictionary.id);
      chooseShapes.setAttribute('aria-controls', sheet.panel.id);
      chooseShapes.id = 'glossary-shapes-tab';
      function show(shapes) {
        chooseTerms.setAttribute('aria-pressed', String(!shapes));
        chooseShapes.setAttribute('aria-pressed', String(shapes));
        dictionary.hidden = shapes;
        sheet.panel.hidden = !shapes;
        if (shapes) sheet.update();
      }
      modes.append(chooseTerms, chooseShapes);
      bench.append(modes, dictionary, sheet.panel);
      const footer = el('footer', 'next-chapter');
      const summary = el('div');
      summary.append(el('h2', '', '小结'), el('p', '', '读形状时先找样本、位置和特征三个方向。碰到注意力，再区分「几个位置在问」和「有几个位置可读」。'));
      footer.append(summary, link('home', '返回学习地图', 'btn btn-primary', 'arrow'));
      container.append(intro, bench, source.section, tasks([
        {question:'搜索「GQA」。为什么 8 个查询头只需要存 4 组键和值？', answer:'打开「注意力与缓存」可看到分组方式。每两个查询头共用一组键和值，缓存保存四组，到计算打分时再把它们扩展给八个查询头。'},
        {question:'在「查张量形状」里保持整段输入，把 T 从 5 调到 10。一层的分数格数和键值缓存分别变成几倍？', answer:'每个头的分数从 5 行 5 列变为 10 行 10 列，格数变为 4 倍。缓存沿位置方向多存一倍的键和值，容量变为 2 倍。'},
        {question:'设 B 为 1、T 为 5，打开缓存续写。为什么分数只剩 1 行，却有 6 列？', answer:'五个旧位置已经存下键和值。第六个位置发出本轮唯一的查询，同时可以读取旧的五个位置和自己。每层分数形状变成 [1, 8, 1, 6]。'},
        {question:'拖动批大小 B，展开权重与预计算表。为什么共享词表一直是 [6400, 768]？', answer:'每条样本都从同一张表查词。批大小决定同时查多少份记录，表本身始终是 6400 个词元、每个 768 个特征。'}
      ]), footer);
      show(false);
    },
    destroy() { destroyShapes?.(); destroyShapes = null; }
  });
})();
