<div align="center">

# MiniMind 可视化学习实验室 (MiniMind Visual Lab)

**面向零代码 / 弱代码基础学习者的大模型底层原理交互式实验室**  
基于开源项目 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 源码 1:1 复刻数学细节 · 零依赖 · 纯本地运行 · 可在浏览器或桌面窗口亲手训练模型

![License](https://img.shields.io/badge/License-Apache%202.0-64e3c0?style=flat-square)
![Zero Dependencies](https://img.shields.io/badge/依赖-零安装%20%2F%20断网可用-8cb9f1?style=flat-square)
![Chapters](https://img.shields.io/badge/交互章节-14%20章全流程-b4a3eb?style=flat-square)
![Desktop](https://img.shields.io/badge/Windows-自带独立桌面端%20.exe-e6b97c?style=flat-square)

</div>

---

## 这是什么？

很多想弄懂现代 AI 大模型（如 Qwen3 / DeepSeek / LLaMA 架构）底层原理的朋友，打开 PyTorch 源码往往会被满屏的矩阵维度和代码语法劝退。

本项目将 **MiniMind**（约 64M 参数、结构对齐 Qwen3 / Qwen3-MoE 的超小大模型）拆解成了 **14 个全中文可视化交互章节**，并用纯原生 JavaScript 从零实现了**带自动求导的张量引擎、完整 MiniMind 模型（Dense & MoE）和真实 6,400 词表分词器**：

- **不用配环境、不用装显卡驱动**：Windows 下双击 `MiniMindLab.exe` 即可打开独立桌面应用窗口；Mac / Linux 直接双击 `index.html` 即可离线使用；放到 GitHub Pages 还能一键生成在线体验网页。
- **所有参数都能亲手拖动**：改层数、改隐藏宽度、改 GQA 键值头数、改 RoPE 旋转频率、开关因果掩码、偏置某个 MoE 专家、甚至直接“跳过模型中的某一层”，所有热力图、参数量、缓存大小和预测概率都会**实时重新计算**。
- **真正在本机从零训练一台迷你大模型**：内置「训练实验室」，几十秒内就能亲眼看着 Loss 曲线从随机猜词一路下降，生成的文字从乱打标点变成通顺句子，还能把训练好的权重同步到前向传播、注意力、采样等章节继续拆解观察。
- **图与真实源码逐行对应**：每章底部都附有原项目真实 Python 源码片段与行号中文批注，先看懂图，再对照代码。

---

## 界面预览

| 学习地图与四大动手台 | 全景结构图与参数 / 显存计算器 |
| :---: | :---: |
| ![学习地图](assets/screenshots/home.png) | ![全景图与参数计算器](assets/screenshots/overview.png) |
| **注意力机制 · 因果掩码 · KV Cache** | **训练实验室（实时训练曲线与梯度监控）** |
| ![注意力与缓存](assets/screenshots/attention.png) | ![训练实验室](assets/screenshots/trainlab.png) |

---

## 三种运行方式（任选其一）

### 方式一：Windows 本地桌面应用模式（推荐）
1. 下载本仓库（或前往右侧 **Releases** 下载 `MiniMind-Visual-Lab-Windows-Portable.zip` 并完整解压）。
2. 双击目录中的 **`MiniMindLab.exe`**，即可以无地址栏、无标签页的**独立桌面软件窗口**运行（体积仅 13 KB，直接调用系统内置 Edge / Chrome 内核，无需额外安装任何运行时）。
   > 提示：请保持整个文件夹完整，不要单独把 `MiniMindLab.exe` 拖出文件夹；如需桌面图标，请右键 `MiniMindLab.exe` →「发送到」→「桌面快捷方式」。

### 方式二：跨平台零安装离线打开（Windows / macOS / Linux）
- 解压后直接用 Chrome、Edge 或 Firefox 双击打开 **`index.html`** 即可完整运行（所有词表、语料、计算引擎均内嵌在本地脚本中，断网可用）。
- Windows 下也可双击 `start.bat` 启动本机 `http://127.0.0.1:8765` 服务。

### 方式三：GitHub Pages 在线运行
将本仓库上传至你的 GitHub 后，进入仓库 **Settings → Pages**，在 **Build and deployment → Source** 中选择 **GitHub Actions**（仓库内已预置 `.github/workflows/pages.yml`），几十秒后即可获得专属在线体验网址：`https://<你的用户名>.github.io/<仓库名>/`。

---

## 14 章完整交互清单

| 分组 | 章节 | 你可以亲手操控与观察什么 |
| :--- | :--- | :--- |
| **入门** | **00 首页 · 学习地图** | 从数据→分词→模型→训练→对齐→推理的 6 步路线图，自动记录已学章节进度 |
| | **01 全景图 & 参数计算器** | 可点击的模型数据流图；自由调节层数、宽度、Q/KV 头数、MoE 专家数，实时核对 `64M` / `198M-A64M` 参数明细与 KV Cache 显存 |
| | **02 分词器 Tokenizer** | 真实 6,400 词表 Byte-Level BPE 分词；输入任意句子单步回放字节合并动画（如“我爱数学”→ `[463, 2043, 2977]`），编辑角色体验对话模板 |
| **模型结构** | **03 词嵌入 Embedding** | 编号查表动画、嵌入矩阵局部热力图、PCA 二维投影散点图、输入/输出共享词表参数对比 |
| | **04 归一化 RMSNorm** | 手调 8 维向量、缩放权重与 ε，实时对比 RMSNorm 与 LayerNorm 的归一化行为差异 |
| | **05 旋转位置编码 RoPE / YaRN** | 多频率指针旋转动画、验证 Q·K 点积只依赖相对距离、开启 YaRN 观察长上下文分频段缩放曲线 |
| | **06 注意力 · GQA · KV Cache** | 输入句子逐格追踪从 Q/K/V 到因果掩码、Softmax 权重的 9 张矩阵；对比 MHA / GQA / MQA；单步播放 KV Cache 省算力过程 |
| | **07 前馈网络 SwiGLU FFN** | SiLU / ReLU / GELU / Sigmoid 曲线对比，手动关闭单条门控通道观察输出变化，查看 64 倍数向上对齐规律 |
| | **08 混合专家 MoE** | 调节专家总数、Top-k、权重归一化与专家偏置，观察 Token×Expert 路由概率、负载柱状图、负载均衡 `aux_loss` 与 Top-1 直通梯度 |
| **推理** | **09 完整前向传播 · 残差流** | 逐层残差流热力图与向量范数、小模型与 MiniMind-3 真实形状双栏对照；支持**跳过整层 / 注意力 / FFN 消融实验**观察前十候选词变化 |
| | **10 生成与采样** | 按源码顺序分 6 步可视化 `Temperature → 重复惩罚 → Top-K → Top-P → 归一化`，支持 100 次抽样统计直方图与真实小模型逐词续写 |
| **训练** | **11 训练实验室（核心）** | 自定义层数/宽度/头数/MoE/学习率/语料，**在本地实时训练迷你 MiniMind**；内置“深而窄 vs 浅而宽”等 4 组对比实验，支持多轮曲线叠加、配置差异对比与权重 JSON 导入导出 |
| **进阶训练** | **12 训练流水线** | 六页签交互复算：`Pretrain`（`-100` 掩码）、`SFT`（只给助手回答计分）、`LoRA`（调秩看参数量与 B=0 初始化）、`DPO`（偏好损失与 β）、`PPO / GRPO`（组内奖励标准化优势与裁剪）、`知识蒸馏`（温度软化分布） |
| | **13 术语表 & 形状速查** | 62 条中英对照术语搜索跳转 + MiniMind-3 全流程 33 组张量形状动态速查表 |

---

## 目录结构与二次开发验证

```text
minimind-visual-lab/
├── index.html                 # 离线单页入口（双击即可运行，同时也是 GitHub Pages 入口）
├── MiniMindLab.exe            # Windows 轻量级独立桌面窗口启动器（13 KB，源码见 desktop/）
├── start.bat                  # Windows 本地 HTTP 备用启动脚本
├── css/style.css              # 全局深色主题样式
├── js/
│   ├── core/                  # 路由、通用 UI 控件、Canvas 图表库、源码查看器、跨章模型共享中心
│   ├── data/                  # 预打包的真实分词词表、练习语料与 MiniMind 源码快照
│   ├── tokenizer/bpe.js       # Byte-Level BPE 分词器实现
│   ├── engine/                # 纯 JS 自动求导张量引擎、MiniMind/MoE 模型、AdamW、采样器与分片训练器
│   └── chapters/              # ch00 ~ ch13 共 14 个交互式学习章节
├── desktop/                   # MiniMindLab.exe 的 C# 源码、应用图标与一键编译脚本
├── tools/                     # 数据快照生成与图标生成脚本（仅依赖 Python 标准库）
└── tests/                     # Node.js 自动化测试套件（算子/整网有限差分梯度检验、分词回归、各章冒烟测试）
```

如需运行自动化测试（仅需 Node.js，无需安装任何 `npm` 包）：

```bash
node tests/tokenizer.test.js
node tests/engine.test.js
```

---

## 致谢与开源协议

- 本项目学习内容、模型架构细节、分词词表与配套源码片段均源自 [@jingyaogong](https://github.com/jingyaogong) 开源的 [**MiniMind**](https://github.com/jingyaogong/minimind) 项目，特此致谢！如果你想在 GPU 上亲手跑通完整的 PyTorch 训练流程，强烈推荐前往原仓库学习。
- 本项目遵循与上游一致的 **[Apache License 2.0](LICENSE)** 开源协议。
