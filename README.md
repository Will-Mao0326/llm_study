# LLM Study · 大模型学习手册、论文地图与配套源码

> **在线阅读（GitHub Pages）**：https://will-mao0326.github.io/llm_study/

面向大模型算法与工程同学的离线可读学习资料集，涵盖基础数学、Transformer 配套源码、MoE 与分布式并行、训练指标监控、排障复盘、数据策略与 Post-Training 论文阅读地图。所有论文解读镜像与图表均已本地化保存，支持直接双击打开或通过 GitHub Pages 浏览。

## 目录总览

打开入口页 [`index.html`](index.html) 即可按模块浏览全部文档：

| 分类 | 文档标题 | 文件 | 说明 |
|---|---|---|---|
| 基础与架构 | 大模型数学基础复习手册 | [`llm_math_review.html`](llm_math_review.html) | 高数、线性代数、概率统计与信息论速查 |
| 基础与架构 | 读懂 `gpt.py` 需要补充的知识清单 | [`gptpy-knowledge-checklist.html`](gptpy-knowledge-checklist.html) | 从零读懂极简 Transformer 实现的知识通关清单 |
| 基础与架构 | FFN、MoE 与并行训练复习手册 | [`ffn-moe-parallel-review.html`](ffn-moe-parallel-review.html) | FFN/SwiGLU、MoE 路由与负载均衡、DP/TP/PP/CP/EP 并行 |
| 训练与排障 | 大模型训练指标新手手册 | [`training-metrics.html`](training-metrics.html) | 训练过程 30 项核心监控指标的含义、判读与排障思路 |
| 训练与排障 | 模型训练踩坑实录 · 案例与方法 | [`training-pitfalls.html`](training-pitfalls.html) | 真实训练异常定位案例与排障方法论 |
| 论文地图 | LLM 数据策略问题地图 | [`LLM-Data-Strategy-Problem-Map.html`](LLM-Data-Strategy-Problem-Map.html) | 数据清洗、去重、配比、合成与评测问题地图（含本地论文解读镜像） |
| 论文地图 | LLM Post-Training 论文阅读地图 | [`LLM-Post-Training-Reading-Map.html`](LLM-Post-Training-Reading-Map.html) | 从 Scaling Laws、SFT、RLHF、DPO 到 GRPO / Reasoning RL（含本地论文解读镜像） |
| 配套源码 | 手写 LLM 教学源码与核心模块实验 | [`ng-video-lecture/`](ng-video-lecture/) | 包含 `gpt.py`、`moe_gpt.py`、`deepseek_lite.py`、`vlm_gpt.py`、21 个 `learn_*.py` 机制演示脚本及 [`学习清单.html`](ng-video-lecture/学习清单.html)、[`训练与推理流程图.html`](ng-video-lecture/训练与推理流程图.html) |

## 仓库结构

```text
.
├── index.html                           # 总览导航页
├── llm_math_review.html                 # 大模型数学基础复习手册
├── gptpy-knowledge-checklist.html       # 读懂 gpt.py 需要补充的知识清单
├── ffn-moe-parallel-review.html         # FFN、MoE 与并行训练复习手册
├── training-metrics.html                # 大模型训练指标新手手册
├── training-pitfalls.html               # 模型训练踩坑实录 · 案例与方法
├── LLM-Data-Strategy-Problem-Map.html   # LLM 数据策略问题地图
├── LLM-Post-Training-Reading-Map.html   # LLM Post-Training 论文阅读地图
├── ng-video-lecture/                    # 配套可运行教学源码（GPT / MoE / DeepSeek-Lite / VLM / 21 个核心机制脚本）
├── assets/                              # 示意图资源
├── mirrors/                             # 66 篇本地化论文解读镜像 HTML 及论文插图
└── static/                              # 离线主题样式与 KaTeX 数学公式渲染资源
```

## 本地预览

无需构建，任意静态文件服务器或直接用浏览器打开 `index.html` 即可：

```bash
python3 -m http.server 8000
# 浏览器访问 http://localhost:8000
```
