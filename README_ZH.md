# TEA-Mem：时间锚定证据记忆——面向长程对话智能体的上下文管理方法

> English documentation: [README.md](README.md) · 论文全文：[paper/TEA-Mem.pdf](paper/TEA-Mem.pdf) · 开源协议：[MIT License](LICENSE)

**作者**：Yuson Feng, Hanxiao Li

本仓库为论文 ***TEA-Mem: Temporal-Evidence Anchored Memory for Long-Horizon Conversational Agents*** 的官方同步开源代码、受控基线实现、评测与统计检验套件，以及全部原始评测结果与图表复现脚本。

## 核心思想

现有智能体记忆方法普遍采用“抽取即替换”范式，在写入期将对话压缩为摘要或事实并丢弃原文，带来不可逆的**写时压缩上限**。**TEA-Mem** 主张**“记忆即索引、证据永不丢失”**：
- **不可变证据库 + 星期双锚索引**：原始对话 turn 无损存储；按会话并行抽取带星期感知双时间锚点与严格校验 `src` 指针的原子事实，状态更新只增不删。
- **按子查询最大归一化均衡检索**：轻量查询分解配合按子查询独立最大归一化及逐跳保底机制，消除朴素 RRF 排名求和在多跳改写上的同义词重复加权失真。
- **双通道取证 + 两层相关性优先打包**：联合事实链接（通道一）与带相关性守卫的直通原文检索（通道二），在固定预算内按优先级贪心打包后再按真实时间顺序重组呈示。

## 快速开始

### 1. 环境安装

```bash
git clone https://github.com/MinusGod/TEA-Mem.git
cd TEA-Mem
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 零 API 成本一键复现论文全部表格、显著性检验与 10 幅图表

仓库已包含脱敏后的逐题评测记录（`results/raw/`）与统计汇总（`results/`），无需调用任何 LLM 接口即可直接复现全部指标与图表：

```bash
bash scripts/reproduce_analysis.sh
```

### 3. 从零运行完整评测

```bash
# 1) 复制环境变量模板并填入你自己的 OpenAI 兼容接口与密钥（切勿提交 .env）
cp .env.example .env

# 2) 自动下载 LoCoMo 与 LongMemEval-S 公开基准并生成 dev/test 划分
bash scripts/download_data.sh

# 3) 运行 TEA-Mem 或完整复现脚本
cd src && python3 run.py --split test --tag my_run --methods tea_mem
# 完整实验管线：
bash scripts/reproduce_experiments.sh
```

## 开源协议

本仓库全部源码采用 [MIT License](LICENSE) 开源。第三方公开评测数据集（LoCoMo、LongMemEval）请遵循其各自原始协议。
