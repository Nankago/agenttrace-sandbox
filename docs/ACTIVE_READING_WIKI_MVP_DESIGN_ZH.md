# Active Reading Wiki MVP 设计

更新时间：2026-06-13

## 目标

当前不追求复现大规模 PR/Issue Wiki midtrain 的最终效果。MVP 只验证一条更小的因果链：

```text
repair card
  -> deterministic Active Reading Wiki
  -> wiki-style midtrain corpus / fileloc-aligned rows
  -> 温和 LoRA
  -> Agentless file localization 是否比纯 repair card 更稳定
```

这条线不改 SFT，不启动 GPU 任务作为默认动作，不写入共享评测集。

## 边界

冻结和保护：

```text
data/eval/ 只读
SFT 数据合成线冻结
不做 full-parameter midtraining
不默认跑 SWE 沙箱
```

新数据只写：

```text
data/experiments/active_reading_wiki_mvp/
```

新输出后续只写：

```text
outputs/active_reading_wiki_mvp_*
```

## 为什么不是直接扩大 repair card

已有结果显示，Qwen3-30B-A3B base 已经有强代码能力；强 repair LoRA 会让 SWE fileloc 回退，温和 LoRA 只有弱正向。继续只堆 repair card 风险是学到 repair/diff 风格，而不是学到 issue 到 repo 文件的定位逻辑。

Active Reading Wiki 的目标是把 PR/Issue 修复样本改写成更接近 agent 所需的中间理解信号：

```text
问题摘要
阅读笔记
根因假设
相关文件
定位理由
修复理由
测试 oracle
验证计划
```

## 当前 MVP 实现

脚本：

```text
scripts/build_active_reading_wiki_mvp.py
scripts/run_active_reading_wiki_mvp.sh
scripts/build_deepseek_active_reading_mvp.py
scripts/run_deepseek_active_reading_mvp.sh
```

默认输入：

```text
data/experiments/second_stage_1k_hq/wiki/repair_cards.jsonl
```

默认输出：

```text
data/experiments/active_reading_wiki_mvp/wiki/active_reading_wiki_cards.jsonl
data/experiments/active_reading_wiki_mvp/corpus/active_reading_wiki_corpus.jsonl
data/experiments/active_reading_wiki_mvp/fileloc/active_reading_fileloc.jsonl
data/experiments/active_reading_wiki_mvp/build_summary.json
```

运行：

```bash
bash scripts/run_active_reading_wiki_mvp.sh
```

## DeepSeek Level 2 Active Reading

DeepSeek 版不是简单字段重排，而是调用 OpenAI-compatible chat completions 生成 grounded JSON：

```json
{
  "bug_summary": "...",
  "failure_condition": "...",
  "failure_condition_evidence_ids": ["E1"],
  "root_cause": "...",
  "root_cause_evidence_ids": ["E1", "E3"],
  "relevant_files": [
    {
      "path": "src/pkg/file.py",
      "reason": "...",
      "evidence_ids": ["E3"]
    }
  ],
  "repair_rationale": "...",
  "repair_rationale_evidence_ids": ["E3"],
  "test_oracle": "...",
  "test_oracle_evidence_ids": ["E4"],
  "edge_cases": [],
  "validation_plan": "..."
}
```

自动过滤：

```text
JSON parse 失败
evidence_ids 不存在
relevant_files 不在 known_changed_source_files
把 test file 当 source file
repair_rationale 没有 source_diff evidence
有测试文件但 test_oracle 没有 test_diff evidence
关键字段过短
```

默认输出：

```text
data/experiments/deepseek_active_reading_mvp/raw/deepseek_active_reading_raw.jsonl
data/experiments/deepseek_active_reading_mvp/wiki/deepseek_active_reading_accepted.jsonl
data/experiments/deepseek_active_reading_mvp/wiki/deepseek_active_reading_rejected.jsonl
data/experiments/deepseek_active_reading_mvp/corpus/deepseek_active_reading_corpus.jsonl
data/experiments/deepseek_active_reading_mvp/fileloc/deepseek_active_reading_fileloc.jsonl
data/experiments/deepseek_active_reading_mvp/build_summary.json
```

密钥不要写入仓库。推荐：

```bash
export DEEPSEEK_API_KEY="..."
LIMIT=100 bash scripts/run_deepseek_active_reading_mvp.sh
```

如果不能设置环境变量，可交互输入：

```bash
LIMIT=100 bash scripts/run_deepseek_active_reading_mvp.sh --api-key-stdin
```

无网络 mock 自测：

```bash
LIMIT=3 OUTPUT_ROOT=data/experiments/deepseek_active_reading_mvp_mock \
  bash scripts/run_deepseek_active_reading_mvp.sh --mock
```

真实 API 生成时先跑 `LIMIT=100`，不要直接扩到 1k/10k。

## 第一轮训练建议

先不要扩大样本。第一轮只比较同一 1k 数据源下：

```text
repair_corpus_semantic.jsonl
vs
active_reading_wiki_corpus.jsonl
```

建议沿用 30B-A3B 已验证较稳的温和设置：

```text
attention-only LoRA
lr=1e-5
steps=30
max_length=1024 或 2048
```

已补 DeepSeek Active Reading LoRA 闸门脚本：

```text
scripts/run_deepseek_ar_lora_gate.sh
```

默认数据：

```text
data/experiments/deepseek_active_reading_mvp_real1k/corpus/deepseek_active_reading_corpus.jsonl
```

默认输出：

```text
outputs/qwen3_30b_a3b_deepseek_ar_lora_attn_only_devicemap_1k_len1024_s30_lr1e5/
```

GPU 终端运行：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_deepseek_ar_lora_gate.sh
```

也可以分段运行：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 STAGES=train bash scripts/run_deepseek_ar_lora_gate.sh
CUDA_VISIBLE_DEVICES=0 STAGES=swe bash scripts/run_deepseek_ar_lora_gate.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 STAGES="mbpp lcb" bash scripts/run_deepseek_ar_lora_gate.sh
STAGES=summary bash scripts/run_deepseek_ar_lora_gate.sh
```

当前 Codex 会话环境 `nvidia-smi` 不可用，不能实际启动 30B LoRA 训练；脚本已做 CUDA 检查，避免误跑 CPU。

## 评测闸门

主看：

```text
SWE-300 compact fileloc paired hit@1 / exact_match
repo-tree tiny 或 30/50 条 probe
输出 source_files 数量分布
existing_path_rate
```

哨兵：

```text
MBPP-200
LCB v6-50
HumanEval 降低频率，仅用于明显退化检查
```

早停：

```text
SWE fileloc 低于 base 超过 1pt：停止该设置
MBPP-200 或 LCB-50 明显退化：停止该设置
parse_ok / existing_path_rate 退化：先修 prompt 或数据格式
```

## 2026-06-14 1k DeepSeek AR Gate 结果

已完成 1k DeepSeek Active Reading corpus 的温和 LoRA 闸门：

```text
data: data/experiments/deepseek_active_reading_mvp_real1k/corpus/deepseek_active_reading_corpus.jsonl
model: Qwen3-30B-A3B
LoRA: attention-only, r=8, alpha=16, lr=1e-5, max_steps=30, max_length=1024
output: outputs/qwen3_30b_a3b_deepseek_ar_lora_attn_only_devicemap_1k_len1024_s30_lr1e5/
```

结果：

```text
SWE-300 compact fileloc: 0.7167
MBPP-200:                146/200 = 0.7300
LCB v6-50:               19/50 = 0.3800
```

对照：

```text
Qwen3-30B-A3B base SWE-300 compact fileloc:       0.7133
旧 repair card 温和 LoRA SWE-300 compact fileloc: 0.7233
旧温和 LoRA MBPP-200:                             145/200 = 0.7250
旧温和 LoRA LCB v6-50:                            20/50 = 0.4000
```

判断：

```text
DeepSeek AR 1k LoRA 比 base 有轻微 SWE fileloc 正信号（+0.33pt）。
但它低于旧 repair card 温和 LoRA（-0.67pt）。
MBPP 不退化，LCB 少 1 题，属于轻微波动但 sentinel 不完全干净。
当前不建议直接扩大到 CPT；下一步先做逐例差分和 file role/repo-tree 对齐数据。
```

## 成功标准

MVP 成功不是达到 SWE-bench Verified 大幅提升，而是满足：

```text
Active Reading Wiki LoRA 在 SWE fileloc 上优于纯 repair LoRA
paired 翻转净胜为正
通用代码哨兵不明显退化
repo-tree probe 不出现路径稳定性问题
```

如果这些条件成立，再考虑扩大到 5k/10k Wiki 样本和更贴近真实 repo-tree 的训练格式。
