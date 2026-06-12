# 小 Qwen-Base Agentless MVP 接手文档

更新时间：2026-06-11

## 当前目标

用户明确要求：

```text
不做 SFT
SFT 这条数据合成线冻结
参考 Agentless 方式做受控 file localization
比较原始 Qwen base vs 用中训练 Repair Corpus 做 LoRA 后的 Qwen base
```

当前 MVP 定义为 Agentless 第一阶段：

```text
issue/problem statement + candidate files
  -> model predicts source_files
  -> compare predicted files with gold source files from patch
```

这不是最终 patch pass@k。当前指标是 file localization 的 `hit@k / recall / precision / parse_ok`。

## 重要边界

冻结线：

```text
SFT
Repair SFT
tool-call trajectory SFT
DPO / RL
full-parameter midtraining
```

本轮不要动 SFT 数据合成线。当前只维护中训练数据合成 / LoRA 训练 / Agentless-style 训练评测这条线。

当前对照变量：

```text
base:    /gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base
adapter: outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/adapter
```

## 当前使用模型

首选小 base：

```text
/gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base
```

原因：

```text
标准 Qwen3ForCausalLM
当前脚本可直接 AutoModelForCausalLM 加载
比 Qwen3.5-0.8B conditional/multimodal 配置更稳
```

## 已改 / 新增文件

### 1. Fileloc evaluator

```text
scripts/run_agentless_swe_lite_fileloc.py
```

关键能力：

```text
- 从 patch 中抽 gold source files
- prompt 使用 problem_statement + candidate_files / repo_structure
- patch 不进入 prompt，避免 gold 泄漏
- 输出 source_files JSON
- 计算 precision / recall / f1 / exact_match / hit@1 / hit@3 / hit@5 / parse_ok
- 支持 --adapter 加载 PEFT LoRA，对比 base 与 Repair LoRA
```

当前 prompt 已改成 top-5 排序：

```text
identify up to 5 source files
rank most likely to least likely
return JSON only with source_files
```

### 2. Base / LoRA 一键入口

```text
scripts/run_qwen_small_base_agentless_mvp.sh
```

默认：

```text
MODEL=/gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base
SWE_INPUT=tests/fixtures/swe_lite_tiny.jsonl
SWE_LIMIT=20
OUTPUT_ROOT=outputs/qwen3_1_7b_base_agentless_mvp
```

可选 LoRA：

```text
ADAPTER=outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/adapter
```

运行：

```bash
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

真实批量运行示例：

```bash
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=50 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_agentless_mvp_swe50_top5 \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

LoRA 对照运行示例：

```bash
CUDA_VISIBLE_DEVICES=1 \
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=300 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu \
ADAPTER=outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/adapter \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

### 3. SWE fileloc candidate builder

```text
scripts/build_swe_fileloc_candidates.py
```

用途：

```text
把现有 SWE-bench Lite manifest 转成 fileloc JSONL。
candidate_files 来自同 repo 在该 300 条 manifest 的 gold source file pool。
```

注意：

```text
这不是完整 repo tree，只是一个候选文件池近似。
因此当前结果应解释为 candidate-pool file localization，不是完整 SWE-bench repo-tree Agentless。
```

生成命令：

```bash
python3 scripts/build_swe_fileloc_candidates.py \
  --input /gfs/space/private/wujn/RL/Coding-Agent-SFT-Lab/data/tasks/swebench_lite_tasks.jsonl \
  --output data/eval/swe_lite_fileloc_candidates.jsonl \
  --min-candidates 2
```

生成摘要：

```text
rows: 300
min_candidates: 3
max_candidates: 72
avg_candidates: 45.7233
```

### 4. 设计文档

```text
docs/QWEN_SMALL_BASE_AGENTLESS_MVP_DESIGN_ZH.md
```

记录 Agentless MVP 设计、base/LoRA 对照指标、输入字段、下一步扩展。

### 5. Real repo-tree Agentless probe

```text
scripts/build_agentless_repo_tree_inputs.py
scripts/run_agentless_swe_repo_tree_eval.py
scripts/run_qwen_agentless_repo_tree_probe.sh
tests/fixtures/swe_repo_tree_tiny.jsonl
```

这是 candidate-pool fileloc 之后的下一阶段脚手架，不需要测试沙箱：

```text
SWE-style row + local repo checkout
  -> candidate_files = real source files from repo tree
  -> repo_tree prompt
  -> fileloc 或 patch-plan 静态评测
```

支持两种评测任务：

```text
fileloc:
  problem_statement + real repo_tree -> source_files
  指标：precision / recall / hit@1 / hit@3 / hit@5 / parse_ok / existing_path_rate

patch-plan:
  problem_statement + real repo_tree -> source_files + edit_plan + optional unified_diff
  指标：fileloc 指标 + has_edit_plan + has_unified_diff + diff_file_hit@5
```

注意：

```text
patch-plan 不跑项目测试，不是 resolve@1。
它用于评估 base/LoRA 是否具备 Agentless-style 修复规划和受控代码输出能力。
```

输入可以直接带：

```text
repo_path / local_repo / workspace / checkout_path
```

也可以用 repo cache：

```text
--repo-cache /path/to/cache
```

repo cache 支持这些目录形态：

```text
owner__repo
owner/repo
repo
```

如果输入行有 `base_commit`，并且传了 `--worktree-root`，构建脚本会用：

```text
git archive base_commit
```

materialize 一个实例工作树，不需要切换原 repo checkout。

Smoke：

```bash
python3 scripts/build_agentless_repo_tree_inputs.py \
  --input tests/fixtures/swe_repo_tree_tiny.jsonl \
  --output outputs/agentless_repo_tree_tiny/inputs.jsonl \
  --limit 1

python3 scripts/run_agentless_swe_repo_tree_eval.py \
  --input outputs/agentless_repo_tree_tiny/inputs.jsonl \
  --output-dir outputs/agentless_repo_tree_tiny/fileloc_mock \
  --task fileloc \
  --mock \
  --filter-existing

python3 scripts/run_agentless_swe_repo_tree_eval.py \
  --input outputs/agentless_repo_tree_tiny/inputs.jsonl \
  --output-dir outputs/agentless_repo_tree_tiny/patch_plan_mock \
  --task patch-plan \
  --mock \
  --filter-existing
```

Smoke 输出：

```text
outputs/agentless_repo_tree_tiny/inputs.jsonl
outputs/agentless_repo_tree_tiny/fileloc_mock/metrics.json
outputs/agentless_repo_tree_tiny/patch_plan_mock/metrics.json
```

真实模型运行入口：

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL=/gfs/space/private/xb/model/Qwen3-8B-Base \
SWE_INPUT=/path/to/swe_rows.jsonl \
REPO_CACHE=/path/to/repo_cache \
WORKTREE_ROOT=outputs/agentless_worktrees \
OUTPUT_ROOT=outputs/qwen3_8b_base_agentless_repo_tree_fileloc \
LIMIT=50 \
TASK=fileloc \
bash scripts/run_qwen_agentless_repo_tree_probe.sh
```

LoRA 对照：

```bash
CUDA_VISIBLE_DEVICES=1 \
MODEL=/gfs/space/private/xb/model/Qwen3-8B-Base \
ADAPTER=outputs/<adapter>/adapter \
SWE_INPUT=/path/to/swe_rows.jsonl \
REPO_CACHE=/path/to/repo_cache \
WORKTREE_ROOT=outputs/agentless_worktrees \
OUTPUT_ROOT=outputs/qwen3_8b_lora_agentless_repo_tree_patch_plan \
LIMIT=50 \
TASK=patch-plan \
bash scripts/run_qwen_agentless_repo_tree_probe.sh
```

### 6. Tiny fixture

```text
tests/fixtures/swe_lite_tiny.jsonl
```

已增加 `candidate_files`，用于 smoke。

## 进行中实验

当前没有正在运行的实验。

最近一轮扩规模实验已经完成：

```text
1.7B base + 10k HQ Repair LoRA train/eval
Qwen3-4B base fileloc eval
Qwen3-4B base + 1k HQ Repair LoRA train/eval
```

## 已跑实验

### 总览结果

统一设置：

```text
input: data/eval/swe_lite_fileloc_candidates.jsonl
count: 300
task: Agentless-style candidate-pool file localization
prompt: top-5 source_files JSON
```

指标总表：

| run | precision | recall | f1 | exact_match | hit@1 | hit@3 | hit@5 | parse_ok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B base | 0.2778 | 0.5733 | 0.3303 | 0.1933 | 0.4100 | 0.5067 | 0.5733 | 0.9933 |
| 1.7B LoRA 1k | 0.4448 | 0.4733 | 0.4496 | 0.4367 | 0.4633 | 0.4633 | 0.4733 | 0.6333 |
| 1.7B LoRA 5k | 0.4163 | 0.4833 | 0.4283 | 0.3967 | 0.4167 | 0.4533 | 0.4833 | 0.9867 |
| 1.7B LoRA 10k | 0.3977 | 0.5100 | 0.4172 | 0.3667 | 0.4100 | 0.4667 | 0.5100 | 0.9433 |
| 4B base | 0.2134 | 0.8567 | 0.3260 | 0.0367 | 0.6167 | 0.7933 | 0.8567 | 0.9967 |
| 4B LoRA 1k | 0.3237 | 0.7933 | 0.4067 | 0.1900 | 0.5767 | 0.7367 | 0.7933 | 1.0000 |

输出形态：

| run | avg_pred_len | empty | >5 files | hit@5 count | parse_ok count |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.7B base | 3.84 | 0 | 0 | 172 / 300 | 298 / 300 |
| 1.7B LoRA 1k | 1.25 | 1 | 7 | 142 / 300 | 190 / 300 |
| 1.7B LoRA 5k | 1.80 | 0 | 1 | 145 / 300 | 296 / 300 |
| 1.7B LoRA 10k | 2.07 | 0 | 1 | 153 / 300 | 283 / 300 |
| 4B base | 4.63 | 0 | 0 | 257 / 300 | 299 / 300 |
| 4B LoRA 1k | 4.01 | 0 | 0 | 238 / 300 | 300 / 300 |

当前结论：

```text
Agentless 方法起效果，尤其是换到 Qwen3-4B base 后，top-k file localization 明显增强。
但 Repair LoRA 对 Agentless top-k 召回不是单向收益：它通常提高 precision / f1 / exact_match，
同时降低 recall / hit@3 / hit@5。当前最佳召回器是 Qwen3-4B base。
```

### HumanEval / MBPP LoRA 前后 ablation

用户后续明确要求的对照不是和普通非 LLM 方法比，而是：

```text
Qwen base
vs
同一 Qwen base 经过中训练语料 LoRA 后
```

统一评测脚本：

```text
scripts/run_qwen_ab_eval.py
prompt style: chat
max_new_tokens: 384
timeout: 8
HumanEval: data/eval/humaneval/HumanEval.jsonl
MBPP: data/eval/mbpp/MBPP.jsonl
```

汇总文件：

```text
outputs/qwen_humaneval_mbpp_lora_ablation_summary.json
```

结果表：

| run | repair val_loss | HumanEval pass@1 | MBPP pass@1 |
| --- | ---: | ---: | ---: |
| 1.7B base | 1.3714 | 62 / 164 = 0.3780 | 8 / 974 = 0.0082 |
| 1.7B LoRA 10k HQ | 0.8737 | 4 / 164 = 0.0244 | 0 / 974 = 0.0000 |
| 4B base | 1.5532 | 111 / 164 = 0.6768 | 594 / 974 = 0.6099 |
| 4B LoRA 1k HQ | 0.9024 | 110 / 164 = 0.6707 | 565 / 974 = 0.5801 |

Delta：

| pair | repair val_loss | HumanEval pass@1 | MBPP pass@1 |
| --- | ---: | ---: | ---: |
| 1.7B LoRA 10k HQ - base | -0.4977 | -0.3537 | -0.0082 |
| 4B LoRA 1k HQ - base | -0.6508 | -0.0061 | -0.0298 |

输出目录：

```text
1.7B base:
outputs/qwen3_1_7b_repair_10k_hq_humaneval_mbpp_chat_ab/base/

1.7B LoRA 10k HQ:
outputs/qwen3_1_7b_repair_10k_hq_humaneval_mbpp_chat_ab/repair_lora/
outputs/qwen3_1_7b_repair_10k_hq_mbpp_remaining_part0_ab/repair_lora/
outputs/qwen3_1_7b_repair_10k_hq_mbpp_remaining_part1_ab/repair_lora/
outputs/qwen3_1_7b_repair_10k_hq_mbpp_remaining_part2_ab/repair_lora/

4B base:
outputs/qwen3_4b_repair_1k_hq_humaneval_mbpp_chat_ab/base/

4B LoRA 1k HQ:
outputs/qwen3_4b_repair_1k_hq_humaneval_mbpp_chat_ab/repair_lora/
```

注意：

```text
1.7B LoRA 的 MBPP 用主进程部分结果 + 3 个分片结果按 task_id 去重合并，覆盖 974 / 974。
分片全部完成后，MBPP merged pass 为 0 / 974。
```

结论口径：

```text
Repair LoRA 确实降低了 repair corpus validation loss，说明中训练目标被学到。
但在 HumanEval / MBPP 这种通用代码生成评测上，当前 LoRA 没有带来收益。

1.7B LoRA 10k HQ 出现明显能力坍缩：HumanEval 0.3780 -> 0.0244，MBPP 0.0082 -> 0。
4B LoRA 1k HQ 更稳定：HumanEval 基本持平小降，MBPP 从 0.6099 降到 0.5801。

因此当前证据支持：
LoRA 学到了 repair corpus 分布，但会牺牲通用代码生成能力；
4B 对 LoRA 更抗退化，1.7B 对当前 10k HQ LoRA 设置过敏。
后续如果继续 LoRA，应优先在 4B 上做更小学习率 / 更少 step / mixed general-code replay 的消融。
```

Badcase 归因补充：

```text
1.7B LoRA 10k HQ 的大幅下降不是单纯 pass@1 噪声。

HumanEval:
- base: 62 / 164 pass
- LoRA: 4 / 164 pass
- base 通过但 LoRA 失败的题有 60 个
- LoRA 失败形态：
  - 96 个输出以 `.assertEqual(...)` 测试行开头，缺少函数定义
  - 12 个输出重复 `system`
  - 3 个输出 Hebrew marker `תשובת מלאה:`
  - 19 个有 def 但仍失败

MBPP:
- base 本身只有 8 / 974，说明当前 MBPP chat prompt + extract_code 对 1.7B base 的绝对分不可靠
- LoRA merged 0 / 974
- LoRA 失败形态：
  - 823 个输出以 `.assertEqual(...)` 测试行开头
  - 147 个输出重复 `system`
  - 1 个有 def 但失败

代表性 badcase：
- HumanEval/13：base 正常生成 gcd 函数；LoRA 只生成 `.assertEqual(greatest_common_divisor(...))`
- HumanEval/15、30：LoRA 输出 `תשובת מלאה:`，不是 Python
- MBPP/86、865、943：LoRA 重复输出 `system`
- MBPP/169、505、598、604、605：LoRA 只输出 `.assertEqual(...)`

解释：
- 评测脚本确实有问题：MBPP 对 1.7B base 的绝对分异常低，很多 base 输出也被 extract_code / prompt style 搞成 SyntaxError。
- 但 LoRA 的退化也是真实的：HumanEval 的 base-vs-LoRA 同题对照显示，LoRA 把大量原本可解题变成测试续写或非代码。
- 训练语料是长篇 repair card / issue / diff / test oracle 的 causal LM 续写，不是 “函数签名 -> 完整函数” 的指令格式。小模型 LoRA 后会把短代码题误解为继续生成测试、元信息或对话 token。
```

### A. Tiny smoke

命令：

```bash
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

输出：

```text
outputs/qwen3_1_7b_base_agentless_mvp/fileloc/metrics.json
outputs/qwen3_1_7b_base_agentless_mvp/fileloc/predictions.jsonl
```

结果：

```text
count: 1
gold: src/demo/parser.py
pred: src/demo/parser.py
parse_ok: 1.0
hit@1: 1.0
hit@3: 1.0
hit@5: 1.0
precision / recall / f1: 1.0 / 1.0 / 1.0
```

解释：

```text
只证明真实模型加载和链路可跑，不代表真实效果。
```

### F. 1.7B base + 5k HQ Repair LoRA

5k LoRA 训练已完成：

```text
output: outputs/qwen3_1_7b_base_repair_lora_5k_hq_e1_lr5e5
adapter: outputs/qwen3_1_7b_base_repair_lora_5k_hq_e1_lr5e5/adapter
global_step: 563
final val_loss: 0.8818271520
```

评测命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=300 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_repair_lora_5k_hq_agentless_swe300_top5_gpu \
ADAPTER=outputs/qwen3_1_7b_base_repair_lora_5k_hq_e1_lr5e5/adapter \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

指标：

| metric | 1.7B base | 1k LoRA | 5k LoRA |
| --- | ---: | ---: | ---: |
| precision | 0.2778 | 0.4448 | 0.4163 |
| recall | 0.5733 | 0.4733 | 0.4833 |
| f1 | 0.3303 | 0.4496 | 0.4283 |
| exact_match | 0.1933 | 0.4367 | 0.3967 |
| hit@1 | 0.4100 | 0.4633 | 0.4167 |
| hit@3 | 0.5067 | 0.4633 | 0.4533 |
| hit@5 | 0.5733 | 0.4733 | 0.4833 |
| parse_ok | 0.9933 | 0.6333 | 0.9867 |

结论：

```text
5k HQ LoRA 的语言模型 val_loss 更低，且 parse_ok 从 1k 的 63.33% 恢复到 98.67%。
但 fileloc 主指标没有追上 base：hit@5=48.33%，仍低于 1.7B base 的 57.33%。
它也没有保住 1k LoRA 的 top-1/precision 优势：hit@1 从 46.33% 降到 41.67%。
```

### G. Qwen3-4B base Agentless fileloc

已完成。

命令：

```bash
CUDA_VISIBLE_DEVICES=1 \
MODEL=/gfs/space/private/fengzl/Models/Qwen/Qwen3-4B \
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=300 \
OUTPUT_ROOT=outputs/qwen3_4b_base_agentless_swe300_top5_gpu \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

输出：

```text
outputs/qwen3_4b_base_agentless_swe300_top5_gpu/fileloc/metrics.json
outputs/qwen3_4b_base_agentless_swe300_top5_gpu/fileloc/predictions.jsonl
```

指标：

| metric | Qwen3-1.7B base | Qwen3-4B base | delta |
| --- | ---: | ---: | ---: |
| precision | 0.2778 | 0.2134 | -0.0644 |
| recall | 0.5733 | 0.8567 | +0.2833 |
| f1 | 0.3303 | 0.3260 | -0.0043 |
| exact_match | 0.1933 | 0.0367 | -0.1567 |
| hit@1 | 0.4100 | 0.6167 | +0.2067 |
| hit@3 | 0.5067 | 0.7933 | +0.2867 |
| hit@5 | 0.5733 | 0.8567 | +0.2833 |
| parse_ok | 0.9933 | 0.9967 | +0.0033 |

结论：

```text
换更大 base 对 Agentless-style top-k file localization 非常有效。
4B base 的 hit@5=85.67%，明显高于 1.7B base 的 57.33% 和 1k LoRA 的 47.33%。
它平均会给更多候选文件，所以 precision/exact_match 低，但作为 Agentless 第一阶段召回器更强。
```

### H. 1.7B base + 10k HQ Repair LoRA

10k HQ 文件实际有 8850 条样本。

训练命令：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python3 scripts/train_repair_corpus_lora.py \
  --model /gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base \
  --data data/experiments/second_stage_10k_hq/corpus/repair_corpus_semantic.jsonl \
  --output outputs/qwen3_1_7b_base_repair_lora_10k_hq_e1_lr5e5 \
  --max-length 4096 \
  --epochs 1 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr 5e-5
```

训练摘要：

```text
adapter: outputs/qwen3_1_7b_base_repair_lora_10k_hq_e1_lr5e5/adapter
global_step: 996
final val_loss: 0.8737109059
status: done
```

评测命令：

```bash
CUDA_VISIBLE_DEVICES=1 \
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=300 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_repair_lora_10k_hq_agentless_swe300_top5_gpu \
ADAPTER=outputs/qwen3_1_7b_base_repair_lora_10k_hq_e1_lr5e5/adapter \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

输出：

```text
outputs/qwen3_1_7b_base_repair_lora_10k_hq_agentless_swe300_top5_gpu/fileloc/metrics.json
outputs/qwen3_1_7b_base_repair_lora_10k_hq_agentless_swe300_top5_gpu/fileloc/predictions.jsonl
```

指标：

| metric | 1k LoRA | 5k LoRA | 10k LoRA |
| --- | ---: | ---: | ---: |
| precision | 0.4448 | 0.4163 | 0.3977 |
| recall | 0.4733 | 0.4833 | 0.5100 |
| f1 | 0.4496 | 0.4283 | 0.4172 |
| exact_match | 0.4367 | 0.3967 | 0.3667 |
| hit@1 | 0.4633 | 0.4167 | 0.4100 |
| hit@3 | 0.4633 | 0.4533 | 0.4667 |
| hit@5 | 0.4733 | 0.4833 | 0.5100 |
| parse_ok | 0.6333 | 0.9867 | 0.9433 |

结论：

```text
扩大 Repair LoRA 数据量后，LM val_loss 下降，hit@5 从 1k 的 47.33% 提到 10k 的 51.00%。
但 10k LoRA 仍低于 1.7B base 的 hit@5=57.33%，并且 precision / f1 / exact_match 持续回落。
当前不能把更多 Repair Corpus LoRA 解释为 Agentless top-k fileloc 的稳定提升。
```

### I. Qwen3-4B base + 1k HQ Repair LoRA

训练命令：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python3 scripts/train_repair_corpus_lora.py \
  --model /gfs/space/private/fengzl/Models/Qwen/Qwen3-4B \
  --data data/experiments/second_stage_1k_hq/corpus/repair_corpus_semantic.jsonl \
  --output outputs/qwen3_4b_base_repair_lora_1k_hq_e1_lr5e5 \
  --max-length 4096 \
  --epochs 1 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr 5e-5
```

训练摘要：

```text
adapter: outputs/qwen3_4b_base_repair_lora_1k_hq_e1_lr5e5/adapter
trainable params: 33,030,144 / 4,055,498,240 = 0.8145%
global_step: 113
final val_loss: 0.9024094290
status: done
```

评测命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL=/gfs/space/private/fengzl/Models/Qwen/Qwen3-4B \
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=300 \
OUTPUT_ROOT=outputs/qwen3_4b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu \
ADAPTER=outputs/qwen3_4b_base_repair_lora_1k_hq_e1_lr5e5/adapter \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

输出：

```text
outputs/qwen3_4b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/fileloc/metrics.json
outputs/qwen3_4b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/fileloc/predictions.jsonl
```

指标：

| metric | 4B base | 4B LoRA 1k | delta |
| --- | ---: | ---: | ---: |
| precision | 0.2134 | 0.3237 | +0.1103 |
| recall | 0.8567 | 0.7933 | -0.0633 |
| f1 | 0.3260 | 0.4067 | +0.0807 |
| exact_match | 0.0367 | 0.1900 | +0.1533 |
| hit@1 | 0.6167 | 0.5767 | -0.0400 |
| hit@3 | 0.7933 | 0.7367 | -0.0567 |
| hit@5 | 0.8567 | 0.7933 | -0.0633 |
| parse_ok | 0.9967 | 1.0000 | +0.0033 |

结论：

```text
4B LoRA 与 1.7B LoRA 方向一致：更准、更像少文件定位器，但 top-k 覆盖下降。
如果 Agentless 第一阶段主目标是召回候选文件，4B base 目前优于 4B Repair LoRA。
如果后续阶段更看重精简候选集或 exact match，4B LoRA 值得单独作为 rerank / refine 模块尝试。
```

### B. SWE Lite candidate-pool 50 条，旧 prompt

命令：

```bash
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=50 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_agentless_mvp_swe50 \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

输出：

```text
outputs/qwen3_1_7b_base_agentless_mvp_swe50/fileloc/metrics.json
outputs/qwen3_1_7b_base_agentless_mvp_swe50/fileloc/predictions.jsonl
```

指标：

```text
count: 50
precision: 0.3967
recall: 0.44
f1: 0.4048
exact_match: 0.38
hit@1: 0.42
hit@3: 0.42
hit@5: 0.42
parse_ok: 0.86
avg_pred_len: 2.16
empty predictions: 0
```

按 repo：

```text
astropy/astropy: n=6,  hit@5=0.833, recall=1.000
django/django:   n=44, hit@5=0.364, recall=0.364
```

问题：

```text
旧 prompt 没有限制最多 5 个文件，有些样本会输出过长列表。
这会让 recall 有时虚高，不适合作为主结果。
```

### C. SWE Lite candidate-pool 50 条，top-5 prompt

命令：

```bash
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=50 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_agentless_mvp_swe50_top5 \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

输出：

```text
outputs/qwen3_1_7b_base_agentless_mvp_swe50_top5/fileloc/metrics.json
outputs/qwen3_1_7b_base_agentless_mvp_swe50_top5/fileloc/predictions.jsonl
```

指标：

```text
count: 50
precision: 0.2267
recall: 0.46
f1: 0.2687
exact_match: 0.16
hit@1: 0.36
hit@3: 0.46
hit@5: 0.46
parse_ok: 0.98
avg_pred_len: 4.02
empty predictions: 1
```

按 repo：

```text
astropy/astropy: n=6,  hit@5=0.833, recall=0.833
django/django:   n=44, hit@5=0.409, recall=0.409
```

主结论：

```text
top-5 prompt 是更严格、更接近 file localization 的结果。
Qwen3-1.7B-Base 在 50 条 candidate-pool SWE Lite 上 hit@5=46%，parse_ok=98%。
这个说明 base + Agentless fileloc workflow 有可测信号，但还不够强。
```

### D. Repair Corpus 1k HQ LoRA 训练

命令：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python3 scripts/train_repair_corpus_lora.py \
  --model /gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base \
  --data data/experiments/second_stage_1k_hq/corpus/repair_corpus_semantic.jsonl \
  --output outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5 \
  --max-length 4096 \
  --epochs 1 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr 5e-5
```

输出：

```text
outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/adapter
outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/done.json
outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/train_log.jsonl
```

训练摘要：

```text
model: Qwen3-1.7B-Base
data: 1k high-quality Repair Corpus
trainable params: 17,432,576 / 1,738,007,552 = 1.0030%
global_step: 113
final val_loss: 0.9448015362
status: done
```

### E. SWE Lite candidate-pool 300 条，base vs Repair LoRA

base 命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=300 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_agentless_mvp_swe300_top5_gpu \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

LoRA 命令：

```bash
CUDA_VISIBLE_DEVICES=1 \
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl \
SWE_LIMIT=300 \
OUTPUT_ROOT=outputs/qwen3_1_7b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu \
ADAPTER=outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/adapter \
MAX_NEW_TOKENS=96 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

指标：

| metric | base | Repair LoRA | delta |
| --- | ---: | ---: | ---: |
| precision | 0.2778 | 0.4448 | +0.1670 |
| recall | 0.5733 | 0.4733 | -0.1000 |
| f1 | 0.3303 | 0.4496 | +0.1192 |
| exact_match | 0.1933 | 0.4367 | +0.2433 |
| hit@1 | 0.4100 | 0.4633 | +0.0533 |
| hit@3 | 0.5067 | 0.4633 | -0.0433 |
| hit@5 | 0.5733 | 0.4733 | -0.1000 |
| parse_ok | 0.9933 | 0.6333 | -0.3600 |

输出形态统计：

| stat | base | Repair LoRA |
| --- | ---: | ---: |
| avg_pred_len | 3.84 | 1.25 |
| empty predictions | 0 | 1 |
| predictions with >5 files | 0 | 7 |
| candidate path match rate | 0.961 | 0.960 |
| hit@1 count | 123 / 300 | 139 / 300 |
| hit@3 count | 152 / 300 | 139 / 300 |
| hit@5 count | 172 / 300 | 142 / 300 |

配对差异：

```text
hit@1: LoRA only 23, base only 7, both 116, neither 154
hit@3: LoRA only 17, base only 30, both 122, neither 131
hit@5: LoRA only 18, base only 48, both 124, neither 110
exact_match: LoRA only 79, base only 6, both 52, neither 163
```

当前结论：

```text
Repair LoRA 起效果了，但效果不是单向提升。
它把模型从 top-k 覆盖型输出推向更激进的 top-1 / 单文件定位：
- hit@1、precision、f1、exact_match 明显提升
- hit@3、hit@5、recall 明显下降
- parse_ok 下降，很多输出可抽取路径但不是 {"source_files": [...]} JSON 对象
```

因此当前不能说 LoRA 全面优于 base；更准确的说法是：

```text
1k Repair Corpus LoRA 对 Agentless file localization 有可测影响。
它提升了首选文件定位和单文件 exact match，但损害了 top-k 候选覆盖与格式遵循。
```

## 当前如何解释结果

不要说这是 pass@k。当前是：

```text
Agentless-style file localization
```

指标含义：

```text
hit@1 / hit@3 / hit@5:
  predicted top-k files 是否包含至少一个 gold source file

recall:
  对 gold source files 的覆盖率

precision:
  预测文件中有多少是真的 gold source file

parse_ok:
  输出是否能解析成 JSON
```

不是：

```text
生成 patch -> 跑测试 -> pass@k
```

当前结果边界：

```text
输入的 candidate_files 是从同 repo 的 SWE Lite gold patch 文件池构造的，不是完整仓库 tree。
这个设置用于快速 MVP，不代表完整 Agentless。
```

当前主比较：

```text
不是和普通非 LLM 方法比较。
用户明确要求先比较：
原始 Qwen3-1.7B-Base
vs
用中训练语料 Repair Corpus LoRA 后的 Qwen3-1.7B-Base

用户离开前又要求如果跑完就扩大规模或换更大 base：
因此追加完成了 Qwen3-4B base 与 Qwen3-4B + 1k Repair LoRA 对照。
```

结论口径：

```text
1.7B LoRA 有效果：precision / f1 / exact_match 上升，1k 时 hit@1 也上升。
LoRA 也有副作用：hit@3 / hit@5 / recall 下降，1k 时 parse_ok 明显下降。
扩大到 5k/10k 后 parse_ok 恢复、hit@5 小幅恢复，但仍低于 1.7B base。
换到 Qwen3-4B base 后，Agentless top-k fileloc 明显增强，4B base 是当前最佳召回器。
```

## 环境状态

运行时发现：

```text
默认 sandbox 下看不到 CUDA。
使用 sandbox_permissions=require_escalated 后可以访问 4x H800 80GB。
```

当前训练与 300 条 base/LoRA 评测均已用 GPU 跑完。后续 GPU 命令也需要 escalated 权限，否则 torch 会回退到 CPU 或报 CUDA 初始化问题。

## 推荐下一步

优先级 1：补真正 Agentless repo-tree 输入。

```text
当前 candidate_files 来自同 repo 的 SWE Lite gold 文件池，仍是受控候选池。
下一步需要为每个 SWE instance materialize repo 或读取已有 repo tree，然后生成：

candidate_files = all source files in repo at base_commit

这样才能判断 Qwen3-4B base 的 85.67% hit@5 在完整文件树里还能保留多少。
```

优先级 2：修 LoRA 输出格式，并区分召回器与精排器。

```text
1.7B 1k LoRA 的 parse_ok 只有 63.33%，但 5k/10k/4B LoRA 格式基本恢复。
LoRA 的稳定现象是 precision / exact_match 更高、top-k recall 更低。
建议把 4B base 作为 fileloc 召回器，把 LoRA 作为 refine / rerank 候选模块单独评估。
```

优先级 3：做 constrained / filtered fileloc 对照。

```text
- prompt 明确要求 JSON object，不接受 markdown fence 或裸数组
- 试 "return exactly 5 files when possible" prompt
- 在 evaluator 里增加 candidate_files 过滤 / 规范化，分别报告 raw 与 filtered 指标
- 对 4B base 与 4B LoRA 同时跑，确认 LoRA 下降是否来自候选数量变少
```

优先级 4：如果 fileloc 有稳定信号，再扩展 Agentless 第二阶段：

```text
selected files -> skeleton/snippet localization -> Search/Replace patch candidate -> syntax/test validation
```

那时才谈 pass@1 / pass@k。

## 常用查看命令

## 2026-06-12：8B / 14B Base + 1k HQ LoRA 三任务 ablation

这轮只使用中训练 repair corpus LoRA，不做 SFT。SFT 数据合成线保持冻结。

训练数据：

```text
data/experiments/second_stage_1k_hq/corpus/repair_corpus_semantic.jsonl
```

训练配置：

```text
epoch=1
lr=5e-5
max_length=2048
batch_size=1
gradient_accumulation_steps=8
```

备注：8B/14B 都尝试过 `max_length=4096`，单卡会 OOM，因此本轮使用 `max_length=2048`。

适配器：

```text
outputs/qwen3_8b_base_repair_lora_1k_hq_e1_lr5e5_len2048/adapter
outputs/qwen3_14b_base_repair_lora_1k_hq_e1_lr5e5_len2048/adapter
```

训练集 repair 验证 loss：

```text
8B LoRA:  0.8385251587629319
14B LoRA: 0.7857656159996986
```

HumanEval / MBPP 评测配置：

```text
scripts/run_qwen_ab_eval.py
prompt_style=chat
max_length=2048
max_new_tokens=384
timeout=8
```

Agentless SWE 配置：

```text
scripts/run_qwen_small_base_agentless_mvp.sh
SWE_INPUT=data/eval/swe_lite_fileloc_candidates.jsonl
SWE_LIMIT=300
MAX_NEW_TOKENS=96
```

汇总文件：

```text
outputs/qwen3_8b_14b_base_lora1k_len2048_three_task_ablation_summary.json
```

最终结果：

| Model | HumanEval | MBPP | SWE fileloc hit@1 | SWE fileloc hit@5 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-8B-Base | 90/164 = 0.5488 | 543/974 = 0.5575 | 0.5967 | 0.8367 | base |
| Qwen3-8B-Base + LoRA | 90/164 = 0.5488 | 563/974 = 0.5780 | 0.5467 | 0.7633 | HumanEval 持平，MBPP 正向，Agentless 负向 |
| Qwen3-14B-Base | 98/164 = 0.5976 | 715/974 = 0.7341 | 0.6833 | 0.8833 | base |
| Qwen3-14B-Base + LoRA | 103/164 = 0.6280 | 706/974 = 0.7248 | 0.7000 | 0.8967 | HumanEval 正向，MBPP 小幅负向，Agentless 正向 |

关键解读：

```text
8B:
  - LoRA 没有损坏基础代码能力，HumanEval 持平。
  - MBPP +20/974，说明 repair corpus 的代码生成迁移有一点正信号。
  - Agentless file localization hit@5 下降 7.33 pp，说明这个 LoRA 在 8B 上可能让定位更保守/召回下降。

14B:
  - HumanEval +5/164，Agentless hit@5 +1.33 pp、hit@1 +1.67 pp。
  - MBPP -9/974，属于小幅负迁移。
  - 更适合作为下一轮扩大训练或调参的 base，因为 Agentless 和 HumanEval 同时正向。
```

对用户问题“LoRA 后有没有提升”的严格回答：

```text
有，但不是全任务一致提升。
8B: MBPP 提升，HumanEval 持平，Agentless 下降。
14B: HumanEval 和 Agentless 提升，MBPP 小幅下降。
```

## 2026-06-12：Qwen3-30B-A3B Base 下载状态

用户要求如果本地没有就下载 Qwen3-30B-A3B-Base。已确认本地原先只有：

```text
/gfs/space/private/fengzl/Models/Qwen/Qwen3-30B-A3B-Thinking-2507
/gfs/space/private/xb/model/Qwen3-30B-A3B-Instruct-2507
```

没有纯 base 路径：

```text
/gfs/space/private/xb/model/Qwen3-30B-A3B
/gfs/space/private/xb/model/Qwen3-30B-A3B-Base
```

已从 ModelScope 下载并校验：

```text
ModelScope ID: Qwen/Qwen3-30B-A3B
Local path:    /gfs/space/private/xb/model/Qwen3-30B-A3B
model_type:    qwen3_moe
architecture:  Qwen3MoeForCausalLM
layers:        48
hidden_size:   2048
experts:       128
active experts per token: 8
safetensors:   16 files
```

下一步建议：

```text
1. 不要单卡直接训练 30B-A3B LoRA；虽然 active params 约 3B，但 MoE 全专家权重仍需加载。
2. 当前 scripts/train_repair_corpus_lora_fsdp.py 已补 --max-steps、low_cpu_mem_usage、cpu_ram_efficient_loading、sync_module_states。
3. 但 4 卡 H800 Trainer FSDP smoke 仍失败，不能直接用现有脚本跑 30B。
4. 下一步应使用 DeepSpeed ZeRO-3 或 Accelerate/FSDP init-empty-weights 这类“构建时分片”的路径。
5. 训练成功后再评测同三任务：HumanEval、MBPP、Agentless SWE fileloc 300。
6. 若 30B-A3B 对 Agentless 正向更稳定，再扩大到 5k/10k HQ 或 repo-tree / patch-plan 版本。
```

30B smoke 记录：

```text
outputs/qwen3_30b_a3b_repair_lora_smoke_status.json

attempt 1:
  output: outputs/qwen3_30b_a3b_repair_lora_1k_hq_smoke_len512
  command: torchrun --nproc_per_node=4 scripts/train_repair_corpus_lora_fsdp.py ...
  max_steps=1, max_length=512, lora_r=8
  result: SIGKILL during model loading at about 76%

attempt 2:
  output: outputs/qwen3_30b_a3b_repair_lora_1k_hq_smoke2_len512
  added:
    low_cpu_mem_usage=True
    fsdp cpu_ram_efficient_loading=True
    fsdp sync_module_states=True
    ACCELERATE_USE_FSDP=true
    FSDP_CPU_RAM_EFFICIENT_LOADING=true
  result: SIGKILL during model loading at about 77%

environment:
  deepspeed installed: false
  accelerate installed: true
```

查看指标：

```bash
cat outputs/qwen3_1_7b_base_agentless_mvp_swe300_top5_gpu/fileloc/metrics.json
cat outputs/qwen3_1_7b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/fileloc/metrics.json
cat outputs/qwen3_1_7b_base_repair_lora_5k_hq_agentless_swe300_top5_gpu/fileloc/metrics.json
cat outputs/qwen3_1_7b_base_repair_lora_10k_hq_agentless_swe300_top5_gpu/fileloc/metrics.json
cat outputs/qwen3_4b_base_agentless_swe300_top5_gpu/fileloc/metrics.json
cat outputs/qwen3_4b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/fileloc/metrics.json
```

查看预测：

```bash
sed -n '1,20p' outputs/qwen3_1_7b_base_agentless_mvp_swe300_top5_gpu/fileloc/predictions.jsonl
sed -n '1,20p' outputs/qwen3_1_7b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/fileloc/predictions.jsonl
sed -n '1,20p' outputs/qwen3_4b_base_agentless_swe300_top5_gpu/fileloc/predictions.jsonl
sed -n '1,20p' outputs/qwen3_4b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/fileloc/predictions.jsonl
```

汇总 repo 维度：

```bash
python3 - <<'PY'
import json
from pathlib import Path
root = Path("outputs/qwen3_1_7b_base_agentless_mvp_swe300_top5_gpu/fileloc")
rows = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines() if line.strip()]
by_repo = {}
for row in rows:
    repo = row.get("repo") or "unknown"
    d = by_repo.setdefault(repo, {"n": 0, "hit5": 0, "recall": 0.0})
    d["n"] += 1
    d["hit5"] += int(row["metrics"]["hit@5"])
    d["recall"] += float(row["metrics"]["recall"])
for repo, d in sorted(by_repo.items()):
    print(repo, d["n"], d["hit5"] / d["n"], d["recall"] / d["n"])
PY
```

## Git / 工作区注意

当前工作区本来已有用户/前序未提交改动，例如：

```text
docs/QWEN_AB_TEST_HANDOFF.md
scripts/run_qwen_ab_eval.py
data/
outputs/
scripts/run_second_stage_5k_experiment.sh
scripts/train_repair_corpus_lora_fsdp.py
```

不要 `git add .`，不要回滚无关文件。

本轮相关新增/改动主要是：

```text
docs/QWEN_SMALL_BASE_AGENTLESS_MVP_DESIGN_ZH.md
docs/QWEN_SMALL_BASE_AGENTLESS_MVP_HANDOFF_ZH.md
scripts/run_agentless_swe_lite_fileloc.py
scripts/run_qwen_small_base_agentless_mvp.sh
scripts/build_swe_fileloc_candidates.py
tests/fixtures/swe_lite_tiny.jsonl
data/eval/swe_lite_fileloc_candidates.jsonl
outputs/qwen3_1_7b_base_agentless_mvp*
outputs/qwen3_1_7b_base_repair_lora_1k_hq_e1_lr5e5/
outputs/qwen3_1_7b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/
outputs/qwen3_1_7b_base_repair_lora_5k_hq_e1_lr5e5/
outputs/qwen3_1_7b_base_repair_lora_5k_hq_agentless_swe300_top5_gpu/
outputs/qwen3_1_7b_base_repair_lora_10k_hq_e1_lr5e5/
outputs/qwen3_1_7b_base_repair_lora_10k_hq_agentless_swe300_top5_gpu/
outputs/qwen3_4b_base_agentless_swe300_top5_gpu/
outputs/qwen3_4b_base_repair_lora_1k_hq_e1_lr5e5/
outputs/qwen3_4b_base_repair_lora_1k_hq_agentless_swe300_top5_gpu/
```

## 2026-06-12 更新：30B-A3B Base SWE 300 已跑完

原始 SWE prompt 在 30B-A3B 上会出现生成阶段卡住。已新增并验证 `--prompt-style compact`：

```text
Select source files to edit...
Return exactly one line of JSON: {"source_files":["path/to/file.py"]}
```

最终使用单卡 H800 跑完 300 条：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python3 scripts/run_agentless_swe_lite_fileloc.py \
  --input data/eval/swe_lite_fileloc_candidates.jsonl \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --output-dir outputs/qwen3_30b_a3b_base_agentless_swe300_compact_single/fileloc \
  --limit 300 \
  --max-new-tokens 32 \
  --max-input-tokens 4096 \
  --max-candidate-files 300 \
  --max-issue-chars 3000 \
  --prompt-style compact \
  --device auto
```

结果：

```text
outputs/qwen3_30b_a3b_base_agentless_swe300_compact_single/fileloc/metrics.json

count:       300
precision:   0.7094
recall:      0.7133
f1:          0.7106
exact_match: 0.7067
hit@1:       0.7133
hit@3:       0.7133
hit@5:       0.7133
parse_ok:    0.9933
```

注意：compact prompt 通常只让模型输出 1 个文件，所以 hit@1/hit@3/hit@5 相同。这是当前 30B base 的稳定 agentless fileloc 指标，可用于后续和 30B LoRA / CPT 后模型对比。

## 2026-06-12 30B-A3B Base + LiveCodeBench 进展

用户要求尝试跑起 `Qwen3-30B-A3B` base ablation，并新增 LiveCodeBench。

### 已完成

1. 30B-A3B base 本地模型已可用于推理评测：

```text
/gfs/space/private/xb/model/Qwen3-30B-A3B
```

2. 现有评测脚本已支持 `device_map=auto` 多卡推理：

```text
scripts/run_qwen_ab_eval.py
scripts/run_agentless_swe_lite_fileloc.py
```

3. 新增 LiveCodeBench lite runner：

```text
scripts/run_qwen_lcb_eval.py
```

支持：

```text
- stdin/stdout 竞赛题
- metadata.func_name 函数题
- public_test_cases + private_test_cases
- private_test_cases 编码：base64(zlib(pickle(json_string)))
- base / PEFT LoRA A/B
- device_map=auto
```

LCB 数据通过 ModelScope 下载，HF 大文件链路在本机不稳定。不要打印用户 token 或 ModelScope 临时 URL。

已下载：

```text
data/eval/livecodebench/code_generation_lite/README.md
data/eval/livecodebench/code_generation_lite/code_generation_lite.py
data/eval/livecodebench/code_generation_lite/test6.jsonl
```

`test6.jsonl` 是 v6 切片，175 题，大小 134303240 bytes。

### Smoke 结果

HumanEval/MBPP 1 条 smoke：

```text
output: outputs/qwen3_30b_a3b_base_humaneval_mbpp_smoke/
model:  Qwen3-30B-A3B base
device: CUDA_VISIBLE_DEVICES=1,2,3 + device_map=auto

HumanEval: 0/1
MBPP:      1/1
elapsed:   119.32 sec
```

LiveCodeBench v6 3 条 smoke：

```text
output: outputs/qwen3_30b_a3b_base_lcb_v6_smoke/
model:  Qwen3-30B-A3B base
device: CUDA_VISIBLE_DEVICES=1,2,3 + device_map=auto

LCB v6: 2/3 pass@1 = 0.6667
elapsed: 121.98 sec
```

SWE file-localization 20 条 smoke：

```text
output: outputs/qwen3_30b_a3b_base_agentless_swe20_smoke/fileloc/
model:  Qwen3-30B-A3B base
device: CUDA_VISIBLE_DEVICES=1,2,3 + device_map=auto

count:       20
hit@1:       0.60
hit@3:       0.60
hit@5:       0.70
recall:      0.70
precision:   0.185
exact_match: 0.05
parse_ok:    0.75
```

这个结果说明 30B base 的 agentless fileloc 已经有可见信号，20 条小样本上强于前面小模型 smoke。但还没跑完 300 条。

### 当前 SWE 300 状态

为扩大到 300 条，启动过：

```bash
CUDA_VISIBLE_DEVICES=1,2,3 PYTHONUNBUFFERED=1 python3 scripts/run_agentless_swe_lite_fileloc.py \
  --input data/eval/swe_lite_fileloc_candidates.jsonl \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --output-dir outputs/qwen3_30b_a3b_base_agentless_swe300_inc/fileloc \
  --limit 300 \
  --max-new-tokens 64 \
  --generation-max-time 30 \
  --device auto \
  --device-map auto
```

脚本已改成逐条 append `predictions.jsonl`，支持断点续跑和 `--start-index`。

当前已保留前 4 条：

```text
outputs/qwen3_30b_a3b_base_agentless_swe300_inc/fileloc/predictions.jsonl
```

前 4 条均 hit@5 命中。第 5 条和从第 6 条续跑时，多卡 `device_map=auto` 生成阶段出现 GPU1-3 利用率为 0 的同步卡住现象。已停止相关 30B 评测进程，没有保留后台 30B 进程。

之后又发现四卡被另一个 CPT 训练占满：

```text
/usr/bin/python -u /gfs/space/private/wujn/last/training/train_qwen_cpt_fsdp.py
--model_path /gfs/space/private/fengzl/Models/Qwen/Qwen2.5-Math-7B
--data_path /gfs/space/private/wujn/last/ablation/data_route_16m/original_scaled.jsonl
--max_steps 250
```

不要杀这个训练，除非用户明确要求。

### 下一步建议

GPU 释放后优先按这个顺序继续：

1. 单卡 80GB 测试 30B-A3B SWE index 6，验证卡顿是否来自 `device_map=auto` 多卡同步。

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python3 scripts/run_agentless_swe_lite_fileloc.py \
  --input data/eval/swe_lite_fileloc_candidates.jsonl \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --output-dir outputs/qwen3_30b_a3b_base_agentless_swe_single_gpu_probe/fileloc \
  --limit 6 \
  --start-index 6 \
  --max-new-tokens 64 \
  --max-input-tokens 4096 \
  --max-candidate-files 300 \
  --max-issue-chars 4000 \
  --max-repo-chars 8000 \
  --device auto
```

2. 如果单卡能跑，继续 SWE 300 单卡增量：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python3 scripts/run_agentless_swe_lite_fileloc.py \
  --input data/eval/swe_lite_fileloc_candidates.jsonl \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --output-dir outputs/qwen3_30b_a3b_base_agentless_swe300_single_gpu/fileloc \
  --limit 300 \
  --max-new-tokens 64 \
  --max-input-tokens 4096 \
  --max-candidate-files 300 \
  --max-issue-chars 4000 \
  --max-repo-chars 8000 \
  --device auto
```

3. 跑 LCB v6 扩展样本，比如 50 条：

```bash
CUDA_VISIBLE_DEVICES=1,2,3 PYTHONUNBUFFERED=1 python3 scripts/run_qwen_lcb_eval.py \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --files data/eval/livecodebench/code_generation_lite/test6.jsonl \
  --output outputs/qwen3_30b_a3b_base_lcb_v6_50 \
  --limit 50 \
  --max-new-tokens 768 \
  --timeout 12 \
  --prompt-style chat \
  --only-model base \
  --device-map auto
```

4. 跑 HumanEval full + MBPP 子集或 full：

```bash
CUDA_VISIBLE_DEVICES=1,2,3 PYTHONUNBUFFERED=1 python3 scripts/run_qwen_ab_eval.py \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --repair-corpus data/experiments/second_stage_1k_hq/corpus/repair_corpus_semantic.jsonl \
  --humaneval data/eval/humaneval/HumanEval.jsonl \
  --mbpp data/eval/mbpp/MBPP.jsonl \
  --output outputs/qwen3_30b_a3b_base_humaneval_full_mbpp200 \
  --max-length 2048 \
  --max-new-tokens 384 \
  --timeout 8 \
  --humaneval-prompt-style chat \
  --mbpp-prompt-style chat \
  --only-model base \
  --device-map auto \
  --skip-repair-loss \
  --mbpp-limit 200
```

5. 30B LoRA 的 FSDP 路径仍不建议继续用：加载阶段 SIGKILL，原因是脚本在每个 rank 先完整加载 30B-A3B 再交给 FSDP 分片，峰值内存过高。后续如果要多卡训练，优先 DeepSpeed ZeRO-3 或真正 init-empty-weights / 构建时分片方案。不要把 FSDP 失败误解为 30B base 不能评测；base 推理已经跑通。

### 2026-06-12 最新更新：30B-A3B LoRA ablation 已早停

已用单进程 `device_map=auto` 跑通 30B-A3B attention-only LoRA：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONUNBUFFERED=1 python3 scripts/train_repair_corpus_lora.py \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --data data/experiments/second_stage_1k_hq/corpus/repair_corpus_semantic.jsonl \
  --output outputs/qwen3_30b_a3b_repair_lora_attn_only_devicemap_1k_len1024_s100 \
  --max-length 1024 --epochs 1 --batch-size 1 --grad-accum 4 --lr 5e-5 \
  --max-steps 100 --logging-steps 5 --lora-r 8 --lora-alpha 16 \
  --lora-target-modules q_proj,k_proj,v_proj,o_proj --device-map auto --skip-eval
```

结果：

- adapter: `outputs/qwen3_30b_a3b_repair_lora_attn_only_devicemap_1k_len1024_s100/adapter`
- trainable params: 6,684,672 / 30,538,807,296 = 0.0219%
- `done.json`: `global_step=100`
- loss 从约 1.679 降到 1.420

30B-A3B base vs LoRA 在 SWE-300 compact fileloc 上：

- base: `outputs/qwen3_30b_a3b_base_agentless_swe300_compact_single/fileloc/metrics.json`
  - hit@1/hit@3/hit@5 = 0.7133
  - exact_match = 0.7067
  - parse_ok = 0.9933
- LoRA: `outputs/qwen3_30b_a3b_repair_lora_attn_only_s100_agentless_swe300_compact_single/fileloc/metrics.json`
  - hit@1/hit@3/hit@5 = 0.6933
  - exact_match = 0.6933
  - parse_ok = 1.0

结论：这条 30B LoRA 在当前主要目标 Agentless SWE file localization 上相对 base 回退 2.0 个百分点，因此按用户要求早停后续完整 ablation，避免继续占用 GPU。

早停时的 HumanEval 部分结果：

- 进程：`724443`，命令为 `scripts/run_qwen_ab_eval.py ... --adapter ... --mbpp-limit 200`
- 已停止；不要误杀无关进程 `741002`，那是另一条 CPT ablation。
- 部分输出：`outputs/qwen3_30b_a3b_repair_lora_attn_only_s100_humaneval_full_mbpp200/repair_lora/humaneval_results.jsonl`
- 已完成 85 / 164，`ok=60`，部分 pass@1 = 0.7059
- 其中 19 条失败是 `NameError: name 'List' is not defined`，原因是当前 HumanEval 抽取逻辑把模型输出里的 `from typing import List` 丢掉，只保留了函数定义。这是评测脚本问题，不能直接当作模型能力下降证据。
- MBPP 尚未开始落盘。

当前判断：

- 主要任务 SWE 已明确回退，所以这条 `lr=5e-5, steps=100, r=8, attention-only, len=1024` LoRA 不值得继续扩 full HE/MBPP/LCB。
- HumanEval 部分分数看起来不差，但被 import 抽取 bug 污染；已修复 `scripts/run_qwen_ab_eval.py` 的 `extract_code()`，现在非 fenced 输出会保留第一个 `def/class` 前的 `import ...` / `from ... import ...` 行。由于当前无 GPU 沙箱直接 import 该脚本会在 `peft/transformer_engine/triton` 初始化处失败，尚未做完整脚本级自检；后续应用 GPU 环境小样本重跑验证。
- 如果继续迭代，建议先降低破坏性：`lr=1e-5~2e-5`、更少 steps 或加入 fileloc/repo-tree 对齐数据；同时修复 HumanEval import 保留问题，再跑小样本闸门。只有 SWE 小样本不回退时再扩 MBPP/LCB/full HE。

### 2026-06-12 迭代更新：温和 30B-A3B LoRA 在 SWE 上转正

针对上一条 `lr=5e-5, steps=100` LoRA 回退，改跑更温和的 attention-only LoRA：

```bash
CUDA_VISIBLE_DEVICES=1,2,3 PYTHONUNBUFFERED=1 python3 scripts/train_repair_corpus_lora.py \
  --model /gfs/space/private/xb/model/Qwen3-30B-A3B \
  --data data/experiments/second_stage_1k_hq/corpus/repair_corpus_semantic.jsonl \
  --output outputs/qwen3_30b_a3b_repair_lora_attn_only_devicemap_1k_len1024_s30_lr1e5 \
  --max-length 1024 --epochs 1 --batch-size 1 --grad-accum 4 --lr 1e-5 \
  --max-steps 30 --logging-steps 5 --lora-r 8 --lora-alpha 16 \
  --lora-target-modules q_proj,k_proj,v_proj,o_proj --device-map auto --skip-eval
```

训练结果：

- adapter: `outputs/qwen3_30b_a3b_repair_lora_attn_only_devicemap_1k_len1024_s30_lr1e5/adapter`
- `done.json`: `global_step=30`
- train loss: step 5 约 1.679，step 30 约 1.615
- trainable params 仍为 6,684,672 / 30,538,807,296 = 0.0219%

SWE-300 compact fileloc 结果：

- base: hit@1/hit@3/hit@5 = 0.7133，exact_match = 0.7067，parse_ok = 0.9933
- s100/lr5e-5 LoRA: hit@1/hit@3/hit@5 = 0.6933，exact_match = 0.6933，parse_ok = 1.0
- s30/lr1e-5 LoRA: hit@1/hit@3/hit@5 = 0.7233，exact_match = 0.7200，parse_ok = 0.9933

汇总文件：`outputs/qwen3_30b_a3b_lora_strength_swe300_summary.json`

结论更新：

- 30B-A3B 不是“不适合 LoRA”；上一条下降更像更新过猛/训练过久导致 fileloc 排序先验漂移。
- 同样 repair corpus、同样 attention-only target，降到 `lr=1e-5, steps=30` 后，SWE fileloc 相对 base 提升约 1.0 个百分点，相对 s100 提升约 3.0 个百分点。
- 评测中第 35 条 `django__django-12308` 的 `generate()` 曾卡住，已按 timeout/fail 计入 s30 结果，未删除样本，因此 s30 的 0.7233 是保守结果。
- 下一步正在跑修复 import 抽取后的 HumanEval/MBPP，用于确认代码生成能力是否被该温和 LoRA 损伤。

### 2026-06-12 最终补充：s30/lr1e-5 四任务 ablation

修复 `scripts/run_qwen_ab_eval.py` 后重跑了代码评测。修复点：

- `extract_code()` 会保留模型输出中第一个 `def/class` 前的 import 行。
- HumanEval chat 模式会把原始 prompt 中的 import 行 prepend 到生成代码前，避免 `List` / `Optional` 等类型注解因 prompt import 丢失而假失败。

最终汇总：`outputs/qwen3_30b_a3b_s30_lr1e5_four_task_ablation_summary.json`

30B-A3B base vs s30/lr1e-5 LoRA：

- Agentless SWE-300 compact fileloc:
  - base hit@1 = 0.7133
  - LoRA hit@1 = 0.7233
  - delta = +0.0100
- HumanEval full:
  - base 143/164 = 0.8720
  - LoRA 143/164 = 0.8720
  - delta = 0
- MBPP first 200:
  - base 145/200 = 0.7250
  - LoRA 145/200 = 0.7250
  - delta = 0
- LiveCodeBench v6 lite first 50:
  - base 20/50 = 0.4000
  - LoRA 20/50 = 0.4000
  - delta = 0

结论：

- 优化后的 `lr=1e-5, steps=30` attention-only LoRA 在主任务 Agentless SWE fileloc 上转正，同时没有损伤 HumanEval、MBPP200、LCB50。
- 对比上一条 `lr=5e-5, steps=100` 的 SWE 回退，最可能原因是更新过猛/训练过久导致 file localization 排序先验漂移；不是 30B-A3B base 或 LoRA 路线本身不可行。
- 后续若继续追效果，优先围绕 fileloc/repo-tree 对齐数据做小步 LoRA，而不是单纯增加 repair LM steps。
