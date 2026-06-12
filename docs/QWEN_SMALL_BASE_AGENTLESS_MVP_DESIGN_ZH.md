# 小 Qwen-Base Agentless MVP 设计

## 目标

先不做 SFT，不走 tool-call trajectory SFT。当前验证目标已经从最初的 base-only smoke 扩展为：

```text
小 Qwen base 模型 + Agentless-style 受控工作流
vs
同一个 Qwen base 在 Repair Corpus 上做 LoRA 后的 Agentless-style 受控工作流
```

这里的“效果”不是最终修复通过率，而是：

```text
在 repo-level bug fixing 的前置文件定位环节，Repair Corpus LoRA 是否改变或提升 base 模型能力。
```

## 冻结范围

暂不做：

```text
SFT
Repair SFT
tool-call trajectory SFT
DPO / RL
full-parameter midtraining
```

Repair Corpus / Repair Card 线用于中训练数据合成与 LoRA 对照实验；SFT 数据合成线仍冻结。

## 参考 Agentless 的部分

Agentless 的关键设计是不用多轮自主 agent，而是把 SWE 修复拆成固定阶段：

```text
localization
  -> repair candidate generation
  -> patch validation / reranking
```

第一版 MVP 只做最便宜、最稳的 localization：

```text
issue/problem statement
  -> predict source files to edit
  -> compare with gold patch source files
```

理由：

- 文件定位是 Agentless 第一阶段，决定后续 patch generation 的上限。
- 小 base 模型直接生成可通过测试的 patch 难度过高，第一版不宜从 pass@1 开始。
- 当前仓库已有 `scripts/run_agentless_swe_lite_fileloc.py`，可以直接评估 `hit@k / recall / F1 / parse_ok`。
- 不引入训练变量，能先判断 workflow 是否值得继续做。

## 模型选择

首选模型：

```text
/gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base
```

理由：

- 标准 `Qwen3ForCausalLM`，当前 HuggingFace 加载路径兼容。
- 体量小，适合快速跑 Agentless MVP 和 LoRA 对照。
- tokenizer 带 Qwen3 chat/template 能力，后续如果扩展到修复候选生成可继续复用。

扩规模后当前最强 fileloc 召回基线：

```text
/gfs/space/private/fengzl/Models/Qwen/Qwen3-4B
```

在同一 300 条 candidate-pool SWE Lite fileloc 设置下，Qwen3-4B base 的 `hit@5=0.8567`，明显高于 Qwen3-1.7B base 的 `hit@5=0.5733`。

暂不建议第一版用：

```text
/gfs/space/private/fengzl/Models/Qwen/Qwen3.5-0.8B
```

该模型配置是 conditional/multimodal 形态，当前脚本未验证直接兼容。

## 当前已落地入口

脚本：

```text
scripts/run_qwen_small_base_agentless_mvp.sh
```

默认行为：

```text
model: /gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base
input: tests/fixtures/swe_lite_tiny.jsonl
task: Agentless-style file localization
output: outputs/qwen3_1_7b_base_agentless_mvp/
```

运行 smoke：

```bash
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

真实评测时传本地 SWE-bench Lite JSONL：

```bash
SWE_INPUT=/path/to/swe_bench_lite.jsonl \
SWE_LIMIT=100 \
bash scripts/run_qwen_small_base_agentless_mvp.sh
```

输入 JSONL 至少需要：

```text
instance_id
repo
problem_statement
patch
```

建议额外提供一个 repo context 字段：

```text
candidate_files: ["src/pkg/a.py", "src/pkg/b.py", ...]
```

或：

```text
repo_structure: "repo tree text..."
file_tree: "repo tree text..."
repository_tree: "repo tree text..."
```

其中 `patch` 只用于抽取 gold source files，不会放进 prompt。`candidate_files` / `repo_structure` 才是 Agentless 第一阶段 prompt 里使用的仓库结构信息；如果不提供，评测会退化成 issue-only 文件名猜测，不能代表 Agentless。

## 指标

`scripts/run_agentless_swe_lite_fileloc.py` 会输出：

```text
parse_ok
precision
recall
f1
hit@1
hit@3
hit@5
exact_match
```

主看：

```text
parse_ok: JSON 是否稳定可解析
hit@5: top-5 是否覆盖至少一个 gold source file
recall: 对多文件 patch 的覆盖情况
```

对 base vs LoRA 对照，还要同时看：

```text
hit@1: LoRA 是否让首选文件更准
precision / exact_match: LoRA 是否变成更强的单文件定位器
hit@3 / hit@5 / recall: LoRA 是否牺牲 top-k 覆盖
parse_ok: LoRA 是否破坏 Agentless workflow 的结构化输出约束
```

建议 MVP 判断标准：

```text
可继续：
- parse_ok >= 80%
- hit@5 明显高于随机或简单路径抽取 baseline
- recall 在 50-100 条 SWE-style 样本上不是接近 0

需要先改 prompt / workflow：
- parse_ok 很低
- 输出大量不存在的路径
- 只复述 issue，不给文件路径
```

## 扩规模实验结论

统一设置：

```text
input: data/eval/swe_lite_fileloc_candidates.jsonl
count: 300
task: Agentless-style candidate-pool file localization
prompt: top-5 source_files JSON
```

关键结果：

| run | precision | recall | f1 | exact_match | hit@1 | hit@3 | hit@5 | parse_ok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B base | 0.2778 | 0.5733 | 0.3303 | 0.1933 | 0.4100 | 0.5067 | 0.5733 | 0.9933 |
| 1.7B LoRA 1k | 0.4448 | 0.4733 | 0.4496 | 0.4367 | 0.4633 | 0.4633 | 0.4733 | 0.6333 |
| 1.7B LoRA 5k | 0.4163 | 0.4833 | 0.4283 | 0.3967 | 0.4167 | 0.4533 | 0.4833 | 0.9867 |
| 1.7B LoRA 10k | 0.3977 | 0.5100 | 0.4172 | 0.3667 | 0.4100 | 0.4667 | 0.5100 | 0.9433 |
| 4B base | 0.2134 | 0.8567 | 0.3260 | 0.0367 | 0.6167 | 0.7933 | 0.8567 | 0.9967 |
| 4B LoRA 1k | 0.3237 | 0.7933 | 0.4067 | 0.1900 | 0.5767 | 0.7367 | 0.7933 | 1.0000 |

当前判断：

```text
Agentless-style fileloc 起效果，换到 Qwen3-4B base 后 top-k 召回最强。
Repair LoRA 有可测影响，但主要表现为 precision / exact_match 提升，top-k recall 下降。
因此当前应把 4B base 作为召回器，把 LoRA 作为候选精排或收缩模块继续验证，而不是直接替代 base 召回。
```

## HumanEval / MBPP LoRA 消融

为回答 “中训练语料 LoRA 后的 Qwen-base 是否比原始 base 更好”，补充跑了通用代码生成 ablation：

```text
script: scripts/run_qwen_ab_eval.py
prompt style: chat
HumanEval: data/eval/humaneval/HumanEval.jsonl
MBPP: data/eval/mbpp/MBPP.jsonl
summary: outputs/qwen_humaneval_mbpp_lora_ablation_summary.json
```

结果：

| run | repair val_loss | HumanEval pass@1 | MBPP pass@1 |
| --- | ---: | ---: | ---: |
| 1.7B base | 1.3714 | 62 / 164 = 0.3780 | 8 / 974 = 0.0082 |
| 1.7B LoRA 10k HQ | 0.8737 | 4 / 164 = 0.0244 | 0 / 974 = 0.0000 |
| 4B base | 1.5532 | 111 / 164 = 0.6768 | 594 / 974 = 0.6099 |
| 4B LoRA 1k HQ | 0.9024 | 110 / 164 = 0.6707 | 565 / 974 = 0.5801 |

判断：

```text
Repair LoRA 明显降低 repair corpus validation loss，但没有提升 HumanEval / MBPP。
1.7B LoRA 10k HQ 在通用代码生成上明显退化。
4B LoRA 1k HQ 退化较小，但 HumanEval / MBPP 仍没有正收益。

因此当前不应把 LoRA 后模型当作更强的通用代码生成模型。
更合理的定位是：LoRA 可能适合作为 repair-domain scoring / reranking / precision-oriented module，
而 base，尤其 4B base，更适合作为 Agentless top-k recall 召回器。
```

## 下一步扩展

如果 file localization 有信号，再做 Agentless 第二层：

```text
1. repo structure localization
   issue + repository tree -> top files

2. skeleton localization
   selected files -> class/function skeleton -> suspicious symbols

3. edit-location localization
   selected snippets -> line/function level locations

4. repair candidate generation
   selected snippets -> Search/Replace edit blocks

5. validation/reranking
   syntax check + existing tests + majority/rerank
```

当前已经补了无沙箱版真实 repo-tree probe：

```text
scripts/build_agentless_repo_tree_inputs.py
scripts/run_agentless_swe_repo_tree_eval.py
scripts/run_qwen_agentless_repo_tree_probe.sh
```

它覆盖：

```text
SWE row + local repo checkout
  -> all source files from real repo tree
  -> repo_tree prompt
  -> fileloc 或 patch-plan 静态评测
```

当前可以评估：

```text
fileloc:
  hit@1 / hit@3 / hit@5 / recall / precision / parse_ok / existing_path_rate

patch-plan:
  source_files + edit_plan + optional unified_diff
  has_edit_plan / has_unified_diff / diff_file_hit@5
```

这仍然不是完整 SWE-bench resolve rate；它不跑项目测试，也不需要 docker 沙箱。要进入完整第 5 步，还需要补：

```text
SWE instance -> checkout repo at base commit
repo tree / skeleton extraction
Search/Replace patch apply
pytest or SWE-bench docker validation
```

## 和 Repair Corpus 线的关系

Repair Card / Repair Corpus 仍然是后续训练数据资产：

```text
PR/Issue/diff -> Repair Card -> Repair Corpus
```

当前顺序是：

```text
先用 base + Agentless workflow 看 localization 是否可行
  -> 用 Repair Corpus 做轻量 LoRA
  -> 比较 base workflow vs LoRA workflow
  -> 如果 LoRA 有稳定收益，再扩到更大 Repair Corpus 或更完整 Agentless repo tree
```

这样能把“workflow 有效”和“训练数据有效”拆开看。

## 2026-06-12 实验结论更新

8B / 14B base + 1k HQ repair LoRA 的三任务 ablation 已完成。汇总文件：

```text
outputs/qwen3_8b_14b_base_lora1k_len2048_three_task_ablation_summary.json
```

结果显示 LoRA 后不是全任务一致提升：

```text
Qwen3-8B-Base + LoRA:
  HumanEval: 90/164 -> 90/164，持平
  MBPP:      543/974 -> 563/974，正向
  Agentless SWE fileloc hit@5: 0.8367 -> 0.7633，负向

Qwen3-14B-Base + LoRA:
  HumanEval: 98/164 -> 103/164，正向
  MBPP:      715/974 -> 706/974，小幅负向
  Agentless SWE fileloc hit@5: 0.8833 -> 0.8967，正向
```

因此当前更合理的判断是：

```text
1. repair corpus LoRA 在更大 base 上更容易保留/提升 Agentless 定位能力。
2. 8B LoRA 虽然提升 MBPP，但对 SWE file localization 召回有损伤。
3. 14B 是下一轮调参/扩数据更合适的密集 base。
4. Qwen3-30B-A3B base 已下载到 /gfs/space/private/xb/model/Qwen3-30B-A3B，但当前 Trainer FSDP 脚本 4 卡 smoke 在加载阶段 SIGKILL；下一轮应先补 DeepSpeed ZeRO-3 或 Accelerate/FSDP init-empty-weights 分片加载，再做 30B LoRA ablation。
```

## 参考

- Agentless paper: https://arxiv.org/abs/2407.01489
- Agentless repository: https://github.com/OpenAutoCoder/Agentless
