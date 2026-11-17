# 给 B：11/20 前只做 100 题 utility pilot

更新：2026-11-16。C 的四组 dev baseline 已完成，结果在 `reports/C_BASELINE_RESULTS.md`。当前没有 QLoRA checkpoint。请用下面这一版未微调模型打分。

## 现在做什么

11/20 前只跑 **100 道 train 题**。这是流程和耗时 pilot，不是正式 utility 标签，也不能用来训练最终 selector。

全量大约 2,172 道可用题、13.2 万个问题–段落对。等团队在 11/23 前确认继续冻结这一版未微调模型后，再把 `--sample` 改为 `0`。如果中途改成 QLoRA，这次 pilot 和任何已写出的 utility 分数都要作废。

## 必须锁定的生成器

- 模型：`Qwen/Qwen2.5-7B-Instruct`
- revision：`a09a35458c702b33eeacc393d103063234e8bc28`。不要省略，否则会追到移动的 main。
- 精度：CUDA 上使用 bfloat16。跑完后检查报告里的 `dtype`。
- prompt 模块：`lanf` 分支的 `code/c_prompt.py`，版本 `c-draft-v1`
- prompt SHA-256：`f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`
- Transformers 5.10.4，tokenizers 0.22.2。不要装回 4.57.6。
- 加载时使用 `use_safetensors=True` 和 `trust_remote_code=False`。`rody/bm25` 上现有的 `from_pretrained` 还没写这两项，pilot 前补上。

`score_utility.py` 会把证据列表用空行拼成字符串，再调用 `messages_for(question, evidence_text)`。空列表就是无证据 baseline，和 C 的生成器一致。C 只把完整短答案规范成 Yes、No 或 Unanswerable；utility 使用 A 提供的原始 reference 答案，不要做这层后处理。

## Pilot 命令

在同一份代码里同时能导入 B 的 `score_utility.py` 和 `lanf` 的 `c_prompt.py`、`common.py`。train 问题、候选段落，以及 A 的 `targets_human_train.jsonl` 要放在 `--data-dir` 下面。脚本会检查可用题和 human targets 是否完全对应。

```bash
PYTHONPATH=code python code/score_utility.py \
  --prompt-module c_prompt \
  --model Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --sample 100 \
  --seed 13 \
  --batch-size 4 \
  --raw-output outputs/selectors/utility/pilot100_raw.jsonl
```

`--sample` 的默认值已经是 100。不要传 `--sample 0`。这次不要写 `--targets-output`：100 题的 target 文件不能当作全量训练集。

终端 JSON 里核对：

- `prompt_sha256` 等于 `f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`
- `revision` 等于上面的 40 位 commit
- `dtype` 是 bfloat16
- 记下 `mean_seconds_per_question` 和 `estimated_full_hours`，用来决定全量是否开跑

把 `pilot100_raw.jsonl` 和这份 JSON 交给 C。

## 冻结之后的全量

只有在 C 和团队书面确认“主生成器就是这一版未微调模型”之后：

```bash
PYTHONPATH=code python code/score_utility.py \
  --prompt-module c_prompt \
  --model Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --sample 0 \
  --seed 13 \
  --batch-size 4 \
  --raw-output outputs/selectors/utility/train_raw.jsonl
```

全量 raw 文件完成并核对 SHA 之后，再用约定的正温度从 raw 生成 targets。温度要记进报告。然后用与 human selector 相同的训练设置训练 utility selector，并在 dev 上导出：

`outputs/selectors/utility/selections_utility_dev.jsonl`

字段保持 `question_id`、`paper_id`、`method`、`ranked_ids`、`scores`，覆盖全部 1,005 道 dev 题，排名至少 7 段。C 生成时仍只取前 3 段，再按文档顺序排列。k=1/3/5 还没实现，不要另交一套改过名的 top-3 文件充当敏感性实验。

## 分数的含义

utility 是 teacher-forced 的答案 token log probability：每个段落相对空证据的长度归一化增益。它不是生成答案的 F1，也不表示段落在事实上正确。逐段打分忽略段落之间的互补和重复。这个限制写进方法，不在 pilot 里用组合搜索解决。
