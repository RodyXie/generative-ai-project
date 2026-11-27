# 给 Rody：用训好的适配器打全量 utility

规格日期：2026-11-23。状态更新：2026-11-26，B 已完成最终 BF16 交接，C 已完成 utility 答案生成和评分。本文保留为模型身份与交接复现规格，不是当前待办；旧的未微调交接指令已删除。100 题基座 pilot 不用于最终 selector。

C 的适配器已经训完，development 上的 question-only、full16k、full4k、bm25、human 也已经用它重跑。生成器从现在起不再改：不改适配器、不改提示词、不改解码。

## 先从 `lanf` 取出适配器和提示词

你现在的 `rody/bm25` 上没有这两样。`score_utility.py` 继续用你分支上的那份，只改下面的加载。在仓库根目录执行：

```bash
git fetch origin
git checkout origin/lanf -- code/c_prompt.py outputs/c/qlora-train-3
```

## 用哪一个模型

- 基座：`Qwen/Qwen2.5-7B-Instruct`
- revision：`a09a35458c702b33eeacc393d103063234e8bc28`
- 精度：CUDA 上 bfloat16
- 适配器目录：`outputs/c/qlora-train-3/adapter`
- `adapter_model.safetensors` 的 SHA-256：`a1f71e188effd0e211226f232c1a7dc7b6eb6bb960bb028a6be0d2f593048715`
- `adapter_config.json` 的 SHA-256：`3aabd12395923726912cbb124725b0254d3dbc8e171d7a42dada5d4231528ac6`
- 提示词：`lanf` 分支的 `code/c_prompt.py`，版本 `c-draft-v1`
- `PROMPT_SHA256`：`f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`

先核对这两个文件的 SHA-256，再开始打分。对不上就停，不要换一个适配器。

## 先改 `score_utility.py` 的加载

`rody/bm25` 上的脚本现在只加载基座，也还没有 `use_safetensors=True` 和 `trust_remote_code=False`。把 `main` 里加载 tokenizer 和 model 的那几行换成：

```python
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=dtype,
        use_safetensors=True,
        trust_remote_code=False,
        device_map={"": device},
    ).eval()
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, "outputs/c/qlora-train-3/adapter").eval()
```

如果当前 Transformers 不接受 `dtype=`，改回脚本里原来的 `torch_dtype=dtype`。其余三样不要省：revision、两道加载开关、适配器。打分公式不用改，仍然是第一条 eligible 参考答案上的长度归一化 log-prob 增益。utility 用原始 reference 答案，不要把短答案规范成 Yes、No 或 Unanswerable。

需要 `peft==0.22.0`。这是推理，不用再装 bitsandbytes，也不要重装 torch。

跑完后，终端 JSON 里核对：

- `prompt_sha256` 等于上面的 64 位
- `revision` 等于上面的 40 位。如果 Peft 把这项打成空，再打印基座 `config._commit_hash`，必须还是这一位
- `dtype` 是 bfloat16
- 设备是 CUDA

## 全量打分

在仓库根目录跑，适配器路径是相对这层目录的。`--sample 0` 才是全部合格训练题。不要写 `--targets-output`，先只存 raw。

```bash
PYTHONPATH=code python code/score_utility.py \
  --prompt-module c_prompt \
  --model Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --sample 0 \
  --seed 13 \
  --batch-size 4 \
  --raw-output outputs/selectors/utility/qlora_train_raw.jsonl
```

这个路径必须是新的。不要覆盖 `pilot100_raw.jsonl`。脚本发现输出已存在会直接退出。

## 写成 targets，再训 selector

raw 核对通过之后，选一个有限的正温度，把温度写进报告，再用同一份 raw 生成 targets。温度没有替你指定。

```bash
PYTHONPATH=code python code/score_utility.py \
  --raw-input outputs/selectors/utility/qlora_train_raw.jsonl \
  --temperature <你选定的正数> \
  --targets-output outputs/selectors/utility/targets_utility_train.jsonl
```

然后用和 human selector 完全相同的默认设置训练。只换 targets 和名字：

```bash
python code/train_selector.py \
  --targets outputs/selectors/utility/targets_utility_train.jsonl \
  --name utility
```

不要改模型、学习率、epoch、seed、`max_cands` 或 `save_top`。默认会给每道题留下按分数排序的前 10 个候选，这够用。

请交回：

`outputs/selectors/utility/selections_utility_dev.jsonl`

每行有 `question_id`、`paper_id`、`method`、`ranked_ids`、`scores`。`method` 是 `utility`。文件要覆盖全部 1,005 道 development 题。C 生成时仍取前 3 段，再按文档顺序放进提示词。不要另交一份已经切成 top-3 的文件。

## 不要做

- 不要改提示词、基座 revision、适配器或解码。
- 不要用 100 题 pilot 的分数训练 selector。
- 不要自己跑 utility 的 Answer-F1。选择文件交回来之后，由 C 用同一个适配器生成。
- 不要开 test。
- 不需要再做训练集 BM25。development 的 BM25 选择文件已经在用。
