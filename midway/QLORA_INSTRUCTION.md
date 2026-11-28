# C：QLoRA 规范与当前执行入口

**11-28 已验收**：τ=0.1、0.3、1.0 的 dev Answer F1 分别为 46.63、45.53、44.79。两个新增温度均为 1,005 题；表 1、表 2 和 RQ3 候选文件已更新。最终 utility 版本拟定为 τ=0.1（按 dev Answer F1 选出，待 A、B 确认，以 test 为准）。

当前实验数字、三档温度状态与待办集中在 [C 的项目总览](midway之后任务总览.md)。

更新：2026-11-28（芝加哥时间）。训练配方保留作复现；当前状态和分析见 `midway之后任务总览.md`，表格见 `C_交付_2026-11-27/01_三张汇报表.md`。

## 已完成，不要重复运行

- QLoRA 全量训练 rows=4450、optimizer_steps=557；3 题 question-only 冒烟；适配器的 question-only、full16k、full4k、BM25、human、utility 六条件 dev，各 1,005 题，缺失和空答案均为 0。
- B 的最终 BF16 utility 文件已验收并实际使用；无需继续等待 B。关键 selector 配置与 human 相同，训练数据哈希、模型与 prompt 身份相符。
- utility Answer-F1=44.7884，human=46.2835；human−utility=1.4951，论文聚类 95% 区间 [0.2358, 2.7752]。utility 13 题触及输出上限。完整六条件已下载并在本机官方复算一致。
- 未微调 k=1/5 的 human/BM25 四组已收回本地，全部 complete、1,005 题、不加载适配器，官方复算一致；不再标为“完成待确认”。

- 11-27：oracle（793 题）已完成，53.29。B 的 τ=0.3/0.1 排名已用同一套冻结设置完成问答，只改选段文件、输出目录和选段哈希。输出在 `outputs/c/utility-temperatures/{tau0p3,tau0p1}`，结果已回收，并用 `C_交付_2026-11-27/scripts/verify_temperature_run.py` 独立复核（无硬失败）。
- 11-28：`c_generate.py`、`c_evaluate.py`、`c_preflight.py`、`c_runtime.py`、`scripts/compare_utility_dev.py` 新增 `--split`（默认 dev；test 必须加 `--final-test`）。在 AWS 上验证：7 个 dev 条件（含 oracle 793）的输入与冻结运行逐字节相同，评分和配对比较输出与已存文件相同，4 组单元测试通过。冻结签名里只有这三个代码文件的哈希变了：`c_generate.py`、`c_preflight.py`、`c_runtime.py`。原代码备份在 `C_交付_2026-11-27/备份/code_before_split_2026-11-28/`。

## 现在 C 的下一步

1. 将主比较、k 对照、题型/图表分析及输出上限的限制整理到终稿，与 A/B 汇总代码。题型 F1 跨条件比较时用固定题型口径。OCR 未运行；A 建议不做，改写进 Limitations，等团队确认。
2. held-out test：等 A、B 交来 test 排名并冻结协议后，按执行手册 6.2 跑一次（human、τ=0.1、BM25、full4k、full16k、question-only）。冻结当天写好 test 结果的核对脚本。
3. 不改冻结模型、prompt 或主解码。test 只在冻结后打开一次。

结果入口：`outputs/c/qlora-dev/qlora_dev_with_utility.csv`、`human_vs_utility.json`、`c_official_recheck.json`；旧五条件 CSV、未微调四条件和原始逐题记录保留。

运行工具：`scripts/run_utility_dev.sh` 完成冻结身份校验、同一运行续跑、官方评分；`scripts/compare_utility_dev.py` 计算配对论文 bootstrap。utility 已完成，不要直接再次执行；如需核查，优先读取保存结果。环境修复仅让虚拟环境找到 provider 已有 NVIDIA/cuDNN 库，没有更换 torch/CUDA 或适配器。

## 冻结身份与不可混用项

- 基座：`Qwen/Qwen2.5-7B-Instruct`，revision `a09a35458c702b33eeacc393d103063234e8bc28`。
- 适配器：`outputs/c/qlora-train-3/adapter/`。
- 权重 SHA-256：`a1f71e188effd0e211226f232c1a7dc7b6eb6bb960bb028a6be0d2f593048715`。
- 配置 SHA-256：`3aabd12395923726912cbb124725b0254d3dbc8e171d7a42dada5d4231528ac6`。
- 提示词 `c-draft-v1`，SHA-256 `f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`。
- 训练是 4-bit QLoRA；最终 C dev 推理和 B 的最终 utility 打分是 bfloat16 基座 + 同一适配器。B 旧 FP16 结果和基座 pilot 不参与最终主比较。
- B 的原始主实验用 temperature=1.0，不是按 dev 调参选出的。之后 B 又用同一批 BF16 原始分数训练了 τ=0.1 和 τ=0.3 两套 selector；0.3 由训练集 KL 规则选出，这条规则是事后加入的。三档排名的 SHA 见执行手册第 6 步。C 的主评测取排序前 3 段，再组装：正文段落按原文顺序，图表标题放在正文之后（`code/c_prompt.py:47`）。选段条件不包含论文标题和摘要；full4k/full16k 会先放标题和摘要，再放同样顺序的正文。
- 旧的未微调 pilot / 基座交接指令已删除；最终规格保留在仓库 `给B_QLoRA之后.md`，交接和生成均已完成。不要重跑历史步骤。

## 以下是已完成阶段的复现规范，不是当前待执行清单

原先“停在第 3/4 步之间”“下一件事是重训”的开头已移除，避免重复训练。旧失败目录已于 11 月 22 日记录为从实例删除；其日志描述仅用于追溯，不可作为恢复源。每 80 行 checkpoint / `--resume` 是训练脚本能力，不能据此推断未保存的旧权重可恢复。

已提交的 midway 没有规定训练混合。BM25 在提交稿里是 development 评测条件，用已有的 `selections_bm25_dev.jsonl`，不是训练证据。proposal 里的三种混合不要再当作必须步骤。训练上下文用截断后的全文和金证据。然后冻结。后面所有条件，包括 utility 打分，都用这一份。24 GB 上 16k 推理峰值已经到 17.27 GiB，所以训练用 4,096 个证据 token。评测仍然可以在 16k 上做。

## 0. 先通知 Rody（历史配方；已完成）

请她暂停全量 utility。不要让她再交训练集 BM25。已有的 `selections_bm25_dev.jsonl` 继续用于评测。

## 1. 机器和依赖（历史配方；已完成）

仍用原来的 A10G（g5.xlarge）。不要重装 torch 或 CUDA。在现有环境里另加：

```bash
python -m pip install peft bitsandbytes
```

把实际装上的版本写进新的 `code/requirements_qlora.txt`。加载模型时继续 `use_safetensors=True`、`trust_remote_code=False`。

新文件只用这些路径：

- 训练输出：`outputs/c/qlora-train-3/`。`outputs/c/qlora/`、`qlora-probe/`、`qlora-train/`、`qlora-train-2/` 没有完整的 4,450 条适配器，已从实例上删掉。
- 3 题冒烟：`outputs/c/qlora-smoke/`。这 3 题不进表。
- 微调后的 dev 生成：`outputs/c/qlora-dev/`

## 2. 训练样本怎么造（历史配方；已完成）

每一行都调用现有的 `build_input`，这样提示词和生成时是同一份。目标是答案字符串，损失只加在答案 token 上，不加在提示词上。证据里不要放答案。

每道训练题最多两种上下文：

| 上下文 | 怎么造 | 哪些题 |
|---|---|---|
| 全文 | 条件 `full4k`，证据预算 4,096 | 有参考答案的训练题 |
| 金证据 | 条件 `oracle`，用第一条合格参考答案的 `evidence_ids` | 只留 extractive 和 abstractive。yes/no 和 unanswerable 不做金证据行，避免证据把答案类型泄漏给模型 |

答案文本用和 utility 相同的那条：第一条合格参考答案。没有合格参考答案的题可以留在全文里，用它自己的第一条参考答案，但不做金证据行。

把两种行打乱，seed 42。在配置里记下每种行的数量。

## 3. 训练设置（历史配方；已完成）

先做一步显存试跑，再开全量。试跑用一条 4k 样本，打开梯度，batch size 1。记下 PyTorch 分配峰值。接近 24 GB 就停，打开 gradient checkpointing 再试。还是放不下，就按 proposal 退到 Qwen2.5-3B，并在配置里写明。不要一上来就用 16k 训练。

全量从下面这组开始。这些数不是测出来的结果，跑完以日志为准：

- 基座：`Qwen/Qwen2.5-7B-Instruct`，revision `a09a35458c702b33eeacc393d103063234e8bc28`
- 4-bit NF4，double quant，计算用 bfloat16
- LoRA：r=16，alpha=32，dropout=0.05，只加在 `q_proj`、`k_proj`、`v_proj`、`o_proj`
- 优化器：8-bit AdamW，学习率 1e-4
- 1 个 epoch，batch size 1，梯度累积 8
- gradient checkpointing 打开
- seed 42
- 只保存适配器，不把基座权重合进去

`outputs/c/qlora-train-3/manifest.json` 至少要有：基座 revision、适配器目录、prompt 的 SHA-256、证据预算 4096、两种样本的数量、排除了多少 yes/no 和 unanswerable 金证据行、峰值显存、训练秒数、peft 和 bitsandbytes 的版本。

## 4. 训完先冒烟，再告诉 Rody（历史配方；已完成）

用 bfloat16 的原基座加上这个适配器，对 3 道 dev 题跑贪心解码，`max_new_tokens` 仍是 128。提示词 SHA 必须和 `c-draft-v1` 一致。16k 冒烟如果超过显存，这一个条件再改用 4-bit 基座加适配器，并写进表注。不要一部分条件用 bfloat16、另一部分用 4-bit 还不说明。

然后把下面三件事发给 Rody：

- 基座 revision 没变
- 适配器目录
- 她的 `score_utility.py` 现在只加载基座。全量打分前必须先加载这个适配器，否则打分的是旧模型

她的 100 题 pilot 不能续跑，也不能拿来训练 selector。全量用新的输出路径。

这一步之后不要再改适配器、提示词或解码设置。

## 5. C 接着重跑的表（历史配方；已完成）

以下五条件已经完成，不要再按此清单重跑。旧的未微调表作为 midway baseline 留着；适配器结果放在 `outputs/c/qlora-dev/`：

1. question-only
2. full16k
3. full4k
4. bm25，仍用原来的 dev 选择文件
5. human，仍用 Yudi 原来的 dev 选择文件

B 已于 2026-11-25 交回最终 BF16 全量 utility 和 selector，C 已于 11 月 26 日完成验收、utility 生成和主比较。oracle 已于 11 月 27 日在 793 题的 extractive / abstractive 子集上完成（见任务总览）。

k=1 和 k=5 的参数已经加在 `build_input` 上，默认仍是 top-3。不要为了微调改掉现在的主设置。敏感性对照留到第 5 步的主表跑完之后。
