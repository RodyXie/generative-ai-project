# Midway 之后：当前进度与计划

## 2026-11-27 实验结果与下一步

未微调 full4k 在全部 1,005 道 dev 题上的 Answer F1 为 41.32，微调后为 44.60。使用冻结适配器和人工证据的 oracle 得 53.29。oracle 的 793 题按第一条 eligible 参考答案为 extractive 或 abstractive 选取，其中两类分别有 526 和 267 题。同一子集上，human selector 得 43.15，utility selector（τ=1.0）得 41.61。以上均为百分制。两项新增实验的缺失预测数均为零，结果已取回，GPU 已停机。

B 的三个 selector 在 dev 上的 Evidence F1@3 分别为 33.53（τ=0.1）、32.65（τ=0.3）和 31.95（τ=1.0）。按证据指标优先评测 τ=0.1。τ=0.1、0.3 的 Answer F1 仍待生成；τ=1.0 在全部 1,005 题上的 Answer F1 为 44.79。

完整记录见 `outputs/c/full4k-unfine-tuned/`、`outputs/c/oracle-adapted-dev/` 和 `outputs/c/oracle-first-eligible-dev-ids.json`。仓库另有更严格的 746 题配置 `configs/c_oracle_subset_dev.json`，要求每条参考答案均为 extractive 或 abstractive。`scripts/run_c_followups.sh` 中的 oracle 使用该配置；引用 53.29 时使用上述 793 题清单。

更新：2026-11-26（芝加哥时间）。本文件是当前执行入口；`QLORA_INSTRUCTION.md` 保留已完成的训练配方。旧给 B 的基座安排和审查文件中的“训练未完成”不再是当前指令。

## 当前结论

**C 的 QLoRA 训练、适配器六条件 dev 评测，以及未微调 k=1/5 四条件都已完成。B 的最终 BF16 utility 交接已接入。当前 dev、k=3、同一冻结适配器下，human 的 Answer-F1 比 utility 高 1.50 分，论文聚类 95% 区间 [0.24, 2.78]。**

这回答了当前配置下的 dev 主比较；不外推其他生成器、其他 k、其他 selector 随机种子或 held-out test。test 尚未运行。

## 已完成：未微调 baseline

全部 1,005 道 dev 题，不加载适配器。Answer-F1（百分制）：question-only 13.98；full16k 43.28；human top-3 40.05；BM25 top-3 31.73。选择条件 Evidence-F1：human 35.33，BM25 17.44。

human−BM25=8.32，原报告论文聚类 bootstrap 95% 区间 [6.03, 10.43]；full16k−human=3.22，区间 [1.31, 5.15]。这两组区间只属于未微调 k=3，不挪用到适配器表。

原始生成 `outputs/c/full-dev/` 保留不覆盖。原报告是 `reports/C_BASELINE_RESULTS.md`、`reports/baseline_dev.csv`、`reports/audit.json`。已交 midway 的 `main.tex` / `main.pdf` 保持历史口径，不追改成当时已经微调。

## 已完成：QLoRA 训练与冻结

- `outputs/c/qlora-train-3/manifest.json`：rows=4450，optimizer_steps=557；2026-11-22 完成，用时 22,307.68 秒（约 6.20 小时），峰值 18.40 GiB。
- 训练数据仅 train：full4k 2,593 行、金证据 1,857 行。金证据行限 extractive / abstractive，不放 yes/no 和 unanswerable。
- 4-bit NF4 + LoRA；r=16、alpha=32、学习率 1e-4、梯度累积 8、seed 42。证据预算 4096；manifest 的总序列上限 max_length=5120，二者不同。
- 适配器目录：`outputs/c/qlora-train-3/adapter/`。3 题 question-only 冒烟已完成、不进表；随后 full16k bfloat16 正式推理也已跑完。
- 基座：Qwen/Qwen2.5-7B-Instruct；revision `a09a35458c702b33eeacc393d103063234e8bc28`。
- prompt：c-draft-v1；SHA-256 `f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`。
- 适配器权重 SHA-256：`a1f71e188effd0e211226f232c1a7dc7b6eb6bb960bb028a6be0d2f593048715`；配置 SHA-256：`3aabd12395923726912cbb124725b0254d3dbc8e171d7a42dada5d4231528ac6`。

后续主表不改变模型、适配器、prompt 或解码。QLoRA 的 4-bit 是训练方式；六条件推理均为 bfloat16 基座 + 同一适配器，贪心、max_new_tokens=128、seed=42。

## 已完成：适配器六条件 dev 评测

每条件均为 1,005 题，缺失和空答案均为 0。Answer-F1（百分制）：

- question-only：16.08；触顶 61 题。
- full16k：48.25；触顶 11 题。
- full4k：44.60；触顶 12 题。
- BM25 top-3：37.96；Evidence-F1 17.44；触顶 10 题。
- human top-3：46.28；Evidence-F1 35.33；触顶 16 题。
- utility top-3：44.79；Evidence-F1 31.95；触顶 13 题。2026-11-26 14:30（芝加哥时间）完成；模型加载 117.32 秒，生成 826.15 秒，峰值分配显存约 14.51 GiB。

主比较：human−utility=1.4951 Answer-F1 分，281 篇论文、4,000 次配对论文重采样，seed 20261116，Python random.Random，95% 百分位区间 [0.2358, 2.7752]。机器可读文件 `human_vs_utility.json` 采用相反方向 utility−human，差值 −1.4951，区间 [−2.7752, −0.2358]；报告时不要只改差值、不改区间符号。

当前结果支持“在这一冻结生成器和 k=3 dev 设置下，human 优于 utility”。不能写成 utility 更高，也不能把未微调 human−BM25 的区间当作这个主比较。

结果入口：

- `outputs/c/qlora-dev/qlora_dev_with_utility.csv`：当前六条件汇总。
- `outputs/c/qlora-dev/human_vs_utility.json`：主比较与置信区间。
- `outputs/c/qlora-dev/c_official_recheck.json`：本机独立复算和固定分组。
- 各条件目录保留 inputs、逐题 journal、预测、trace、run.json、scores 和 metrics。
- 原五条件的 `qlora_dev.csv` 保留，不覆盖。六条件身份、输入指纹和逐题 journal 已由 `c_summarize.py` 核验通过；六条件官方分数及主 bootstrap 在本机复算一致。

## B 的最终交接：已接收并核验

来源 `rody/bm25` 的 `e6427d3275`（2026-11-25）。A100 上全部 2,172 道合格训练题重新以 CUDA bfloat16 打分，取代旧 FP16 和未微调 100 题 pilot。selector 训练使用原训练器默认精度，不笼统称整条流程 BF16。

- 基座、prompt 和适配器哈希与 C 一致；训练问题和候选池哈希与本地一致。
- human / utility 的关键 selector 配置逐项相同：cross-encoder、max_len、epoch、lr、warmup、grad_accum、max_cands、section、save_top、seed、limit 和 split。
- temperature=1.0；交接记录 dev_tuning=false，沿用事先设置，非按本次 dev 选温度。
- `selections_utility_dev.jsonl` 覆盖 1,005 个唯一问题，无缺失、额外、重复或无效候选；scores 有限、长度匹配。1,002 题存 10 段，3 题存 7 段，均足够 top-3。
- 选择文件 SHA-256 `9b6dba0c221462cc8654ed4bc99f433f88c58fe19d6459566f3ebfc016d59af4`。
- B 报告的 Evidence-F1=31.95 已复算为 31.951944。Recall@3=61.07 仍是 B 的报告值，本轮没有复算 Recall。

C 不需要再等 B，也不要求 B 复制 C 的全部生成代码。B 的选择产物与 C 的生成评分是两个环节；最终汇总分支需收齐两边。

## 已完成：未微调 k=1/5 敏感性

四组均为 complete、1,005 题、adapter=None；完整产物已从实例下载到本地 `outputs/c/k-unfine-tuned/`。官方复算一致，缺失和空答案均为 0。

- k=1：human Answer-F1 35.9345、Evidence-F1 39.2590、触顶 2；BM25 25.2999、15.1594、触顶 1。
- k=5：human Answer-F1 40.3985、Evidence-F1 29.1396、触顶 15；BM25 35.0997、16.9234、触顶 13。
- human−BM25：k=1 为 10.6346，论文聚类 95% 区间 [8.5245, 12.7722]；k=5 为 5.2988，区间 [3.3388, 7.2680]。281 篇论文、4,000 次重采样，seed 20261116，Python random.Random。
- k=3 原始差距 8.32。新增 `c_paper_bootstrap.json` 用同一新实现复算三个 k，但原报告的 NumPy 区间不替换；相同数值 seed 不代表不同随机数实现抽到相同样本。

因此 human 在原基座的三个已测 k 上都高于 BM25，差距随 k 增大而缩小。不能外推适配器下 human vs utility 在所有 k 都成立，也不按这些 dev 分数事后改主设置 k=3。

## 分组与质量限制

固定分组独立于预测：图表标记来自 dev 元数据，题型取第一条参考答案。图表相关 164 题的 Answer-F1：human 34.68、utility 31.81、full16k 33.04；其余 841 题分别为 48.55、47.32、51.22。完整六条件、四类固定题型的数值在 `c_official_recheck.json`。

图表组依然较低，但分组差距不能证明 OCR 的因果收益。OCR 仍是条件性扩展，先做错误核查和团队取舍；如开展，须统一候选池、重新形成公平对照，不能只增强 utility。当前主表保持正文 + 图表标题，并说明限制。

其他限制：训练最多 4k 证据 token，full16k 是更长推理上下文；触顶题按原样计分，不单独延长重跑；未微调 24 题的助手核查不能写成成员 C 已完成人工复核。CSV 中官方题型随最佳匹配参考变化，不用于跨方法的固定类型对照。

## 接下来按依赖推进

3. A：证据位置/RQ1、human/utility 证据差异、图表样例分析；OCR 按上述限制条件决定。LED 当前 main.tex 只引用发表数字、不复现；旧 CHANGES 的“必做”与正文冲突，不默认新增训练。
4. C：把已完成主比较、六条件、k 敏感性和限制写入终稿；与 A/B 汇总最终代码分支。是否增加适配器 k 敏感性应明确决定，不把原基座结果当作替代。
5. 既有计划：12 月 1 日前完成 dev 对照与分析冻结；12 月 2–4 日为一次 test/海报窗口，开启前仍须冻结协议；12 月 5–10 日总结，12 月 10 日交终稿与代码、不交数据。目前未打开 test。

## 运行与可靠性记录

原 GPU 实例，us-east-1b，g5.xlarge。本轮初次容量不足，后续启动成功；当前网络直连 SSH 超时，改由 CloudShell 临时认证连通。首次模型导入找不到 cuDNN，已在虚拟环境链接服务器已有 provider NVIDIA 库目录，恢复导入；未重装或更换 torch/CUDA/PEFT，也未改变模型、prompt 或适配器。随后正式 utility 一次跑完。

本次加了 90 分钟兜底关机。全部结果下载后已主动 Stop，并撤回临时 CloudShell /32 SSH 规则。AWS waiter 与 CloudShell 查询均确认最终状态为 stopped；不绑定固定公网地址、不 Terminate、不保留新收费实例。

归档下载前后 SHA-256 一致：k 结果 `2968144425a86e215d51388d8bead5cbfd51755b348b71cf1c22337327ca0991`；适配器六条件 `5eca7249d2c90984e18778f63300b5062a05084aed006d6a2ffde088e5f9ee2b`。本次直接修改原文档，不创建原文备份。

## GitHub 来源

- C 原五条件与训练清单：https://github.com/RodyXie/generative-ai-project/tree/aff367bb5a/outputs/c
- B 最终交接：https://github.com/RodyXie/generative-ai-project/tree/e6427d3275/outputs/selectors/utility
