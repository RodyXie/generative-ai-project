# C：QASPER baseline、GPU结果与复现

## 2026-11-27 实验结果与下一步

未微调 full4k 在全部 1,005 道 dev 题上的 Answer F1 为 41.32，微调后为 44.60。使用冻结适配器和人工证据的 oracle 得 53.29。oracle 的 793 题按第一条 eligible 参考答案为 extractive 或 abstractive 选取，其中两类分别有 526 和 267 题。同一子集上，human selector 得 43.15，utility selector（τ=1.0）得 41.61。以上均为百分制。两项新增实验的缺失预测数均为零，结果已取回，GPU 已停机。

B 的三个 selector 在 dev 上的 Evidence F1@3 分别为 33.53（τ=0.1）、32.65（τ=0.3）和 31.95（τ=1.0）。按证据指标优先评测 τ=0.1。τ=0.1、0.3 的 Answer F1 仍待生成；τ=1.0 在全部 1,005 题上的 Answer F1 为 44.79。

完整记录见 `outputs/c/full4k-unfine-tuned/`、`outputs/c/oracle-adapted-dev/` 和 `outputs/c/oracle-first-eligible-dev-ids.json`。仓库另有更严格的 746 题配置 `configs/c_oracle_subset_dev.json`，要求每条参考答案均为 extractive 或 abstractive。`scripts/run_c_followups.sh` 中的 oracle 使用该配置；引用 53.29 时使用上述 793 题清单。

更新：2026-11-26（芝加哥时间）。下面四行仍是 midway 的未微调表，数字没有改。QLoRA 训练与六条件 dev 已完成；当前汇总在 `outputs/c/qlora-dev/qlora_dev_with_utility.csv`。同一适配器、k=3 下 human Answer-F1=46.28，utility=44.79，差值 human−utility=1.50，论文聚类 95% 区间 [0.24, 2.78]。主比较在 `outputs/c/qlora-dev/human_vs_utility.json`，本机官方复算在 `c_official_recheck.json`。未微调 k=1/5 四条件也已完成，位于 `outputs/c/k-unfine-tuned/`。下面历史表述仅解释原 midway baseline。

## 当前结果

同一 Qwen/Qwen2.5-7B-Instruct 固定revision、bfloat16、greedy、batch size 1、seed42、输出上限128 token，在全部1,005题dev上：

- question-only：Answer F1 13.98。
- text-prefix-16k（代码条件 full16k）：Answer F1 43.28。
- human-supervised selector top-3：Answer F1 40.05，Evidence F1 35.33。
- BM25 top-3：Answer F1 31.73，Evidence F1 17.44。

四组缺失预测、空输出均为0。human是A提供的学习型selector输出，不是gold/oracle。utility selector尚未评测，不能据这些结果回答人工标签与utility标签谁更好。

完整方法、数据核验、分组成绩、置信区间、输出上限及老师反馈回应见 [baseline报告](reports/C_BASELINE_RESULTS.md)。[成绩CSV](reports/baseline_dev.csv) 与 [95项可靠性核验](reports/audit.json) 已保留。

真实AWS A10G最长3题显存试跑通过，PyTorch分配峰值17.28GiB；官方7B小样本和四组全量dev均已完成。上面四行是 midway 的未微调表。QLoRA 适配器和它的 development 重跑在 `outputs/c/qlora-dev/`，不写进这四行。没有访问 test，没有 OCR，没有 utility 训练，没有 k=1 或 k=5。

## Midway（11/20）可以写的结论

生成器是未微调的 Qwen2.5-7B-Instruct，不是 QLoRA checkpoint。四组成绩使用同一个 prompt、同一次冻结候选和全部 1,005 道 dev 题，因此这四行可以互相比较。

可以写：

- 没有论文证据时 Answer F1 为 13.98；证据前缀最多 16,384 token 时为 43.28。
- human top-3 为 40.05，BM25 top-3 为 31.73。human 高于 BM25 8.32，论文 cluster bootstrap 的 95% 区间是 [6.03, 10.43]。这个比较只在 k=3 成立。
- Evidence F1 只报告选择条件：human 35.33，BM25 17.44。

不能写成已经成立的结论：

- utility 还没有选择文件，也没有生成结果。不能写人工证据和 utility 证据谁更好。
- 全文比 human 高 3.22，区间 [1.31, 5.15]。这不支持“16k 下选择最多和全文打平、差距约 1 分”。全文最多有 16,384 个证据 token，selector 只有 3 段，差距不能单独归因于选错段落。
- 4k 全文没有跑。1,005 题里 645 题的证据长于 4,096 token，所以“4k 时选择会优于全文”尚无结果。human 与 BM25 的证据最长为 1,296 和 1,245 token，以后只需补跑 `full4k`。
- 输入只有 caption，没有图表图像。164 题至少有一条 reference 引用图表。
- 固定类型为 none 的题上，question-only 是 95.79，全文是 61.00。不能写更多上下文总是更好。
- 跨方法类型比较用报告里的固定第一 reference 表。官方按当前预测匹配类型，各方法题数不同。

LED 论文报告 dev/test Answer F1 为 28.0/33.6，Evidence F1 为 23.9/29.9。复现是 A 的任务。这两个数是引用，不是 C 的结果。

`outputs/c/reliability-review/full16k_24_case_review.csv` 中 24 道全文题碰到 128-token 上限，成员 C 的复核仍是 pending。保留原分数。每题只标“第一句已答到”“列表被截断”或“答非所问”。不单独重跑这 24 题。

## 可放进 midway 的英文段落

We evaluated an unfine-tuned Qwen2.5-7B-Instruct generator on all 1,005 QASPER development questions. The model, prompt, bfloat16 precision, greedy decoding, and 128-token output limit were fixed. Answer F1 was 13.98 with no paper evidence, 43.28 with a text prefix of at most 16,384 evidence tokens, 40.05 with the human-supervised selector, and 31.73 with BM25. Both selectors used their top three passages in document order. Evidence F1 was 35.33 and 17.44 respectively. The utility selector has not been run, so these results do not compare human evidence with generator utility.

The 16k condition is a text prefix, not a guarantee that every paper fits: evidence was truncated for 15 questions, and the longest prompt had 16,515 tokens. Full text exceeded the human selector by 3.22 Answer F1, with a paper-cluster bootstrap interval of [1.31, 5.15]. That does not support a claim that selection matches full text within about one point, because the two conditions do not have the same evidence budget. The human-versus-BM25 gap of 8.32 is specific to k=3. The published LED dev/test Answer F1 numbers, 28.0/33.6, are citations; reproducing LED is a separate task. We keep every question in the scores, including 24 full-text outputs that reached the 128-token limit.

旧的未微调 100 题 pilot 指令已删除。最终适配器交接规格见 [给B_QLoRA之后.md](给B_QLoRA之后.md)；该交接和 C 的 utility 生成均已完成，当前结果见本文件开头。

## 环境

固定候选配置在 `configs/c_baseline_draft.json`，模型revision：`a09a35458c702b33eeacc393d103063234e8bc28`。文件名和status字段保留为原运行的草稿快照，避免改变历史hash；最终团队冻结仍需确认，不把它当作11/23正式冻结通知。

- 已验证GPU：Ubuntu24.04、Python3.13.18、PyTorch2.11.0+cu130、CUDA13.0、A10G。
- Transformers5.10.4、tokenizers0.22.2、accelerate1.15.0及其他直接依赖见 `code/requirements_c.txt`。
- 复用提供方CUDA兼容的PyTorch，至少2.6。不要无意从pip另装一整套torch/CUDA。
- 在现有venv上再建立 `--system-site-packages` 嵌套venv不一定继承原venv的torch。此次AWS项目venv显式用 `.pth` 引用 `/opt/pytorch/lib/python3.13/site-packages`；安装前应先检查项目Python的torch路径、版本、CUDA和bf16支持，安装后再检查一次。
- 模型强制safetensors且不允许remote model code。旧Transformers4.57.6已因公开安全记录替换；改环境后开新目录，不恢复旧环境运行。

```bash
python -c 'import torch; print(torch.__version__, torch.__file__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
python -m pip install -r code/requirements_c.txt
python -m unittest discover -s code/tests -v
```

已有24项测试通过，包括随机微型Qwen CPU执行、加载失败、中断恢复、完整性/配置拒绝、CSV安全导出等。真实模型成绩不等于这些自测的通过率。

## 数据与交接

只准备train/dev，不运行会读test的通用脚本默认命令：

```bash
python code/c_prepare_data.py
python code/c_make_pilot.py
python code/c_preflight.py --method human --selections outputs/selectors/human/selections_human_dev.jsonl
python code/c_preflight.py --method bm25 --selections outputs/selectors/bm25/selections_bm25_dev.jsonl
python code/c_selftest.py
```

B的 `rody/bm25` 分支真实BM25文件已验证，覆盖1,005题。源码和结果的分工保留；不改B的utility实现，不把BM25当utility。

数据与输出默认被 `.gitignore` 排除。其他成员从官方发布包取得train/dev后可重新生成数据；selector结果需要从对应成员分支取得。首次GPU只上传明确选定train/dev、代码及选择文件，不上传test、凭证或本机环境。

## 运行顺序

在已分配的GPU节点运行，先做固定32题输出检查和最长3题显存试跑，不能只测短输入：

```bash
python code/c_generate.py --condition full16k --config configs/c_baseline_draft.json \
  --longest-first --limit 3 --device cuda --out-dir outputs/c/new-memory-check
python code/c_generate.py --condition question-only --config configs/c_baseline_draft.json \
  --question-ids data/processed/c_pilot_dev.json --device cuda --out-dir outputs/c/new-pilot/question-only
python code/c_review_outputs.py --run-dir outputs/c/new-pilot/question-only
```

`c_review_outputs.py`只导出供审阅的CSV和提示，不代表成员C已人工审阅。完整全文试跑还需用同一32题清单运行full16k。小样本汇总显式使用 `--allow-subset`，不能混入正式全量表。

三组midway基础条件（question-only、full16k、BM25）的通用runner：

```bash
bash code/c_run_baselines.sh
```

此次已完成的四组真实结果还包括human。运行human使用同一 `c_generate.py`，条件 `human` 并传入对应 `--selections`，不加 `--limit/--question-ids` 即全量dev。

已有输出目录不覆盖；同一命令只增加 `--resume` 可恢复schema-v2运行。journal每题flush/fsync并带checksum，输出CSV/JSONL从journal导出。恢复时模型、prompt、tokenizer、精度、代码、环境、数据或题号计划改变均会被拒绝。SIGKILL/掉电可导致资源遥测不全，不能把缺失遥测当完整耗时。

## 不开GPU的可靠性复核

原始train/dev发布包的官方SHA-256：`a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a`。

在具有相同tokenizer文件的环境中运行（本脚本不加载模型权重、不生成答案）：

```bash
python code/c_audit_results.py --project-root . --runs-root /path/to/full-dev \
  --official-release /path/to/qasper-train-dev-v0.3.tgz \
  --original-evaluator /path/to/original/qasper_evaluator.py \
  --out-dir outputs/c/reliability-review
```

原始官方evaluator需从官方发布途径单独保存；不需要打开test JSON。tokenizer以固定revision从现有HF缓存离线加载。脚本核验源包、字节一致性、重新预处理、4,020条输入重建、journal/export一致性、四组独立官方CLI评分等；另给固定分组、图表子集、论文cluster bootstrap区间和触顶题CSV。核验不能证明每条gold正确，也不能证明模型预训练或selector训练完全无污染，训练来源需A/B提供日志确认。

## 后续工作与边界

- 保留本轮128-token原始结果。全文24题、human10题、BM256题触顶，不能删题抬分；延长输出或改prompt属于新的受控实验。
- k=3是主设置，k=1/3/5敏感性尚未实施；当前代码仍固定top-3，需要显式实现k参数及日志、验证后再跑。
- 4k/16k是证据块token预算，不含问题/指令/chat模板/输出。候选按统一 `candidate_text` 拼接，选择先取排名前3再按文档顺序呈现；评测证据使用 `eval_string`。
- 官方类型分组可随预测匹配到的最佳reference改变；固定分组和图表题比例的分母见报告。图像、表格内容、公式占位符都是限制，caption不能代替它们。
- 最终oracle子集/规则需与A及proposal对齐。utility独立打分忽略互补与冗余，需先明确限制再决定小规模组合实验。
- ACCESS只有账号不等于有GPU，仍需allocation和具体资源账号；在获批GPU作业内运行，不在共享登录节点跑模型。
- AWS运行费用需事先有预算，预算告警不是硬限制。此次采用150分钟开机停机timer及独立任务timeout；Stopped不删除EBS，保留磁盘仍计费。不要把长期AWS/GitHub凭证放入实例。
- 最终test只按课程约定单独运行；LED引用成绩不自动替代课程复现要求。

Codex辅助实现、核验与写作；成员C仍需确认案例解释、最终冻结和结果表述。原始GPU结果及hash记录保留，本报告没有将助手审阅标为人工验收。
