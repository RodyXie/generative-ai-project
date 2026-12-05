# C：已完成 baseline 与数据可靠性核验

更新：2026-11-16（纽约时间）。本报告仅使用 train/dev；没有新开 GPU、修改原始答案或访问 test。

## 可直接用于 midway 的结果

同一未微调 Qwen/Qwen2.5-7B-Instruct（revision `a09a35458c702b33eeacc393d103063234e8bc28`）、bfloat16、greedy、batch size 1、seed 42、最多生成 128 token。prompt 为 `c-draft-v1`，SHA-256 `f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`。Transformers 5.10.4、tokenizers 0.22.2、PyTorch 2.11.0+cu130；AWS A10G。四组各 1,005 题、同一 dev、同一软件/输入构造签名。

`human` 是 A 提供的、由人工 evidence 标签训练的 selector 输出，不是逐题 gold evidence / oracle。BM25 是 B 的 `rody/bm25` 分支输出。

| 条件 | Answer F1 (0–100) | Evidence F1 (0–100) | 输出触顶题数 | 推理秒数（不含加载） | PyTorch峰值GiB |
|---|---:|---:|---:|---:|---:|
| question-only | 13.98 | 不报告 | 0 | 187.9 | 14.22 |
| full16k | 43.28 | 不报告 | 24 | 2601.3 | 17.27 |
| human | 40.05 | 35.33 | 10 | 1051.6 | 14.46 |
| bm25 | 31.73 | 17.44 | 6 | 781.3 | 14.45 |

四组缺失预测和空输出均为 0。资源数字是单次固定运行：CUDA峰值只覆盖 PyTorch 分配，不包含全部驱动开销；推理耗时不包含下载、输入准备和模型加载，不能直接当作账单。每组模型加载另耗约105–109秒。

全文条件是“标题＋摘要＋正文段落＋caption”的文本前缀，证据块上限16,384 token；该预算不含问题、指令、chat模板和生成。实际最长 prompt 为16,515 token；15题的证据块发生输入截断。因此应写 **text-prefix-16k**，不能说每篇论文都完整可见。

question-only / full16k 不产生段落选择，故不报告 Evidence F1。底层官方JSON对空证据仍给出数值，不能把该数值当作这两种方法的证据选择性能。

## 数据与结果为什么可追溯

- 共 95 项程序性核验全部通过；详见 `audit.json` 和可复跑的 `code/c_audit_results.py`。
- 重新下载 Ai2 官方 train/dev v0.3 压缩包，SHA-256 与发布元数据一致：`a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a`。本地 train/dev 原始JSON与发布包内文件逐字节一致。
- 从原始JSON重新执行 A 的预处理，train/dev 的 questions 与 candidates 均逐字节复现。本地 train 为888篇/2,593题；dev 为281篇/1,005题。题号无重复、train/dev 的 paper ID 和 question ID 均不交叠。
- human/BM25 选择文件都覆盖1,005题；paper/candidate ID、caption官方前缀、段落顺序均通过检查。两组排名各保留7–10段，主实验只取排名前3段再按文档顺序呈现。
- 四组共4,020条输入已用同一正式tokenizer重新构造，消息内容和prompt token数逐题一致；question-only 仅含问题及统一指令，未拼入gold答案。selector/full条件仅使用论文文本。
- journal逐条checksum、题号顺序、完整性、输入/参考文件hash、源代码hash、数据hash和模型/prompt/tokenizer环境签名均通过；预测和trace导出与journal一致。
- 官方evaluator源码与当初下载的原始脚本一致；四组预测另经原始官方CLI独立评分，与保存的总体分、逐题分和分类型结果一致。
- 完整GPU结果包的下载SHA-256与服务器一致：`881e4f0f608735de1138860f7e340bb9fce682da40f3899419c1862af3d6d639`。

## 标注可靠性的边界

- 通过一致性核验不等于数据集每条人工答案都正确。dev共有1,764条reference；75题同时有可回答和Unanswerable标注，10题同时有Yes和No标注，261题reference类型不同。这些均保留原样并按官方多reference规则评分，不私自改gold或排除难题。
- 164/1,005题至少有一条reference引用图表，问题级比例16.32%。212/1,601条可回答reference引用图表，标注级比例13.24%；这解释了先前截图中的约13.2%，两者分母不同。
- 仅使用caption，图表数字/图像未输入；116/281篇dev论文还含INLINEFORM/DISPLAYFORM公式占位符。模型可能从正文答出部分图表题，但不能宣称获得图表或公式原始内容。
- dev中2,808条evidence字符串有129条无法映射到候选段落；本次逐条核对，这129条都与对应论文的section heading一致（标题没有作为段落候选）；没有无法映射的float字符串。901题至少有一个eligible reference；本轮四组生成和评分仍保留全部1,005题，没有剔除另外104题。正文按空白规范化匹配到段落不意味着原始字符串完全一致，Evidence F1仍比较官方原文。
- 已验证train/dev ID分离与生成输入无答案拼接；尚不能独立证明A的selector训练没有使用dev，也不能证明预训练Qwen从未见过公开QASPER。需A提供训练配置/日志、数据拆分与checkpoint来源。B的BM25文件已验证格式与候选对应，尚未独立重跑其排名生成。
- 本次没有在本机重新hash全部7B权重，采用官方固定revision与GPU运行manifest记录；不是独立重做模型供应链鉴证。

## 分类型和图表题的正确口径

官方“Answer F1 by type”把每题归到与当前预测得分最高的reference类型，平分时保留reference顺序。因此不同方法的官方类型样本数会变化：这不是漏题，但不能当作同一固定类型子集横比。补充分析固定按第一条reference分组，仅作为稳定、可复现的诊断标签，不把它视作唯一真值。

| 固定类型（第一reference） | 题数 | question-only | full16k | human | BM25 |
|---|---:|---:|---:|---:|---:|
| extractive | 530 | 3.83 | 46.01 | 41.45 | 26.78 |
| abstractive | 264 | 5.38 | 30.35 | 26.97 | 21.99 |
| boolean | 116 | 12.93 | 45.69 | 44.04 | 37.93 |
| none | 95 | 95.79 | 61.00 | 63.74 | 78.86 |

固定图表子集：按任一reference是否包含 `FLOAT SELECTED:`，四种方法使用相同题号；这是有关联的描述，不能据此证明低分由缺少图片单独造成。

| 子集 | 题数 | question-only | full16k | human | BM25 |
|---|---:|---:|---:|---:|---:|
| 含图表证据 | 164 | 12.24 | 30.47 | 25.64 | 20.47 |
| 无图表证据 | 841 | 14.32 | 45.77 | 42.86 | 33.93 |

## 配对差异与不确定性

对同一题的Answer F1做配对比较，以论文为cluster进行4,000次bootstrap（281篇论文、有放回抽论文并保留论文内所有题；按重采样题总数求均值；seed20261116）。下列区间是固定模型和固定selector条件下的探索性95%百分位区间，不包含selector训练随机性或预训练污染风险，也没有多重比较校正。

| 对比 | F1差值（点） | 95%区间 | 胜/平/负（题） |
|---|---:|---|---|
| human_minus_bm25 | 8.32 | [6.03, 10.43] | 410/401/194 |
| full16k_minus_human | 3.22 | [1.31, 5.15] | 385/345/275 |
| full16k_minus_bm25 | 11.55 | [9.20, 13.90] | 495/304/206 |

这些结果支持本轮 **human selector 优于 BM25**，但不能回答人工证据与utility证据谁更好：utility selector还没有加入。全文条件看到更多文本，也不能把全文与top-3差异完全解释成selector质量。

## 输出上限与逐题审阅

full16k有24/1,005题（2.39%）触及128-token上限，human有10题，BM25有6题。已导出全部40条按条件计的触顶记录，并对24道全文题逐题给出assistant审阅备注，见 `full16k_24_case_review.csv`。成员C人工复核仍标pending，没有将AI审阅冒充人工验收。

主要情况包括：六项baseline只输出前四项、18种宣传技巧只列出16种；也有第一句已答出核心内容、随后冗长解释才被截断的题。还有拒答失败、偏离问题、reference粒度差异；不能一概认定“增加max_new_tokens即可修好”。

不删除触顶题、不更改原始成绩。仅假定触顶题可任意改成0–1而其余题不变时，总体F1的保守界限为：
- question-only: [13.98, 13.98]。
- full16k: [42.79, 45.18]。
- human: [39.86, 40.85]。
- bm25: [31.69, 32.29]。

在这个受限假设下，full16k > human > BM25排序不会反转。这不是256-token重跑的结果，不能据此填入改进后的新分数。

## 对老师反馈的回应与下一步

1. 保留k=3作为当前一致预算的主设置；用k=1/3/5做敏感性对照，两个selector使用相同k、同一模型/prompt/题号，报告实际输入token数。两组排名均至少7段，因此现有文件支持这些k；但当前C生成器仍固定top-3，需要先实现显式k及其日志/测试，不能只改文件名就运行。
2. 明确独立utility假设忽略冗余和互补；可先选代表性题比较单段和组合效用，再决定是否做小规模组合/去重实验。utility打分主要由B负责，C负责生成/评测与案例分析，不先做高成本全组合搜索。
3. max_new_tokens=256与更严格短答案prompt作为后续控制实验，需对所比较方法一致应用并保留128-token结果，不因一部分dev题低分而只替换那几条答案。未经预算批准不重开GPU。
4. 取得A的训练配置/日志与checkpoint说明；与B确认同一revision、prompt、dtype和软件环境。当前prompt内容未变，软件安全升级需同时同步给B。QLoRA/OCR不作为本轮baseline完成的前置要求。
5. Midway按“研究问题—统一生成器—证据选择—已完成结果—局限与计划”写，避免把新增实验计划写成完成。最终test runner另行准备，仍不访问test。

## 可粘贴的英文 midway 段落

We implemented a frozen Qwen2.5-7B-Instruct generator and evaluated four evidence conditions on all 1,005 QASPER development questions. With a shared prompt, bfloat16 precision, greedy decoding, and a 128-token output limit, Answer F1 was 13.98 without paper evidence, 43.28 with a text prefix capped at 16,384 evidence tokens, 40.05 with the human-supervised selector, and 31.73 with BM25. Both selectors supplied their top three passages, reordered into document order before generation. Evidence F1 was 35.33 for the human-supervised selector and 17.44 for BM25. The utility-supervised selector has not yet been evaluated, so these results do not answer our main human-versus-utility research question.

We verified the official train/development release checksum, reproduced preprocessing exactly, rebuilt every generation input, and independently recomputed scores using the original official evaluator. Our text-only setup includes figure/table captions but excludes image contents; 164 development questions have at least one figure/table evidence annotation. The 16k prefix truncated evidence for 15 questions, and 24 full-text outputs reached the generation limit. We preserve all such questions in the reported scores. We will examine sensitivity to k in {1, 3, 5} and consider a limited analysis of passage redundancy or complementarity to test the assumptions behind independent passage utility. These extensions remain planned work.

## 官方来源与本地证据

- 官方发布元数据（含train/dev包SHA-256）：https://huggingface.co/datasets/allenai/qasper/blob/main/dataset_infos.json
- 官方原始train/dev包：https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
- 机器可读核验：`audit.json`；同题配对分数和原始生成答案：`paired_question_scores.jsonl`；24题审阅：`full16k_24_case_review.csv`。
- 生成记录：下载结果包中的每组 `run.json`、`records_dev.jsonl`、`inputs_dev.jsonl`、`scores_*_dev.jsonl`；原始GPU预测、配置、分数未改写。
- Codex辅助审计与写作；这是助手审阅，成员C仍需确认案例解释与最终实验口径。
