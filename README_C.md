# C 的 baseline、恢复运行与 GPU 使用说明

更新：2026-11-15。当前路线为**正文＋图表 caption，先跑未经微调的 Qwen baseline**。
QLoRA 与 OCR 仍为可选后续工作；最终 oracle 子集规则需要与 A 对齐。

## 当前已完成与边界

- train/dev 数据准备；官方评测封装与逐题分数；1,005 道 dev 人工答案回填自测，Answer F1 与 Evidence F1 均 100%，缺失预测 0，与官方 CLI 一致。
- 23 项本地自动测试（安装 C 依赖后包含随机微型 Qwen 的 CPU 集成测试）。覆盖中断恢复、损坏记录、配置变化拒绝、准备后运行、模型加载失败、全量/小样本汇总、人工检查导出及原有评分/输入规则。
- 人工 selector 1,005 题的交接文件已检查通过。BM25 文件仍未提供，拿到后再检查，未用其他方法冒充 BM25。
- 固定 32 题 dev 检查集：四类各 8 题，Yes/No 各 4 题，含 5 道图表证据题。按第一条 gold reference 的类型固定分组，不受模型预测影响；这是有意均衡的 QA 样本，不代表 dev 分布。
- 同一模型/prompt 的可恢复生成流程与结果汇总已经实现。
- **真实 7B 推理、CUDA 加载/16k 峰值显存测量、baseline 成绩仍未完成。** tokenizer-only 检查和随机微型模型执行测试不代表预训练模型表现。
- A 的 common/data_prep/train_selector/eval_selection 与官方 evaluator 保持原样；未打开或复制 test 数据。

## 1. 安装与本地检查

从包含 `code/`、`data/` 的项目根目录运行。沿用 GPU 机器已有的 CUDA PyTorch；安装 C 的固定依赖：

```bash
python -m pip install -r code/requirements_c.txt
python -m unittest discover -s code/tests -v
python code/c_selftest.py
python code/c_preflight.py --selections outputs/selectors/human/selections_human_dev.jsonl \
  --method human --output outputs/c/preflight_human_dev.json
python code/c_make_pilot.py
```

无需生成模型即可检查 B 的文件：

```bash
python code/c_preflight.py --selections outputs/selectors/bm25/selections_bm25_dev.jsonl \
  --method bm25 --output outputs/c/preflight_bm25_dev.json
```

检查题号完整且不重复、paper 对应、段落编号属于该论文、top-3 数量，以及正文/caption 的官方 `eval_string`。
当前 BM25 缺失时上述命令会明确失败；拿到 B 的真实输出后再运行。

## 2. 共用配置：当前是待 pilot 验证的草稿

`configs/c_baseline_draft.json` 固定：

- 模型 Qwen/Qwen2.5-7B-Instruct，不做任务微调；revision 固定为 `a09a35458c702b33eeacc393d103063234e8bc28`。
- bfloat16、greedy、batch size 1、最多生成 128 token、seed 42。
- prompt 哈希、Transformers 4.57.6、tokenizers 0.22.2。

这是**候选 baseline 配置**，不是声称已经完成 11/23 的最终冻结。先做真实 GPU pilot，检查答案质量、生成长度和资源，再确定最终版本给 B。需要改用 3B、精度或生成长度时，新建配置和运行目录，不混入旧结果。

运行时还会记录实际 PyTorch/Accelerate/CUDA、设备、tokenizer 序列化与 chat template、数据与相关源代码哈希。恢复时若任一项改变，程序拒绝续跑。

## 3. GPU 就绪后先做小样本

在获得的 GPU 节点/服务器上运行：

```bash
python code/c_generate.py --condition question-only --config configs/c_baseline_draft.json \
  --question-ids data/processed/c_pilot_dev.json --device cuda \
  --out-dir outputs/c/pilot-v2/question-only

python code/c_review_outputs.py --run-dir outputs/c/pilot-v2/question-only

python code/c_generate.py --condition full16k --config configs/c_baseline_draft.json \
  --question-ids data/processed/c_pilot_dev.json --device cuda \
  --out-dir outputs/c/pilot-v2/full16k

python code/c_review_outputs.py --run-dir outputs/c/pilot-v2/full16k
```

BM25 的小样本要使用**同一个**题号文件，并增加 `--selections`。
生成器会检查 B 文件覆盖全部 dev 题，再选择这 32 题；不要给不同条件抽不同样本。

`review_dev.csv` 包含问题、参考答案、原始/规范化输出、官方逐题 F1、图表标记、token 数和截断标记，供成员 C 人工检查。
`review_flags_dev.json` 只给检查提示；`human_review_completed` 默认 false，不能把导出完成当作人工已检查。
短答案格式提示基于第一条参考答案，混合标注题应人工判断。

小样本表需显式标注，不能混入正式全量 baseline：

```bash
python code/c_summarize.py --runs outputs/c/pilot-v2/question-only outputs/c/pilot-v2/full16k \
  --allow-subset --output outputs/c/pilot-v2/pilot_comparison.csv
```

## 4. 最长输入的显存试跑

```bash
python code/c_generate.py --condition full16k --config configs/c_baseline_draft.json \
  --longest-first --limit 3 --device cuda --out-dir outputs/c/memory-v2
```

32 题输出检查与最长 3 题显存试跑用途不同。不能只测短输入就认为 16k 能运行。

模型以低主机内存方式直接放到指定设备，不自动改为 CPU/disk offload。`run.json` 的每次 attempt 分开记录：

- `model_loading`：模型加载耗时、采样 CPU RSS 峰值、PyTorch CUDA 分配/保留显存峰值。
- `generation`：生成阶段的同类资源记录。
- 每道题还记录实际生成耗时、输入与输出 token 数、是否因为长度限制结束。

CPU RSS 峰值是 20ms 采样估计；CUDA 数字不包含所有驱动/外部进程显存。尚需在实际 GPU 验证，不能据本地 CPU 测试断言 7B/16k 已能装入指定 GPU。

## 5. 中断后恢复

使用原命令、相同参数和输出目录，**只增加 `--resume`**：

```bash
python code/c_generate.py --condition full16k --config configs/c_baseline_draft.json \
  --question-ids data/processed/c_pilot_dev.json --device cuda \
  --out-dir outputs/c/pilot-v2/full16k --resume
```

每题在 `records_dev.jsonl` 中同时提交答案与日志，并 flush/fsync；导出的预测/日志由这份记录重建。
程序会检查配置、输入、代码与环境，保留已提交题目，仅生成剩余题。并发写同一目录会被拒绝。
最后一条未完成写入可被丢弃并重算；已经提交的记录校验失败则停止，不自动掩盖损坏。

SIGTERM/常规中断会尽量写失败阶段；SIGKILL 或节点掉电不能保证最后一段资源遥测完整，恢复后会标 `telemetry_incomplete`。已完成题的推理时间仍保留。
汇总同时提供成功题目的推理耗时与所有已记录尝试的加载/运行耗时，不将失败重试费用隐藏。

**本版只恢复 schema_version=2 的新运行。旧版实验、自测和原始输出保留；不要强行恢复旧 schema。**
Mac 上 prepare-only 的运行环境与 GPU 环境不同；把代码、数据和固定题号清单传到 GPU 后创建新运行目录，不直接在 GPU 上恢复 Mac 的准备目录。

## 6. 真实 midway baseline

完成 pilot 与配置确认、取得 B 的 BM25 后，在已分配的单 GPU 上运行：

```bash
bash code/c_run_baselines.sh
```

它先检查 BM25 和 CUDA，再依次运行 question-only、全文 16k、BM25，最后生成全量 dev CSV。
已有 schema-v2 运行会按完全相同配置恢复；不会覆盖旧配置结果。
可用 `C_MODEL_CONFIG`、`C_RUN_ROOT`、`C_BM25_SELECTIONS`、`C_PYTHON_BIN` 指定路径。

分数：CSV 为 0–100，逐题与官方 JSON 为 0–1。question-only/full text 不报告 Evidence F1。
官方按类型的样本数可能随最佳 reference 改变，表中保留每类型计数。

## 7. AWS 与 ACCESS

这套代码不依赖 AWS API，可以放在 AWS GPU 服务器或 ACCESS 获批资源的 GPU 作业中运行。
ACCESS 不是注册账号就有 GPU：还需要 allocation、资源兑换/审批和具体资源账号。
你目前只有账号，尚未提供 allocation；本次没有提交申请或新建付费资源。

- 优先问课程教师/导师是否已有可加入的 allocation。若新申请，先核对 PI 身份资格和所需材料。
- 研究生作为负责人通常需导师支持信；本科生不能独立作为 PI。课程教学用途由教师牵头更合适。
- Explore 官方入门流程提及较快反馈，但资源兑换审批可需一周，资源账号也可能另需时间；不保证赶上 11/20。
- 不同资源的 scheduler、account、partition、GPU 申请参数和环境不同。选定实际资源后再写其提交脚本；本次不猜测这些参数。
- ACCESS 上先通过资源的调度器取得 GPU 作业，再在作业内调用本项目脚本，不在共享登录节点直接跑模型。
- 队列墙钟时间到期后可在新作业内以相同环境和参数 `--resume`。模型缓存应按资源政策放在可用计算节点访问的位置；离线节点可先按资源文档准备模型，运行时用 `--local-files-only`。

官方参考：
[ACCESS 申请流程](https://allocations.access-ci.org/get-your-first-project)、
[资格政策](https://allocations.access-ci.org/allocations-policy)、
[免费计算资源说明](https://allocations.access-ci.org/)、
[Transformers 模型加载](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/model)。

## 8. 实验口径与后续交接

- 4k/16k 指证据块的 4,096/16,384 token，不含问题、指令、chat template 和输出。
- selector 先取 ranked_ids[:3] 再按文档顺序排列，输出证据使用 eval_string；正文和图表标题继续采用文本输入。
- 逐题日志带 has_float_evidence，A 可按题号合并逐题分数做图表题分析。C 本次不增加 OCR 工作。
- Oracle 实现仍按 A 的现有任务说明；与旧 proposal 的子集/utility-oracle 差异需在最终主实验前对齐，本次未擅自更改。
- B 计算 utility 时复用 c_prompt.messages_for 与 candidate_text。最终冻结还需固定 tokenizer/chat template、dtype 和模型 revision；候选配置不是正式冻结通知。
- 开发命令仍只用 dev，不启用 test；12/3 的单次最终 test runner 后续单独准备。
- LED 的引用结果不能自动代替课程复现要求，团队需按 staff 反馈确认安排。

## AI 与人工验证记录

Codex 辅助实现 C 的生成/评测/测试/运行文档及本轮恢复机制。验证包括官方 1,005 题人工答案回填、23 项自动测试、随机初始化微型 Qwen 的 CPU 中断/恢复集成测试、正式 7B tokenizer 的输入准备。
成员 C 仍需完成真实模型输出的人工抽查、GPU 资源测量和结果解释；不能把这些待做项写成已完成。

`data/`、`outputs/`、缓存、虚拟环境和模型权重不提交 Git。此目录来自 ZIP 快照，尚未有 Git 历史/账号凭证；后续提交代码需另外设置版本库。
