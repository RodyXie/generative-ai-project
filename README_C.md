# C：QASPER baseline、GPU结果与复现

更新：2026-11-16（纽约时间）。正文＋caption文本方案；先完成未微调baseline，QLoRA/OCR仍是可选后续工作。

## 当前结果

同一 Qwen/Qwen2.5-7B-Instruct 固定revision、bfloat16、greedy、batch size 1、seed42、输出上限128 token，在全部1,005题dev上：

- question-only：Answer F1 13.98。
- text-prefix-16k（代码条件 full16k）：Answer F1 43.28。
- human-supervised selector top-3：Answer F1 40.05，Evidence F1 35.33。
- BM25 top-3：Answer F1 31.73，Evidence F1 17.44。

四组缺失预测、空输出均为0。human是A提供的学习型selector输出，不是gold/oracle。utility selector尚未评测，不能据这些结果回答人工标签与utility标签谁更好。

完整方法、数据核验、分组成绩、置信区间、输出上限及老师反馈回应见 [baseline报告](reports/C_BASELINE_RESULTS.md)。[成绩CSV](reports/baseline_dev.csv) 与 [95项可靠性核验](reports/audit.json) 已保留。

真实AWS A10G最长3题显存试跑通过，PyTorch分配峰值17.28GiB；官方7B小样本和四组全量dev均已完成。实例已确认Stopped，磁盘仍保留。没有访问test，没有执行微调/OCR/utility训练，没有新增k敏感性推理。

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
