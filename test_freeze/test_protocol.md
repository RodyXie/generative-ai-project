# held-out test 冻结协议（已于 2026-11-30 冻结）

机器可读的[冻结协议](freeze_protocol_test.json)记录输入哈希和签名。[测试结果](../reports/test_results.md)记录实际执行情况。下列步骤保留为冻结时的操作记录。

`$C` 指仓库根目录（本机快照为 `src/generative-ai-project`）。脚本都在 `$C/test_freeze/`，并已在 dev 上演练通过（第 7 节）。

## 0 · 当前状态：**已冻结（2026-11-30 20:47 UTC），已运行（2026-12-01 00:00–02:59 UTC）**

运行结果：Gate 0/1/2 全部通过，主比较 +1.60 [+0.57, +2.62] → `above_zero`（utility 更好）。完整结果和判读见 [测试结果](../reports/test_results.md)。按协议，不再改动比较方式、温度或条件。


三人已确认：
- Lanfang：11-30 确认；
- Yudi：11-29 书面确认（交接文档第 4 节）；
- Rody：11-30 确认，由 Lanfang 转述。

`test_freeze/freeze_protocol_test.json` 的状态已改为 `frozen`，文件 SHA-256 为 `44825e3e9975cf6584e1ef165ea98a64f62854d70eac4ef093bd871352105b6c`。冻结后 `check_rankings.py` 强制比对所有 SHA，再次通过；本地 5 个生成代码文件也与 `code_sha256` 一致。

另外记录评分相关文件的 SHA（不在协议的 `code_sha256` 里，Gate 2 会用它们重新评分）：
- `c_evaluate.py`：`6602adfe…`
- `qasper_evaluator.py`：`781aba7c…`
- `compare_utility_dev.py`：`7878f6d8…`

### 冻结前的输入核对（11-30）

| 输入 | SHA-256 | 核对 |
|---|---|---|
| `data/raw/qasper-test-v0.3.json` | `6e29ad41…84e5` | 官方发布包 |
| `candidates_test.jsonl`（Yudi） | `dd17ee8a…e57e9` | 与报告一致；train/dev 未被改写 |
| `questions_test.jsonl`（Yudi） | `3003a5fa…6c87c` | 与报告一致 |
| `selections_human_test.jsonl`（Yudi） | `eecdf397…f795` | 与报告一致；manifest 中脚本 SHA 与 `yudi/data-selector` `c70ffc5` 一致；同一模型在 dev 上逐字节复现 |
| `selections_utility_test.jsonl`（Rody，τ=0.1） | `d6f115d8…f604` | 与报告一致；Rody 报告 dev 上 top-10 顺序 1,005/1,005 一致（分数差 ≤0.0001）；C 未独立复现 |
| `selections_bm25_test.jsonl`（Rody） | `edffad09…870f` | 与报告一致；C 独立复现，dev 和 test 都逐字节一致 |

`check_rankings.py` 对三份排名的完整核对已通过：同一候选池、同一组 1,451 题、416 篇论文。所有 SHA 已填入 `test_freeze/freeze_protocol_test.json`，签名后把 `status` 改为 `frozen`，脚本会强制检查这些 SHA。

尚未处理：Rody 的两份排名被推到了 `rody/bm25` `0ecc9e8`（GitHub），与"许可确认前不上传 test 派生文件"的约定不一致，待团队决定是否保留。这不影响冻结内容，因为协议只认 SHA。

## 1 · 目的与范围

- **只跑一次**，用来回答：在冻结的同一个生成器下，人工监督的 selector（human）和生成器监督的 selector（utility τ=0.1）选出的证据，哪一个让答案更好？
- **顺带复核 RQ1**：选三段 vs 全文（full4k、full16k）、human vs BM25。
- dev 上的所有选择（包括选 τ=0.1）都已结束。test 结果**不用于任何选择**。

## 2 · 冻结项（与 dev 完全相同，不再改变）

| 项目 | 值 |
|---|---|
| 生成器 | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` + 适配器 `outputs/c/qlora-train-3/adapter`（6 个文件的 SHA 写在 JSON 里，权重 `a1f71e18…`） |
| 推理 | bfloat16，greedy（`do_sample=False`，`num_beams=1`），最多 128 个输出 token，seed 42 |
| prompt | `c-draft-v1`，SHA `f2df78c0…` |
| 证据组装 | top-3（k=3）；正文段落按原文顺序，图表标题放在正文之后；选段条件不给标题和摘要；full4k/16k 依次放标题、摘要、正文，按 4,096 / 16,384 个证据 token 截断 |
| 代码 | `c_generate.py`、`c_runtime.py`、`c_preflight.py`、`c_prompt.py`、`common.py` 当前的 SHA（JSON 的 `code_sha256`），即 11-28 加入 `--split` 之后的版本 |
| 评分 | 官方 QASPER evaluator（`code/third_party/qasper_evaluator.py`，与官方 test 发布包里的版本一致），Answer F1 和 Evidence F1；每题对多个参考答案取最高分 |

## 3 · 输入（12/1 填写 JSON 中的 null）

| 输入 | 负责人 | 要求 | JSON 字段 |
|---|---|---|---|
| test 参考答案 `data/raw/qasper-test-v0.3.json` | C | 官方发布包，SHA `6e29ad41…84e5`（已填） | `gold` |
| `candidates_test.jsonl`、`questions_test.jsonl` | A | 用 `data_prep.py` 的 `process_split` **只处理 test**，不重写 train/dev（脚本会核对 train/dev 文件的 SHA）；把文件和它们的 SHA 交给 C 和 B | `processed_sha256` |
| `selections_human_test.jsonl` | A | **与 dev 同一个** human 模型（`outputs/selectors/human/model/`）；用同一份 `candidates_test.jsonl`；每题 top-10，`method: "human"`；附上所用候选段文件的 SHA | `selections.human` |
| `outputs/selectors/utility/selections_utility_test.jsonl`（同目录的 `selections_utility_dev.jsonl` 是 τ=1.0，这份 test 文件必须是 τ=0.1） | B | Release `utility-three-temperatures-2026-11-26` 的 **τ=0.1** 权重；同一份候选段；`method: "utility"`；附上候选段 SHA | `selections.utility` |
| `selections_bm25_test.jsonl` | B | 与 dev 相同的 BM25 设置；同一份候选段；`method: "bm25"`；附上候选段 SHA | `selections.bm25` |

**怎么填**：所有文件放到位后，在 `$C` 下运行：

```bash
python3 test_freeze/check_rankings.py --protocol test_freeze/freeze_protocol_test.json --write-hashes
```

把输出的 SHA 填进 JSON，把三位生产者各自报告的候选段 SHA 填进 `candidates_sha256_reported`，签名并改为 `frozen`。然后再运行一次（这次不加 `--write-hashes`），必须显示 `passed: true`。

**如果 A 的 human 模型已经丢失**：只能重训，要在 JSON 的 `selections.human.model` 和终稿里写明"test 用的 human selector 是重训版本，与 dev 版本不同"。

## 4 · 条件（推荐方案，6 个条件 × 1,451 题，一次跑完）

question-only、full4k、full16k、BM25 top-3、human top-3、utility τ=0.1 top-3。

**不跑**：τ=0.3、τ=1.0、oracle、k=1/5。不再在 test 上加任何条件。

## 5 · 预先登记的比较与判读

统一方法：论文聚类配对 percentile bootstrap，4,000 次，seed 20261116，与 `scripts/compare_utility_dev.py` 是同一实现，`verify_test_run.py` 会用该脚本交叉核对主比较。

**主比较**：utility τ=0.1 − human 的 Answer F1。

| 95% 区间 | 结论写法 |
|---|---|
| 包含 0 | 两种监督方式选出的证据，让同一个生成器答得一样好，看不出差异；dev 上 τ=1.0 的 human 优势来自 utility 训练标签过平，不是人工监督本身更好 |
| 整体 > 0 | utility（τ=0.1）在 test 上优于 human；必须注明 τ 是在 dev 上按 Answer F1 选出的、每档只训练了一个 seed，并报告效应大小 |
| 整体 < 0 | human 在 test 上优于 utility（τ=0.1）；dev 上的 +0.35 是 dev 选择带来的乐观偏差 |

**次要比较**（描述性，用来复核 RQ1；不做多重比较校正，只报告方向和区间）：
- human − BM25（dev：+8.32）
- full16k − full4k（dev：+3.66）
- full16k − human（dev：+1.97，区间包含 0）
- human − full4k（dev：+1.69，区间包含 0）

**不允许**：
- 看到结果后更换温度、条件或比较方式；
- 因为分数不理想而重跑；
- 删题或只报告部分题目；
- 把次要比较改成主比较。

## 6 · 运行步骤（12/2）

1. Lanfang 授权启动实例（约 3–5 小时，约 $3.5–5），确认安全组放行当前 IP。
2. 把 test 参考答案、两个 test 候选段文件、三份 test 排名和冻结后的 JSON 放到远端对应路径。远端 `scripts/` 目录属于 root，`test_freeze/` 是新目录，可以直接放。
3. **先跑 3 题 dev 演练**（约 5 分钟 GPU，不碰 test）：
   ```bash
   bash test_freeze/run_test_six.sh --pilot-dev
   ```
4. **正式运行**：
   ```bash
   bash test_freeze/run_test_six.sh test_freeze/freeze_protocol_test.json --shutdown
   ```
   脚本依次执行：
   - **Gate 0**：协议已冻结、三人已签名、bf16 GPU、prompt、适配器、代码、数据、排名的 SHA 都与协议一致；
   - **Gate 1**：`check_rankings.py`，确认三份排名用的是同一个候选池、覆盖同一组题；
   - 依次生成并评分 human、utility、bm25、question-only、full4k、full16k；
   - **Gate 2**：`verify_test_run.py`。

   日志在 `outputs/c/test/run_test_six.log`。加了 `--shutdown` 时，脚本退出后（成功或失败）1 分钟自动关机，防止空转计费。
5. 中断时：只能用同一份协议重新运行这个脚本（已有 `run.json` 的条件会自动续跑），不能改任何输入。
6. 结果拷回本机 `$C/outputs/c/test/`，在本机再跑一次 Gate 2 确认，然后确认 EC2 为 stopped。

## 7 · 核对脚本与 dev 演练（11-28 已完成）

| 脚本 | 作用 | dev 演练结果 |
|---|---|---|
| `check_rankings.py` | 处理后的候选段和题目能通过 C 的预检；题数和论文数符合预期；三份排名覆盖同一组题、编号都在同一个候选池里、每题至少 3 段、分数单调不增；参考答案与题目一致；train/dev 文件没被改写；生产者报告的候选段 SHA 一致 | 正常输入通过；缺题、混入其他论文的编号、frozen 状态下哈希不符、train 文件被改写、生产者报告了不同的候选段——5 种情况都被拦下 |
| `verify_test_run.py` | 6 个运行都完整且没有缺题；生成器身份、数据、代码和排名的 SHA 都与协议一致，6 个运行之间也一致；选段条件只用了排名前 3 段；用官方评分重算，分数文件逐字节一致；计算预先登记的比较并应用判读规则 | 6 个 dev 运行（utility 为 τ=0.1）通过，数字与表 1 一致，主比较与 `human_vs_utility.json` 完全相同（+0.35 [−0.64, 1.35]，判读为"包含 0"）；排名哈希错误、代码哈希错误、分数被改、协议未冻结、排名文件缺失——5 种情况都报告失败且没有崩溃 |
| `run_test_six.sh` | Gate 0 → Gate 1 → 6 个条件 → Gate 2 | 语法检查通过；需要 GPU，12/2 先用 `--pilot-dev` 实测 |
| `dryrun_protocol_dev.json` | 只用于演练，不用于 test | — |

注意：两个核对脚本里的次要比较用的是 `compare_utility_dev.py` 的实现，区间端点与 A 的脚本约差 ±0.1（例如 dev 上 human − BM25：本实现 [6.20, 10.39]，A 的 [6.15, 10.49]）。test 结果统一用本实现。

## 8 · 签名

| 成员 | 确认内容 | 签名 / 日期 |
|---|---|---|
| Lanfang Hai（C） | 冻结项、条件、比较、判读规则、运行步骤 | |
| Yudi Guo（A） | test 候选段和 human 排名、human 模型身份 | |
| Rody Xie（B） | τ=0.1 和 BM25 的 test 排名、使用的候选段 | |
