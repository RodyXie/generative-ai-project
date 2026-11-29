# 12/2 冻结 test 的 A/B 交接

计划在 11/30 前收齐输入，12/1 三人确认协议，12/2 由 C 统一生成并评分一次。六个条件为 question-only、full4k、full16k、BM25、human、utility τ=0.1。τ=0.1 按 dev Answer F1 选定，请 A/B 在冻结时确认。

## Yudi · 数据和 human 排名

1. 请先确认 dev 使用的 `outputs/selectors/human/model/` 及 tokenizer 仍可加载，记录权重和配置哈希。若缺失请先告知团队。
2. 只对 test 调用数据处理函数。交付 `data/processed/candidates_test.jsonl`、`data/processed/questions_test.jsonl`，比较处理前后 train/dev 哈希，确认相同。向 Rody 提供同一份候选段和题目索引；排名时只用问题、候选段和模型所需元数据。
3. 实现或共享只预测入口：加载已保存模型，沿用 dev 的 candidate_text、section 前缀、max_len=256、chunk=64 和排序规则。先在 dev 重现保存的排名，再生成 `outputs/selectors/human/selections_human_test.jsonl`。

## Rody · utility 与 BM25 排名

1. 在 Yudi 准备数据期间，从 Release `utility-three-temperatures-2026-11-26` 核对 τ=0.1 模型、tokenizer 和配置，沿用相同的预测入口。可先在 dev 核对该版本排名。
2. 收到 Yudi 的文件后核对哈希。使用 τ=0.1 selector 及原 BM25 实现分别输出 `outputs/selectors/utility/selections_utility_test.jsonl` 和 `outputs/selectors/bm25/selections_bm25_test.jsonl`。无需 test gold-answer utility 打分。

## 共同交给 C

沿用对应 dev JSONL 的字段、候选编号、排名顺序和保存深度；生成器统一取前三段。每份排名应覆盖同一批 1,451 个唯一 question_id（416 篇论文），paper_id 对应正确，入选 ID 属于该篇候选池且每题无重复。附运行命令、代码 commit、输入与输出 SHA-256、模型来源及覆盖检查。冻结前只做输入和结构检查，test 答案及表现留给一次正式评测。test 原文及派生数据按团队确认的课程许可交接。

C 负责 test 专用核对脚本、12/1 冻结协议及生成评分。主比较为 utility τ=0.1 减 human 的 Answer F1，以论文为单位配对 bootstrap；区间跨 0 时报告无法区分方向。

详细的分步任务、文件路径、期望的 SHA-256 和 RQ3 分工见 [07_给A和B的任务清单_2026-11-29.md](07_给A和B的任务清单_2026-11-29.md)。两者有冲突时，以冻结协议为准。
