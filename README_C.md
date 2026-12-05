# QASPER 证据选择与问答 · C 分支

我们比较两种证据监督方式。human selector 学习人工标注的证据，utility selector 学习哪些段落提高生成器给参考答案的概率。两者各选三段，再由同一个冻结的 QLoRA-Qwen 生成答案。

在 1,451 道 held-out test 题上，utility（τ=0.1）的 Answer F1 为 55.60，human 为 54.00。按论文聚类的配对差值为 +1.60，95% 区间为 [+0.57, +2.62]。human 的 Evidence F1 更高（38.76 对 37.44）。τ 在开发集上选定，区间反映论文抽样差异，每个 selector 设置只训练了一个 seed。

## 实验结果

- [开发集与测试集结果表](reports/results.md)
- [测试集六条件、预先登记的比较和限制](reports/test_results.md)
- [RQ3 分歧题、标注规则和成员结果](reports/rq3/README.md)
- [早期未微调 baseline 与可靠性核查](reports/C_BASELINE_RESULTS.md)

## 复现与核验

- [QLoRA 训练、adapter 和 utility 打分](reports/qlora.md)
- [测试协议与执行步骤](test_freeze/test_protocol.md) · [机器可读的冻结参数和输入哈希](test_freeze/freeze_protocol_test.json)
- [排名输入核验](reports/data/test_check_rankings.json) · [测试结果复核](reports/data/test_verify_test_run.json)
- [数据准备与 selector 代码说明](code/README.md)
