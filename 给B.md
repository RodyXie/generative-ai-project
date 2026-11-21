# 给 Rody：现在需要你做的事

生成器要改成 QLoRA，所以请先不要跑全量 utility。之前 100 题 pilot 的分数也不能再用来训练 selector。等 C 把适配器路径发给你之后，再开始全量打分。

不需要再跑一份训练集 BM25。已提交的 midway 里，BM25 只是 development 上的评测条件，用的就是你已经交过的 `selections_bm25_dev.jsonl`。那份文件继续有效。之前说训练证据有三种、其中一种是 BM25 前 3 段，那是 proposal 里的写法，提交稿没有这条。

`lanf` 上的 `candidates_train.jsonl` 和 `questions_train.jsonl` 先不用取。

## 现在不要做

- 不要跑 `selections_bm25_train.jsonl`。
- 不要开始全量 utility，也不要用这 100 题 pilot 训练 utility selector。
- 不要改 `c_prompt.py` 里的提示词。
- 适配器还没有。等 C 发你基座 revision、适配器目录，以及 `score_utility.py` 要怎么加载适配器。你现在的脚本只加载基座，直接打分会打到旧模型上。

## 适配器给你之后

用这个适配器做全量 utility，再训练 utility selector，交出 `selections_utility_dev.jsonl`。在那之前不需要新的 BM25 文件。
