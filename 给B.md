# 给 Rody：现在需要你做的事

来自 Lanfang。2026-11-21。

生成器要改成 QLoRA，所以请先不要跑全量 utility。你之前 100 题 pilot 的分数也不能再用来训练 selector。等我把适配器路径发给你之后，再开始全量打分。

你现在要做的是把 BM25 从 development 再跑一份到 train。development 那份 `selections_bm25_dev.jsonl` 继续留着，表 1 和以后的 development 评测还用它。train 是另外 888 篇论文、2,593 道题，dev 文件里没有这些题。

## 你需要的两个文件

我已经传到 `lanf` 分支。`data/` 本来在 `.gitignore` 里，这两个文件是单独加进去的。

- `data/processed/candidates_train.jsonl`：888 行，53 MB
- `data/processed/questions_train.jsonl`：2,593 行，3.2 MB

在你自己的 `rody/bm25` 分支上取下来：

```bash
git fetch origin lanf
git checkout origin/lanf -- data/processed/candidates_train.jsonl data/processed/questions_train.jsonl
```

网页位置：

- https://github.com/RodyXie/generative-ai-project/blob/lanf/data/processed/candidates_train.jsonl
- https://github.com/RodyXie/generative-ai-project/blob/lanf/data/processed/questions_train.jsonl

不要用 `candidates_dev.jsonl` 或 `questions_dev.jsonl` 来生成这个文件。

## 改 `code/select_bm25.py`

现在脚本把 split 和输出都写死成 dev。只改文件名不够，读到的仍是 1,005 道 development 题。请改这三处：

```python
parser.add_argument("--output", type=Path, default=Path(
    "outputs/selectors/bm25/selections_bm25_train.jsonl"
))
candidates = load_candidates("train", args.data_dir)
questions = load_questions("train", args.data_dir)
```

`order = sorted(...)[:10]` 不要改成 3。文件里保留前 10 名。有的论文候选不到 10 段，最少是 0 段，那种就保留实际有的全部，不要补造 id。打分公式、tokenize 和 `BM25Okapi` 都不要改，这样才和 dev 的 BM25 是同一个检索器。

## 运行和检查

在仓库根目录：

```bash
python code/select_bm25.py --data-dir data/processed
```

跑完请确认：

- 输出是 `outputs/selectors/bm25/selections_bm25_train.jsonl`
- 行数是 2,593，`question_id` 不重复
- 每行有 `question_id`、`paper_id`、`method`、`ranked_ids`、`scores`
- `method` 是 `bm25`
- 候选够 10 段的题，`ranked_ids` 长度是 10

然后把这个 jsonl 推到 `rody/bm25`。它不在 `data/` 里，和现有的 dev 选择文件放在一起即可。

这个文件只给 QLoRA 当训练上下文。我训练时只用前 3 名，再排回文档顺序。dev 的 BM25 评测仍然用你已经传过的 `selections_bm25_dev.jsonl`。

## 现在不要做

- 不要开始全量 utility，也不要用这 100 题 pilot 训练 utility selector。
- 不要改 `c_prompt.py` 里的提示词。
- 适配器还没有。等我发你基座 revision、适配器目录，以及 `score_utility.py` 要怎么加载适配器。你现在的脚本只加载基座，直接打分会打到旧模型上。
