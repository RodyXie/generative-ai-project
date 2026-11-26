# Human vs. Utility selector 证据对比（dev，1,005 题）

- **脚本：** `code/analysis_selectors.py`。
- **原始数字：** 在 `selectors_k{1,3,5}.json`。每道题、每个 selector 一行的明细在 `selectors_k{1,3,5}.per_question.csv`，散点图和 RQ3 挑题直接用这个。
- **utility 的三个温度：** 来自 `rody/bm25` 分支的 `outputs/selectors/utility_temperatures/{tau0p1,tau0p3,tau1p0}`。tau1p0 和旧路径 `outputs/selectors/utility/` 逐字节相同。
- **Answer-F1：** 目前只有 human 和 BM25 的（QLoRA，k=3）。utility 的三个温度还在等 Lanfang。

## 方法

- **两项证据指标：** Evidence-F1 是官方的 paragraph F1，取所有参考答案里的最大值；Recall@k 只算 901 道有可用（eligible）人工证据的题。两者都和 `eval_selection.py` 一致：human k=3 是 35.33 / 66.80，utility 三个温度是 33.53 / 32.65 / 31.95，都对得上。
- **分组：**
  - 按第一条参考答案的答案类型，和 midway 的类型表同口径；
  - 按人工证据在论文里的位置，和 RQ1 同口径；
  - 按是否引用了图表。
- **区间：** 论文聚类 bootstrap，4,000 次，seed 20261116。复算 BM25 − human 的 Answer-F1 得到 −8.32 [−10.49, −6.15]，和 RQ1 一致。
- **温度：** 每个温度只训了一个 seed，三个温度之间的差异只做描述，不做显著性判断。

## 总体结果（k=3）

| | Evidence-F1 | Recall@3 | 和 human 平均重合几段 | 首段和 human 相同的比例 | 选中图表标题的比例 |
|---|---:|---:|---:|---:|---:|
| human | 35.33 | 66.80 | 3 | 100% | 9.1% |
| BM25 | 17.44 | 33.69 | 1.00 | 24.3% | 5.9% |
| utility τ=0.1 | 33.53 | 63.94 | 2.40 | 77.8% | 3.4% |
| utility τ=0.3 | 32.65 | 62.71 | 2.37 | 75.6% | 2.9% |
| utility τ=1.0 | 31.95 | 61.07 | 2.27 | 72.0% | 3.6% |

## 差距全部来自图表题

| 分组（题数） | human 召回率 | utility τ=0.1 召回率 | utility − human 的 Evidence-F1 [95% 区间] |
|---|---:|---:|---|
| 只有正文证据（841） | 70.05 | 69.12 | −0.69 [−1.50, 0.17] |
| 引用了图表（164） | 52.10 | 40.45 | **−7.46 [−10.52, −4.62]** |
| 证据只有图表标题（66） | 46.46 | 25.76 | — |

τ=0.3 和 τ=1.0 的规律一样，只是正文题上的差距稍大，分别是 −1.38 和 −2.22，区间都不含 0。k=1 和 k=5 的结论也相同：τ=0.1 在正文题上和 human 的差距是 −0.51 和 −0.44，区间都含 0；在图表题上是 −5.49 和 −5.43。

## 结论

1. **utility selector 和 human selector 选的段落大部分相同。** 前 3 段平均重合 2.4 段，78% 的题首段一致。BM25 和 human 只重合 1 段。两种监督方式学出来的东西很接近。
2. **在只有正文证据的题上，utility（τ=0.1）和 human 打平。** 在 k=1、3、5 下，区间都包含 0。
3. **整体差距几乎全部来自图表题。**
   - utility 很少选图表标题：选中的段落里只有 3–4% 是标题，human 是 9%；在引用图表的题上，human 是 21%，utility 只有 5–7%。
   - 原因说得通：utility 衡量的是"加上这一段，生成器是否更容易说出答案"。而 QASPER 只给了表格标题，没有表格里的数字，标题本身帮不了生成器。
   - 所以这一块不是 utility 学坏了，而是 utility 在如实反映"标题对答题没用"。至于它对 Answer-F1 有没有影响，要等 Lanfang 的结果。
4. **温度越低，越接近 human。** τ=0.1 > 0.3 > 1.0。温度越低，训练目标越集中在少数几段上。这只是证据指标上的结果，Answer-F1 的排序可能不同。
5. **utility 更偏向论文后 1/3 的段落。** 选中的段落里，utility 有 38% 在后 1/3，human 是 33%。
6. **其他按答案类型看的结果：**
   - abstractive 题上 utility 的召回率低一些（57 对 64），这部分以后用 RQ3 人工看几道题；
   - 无法回答的题上 utility 略高（48 对 45），但只有 95 题。

## 对 OCR（Plan A）的含义

midway 的承诺是："If the gap remains for the utility selector, we will add OCR text of table images to the pool."

- 从证据指标看，差距不但在，还集中在图表题上。
- 但根本原因是候选池里没有表格内容。full16k 能看到所有标题，Answer-F1 照样下降。
- OCR 要重建候选池，并重跑 human selector、utility 打分和 QLoRA。

建议：不做 OCR，写进局限和 future work。等 utility 的 Answer-F1 出来，再看这 164 道图表题上 human 和 utility 的 Answer-F1 差多少：
- 如果差不多：说明 human 多选中的那些标题对生成器本来就没用。
- 如果 utility 明显更差：说明 utility 在只有标题的候选上信号太弱。

## Answer-F1 出来后要做的

```bash
python code/analysis_selectors.py --k 3 \
  --sel human=outputs/selectors/human/selections_human_dev.jsonl \
  --sel bm25=<bm25 selections> \
  --sel utility_tau0.1=<tau0p1 selections> --sel utility_tau0.3=<...> --sel utility_tau1.0=<...> \
  --answers human=outputs/c/qlora-dev/human/scores_human_dev.jsonl \
  --answers bm25=outputs/c/qlora-dev/bm25/scores_bm25_dev.jsonl \
  --answers utility_tau0.1=<C 的 scores 文件> ... \
  --out outputs/analysis/selectors_k3.json
```

- 加上 `--answers` 之后，每个分组都会多一列 Answer-F1，并且自动算出 utility − human 的 Answer-F1 bootstrap 区间。
- k=1 和 k=5 只有等 Lanfang 跑出对应 k 的 Answer-F1 之后才能加 `--answers`。现在那两个文件只有证据指标。
- **RQ3 挑题：** 在 `selectors_k3.per_question.csv` 里筛出 utility 那几行，按 `overlap` 从小到大排。以 τ=0.1 为例，8 道完全不重合，66 道只重合 1 段，加起来 74 道，足够挑出 50 道。τ=1.0 是 13 道和 115 道。等 Answer-F1 出来后，再加上两个 selector 的 Answer-F1 差值一起排。
