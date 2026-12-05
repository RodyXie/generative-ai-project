# 24道触顶题：证据对照核查

核查者：Codex助手。此次对照了问题、实际生成回答、所有reference与当时提供给模型的文本。没有重新运行模型、修改gold、改分或删除题目。未查看原始图表图像/PDF，因此对不可见内容不作确定裁决。

## 核查结果

- 关键内容缺失：5题。
- 核心已答到，补充内容被截断：8题。
- 内容偏离或有错误：6题。
- 参考或输入限制，需谨慎判定：5题。

上述是本次助手核查的主类别，每题仍可能同时存在多种问题；不是新的benchmark正确率。原始官方分数保持不变。

最值得注意的修正：第9和18题的数值在实际输入中有依据；第15题的公交车例句也有依据，问题在于解释方向；第11题的模型前两步与输入相符，而reference摘自另一步骤，不能简单按低F1判全错。

## 逐题记录

### 1. What they use in their propsoed framework?

- 题号：`d3aa0449708cc861a51551b128d73e11d62207d2`；论文：`1704.06194`。
- 判断：**关键内容缺失**；把握程度：高。
- 依据：正文明确列出拆分relation name、词级/关系级表示、BiLSTM和residual learning；模型涉及后三点，但没有清楚覆盖第一点，重排序的第四项又中断。
- 建议：精简为几个方法名称即可；不要把长解释当作完整覆盖。
- 原始官方Answer F1：0.3898；16k输入截断：否。

### 2. What is the architecture of the span detector?

- 题号：`a5e49cdb91d9fd0ca625cc1ede236d3d4672403c`；论文：`1809.09194`。
- 判断：**核心已答到，补充内容被截断**；把握程度：高（核心）；公式不确定。
- 依据：模型第一句multi-turn answer module与可见正文一致；后续具体公式在输入中只有INLINEFORM/DISPLAYFORM占位符，不能从这些文本验证。另一reference为Unanswerable。
- 建议：保留核心回答正确这一判断，另标公式补全不可验证、标注有分歧。
- 原始官方Answer F1：0.1818；16k输入截断：否。

### 3. What are the baseline methods?

- 题号：`5b7a4994bfdbf8882f391adf1cd2218dbc2255a0`；论文：`1809.00530`。
- 判断：**关键内容缺失**；把握程度：高。
- 依据：正文和reference共有六个baseline；模型只展开Naive、mSDA、NaiveNN、AuxNN，缺ADAN和MMD，且第四项句子未完成。
- 建议：列表截断的明确案例；可用方法名称短列表展示。
- 原始官方Answer F1：0.4000；16k输入截断：否。

### 4. What are the source and target domains?

- 题号：`9176d2ba1c638cdec334971c4c7f1bb959495a8e`；论文：`1809.00530`。
- 判断：**内容偏离或有错误**；把握程度：高。
- 依据：输入明确写set 1 of the source domain用于带标签训练；模型却说set 1 of the target domain用于训练，又没有列出问题所需领域名称。
- 建议：既有源/目标混淆，也有答题粒度偏离；只加token不能保证修复。
- 原始官方Answer F1：0.2857；16k输入截断：否。

### 5. What is masked document generation?

- 题号：`193ee49ae0f8827a6e67388a10da59e137e7769f`；论文：`2004.01853`。
- 判断：**核心已答到，补充内容被截断**；把握程度：高。
- 依据：第一句恢复masked document的定义符合可见正文；后续符号和训练细节扩写到半句。
- 建议：核心定义已具备，主要是冗长与词级F1稀释，不是整题没有答出。
- 原始官方Answer F1：0.1237；16k输入截断：否。

### 6. What are the 18 propaganda techniques?

- 题号：`6bfba3ddca5101ed15256fca75fcdc95a53cece7`；论文：`1910.09982`。
- 判断：**关键内容缺失**；把握程度：高。
- 依据：模型列出1–16项；可见正文明确有17 Obfuscation/intentional vagueness/confusion和18 Straw man。
- 建议：缺两项，是真实的列表覆盖不足；F1较高也不代表列表完整。
- 原始官方Answer F1：0.9091；16k输入截断：否。

### 7. How does proposed qualitative annotation schema looks like?

- 题号：`005cca3c8ab6c3a166e315547a2259020f318ffb`；论文：`2003.04642`。
- 判断：**参考或输入限制，需谨慎判定**；把握程度：中。
- 依据：正文确实描述linguistic complexity、required reasoning/background knowledge和factual correctness这些schema维度；reference仅指FIGREF10，图像本体未输入，只有caption。
- 建议：模型相关但展开不完整；无法只凭F1=0认定内容完全错误，也不能验证完整图中层级。
- 原始官方Answer F1：0.0000；16k输入截断：否。

### 8. what are the baseline systems?

- 题号：`642e8cf1d39faa1cd985d16750cdc6696c52db2f`；论文：`1606.02891`。
- 判断：**核心已答到，补充内容被截断**；把握程度：高。
- 依据：模型首句attentional encoder-decoder networks和dl4mt-tutorial与输入一致；之后大量训练参数不是问题要求的简短名称。
- 建议：核心已答到，过度解释拉低词级F1；不是全部内容错误。
- 原始官方Answer F1：0.0714；16k输入截断：否。

### 9. What is the language model combination technique used in the paper?

- 题号：`fe1dcd6ef1f8618bbceee418f07cafe63a8efe08`；论文：`1910.05603`。
- 判断：**核心已答到，补充内容被截断**；把握程度：高。
- 依据：decoding lattice level的组合技术与输入一致；0.6:0.4和0.7:0.3权重也在可见正文中，不是无依据数字。最后一句被截断。
- 建议：保留技术识别正确的判断，标记不必要扩写；修正此前权重尚待确认的备注。
- 原始官方Answer F1：0.1538；16k输入截断：否。

### 10. How are the siamese networks trained?

- 题号：`2e89ebd2e4008c67bb2413699589ee55f59c4f36`；论文：`1908.10084`。
- 判断：**参考或输入限制，需谨慎判定**；把握程度：中。
- 依据：reference同时有Unanswerable和训练方法描述；输入包括classification、regression、triplet等目标，模型只展开triplet且公式中断。
- 建议：标注分歧与方法覆盖不足同时存在；不能只按某条reference作二元正确判定。
- 原始官方Answer F1：0.1860；16k输入截断：否。

### 11. How is the keyword specific expectation elicited from the crowd?

- 题号：`43f074bacabd0a355b4e0f91a1afd538c0a6244f`；论文：`1912.00667`。
- 判断：**参考或输入限制，需谨慎判定**；把握程度：高（对应关系）。
- 依据：模型提到crowd将micropost分为event/non-event，再把标签交给probabilistic model进行expectation inference；这与实际输入中的两个步骤一致。reference却摘自后续keyword discovery步骤。
- 建议：模型前两步有证据支持；reference/question可能错位。保持官方分数，不改gold；若作语义裁决需成员确认。
- 原始官方Answer F1：0.2308；16k输入截断：否。

### 12. What features are used to represent the salience and relative authority of entities?

- 题号：`fb1227b3681c69f60eb0539e16c5a8cd784177a7`；论文：`1703.10344`。
- 判断：**关键内容缺失**；把握程度：高。
- 依据：模型长篇描述relative entity frequency，authority在半句处停止；输入还明确列出POS、位置和中心性等特征。
- 建议：特征类别覆盖不足，不仅是句尾形式不完整。
- 原始官方Answer F1：0.3150；16k输入截断：否。

### 13. What are the distinctive characteristics of how Arabic speakers use offensive language?

- 题号：`55507f066073b29c1736b684c09c045064053ba9`；论文：`2004.02192`。
- 判断：**核心已答到，补充内容被截断**；把握程度：高。
- 依据：模型已提及reference八类offensive language特征，随后继续解释vocative particle时被截断；所举主体类别与输入相符。
- 建议：核心类别已覆盖；后续被截断不等于缺少主要答案。
- 原始官方Answer F1：0.2975；16k输入截断：否。

### 14. What are the industry classes defined in this paper?

- 题号：`cd2878c5a52542ddf080b20bec005d9a74f2d916`；论文：`1612.08205`。
- 判断：**内容偏离或有错误**；把握程度：高。
- 依据：输入明确taxonomy of fourteen industry classes，而且Education/Student是被排除的广泛类别；模型却列出超过23项并含Education。完整分类表内容仅以caption提供。
- 建议：存在可证实的数量/类别冲突，另有表格不可见限制；不能靠继续列表解决。
- 原始官方Answer F1：0.1795；16k输入截断：否。

### 15. What examples of the difficulties presented by the context-dependent nature of online aggression do they authors give?

- 题号：`4907096cf16d506937e592c50ae63b642da49052`；论文：`1808.10245`。
- 判断：**内容偏离或有错误**；把握程度：中高。
- 依据：两条公交车例句确实在模型输入中，不能标成编造。原文解释第二条因粗俗语言被标abusive、第一条提供上下文；模型进一步声称第二条使第一条变abusive，输入不支持这个方向。reference又只给总体困难描述。
- 建议：例句有据、解释不准确，兼有reference粒度偏差；保留原评分并说明这两层问题。
- 原始官方Answer F1：0.0971；16k输入截断：否。

### 16. What evidence do the authors present that the model can capture some biases in data annotation and collection?

- 题号：`893ec40b678a72760b6802f6abf73b8f487ae639`；论文：`1910.12574`。
- 判断：**内容偏离或有错误**；把握程度：中高。
- 依据：模型主要概述mislabel和采样bias；reference/可见证据更具体地指tweets 3/4/9中模型能区分neither和implicit hatred。模型没有清楚点出该直接证据。
- 建议：表述相关但未答中具体证据；输出虽触顶却已用句号收尾，不能仅凭触顶推断语句残缺。
- 原始官方Answer F1：0.1034；16k输入截断：否。

### 17. What argumentation phenomena encounter in actual data are now accounted for by this work?

- 题号：`206739417251064b910ae9e5ff096e867ee10fb8`；论文：`1601.02403`。
- 判断：**参考或输入限制，需谨慎判定**；把握程度：中。
- 依据：唯一reference是Unanswerable，模型给论证现象长列表。论文前缀有多个相关现象，但本题输入被16k截断，而且问题措辞now accounted本身不够清楚。
- 建议：按官方规则仍是拒答错误；不能仅凭该reference证明列表每项都假。需要完整论文/问题解释才能作独立语义裁决。
- 原始官方Answer F1：0.0000；16k输入截断：是。

### 18. What challenges do different registers and domains pose to this task?

- 题号：`d6401cece55a14d2a35ba797a0878dfe2deabedc`；论文：`1601.02403`。
- 判断：**核心已答到，补充内容被截断**；把握程度：中高。
- 依据：模型所举不同register的0.60/0.09和topic的0.68/0.44确实在可见输入中。它具体说明跨register/topic变化，但没有直接用reference的linguistic variability概括，且末尾中断。
- 建议：内容有证据，不宜标成数字幻觉；属于具体展开与简短gold粒度不匹配。
- 原始官方Answer F1：0.0000；16k输入截断：是。

### 19. How are the supervised scores of the words calculated?

- 题号：`3355918bbdccac644afe441f085d0ffbbad565d7`；论文：`2001.01269`。
- 判断：**参考或输入限制，需谨慎判定**；把握程度：中。
- 依据：输入给出变量定义，但原始计算式显示为DISPLAY_FORM4；模型自行写出具体分式，无法由提供文本完整验证。reference只取另一个+1/-1替代打分方案，问法可涵盖更广。
- 建议：标为公式不可验证及reference范围差异，不直接断言原论文公式一定如此或模型公式必错。
- 原始官方Answer F1：0.1026；16k输入截断：否。

### 20. What is the state of the art described in the paper?

- 题号：`dd76130ec5fac477123fe8880472d03fbafddef6`；论文：`1705.01214`。
- 判断：**内容偏离或有错误**；把握程度：中高。
- 依据：输入的state-of-the-art段明确介绍ELIZA、PARRY、A.L.I.C.E.、Cleverbot；模型却回答综述维度，没有列出参考答案中的系统名称。维度本身也来自论文。
- 建议：不是所有内容无依据，而是回答粒度与reference目标不符；输入截断不解释已可见的名称为何遗漏。
- 原始官方Answer F1：0.0000；16k输入截断：是。

### 21. what are the existing approaches?

- 题号：`9b4dc790e4ff49562992aae4fad3a38621fadd8b`；论文：`1810.12091`。
- 判断：**内容偏离或有错误**；把握程度：高。
- 依据：输入直接列出BOW-Tags、BOW-KL(Tags)、BOW-All、GloVe；模型给泛化相关工作描述，没有清楚列出这些方法名。
- 建议：相关背景不能代替问题所需现有方法列表；不是纯粹的尾部截断。
- 原始官方Answer F1：0.0000；16k输入截断：否。

### 22. How much is classification performance improved in experiments for low data regime and class-imbalance problems?

- 题号：`3415762847ed13acc3c90de60e3ef42612bc49af`；论文：`1910.12795`。
- 判断：**关键内容缺失**；把握程度：高（不平衡部分）；低数据数字不可验证。
- 依据：模型没有给低数据条件的1–2点改善；该数字依赖未提供内容的表。类别不平衡的6点、超过20点及对应比例均在可见正文，模型却在具体比率前中断。
- 建议：拆开报告：表格限制与可见信息未完整回答同时存在。
- 原始官方Answer F1：0.3761；16k输入截断：否。

### 23. How does PolyResponse architecture look like?

- 题号：`e4a315e9c190cf96493eefe04ce4ba6ae6894550`；论文：`1909.01296`。
- 判断：**核心已答到，补充内容被截断**；把握程度：高。
- 依据：输入支持文本编码、MobileNet图像编码、320→512维表示及cosine-ranking；模型抓住了这些主体结构。reference只给两项模型指代，因此词级F1很低。
- 建议：结构概述基本有据，尾部扩写被截断；不能从0.044 F1推断语义几乎全错。
- 原始官方Answer F1：0.0444；16k输入截断：否。

### 24. How does enforcing agreement between parse trees work across different languages?

- 题号：`87bc6f83f7f90df3c6c37659139b92657c3f7a38`；论文：`1603.08594`。
- 判断：**核心已答到，补充内容被截断**；把握程度：高。
- 依据：模型已表达词对齐、依存边/路径投影及dual decomposition，与可见正文核心机制一致；结束在补充算法的while从句。
- 建议：核心机制已回答，后半解释未完；保留长度上限标记即可，不判为全错。
- 原始官方Answer F1：0.4196；16k输入截断：否。

## 接下来如何使用

- 报告可写“对24道输出触顶题完成了助手辅助的证据对照核查”，不要写成已完成人类独立验收。
- 优先展示第3/6题（列表缺项）、第14题（内容冲突）、第11题（reference/question可能错位）、第23题（词级分数与语义质量有差异）。
- 不单独替换这24题的答案；如比较更长输出或更短prompt，作为新受控实验并保留原成绩。
- 不确定案例无需用户硬判，可保留为数据/证据限制，并请组员复核。
