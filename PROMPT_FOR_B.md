# 给B的生成器交接：已完成baseline，待团队最终冻结

更新：2026-11-16。真实7B pilot、最长16k显存和四组全量dev已完成；结果见 `reports/C_BASELINE_RESULTS.md`。本文件未直接发送给B。

当前统一输入仍为 `code/c_prompt.py` 的 `c-draft-v1`：

```python
from c_prompt import messages_for, PROMPT_SHA256
from common import candidate_text
single_paragraph_messages = messages_for(question, candidate_text(candidate))
no_evidence_messages = messages_for(question, '')
```

冻结候选必须保持：

- 模型：Qwen/Qwen2.5-7B-Instruct；revision `a09a35458c702b33eeacc393d103063234e8bc28`。
- bf16；Transformers5.10.4、tokenizers0.22.2。GPU实际torch2.11.0+cu130。因安全升级，不再使用旧4.57.6。
- prompt SHA-256：`f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`。
- tokenizer/backend SHA-256：`d45a2f780107c285e830ea2645d4c7e5e1e03bb6fd975d35487f1a3b1197ad7d`；chat template SHA-256：`2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75`。

B新上传的 `score_utility.py` 已支持 `--prompt-module c_prompt`。应显式传固定 `--revision`，不要默认moving main；在本项目code可导入的环境使用统一模块。先对小样本验证边界、显存和耗时，再决定全量。

Utility用teacher-forced答案token log probability，不能用生成答案F1代替。B当前实现按答案token数归一化、空证据作baseline；只比较答案token，正确屏蔽padding并检查拼接边界。训练仅用train eligible样本；A需提供human训练targets、拆分/训练日志与checkpoint说明，以验证公平比较。

C的生成后处理只规范完整短答案Yes/No/Unanswerable，其他原文保留；utility参考答案仍采用A提供的官方答案格式，不做生成后处理。

当前生成器主实验top-3，取ranked_ids[:3]再按文档顺序排列；段落展示统一candidate_text。老师建议的k=1/3/5和组合/冗余实验尚未执行。独立段落utility忽略互补与重复，应在方法与局限中说明。

`configs/c_baseline_draft.json` 保留原运行快照，以免改变旧run hash；文件名/status不表示已经做最终团队冻结。成员C和团队确认后另定最终冻结记录，不覆盖原始配置或混入不同模型/环境的utility分数。
