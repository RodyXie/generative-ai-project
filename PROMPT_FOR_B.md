# 给 B 的 prompt 交接草稿（未冻结，未发送）

当前版本：`c-draft-v1`，实现在 `code/c_prompt.py`。
是否微调、最终 checkpoint、dtype、模型 revision 都尚待 GPU smoke 后确定，最晚 11/23 冻结。
不要将当前草稿用于正式全量 utility 计算后再更换模板。

```python
from c_prompt import messages_for, SYSTEM_PROMPT, USER_TEMPLATE, PROMPT_SHA256
from common import candidate_text

single_paragraph_messages = messages_for(question, candidate_text(candidate))
no_evidence_messages = messages_for(question, '')
```

用同一个 Qwen tokenizer 的 `apply_chat_template(..., add_generation_prompt=True)`。
两种 utility 条件只替换 evidence，不改变系统指令和问题模板。C 的全部生成条件也共用该函数。

Utility 计算需要 teacher-forced 答案 token log probability，不能用生成结果 F1 代替。
只计算答案 token 的 log probability，正确屏蔽 prompt/padding，并统一答案 token 长度口径；
拼接答案后应检查 token 边界。具体 utility 实现和验证由 B 负责。

冻结时需要一起记录：
- 模型 ID、immutable revision；若有微调，另给 adapter/checkpoint 路径和校验信息。
- tokenizer revision、chat template、dtype。
- `PROMPT_SHA256` 与答案 token 计分边界约定。
- C 使用的证据拼接函数和文档顺序规则。

当前 C 的后处理只把完整短答案规范化为 Yes / No / Unanswerable，保留其他答案原文。
utility 参考答案采用 A 提供的官方格式答案，不对其做这种生成后处理。

## 本轮新增的 baseline 候选配置

`configs/c_baseline_draft.json` 已固定一个待 GPU pilot 验证的 7B 模型提交、prompt 哈希和生成参数。
当前仍不是正式冻结通知。请在 C 完成真实 GPU/output pilot 后，再共同确认用于全量 utility 的版本。
C 的新运行日志还记录 tokenizer/backend 与 chat template 哈希、精度和软件环境；这些也属于交接内容。
