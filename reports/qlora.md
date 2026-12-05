# QLoRA 训练与 utility 复现

基座为 Qwen/Qwen2.5-7B-Instruct，revision 为 a09a35458c702b33eeacc393d103063234e8bc28。训练数据包含 2,593 条 4k 前缀样本和 1,857 条抽取或生成型金证据样本。只对答案 token 计算损失。

在已有 CUDA PyTorch 环境中，从 lanf 仓库根目录运行以下命令可在新目录复现训练。模型需已缓存，输入为 data/processed 下的训练题与候选段。

~~~bash
python -m pip install -r code/requirements_c.txt -r code/requirements_qlora.txt
python code/c_qlora_sft.py --local-files-only --out-dir outputs/c/qlora-reproduction
~~~

使用 4-bit NF4、LoRA rank 16、alpha 32、8-bit AdamW、学习率 0.0001、梯度累积 8 和 seed 42。正式训练共 557 次优化更新。训练时的证据预算为 4,096 token，总序列上限为 5,120。[训练脚本](../code/c_qlora_sft.py) · [实际训练记录](../outputs/c/qlora-train-3/manifest.json)

生成与 utility 打分均加载 BF16 基座与[同一适配器](../outputs/c/qlora-train-3/adapter)，共享 c-draft-v1 提示。基座 revision、适配器各文件及提示词 SHA-256 见[冻结配置](../test_freeze/freeze_protocol_test.json)。生成采用贪心解码，最多 128 个新 token。

B 在训练集上逐段计算参考答案的平均对数似然增益，再用 τ=1.0、0.3、0.1 将同一组分数转成目标分布，训练三个 selector。实际 BF16 打分实现和使用方法见 [B 的打分代码](https://github.com/RodyXie/generative-ai-project/blob/dbc4d0ccde3018169224c3c5a4ba5ef3a51bd934/code/provenance/score_utility_bf16_checked.py) 和 [utility 复现说明](https://github.com/RodyXie/generative-ai-project/blob/dbc4d0ccde3018169224c3c5a4ba5ef3a51bd934/UTILITY_HANDOFF.md)。C 从每题排名取前三段，按原文顺序拼接，图表标题放在正文段落之后。三个温度的 dev 比较见[结果汇总](results.md)，held-out test 使用 τ=0.1。
