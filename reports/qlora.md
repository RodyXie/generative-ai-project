# QLoRA training and utility reproduction

The base model is Qwen/Qwen2.5-7B-Instruct at revision a09a35458c702b33eeacc393d103063234e8bc28. Training data has 2,593 examples with a 4k text prefix and 1,857 examples with extractive or abstractive gold evidence. Loss is computed on answer tokens only.

In an existing CUDA PyTorch environment, run the following from the repository root to reproduce training into a new directory. The model must already be cached; inputs are the training questions and candidate passages under data/processed.

~~~bash
python -m pip install -r code/requirements_c.txt -r code/requirements_qlora.txt
python code/c_qlora_sft.py --local-files-only --out-dir outputs/c/qlora-reproduction
~~~

Settings: 4-bit NF4, LoRA rank 16, alpha 32, 8-bit AdamW, learning rate 0.0001, gradient accumulation 8, seed 42. The final run took 557 optimizer steps. The evidence budget during training is 4,096 tokens and the total sequence cap is 5,120. [Training script](../code/c_qlora_sft.py) · [Actual training record](../outputs/c/qlora-train-3/manifest.json)

Generation and utility scoring both load the BF16 base model with [the same adapter](../outputs/c/qlora-train-3/adapter) and share the c-draft-v1 prompt. SHA-256 hashes of the base revision, each adapter file and the prompt are in the [frozen configuration](../test_freeze/freeze_protocol_test.json). Generation is greedy with at most 128 new tokens.

Rody computed, for each training paragraph, the gain in mean log-likelihood of the reference answer, then turned the same scores into target distributions with τ=1.0, 0.3 and 0.1 and trained three selectors. The executed BF16 scoring code and usage are in [the scoring code](https://github.com/RodyXie/generative-ai-project/blob/main/code/provenance/score_utility_bf16_checked.py) and the [utility handoff notes](https://github.com/RodyXie/generative-ai-project/blob/main/UTILITY_HANDOFF.md). The generator takes the top three passages of each ranking, in document order, with figure and table captions after body paragraphs. The dev comparison of the three temperatures is in [the results summary](results.md); the held-out test used τ=0.1.
