# Third-party resources

Public upstream attribution is retained; these names are not this submission's
author metadata. The root MIT license covers original release code and does not
relicense external model weights, benchmark data, or source passages.

- [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M): base architecture and tokenizer; see the relevant checkpoint's license.
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B): triple extraction; model terms remain upstream.
- [LAMA/T-REx](https://github.com/facebookresearch/LAMA), [BEAR](https://huggingface.co/datasets/lm-pub-quiz/BEAR), and [MyriadLAMA](https://huggingface.co/datasets/iszhaoxin/MyriadLAMA): probing sources.
- [ROME](https://github.com/kmeng01/rome): CounterFact and ZsRE source files.
- [NQ-Swap](https://huggingface.co/datasets/younanna/NQ-Swap) and [Faithfulness-QA](https://github.com/qzhangFDU/faithfulness-qa-dataset): counterfactual-context benchmarks.
- [KILT](https://huggingface.co/datasets/facebook/kilt_tasks), [SQuAD](https://huggingface.co/datasets/rajpurkar/squad), and [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa): QA source data and evidence.
- [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop), and [BaRDa](https://huggingface.co/datasets/tasksource/BarDA): reasoning benchmarks.
- [OpenFActScore](https://github.com/lflage/OpenFActScore) and [FActScore](https://github.com/shmsw25/FActScore) supply the external scorer. See the [pinned source](../experiments/factscore/scorer.lock.json) and [upstream MIT license](https://github.com/lflage/OpenFActScore/blob/35c08f1f6137726986da71f151f001366ca683db/LICENSE).
- Extractor and judge repositories are listed in `archive/triple_quality_eval/human_eval/data/manifest.json`; retain the individual checkpoint terms and gated-access requirements.

The human annotations are final research decisions over the included source
passages. The original web passages remain third-party content and are not
relicensed by the code license. No annotator identities or individual
annotator files are distributed.

The shared baseline trainer uses [Co-LMLM](https://github.com/lil-lab/Co-LMLM) at commit
`5c69b338c8259bd35db6f58397406aa74e0beba1` as an external dependency for its
trainer, collator and native objective. FCP pretraining uses the local backend in
`train/fcp_backend.py`.

- [RAGAS](https://github.com/explodinggradients/ragas/tree/v0.3.9): `archive/triple_quality_eval/llm_judge_eval` calls the native 0.3.9 FactualCorrectness precision and LLMContextRecall metrics; it records installed source hashes and retains upstream metric prompts and formulas.
- Local judge model identities and pinned revisions are listed in `archive/triple_quality_eval/llm_judge_eval/judges.json`: [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) and [GLM-5-FP8](https://huggingface.co/zai-org/GLM-5-FP8). Model weights are not included.
