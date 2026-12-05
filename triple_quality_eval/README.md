# Triple extraction quality evaluation

| Directory | Data / method | Entry guide |
|---|---|---|
| `human_eval/` | Original 60-document human consensus, 18 extractor models, fuzzy/LLM comparison to gold triples | [Human evaluation](human_eval/README.md) |
| `llm_judge_eval/` | DeepSeek-V4-Pro and GLM-5-FP8 with RAGAS fact precision and context recall | [LLM judge evaluation](llm_judge_eval/README.md) |

`human_eval/` is the former `triple_quality_human_verification/`, including its
original annotation data. Its new module prefix is `triple_quality_eval.human_eval`.
The data and consensus protocol remain unchanged.

`llm_judge_eval/` retains only **FactualCorrectness (precision)** and
**LLMContextRecall (recall)**. It supports new scoring and inference-free replay
of the recent 6,000-passage DeepSeek/GLM runs, including the context-recall JSON
parser repair. Faithfulness and FactualCorrectness's old recall output are not
reported. Human and LLM-judge scores use different reference units and should
not be treated as the same metric.

Corpus construction lives separately in
[`triples_extraction_pipeline/`](../triples_extraction_pipeline/README.md).
