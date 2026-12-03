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
- MRPC/CoLA (GLUE), PAWS, and BLiMP are downloaded from their upstream dataset distributions by the linguistic evaluation code.
- [OpenFActScore](https://github.com/lflage/OpenFActScore) and [FActScore](https://github.com/shmsw25/FActScore): the vendored experiment snapshot retains its upstream MIT notice in `evaluation/parametric_knowledge_probing/factscore/vendor/LICENSE`. Release changes add documentation, resolve the stopword file relative to the module, fix an undefined variable in the Llama output-cleaning branch, and normalize a private quantization helper name to ASCII.
- Extractor and judge repositories are listed in `triple_quality_human_verification/data/manifest.json`; retain the individual checkpoint terms and gated-access requirements.

The human annotations are final research decisions over the included source
passages. The original web passages remain third-party content and are not
relicensed by the code license. No annotator identities or individual
annotator files are distributed.

ACL's [formatting and supplementary-material guidance](https://github.com/acl-org/acl-style-files/blob/master/formatting.md)
requires review supplementary material to follow the paper's anonymity guidance
and calls for appropriate software/data licensing. [Anonymous GitHub](https://anonymous.4open.science/)
provides a read-only review mirror. Repository preparation alone cannot establish
compliance with an unspecified conference year, submission round, or manuscript.

The matched 8k training runtime vendors the supplied Co-LMLM research source
snapshot under `_training/vendor/colmlm/`; its original README and package metadata
are retained. This dependency supplies the shared trainer/collator and native
Co-LMLM contrastive objective. It contains no model weights or training datasets.
