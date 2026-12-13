# Golden-evidence FActScore

Evaluate all **500 official unlabeled topics**, in order, with no exposure-frequency filter. Generation uses a common Wikipedia evidence prefix and the completion `<topic> is`. Scoring uses the **full original article**, OpenFActScore OLMo AFG + Gemma AFV + NPM, gamma 10 and generic abstention. This is evidence-conditioned biography completion, not the original closed-book biography benchmark.

Use the repository's Conda evaluation environment for generation/extraction (including FlashAttention, vLLM and the method-specific dependencies). Scoring can use a separate Conda environment:

```bash
python experiments/factscore/setup_scorer.py --directory /path/to/OpenFActScore
conda create -p /path/to/work/envs/fcp-factscore python=3.11 -y
conda activate /path/to/work/envs/fcp-factscore
python -m pip install /path/to/OpenFActScore openai gdown accelerate
python -m spacy download en_core_web_sm
python -m nltk.downloader -d /path/to/nltk_data punkt punkt_tab
export NLTK_DATA=/path/to/nltk_data
cp experiments/factscore/config.example.json /path/to/config.json
# Set absolute local model, asset, output and dependency paths.
python experiments/factscore/run.py --config /path/to/config.json --stage assets
python experiments/factscore/run.py --config /path/to/config.json --stage pin
```

`assets` downloads the original data/demo archives, Wikipedia snapshot and pinned scorer models; Gemma requires authorized Hugging Face access. `pin` records source, models, tokenizers and resource hashes. Keep assets/config/source immutable afterward. Large models, data, scorer checkout and outputs belong outside this repository.

Run preparation in the generation environment, each stage in a separate process:

```bash
python experiments/factscore/run.py --config /path/to/config.json --stage evidence
python experiments/factscore/run.py --config /path/to/config.json --stage extract
python experiments/factscore/run.py --config /path/to/config.json --stage anonymize
python experiments/factscore/run.py --config /path/to/config.json --stage generate --model fcp
# Switch to the scoring environment for these two stages.
python experiments/factscore/run.py --config /path/to/config.json --stage score-smoke --model fcp
python experiments/factscore/run.py --config /path/to/config.json --stage score --model fcp
python experiments/factscore/run.py --config /path/to/config.json --stage report
```

Repeat generation/scoring for each configured model. `anonymize` uses the shared Flair preparation only when KLLM is configured. With `prepared_inputs` set to an existing prepared run, use `--stage import-inputs` instead of the three preparation stages; the four input artifacts are hashed at `pin`. Use this option for matched comparisons with existing experiments. For fresh cross-architecture preparation, list **all comparison tokenizers** in `evidence_tokenizers`, even if only a subset of models is evaluated in this run.

- **Inputs:** Vanilla receives raw evidence + completion; FCP receives related triples + completion (shared empty/overflow raw-evidence fallback); KLLM receives anonymized evidence/completion and restores names; Co-LMLM uses the shared evidence-conditioned retriever with an isolated per-topic index. The evidence prefix is at most 3072 tokens under every selected tokenizer and span annotator; every truncation is recorded. The single missing ambiguous title, Francisco Urroz, retains both explicitly named same-snapshot articles.
- **Decoding:** 128 new tokens, greedy BF16 with KV cache, repetition penalty 1.1, batch 16, seed 42. FCP/native inputs fit an 8192-token window. Co-LMLM retains its existing 4096 total-token retrieval limit and 128 visible-token budget. Separate real generation and scoring GPU smoke gates are mandatory. Scorer smoke uses gold text in its own cache and is excluded from reported scores.
- **Random-triple ablation:** `config.random.example.json` contains exactly two existing **2B** checkpoints: standard FCP related triples + completion, and random-triple **random ChatML + raw evidence + completion**. No empty-ChatML arm or training is included. Supply the trusted training `donors.pkl` list of `(document_id, triple_token_ids)` using the native SmolLM FCP tokenizer. Individual triples are sampled with replacement at seed 42, with a final clipped triple to match the raw evidence's token count; actual token IDs and donor traces are saved. This matches the recent evaluation sampling policy, not a promise that the standard related-triple prompt has the same token count.
- **Scorer:** `scorer.lock.json` pins OpenFActScore commit `35c08f1f6137726986da71f151f001366ca683db` and every executed scorer file. `scorer.patch` preserves the evaluated local NPM/retriever paths and empty lexical-batch handling; the scoring algorithm otherwise stays upstream. Model revisions are in both example configs. Disable TorchDynamo for Gemma scoring (`TORCHDYNAMO_DISABLE=1`, set by the runner). The `extract` stage explicitly sets `TORCHDYNAMO_DISABLE=0` before loading vLLM so its compilation initialization works, including when the parent environment disables Dynamo.

Outputs include evidence/truncation receipts, exact generation inputs, GPU smoke receipts, resumable chunks, all 500 predictions/atomic-fact decisions, `SUMMARY.json` and `scores.csv`. Missing or all-abstention scores remain incomplete/null, never fabricated zeroes. Existing submitted cluster snapshots and their results are not changed by this publication; GPU validation of a new portable run occurs when it executes.

For Co-LMLM without RAG, set `"retrieval_only": true` on that model entry and use a distinct model name. Evidence still builds each topic's retrieval index; generation starts with the completion alone. The default retains evidence in both the prompt and index. Factoid QA exposes the same option as `inference.py --colmlm-retrieval-only`.

For the four matched-evidence arms, use `config.matched.example.json`: Vanilla/FCP each with `input_mode: raw` and `input_mode: guided_triples`. Set `extraction_mode: query_guided`. The shared public extractor uses `<topic> is` as its cue and extracts once for both models. Vanilla removes triple markers and relation underscores; FCP preserves markers and uses its native reconstruction ChatML for both representations. Empty triples stay empty; overflow fails instead of switching evidence. Decoding and scoring are unchanged.

```bash
python experiments/factscore/run.py --config matched.json --stage pin
# With prepared_inputs, reuse only raw evidence; otherwise use --stage evidence.
python experiments/factscore/run.py --config matched.json --stage import-inputs
python experiments/factscore/run.py --config matched.json --stage extract
python experiments/factscore/run.py --config matched.json --stage anonymize
# Repeat generate, score-smoke and score for the four configured names, then report.
```
