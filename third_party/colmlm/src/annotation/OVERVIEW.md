# Data Annotation Overview

Task: create a pretraining dataset with annotated facts.

Steps:

1. Create a prompt for Gemini, whose outputs are the ground truth annotations.
2. Use the prompt to generate annotations for an initial seed dataset.
3. Train an annotator on the seed dataset.
4. Use the annotator to generate annotations for the full dataset.

# Annotator Types

1. **gemini** - only used for creating the seed dataset.
2. **MLM** (masked language model) - BERT-style model that only predicts `<FACT>` and `</FACT>` tokens, annotating
   factual spans without generating questions.
3. **question hybrid** - MLM generates spans, then the question generator prefills the context KV cache. For each fact, a
   prompt is built and the question is generated using the cached context.

# Running Annotators

Running annotators is under the `annotate` directory.

- **Gemini**: Gemini API with multiple threads.
- **MLM**: Regular model inference (single forward pass).
- **Question hybrid**: MLM forward pass, prefill context KV cache, build per-fact prompts, generate questions using
  cached context.

# Training

Training annotators is under the `training` directory.

# Evaluation

Annotation quality is evaluated against ground truth annotations. Metrics are in the `annotation_metrics` file. The main
function is `create_annotation_report`.
