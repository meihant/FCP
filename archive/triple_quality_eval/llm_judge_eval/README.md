# LLM judge evaluation

DeepSeek-V4-Pro / GLM5, RAGAS 0.3.9:

| Metric | RAGAS |
|---|---|
| Fact precision | `FactualCorrectness(mode="precision", atomicity="high", coverage="high")` |
| Fact recall | `LLMContextRecall` |

```bash
conda create -p /path/to/envs/fcp-ragas python=3.11 -y
conda activate /path/to/envs/fcp-ragas
pip install -r archive/triple_quality_eval/llm_judge_eval/requirements.txt
export WORK_ROOT=/path/to/work/judge-eval
python -m archive.triple_quality_eval.llm_judge_eval.prepare_sample --input sample.jsonl --output-dir "$WORK_ROOT/input"
python -m archive.triple_quality_eval.llm_judge_eval.run_judges --sample-dir "$WORK_ROOT/input" --judge deepseek_v4_pro --base-url http://localhost:18080/v1 --output-dir "$WORK_ROOT/deepseek"
python -m archive.triple_quality_eval.llm_judge_eval.run_judges --sample-dir "$WORK_ROOT/input" --judge glm5 --base-url http://localhost:18081/v1 --output-dir "$WORK_ROOT/glm5"
```

Input: `facts`, `text`. Start matching judge servers first; model versions are in `judges.json`.
Results: `summary.json`. Saved-output replay: `python -m archive.triple_quality_eval.llm_judge_eval.replay_saved --help`.
