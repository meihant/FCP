# Human evaluation

60 documents, 1,684 positive reference triples. Run from the repository root.

```bash
conda create -p /path/to/envs/fcp-human python=3.11 -y
conda activate /path/to/envs/fcp-human
pip install -r archive/triple_quality_eval/human_eval/requirements.txt
export WORK_ROOT=/path/to/work/human-eval
python -m archive.triple_quality_eval.human_eval.prepare_run --output "$WORK_ROOT"
python -m archive.triple_quality_eval.human_eval.all_models_vllm_extract --mode local --input_dir "$WORK_ROOT/texts" --output_dir "$WORK_ROOT/predictions" --models Qwen/Qwen3-8B
python -m archive.triple_quality_eval.human_eval.evaluate_gold1684 --run-dir "$WORK_ROOT" --method edit
```
