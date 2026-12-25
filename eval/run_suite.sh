#!/usr/bin/env bash
# Experiment presets only. Every run uses the same data, decoding and scoring entrypoint.
set -eo pipefail
cd "$(dirname "$0")/.."
suite=${1:?Choose shell, bm25, factscore, retrieval, matched, compute or prefix}
shift
work=${FCP_WORK_DIR:-${DIR:?Set FCP_WORK_DIR to the local evaluation workspace}}
export FCP_WORK_DIR="$work"
root=$(dirname "$work")
out=${RESULTS_DIR:-"$work/results/$suite-$(date +%Y%m%d-%H%M%S)-$$"}
models="$work/models"
read -ra methods <<< "${METHODS:-vanilla kllm co-lmlm co-lmlm+rag fcp}"
read -ra tasks <<< "${DATASETS:-nq hotpotqa factscore}"
read -ra depths <<< "${DEPTHS:-5 10 15 20}"
arches=(smollm135m smollm360m smollm17b gemma1b)
wiki=${FCP_WIKI:-"$root/eval_results/wiki_retriever_compare_20261124/bm25_index"}
reranker=${FCP_RERANKER:-"$root/cache/hf_hub_cache/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5"}
extractor=${FCP_EXTRACTOR:-"$root/models/speed_golden_Qwen3-8B/b968826d9c46dd6066d109eabc6255188de91218"}
export FACTSCORE_CONFIG=${FACTSCORE_CONFIG:-"$work/configs/factscore-npm-128.json"}
export FCP_EVAL_CACHE=${FCP_EVAL_CACHE:-"$root/cache/huggingface/hub"}
export NER_MODEL=${NER_MODEL:-"$root/models/flair/ner-english-ontonotes-large/pytorch_model.bin"}
export COLMLM_ANNOTATOR_MODEL=${COLMLM_ANNOTATOR_MODEL:-"$root/colmlm_20b/models/CoLMLM-Fact-Span-Annotator"}
export FCP_TRIPLE_CACHE=${FCP_TRIPLE_CACHE:-"$work/triples/completion"}

# Cache BM25 candidates once on a CPU node with Java and Pyserini. No GPU is required.
if [[ $suite == bm25 ]]; then
    export JAVA_HOME=${BM25_JAVA_HOME:-"$root/envs/sealqa_dpr_jre11"}
    export PATH="$JAVA_HOME/bin:$PATH"
    export HF_HUB_OFFLINE=1
    exec apptainer exec --bind /cluster:/cluster "${BM25_IMAGE:?Set BM25_IMAGE}" \
        "$root/envs/sealqa_dpr_py312/bin/python" -B eval/generation.py \
        --dataset "${tasks[@]}" --evidence retrieval --wiki "$wiki" --retrieve-only "$@"
fi

# Keep the cluster-specific packages in their own worker processes.
flair="$root/experiments/inference_cost360m_b1_20261130/flair_recovery/packages"
overlay="$root/envs/kllm_speed_complete_20261203"
if [[ -d $flair && -f $overlay/flair_transformer.py ]]; then
    export FCP_NER_PACKAGES="$overlay/packages:$flair"
    export FLAIR_CACHE_ROOT="$root/cache/flair"
fi

if [[ $suite == shell ]]; then
    # Bind the existing compatibility patch without modifying the Flair installation.
    if [[ -n ${FCP_NER_PACKAGES:-} ]]; then
        patch="$overlay/flair_transformer.py:$flair/flair/embeddings/transformer.py:ro"
        export APPTAINER_BINDPATH="${APPTAINER_BINDPATH:+$APPTAINER_BINDPATH,}$patch"
    fi
    exec bash "$work/envs/fcp_inference_py312/shell.sh"
fi

extra=("$@")
run() {
    local label=$1
    shift
    python eval/generation.py --out "$out/$label" "$@" "${extra[@]}"
}
common=(--architecture smollm360m --dataset "${tasks[@]}")
case "$suite" in
    factscore)
        for method in "${methods[@]}"; do
            run "$method" --method "$method" --checkpoint "$models" --dataset factscore --architecture "${arches[@]}"
        done ;;
    retrieval)
        for k in "${depths[@]}"; do
            for method in "${methods[@]}"; do
                run "top$k/$method" "${common[@]}" --method "$method" --checkpoint "$models" \
                    --evidence retrieval --wiki "$wiki" --reranker "$reranker" --retrieval-top-k "$k" \
                    --extractor "$extractor" --triple-cache "$work/triples/retrieval/top$k"
            done
        done ;;
    matched)
        for format in raw triples; do
            for method in vanilla fcp; do
                run "$format/$method" "${common[@]}" --method "$method" --checkpoint "$models" --input-format "$format"
            done
        done ;;
    compute)
        checkpoint=${VANILLA_COMPUTE:-"$root/training_runs/matched_flops_8k_repair_20261212/model"}
        run vanilla "${common[@]}" --method vanilla --checkpoint "$checkpoint" ;;
    prefix)
        checkpoint=${RANDOM_FCP:-"$root/ckpt/random_triples_8k_2b_20261210_v2/random_triples/fcp/checkpoint-2B"}
        pool=${FCP_DONOR_POOL:-"$root/training_runs/random_triples_8k_2b_20261210_v2/pool/donors.pkl"}
        run fcp "${common[@]}" --method fcp --checkpoint "$checkpoint" --input-format random-triples --donor-pool "$pool" ;;
    *) echo 'Choose shell, bm25, factscore, retrieval, matched, compute or prefix.' >&2; exit 2 ;;
esac
