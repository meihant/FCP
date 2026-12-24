"""Load QA or FActScore records for generation and scoring."""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.benchmark_io import (
    FIELDS, SCHEMA, TASKS, add_hub_arguments, download_benchmark_bundle,
    validate_benchmark_records,
)
# Keep the existing preprocessing CLI and imports available to callers.
from eval.benchmark_preprocessing import (
    CompletionClient, adapt_source_records, build_benchmark_dataset, build_benchmark_release,
    build_completion_rewrite_request, build_counterfact_prefix, build_preprocessing_parser,
    convert_public_record, download_dataset_sources, load_dataset_protocol,
    migrate_legacy_benchmark, parse_completion_rewrite, prepare_evidence_representations,
    preprocess_benchmarks, publish_benchmark_release, row, select_summary_prompts,
    validate_bundle, write_benchmark_bundle,
)


def load_benchmark_arguments(args, task):
    """Return the requested records and their source receipt for the given CLI options."""
    if task == 'factscore':
        from eval.factscore_eval import load_topics
        return load_topics()

    return download_benchmark_bundle(
        task, args.repo_id, args.repo_type, args.revision, args.prefix,
        cache_dir=args.cache_dir, local_files_only=args.local_files_only,
    )


def build_runtime_records(rows, version):
    """Convert published rows to runtime dictionaries using the receipt's completion version."""
    if version == 'factscore_biography_v1':
        return [dict(r) for r in rows]

    records = []
    for r in validate_benchmark_records(rows):
        records.append(dict(
            source_id=r['id'],
            context=r['evidence'],
            question=r['question'],
            completion=r['completion'],
            target=r['answer'],
            answers=[r['answer']] + r['alias'],
            required_alias_groups=r['required_alias_groups'],
            completion_version=version,
        ))
    return records


if __name__ == '__main__':
    preprocess_benchmarks()
