"""
Output reader for large-scale annotation results.

Provides an interface to read annotations from the nested task directory structure
without needing to merge shards into a single flat directory.
"""

import json
from pathlib import Path
from typing import Any, Iterator

from loguru import logger

from annotation.annotate.sharded_cache import (
    ShardedAnnotationsOutput,
    SHARD_PREFIX,
    SHARD_EXTENSION,
    ANNOTATIONS_SUBDIR,
)


class NestedAnnotationsReader:
    """Reader for annotations spread across multiple task subdirectories.

    The expected directory structure is:
        base_dir/tasks/{task_hash_1}/output/annotations/shard_*.jsonl
        base_dir/tasks/{task_hash_2}/output/annotations/shard_*.jsonl
        ...

    This reader iterates over all task output directories and yields
    annotations from all of them, presenting a unified view.
    """

    def __init__(self, tasks_dir: Path):
        self.tasks_dir = tasks_dir

    def _get_task_output_dirs(self) -> list[Path]:
        """Get all task output directories that have annotations."""
        if not self.tasks_dir.exists():
            return []

        output_dirs = []
        for task_dir in sorted(self.tasks_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            output_dir = task_dir / "output"
            annotations_dir = output_dir / ANNOTATIONS_SUBDIR
            if annotations_dir.exists():
                output_dirs.append(output_dir)
        return output_dirs

    def iter_annotations(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Iterate over all annotations across all tasks.

        Yields:
            Tuples of (sample_id, annotation_dict) where annotation_dict
            contains 'text' and 'annotated_text' keys.
        """
        for output_dir in self._get_task_output_dirs():
            annotations_dir = output_dir / ANNOTATIONS_SUBDIR
            for shard_file in sorted(annotations_dir.glob(f"{SHARD_PREFIX}*{SHARD_EXTENSION}")):
                with shard_file.open("r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        sample_id = entry.pop("id")
                        yield sample_id, entry

    def load_all_annotations(self) -> dict[str, dict[str, Any]]:
        """Load all annotations into a single dict.

        Warning: This loads everything into memory.

        Returns:
            Dict mapping sample_id -> annotation_data.
        """
        results = {}
        for sample_id, annotation in self.iter_annotations():
            results[sample_id] = annotation
        return results

    def count_annotations(self) -> int:
        """Count total annotations across all tasks."""
        count = 0
        for sample_id, _ in self.iter_annotations():
            count += 1
        return count

    def get_task_summaries(self) -> list[dict[str, Any]]:
        """Get a summary of each task's output."""
        summaries = []
        for output_dir in self._get_task_output_dirs():
            task_dir = output_dir.parent
            task_hash = task_dir.name

            annotations_output = ShardedAnnotationsOutput(output_dir=output_dir)
            annotation_ids = annotations_output.get_existing_ids()

            complete_marker = output_dir / "_COMPLETE"

            summaries.append({
                "task_hash": task_hash,
                "num_annotations": len(annotation_ids),
                "is_complete": complete_marker.exists(),
                "output_dir": str(output_dir),
            })
        return summaries

    def merge_to_directory(self, target_dir: Path, max_shard_size_bytes: int = 100 * 1024 * 1024) -> int:
        """Merge all task outputs into a single flat annotation directory.

        Args:
            target_dir: Target directory to write merged annotations.
            max_shard_size_bytes: Maximum size per shard file.

        Returns:
            Number of annotations merged.
        """
        target_output = ShardedAnnotationsOutput(
            output_dir=target_dir,
        )
        target_output.config.max_shard_size_bytes = max_shard_size_bytes

        annotations = self.load_all_annotations()
        target_output.save_annotations(annotations)

        logger.info(f"Merged {len(annotations)} annotations into {target_dir}")
        return len(annotations)
