import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional

import pyrallis

from annotation.annotate.annotation_runner import (
    run_annotation, DatasetConfig, AnnotationRunnerConfig,
    PreparedDatasetConfig, run_annotation_for_prepared_dir,
    DEFAULT_MAX_SHARD_SIZE_BYTES,
)
from annotation.annotate.gemini_annotator import GeminiAnnotator, \
    GeminiAnnotatorGenerationConfig
from annotation.annotate.llm_interface import (
    load_system_prompt, load_prompt_template, load_continue_prompt_template, Prompt,
)
from annotation.annotate.sharded_cache import ShardedCache, ShardedCacheConfig
from annotation.gemini_utils import GeminiModels, model_to_per_minute_rate
from consts import ANNOTATIONS_DATA_DIR, DATA_SELECTION_DIR


@dataclass
class GeminiConfig:
    prompt_version: str
    model_name: str
    thinking_factor: float
    generation_kwargs: dict
    # Chunking configuration for chat-based approach (optional)
    # When set, the prompt version must have a continue_prompt.txt file
    max_input_chunk_tokens: Optional[int] = None
    # Flex inference mode: cheaper but higher latency. Opt-in.
    use_flex: bool = False

    def get_model_enum(self) -> GeminiModels:
        return GeminiModels(self.model_name)

    def __post_init__(self):
        assert self.get_model_enum() is not None


@dataclass
class JsonlConfig:
    """Config for loading documents from a JSONL file."""
    jsonl_path: Path
    text_column: str
    id_column: str

    def __post_init__(self):
        if self.jsonl_path.is_absolute() and not self.jsonl_path.exists():
            raise FileNotFoundError(f"JSONL file not found: {self.jsonl_path}")


@dataclass(kw_only=True)
class GeminiAnnotationConfig:
    """Gemini annotation configuration. Exactly one of dataset_config, prepared_dir_config,
    or jsonl_config must be set to specify the data source."""
    gemini_config: GeminiConfig
    use_system_instruction_cache: bool = False
    dataset_config: Optional[DatasetConfig] = None
    prepared_dir_config: Optional[PreparedDatasetConfig] = None
    jsonl_config: Optional[JsonlConfig] = None
    parent_output_dir: Path
    output_prefix: str = ""
    cache_dir: Optional[Path] = None
    cache_max_shard_size_bytes: int = DEFAULT_MAX_SHARD_SIZE_BYTES
    api_key: Optional[str] = None
    save_every_n: Optional[int] = None
    max_num_workers: int = 10
    save_full_responses: bool = False
    allow_existing_annotations: bool = True

    def __post_init__(self):
        sources = [self.dataset_config, self.prepared_dir_config, self.jsonl_config]
        num_sources = sum(1 for s in sources if s is not None)
        if num_sources > 1:
            raise ValueError(
                "Only one of dataset_config, prepared_dir_config, or jsonl_config should be provided"
            )
        if not self.parent_output_dir.is_absolute():
            self.parent_output_dir = ANNOTATIONS_DATA_DIR / self.parent_output_dir
        if self.cache_dir is not None and not self.cache_dir.is_absolute():
            self.cache_dir = ANNOTATIONS_DATA_DIR / self.cache_dir
        if self.prepared_dir_config is not None and not self.prepared_dir_config.prepared_dir.is_absolute():
            self.prepared_dir_config.prepared_dir = DATA_SELECTION_DIR / self.prepared_dir_config.prepared_dir
        if self.jsonl_config is not None and not self.jsonl_config.jsonl_path.is_absolute():
            self.jsonl_config.jsonl_path = ANNOTATIONS_DATA_DIR / self.jsonl_config.jsonl_path
        if self.jsonl_config is not None and not self.jsonl_config.jsonl_path.exists():
            raise FileNotFoundError(f"JSONL file not found: {self.jsonl_config.jsonl_path}")

    def _get_model_config_hash(self) -> str:
        """Get a hash of the model configuration for cache file naming."""
        return hashlib.sha256(json.dumps(pyrallis.encode(self.gemini_config)).encode()).hexdigest()

    @property
    def output_dir(self) -> Path:
        """Get output directory."""
        if self.dataset_config is None and self.prepared_dir_config is None and self.jsonl_config is None:
            raise ValueError(
                "output_dir is not available: no dataset source configured. "
                "Provide either dataset_config, prepared_dir_config, or jsonl_config."
            )
        if self.dataset_config is not None:
            dataset_hash = hashlib.sha256(str(self.dataset_config).encode()).hexdigest()
            generation_hash = hashlib.sha256(str(self.gemini_config).encode()).hexdigest()
            config_hash = hashlib.sha256((dataset_hash + generation_hash).encode()).hexdigest()
            dirname = f"{self.dataset_config.name.replace('/', '_')}__{self.gemini_config.model_name}__{self.gemini_config.prompt_version.replace('/', '_')}__{config_hash}"
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"
        elif self.prepared_dir_config is not None:
            selection_config = self.prepared_dir_config.load_selection_config()
            generation_hash = hashlib.sha256(str(self.gemini_config).encode()).hexdigest()
            prepared_details = json.dumps({
                'splits': self.prepared_dir_config.splits,
                'num_samples_per_split': self.prepared_dir_config.num_samples_per_split,
            })
            config_hash = hashlib.sha256((selection_config.get_data_selection_hash() + generation_hash + prepared_details).encode()).hexdigest()
            dirname = f"{selection_config.dataset_name.replace('/', '_')}__{self.gemini_config.model_name}__{self.gemini_config.prompt_version.replace('/', '_')}__{config_hash}"
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"
        else:
            jsonl_hash = hashlib.sha256(str(self.jsonl_config.jsonl_path).encode()).hexdigest()
            generation_hash = hashlib.sha256(str(self.gemini_config).encode()).hexdigest()
            config_hash = hashlib.sha256((jsonl_hash + generation_hash).encode()).hexdigest()
            jsonl_stem = self.jsonl_config.jsonl_path.stem
            dirname = f"{jsonl_stem}__{self.gemini_config.model_name}__{self.gemini_config.prompt_version.replace('/', '_')}__{config_hash}"
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"

    @property
    def cache_subdir(self) -> Optional[Path]:
        """Get cache subdirectory path for sharded cache."""
        if self.cache_dir is None:
            return None
        if self.dataset_config is None and self.prepared_dir_config is None and self.jsonl_config is None:
            raise ValueError(
                "cache_subdir is not available: no dataset source configured. "
                "Provide either dataset_config, prepared_dir_config, or jsonl_config."
            )
        if self.dataset_config is not None:
            dataset_details = {'name': self.dataset_config.name, 'subset': self.dataset_config.subset,
                               'split': self.dataset_config.split}
        elif self.prepared_dir_config is not None:
            selection_config = self.prepared_dir_config.load_selection_config()
            dataset_details = {
                'name': selection_config.dataset_name,
                'subset': selection_config.dataset_subset,
                'split': selection_config.dataset_split,
            }
        else:
            dataset_details = {
                'jsonl_path': str(self.jsonl_config.jsonl_path),
                'text_column': self.jsonl_config.text_column,
                'id_column': self.jsonl_config.id_column,
            }
        dataset_hash = hashlib.sha256(json.dumps(dataset_details).encode()).hexdigest()
        config_hash = f"{dataset_hash}_{self._get_model_config_hash()}"
        return self.cache_dir / config_hash

    @property
    def config_file(self) -> Path:
        return self.output_dir / 'config.yaml'


def _create_annotator(
    config: GeminiAnnotationConfig,
    cache: ShardedCache = None,
) -> GeminiAnnotator:
    """Create a GeminiAnnotator with the given configuration."""
    system_prompt = load_system_prompt(config.gemini_config.prompt_version)
    prompt_template = load_prompt_template(config.gemini_config.prompt_version)
    continue_prompt_template = load_continue_prompt_template(config.gemini_config.prompt_version)
    max_rate = model_to_per_minute_rate[config.gemini_config.get_model_enum()]
    num_workers = min(config.max_num_workers, max_rate)

    return GeminiAnnotator(
        model_name=config.gemini_config.model_name,
        api_key=config.api_key,
        system_prompt=system_prompt,
        prompt_template=prompt_template,
        generation_config=GeminiAnnotatorGenerationConfig(
            thinking_factor=config.gemini_config.thinking_factor,
            generation_kwargs=config.gemini_config.generation_kwargs,
            max_input_chunk_tokens=config.gemini_config.max_input_chunk_tokens,
            use_flex=config.gemini_config.use_flex,
        ),
        max_workers=num_workers,
        max_rpm=max_rate,
        save_every_n=config.save_every_n,
        cache=cache,
        continue_prompt_template=continue_prompt_template,
        use_system_instruction_cache=config.use_system_instruction_cache,
    )


def _get_cache(config: GeminiAnnotationConfig) -> ShardedCache:
    """Get the sharded cache instance."""
    if config.cache_subdir is None:
        return None
    cache_config = ShardedCacheConfig(max_shard_size_bytes=config.cache_max_shard_size_bytes)
    return ShardedCache(cache_dir=config.cache_subdir, config=cache_config)


def _load_prompts_from_jsonl(jsonl_config: JsonlConfig) -> list[Prompt]:
    """Load prompts from a JSONL file."""
    prompts = []
    with open(jsonl_config.jsonl_path, 'r') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            try:
                text = record[jsonl_config.text_column]
                doc_id = str(record[jsonl_config.id_column])
            except KeyError as e:
                raise KeyError(
                    f"Column {e} not found in JSONL record at {jsonl_config.jsonl_path} line {line_num}. "
                    f"Available columns: {list(record.keys())}"
                ) from e
            prompts.append(Prompt(prompt=text, id=doc_id))
    return prompts


@pyrallis.wrap()
def main(config: GeminiAnnotationConfig):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with open(config.config_file, 'w') as f:
        pyrallis.dump(config, f)
    
    # Create shared cache instance
    cache = _get_cache(config)
    
    if config.dataset_config is not None or config.jsonl_config is not None:
        runner_config = AnnotationRunnerConfig(
            output_dir=config.output_dir,
            cache_dir=config.cache_subdir,
            cache_max_shard_size_bytes=config.cache_max_shard_size_bytes,
            save_every_n=None,
            save_full_responses=config.save_full_responses,
            allow_existing_annotations=config.allow_existing_annotations,
        )
        annotator = _create_annotator(config, cache=cache)

        if config.jsonl_config is not None:
            prompts = _load_prompts_from_jsonl(config.jsonl_config)
            run_annotation(
                runner_config=runner_config,
                annotator=annotator,
                prompts=prompts,
            )
        else:
            run_annotation(
                runner_config=runner_config,
                annotator=annotator,
                dataset_config=config.dataset_config,
            )
    else:
        run_annotation_for_prepared_dir(
            prepared_config=config.prepared_dir_config,
            output_dir=config.output_dir,
            cache_dir=config.cache_subdir,
            annotator_factory=partial(_create_annotator, config, cache=cache),
            save_every_n=None,
            save_full_responses=config.save_full_responses,
            cache_max_shard_size_bytes=config.cache_max_shard_size_bytes,
            allow_existing_annotations=config.allow_existing_annotations,
        )


if __name__ == "__main__":
    main()
