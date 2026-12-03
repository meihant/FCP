"""
Sharded cache system for annotation results.

Uses JSONL format with multiple shard files to enable efficient append-only writes
and avoid loading/saving large JSON files.
"""

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger

DEFAULT_MAX_SHARD_SIZE_BYTES = 50 * 1024 * 1024  # 50MB default

INDEX_FILE = "index.jsonl"
INDEX_BACKUP_FILE = "index.jsonl.backup"
SHARD_PREFIX = "shard_"
SHARD_EXTENSION = ".jsonl"


@dataclass
class ShardedCacheConfig:
    """Configuration for the sharded cache."""
    max_shard_size_bytes: int = DEFAULT_MAX_SHARD_SIZE_BYTES


@dataclass
class ShardedCache:
    """
    A sharded cache that stores annotation results in multiple JSONL files.
    
    Structure:
    - cache_dir/
      - index.jsonl: Maps sample_id -> shard_filename (one JSON object per line)
      - shard_0000.jsonl: Contains actual data entries (one JSON object per line)
      - shard_0001.jsonl: ...
      - ...
    
    Each line in a shard file is: {"id": "sample_id", "data": {...}}
    Each line in the index file is: {"id": "sample_id", "shard": "shard_0000.jsonl"}
    """
    cache_dir: Path
    config: ShardedCacheConfig = field(default_factory=ShardedCacheConfig)
    
    # In-memory index: sample_id -> shard_filename
    _index: dict[str, str] = field(default_factory=dict, init=False)
    # Current shard being written to
    _current_shard: Optional[str] = field(default=None, init=False)
    # Current shard size in bytes
    _current_shard_size: int = field(default=0, init=False)
    
    def __post_init__(self):
        if isinstance(self.cache_dir, str):
            self.cache_dir = Path(self.cache_dir)
        self._load_index()
    
    @property
    def index_file(self) -> Path:
        return self.cache_dir / INDEX_FILE
    
    @property
    def index_backup_file(self) -> Path:
        return self.cache_dir / INDEX_BACKUP_FILE
    
    def _load_index(self):
        """Load the index from disk."""
        self._index = {}
        if not self.index_file.exists():
            return
        
        with self.index_file.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                self._index[entry["id"]] = entry["shard"]
        
        # Determine current shard
        if self._index:
            # Find the highest numbered shard that exists
            shards = set(self._index.values())
            max_shard_num = max(
                int(s.replace(SHARD_PREFIX, "").replace(SHARD_EXTENSION, ""))
                for s in shards
            )
            self._current_shard = f"{SHARD_PREFIX}{max_shard_num:04d}{SHARD_EXTENSION}"
            shard_path = self.cache_dir / self._current_shard
            if shard_path.exists():
                self._current_shard_size = shard_path.stat().st_size
            else:
                self._current_shard_size = 0
        
        logger.info(f"Loaded cache index with {len(self._index)} entries from {self.cache_dir}")
    
    def _get_next_shard_name(self) -> str:
        """Get the name for a new shard file."""
        if self._current_shard is None:
            return f"{SHARD_PREFIX}0000{SHARD_EXTENSION}"
        
        current_num = int(self._current_shard.replace(SHARD_PREFIX, "").replace(SHARD_EXTENSION, ""))
        return f"{SHARD_PREFIX}{current_num + 1:04d}{SHARD_EXTENSION}"
    
    def _ensure_cache_dir(self):
        """Ensure the cache directory exists."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _backup_index(self):
        """Create a backup of the index file before writing."""
        if self.index_file.exists():
            shutil.copy2(self.index_file, self.index_backup_file)
    
    def _cleanup_index_backup(self):
        """Remove the index backup file after successful write."""
        if self.index_backup_file.exists():
            self.index_backup_file.unlink()
    
    def _backup_shard(self, shard_name: str):
        """Create a backup of a shard file before writing."""
        shard_path = self.cache_dir / shard_name
        backup_path = self.cache_dir / f"{shard_name}.backup"
        if shard_path.exists():
            shutil.copy2(shard_path, backup_path)
    
    def _cleanup_shard_backup(self, shard_name: str):
        """Remove the shard backup file after successful write."""
        backup_path = self.cache_dir / f"{shard_name}.backup"
        if backup_path.exists():
            backup_path.unlink()
    
    def contains(self, sample_id: str) -> bool:
        """Check if a sample is in the cache."""
        return sample_id in self._index
    
    def get_cached_ids(self, sample_ids: Optional[list[str]] = None) -> set[str]:
        """
        Get cached sample IDs.
        
        Args:
            sample_ids: If provided, return only the intersection with cached IDs.
                        If None, return all cached IDs.
        """
        if sample_ids is None:
            return set(self._index.keys())
        return set(sample_ids) & set(self._index.keys())
    
    def get(self, sample_id: str) -> Optional[dict[str, Any] | list[dict[str, Any]]]:
        """
        Get a single item from the cache.
        
        Note: This is relatively slow as it needs to scan the shard file.
        For bulk retrieval, use get_all() or get_many().
        """
        if sample_id not in self._index:
            return None
        
        shard_name = self._index[sample_id]
        shard_path = self.cache_dir / shard_name
        
        if not shard_path.exists():
            logger.warning(f"Shard file {shard_path} not found for sample {sample_id}")
            return None
        
        with shard_path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry["id"] == sample_id:
                    return entry["data"]
        
        logger.warning(f"Sample {sample_id} not found in shard {shard_name}")
        return None
    
    def get_many(self, sample_ids: list[str]) -> dict[str, dict[str, Any] | list[dict[str, Any]]]:
        """
        Get multiple items from the cache efficiently.
        
        Groups samples by shard to minimize file reads.
        """
        results = {}
        sample_ids_set = set(sample_ids)
        
        # Group requested IDs by shard
        shard_to_ids: dict[str, set[str]] = {}
        for sample_id in sample_ids:
            if sample_id in self._index:
                shard_name = self._index[sample_id]
                if shard_name not in shard_to_ids:
                    shard_to_ids[shard_name] = set()
                shard_to_ids[shard_name].add(sample_id)
        
        # Read each shard and extract requested items
        for shard_name, ids_in_shard in shard_to_ids.items():
            shard_path = self.cache_dir / shard_name
            if not shard_path.exists():
                logger.warning(f"Shard file {shard_path} not found")
                continue
            
            with shard_path.open("r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    if entry["id"] in ids_in_shard:
                        results[entry["id"]] = entry["data"]
        
        return results
    
    def get_all(self) -> dict[str, dict[str, Any] | list[dict[str, Any]]]:
        """
        Get all items from the cache.
        
        Warning: This loads all data into memory.
        """
        results = {}
        
        # Find all shard files
        shards = set(self._index.values())
        
        for shard_name in shards:
            shard_path = self.cache_dir / shard_name
            if not shard_path.exists():
                logger.warning(f"Shard file {shard_path} not found")
                continue
            
            with shard_path.open("r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    results[entry["id"]] = entry["data"]
        
        return results
    
    def put(self, sample_id: str, data: dict[str, Any] | list[dict[str, Any]]):
        """
        Add a single item to the cache.
        
        For bulk insertions, use put_many() for better performance.
        
        Data can be either a dict or a list of dicts (for chunked responses).
        """
        self.put_many({sample_id: data})
    
    def put_many(self, items: dict[str, dict[str, Any] | list[dict[str, Any]]]):
        """
        Add multiple items to the cache efficiently.
        
        Items are appended to the current shard. A new shard is created
        when the current shard exceeds max_shard_size_bytes.
        """
        if not items:
            return
        
        self._ensure_cache_dir()
        
        # Filter out items that are already in the cache
        new_items = {k: v for k, v in items.items() if k not in self._index}
        if not new_items:
            return
        
        # Initialize current shard if needed
        if self._current_shard is None:
            self._current_shard = self._get_next_shard_name()
            self._current_shard_size = 0
        
        # Prepare entries to write
        index_entries = []
        shard_entries: dict[str, list[str]] = {}  # shard_name -> list of JSON lines
        
        for sample_id, data in new_items.items():
            # Check if we need a new shard
            entry_json = json.dumps({"id": sample_id, "data": data})
            entry_size = len(entry_json.encode('utf-8')) + 1  # +1 for newline
            
            if self._current_shard_size + entry_size > self.config.max_shard_size_bytes:
                # Start a new shard
                self._current_shard = self._get_next_shard_name()
                self._current_shard_size = 0
            
            # Record the entry
            if self._current_shard not in shard_entries:
                shard_entries[self._current_shard] = []
            shard_entries[self._current_shard].append(entry_json)
            
            index_entries.append({"id": sample_id, "shard": self._current_shard})
            self._index[sample_id] = self._current_shard
            self._current_shard_size += entry_size
        
        # Write to shard files with backup
        for shard_name, entries in shard_entries.items():
            shard_path = self.cache_dir / shard_name
            self._backup_shard(shard_name)
            try:
                with shard_path.open("a") as f:
                    for entry in entries:
                        f.write(entry + "\n")
                self._cleanup_shard_backup(shard_name)
            except Exception:
                # Restore from backup on failure
                backup_path = self.cache_dir / f"{shard_name}.backup"
                if backup_path.exists():
                    shutil.copy2(backup_path, shard_path)
                raise
        
        # Write to index file with backup
        self._backup_index()
        try:
            with self.index_file.open("a") as f:
                for entry in index_entries:
                    f.write(json.dumps(entry) + "\n")
            self._cleanup_index_backup()
        except Exception:
            # Restore from backup on failure
            if self.index_backup_file.exists():
                shutil.copy2(self.index_backup_file, self.index_file)
            raise

    def __len__(self) -> int:
        return len(self._index)
    
    def __contains__(self, sample_id: str) -> bool:
        return self.contains(sample_id)


# Sharded Annotations Output
# Structure:
# - output_dir/
#   - llm_details.json: LLM configuration details
#   - dataset_details.json: Dataset configuration (optional)
#   - annotations/
#     - shard_0000.jsonl: Annotation entries
#     - shard_0001.jsonl: ...
#     - ...

ANNOTATIONS_SUBDIR = "annotations"
LLM_DETAILS_FILE = "llm_details.json"
DATASET_DETAILS_FILE = "dataset_details.json"


@dataclass
class ShardedAnnotationsOutput:
    """
    Sharded output for annotations with separate metadata files.
    
    Structure:
    - output_dir/
      - llm_details.json: LLM configuration details
      - dataset_details.json: Dataset configuration (optional)
      - annotations/
        - index.jsonl: Maps sample_id -> shard_filename (one JSON object per line)
        - shard_0000.jsonl: {"id": "sample_id", "text": "...", "annotated_text": "..."}
        - shard_0001.jsonl: ...
    """
    output_dir: Path
    config: ShardedCacheConfig = field(default_factory=ShardedCacheConfig)
    
    # Current shard being written to
    _current_shard: Optional[str] = field(default=None, init=False)
    # Current shard size in bytes
    _current_shard_size: int = field(default=0, init=False)
    # Count of annotations written
    _annotation_count: int = field(default=0, init=False)
    # In-memory index: sample_id -> shard_filename
    _index: dict[str, str] = field(default_factory=dict, init=False)
    # Whether index has been loaded
    _index_loaded: bool = field(default=False, init=False)
    
    def __post_init__(self):
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
    
    @property
    def annotations_dir(self) -> Path:
        return self.output_dir / ANNOTATIONS_SUBDIR

    @property
    def annotations_index_file(self) -> Path:
        return self.annotations_dir / INDEX_FILE

    @property
    def annotations_index_backup_file(self) -> Path:
        return self.annotations_dir / INDEX_BACKUP_FILE
    
    @property
    def llm_details_file(self) -> Path:
        return self.output_dir / LLM_DETAILS_FILE
    
    @property
    def dataset_details_file(self) -> Path:
        return self.output_dir / DATASET_DETAILS_FILE
    
    def _ensure_dirs(self):
        """Ensure output directories exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)

    def _load_index(self):
        """Load the index from disk, or build it from shards if not present (legacy migration)."""
        if self._index_loaded:
            return

        self._index = {}

        if self.annotations_index_file.exists():
            # Load existing index
            with self.annotations_index_file.open("r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    self._index[entry["id"]] = entry["shard"]

            # Determine current shard
            if self._index:
                shards = set(self._index.values())
                max_shard_num = max(
                    int(s.replace(SHARD_PREFIX, "").replace(SHARD_EXTENSION, ""))
                    for s in shards
                )
                self._current_shard = f"{SHARD_PREFIX}{max_shard_num:04d}{SHARD_EXTENSION}"
                shard_path = self.annotations_dir / self._current_shard
                if shard_path.exists():
                    self._current_shard_size = shard_path.stat().st_size
                else:
                    self._current_shard_size = 0

            logger.debug(f"Loaded annotations index with {len(self._index)} entries from {self.annotations_dir}")
        elif self.annotations_dir.exists():
            # Legacy format: build index from shards on-demand
            shard_files = sorted(self.annotations_dir.glob(f"{SHARD_PREFIX}*{SHARD_EXTENSION}"))
            if shard_files:
                logger.info(f"Building annotations index from {len(shard_files)} legacy shard files")
                index_entries = []
                for shard_file in shard_files:
                    shard_name = shard_file.name
                    with shard_file.open("r") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            entry = json.loads(line)
                            sample_id = entry["id"]
                            self._index[sample_id] = shard_name
                            index_entries.append({"id": sample_id, "shard": shard_name})

                # Write the newly built index
                if index_entries:
                    self._ensure_dirs()
                    with self.annotations_index_file.open("w") as f:
                        for entry in index_entries:
                            f.write(json.dumps(entry) + "\n")
                    logger.info(f"Created annotations index with {len(index_entries)} entries")

                # Set current shard info
                if self._index:
                    shards = set(self._index.values())
                    max_shard_num = max(
                        int(s.replace(SHARD_PREFIX, "").replace(SHARD_EXTENSION, ""))
                        for s in shards
                    )
                    self._current_shard = f"{SHARD_PREFIX}{max_shard_num:04d}{SHARD_EXTENSION}"
                    shard_path = self.annotations_dir / self._current_shard
                    if shard_path.exists():
                        self._current_shard_size = shard_path.stat().st_size

        self._index_loaded = True
    
    def _get_next_shard_name(self) -> str:
        """Get the name for a new shard file."""
        if self._current_shard is None:
            return f"{SHARD_PREFIX}0000{SHARD_EXTENSION}"
        
        current_num = int(self._current_shard.replace(SHARD_PREFIX, "").replace(SHARD_EXTENSION, ""))
        return f"{SHARD_PREFIX}{current_num + 1:04d}{SHARD_EXTENSION}"
    
    def _backup_file(self, file_path: Path):
        """Create a backup of a file before writing."""
        backup_path = file_path.parent / f"{file_path.name}.backup"
        if file_path.exists():
            shutil.copy2(file_path, backup_path)
    
    def _cleanup_backup(self, file_path: Path):
        """Remove the backup file after successful write."""
        backup_path = file_path.parent / f"{file_path.name}.backup"
        if backup_path.exists():
            backup_path.unlink()
    
    def save_llm_details(self, llm_details: dict[str, Any]):
        """Save LLM details to a separate JSON file."""
        self._ensure_dirs()
        self._backup_file(self.llm_details_file)
        try:
            with self.llm_details_file.open("w") as f:
                json.dump(llm_details, f, indent=2)
            self._cleanup_backup(self.llm_details_file)
        except Exception:
            backup_path = self.llm_details_file.parent / f"{self.llm_details_file.name}.backup"
            if backup_path.exists():
                shutil.copy2(backup_path, self.llm_details_file)
            raise
    
    def save_dataset_details(self, dataset_details: dict[str, Any]):
        """Save dataset details to a separate JSON file."""
        self._ensure_dirs()
        self._backup_file(self.dataset_details_file)
        try:
            with self.dataset_details_file.open("w") as f:
                json.dump(dataset_details, f, indent=2)
            self._cleanup_backup(self.dataset_details_file)
        except Exception:
            backup_path = self.dataset_details_file.parent / f"{self.dataset_details_file.name}.backup"
            if backup_path.exists():
                shutil.copy2(backup_path, self.dataset_details_file)
            raise
    
    def save_annotations(self, annotations: dict[str, dict[str, Any]]):
        """
        Save annotations to sharded JSONL files.
        
        Args:
            annotations: Dict mapping sample_id -> {"text": ..., "annotated_text": ...}
        """
        if not annotations:
            return
        
        self._ensure_dirs()

        # Load index to filter out existing items
        self._load_index()

        # Filter out items that are already in the index
        new_annotations = {k: v for k, v in annotations.items() if k not in self._index}
        if not new_annotations:
            logger.debug("No new annotations to save (all already exist)")
            return
        
        # Initialize current shard if needed
        if self._current_shard is None:
            self._current_shard = self._get_next_shard_name()
            self._current_shard_size = 0
        
        # Group entries by shard
        shard_entries: dict[str, list[str]] = {}

        # Track index entries to write
        index_entries = []

        for sample_id, annotation_data in new_annotations.items():
            entry = {"id": sample_id, **annotation_data}
            entry_json = json.dumps(entry)
            entry_size = len(entry_json.encode('utf-8')) + 1  # +1 for newline
            
            if self._current_shard_size + entry_size > self.config.max_shard_size_bytes:
                # Start a new shard
                self._current_shard = self._get_next_shard_name()
                self._current_shard_size = 0
            
            if self._current_shard not in shard_entries:
                shard_entries[self._current_shard] = []
            shard_entries[self._current_shard].append(entry_json)
            index_entries.append({"id": sample_id, "shard": self._current_shard})
            self._index[sample_id] = self._current_shard
            self._current_shard_size += entry_size
            self._annotation_count += 1
        
        # Write to shard files with backup
        for shard_name, entries in shard_entries.items():
            shard_path = self.annotations_dir / shard_name
            self._backup_file(shard_path)
            try:
                with shard_path.open("a") as f:
                    for entry in entries:
                        f.write(entry + "\n")
                self._cleanup_backup(shard_path)
            except Exception:
                backup_path = shard_path.parent / f"{shard_path.name}.backup"
                if backup_path.exists():
                    shutil.copy2(backup_path, shard_path)
                raise

        # Write index entries
        self._backup_file(self.annotations_index_file)
        try:
            with self.annotations_index_file.open("a") as f:
                for entry in index_entries:
                    f.write(json.dumps(entry) + "\n")
            self._cleanup_backup(self.annotations_index_file)
        except Exception:
            backup_path = self.annotations_index_file.parent / f"{self.annotations_index_file.name}.backup"
            if backup_path.exists():
                shutil.copy2(backup_path, self.annotations_index_file)
            raise

        logger.debug(f"Saved {len(new_annotations)} new annotations to sharded output")
    
    def load_llm_details(self) -> Optional[dict[str, Any]]:
        """Load LLM details from the JSON file."""
        if not self.llm_details_file.exists():
            return None
        with self.llm_details_file.open("r") as f:
            return json.load(f)
    
    def load_dataset_details(self) -> Optional[dict[str, Any]]:
        """Load dataset details from the JSON file."""
        if not self.dataset_details_file.exists():
            return None
        with self.dataset_details_file.open("r") as f:
            return json.load(f)

    def get_existing_ids(self) -> set[str]:
        """
        Get IDs of all existing annotations using the index (efficient).
        
        If no index exists but shard files do (legacy format), builds the index on-demand.
        
        Returns:
            Set of sample IDs that have annotations
        """
        self._load_index()
        return set(self._index.keys())

    def load_all_annotations(self) -> dict[str, dict[str, Any]]:
        """
        Load all annotations from sharded files.
        
        Returns:
            Dict mapping sample_id -> annotation data
        """
        results = {}
        
        if not self.annotations_dir.exists():
            return results
        
        for shard_file in sorted(self.annotations_dir.glob(f"{SHARD_PREFIX}*{SHARD_EXTENSION}")):
            with shard_file.open("r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    sample_id = entry.pop("id")
                    results[sample_id] = entry
        
        return results


# Migration functions

def migrate_json_to_sharded_cache(
    json_file: Path,
    cache_dir: Path,
    config: Optional[ShardedCacheConfig] = None,
) -> ShardedCache:
    """
    Migrate an existing JSON cache file (cache or full_responses.json) to a sharded cache.
    
    Args:
        json_file: Path to the existing JSON cache file
        cache_dir: Directory for the new sharded cache
        config: Optional configuration for the sharded cache
    
    Returns:
        The new ShardedCache instance
    """
    if config is None:
        config = ShardedCacheConfig()
    
    logger.info(f"Migrating {json_file} to sharded cache at {cache_dir}")
    
    with json_file.open("r") as f:
        data = json.load(f)
    
    cache = ShardedCache(cache_dir=cache_dir, config=config)
    cache.put_many(data)
    
    logger.info(f"Migration complete: {len(data)} items migrated to sharded cache")
    
    return cache


def migrate_annotations_json_to_sharded(
    annotations_json_file: Path,
    output_dir: Path,
    config: Optional[ShardedCacheConfig] = None,
) -> ShardedAnnotationsOutput:
    """
    Migrate an existing annotations.json file to sharded format.
    
    Old format:
    {
        "llm_details": {...},
        "dataset_details": {...},  # optional
        "annotations": {
            "sample_id": {"text": "...", "annotated_text": "..."},
            ...
        }
    }
    
    New format:
    - output_dir/
      - llm_details.json
      - dataset_details.json (if present)
      - annotations/
        - shard_0000.jsonl
        - ...
    
    Args:
        annotations_json_file: Path to the existing annotations.json file
        output_dir: Directory for the new sharded output
        config: Optional configuration for sharding
    
    Returns:
        The new ShardedAnnotationsOutput instance
    """
    if config is None:
        config = ShardedCacheConfig()
    
    logger.info(f"Migrating {annotations_json_file} to sharded annotations at {output_dir}")
    
    with annotations_json_file.open("r") as f:
        data = json.load(f)
    
    sharded_output = ShardedAnnotationsOutput(output_dir=output_dir, config=config)
    
    # Save LLM details
    if "llm_details" in data:
        sharded_output.save_llm_details(data["llm_details"])
    
    # Save dataset details if present
    if "dataset_details" in data:
        sharded_output.save_dataset_details(data["dataset_details"])
    
    # Save annotations
    if "annotations" in data:
        sharded_output.save_annotations(data["annotations"])
    
    annotation_count = len(data.get("annotations", {}))
    logger.info(f"Migration complete: {annotation_count} annotations migrated to sharded format")
    
    return sharded_output


def migrate_full_responses_json_to_sharded(
    full_responses_json_file: Path,
    output_dir: Path,
    config: Optional[ShardedCacheConfig] = None,
) -> ShardedCache:
    """
    Migrate an existing full_responses.json file to sharded cache format.
    
    This is essentially the same as migrate_json_to_sharded_cache but with
    a more descriptive name for the full_responses.json use case.
    
    Args:
        full_responses_json_file: Path to the existing full_responses.json file
        output_dir: Directory for the new sharded cache
        config: Optional configuration for sharding
    
    Returns:
        The new ShardedCache instance
    """
    return migrate_json_to_sharded_cache(
        json_file=full_responses_json_file,
        cache_dir=output_dir,
        config=config,
    )
