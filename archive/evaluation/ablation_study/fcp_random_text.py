"""Sample other training documents, with replacement, to fill the exact facts slot."""
import array
import hashlib
import os
import random
import sqlite3
import sys
from pathlib import Path


def normalize(text):
    """Normalize whitespace and case for document identity checks."""
    return ' '.join(str(text).split()).casefold()


def text_hash(text):
    """Hash normalized text to identify duplicate donor articles."""
    return hashlib.sha256(normalize(text).encode('utf-8')).hexdigest()


def pack_ids(ids):
    """Serialize token IDs as little-endian unsigned 32-bit integers."""
    values = array.array('I', ids)
    assert values.itemsize == 4
    if sys.byteorder != 'little':
        values.byteswap()
    return values.tobytes()


def unpack_ids(blob):
    """Deserialize little-endian unsigned 32-bit token IDs."""
    values = array.array('I')
    values.frombytes(blob)
    if sys.byteorder != 'little':
        values.byteswap()
    return values


class RandomTextPool:
    """Read-only SQLite pool, lazy per-process connections for DataLoader workers."""
    def __init__(self, path):
        """Store configuration and initialize the required local state."""
        self.path = Path(path).resolve()
        self._pid = None
        self._db = None

    def _connect(self):
        """Open a read-only SQLite connection separately for each worker process."""
        if self._pid != os.getpid():
            if self._db is not None:
                self._db.close()
            self._db = sqlite3.connect(self.path.as_uri() + '?mode=ro&immutable=1', uri=True)
            self._pid = os.getpid()
            self._docs = self._db.execute('SELECT id,text_hash FROM docs WHERE ntokens>0 ORDER BY id').fetchall()
            self._by_hash = {}
            for i, (_, digest) in enumerate(self._docs):
                self._by_hash.setdefault(digest, []).append(i)

    def sample(self, tokenizer, target, facts, count, seed=42):
        """Sample other-document token fragments to fill the exact prefix budget."""
        if count < 0:
            raise ValueError('Token count must be nonnegative')
        if count == 0:
            return [], dict(empty_span=True)
        self._connect()
        if not self._docs:
            raise ValueError('Empty natural-language donor pool')
        target_hash = text_hash(target)
        excluded = self._by_hash.get(target_hash, [])
        eligible_count = len(self._docs) - len(excluded)
        if eligible_count == 0:
            raise ValueError('Donor pool contains no document other than the current target')
        digest = hashlib.sha256(('{}\0{}\0{}'.format(seed, target_hash, facts)).encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], 'big'))
        result, segments = [], []
        separator = tokenizer.encode('\n', add_special_tokens=False)
        assert separator
        # Each iteration appends at least one corpus token. No rejection loop,
        # minimum donor length, per-prefix uniqueness, or content-overlap filters.
        while len(result) < count:
            remaining = count - len(result)
            joiner = separator if result and remaining > len(separator) else []
            remaining -= len(joiner)
            index = rng.randrange(eligible_count)
            # Uniform selection among all non-target documents without retrying.
            for blocked_index in excluded:
                if blocked_index <= index:
                    index += 1
                else:
                    break
            donor_id = self._docs[index][0]
            source, line, donor_hash, donor_text, blob = self._db.execute(
                'SELECT source,line,text_hash,text,tokens FROM docs WHERE id=?', (donor_id,)).fetchone()
            assert donor_hash != target_hash
            tokens = unpack_ids(blob)
            assert len(tokens) > 0
            take = min(remaining, len(tokens))
            start = rng.randrange(len(tokens) - take + 1)
            sampled = list(tokens[start:start + take])
            fragment = tokenizer.decode(sampled, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
            result.extend(joiner + sampled)
            segments.append(dict(donor_id=donor_id, source=source, line=line,
                                 donor_text_hash=donor_hash, start_token=start,
                                 num_tokens=take, fragment=fragment))
            if len(result) == count:
                audit = dict(segments=segments, target_text_hash=target_hash,
                             num_tokens=count, fragment=tokenizer.decode(result, skip_special_tokens=False,
                             clean_up_tokenization_spaces=False), attempts=len(segments),
                             sampling_policy='other_document_only_with_replacement_v2')
                if len(segments) == 1:
                    audit.update(segments[0])
                return result, audit
        raise AssertionError('Unreachable: each sample makes positive progress')
