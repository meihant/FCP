"""Other-document real triple blocks, clipped to the original facts-token budget."""
import hashlib
import random
from fcp_random_text import RandomTextPool, text_hash, unpack_ids


POLICY = ('other_document_triple_blocks_v1: uniform donor choice with replacement '
          'from frozen training pool; exclude normalized identical target; take '
          'each real facts block from its start, join with newlines and clip the '
          'last block to the exact original facts-token count')


class RandomTriplePool(RandomTextPool):
    def sample(self, tokenizer, target, facts, count, seed=42):
        """Sample other-document token fragments to fill the exact prefix budget."""
        if count < 0:
            raise ValueError('Token count must be nonnegative')
        if count == 0:
            return [], dict(empty_span=True)
        self._connect()
        target_hash = text_hash(target)
        excluded = self._by_hash.get(target_hash, [])
        eligible = len(self._docs) - len(excluded)
        if not eligible:
            raise ValueError('Donor pool contains no document other than the current target')
        digest = hashlib.sha256(('{}\0{}\0{}'.format(seed, target_hash, facts)).encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], 'big'))
        separator = tokenizer.encode('\n', add_special_tokens=False)
        result, segments = [], []
        while len(result) < count:
            remaining = count - len(result)
            joiner = separator if result and remaining > len(separator) else []
            remaining -= len(joiner)
            index = rng.randrange(eligible)
            for blocked in excluded:
                if blocked <= index:
                    index += 1
                else:
                    break
            donor_id = self._docs[index][0]
            source, line, donor_hash, triples, blob = self._db.execute(
                'SELECT source,line,text_hash,text,tokens FROM docs WHERE id=?', (donor_id,)).fetchone()
            assert donor_hash != target_hash
            tokens = unpack_ids(blob)
            assert tokens
            take = min(remaining, len(tokens))
            sampled = list(tokens[:take])
            result.extend(joiner + sampled)
            segments.append(dict(donor_id=donor_id, source=source, line=line,
                                 donor_text_hash=donor_hash, start_token=0,
                                 num_tokens=take, donor_fact_tokens=len(tokens),
                                 clipped=take < len(tokens),
                                 fragment=tokenizer.decode(sampled, skip_special_tokens=False,
                                                          clean_up_tokenization_spaces=False)))
        assert len(result) == count
        return result, dict(segments=segments, target_text_hash=target_hash,
                            num_tokens=count, sampling_policy=POLICY,
                            fragment=tokenizer.decode(result, skip_special_tokens=False,
                                                      clean_up_tokenization_spaces=False))
