"""Offline integration checks for the source-to-Hub corpus construction contract."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from triples_extraction_pipeline.corpus_io import (
    file_record, read_jsonl, sha256, write_json, write_jsonl)
from triples_extraction_pipeline.sample_fineweb import sample_rows
from triples_extraction_pipeline.prepare_triple import chunk_text_by_sentence, extract_shard
from triples_extraction_pipeline.publish_corpus import assemble_corpus, upload_corpus, validate_release
from triples_extraction_pipeline.text2fact_high_recall import VLLMBatchGenerator

FACT = '[Start]George Orwell[Mid-SR]wrote[Mid-RO]Nineteen Eighty-Four[End]'


class CharacterTokenizer:
    """Provide a reversible tokenizer without network access."""

    def encode(self, text, add_special_tokens=False):
        """Represent each character as one token, including joining spaces."""
        return list(map(ord, text))

    def decode(self, tokens, skip_special_tokens=True):
        """Recover exact text from character tokens."""
        return ''.join(map(chr, tokens))

    def apply_chat_template(self, messages, **kwargs):
        """Expose prompt rendering to the fake HTTP transport."""
        return json.dumps(messages)


class FakeExtractor:
    """Return ordered triples, optionally failing one passage."""

    def __init__(self, failure=None):
        """Retain the text that should receive a simulated extraction failure."""
        self.failure = failure

    async def __call__(self, texts):
        """Preserve duplicate triple lines to check training's no-dedup contract."""
        from triples_extraction_pipeline.text2fact_high_recall import parse_model_output
        return [dict(text=text, error='failed') if text == self.failure
                else parse_model_output(FACT + '\n' + FACT, text) for text in texts]


class CorpusPipelineTests(unittest.TestCase):
    """Exercise real filesystem artifacts through every stage, with fake model outputs."""

    def setUp(self):
        """Create isolated external work storage for each pipeline run."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.extraction = self.root / 'extracted'
        self.release = self.root / 'release'
        self.tokenizer = CharacterTokenizer()
        self.manifest = sample_rows(
            [dict(id=str(i), text=text) for i, text in enumerate(['One.', 'Two.', 'One.'])],
            self.source, dict(dataset='HuggingFaceFW/fineweb-edu', config='sample-10BT',
                              split='train', revision='a' * 40), max_documents=-1, documents_per_shard=2)

    def extract(self, failure=None, indices=None):
        """Run actual shard orchestration using a deterministic test extractor."""
        for index in (range(2) if indices is None else indices):
            asyncio.run(extract_shard(self.source, self.manifest, index, self.extraction,
                        FakeExtractor(failure), self.tokenizer, dict(model='test', revision='b' * 40),
                        batch_size=2, max_tokens=512))

    def test_end_to_end_schema_order_duplicates_and_upload_receipt(self):
        """Keep source order and duplicates, strip private columns, and pin upload commit."""
        self.extract()
        manifest = assemble_corpus(self.source, self.extraction, self.release)
        self.assertEqual(manifest['records'], 3)
        self.assertEqual(validate_release(self.release), manifest)
        rows = [row for entry in manifest['files'] for row in read_jsonl(self.release / entry['path'])]
        self.assertEqual([r['text'] for r in rows], ['One.', 'Two.', 'One.'])
        self.assertTrue(all(set(r) == {'facts', 'text'} and r['facts'] == FACT + '\n' + FACT for r in rows))
        intermediate = list(read_jsonl(self.extraction / 'data/train-00000.jsonl.gz'))
        self.assertEqual(intermediate[0]['raw_output'], FACT + '\n' + FACT)
        self.assertEqual(intermediate[0]['parse_audit'], {'canonical_blocks': 2})
        self.assertEqual(list(read_jsonl(self.source / 'data/fineweb-00000.jsonl.gz'))[0]['source_row'], 0)
        from unittest.mock import Mock
        api = Mock()
        api.list_repo_files.return_value = ['.gitattributes']
        api.upload_folder.return_value = SimpleNamespace(oid='c' * 40, commit_url='https://example.org/commit')
        receipt = upload_corpus(self.release, 'org/test', self.root / 'upload.json', api=api)
        self.assertEqual(receipt['revision'], 'c' * 40)
        self.assertEqual(receipt['manifest_sha256'], sha256(self.release / 'manifest.json'))
        self.assertEqual(set(api.upload_folder.call_args.kwargs['allow_patterns']),
                         {'README.md', 'manifest.json', 'data/train-00000.jsonl.gz', 'data/train-00001.jsonl.gz'})

    def test_source_prefix_and_deterministic_compression(self):
        """Stop before unselected bad rows and reproduce identical compressed source bytes."""
        rows = [dict(id='a', text='One.'), dict(id='bad', text=None)]
        one, two = self.root / 'one', self.root / 'two'
        a = sample_rows(rows, one, {}, max_documents=1)
        b = sample_rows(rows, two, {}, max_documents=1)
        self.assertEqual(a['files'], b['files'])
        self.assertEqual(a['records'], 1)

    def test_missing_shard_cannot_be_published(self):
        """Require every selected source shard before creating a public release."""
        self.extract(indices=[0])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            assemble_corpus(self.source, self.extraction, self.release)
        self.assertFalse(self.release.exists())

    def test_failed_extraction_cannot_be_published(self):
        """Retain failures and block publication rather than dropping source passages."""
        self.extract(failure='Two.')
        errors = list(read_jsonl(self.extraction / 'errors/train-00000.jsonl.gz'))
        self.assertEqual(errors[0]['text'], 'Two.')
        with self.assertRaisesRegex(ValueError, 'Failed'):
            assemble_corpus(self.source, self.extraction, self.release)

    def test_mixed_settings_and_corrupted_source_are_rejected(self):
        """Reject a mixture of extraction recipes even when output hashes are intact."""
        self.extract()
        path = self.extraction / 'manifests/train-00001.json'
        receipt = json.loads(path.read_text())
        receipt['settings']['revision'] = 'changed'
        write_json(path, receipt)
        with self.assertRaisesRegex(ValueError, 'settings'):
            assemble_corpus(self.source, self.extraction, self.release)
        source_file = self.source / self.manifest['files'][0]['path']
        source_file.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            assemble_corpus(self.source, self.extraction, self.release)

    def test_reordered_chunks_rejected_even_with_updated_hash(self):
        """Check chunk coverage independently of stored file hashes."""
        self.extract()
        path = self.extraction / 'data/train-00000.jsonl.gz'
        rows = list(read_jsonl(path))
        write_jsonl(path, reversed(rows))
        receipt_path = self.extraction / 'manifests/train-00000.json'
        receipt = json.loads(receipt_path.read_text())
        receipt['output'] = file_record(path, self.extraction, 2)
        write_json(receipt_path, receipt)
        with self.assertRaisesRegex(ValueError, 'reordered'):
            assemble_corpus(self.source, self.extraction, self.release)
        self.assertFalse((self.release / 'manifest.json').exists())

    def test_extra_public_shard_and_stale_remote_data_are_rejected(self):
        """Prevent unlisted local or remote data from entering the train split."""
        self.extract()
        assemble_corpus(self.source, self.extraction, self.release)
        from unittest.mock import Mock
        api = Mock()
        api.list_repo_files.return_value = ['data/old.jsonl.gz']
        with self.assertRaisesRegex(ValueError, 'other data'):
            upload_corpus(self.release, 'org/test', self.root / 'upload.json', api=api)
        api.upload_folder.assert_not_called()
        write_jsonl(self.release / 'data/extra.jsonl.gz', [dict(facts=FACT, text='Other.')])
        with self.assertRaisesRegex(ValueError, 'unlisted'):
            validate_release(self.release)

    def test_atomic_failure_does_not_replace_existing_file(self):
        """Leave an existing result untouched when a streaming writer fails halfway."""
        path = self.root / 'old.jsonl.gz'
        write_jsonl(path, [dict(text='original')])
        before = sha256(path)

        def broken_rows():
            """Yield one partial record then simulate an interrupted extraction."""
            yield dict(text='partial')
            raise RuntimeError('interrupted')

        with self.assertRaises(RuntimeError):
            write_jsonl(path, broken_rows())
        self.assertEqual(sha256(path), before)
        self.assertFalse(path.with_name(path.name + '.tmp').exists())

    def test_chunk_join_limit_and_overlong_sentence(self):
        """Count joining spaces and split a single overlong sentence within the budget."""
        segmenter = SimpleNamespace(segment=lambda text: ['abc', 'def', 'abcdefgh'])
        chunks = list(chunk_text_by_sentence('abc def abcdefgh', self.tokenizer, 6, segmenter))
        self.assertEqual(chunks, ['abc', 'def', 'abcdef', 'gh'])
        self.assertTrue(all(len(self.tokenizer.encode(x)) <= 6 for x in chunks))

    def test_human_quality_runner_consumes_corpus_facts(self):
        """Use the moved quality runner with the corpus backend's facts/text schema."""
        from archive.triple_quality_eval.human_eval.all_models_vllm_extract import extract_triples_from_result
        self.assertEqual(extract_triples_from_result(dict(facts=FACT, text='One.')),
                         [('George Orwell', 'wrote', 'Nineteen Eighty-Four')])
        with self.assertRaisesRegex(ValueError, 'failed'):
            extract_triples_from_result(dict(error='failed', facts=FACT))

    def test_length_limited_output_retains_facts_and_diagnostics(self):
        """Keep explicit facts from a length-limited response and retain its raw audit."""
        class Response:
            """Minimal asynchronous completion response."""
            async def __aenter__(self):
                """Enter the fake HTTP context."""
                return self
            async def __aexit__(self, *args):
                """Exit the fake HTTP context."""
                return False
            def raise_for_status(self):
                """Represent a successful HTTP transport."""
                return None
            async def json(self):
                """Return a truncated but syntactically complete triple."""
                return dict(choices=[dict(text=FACT, finish_reason='length')])
        from unittest.mock import Mock
        from eval.query_guided_triple_extraction_pipeline import EXTRACTION_SAMPLING
        session = SimpleNamespace(post=Mock(return_value=Response()))
        generator = VLLMBatchGenerator('http://localhost:8000', 'test', tokenizer=self.tokenizer)
        result = asyncio.run(generator._fetch(session, 'One.'))
        self.assertEqual(result['finish_reason'], 'length')
        self.assertNotIn('error', result)
        self.assertEqual(result['facts'], FACT)
        self.assertEqual(result['raw_output'], FACT)
        self.assertEqual(result['extraction_warning'], 'length')
        payload = session.post.call_args.kwargs['json']
        self.assertEqual({key: payload[key] for key in EXTRACTION_SAMPLING}, EXTRACTION_SAMPLING)
        self.assertEqual(payload['max_tokens'], 2048)

    def test_query_guided_repairs_preserve_duplicates_and_explicit_words(self):
        """Repair the real smoke failure without losing neighboring or duplicate facts."""
        from triples_extraction_pipeline.text2fact_high_recall import parse_model_output
        broken = ('[Start]Krista Tippett[Mid-SR]host_of[Mid-RO]Speaking of Faith'
                  '[Mid-RO]public-radio program[End]')
        raw = FACT + '\n' + broken + '\n' + FACT
        result = parse_model_output(raw, 'source')
        self.assertEqual(result['facts'].splitlines(), [FACT, broken.replace(
            'Faith[Mid-RO]public', 'Faith public'), FACT])
        self.assertEqual(result['parse_audit']['repaired_tagged_blocks'], 1)
        self.assertEqual(result['raw_output'], raw)

    def test_shared_parser_skips_missing_fields_and_preserves_structured_facts(self):
        """Accept explicit JSON fields but never infer missing relations or entities."""
        from triples_extraction_pipeline.text2fact_high_recall import parse_model_output
        raw = '[Start]broken[End]\n["A", "knows", "B"]\n' + FACT
        result = parse_model_output(raw, 'source')
        self.assertEqual(result['facts'], '[Start]A[Mid-SR]knows[Mid-RO]B[End]\n' + FACT)
        self.assertEqual(result['parse_audit']['skipped_tagged_entries'], 1)
        self.assertIn('error', parse_model_output('[Start]missing[End]', 'source'))
        self.assertIn('error', parse_model_output(FACT, 'source', 'abort'))

    def test_repetition_warning_does_not_deduplicate_training(self):
        """Report a repetition loop while preserving every training triple in order."""
        from triples_extraction_pipeline.text2fact_high_recall import parse_model_output
        raw = '\n'.join([FACT] * 3)
        result = parse_model_output(raw, 'source')
        self.assertEqual(result['facts'], raw)
        self.assertEqual(result['extraction_warning'], 'repeated_triple_loop')


if __name__ == '__main__':
    unittest.main()
