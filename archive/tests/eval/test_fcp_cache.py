"""Protect cache misses, empty results, model selection and CLI integration."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.generation import FCPPipeline, add_fcp_arguments, build_generation_parser
from eval.triple_cache import load_cached_triples, save_cached_triples


def row(identity='a'):
    """Return a minimal record with a reference label that must not enter the cache."""
    return dict(source_id=identity, context='Alice lives in Paris.', question='Where?',
                completion='Alice lives in', target='SECRET_LABEL')


class TripleCache(unittest.TestCase):
    """Exercise the real filesystem cache rather than an emulated dictionary."""
    def test_missing_partial_empty_and_disabled(self):
        """Extract only misses; reuse empty completed results; ignore caches when disabled."""
        with tempfile.TemporaryDirectory() as directory, patch('eval.triple_cache._model', return_value={'model':'qwen'}):
            folder=Path(directory); rows=[row(),row('b'),row('c')]
            self.assertEqual(FCPPipeline.plan_resources(load_cached_triples(rows,folder))['missing'],3)
            save_cached_triples(rows[:2],[dict(triples='fact',extraction={}),dict(triples='',extraction={})],folder,extractor='qwen')
            loaded=load_cached_triples(rows,folder,extractor='qwen')
            self.assertEqual([r.get('triples') for r in loaded],['fact','',None])
            self.assertEqual(FCPPipeline.plan_resources(loaded)['required_gpus'],2)
            self.assertEqual(FCPPipeline.plan_resources(loaded[:2])['required_gpus'],1)
            self.assertNotIn('SECRET_LABEL',(folder/'triples.json').read_text())
            self.assertTrue(all('triples' not in r for r in load_cached_triples(loaded,folder,reuse_triples=False)))
            self.assertNotIn('triples',rows[0])

    def test_changed_input_is_miss_and_corruption_is_error(self):
        """Do not reuse triples for changed evidence or accept a modified cache envelope."""
        with tempfile.TemporaryDirectory() as directory, patch('eval.triple_cache._model',return_value={'model':'qwen'}):
            folder=Path(directory)
            save_cached_triples([row()],[dict(triples='fact',extraction={})],folder,extractor='qwen')
            changed=dict(row(),context='Alice lives in Rome.')
            self.assertNotIn('triples',load_cached_triples([changed],folder)[0])
            envelope=json.loads((folder/'triples.json').read_text());envelope['sha256']='bad'
            (folder/'triples.json').write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError,'corrupt'):
                load_cached_triples([row()],folder)
            self.assertNotIn('triples',load_cached_triples([row()],folder,reuse_triples=False)[0])

    def test_changed_model_rejected_and_none_is_missing(self):
        """Reject a cache from different weights; do not confuse None with an empty result."""
        with tempfile.TemporaryDirectory() as directory:
            with patch('eval.triple_cache._model',return_value={'model':'old'}):
                save_cached_triples([row()],[dict(triples='',extraction={})],directory,extractor='qwen')
            with patch('eval.triple_cache._model',return_value={'model':'new'}):
                with self.assertRaisesRegex(ValueError,'different extractor'):
                    load_cached_triples([row()],directory,extractor='qwen')
        self.assertEqual(FCPPipeline.plan_resources([dict(row(),triples=None)])['missing'],1)
        self.assertNotIn('triples',load_cached_triples([dict(row(),triples=None)],None)[0])

    def test_model_loading_decision_happens_before_cuda(self):
        """All hits skip the extractor and work on one GPU; missing rows fail without a model."""
        with patch('eval.generation.select_cuda_device',side_effect=AssertionError('GPU selected')):
            with self.assertRaisesRegex(ValueError,'Resolve the checkpoint'):
                FCPPipeline.from_pretrained('/nonexistent-fcp-test',records=[dict(row(),triples='')],extractor_model='/unused')
            with self.assertRaisesRegex(ValueError,'Missing triples'):
                FCPPipeline.from_pretrained('/unused',records=[row()])

    def test_generation_cli_reuses_and_notebook_extracts_by_default(self):
        """Keep distinct user-selected defaults and forward tuning flags through one parser."""
        args=build_generation_parser().parse_args(['--dataset','nq','--method','fcp','--architecture','smollm360m','--checkpoint','/m','--out','/o'])
        self.assertTrue(args.reuse_triples)
        notebook=json.loads((Path(__file__).resolve().parents[3]/'playground.ipynb').read_text())
        code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
        self.assertIn('reuse_triples = False',code)
        self.assertIn('records=records',code)
        self.assertIn('FCPPipeline.from_pretrained',code)


if __name__=='__main__':
    unittest.main()
