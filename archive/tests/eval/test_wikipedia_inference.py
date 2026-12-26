"""Test the public single-question flow without network access or GPU weights."""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import inference


class WikipediaInference(unittest.TestCase):
    """Verify evidence selection, model inputs and the user-facing answer."""

    def test_live_search_keeps_revisions_and_reranks(self):
        """Fetch fresh pages, remove empty ones and rerank with the original question."""
        question = 'Who is the current prime minister of Canada?'
        pages = [dict(index=i, lastrevid=100+i, extract=f'Passage {i}') for i in range(7)]
        pages[0]['extract'] = ''
        response = json.dumps(dict(query=dict(pages=pages))).encode()
        with patch('inference.urlopen', return_value=io.BytesIO(response)) as get:
            hits = inference.search_wikipedia(question, retrieve_k=7)
        query = parse_qs(urlsplit(get.call_args.args[0].full_url).query)
        self.assertEqual(query['gsrsearch'], ['prime minister of Canada'])
        self.assertEqual(query['gsrlimit'], ['7'])
        self.assertEqual(query['exlimit'], ['7'])
        self.assertEqual(len(hits), 6)
        scorer = Mock(return_value=[0.2, 0.6, 0.1, 0.5, 0.4, 0.3])
        with patch('experiments.noisy_evidence.rank_passages.load_reranker', return_value=scorer):
            ranked = inference.rank_live_passages(question, hits, 'model', top_k=5)
        self.assertEqual([h['text'][-1] for h in ranked], list('24561'))
        self.assertTrue(ranked[0]['id'].endswith('oldid=102'))
        self.assertEqual(scorer.call_args.args[0][0], (question, 'Passage 1'))

    def test_no_evidence_stops_before_generation(self):
        """Never substitute an unsupported model-only answer for missing evidence."""
        with patch('inference.urlopen', return_value=io.BytesIO(b'{}')), \
                patch('inference.answer_question') as answer, self.assertRaisesRegex(ValueError, 'no passages'):
            inference.main(['Who wrote Hamlet?'])
        answer.assert_not_called()

    def test_rewrite_and_extract(self):
        """Only the question reaches rewriting, and only the prefix guides extraction."""
        extractor = Mock()
        output = SimpleNamespace(text='{"completion": "Hamlet was written by"}')
        extractor.engine.generate.return_value = [SimpleNamespace(outputs=[output])]
        extractor.extract_batch.side_effect = lambda rows: ([dict(rows[0], triples='facts')], {}, {}, 0)
        with patch('inference.QueryGuidedTripleExtractor', return_value=extractor), \
                patch.dict(sys.modules, {'vllm': SimpleNamespace(SamplingParams=Mock())}):
            record = inference.rewrite_and_extract_triples('Who wrote Hamlet?', 'private evidence', 'model')
        messages = extractor.tokenizer.apply_chat_template.call_args.args[0]
        self.assertNotIn('private evidence', str(messages))
        self.assertIn('Who wrote Hamlet?', messages[1]['content'])
        self.assertEqual(record, dict(source_id='0', completion='Hamlet was written by',
                                      context='private evidence', triples='facts'))
        extractor.close.assert_called_once()

    def test_single_question_output(self):
        """Display the continuation and source without exposing the internal rewrite."""
        hits = [dict(id='article', text='evidence')]
        output = io.StringIO()
        with patch('builtins.input', return_value='Who wrote Hamlet?'), \
                patch('inference.search_wikipedia', return_value=hits), \
                patch('inference.run_in_separate_process', side_effect=[hits, dict(triples='facts')]) as worker, \
                patch.object(inference.FCPPipeline, 'from_pretrained') as load, redirect_stdout(output):
            pipeline = load.return_value.__enter__.return_value
            pipeline.return_value = ' Shakespeare'
            inference.main([])
        rank, extract = worker.call_args_list
        self.assertIs(rank.args[0], inference.rank_live_passages)
        self.assertIs(extract.args[0], inference.rewrite_and_extract_triples)
        self.assertEqual(extract.kwargs['question'], 'Who wrote Hamlet?')
        self.assertEqual(extract.kwargs['context'], 'evidence')
        self.assertEqual(rank.kwargs['top_k'], 10)
        pipeline.assert_called_once_with(dict(triples='facts'))
        self.assertIn('Answer: Shakespeare', output.getvalue())
        self.assertIn('article', output.getvalue())
        self.assertNotIn('Completion', output.getvalue())

    def test_reject_invalid_input(self):
        """Reject empty, multiline and duplicate inputs before making a request."""
        for argv in (['  '], ['one\ntwo'], ['one', '--question', 'two'],
                     ['one', '--retrieve-k', '21'], ['one', '--top-k', '0'],
                     ['one', '--retrieve-k', '5', '--top-k', '6']):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                inference.parse_args(argv)
