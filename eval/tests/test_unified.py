"""Regression tests for immutable data, scoring, and answer-blind preprocessing."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]/'factoid_qa_eval'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'_runtime'))
from _data import *
from _client import Client
from evaluation import evaluate
from preprocessing import validate_bundle
from _sources import adapt
from suite import model_input
from scoring import contains


def fixture():
    return dict(id='one',evidence='The city is Paris.',question='Which city?',completion='The city is',
                answer='Paris',alias=['City of Paris'],required_alias_groups=[['Paris','City of Paris']])


class Unified(unittest.TestCase):
    def test_entrypoints(self):
        for name in ('preprocessing','generation','evaluation'):
            result=subprocess.run([sys.executable,str(ROOT/(name+'.py')),'--help'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_hub_pins_revision_checks_checksum_and_population(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);row=fixture();write_bundle(folder,{'nq':[row]},{'nq':'test'},dict(smoke=False))
            calls=[];commit='a'*40
            def download(repo,name,**kwargs):
                calls.append(kwargs['revision']);return str(folder/name.removeprefix('release/'))
            mock=types.SimpleNamespace(HfApi=lambda:types.SimpleNamespace(repo_info=lambda *a,**kw:types.SimpleNamespace(sha=commit)),hf_hub_download=download)
            with patch.dict(sys.modules,{'huggingface_hub':mock}):
                rows,receipt=fetch_bundle('nq','owner/repo','dataset','main','release')
                self.assertEqual(rows,[row]);self.assertEqual(calls,[commit,commit]);self.assertEqual(receipt['revision'],commit)
                save(folder/'nq/evaluation.json',[dict(row,evidence='changed')])
                with self.assertRaisesRegex(ValueError,'checksum'):fetch_bundle('nq','owner/repo','dataset','main','release')
                with self.assertRaisesRegex(ValueError,'immutable'):fetch_bundle('nq','owner/repo','dataset','main','release',local_files_only=True)

    def test_no_smoke_publication_or_missing_fields(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);write_bundle(folder,{'nq':[fixture()]},{'nq':'test'},dict(smoke=True))
            with self.assertRaisesRegex(ValueError,'Smoke'):validate_bundle(folder)
        with self.assertRaises(ValueError):validate([fixture(),fixture()])
        row=fixture();row['triples']='not public'
        with self.assertRaises(ValueError):validate([row])

    def test_scoring_integrity_and_seal_groups(self):
        row=fixture();rows=runtime_rows([row],'test')
        self.assertEqual(evaluate([dict(source_id='one',generated_text='Paris')],rows,'nq')['correct'],1)
        with self.assertRaises(ValueError):evaluate([],rows,'nq')
        with self.assertRaises(ValueError):evaluate([dict(source_id='other',generated_text='Paris')],rows,'nq')
        with self.assertRaises(ValueError):evaluate([dict(source_id='one',generated_text='Paris',match={})],rows,'nq')
        row['required_alias_groups']=[['Paris'],['France']];rows=runtime_rows([row],'test')
        self.assertEqual(evaluate([dict(source_id='one',generated_text='Paris')],rows,'sealqa')['correct'],0)
        self.assertEqual(evaluate([dict(source_id='one',generated_text='Paris, France')],rows,'sealqa')['correct'],1)
        self.assertFalse(contains('-5','5'));self.assertFalse(contains('15','5'));self.assertTrue(contains('1,000','1000'))

    def test_reference_labels_never_reach_client(self):
        client=Client('http://localhost:1/v1','model','revision','/tmp/unused-factoid-test')
        for payload in ({'answer':'secret'},{'docs':[{'aliases':['secret']}]},{'target':'secret'}):
            with self.assertRaisesRegex(ValueError,'Reference labels'):client.infer('system','instruction',payload)

    def test_prompt_fallback(self):
        row=runtime_rows([fixture()],'test')[0]
        self.assertEqual(model_input('vanilla',row),row['context']+'\n\n'+row['completion'])
        self.assertTrue(model_input('fcp',dict(row,triples='')).endswith(model_input('vanilla',row)))

    def test_source_adapters(self):
        cases={
          'squad':dict(id='a',question='q',answers=dict(text=['x']),context='e'),
          'triviaqa':dict(question_id='a',question='q',answer=dict(value='x',aliases=['x']),entity_pages=dict(title=['t'],wiki_context=['e'])),
          '2wikimultihopqa':dict(_id='a',question='q',answer='x',context=[['t',['e']]],supporting_facts=[['t',0]]),
          'counterfact':dict(requested_rewrite=dict(relation_id='P19',subject='A',target_new=dict(str='x'))),
          'zsre':dict(src='q',alt='x'),
          'nq_swap':dict(question='q',substituted_answers=['x'],original_answers=['y'],substituted_context='e'),
          'faithfulnessqa':dict(id='a',question='q',faithful_answer='x',modified_context='e'),
          'sealqa':dict(question='q',answer='x',required_alias_groups=[['x']]),
          'nq':dict(id='a',input='q',output=[dict(answer='x',provenance=[dict(wikipedia_id='1',start_paragraph_id=1,end_paragraph_id=1)])]),
          'hotpotqa':dict(id='a',input='q',output=[dict(answer='x',provenance=[dict(wikipedia_id='1',start_paragraph_id=1,end_paragraph_id=1)])])}
        for task,record in cases.items():
            with self.subTest(task=task):
                rows=list(adapt(task,[record],wiki=lambda _:['e'],golds={'q':[dict(title='t',text='e')]}))
                self.assertEqual(len(rows),1);self.assertEqual(rows[0]['answer'],'x')
                self.assertNotIn('answer',rows[0].get('documents',[{}])[0])
        with self.assertRaisesRegex(ValueError,'AND-of-OR'):
            list(adapt('sealqa',[dict(question='q',answer='x')]))


if __name__=='__main__':unittest.main()
