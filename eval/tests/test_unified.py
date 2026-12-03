"""Regression tests for immutable data, scoring, and answer-blind preprocessing."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]/'factoid_qa_eval'
sys.path.insert(0,str(ROOT.parents[1]))
from eval.share import write_json, build_generation_prompt
from eval.evaluation import contains_answer_alias
from eval.factoid_qa_eval.preprocessing import build_runtime_records, download_benchmark_bundle, write_benchmark_bundle, validate_benchmark_records
from eval.factoid_qa_eval.preprocessing import CompletionClient, validate_bundle, adapt_source_records
from eval.evaluation import evaluate_predictions


def fixture():
    return dict(id='one',evidence='The city is Paris.',question='Which city?',completion='The city is',
                answer='Paris',alias=['City of Paris'],required_alias_groups=[['Paris','City of Paris']])


class Unified(unittest.TestCase):
    def test_entrypoints(self):
        for name in ('preprocessing','generation','evaluation'):
            result=subprocess.run([sys.executable,str((ROOT if name=='preprocessing' else ROOT.parent)/(name+'.py')),'--help'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_hub_pins_revision_checks_checksum_and_population(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);row=fixture();write_benchmark_bundle(folder,{'nq':[row]},{'nq':'test'},dict(smoke=False))
            calls=[];commit='a'*40
            def download(repo,name,**kwargs):
                calls.append(kwargs['revision']);return str(folder/name.removeprefix('release/'))
            mock=types.SimpleNamespace(HfApi=lambda:types.SimpleNamespace(repo_info=lambda *a,**kw:types.SimpleNamespace(sha=commit)),hf_hub_download=download)
            with patch.dict(sys.modules,{'huggingface_hub':mock}):
                rows,receipt=download_benchmark_bundle('nq','owner/repo','dataset','main','release')
                self.assertEqual(rows,[row]);self.assertEqual(calls,[commit,commit]);self.assertEqual(receipt['revision'],commit)
                write_json(folder/'nq/evaluation.json',[dict(row,evidence='changed')])
                with self.assertRaisesRegex(ValueError,'checksum'):download_benchmark_bundle('nq','owner/repo','dataset','main','release')
                with self.assertRaisesRegex(ValueError,'immutable'):download_benchmark_bundle('nq','owner/repo','dataset','main','release',local_files_only=True)

    def test_no_smoke_publication_or_missing_fields(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);write_benchmark_bundle(folder,{'nq':[fixture()]},{'nq':'test'},dict(smoke=True))
            with self.assertRaisesRegex(ValueError,'Smoke'):validate_bundle(folder)
        with self.assertRaises(ValueError):validate_benchmark_records([fixture(),fixture()])
        row=fixture();row['triples']='not public'
        with self.assertRaises(ValueError):validate_benchmark_records([row])

    def test_scoring_integrity_and_seal_groups(self):
        row=fixture();rows=build_runtime_records([row],'test')
        self.assertEqual(evaluate_predictions([dict(source_id='one',generated_text='Paris')],rows,'nq')['correct'],1)
        with self.assertRaises(ValueError):evaluate_predictions([],rows,'nq')
        with self.assertRaises(ValueError):evaluate_predictions([dict(source_id='other',generated_text='Paris')],rows,'nq')
        with self.assertRaises(ValueError):evaluate_predictions([dict(source_id='one',generated_text='Paris',match={})],rows,'nq')
        row['required_alias_groups']=[['Paris'],['France']];rows=build_runtime_records([row],'test')
        self.assertEqual(evaluate_predictions([dict(source_id='one',generated_text='Paris')],rows,'sealqa')['correct'],0)
        self.assertEqual(evaluate_predictions([dict(source_id='one',generated_text='Paris, France')],rows,'sealqa')['correct'],1)
        self.assertFalse(contains_answer_alias('-5','5'));self.assertFalse(contains_answer_alias('15','5'));self.assertTrue(contains_answer_alias('1,000','1000'))

    def test_reference_labels_never_reach_client(self):
        client=CompletionClient('http://localhost:1/v1','model','revision','/tmp/unused-factoid-test')
        for payload in ({'answer':'secret'},{'docs':[{'aliases':['secret']}]},{'target':'secret'}):
            with self.assertRaisesRegex(ValueError,'Reference labels'):client.infer('system','instruction',payload)

    def test_prompt_fallback(self):
        row=build_runtime_records([fixture()],'test')[0]
        self.assertEqual(build_generation_prompt('vanilla',row),row['context']+'\n\n'+row['completion'])
        self.assertTrue(build_generation_prompt('fcp',dict(row,triples='')).endswith(build_generation_prompt('vanilla',row)))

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
                rows=list(adapt_source_records(task,[record],wiki=lambda _:['e'],golds={'q':[dict(title='t',text='e')]}))
                self.assertEqual(len(rows),1);self.assertEqual(rows[0]['answer'],'x')
                self.assertNotIn('answer',rows[0].get('documents',[{}])[0])
        with self.assertRaisesRegex(ValueError,'AND-of-OR'):
            list(adapt_source_records('sealqa',[dict(question='q',answer='x')]))


class QueryGuidedExtraction(unittest.TestCase):
    def test_actual_extraction_callable_preserves_chunks_and_retry_policy(self):
        from eval.query_guided_triple_extraction_pipeline import extract_query_guided_records, split_evidence_into_chunks
        class Chunker:
            def encode(self, text, **kwargs):
                return types.SimpleNamespace(offsets=[(i,i+1) for i in range(len(text))])
            def no_padding(self):pass
            def no_truncation(self):pass
        class PromptTokenizer:
            rendered_prompts=[]
            def apply_chat_template(self, messages, **kwargs):
                self.rendered_prompts.append(messages[-1]['content']);return messages[-1]['content']
            def encode(self, text, **kwargs):return [0]*max(1,len(text)//4)
        class Extractor:
            def __init__(self, **kwargs):self.calls=[]
            def generate(self, prompts, params, **kwargs):
                self.calls.append((prompts,params))
                return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text='[Start]Alice[Mid-SR]born_in[Mid-RO]Paris[End]',finish_reason='length' if params.max_tokens==2048 else 'stop')]) for _ in prompts]
        extractor=Extractor();text='A'*1100
        mocks={
            'tokenizers':types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda _:Chunker())),
            'transformers':types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**k:PromptTokenizer())),
            'vllm':types.SimpleNamespace(LLM=lambda **kw:extractor,SamplingParams=lambda **kw:types.SimpleNamespace(**kw))}
        source=dict(source_id='one',context=text,completion='Alice was born in',target='SECRET_LABEL')
        with patch.dict(sys.modules,mocks):
            rows,attempts,mapping,seconds=extract_query_guided_records([source],Path('/model'),Path('/tokenizer.json'))
        self.assertEqual(''.join(split_evidence_into_chunks(text,Chunker())),text)
        self.assertEqual(len(mapping['one']),3)
        self.assertEqual([params.max_tokens for _,params in extractor.calls],[2048,4096])
        self.assertTrue(all(len(records)==2 for records in attempts.values()))
        for rendered in PromptTokenizer.rendered_prompts:
            self.assertIn('QUESTION:\nAlice was born in',rendered)
            self.assertNotIn('SECRET_LABEL',rendered)
        self.assertFalse(rows[0]['extraction_failed'])
        self.assertNotIn('triples',source)
        self.assertGreaterEqual(seconds,0)

    def test_notebook_calls_query_guided_pipeline_and_generates_from_triples(self):
        notebook=json.loads((ROOT.parent/'fcp_demo.ipynb').read_text())
        cells=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
        for source in cells:compile(source,'fcp_demo.ipynb','exec')
        self.assertTrue(any('extract_query_guided_records' in source for source in cells))
        self.assertTrue(any('prepare_generation_inputs' in source and 'generate_cached_answers' in source for source in cells))
        self.assertTrue(all(not c['outputs'] for c in notebook['cells'] if c['cell_type']=='code'))



class SharedEvaluation(unittest.TestCase):
    def test_query_takes_priority_and_dedup_never_merges_different_questions(self):
        """Check question-guided chunk identity. Inputs: two questions; output: separate payloads."""
        from eval.query_guided_triple_extraction_pipeline import build_query_extraction_requests
        class Chunker:
            def encode(self, text, **kwargs):
                """Tokenize characters. Inputs: text; output: source offsets."""
                return types.SimpleNamespace(offsets=[(i,i+1) for i in range(len(text))])
        rows=[dict(source_id=str(i),context='same evidence',question=q,completion='SECRET_PREFIX',target='SECRET_LABEL')
              for i,q in enumerate(['Where was Alice born?','Where does Alice live?'])]
        requests,mapping=build_query_extraction_requests(rows,Chunker())
        self.assertEqual(len(requests),2)
        self.assertNotEqual(mapping['0'],mapping['1'])
        for payload in requests.values():
            self.assertNotIn('SECRET_PREFIX',payload)
            self.assertNotIn('SECRET_LABEL',payload)

    def test_generation_preserves_evaluated_fallback_and_window(self):
        """Check FCP fallback boundaries. Inputs: oversized triples; output: raw or explicit error."""
        from eval.generation import prepare_generation_inputs
        class Tokenizer:
            def encode(self,text,**kwargs):
                """Encode characters. Inputs: text; output: deterministic IDs."""
                assert kwargs['add_special_tokens'] is True
                return list(text.encode())
        tok=Tokenizer()
        source=dict(source_id='x',context='Raw evidence.',completion='The answer is',triples='T'*4100)
        row=prepare_generation_inputs('fcp',[source],tok,budget=32)[0]
        self.assertTrue(row['input_overflow_fallback'])
        self.assertTrue(row['fallback_to_raw'])
        self.assertEqual(bytes(row['ids']).decode(),build_generation_prompt('fcp',source,force_raw=True))
        self.assertNotIn('ids',source)
        missing=prepare_generation_inputs('fcp',[dict(source,triples='',fallback_to_raw=True)],tok,budget=32)[0]
        self.assertEqual(missing['ids'],row['ids'])
        self.assertFalse(missing['input_overflow_fallback'])
        with self.assertRaisesRegex(AssertionError,'no truncation'):
            prepare_generation_inputs('fcp',[dict(source,context='E'*4100)],tok,budget=32)
        self.assertEqual(len(prepare_generation_inputs('vanilla',[dict(source,context='A'*4061,completion='B')],tok,budget=32)[0]['ids']),4064)
        with self.assertRaises(AssertionError):
            prepare_generation_inputs('vanilla',[dict(source,context='A'*4062,completion='B')],tok,budget=32)

    def test_notebook_is_portable_and_keeps_three_distinct_inputs(self):
        """Check clone-relative setup. Inputs: temporary clone; output: separate work directory."""
        notebook=json.loads((ROOT.parent/'fcp_demo.ipynb').read_text())
        self.assertNotIn('/cluster/',json.dumps(notebook))
        setup=''.join(notebook['cells'][1]['source'])
        import os
        with tempfile.TemporaryDirectory() as directory:
            clone=Path(directory)/'FCP';(clone/'eval').mkdir(parents=True)
            (clone/'eval/query_guided_triple_extraction_pipeline.py').touch()
            with patch('pathlib.Path.cwd',return_value=clone/'eval'),patch.dict(os.environ,{},clear=True),patch.object(sys,'path',list(sys.path)):
                namespace={};exec(setup,namespace)
                self.assertEqual(namespace['work'],(Path(directory)/'fcp-work').resolve())
                self.assertEqual(namespace['answer_budget'],32)
                self.assertTrue(namespace['query'].endswith('?'))
                self.assertNotEqual(namespace['query'],namespace['completion'])
        extraction=''.join(notebook['cells'][3]['source'])
        self.assertIn("question=request['query']",extraction)
        self.assertIn('chunk_tokenizer_sha256',extraction)

    def test_common_modules_are_in_smoke_identity(self):
        """Check smoke invalidation coverage. Inputs: current tree; output: all runtime modules pinned."""
        from eval.share import get_evaluation_code_identity
        code=get_evaluation_code_identity()
        for name in ['query_guided_triple_extraction_pipeline','preprocessing','generation','evaluation','share']:
            self.assertIn('eval/'+name+'.py',code)
        self.assertEqual({p.name for p in ROOT.iterdir() if p.is_file()}, {'preprocessing.py','protocol.json','defaults.json'})

if __name__=='__main__':unittest.main()
