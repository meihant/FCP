"""Execute the actual orchestration method with spies, without GPU libraries."""
import ast,hashlib,time,types,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]/'eval'
R=ROOT.parent/'baseline/colmlm'

def load_run():
    tree=ast.parse((R/'retrieval.py').read_text())
    helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['hash_prompt_text','build_golden_prompts','build_retrieval_only_prompts']]
    ns={'hashlib':hashlib,'GOLDEN_PROMPT_POLICY':'context_completion_context_index_v1'}
    exec(compile(ast.Module(body=helpers,type_ignores=[]),str(R/'retrieval.py'),'exec'),ns)
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='OnlineSystem')
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='run')
    ns.update(torch=types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda:None)),time=time)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(R/'retrieval.py'),'exec'),ns)
    return ns

class ContextRAG(unittest.TestCase):
    def fixture(self):
        ns=load_run();calls=[];s=types.SimpleNamespace()
        def indexes(contexts,identities):
            calls.append(('build',list(contexts),list(identities)))
            return [types.SimpleNamespace(identity=i) for i in identities],[dict(context_sha256=ns['hash_prompt_text'](c)) for c in contexts],{}
        def generate(prompts,indexes):
            calls.append(('generate',list(prompts),[i.identity for i in indexes]))
            return [dict(answer='dummy',retrieved=[]) for i in indexes]
        s.prepare_indexes=indexes;s.batched=types.SimpleNamespace(generate=generate)
        s.run=types.MethodType(ns['run'],s)
        return s,calls,ns
    def test_context_builds_index_and_is_in_prompt(self):
        s,calls,ns=self.fixture();contexts=['PRIVATE_EVIDENCE_A','PRIVATE_EVIDENCE_B'];qs=['The author is','The city is']
        answers,audit,times=s.run(contexts,qs,['a','b'])
        self.assertEqual(calls,[('build',contexts,['a','b']),('generate',[c+'\n\n'+q for c,q in zip(contexts,qs)],['a','b'])])
        self.assertTrue(all(x['context_usage']=='generation_and_index' for x in audit))
        self.assertEqual(audit[0]['generation_prompt_sha256'],ns['hash_prompt_text'](contexts[0]+'\n\n'+qs[0]))
    def test_counterfactual_context_changes_index_and_prompt(self):
        s,calls,ns=self.fixture();q=['The author is']
        _,a,_=s.run(['Original author A.'],q,['one'])
        _,b,_=s.run(['Counterfactual author B.'],q,['one'])
        self.assertNotEqual(a[0]['context_sha256'],b[0]['context_sha256'])
        self.assertNotEqual(a[0]['generation_prompt_sha256'],b[0]['generation_prompt_sha256'])
    def test_cross_question_hit_is_rejected(self):
        s,_,_=self.fixture()
        s.batched.generate=lambda *args,**kwargs:[dict(retrieved=[dict(metadata=dict(question_index_id='wrong'))])]
        with self.assertRaises(AssertionError):s.run(['evidence'],['The city is'],['one'])
    def test_mismatched_lengths_rejected(self):
        s,_,_=self.fixture()
        with self.assertRaises(AssertionError):s.run(['a','b'],['The city is'],['one','two'])
    def test_preflight_uses_same_context_completion_prompts(self):
        """Exercise the actual official-system prompt branch for both evaluation policies."""
        ns=load_run()
        tree=ast.parse((R/'generation.py').read_text())
        cls=next(node for node in ast.walk(tree) if isinstance(node,ast.ClassDef) and node.name=='OfficialSystem')
        run=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='run')
        prompts=[]
        ns['generate_answer']=lambda generator,prompt,index,window: prompts.append(prompt)
        ns['window']=8192
        exec(compile(ast.Module(body=[run],type_ignores=[]),str(R/'generation.py'),'exec'),ns)
        system=types.SimpleNamespace(generator=None,prepare_indexes=lambda *args: (
            [types.SimpleNamespace(identity='one')],[dict(index_id='one')],{}))
        for retrieval_only in (False, True):
            ns['run'](system, ['evidence'], ['The author is'], ['one'], retrieval_only)
        self.assertEqual(prompts,['evidence\n\nThe author is','The author is'])
        self.assertIn('BatchedRetrievalGenerator(self.native)',(R/'retrieval.py').read_text())
if __name__=='__main__':unittest.main()
