"""Weight-only starts must not fabricate optimizer recovery or data cursors."""
import json
from pathlib import Path
import tempfile
import unittest
from train.common.warm_start import file_sha256, validate_warm_start, make_warm_start_state

class WarmStartTest(unittest.TestCase):
    """Verify source identity and explicit optimizer-reset provenance."""
    def setUp(self):
        """Create a tiny pinned source at an exact segment boundary."""
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.h=dict(window=8192,world_size=4,global_batch=128,per_device_batch=32,
          gradient_accumulation=1,learning_rate=.0005,warmup_steps=1000,
          scheduler='constant_with_warmup',adam_betas=[.9,.95],adam_epsilon=1e-8,
          weight_decay=.01,max_grad_norm=1.,seed=42,parameter_dtype='bfloat16',adam_moment_dtype='bfloat16')
        self.meta=dict(passed=True,step=3908,completed_segments=1,records=20,source_tokens=100,training_tokens=120,hyperparameters=self.h)
        for name in ['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','generation_config.json']:
            (self.root/name).write_text(name)
        (self.root/'training_metadata.json').write_text(json.dumps(self.meta))
        self.spec=dict(path=str(self.root),step=3908,optimizer_policy='reset',files={p.name:file_sha256(p) for p in self.root.iterdir()})
        self.data=dict(segments=[dict(end_step=3908,records=20,source_tokens=100,training_tokens=120)])

    def test_cursors(self):
        """Formal keeps its original counters; smoke gets a zero pilot cursor."""
        m=validate_warm_start(self.spec,self.h,self.data)
        a=make_warm_start_state(self.spec,m);b=make_warm_start_state(self.spec,m,True)
        self.assertEqual((a['step'],b['step'],a['seconds'],a['jobs']),(3908,0,0,[]))
        self.assertTrue(a['optimizer_reset'])

    def test_weight_mutation(self):
        """Changed weights are rejected before loading."""
        (self.root/'model.safetensors').write_text('changed')
        with self.assertRaises(ValueError): validate_warm_start(self.spec,self.h,self.data)

    def test_cursor_mismatch(self):
        """A different data cursor is rejected."""
        self.data['segments'][0]['training_tokens']+=1
        with self.assertRaises(ValueError): validate_warm_start(self.spec,self.h,self.data)

    def test_setting_mismatch(self):
        """A different optimizer setting is rejected."""
        self.h['learning_rate']=.001
        with self.assertRaises(ValueError): validate_warm_start(self.spec,self.h,self.data)

    def test_policy(self):
        """A later optimizer recovery cannot replace explicit reset."""
        self.spec['optimizer_policy']='resume'
        with self.assertRaises(ValueError): validate_warm_start(self.spec,self.h,self.data)

if __name__=='__main__': unittest.main()
