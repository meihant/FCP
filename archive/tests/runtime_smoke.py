"""Import public entry points and run a one-step CPU Trainer check with synthetic weights."""
import importlib
import ast
from pathlib import Path
import inspect
import tempfile
import subprocess
import sys


def main():
    """Validate installed APIs and perform one training step without network access."""
    import torch
    import transformers
    from transformers import GPT2Config, GPT2LMHeadModel, TrainingArguments
    from transformers import Trainer
    modules=['eval.generation','triples_extraction_pipeline.triple_extraction',
        'archive.evaluation.linguistic_competence.lingprobe.generate_predictions',
        'archive.evaluation.linguistic_competence.lingprobe.obtain_eval_data',
        'archive.evaluation.linguistic_competence.lingprobe.evaluate',
        'archive.evaluation.factoid_qa.train_oracle_qa','archive.evaluation.factoid_qa.evaluate_oracle_qa',
        'archive.evaluation.multi_hop_reasoning.classification',
        'archive.triple_quality_eval.human_eval.evaluate_gold1684',
        'triples_extraction_pipeline.prepare_triple']
    for module in modules:
        importlib.import_module(module)
        print('IMPORT_OK',module,flush=True)
    args=inspect.signature(TrainingArguments).parameters
    print('TRAINING_ARGUMENTS', {name:name in args for name in ['overwrite_output_dir','warmup_ratio','do_train','do_eval','accelerator_config']})
    print('TRAINER_PROCESSING_CLASS','processing_class' in inspect.signature(transformers.Trainer).parameters)
    root=Path(__file__).resolve().parents[2]
    for path in [root/'archive/evaluation/multi_hop_reasoning/classification.py',root/'archive/evaluation/factoid_qa/train_oracle_qa.py']:
        for call in ast.walk(ast.parse(path.read_text())):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='TrainingArguments':
                unsupported=[item.arg for item in call.keywords if item.arg is not None and item.arg not in args]
                if unsupported:
                    raise ValueError(f'{path.name}: unsupported training options {unsupported}')

    model=GPT2LMHeadModel(GPT2Config(vocab_size=16,n_positions=16,n_embd=8,n_layer=1,n_head=1))
    row={'input_ids':[1,2,3,4],'attention_mask':[1,1,1,1],'labels':[-100,-100,3,4]}
    with tempfile.TemporaryDirectory() as folder:
        trainer=Trainer(model=model,args=TrainingArguments(output_dir=folder,
            max_steps=1,per_device_train_batch_size=1,use_cpu=True,report_to='none',save_strategy='no'),train_dataset=[row])
        result=trainer.train()
        if not torch.isfinite(torch.tensor(result.training_loss)):
            raise ValueError('Nonfinite synthetic training loss')
    # This generic CPU API check does not validate the distributed 8k runtime.
    # That runtime must pass its actual eight-rank save/resume smoke before training.
    for folder in [root/'train']+[root/'baseline'/m for m in ['vanilla','colmlm','kllm']]:
        for stage in (['preprocessing.py','train.py'] if folder == root/'train' else ['prepare_corpus.py','train_model.py']):
            subprocess.run([sys.executable,str(folder/stage),'--help'],check=True,cwd=root)
    print('GENERIC_CPU_TRAINER_API_CHECK_OK',torch.__version__,transformers.__version__)


if __name__=='__main__':
    main()
