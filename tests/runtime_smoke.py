"""Import public entry points and run a one-step CPU Trainer check with synthetic weights."""
import importlib
import ast
from pathlib import Path
import inspect
import tempfile
import json
import subprocess
import sys


def main():
    """Validate installed APIs and perform one training step without network access."""
    import torch
    import transformers
    from transformers import GPT2Config, GPT2LMHeadModel, TrainingArguments
    from train.fcp import StepProgressTrainer
    modules=['fcp_inference','triple_extraction','train.fcp',
        'evaluation.linguistic_competence.lingprobe.generate_predictions',
        'evaluation.linguistic_competence.lingprobe.obtain_eval_data',
        'evaluation.linguistic_competence.lingprobe.evaluate',
        'evaluation.factoid_qa.train_oracle_qa','evaluation.factoid_qa.evaluate_oracle_qa',
        'evaluation.multi_hop_reasoning.classification',
        'triple_quality_human_verification.evaluate_gold1684',
        'triples_extraction_pipeline.prepare_triple']
    for module in modules:
        importlib.import_module(module)
        print('IMPORT_OK',module,flush=True)
    args=inspect.signature(TrainingArguments).parameters
    print('TRAINING_ARGUMENTS', {name:name in args for name in ['overwrite_output_dir','warmup_ratio','do_train','do_eval','accelerator_config']})
    print('TRAINER_PROCESSING_CLASS','processing_class' in inspect.signature(transformers.Trainer).parameters)
    root=Path(__file__).resolve().parents[1]
    for path in [root/'train/fcp.py',root/'evaluation/multi_hop_reasoning/classification.py',root/'evaluation/factoid_qa/train_oracle_qa.py']:
        for call in ast.walk(ast.parse(path.read_text())):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='TrainingArguments':
                unsupported=[item.arg for item in call.keywords if item.arg is not None and item.arg not in args]
                if unsupported:
                    raise ValueError(f'{path.name}: unsupported training options {unsupported}')

    model=GPT2LMHeadModel(GPT2Config(vocab_size=16,n_positions=16,n_embd=8,n_layer=1,n_head=1))
    row={'input_ids':[1,2,3,4],'attention_mask':[1,1,1,1],'labels':[-100,-100,3,4]}
    with tempfile.TemporaryDirectory() as folder:
        trainer=StepProgressTrainer(model=model,args=TrainingArguments(output_dir=folder,
            max_steps=1,per_device_train_batch_size=1,use_cpu=True,report_to='none',save_strategy='no'),train_dataset=[row])
        result=trainer.train()
        if not torch.isfinite(torch.tensor(result.training_loss)):
            raise ValueError('Nonfinite synthetic training loss')
    if torch.cuda.is_available():
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            base=folder/'base'
            base.mkdir()
            raw=Tokenizer(WordLevel({'[UNK]':0,'[EOS]':1,'[PAD]':2,'A':3,'B':4},unk_token='[UNK]'))
            raw.pre_tokenizer=Whitespace()
            tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',eos_token='[EOS]',pad_token='[PAD]',model_max_length=256)
            tokenizer.save_pretrained(base)
            GPT2Config(vocab_size=len(tokenizer),n_positions=256,n_embd=8,n_layer=1,n_head=1,bos_token_id=1,eos_token_id=1,pad_token_id=2).save_pretrained(base)
            source=folder/'train.jsonl'
            source.write_text(json.dumps({'facts':'[Start]A[Mid-SR]is[Mid-RO]B[End]','text':'A is B.'})+'\n')
            subprocess.run([sys.executable,'-m','train.fcp','--workdir',str(folder),'--base_model',str(base),
                '--data_file',str(source),'--output_dir',str(folder/'output'),'--max_steps','1',
                '--cutoff_len','256','--per_device_train_batch_size','1','--gradient_accumulation_steps','1',
                '--save_steps','100','--logging_steps','1'],check=True,cwd=root)
            if not (folder/'output/config.json').exists():
                raise ValueError('FCP CLI did not save the synthetic checkpoint')
        print('FCP_CLI_TRAIN_OK')
    print('TRAINING_SMOKE_OK',torch.__version__,transformers.__version__)


if __name__=='__main__':
    main()
