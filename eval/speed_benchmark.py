"""Sequential singleton end-to-end timing through the public evaluation implementations."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.share import (write_json, read_json, hash_file, get_evaluation_code_identity,
                        prepare_generation_inputs, anonymize_inputs, restore_prediction,
                        activate_colmlm_dependency, get_runtime_versions)
from eval.evaluation import evaluate_predictions
from eval.generation import FCPPipeline

ORDER=('vanilla','kllm','colmlm','fcp')


def validate_speed_options(args):
    """Keep the measured population and singleton protocol explicit, rejecting ambiguous runs."""
    if args.datasets!=['nq'] or args.architectures!=['smollm360m'] or args.batch_size!=1:
        raise ValueError('Speed mode requires --datasets nq --architectures smollm360m --batch-size 1')
    if args.reuse_triples:
        raise ValueError('End-to-end speed requires --no-reuse-triples')
    if args.engine!='vllm' or args.collect or args.plan:
        raise ValueError('Speed uses vLLM answers (native HF for Co-LMLM); do not combine with collect/plan')


def summarize_speed(records):
    """Divide summed answer token counts by summed complete request times, never average rates."""
    seconds=sum(row['seconds'] for row in records)
    tokens=sum(row['answer_tokens'] for row in records)
    if not records or seconds<=0 or len({r['source_id'] for r in records})!=len(records):
        raise ValueError('Incomplete, duplicate or untimed speed records')
    return dict(n=len(records),seconds=seconds,answer_tokens=tokens,answer_tokens_per_second=tokens/seconds)


def run_speed(args):
    """Pin one corrected dataset, then run each selected method in a fresh serial subprocess."""
    from eval.factoid_qa_eval.prepare_dataset import load_benchmark_arguments, build_runtime_records
    validate_speed_options(args)
    config=read_json(args.config)
    public,receipt=load_benchmark_arguments(args,'nq')
    rows=build_runtime_records(public,receipt['completion_version'])
    for method in args.methods:
        checkpoint=Path(config['models']['smollm360m'][method])
        for name,expected in config.get('model_hashes',{}).get('smollm360m',{}).get(method,{}).items():
            if hash_file(checkpoint/name)!=expected:raise ValueError('Checkpoint changed: '+str(checkpoint/name))
    if len(rows)!=2735:raise ValueError('Expected the complete 2735-row NQ evaluation split')
    if (args.out/'SPEED_PLAN.json').exists():raise ValueError('Use a fresh speed output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    write_json(args.out/'inputs.json',rows)
    plan=dict(data=receipt,config=config,code=get_evaluation_code_identity(),batch=1,
        answer_budget=32,reuse_triples=False,extraction_batch_size=1,answer_batch_wait_ms=0,
        method_order=[method for method in ORDER if method in args.methods],warmup_rows=64,warmup_passes=2,
        inputs_sha256=hash_file(args.out/'inputs.json'),job=os.environ.get('SLURM_JOB_ID'))
    write_json(args.out/'SPEED_PLAN.json',plan)
    results={}
    for method in plan['method_order']:
        print('METHOD_START',method,flush=True)
        subprocess.run([sys.executable,'-s','-B','-u',str(Path(__file__).resolve()),
                        str(args.out),method],check=True)
        result=read_json(args.out/method/'RESULTS.json')
        if not result['passed'] or result['n']!=len(rows):raise ValueError('Incomplete method result')
        results[method]=result
        write_json(args.out/'COMPARISON.json',dict(complete=len(results)==len(plan['method_order']),
                    method_order=plan['method_order'],data=receipt,results=results))
        print('METHOD_COMPLETE',method,result['answer_tokens_per_second'],flush=True)


class SingletonMethod:
    """Load only one method and invoke its original preprocessing, decoding and restoration."""
    def __init__(self,method,config):
        """Keep models resident across singleton requests, placing auxiliary CUDA models explicitly."""
        import torch
        torch.set_num_threads(1);torch.manual_seed(42)
        self.method=method;self.pipeline=None;self.system=None
        checkpoint=config['models']['smollm360m'][method]
        if method=='colmlm':
            import faiss
            faiss.omp_set_num_threads(1)
            activate_colmlm_dependency(Path(config['vendor_src']))
            os.environ['COLMLM_ANNOTATOR_MODEL']=config['annotator_model']
            from baseline.colmlm.retrieval import OnlineSystem
            from baseline.colmlm.retrieval_validation import install_retrieval_decoder
            self.system=OnlineSystem(checkpoint)
            self.system.annotator.batch_size=1
            install_retrieval_decoder(self.system)
            self.engine='native_hf';self.gpus=1
        else:
            if method=='kllm':
                import flair
                from eval.prepare_evidence import load_entity_tagger
                flair.device=torch.device('cuda:0')
                self.tagger=load_entity_tagger(config['ner_model'])
                if {str(p.device) for p in self.tagger.parameters()}!={'cuda:0'}:
                    raise ValueError('NER model must reside on the first GPU')
            options=dict(engine='vllm',batch_size=1,extraction_batch_size=1,answer_batch_wait_ms=0,
                         answer_device=1 if method in ('fcp','kllm') else 0)
            if method=='fcp':
                options.update(extractor_model=config['extractor'],extraction_device=0,reuse_triples=False)
            self.pipeline=FCPPipeline.from_pretrained(checkpoint,**options)
            self.engine='vllm';self.gpus=2 if method in ('fcp','kllm') else 1

    def process(self,row):
        """Time one complete online request, excluding result serialization and metric scoring."""
        import torch
        if self.method in ('kllm','colmlm'):torch.cuda.synchronize(0)
        start=time.perf_counter()
        if self.method=='colmlm':
            output,audit,times=self.system.run([row['context']],[row['completion']],['speed:'+row['source_id']])
            value=output[0]
            prediction=dict(source_id=row['source_id'],generated_text=value['answer'],contextual=value,index_audit=audit[0])
            tokens=len(value['content_tokens'])
        elif self.method=='fcp':
            prediction=dict(self.pipeline.generate_batch([row],max_new_tokens=32,return_details=True)[0],source_id=row['source_id'])
            tokens=len(prediction['generated_token_ids'])
            if prediction['reused_triples']:raise ValueError('Speed unexpectedly reused triples')
        else:
            maps=None
            if self.method=='kllm':
                from eval.prepare_evidence import anonymize_text_batch
                values,failed=anonymize_text_batch(self.tagger,[row['context']+'\n\n'+row['completion']],1,False,False)
                anonymous=anonymize_inputs(row['context'],row['completion'],values[0][1])
                maps={row['source_id']:anonymous}
            prepared=prepare_generation_inputs(self.method,[row],self.pipeline.tokenizer,anonymous=maps,budget=32)
            prediction=dict(self.pipeline._generate_rows(prepared,32)[0],source_id=row['source_id'])
            tokens=len(prediction['generated_token_ids'])
            if self.method=='kllm':
                raw=self.pipeline.tokenizer.decode([t for t in prediction['generated_token_ids'] if t not in self.pipeline.eos_ids],
                        skip_special_tokens=False,clean_up_tokenization_spaces=False)
                restored,unknown=restore_prediction(raw,anonymous['reverse_mapping'])
                prediction.update(generated_text=restored,raw_generated_text=raw,unknown_identifiers=unknown,
                                  anonymization=anonymous,ner_fallbacks=failed)
        if self.method in ('kllm','colmlm'):torch.cuda.synchronize(0)
        elapsed=time.perf_counter()-start
        if not 0<=tokens<=32:raise ValueError('Answer budget exceeded')
        return dict(source_id=row['source_id'],seconds=elapsed,answer_tokens=tokens,prediction=prediction)

    def validate_native(self,row,record):
        """Check KLLM mappings against native NER and Co-LMLM against native singleton decoding."""
        if self.method=='kllm':
            import torch
            from flair.data import Sentence
            from flair.tokenization import SpaceTokenizer
            from eval.prepare_evidence import extract_entity_spans,anonymize_text
            text=row['context']+'\n\n'+row['completion']
            try:sentence=Sentence(text,use_tokenizer=True)
            except ValueError:sentence=Sentence(text,use_tokenizer=SpaceTokenizer())
            with torch.inference_mode():self.tagger.predict([sentence],mini_batch_size=1,verbose=False)
            _,audit=anonymize_text(text,extract_entity_spans(sentence))
            expected=anonymize_inputs(row['context'],row['completion'],audit)
            if expected!=record['prediction']['anonymization']:raise ValueError('Native Flair mapping mismatch')
            for entry in expected['reverse_mapping']:
                value,unknown=restore_prediction(entry['placeholder'],expected['reverse_mapping'])
                if value!=entry['surface'] or unknown:raise ValueError('Entity reverse mapping failed')
        elif self.method=='colmlm':
            from baseline.colmlm.retrieval import build_golden_prompts
            from baseline.colmlm.retrieval_validation import verify_retrieval_generation
            system=self.system;prompts=build_golden_prompts([row['context']],[row['completion']])
            indexes,_,_=system.prepare_indexes([row['context']],['audit:'+row['source_id']])
            system.native.index=indexes[0];system.native.gen.index=indexes[0]
            native=[copy.deepcopy(system.native.generate(prompts[0]))]
            batched=system.batched.generate(prompts,indexes=indexes,audit=True)
            proof=verify_retrieval_generation(system,prompts,indexes,dict(system.batched.audit),native,batched)
            if not proof['passed']:raise ValueError('Native Co-LMLM singleton check failed')

    def close(self):
        """Release vLLM workers; process exit releases the remaining method-specific models."""
        if self.pipeline is not None:self.pipeline.close()


def run_worker(folder,method):
    """Require actual warmed singleton requests, then time all NQ records exactly once."""
    plan=read_json(folder/'SPEED_PLAN.json');rows=read_json(folder/'inputs.json')
    if plan['code']!=get_evaluation_code_identity() or plan['inputs_sha256']!=hash_file(folder/'inputs.json'):
        raise ValueError('Speed inputs or code changed')
    destination=folder/method;destination.mkdir(parents=True,exist_ok=True)
    if (destination/'STARTED.json').exists():raise ValueError('Do not mix restarts into one timing run')
    write_json(destination/'STARTED.json',dict(job=os.environ.get('SLURM_JOB_ID'),method=method))
    resident=SingletonMethod(method,plan['config'])
    try:
        ordered=sorted(rows,key=lambda row:len(row['context']))
        samples=[ordered[round(i*(len(ordered)-1)/63)] for i in range(64)]
        warm=[]
        for repeat in range(2):
            for i,row in enumerate(samples):
                result=resident.process(row);warm.append(result)
                if repeat==0 and i in (0,63):resident.validate_native(row,result)
            print('WARMUP',method,repeat+1,64,flush=True)
        if not any(r['prediction']['generated_text'].strip() for r in warm):raise ValueError('Warmup has no answers')
        write_json(destination/'GPU_SMOKE_PASSED.json',dict(passed=True,requests=128,batch=1,excluded_from_timing=True,
                native_checks=2 if method in ('kllm','colmlm') else 0,code=plan['code']))
        records=[]
        with (destination/'requests.jsonl').open('w') as stream:
            for i,row in enumerate(rows):
                record=resident.process(row);records.append(record)
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                if (i+1)%25==0 or i+1==len(rows):
                    write_json(destination/'PROGRESS.json',dict(completed=i+1,total=len(rows)))
                    print('MEASURED',method,i+1,len(rows),flush=True)
        predictions=[record['prediction'] for record in records]
        result=dict(passed=True,method=method,**summarize_speed(records),accuracy=evaluate_predictions(predictions,rows,'nq'),
            engine=resident.engine,gpus_used=resident.gpus,batch=1,warmup_requests=128,software=get_runtime_versions(query_device=False),
            token_definition='Generated answer token IDs; Co-LMLM content_tokens exclude lookup query/fact-injection tokens; KLLM counts pre-restoration token IDs',
            timing_scope='Sum of serial complete request wall times, including evidence processing, tokenization, lookup and restoration; excludes model loading, warmup, scoring and disk I/O',
            data=plan['data'],job=os.environ.get('SLURM_JOB_ID'))
        write_json(destination/'RESULTS.json',result)
    finally:resident.close()


if __name__=='__main__':
    run_worker(Path(sys.argv[1]),sys.argv[2])
