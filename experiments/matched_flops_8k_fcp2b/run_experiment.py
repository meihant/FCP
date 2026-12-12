"""Run pinned Vanilla warm-start training and dependent public evaluations."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from train.common.warm_start import file_sha256


def read(path):
    """Read a JSON input or receipt. Input: path. Output: object."""
    return json.loads(Path(path).read_text())


def save(path, value):
    """Write a JSON receipt atomically. Inputs: path/value. Output: saved artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def execute(command, env):
    """Execute a public entry point with explicit environment, failing on errors."""
    print('EXEC', json.dumps([str(x) for x in command]), flush=True)
    subprocess.run([str(x) for x in command], env=env, cwd=REPOSITORY, check=True)


def container(plan, command, env, distributed=False):
    """Run in the existing GPU image; distributed mode uses exactly four workers."""
    prefix = ['apptainer', 'exec', '--nv', '--bind', '/cluster:/cluster', plan['gpu_container'],
              'python3', '-B', '-u']
    if distributed:
        prefix = ['srun', '--ntasks=1'] + prefix + ['-m', 'torch.distributed.run',
                  '--standalone', '--nnodes=1', '--nproc-per-node=4']
    execute(prefix + command, env)


def check_model(path):
    """Load actual source/export tensors and reject nonfinite floating weights."""
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    tensors = load_file(str(Path(path)/'model.safetensors'), device='cpu')
    for name, value in tensors.items():
        if value.is_floating_point() and not torch.isfinite(value).all().item():
            raise ValueError('Nonfinite model tensor: '+name)
    print('MODEL_FINITE', path, len(tensors), flush=True)


def check_completion(plan):
    """Verify the training receipt and immutable exported model before evaluations."""
    root = Path(plan['output'])
    receipt = read(root/'TRAINING_COMPLETE.json')
    assert receipt['passed'] and receipt['step'] == plan['budget']['nearest']['step']
    for name, expected in receipt['files'].items():
        assert file_sha256(root/'model'/name) == expected, name
    return root/'model'


def train(plan, env):
    """Pass fresh save/resume smoke, continue from the original cursor, and export weights."""
    root = Path(plan['output'])
    runtime = read(plan['runtime_config'])
    entry = str(REPOSITORY/'baseline/vanilla/train_model.py')
    args = [entry, '--runtime-config', plan['runtime_config']]
    container(plan, [str(Path(__file__)), '--check-model', runtime['warm_start']['path']], env)
    container(plan, args + ['--check-imports'], env)
    smoke = Path(runtime['data_root'])/'smoke/vanilla/recovery/READY.json'
    if not smoke.exists():
        container(plan, args+['--smoke','--stop-step','1'], env, True)
    if not read(smoke).get('resume_verified') or not read(smoke)['final']:
        container(plan, args+['--smoke','--stop-step','3'], env, True)
    gate = read(smoke)
    assert gate['passed'] and gate['final'] and gate['resume_verified']
    assert gate['code'] == runtime['training_code'] and gate['warm_start'] == runtime['warm_start']
    recovery = Path(runtime['checkpoint_root'])/'vanilla/recovery'
    start = runtime['warm_start']['step']
    target = plan['budget']['nearest']['step']
    # Save and reload the first sixteen real updates before continuing.
    for stop in [start+16, target]:
        current = read(recovery/'READY.json')['step'] if (recovery/'READY.json').exists() else start
        if current < stop:
            container(plan, args+['--stop-step',str(stop)], env, True)
        actual = read(recovery/'READY.json')
        assert actual['passed'] and actual['step'] >= stop
        assert actual['warm_start'] == runtime['warm_start']
    state = read(recovery/'READY.json')
    expected = plan['budget']['nearest']
    assert state['step'] == expected['step'] and state['smoke_resume_verified']
    for key, index in [('training_tokens',0),('source_tokens',3),('records',4)]:
        assert state[key] == expected['stats'][index], (key,state[key],expected['stats'][index])
    model = root/'model'
    model.mkdir(exist_ok=True)
    for name in ('model.safetensors','config.json','generation_config.json','tokenizer.json','tokenizer_config.json'):
        shutil.copy2(recovery/name, model/name)
    save(model/'training_metadata.json', dict(state, matched_flops=plan['budget']))
    container(plan, [str(Path(__file__)), '--check-model', str(model)], env)
    save(root/'TRAINING_COMPLETE.json', dict(passed=True, step=state['step'],
         budget=plan['budget'], code=runtime['training_code'],
         job_id=os.environ.get('SLURM_JOB_ID'),
         files={p.name:file_sha256(p) for p in sorted(model.iterdir()) if p.is_file()}))


def qa(plan, env):
    """Evaluate only NQ and HotpotQA with the public 32-token smoke-gated pipeline."""
    model = check_completion(plan)
    root = Path(plan['output'])
    config = read(plan['qa_assets'])
    config['models'] = {'smollm360m':{'vanilla':str(model)}}
    config['model_hashes'] = {'smollm360m':{'vanilla':read(root/'TRAINING_COMPLETE.json')['files']}}
    config['github_commit'] = plan['github_commit']
    save(root/'qa_assets.json',config)
    container(plan,[str(REPOSITORY/'inference.py'),'--config',str(root/'qa_assets.json'),
        '--out',str(root/'qa'),'--datasets','nq','hotpotqa','--architectures','smollm360m',
        '--methods','vanilla','--repo-id','meihant/factoid_qa_benchmarks_for_base_model',
        '--repo-type','dataset','--revision',plan['qa_revision'],'--prefix','',
        '--cache-dir',plan['hub_cache'],'--local-files-only','--batch-size','128',
        '--extraction-batch-size','2048','--answer-batch-wait-ms','20'],env)
    container(plan,[str(REPOSITORY/'inference.py'),'--config',str(root/'qa_assets.json'),
        '--out',str(root/'qa'),'--datasets','nq','hotpotqa','--architectures','smollm360m',
        '--methods','vanilla','--collect'],env)
    result=read(root/'qa/summary.json')
    assert result['complete'] and result['completed']==2


def factscore(plan, env):
    """Run the existing golden-evidence 500-topic protocol, including both GPU gates."""
    model=check_completion(plan)
    root=Path(plan['output'])
    config=read(plan['factscore_config'])
    assert config['models']==[dict(name='vanilla',method='vanilla',input_mode='native',path=str(model))]
    entry=str(REPOSITORY/'experiments/factscore/run.py')
    base=[entry,'--config',plan['factscore_config']]
    if not (Path(config['output'])/'RUN_LOCK.json').exists():
        container(plan,base+['--stage','pin'],env)
    if not (Path(config['output'])/'INPUTS_READY.json').exists():
        container(plan,base+['--stage','import-inputs'],env)
    container(plan,base+['--stage','generate','--model','vanilla'],env)
    scoring_env=dict(os.environ,**plan['scoring_environment'])
    scoring_env.pop('APPTAINER_BINDPATH',None)
    for stage in ['score-smoke','score','report']:
        args=base+['--stage',stage]
        if stage!='report':
            args+=['--model','vanilla']
        execute([plan['scoring_python'],'-B','-u']+args,scoring_env)


def main():
    """Dispatch one scheduler phase, checking all published source hashes first."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan')
    parser.add_argument('--stage',choices=['train','qa','factscore'])
    parser.add_argument('--check-model')
    args=parser.parse_args()
    if args.check_model:
        check_model(args.check_model)
        return
    if not args.plan or not args.stage:
        parser.error('--plan and --stage are required')
    plan=read(args.plan)
    for name,expected in plan['public_files'].items():
        assert file_sha256(REPOSITORY/name)==expected, name
    for name,expected in plan['input_files'].items():
        assert file_sha256(name)==expected,name
    env=dict(os.environ,**plan['training_environment' if args.stage=='train' else 'evaluation_environment'])
    globals()[args.stage](plan,env)

if __name__=='__main__':
    main()
