"""Public method-specific CLIs; shared runtime, data protocol and model code."""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPOSITORY=HERE.parent
VENDOR=HERE/'vendor/colmlm/src'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def setup_paths():
    # Never let dependency modules named config.py shadow our own configuration.
    for path in [str(HERE),str(VENDOR)]:
        while path in sys.path:sys.path.remove(path)
    sys.path[:0]=[str(HERE),str(VENDOR)]

def verify_runtime(path):
    spec=json.loads(Path(path).read_text())
    assert spec['hyperparameters']['window']==8192 and spec['hyperparameters']['world_size']==8
    for name,expected in spec['public_files'].items():
        file=(REPOSITORY/name).resolve()
        assert file.is_relative_to(REPOSITORY),name
        assert digest(file)==expected,('Published runtime differs from pinned code',name)
    os.environ['FCP_RUNTIME_CONFIG']=str(Path(path).resolve())
    os.environ['DOC8K_ROOT']=spec['data_root']
    os.environ['FCP_CHECKPOINT_ROOT']=spec['checkpoint_root']
    return spec

def train_main(method):
    parser=argparse.ArgumentParser(description=f'{method}: eight-GPU document-restored 8k training')
    parser.add_argument('--method',choices=[method],default=method)
    parser.add_argument('--runtime-config',type=Path,help='Pinned runtime for an existing shared four-method corpus')
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--checkpoint-root',type=Path)
    parser.add_argument('--architecture-config')
    parser.add_argument('--smoke','--pilot',dest='smoke',action='store_true')
    parser.add_argument('--stop-step','--max-steps',dest='stop_step',type=int)
    parser.add_argument('--check-imports',action='store_true',help='CPU dependency/config preflight, not a GPU smoke')
    args=parser.parse_args()
    if args.runtime_config:verify_runtime(args.runtime_config)
    else:
        if args.data_dir is None or args.checkpoint_root is None:parser.error('Provide --runtime-config or both --data-dir and --checkpoint-root')
        os.environ.pop('FCP_RUNTIME_CONFIG',None)
        os.environ['DOC8K_ROOT']=str(args.data_dir.resolve())
        os.environ['FCP_CHECKPOINT_ROOT']=str(args.checkpoint_root.resolve())
    setup_paths()
    import config
    if config.RUNTIME:config.C.update(config.RUNTIME['hyperparameters'])
    import train as engine
    # `train` must resolve to this repository's implementation, not the entry file.
    assert Path(engine.__file__).resolve()==HERE/'train.py'
    print('PUBLIC_TRAIN_ENTRY',dict(method=method,engine=str(Path(engine.__file__).resolve()),
        root=str(config.ROOT),runtime=str(args.runtime_config)),flush=True)
    if args.check_imports:
        from lmlm.colmlm.trainer import LMLMTrainer
        from lmlm.colmlm.dataset import LMLMDataCollator
        from lmlm.colmlm.train import _build_model,_apply_liger_kernel_for_model
        import lmlm.colmlm.trainer as backend
        assert Path(backend.__file__).resolve().is_relative_to(VENDOR)
        cfg,_=engine.make_config(method,3,config.CHECKPOINTS/method,
            Path(args.architecture_config) if args.architecture_config else None)
        assert cfg.modeling.contrastive.enabled==(method=='colmlm')
        print('PUBLIC_CPU_IMPORTS_PASSED',method,flush=True)
        return
    engine.main(args)

def prepare_worker(item):
    setup_paths()
    from restore import shard
    from prepare import prepare
    index,method,limit=item
    # Parent download stage finishes before workers start; no concurrent downloads.
    prepare(index,limit,method)
    return index

def preprocessing_main(method):
    parser=argparse.ArgumentParser(description=f'{method}: download, restore, tokenize and best-fit pack to 8192')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--stage',choices=['all','download','prepare','finalize'],default='all')
    parser.add_argument('--shards',help='Comma-separated source shard indices')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    assert args.workers>=1 and args.limit>=0
    os.environ.pop('FCP_RUNTIME_CONFIG',None)
    os.environ['DOC8K_ROOT']=str(args.output_dir.resolve())
    setup_paths()
    from config import ROOT,read,save
    from restore import bootstrap,raw,shard
    from prepare import finalize,shard_root
    if args.stage in ['all','download']:
        if not (ROOT/'protocol.json').exists():bootstrap()
    budget=read(ROOT/'archive/datasets/FCP-20B/source2b/source_READY.json')
    full=[s['shard'] for s in budget['shards'] if s['start_row']<budget['rows']]
    indices=[int(x) for x in args.shards.split(',')] if args.shards else full
    assert indices and len(indices)==len(set(indices)) and all(i in full for i in indices)
    if args.stage in ['all','download']:
        if not (ROOT/'raw_READY.json').exists() or read(ROOT/'raw_READY.json')['rows']<(max(indices)+1)*200000:raw(max_index=max(indices))
        for index in indices:shard(index,(method,))
    if args.stage in ['all','prepare']:
        context=multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers,len(indices)),mp_context=context) as pool:
            for index in pool.map(prepare_worker,[(i,method,args.limit) for i in indices]):
                print('PREPARED_PUBLIC_SHARD',method,index,flush=True)
    if args.stage in ['all','finalize']:
        if args.limit:
            assert 0 in indices,'GPU smoke requires pilot shard 0'
            report=read(shard_root(0,args.limit,method)/'READY.json');assert report['passed']
            save(ROOT/f'{method}_PILOT_READY.json',report)
        else:
            assert indices==full,'Full finalization requires all retained source shards'
            finalize(method)
