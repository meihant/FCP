"""Submit one Vanilla training job and its two dependent evaluation jobs."""
import argparse
import json
from pathlib import Path
import subprocess
from run_experiment import read, save


def main():
    """Submit a new immutable plan once, recording each job before continuing."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args()
    plan=read(args.plan)
    root=Path(plan['output'])
    cpu=read(root/'CPU_PREFLIGHT_PASSED.json')
    assert cpu['passed'] and cpu['public_files']==plan['public_files']
    assert read(root/'EVAL_PREFLIGHT_PASSED.json')['passed']
    path=root/'SUBMITTED.json'
    if path.exists():
        raise FileExistsError('Inspect the existing submission receipt before resubmitting')
    logs=root/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    receipt=dict(plan=str(args.plan.resolve()),jobs={})
    save(path,receipt)
    for stage,gpus,hours in [('train',4,6),('qa',1,12),('factscore',1,48)]:
        command=['sbatch','--parsable','--job-name=mf8k-'+stage,'--gpus-per-node='+str(gpus),
                 '--time='+str(hours)+':00:00','--output='+str(logs/(stage+'-%j.out')),
                 '--error='+str(logs/(stage+'-%j.err'))]
        if stage!='train':
            command+=['--dependency=afterok:'+receipt['jobs']['train']['id'],'--kill-on-invalid-dep=yes']
        command += [str(Path(__file__).with_name('submit.slurm')),str(args.plan.resolve()),stage]
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
        assert job.isdigit(),job
        receipt['jobs'][stage]=dict(id=job,command=command)
        save(path,receipt)
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    main()
